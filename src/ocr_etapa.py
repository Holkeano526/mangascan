"""
Etapa de OCR (detección + lectura + agrupado) más rápida, con resultado idéntico.

Parches en caliente sobre manga-image-translator, como optimizaciones_mit.py y
ocr_rapido.py: no tocan las redes, solo el trabajo de Python que las rodea.
Cada parche da exactamente la misma salida (mismas cajas, mismo texto, misma
probabilidad, mismos colores, mismas burbujas); ver tests/test_ocr_etapa.py y
tools/perfil_etapa_ocr.py --comparar.

PERFIL: ver README, "Etapa de OCR completa".

Parches:
1. Colores y texto de cada línea (Model48pxOCR._infer). El original recorre
   cada carácter con operaciones de torch sobre escalares (~15 por carácter:
   índices, `.item()`, `c[0] * 255`...). Aquí se pasan los tensores a numpy de
   una vez y se hace la misma cuenta en float32: mismos enteros, misma media.
2. Prefiltro del agrupado en burbujas (textline_merge): la misma cota que ya usa
   ocr_rapido.py para el agrupado previo. Si las cajas alineadas de dos líneas
   están más lejos que 2 * min(tamaño de letra), los polígonos también (están
   dentro de su caja), y quadrilateral_can_merge_region devolvería False sin
   mirar nada más: se descarta la pareja sin construir polígonos de shapely.
3. Entrada y salida del detector en la iGPU (entrada_dbnet, sigmoide; los usa
   aceleracion.py): mismas operaciones en float32, con menos copias de la
   página y la entrada ya contigua para OpenVINO.
4. (Opcional, desactivado) MANGASCAN_DET_BILATERAL=reducido: el filtro
   bilateral del detector se aplica después de reducir la página, no antes.
   Es lo más caro de la etapa fuera de las redes, pero CAMBIA algo las cajas.
5. Robustez: una línea degenerada (sin área o fuera de la imagen) se lee en
   blanco en vez de hacer fallar el OCR de la página. Idéntico en las demás.

MANGASCAN_ETAPA_RAPIDA=0 deja el código original en 1, 2 y 5 (3 es idéntico
siempre y no se desactiva).
"""
from __future__ import annotations

import logging
import math
import os

import numpy as np

logger = logging.getLogger(__name__)

_aplicado = False
_estado: dict = {"partes": []}

# Se rellenan en aplicar() (este módulo importa sin torch ni manga-image-translator)
torch = einops = None
_infer_original = _can_merge_original = None
_Quadrilateral = _AvgMeter = _chunks = None


# ─── 1. Colores y texto sin operaciones de torch por carácter ────────────

def _texto_y_colores(dictionary, pred_chars_index, fg_pred, bg_pred, fg_ind_pred, bg_ind_pred):
    """La misma cuenta que el bucle por carácter de Model48pxOCR._infer.

    int(c[0] * 255) sobre un tensor float32 multiplica en float32 y trunca hacia
    cero; aquí se multiplica el array por 255 en su mismo tipo y se trunca igual.
    Las medias son de enteros de Python, en el mismo orden (AvgMeter).
    """
    idx = pred_chars_index.tolist()
    fg = fg_pred.detach().cpu().numpy()
    bg = bg_pred.detach().cpu().numpy()
    fgi = fg_ind_pred.detach().cpu().numpy()
    bgi = bg_ind_pred.detach().cpu().numpy()
    n = min(len(idx), fg.shape[0], bg.shape[0], fgi.shape[0], bgi.shape[0])  # como zip()
    has_fg = (fgi[:n, 1] > fgi[:n, 0]).tolist()
    has_bg = (bgi[:n, 1] > bgi[:n, 0]).tolist()
    fg255 = (fg[:n] * fg.dtype.type(255)).astype(np.int64).tolist()
    bg255 = (bg[:n] * bg.dtype.type(255)).astype(np.int64).tolist()

    seq = []
    fr, fgm, fb, br, bgm, bb = (_AvgMeter() for _ in range(6))
    for k in range(n):
        ch = dictionary[idx[k]]
        if ch == '<S>':
            continue
        if ch == '</S>':
            break
        if ch == '<SP>':
            ch = ' '
        seq.append(ch)
        cf = fg255[k]
        if has_fg[k]:
            fr(cf[0])
            fgm(cf[1])
            fb(cf[2])
        cb = bg255[k] if has_bg[k] else cf
        br(cb[0])
        bgm(cb[1])
        bb(cb[2])
    txt = ''.join(seq)
    colores = tuple(min(max(int(m()), 0), 255) for m in (fr, fgm, fb, br, bgm, bb))
    return txt, colores


async def _infer_rapido(self, image, textlines, config, verbose: bool = False, ignore_bubble: int = 0):
    """Model48pxOCR._infer con la extracción de texto y colores en numpy.

    Mismo orden de líneas, mismos lotes y mismo relleno que el original (el
    relleno y el tamaño de lote cambian el texto: ver ocr_rapido.py).
    """
    threshold = 0.2 if config.prob is None else config.prob
    # El beam search de OpenVINO deja de leer las líneas que ya no pueden llegar a este
    # umbral (se descartan abajo de todas formas): ver ocr_decodificacion.decodificar()
    self.model._mangascan_umbral = threshold
    if verbose:  # guarda imágenes de depuración: se deja al original
        return await _infer_original(self, image, textlines, config, verbose, ignore_bubble)
    text_height = 48
    max_chunk_size = 16

    quadrilaterals = list(self._generate_text_direction(textlines))
    region_imgs = [q.get_transformed_region(image, d, text_height) for q, d in quadrilaterals]
    out_regions = []

    perm = range(len(region_imgs))
    is_quadrilaterals = False
    if len(quadrilaterals) > 0 and isinstance(quadrilaterals[0][0], _Quadrilateral):
        perm = sorted(range(len(region_imgs)), key=lambda x: region_imgs[x].shape[1])
        is_quadrilaterals = True

    dictionary = self.model.dictionary
    for indices in _chunks(perm, max_chunk_size):
        N = len(indices)
        widths = [region_imgs[i].shape[1] for i in indices]
        max_width = 4 * (max(widths) + 7) // 4
        region = np.zeros((N, text_height, max_width, 3), dtype=np.uint8)
        for i, idx in enumerate(indices):
            W = region_imgs[idx].shape[1]
            region[i, :, :W, :] = region_imgs[idx]
        image_tensor = (torch.from_numpy(region).float() - 127.5) / 127.5
        image_tensor = einops.rearrange(image_tensor, 'N H W C -> N C H W')
        if self.use_gpu:
            image_tensor = image_tensor.to(self.device)
        with torch.no_grad():
            ret = self.model.infer_beam_batch_tensor(image_tensor, widths, beams_k=5, max_seq_length=255)
        for i, (pred_chars_index, prob, fg_pred, bg_pred, fg_ind_pred, bg_ind_pred) in enumerate(ret):
            if prob < threshold:
                continue
            txt, (fr, fg, fb, br, bg, bb) = _texto_y_colores(
                dictionary, pred_chars_index, fg_pred, bg_pred, fg_ind_pred, bg_ind_pred)
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info(f'prob: {prob} {txt} fg: ({fr}, {fg}, {fb}) bg: ({br}, {bg}, {bb})')
            cur_region = quadrilaterals[indices[i]][0]
            if isinstance(cur_region, _Quadrilateral):
                cur_region.text = txt
                cur_region.prob = prob
                cur_region.fg_r = fr
                cur_region.fg_g = fg
                cur_region.fg_b = fb
                cur_region.bg_r = br
                cur_region.bg_g = bg
                cur_region.bg_b = bb
            else:
                cur_region.text.append(txt)
                cur_region.update_font_colors(np.array([fr, fg, fb]), np.array([br, bg, bb]))
            out_regions.append(cur_region)

    if is_quadrilaterals:
        return out_regions
    return textlines


# ─── 2. Prefiltro del agrupado en burbujas ───────────────────────────────

def _distancia_cajas(a, b) -> float:
    """Distancia entre las cajas alineadas (aabb) de dos líneas: cota inferior de
    la distancia entre sus polígonos, que están dentro de su caja."""
    p, q = a.pts, b.pts
    ax0, ay0 = p.min(axis=0)
    ax1, ay1 = p.max(axis=0)
    bx0, by0 = q.min(axis=0)
    bx1, by1 = q.max(axis=0)
    dx = max(0, bx0 - ax1, ax0 - bx1)
    dy = max(0, by0 - ay1, ay0 - by1)
    return math.hypot(dx, dy)


def _can_merge_prefiltro(a, b, ratio=1.9, discard_connection_gap=2, char_gap_tolerance=0.6,
                         char_gap_tolerance2=1.5, font_size_ratio_tol=1.5, aspect_ratio_tol=2) -> bool:
    """quadrilateral_can_merge_region con descarte previo exacto de parejas lejanas.

    El original devuelve False si dist(polígonos) > discard_connection_gap * char_size
    antes de mirar nada más. dist(polígonos) >= dist(cajas), así que si la de las
    cajas ya supera el umbral (con margen holgado por redondeo), el resultado es
    False seguro.
    """
    umbral = discard_connection_gap * min(a.font_size, b.font_size)
    if _distancia_cajas(a, b) > umbral * 1.01 + 1.0:
        return False
    return _can_merge_original(a, b, ratio, discard_connection_gap, char_gap_tolerance,
                               char_gap_tolerance2, font_size_ratio_tol, aspect_ratio_tol)


# ─── 3. Entrada y salida del detector en la iGPU, sin copias de más ──────

def entrada_dbnet(batch: np.ndarray) -> np.ndarray:
    """einops.rearrange(batch.astype(np.float32) / 127.5 - 1.0, 'n h w c -> n c h w')
    con el mismo resultado bit a bit, pero ya contiguo (OpenVINO lo copiaba otra
    vez) y con una sola reserva de memoria: se transpone el uint8 (4 veces menos
    bytes) y se divide y resta en el sitio, en float32 como el original."""
    b = np.ascontiguousarray(np.asarray(batch).transpose(0, 3, 1, 2), dtype=np.float32)
    b /= np.float32(127.5)
    b -= np.float32(1.0)
    return b


def sigmoide(x) -> np.ndarray:
    """1.0 / (1.0 + np.exp(-x)) en float32, igual bit a bit, con un solo array."""
    y = np.negative(np.asarray(x, dtype=np.float32))
    np.exp(y, out=y)
    y += np.float32(1.0)
    np.divide(np.float32(1.0), y, out=y)
    return y


# ─── 5. Recortes degenerados: imagen en blanco en vez de romper la página ─

def _envolver_recorte(original):
    """Quadrilateral.get_transformed_region que no revienta con una línea sin área
    o fuera de la imagen (findHomography devuelve None, recorte vacío, división
    por cero). Idea de un fork de manga-image-translator (SamuelPelletier,
    2913a27a4b). En una línea normal llama al original y devuelve lo mismo."""
    import cv2

    def get_transformed_region(self, img, direction, textheight):
        try:
            return original(self, img, direction, textheight)
        except (cv2.error, ZeroDivisionError, OverflowError, ValueError) as e:
            logger.warning(f"Línea de texto degenerada ({self.pts.tolist()}): se lee en blanco ({type(e).__name__})")
            self.assigned_direction = direction
            corto, largo = max(int(textheight), 2), max(int(textheight), 2)
            return np.zeros((corto, largo) + img.shape[2:], dtype=img.dtype)

    get_transformed_region.__wrapped__ = original
    return get_transformed_region


# ─── 4. (Opcional, cambia el resultado) Filtro bilateral tras reducir ────

def bilateral_reducido() -> bool:
    return os.environ.get("MANGASCAN_DET_BILATERAL", "").strip().lower() == "reducido"


def _preparar_reducido(image, detect_size, resize_aspect_ratio, cv2):
    """Como `resize_aspect_ratio(bilateralFilter(image, 17, 80, 80), ...)`, pero si
    la página se reduce, filtra después de reducir (menos píxeles) con el radio
    escalado. NO da lo mismo: cambia algo la entrada del detector. Si la página se
    amplía, hace exactamente lo del original."""
    h, w = image.shape[:2]
    ratio = detect_size / max(h, w)
    if ratio >= 1:
        return resize_aspect_ratio(cv2.bilateralFilter(image, 17, 80, 80), detect_size, cv2.INTER_LINEAR, mag_ratio=1)
    resized, target_ratio, hm, pad_w, pad_h = resize_aspect_ratio(image, detect_size, cv2.INTER_LINEAR, mag_ratio=1)
    th, tw = resized.shape[0] - pad_h, resized.shape[1] - pad_w
    d = 2 * max(1, int(round(8 * ratio))) + 1
    resized[:th, :tw] = cv2.bilateralFilter(np.ascontiguousarray(resized[:th, :tw]), d, 80, 80 * ratio)
    return resized, target_ratio, hm, pad_w, pad_h


def _envolver_det_infer(infer_original):
    """DefaultDetector._infer filtrando con _preparar_reducido.

    El original hace `resize_aspect_ratio(cv2.bilateralFilter(image, 17, 80, 80), ...)`
    (solo si la página no va por det_rearrange_forward). Durante la llamada, su
    bilateralFilter devuelve la imagen tal cual y su resize_aspect_ratio hace las
    dos cosas en el otro orden. El resto del detector es el original.
    """
    import cv2
    from manga_translator.detection import default as D
    from manga_translator.detection.default_utils import imgproc

    resize_original = imgproc.resize_aspect_ratio

    class _Cv2SinBilateral:
        def __getattr__(self, n):
            return getattr(cv2, n)

        @staticmethod
        def bilateralFilter(img, *a, **k):
            return img

    def _resize(img, square_size, interpolation, mag_ratio=1):
        return _preparar_reducido(img, square_size, resize_original, cv2)

    async def _infer(self, image, detect_size, text_threshold, box_threshold, unclip_ratio, verbose=False):
        D.cv2, imgproc.resize_aspect_ratio = _Cv2SinBilateral(), _resize
        try:
            return await infer_original(self, image, detect_size, text_threshold, box_threshold, unclip_ratio, verbose)
        finally:
            D.cv2, imgproc.resize_aspect_ratio = cv2, resize_original

    return _infer


# ─── Instalación ─────────────────────────────────────────────────────────

def activo() -> bool:
    return os.environ.get("MANGASCAN_ETAPA_RAPIDA", "1").strip() != "0"


def aplicar() -> None:
    """Instala los parches. Idempotente; si la librería cambió, avisa y no toca nada.

    Debe llamarse ANTES de ocr_rapido.aplicar(), que envuelve Model48pxOCR._infer
    (hilos e inference_mode) con lo que haya en ese momento.
    """
    global _aplicado, torch, einops, _infer_original, _can_merge_original
    global _Quadrilateral, _AvgMeter, _chunks
    if _aplicado:
        return
    if not activo():
        logger.info("Etapa de OCR rápida desactivada (MANGASCAN_ETAPA_RAPIDA=0)")
        _aplicado = True
        return
    try:
        import einops
        import torch
        from manga_translator import textline_merge
        from manga_translator.ocr import model_48px
        from manga_translator.utils import Quadrilateral as _Quadrilateral
        from manga_translator.utils.generic import AvgMeter as _AvgMeter, chunks as _chunks

        if not hasattr(textline_merge, "quadrilateral_can_merge_region"):
            raise AttributeError("textline_merge.quadrilateral_can_merge_region no existe")
        if getattr(model_48px.Model48pxOCR._infer, "__wrapped__", None) is not None:
            raise RuntimeError("Model48pxOCR._infer ya está envuelto: llamar antes que ocr_rapido.aplicar()")

        partes = []
        _infer_original = model_48px.Model48pxOCR._infer
        model_48px.Model48pxOCR._infer_original = _infer_original
        model_48px.Model48pxOCR._infer = _infer_rapido
        partes.append("colores en numpy")

        _can_merge_original = textline_merge.quadrilateral_can_merge_region
        textline_merge.quadrilateral_can_merge_region = _can_merge_prefiltro
        partes.append("agrupado en burbujas con prefiltro")

        Quadrilateral = _Quadrilateral
        Quadrilateral.get_transformed_region = _envolver_recorte(Quadrilateral.get_transformed_region)
        partes.append("recortes degenerados en blanco")

        if bilateral_reducido():
            from manga_translator.detection import default as det_default
            det_default.DefaultDetector._infer = _envolver_det_infer(det_default.DefaultDetector._infer)
            partes.append("filtro bilateral tras reducir (MANGASCAN_DET_BILATERAL=reducido, cambia algo las cajas)")

        _estado["partes"] = partes
        _aplicado = True
        logger.info("Etapa de OCR rápida: " + ", ".join(partes))
    except Exception as e:
        logger.warning(f"Etapa de OCR rápida no aplicada ({e}); se usa el código original")
