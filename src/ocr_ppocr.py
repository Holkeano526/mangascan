"""
OCR opcional con PP-OCRv6 small ajustado a manga (`MANGASCAN_OCR=ppocr_manga`)
y modo mixto con el `48px` (`MANGASCAN_OCR=ppocr_mixto`).

Reconocedor CTC de PaddleOCR (5,3 M parámetros, 21 MB) ajustado con manga
japonés por fumetodev (Apache-2.0):
https://huggingface.co/fumetodev/PP-OCRv6_small_rec_manga_ONNX

Lee las MISMAS líneas que DBNet detecta para el `48px`, con el mismo agrupado
y la misma dirección (`_generate_text_direction`) y el mismo recorte
(`get_transformed_region`, verticales giradas 90° a la izquierda). Corre en
OpenVINO CPU (o ONNX Runtime si no hay OpenVINO) en una sola pasada por lote,
sin beam search: en el NAS es ~10 veces más rápido que el `48px`.
Ver docs/investigacion_ocr.md.

Diferencias con el `48px`:
- Solo japonés (y algo de latín): no lee coreano.
- No predice colores: se estiman de los píxeles del recorte (ver colores()).
- Probabilidad = media de la probabilidad de cada carácter emitido (CTC).

Modo mixto (`ppocr_mixto`): PP-OCR lee todas las líneas y las que tienen
algún carácter con probabilidad < MANGASCAN_OCR_MIXTO_UMBRAL (0,9) se vuelven
a leer con el `48px`, que decide (si el `48px` la descarta, se descarta).
Los errores de PP-OCR que cambian el sentido (猥談→装談, も→ゃ, 避妊→遊妊…)
tienen siempre algún carácter dudoso, y donde acierta y el `48px` no (7時,
みたい…) suele estar seguro. También van al `48px` las líneas con coreano y
las que salen mucho más cortas de lo que cabe en el recorte. En 46 páginas
japonesas el OCR baja de 89 s a 31 s. Ver docs/investigacion_ocr.md.

Se engancha sustituyendo `dispatch_ocr` en manga_translator: con otro valor de
MANGASCAN_OCR no hace nada. Los modelos se descargan la primera vez en
/config/models/ppocr (se comprueba el SHA-256).
"""
from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

NOMBRE = "ppocr_manga"
NOMBRE_MIXTO = "ppocr_mixto"
UMBRAL_MIXTO = 0.9   # probabilidad mínima por carácter para fiarse de PP-OCR

_HF = "https://huggingface.co"
ARCHIVOS = {
    # Modelo ajustado a manga (mismo diccionario y contrato que el de serie)
    "ppocr-rec-v6-small-manga.onnx": (
        f"{_HF}/fumetodev/PP-OCRv6_small_rec_manga_ONNX/resolve/1ef01f78c59f6f66389c9722fd2d0ab761680ea9/ppocr-rec-v6-small-manga.onnx",
        "c5cc5038a98c3df3e2d37de5716f603e2b0bcd3536c74078fdd91876a48a25ef",
    ),
    # Diccionario de caracteres: PostProcess.character_dict del modelo de serie
    "inference.yml": (
        f"{_HF}/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.yml",
        "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
    ),
}

ALTO = 48
ANCHO_MIN = 320      # relación 320/48 de la configuración de PaddleOCR
ANCHO_MAX = 3200
LOTE = 8
UMBRAL_PROB = 0.2    # el mismo que usa el 48px (config.prob)
# Espacio perdido en texto latino: PP-OCR a veces no emite el espacio entre dos
# palabras aunque le da algo de probabilidad en los fotogramas del hueco
# (VOLADOR" O -> 0,11; QUE ESTO -> 0,46). Con >= esto se inserta. En 284 líneas
# en español no hubo falsos positivos salvo en una onomatopeya ilegible.
UMBRAL_ESPACIO = 0.1


def _dir_modelos() -> Path:
    if os.environ.get("MANGASCAN_PPOCR_DIR"):
        return Path(os.environ["MANGASCAN_PPOCR_DIR"])
    base = Path("/config/models") if Path("/config").exists() else Path(__file__).resolve().parent.parent / "models"
    return base / "ppocr"


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def asegurar_modelos(directorio: Path | None = None) -> Path:
    """Descarga los archivos que falten y comprueba su SHA-256."""
    d = directorio or _dir_modelos()
    d.mkdir(parents=True, exist_ok=True)
    for nombre, (url, sha) in ARCHIVOS.items():
        ruta = d / nombre
        if ruta.exists() and _sha256(ruta) == sha:
            continue
        logger.info(f"OCR {NOMBRE}: descargando {nombre}")
        tmp = ruta.with_suffix(ruta.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if _sha256(tmp) != sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 inesperado en {nombre}")
        tmp.replace(ruta)
    return d


def diccionario(ruta_yml: Path) -> list[str]:
    """Clases del CTC: 0 = blanco, luego el diccionario y un espacio al final."""
    import yaml
    yml = yaml.safe_load(ruta_yml.read_text(encoding="utf-8"))
    return ["<blank>"] + list(yml["PostProcess"]["character_dict"]) + [" "]


def decodificar_ctc_detalle(probs: np.ndarray, chars: list[str]) -> tuple[str, float, float]:
    """CTC voraz sobre [T, C] (ya en softmax). Devuelve (texto, prob media, prob mínima).

    La media y la mínima son de los caracteres que quedan tras quitar los
    espacios de los extremos. Entre dos caracteres con alguno latino, si el
    espacio tiene prob >= UMBRAL_ESPACIO en los fotogramas del hueco, se
    inserta (no cuenta para la media ni la mínima). El japonés no lleva espacios.
    """
    ind = probs.argmax(-1)
    mx = probs.max(-1)
    esp = len(chars) - 1 if chars and chars[-1] == " " else None
    pares, prev = [], -1   # (carácter, prob, fotograma)
    for t, c in enumerate(ind):
        if c != prev and c != 0 and c < len(chars):
            pares.append((chars[c], float(mx[t]), t))
        prev = c
    while pares and pares[0][0].isspace():
        pares.pop(0)
    while pares and pares[-1][0].isspace():
        pares.pop()
    if not pares:
        return "", 0.0, 0.0
    confs = [p for _, p, _ in pares]
    texto = [pares[0][0]]
    for (c1, _, f1), (c2, _, f2) in zip(pares, pares[1:]):
        if (esp is not None and f2 > f1 + 1 and not c1.isspace() and not c2.isspace()
                and (_latino(c1) or _latino(c2))
                and float(probs[f1 + 1:f2, esp].max()) >= UMBRAL_ESPACIO):
            texto.append(" ")
        texto.append(c2)
    return "".join(texto), float(np.mean(confs)), float(min(confs))


def _latino(c: str) -> bool:
    """Letra o cifra latina (ASCII o con tilde/diéresis)."""
    return (c.isascii() and c.isalnum()) or ("À" <= c <= "ɏ")


def decodificar_ctc(probs: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """CTC voraz sobre [T, C] (ya en softmax). Devuelve (texto, prob media)."""
    texto, media, _ = decodificar_ctc_detalle(probs, chars)
    return texto, media


def _umbral_otsu(gris: np.ndarray) -> int:
    """Umbral de Otsu de una imagen uint8 (como cv2.THRESH_OTSU; sin OpenCV)."""
    hist = np.bincount(gris.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (mu[-1] * w0 - mu) ** 2 / (w0 * w1)
    var[~np.isfinite(var)] = 0.0
    return int(np.argmax(var))


def colores(region: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Color del texto y del fondo de un recorte RGB, sin red neuronal.

    Umbral de Otsu sobre la luminancia; el texto es la clase con menos píxeles
    (en un recorte de línea el fondo ocupa más). Devuelve las medias RGB de
    cada clase, como (fg, bg).
    """
    gris = np.rint(region[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.uint8)
    claro = gris > _umbral_otsu(gris)
    n_claro = int(claro.sum())
    if n_claro == 0 or n_claro == claro.size:
        media = tuple(int(v) for v in region.reshape(-1, 3).mean(0))
        return media, media
    texto = claro if n_claro < claro.size - n_claro else ~claro
    # Del texto, solo el cuartil más alejado del fondo: los bordes suavizados
    # (antialiasing) aclaran la media, sobre todo en letra pequeña.
    lum = gris[texto].astype(np.int32)
    oscuro = not (texto is claro)
    corte = np.percentile(lum, 25 if oscuro else 75)
    nucleo = (lum <= corte) if oscuro else (lum >= corte)
    fg = tuple(int(v) for v in region[texto][nucleo].mean(0))
    bg = tuple(int(v) for v in region[~texto].mean(0))
    return fg, bg


class LectorPPOCR:
    """Reconocedor PP-OCR sobre recortes de línea (horizontales, RGB uint8)."""

    def __init__(self, ruta_onnx: Path, chars: list[str], hilos: int = 2, bgr: bool = True):
        self.chars = chars
        self.bgr = bgr
        self._red = self._compilar(ruta_onnx, hilos)

    @staticmethod
    def _compilar(ruta: Path, hilos: int):
        try:
            import openvino as ov
            core = ov.Core()
            try:  # ver ocr_openvino.py: caché de formas dinámicas de OpenVINO 2026 en CPU
                core.set_property("CPU", {"CPU_RUNTIME_CACHE_CAPACITY": "0"})
            except Exception:
                pass
            red = core.compile_model(str(ruta), "CPU", {
                "INFERENCE_NUM_THREADS": str(hilos),
                "PERFORMANCE_HINT": "LATENCY",
                "INFERENCE_PRECISION_HINT": "f32",
            })
            logger.info(f"OCR {NOMBRE}: OpenVINO CPU, {hilos} hilos")
            return lambda x: red(x)[0]
        except Exception as e:  # noqa: BLE001
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = hilos
            ses = ort.InferenceSession(str(ruta), opts, providers=["CPUExecutionProvider"])
            nombre = ses.get_inputs()[0].name
            logger.info(f"OCR {NOMBRE}: ONNX Runtime CPU ({e.__class__.__name__} en OpenVINO)")
            return lambda x: ses.run(None, {nombre: x})[0]

    def _tensor(self, r: np.ndarray) -> np.ndarray:
        import cv2
        h, w = r.shape[:2]
        nw = max(8, min(ANCHO_MAX, int(np.ceil(w * ALTO / max(1, h)))))
        r = cv2.resize(r, (nw, ALTO), interpolation=cv2.INTER_LINEAR)
        if self.bgr:
            r = r[:, :, ::-1]            # PaddleOCR trabaja en BGR (cv2)
        return (r.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)

    def leer(self, regiones: list[np.ndarray]) -> list[tuple[str, float, float]]:
        """Recortes de línea en horizontal -> [(texto, prob media, prob mínima)] en el mismo orden."""
        tensores = [self._tensor(r) for r in regiones]
        salida: list = [("", 0.0, 0.0)] * len(tensores)
        orden = sorted(range(len(tensores)), key=lambda i: tensores[i].shape[2])
        for k in range(0, len(orden), LOTE):
            idx = orden[k:k + LOTE]
            ancho = max(ANCHO_MIN, max(tensores[i].shape[2] for i in idx))
            x = np.zeros((len(idx), 3, ALTO, ancho), np.float32)
            for j, i in enumerate(idx):
                x[j, :, :, :tensores[i].shape[2]] = tensores[i]
            probs = self._red(x)
            for j, i in enumerate(idx):
                salida[i] = decodificar_ctc_detalle(probs[j], self.chars)
        return salida


_lector: LectorPPOCR | None = None
_error: Exception | None = None   # si no se pudo cargar, no se reintenta en cada página


def _hilos() -> int:
    for var in ("MANGASCAN_OCR_HILOS", "OMP_NUM_THREADS"):
        try:
            return max(1, int(os.environ.get(var, "")))
        except ValueError:
            continue
    return 2


def lector() -> LectorPPOCR:
    global _lector, _error
    if _error is not None:
        raise _error
    if _lector is None:
        try:
            d = asegurar_modelos()
            _lector = LectorPPOCR(d / "ppocr-rec-v6-small-manga.onnx", diccionario(d / "inference.yml"), _hilos())
        except Exception as e:  # noqa: BLE001
            _error = e
            raise
    return _lector


def _leer_lineas(image: np.ndarray, textlines) -> list[tuple]:
    """[(cuadrilátero, recorte, texto, prob media, prob mínima, dirección)] de cada línea.

    En el orden de _generate_text_direction, que es el que devuelve el `48px`.
    """
    from manga_translator.ocr.common import CommonOCR

    quads = list(CommonOCR._generate_text_direction(None, textlines))
    regiones = [q.get_transformed_region(image, d, ALTO) for q, d in quads]
    return [(q, r, *res, d) for (q, d), r, res in zip(quads, regiones, lector().leer(regiones))]


def _fijar(q, recorte: np.ndarray, texto: str, prob: float) -> None:
    (q.fg_r, q.fg_g, q.fg_b), (q.bg_r, q.bg_g, q.bg_b) = colores(recorte)
    q.text, q.prob = texto, prob


def reconocer(image: np.ndarray, textlines, umbral: float = UMBRAL_PROB):
    """Equivale a Model48pxOCR._infer con cuadriláteros: devuelve las líneas leídas."""
    salida = []
    for q, r, texto, prob, *_ in _leer_lineas(image, textlines):
        if not texto or prob < umbral:
            continue
        _fijar(q, r, texto, prob)
        salida.append(q)
    return salida


def umbral_mixto() -> float:
    try:
        return float(os.environ.get("MANGASCAN_OCR_MIXTO_UMBRAL", UMBRAL_MIXTO))
    except ValueError:
        return UMBRAL_MIXTO


def tiene_hangul(texto: str) -> bool:
    """True si hay algún carácter coreano (sílabas o jamo)."""
    return any("가" <= c <= "힣" or "ᄀ" <= c <= "ᇿ" or "㄰" <= c <= "㆏"
               for c in texto)


def separar_dudosas(lecturas: list[tuple], umbral: float) -> tuple[list[tuple], list[tuple]]:
    """Parte las lecturas de _leer_lineas en (seguras, dudosas).

    Dudosa si:
    - está vacía o tiene algún carácter con prob < umbral;
    - tiene coreano: PP-OCR manga no está entrenado para coreano y a veces lo
      lee seguro pero mal (se come espacios); ahí manda el `48px`;
    - el texto es mucho más corto de lo que cabe en el recorte (menos de la
      mitad de caracteres que ancho/alto): PP-OCR se ha saltado glifos que no
      conoce (앞에서… leído como «…») sin bajar la probabilidad.
    """
    seguras, dudosas = [], []
    for lect in lecturas:
        recorte, texto, minima = lect[1], lect[2], lect[4]
        segura = (bool(texto) and minima >= umbral and not tiene_hangul(texto)
                  and not _demasiado_corto(texto, recorte))
        (seguras if segura else dudosas).append(lect)
    return seguras, dudosas


def _demasiado_corto(texto: str, recorte) -> bool:
    if recorte is None:
        return False
    alto, ancho = recorte.shape[:2]
    return len(texto) < 0.5 * ancho / max(1, alto)


# Durante la relectura del modo mixto: id(línea) -> dirección ('h'/'v'). El
# `48px` decide la dirección de cada línea por mayoría dentro de su grupo de
# líneas vecinas; al pasarle solo las dudosas, una línea vertical suelta podría
# salir horizontal y leerse girada. Con esto recibe la misma dirección que
# habría tenido leyendo la página entera.
_direcciones: dict[int, str] = {}


def _forzar_direcciones() -> None:
    """Envuelve (una vez) CommonOCR._generate_text_direction para respetar _direcciones."""
    from manga_translator.ocr import common

    actual = common.CommonOCR._generate_text_direction
    if getattr(actual, "_mixto", False):
        return

    def _generate_text_direction(self, bboxes):
        if _direcciones and len(bboxes) and all(id(b) in _direcciones for b in bboxes):
            for b in bboxes:
                yield b, _direcciones[id(b)]
            return
        yield from actual(self, bboxes)

    _generate_text_direction._mixto = True
    common.CommonOCR._generate_text_direction = _generate_text_direction


async def reconocer_mixto(image: np.ndarray, textlines, leer_48px, umbral: float = UMBRAL_PROB):
    """PP-OCR en todas las líneas; leer_48px(líneas) relee y decide las dudosas.

    Devuelve las líneas leídas en el mismo orden que el `48px`.
    """
    lecturas = _leer_lineas(image, list(textlines))
    seguras, dudosas = separar_dudosas(lecturas, umbral_mixto())
    leidas = []
    for q, r, texto, prob, *_ in seguras:
        if prob >= umbral:
            _fijar(q, r, texto, prob)
            leidas.append(q)
    if dudosas:
        _forzar_direcciones()
        _direcciones.update({id(lect[0]): lect[5] for lect in dudosas})
        try:
            leidas += list(await leer_48px([lect[0] for lect in dudosas]))
        finally:
            _direcciones.clear()
    orden = {id(lect[0]): i for i, lect in enumerate(lecturas)}
    leidas.sort(key=lambda q: orden.get(id(q), len(orden)))
    logger.debug(f"OCR {NOMBRE_MIXTO}: {len(dudosas)}/{len(lecturas)} líneas al 48px")
    return leidas


def activar() -> bool:
    """Sustituye dispatch_ocr de manga_translator si MANGASCAN_OCR=ppocr_manga o ppocr_mixto."""
    modo = os.environ.get("MANGASCAN_OCR", "").strip().lower()
    if modo not in (NOMBRE, NOMBRE_MIXTO):
        return False
    import manga_translator.manga_translator as mt

    if getattr(mt.dispatch_ocr, "_ppocr", False):
        return True
    original = mt.dispatch_ocr

    async def dispatch_ocr(ocr_key, image, regions, config=None, device="cpu", verbose=False):
        umbral = UMBRAL_PROB if config is None or config.prob is None else config.prob
        try:
            if modo == NOMBRE_MIXTO:
                return await reconocer_mixto(
                    image, regions,
                    lambda dudosas: original(ocr_key, image, dudosas, config, device, verbose),
                    umbral)
            return reconocer(image, regions, umbral)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"OCR {modo} falló ({e}); se usa {ocr_key}")
            return await original(ocr_key, image, regions, config, device, verbose)

    dispatch_ocr._ppocr = True
    mt.dispatch_ocr = dispatch_ocr
    try:
        lector()   # descarga y compila ya, no en la primera página
    except Exception as e:  # noqa: BLE001
        logger.warning(f"OCR {NOMBRE} no disponible ({e}); se usará el 48px")
    if modo == NOMBRE_MIXTO:
        logger.info(f"OCR: {NOMBRE_MIXTO} (PP-OCR manga; el 48px relee las líneas con algún carácter < {umbral_mixto()})")
    else:
        logger.info(f"OCR: {NOMBRE} (PP-OCRv6 small ajustado a manga)")
    return True
