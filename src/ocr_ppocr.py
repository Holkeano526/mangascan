"""
OCR opcional con PP-OCRv6 small ajustado a manga (`MANGASCAN_OCR=ppocr_manga`).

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


def decodificar_ctc(probs: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """CTC voraz sobre [T, C] (ya en softmax). Devuelve (texto, prob media)."""
    ind = probs.argmax(-1)
    mx = probs.max(-1)
    texto, confs, prev = [], [], -1
    for t, c in enumerate(ind):
        if c != prev and c != 0 and c < len(chars):
            texto.append(chars[c])
            confs.append(float(mx[t]))
        prev = c
    return "".join(texto).strip(), (float(np.mean(confs)) if confs else 0.0)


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

    def leer(self, regiones: list[np.ndarray]) -> list[tuple[str, float]]:
        """Recortes de línea en horizontal -> [(texto, prob)] en el mismo orden."""
        tensores = [self._tensor(r) for r in regiones]
        salida: list = [("", 0.0)] * len(tensores)
        orden = sorted(range(len(tensores)), key=lambda i: tensores[i].shape[2])
        for k in range(0, len(orden), LOTE):
            idx = orden[k:k + LOTE]
            ancho = max(ANCHO_MIN, max(tensores[i].shape[2] for i in idx))
            x = np.zeros((len(idx), 3, ALTO, ancho), np.float32)
            for j, i in enumerate(idx):
                x[j, :, :, :tensores[i].shape[2]] = tensores[i]
            probs = self._red(x)
            for j, i in enumerate(idx):
                salida[i] = decodificar_ctc(probs[j], self.chars)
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


def reconocer(image: np.ndarray, textlines, umbral: float = UMBRAL_PROB):
    """Equivale a Model48pxOCR._infer con cuadriláteros: devuelve las líneas leídas."""
    from manga_translator.ocr.common import CommonOCR

    quads = list(CommonOCR._generate_text_direction(None, textlines))
    regiones = [q.get_transformed_region(image, d, ALTO) for q, d in quads]
    salida = []
    for (q, _), r, (texto, prob) in zip(quads, regiones, lector().leer(regiones)):
        if not texto or prob < umbral:
            continue
        (q.fg_r, q.fg_g, q.fg_b), (q.bg_r, q.bg_g, q.bg_b) = colores(r)
        q.text, q.prob = texto, prob
        salida.append(q)
    return salida


def activar() -> bool:
    """Sustituye dispatch_ocr de manga_translator si MANGASCAN_OCR=ppocr_manga."""
    if os.environ.get("MANGASCAN_OCR", "").strip().lower() != NOMBRE:
        return False
    import manga_translator.manga_translator as mt

    if getattr(mt.dispatch_ocr, "_ppocr", False):
        return True
    original = mt.dispatch_ocr

    async def dispatch_ocr(ocr_key, image, regions, config=None, device="cpu", verbose=False):
        try:
            return reconocer(image, regions, UMBRAL_PROB if config is None or config.prob is None else config.prob)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"OCR {NOMBRE} falló ({e}); se usa {ocr_key}")
            return await original(ocr_key, image, regions, config, device, verbose)

    dispatch_ocr._ppocr = True
    mt.dispatch_ocr = dispatch_ocr
    try:
        lector()   # descarga y compila ya, no en la primera página
    except Exception as e:  # noqa: BLE001
        logger.warning(f"OCR {NOMBRE} no disponible ({e}); se usará el 48px")
    logger.info(f"OCR: {NOMBRE} (PP-OCRv6 small ajustado a manga)")
    return True
