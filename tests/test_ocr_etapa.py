"""Los parches de la etapa de OCR (src/ocr_etapa.py) deben dar EXACTAMENTE lo mismo.

Necesita torch y manga-image-translator (están en la imagen Docker); si faltan,
se salta. No necesita el checkpoint: usa el modelo con pesos aleatorios.
"""
import asyncio
import copy
import logging

import numpy as np
import pytest

torch = pytest.importorskip("torch")
model_48px = pytest.importorskip("manga_translator.ocr.model_48px")
textline_merge = pytest.importorskip("manga_translator.textline_merge")

from manga_translator.config import OcrConfig  # noqa: E402
from manga_translator.utils import Quadrilateral  # noqa: E402

from src import ocr_etapa  # noqa: E402

ocr_etapa.aplicar()
if ocr_etapa._infer_original is None:
    pytest.skip("parches desactivados (MANGASCAN_ETAPA_RAPIDA=0) o no aplicables", allow_module_level=True)

DIC = ["<PAD>", "<S>", "</S>", "<SP>"] + [chr(0x3041 + i) for i in range(60)]


def _quad(x, y, w, h, rng, jitter=2):
    pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int64)
    pts += rng.integers(-jitter, jitter + 1, size=pts.shape)
    return Quadrilateral(pts, "", float(rng.random()))


def _bucle_original(pred_chars_index, fg_pred, bg_pred, fg_ind_pred, bg_ind_pred):
    """Copia literal del bucle por carácter de Model48pxOCR._infer (commit 95227a2)."""
    from manga_translator.utils.generic import AvgMeter
    has_fg = (fg_ind_pred[:, 1] > fg_ind_pred[:, 0])
    has_bg = (bg_ind_pred[:, 1] > bg_ind_pred[:, 0])
    seq = []
    fr, fg, fb, br, bg, bb = (AvgMeter() for _ in range(6))
    for chid, c_fg, c_bg, h_fg, h_bg in zip(pred_chars_index, fg_pred, bg_pred, has_fg, has_bg):
        ch = DIC[chid]
        if ch == '<S>':
            continue
        if ch == '</S>':
            break
        if ch == '<SP>':
            ch = ' '
        seq.append(ch)
        if h_fg.item():
            fr(int(c_fg[0] * 255))
            fg(int(c_fg[1] * 255))
            fb(int(c_fg[2] * 255))
        if h_bg.item():
            br(int(c_bg[0] * 255))
            bg(int(c_bg[1] * 255))
            bb(int(c_bg[2] * 255))
        else:
            br(int(c_fg[0] * 255))
            bg(int(c_fg[1] * 255))
            bb(int(c_fg[2] * 255))
    return ''.join(seq), tuple(min(max(int(m()), 0), 255) for m in (fr, fg, fb, br, bg, bb))


@pytest.mark.parametrize("semilla", range(30))
def test_texto_y_colores_igual_al_bucle_original(semilla):
    g = torch.Generator().manual_seed(semilla)
    largo = int(torch.randint(1, 40, (1,), generator=g))
    idx = torch.randint(0, len(DIC), (largo,), generator=g)
    if semilla % 3 == 0:
        idx[largo // 2] = 2  # </S> a mitad: corta el texto
    # Colores fuera de [0, 1] también (truncado hacia cero de negativos, recorte a 0-255)
    fg = torch.rand(255, 3, generator=g) * 1.6 - 0.3
    bg = torch.rand(255, 3, generator=g) * 1.6 - 0.3
    fgi = torch.randn(255, 2, generator=g)
    bgi = torch.randn(255, 2, generator=g)
    if semilla % 5 == 0:
        fgi[:, 0] = 10  # ningún carácter con color de texto: media vacía = 0
    a = _bucle_original(idx, fg, bg, fgi, bgi)
    b = ocr_etapa._texto_y_colores(DIC, idx, fg, bg, fgi, bgi)
    assert a == b


class _RedFalsa:
    """Sustituye a OCR.infer_beam_batch_tensor: salida aleatoria pero determinista
    a partir de la imagen del lote (lo que se prueba es lo que rodea a la red)."""

    dictionary = DIC

    def __init__(self):
        self.lotes = []

    def infer_beam_batch_tensor(self, img, widths, beams_k=5, max_seq_length=255):
        self.lotes.append((img.clone(), list(widths)))
        out = []
        for i in range(img.shape[0]):
            g = torch.Generator().manual_seed(int((img[i] * 1000).sum().item()) % (2 ** 31) + widths[i])
            largo = int(torch.randint(1, 30, (1,), generator=g))
            idx = torch.randint(3, len(DIC), (largo,), generator=g)
            idx[-1] = 2
            prob = float(torch.rand(1, generator=g))
            out.append((idx, prob, torch.rand(max_seq_length, 3, generator=g) * 1.4 - 0.2,
                        torch.rand(max_seq_length, 3, generator=g), torch.randn(max_seq_length, 2, generator=g),
                        torch.randn(max_seq_length, 2, generator=g)))
        return out


class _OCRFalso(model_48px.Model48pxOCR):
    """Model48pxOCR con una red falsa, sin descargar nada."""

    def __init__(self):  # noqa: D107 (no llama al __init__ original: descargaría)
        self.model = _RedFalsa()
        self.use_gpu = False
        self.device = "cpu"
        self.logger = logging.getLogger("test_ocr_etapa")


def _pagina(rng, n):
    img = rng.integers(0, 256, size=(900, 700, 3), dtype=np.uint8)
    quads = []
    for _ in range(n):
        if rng.random() < 0.5:
            w, h = int(rng.integers(18, 40)), int(rng.integers(60, 260))
        else:
            w, h = int(rng.integers(60, 300)), int(rng.integers(18, 40))
        quads.append(_quad(int(rng.integers(0, 650 - min(w, 300))), int(rng.integers(0, 850 - min(h, 260))), w, h, rng))
    return img, quads


def _firma(lineas):
    return [(q.pts.tolist(), q.text, q.prob, q.fg_r, q.fg_g, q.fg_b, q.bg_r, q.bg_g, q.bg_b) for q in lineas]


@pytest.mark.parametrize("semilla,n", [(0, 5), (1, 40), (2, 1), (3, 0)])
def test_infer_igual_al_original(semilla, n):
    rng = np.random.default_rng(semilla)
    img, quads = _pagina(rng, n)
    cfg = OcrConfig()
    ocr_a, ocr_b = _OCRFalso(), _OCRFalso()
    a = asyncio.run(ocr_etapa._infer_original(ocr_a, img, copy.deepcopy(quads), cfg))
    b = asyncio.run(ocr_etapa._infer_rapido(ocr_b, img, copy.deepcopy(quads), cfg))
    assert _firma(a) == _firma(b)
    # Mismos lotes (orden, relleno y normalización) que recibe la red
    assert len(ocr_a.model.lotes) == len(ocr_b.model.lotes)
    for (ia, wa), (ib, wb) in zip(ocr_a.model.lotes, ocr_b.model.lotes):
        assert wa == wb and torch.equal(ia, ib)


def _regiones(textlines, w, h):
    out = []
    for r in asyncio.run(textline_merge.dispatch(textlines, w, h)):
        out.append(([l.tolist() for l in r.lines], list(r.texts), r.font_size, float(r.angle), float(r.prob),
                    tuple(r.fg_colors), tuple(r.bg_colors)))
    return out


def test_agrupado_en_burbujas_igual_al_original(monkeypatch):
    rng = np.random.default_rng(11)
    for _ in range(60):
        quads = []
        # Burbujas: varias líneas paralelas juntas, más líneas sueltas
        for _ in range(int(rng.integers(1, 8))):
            x0, y0 = int(rng.integers(0, 800)), int(rng.integers(0, 1100))
            vertical = rng.random() < 0.5
            fs = int(rng.integers(15, 40))
            for k in range(int(rng.integers(1, 6))):
                largo = int(rng.integers(fs * 2, fs * 10))
                paso = int(fs * rng.uniform(1.0, 1.8))
                if vertical:
                    quads.append(_quad(x0 - k * paso, y0, fs, largo, rng))
                else:
                    quads.append(_quad(x0, y0 + k * paso, largo, fs, rng))
        for q in quads:
            q.text = "あ" * int(rng.integers(1, 6))
            q.fg_r, q.fg_g, q.fg_b = (int(v) for v in rng.integers(0, 256, 3))
            q.bg_r, q.bg_g, q.bg_b = (int(v) for v in rng.integers(0, 256, 3))
        monkeypatch.setattr(textline_merge, "quadrilateral_can_merge_region", ocr_etapa._can_merge_original)
        a = _regiones(copy.deepcopy(quads), 1000, 1400)
        monkeypatch.setattr(textline_merge, "quadrilateral_can_merge_region", ocr_etapa._can_merge_prefiltro)
        b = _regiones(copy.deepcopy(quads), 1000, 1400)
        assert a == b


def test_prefiltro_nunca_descarta_una_pareja_que_el_original_une():
    rng = np.random.default_rng(3)
    for _ in range(3000):
        fs = int(rng.integers(10, 50))
        a = _quad(500, 500, int(rng.integers(fs, 8 * fs)), fs, rng, jitter=4)
        b = _quad(500 + int(rng.integers(-6 * fs, 6 * fs)), 500 + int(rng.integers(-6 * fs, 6 * fs)),
                  fs if rng.random() < 0.5 else int(rng.integers(fs, 8 * fs)), int(rng.integers(fs, 8 * fs)), rng, jitter=4)
        for kw in ({}, dict(aspect_ratio_tol=1.3, font_size_ratio_tol=2, char_gap_tolerance=1, char_gap_tolerance2=3)):
            assert ocr_etapa._can_merge_prefiltro(a, b, **kw) == ocr_etapa._can_merge_original(a, b, **kw)


@pytest.mark.parametrize("forma", [(1, 512, 384, 3), (2, 256, 768, 3)])
def test_entrada_y_salida_del_detector_iguales(forma):
    import einops
    rng = np.random.default_rng(0)
    batch = rng.integers(0, 256, size=forma, dtype=np.uint8)
    a = einops.rearrange(batch.astype(np.float32) / 127.5 - 1.0, "n h w c -> n c h w")
    b = ocr_etapa.entrada_dbnet(batch)
    assert a.dtype == b.dtype and np.array_equal(a, b) and b.flags.c_contiguous
    assert np.array_equal(ocr_etapa.entrada_dbnet(list(batch)), a)
    x = (rng.standard_normal(forma[:3]) * 8).astype(np.float32)
    s_a = 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32)))
    s_b = ocr_etapa.sigmoide(x)
    assert s_a.dtype == s_b.dtype and np.array_equal(s_a, s_b)
    assert np.array_equal(x, x.copy())  # no toca la entrada


def test_bilateral_reducido_misma_forma_y_sin_cambios_si_se_amplia():
    import cv2
    from manga_translator.detection.default_utils import imgproc
    rng = np.random.default_rng(5)
    for h, w in [(1854, 1280), (2003, 2880), (3000, 2100)]:
        img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (0, 0), 2)
        a = imgproc.resize_aspect_ratio(cv2.bilateralFilter(img, 17, 80, 80), 2048, cv2.INTER_LINEAR, mag_ratio=1)
        b = ocr_etapa._preparar_reducido(img, 2048, imgproc.resize_aspect_ratio, cv2)
        assert a[0].shape == b[0].shape and a[1:] == b[1:]
        if max(h, w) <= 2048:
            assert np.array_equal(a[0], b[0])


def test_recorte_degenerado_no_rompe_y_el_normal_no_cambia():
    rng = np.random.default_rng(9)
    img = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    original = Quadrilateral.get_transformed_region.__wrapped__
    for _ in range(50):
        q = _quad(int(rng.integers(0, 300)), int(rng.integers(0, 200)), int(rng.integers(20, 90)),
                  int(rng.integers(15, 40)), rng)
        for d in ("h", "v"):
            assert np.array_equal(q.get_transformed_region(img, d, 48), original(q, img, d, 48))
    # Fuera de la imagen: recorte vacío
    q = Quadrilateral(np.array([[500, 400], [560, 400], [560, 420], [500, 420]]), "", 1.0)
    r = q.get_transformed_region(img, "h", 48)
    assert r.shape[0] == 48 and r.dtype == np.uint8
