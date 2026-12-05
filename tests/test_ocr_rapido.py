"""El OCR rápido (src/ocr_rapido.py) debe dar EXACTAMENTE lo mismo que el original.

Necesita torch y manga-image-translator (están en la imagen Docker); si faltan,
se salta. No necesita el checkpoint: usa el modelo con pesos aleatorios.
"""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
model_48px = pytest.importorskip("manga_translator.ocr.model_48px")
common = pytest.importorskip("manga_translator.ocr.common")

from src import ocr_rapido  # noqa: E402

# El beam search original, aunque otro test ya haya instalado los parches
_ORIGINAL = getattr(model_48px.OCR, "infer_beam_batch_tensor_original", model_48px.OCR.infer_beam_batch_tensor)
ocr_rapido.aplicar()


def _modelo(semilla=0):
    torch.manual_seed(semilla)
    dic = ["<PAD>", "<S>", "</S>", "<SP>"] + [chr(0x3041 + i) for i in range(60)]
    m = model_48px.OCR(dic, 768)
    m.eval()
    return m


@pytest.mark.parametrize("semilla,anchos,largo", [
    (0, [37, 64, 90, 121, 150, 151], 24),
    (1, [20], 24),                   # lote de una sola línea corta (matrices pequeñas)
    (2, [64, 300], 70),              # más de 32 pasos: la caché tiene que crecer
])
def test_beam_search_identico_bit_a_bit(semilla, anchos, largo):
    m = _modelo(semilla)
    g = torch.Generator().manual_seed(100 + semilla)
    img = torch.rand(len(anchos), 3, 48, max(anchos) + 7, generator=g) * 2 - 1
    for i, w in enumerate(anchos):
        img[i, :, :, w:] = -1  # relleno como en Model48pxOCR._infer
    with torch.no_grad():
        a = _ORIGINAL(m, img, anchos, beams_k=5, max_seq_length=largo)
        b = ocr_rapido.infer_beam_batch_tensor_rapido(m, img, anchos, beams_k=5, max_seq_length=largo)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert torch.equal(x[0], y[0])          # tokens
        assert x[1] == y[1]                     # probabilidad (float exacto)
        for t1, t2 in zip(x[2:], y[2:]):        # colores
            assert torch.equal(t1, t2)


def _quad(x, y, w, h, rng):
    from manga_translator.utils import Quadrilateral
    pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int64)
    pts += rng.integers(-2, 3, size=pts.shape)
    return Quadrilateral(pts, "", 1.0)


def test_agrupado_con_prefiltro_igual_al_original():
    original = ocr_rapido._generate_text_direction_original
    if original is None:
        pytest.skip("parches desactivados (MANGASCAN_OCR_RAPIDO=0)")
    rng = np.random.default_rng(7)
    for _ in range(40):
        quads = []
        for _ in range(int(rng.integers(1, 25))):
            if rng.random() < 0.5:   # columna vertical
                w, h = int(rng.integers(15, 40)), int(rng.integers(60, 300))
            else:                    # línea horizontal
                w, h = int(rng.integers(60, 300)), int(rng.integers(15, 40))
            quads.append(_quad(int(rng.integers(0, 900)), int(rng.integers(0, 1200)), w, h, rng))
        a = [(id(q), d) for q, d in original(None, copy.copy(quads))]
        b = [(id(q), d) for q, d in ocr_rapido._generate_text_direction_rapido(None, copy.copy(quads))]
        assert a == b


def test_hilos_del_ocr(monkeypatch):
    monkeypatch.setenv("MANGASCAN_OCR_HILOS", "3")
    assert ocr_rapido.hilos_env() == 3
    monkeypatch.setenv("MANGASCAN_OCR_HILOS", "x")
    assert ocr_rapido.hilos_env() == 0
