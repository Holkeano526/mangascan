"""Tests del OCR opcional PP-OCRv6 ajustado a manga (src/ocr_ppocr.py), sin el modelo."""
import numpy as np
import pytest

from src import ocr_ppocr


def _probs(indices, clases=5, p=0.9):
    """Matriz [T, C] con la clase indicada en cada paso a probabilidad p."""
    m = np.full((len(indices), clases), (1 - p) / (clases - 1), np.float32)
    for t, c in enumerate(indices):
        m[t, c] = p
    return m


def test_ctc_quita_blancos_y_repeticiones():
    chars = ["<blank>", "あ", "い", "う", " "]
    texto, prob = ocr_ppocr.decodificar_ctc(_probs([0, 1, 1, 0, 1, 2, 2, 0, 3]), chars)
    assert texto == "ああいう"
    assert prob == pytest.approx(0.9)


def test_ctc_vacio():
    texto, prob = ocr_ppocr.decodificar_ctc(_probs([0, 0, 0]), ["<blank>", "a", " "])
    assert (texto, prob) == ("", 0.0)


def test_colores_texto_negro_sobre_blanco():
    r = np.full((48, 200, 3), 250, np.uint8)
    r[18:30, 20:180] = 10          # trazo oscuro, minoritario
    fg, bg = ocr_ppocr.colores(r)
    assert max(fg) < 40 and min(bg) > 220


def test_colores_texto_blanco_sobre_negro():
    r = np.full((48, 200, 3), 5, np.uint8)
    r[18:30, 20:180] = 240
    fg, bg = ocr_ppocr.colores(r)
    assert min(fg) > 220 and max(bg) < 40


def test_colores_ignora_bordes_suavizados():
    r = np.full((48, 200, 3), 250, np.uint8)
    r[16:32, 20:180] = 120         # borde gris (antialiasing) alrededor
    r[20:28, 20:180] = 0           # núcleo negro del trazo
    fg, _ = ocr_ppocr.colores(r)
    assert max(fg) < 20


def test_colores_recorte_liso():
    r = np.full((48, 60, 3), 128, np.uint8)
    assert ocr_ppocr.colores(r) == ((128, 128, 128), (128, 128, 128))


def test_no_actua_con_otro_modelo(monkeypatch):
    monkeypatch.setenv("MANGASCAN_OCR", "48px")
    assert ocr_ppocr.activar() is False
    monkeypatch.delenv("MANGASCAN_OCR")
    assert ocr_ppocr.activar() is False


def test_modelo_ocr_acepta_ppocr_manga():
    from src.translator_engine import MODELOS_OCR_MIT, modelo_ocr
    assert modelo_ocr(" PPOCR_MANGA ") == "ppocr_manga"
    assert "ppocr_manga" not in MODELOS_OCR_MIT
