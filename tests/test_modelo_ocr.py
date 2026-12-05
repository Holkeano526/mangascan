"""Tests de la elección del modelo de OCR (MANGASCAN_OCR)."""
import pytest

from src.translator_engine import MODELOS_OCR, OCR_POR_DEFECTO, modelo_ocr


def test_por_defecto_es_48px():
    assert OCR_POR_DEFECTO == "48px"
    assert modelo_ocr("") == "48px"


@pytest.mark.parametrize("valor", MODELOS_OCR)
def test_valores_validos(valor):
    assert modelo_ocr(valor) == valor


def test_ignora_mayusculas_y_espacios():
    assert modelo_ocr("  MOCR ") == "mocr"


def test_valor_desconocido_usa_defecto():
    assert modelo_ocr("tesseract") == OCR_POR_DEFECTO


def test_lee_variable_de_entorno(monkeypatch):
    monkeypatch.setenv("MANGASCAN_OCR", "32px")
    assert modelo_ocr() == "32px"
    monkeypatch.delenv("MANGASCAN_OCR")
    assert modelo_ocr() == OCR_POR_DEFECTO
