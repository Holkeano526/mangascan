"""Umbral del corte de líneas sin salvación (ocr_decodificacion.log_corte), sin torch."""
import math

import pytest

from src import ocr_decodificacion as d


@pytest.mark.parametrize("umbral", [None, 0, 0.0, -1])
def test_sin_umbral_no_hay_corte(umbral):
    assert d.log_corte(umbral) is None


def test_corte_con_holgura(monkeypatch):
    monkeypatch.delenv("MANGASCAN_OCR_CORTE", raising=False)
    c = d.log_corte(0.2)
    assert c == pytest.approx(math.log(0.2) - d.HOLGURA_CORTE)
    assert math.exp(c) < 0.2


@pytest.mark.parametrize("valor, activo", [(None, True), ("1", True), ("0", False), ("no", False), ("off", False)])
def test_corte_env(monkeypatch, valor, activo):
    if valor is None:
        monkeypatch.delenv("MANGASCAN_OCR_CORTE", raising=False)
    else:
        monkeypatch.setenv("MANGASCAN_OCR_CORTE", valor)
    assert d.corte_env() is activo
    assert (d.log_corte(0.2) is not None) is activo
