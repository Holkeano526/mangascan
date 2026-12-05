"""Selección de dispositivo y retroceso del OCR en OpenVINO (sin modelos ML)."""
import pytest

from src import ocr_openvino as o


@pytest.mark.parametrize("valor, esperado", [
    (None, "AUTO"), ("auto", "AUTO"), ("GPU", "GPU"), ("cpu", "CPU"),
    ("TORCH", "TORCH"), ("off", "TORCH"), ("0", "TORCH"), ("raro", "AUTO"),
])
def test_modo(monkeypatch, valor, esperado):
    if valor is None:
        monkeypatch.delenv("MANGASCAN_OCR_DEVICE", raising=False)
    else:
        monkeypatch.setenv("MANGASCAN_OCR_DEVICE", valor)
    assert o.modo() == esperado


def test_torch_no_activa_nada(monkeypatch):
    monkeypatch.setenv("MANGASCAN_OCR_DEVICE", "TORCH")
    assert o._crear_red() is None
    assert o.activar() is False


def test_retroceso_si_faltan_modelos(monkeypatch, tmp_path):
    """Sin IR en la carpeta: ni GPU ni CPU compilan y se queda en PyTorch."""
    pytest.importorskip("openvino")
    monkeypatch.setenv("MANGASCAN_OCR_DEVICE", "CPU")
    monkeypatch.setattr(o, "_dir_modelos", lambda: tmp_path)
    import openvino as ov
    monkeypatch.setattr("src.aceleracion.core", lambda: ov.Core())
    assert o._crear_red() is None
