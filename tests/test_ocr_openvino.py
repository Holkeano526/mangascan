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


def test_sin_modelos_no_parchea(monkeypatch, tmp_path):
    """Sin IR, activar() no toca Model48pxOCR (sigue el PyTorch de ocr_rapido)."""
    pytest.importorskip("openvino")
    mit = pytest.importorskip("manga_translator.ocr.model_48px")
    monkeypatch.setenv("MANGASCAN_OCR_DEVICE", "AUTO")
    monkeypatch.setattr(o, "_dir_modelos", lambda: tmp_path)
    carga = mit.Model48pxOCR._load
    assert o.activar() is False
    assert mit.Model48pxOCR._load is carga


def test_hilos_como_ocr_rapido(monkeypatch):
    """OpenVINO CPU usa los hilos del OCR de PyTorch (p. ej. uno menos al solapar)."""
    from src import ocr_rapido
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setattr(ocr_rapido, "_hilos", 0)
    assert o._hilos_cpu() == 4
    monkeypatch.setattr(ocr_rapido, "_hilos", 3)
    assert o._hilos_cpu() == 3


@pytest.mark.parametrize("valor, esperado", [
    (None, ("ocr48_enc", "ocr48_paso")),
    ("", ("ocr48_enc", "ocr48_paso")),
    ("ocr48_enc_int8m", ("ocr48_enc_int8m", "ocr48_paso")),
    ("ocr48_enc_int8m,ocr48_paso_w8", ("ocr48_enc_int8m", "ocr48_paso_w8")),
    (",ocr48_paso_w8", ("ocr48_enc", "ocr48_paso_w8")),
])
def test_modelos_ocr(monkeypatch, valor, esperado):
    if valor is None:
        monkeypatch.delenv("MANGASCAN_OCR_MODELOS", raising=False)
    else:
        monkeypatch.setenv("MANGASCAN_OCR_MODELOS", valor)
    assert o.modelos_ocr() == esperado


def test_sin_modelos_elegidos_no_parchea(monkeypatch, tmp_path):
    """Si MANGASCAN_OCR_MODELOS nombra un IR que no existe, sigue en PyTorch."""
    pytest.importorskip("openvino")
    mit = pytest.importorskip("manga_translator.ocr.model_48px")
    for n in ("ocr48_enc", "ocr48_paso"):
        for ext in ("xml", "bin"):
            (tmp_path / f"{n}.{ext}").write_text("")
    monkeypatch.setenv("MANGASCAN_OCR_DEVICE", "CPU")
    monkeypatch.setenv("MANGASCAN_OCR_MODELOS", "ocr48_enc_int8m,ocr48_paso")
    monkeypatch.setattr(o, "_dir_modelos", lambda: tmp_path)
    carga = mit.Model48pxOCR._load
    assert o.activar() is False
    assert mit.Model48pxOCR._load is carga
