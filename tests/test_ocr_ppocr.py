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


def test_ctc_detalle_da_la_prob_minima():
    chars = ["<blank>", "あ", "い", " "]
    m = _probs([3, 1, 0, 2, 3])
    m[3] = 0.0
    m[3, 2] = 0.4                  # la "い" sale con prob 0,4
    texto, media, minima = ocr_ppocr.decodificar_ctc_detalle(m, chars)
    assert texto == "あい"         # sin los espacios de los extremos
    assert minima == pytest.approx(0.4)
    assert media == pytest.approx(0.65)


class _Linea:
    def __init__(self, nombre):
        self.nombre, self.text, self.prob = nombre, "", 0.0


def test_separar_dudosas():
    lect = [(1, None, "あ", 0.95, 0.92), (2, None, "い", 0.9, 0.5), (3, None, "", 0.0, 0.0),
            (4, None, "배가좀 고파서", 0.99, 0.95), (5, None, "PODRÍA", 0.99, 0.95)]
    seguras, dudosas = ocr_ppocr.separar_dudosas(lect, 0.9)
    assert [x[0] for x in seguras] == [1, 5]
    assert [x[0] for x in dudosas] == [2, 3, 4]   # el coreano siempre al 48px


def test_separar_dudosas_texto_demasiado_corto():
    ancho4 = np.zeros((48, 192, 3), np.uint8)      # caben ~4 caracteres
    lect = [(1, ancho4, "…", 0.99, 0.99),           # se ha saltado glifos
            (2, ancho4, "それ", 0.99, 0.99),
            (3, np.zeros((48, 48, 3), np.uint8), "…", 0.99, 0.99)]
    seguras, dudosas = ocr_ppocr.separar_dudosas(lect, 0.9)
    assert [x[0] for x in seguras] == [2, 3]
    assert [x[0] for x in dudosas] == [1]


def test_mixto_relee_dudosas_con_48px(monkeypatch):
    import asyncio
    a, b, c, d = (_Linea(n) for n in "abcd")
    # En el orden del agrupado (_generate_text_direction), no en el de entrada
    lecturas = [(a, None, "猥談", 0.8, 0.31, "v"),      # dudosa -> 48px la corrige
                (b, None, "７時", 0.99, 0.98, "v"),     # segura -> PP-OCR
                (c, None, "ノハマ", 0.4, 0.2, "h"),     # dudosa -> el 48px la descarta
                (d, None, "それ", 0.99, 0.99, "h")]     # segura
    monkeypatch.setattr(ocr_ppocr, "_leer_lineas", lambda img, tl: lecturas)
    monkeypatch.setattr(ocr_ppocr, "colores", lambda r: ((0, 0, 0), (255, 255, 255)))
    monkeypatch.setattr(ocr_ppocr, "_forzar_direcciones", lambda: None)
    monkeypatch.delenv("MANGASCAN_OCR_MIXTO_UMBRAL", raising=False)
    pedidas, direcciones = [], {}

    async def leer_48px(lineas):
        pedidas.extend(lineas)
        direcciones.update(ocr_ppocr._direcciones)
        a.text, a.prob = "THE猥談", 0.86
        return [a]

    salida = asyncio.run(ocr_ppocr.reconocer_mixto(None, [d, c, b, a], leer_48px))
    assert pedidas == [a, c]
    assert direcciones == {id(a): "v", id(c): "h"}   # la dirección del grupo, no la suya
    assert ocr_ppocr._direcciones == {}
    assert salida == [a, b, d]                     # en el orden del agrupado, como el 48px
    assert [x.text for x in salida] == ["THE猥談", "７時", "それ"]


def test_umbral_mixto_configurable(monkeypatch):
    monkeypatch.setenv("MANGASCAN_OCR_MIXTO_UMBRAL", "0.8")
    assert ocr_ppocr.umbral_mixto() == 0.8
    monkeypatch.setenv("MANGASCAN_OCR_MIXTO_UMBRAL", "x")
    assert ocr_ppocr.umbral_mixto() == ocr_ppocr.UMBRAL_MIXTO


def test_modelo_ocr_acepta_ppocr_mixto():
    from src.translator_engine import modelo_ocr
    assert modelo_ocr("ppocr_mixto") == "ppocr_mixto"


def _con_hueco(chars, a, b, p_espacio):
    """[A, blanco, B] con el espacio a p_espacio en el fotograma del hueco."""
    m = _probs([chars.index(a), 0, chars.index(b)], clases=len(chars))
    m[1] = 0.0
    m[1, 0] = 1 - p_espacio
    m[1, len(chars) - 1] = p_espacio
    return m


def test_ctc_inserta_espacio_perdido_en_latino():
    chars = ["<blank>", "R", '"', "O", "あ", "い", " "]
    texto, media, minima = ocr_ppocr.decodificar_ctc_detalle(_con_hueco(chars, '"', "O", 0.11), chars)
    assert texto == '" O'
    assert minima == pytest.approx(0.9)            # el espacio insertado no cuenta
    texto, *_ = ocr_ppocr.decodificar_ctc_detalle(_con_hueco(chars, "R", "O", 0.05), chars)
    assert texto == "RO"                           # por debajo del umbral, nada


def test_ctc_no_inserta_espacios_en_japones():
    chars = ["<blank>", "あ", "い", " "]
    texto, *_ = ocr_ppocr.decodificar_ctc_detalle(_con_hueco(chars, "あ", "い", 0.4), chars)
    assert texto == "あい"
