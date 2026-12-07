"""Equivalencia exacta de las piezas de src/render_texto.py (solo Pillow y numpy).

La comprobación de la función completa contra la de manga-image-translator (que
necesita cv2 y la librería) se hace en el NAS con tools/perfil_render.py.
"""
import glob
import random

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src import render_texto as rt

_FUENTES = (
    glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
    + glob.glob("C:/Windows/Fonts/arial.ttf")
    + glob.glob("/System/Library/Fonts/*.ttf")
)


@pytest.fixture(scope="module")
def ruta_fuente():
    if not _FUENTES:
        pytest.skip("no hay ninguna fuente TrueType en el sistema")
    return sorted(_FUENTES)[0]


def _merge_original(text, font, bbox_width, size_ratio=1.2):
    """Copia literal de text_render_pillow_eng.merge_seg_eng (con seg_eng = split)."""
    grouped = text.split(" ")
    lines = []
    current_line = ''
    text_max_width = max([font.getbbox(word)[2] - font.getbbox(word)[0] for word in grouped])
    max_width = max(bbox_width, text_max_width) * size_ratio
    for word in grouped:
        test_line = f"{current_line} {word}" if current_line else word
        width = font.getbbox(test_line)[2] - font.getbbox(test_line)[0]
        if width <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    return lines


_TEXTOS = [
    "HOLA, ¿QUÉ TAL ESTÁS HOY?",
    "NO PUEDO CREER QUE HAYAS HECHO ESO... ¡ES INCREÍBLE!",
    "A",
    "UNA FRASE MUY LARGA QUE TIENE QUE PARTIRSE EN VARIAS LÍNEAS PARA CABER EN EL GLOBO",
    "¡¡¡AAAAAAAAAAAAAAAAAAH!!!",
]


def test_fuente_cacheada_mide_igual(ruta_fuente):
    rt.vaciar_caches()
    for size in (8, 13, 24, 57, 120):
        ref = ImageFont.truetype(ruta_fuente, size)
        f = rt.fuente(ruta_fuente, size)
        assert f is rt.fuente(ruta_fuente, size)  # una sola apertura por tamaño
        assert f.size == ref.size and f.getmetrics() == ref.getmetrics()
        for _ in range(2):  # en frío y desde la caché
            for t in _TEXTOS + [w for t in _TEXTOS for w in t.split()]:
                assert f.getbbox(t) == ref.getbbox(t)
                assert f.getlength(t) == ref.getlength(t)
                assert f.getbbox(t, anchor="mm") == ref.getbbox(t, anchor="mm")
    # parámetros no hashables (p. ej. features=[...]): se calcula sin guardar
    cache = {}
    assert rt.FuenteMedidas._recordar(cache, ("HOLA", (), (("features", ["-kern"]),)), lambda: 42) == 42
    assert cache == {}


def test_merge_seg_eng_igual(ruta_fuente):
    for size in (12, 30, 64):
        ref = ImageFont.truetype(ruta_fuente, size)
        f = rt.fuente(ruta_fuente, size)
        for t in _TEXTOS:
            for ancho in (10, 80, 200, 600):
                assert rt.merge_seg_eng(t, f, ancho, seg_eng=lambda s: s.split(" ")) == _merge_original(t, ref, ancho)


def test_dibujar_con_fuente_cacheada_igual(ruta_fuente):
    """El texto dibujado con la fuente de la caché sale igual que con truetype."""
    for size in (16, 40):
        capas = []
        for font in (ImageFont.truetype(ruta_fuente, size), rt.fuente(ruta_fuente, size)):
            capa = Image.new("RGBA", (600, 300), (0, 0, 0, 0))
            d = ImageDraw.Draw(capa)
            texto = "HOLA, ¿QUÉ TAL?\nMUY BIEN"
            d.multiline_text((300, 150), texto, font=font, fill=(0, 0, 0), align="center", spacing=1, anchor="mm")
            capas.append((np.asarray(capa), d.textbbox((300, 150), texto, font=font, align="center", spacing=1, anchor="mm")))
        assert np.array_equal(capas[0][0], capas[1][0]) and capas[0][1] == capas[1][1]


def _capa_texto(rng, padding):
    font = ImageFont.load_default(size=rng.randint(10, 40))
    capa = Image.new("RGBA", (rng.randint(20, 160) + padding, rng.randint(20, 120) + padding), (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    d.multiline_text((capa.width // 2, capa.height // 2), "HOLA\nMUNDO", font=font,
                     fill=tuple(rng.randint(0, 255) for _ in range(3)), align="center", anchor="mm")
    if rng.random() < 0.3:
        capa = capa.rotate(rng.randint(-40, 40), expand=True, fillcolor=(0, 0, 0, 0))
    return capa


def test_pegar_capa_igual_que_paste_sobre_la_pagina():
    rng = random.Random(3)
    for _ in range(150):
        H, W = rng.randint(50, 300), rng.randint(50, 300)
        pagina = np.random.default_rng(rng.randint(0, 10**6)).integers(0, 256, (H, W, 3), dtype=np.uint8)
        ref = Image.fromarray(pagina.copy())
        nuestra = pagina.copy()
        for _ in range(rng.randint(1, 4)):  # capas que se solapan: importa el orden
            capa = _capa_texto(rng, rng.choice([0, 40, 120]))
            x = rng.randint(-capa.width, W)
            y = rng.randint(-capa.height, H)
            ref.paste(capa, (x, y), mask=capa)
            rt.pegar_capa(nuestra, capa, x, y)
        assert np.array_equal(np.asarray(ref), nuestra)


def test_pegar_capa_transparente_no_toca_nada():
    pagina = np.full((40, 40, 3), 7, dtype=np.uint8)
    rt.pegar_capa(pagina, Image.new("RGBA", (30, 30), (255, 0, 0, 0)), 5, 5)
    assert (pagina == 7).all()


def test_mascara_borde_igual_que_el_original():
    cv2 = pytest.importorskip("cv2")

    def original(capa, sw):  # widen_mask_opencv_round(np.array(capa).sum(axis=-1) > 0, sw)
        m = (np.array(capa).sum(axis=-1) > 0).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sw + 1, 2 * sw + 1))
        return cv2.dilate(m, iterations=1, kernel=k).astype(bool)

    rng = random.Random(5)
    for _ in range(80):
        capa = _capa_texto(rng, rng.choice([0, 4, 60, 200]))
        sw = rng.randint(1, 30)
        assert np.array_equal(rt.mascara_borde(capa, sw), original(capa, sw))
    vacia = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    assert not rt.mascara_borde(vacia, 3).any()


def test_desactivable(monkeypatch):
    monkeypatch.setenv("MANGASCAN_RENDER_RAPIDO", "0")
    assert not rt.activado()
    monkeypatch.setenv("MANGASCAN_RENDER_RAPIDO", "1")
    assert rt.activado()
    monkeypatch.delenv("MANGASCAN_RENDER_RAPIDO")
    assert rt.activado()


def _dump_image(img_pil, img, alpha_ch=None):
    """Copia literal de manga_translator.utils.generic.dump_image."""
    if alpha_ch is not None:
        if img.shape[2] != 4:
            img = np.concatenate([img.astype(np.uint8), np.array(alpha_ch).astype(np.uint8)[..., None]], axis=2)
    else:
        img = img.astype(np.uint8)
    result = img_pil.convert('RGBA').resize((img.shape[1], img.shape[0]))
    result.paste(Image.fromarray(img), mask=alpha_ch)
    return result


def test_imagen_resultado_mismos_pixeles_que_dump_image():
    from src.translator_engine import imagen_resultado

    rng = np.random.default_rng(1)
    pag = rng.integers(0, 256, (70, 50, 3), dtype=np.uint8)
    entrada = Image.fromarray(rng.integers(0, 256, (70, 50, 3), dtype=np.uint8))
    ref = _dump_image(entrada, pag)
    nuestra = imagen_resultado(entrada, pag, None, _dump_image)
    assert nuestra.mode == "RGB"
    assert np.array_equal(np.asarray(nuestra.convert("RGBA")), np.asarray(ref))
    # Con alfa real o con tamaños distintos se usa dump_image tal cual
    alfa = Image.fromarray(rng.integers(0, 256, (70, 50), dtype=np.uint8))
    assert np.array_equal(np.asarray(imagen_resultado(entrada, pag, alfa, _dump_image)),
                          np.asarray(_dump_image(entrada, pag, alfa)))
    pequena = entrada.resize((25, 35))
    assert imagen_resultado(pequena, pag, None, _dump_image).mode == "RGBA"
