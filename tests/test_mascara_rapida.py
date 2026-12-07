"""Tests del refinado de máscara rápido (src/mascara_rapida.py).

Las partes con numpy puro corren siempre (CI). Las que necesitan OpenCV, shapely o
manga-image-translator se saltan si no están (corren dentro de la imagen del NAS).
"""
import numpy as np
import pytest

from src import mascara_rapida as mr


@pytest.mark.parametrize("inicio,fin,total", [
    (0, 10, 20), (5, 30, 20), (19, 25, 20), (25, 30, 20), (3, -2, 20), (3, 2, 20), (0, 0, 20),
    (2**31 - 1, 2**31 + 5, 20),
])
def test_tramo_igual_que_slicing(inicio, fin, total):
    a = np.arange(total)
    i, j = mr.tramo(inicio, fin, total)
    assert list(a[inicio:fin]) == list(a[i:j])


def test_con_margen_no_se_sale():
    assert mr.con_margen(3, 10, 100, 8) == (0, 18)
    assert mr.con_margen(50, 98, 100, 8) == (42, 100)
    assert mr.con_margen(20, 30, 100, 8) == (12, 38)


def test_cajas_se_tocan_igual_que_fuerza_bruta():
    rng = np.random.default_rng(0)
    cajas = rng.integers(0, 100, size=(60, 2))
    cajas = np.concatenate([cajas, cajas + rng.integers(0, 20, size=(60, 2))], 1)
    lim = rng.uniform(0, 100, size=(15, 2))
    lim = np.concatenate([lim, lim + rng.uniform(0, 30, size=(15, 2))], 1)
    lim[0] = [cajas[0, 2], cajas[0, 3], cajas[0, 2] + 5, cajas[0, 3] + 5]  # solo tocan una esquina
    t = mr.cajas_se_tocan(cajas, lim)
    for i, c in enumerate(cajas):
        for j, p in enumerate(lim):
            esperado = not (p[0] > c[2] or p[2] < c[0] or p[1] > c[3] or p[3] < c[1])
            assert t[i, j] == esperado
    assert t[0, 0]


def test_activo_por_variable(monkeypatch):
    monkeypatch.delenv("MANGASCAN_MASCARA_RAPIDA", raising=False)
    assert mr.activo()
    monkeypatch.setenv("MANGASCAN_MASCARA_RAPIDA", "0")
    assert not mr.activo()


class _Cv2Falso:
    """Filtro con el mismo alcance que el bilateral (radio d // 2) y borde reflejado
    como OpenCV (BORDER_REFLECT_101): basta para comprobar los recortes sin OpenCV."""

    @staticmethod
    def bilateralFilter(img, d, sc, ss):
        r = d // 2
        p = np.pad(img.astype(np.int64), ((r, r), (r, r), (0, 0)), mode="reflect")
        v = np.lib.stride_tricks.sliding_window_view(p, (d, d), axis=(0, 1))
        pesos = np.arange(d * d).reshape(d, d) % 7 + 1  # pesos distintos por posición
        return (v * pesos).sum(axis=(-2, -1)) % 251


def test_agrupar_rectangulos():
    # dos que se solapan mucho (se agrupan), uno lejos (solo)
    g = mr.agrupar_rectangulos([(0, 50, 0, 20), (0, 50, 10, 30), (200, 220, 200, 220)])
    assert g[0] == g[1] and g[2] != g[0]
    # dos que apenas se tocan en diagonal: la caja común cuesta más, no se agrupan
    g = mr.agrupar_rectangulos([(0, 10, 0, 10), (9, 19, 9, 19)])
    assert g[0] != g[1]


def test_zonas_igual_que_pagina_entera_sin_opencv():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, size=(90, 70, 3), dtype=np.uint8)
    cv2 = _Cv2Falso()
    lleno = cv2.bilateralFilter(img, 17, 80, 80)
    zonas = [((0, 10), (0, 7)), ((5, 40), (3, 30)), ((20, 45), (20, 40)), ((80, 90), (60, 70)),
             ((44, 46), (35, 69)), ((30, 31), (0, 70))]
    b = mr.BilateralPorZonas(img, zonas, cv2)
    assert len(set(b.grupo)) < len(zonas)  # alguna se filtra junta
    for i, (ys, xs) in enumerate(zonas):
        assert np.array_equal(b.zona(i), lleno[ys[0]:ys[1], xs[0]:xs[1]])


def test_bilateral_recorte_igual_que_pagina_entera():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(120, 90, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)  # bordes y zonas lisas, como una página
    lleno = cv2.bilateralFilter(img, 17, 80, 80)
    for ys, xs in [((0, 120), (0, 90)), ((0, 10), (0, 7)), ((40, 60), (30, 50)), ((110, 120), (85, 90)),
                   ((5, 6), (80, 90)), ((7, 9), (8, 9))]:
        r = mr.bilateral_recorte(img, ys, xs, cv2)
        assert np.array_equal(r, lleno[ys[0]:ys[1], xs[0]:xs[1]])
    zonas = [((10, 60), (10, 30)), ((15, 70), (25, 50)), ((0, 120), (80, 90)), ((100, 104), (0, 90))]
    b = mr.BilateralPorZonas(img, zonas, cv2)
    for i, (ys, xs) in enumerate(zonas):
        assert np.array_equal(b.zona(i), lleno[ys[0]:ys[1], xs[0]:xs[1]])


def test_complete_mask_rapido_igual_que_original():
    """Página sintética con trazos y líneas: misma máscara que el original."""
    pytest.importorskip("cv2")
    pytest.importorskip("shapely")
    tmu = pytest.importorskip("manga_translator.mask_refinement.text_mask_utils")
    import cv2
    from manga_translator.utils import Quadrilateral

    rng = np.random.default_rng(2)
    H, W = 400, 300
    img = np.full((H, W, 3), 240, np.uint8)
    img[200:, :] = rng.integers(0, 256, size=(200, W, 3), dtype=np.uint8)  # mitad con trama
    mask = np.zeros((H, W), np.uint8)
    lineas = []
    for k, (x, y) in enumerate([(20, 20), (150, 40), (40, 230), (180, 300), (100, 120)]):
        w, h = 30, 140 if k % 2 == 0 else 90
        for t in range(6):  # "caracteres": trazos sueltos dentro de la línea
            yy = y + 5 + t * (h // 7)
            cv2.rectangle(img, (x + 8, yy), (x + 22, yy + 8), (10, 10, 10), -1)
            cv2.rectangle(mask, (x + 7, yy - 1), (x + 23, yy + 9), 255, -1)
        lineas.append(Quadrilateral(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), "", 0))
    cv2.circle(mask, (250, 380), 6, 255, -1)  # trazo lejos de todo
    cv2.rectangle(mask, (52, 60), (56, 64), 255, -1)  # trazo pequeño al lado de una línea

    a = tmu.complete_mask(img.copy(), mask.copy(), lineas, dilation_offset=20, kernel_size=3)
    b = mr.complete_mask_rapido(img.copy(), mask.copy(), lineas, dilation_offset=20, kernel_size=3)
    assert a is not None and np.array_equal(a, b)
