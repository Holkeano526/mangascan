"""Heurística del inpainting por bloques (src/inpaint_rapido.py), sin modelos."""
import numpy as np
import pytest

from src import inpaint_rapido as ir

H, W = 600, 400


def _pagina(fondo=(255, 255, 255)):
    return np.full((H, W, 3), fondo, dtype=np.uint8)


def _texto(img, caja, color=(0, 0, 0)):
    """Pinta "letras" (barras) en la caja y devuelve la máscara que las cubre (dilatada 3 px)."""
    x0, y0, x1, y1 = caja
    m = np.zeros((H, W), dtype=np.uint8)
    for y in range(y0, y1, 12):
        img[y:y + 6, x0:x1] = color
        m[max(0, y - 3):y + 9, max(0, x0 - 3):x1 + 3] = 255
    return m


def test_dilatar_igual_que_cuadrado():
    m = np.zeros((20, 30), dtype=bool)
    m[5, 7] = m[15, 25] = True
    d = ir.dilatar(m, 2)
    esperado = np.zeros_like(m)
    esperado[3:8, 5:10] = True
    esperado[13:18, 23:28] = True
    assert (d == esperado).all()
    # en los bordes no se sale
    b = np.zeros((5, 5), dtype=bool)
    b[0, 0] = True
    assert ir.dilatar(b, 1).sum() == 4


def test_globo_blanco_es_liso_y_se_rellena_de_blanco():
    img = _pagina()
    m = _texto(img, (100, 100, 200, 160))
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert (plan.bloques, plan.lisos) == (1, 1)
    assert not plan.modelo.any()
    out = ir.aplicar_rellenos(img, plan)
    assert (out == 255).all()  # sin restos de texto


def test_ruido_jpeg_leve_sigue_siendo_liso():
    rng = np.random.default_rng(0)
    img = np.clip(245 + rng.normal(0, 2, (H, W, 3)), 0, 255).astype(np.uint8)
    m = _texto(img, (100, 100, 200, 160))
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert plan.lisos == 1
    c = plan.rellenos[0].color
    assert all(abs(v - 245) <= 2 for v in c)


def test_texto_blanco_sobre_negro_se_rellena_de_negro():
    img = _pagina((0, 0, 0))
    m = _texto(img, (100, 100, 200, 160), color=(255, 255, 255))
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert plan.lisos == 1
    assert (ir.aplicar_rellenos(img, plan) == 0).all()


def test_globo_de_color_plano():
    img = _pagina((250, 220, 230))
    m = _texto(img, (100, 100, 200, 160))
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert plan.lisos == 1
    assert plan.rellenos[0].color == (250, 220, 230)


def test_trama_va_al_modelo():
    img = _pagina()
    img[::4, ::4] = 0  # trama de puntos
    m = _texto(img, (100, 100, 200, 160))
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert plan.lisos == 0
    assert plan.modelo[m >= 127].all()


def test_degradado_va_al_modelo():
    g = np.linspace(120, 250, W).astype(np.uint8)
    img = np.repeat(np.repeat(g[None, :, None], H, axis=0), 3, axis=2).copy()
    m = _texto(img, (100, 100, 300, 160))
    plan = ir.planificar(img, m, [(100, 100, 300, 160)])
    assert plan.lisos == 0


def test_borde_del_globo_que_la_mascara_pisa_se_conserva():
    img = _pagina()
    m = _texto(img, (100, 100, 190, 160))
    m[97:157, 190:204] = 255  # la máscara se alarga hasta pisar el borde
    img[60:220, 200:203] = 0  # borde del globo, sigue lejos fuera de la máscara
    plan = ir.planificar(img, m, [(100, 100, 190, 160)])
    assert plan.lisos == 1
    out = ir.aplicar_rellenos(img, plan)
    assert (out[60:220, 200:203] == 0).all()        # el borde sigue entero
    assert (out[90:170, 90:199] == 255).all()       # el texto se fue


def test_linea_que_entra_en_el_texto_va_al_modelo():
    img = _pagina()
    m = _texto(img, (100, 100, 200, 160))
    img[60:220, 150:153] = 0  # línea del dibujo que cruza el bloque por el medio
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert plan.lisos == 0 and plan.fondos[0].motivo == "línea dentro del texto"


def test_reconstruir_igual_con_y_sin_opencv(monkeypatch):
    rng = np.random.default_rng(3)
    region = rng.random((60, 80)) < 0.45
    semillas = np.zeros_like(region)
    semillas[::17, ::13] = True
    a = ir.reconstruir(semillas, region)
    monkeypatch.setattr(ir, "_cv2", None)
    b = ir.reconstruir(semillas, region)
    assert (a == b).all()
    assert a[semillas & region].all() and not a[~region].any()


def test_distinto_igual_que_la_definicion(monkeypatch):
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (40, 30, 3), dtype=np.uint8)
    for color, tol in (((250, 250, 250), 16), ((3, 128, 200), 16.5), ((0, 0, 0), 0)):
        ref = (np.abs(img.astype(int) - np.array(color)) > tol).any(axis=2)
        assert (ir.distinto(img, color, tol) == ref).all()
        monkeypatch.setattr(ir, "_cv2", None)
        assert (ir.distinto(img, color, tol) == ref).all()
        monkeypatch.undo()


def test_dilatar_igual_con_y_sin_opencv(monkeypatch):
    rng = np.random.default_rng(4)
    m = rng.random((50, 70)) < 0.03
    a = [ir.dilatar(m, r) for r in (1, 2, 5)]
    monkeypatch.setattr(ir, "_cv2", None)
    b = [ir.dilatar(m, r) for r in (1, 2, 5)]
    for x, y in zip(a, b):
        assert (x == y).all()


def test_resto_de_texto_sin_cubrir_va_al_modelo():
    img = _pagina()
    m = _texto(img, (100, 100, 200, 160))
    img[158:161, 120:180] = 0  # trazo que la máscara no cubre, pegado a ella (el modelo lo difumina)
    plan = ir.planificar(img, m, [(100, 100, 200, 160)])
    assert plan.lisos == 0


def test_texto_sobre_dibujo_fuera_de_globo():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    m = _texto(img, (50, 300, 150, 360))
    plan = ir.planificar(img, m, [(50, 300, 150, 360)])
    assert plan.lisos == 0


def test_varios_bloques_y_mascara_sin_bloque():
    img = _pagina()
    img[400:, :] = np.random.default_rng(2).integers(0, 256, (H - 400, W, 3), dtype=np.uint8)
    m1 = _texto(img, (50, 50, 150, 100))           # globo blanco
    m2 = _texto(img, (50, 450, 150, 500))          # sobre dibujo
    m3 = _texto(img, (250, 250, 300, 280))         # sin bloque (no se leyó)
    m = np.maximum(np.maximum(m1, m2), m3)
    plan = ir.planificar(img, m, [(50, 50, 150, 100), (50, 450, 150, 500)])
    assert (plan.bloques, plan.lisos) == (2, 1)
    assert plan.modelo[m2 >= 127].all() and plan.modelo[m3 >= 127].all()
    assert not plan.modelo[m1 >= 127].any()
    # todo píxel de máscara queda cubierto: relleno o modelo
    cubierto = plan.modelo | plan.mascara_rellenos(m.shape)
    assert cubierto[m >= 127].all()


def test_bloque_sin_mascara_no_cuenta():
    img = _pagina()
    m = np.zeros((H, W), dtype=np.uint8)
    plan = ir.planificar(img, m, [(10, 10, 50, 50)])
    assert plan.bloques == 0 and not plan.modelo.any()


def test_anillo_pequeno_no_decide():
    img = _pagina()[:20, :20]
    m = np.ones((20, 20), dtype=bool)
    m[0, :5] = False  # casi todo es máscara: no queda fondo que mirar
    f = ir.analizar_bloque(img, m, m.copy(), 2, ir.Umbrales())
    assert not f.liso and f.motivo == "anillo pequeño"


def test_umbrales_de_entorno(monkeypatch):
    monkeypatch.setenv("MANGASCAN_INPAINT_TOL", "30")
    monkeypatch.setenv("MANGASCAN_INPAINT_STD", "x")  # inválido: valor por defecto
    u = ir.Umbrales.de_entorno()
    assert u.tol == 30 and u.std == ir.Umbrales.std


@pytest.mark.parametrize("valor,esperado", [("1", True), ("0", False), ("", False), ("on", True)])
def test_activo(monkeypatch, valor, esperado):
    monkeypatch.setenv("MANGASCAN_INPAINT_BLOQUES", valor)
    assert ir.activo() is esperado


def test_teselas_lados_fijos_dentro_y_agrupadas():
    ts = ir.teselas([(100, 100, 140, 120), (150, 105, 190, 125), (600, 700, 640, 720)], 1024, 732)
    assert len(ts) == 2  # las dos primeras caben juntas en un recorte
    for (x0, y0, x1, y1), cajas in ts:
        assert 0 <= x0 < x1 <= 732 and 0 <= y0 < y1 <= 1024
        assert (x1 - x0) in ir.LADOS and (y1 - y0) in ir.LADOS
        for a0, b0, a1, b1 in cajas:  # cada caja dentro de su recorte
            assert x0 <= a0 and y0 <= b0 and a1 <= x1 and b1 <= y1
    assert sorted(len(c) for _, c in ts) == [1, 2]


def test_teselas_caja_grande_o_pagina_pequena():
    assert ir.teselas([(0, 0, 400, 100)], 1024, 732) is None   # no cabe en 512 px
    assert ir.teselas([(10, 10, 50, 50)], 200, 200) is None    # página menor que un recorte
    (t, _), = ir.teselas([(700, 1000, 730, 1020)], 1024, 732)  # pegada a la esquina
    assert t == (476, 768, 732, 1024)


def test_cajas_componentes_separa_grupos():
    m = np.zeros((200, 200), dtype=bool)
    m[10:20, 10:30] = True
    m[10:20, 150:170] = True
    m[150:160, 10:30] = True
    cajas = sorted(ir._cajas_componentes(m, 2))
    assert len(cajas) == 3
    assert cajas[0] == (8, 8, 32, 22)


def test_resumen():
    assert ir.resumen() is None or "bloques" in ir.resumen()
