"""
Refinado de la máscara de texto (`complete_mask` de manga-image-translator) más rápido.

`complete_mask` (manga_translator/mask_refinement/text_mask_utils.py) decide qué
trazos de la máscara del detector pertenecen a cada línea de texto y luego afina la
máscara de cada línea con un CRF denso. Perfilado en el NAS (py-spy, tomo de 24
páginas), su tiempo se repartía así:

- ~28 %: `cv2.bilateralFilter(img, 17, 80, 80)` sobre la página ENTERA, aunque
  luego solo se leen los recortes de las líneas de texto.
- ~36 %: el bucle componente × línea con shapely (intersección, área, centroide,
  distancia), uno a uno en Python, para cada uno de los cientos de trazos.
- ~18 %: el CRF (pydensecrf), que ya iba por recorte de línea.

Este parche da EXACTAMENTE la misma máscara (se comprueba bit a bit con
`tools/bench_mascara.py`):

1. El filtro bilateral se aplica solo al recorte de cada línea más un margen igual
   al radio del filtro (17 // 2 = 8 px). Con imágenes uint8 cada píxel de salida
   depende solo de los píxeles a ≤ 8 px (pesos de color por tabla fija, sin
   estadísticas globales), y en los bordes de la página el recorte coincide con el
   borde y se refleja igual. Mismo valor en cada píxel usado. Los recortes que se
   solapan (líneas de un mismo globo) se filtran juntos cuando eso ahorra área.
2. Las intersecciones se calculan solo para los pares (trazo, línea) cuyas cajas se
   tocan; para el resto el área de intersección es 0, igual que daría GEOS. Las
   operaciones restantes se hacen con las funciones vectorizadas de shapely 2 (las
   mismas llamadas a GEOS, con los mismos argumentos y en el mismo orden), y las
   distancias solo para los trazos que las usan.
3. El CRF, las dilataciones y la combinación final son el código original.

Si falta algo (otra versión de la librería, imagen que no es uint8, líneas sin
área) se usa la función original. `MANGASCAN_MASCARA_RAPIDA=0` desactiva el parche.
"""
from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

_aplicado = False

# Parámetros del filtro bilateral de complete_mask (no cambian)
_BIL_D, _BIL_SC, _BIL_SS = 17, 80, 80
_BIL_RADIO = _BIL_D // 2


def activo() -> bool:
    return os.environ.get("MANGASCAN_MASCARA_RAPIDA", "1").strip().lower() not in ("0", "no", "false", "off")


def tramo(inicio, fin, total: int) -> tuple[int, int]:
    """Índices reales [a, b) que toma `arr[inicio:fin]` en un eje de tamaño `total`
    (mismas reglas que el slicing de Python, incluidos negativos y vacíos). `fin` se
    pasa ya calculado con los mismos tipos que en el slicing original."""
    a, b, _ = slice(int(inicio), int(fin)).indices(total)
    return a, max(a, b)


def con_margen(a: int, b: int, total: int, margen: int) -> tuple[int, int]:
    """Amplía [a, b) en `margen` por cada lado sin salirse de [0, total)."""
    return max(a - margen, 0), min(b + margen, total)


def filtro_bilateral(recorte: np.ndarray, cv2) -> np.ndarray:
    """El filtro de complete_mask (aparte para poder cronometrarlo)."""
    return cv2.bilateralFilter(np.ascontiguousarray(recorte), _BIL_D, _BIL_SC, _BIL_SS)


def agrupar_rectangulos(rects: list[tuple[int, int, int, int]]) -> list[int]:
    """Agrupa rectángulos [y0, y1, x0, x1) cuando filtrar su caja común cuesta menos
    área que filtrarlos por separado. Devuelve el grupo de cada rectángulo."""
    grupos = {i: list(r) for i, r in enumerate(rects)}
    padre = list(range(len(rects)))
    area = lambda r: (r[1] - r[0]) * (r[3] - r[2])
    cambiado = True
    while cambiado:
        cambiado = False
        claves = sorted(grupos)
        for ia, a in enumerate(claves):
            if a not in grupos:
                continue
            for b in claves[ia + 1:]:
                if b not in grupos:
                    continue
                ra, rb = grupos[a], grupos[b]
                u = [min(ra[0], rb[0]), max(ra[1], rb[1]), min(ra[2], rb[2]), max(ra[3], rb[3])]
                if area(u) <= area(ra) + area(rb):
                    grupos[a] = u
                    del grupos[b]
                    padre[b] = a
                    cambiado = True

    def raiz(i):
        while padre[i] != i:
            i = padre[i]
        return i
    return [raiz(i) for i in range(len(rects))]


class BilateralPorZonas:
    """`cv2.bilateralFilter(img, 17, 80, 80)` leído solo en unas zonas [y0, y1) × [x0, x1).

    Cada zona se filtra con un margen igual al radio del filtro (o hasta el borde de la
    página), así cada píxel de la zona sale con el mismo valor que filtrando la página
    entera. Las zonas que se solapan se filtran juntas (una vez) si eso ahorra área.
    """

    def __init__(self, img: np.ndarray, zonas: list[tuple[tuple[int, int], tuple[int, int]]], cv2):
        self.img, self.cv2 = img, cv2
        H, W = img.shape[:2]
        self.zonas = zonas
        rects = [con_margen(ys[0], ys[1], H, _BIL_RADIO) + con_margen(xs[0], xs[1], W, _BIL_RADIO) for ys, xs in zonas]
        self.grupo = agrupar_rectangulos(rects)
        self.caja = {}
        for i, g in enumerate(self.grupo):
            r = rects[i]
            c = self.caja.get(g)
            self.caja[g] = r if c is None else (min(c[0], r[0]), max(c[1], r[1]), min(c[2], r[2]), max(c[3], r[3]))
        self.filtrado = {}

    def zona(self, i: int) -> np.ndarray:
        g = self.grupo[i]
        a0, _, b0, _ = c = self.caja[g]
        if g not in self.filtrado:
            self.filtrado[g] = filtro_bilateral(self.img[c[0]:c[1], c[2]:c[3]], self.cv2)
        (y0, y1), (x0, x1) = self.zonas[i]
        return np.ascontiguousarray(self.filtrado[g][y0 - a0:y1 - a0, x0 - b0:x1 - b0])


def bilateral_recorte(img: np.ndarray, ys: tuple[int, int], xs: tuple[int, int], cv2=None) -> np.ndarray:
    """`cv2.bilateralFilter(img, 17, 80, 80)[ys, xs]` filtrando solo lo necesario."""
    if cv2 is None:
        import cv2
    return BilateralPorZonas(img, [(ys, xs)], cv2).zona(0)


def cajas_se_tocan(cajas_cc: np.ndarray, limites_poly: np.ndarray) -> np.ndarray:
    """Matriz (L, M) True donde la caja del trazo [x0, y0, x1, y1] y la caja
    envolvente del polígono [minx, miny, maxx, maxy] se tocan (bordes incluidos).
    Donde es False la intersección de los polígonos es vacía (área 0)."""
    c = cajas_cc[:, None, :].astype(np.float64)
    p = limites_poly[None, :, :]
    return (p[..., 0] <= c[..., 2]) & (p[..., 2] >= c[..., 0]) & (p[..., 1] <= c[..., 3]) & (p[..., 3] >= c[..., 1])


def complete_mask_rapido(img, mask, textlines, keep_threshold=1e-2, dilation_offset=0, kernel_size=3):
    """Mismo resultado que text_mask_utils.complete_mask (ver docstring del módulo)."""
    import cv2
    import shapely
    from manga_translator.mask_refinement import text_mask_utils as tmu

    M = len(textlines)
    if M == 0 or img.dtype != np.uint8:
        return tmu.complete_mask(img, mask, textlines, keep_threshold, dilation_offset, kernel_size)
    pts = np.array([np.asarray(t.pts) for t in textlines], dtype=np.float64)
    if pts.shape[1:] != (4, 2):
        return tmu.complete_mask(img, mask, textlines, keep_threshold, dilation_offset, kernel_size)
    polys = shapely.polygons(pts)
    areas_poly = shapely.area(polys)
    if not np.all(areas_poly > 0):  # el original dividiría por cero: que haga lo suyo
        return tmu.complete_mask(img, mask, textlines, keep_threshold, dilation_offset, kernel_size)

    for t in textlines:
        x, y, w, h = t.aabb.xywh
        cv2.rectangle(mask, (x, y), (x + w, y + h), (0), 1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    textline_ccs = [np.zeros_like(mask) for _ in range(M)]
    iinfo = np.iinfo(labels.dtype)
    textline_rects = np.full(shape=(M, 4), fill_value=[iinfo.max, iinfo.max, iinfo.min, iinfo.min], dtype=labels.dtype)

    # Trazos con área > 9, en el mismo orden que el bucle original
    sel = np.nonzero(stats[1:, cv2.CC_STAT_AREA] > 9)[0] + 1
    L = len(sel)
    valid = False
    if L:
        x1s = stats[sel, cv2.CC_STAT_LEFT].astype(np.int64)
        y1s = stats[sel, cv2.CC_STAT_TOP].astype(np.int64)
        w1s = stats[sel, cv2.CC_STAT_WIDTH].astype(np.int64)
        h1s = stats[sel, cv2.CC_STAT_HEIGHT].astype(np.int64)
        # Mismos vértices y en el mismo orden que el original
        cc_pts = np.stack([
            np.stack([x1s, y1s], 1), np.stack([x1s + w1s, y1s], 1),
            np.stack([x1s + w1s, y1s + h1s], 1), np.stack([x1s, y1s + h1s], 1),
        ], 1).astype(np.float64)
        cc_polys = shapely.polygons(cc_pts)
        cajas = np.stack([x1s, y1s, x1s + w1s, y1s + h1s], 1)
        toca = cajas_se_tocan(cajas, shapely.bounds(polys))
        inter = np.zeros((L, M), dtype=np.float64)
        ii, jj = np.nonzero(toca)
        if ii.size:
            inter[ii, jj] = shapely.area(shapely.intersection(polys[jj], cc_polys[ii]))
        # ratio_mat del original: float32, cada valor calculado en float64
        area1 = stats[sel, cv2.CC_STAT_AREA]
        ratios = (inter / np.minimum(area1.astype(np.float64)[:, None], areas_poly[None, :])).astype(np.float32)

        for k in range(L):
            label = int(sel[k])
            x1, y1, w1, h1 = (stats[label, cv2.CC_STAT_LEFT], stats[label, cv2.CC_STAT_TOP],
                              stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT])
            area1k = stats[label, cv2.CC_STAT_AREA]
            fila = ratios[k]
            avg = np.argmax(fila)
            area2 = areas_poly[avg]
            if area1k >= area2:
                continue
            if fila[avg] <= keep_threshold:
                cen = shapely.centroid(cc_polys[k])
                dist = shapely.distance(polys, cen).astype(np.float32)
                avg = np.argmin(dist)
                unit = max(min([textlines[avg].font_size, w1, h1]), 10)
                if dist[avg] >= 0.5 * unit:
                    continue
            textline_ccs[avg][y1:y1 + h1, x1:x1 + w1][labels[y1:y1 + h1, x1:x1 + w1] == label] = 255
            textline_rects[avg, 0] = min(textline_rects[avg, 0], x1)
            textline_rects[avg, 1] = min(textline_rects[avg, 1], y1)
            textline_rects[avg, 2] = max(textline_rects[avg, 2], x1 + w1)
            textline_rects[avg, 3] = max(textline_rects[avg, 3], y1 + h1)
            valid = True

    if not valid:
        return None

    textline_rects[:, 2] -= textline_rects[:, 0]
    textline_rects[:, 3] -= textline_rects[:, 1]

    final_mask = np.zeros_like(mask)
    H, W = img.shape[0], img.shape[1]
    # 1.ª pasada: rectángulo de cada línea (como el original) y zonas a filtrar
    trabajo = []
    for i in range(M):
        x1, y1, w1, h1 = textline_rects[i]
        text_size = min(w1, h1, textlines[i].font_size)
        x1, y1, w1, h1 = tmu.extend_rect(x1, y1, w1, h1, W, H, int(text_size * 0.1))
        dilate_size = max((int((text_size + dilation_offset) * 0.3) // 2) * 2 + 1, 3)
        ys, xs = tramo(y1, y1 + h1, H), tramo(x1, x1 + w1, W)
        if ys[0] == ys[1] or xs[0] == xs[1]:  # cc_region.size == 0 en el original
            continue
        trabajo.append((i, x1, y1, w1, h1, dilate_size, ys, xs))
    bil = BilateralPorZonas(img, [(t[6], t[7]) for t in trabajo], cv2)
    # 2.ª pasada: CRF, dilatación y combinación, igual que el original
    for k, (i, x1, y1, w1, h1, dilate_size, ys, xs) in enumerate(trabajo):
        cc = textline_ccs[i]
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        cc_region = np.ascontiguousarray(cc[y1: y1 + h1, x1: x1 + w1])
        img_region = bil.zona(k)
        cc_region = tmu.refine_mask(img_region, cc_region)
        cc[y1: y1 + h1, x1: x1 + w1] = cc_region
        x2, y2, w2, h2 = tmu.extend_rect(x1, y1, w1, h1, W, H, -(-dilate_size // 2))
        cc[y2:y2 + h2, x2:x2 + w2] = cv2.dilate(cc[y2:y2 + h2, x2:x2 + w2], kern)
        final_mask[y2:y2 + h2, x2:x2 + w2] = cv2.bitwise_or(final_mask[y2:y2 + h2, x2:x2 + w2], cc[y2:y2 + h2, x2:x2 + w2])
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(final_mask, kern)


def aplicar() -> None:
    """Sustituye complete_mask en el módulo que la usa (dispatch). Idempotente."""
    global _aplicado
    if _aplicado or not activo():
        return
    try:
        import shapely  # noqa: F401  (shapely 2: funciones vectorizadas)
        if not hasattr(shapely, "polygons"):
            raise ImportError("shapely < 2")
        import manga_translator.mask_refinement as mr
        from manga_translator.mask_refinement import text_mask_utils as tmu
        for nombre in ("complete_mask", "refine_mask", "extend_rect"):
            if not hasattr(tmu, nombre):
                raise AttributeError(f"{nombre} no existe")
        if not hasattr(mr, "complete_mask"):
            raise AttributeError("mask_refinement.complete_mask no existe")
        mr.complete_mask_original = mr.complete_mask
        mr.complete_mask = complete_mask_rapido
        _aplicado = True
        logger.info("Máscara: refinado rápido (mismo resultado)")
    except Exception as e:
        logger.warning(f"Máscara rápida no aplicada ({e}); se usa el código original")
