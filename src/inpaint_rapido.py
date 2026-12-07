"""
Inpainting por bloques: rellena de un color los globos lisos y pasa el modelo solo
donde hace falta.

manga-image-translator borra el texto pasando el modelo AOT por la página entera
(reducida a 1024 px de lado largo), aunque casi todo el texto esté sobre el fondo
blanco de un globo. Aquí, para cada bloque de texto (`ctx.text_regions`):

1. Se toman los píxeles de la máscara que caen en su caja y un **anillo** de fondo
   alrededor de ellos (la máscara dilatada unos píxeles, sin la máscara: el texto
   no cuenta).
2. Si ese anillo es **liso** (casi todos sus píxeles a muy poca distancia de su
   color mediano y dispersión baja), la máscara del bloque se rellena con ese
   color mediano, sin modelo. Vale para globos blancos, de color plano o negros
   con texto blanco.
3. Si no (tramas, dibujos, degradados, el borde del globo pegado al texto, restos
   de texto que la máscara no cubre…), el bloque va al modelo, pero solo un
   recorte alrededor de él (caja ampliada ×1,7, con margen) a la misma escala que
   hoy. Los recortes tienen lados fijos de 256 o 512 px: la iGPU compila cada
   forma nueva (~2 s la primera vez) y luego tarda en proporción al área. Si los
   recortes suman casi tanto como la página, o un bloque no cabe en 512 px, se
   pasa la página entera de una vez.
4. Lo que queda de máscara fuera de todo bloque va también al modelo.

La idea es la de BallonsTranslator (inpainting por bloque y relleno del color
mediano si el fondo es liso); la implementación es propia.

Variables de entorno:
  MANGASCAN_INPAINT_BLOQUES=1   activa este camino (por defecto 0: página entera)
  MANGASCAN_INPAINT_TOL=16      distancia máx. (0-255) al color mediano de un
                                píxel de fondo "liso"
  MANGASCAN_INPAINT_FUERA=0.004 fracción máx. del anillo que puede pasarse de TOL
  MANGASCAN_INPAINT_STD=5       desviación típica máx. del anillo (por canal)
  MANGASCAN_INPAINT_RECORTES=0.8 si los recortes superan esta fracción de la página,
                                se pasa la página entera

Las funciones de decisión son numpy puro (se prueban sin modelos); solo
`inpaint()` necesita manga-image-translator y OpenCV.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


def _env_float(nombre: str, defecto: float) -> float:
    try:
        return float(os.environ.get(nombre, defecto))
    except ValueError:
        return defecto


def activo() -> bool:
    return os.environ.get("MANGASCAN_INPAINT_BLOQUES", "0").strip().lower() in ("1", "true", "si", "sí", "on")


@dataclass
class Umbrales:
    tol: float = 16.0      # distancia al color mediano (máx. de canales) de un píxel liso
    fuera: float = 0.004   # fracción máx. del anillo más allá de tol (sin contar bordes/líneas)
    std: float = 5.0       # desviación típica máx. del fondo del anillo (máx. de canales)
    estructura: float = 0.25  # fracción máx. del anillo ocupada por bordes/líneas que se conservan
    min_anillo: int = 40   # con menos píxeles de fondo no se decide: modelo

    @classmethod
    def de_entorno(cls) -> "Umbrales":
        return cls(
            tol=_env_float("MANGASCAN_INPAINT_TOL", cls.tol),
            fuera=_env_float("MANGASCAN_INPAINT_FUERA", cls.fuera),
            std=_env_float("MANGASCAN_INPAINT_STD", cls.std),
            estructura=_env_float("MANGASCAN_INPAINT_ESTRUCTURA", cls.estructura),
        )


# ── Morfología: OpenCV si está, numpy si no (CI no instala OpenCV) ──────────

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover - depende del entorno
    _cv2 = None

def dilatar(m: np.ndarray, r: int) -> np.ndarray:
    """Dilatación binaria con un cuadrado de lado 2r+1 (suma acumulada, O(N))."""
    m = np.asarray(m, dtype=bool)
    if r <= 0 or not m.any():
        return m.copy()
    if _cv2 is not None:  # mismo resultado, ~10× más rápido
        k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        return _cv2.dilate(m.view(np.uint8), k, borderType=_cv2.BORDER_CONSTANT, borderValue=0).view(bool)
    return dilatar_np(m, r)


def dilatar_np(m: np.ndarray, r: int) -> np.ndarray:
    h, w = m.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.int32)
    np.cumsum(np.cumsum(m, axis=0, dtype=np.int32), axis=1, out=ii[1:, 1:])
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    s = ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    return s > 0


def reconstruir(semillas: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Píxeles de `region` conectados (8-vecinos) a alguna semilla."""
    semillas = semillas & region
    if not semillas.any():
        return semillas
    if _cv2 is not None:
        n, et = _cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
        tocadas = np.zeros(n, dtype=bool)
        tocadas[et[semillas]] = True
        tocadas[0] = False
        return tocadas[et]
    cur = semillas
    while True:
        sig = dilatar(cur, 1) & region
        if (sig == cur).all():
            return cur
        cur = sig


def distinto(img: np.ndarray, color, tol: float) -> np.ndarray:
    """Píxeles a más de `tol` del color en algún canal (|x - color| > tol)."""
    t = int(np.floor(tol))
    c = np.asarray(color, dtype=np.int16)
    lo = np.clip(c - t, 0, 255).astype(np.uint8)
    hi = np.clip(c + t, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return (img < lo[0]) | (img > hi[0])
    if _cv2 is not None:
        return _cv2.inRange(img, lo, hi) == 0
    return ~((img >= lo) & (img <= hi)).all(axis=2)


def radio_anillo(h: int, w: int) -> int:
    """Grosor del anillo de fondo: ~0,1 % de la diagonal (2 px en 1280×1854,
    4 px en 2059×2880). Fino a propósito: el relleno solo cambia píxeles de la
    máscara, así que basta con saber qué cruza su contorno. Si nada oscuro lo
    cruza (ni un resto de texto, ni el borde del globo, ni una trama), lo que hay
    dentro es texto sobre el fondo y se puede pintar del color del fondo. Un
    anillo más ancho tocaría el borde de los globos estrechos sin motivo."""
    return int(max(2, min(8, round(0.001 * (h * h + w * w) ** 0.5))))


@dataclass
class Fondo:
    liso: bool
    color: tuple[int, ...]
    n: int               # píxeles del anillo
    fuera: float         # fracción del anillo distinta del fondo que no es borde/línea
    std: float           # desviación típica del fondo del anillo (máx. de canales)
    estructura: float = 0.0  # fracción del anillo ocupada por bordes/líneas
    motivo: str = ""
    conservar: np.ndarray | None = None  # píxeles de la máscara que se dejan como están


def analizar_bloque(img: np.ndarray, m: np.ndarray, bloque: np.ndarray, r: int, u: Umbrales) -> Fondo:
    """¿Se puede borrar el texto de `bloque` pintándolo del color del fondo?

    img, m (toda la máscara) y bloque (la máscara de este bloque) son la misma
    ventana alrededor del bloque, con al menos 4r px de margen. Pasos:

    1. Anillo: los píxeles a <= r px del bloque fuera de la máscara. Su mediana
       es el color de fondo; "distinto" = a más de tol de ella en algún canal.
    2. Estructura: lo distinto conectado con algo distinto que queda lejos del
       bloque (> 3r px): el borde del globo, una línea del dibujo. Se conserva
       tal cual (no se pinta), aunque la máscara lo pise, salvo que se meta en el
       interior del texto (> 3r px dentro de la máscara): entonces podría ser
       texto pegado al borde y decide el modelo.
    3. Lo distinto del anillo que no es estructura (restos de texto que la
       máscara no cubre, tramas, ruido) debe ser casi nada (<= fuera), el fondo
       debe ser uniforme (std) y la estructura no debe ocupar mucho del anillo.
    """
    anillo = dilatar(bloque, r) & ~m
    px = img[anillo]
    if px.ndim == 1:
        px = px[:, None]
    n = int(px.shape[0])
    if n < u.min_anillo:
        return Fondo(False, (0,) * (img.shape[-1] if img.ndim == 3 else 1), n, 1.0, 999.0, 1.0, "anillo pequeño")
    med = np.round(np.median(px, axis=0)).astype(np.int16)
    color = tuple(int(v) for v in med)
    dif = distinto(img, med, u.tol)
    lejos = dif & ~dilatar(bloque, 3 * r)
    estr = reconstruir(lejos, dif)
    d_an = dif[anillo]
    e_an = estr[anillo]
    fuera = float((d_an & ~e_an).mean())
    estructura = float(e_an.mean())
    limpio = px[~d_an]
    std = float(limpio.std(axis=0).max()) if len(limpio) > 1 else 999.0
    f = Fondo(False, color, n, fuera, std, estructura)
    if fuera > u.fuera:
        f.motivo = "píxeles distintos"
    elif std > u.std:
        f.motivo = "dispersión"
    elif estructura > u.estructura:
        f.motivo = "fondo con dibujo"
    else:
        hondo = bloque & ~dilatar(~m, 3 * r)
        if (estr & hondo).any():
            f.motivo = "línea dentro del texto"
        else:
            f.liso = True
            f.conservar = estr & bloque
    return f


# ── Plan de una página ──────────────────────────────────────────────────────

@dataclass
class Relleno:
    y0: int
    x0: int
    pix: np.ndarray            # máscara local (bool) a pintar, desde (y0, x0)
    color: tuple[int, ...]

    @property
    def sl(self):
        return slice(self.y0, self.y0 + self.pix.shape[0]), slice(self.x0, self.x0 + self.pix.shape[1])


@dataclass
class Plan:
    rellenos: list[Relleno] = field(default_factory=list)
    modelo: np.ndarray | None = None      # máscara (bool) que va al modelo
    bloques: int = 0
    lisos: int = 0
    fondos: list[Fondo] = field(default_factory=list)

    def mascara_rellenos(self, shape) -> np.ndarray:
        """Todos los píxeles que se pintan de color (para comprobaciones)."""
        out = np.zeros(shape, dtype=bool)
        for rl in self.rellenos:
            out[rl.sl] |= rl.pix
        return out


def pad_bloque(h: int, w: int) -> int:
    """Margen alrededor de la caja del bloque: la máscara refinada se sale de la
    caja de las líneas (dilatación de manga-image-translator). Con ~1,2 % de la
    diagonal (27 px en 1280×1854, 42 px en 2059×2880) no queda máscara fuera de
    ningún bloque en el tomo de prueba; con menos, esos restos van al modelo."""
    return max(16, round(0.012 * (h * h + w * w) ** 0.5))


def caja_bloque(xyxy, pad: int, h: int, w: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def planificar(img: np.ndarray, mascara: np.ndarray, cajas: list, u: Umbrales | None = None) -> Plan:
    """Decide, bloque a bloque, qué se rellena de color y qué va al modelo.

    img: HxWx3 uint8; mascara: HxW (texto >= 127, como manga-image-translator);
    cajas: xyxy de cada bloque de texto en coordenadas de la página.
    """
    u = u or Umbrales()
    h, w = mascara.shape[:2]
    m = mascara >= 127
    r = radio_anillo(h, w)
    pad = pad_bloque(h, w)
    plan = Plan()
    resto = m.copy()        # máscara aún sin asignar a ningún bloque
    al_modelo = np.zeros_like(m)

    for xyxy in cajas:
        x0, y0, x1, y1 = caja_bloque(xyxy, pad, h, w)
        if x1 <= x0 or y1 <= y0:
            continue
        sub = m[y0:y1, x0:x1]
        if not sub.any():
            continue
        plan.bloques += 1
        # Ventana con sitio para el anillo y para ver qué sigue lejos de él
        mg = 4 * r + 2
        a0, b0, a1, b1 = max(0, x0 - mg), max(0, y0 - mg), min(w, x1 + mg), min(h, y1 + mg)
        bloque = np.zeros((b1 - b0, a1 - a0), dtype=bool)
        bloque[y0 - b0:y1 - b0, x0 - a0:x1 - a0] = sub
        fondo = analizar_bloque(img[b0:b1, a0:a1], m[b0:b1, a0:a1], bloque, r, u)
        plan.fondos.append(fondo)
        if fondo.liso:
            plan.lisos += 1
            local = sub & ~fondo.conservar[y0 - b0:y1 - b0, x0 - a0:x1 - a0]
            fondo.conservar = None  # no guardar ventanas en el plan
            plan.rellenos.append(Relleno(y0, x0, local, fondo.color))
        else:
            al_modelo[y0:y1, x0:x1] |= sub
        resto[y0:y1, x0:x1] &= ~sub

    al_modelo |= resto
    # Un píxel que un bloque liso rellenaría pero que otro bloque manda al modelo:
    # gana el modelo (más seguro).
    for rl in plan.rellenos:
        rl.pix = rl.pix & ~al_modelo[rl.sl]
    plan.modelo = al_modelo
    return plan


def aplicar_rellenos(img: np.ndarray, plan: Plan) -> np.ndarray:
    out = img.copy()
    for rl in plan.rellenos:
        out[rl.sl][rl.pix] = rl.color
    return out


# ── Ventanas de recorte para el modelo (en la escala del modelo) ────────────

def _cajas_componentes(m: np.ndarray, r: int) -> list[tuple[int, int, int, int]]:
    """Cajas de los grupos de máscara (dilatada r) sin etiquetado: corte XY
    recursivo (parte por filas o columnas vacías hasta que no se pueda más)."""
    d = dilatar(m, r)
    cajas: list[tuple[int, int, int, int]] = []
    pila = [(0, 0, d.shape[1], d.shape[0])]
    while pila:
        x0, y0, x1, y1 = pila.pop()
        sub = d[y0:y1, x0:x1]
        filas = _tramos(sub.any(axis=1))
        if not filas:
            continue
        cols = _tramos(sub.any(axis=0))
        # recorta a lo ocupado
        ny0, ny1 = y0 + filas[0][0], y0 + filas[-1][1]
        nx0, nx1 = x0 + cols[0][0], x0 + cols[-1][1]
        if len(filas) > 1:
            pila += [(nx0, y0 + a, nx1, y0 + b) for a, b in filas]
        elif len(cols) > 1:
            pila += [(x0 + a, ny0, x0 + b, ny1) for a, b in cols]
        else:
            cajas.append((nx0, ny0, nx1, ny1))
    return cajas


def _tramos(v: np.ndarray) -> list[tuple[int, int]]:
    v = np.asarray(v, dtype=np.int8)
    d = np.diff(np.concatenate(([0], v, [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


LADOS = (256, 512)  # lados de recorte permitidos (en la escala del modelo)


def _lado(necesario: float, lados=LADOS) -> int | None:
    for l in lados:
        if necesario <= l:
            return l
    return None


def _ampliada(caja, factor: float, margen: int) -> tuple[float, float]:
    x0, y0, x1, y1 = caja
    cw, ch = x1 - x0, y1 - y0
    return max(cw * factor, cw + 2 * margen), max(ch * factor, ch + 2 * margen)


def teselas(cajas, h: int, w: int, factor: float = 1.7, margen: int = 32, lados=LADOS):
    """Agrupa las cajas de máscara en recortes de lados fijos (`lados`, para que la
    iGPU compile pocas formas: cada forma nueva cuesta ~2 s la primera vez).

    Cada recorte contiene sus cajas ampliadas ×factor (y al menos `margen` px por
    lado) para que el modelo vea contexto. Devuelve [(xyxy del recorte, [cajas])],
    o None si alguna caja no cabe en el recorte mayor o la página es más pequeña
    que un recorte (entonces conviene pasar la página entera)."""
    grupos: list[list] = []  # [x0, y0, x1, y1, [cajas]]
    for c in sorted(cajas, key=lambda c: (c[1], c[0])):
        ew, eh = _ampliada(c, factor, margen)
        if _lado(ew, lados) is None or _lado(eh, lados) is None:
            return None
        for g in grupos:
            u = (min(g[0], c[0]), min(g[1], c[1]), max(g[2], c[2]), max(g[3], c[3]))
            uw, uh = _ampliada(u, factor, margen)
            if _lado(uw, lados) is not None and _lado(uh, lados) is not None:
                g[:4] = u
                g[4].append(c)
                break
        else:
            grupos.append([*c, [c]])
    out = []
    for x0, y0, x1, y1, cs in grupos:
        ew, eh = _ampliada((x0, y0, x1, y1), factor, margen)
        lw, lh = _lado(ew, lados), _lado(eh, lados)
        if lw > w or lh > h:
            return None
        tx = int(min(max(0, round((x0 + x1) / 2 - lw / 2)), w - lw))
        ty = int(min(max(0, round((y0 + y1) / 2 - lh / 2)), h - lh))
        out.append(((tx, ty, tx + lw, ty + lh), cs))
    return out


# ── Estadísticas (se resumen al final del tomo) ─────────────────────────────

_est = {"paginas": 0, "bloques": 0, "lisos": 0, "sin_modelo": 0, "llamadas": 0,
        "px_modelo": 0, "px_pagina": 0, "t": 0.0, "fallos": 0}


def resumen() -> str | None:
    e = _est
    if not e["paginas"]:
        return None
    pct = 100 * e["lisos"] / max(1, e["bloques"])
    area = 100 * e["px_modelo"] / max(1, e["px_pagina"])
    return (f"Inpainting por bloques: {e['lisos']}/{e['bloques']} bloques lisos ({pct:.0f} %), "
            f"{e['sin_modelo']}/{e['paginas']} páginas sin modelo, {e['llamadas']} llamadas al modelo "
            f"({area:.0f} % del área), {e['t'] / e['paginas']:.2f} s/pág, {e['fallos']} vuelta(s) a página entera")


def estadisticas() -> dict:
    return dict(_est)


# ── Integración con manga-image-translator ──────────────────────────────────

async def inpaint(translator, config, ctx) -> np.ndarray:
    """Sustituto de translator._run_inpainting(config, ctx) con el inpainter AOT."""
    t = time.perf_counter()
    try:
        return await _inpaint(translator, config, ctx)
    except Exception as e:  # nunca peor que hoy: página entera como siempre
        _est["fallos"] += 1
        logger.warning(f"  Inpainting por bloques falló ({e}); página entera")
        return await translator._run_inpainting(config, ctx)
    finally:
        _est["t"] += time.perf_counter() - t


async def _inpaint(translator, config, ctx) -> np.ndarray:
    import cv2
    from manga_translator.inpainting import get_inpainter
    from manga_translator.inpainting.common import OfflineInpainter

    img, mask = ctx.img_rgb, ctx.mask
    h, w = mask.shape[:2]
    cajas = [r.xyxy for r in (ctx.text_regions or [])]
    plan = planificar(img, mask, cajas, Umbrales.de_entorno())
    _est["paginas"] += 1
    _est["bloques"] += plan.bloques
    _est["lisos"] += plan.lisos
    _est["px_pagina"] += h * w
    salida = aplicar_rellenos(img, plan)
    if not plan.modelo.any():
        _est["sin_modelo"] += 1
        return salida

    inp = get_inpainter(config.inpainter.inpainter)
    if isinstance(inp, OfflineInpainter):
        await inp.load(translator.device)
    size = config.inpainter.inpainting_size
    cfg_inp = config.inpainter
    mask_modelo = np.where(plan.modelo, 255, 0).astype(np.uint8)

    # Misma escala que manga-image-translator (lado largo = inpainting_size)
    s = min(1.0, size / max(h, w))
    if s < 1.0:
        sw, sh = round(w * s), round(h * s)
        peq = cv2.resize(salida, (sw, sh), interpolation=cv2.INTER_LINEAR_EXACT)
        mpeq = cv2.resize(mask_modelo, (sw, sh), interpolation=cv2.INTER_LINEAR_EXACT)
    else:
        sh, sw = h, w
        peq, mpeq = salida, mask_modelo
    mbin = mpeq >= 127

    # El modelo ve la máscara algo dilatada: así también borra los bordes
    # suavizados del texto que la reducción deja por debajo de 127
    mbin = dilatar(mbin, 2)
    grupos = _cajas_componentes(mbin, 4) if mbin.any() else []
    ts = teselas(grupos, sh, sw)
    area = sum((x1 - x0) * (y1 - y0) for (x0, y0, x1, y1), _ in ts) if ts else 0
    if not ts or area > _env_float("MANGASCAN_INPAINT_RECORTES", 0.8) * sh * sw:
        # Página entera (como hoy), pero sin los bloques ya rellenados
        res = await inp.inpaint(salida, mask_modelo, cfg_inp, size, False)
        _est["llamadas"] += 1
        _est["px_modelo"] += h * w
        return np.asarray(res, dtype=np.uint8)

    lienzo = peq.copy()
    m255 = np.where(mbin, 255, 0).astype(np.uint8)
    for (x0, y0, x1, y1), cajas_t in ts:
        rec = np.ascontiguousarray(peq[y0:y1, x0:x1])
        # Al modelo, toda la máscara del recorte (el texto vecino no es contexto);
        # se copian solo los píxeles de sus propios grupos
        mrec = np.ascontiguousarray(m255[y0:y1, x0:x1])
        res = await inp.inpaint(rec, mrec, cfg_inp, max(rec.shape[:2]), False)
        propios = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for a0, b0, a1, b1 in cajas_t:
            propios[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = True
        propios &= mbin[y0:y1, x0:x1]
        lienzo[y0:y1, x0:x1][propios] = np.asarray(res)[propios]
        _est["llamadas"] += 1
        _est["px_modelo"] += int((x1 - x0) * (y1 - y0) / (s * s))
    if s < 1.0:
        lienzo = cv2.resize(lienzo, (w, h), interpolation=cv2.INTER_LINEAR)
    salida[plan.modelo] = lienzo[plan.modelo]
    return salida
