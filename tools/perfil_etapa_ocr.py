"""
Perfil y tiempos de la etapa de detección + OCR + agrupado, como en producción.

Usa el mismo camino que el servicio (TraductorMangaOptimizado.detectar_lineas y
_leer: detector en la iGPU o cascada, OCR 48px con OpenVINO o PyTorch, agrupado de
líneas en burbujas) sobre páginas reales, y mide cuánto pesa cada parte:

- redes (detector, encoder y decodificador del OCR),
- lo que las rodea (filtro bilateral, posprocesado de DBNet, recorte y enderezado
  de líneas, normalización, colores, agrupado, ordenación, copias...).

También guarda la salida (cajas, texto, probabilidad, colores de cada línea y de
cada burbuja) para comparar dos corridas con --comparar.

    python tools/perfil_etapa_ocr.py tomo.pdf --paginas 3-12 --repeticiones 2 \
        --cprofile perfil.txt --salida firma.pkl
    python tools/perfil_etapa_ocr.py --comparar firma_a.pkl firma_b.pkl

En el NAS, en un contenedor desechable (ver README, "Etapa de OCR completa").
MANGASCAN_ETAPA_RAPIDA=0 desactiva los parches de src/ocr_etapa.py.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import cProfile
import logging
import io
import os
import pickle
import pstats
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
for _mit in (Path("/app/manga-image-translator"), RAIZ / "manga-image-translator"):
    if _mit.is_dir():
        sys.path.insert(0, str(_mit))
        break


# ─── Firma de la salida (para comparar corridas) ────────────────────────

def _firma_linea(q):
    return (q.pts.tolist(), q.text, float(q.prob), q.fg_r, q.fg_g, q.fg_b, q.bg_r, q.bg_g, q.bg_b, q.direction)


def _firma_region(r):
    return ([l.tolist() for l in r.lines], list(r.texts), r.text, int(r.font_size), float(r.angle), float(r.prob),
            tuple(int(c) for c in r.fg_colors), tuple(int(c) for c in r.bg_colors), r.direction)


def comparar(a: Path, b: Path) -> int:
    fa, fb = pickle.loads(a.read_bytes()), pickle.loads(b.read_bytes())
    n_l = n_r = dif_l = dif_r = dif_det = 0
    for pag in fa:
        if pag not in fb:
            print(f"{pag}: falta en {b.name}")
            continue
        (det_a, lin_a, reg_a), (det_b, lin_b, reg_b) = fa[pag], fb[pag]
        if det_a != det_b:
            dif_det += 1
            print(f"{pag}: cajas detectadas distintas ({len(det_a)} vs {len(det_b)})")
        n_l += max(len(lin_a), len(lin_b))
        n_r += max(len(reg_a), len(reg_b))
        for i in range(max(len(lin_a), len(lin_b))):
            x = lin_a[i] if i < len(lin_a) else None
            y = lin_b[i] if i < len(lin_b) else None
            if x != y:
                dif_l += 1
                print(f"  {pag} línea {i}: {x and x[1]!r} -> {y and y[1]!r}" + ("" if (x and y and x[1] == y[1]) else "  [TEXTO]"))
        for i in range(max(len(reg_a), len(reg_b))):
            x = reg_a[i] if i < len(reg_a) else None
            y = reg_b[i] if i < len(reg_b) else None
            if x != y:
                dif_r += 1
                print(f"  {pag} burbuja {i}: {x and x[2]!r} -> {y and y[2]!r}")
    print(f"{len(fa)} páginas: {dif_det} con cajas detectadas distintas; {n_l} líneas, {dif_l} distintas; "
          f"{n_r} burbujas, {dif_r} distintas")
    return 0 if (dif_det, dif_l, dif_r) == (0, 0, 0) else 1


# ─── Cronómetros por función (sin cProfile, poca sobrecarga) ─────────────

_tiempos: dict[str, float] = defaultdict(float)
_llamadas: dict[str, int] = defaultdict(int)


def _cronometrar(obj, attr: str, etiqueta: str) -> None:
    """Envuelve obj.attr (síncrona o async) y acumula su tiempo en _tiempos[etiqueta]."""
    orig = getattr(obj, attr)
    if asyncio.iscoroutinefunction(orig):
        async def env(*a, **k):
            t = time.perf_counter()
            try:
                return await orig(*a, **k)
            finally:
                _tiempos[etiqueta] += time.perf_counter() - t
                _llamadas[etiqueta] += 1
    else:
        def env(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                _tiempos[etiqueta] += time.perf_counter() - t
                _llamadas[etiqueta] += 1
    env.__wrapped__ = orig
    setattr(obj, attr, env)


def instalar_cronometros() -> None:
    """Cronómetros en los puntos de la etapa. Se instalan DESPUÉS de los parches."""
    import cv2
    from manga_translator.detection import default as det_default
    from manga_translator.detection.default_utils import dbnet_utils
    from manga_translator.ocr import model_48px
    from manga_translator.utils import generic
    from manga_translator import manga_translator as mt

    _cronometrar(det_default, "det_batch_forward_default", "det: red (forward)")
    _cronometrar(dbnet_utils.SegDetectorRepresenter, "__call__", "det: posprocesado DBNet")
    _cronometrar(generic.Quadrilateral, "get_transformed_region", "ocr: recorte y enderezado")
    # _generate_text_direction es un generador: se mide consumiéndolo entero (el
    # original ya lo convierte en lista nada más llamarlo, en _infer).
    gen = model_48px.Model48pxOCR._generate_text_direction

    def _gen_lista(self, bboxes):
        t = time.perf_counter()
        r = list(gen(self, bboxes))
        _tiempos["ocr: agrupado previo"] += time.perf_counter() - t
        _llamadas["ocr: agrupado previo"] += 1
        return r

    model_48px.Model48pxOCR._generate_text_direction = _gen_lista
    _cronometrar(cv2, "bilateralFilter", "det: filtro bilateral")
    _cronometrar(det_default.imgproc, "resize_aspect_ratio", "det: redimensionado")
    _cronometrar(det_default, "det_rearrange_forward", "det: rearrange (págs. alargadas)")
    _cronometrar(model_48px.OCR, "infer_beam_batch_tensor", "ocr: redes (beam search)")
    _cronometrar(model_48px.Model48pxOCR, "_infer", "ocr: _infer total")
    # manga_translator.py importa los dispatch por nombre: se envuelven allí
    _cronometrar(mt, "dispatch_ocr", "ocr: dispatch total")
    _cronometrar(mt, "dispatch_textline_merge", "merge: agrupado en burbujas")
    import manga_translator.utils as mt_utils
    _cronometrar(mt_utils, "load_image", "det: PIL -> numpy (load_image)")


# ─── Componentes: original frente a parche, con datos grabados ──────────

def _instalar_grabacion() -> dict:
    """Graba, por página, la entrada de Model48pxOCR._infer y lo que devolvió la red
    en cada lote, para repetir luego solo lo que rodea a la red."""
    from manga_translator.ocr import model_48px

    g = {"ocr": [], "merge": []}
    infer = model_48px.Model48pxOCR._infer

    async def _infer(self, image, textlines, config, *args, **kw):
        red = self.model.__dict__.get("infer_beam_batch_tensor")  # OpenVINO lo pone en la instancia
        llamar = red or self.model.infer_beam_batch_tensor
        rets = []

        def grabar(*a, **k):
            r = llamar(*a, **k)
            rets.append(r)
            return r

        entrada = copy.deepcopy(textlines)
        self.model.infer_beam_batch_tensor = grabar
        try:
            return await infer(self, image, textlines, config, *args, **kw)
        finally:
            if red is None:
                del self.model.infer_beam_batch_tensor
            else:
                self.model.infer_beam_batch_tensor = red
            g["ocr"] = g["ocr"][-16:] + [(image, entrada, config, rets, self.model.dictionary)]

    model_48px.Model48pxOCR._infer = _infer
    return g


def _sincrono(coro):
    """Ejecuta una corrutina desde código síncrono aunque haya un bucle en marcha
    (medir_componentes se llama dentro de main(), que ya es async)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _mejor(f, veces=5) -> float:
    m = 1e9
    for _ in range(veces):
        t = time.perf_counter()
        f()
        m = min(m, time.perf_counter() - t)
    return m


def medir_componentes(g: dict, n_pag: int) -> None:
    import einops
    import numpy as np
    from manga_translator import textline_merge
    from manga_translator.ocr import model_48px

    from src import ocr_etapa
    if ocr_etapa._infer_original is None:
        print("componentes: los parches de ocr_etapa no están activos (MANGASCAN_ETAPA_RAPIDA=0)")
        return

    class _Red:
        def __init__(self, rets, dic):
            self.rets, self.dictionary, self.i = rets, dic, 0

        def infer_beam_batch_tensor(self, *a, **k):
            self.i += 1
            return self.rets[self.i - 1]

    class _OCR(model_48px.Model48pxOCR):
        def __init__(self, rets, dic):
            self.model, self.use_gpu, self.device = _Red(rets, dic), False, "cpu"
            self.logger = logging.getLogger("componentes")

    print("\nComponentes (mismo proceso, mejor de 5, s/página; 'iguales' = misma salida):")
    datos = g["ocr"][-n_pag:]
    t_o = t_r = 0.0
    iguales = True
    for image, entrada, cfg, rets, dic in datos:
        def correr(fn):
            q = copy.deepcopy(entrada)
            return _sincrono(fn(_OCR(rets, dic), image, q, cfg))
        a, b = correr(ocr_etapa._infer_original), correr(ocr_etapa._infer_rapido)
        iguales &= [_firma_linea(x) for x in a] == [_firma_linea(x) for x in b]
        t_o += _mejor(lambda: correr(ocr_etapa._infer_original))
        t_r += _mejor(lambda: correr(ocr_etapa._infer_rapido))
    print(f"  OCR sin la red (recorte, lotes, colores)  original {t_o / n_pag:.4f}  parche {t_r / n_pag:.4f}  iguales={iguales}")

    def merge(fn):
        textline_merge.quadrilateral_can_merge_region = fn
        out = []
        for lineas, w, h in g["merge"]:
            regs = _sincrono(textline_merge.dispatch(copy.deepcopy(lineas), w, h))
            out.append([_firma_region(r) for r in regs])
        return out
    try:
        iguales = merge(ocr_etapa._can_merge_original) == merge(ocr_etapa._can_merge_prefiltro)
        t_o = _mejor(lambda: merge(ocr_etapa._can_merge_original))
        t_r = _mejor(lambda: merge(ocr_etapa._can_merge_prefiltro))
    finally:
        textline_merge.quadrilateral_can_merge_region = ocr_etapa._can_merge_prefiltro
    print(f"  agrupado en burbujas (+ copia de líneas)   original {t_o / n_pag:.4f}  parche {t_r / n_pag:.4f}  iguales={iguales}")

    image = datos[-1][0]
    import cv2
    from manga_translator.detection.default_utils import imgproc
    batch = imgproc.resize_aspect_ratio(image, 2048, cv2.INTER_LINEAR, mag_ratio=1)[0][None]
    a = einops.rearrange(batch.astype(np.float32) / 127.5 - 1.0, "n h w c -> n c h w")
    iguales = np.array_equal(np.ascontiguousarray(a), ocr_etapa.entrada_dbnet(batch))
    t_o = _mejor(lambda: np.ascontiguousarray(einops.rearrange(batch.astype(np.float32) / 127.5 - 1.0, "n h w c -> n c h w")))
    t_r = _mejor(lambda: ocr_etapa.entrada_dbnet(batch))
    print(f"  entrada del detector {batch.shape[1]}x{batch.shape[2]}        original {t_o:.4f}  parche {t_r:.4f}  iguales={iguales}")
    x = np.random.default_rng(0).standard_normal((1, 1, batch.shape[1] // 2, batch.shape[2] // 2)).astype(np.float32) * 8
    iguales = np.array_equal(1.0 / (1.0 + np.exp(-x)), ocr_etapa.sigmoide(x))
    t_o = _mejor(lambda: 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32))))
    t_r = _mejor(lambda: ocr_etapa.sigmoide(x))
    print(f"  sigmoide de la salida del detector        original {t_o:.4f}  parche {t_r:.4f}  iguales={iguales}")
    t_b = _mejor(lambda: cv2.bilateralFilter(image, 17, 80, 80), 3)
    print(f"  (referencia) filtro bilateral {image.shape[1]}x{image.shape[0]}, {cv2.getNumThreads()} hilos de OpenCV: {t_b:.3f} s")


# ─── Páginas ─────────────────────────────────────────────────────────────

def extraer(pdf: Path, rango: str, carpeta: Path) -> list[Path]:
    """Extrae las páginas como el servicio (pdf_extractor: zoom nativo, PNG)."""
    import fitz

    from src.pdf_extractor import zoom_nativo

    rutas = []
    a, _, b = rango.partition("-")
    ini, fin = int(a), int(b or a)
    doc = fitz.open(pdf)
    for i in range(ini - 1, min(fin, len(doc))):
        pg = doc[i]
        z = zoom_nativo(pg, 300 / 72)
        pix = pg.get_pixmap(matrix=fitz.Matrix(z, z))
        ruta = carpeta / f"p{i + 1:03d}.png"
        pix.save(str(ruta))
        rutas.append(ruta)
    return rutas


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", nargs="?", type=Path, help="PDF o carpeta con PNG")
    ap.add_argument("--paginas", default="1-10")
    ap.add_argument("--repeticiones", type=int, default=1, help="mejor tiempo por página")
    ap.add_argument("--cprofile", type=Path, help="guarda aquí el perfil (cProfile) de la última repetición")
    ap.add_argument("--salida", type=Path, help="firma de la salida (pickle) para --comparar")
    ap.add_argument("--comparar", nargs=2, type=Path, metavar=("A", "B"))
    ap.add_argument("--componentes", action="store_true",
                    help="además, mide original frente a parche de cada pieza de src/ocr_etapa.py con los datos "
                         "grabados de estas páginas (mismo proceso, sin el ruido de las redes)")
    a = ap.parse_args()
    if a.comparar:
        return comparar(*a.comparar)

    from manga_translator.utils.inference import ModelWrapper
    ModelWrapper._MODEL_DIR = os.environ.get("MANGASCAN_MODELS", "/config/models")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from src.translator_engine import TraductorMangaOptimizado
    from src import ocr_rapido

    tmp = Path(tempfile.mkdtemp(prefix="perfil_ocr_"))
    if a.entrada.suffix.lower() == ".pdf":
        rutas = extraer(a.entrada, a.paginas, tmp)
    else:
        ini, _, fin = a.paginas.partition("-")
        rutas = sorted(a.entrada.glob("*.png"))[int(ini) - 1:int(fin or ini)]
    print(f"{len(rutas)} páginas", flush=True)

    tr = TraductorMangaOptimizado("x")
    tr._get_translator()
    ocr_rapido.fijar_hilos(ocr_rapido.hilos_env())
    # Calentar (carga de modelos y compilación de OpenVINO fuera de la medida)
    await tr.detectar_lineas(rutas[0])
    await tr._leer(rutas[0])
    instalar_cronometros()
    grabacion = _instalar_grabacion() if a.componentes else None
    logging.getLogger().setLevel(logging.WARNING)

    mejor_det: dict[str, float] = {}
    mejor_ocr: dict[str, float] = {}
    firma = {}
    perfil = None
    acumulado_ultima = {}
    for rep in range(a.repeticiones):
        _tiempos.clear()
        _llamadas.clear()
        ultima = rep == a.repeticiones - 1
        if ultima and a.cprofile:
            perfil = cProfile.Profile()
        for ruta in rutas:
            if perfil:
                perfil.enable()
            t0 = time.perf_counter()
            await tr.detectar_lineas(ruta)
            ctx = tr.contexts[ruta.name]
            det = [q.pts.tolist() for q in ctx.textlines]
            t1 = time.perf_counter()
            await tr._leer(ruta)
            t2 = time.perf_counter()
            if perfil:
                perfil.disable()
            mejor_det[ruta.stem] = min(mejor_det.get(ruta.stem, 1e9), t1 - t0)
            mejor_ocr[ruta.stem] = min(mejor_ocr.get(ruta.stem, 1e9), t2 - t1)
            firma[ruta.stem] = (det, [_firma_linea(q) for q in ctx.textlines],
                                [_firma_region(r) for r in ctx.text_regions])
            if grabacion is not None and ultima:
                grabacion["merge"].append((copy.deepcopy(ctx.textlines), *ctx.mask_raw.shape[::-1]))
            tr.liberar_contexto(ruta.name)
        acumulado_ultima = dict(_tiempos)

    n = len(rutas)
    n_lin = sum(len(f[1]) for f in firma.values())
    t_det, t_ocr = sum(mejor_det.values()), sum(mejor_ocr.values())
    print(f"\n{n} páginas, {n_lin} líneas leídas")
    print(f"detección (detectar_lineas): {t_det:7.2f} s  {t_det / n:5.2f} s/página")
    print(f"OCR + agrupado (_leer):      {t_ocr:7.2f} s  {t_ocr / n:5.2f} s/página")
    print(f"etapa completa:              {t_det + t_ocr:7.2f} s  {(t_det + t_ocr) / n:5.2f} s/página")
    print("\nDesglose (última repetición, s/página):")
    for k in sorted(acumulado_ultima):
        print(f"  {k:32s} {acumulado_ultima[k] / n:6.3f}  ({_llamadas[k]} llamadas)")
    for pag in mejor_det:
        print(f"  {pag}: det {mejor_det[pag]:.2f} s, ocr {mejor_ocr[pag]:.2f} s, {len(firma[pag][1])} líneas")

    if a.salida:
        a.salida.write_bytes(pickle.dumps(firma))
        print(f"firma -> {a.salida}")
    if perfil:
        s = io.StringIO()
        st = pstats.Stats(perfil, stream=s)
        st.sort_stats("tottime").print_stats(60)
        st.sort_stats("cumulative").print_stats(80)
        a.cprofile.write_text(s.getvalue())
        perfil.dump_stats(str(a.cprofile.with_suffix(".prof")))
        print(f"perfil -> {a.cprofile}")
    if grabacion is not None:
        medir_componentes(grabacion, n)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
