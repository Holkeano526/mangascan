"""Banco del refinado de máscara (complete_mask): tiempo por parte y comparación bit a bit.

Dos pasos (dentro de un contenedor desechable con la imagen de mangascan-ai):

1) capturar: corre detección + OCR + agrupado reales sobre las páginas y guarda en un
   pickle por página lo que recibe el refinado de máscara (imagen, máscara cruda del
   detector, líneas de cada bloque y parámetros).

    python /bench/tools/bench_mascara.py capturar /pags /out/capturas

2) medir: repite el refinado de cada página con el código original y con
   src/mascara_rapida.py, mide el tiempo de cada parte del original (filtro bilateral
   de página entera, bucle de trazos con shapely, CRF, dilataciones) y comprueba que
   las máscaras finales son idénticas.

    python /bench/tools/bench_mascara.py medir /out/capturas --repeticiones 3 --salida /out/mascara.json
"""
import argparse
import asyncio
import json
import pickle
import sys
import time
import types
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent


def _rutas_mit():
    for r in (SRC / "manga-image-translator", Path("/app/manga-image-translator")):
        if r.exists() and str(r) not in sys.path:
            sys.path.insert(0, str(r))
            return


def capturar(args):
    sys.path.insert(0, str(SRC))
    try:
        from src.recursos import configurar
        configurar()
    except ImportError:
        pass
    from src.translator_engine import TraductorMangaOptimizado
    import numpy as np

    out = Path(args.destino)
    out.mkdir(parents=True, exist_ok=True)
    t = TraductorMangaOptimizado(api_key="")
    tr = t._get_translator()
    paginas = sorted(p for p in Path(args.paginas).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    for p in paginas:
        async def una():
            await t.detectar_pagina(p)
        asyncio.run(una())
        ctx = t.contexts[p.name]
        from manga_translator.utils import load_image
        from PIL import Image
        img_rgb, _ = load_image(Image.open(p))
        cfg = t._get_config("full")
        datos = {
            "img": img_rgb, "mask_raw": ctx.mask_raw,
            "lineas": [[np.asarray(l) for l in r.lines] for r in (ctx.text_regions or [])],
            "dilation_offset": cfg.mask_dilation_offset, "ignore_bubble": cfg.ocr.ignore_bubble,
            "kernel_size": tr.kernel_size,
        }
        (out / f"{p.stem}.pkl").write_bytes(pickle.dumps(datos))
        t.liberar_contexto(p.name)
        print(f"capturada {p.name}: {sum(len(x) for x in datos['lineas'])} líneas", flush=True)


def medir(args):
    sys.path.insert(0, str(SRC))
    _rutas_mit()
    import numpy as np
    import manga_translator.mask_refinement as mr
    from manga_translator.mask_refinement import text_mask_utils as tmu
    from src import mascara_rapida

    original = tmu.complete_mask
    partes = {}

    def cron(nombre, f):
        def g(*a, **k):
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                partes[nombre] = partes.get(nombre, 0.0) + time.perf_counter() - t0
        return g

    # Instrumentación del original: funciones que llama complete_mask por nombre global
    cv2_real = tmu.cv2
    cv2_cron = types.SimpleNamespace(**{k: getattr(cv2_real, k) for k in dir(cv2_real) if not k.startswith("__")})
    cv2_cron.bilateralFilter = cron("bilateral", cv2_real.bilateralFilter)
    cv2_cron.connectedComponentsWithStats = cron("componentes", cv2_real.connectedComponentsWithStats)
    cv2_cron.dilate = cron("dilatar", cv2_real.dilate)
    refine_real = tmu.refine_mask

    capt = sorted(Path(args.capturas).glob("*.pkl"))
    filas = []
    tot = {"original": 0.0, "rapido": 0.0}
    tot_partes = {}
    distintas = []
    for c in capt:
        d = pickle.loads(c.read_bytes())
        if not any(d["lineas"]):
            # Sin texto: la tubería no refina la máscara de estas páginas (el original
            # fallaría con argmax vacío) y el parche delega en el original.
            print(f"{c.stem}: sin líneas, se salta", flush=True)
            continue
        regiones = [types.SimpleNamespace(lines=ls) for ls in d["lineas"]]

        def correr():
            return asyncio.run(mr.dispatch(regiones, d["img"], d["mask_raw"].copy(), "fit_text",
                                           d["dilation_offset"], d["ignore_bubble"], False, d["kernel_size"]))

        res = {}
        tiempos = {}
        for modo in ("original", "rapido"):
            mr.complete_mask = original if modo == "original" else mascara_rapida.complete_mask_rapido
            mejor = None
            for _ in range(args.repeticiones):
                t0 = time.perf_counter()
                res[modo] = correr()
                dt = time.perf_counter() - t0
                mejor = dt if mejor is None else min(mejor, dt)
            tiempos[modo] = mejor
            tot[modo] += mejor
        # Partes del original (una pasada instrumentada)
        partes.clear()
        tmu.cv2 = cv2_cron
        tmu.refine_mask = cron("crf", refine_real)
        mr.complete_mask = cron("complete_mask", original)
        try:
            correr()
        finally:
            tmu.cv2 = cv2_real
            tmu.refine_mask = refine_real
        # El refinado rápido, también por partes
        partes_r = dict(partes)
        partes.clear()
        tmu.refine_mask = cron("crf", refine_real)
        mascara_rapida_bil = mascara_rapida.filtro_bilateral
        mascara_rapida.filtro_bilateral = cron("bilateral", mascara_rapida_bil)
        mr.complete_mask = cron("complete_mask", mascara_rapida.complete_mask_rapido)
        try:
            correr()
        finally:
            tmu.refine_mask = refine_real
            mascara_rapida.filtro_bilateral = mascara_rapida_bil
        partes_n = dict(partes)
        for k, v in partes_r.items():
            tot_partes["orig_" + k] = tot_partes.get("orig_" + k, 0.0) + v
        for k, v in partes_n.items():
            tot_partes["rap_" + k] = tot_partes.get("rap_" + k, 0.0) + v

        a, b = res["original"], res["rapido"]
        iguales = a.shape == b.shape and bool(np.array_equal(a, b))
        npix = int(np.count_nonzero(a != b)) if a.shape == b.shape else -1
        if not iguales:
            distintas.append(c.stem)
        fila = {"pagina": c.stem, "lineas": sum(len(x) for x in d["lineas"]),
                "original_s": round(tiempos["original"], 3), "rapido_s": round(tiempos["rapido"], 3),
                "partes_original_s": {k: round(v, 3) for k, v in partes_r.items()},
                "partes_rapido_s": {k: round(v, 3) for k, v in partes_n.items()},
                "iguales": iguales, "pixeles_distintos": npix}
        filas.append(fila)
        print(json.dumps(fila, ensure_ascii=False), flush=True)
    mr.complete_mask = original
    n = max(1, len(filas))
    resumen = {
        "paginas": len(filas),
        "original_s_pagina": round(tot["original"] / n, 3),
        "rapido_s_pagina": round(tot["rapido"] / n, 3),
        "partes_s_pagina": {k: round(v / n, 3) for k, v in sorted(tot_partes.items())},
        "paginas_distintas": distintas,
    }
    print("RESUMEN " + json.dumps(resumen, ensure_ascii=False))
    if args.salida:
        Path(args.salida).write_text(json.dumps({"resumen": resumen, "paginas": filas}, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    a = sub.add_parser("capturar")
    a.add_argument("paginas")
    a.add_argument("destino")
    b = sub.add_parser("medir")
    b.add_argument("capturas")
    b.add_argument("--repeticiones", type=int, default=3)
    b.add_argument("--salida")
    args = ap.parse_args()
    (capturar if args.orden == "capturar" else medir)(args)


if __name__ == "__main__":
    main()
