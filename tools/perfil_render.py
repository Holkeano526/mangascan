"""Perfil y verificación del render de texto (renderer manga2eng_pillow).

Dos pasos, los dos dentro de un contenedor desechable con la imagen de mangascan-ai:

1) Capturar las entradas reales de `render_textblock_list_eng` durante un tomo
   (envuelve tools/bench_tomo.py; los argumentos tras `--` son los suyos):

    python tools/perfil_render.py capturar /out/captura -- /pags --salida /out/r.json

   Guarda por llamada un pickle con (font_path, img, text_regions, original_img)
   tal como llegan al renderer (copia profunda: el renderer modifica las regiones).

2) Medir el renderer original contra el de src/render_texto.py con esas entradas,
   comprobar que las imágenes son idénticas y desglosar el tiempo del original:

    python tools/perfil_render.py medir /out/captura --reps 5 [--salida /out/m.json]
"""
from __future__ import annotations

import argparse
import copy
import cProfile
import json
import pickle
import pstats
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def capturar(destino: Path, resto: list[str]) -> int:
    destino.mkdir(parents=True, exist_ok=True)
    import manga_translator.rendering as rendering

    original = rendering.render_textblock_list_eng_pillow
    n = [0]

    def envuelta(font_path, img, text_regions, *a, **k):
        n[0] += 1
        datos = {"font_path": font_path, "img": img, "text_regions": copy.deepcopy(text_regions),
                 "original_img": k.get("original_img"), "kwargs": {kk: v for kk, v in k.items() if kk != "original_img"}}
        with open(destino / f"llamada_{n[0]:03d}.pkl", "wb") as f:
            pickle.dump(datos, f, protocol=pickle.HIGHEST_PROTOCOL)
        return original(font_path, img, text_regions, *a, **k)

    rendering.render_textblock_list_eng_pillow = envuelta
    sys.argv = [str(RAIZ / "tools" / "bench_tomo.py")] + resto
    sys.path.insert(0, str(RAIZ / "tools"))
    import bench_tomo
    return bench_tomo.main()


def _cargar(carpeta: Path) -> list[dict]:
    llamadas = []
    for p in sorted(carpeta.glob("llamada_*.pkl")):
        with open(p, "rb") as f:
            d = pickle.load(f)
        d["nombre"] = p.stem
        llamadas.append(d)
    return llamadas


def _llamar(fn, d):
    regiones = copy.deepcopy(d["text_regions"])
    return fn(d["font_path"], d["img"], regiones, original_img=d["original_img"], **d["kwargs"])


def medir(carpeta: Path, reps: int, salida: str | None) -> int:
    sys.path.insert(0, str(RAIZ))
    import numpy as np
    from manga_translator.rendering import text_render_pillow_eng as tr
    from src import optimizaciones_mit, render_texto

    # La colocación vectorizada ya está en producción: se mide sobre ella en los dos lados
    optimizaciones_mit.aplicar()
    original = render_texto.ORIGINAL or tr.render_textblock_list_eng
    rapido = render_texto.render_textblock_list_eng

    llamadas = _cargar(carpeta)
    if not llamadas:
        print("sin capturas")
        return 1
    print(f"{len(llamadas)} llamadas, {sum(len(d['text_regions']) for d in llamadas)} regiones")

    # Identidad píxel a píxel (dos pasadas del rápido: con la caché fría y caliente)
    render_texto.vaciar_caches()
    distintos = 0
    for d in llamadas:
        a = _llamar(original, d)
        for _ in range(2):
            b = _llamar(rapido, d)
            if a.shape != b.shape or a.dtype != b.dtype:
                print(f"{d['nombre']}: forma distinta {a.shape} {b.shape}")
                distintos += a.size
            else:
                dif = int(np.count_nonzero((a != b).any(axis=-1)))
                if dif:
                    print(f"{d['nombre']}: {dif} píxeles distintos")
                distintos += dif

    def cronometrar(fn, fria: bool) -> float:
        tiempos = []
        for _ in range(reps):
            if fria:
                render_texto.vaciar_caches()
            t = time.perf_counter()
            for d in llamadas:
                _llamar(fn, d)
            tiempos.append(time.perf_counter() - t)
        return min(tiempos) / len(llamadas)

    t_orig = cronometrar(original, False)
    t_rap_fria = cronometrar(rapido, True)
    t_rap = cronometrar(rapido, False)

    # Desglose del original
    prof = cProfile.Profile()
    prof.enable()
    for d in llamadas:
        _llamar(original, d)
    prof.disable()
    st = pstats.Stats(prof)
    claves = {
        "truetype": "truetype", "merge_seg_eng": "merge_seg_eng", "getbbox": "getbbox", "getlength": "getlength",
        "extract_ballon_region": "extract_ballon_region", "multiline_text": "multiline_text",
        "multiline_textbbox": "multiline_textbbox", "textbbox": "textbbox", "rotate": "rotate",
        "widen_mask_opencv_round": "widen_mask_opencv_round", "solve_collisions": "solve_collisions_spiral_xyxy",
        "paste": "paste", "fromarray": "fromarray", "convert": "convert", "_sum": "_sum",
    }
    desglose = {}
    for (fich, linea, func), (cc, nc, tt, ct, _) in st.stats.items():
        for k, nombre in claves.items():
            if func == nombre:
                prev = desglose.get(k, (0, 0.0))
                desglose[k] = (prev[0] + nc, prev[1] + ct)
    total_prof = sum(v[3] for (f, l, fn), v in st.stats.items() if fn == "render_textblock_list_eng")
    # Guardado de la página: dump_image + PNG RGBA (antes) contra imagen_resultado + PNG RGB
    import io
    from PIL import Image
    from manga_translator.utils import dump_image
    from src.translator_engine import imagen_resultado

    def guardar(fn) -> tuple[float, int, bool]:
        mejor, tam, iguales = float("inf"), 0, True
        for _ in range(reps):
            t_tot, tam = 0.0, 0
            for d in llamadas:
                entrada = Image.fromarray(d["img"])
                pagina = d["img"]
                t = time.perf_counter()
                im = fn(entrada, pagina, None, dump_image)
                b = io.BytesIO()
                im.save(b, format="PNG", compress_level=1)
                t_tot += time.perf_counter() - t
                tam += b.tell()
                b.seek(0)
                iguales &= np.array_equal(np.asarray(Image.open(b).convert("RGBA")),
                                          np.asarray(dump_image(entrada, pagina, None)))
            mejor = min(mejor, t_tot)
        return mejor / len(llamadas), tam // len(llamadas), iguales

    g_antes = guardar(lambda e, p, a, dump: dump(e, p, a))
    g_ahora = guardar(imagen_resultado)

    res = {
        "guardado_antes_s_pagina": round(g_antes[0], 4), "guardado_antes_bytes": g_antes[1],
        "guardado_ahora_s_pagina": round(g_ahora[0], 4), "guardado_ahora_bytes": g_ahora[1],
        "guardado_pixeles_iguales": bool(g_antes[2] and g_ahora[2]),
        "llamadas": len(llamadas),
        "regiones": sum(len(d["text_regions"]) for d in llamadas),
        "pixeles_distintos": distintos,
        "original_s_pagina": round(t_orig, 4),
        "rapido_fria_s_pagina": round(t_rap_fria, 4),
        "rapido_s_pagina": round(t_rap, 4),
        "desglose_original_cprofile_s_pagina": {k: [v[0], round(v[1] / len(llamadas), 4)] for k, v in
                                                 sorted(desglose.items(), key=lambda x: -x[1][1])},
        "total_cprofile_s_pagina": round(total_prof / len(llamadas), 4),
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if salida:
        Path(salida).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if distintos == 0 else 2


def main() -> int:
    argv = sys.argv[1:]
    resto: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, resto = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capturar")
    c.add_argument("destino")
    m = sub.add_parser("medir")
    m.add_argument("carpeta")
    m.add_argument("--reps", type=int, default=5)
    m.add_argument("--salida")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(RAIZ))
    if args.cmd == "capturar":
        return capturar(Path(args.destino), resto)
    return medir(Path(args.carpeta), args.reps, args.salida)


if __name__ == "__main__":
    sys.exit(main())
