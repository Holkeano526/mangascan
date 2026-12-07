"""Compara dos carpetas de páginas renderizadas (p. ej. de `bench_tomo.py --guardar-render`).

Por página: píxeles distintos, diferencia máxima por canal y caja que encierra los
cambios. Con --diferencias guarda, para cada página que cambia, una imagen con
[A | B | cambios en rojo] para revisarla a mano.

    python tools/comparar_render.py /out/render_main /out/render_rama --diferencias /out/dif
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def comparar(a: Path, b: Path) -> dict:
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.int16)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.int16)
    if x.shape != y.shape:
        return {"pagina": a.name, "tamano_distinto": True}
    d = np.abs(x - y).max(axis=2)
    ys, xs = np.nonzero(d)
    r = {"pagina": a.name, "pixeles_distintos": int(ys.size), "dif_max": int(d.max())}
    if ys.size:
        r["caja"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return r, x, y, d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--diferencias", help="carpeta para las imágenes de las páginas que cambian")
    ap.add_argument("--salida", help="JSON con el resultado")
    args = ap.parse_args()
    filas = []
    for fa in sorted(Path(args.a).iterdir()):
        fb = Path(args.b) / fa.name
        if not fb.exists():
            filas.append({"pagina": fa.name, "falta_en_b": True})
            continue
        res = comparar(fa, fb)
        if isinstance(res, dict):
            filas.append(res)
            continue
        r, x, y, d = res
        filas.append(r)
        if r["pixeles_distintos"] and args.diferencias:
            out = Path(args.diferencias)
            out.mkdir(parents=True, exist_ok=True)
            marca = y.copy()
            marca[d > 0] = [255, 0, 0]
            Image.fromarray(np.concatenate([x, y, marca], axis=1).astype(np.uint8)).save(out / fa.name)
        print(json.dumps(r), flush=True)
    distintas = [f["pagina"] for f in filas if f.get("pixeles_distintos") or f.get("tamano_distinto") or f.get("falta_en_b")]
    print(f"RESUMEN {len(filas)} páginas, {len(distintas)} con diferencias: {distintas}")
    if args.salida:
        Path(args.salida).write_text(json.dumps({"paginas": filas, "distintas": distintas}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
