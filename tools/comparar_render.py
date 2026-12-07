"""Compara píxel a píxel dos carpetas de páginas renderizadas (bench_tomo --guardar-render).

    python tools/comparar_render.py /out/render_main /out/render_rama

Compara en RGBA, así una página guardada en RGB y la misma en RGBA opaca cuentan
como iguales. Sale con código 0 si todas las páginas son idénticas.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    nombres = sorted({p.name for p in a.iterdir()} | {p.name for p in b.iterdir()})
    total = 0
    for n in nombres:
        pa, pb = a / n, b / n
        if not (pa.exists() and pb.exists()):
            print(f"{n}: falta en {'A' if not pa.exists() else 'B'}")
            total += 1
            continue
        with Image.open(pa) as ia, Image.open(pb) as ib:
            modos = f"{ia.mode}/{ib.mode}"
            xa, xb = np.asarray(ia.convert("RGBA")), np.asarray(ib.convert("RGBA"))
        if xa.shape != xb.shape:
            print(f"{n}: tamaño distinto {xa.shape} {xb.shape}")
            total += xa.shape[0] * xa.shape[1]
            continue
        d = int(np.count_nonzero((xa != xb).any(axis=-1)))
        total += d
        print(f"{n}: {d} píxeles distintos ({modos}, {pa.stat().st_size} / {pb.stat().st_size} bytes)")
    print(f"TOTAL páginas={len(nombres)} píxeles_distintos={total}")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
