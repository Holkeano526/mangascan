"""Compara el inpainting de página entera con el inpainting por bloques (src/inpaint_rapido.py).

Para cada página: detección + OCR + refinado de máscara (como la tubería), y luego
el inpainting de las dos maneras sobre la MISMA máscara, cronometrando cada una
(tiempo de pared y tiempo del modelo en la iGPU). Guarda en --salida:

  - resultados.json: tiempos por página, bloques lisos / al modelo, estadísticas
    del anillo de cada bloque y diferencia entre los dos resultados;
  - recortes/: para cada bloque, una tira "original | página entera | por bloques"
    (solo los que cambian más de --umbral-recorte, y todos los lisos con --todos);
  - con --imagenes, los dos resultados completos de cada página.

Uso (contenedor desechable con la imagen de mangascan-ai, código en /bench):

    MANGASCAN_INPAINT_BLOQUES=1 python /bench/tools/bench_inpaint.py /pags --salida /out/inpaint
"""
import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paginas")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--src", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--imagenes", action="store_true", help="guarda las dos páginas completas")
    ap.add_argument("--todos", action="store_true", help="recorte de todos los bloques, no solo los que cambian")
    ap.add_argument("--umbral-recorte", type=float, default=2.0, help="dif. media (0-255) en la máscara del bloque para guardar su recorte")
    ap.add_argument("--volcar", action="store_true", help="guarda máscara y cajas de cada página (volcado/*.npz) y no hace inpainting")
    ap.add_argument("--repeticiones", type=int, default=1, help="veces que se repite cada inpainting (se toma la mediana)")
    args = ap.parse_args()

    sys.path.insert(0, args.src)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    try:
        from src.recursos import configurar
        configurar()
    except ImportError:
        pass
    return asyncio.run(_correr(args))


async def _correr(args) -> int:
    import cv2
    from PIL import Image

    from manga_translator.utils import load_image

    from src import aceleracion, inpaint_rapido
    from src.translator_engine import TraductorMangaOptimizado

    eng = TraductorMangaOptimizado(api_key="")  # sin traducción

    out = Path(args.salida)
    (out / "recortes").mkdir(parents=True, exist_ok=True)
    if args.imagenes:
        (out / "paginas").mkdir(parents=True, exist_ok=True)
    paginas = sorted(p for p in Path(args.paginas).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    res = []
    for n, ruta in enumerate(paginas):
        t = time.perf_counter()
        await eng.detectar_pagina(ruta)
        t_det = time.perf_counter() - t
        tr = eng._get_translator()
        ctx = eng.contexts[ruta.name]
        img = Image.open(ruta)
        ctx.input = ctx.upscaled = ctx.img_colorized = img
        ctx.img_rgb, ctx.img_alpha = load_image(img)
        cfg = eng._get_config("full")
        for r in ctx.text_regions or []:
            r.target_lang = "ESP"
            r._alignment = cfg.render.alignment
            r._direction = cfg.render.direction
        if not ctx.text_regions:  # la tubería tampoco renderiza estas
            logging.info(f"{ruta.name}: sin texto, se salta")
            eng.contexts.pop(ruta.name, None)
            continue
        if ctx.mask is None:
            ctx.mask = await tr._run_mask_refinement(cfg, ctx)
        if args.volcar:
            (out / "volcado").mkdir(exist_ok=True)
            np.savez_compressed(out / "volcado" / f"{ruta.stem}.npz", mascara=ctx.mask,
                                cajas=np.array([r.xyxy for r in ctx.text_regions], dtype=np.int32),
                                textos=np.array([r.text for r in ctx.text_regions]))
            eng.contexts.pop(ruta.name, None)
            continue

        # Página entera (como hoy)
        tiempos = {}
        salidas = {}
        for modo in ("entera", "bloques"):
            ws, gs = [], []
            for _ in range(args.repeticiones):
                g0 = aceleracion._estado["t_inp"]
                e0 = inpaint_rapido.estadisticas()
                t0 = time.perf_counter()
                if modo == "entera":
                    salida = await tr._run_inpainting(cfg, ctx)
                else:
                    salida = await inpaint_rapido._inpaint(tr, cfg, ctx)
                ws.append(time.perf_counter() - t0)
                gs.append(aceleracion._estado["t_inp"] - g0)
            salidas[modo] = np.asarray(salida, dtype=np.uint8)
            tiempos[modo] = {"pared_s": round(float(np.median(ws)), 3), "igpu_s": round(float(np.median(gs)), 3)}
            if modo == "bloques":
                e1 = inpaint_rapido.estadisticas()
                tiempos[modo]["llamadas"] = (e1["llamadas"] - e0["llamadas"]) // args.repeticiones

        plan = inpaint_rapido.planificar(ctx.img_rgb, ctx.mask, [r.xyxy for r in ctx.text_regions or []],
                                         inpaint_rapido.Umbrales.de_entorno())
        a, b = salidas["entera"].astype(np.int16), salidas["bloques"].astype(np.int16)
        m = ctx.mask >= 127
        dif = np.abs(a - b).max(axis=2)
        h, w = m.shape
        bloques = []
        r_an = inpaint_rapido.radio_anillo(h, w)
        for i, (reg, fondo) in enumerate(zip([r for r in ctx.text_regions or [] if _tiene_mascara(r, m, r_an)], plan.fondos)):
            x0, y0, x1, y1 = inpaint_rapido.caja_bloque(reg.xyxy, inpaint_rapido.pad_bloque(h, w), h, w)
            mb = m[y0:y1, x0:x1]
            d = float(dif[y0:y1, x0:x1][mb].mean()) if mb.any() else 0.0
            bloques.append({"i": i, "caja": [x0, y0, x1, y1], "liso": fondo.liso, "color": fondo.color,
                            "n": fondo.n, "fuera": round(fondo.fuera, 4), "std": round(fondo.std, 2),
                            "motivo": fondo.motivo, "dif_media": round(d, 2)})
            if args.todos or d >= args.umbral_recorte:
                pad = 24
                X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
                tira = np.concatenate([ctx.img_rgb[Y0:Y1, X0:X1], salidas["entera"][Y0:Y1, X0:X1],
                                       salidas["bloques"][Y0:Y1, X0:X1]], axis=1)
                nombre = f"{ruta.stem}_b{i:02d}_{'liso' if fondo.liso else 'modelo'}_d{d:.0f}.png"
                cv2.imwrite(str(out / "recortes" / nombre), cv2.cvtColor(tira, cv2.COLOR_RGB2BGR))
        if args.imagenes:
            for modo, s in salidas.items():
                cv2.imwrite(str(out / "paginas" / f"{ruta.stem}_{modo}.png"), cv2.cvtColor(s, cv2.COLOR_RGB2BGR))
        fila = {"pagina": ruta.name, "tam": [w, h], "det_ocr_s": round(t_det, 2), **tiempos,
                "n_bloques": plan.bloques, "lisos": plan.lisos,
                "px_modelo_pct": round(100 * float(plan.modelo.mean()) / max(1e-9, float(m.mean())), 1) if m.any() else 0,
                "dif_mascara_media": round(float(dif[m].mean()), 2) if m.any() else 0,
                "dif_mascara_p99": round(float(np.percentile(dif[m], 99)), 1) if m.any() else 0,
                "dif_fuera_mascara_max": int(dif[~m].max()),
                "detalle": bloques}
        res.append(fila)
        logging.info(f"{ruta.name}: entera {tiempos['entera']} | bloques {tiempos['bloques']} | "
                     f"{plan.lisos}/{plan.bloques} lisos | dif {fila['dif_mascara_media']}")
        eng.contexts.pop(ruta.name, None)

    def media(modo, k, desde=1):
        v = [r[modo][k] for r in res[desde:]]
        return round(sum(v) / max(1, len(v)), 3)

    total = {
        "paginas": len(res),
        "entera_pared_s_pag": media("entera", "pared_s"), "entera_igpu_s_pag": media("entera", "igpu_s"),
        "bloques_pared_s_pag": media("bloques", "pared_s"), "bloques_igpu_s_pag": media("bloques", "igpu_s"),
        "bloques": sum(r["n_bloques"] for r in res), "lisos": sum(r["lisos"] for r in res),
        "paginas_sin_modelo": sum(1 for r in res if r["n_bloques"] and r["lisos"] == r["n_bloques"] and r["px_modelo_pct"] == 0),
        "nota": "medias sin la 1.ª página (carga y compilación)",
    }
    total["lisos_pct"] = round(100 * total["lisos"] / max(1, total["bloques"]), 1)
    (out / "resultados.json").write_text(json.dumps({"total": total, "paginas": res}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print("RESULTADO " + json.dumps(total, ensure_ascii=False))
    return 0


def _tiene_mascara(reg, m, r_an) -> bool:
    """Mismo filtro que planificar(): bloques con algo de máscara en su caja."""
    from src.inpaint_rapido import caja_bloque, pad_bloque
    h, w = m.shape
    x0, y0, x1, y1 = caja_bloque(reg.xyxy, pad_bloque(h, w), h, w)
    return x1 > x0 and y1 > y0 and bool(m[y0:y1, x0:x1].any())


if __name__ == "__main__":
    sys.exit(main())
