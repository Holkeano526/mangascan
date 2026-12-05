"""
Banco de pruebas de los modelos de OCR de manga-image-translator dentro de MangaScan.

Ejecuta SOLO la fase A1 de src/translator_engine.py (detección + _run_ocr +
agrupado de líneas) sobre unas páginas reales, con cada modelo de OCR, y guarda:

  - resultados.json : por modelo y página, cada línea leída (texto, prob, caja),
                      los globos agrupados y los tiempos.
  - resumen.md      : tabla tiempo/calidad por modelo (pegable en el README).
  - lineas.tsv      : comparación línea a línea entre modelos (para revisión manual).

La detección se hace UNA vez por página y se reutiliza para todos los modelos,
así que las diferencias son solo del OCR. El primer uso de cada modelo (carga
de pesos) se mide aparte y no cuenta en el tiempo por página.

Uso (en local, con manga-image-translator en el PYTHONPATH; ver README):

    python tools/bench_ocr.py --pdf manga.pdf --paginas 3,10,25-27 \
        --modelos 48px,mocr,32px --salida bench_ocr/

    python tools/bench_ocr.py --imagenes carpeta_con_pngs/ --salida bench_ocr/

Opciones útiles:
    --referencia 48px   modelo contra el que se comparan los demás (por defecto el primero)
    --repeticiones 2    repite el OCR de cada página y se queda con el tiempo mínimo
    --hilos 4           hilos de PyTorch (como OMP_NUM_THREADS en docker-compose)

No traduce ni llama a ninguna API: no gasta dinero.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import difflib
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

# Rangos de escritura esperables en un manga japonés/coreano/inglés.
_JA = re.compile(r"[぀-ヿ一-鿿㐀-䶿ｦ-ﾟ]")
_KO = re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")
_LAT = re.compile(r"[A-Za-z]")


def parsear_paginas(texto: str) -> list[int]:
    """'3,10,25-27' -> [3, 10, 25, 26, 27] (1-based)."""
    paginas: list[int] = []
    for trozo in texto.split(","):
        trozo = trozo.strip()
        if not trozo:
            continue
        if "-" in trozo:
            a, b = trozo.split("-", 1)
            paginas.extend(range(int(a), int(b) + 1))
        else:
            paginas.append(int(trozo))
    return paginas


def normalizar(texto: str) -> str:
    """Quita diferencias de formato que no son errores de lectura.

    NFKC unifica anchos (！？ -> !?, ⁉ -> !?) y '…', '．．．' y '...' pasan a '…'
    (manga-ocr escribe los puntos suspensivos como '．．．').
    """
    t = unicodedata.normalize("NFKC", texto)
    return re.sub(r"\.{2,}", "…", t)


def es_basura(texto: str) -> bool:
    """Heurística: línea que casi seguro no es texto real.

    - vacía o de 1 carácter que no sea letra/ideograma (p. ej. '・', '|', '-')
    - más de la mitad de los caracteres son símbolos/puntuación
    - un mismo carácter repetido 4+ veces seguidas que no sea puntuación típica
      (ー, ・, !, ?, ., ~) ni ideograma
    """
    t = normalizar(texto).strip()
    if not t:
        return True
    letras = sum(1 for c in t if unicodedata.category(c)[0] in "LN")
    if len(t) == 1 and letras == 0:
        return True
    if letras / len(t) < 0.5 and len(t) > 2:
        return True
    if re.search(r"([^ー・!?！？.。…~〜\-─―一-鿿])\1{3,}", t):
        return True
    return False


def escritura(texto: str) -> str:
    """Escritura dominante de una línea: ja / ko / lat / otro."""
    cuentas = {"ja": len(_JA.findall(texto)), "ko": len(_KO.findall(texto)), "lat": len(_LAT.findall(texto))}
    mejor = max(cuentas, key=cuentas.get)
    return mejor if cuentas[mejor] else "otro"


def similitud(a: str, b: str) -> float:
    """Parecido carácter a carácter (0-1), ignorando espacios."""
    a = re.sub(r"\s+", "", normalizar(a))
    b = re.sub(r"\s+", "", normalizar(b))
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _centro(linea) -> tuple[float, float]:
    x, y, w, h = linea.aabb.x, linea.aabb.y, linea.aabb.w, linea.aabb.h
    return x + w / 2, y + h / 2


def _caja(linea) -> list[int]:
    a = linea.aabb
    return [int(a.x), int(a.y), int(a.w), int(a.h)]


def extraer_paginas(pdf: Path, paginas: list[int], destino: Path, dpi: int) -> list[Path]:
    """Extrae solo las páginas pedidas, con el mismo zoom que la app (pdf_extractor)."""
    import fitz
    from src.pdf_extractor import zoom_nativo

    destino.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf)
    rutas = []
    for n in paginas:
        if not 1 <= n <= doc.page_count:
            print(f"  página {n} fuera de rango (1-{doc.page_count}), se omite")
            continue
        pag = doc[n - 1]
        z = zoom_nativo(pag, dpi / 72)
        ruta = destino / f"p{n:04d}.png"
        if not ruta.exists():
            pag.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False).save(ruta)
        rutas.append(ruta)
    doc.close()
    return rutas


async def banco(args) -> dict:
    import torch
    from PIL import Image

    if args.hilos:
        torch.set_num_threads(args.hilos)

    from src.translator_engine import TraductorMangaOptimizado
    from manga_translator import Context
    from manga_translator.config import Ocr
    from manga_translator.utils import load_image

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    if args.pdf:
        imagenes = extraer_paginas(Path(args.pdf), parsear_paginas(args.paginas), salida / "paginas", args.dpi)
    else:
        imagenes = sorted(p for p in Path(args.imagenes).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not imagenes:
        raise SystemExit("No hay páginas que procesar")

    modelos = [m.strip() for m in args.modelos.split(",") if m.strip()]
    motor = TraductorMangaOptimizado(api_key="")
    traductor = motor._get_translator()
    cfg = motor._get_config("detect")

    # 1) Detección una vez por página
    detecciones = {}
    t_det = []
    for img_path in imagenes:
        img = Image.open(img_path)
        ctx = Context()
        ctx.input = ctx.upscaled = ctx.img_colorized = img
        ctx.img_rgb, ctx.img_alpha = load_image(img)
        t0 = time.perf_counter()
        ctx.textlines, ctx.mask_raw, ctx.mask = await traductor._run_detection(cfg, ctx)
        t_det.append(time.perf_counter() - t0)
        detecciones[img_path.name] = ctx
        print(f"  detección {img_path.name}: {len(ctx.textlines)} líneas en {t_det[-1]:.2f} s")

    resultados = {
        "modelos": modelos,
        "paginas": [p.name for p in imagenes],
        "hilos_torch": torch.get_num_threads(),
        "deteccion_s": dict(zip([p.name for p in imagenes], t_det)),
        "por_modelo": {},
    }

    # 2) OCR + agrupado con cada modelo
    for modelo in modelos:
        cfg.ocr.ocr = Ocr(modelo)
        print(f"\n== {modelo} ==")
        # Carga del modelo (primer uso) medida aparte con la primera página
        primera = detecciones[imagenes[0].name]
        ctx_tmp = copy.copy(primera)
        ctx_tmp.textlines = copy.deepcopy(primera.textlines)
        t0 = time.perf_counter()
        await traductor._run_ocr(cfg, ctx_tmp)
        t_carga = time.perf_counter() - t0

        paginas = {}
        for img_path in imagenes:
            base = detecciones[img_path.name]
            tiempos = []
            lineas = regiones = None
            for _ in range(max(1, args.repeticiones)):
                ctx = copy.copy(base)
                ctx.textlines = copy.deepcopy(base.textlines)
                t0 = time.perf_counter()
                ctx.textlines = await traductor._run_ocr(cfg, ctx)
                t_ocr = time.perf_counter() - t0
                ctx.text_regions = await traductor._run_textline_merge(cfg, ctx)
                tiempos.append(t_ocr)
                lineas, regiones = ctx.textlines, ctx.text_regions
            paginas[img_path.name] = {
                "lineas_detectadas": len(base.textlines),
                "ocr_s": min(tiempos),
                "lineas": [
                    {"texto": l.text, "prob": round(float(getattr(l, "prob", 0) or 0), 4), "caja": _caja(l)}
                    for l in lineas
                ],
                "globos": [r.text for r in regiones or []],
            }
            print(f"  {img_path.name}: {min(tiempos):.2f} s, {len(lineas)}/{len(base.textlines)} líneas con texto")
        resultados["por_modelo"][modelo] = {"carga_s": t_carga, "paginas": paginas}

    (salida / "resultados.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    return resultados


def emparejar(ref: list[dict], otra: list[dict]) -> list[tuple[dict | None, dict | None]]:
    """Empareja líneas de dos modelos por la caja (la detección es la misma)."""
    libres = list(otra)
    pares = []
    for a in ref:
        mejor = next((b for b in libres if b["caja"] == a["caja"]), None)
        if mejor is not None:
            libres.remove(mejor)
        pares.append((a, mejor))
    pares.extend((None, b) for b in libres)
    return pares


def resumir(res: dict, referencia: str | None, salida: Path) -> str:
    modelos = res["modelos"]
    referencia = referencia or modelos[0]
    filas = []
    tsv = ["pagina\tcaja\t" + "\t".join(modelos)]

    # Tabla línea a línea (todas las cajas que algún modelo leyó)
    for pag in res["paginas"]:
        cajas: dict[tuple, dict] = {}
        for m in modelos:
            for l in res["por_modelo"][m]["paginas"][pag]["lineas"]:
                cajas.setdefault(tuple(l["caja"]), {})[m] = l["texto"]
        for caja, textos in sorted(cajas.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            tsv.append(f"{pag}\t{list(caja)}\t" + "\t".join(textos.get(m, "∅").replace("\t", " ") for m in modelos))

    for m in modelos:
        datos = res["por_modelo"][m]
        pags = datos["paginas"].values()
        t_pag = [p["ocr_s"] for p in pags]
        n_det = sum(p["lineas_detectadas"] for p in pags)
        lineas = [l for p in pags for l in p["lineas"]]
        n_txt = len(lineas)
        basura = sum(es_basura(l["texto"]) for l in lineas)
        escr = {}
        for l in lineas:
            e = escritura(l["texto"])
            escr[e] = escr.get(e, 0) + 1
        sims, iguales = [], 0
        if m != referencia:
            for pag in res["paginas"]:
                ref = res["por_modelo"][referencia]["paginas"][pag]["lineas"]
                otra = datos["paginas"][pag]["lineas"]
                for a, b in emparejar(ref, otra):
                    s = similitud(a["texto"] if a else "", b["texto"] if b else "")
                    sims.append(s)
                    iguales += s == 1.0
        filas.append({
            "modelo": m,
            "carga_s": datos["carga_s"],
            "s_pagina": statistics.mean(t_pag),
            "ms_linea": 1000 * sum(t_pag) / max(1, n_det),
            "lineas": f"{n_txt}/{n_det}",
            "vacias": n_det - n_txt,
            "basura": basura,
            "escritura": ", ".join(f"{k} {v}" for k, v in sorted(escr.items(), key=lambda kv: -kv[1])),
            "sim": f"{statistics.mean(sims):.2f} ({iguales}/{len(sims)} iguales)" if sims else "referencia",
        })

    (salida / "lineas.tsv").write_text("\n".join(tsv), encoding="utf-8")
    md = [
        f"Páginas: {len(res['paginas'])} · hilos de PyTorch: {res['hilos_torch']} · referencia: {referencia}",
        "",
        "| Modelo | Carga (s) | OCR s/página | ms/línea | Líneas con texto | Vacías | Basura | Escritura | Parecido a la referencia |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in filas:
        md.append(
            f"| `{f['modelo']}` | {f['carga_s']:.1f} | {f['s_pagina']:.2f} | {f['ms_linea']:.0f} | {f['lineas']} | "
            f"{f['vacias']} | {f['basura']} | {f['escritura']} | {f['sim']} |"
        )
    texto = "\n".join(md) + "\n"
    (salida / "resumen.md").write_text(texto, encoding="utf-8")
    return texto


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fuente = ap.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--pdf", help="PDF de manga")
    fuente.add_argument("--imagenes", help="carpeta con páginas ya extraídas (png/jpg)")
    fuente.add_argument("--resumir", help="solo rehace resumen.md/lineas.tsv desde un resultados.json")
    ap.add_argument("--paginas", default="1-5", help="páginas del PDF (1-based), p. ej. 3,10,25-27")
    ap.add_argument("--modelos", default="48px,mocr,32px", help="modelos separados por comas (48px, 48px_ctc, 32px, mocr)")
    ap.add_argument("--referencia", default=None, help="modelo de referencia (por defecto el primero)")
    ap.add_argument("--salida", default="bench_ocr", help="carpeta de resultados")
    ap.add_argument("--dpi", type=int, default=250, help="DPI máximo al extraer del PDF (como la app)")
    ap.add_argument("--repeticiones", type=int, default=1, help="repite el OCR y toma el tiempo mínimo")
    ap.add_argument("--hilos", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "0") or 0),
                    help="hilos de PyTorch (por defecto OMP_NUM_THREADS o los de PyTorch)")
    args = ap.parse_args()

    if args.resumir:
        res = json.loads(Path(args.resumir).read_text(encoding="utf-8"))
        print(resumir(res, args.referencia, Path(args.resumir).parent))
        return

    # Detector PyTorch fijo: la detección no es lo que se mide y así no depende de la iGPU
    os.environ.setdefault("MANGASCAN_DETECTOR", "pytorch")
    res = asyncio.run(banco(args))
    print()
    print(resumir(res, args.referencia, Path(args.salida)))


if __name__ == "__main__":
    main()
