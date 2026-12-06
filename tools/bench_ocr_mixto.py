"""
Compara dos modos de OCR (p. ej. `48px` y `ppocr_mixto`) en las mismas páginas:
tiempo de OCR + agrupado y burbujas leídas, por idioma (una subcarpeta por idioma).
Se usó para medir MANGASCAN_OCR=ppocr_mixto (docs/investigacion_ocr.md).

Dentro del contenedor, con el repo en /repo:
  extraer:  python bench_ocr_mixto.py extraer tomo.pdf /pags/ja 0 46   (páginas [0, 46))
  correr:   MANGASCAN_OCR=ppocr_mixto python bench_ocr_mixto.py correr /pags /out/ppocr_mixto.json
  comparar: python bench_ocr_mixto.py comparar 48px.json ppocr_mixto.json
"""
import asyncio, json, logging, os, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, os.environ.get("MANGASCAN_REPO", "/repo"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")


def extraer(pdf, destino, desde, hasta):
    from src.orquestador import pdf_a_imagenes
    imgs = pdf_a_imagenes(Path(pdf), Path(tempfile.mkdtemp()), dpi=250)
    d = Path(destino)
    d.mkdir(parents=True, exist_ok=True)
    for i in range(int(desde), int(hasta)):
        src = Path(imgs[i])
        (d / f"p{i:03d}{src.suffix}").write_bytes(src.read_bytes())


def correr(pags, salida):
    try:
        from src.recursos import configurar
        configurar()
    except ImportError:
        pass
    from src.translator_engine import TraductorMangaOptimizado as T
    t = T("x")
    t._get_translator()
    res, ocr = {}, {}

    async def todo():
        for p in sorted(Path(pags).rglob("*.png")):
            nombre = f"{p.parent.name}/{p.name}"
            await t.detectar_lineas(p)
            t0 = time.perf_counter()
            burbujas = await t._leer(p)
            ocr[nombre] = time.perf_counter() - t0
            ctx = t.contexts.pop(p.name)
            res[nombre] = {"lineas": [q.text for q in ctx.textlines], "burbujas": [b["src"] for b in burbujas]}

    asyncio.run(todo())
    json.dump({"modo": os.environ.get("MANGASCAN_OCR", "48px"), "ocr_s": ocr, "paginas": res},
              open(salida, "w"), ensure_ascii=False, indent=1)


def comparar(fa, fb):
    a, b = json.load(open(fa, encoding="utf-8")), json.load(open(fb, encoding="utf-8"))
    for idioma in sorted({k.split("/")[0] for k in a["paginas"]}):
        ks = [k for k in a["paginas"] if k.startswith(idioma + "/")]
        ta = sum(a["ocr_s"][k] for k in ks)
        tb = sum(b["ocr_s"][k] for k in ks)
        ba = [x for k in ks for x in a["paginas"][k]["burbujas"]]
        bb = [x for k in ks for x in b["paginas"][k]["burbujas"]]
        iguales = sum(1 for k in ks if a["paginas"][k]["burbujas"] == b["paginas"][k]["burbujas"])
        sa, sb = set(ba), set(bb)
        print(f"{idioma}: {len(ks)} págs | OCR+agrupado {a['modo']} {ta:.1f} s -> {b['modo']} {tb:.1f} s "
              f"({100*(tb-ta)/ta:+.0f} %) | burbujas {len(ba)} vs {len(bb)}, idénticas {len(sa & sb)}, "
              f"páginas idénticas {iguales}/{len(ks)}")
        for x in sorted(sa - sb)[:15]:
            print(f"   solo {a['modo']}: {x}")
        for x in sorted(sb - sa)[:15]:
            print(f"   solo {b['modo']}: {x}")


if __name__ == "__main__":
    {"extraer": extraer, "correr": correr, "comparar": comparar}[sys.argv[1]](*sys.argv[2:])
