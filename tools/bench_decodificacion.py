"""
Banco y perfil de la DECODIFICACIÓN del OCR 48px (beam search y lotes).

1. Detecta las líneas de unas páginas reales (DBNet, una vez) y captura los lotes exactos
   que Model48pxOCR._infer pasa a infer_beam_batch_tensor (imagen + anchos). Se pueden
   guardar con --lotes para no repetir la detección.
2. Ejecuta cada variante sobre esos mismos lotes, intercalando variantes en cada
   repetición, y se queda con el mejor tiempo de cada lote.
3. Compara con la primera variante: tokens (texto), probabilidad (bit a bit) y cabezas de
   color (bit a bit). Para las variantes con pérdida cuenta las líneas con texto distinto.

    python tools/bench_decodificacion.py tomo.pdf --paginas 3-12 \
        --variantes ov,ov-nuevo,ov-nuevo:h3,torch --repeticiones 2 [--perfil ov,torch]

Variantes:
  torch          beam search de ocr_rapido.py (main, PyTorch)
  torch:h3       ídem con 3 haces (MANGASCAN_OCR_HACES)  [con pérdida]
  ov             beam search de ocr_openvino.py (main, OpenVINO CPU)
  ov-nuevo       beam search de ocr_decodificacion.py con OpenVINO CPU
  ov-nuevo:h3    ídem con 3 haces (también h2, h1 = greedy)  [con pérdida]
  ov-nuevo:g0.9  greedy y beam search solo en las líneas con prob < 0.9 [con pérdida]
  ov-nuevo:m0    sin recortar el relleno del lote (como main); m160 = margen de 160 px
                 (por debajo de 320 px el margen es menor que el campo receptivo)

--perfil VARIANTE: cProfile de esa variante (una pasada) y reparto del tiempo entre el
encoder, el paso del decodificador (OpenVINO) y el Python del bucle.

En el NAS, en un contenedor desechable (ver README, "Decodificación del OCR"):

    docker run --rm --name bench-dec --cpus 2 --memory 4g --cpu-shares 512 --user 1000:100 \
      -e HOME=/tmp -e OMP_NUM_THREADS=2 -e MANGASCAN_OCR_HILOS=2 \
      -v /datos/appdata/mangascan/config:/config -v /ruta/codigo:/src:ro -v /ruta/pdf:/pdf:ro \
      --entrypoint python mangascan-ai:latest /src/tools/bench_decodificacion.py /pdf/tomo.pdf ...
"""
from __future__ import annotations

import argparse
import asyncio
import cProfile
import io
import os
import pickle
import pstats
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "tools"))
for _mit in (Path("/app/manga-image-translator"), RAIZ / "manga-image-translator"):
    if _mit.is_dir():
        sys.path.insert(0, str(_mit))
        break


async def capturar_lotes(pdf: Path, rango: str):
    """[(página, img_tensor, anchos)] tal y como los recibe infer_beam_batch_tensor."""
    import copy

    from manga_translator.config import Detector, OcrConfig
    from manga_translator.detection import dispatch as detectar
    from manga_translator.ocr.model_48px import Model48pxOCR
    from verificar_ocr_openvino import cargar_paginas

    paginas = cargar_paginas(pdf, rango)
    ocr = Model48pxOCR()
    await ocr.load("cpu")
    m = ocr.model
    lotes, actual = [], [None]
    original = m.infer_beam_batch_tensor

    def grabar(img, widths, **kw):
        lotes.append((actual[0], img.clone(), list(widths)))
        return original(img, widths, **kw)

    m.infer_beam_batch_tensor = grabar
    for nombre, img in paginas:
        tl, _, _ = await detectar(Detector.default, img, 2048, 0.3, 0.5, 2.3, False, False, False, False, "cpu")
        actual[0] = nombre
        await ocr.recognize(img, copy.deepcopy(tl), OcrConfig(), False)
    m.infer_beam_batch_tensor = original
    return [n for n, _ in paginas], lotes


class Cronometro:
    """Envuelve una red OpenVINO y suma el tiempo de encoder y paso."""

    def __init__(self, red):
        self.red, self.t_enc, self.t_paso, self.pasos = red, 0.0, 0.0, 0
        self.dispositivo = getattr(red, "dispositivo", "CPU")

    def encoder(self, *a):
        t = time.perf_counter()
        r = self.red.encoder(*a)
        self.t_enc += time.perf_counter() - t
        return r

    def paso_decoder(self, *a):
        t = time.perf_counter()
        r = self.red.paso_decoder(*a)
        self.t_paso += time.perf_counter() - t
        self.pasos += 1
        return r


def hacer_variante(nombre, m, red):
    import src.ocr_openvino as ov_main
    import src.ocr_rapido as rap

    base, _, opc = nombre.partition(":")
    kw = {}
    if opc.startswith("h"):
        kw["haces"] = int(opc[1:])
    elif opc.startswith("g"):
        kw["greedy_umbral"] = float(opc[1:] or 0.9)
    elif opc.startswith("m"):
        kw["margen"] = int(opc[1:])
    if base == "torch":
        h = kw.get("haces", 5)
        return lambda img, w: rap.infer_beam_batch_tensor_rapido(m, img, w, beams_k=h, max_finished_hypos=min(2, h),
                                                                 max_seq_length=255)
    if base == "ov":
        return lambda img, w: ov_main.beam_search(red, m, img, w, 5, max_seq_length=255)
    import src.ocr_decodificacion as dec
    if base == "ov-nuevo":
        kw = {"haces": 5, "greedy_umbral": 0, "margen": dec.MARGEN_EXACTO, **kw}
        return lambda img, w: dec.beam_search_ov(red, m, img, w, max_seq_length=255, **kw)
    raise SystemExit(f"variante desconocida: {nombre}")


def texto(m, toks):
    s = []
    for c in toks.tolist():
        ch = m.dictionary[c]
        if ch == "</S>":
            break
        if ch != "<S>":
            s.append(" " if ch == "<SP>" else ch)
    return "".join(s)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", type=Path, nargs="?", help="PDF o carpeta con PNG")
    ap.add_argument("--paginas", default="1-10")
    ap.add_argument("--lotes", type=Path, help="pickle con los lotes (se crea si no existe)")
    ap.add_argument("--variantes", default="ov,ov-nuevo")
    ap.add_argument("--repeticiones", type=int, default=2)
    ap.add_argument("--perfil", help="variante(s) a perfilar con cProfile, separadas por comas")
    ap.add_argument("--orden", default="tottime", help="orden del perfil (tottime, cumtime)")
    a = ap.parse_args()

    import torch
    from manga_translator.utils.inference import ModelWrapper
    ModelWrapper._MODEL_DIR = os.environ.get("MANGASCAN_MODELS", "/config/models")
    from manga_translator.ocr.model_48px import Model48pxOCR

    import src.ocr_rapido as rap
    rap.aplicar()  # inference_mode + hilos, como en producción
    if rap.hilos():
        torch.set_num_threads(rap.hilos())

    if a.lotes and a.lotes.exists():
        with open(a.lotes, "rb") as f:
            nombres, lotes = pickle.load(f)
    else:
        with torch.inference_mode():
            nombres, lotes = await capturar_lotes(a.entrada, a.paginas)
        if a.lotes:
            with open(a.lotes, "wb") as f:
                pickle.dump((nombres, lotes), f)
    n_lineas = sum(len(w) for _, _, w in lotes)
    print(f"{len(nombres)} páginas, {len(lotes)} lotes, {n_lineas} líneas; torch {torch.get_num_threads()} hilos", flush=True)

    ocr = Model48pxOCR()
    await ocr.load("cpu")
    m = ocr.model
    red = None
    if any(v.startswith("ov") for v in a.variantes.split(",") + (a.perfil or "").split(",")):
        from src.ocr_openvino import OCR48OpenVINO
        red = Cronometro(OCR48OpenVINO("CPU"))

    variantes = a.variantes.split(",")
    fns = {v: hacer_variante(v, m, red) for v in variantes}
    tiempos = {v: [1e9] * len(lotes) for v in variantes}
    salidas = {}
    with torch.inference_mode():
        # calentamiento: primer lote de cada variante
        for v in variantes:
            fns[v](lotes[0][1], lotes[0][2])
        for rep in range(a.repeticiones):
            for v in variantes:
                res = []
                for i, (_, img, w) in enumerate(lotes):
                    t = time.perf_counter()
                    r = fns[v](img, w)
                    tiempos[v][i] = min(tiempos[v][i], time.perf_counter() - t)
                    res.append(r)
                salidas[v] = res
                print(f"  rep {rep + 1} {v}: {sum(tiempos[v]):.2f} s", flush=True)

        for vp in (a.perfil.split(",") if a.perfil else []):
            fn = fns.get(vp) or hacer_variante(vp, m, red)
            if red is not None:
                red.t_enc = red.t_paso = 0.0
                red.pasos = 0
            pr = cProfile.Profile()
            t = time.perf_counter()
            pr.enable()
            for _, img, w in lotes:
                fn(img, w)
            pr.disable()
            total = time.perf_counter() - t
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats(a.orden).print_stats(30)
            print(f"\n===== PERFIL {vp} =====\n" + s.getvalue())
            if red is not None and vp.startswith("ov"):
                print(f"PERFIL {vp}: total {total:.2f} s (con cProfile); encoder {red.t_enc:.2f} s, "
                      f"paso {red.t_paso:.2f} s en {red.pasos} pasos ({1000 * red.t_paso / max(1, red.pasos):.1f} ms/paso), "
                      f"resto Python {total - red.t_enc - red.t_paso:.2f} s")

    ref = variantes[0]
    print(f"\n{'variante':16s} {'s total':>8s} {'s/pág':>6s} {'×':>5s}  texto  prob  color")
    t_ref = sum(tiempos[ref])
    for v in variantes:
        dt = dp = dc = 0
        for ra, rb in zip(salidas[ref], salidas[v]):
            for x, y in zip(ra, rb):
                if texto(m, x[0]) != texto(m, y[0]):
                    dt += 1
                    if v != ref and dt <= 15:
                        print(f"    [{v}] {texto(m, x[0])!r} -> {texto(m, y[0])!r}")
                elif x[1] != y[1]:
                    dp += 1
                elif not all(torch.equal(p, q) for p, q in zip(x[2:], y[2:])):
                    dc += 1
        tot = sum(tiempos[v])
        print(f"{v:16s} {tot:8.2f} {tot / len(nombres):6.2f} {t_ref / tot:5.2f}  {dt:5d} {dp:5d} {dc:5d}")
    print(f"({n_lineas} líneas; texto/prob/color = líneas distintas de {ref}; prob y color solo si el texto coincide)")


if __name__ == "__main__":
    asyncio.run(main())
