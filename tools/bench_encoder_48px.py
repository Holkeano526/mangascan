"""
Banco del ENCODER del OCR 48px (OpenVINO) con los lotes reales de producción.

Dos pasos, en un contenedor desechable con la imagen de mangascan-ai:

1. grabar: corre detección + OCR (el modo de MANGASCAN_OCR, p. ej. ppocr_mixto) sobre una
   carpeta de PNG con la tubería del servicio (TraductorMangaOptimizado) y guarda cada lote
   que llega al 48px de OpenVINO (imagen en uint8, anchos) y su resultado.

       python tools/bench_encoder_48px.py grabar /pags --salida /out/lotes.pkl

2. repetir: vuelve a leer esos lotes con variantes del encoder y compara el resultado (tokens,
   probabilidad y colores) bit a bit con la primera variante. Mide el tiempo dentro del
   encoder, del paso del decodificador y total, y cuenta las columnas codificadas.

       python tools/bench_encoder_48px.py repetir /out/lotes.pkl \\
           --variantes "base;enc.CPU_RUNTIME_CACHE_CAPACITY=5000;margen=160;enc=ocr48_enc_int8m"

Cada variante es una lista "clave=valor" separada por "@":
  base                    lo que hay en producción
  enc=NOMBRE / paso=NOMBRE IR del encoder / del paso en MANGASCAN_OV_DIR (o --dir-extra)
  margen=N                MANGASCAN_OCR_MARGEN (px de relleno a la derecha de cada línea)
  corte=0                 sin el corte de líneas que ya no pueden pasar el umbral (MANGASCAN_OCR_CORTE)
  CLAVE=VALOR             propiedad de OpenVINO; con "enc." o "paso." delante, solo para esa red
  torch                   el beam search de PyTorch (ocr_rapido), como el retroceso de producción

Las variantes se intercalan (ronda a ronda) para que el calor del NAS las afecte por igual.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
for _mit in (Path("/app/manga-image-translator"), RAIZ / "manga-image-translator"):
    if _mit.is_dir():
        sys.path.insert(0, str(_mit))
        break


def _a_uint8(img):
    """Tensor normalizado (x - 127.5) / 127.5 -> uint8, comprobando que se recupera exacto."""
    import numpy as np
    x = img.detach().cpu().numpy()
    u = np.rint(x * 127.5 + 127.5).astype(np.uint8)
    assert np.array_equal(_de_uint8(u), x), "la imagen no se recupera exacta desde uint8"
    return u


def _de_uint8(u):
    import numpy as np
    return (u.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)


def _firma(ret):
    """(tokens, prob, colores) de cada línea de un resultado de infer_beam_batch_tensor."""
    out = []
    for toks, prob, fg, bg, fgi, bgi in ret:
        out.append((tuple(int(t) for t in toks), float(prob),
                    tuple(round(float(v), 6) for t in (fg, bg, fgi, bgi) for v in t.reshape(-1).tolist())))
    return out


async def grabar(a) -> int:
    from manga_translator.utils.inference import ModelWrapper
    ModelWrapper._MODEL_DIR = os.environ.get("MANGASCAN_MODELS", "/config/models")
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from src import ocr_decodificacion, ocr_rapido
    from src.translator_engine import TraductorMangaOptimizado

    lotes, pagina = [], [""]
    original = ocr_decodificacion.beam_search_ov

    def beam_search_ov(red, model, img, img_widths, *args, **kw):
        lote = {"pagina": pagina[0], "img": _a_uint8(img), "anchos": list(img_widths)}
        try:
            r = original(red, model, img, img_widths, *args, **kw)
            lote["ref"] = _firma(r)
            return r
        except Exception as e:
            lote["error"] = str(e)
            raise
        finally:
            lotes.append(lote)

    ocr_decodificacion.beam_search_ov = beam_search_ov  # ocr_openvino lo importa al cargar el OCR
    rutas = sorted(Path(a.paginas).glob("*.png"))
    tr = TraductorMangaOptimizado("x")
    tr._get_translator()
    ocr_rapido.fijar_hilos(ocr_rapido.hilos_env())
    for ruta in rutas:
        pagina[0] = ruta.stem
        await tr.detectar_lineas(ruta)
        await tr._leer(ruta)
        tr.liberar_contexto(ruta.name)
    Path(a.salida).write_bytes(pickle.dumps(lotes))
    n = sum(len(x["anchos"]) for x in lotes)
    print(f"{len(rutas)} páginas, {len(lotes)} lotes, {n} líneas al 48px, "
          f"{sum('error' in x for x in lotes)} con error -> {a.salida}")
    return 0


class Cronometro:
    def __init__(self, red):
        self.red = red
        self.dispositivo = getattr(red, "dispositivo", "CPU")
        self.reset()

    def reset(self):
        self.t_enc = self.t_paso = 0.0
        self.n_enc = self.n_paso = self.columnas = 0

    def encoder(self, img, *x):
        t = time.perf_counter()
        r = self.red.encoder(img, *x)
        self.t_enc += time.perf_counter() - t
        self.n_enc += 1
        self.columnas += img.shape[0] * img.shape[3]
        return r

    def paso_decoder(self, *x):
        t = time.perf_counter()
        r = self.red.paso_decoder(*x)
        self.t_paso += time.perf_counter() - t
        self.n_paso += 1
        return r


def _variante(texto: str):
    """'clave=valor@...' -> (nombres, extra de OpenVINO, entorno, torch)."""
    nombres, extra, entorno, torch_ = ["ocr48_enc", "ocr48_paso"], {}, {}, False
    for o in texto.split("@"):
        o = o.strip()
        if not o or o == "base":
            continue
        if o == "torch":
            torch_ = True
            continue
        k, _, v = o.partition("=")
        if k == "enc":
            nombres[0] = v
        elif k == "paso":
            nombres[1] = v
        elif k == "margen":
            entorno["MANGASCAN_OCR_MARGEN"] = v
        elif k == "corte":
            entorno["MANGASCAN_OCR_CORTE"] = v
        else:
            extra[k] = int(v) if v.lstrip("-").isdigit() else v
    return nombres, extra, entorno, torch_


async def repetir(a) -> int:
    import numpy as np
    import torch
    from manga_translator.utils.inference import ModelWrapper
    ModelWrapper._MODEL_DIR = os.environ.get("MANGASCAN_MODELS", "/config/models")
    import openvino as ov
    from manga_translator.ocr.model_48px import Model48pxOCR

    from src import ocr_decodificacion
    from src.ocr_openvino import OCR48OpenVINO
    from src.ocr_rapido import aplicar, fijar_hilos, hilos_env

    aplicar()
    fijar_hilos(hilos_env())
    lotes = pickle.loads(Path(a.lotes).read_bytes())
    if a.solo_paginas:
        pref = tuple(a.solo_paginas.split(","))
        lotes = [x for x in lotes if x["pagina"].startswith(pref)]
    ocr = Model48pxOCR()
    await ocr.load("cpu")
    m = ocr.model
    m._mangascan_umbral = a.umbral   # como ocr_etapa: umbral de descarte (config.prob)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    core = ov.Core()
    variantes = [v.strip() for v in a.variantes.split(";") if v.strip()]
    redes = {}
    for v in variantes:
        nombres, extra, entorno, es_torch = _variante(v)
        if es_torch:
            redes[v] = None
            continue
        d = Path(a.dir_extra) if a.dir_extra and any(
            (Path(a.dir_extra) / f"{n}.xml").exists() for n in nombres) else None
        redes[v] = Cronometro(OCR48OpenVINO("CPU", d, core, tuple(nombres), extra))
    print(f"{len(lotes)} lotes, {sum(len(x['anchos']) for x in lotes)} líneas; variantes: {variantes}", flush=True)

    def correr(v, lote):
        _, _, entorno, _ = _variante(v)
        previo = {k: os.environ.get(k) for k in entorno}
        os.environ.update(entorno)
        img = torch.from_numpy(_de_uint8(lote["img"]))
        try:
            with torch.inference_mode():
                if redes[v] is None:
                    return _firma(m.infer_beam_batch_tensor(img, lote["anchos"], beams_k=5, max_seq_length=255)), None
                return _firma(ocr_decodificacion.beam_search_ov(redes[v], m, img, lote["anchos"], 5,
                                                                max_seq_length=255)), None
        except Exception as e:
            return None, str(e)
        finally:
            for k, val in previo.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val

    # Calentar cada variante con el primer lote
    for v in variantes:
        correr(v, lotes[0])
    tiempos = {v: [] for v in variantes}
    enc = {v: [] for v in variantes}
    paso = {v: [] for v in variantes}
    cols = {v: 0 for v in variantes}
    llamadas = {v: 0 for v in variantes}
    salidas = {v: [None] * len(lotes) for v in variantes}
    errores = {v: {} for v in variantes}
    for r in range(a.rondas):
        for v in (variantes if r % 2 == 0 else variantes[::-1]):
            c = redes[v]
            if c is not None:
                c.reset()
            t = time.perf_counter()
            for i, lote in enumerate(lotes):
                salidas[v][i], err = correr(v, lote)
                if err:
                    errores[v][i] = err
            tiempos[v].append(time.perf_counter() - t)
            if c is not None:
                enc[v].append(c.t_enc)
                paso[v].append(c.t_paso)
                cols[v], llamadas[v] = c.columnas, c.n_enc
        print(f"ronda {r + 1}/{a.rondas} hecha", flush=True)

    ref = variantes[0]
    print(f"\nLíneas por debajo de {a.umbral} (descartadas) en las dos variantes: no cuentan como distintas.")
    print(f"{'variante':55s} {'total':>7s} {'encoder':>8s} {'paso':>7s} {'llam.':>6s} {'columnas':>9s}  dif. texto / prob / color / error")
    for v in variantes:
        dt = dp = dc = 0
        for i, (x, y) in enumerate(zip(salidas[ref], salidas[v])):
            if x is None or y is None:
                continue
            for lx, ly in zip(x, y):
                if lx[1] < a.umbral and ly[1] < a.umbral:
                    continue            # descartada en las dos: da igual lo que leyera
                if lx[0] != ly[0]:
                    dt += 1
                elif lx[1] != ly[1]:
                    dp += 1
                elif lx[2] != ly[2]:
                    dc += 1
        med = lambda xs: f"{min(xs):7.2f}" if xs else "    -  "
        print(f"{v[:55]:55s} {med(tiempos[v])} {med(enc[v]):>8s} {med(paso[v]):>7s} {llamadas[v]:6d} {cols[v]:9d}  "
              f"{dt} / {dp} / {dc} / {len(errores[v])}", flush=True)
    for v in variantes[1:]:
        for i, (x, y) in enumerate(zip(salidas[ref], salidas[v])):
            if x is None or y is None:
                if (x is None) != (y is None):
                    print(f"  [{v}] lote {i} ({lotes[i]['pagina']}): error {errores[ref].get(i)!r} -> {errores[v].get(i)!r}")
                continue
            for j, (lx, ly) in enumerate(zip(x, y)):
                if lx[1] < a.umbral and ly[1] < a.umbral:
                    continue
                if lx[0] != ly[0] or (lx[1] < a.umbral) != (ly[1] < a.umbral):
                    print(f"  [{v}] {lotes[i]['pagina']} lote {i} línea {j} (ancho {lotes[i]['anchos'][j]}): "
                          f"{_texto(m, lx[0])!r} ({lx[1]:.3f}) -> {_texto(m, ly[0])!r} ({ly[1]:.3f})")
    for v in variantes:
        for i, e in errores[v].items():
            print(f"  error [{v}] lote {i} ({lotes[i]['pagina']}, anchos {lotes[i]['anchos']}): {e}")
    if a.salida:
        Path(a.salida).write_bytes(pickle.dumps({"variantes": variantes, "salidas": salidas, "tiempos": tiempos,
                                                 "enc": enc, "paso": paso, "errores": errores}))
    return 0


def _texto(m, toks):
    d = m.dictionary
    return "".join(d[t] if t < len(d) else "?" for t in toks if t not in (0, 1, 2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    g = sub.add_parser("grabar")
    g.add_argument("paginas", help="carpeta con PNG")
    g.add_argument("--salida", required=True)
    r = sub.add_parser("repetir")
    r.add_argument("lotes")
    r.add_argument("--variantes", default="base")
    r.add_argument("--rondas", type=int, default=2)
    r.add_argument("--dir-extra", help="carpeta con IR adicionales (p. ej. los cuantizados)")
    r.add_argument("--solo-paginas", help="prefijos de página separados por comas (p. ej. ja_)")
    r.add_argument("--umbral", type=float, default=0.2,
                   help="umbral de descarte (config.prob): las líneas por debajo en las dos variantes cuentan como iguales")
    r.add_argument("--salida")
    a = ap.parse_args()
    return asyncio.run(grabar(a) if a.orden == "grabar" else repetir(a))


if __name__ == "__main__":
    sys.exit(main())
