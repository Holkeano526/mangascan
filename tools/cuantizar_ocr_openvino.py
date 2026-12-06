"""
Genera variantes cuantizadas del OCR 48px en OpenVINO (ocr48_enc / ocr48_paso) con NNCF.

Parte de los IR FP32 de tools/convertir_ocr_openvino.py y escribe, en OTRA carpeta, uno o
varios de estos modelos (los nombres se eligen luego con MANGASCAN_OCR_MODELOS="enc,paso"):

  ocr48_enc_int8   INT8 post-entrenamiento (pesos y activaciones), calibrado con líneas reales
  ocr48_enc_int8t  igual, con el modo "transformer" de NNCF (SmoothQuant, más capas en FP32)
  ocr48_enc_int8m  todo en INT8 con el preset MIXED (activaciones asimétricas)
  ocr48_enc_int8c  solo las convoluciones del ConvNeXt (MIXED); el transformer queda en FP32
  ocr48_enc_int8p  solo las convoluciones densas (MIXED); depthwise 7x7 y transformer en FP32
  ocr48_paso_int8  igual para el paso del decodificador
  ocr48_enc_w8     solo pesos en INT8 (nncf.compress_weights; las activaciones siguen en FP32)
  ocr48_paso_w8    igual para el paso
  ocr48_paso_w4    pesos de las capas lineales en INT4 (grupos de 64), la capa de salida en INT8

Calibración: lee páginas reales (PDF o carpeta de PNG) con DBNet + el OCR en OpenVINO FP32 y
guarda las entradas que reciben las dos redes (lotes del encoder y pasos del beam search).
Usa páginas que NO se vayan a usar luego para medir la pérdida. Los datos se guardan en
SALIDA/calib_ocr48.pkl y, si ya existe, se reutilizan sin cargar PyTorch: así cada paso cabe
en 4 GB (todo junto el OOM killer lo mataba). Lo más cómodo es una llamada por variante.

Requisitos: openvino (en la imagen) + nncf, solo para esto:
    pip install --target /tmp/nncf nncf

Uso en el NAS, en un contenedor APARTE (no toca el servicio):

    docker run --rm --memory 4g --cpus 2 --cpu-shares 512 --user 1000:100 \\
      -e HOME=/tmp -e OMP_NUM_THREADS=2 -e PYTHONPATH=/nncf \\
      -v /datos/appdata/mangascan/config:/config:ro \\
      -v /ruta/a/nncf:/nncf:ro -v /ruta/de/salida:/salida \\
      -v /datos/src/mangascan:/src:ro -v /ruta/a/un/pdf:/pdf:ro \\
      --entrypoint python mangascan-ai:latest /src/tools/cuantizar_ocr_openvino.py \\
        /pdf/tomo_ja.pdf:100-115 /pdf/tomo_es.pdf:40-55 --salida /salida --variantes enc_int8,paso_w8

Variables: MANGASCAN_OV_DIR (IR FP32 de partida, por defecto /config/models/openvino),
MANGASCAN_MODELS (modelos de manga-image-translator, por defecto /config/models).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import pickle
import random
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

VARIANTES = ("enc_int8", "enc_int8t", "enc_int8m", "enc_int8c", "enc_int8p",
             "paso_int8", "enc_w8", "paso_w8", "paso_w4")


class Grabadora:
    """Envuelve una red de OpenVINO y guarda (muestreadas) las entradas de cada llamada."""

    def __init__(self, red, prob_paso: float, max_paso: int):
        self.red = red
        self.enc, self.paso = [], []
        self.prob_paso, self.max_paso = prob_paso, max_paso
        self.rng = random.Random(0)
        self.vistos = 0

    def encoder(self, *x):
        self.enc.append(tuple(a.copy() for a in x))
        return self.red.encoder(*x)

    def paso_decoder(self, *x):
        # muestreo de reservorio: max_paso pasos repartidos por todas las páginas
        self.vistos += 1
        if self.rng.random() < self.prob_paso:
            if len(self.paso) < self.max_paso:
                self.paso.append(tuple(a.copy() for a in x))
            else:
                j = self.rng.randrange(self.vistos)
                if j < self.max_paso:
                    self.paso[j] = tuple(a.copy() for a in x)
        return self.red.paso_decoder(*x)


async def recoger(fuentes: list[str], prob_paso: float, max_paso: int):
    from manga_translator.utils.inference import ModelWrapper
    ModelWrapper._MODEL_DIR = os.environ.get("MANGASCAN_MODELS", "/config/models")
    import openvino as ov
    from manga_translator.config import Detector, OcrConfig
    from manga_translator.detection import dispatch as detectar
    from manga_translator.ocr.model_48px import Model48pxOCR

    from src.ocr_openvino import OCR48OpenVINO, beam_search
    from verificar_ocr_openvino import cargar_paginas

    pags = []
    for f in fuentes:  # "ruta.pdf:20-35" o una carpeta de PNG
        ruta, _, rango = f.rpartition(":") if ":" in Path(f).name else (f, "", "1-9999")
        pags += cargar_paginas(Path(ruta), rango)
    ocr = Model48pxOCR()
    await ocr.load("cpu")
    m = ocr.model
    graba = Grabadora(OCR48OpenVINO("CPU", None, ov.Core(), ("ocr48_enc", "ocr48_paso")), prob_paso, max_paso)
    m.infer_beam_batch_tensor = lambda img, w, beams_k=5, max_seq_length=255, **kw: beam_search(
        graba, m, img, w, beams_k, max_seq_length=max_seq_length)
    n = 0
    for nombre, img in pags:
        tl, _, _ = await detectar(Detector.default, img, 2048, 0.3, 0.5, 2.3, False, False, False, False, "cpu")
        n += len(tl)
        await ocr.recognize(img, tl, OcrConfig(), False)
    print(f"calibración: {len(pags)} páginas, {n} líneas, {len(graba.enc)} lotes del encoder, "
          f"{len(graba.paso)} pasos del decodificador", flush=True)
    return graba.enc, graba.paso


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuentes", nargs="+", help="PDF o carpeta de PNG para calibrar, con páginas: tomo.pdf:20-35")
    ap.add_argument("--salida", type=Path, required=True, help="carpeta para los modelos nuevos (no la de producción)")
    ap.add_argument("--variantes", default=",".join(VARIANTES))
    ap.add_argument("--max-pasos", type=int, default=64, help="pasos del decodificador para calibrar (cada uno ocupa decenas de MB)")
    ap.add_argument("--max-lotes", type=int, default=24, help="lotes del encoder para calibrar")
    a = ap.parse_args()

    variantes = [v for v in a.variantes.split(",") if v]
    for v in variantes:
        if v not in VARIANTES:
            sys.exit(f"variante desconocida: {v} (hay {', '.join(VARIANTES)})")
    base = Path(os.environ.get("MANGASCAN_OV_DIR", "/config/models/openvino"))
    if a.salida.resolve() == Path("/config/models/openvino").resolve():
        sys.exit("no se escribe en /config/models/openvino: genera en otra carpeta, compara y copia luego")
    a.salida.mkdir(parents=True, exist_ok=True)

    calib = a.salida / "calib_ocr48.pkl"
    if not calib.exists():
        t = time.time()
        enc_ds, paso_ds = asyncio.run(recoger(a.fuentes, 0.12, a.max_pasos))
        rng = random.Random(0)
        enc_ds = rng.sample(enc_ds, min(a.max_lotes, len(enc_ds)))
        with open(calib, "wb") as f:
            pickle.dump((enc_ds, paso_ds), f)
        print(f"datos de calibración en {time.time() - t:.0f}s -> {calib}; vuelve a llamar para cuantizar", flush=True)
        return  # se sale para liberar PyTorch y manga-image-translator antes de cuantizar
    with open(calib, "rb") as f:
        enc_ds, paso_ds = pickle.load(f)

    import nncf
    import openvino as ov
    from nncf.parameters import ModelType

    core = ov.Core()
    for v in variantes:
        red, tipo = v.split("_")
        transformer = tipo == "int8t" or red == "paso"
        modelo = core.read_model(str(base / f"ocr48_{red}.xml"))
        t = time.time()
        if tipo.startswith("int8"):
            ds = enc_ds if red == "enc" else paso_ds
            extra = {}
            if tipo in ("int8m", "int8c", "int8p"):
                extra["preset"] = nncf.QuantizationPreset.MIXED
            if tipo == "int8c":
                extra["ignored_scope"] = nncf.IgnoredScope(types=["MatMul"])
            elif tipo == "int8p":
                extra["ignored_scope"] = nncf.IgnoredScope(types=["MatMul", "GroupConvolution"])
            q = nncf.quantize(modelo, nncf.Dataset(ds), model_type=ModelType.TRANSFORMER if transformer else None,
                              subset_size=len(ds), fast_bias_correction=True, **extra)
        elif tipo == "w8":
            q = nncf.compress_weights(modelo, mode=nncf.CompressWeightsMode.INT8_ASYM)
        else:  # w4
            q = nncf.compress_weights(modelo, mode=nncf.CompressWeightsMode.INT4_SYM, group_size=64, ratio=1.0)
        ov.save_model(q, str(a.salida / f"ocr48_{v}.xml"), compress_to_fp16=False)
        tam = (a.salida / f"ocr48_{v}.bin").stat().st_size / 2**20
        print(f"ocr48_{v}: {time.time() - t:.0f}s, {tam:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
