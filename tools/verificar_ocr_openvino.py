"""
Verifica el OCR 48px en OpenVINO contra PyTorch: mismo texto y tiempo por página.

Detecta las líneas de texto UNA vez (DBNet en PyTorch) y luego lee cada página con cada
modo pedido. El primer modo es la referencia; para los demás cuenta las líneas con texto
o color distinto y las muestra.

    python tools/verificar_ocr_openvino.py tomo.pdf --paginas 3-12 --modos torch,CPU,GPU,GPU:f16

Modos: torch (PyTorch con ocr_rapido.py, como en producción), CPU (OpenVINO CPU), GPU (iGPU, FP32), GPU:f16 (iGPU, FP16).

En el NAS (Tiger Lake), en un contenedor APARTE que no toca el servicio. Necesita /dev/dri
y el grupo render para la GPU, y los IR generados con tools/convertir_ocr_openvino.py:

    docker run --rm --memory 4g --cpus 4 --cpu-shares 512 --user 1000:100 \
      --device /dev/dri --group-add 992 -e HOME=/tmp -e OMP_NUM_THREADS=4 \
      -v /datos/appdata/mangascan/config:/config \
      -v /datos/src/mangascan:/src:ro -v /ruta/a/un/pdf:/pdf:ro \
      --entrypoint python mangascan-ai:latest /src/tools/verificar_ocr_openvino.py \
        /pdf/tomo.pdf --paginas 3-12 --modos torch,CPU,GPU,GPU:f16

Variables: MANGASCAN_OV_DIR (carpeta de los IR, por defecto /config/models/openvino),
MANGASCAN_MODELS (carpeta de modelos de manga-image-translator, por defecto /config/models).
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
for _mit in (Path("/app/manga-image-translator"), RAIZ / "manga-image-translator"):
    if _mit.is_dir():
        sys.path.insert(0, str(_mit))
        break


def cargar_paginas(ruta: Path, rango: str):
    import fitz
    import numpy as np
    from PIL import Image

    from src.pdf_extractor import zoom_nativo

    a, _, b = rango.partition("-")
    ini, fin = int(a), int(b or a)
    paginas = []
    if ruta.suffix.lower() == ".pdf":
        doc = fitz.open(ruta)
        for i in range(ini - 1, min(fin, len(doc))):
            pg = doc[i]
            z = zoom_nativo(pg, 250 / 72)
            pix = pg.get_pixmap(matrix=fitz.Matrix(z, z))
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
            paginas.append((f"p{i + 1:03d}", np.ascontiguousarray(img)))
    else:
        for f in sorted(ruta.glob("*.png"))[ini - 1:fin]:
            paginas.append((f.stem, np.array(Image.open(f).convert("RGB"))))
    return paginas


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", type=Path, help="PDF o carpeta con PNG")
    ap.add_argument("--paginas", default="1-10")
    ap.add_argument("--modos", default="torch,CPU,GPU")
    ap.add_argument("--repeticiones", type=int, default=1, help="se queda con el mejor tiempo por página")
    a = ap.parse_args()

    from manga_translator.utils.inference import ModelWrapper
    ModelWrapper._MODEL_DIR = os.environ.get("MANGASCAN_MODELS", "/config/models")
    import openvino as ov
    from manga_translator.config import Detector, OcrConfig
    from manga_translator.detection import dispatch as detectar
    from manga_translator.ocr.model_48px import Model48pxOCR

    from src.ocr_openvino import OCR48OpenVINO, beam_search
    from src.ocr_rapido import aplicar as aplicar_ocr_rapido

    # La referencia "torch" es el PyTorch de producción: el beam search rápido de
    # ocr_rapido.py (mismo texto bit a bit que el original). MANGASCAN_OCR_RAPIDO=0 lo quita.
    aplicar_ocr_rapido()

    paginas = cargar_paginas(a.entrada, a.paginas)
    print(f"{len(paginas)} páginas; dispositivos OpenVINO: {ov.Core().available_devices}", flush=True)
    lineas = {}
    for nombre, img in paginas:
        tl, _, _ = await detectar(Detector.default, img, 2048, 0.3, 0.5, 2.3, False, False, False, False, "cpu")
        lineas[nombre] = tl
    print(f"{sum(len(v) for v in lineas.values())} líneas detectadas", flush=True)

    ocr = Model48pxOCR()
    await ocr.load("cpu")
    m = ocr.model
    original = m.infer_beam_batch_tensor
    core = ov.Core()
    resultados = {}
    for modo in a.modos.split(","):
        disp, _, prec = modo.partition(":")
        if modo == "torch":
            m.infer_beam_batch_tensor = original
        else:
            os.environ["MANGASCAN_OCR_PRECISION"] = prec or "f32"
            try:
                red = OCR48OpenVINO(disp, None, core)
            except Exception as e:
                print(f"{modo}: no disponible ({e})")
                continue
            m.infer_beam_batch_tensor = (lambda red: lambda img, w, beams_k=5, max_seq_length=255, **kw:
                                         beam_search(red, m, img, w, beams_k, max_seq_length=max_seq_length))(red)
        tiempos, textos = {}, {}
        for _ in range(a.repeticiones):
            for nombre, img in paginas:
                q = copy.deepcopy(lineas[nombre])
                t = time.perf_counter()
                await ocr.recognize(img, q, OcrConfig(), False)
                tiempos[nombre] = min(tiempos.get(nombre, 1e9), time.perf_counter() - t)
                textos[nombre] = [(x.text, x.fg_r, x.fg_g, x.fg_b, x.bg_r, x.bg_g, x.bg_b) for x in q]
        resultados[modo] = textos
        total = sum(tiempos.values())
        print(f"{modo:8s} {total:7.2f} s en total, {total / len(paginas):.2f} s/página", flush=True)

    modos = list(resultados)
    ref = resultados[modos[0]]
    for modo in modos[1:]:
        n = dif = difc = 0
        for nombre in ref:
            for x, y in zip(ref[nombre], resultados[modo][nombre]):
                n += 1
                if x[0] != y[0]:
                    dif += 1
                    print(f"  [{modo}] {nombre}: {x[0]!r} -> {y[0]!r}")
                elif x[1:] != y[1:]:
                    difc += 1
        print(f"{modo}: {n} líneas, {dif} con texto distinto, {difc} con color distinto de {modos[0]}")


if __name__ == "__main__":
    asyncio.run(main())
