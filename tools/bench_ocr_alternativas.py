"""
Banco de OCR alternativos (fuera de manga-image-translator) frente al `48px`.

Mide, con las MISMAS líneas que detecta DBNet, cuánto tarda y qué lee cada
candidato, y lo compara línea a línea con el `48px` que usa hoy MangaScan
(OCR rápido + OpenVINO CPU, según MANGASCAN_OCR_DEVICE).

Candidatos (ver docs/investigacion_ocr.md):
  48px        referencia: translator._run_ocr de la app (incluye colores).
  ctc48       48px CTC de manga-image-translator (ONNX de banned404), con colores.
  ppv6manga   PP-OCRv6 small rec ajustado a manga (fumetodev), CTC (entrada BGR).
  ppv6manga_rgb  el mismo con entrada RGB (da el mismo texto).
  ppocr_manga el de la app (src/ocr_ppocr.py): ppv6manga + colores estimados.
  ppv6        PP-OCRv6 small rec de serie (PaddlePaddle), CTC.
  ndl         NDLOCR-Lite PARSeq-tiny (Biblioteca Nacional de la Dieta), cascada 30/50/100.
  mocr25      manga-ocr 2025 (jzhang533, ONNX de l0wgear), voraz.

Todos corren en OpenVINO CPU con los hilos de OMP_NUM_THREADS.
Modelos esperados en --modelos (URL en docs/investigacion_ocr.md):
  ctc/mit48pxctc_ocr.onnx, ctc/alphabet-all-v5.txt
  ppv6m/ppocr-rec-v6-small-manga.onnx, ppv6/inference.onnx, ppv6/inference.yml
  ndl/parseq-ndl-24x{256-30,384-50,768-100}-*.onnx, ndl/NDLmoji.yaml
  mocr25/{encoder_model,decoder_model}.onnx, mocr25/vocab.txt

Cada candidato recorta las líneas igual que el `48px` (mismo agrupado y
dirección de `_generate_text_direction`, mismo `get_transformed_region`), a la
altura que pide su modelo. El tiempo por página incluye agrupado, recortes e
inferencia (como el del `48px`, que además incluye sus colores).

Uso (en un contenedor desechable con la imagen de mangascan-ai):

    python tools/bench_ocr_alternativas.py --imagenes /bench/paginas \
        --modelos /bench/modelos --candidatos 48px,ctc48,ppv6manga,ndl,mocr25 \
        --repeticiones 2 --salida /bench/salida

No traduce ni llama a ninguna API.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "tools"))

from bench_ocr import normalizar, similitud  # noqa: E402


def clave(pts) -> tuple:
    """Caja alineada de un cuadrilátero, para emparejar líneas entre modelos."""
    p = np.asarray(pts)
    return (int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max()))


def hilos() -> int:
    return int(os.environ.get("OMP_NUM_THREADS", "2") or 2)


# ─── Recortes ─────────────────────────────────────────────────────────────

def recorte_horizontal(q, d, img, alto):
    """Línea en horizontal (las verticales giradas 90° a la izquierda, como el 48px)."""
    return q.get_transformed_region(img, d, alto)


def recorte_natural(q, d, img, alto):
    """Línea en su orientación de lectura: las verticales quedan de pie."""
    import cv2
    r = q.get_transformed_region(img, d, alto)
    if d == "v":
        r = cv2.rotate(r, cv2.ROTATE_90_CLOCKWISE)
    return r


# ─── Candidatos ───────────────────────────────────────────────────────────

class Candidato:
    nombre = "?"

    def cargar(self, dir_modelos: Path) -> None:
        raise NotImplementedError

    def leer(self, img, quads) -> list[tuple[str, float]]:
        """quads: [(Quadrilateral, 'h'|'v')] -> [(texto, prob)] en el mismo orden."""
        raise NotImplementedError


CANDIDATOS: dict[str, type[Candidato]] = {}


def registrar(cls):
    CANDIDATOS[cls.nombre] = cls
    return cls


def _core_ov():
    import openvino as ov
    core = ov.Core()
    # Igual que ocr_openvino.py: la caché de formas dinámicas de OpenVINO 2026
    # en CPU reutiliza mal algún kernel tras muchas formas distintas.
    try:
        core.set_property("CPU", {"CPU_RUNTIME_CACHE_CAPACITY": "0"})
    except Exception:
        pass
    return core


def compilar_ov(ruta: Path):
    import openvino as ov
    core = _core_ov()
    return core.compile_model(str(ruta), "CPU", {
        "INFERENCE_NUM_THREADS": str(hilos()),
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": "f32",
    })


def _lotes_por_ancho(regiones, lote):
    """Índices agrupados en lotes de anchos parecidos (como el 48px)."""
    orden = sorted(range(len(regiones)), key=lambda i: regiones[i].shape[-1])
    return [orden[k:k + lote] for k in range(0, len(orden), lote)]


def _softmax(x, eje=-1):
    e = np.exp(x - x.max(eje, keepdims=True))
    return e / e.sum(eje, keepdims=True)


@registrar
class Ctc48(Candidato):
    """48px CTC de manga-image-translator exportado a ONNX (mismos pesos que `48px_ctc`).

    Copia model_48px_ctc._infer: recorte de alto 48 (RGB), (x-127.5)/127.5,
    lotes de 16 por ancho con relleno 4*(max+7)//4+128, CTC voraz,
    prob = exp(media del logprob) y umbral 0,5. También da colores.
    """
    nombre = "ctc48"
    umbral = 0.5

    def cargar(self, dir_modelos: Path) -> None:
        self.red = compilar_ov(dir_modelos / "ctc/mit48pxctc_ocr.onnx")
        self.dic = (dir_modelos / "ctc/alphabet-all-v5.txt").read_text(encoding="utf-8").splitlines()

    def leer(self, img, quads):
        regiones = [recorte_horizontal(q, d, img, 48) for q, d in quads]
        salida: list = [("", 0.0)] * len(regiones)
        for idx in _lotes_por_ancho([r.transpose(2, 0, 1) for r in regiones], 16):
            ancho = 4 * (max(regiones[i].shape[1] for i in idx) + 7) // 4 + 128
            x = np.zeros((len(idx), 48, ancho, 3), np.uint8)
            for j, i in enumerate(idx):
                x[j, :, :regiones[i].shape[1]] = regiones[i]
            t = (x.astype(np.float32) - 127.5) / 127.5
            logits = self.red(t.transpose(0, 3, 1, 2))[0]
            lp = np.log(_softmax(logits))
            for j, i in enumerate(idx):
                ind = lp[j].argmax(-1)
                texto, lps, prev = [], [], 0
                for k, c in enumerate(ind):
                    if c != prev and c != 0:
                        ch = self.dic[c]
                        texto.append(" " if ch == "<SP>" else ch)
                        lps.append(lp[j, k, c])
                    prev = c
                p = float(np.exp(np.mean(lps))) if lps else 0.0
                salida[i] = ("".join(texto), p if p >= self.umbral else 0.0)
        return salida


class _PPOCR(Candidato):
    """Reconocedor CTC de PaddleOCR (PP-OCRv6 small) en OpenVINO CPU.

    Preprocesado de PaddleOCR (RecResizeImg / resize_norm_img): BGR, alto 48,
    ancho proporcional, (x/255-0.5)/0.5 y relleno con 0 hasta el ancho del
    lote, que es como mínimo 320 (relación 320/48 de la configuración).
    Las verticales se giran 90° a la izquierda (como PaddleOCR y el 48px).
    CTC voraz: 0 = blanco, luego el diccionario y un espacio al final.
    Probabilidad = media del máximo de cada carácter emitido.
    """
    modelo = ""
    alto = 48
    lote = 8
    ancho_min = 320
    ancho_max = 3200
    bgr = True

    def cargar(self, dir_modelos: Path) -> None:
        import yaml
        self.red = compilar_ov(dir_modelos / self.modelo)
        yml = yaml.safe_load((dir_modelos / "ppv6/inference.yml").read_text(encoding="utf-8"))
        self.chars = ["<blank>"] + list(yml["PostProcess"]["character_dict"]) + [" "]

    def _tensor(self, r):
        import cv2
        h, w = r.shape[:2]
        nw = max(8, min(self.ancho_max, int(np.ceil(w * self.alto / max(1, h)))))
        r = cv2.resize(r, (nw, self.alto), interpolation=cv2.INTER_LINEAR)
        if self.bgr:
            r = r[:, :, ::-1]                              # RGB -> BGR (como PaddleOCR)
        x = r.astype(np.float32) / 127.5 - 1.0           # [-1, 1]
        return x.transpose(2, 0, 1)

    def leer(self, img, quads):
        regiones = [self._tensor(recorte_horizontal(q, d, img, self.alto)) for q, d in quads]
        salida: list = [("", 0.0)] * len(regiones)
        for idx in _lotes_por_ancho(regiones, self.lote):
            ancho = max(self.ancho_min, max(regiones[i].shape[2] for i in idx))
            x = np.zeros((len(idx), 3, self.alto, ancho), np.float32)
            for j, i in enumerate(idx):
                x[j, :, :, :regiones[i].shape[2]] = regiones[i]
            probs = self.red(x)[0]                        # [N, T, C] ya en softmax
            for j, i in enumerate(idx):
                salida[i] = self._ctc(probs[j])
        return salida

    def _ctc(self, p):
        ind = p.argmax(-1)
        mx = p.max(-1)
        texto, confs, prev = [], [], -1
        for t, c in enumerate(ind):
            if c != prev and c != 0 and c < len(self.chars):
                texto.append(self.chars[c])
                confs.append(float(mx[t]))
            prev = c
        return "".join(texto).strip(), (float(np.mean(confs)) if confs else 0.0)


@registrar
class PPOCRv6Manga(_PPOCR):
    nombre = "ppv6manga"
    modelo = "ppv6m/ppocr-rec-v6-small-manga.onnx"


@registrar
class PPOCRManga(Candidato):
    """El de la app (src/ocr_ppocr.py, MANGASCAN_OCR=ppocr_manga): ppv6manga + colores."""
    nombre = "ppocr_manga"

    def cargar(self, dir_modelos: Path) -> None:
        from src import ocr_ppocr
        self.m = ocr_ppocr
        d = dir_modelos / "ppv6m"
        self.lector = ocr_ppocr.LectorPPOCR(d / "ppocr-rec-v6-small-manga.onnx",
                                            ocr_ppocr.diccionario(dir_modelos / "ppv6/inference.yml"), hilos())

    def leer(self, img, quads):
        regiones = [recorte_horizontal(q, d, img, self.m.ALTO) for q, d in quads]
        return [(t, p, *[list(c) for c in self.m.colores(r)]) for r, (t, p) in zip(regiones, self.lector.leer(regiones))]


@registrar
class PPOCRv6MangaRGB(PPOCRv6Manga):
    """Igual, con la entrada en RGB (lo que dice la ficha del modelo)."""
    nombre = "ppv6manga_rgb"
    bgr = False


@registrar
class PPOCRv6(_PPOCR):
    nombre = "ppv6"
    modelo = "ppv6/inference.onnx"


@registrar
class NDLOCRLite(Candidato):
    """NDLOCR-Lite PARSeq-tiny (ndl-lab/ndlocr-lite, src/parseq.py y ocr.py).

    Entrada fija [1,3,24,W]: la línea en horizontal (las verticales giradas a
    la izquierda), estirada a 24xW sin conservar la proporción, RGB, x/127.5-1.
    Salida: argmax por posición, se corta en el 0 y se mapea con charlist[i-1].
    Cascada como process_cascade: modelo de 30 caracteres; si lee >= 25, se
    repite con el de 50; si lee >= 45, con el de 100.
    """
    nombre = "ndl"

    def cargar(self, dir_modelos: Path) -> None:
        import yaml
        d = dir_modelos / "ndl"
        self.redes = []
        for patron, limite in (("24x256-30", 25), ("24x384-50", 45), ("24x768-100", 10**9)):
            ruta = next(d.glob(f"parseq-ndl-{patron}-*.onnx"))
            red = compilar_ov(ruta)
            ancho = int(red.inputs[0].get_partial_shape()[3].get_length())
            self.redes.append((red, ancho, limite))
        self.chars = yaml.safe_load((d / "NDLmoji.yaml").read_text(encoding="utf-8"))["model"]["charset_train"]

    def _una(self, r, red, ancho):
        import cv2
        x = cv2.resize(r, (ancho, 24), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 127.5 - 1.0
        p = _softmax(red(x.transpose(2, 0, 1)[None])[0][0])
        ind = p.argmax(-1)
        fin = np.where(ind == 0)[0]
        fin = fin[0] if fin.size else len(ind)
        texto = "".join(self.chars[i - 1] for i in ind[:fin])
        for sig in "、。":
            texto = texto.replace(f" {sig}", sig).replace(f"{sig} ", sig)
        conf = float(np.mean(p.max(-1)[:fin + 1])) if fin < len(ind) else float(np.mean(p.max(-1)))
        return texto, conf

    def leer(self, img, quads):
        salida = []
        for q, d in quads:
            r = recorte_horizontal(q, d, img, 48)
            for red, ancho, limite in self.redes:
                texto, conf = self._una(r, red, ancho)
                if len(texto) < limite:
                    break
            salida.append((texto, conf))
        return salida


@registrar
class MangaOcr2025(Candidato):
    """manga-ocr 2025 (jzhang533/manga-ocr-base-2025, ONNX de l0wgear) en OpenVINO CPU.

    Encoder ViT pequeño (224x224, gris replicado a RGB, (x/255-0.5)/0.5) y
    decoder BERT de caracteres (vocab 6144, inicio 2, fin 3). La línea va en
    su orientación de lectura (verticales de pie), como en manga-ocr.
    Decodificación VORAZ sin caché de claves/valores (la exportación no la
    trae): es el caso más rápido posible; el original usa 4 haces.
    Posprocesado de manga_ocr.post_process.
    """
    nombre = "mocr25"
    max_tokens = 300
    inicio, fin = 2, 3

    def cargar(self, dir_modelos: Path) -> None:
        d = dir_modelos / "mocr25"
        self.enc = compilar_ov(d / "encoder_model.onnx")
        self.dec = compilar_ov(d / "decoder_model.onnx")
        self.vocab = (d / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self.especiales = {i for i, t in enumerate(self.vocab) if t.startswith("[") and t.endswith("]")}

    @staticmethod
    def _pixel(r):
        from PIL import Image
        im = Image.fromarray(r).convert("L").convert("RGB").resize((224, 224), Image.BILINEAR)
        return (np.asarray(im, np.float32) / 127.5 - 1.0).transpose(2, 0, 1)

    def leer(self, img, quads):
        if not quads:
            return []
        x = np.stack([self._pixel(recorte_natural(q, d, img, 48)) for q, d in quads])
        salida = []
        for k in range(0, len(x), 8):
            salida.extend(self._voraz(self.enc({"pixel_values": x[k:k + 8]})[0]))
        return salida

    def _voraz(self, oculto):
        n = oculto.shape[0]
        ids = np.full((n, 1), self.inicio, np.int64)
        vivo = np.ones(n, bool)
        toks = [[] for _ in range(n)]
        confs = [[] for _ in range(n)]
        for _ in range(self.max_tokens):
            p = _softmax(self.dec({"input_ids": ids, "encoder_hidden_states": oculto})[0][:, -1, :])
            sig = p.argmax(-1)
            for i in np.flatnonzero(vivo):
                confs[i].append(float(p[i, sig[i]]))
                if sig[i] == self.fin:
                    vivo[i] = False
                else:
                    toks[i].append(int(sig[i]))
            if not vivo.any():
                break
            ids = np.concatenate([ids, np.where(vivo, sig, 0)[:, None]], 1)
        res = []
        for i in range(n):
            texto = "".join(self.vocab[t].replace("##", "") for t in toks[i] if t not in self.especiales)
            res.append((self._post(texto), float(np.mean(confs[i])) if confs[i] else 0.0))
        return res

    @staticmethod
    def _post(texto: str) -> str:
        import re
        import jaconv
        texto = "".join(texto.split()).replace("…", "...")
        texto = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", texto)
        return jaconv.h2z(texto, ascii=True, digit=True)


# ─── Banco ────────────────────────────────────────────────────────────────

UMBRAL_PROB = 0.2   # el 48px descarta las líneas por debajo (config.prob)


async def banco(args) -> dict:
    import torch
    from PIL import Image

    torch.set_num_threads(hilos())
    from src.translator_engine import TraductorMangaOptimizado
    from manga_translator import Context
    from manga_translator.ocr.common import CommonOCR
    from manga_translator.utils import load_image

    imagenes = sorted(p for p in Path(args.imagenes).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    candidatos = [c.strip() for c in args.candidatos.split(",") if c.strip()]
    motor = TraductorMangaOptimizado(api_key="")
    traductor = motor._get_translator()
    cfg = motor._get_config("detect")

    # 1) Detección una vez por página (la comparten todos los candidatos)
    paginas = {}
    for p in imagenes:
        img = Image.open(p)
        ctx = Context()
        ctx.input = ctx.upscaled = ctx.img_colorized = img
        ctx.img_rgb, ctx.img_alpha = load_image(img)
        ctx.textlines, ctx.mask_raw, ctx.mask = await traductor._run_detection(cfg, ctx)
        paginas[p.name] = ctx
        print(f"  detección {p.name}: {len(ctx.textlines)} líneas", flush=True)

    res = {"candidatos": candidatos, "paginas": list(paginas), "hilos": hilos(), "por_candidato": {}}
    for nombre in candidatos:
        print(f"\n== {nombre} ==", flush=True)
        if nombre == "48px":
            async def ocr(ctx):
                c = copy.copy(ctx)
                c.textlines = copy.deepcopy(ctx.textlines)
                return {clave(b.pts if hasattr(b, "pts") else b.lines[0]):
                        (b.text, float(b.prob), [b.fg_r, b.fg_g, b.fg_b], [b.bg_r, b.bg_g, b.bg_b])
                        for b in await traductor._run_ocr(cfg, c)}
        else:
            cand = CANDIDATOS[nombre]()
            t0 = time.perf_counter()
            cand.cargar(Path(args.modelos))
            print(f"  carga {time.perf_counter() - t0:.1f} s", flush=True)

            async def ocr(ctx, cand=cand):
                quads = list(CommonOCR._generate_text_direction(None, ctx.textlines))
                leidas = cand.leer(ctx.img_rgb, quads)
                return {clave(q.pts): tuple(l) for (q, _), l in zip(quads, leidas) if l[0] and l[1] >= UMBRAL_PROB}

        # Calentamiento (compilación / primera carga) con la primera página
        t0 = time.perf_counter()
        await ocr(next(iter(paginas.values())))
        carga = time.perf_counter() - t0
        por_pag = {}
        for nom, ctx in paginas.items():
            tiempos, lineas = [], None
            for _ in range(max(1, args.repeticiones)):
                t0 = time.perf_counter()
                lineas = await ocr(ctx)
                tiempos.append(time.perf_counter() - t0)
            por_pag[nom] = {"s": min(tiempos), "detectadas": len(ctx.textlines),
                            "lineas": {json.dumps(k): v for k, v in lineas.items()}}
            print(f"  {nom}: {min(tiempos):.2f} s, {len(lineas)}/{len(ctx.textlines)} líneas", flush=True)
        res["por_candidato"][nombre] = {"calentamiento_s": carga, "paginas": por_pag}
        Path(args.salida).mkdir(parents=True, exist_ok=True)
        (Path(args.salida) / "resultados.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def colores_render(fg, bg):
    """Como TextBlock.get_font_colors (adjust_bg_color): si el fondo apenas se
    distingue del texto (el 48px lo da igual al texto cuando no hay contorno),
    el render usa blanco o negro según lo oscuro que sea el texto."""
    try:
        from manga_translator.utils.generic2 import color_difference   # CIE76, el del render
        dif = color_difference(fg, bg)
    except ImportError:   # --resumir fuera del contenedor: aproximación
        dif = max(abs(int(x) - int(y)) for x, y in zip(fg, bg))
    if dif < 30:
        bg = [255, 255, 255] if sum(fg) / 3 <= 127 else [0, 0, 0]
    return list(fg), list(bg)


def resumir(res: dict, salida: Path, referencia: str = "48px") -> str:
    ref = res["por_candidato"][referencia]["paginas"]
    filas = ["| Candidato | OCR s/página | ms/línea | Líneas con texto | Iguales al 48px | Distintas | Solo 48px | Solo candidato | Parecido medio | Colores distintos |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    tsv = ["candidato\tpagina\tcaja\t48px\tcandidato\tparecido"]
    for nombre, datos in res["por_candidato"].items():
        pags = datos["paginas"]
        t = [p["s"] for p in pags.values()]
        n_det = sum(p["detectadas"] for p in pags.values())
        n_txt = sum(len(p["lineas"]) for p in pags.values())
        iguales = distintas = solo_ref = solo_cand = 0
        sims = []
        col_dist = col_n = 0
        for pag, p in pags.items():
            a, b = ref[pag]["lineas"], p["lineas"]
            for k in sorted(set(a) | set(b)):
                ta = a.get(k, ["", 0])[0]
                tb = b.get(k, ["", 0])[0]
                if nombre == referencia:
                    continue
                s = similitud(ta, tb)
                sims.append(s)
                if k in a and k in b and len(a[k]) > 2 and len(b[k]) > 2:
                    # Colores con los que pinta el render, a más de 64 niveles en algún canal
                    col_n += 1
                    ca, cb = colores_render(*a[k][2:4]), colores_render(*b[k][2:4])
                    col_dist += any(abs(x - y) > 64 for i in (0, 1) for x, y in zip(ca[i], cb[i]))
                if k in a and k in b:
                    if normalizar(ta).replace(" ", "") == normalizar(tb).replace(" ", ""):
                        iguales += 1
                        continue
                    distintas += 1
                elif k in a:
                    solo_ref += 1
                else:
                    solo_cand += 1
                tsv.append(f"{nombre}\t{pag}\t{k}\t{ta}\t{tb}\t{s:.2f}")
        par = f"{statistics.mean(sims):.2f}" if sims else "—"
        cols = f"{col_dist}/{col_n}" if col_n else "—"
        if nombre == referencia:
            filas.append(f"| `{nombre}` (referencia) | {statistics.mean(t):.2f} | {1000 * sum(t) / max(1, n_det):.0f} | {n_txt}/{n_det} | — | — | — | — | — | — |")
        else:
            filas.append(f"| `{nombre}` | {statistics.mean(t):.2f} | {1000 * sum(t) / max(1, n_det):.0f} | {n_txt}/{n_det} | "
                         f"{iguales} | {distintas} | {solo_ref} | {solo_cand} | {par} | {cols} |")
    texto = f"Páginas: {len(res['paginas'])} · hilos: {res['hilos']}\n\n" + "\n".join(filas) + "\n"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "resumen.md").write_text(texto, encoding="utf-8")
    (salida / "diferencias.tsv").write_text("\n".join(tsv), encoding="utf-8")
    return texto


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagenes", help="carpeta con las páginas (png/jpg)")
    ap.add_argument("--modelos", default="/bench/modelos", help="carpeta con los modelos de los candidatos")
    ap.add_argument("--candidatos", default="48px,ctc48,ppv6manga,ppv6,ndl,mocr25")
    ap.add_argument("--repeticiones", type=int, default=2)
    ap.add_argument("--salida", default="bench_ocr_alt")
    ap.add_argument("--resumir", help="solo rehace resumen.md/diferencias.tsv desde un resultados.json")
    args = ap.parse_args()
    if args.resumir:
        res = json.loads(Path(args.resumir).read_text(encoding="utf-8"))
        print(resumir(res, Path(args.resumir).parent))
        return
    os.environ.setdefault("MANGASCAN_DETECTOR", "pytorch")
    res = asyncio.run(banco(args))
    print()
    print(resumir(res, Path(args.salida)))


if __name__ == "__main__":
    main()
