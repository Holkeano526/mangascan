"""
Convierte el OCR "48px" de manga-image-translator (ocr_ar_48px.ckpt) a OpenVINO IR
para src/ocr_openvino.py. Genera dos modelos FP32:

  ocr48_enc.xml   backbone ConvNeXt + 4 capas transformer del encoder, y además las
                  claves/valores de la memoria para la atención cruzada de las 5 capas del
                  decodificador (el original las recalcula en CADA paso; son constantes).
      entradas: img [N,3,48,W] (-1..1), mask [N,Wf] bool (True = relleno),
                qc, qs, kc, ks [Wf,80] tablas de posición XPOS (ver src/ocr_openvino.py)
      salidas:  kmem, vmem [N,5,4,Wf,80]

  ocr48_paso.xml  UN paso del decodificador (5 capas) + log_softmax + top-5.
      entradas: tok [B] int64 (último carácter de cada haz)
                kcache, vcache [B,5,T,320]  proyecciones K/V de los pasos anteriores
                kmem, vmem [Nr,5,4,Wf,80]   memoria de cada muestra (B = Nr x haces)
                mask [Nr,Wf] bool
                qc, qs [1,80] / kc, ks [T+1,80]  tablas XPOS del paso
      salidas:  topk_val [B,5], topk_idx [B,5], knew, vnew [B,5,320], salida [B,320]

Las tablas XPOS se pasan como entradas porque dependen de la longitud y de la posición:
al trazar el modelo con ellas dentro, OpenVINO las congela con la forma del ejemplo y el
resultado es erróneo para otras longitudes.

El cálculo es el mismo que OCR.encoder_forward/decoder_forward de model_48px.py (mismas
capas y pesos); solo se evita repetir trabajo. El bucle de beam search sigue en Python.
El IR no depende del sistema operativo: se puede generar en Windows/Linux y copiar al NAS.

Uso (con manga-image-translator importable, p. ej. dentro del contenedor):

    python tools/convertir_ocr_openvino.py \
        --ckpt /config/models/ocr/ocr_ar_48px.ckpt \
        --dict /config/models/ocr/alphabet-all-v7.txt \
        --salida /config/models/openvino \
        [--mit /app/manga-image-translator]

En el NAS, en un contenedor APARTE (como tools/convertir_modelos_openvino.py), sin tocar
el servicio:

    docker run --rm --memory 3g --cpus 2 --cpu-shares 512 --user 1000:100 \
      -e HOME=/tmp -v /datos/appdata/mangascan/config:/config \
      -v /datos/src/mangascan/tools:/tools:ro \
      --entrypoint python mangascan-ai:latest /tools/convertir_ocr_openvino.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time

E, H, HD = 320, 4, 80  # dimensión, cabezas, dimensión por cabeza del OCR 48px


def construir_envoltorios():
    import torch
    import torch.nn as nn

    def rot(x, c, s):
        """apply_rotary_pos_emb de xpos_relative_position.py con las tablas ya escaladas."""
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        r = torch.stack((-x2, x1), dim=-1).flatten(-2)
        return (x * c) + (r * s)

    def cabezas(x):  # [N, L, E] -> [N, H, L, HD]
        return x.unflatten(-1, (H, HD)).transpose(1, 2)

    class Encoder48(nn.Module):
        def __init__(self, ocr):
            super().__init__()
            self.backbone = ocr.backbone
            self.encoders = ocr.encoders
            self.decoders = ocr.decoders

        def forward(self, img, mask, qc, qs, kc, ks):
            x = self.backbone(img).squeeze(2).permute(0, 2, 1)      # N, Wf, E
            pad = mask[:, None, None, :]
            for layer in self.encoders:                             # norm_first=True
                a = layer.self_attn
                h = layer.norm1(x)
                q = rot(cabezas(a.q_proj(h) * a.scaling), qc, qs)
                k = rot(cabezas(a.k_proj(h)), kc, ks)
                v = cabezas(a.v_proj(h))
                w = torch.matmul(q, k.transpose(-1, -2)).masked_fill(pad, float("-inf"))
                o = torch.matmul(torch.softmax(w, dim=-1), v)
                x = x + a.out_proj(o.transpose(1, 2).flatten(-2))
                x = x + layer._ff_block(layer.norm2(x))
            kmem, vmem = [], []
            for layer in self.decoders:
                a = layer.multihead_attn
                kmem.append(rot(cabezas(a.k_proj(x)), kc, ks))
                vmem.append(cabezas(a.v_proj(x)))
            return torch.stack(kmem, dim=1), torch.stack(vmem, dim=1)

    class PasoDecoder48(nn.Module):
        def __init__(self, ocr, beams_k: int = 5):
            super().__init__()
            self.decoders = ocr.decoders
            self.embd = ocr.embd
            self.pred1 = ocr.pred1
            self.pred = ocr.pred
            self.k = beams_k

        def forward(self, tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks):
            nr = mask.shape[0]
            tgt = self.embd(tok).unsqueeze(1)                       # B, 1, E
            pad = mask[:, None, None, None, :]                      # Nr, 1, 1, 1, Wf
            knew, vnew = [], []
            for l, layer in enumerate(self.decoders):
                # autoatención sobre los pasos anteriores + el actual
                a = layer.self_attn
                h = layer.norm1(tgt)
                kn, vn = a.k_proj(h), a.v_proj(h)                   # B, 1, E
                knew.append(kn.squeeze(1))
                vnew.append(vn.squeeze(1))
                q = rot(cabezas(a.q_proj(h) * a.scaling), qc, qs)   # B, H, 1, HD
                k = rot(cabezas(torch.cat([kcache[:, l], kn], dim=1)), kc, ks)
                v = cabezas(torch.cat([vcache[:, l], vn], dim=1))
                w = torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
                o = torch.matmul(w, v).transpose(1, 2).flatten(-2)
                tgt = tgt + a.out_proj(o)
                # atención cruzada con la memoria de la muestra (compartida por sus haces)
                a = layer.multihead_attn
                q = rot(cabezas(a.q_proj(layer.norm2(tgt)) * a.scaling), qc, qs)
                q = q.unflatten(0, (nr, -1))                        # Nr, haces, H, 1, HD
                km = kmem[:, l].unsqueeze(1)                        # Nr, 1, H, Wf, HD
                vm = vmem[:, l].unsqueeze(1)
                w = torch.matmul(q, km.transpose(-1, -2)).masked_fill(pad, float("-inf"))
                o = torch.matmul(torch.softmax(w, dim=-1), vm)      # Nr, haces, H, 1, HD
                o = o.flatten(0, 1).transpose(1, 2).flatten(-2)     # B, 1, E
                tgt = tgt + a.out_proj(o)
                tgt = tgt + layer._ff_block(layer.norm3(tgt))
            out = tgt.squeeze(1)
            logp = self.pred(self.pred1(out)).log_softmax(-1)
            val, idx = torch.topk(logp, self.k, dim=1)
            return val, idx, torch.stack(knew, dim=1), torch.stack(vnew, dim=1), out

    return Encoder48, PasoDecoder48


def cargar_ocr(ckpt: str, dic: str):
    import torch
    from manga_translator.ocr.model_48px import OCR
    with open(dic, "r", encoding="utf-8") as fp:
        dictionary = [s[:-1] for s in fp.readlines()]
    m = OCR(dictionary, 768)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.eval()


def convertir(ckpt: str, dic: str, salida: str) -> None:
    import openvino as ov
    import torch

    os.makedirs(salida, exist_ok=True)
    ocr = cargar_ocr(ckpt, dic)
    Encoder48, PasoDecoder48 = construir_envoltorios()

    t = time.time()
    enc = Encoder48(ocr).eval()
    N, W = 3, 333
    wf = W // 4
    tab = lambda n: torch.randn(n, HD)
    ej = (torch.randn(N, 3, 48, W), torch.zeros(N, wf, dtype=torch.bool), tab(wf), tab(wf), tab(wf), tab(wf))
    with torch.no_grad():
        m = ov.convert_model(enc, example_input=ej, input=[
            ov.PartialShape([-1, 3, 48, -1]), ov.PartialShape([-1, -1]),
            *[ov.PartialShape([-1, HD])] * 4])
    ov.save_model(m, f"{salida}/ocr48_enc.xml", compress_to_fp16=False)
    print(f"ocr48_enc en {time.time() - t:.0f}s", flush=True)

    t = time.time()
    paso = PasoDecoder48(ocr).eval()
    nr, B, T = 3, 15, 7
    ej = (torch.zeros(B, dtype=torch.long), torch.randn(B, 5, T, E), torch.randn(B, 5, T, E),
          torch.randn(nr, 5, H, wf, HD), torch.randn(nr, 5, H, wf, HD), torch.zeros(nr, wf, dtype=torch.bool),
          tab(1), tab(1), tab(T + 1), tab(T + 1))
    with torch.no_grad():
        m = ov.convert_model(paso, example_input=ej, input=[
            ov.PartialShape([-1]), ov.PartialShape([-1, 5, -1, E]), ov.PartialShape([-1, 5, -1, E]),
            ov.PartialShape([-1, 5, H, -1, HD]), ov.PartialShape([-1, 5, H, -1, HD]), ov.PartialShape([-1, -1]),
            ov.PartialShape([1, HD]), ov.PartialShape([1, HD]), ov.PartialShape([-1, HD]), ov.PartialShape([-1, HD])])
    ov.save_model(m, f"{salida}/ocr48_paso.xml", compress_to_fp16=False)
    print(f"ocr48_paso en {time.time() - t:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/config/models/ocr/ocr_ar_48px.ckpt")
    ap.add_argument("--dict", default="/config/models/ocr/alphabet-all-v7.txt")
    ap.add_argument("--salida", default="/config/models/openvino")
    ap.add_argument("--mit", default="/app/manga-image-translator", help="ruta del clon de manga-image-translator")
    a = ap.parse_args()
    if os.path.isdir(a.mit):
        sys.path.insert(0, a.mit)
    convertir(a.ckpt, a.dict, a.salida)


if __name__ == "__main__":
    main()
