"""
OCR `48px` más rápido en CPU, con el mismo texto que el original.

Parches en caliente (como optimizaciones_mit.py) sobre manga-image-translator.
No cambian de modelo ni de dispositivo: solo quitan trabajo repetido.

Perfil en CPU, por página con mucho texto (antes de estos parches):
- ~50 % backbone convolucional (ConvNeXt) sobre las líneas recortadas.
- ~30 % decodificador (beam search de 5 haces), y casi todo era la atención
  cruzada: en CADA paso del beam search se volvían a proyectar las claves y los
  valores (k_proj/v_proj + XPOS) de toda la línea codificada, una vez por cada
  uno de los 5 haces, aunque la línea no cambia entre pasos ni entre haces.
- ~2-4 % agrupado previo de líneas (`_generate_text_direction`): compara todas
  las parejas de líneas con polígonos de shapely.

Parches:
1. Atención cruzada con claves/valores proyectados solo cuando cambian las
   filas del lote (al empezar y cada vez que terminan líneas), no en cada paso.
   Se proyectan con la misma forma que el original (una copia por haz): con
   menos filas MKL puede redondear distinto y el resultado ya no sería idéntico.
2. Caché de activaciones del decodificador que crece con la secuencia en lugar
   de reservar 255 posiciones por haz y copiarlas enteras cada vez que una
   línea termina.
3. Prefiltro exacto del agrupado de líneas: si las cajas alineadas de dos
   líneas ya están más lejos que el umbral, los polígonos también (están
   dentro de su caja), así que se descarta la pareja sin llamar a shapely.
4. `torch.inference_mode` y número de hilos propio para el OCR
   (MANGASCAN_OCR_HILOS; ver fijar_hilos), para no acaparar los núcleos del NAS.

MANGASCAN_OCR_RAPIDO=0 desactiva los parches 1-3 (vuelve al código original).
"""
from __future__ import annotations

import itertools
import logging
import os
from collections import Counter, defaultdict
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

_aplicado = False

# torch, einops, networkx y manga-image-translator se importan en aplicar(),
# para que este módulo importe sin ellos (tests, arranque sin modelos).
torch = einops = nx = None
_Quadrilateral = _quadrilateral_can_merge_region = _generate_text_direction_original = None


def _entero_env(nombre: str, defecto: int) -> int:
    try:
        return int(os.environ.get(nombre, defecto))
    except ValueError:
        return defecto


# ─── 1-2. Beam search con atención cruzada precalculada ──────────────────

def _proyectar_kv(attn, memory):
    """k_proj/v_proj + XPOS de la memoria del codificador, exactamente como en
    XposMultiheadAttention.forward. Devuelve k, v con forma (R*H, S, hd).

    Se llama con la MISMA memoria (mismas filas, misma forma) que usaría el
    original en ese paso, así que el resultado es idéntico bit a bit: MKL puede
    redondear distinto si cambia el número de filas de la multiplicación, por
    eso no se proyecta una sola copia por línea y se reparte a los haces.
    """
    n, s, _ = memory.shape
    h, hd = attn.num_heads, attn.head_dim
    k = attn.k_proj(memory)
    v = attn.v_proj(memory)
    k = k.view(n, s, h, hd).transpose(1, 2).reshape(n * h, s, hd)
    v = v.view(n, s, h, hd).transpose(1, 2).reshape(n * h, s, hd)
    k = attn.xpos(k, offset=0, downscale=True)
    return k, v


def _atencion_cruzada(attn, query, k, v, mask, q_offset):
    """XposMultiheadAttention.forward (atención cruzada) con k/v ya proyectados.

    query: (R, 1, E); k, v: (R*H, S, hd); mask: (R, S) True = relleno.
    Mismas operaciones y formas que el original, sin repetir la proyección.
    """
    r, tgt_len, e = query.shape
    h, hd = attn.num_heads, attn.head_dim
    s = k.shape[1]
    q = attn.q_proj(query)
    q *= attn.scaling
    q = q.view(r, tgt_len, h, hd).transpose(1, 2).reshape(r * h, tgt_len, hd)
    q = attn.xpos(q, offset=q_offset, downscale=False)
    w = torch.bmm(q, k.transpose(1, 2)).view(r, h, tgt_len, s)
    w = w.masked_fill(mask.unsqueeze(1).unsqueeze(2), float("-inf")).view(r * h, tgt_len, s)
    w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32)
    out = torch.bmm(w, v)
    out = out.transpose(0, 1).reshape(tgt_len, r, e).transpose(0, 1)
    return attn.out_proj(out)


def _decodificar_paso(self, embd, cache, kv, mask, step):
    """OCR.decoder_forward con la atención cruzada precalculada."""
    tgt = embd
    for l, layer in enumerate(self.decoders):
        combined = cache[:, l, :step, :]
        combined = torch.cat([combined, tgt], dim=1)
        cache[:, l, step, :] = tgt.squeeze(1)
        normed = layer.norm1(combined)
        tgt = tgt + layer.self_attn(layer.norm1(tgt), normed, normed, q_offset=step)[0]
        k, v = kv[l]
        tgt = tgt + _atencion_cruzada(layer.multihead_attn, layer.norm2(tgt), k, v, mask, step)
        tgt = tgt + layer._ff_block(layer.norm3(tgt))
    cache[:, len(self.decoders), step, :] = tgt.squeeze(1)
    return tgt.squeeze(1)


def _crecer(cache, step):
    """Garantiza hueco para la posición `step` (duplica la capacidad)."""
    cap = cache.shape[2]
    if step < cap:
        return cache
    extra = torch.zeros(cache.shape[0], cache.shape[1], cap, cache.shape[3], dtype=cache.dtype, device=cache.device)
    return torch.cat([cache, extra], dim=2)


def infer_beam_batch_tensor_rapido(self, img, img_widths: List[int], beams_k: int = 5, start_tok=1, end_tok=2,
                                   pad_tok=0, max_finished_hypos: int = 2, max_seq_length=384):
    """Misma búsqueda que OCR.infer_beam_batch_tensor (mismos tokens, mismas
    probabilidades, mismos colores), sin el trabajo repetido."""
    N, C, H, W = img.shape
    assert H == 48 and C == 3
    dev = img.device

    memory = self.backbone(img)
    memory = einops.rearrange(memory, 'N C 1 W -> N W C')
    valid_feats_length = [(x + 3) // 4 + 2 for x in img_widths]
    input_mask = torch.zeros(N, memory.size(1), dtype=torch.bool).to(dev)
    for i, l in enumerate(valid_feats_length):
        input_mask[i, l:] = True
    memory = self.encoders(memory, input_mask)

    def proyectar(mem):
        return [_proyectar_kv(layer.multihead_attn, mem) for layer in self.decoders]

    # Claves/valores de la atención cruzada. El original los recalculaba en cada
    # paso; aquí solo cuando cambian las filas (al empezar y cuando terminan líneas).
    kv = proyectar(memory)

    n_capas = len(self.decoders) + 1
    cap = min(32, max_seq_length)
    out_idx = torch.full((N, 1), start_tok, dtype=torch.long, device=dev)
    cache = torch.zeros(N, n_capas, cap, 320, device=dev)
    idx_embedded = self.embd(out_idx[:, -1:])

    # Paso 0: un solo "haz" por línea
    decoded = _decodificar_paso(self, idx_embedded, cache, kv, input_mask, 0)
    pred_char_logprob = self.pred(self.pred1(decoded)).log_softmax(-1)
    pred_chars_values, pred_chars_index = torch.topk(pred_char_logprob, beams_k, dim=1)

    out_idx = torch.cat([out_idx.unsqueeze(1).expand(-1, beams_k, -1), pred_chars_index.unsqueeze(-1)], dim=-1).reshape(-1, 2)
    log_probs = pred_chars_values.view(-1, 1)
    memory = memory.repeat_interleave(beams_k, dim=0)
    input_mask = input_mask.repeat_interleave(beams_k, dim=0)
    cache = cache.repeat_interleave(beams_k, dim=0)
    kv = proyectar(memory)
    batch_index = torch.arange(N).to(dev)  # índice de línea original de cada línea viva

    finished_hypos = defaultdict(list)
    N_remaining = N

    for step in range(1, max_seq_length):
        cache = _crecer(cache, step)
        idx_embedded = self.embd(out_idx[:, -1:])
        decoded = _decodificar_paso(self, idx_embedded, cache, kv, input_mask, step)
        pred_char_logprob = self.pred(self.pred1(decoded)).log_softmax(-1)
        pred_chars_values, pred_chars_index = torch.topk(pred_char_logprob, beams_k, dim=1)

        finished = out_idx[:, -1] == end_tok
        pred_chars_values[finished] = 0
        pred_chars_index[finished] = end_tok

        new_out_idx = out_idx.unsqueeze(1).expand(-1, beams_k, -1)
        new_out_idx = torch.cat([new_out_idx, pred_chars_index.unsqueeze(-1)], dim=-1)
        new_out_idx = new_out_idx.view(-1, step + 2)
        new_log_probs = log_probs.unsqueeze(1).expand(-1, beams_k, -1) + pred_chars_values.unsqueeze(-1)
        new_log_probs = new_log_probs.view(-1, 1)

        new_out_idx = new_out_idx.view(N_remaining, -1, step + 2)
        new_log_probs = new_log_probs.view(N_remaining, -1)
        batch_topk_log_probs, batch_topk_indices = new_log_probs.topk(beams_k, dim=1)

        expanded_topk_indices = batch_topk_indices.unsqueeze(-1).expand(-1, -1, new_out_idx.shape[-1])
        out_idx = torch.gather(new_out_idx, 1, expanded_topk_indices).reshape(-1, step + 2)
        log_probs = batch_topk_log_probs.view(-1, 1)

        finished = (out_idx[:, -1] == end_tok).view(N_remaining, beams_k)
        finished_counts = finished.sum(dim=1)
        terminadas = (finished_counts >= max_finished_hypos).nonzero(as_tuple=False).flatten().tolist()
        if not terminadas:
            continue

        for idx in terminadas:
            batch_log_probs = batch_topk_log_probs[idx]
            best_beam_idx = batch_log_probs.argmax()
            finished_hypos[batch_index[idx].item()] = \
                out_idx[idx * beams_k + best_beam_idx], \
                torch.exp(batch_log_probs[best_beam_idx]).item(), \
                cache[idx * beams_k + best_beam_idx]

        fin = set(terminadas)
        vivas = [i for i in range(N_remaining) if i not in fin]
        if not vivas:
            break
        filas = torch.tensor([i * beams_k + j for i in vivas for j in range(beams_k)], device=dev)
        vivas_t = torch.tensor(vivas, device=dev)
        N_remaining = len(vivas)
        out_idx = out_idx.index_select(0, filas)
        log_probs = log_probs.index_select(0, filas)
        cache = cache.index_select(0, filas)
        memory = memory.index_select(0, filas)
        input_mask = input_mask.index_select(0, filas)
        batch_index = batch_index.index_select(0, vivas_t)
        kv = proyectar(memory)

    if len(finished_hypos) < N:
        # Igual que el original: primer haz de cada línea sin terminar
        for pos, i in enumerate(batch_index.tolist()):
            if i not in finished_hypos:
                r = pos * beams_k
                finished_hypos[i] = out_idx[r], torch.exp(log_probs[r]).item(), cache[r]
        for i in range(N):
            if i not in finished_hypos:
                finished_hypos[i] = (torch.tensor([end_tok], device=dev), 0.0,
                                     torch.zeros(n_capas, max_seq_length, 320, device=dev))

    assert len(finished_hypos) == N

    result = []
    for i in range(N):
        final_idx, prob, decoded = finished_hypos[i]
        ultima = decoded[-1][:max_seq_length]
        if ultima.shape[0] < max_seq_length:
            # Misma forma que el original (255 posiciones) para los colores
            relleno = torch.zeros(max_seq_length - ultima.shape[0], ultima.shape[1], dtype=ultima.dtype, device=dev)
            ultima = torch.cat([ultima, relleno], dim=0)
        color_feats = self.color_pred1(ultima.unsqueeze(0))
        fg_pred, bg_pred, fg_ind_pred, bg_ind_pred = \
            self.color_pred_fg(color_feats), \
            self.color_pred_bg(color_feats), \
            self.color_pred_fg_ind(color_feats), \
            self.color_pred_bg_ind(color_feats)
        result.append((final_idx[1:], prob, fg_pred[0], bg_pred[0], fg_ind_pred[0], bg_ind_pred[0]))
    return result


# ─── 3. Agrupado de líneas con prefiltro exacto ──────────────────────────

def _generate_text_direction_rapido(self, bboxes):
    """CommonOCR._generate_text_direction con las mismas aristas en el grafo.

    quadrilateral_can_merge_region devuelve False en cuanto la distancia entre
    polígonos supera 2 * min(font_size). Cada polígono está dentro de su caja
    alineada (aabb), así que la distancia entre cajas es una cota inferior:
    si ya la supera, la pareja no se une y no hace falta shapely.
    """
    if len(bboxes) == 0 or not isinstance(bboxes[0], _Quadrilateral):
        yield from _generate_text_direction_original(self, bboxes)
        return

    n = len(bboxes)
    cajas = np.array([[b.pts[:, 0].min(), b.pts[:, 1].min(), b.pts[:, 0].max(), b.pts[:, 1].max()]
                      for b in bboxes], dtype=np.float64)
    fs = np.array([b.font_size for b in bboxes], dtype=np.float64)
    dx = np.maximum(0, np.maximum(cajas[:, None, 0] - cajas[None, :, 2], cajas[None, :, 0] - cajas[:, None, 2]))
    dy = np.maximum(0, np.maximum(cajas[:, None, 1] - cajas[None, :, 3], cajas[None, :, 1] - cajas[:, None, 3]))
    dist_cajas = np.hypot(dx, dy)
    umbral = 2 * np.minimum(fs[:, None], fs[None, :])  # discard_connection_gap * char_size
    # Margen holgado: solo se descartan parejas claramente lejanas
    candidatas = dist_cajas <= umbral * 1.01 + 1.0

    G = nx.Graph()
    for i, box in enumerate(bboxes):
        G.add_node(i, box=box)
    for u, v in itertools.combinations(range(n), 2):
        if candidatas[u, v] and _quadrilateral_can_merge_region(bboxes[u], bboxes[v], aspect_ratio_tol=1):
            G.add_edge(u, v)
    for node_set in nx.algorithms.components.connected_components(G):
        nodes = list(node_set)
        dirs = [box.direction for box in [bboxes[i] for i in nodes]]
        majority_dir = Counter(dirs).most_common(1)[0][0]
        if majority_dir == 'h':
            nodes = sorted(nodes, key=lambda x: bboxes[x].aabb.y + bboxes[x].aabb.h // 2)
        elif majority_dir == 'v':
            nodes = sorted(nodes, key=lambda x: -(bboxes[x].aabb.x + bboxes[x].aabb.w))
        for node in nodes:
            yield bboxes[node], majority_dir


# ─── 4. inference_mode + hilos propios ───────────────────────────────────

# Hilos de PyTorch durante el OCR (0 = los mismos que el resto, OMP_NUM_THREADS).
# MANGASCAN_OCR_HILOS lo fija; si no está, el orquestador usa uno menos que el
# total cuando solapa el OCR con la iGPU, para dejar un núcleo al hilo principal.
_hilos = 0


def hilos_env() -> int:
    """Valor de MANGASCAN_OCR_HILOS (0 si no está o no es válido)."""
    return max(0, _entero_env("MANGASCAN_OCR_HILOS", 0))


def fijar_hilos(n: int) -> None:
    global _hilos
    _hilos = max(0, int(n))


def hilos() -> int:
    """Hilos del OCR en vigor (0 = los mismos que el resto)."""
    return _hilos


def _envolver_infer(infer_original):
    async def _infer(self, *args, **kwargs):
        hilos = _hilos
        previos = torch.get_num_threads()
        cambiar = hilos > 0 and hilos != previos
        if cambiar:
            torch.set_num_threads(hilos)
        try:
            with torch.inference_mode():
                return await infer_original(self, *args, **kwargs)
        finally:
            if cambiar:
                torch.set_num_threads(previos)

    _infer.__wrapped__ = infer_original
    return _infer


def aplicar() -> None:
    """Instala los parches. Idempotente; si la librería cambió, avisa y no toca nada."""
    global _aplicado, torch, einops, nx
    global _Quadrilateral, _quadrilateral_can_merge_region, _generate_text_direction_original
    if _aplicado:
        return
    try:
        import einops
        import networkx as nx
        import torch
        from manga_translator.ocr import common, model_48px
        from manga_translator.utils import Quadrilateral as _Quadrilateral
        from manga_translator.utils.generic import quadrilateral_can_merge_region as _quadrilateral_can_merge_region

        ocr_cls = model_48px.OCR
        if not hasattr(ocr_cls, "infer_beam_batch_tensor"):
            raise AttributeError("OCR.infer_beam_batch_tensor no existe")
        if not hasattr(common.CommonOCR, "_generate_text_direction"):
            raise AttributeError("CommonOCR._generate_text_direction no existe")

        partes = ["inference_mode"]
        if os.environ.get("MANGASCAN_OCR_RAPIDO", "1") != "0":
            ocr_cls.infer_beam_batch_tensor_original = ocr_cls.infer_beam_batch_tensor
            ocr_cls.infer_beam_batch_tensor = infer_beam_batch_tensor_rapido
            _generate_text_direction_original = common.CommonOCR._generate_text_direction
            common.CommonOCR._generate_text_direction = _generate_text_direction_rapido
            partes += ["beam search sin trabajo repetido", "agrupado con prefiltro"]
        from .ocr_decodificacion import ajustar_haces_torch, haces_env
        if haces_env() < 5:  # opción con pérdida (MANGASCAN_OCR_HACES): menos haces
            ocr_cls.infer_beam_batch_tensor = ajustar_haces_torch(ocr_cls.infer_beam_batch_tensor)
            partes.append(f"{haces_env()} haces (con pérdida)")
        model_48px.Model48pxOCR._infer = _envolver_infer(model_48px.Model48pxOCR._infer)
        fijar_hilos(hilos_env())
        if _hilos > 0:
            partes.append(f"{_hilos} hilos")
        _aplicado = True
        logger.info("OCR rápido: " + ", ".join(partes))
    except Exception as e:
        logger.warning(f"OCR rápido no aplicado ({e}); se usa el código original")
