"""
OCR "48px" de manga-image-translator con OpenVINO (iGPU Intel o CPU).

El OCR lee cada línea detectada con un encoder (ConvNeXt + 4 capas transformer) y un
decodificador autoregresivo de 5 capas con beam search (5 haces). En PyTorch/CPU es la
fase más lenta en páginas con mucho texto. Aquí las dos redes corren en OpenVINO:

  ocr48_enc.xml   encoder completo (una llamada por lote de hasta 16 líneas)
  ocr48_paso.xml  un paso del decodificador + log_softmax + top-5 (una llamada por carácter)

El bucle de beam search sigue en Python y reproduce el de
Model48pxOCR.infer_beam_batch_tensor (mismo orden, mismos desempates), pero sin la caché
de 255 posiciones por haz que el original copia en cada paso.

Modelos en MANGASCAN_OV_DIR (por defecto /config/models/openvino), generados con
tools/convertir_ocr_openvino.py.

Variables de entorno:
  MANGASCAN_OCR_DEVICE     AUTO (por defecto) | GPU | CPU | TORCH
                           AUTO: OpenVINO CPU. En el NAS (i5-1135G7) iguala a la iGPU en FP32
                                 con el mismo texto que PyTorch, y deja la iGPU libre para el
                                 detector y el inpainting, que trabajan a la vez (ver README).
                           GPU:  solo iGPU; si no hay o no compila, PyTorch.
                           CPU:  OpenVINO en CPU.
                           TORCH (u OFF/0): el camino original de PyTorch, sin tocar nada.
  MANGASCAN_OCR_PRECISION  f32 (por defecto) | f16. Precisión en la GPU. En CPU siempre f32.
  MANGASCAN_OCR_MODELOS    "enc,paso": nombres de los IR (por defecto ocr48_enc,ocr48_paso).
                           ocr48_enc_int8m,ocr48_paso_w8 (tools/cuantizar_ocr_openvino.py) es
                           ~2x más rápido en CPU pero cambia ~8 % de las líneas (ver README).
  MANGASCAN_OCR_COMPARTIR  1 (por defecto): OpenVINO lee las entradas sin copiarlas. 0: las copia.

Retroceso: si falta OpenVINO o un modelo, o no compila, el OCR sigue en PyTorch. Si la
inferencia falla en un lote, ese lote se repite en PyTorch (y se cuenta en resumen()).
"""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict

import numpy as np

logger = logging.getLogger(__name__)

BEAMS_K = 5
_estado = {"activo": False, "dispositivo": None, "t": 0.0, "lotes": 0, "fallos": 0}


def modo() -> str:
    m = os.environ.get("MANGASCAN_OCR_DEVICE", "AUTO").strip().upper()
    if m in ("OFF", "0", "NO", "PYTORCH"):
        return "TORCH"
    return m if m in ("AUTO", "GPU", "CPU", "TORCH") else "AUTO"


def _hilos_cpu() -> int:
    """Hilos del OCR en CPU: los mismos que el OCR de PyTorch (ocr_rapido: MANGASCAN_OCR_HILOS,
    o uno menos que el total si el orquestador solapa el OCR con la iGPU); si no, OMP_NUM_THREADS."""
    try:
        from .ocr_rapido import hilos
        if hilos() > 0:
            return hilos()
    except Exception:
        pass
    h = os.environ.get("OMP_NUM_THREADS", "").strip()
    return int(h) if h.isdigit() and int(h) > 0 else 0


def modelos_ocr() -> tuple[str, str]:
    """Nombres (sin extensión) del encoder y del paso: MANGASCAN_OCR_MODELOS="enc,paso"."""
    v = os.environ.get("MANGASCAN_OCR_MODELOS", "").strip()
    enc, _, paso = v.partition(",")
    return (enc.strip() or "ocr48_enc", paso.strip() or "ocr48_paso")


def _dir_modelos():
    from .aceleracion import DIR_MODELOS
    return DIR_MODELOS


class OCR48OpenVINO:
    """Encoder + paso del decodificador compilados en un dispositivo de OpenVINO."""

    def __init__(self, dispositivo: str, dir_modelos=None, core=None, nombres=None, extra=None):
        """nombres: (encoder, paso) sin extensión; por defecto modelos_ocr(). extra: propiedades
        de OpenVINO que se añaden a las de por defecto (solo para pruebas)."""
        if core is None:
            from .aceleracion import core as core_compartido
            core = core_compartido()
        d = dir_modelos or _dir_modelos()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if dispositivo == "GPU":
            prec = os.environ.get("MANGASCAN_OCR_PRECISION", "f32").strip().lower()
            cfg["INFERENCE_PRECISION_HINT"] = "f16" if prec == "f16" else "f32"
        else:
            cfg["INFERENCE_PRECISION_HINT"] = "f32"
            # OpenVINO 2026.5 CPU reutiliza mal kernels de su caché de formas dinámicas: tras
            # muchas llamadas con formas distintas, un paso devolvía basura (haces que nunca
            # terminan, texto vacío). Sin esa caché el resultado coincide con PyTorch.
            cfg["CPU_RUNTIME_CACHE_CAPACITY"] = 0
            hilos = _hilos_cpu()
            if hilos:
                cfg["INFERENCE_NUM_THREADS"] = hilos
        extra = extra or {}
        cfg.update({k: v for k, v in extra.items() if "." not in k})
        # "enc.CLAVE" / "paso.CLAVE": solo para esa red
        cfg_red = {r: {**cfg, **{k.split(".", 1)[1]: v for k, v in extra.items() if k.startswith(r + ".")}}
                   for r in ("enc", "paso")}
        n_enc, n_paso = nombres or modelos_ocr()
        faltan = [n for n in (n_enc, n_paso) if not (d / f"{n}.xml").exists() or not (d / f"{n}.bin").exists()]
        if faltan:
            raise FileNotFoundError(f"faltan modelos {faltan} en {d}")
        t = time.time()
        self.enc = core.compile_model(str(d / f"{n_enc}.xml"), dispositivo, cfg_red["enc"]).create_infer_request()
        self.paso = core.compile_model(str(d / f"{n_paso}.xml"), dispositivo, cfg_red["paso"]).create_infer_request()
        self.nombres = (n_enc, n_paso)
        # share_inputs: OpenVINO lee los arrays de numpy sin copiarlos (kmem/vmem y la caché
        # del decodificador ocupan decenas de MB por paso). Mismo resultado; MANGASCAN_OCR_COMPARTIR=0 lo quita.
        self.compartir = os.environ.get("MANGASCAN_OCR_COMPARTIR", "1").strip() != "0"
        self.dispositivo = dispositivo
        logger.info(f"OCR 48px: OpenVINO {dispositivo} compilado en {time.time() - t:.1f}s")

    def encoder(self, img, mask, qc, qs, kc, ks):
        self.enc.infer([img, mask, qc, qs, kc, ks], share_inputs=self.compartir)
        return self.enc.get_output_tensor(0).data.copy(), self.enc.get_output_tensor(1).data.copy()

    def paso_decoder(self, tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks):
        self.paso.infer([tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks], share_inputs=self.compartir)
        return tuple(self.paso.get_output_tensor(i).data.copy() for i in range(5))


class TablasXPOS:
    """Tablas de posición de XPOS (cos·escala, sin·escala) calculadas con el MISMO código que
    XPOS.forward de manga-image-translator, para pasarlas a los modelos como entradas."""

    def __init__(self, xpos):
        self.xpos = xpos
        self._cache = {}

    def __call__(self, length: int, offset: int, downscale: bool):
        clave = (length, offset, downscale)
        r = self._cache.get(clave)
        if r is None:
            import torch
            from manga_translator.ocr.xpos_relative_position import duplicate_interleave, fixed_pos_embedding
            x = self.xpos
            with torch.no_grad():
                min_pos = -(length + offset) // 2
                max_pos = length + offset + min_pos
                scale = x.scale ** torch.arange(min_pos, max_pos, 1).to(x.scale).div(x.scale_base)[:, None]
                sin, cos = fixed_pos_embedding(scale)
                if scale.shape[0] > length:
                    scale, sin, cos = scale[-length:], sin[-length:], cos[-length:]
                if downscale:
                    scale = 1 / scale
                r = (np.ascontiguousarray(duplicate_interleave(cos * scale).numpy(), dtype=np.float32),
                     np.ascontiguousarray(duplicate_interleave(sin * scale).numpy(), dtype=np.float32))
            if len(self._cache) < 4096:
                self._cache[clave] = r
        return r


def beam_search(red, model, img, img_widths, beams_k=BEAMS_K, start_tok=1, end_tok=2, max_finished_hypos=2, max_seq_length=255):
    """Equivalente de OCR.infer_beam_batch_tensor con `red` (OCR48OpenVINO u otro objeto
    con encoder()/paso_decoder()). `model` es el OCR de PyTorch: de él solo se usan las
    tablas XPOS y las cabezas de color (diminutas). Devuelve la misma lista que el original."""
    import torch

    N, C, H, W = img.shape
    assert H == 48 and C == 3
    tablas = getattr(model, "_mangascan_xpos", None)
    if tablas is None:
        tablas = model._mangascan_xpos = TablasXPOS(model.decoders[0].self_attn.xpos)
    img_np = np.ascontiguousarray(img.detach().cpu().numpy(), dtype=np.float32)

    wf = W // 4  # el backbone reduce el ancho a W/4 (dos convoluciones de paso 2)
    valid_feats_length = [(x + 3) // 4 + 2 for x in img_widths]
    input_mask = np.zeros((N, wf), dtype=bool)
    for i, l in enumerate(valid_feats_length):
        input_mask[i, l:] = True
    qc, qs = tablas(wf, 0, False)
    kc, ks = tablas(wf, 0, True)
    kmem, vmem = red.encoder(img_np, input_mask, qc, qs, kc, ks)
    assert kmem.shape[3] == wf, f"ancho de memoria {kmem.shape[3]} != {wf}"

    E = 320
    n_capas = 5

    def paso(tok, kcache, vcache, kmem, vmem, mask, step):
        qc, qs = tablas(1, step, False)
        kc, ks = tablas(step + 1, 0, True)
        return red.paso_decoder(np.ascontiguousarray(tok.numpy(), dtype=np.int64), kcache, vcache,
                                kmem, vmem, mask, qc, qs, kc, ks)

    out_idx = torch.full((N, 1), start_tok, dtype=torch.long)
    vacia = np.zeros((N, n_capas, 0, E), dtype=np.float32)
    val, idx, kn, vn, sal = paso(out_idx[:, -1], vacia, vacia, kmem, vmem, input_mask, 0)
    # Caché por haz: K/V de cada capa y la salida final de cada paso (para el color)
    kcache, vcache, salidas = kn[:, :, None, :], vn[:, :, None, :], sal[:, None, :]
    pred_chars_values, pred_chars_index = torch.from_numpy(val), torch.from_numpy(idx).long()

    out_idx = torch.cat([out_idx.unsqueeze(1).expand(-1, beams_k, -1), pred_chars_index.unsqueeze(-1)], dim=-1).reshape(-1, 2)
    log_probs = pred_chars_values.reshape(-1, 1)
    kcache, vcache, salidas = (np.repeat(a, beams_k, axis=0) for a in (kcache, vcache, salidas))
    batch_index = torch.arange(N).repeat_interleave(beams_k, dim=0)
    # kmem/vmem/input_mask quedan por muestra (N_remaining), no por haz: el modelo los comparte

    finished_hypos = {}
    N_remaining = N

    # Salvaguarda: una línea de ancho W no puede tener más de ~W/4 caracteres (cada carácter
    # ocupa al menos una columna de la memoria). Si un haz sigue más allá, el dispositivo está
    # devolviendo basura: se lanza un error y activar() repite el lote en PyTorch.
    limite = max(valid_feats_length) + 8

    for step in range(1, max_seq_length):
        if step > limite:
            raise RuntimeError(f"haces sin terminar tras {step} pasos (línea de {max(img_widths)} px)")
        val, idx, kn, vn, sal = paso(out_idx[:, -1], kcache, vcache, kmem, vmem, input_mask, step)
        kcache = np.concatenate([kcache, kn[:, :, None, :]], axis=2)
        vcache = np.concatenate([vcache, vn[:, :, None, :]], axis=2)
        salidas = np.concatenate([salidas, sal[:, None, :]], axis=1)
        pred_chars_values, pred_chars_index = torch.from_numpy(val), torch.from_numpy(idx).long()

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

        expanded = batch_topk_indices.unsqueeze(-1).expand(-1, -1, new_out_idx.shape[-1])
        out_idx = torch.gather(new_out_idx, 1, expanded).reshape(-1, step + 2)
        log_probs = batch_topk_log_probs.view(-1, 1)
        # OJO: el original NO reordena la caché según el haz elegido (la fila j de la caché
        # sigue siendo la del haz j aunque su historia venga de otro). Se reproduce igual.

        finished = (out_idx[:, -1] == end_tok).view(N_remaining, beams_k)
        finished_counts = finished.sum(dim=1)
        finished_batch_indices = (finished_counts >= max_finished_hypos).nonzero(as_tuple=False).squeeze()
        if finished_batch_indices.numel() == 0:
            continue
        if finished_batch_indices.dim() == 0:
            finished_batch_indices = finished_batch_indices.unsqueeze(0)

        for i in finished_batch_indices:
            batch_log_probs = batch_topk_log_probs[i]
            best = batch_log_probs.argmax()
            finished_hypos[batch_index[beams_k * i].item()] = (
                out_idx[i * beams_k + best], torch.exp(batch_log_probs[best]).item(), salidas[int(i) * beams_k + int(best)])

        hechos = set(finished_batch_indices.tolist())
        quedan = [i for i in range(N_remaining) if i not in hechos]
        if not quedan:
            break
        restantes = [i * beams_k + j for i in quedan for j in range(beams_k)]
        N_remaining = len(quedan)
        sel = torch.tensor(restantes)
        out_idx = out_idx.index_select(0, sel)
        log_probs = log_probs.index_select(0, sel)
        batch_index = batch_index.index_select(0, sel)
        kcache, vcache, salidas = kcache[restantes], vcache[restantes], salidas[restantes]
        kmem, vmem, input_mask = kmem[quedan], vmem[quedan], input_mask[quedan]

    if len(finished_hypos) < N:
        for i in range(N):
            if i not in finished_hypos:
                sample_indices = (batch_index == i).nonzero(as_tuple=True)[0]
                if sample_indices.numel() > 0:
                    b = int(sample_indices[0])
                    finished_hypos[i] = out_idx[b], torch.exp(log_probs[b]).item(), salidas[b]
                else:
                    finished_hypos[i] = (torch.tensor([end_tok]), 0.0, np.zeros((1, E), dtype=np.float32))
    assert len(finished_hypos) == N

    result = []
    with torch.no_grad():
        for i in range(N):
            final_idx, prob, decoded = finished_hypos[i]
            color_feats = model.color_pred1(torch.from_numpy(np.ascontiguousarray(decoded)).unsqueeze(0))
            fg_pred, bg_pred = model.color_pred_fg(color_feats), model.color_pred_bg(color_feats)
            fg_ind_pred, bg_ind_pred = model.color_pred_fg_ind(color_feats), model.color_pred_bg_ind(color_feats)
            result.append((final_idx[1:], prob, fg_pred[0], bg_pred[0], fg_ind_pred[0], bg_ind_pred[0]))
    return result


def _crear_red():
    """OCR48OpenVINO según MANGASCAN_OCR_DEVICE, o None (-> PyTorch)."""
    m = modo()
    if m == "TORCH":
        return None
    try:
        from .aceleracion import gpu_disponible
    except Exception as e:
        logger.info(f"OCR 48px: OpenVINO no disponible ({e}); sigue en PyTorch")
        return None
    candidatos = []
    if m == "GPU" and gpu_disponible():
        candidatos.append("GPU")
    if m in ("AUTO", "CPU"):
        candidatos.append("CPU")
    for disp in candidatos:
        try:
            return OCR48OpenVINO(disp)
        except Exception as e:
            logger.warning(f"OCR 48px: no se pudo usar OpenVINO {disp} ({e})")
    logger.info("OCR 48px: PyTorch (CPU)")
    return None


def activar() -> bool:
    """Hace que Model48pxOCR use OpenVINO tras cargar sus pesos. False si sigue en PyTorch.

    La red se compila al cargar el OCR (primera página), no aquí: para entonces el
    orquestador ya decidió si solapa el OCR con la iGPU y cuántos hilos le deja
    (ocr_rapido.hilos()), y OpenVINO usa los mismos. Si no compila, sigue PyTorch, que
    con ocr_rapido.aplicar() es el beam search rápido de ocr_rapido.py.
    """
    if _estado["activo"]:
        return True
    if modo() == "TORCH":
        return False
    try:
        import openvino  # noqa: F401
        from manga_translator.ocr.model_48px import Model48pxOCR
    except Exception as e:
        logger.info(f"OCR 48px: OpenVINO no disponible ({e}); sigue en PyTorch")
        return False
    d = _dir_modelos()
    if not all((d / f"{n}.{ext}").exists() for n in modelos_ocr() for ext in ("xml", "bin")):
        logger.info(f"OCR 48px: sin modelos OpenVINO en {d}; sigue en PyTorch")
        return False
    carga_original = Model48pxOCR._load
    red_compilada = []  # [red] o [None] tras el primer intento

    async def _load(self, device):
        await carga_original(self, device)
        modelo = self.model
        if getattr(modelo, "_mangascan_ov", False) or getattr(self, "use_gpu", False):
            return  # ya parcheado, o usa CUDA/MPS: se deja como está
        if not red_compilada:
            red_compilada.append(_crear_red())
            if red_compilada[0] is not None:
                _estado["dispositivo"] = red_compilada[0].dispositivo
                logger.info(f"OCR 48px: OpenVINO {red_compilada[0].dispositivo}"
                            + (f", {_hilos_cpu()} hilos" if red_compilada[0].dispositivo == "CPU" and _hilos_cpu() else ""))
        red = red_compilada[0]
        if red is None:
            return
        # Vuelta atrás: el método de la clase, que ocr_rapido.aplicar() ya cambió por el rápido
        original = modelo.infer_beam_batch_tensor
        # Mismo beam search que beam_search() (bit a bit), con las opciones con pérdida
        from .ocr_decodificacion import beam_search_ov

        def infer_ov(img, img_widths, beams_k=5, start_tok=1, end_tok=2, pad_tok=0, max_finished_hypos=2, max_seq_length=384):
            try:
                t = time.time()
                r = beam_search_ov(red, modelo, img, img_widths, beams_k, start_tok, end_tok, max_finished_hypos, max_seq_length)
                _estado["t"] += time.time() - t
                _estado["lotes"] += 1
                return r
            except Exception as e:
                _estado["fallos"] += 1
                logger.warning(f"  OCR OpenVINO falló ({e}); este lote va por PyTorch")
                return original(img, img_widths, beams_k=beams_k, start_tok=start_tok, end_tok=end_tok,
                                pad_tok=pad_tok, max_finished_hypos=max_finished_hypos, max_seq_length=max_seq_length)

        modelo.infer_beam_batch_tensor = infer_ov
        modelo._mangascan_ov = True

    Model48pxOCR._load = _load
    _estado.update(activo=True, dispositivo=None)
    logger.info("OCR 48px: OpenVINO preparado (se compila al cargar el OCR)")
    return True


def resumen() -> str | None:
    if not _estado["activo"] or _estado["dispositivo"] is None:
        return None
    media = f"{_estado['t'] / _estado['lotes']:.2f}s/lote" if _estado["lotes"] else "sin uso"
    from .ocr_decodificacion import _estado as dec
    return (f"OCR OpenVINO {_estado['dispositivo']}: {media}, {_estado['fallos']} fallo(s) con vuelta a PyTorch, "
            f"{dec['cortadas']} línea(s) sin salvación cortadas")
