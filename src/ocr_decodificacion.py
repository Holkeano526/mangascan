"""
Decodificación (beam search) del OCR `48px` con OpenVINO, y opciones con pérdida.

Perfil en el NAS (i5-1135G7, 2 CPU, OpenVINO CPU, 10 páginas en japonés, 170 líneas;
ver README, "Decodificación del OCR"):

  encoder (ConvNeXt + transformer)          ~85 %
  paso del decodificador en OpenVINO        ~14 %   (sobre todo la capa de salida de
                                                     46 272 caracteres, por haz y paso)
  Python del beam search y armado de lotes   <1 %

Así que el bucle en Python apenas cuenta: lo que se puede ganar sin cambiar el texto es
poco, y lo grande (menos haces) cambia texto. Este módulo:

1. `beam_search_ov`: el mismo beam search que ocr_openvino.beam_search (mismo orden, mismos
   desempates, mismo "fallo" del original de no reordenar la caché entre haces), con el
   historial de tokens en numpy, sin conversiones torch↔numpy por paso salvo el top-k
   entre haces (se deja en torch para que los empates se resuelvan igual). Texto,
   probabilidad y colores idénticos bit a bit.

2. Corte de líneas sin salvación (activado; MANGASCAN_OCR_CORTE=0 lo quita): quien llama
   descarta las líneas con probabilidad < config.prob (0,2), y la probabilidad del mejor haz
   nunca sube de un paso al siguiente. En cuanto una línea queda por debajo, deja de
   decodificarse: se descartaría igual. Las líneas que pasan el umbral no cambian (en las
   322 líneas del tomo de prueba, ni un bit de probabilidad ni de color; en teoría, como
   cuando termina cualquier línea, el lote pierde filas antes y OpenVINO podría redondear
   distinto el último bit). Sobre todo evita el caso de una línea ilegible que el 48px lee en bucle: agotaba la
   salvaguarda de abajo y el lote entero se repetía en PyTorch (~11 s por tomo en el NAS).

3. Opciones con pérdida, DESACTIVADAS por defecto (medidas en el README):
   MANGASCAN_OCR_HACES=N      haces del beam search (5 por defecto; 1 = greedy). Vale
                              también para PyTorch.
   MANGASCAN_OCR_GREEDY=U     greedy para todo el lote y beam search de 5 haces solo para
                              las líneas con probabilidad < U (p. ej. 0.9). Solo OpenVINO;
                              reutiliza la salida del encoder.
"""
from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

BEAMS_K = 5   # haces del modelo original (y top-k que devuelve el IR del paso)
E = 320       # dimensión del decodificador
N_CAPAS = 5
_avisado = False
_estado = {"cortadas": 0}   # líneas que dejaron de decodificarse por no poder pasar el umbral


def corte_env() -> bool:
    """MANGASCAN_OCR_CORTE=0 desactiva el corte de líneas sin salvación (ver decodificar())."""
    return os.environ.get("MANGASCAN_OCR_CORTE", "1").strip().lower() not in ("0", "no", "off")


# Holgura del corte, en log-probabilidad: la cuenta del beam search va en float32 y la
# probabilidad final se calcula con exp(); con esto el corte nunca toca una línea que
# acabaría justo en el umbral por redondeo.
HOLGURA_CORTE = 1e-3


def log_corte(umbral) -> float | None:
    """Log-probabilidad por debajo de la cual una línea ya no puede llegar a `umbral`.

    En el beam search la log-probabilidad de cada haz es la de su padre más la del
    carácter nuevo (<= 0; 0 si el haz ya terminó), y en float32 sumar algo <= 0 nunca
    sube el resultado. Así que la del MEJOR haz de una línea no sube nunca de un paso al
    siguiente, y la probabilidad final de la línea (la del mejor haz terminado o la del
    primero si se agota la longitud) es <= que la del mejor haz de cualquier paso.
    """
    if not umbral or umbral <= 0 or not corte_env():
        return None
    return float(np.log(umbral)) - HOLGURA_CORTE


def haces_env() -> int:
    """MANGASCAN_OCR_HACES (1..5); 5 = original."""
    try:
        return min(BEAMS_K, max(1, int(os.environ.get("MANGASCAN_OCR_HACES", BEAMS_K))))
    except ValueError:
        return BEAMS_K


def greedy_env() -> float | None:
    """MANGASCAN_OCR_GREEDY: umbral de probabilidad para repetir con beam search (None = apagado)."""
    v = os.environ.get("MANGASCAN_OCR_GREEDY", "").strip()
    if not v or v in ("0", "off", "no"):
        return None
    try:
        u = float(v)
    except ValueError:
        return None
    return u if 0 < u <= 1 else None


def opciones_con_perdida() -> str | None:
    """Texto para el log si hay alguna opción con pérdida activa."""
    partes = []
    if haces_env() != BEAMS_K:
        partes.append(f"{haces_env()} haces")
    if greedy_env() is not None:
        partes.append(f"greedy con beam search si prob < {greedy_env()}")
    if 0 < margen_env() < MARGEN_EXACTO:
        partes.append(f"margen de {margen_env()} px")
    return ", ".join(partes) or None


def _tablas(model):
    from .ocr_openvino import TablasXPOS
    t = getattr(model, "_mangascan_xpos", None)
    if t is None:
        t = model._mangascan_xpos = TablasXPOS(model.decoders[0].self_attn.xpos)
    return t


def margen_env() -> int:
    """MANGASCAN_OCR_MARGEN: relleno (px) que se deja a la derecha de cada línea al codificar.
    0 = sin recorte (todo el lote al ancho de la línea más larga, como el original)."""
    v = os.environ.get("MANGASCAN_OCR_MARGEN", "").strip().lower()
    if v in ("off", "no"):
        return 0
    try:
        return max(0, int(v)) if v else MARGEN_EXACTO
    except ValueError:
        return MARGEN_EXACTO


# Campo receptivo del backbone hacia la derecha, en píxeles: stem (7, 2, 3) + 4 bloques de
# 7 a 1/2 + 12 bloques de 7 a 1/4 + 10 de 5 a 1/4 + 8 de 3 a 1/4 ≈ 290 px. La última columna
# válida de la memoria ((w+3)//4 + 2) cae en ~w+8, así que lo que hay más allá de w+300 no
# influye en ninguna columna válida. Con 320 px de margen el cálculo es el mismo que con
# todo el relleno del lote (ver codificar()).
MARGEN_EXACTO = 320
COSTE_LLAMADA = 32  # coste fijo de una llamada al encoder, en columnas (medido en el NAS)


def agrupar(objetivos: list[int], coste_llamada: int = COSTE_LLAMADA) -> list[list[int]]:
    """Reparte las líneas en sublotes minimizando sum(n_g * ancho_g + coste_llamada), donde
    ancho_g es el mayor objetivo del sublote (todas se rellenan hasta él). El coste del
    encoder en el NAS es lineal en líneas × columnas: no hay ganancia por lote, solo el coste
    fijo de cada llamada. Programación dinámica sobre las líneas ordenadas por objetivo."""
    orden = sorted(range(len(objetivos)), key=lambda i: objetivos[i])
    t = [objetivos[i] for i in orden]
    n = len(t)
    mejor = [0.0] + [float("inf")] * n
    corte = [0] * (n + 1)
    for j in range(1, n + 1):          # sublote = orden[i:j], ancho t[j-1]
        for i in range(j):
            c = mejor[i] + (j - i) * t[j - 1] + coste_llamada
            if c < mejor[j]:
                mejor[j], corte[j] = c, i
    grupos, j = [], n
    while j > 0:
        grupos.append(orden[corte[j]:j])
        j = corte[j]
    return grupos[::-1]


def codificar(red, model, img, img_widths, margen=None):
    """Encoder de OpenVINO: (kmem, vmem, máscara, longitudes válidas).

    El original codifica el lote entero al ancho W de la línea más larga (+7): en el NAS, el
    42 % de las columnas que pasan por el encoder son relleno, y el encoder cuesta lo mismo
    por columna con lote o sin él. Aquí cada línea se codifica solo hasta
    min(W, ancho + margen), en sublotes de anchos parecidos (agrupar()):

    - El relleno es el mismo (-1) hasta ese ancho; más allá el original seguía con -1 y aquí
      empieza el relleno de ceros de las convoluciones, pero eso queda fuera del campo
      receptivo de las columnas válidas si margen >= MARGEN_EXACTO.
    - El transformer del encoder enmascara el relleno, y las tablas XPOS son las del ancho
      completo (las primeras filas), así que cada posición válida ve los mismos valores.
    - La memoria se devuelve con el ancho completo; las columnas que no se calcularon quedan
      a cero y están enmascaradas (pesan exactamente 0 en la atención cruzada).

    Es el mismo cálculo; solo cambia la forma de las operaciones (lotes y anchos menores), lo
    que puede mover el último bit de algún valor. Ver README para lo medido.
    """
    N, C, H, W = img.shape
    assert H == 48 and C == 3
    margen = margen_env() if margen is None else margen
    tablas = _tablas(model)
    img_np = np.ascontiguousarray(img.detach().cpu().numpy(), dtype=np.float32)
    wf = W // 4
    validas = [(x + 3) // 4 + 2 for x in img_widths]
    mask = np.zeros((N, wf), dtype=bool)
    for i, l in enumerate(validas):
        mask[i, l:] = True
    qc, qs = tablas(wf, 0, False)
    kc, ks = tablas(wf, 0, True)
    objetivos = [min(W, max(w + margen, 4 * v)) for w, v in zip(img_widths, validas)]
    if margen <= 0 or N == 0 or min(objetivos) >= W:
        kmem, vmem = red.encoder(img_np, mask, qc, qs, kc, ks)
        assert kmem.shape[3] == wf, f"ancho de memoria {kmem.shape[3]} != {wf}"
        return kmem, vmem, mask, validas

    kmem = vmem = None
    for g in agrupar(objetivos):
        g = sorted(g)
        ancho = max(objetivos[i] for i in g)
        wg = ancho // 4
        if len(g) == N and wg == wf:
            x, m = img_np, mask
        else:
            x = np.ascontiguousarray(img_np[g, :, :, :ancho])
            m = np.ascontiguousarray(mask[g, :wg])
        kg, vg = red.encoder(x, m, qc[:wg], qs[:wg], kc[:wg], ks[:wg])
        assert kg.shape[3] == wg, f"ancho de memoria {kg.shape[3]} != {wg}"
        if kmem is None:
            kmem = np.zeros((N,) + kg.shape[1:3] + (wf, kg.shape[4]), dtype=kg.dtype)
            vmem = np.zeros_like(kmem)
        kmem[g, :, :, :wg] = kg
        vmem[g, :, :, :wg] = vg
    return kmem, vmem, mask, validas


def decodificar(red, model, kmem, vmem, mask, limite, beams_k=BEAMS_K, start_tok=1, end_tok=2,
                max_finished_hypos=2, max_seq_length=255, umbral=None):
    """Beam search sobre la memoria ya codificada. Devuelve, por línea,
    (tokens con el de inicio [np.int64], prob [float], salidas del decodificador [T, E]).

    Reproduce ocr_openvino.beam_search paso a paso: las mismas entradas a OpenVINO y el
    mismo top-k (torch) entre haces, así que el resultado es idéntico bit a bit.

    umbral: probabilidad por debajo de la cual quien llama descarta la línea (config.prob,
    0,2). Si se da, una línea deja de decodificarse en cuanto su mejor haz ya está por
    debajo (ver log_corte()): su probabilidad final nunca podría superarlo, así que se
    descartaría igual. Se devuelve con lo leído hasta ahí y esa probabilidad (< umbral).
    """
    import torch

    tablas = _tablas(model)
    N = kmem.shape[0]
    k = beams_k
    max_fin = min(max_finished_hypos, k)

    def paso(tok, kcache, vcache, kmem, vmem, mask, step):
        qc, qs = tablas(1, step, False)
        kc, ks = tablas(step + 1, 0, True)
        return red.paso_decoder(tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks)

    # Historial de tokens preasignado: fila = haz vivo, columna = paso
    largo = min(max_seq_length, limite + 2) + 1
    toks = np.full((N, largo), start_tok, dtype=np.int64)
    vacia = np.zeros((N, N_CAPAS, 0, E), dtype=np.float32)
    val, idx, kn, vn, sal = paso(toks[:, 0].copy(), vacia, vacia, kmem, vmem, mask, 0)
    # Caché por haz: K/V de cada capa y la salida de cada paso (para el color)
    kcache = np.repeat(kn[:, :, None, :], k, axis=0)
    vcache = np.repeat(vn[:, :, None, :], k, axis=0)
    salidas = np.repeat(sal[:, None, :], k, axis=0)
    toks = np.repeat(toks, k, axis=0)
    toks[:, 1] = idx[:, :k].reshape(-1)
    log_probs = np.ascontiguousarray(val[:, :k].reshape(-1), dtype=np.float32)
    linea = np.arange(N)            # línea original de cada línea viva
    resultado = {}
    vivas = N
    corte = log_corte(umbral)

    for step in range(1, max_seq_length):
        if step > limite:
            raise RuntimeError(f"haces sin terminar tras {step} pasos")
        ultimo = np.ascontiguousarray(toks[:, step])
        val, idx, kn, vn, sal = paso(ultimo, kcache, vcache, kmem, vmem, mask, step)
        kcache = np.concatenate([kcache, kn[:, :, None, :]], axis=2)
        vcache = np.concatenate([vcache, vn[:, :, None, :]], axis=2)
        salidas = np.concatenate([salidas, sal[:, None, :]], axis=1)

        valores = np.array(val[:, :k], dtype=np.float32)
        indices = np.array(idx[:, :k], dtype=np.int64)
        fin = ultimo == end_tok
        valores[fin] = 0
        indices[fin] = end_tok

        # Mismas cuentas en float32 y mismo top-k (torch) que el original: mismos desempates
        cand = (log_probs[:, None] + valores).reshape(vivas, k * k)
        top_v, top_i = torch.from_numpy(cand).topk(k, dim=1)
        top_v, top_i = top_v.numpy(), top_i.numpy()
        base = (np.arange(vivas) * k)[:, None]
        origen = (base + top_i // k).reshape(-1)          # haz del que viene cada candidato
        nuevo = indices[origen, (top_i % k).reshape(-1)]  # carácter añadido
        toks = toks[origen]
        toks[:, step + 1] = nuevo
        log_probs = top_v.reshape(-1)
        # OJO: como el original, la caché NO se reordena con `origen` (la fila j sigue siendo
        # la del haz j). Se reproduce igual para no cambiar resultados.

        terminados = (nuevo == end_tok).reshape(vivas, k).sum(axis=1) >= max_fin
        salen = terminados
        if corte is not None:
            # Líneas sin salvación: su mejor haz ya está por debajo del umbral de descarte
            perdidas = (top_v.max(axis=1) < corte) & ~terminados
            if perdidas.any():
                salen = terminados | perdidas
                for i in np.flatnonzero(perdidas):
                    r = i * k              # top-k ordenado: el primer haz es el mejor
                    resultado[int(linea[i])] = (toks[r, :step + 2].copy(), float(np.exp(top_v[i, 0])), salidas[r])
                _estado["cortadas"] += int(perdidas.sum())
        if not salen.any():
            continue
        hechas = np.flatnonzero(terminados)
        for i in hechas:
            lp = top_v[i]
            best = int(np.argmax(lp))
            r = i * k + best
            resultado[int(linea[i])] = (toks[r, :step + 2].copy(), torch.exp(torch.from_numpy(lp[best:best + 1]))[0].item(),
                                        salidas[r])
        quedan = np.flatnonzero(~salen)
        if quedan.size == 0:
            break
        filas = (quedan[:, None] * k + np.arange(k)).reshape(-1)
        vivas = quedan.size
        toks, log_probs = toks[filas], log_probs[filas]
        kcache, vcache, salidas = kcache[filas], vcache[filas], salidas[filas]
        kmem, vmem, mask = kmem[quedan], vmem[quedan], mask[quedan]
        linea = linea[quedan]
    else:
        step = max_seq_length - 1

    if len(resultado) < N:
        # Igual que el original: primer haz de cada línea sin terminar
        for pos, i in enumerate(linea.tolist()):
            if i not in resultado:
                r = pos * k
                resultado[i] = (toks[r, :step + 2].copy(), torch.exp(torch.from_numpy(log_probs[r:r + 1]))[0].item(),
                                salidas[r])
        for i in range(N):
            resultado.setdefault(i, (np.array([start_tok, end_tok]), 0.0, np.zeros((1, E), dtype=np.float32)))
    return [resultado[i] for i in range(N)]


def _colores(model, hipotesis):
    import torch
    result = []
    with torch.no_grad():
        for toks, prob, decoded in hipotesis:
            color_feats = model.color_pred1(torch.from_numpy(np.ascontiguousarray(decoded)).unsqueeze(0))
            fg_pred, bg_pred = model.color_pred_fg(color_feats), model.color_pred_bg(color_feats)
            fg_ind_pred, bg_ind_pred = model.color_pred_fg_ind(color_feats), model.color_pred_bg_ind(color_feats)
            result.append((torch.from_numpy(toks[1:]), prob, fg_pred[0], bg_pred[0], fg_ind_pred[0], bg_ind_pred[0]))
    return result


def beam_search_ov(red, model, img, img_widths, beams_k=BEAMS_K, start_tok=1, end_tok=2, max_finished_hypos=2,
                   max_seq_length=255, haces=None, greedy_umbral=None, margen=None):
    """Sustituto de ocr_openvino.beam_search. Con los valores por defecto da el mismo
    resultado bit a bit. `haces` y `greedy_umbral` (o MANGASCAN_OCR_HACES/GREEDY si son
    None) activan las opciones con pérdida."""
    global _avisado
    if haces is None and greedy_umbral is None and not _avisado:
        _avisado = True
        if opciones_con_perdida():
            logger.info(f"OCR 48px: decodificación con pérdida: {opciones_con_perdida()}")
    haces = haces_env() if haces is None else haces
    greedy_umbral = greedy_env() if greedy_umbral is None else greedy_umbral
    k = min(beams_k, haces, BEAMS_K)
    kmem, vmem, mask, validas = codificar(red, model, img, img_widths, margen)
    # Salvaguarda de ocr_openvino: una línea no puede tener muchos más caracteres que
    # columnas de memoria; si un haz sigue, el dispositivo devuelve basura.
    limite = max(validas) + 8
    args = dict(start_tok=start_tok, end_tok=end_tok, max_finished_hypos=max_finished_hypos, max_seq_length=max_seq_length)

    # Umbral de descarte de quien llama (ocr_etapa lo deja en el modelo): ver decodificar()
    args["umbral"] = getattr(model, "_mangascan_umbral", None)
    if greedy_umbral:
        hip = decodificar(red, model, kmem, vmem, mask, limite, beams_k=1, **args)
        dudosas = [i for i, h in enumerate(hip) if h[1] < greedy_umbral]
        if dudosas:
            sel = np.array(dudosas)
            lim = max(validas[i] for i in dudosas) + 8
            rep = decodificar(red, model, kmem[sel], vmem[sel], mask[sel], lim, beams_k=BEAMS_K, **args)
            for i, h in zip(dudosas, rep):
                hip[i] = h
    else:
        hip = decodificar(red, model, kmem, vmem, mask, limite, beams_k=k, **args)
    return _colores(model, hip)


def ajustar_haces_torch(infer_original):
    """Envuelve OCR.infer_beam_batch_tensor (PyTorch) para usar MANGASCAN_OCR_HACES."""
    def infer(self, img, img_widths, beams_k=BEAMS_K, start_tok=1, end_tok=2, pad_tok=0,
              max_finished_hypos=2, max_seq_length=384):
        k = min(beams_k, haces_env())
        return infer_original(self, img, img_widths, beams_k=k, start_tok=start_tok, end_tok=end_tok,
                              pad_tok=pad_tok, max_finished_hypos=min(max_finished_hypos, k),
                              max_seq_length=max_seq_length)
    infer.__wrapped__ = infer_original
    return infer
