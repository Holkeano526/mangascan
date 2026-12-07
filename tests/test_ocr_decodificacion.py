"""Beam search de ocr_decodificacion contra el de ocr_openvino con una red falsa (sin modelos)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import ocr_decodificacion as d  # noqa: E402
from src import ocr_openvino as o  # noqa: E402

V = 40  # vocabulario falso; 2 = fin


class RedFalsa:
    """Determinista: la salida depende de las entradas igual que una red de verdad
    (token, caché de cada haz, memoria de su línea y paso), así que dos bucles que pasen las
    mismas entradas obtienen las mismas salidas."""

    def __init__(self, semilla=0):
        g = np.random.default_rng(semilla)
        self.emb = g.normal(size=(V, d.E)).astype(np.float32)
        self.proy = g.normal(size=(d.E, V)).astype(np.float32) * 0.05

    def encoder(self, img, mask, qc, qs, kc, ks):
        n, wf = mask.shape
        base = img.mean(axis=(1, 2))[:, :wf * 4:4]  # N, wf
        kmem = np.broadcast_to(base[:, None, None, :, None], (n, 5, 4, wf, 80)).astype(np.float32).copy()
        return kmem, kmem * 0.5

    def paso_decoder(self, tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks):
        b = tok.shape[0]
        haces = b // kmem.shape[0]
        # como la atención cruzada: solo cuentan las columnas no enmascaradas
        mem = np.repeat((kmem[:, 0, 0, :, 0] * ~mask).sum(axis=1), haces)[:, None]
        h = self.emb[tok] + 0.01 * kcache.sum(axis=(1, 2)) + 0.1 * mem
        paso = kc.shape[0] - 1
        logits = h @ self.proy
        logits[:, 2] += 0.6 * paso - 3          # el fin se vuelve probable con los pasos
        logp = torch.from_numpy(logits).log_softmax(-1)
        val, idx = logp.topk(5, dim=1)
        kn = np.repeat(h[:, None, :], 5, axis=1)
        return val.numpy(), idx.numpy(), kn, kn * 0.3, h.copy()


class ModeloFalso(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.color_pred1 = torch.nn.Linear(d.E, 64)
        self.color_pred_fg = torch.nn.Linear(64, 3)
        self.color_pred_bg = torch.nn.Linear(64, 3)
        self.color_pred_fg_ind = torch.nn.Linear(64, 2)
        self.color_pred_bg_ind = torch.nn.Linear(64, 2)
        z = np.zeros((1, 80), dtype=np.float32)
        self._mangascan_xpos = lambda n, off, down: (np.zeros((n, 80), np.float32), z)


def _lote(semilla, n, maximo=200):
    g = torch.Generator().manual_seed(semilla)
    anchos = sorted(int(x) for x in torch.randint(40, maximo, (n,), generator=g))
    w = 4 * (max(anchos) + 7) // 4
    return torch.rand(n, 3, 48, w, generator=g) * 2 - 1, anchos


@pytest.mark.parametrize("semilla, n", [(1, 1), (2, 5), (3, 16), (4, 9)])
def test_identico_a_ocr_openvino(semilla, n):
    red, m = RedFalsa(semilla), ModeloFalso()
    img, anchos = _lote(semilla, n)
    a = o.beam_search(red, m, img, anchos, 5, max_seq_length=255)
    b = d.beam_search_ov(red, m, img, anchos, 5, max_seq_length=255, haces=5, greedy_umbral=0, margen=0)
    assert len(a) == len(b) == n
    for x, y in zip(a, b):
        assert torch.equal(x[0], y[0])
        assert x[1] == y[1]
        for p, q in zip(x[2:], y[2:]):
            assert torch.equal(p, q)


def test_greedy_y_haces_funcionan():
    red, m = RedFalsa(5), ModeloFalso()
    img, anchos = _lote(5, 7)
    for kw in ({"haces": 1}, {"haces": 3}, {"greedy_umbral": 0.9}):
        r = d.beam_search_ov(red, m, img, anchos, 5, max_seq_length=255, **{"haces": 5, "greedy_umbral": 0, **kw})
        assert len(r) == 7 and all(0 <= x[1] <= 1 for x in r)


def test_greedy_umbral_1_es_beam_completo():
    """Con umbral 1 todas las líneas se repiten con 5 haces: mismo texto que el beam search."""
    red, m = RedFalsa(6), ModeloFalso()
    img, anchos = _lote(6, 6)
    a = d.beam_search_ov(red, m, img, anchos, 5, haces=5, greedy_umbral=0)
    b = d.beam_search_ov(red, m, img, anchos, 5, haces=5, greedy_umbral=1.0)
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a, b))


@pytest.mark.parametrize("valor, esperado", [(None, 5), ("3", 3), ("1", 1), ("9", 5), ("0", 1), ("x", 5)])
def test_haces_env(monkeypatch, valor, esperado):
    if valor is None:
        monkeypatch.delenv("MANGASCAN_OCR_HACES", raising=False)
    else:
        monkeypatch.setenv("MANGASCAN_OCR_HACES", valor)
    assert d.haces_env() == esperado


@pytest.mark.parametrize("valor, esperado", [(None, None), ("0", None), ("0.9", 0.9), ("2", None), ("x", None)])
def test_greedy_env(monkeypatch, valor, esperado):
    if valor is None:
        monkeypatch.delenv("MANGASCAN_OCR_GREEDY", raising=False)
    else:
        monkeypatch.setenv("MANGASCAN_OCR_GREEDY", valor)
    assert d.greedy_env() == esperado


class RedLocal(RedFalsa):
    """Encoder con campo receptivo local (±R px) y relleno de ceros fuera de la imagen, como
    las convoluciones: las columnas válidas no dependen de lo que haya más allá de w + R."""
    R = 40

    def encoder(self, img, mask, qc, qs, kc, ks):
        n, wf = mask.shape
        col = img[..., :wf * 4].mean(axis=(1, 2))                    # N, W
        pad = np.pad(col, ((0, 0), (self.R, self.R)))
        acum = np.cumsum(pad, axis=1, dtype=np.float64)
        ventana = (acum[:, 2 * self.R:] - np.pad(acum, ((0, 0), (1, 0)))[:, :-2 * self.R - 1])
        base = (ventana[:, ::4][:, :wf] / (2 * self.R + 1) / 50).astype(np.float32)
        kmem = np.broadcast_to(base[:, None, None, :, None], (n, 5, 4, wf, 80)).copy()
        return kmem, kmem * 0.5


def test_agrupar():
    assert d.agrupar([]) == []
    g = d.agrupar([100, 900, 110, 905, 120], coste_llamada=32)
    assert sorted(sum(g, [])) == [0, 1, 2, 3, 4]
    assert sorted(map(sorted, g)) == [[0, 2, 4], [1, 3]]
    assert d.agrupar([100, 900], coste_llamada=10 ** 6) == [[0, 1]]   # llamar cuesta mucho: un lote


@pytest.mark.parametrize("semilla", [7, 8])
def test_margen_mismo_texto(semilla):
    """Recortar el relleno con margen >= campo receptivo da lo mismo que el lote entero."""
    red, m = RedLocal(semilla), ModeloFalso()
    img, anchos = _lote(semilla, 12, maximo=900)
    for i, w in enumerate(anchos):          # relleno -1 a la derecha, como Model48pxOCR
        img[i, :, :, w:] = -1
    a = d.beam_search_ov(red, m, img, anchos, 5, haces=5, greedy_umbral=0, margen=0)
    b = d.beam_search_ov(red, m, img, anchos, 5, haces=5, greedy_umbral=0, margen=4 * RedLocal.R + 16)
    assert [x[0].tolist() for x in a] == [y[0].tolist() for y in b]
    assert np.allclose([x[1] for x in a], [y[1] for y in b], rtol=1e-5)


# ─── Corte de líneas que ya no pueden pasar el umbral de descarte ─────────

class RedSinFin(RedFalsa):
    """Como RedFalsa, pero el fin nunca es probable: los haces no terminan (como una línea
    ilegible que el 48px lee en bucle)."""

    def paso_decoder(self, tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks):
        val, idx, kn, vn, h = super().paso_decoder(tok, kcache, vcache, kmem, vmem, mask, qc, qs, kc, ks)
        if (idx == 2).any():
            idx = np.where(idx == 2, 3, idx)
        return val, idx, kn, vn, h


def _con_umbral(umbral):
    m = ModeloFalso()
    m._mangascan_umbral = umbral
    return m


@pytest.mark.parametrize("semilla, n", [(11, 16), (12, 9), (13, 5)])
def test_corte_no_cambia_las_lineas_que_pasan_el_umbral(semilla, n):
    """Las líneas que pasan el umbral salen idénticas (bit a bit); las demás, por debajo."""
    red = RedFalsa(semilla)
    img, anchos = _lote(semilla, n)
    ref = d.beam_search_ov(red, ModeloFalso(), img, anchos, 5, haces=5, greedy_umbral=0, margen=0)
    probs = sorted(x[1] for x in ref)
    umbral = probs[len(probs) // 2]          # la mitad de las líneas quedan por debajo
    r = d.beam_search_ov(red, _con_umbral(umbral), img, anchos, 5, haces=5, greedy_umbral=0, margen=0)
    for x, y in zip(ref, r):
        if x[1] >= umbral:
            assert torch.equal(x[0], y[0]) and x[1] == y[1]
            for p, q in zip(x[2:], y[2:]):
                assert torch.equal(p, q)
        else:
            assert y[1] < umbral


def test_corte_evita_el_error_de_haces_sin_terminar():
    """Sin corte, una línea que nunca termina agota la salvaguarda (y el lote se repetiría en
    PyTorch); con corte sale enseguida por debajo del umbral."""
    red = RedSinFin(14)
    img, anchos = _lote(14, 4)
    with pytest.raises(RuntimeError, match="haces sin terminar"):
        d.beam_search_ov(red, ModeloFalso(), img, anchos, 5, haces=5, greedy_umbral=0, margen=0)
    antes = d._estado["cortadas"]
    r = d.beam_search_ov(red, _con_umbral(0.2), img, anchos, 5, haces=5, greedy_umbral=0, margen=0)
    assert len(r) == 4 and all(x[1] < 0.2 for x in r)
    assert d._estado["cortadas"] == antes + 4


def test_corte_desactivado_con_variable(monkeypatch):
    monkeypatch.setenv("MANGASCAN_OCR_CORTE", "0")
    red = RedSinFin(15)
    img, anchos = _lote(15, 3)
    with pytest.raises(RuntimeError):
        d.beam_search_ov(red, _con_umbral(0.2), img, anchos, 5, haces=5, greedy_umbral=0, margen=0)
