"""Hilos según las CPU del contenedor (src/recursos.py)."""
import os

import pytest

from src import recursos as r


@pytest.mark.parametrize("cpu_max, afinidad, esperado", [
    ("400000 100000", set(range(8)), 4),     # --cpus 4 en un host de 8 hilos
    ("300000 100000", set(range(8)), 3),
    ("250000 100000", set(range(8)), 3),     # 2,5 CPU -> 3
    ("200000 100000", {0, 1}, 2),
    ("400000 100000", {0, 1}, 2),            # cpuset más pequeño que la cuota
    ("max 100000", set(range(8)), 8),        # sin cuota
    ("basura", set(range(4)), 4),
])
def test_cpus_contenedor(cpu_max, afinidad, esperado):
    assert r.cpus_contenedor(cpu_max, afinidad) == esperado


@pytest.mark.parametrize("cpus, fisicos, esperado", [(4, 4, 4), (8, 4, 4), (2, 4, 2), (3, 4, 3)])
def test_hilos_recomendados(cpus, fisicos, esperado):
    assert r.hilos_recomendados(cpus, fisicos) == esperado


@pytest.mark.parametrize("valor, esperado", [
    (None, (3, "auto")), ("", (3, "auto")), ("auto", (3, "auto")), ("0", (3, "auto")),
    ("2", (2, "fijado")), ("4", (4, "fijado")),
])
def test_decidir_hilos(valor, esperado):
    assert r.decidir_hilos(valor, cpus=4, recomendados=3) == esperado


def test_decidir_hilos_baja_si_supera_las_cpu():
    hilos, motivo = r.decidir_hilos("8", cpus=4, recomendados=4)
    assert hilos == 4 and "bajado" in motivo


def test_decidir_hilos_valor_invalido():
    assert r.decidir_hilos("muchos", cpus=4, recomendados=4)[0] == 4


def test_configurar_fija_omp_y_mkl(monkeypatch):
    monkeypatch.setattr(r, "cpus_contenedor", lambda: 2)
    monkeypatch.setattr(r, "nucleos_fisicos", lambda: 4)
    monkeypatch.setenv("OMP_NUM_THREADS", "auto")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    info = r.configurar()
    assert info["hilos"] == 2
    assert os.environ["OMP_NUM_THREADS"] == "2" and os.environ["MKL_NUM_THREADS"] == "2"
