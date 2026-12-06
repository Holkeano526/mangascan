"""
Recursos del proceso de traducción: hilos según las CPU del contenedor.

Se llama al arrancar el orquestador (un subproceso por tomo), ANTES de importar
PyTorch u OpenVINO, porque OpenMP y MKL leen OMP_NUM_THREADS/MKL_NUM_THREADS al cargar.

Hilos (OMP_NUM_THREADS / MKL_NUM_THREADS):
  - Sin definir, vacíos o "auto": se calculan como min(CPU del contenedor, núcleos
    físicos visibles). Las "CPU del contenedor" salen de la cuota de cgroup
    (`cpus:` del compose, /sys/fs/cgroup/cpu.max) redondeada hacia arriba, o de la
    afinidad (`cpuset`). PyTorch, sin esto, usa todos los núcleos físicos del host
    aunque el contenedor tenga menos CPU, y se frena a sí mismo.
  - Con un número mayor que las CPU del contenedor: se baja a esas CPU y se avisa.
    Más hilos que CPU solo provoca esperas por la cuota (throttling).
  - Con un número válido: se respeta.

La prioridad frente a otros contenedores la decide `cpu_shares` (peso del cgroup), no el
nice del proceso: con cgroups v2 el nice solo ordena procesos dentro del mismo contenedor.
En el NAS, `cpu_shares: 128` + nice 10 no cambió ni la velocidad ni el impacto frente a
512 (ver README, "Recursos en el NAS").
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_VARS_HILOS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _leer(ruta: str | Path) -> str | None:
    try:
        return Path(ruta).read_text().strip()
    except OSError:
        return None


def _afinidad() -> set[int]:
    try:
        return set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return set(range(os.cpu_count() or 1))


def cpus_contenedor(cpu_max: str | None = None, afinidad: set[int] | None = None) -> int:
    """CPU que puede usar el proceso: cuota de cgroup v2 (o v1) redondeada hacia arriba,
    acotada por la afinidad. Con los argumentos es una función pura (tests)."""
    afin = afinidad if afinidad is not None else _afinidad()
    n = max(1, len(afin))
    if cpu_max is None:
        cpu_max = _leer("/sys/fs/cgroup/cpu.max")
        if cpu_max is None:  # cgroup v1
            q, p = _leer("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _leer("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if q and p:
                cpu_max = f"{q} {p}"
    if cpu_max:
        partes = cpu_max.split()
        try:
            cuota, periodo = int(partes[0]), int(partes[1])
            if cuota > 0 and periodo > 0:
                n = min(n, max(1, math.ceil(cuota / periodo - 1e-6)))
        except (ValueError, IndexError):
            pass  # "max 100000" = sin cuota
    return n


def nucleos_fisicos(afinidad: set[int] | None = None) -> int:
    """Núcleos físicos distintos entre las CPU visibles (sin contar hyper-threading)."""
    afin = afinidad if afinidad is not None else _afinidad()
    nucleos = set()
    for cpu in afin:
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        core, paquete = _leer(f"{base}/core_id"), _leer(f"{base}/physical_package_id")
        if core is None:
            return len(afin)
        nucleos.add((paquete, core))
    return max(1, len(nucleos))


def hilos_recomendados(cpus: int | None = None, fisicos: int | None = None) -> int:
    """min(CPU del contenedor, núcleos físicos)."""
    cpus = cpus if cpus is not None else cpus_contenedor()
    fisicos = fisicos if fisicos is not None else nucleos_fisicos()
    return max(1, min(cpus, fisicos))


def decidir_hilos(valor: str | None, cpus: int, recomendados: int) -> tuple[int, str]:
    """Hilos a usar a partir del valor de OMP_NUM_THREADS (función pura). Devuelve (hilos, motivo)."""
    v = (valor or "").strip().lower()
    if v in ("", "auto", "0"):
        return recomendados, "auto"
    try:
        n = int(v)
    except ValueError:
        return recomendados, f"valor no válido {valor!r}, auto"
    if n < 1:
        return recomendados, "auto"
    if n > cpus:
        return cpus, f"{n} > {cpus} CPU del contenedor, bajado"
    return n, "fijado"


def configurar() -> dict:
    """Fija OMP_NUM_THREADS y MKL_NUM_THREADS. Llamar antes de importar torch/openvino."""
    cpus = cpus_contenedor()
    rec = hilos_recomendados(cpus)
    hilos, motivo = decidir_hilos(os.environ.get("OMP_NUM_THREADS"), cpus, rec)
    for var in _VARS_HILOS:
        os.environ[var] = str(hilos)
    logger.info(f"Recursos: {cpus} CPU del contenedor, {hilos} hilos ({motivo})")
    return {"cpus": cpus, "hilos": hilos, "motivo": motivo}
