#!/usr/bin/env python3
"""Mide el impacto de MangaScan en el resto del NAS mientras corre un tomo.

Se ejecuta en el propio NAS (Python 3 sin dependencias), fuera de los contenedores:

    python3 monitor_nas.py --salida impacto.json [--duracion 600] [--parar /tmp/parar]

Para con Ctrl+C, SIGTERM, al cumplir --duracion o cuando aparece el archivo --parar.
Muestrea cada segundo:

- CPU del host (% ocupado), carga media, presión de CPU (PSI "some": % del tiempo en
  que algún proceso esperaba CPU) del host y de cada contenedor de --contenedores.
  La PSI por contenedor es la medida directa de "los demás contenedores se frenan".
- Memoria disponible, swap usada y páginas que entran/salen de swap (pswpin/pswpout).
- Temperatura del paquete de la CPU (x86_pkg_temp o coretemp) y frecuencia media
  de los núcleos; al final, % del tiempo con throttling térmico (paquete y núcleo)
  y potencia media del paquete (RAPL).

Y cada 2 s, en hilos aparte, la latencia de:
- HTTP: Jellyfin (/health), Immich (/api/server/ping), Filebrowser (/health),
  Uptime Kuma (/). Cualquier URL extra con --url.
- DNS: una consulta A por UDP a Pi-hole (127.0.0.1:53).
- Una "sonda de CPU": un bucle fijo de Python; si tarda más que en reposo, un
  proceso normal del host está esperando CPU.

Al acabar escribe un JSON con mediana, p95 y máximo de cada medida.
"""
import argparse
import json
import os
import random
import signal
import socket
import statistics
import struct
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

URLS = {
    "jellyfin": "http://127.0.0.1:8096/health",
    "immich": "http://127.0.0.1:2283/api/server/ping",
    "filebrowser": "http://127.0.0.1:8088/health",
    "uptime_kuma": "http://127.0.0.1:3001/",
}
CONTENEDORES = "jellyfin,immich_server,immich_machine_learning,pihole,netdata,qbittorrent"


def leer(ruta, defecto=""):
    try:
        return Path(ruta).read_text()
    except OSError:
        return defecto


def cpu_stat():
    v = [int(x) for x in leer("/proc/stat").split("\n", 1)[0].split()[1:]]
    ocioso = v[3] + v[4]
    return sum(v), ocioso


def psi_total(ruta):
    """Microsegundos acumulados de 'some' en un archivo de PSI (o None)."""
    for linea in leer(ruta).splitlines():
        if linea.startswith("some"):
            return int(linea.rsplit("total=", 1)[1])
    return None


def vmstat():
    d = {}
    for linea in leer("/proc/vmstat").splitlines():
        k, _, v = linea.partition(" ")
        if k in ("pswpin", "pswpout"):
            d[k] = int(v)
    return d


def meminfo():
    d = {}
    for linea in leer("/proc/meminfo").splitlines():
        k, _, v = linea.partition(":")
        if k in ("MemAvailable", "SwapTotal", "SwapFree"):
            d[k] = int(v.split()[0]) // 1024
    return d


def temperatura():
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        if leer(z / "type").strip() == "x86_pkg_temp":
            return int(leer(z / "temp", "0")) / 1000
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        if leer(h / "name").strip() == "coretemp":
            return int(leer(h / "temp1_input", "0")) / 1000
    return None


def mhz_medio():
    v = [float(l.split(":")[1]) for l in leer("/proc/cpuinfo").splitlines() if l.startswith("cpu MHz")]
    return sum(v) / len(v) if v else None


def contadores_cpu():
    """(ms de throttling térmico del paquete, ms medios por núcleo, µJ de energía del paquete)."""
    paq = leer("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms").strip()
    nucleos = [int(leer(f).strip() or 0) for f in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/thermal_throttle/core_throttle_total_time_ms")]
    energia = leer("/sys/class/powercap/intel-rapl:0/energy_uj").strip()
    return (int(paq) if paq else None,
            sum(nucleos) / len(nucleos) if nucleos else None,
            int(energia) if energia else None)


def cgroups(nombres):
    rutas = {}
    for n in nombres:
        try:
            cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", n], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            continue
        for base in (f"/sys/fs/cgroup/system.slice/docker-{cid}.scope", f"/sys/fs/cgroup/docker/{cid}"):
            if cid and Path(base, "cpu.pressure").exists():
                rutas[n] = base
                break
    return rutas


def dns_consulta(nombre="example.com", servidor=("127.0.0.1", 53), timeout=2.0):
    qid = random.randint(0, 65535)
    q = struct.pack(">HHHHHH", qid, 0x0100, 1, 0, 0, 0)
    q += b"".join(bytes([len(p)]) + p.encode() for p in nombre.split(".")) + b"\0" + struct.pack(">HH", 1, 1)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(timeout)
        t = time.perf_counter()
        s.sendto(q, servidor)
        r, _ = s.recvfrom(512)
        dt = time.perf_counter() - t
    if struct.unpack(">H", r[:2])[0] != qid:
        raise ValueError("respuesta DNS ajena")
    return dt


def http(url, timeout=5.0):
    t = time.perf_counter()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        r.read(4096)
    return time.perf_counter() - t


def sonda_cpu(n=200_000):
    t = time.perf_counter()
    x = 0
    for i in range(n):
        x += i * i
    return time.perf_counter() - t


def resumen(valores, escala=1.0, dec=1):
    v = sorted(x * escala for x in valores if x is not None)
    if not v:
        return None
    p95 = v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]
    return {"n": len(v), "min": round(v[0], dec), "mediana": round(statistics.median(v), dec),
            "p95": round(p95, dec), "max": round(v[-1], dec)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--duracion", type=float, default=0, help="segundos (0 = hasta parar)")
    ap.add_argument("--parar", help="parar cuando exista este archivo")
    ap.add_argument("--contenedores", default=CONTENEDORES)
    ap.add_argument("--url", action="append", default=[], help="nombre=url extra")
    ap.add_argument("--etiqueta", default="")
    args = ap.parse_args()

    urls = dict(URLS)
    for u in args.url:
        k, _, v = u.partition("=")
        urls[k] = v
    cg = cgroups([c for c in args.contenedores.split(",") if c])

    fin = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: fin.set())
    signal.signal(signal.SIGINT, lambda *_: fin.set())

    lat = {k: [] for k in list(urls) + ["dns", "sonda_cpu"]}
    errores = {k: 0 for k in lat}

    def sondear(nombre, f):
        while not fin.is_set():
            try:
                lat[nombre].append(f())
            except Exception:
                errores[nombre] += 1
            fin.wait(2.0)

    hilos = [threading.Thread(target=sondear, args=(k, (lambda u=u: http(u))), daemon=True) for k, u in urls.items()]
    hilos.append(threading.Thread(target=sondear, args=("dns", dns_consulta), daemon=True))
    hilos.append(threading.Thread(target=sondear, args=("sonda_cpu", sonda_cpu), daemon=True))
    for h in hilos:
        h.start()

    m = {"cpu_host_pct": [], "carga1": [], "psi_cpu_host_pct": [], "mem_disp_mb": [], "swap_usada_mb": [], "temp_c": [], "mhz": []}
    psi_c = {n: [] for n in cg}
    swap0 = vmstat()
    cont0 = contadores_cpu()
    t_ini = time.time()
    prev_cpu = cpu_stat()
    prev_psi = psi_total("/proc/pressure/cpu")
    prev_c = {n: psi_total(f"{r}/cpu.pressure") for n, r in cg.items()}
    prev_t = time.perf_counter()
    while not fin.wait(1.0):
        ahora = time.perf_counter()
        dt = ahora - prev_t
        tot, oc = cpu_stat()
        dtot, doc = tot - prev_cpu[0], oc - prev_cpu[1]
        if dtot:
            m["cpu_host_pct"].append(100 * (1 - doc / dtot))
        prev_cpu = (tot, oc)
        p = psi_total("/proc/pressure/cpu")
        if p is not None and prev_psi is not None:
            m["psi_cpu_host_pct"].append(100 * (p - prev_psi) / (dt * 1e6))
        prev_psi = p
        for n, r in cg.items():
            v = psi_total(f"{r}/cpu.pressure")
            if v is not None and prev_c[n] is not None:
                psi_c[n].append(100 * (v - prev_c[n]) / (dt * 1e6))
            prev_c[n] = v
        prev_t = ahora
        m["carga1"].append(float(leer("/proc/loadavg", "0").split()[0]))
        mi = meminfo()
        m["mem_disp_mb"].append(mi.get("MemAvailable"))
        m["swap_usada_mb"].append(mi.get("SwapTotal", 0) - mi.get("SwapFree", 0))
        m["temp_c"].append(temperatura())
        m["mhz"].append(mhz_medio())
        if args.duracion and time.time() - t_ini >= args.duracion:
            break
        if args.parar and os.path.exists(args.parar):
            break
    fin.set()
    swap1 = vmstat()
    cont1 = contadores_cpu()
    dur = time.time() - t_ini
    pct = lambda i: round(100 * (cont1[i] - cont0[i]) / (dur * 1000), 1) if cont0[i] is not None and cont1[i] is not None else None
    vatios = None
    if cont0[2] is not None and cont1[2] is not None and cont1[2] >= cont0[2]:
        vatios = round((cont1[2] - cont0[2]) / 1e6 / dur, 1)

    res = {
        "etiqueta": args.etiqueta,
        "duracion_s": round(time.time() - t_ini),
        "swap_entradas_pag": swap1.get("pswpin", 0) - swap0.get("pswpin", 0),
        "swap_salidas_pag": swap1.get("pswpout", 0) - swap0.get("pswpout", 0),
        "throttling_termico_paquete_pct": pct(0),
        "throttling_termico_nucleo_pct": pct(1),
        "potencia_paquete_w": vatios,
        "host": {k: resumen(v, dec=1) for k, v in m.items()},
        "psi_cpu_contenedor_pct": {n: resumen(v, dec=1) for n, v in psi_c.items()},
        "latencia_ms": {k: resumen(v, 1000, 1) for k, v in lat.items()},
        "errores": {k: v for k, v in errores.items() if v},
    }
    Path(args.salida).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("IMPACTO " + json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
