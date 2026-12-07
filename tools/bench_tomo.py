"""Banco de un tomo completo con la tubería real y la traducción simulada.

Corre `procesar_tomo_async` (detección, OCR, agrupado, inpainting y render de verdad)
sobre una carpeta de imágenes, pero sustituye la llamada a DeepSeek por una espera
fija que imita su latencia (para no gastar API ni depender de la red):

    espera = --lat-base + --lat-burbuja × burbujas   (tope --lat-max)

Con los valores por defecto (4 s + 0,4 s/burbuja, tope 15 s) se parece a lo que se
ve en los logs reales (5-20 s por página). La "traducción" devuelve el texto leído,
así el render trabaja igual que con una real.

Imprime y guarda en --salida un JSON con:
  - segundos totales y por página, y la media de régimen (sin la 1.ª página, que
    carga modelos);
  - segundos de CPU consumidos (usuario + sistema) por página: lo que "cuesta" al NAS;
  - pico de memoria del contenedor (cgroup v2 memory.peak, si existe) y del proceso;
  - tiempo acumulado por etapa (detección, OCR, render);
  - el texto leído en cada página, para comparar configuraciones línea a línea
    (`--comparar otro.json`).

Uso (dentro de un contenedor desechable con la imagen de mangascan-ai):

    python /bench/tools/bench_tomo.py /pags --salida /out/r.json [--comparar /out/base.json]

El código de la app se toma de PYTHONPATH / --src (por defecto el directorio padre
de este script), así se puede medir una copia sin tocar la del servicio.
"""
import argparse
import asyncio
import json
import logging
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path


def _cgroup(nombre: str) -> str | None:
    try:
        return Path("/sys/fs/cgroup", nombre).read_text().strip()
    except OSError:
        return None


def _igpu_inpainting() -> float | None:
    """Segundos que el modelo de inpainting pasó en la iGPU (suma de llamadas)."""
    try:
        from src.aceleracion import _estado
        return round(_estado["t_inp"], 1) if _estado["inp_gpu"] else None
    except ImportError:
        return None


def _inpaint_bloques() -> dict | None:
    try:
        from src.inpaint_rapido import estadisticas
    except ImportError:
        return None
    e = estadisticas()
    return e if e["paginas"] else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paginas", help="carpeta con las imágenes del tomo")
    ap.add_argument("--salida", help="JSON de resultados")
    ap.add_argument("--comparar", help="JSON de otra corrida: cuenta las burbujas con texto distinto")
    ap.add_argument("--src", default=str(Path(__file__).resolve().parent.parent), help="raíz del repo (contiene src/)")
    ap.add_argument("--lat-base", type=float, default=4.0)
    ap.add_argument("--lat-burbuja", type=float, default=0.4)
    ap.add_argument("--lat-max", type=float, default=15.0)
    ap.add_argument("--fast", action="store_true", help="modo rápido (sin inpainting)")
    ap.add_argument("--etiqueta", default="", help="nombre de la configuración, se guarda en el JSON")
    ap.add_argument("--guardar-render", help="carpeta donde copiar las páginas renderizadas (para comparar imágenes)")
    args = ap.parse_args()

    sys.path.insert(0, args.src)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:  # igual que orquestador.main: hilos según las CPU del contenedor
        from src.recursos import configurar
        configurar()
    except ImportError:
        pass
    from src import orquestador
    from src.translator_engine import TraductorMangaOptimizado as T

    textos: dict[str, list[str]] = {}
    etapas = {"deteccion": 0.0, "ocr": 0.0, "render": 0.0, "inpainting": 0.0}

    def _cronometrar(nombre, f):
        async def envuelta(self, img_path, *a, **k):
            t = time.perf_counter()
            try:
                return await f(self, img_path, *a, **k)
            finally:
                etapas[nombre] += time.perf_counter() - t
        return envuelta

    T.detectar_lineas = _cronometrar("deteccion", T.detectar_lineas)
    T._leer = _cronometrar("ocr", T._leer)
    T.renderizar_pagina = _cronometrar("render", T.renderizar_pagina)

    # Inpainting (parte del render): el de manga-image-translator y el por bloques
    def _cronometrar_inp(f):
        async def envuelta(*a, **k):
            t = time.perf_counter()
            try:
                return await f(*a, **k)
            finally:
                etapas["inpainting"] += time.perf_counter() - t
        return envuelta

    try:
        from manga_translator import MangaTranslator
        MangaTranslator._run_inpainting = _cronometrar_inp(MangaTranslator._run_inpainting)
    except ImportError:
        pass
    try:
        from src import inpaint_rapido
        inpaint_rapido._inpaint = _cronometrar_inp(inpaint_rapido._inpaint)
    except ImportError:
        pass

    if args.guardar_render:  # copia cada página al terminarla (el orquestador borra la carpeta)
        destino = Path(args.guardar_render)
        destino.mkdir(parents=True, exist_ok=True)
        renderizar = T.renderizar_pagina

        async def renderizar_y_guardar(self, img_path, *a, **k):
            r = await renderizar(self, img_path, *a, **k)
            shutil.copy(r, destino / Path(r).name)
            return r
        T.renderizar_pagina = renderizar_y_guardar

    traducir_original = T.traducir_pagina

    async def traducir_pagina(self, img_path, bubbles):
        textos[img_path.name] = [b["src"] for b in bubbles]
        return await traducir_original(self, img_path, bubbles)

    def traducir_sync(self, bubbles):
        time.sleep(min(args.lat_max, args.lat_base + args.lat_burbuja * len(bubbles)))
        return {str(b["id"]): b["src"] for b in bubbles}

    T.traducir_pagina = traducir_pagina
    T._traducir_pagina_sync = traducir_sync

    progreso: list[float] = []  # instante de cada "Progreso:" del orquestador

    class _Progreso(logging.Handler):
        def emit(self, rec):
            if "Progreso:" in rec.getMessage():
                progreso.append(time.perf_counter())

    logging.getLogger("src.orquestador").addHandler(_Progreso())

    trabajo = Path(tempfile.mkdtemp(prefix="bench-tomo-"))
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    try:
        resumen = asyncio.run(orquestador.procesar_tomo_async(
            Path(args.paginas), trabajo, "simulada", trabajo / "salida.pdf",
            force=True, fast_mode=args.fast,
        ))
    finally:
        total = time.perf_counter() - t0
        shutil.rmtree(trabajo, ignore_errors=True)
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    n = resumen["total_paginas"]
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    regimen = None
    if len(progreso) >= 3:
        regimen = (progreso[-1] - progreso[0]) / (len(progreso) - 1)
    pico_cg = _cgroup("memory.peak")
    res = {
        "etiqueta": args.etiqueta,
        "paginas": n,
        "fallos": resumen["paginas_fallo"],
        "total_s": round(total, 1),
        "s_pagina": round(total / max(1, n), 2),
        "s_pagina_regimen": round(regimen, 2) if regimen else None,
        "cpu_s_pagina": round(cpu / max(1, n), 2),
        "cpu_medias": round(cpu / total, 2),  # núcleos ocupados de media
        "pico_mem_cgroup_mb": round(int(pico_cg) / 2**20) if pico_cg and pico_cg.isdigit() else None,
        "pico_rss_mb": round(ru1.ru_maxrss / 1024),
        "etapas_s": {k: round(v, 1) for k, v in etapas.items()},
        "entorno": {k: os.environ[k] for k in sorted(os.environ) if k.startswith(("MANGASCAN_", "OMP_", "MKL_"))},
        "cpu_max_cgroup": _cgroup("cpu.max"),
        "burbujas": sum(len(v) for v in textos.values()),
        "igpu_inpainting_s": _igpu_inpainting(),
        "inpaint_bloques": _inpaint_bloques(),
        "textos": textos,
    }

    if args.comparar:
        otro = json.loads(Path(args.comparar).read_text(encoding="utf-8"))["textos"]
        distintas = 0
        for pag in sorted(set(otro) | set(textos)):
            a, b = otro.get(pag, []), textos.get(pag, [])
            distintas += sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
        res["burbujas_distintas"] = distintas

    if args.salida:
        Path(args.salida).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULTADO " + json.dumps({k: v for k, v in res.items() if k != "textos"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
