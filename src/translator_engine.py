"""
Pipeline asíncrono continuo — cero serialización a disco entre fases.
Mantiene una única instancia de MangaTranslator viva en memoria (singleton).
"""
import asyncio
import copy
import logging
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from PIL import Image

logger = logging.getLogger(__name__)

# ─── DeepSeek constants ───────────────────────────────────────────────
API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
# "deepseek-flash" es el nombre actual (V4.1-Flash-1017, nov-2026). "deepseek-v4-flash" ya no
# aparece en /models: DeepSeek aún lo redirige a deepseek-flash, pero puede dejar de hacerlo.
MODELO = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
PATRON_ASIATICO = re.compile(r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]')

SYSTEM_PROMPT = (
    "Actúa como un traductor profesional de manga. Tu objetivo es traducir los siguientes textos al ESPAÑOL LATINO.\n"
    "REGLA DE ORO: La respuesta DEBE estar completamente en idioma ESPAÑOL.\n"
    "Está ESTRICTAMENTE PROHIBIDO incluir caracteres kanji, hiragana, katakana o caracteres chinos (hanzi) en tus traducciones.\n"
    "IMPORTANTE: Como a menudo no hay contexto visual, si el género de quien habla es ambiguo, utiliza LENGUAJE NEUTRO o evita adjetivos con género marcado (ej. 'me tranquilizo' en lugar de 'estoy tranquilo').\n"
    "Debes traducir cada frase, adaptando las expresiones al contexto.\n"
    "Devuelve ÚNICAMENTE un JSON válido con este formato exacto: {\"0\": \"texto en español\", \"1\": \"texto en español\"}\n"
    "No añadas texto extra, ni explicaciones, ni comillas markdown."
)


# ─── Modelo de OCR ────────────────────────────────────────────────────
# Valores que acepta manga-image-translator en cfg.ocr.ocr (enum Ocr de config.py),
# más los OCR propios de MangaScan (ver src/ocr_ppocr.py), que se enganchan aparte.
MODELOS_OCR_MIT = ("48px", "48px_ctc", "32px", "mocr")
MODELOS_OCR = MODELOS_OCR_MIT + ("ppocr_manga", "ppocr_mixto")
OCR_POR_DEFECTO = "48px"


def modelo_ocr(valor: str | None = None) -> str:
    """Modelo de OCR a usar, leído de MANGASCAN_OCR (función pura si se pasa valor).

    Valores: 48px (por defecto), 48px_ctc, 32px, mocr, ppocr_manga, ppocr_mixto. Un valor desconocido
    no rompe el arranque: avisa y usa el de por defecto.
    """
    if valor is None:
        valor = os.environ.get("MANGASCAN_OCR", "")
    valor = (valor or "").strip().lower()
    if not valor:
        return OCR_POR_DEFECTO
    if valor not in MODELOS_OCR:
        logger.warning(f"MANGASCAN_OCR={valor!r} no es válido {MODELOS_OCR}; se usa {OCR_POR_DEFECTO}")
        return OCR_POR_DEFECTO
    return valor


def imagen_resultado(entrada: Image.Image, renderizada, alfa, dump_image) -> Image.Image:
    """Página final a guardar, con los mismos píxeles que dump_image de MIT.

    Sin canal alfa en la entrada, dump_image convierte la página original a RGBA,
    la copia y pega encima la renderizada entera: el resultado es la renderizada con
    alfa 255 en todos los píxeles. Aquí se devuelve directamente en RGB (mismos
    valores RGB, sin el alfa opaco): ahorra tres copias de la página y el PNG se
    codifica con 3 canales en vez de 4. El PDF convierte cada página a RGB, así que
    sale igual. Con alfa real o tamaños distintos se usa dump_image tal cual.
    """
    import numpy as np
    if (alfa is None and isinstance(renderizada, np.ndarray) and renderizada.dtype == np.uint8
            and renderizada.ndim == 3 and renderizada.shape[2] == 3
            and entrada.size == (renderizada.shape[1], renderizada.shape[0])):
        return Image.fromarray(renderizada)
    return dump_image(entrada, renderizada, alfa)


def parsear_traduccion(contenido: str, ids_originales: set[str]) -> dict[str, str]:
    """Limpia y valida la respuesta del modelo. Función pura (testeable).

    - Quita cercas markdown (```json ... ```).
    - Rechaza traducciones con caracteres asiáticos (kanji/kana/hanzi).
    - Rellena con "" los ids que el modelo haya omitido.
    """
    contenido = contenido.strip().removeprefix("```json").removeprefix("```")
    contenido = contenido.removesuffix("```").strip()
    traducciones = json.loads(contenido)

    for k, v in traducciones.items():
        if PATRON_ASIATICO.search(str(v)):
            raise ValueError(f"Caracteres asiáticos en ID {k}: {str(v)[:80]}")

    for fid in ids_originales - set(traducciones.keys()):
        traducciones[fid] = ""
    return traducciones


class TraductorMangaOptimizado:
    """Pipeline completo en memoria. Los modelos ML se cargan UNA vez y se reutilizan."""

    def __init__(self, api_key: str, font_size_min: int = 8):
        self.api_key = api_key
        self.font_size_min = font_size_min
        self._translator = None  # lazy singleton
        self._config_cache = None
        self._config_ocr = None  # copia propia para el OCR en hilo (ver leer_pagina)
        self._hilo_ocr = None    # ThreadPoolExecutor de 1 hilo, bajo demanda
        self.contexts: dict = {}  # contexto por página (liberado tras renderizar)

    def _get_translator(self):
        """Retorna la instancia singleton de MangaTranslator."""
        if self._translator is None:
            base_dir = Path(__file__).parent.parent
            # Soportar entorno local (WSL/Windows) y entorno Docker NAS
            mt_rutas = [
                base_dir / "manga-image-translator-src",
                base_dir / "manga-image-translator",
                Path("/app/manga-image-translator")
            ]
            
            for ruta in mt_rutas:
                if ruta.exists():
                    if str(ruta.resolve()) not in sys.path:
                        sys.path.insert(0, str(ruta.resolve()))
                    break

            # Crear directorio de caché seguro si estamos en Docker
            if Path("/config").exists():
                Path("/config/models").mkdir(parents=True, exist_ok=True)

            from manga_translator import MangaTranslator
            logging.getLogger('manga_translator').setLevel(logging.ERROR)
            self._translator = MangaTranslator({"kernel_size": 3})
            logger.info("MangaTranslator instanciado (singleton)")
            # Detector INT8 + PyTorch en cascada (vuelve a PyTorch solo si falta algo)
            from .detector_cascada import activar as activar_cascada
            activar_cascada()
            # Inpainting en la iGPU si existe (si no, PyTorch en CPU como siempre)
            from .aceleracion import activar_inpainting_gpu
            activar_inpainting_gpu()
            # OCR 48px en OpenVINO (iGPU o CPU) según MANGASCAN_OCR_DEVICE; si no, PyTorch
            from .ocr_openvino import activar as activar_ocr_openvino
            activar_ocr_openvino()
            # OCR opcional PP-OCRv6 ajustado a manga (MANGASCAN_OCR=ppocr_manga o ppocr_mixto)
            from .ocr_ppocr import activar as activar_ocr_ppocr
            activar_ocr_ppocr()
            # Parches de velocidad con resultado idéntico (colocación de textos)
            from .optimizaciones_mit import aplicar as aplicar_optimizaciones
            aplicar_optimizaciones()
            # Refinado de máscara más rápido, misma máscara (MANGASCAN_MASCARA_RAPIDA=0 lo quita)
            from .mascara_rapida import aplicar as aplicar_mascara_rapida
            aplicar_mascara_rapida()
            # Lo que rodea a las redes del OCR, mismo resultado (antes de ocr_rapido)
            from .ocr_etapa import aplicar as aplicar_ocr_etapa
            aplicar_ocr_etapa()
            # OCR 48px más rápido en CPU con el mismo texto (beam search sin trabajo repetido)
            from .ocr_rapido import aplicar as aplicar_ocr_rapido
            aplicar_ocr_rapido()
        return self._translator

    def _get_config(self, mode: str = "full", fast_mode: bool = False):
        """Config con thresholds sincronizados. mode='detect' salta traducción/inpainting."""
        from manga_translator import Config

        if self._config_cache is None:
            cfg = Config()
            cfg.detector.text_threshold = 0.3
            cfg.detector.box_threshold = 0.5
            cfg.render.renderer = "manga2eng_pillow"
            cfg.render.alignment = "center"
            cfg.render.direction = "h"
            # Orden de burbujas por coordenadas, sin detectar viñetas. La detección
            # de viñetas fallaba SIEMPRE con estas páginas ("Panel detection failed
            # ... using simple text sorting") y caía a este mismo orden: costaba
            # ~0,5 s/página y escribía una imagen de depuración. Resultado idéntico.
            cfg.force_simple_sort = True
            # Modelo de OCR elegible con MANGASCAN_OCR (ver README, "Modelos de OCR")
            from manga_translator.config import Ocr
            modelo = modelo_ocr()
            # Un OCR propio sustituye a dispatch_ocr; si falla, vuelve al 48px
            cfg.ocr.ocr = Ocr(modelo if modelo in MODELOS_OCR_MIT else OCR_POR_DEFECTO)
            logger.info(f"OCR: {modelo}")
            self._config_cache = cfg

        cfg = self._config_cache
        if mode == "detect":
            cfg.translator.translator = "none"
            cfg.inpainter.inpainter = "none"
            cfg.upscale.upscaler = "none"
        else:
            cfg.translator.translator = "none"
            cfg.inpainter.inpainter = "none" if fast_mode else "default"
            cfg.inpainter.inpainting_size = 1024  # LIMITE ESTRICTO DE MEMORIA RAM (NAS)
            cfg.render.renderer = "manga2eng_pillow"
            cfg.render.alignment = "center"
            cfg.render.direction = "h"
        return cfg

    async def detectar_pagina(self, img_path: Path) -> list[dict]:
        """Fase A1 (CPU): detección, OCR y agrupado de líneas. NO traduce.

        Deja el contexto de la página en self.contexts y devuelve las burbujas
        ({id, src}). La traducción va aparte (traducir_pagina) para que el
        orquestador pueda lanzarla en segundo plano mientras la CPU detecta la
        página siguiente. Equivale a detectar_lineas + leer_pagina en serie.
        """
        await self.detectar_lineas(img_path)
        return await self.leer_pagina(img_path)

    async def detectar_lineas(self, img_path: Path) -> None:
        """Fase A1a: detección de líneas de texto (DBNet: iGPU, cascada o CPU)."""
        translator = self._get_translator()
        from manga_translator import Context
        from manga_translator.utils import load_image

        img = Image.open(img_path)
        cfg_detect = self._get_config("detect")
        ctx = Context()
        ctx.input = img
        ctx.upscaled = img
        ctx.img_colorized = img
        ctx.img_rgb, ctx.img_alpha = load_image(ctx.upscaled)

        ctx.textlines, ctx.mask_raw, ctx.mask = await translator._run_detection(cfg_detect, ctx)
        # Config propia del OCR: la compartida la retoca _get_config("full") desde
        # el hilo principal mientras el OCR puede estar corriendo en otro hilo.
        if self._config_ocr is None:
            self._config_ocr = copy.deepcopy(cfg_detect)
        self.contexts[img_path.name] = ctx

    async def leer_pagina(self, img_path: Path, en_hilo: bool = False) -> list[dict]:
        """Fase A1b (CPU): OCR de las líneas detectadas y agrupado en burbujas.

        Con en_hilo=True corre en un hilo aparte (PyTorch suelta el GIL), así el
        orquestador puede detectar la página siguiente o renderizar otra en la
        iGPU mientras tanto (ver MANGASCAN_SOLAPAR_OCR en orquestador.py).
        """
        if not en_hilo:
            return await self._leer(img_path)
        return await self.lanzar_lectura(img_path)

    def lanzar_lectura(self, img_path: Path) -> asyncio.Future:
        """Arranca YA el OCR de la página en el hilo de OCR y devuelve su futuro."""
        if self._hilo_ocr is None:
            self._hilo_ocr = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr")
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._hilo_ocr, lambda: asyncio.run(self._leer(img_path)))

    async def _leer(self, img_path: Path) -> list[dict]:
        translator = self._get_translator()
        ctx = self.contexts.get(img_path.name)
        if ctx is None:
            raise ValueError(f"Contexto no encontrado para {img_path.name}. ¿Se saltó detectar_lineas?")
        cfg = self._config_ocr
        ctx.textlines = await translator._run_ocr(cfg, ctx)
        ctx.text_regions = await translator._run_textline_merge(cfg, ctx)

        bubbles = [{"id": i, "src": region.text} for i, region in enumerate(ctx.text_regions or [])]
        if not bubbles:
            logger.warning(f"  ⚠ Sin texto detectado en {img_path.name}")

        # Liberar memoria pesada (las imágenes); renderizar_pagina las rehidrata
        ctx.input = None
        ctx.upscaled = None
        ctx.img_colorized = None
        ctx.img_rgb = None
        ctx.img_alpha = None
        return bubbles

    async def traducir_pagina(self, img_path: Path, bubbles: list[dict]) -> list[dict]:
        """Fase A2 (red): traduce las burbujas con DeepSeek y fija region.translation.

        Corre en un hilo (run_in_executor), así que puede solaparse con el
        trabajo de CPU de otra página.
        """
        ctx = self.contexts.get(img_path.name)
        if ctx is None:
            raise ValueError(f"Contexto no encontrado para {img_path.name}. ¿Se saltó detectar_pagina?")
        if not bubbles:
            return bubbles
        traducciones = await self._traducir_pagina_async(bubbles)
        for i, region in enumerate(ctx.text_regions):
            region.translation = traducciones.get(str(i), region.text)
        for bb in bubbles:
            bb["translation"] = traducciones.get(str(bb["id"]), bb["src"])
        return bubbles

    async def preparar_pagina(self, img_path: Path, fast_mode: bool = False) -> dict:
        """Fase A completa (detección + traducción) en serie. Se conserva por compatibilidad."""
        bubbles = await self.detectar_pagina(img_path)
        await self.traducir_pagina(img_path, bubbles)
        return {"pagina": img_path.name, "bubbles": bubbles}

    def liberar_contexto(self, nombre: str) -> None:
        """Descarta el contexto de una página para liberar RAM."""
        self.contexts.pop(nombre, None)

    async def renderizar_pagina(self, img_path: Path, fast_mode: bool = False) -> Path:
        """Fase B: Inpainting y Renderizado final (usa la traducción ya fijada en preparar_pagina)."""
        translator = self._get_translator()
        from manga_translator.utils import dump_image, load_image
        
        ctx = self.contexts.get(img_path.name)
        if not ctx:
            raise ValueError(f"Contexto no encontrado para {img_path.name}. ¿Se saltó la fase A?")
            
        # Rehidratar imágenes
        img = Image.open(img_path)
        ctx.input = img
        ctx.upscaled = img
        ctx.img_colorized = img
        ctx.img_rgb, ctx.img_alpha = load_image(ctx.upscaled)

        cfg_full = self._get_config("full", fast_mode=fast_mode)
        for region in ctx.text_regions or []:
            region.target_lang = "ESP"
            region._alignment = cfg_full.render.alignment
            region._direction = cfg_full.render.direction

        if ctx.mask is None:
            ctx.mask = await translator._run_mask_refinement(cfg_full, ctx)
        from . import inpaint_rapido
        if inpaint_rapido.activo() and not fast_mode and str(cfg_full.inpainter.inpainter).endswith("default"):
            # Globos lisos rellenados de color; el modelo solo donde hace falta
            ctx.img_inpainted = await inpaint_rapido.inpaint(translator, cfg_full, ctx)
        else:
            ctx.img_inpainted = await translator._run_inpainting(cfg_full, ctx)
        ctx.img_rendered = await translator._run_text_rendering(cfg_full, ctx)

        result_img = imagen_resultado(ctx.input, ctx.img_rendered, ctx.img_alpha, dump_image)

        render_dir = img_path.parent.parent / "render"
        render_dir.mkdir(parents=True, exist_ok=True)
        dest = render_dir / f"{img_path.stem}_es{img_path.suffix}"
        if dest.suffix.lower() in ('.jpg', '.jpeg'):
            result_img = result_img.convert('RGB')
        # compress_level=1: PNG sin pérdida igual que antes, ~2x más rápido de
        # codificar (0,45 -> 0,19 s/página) y en estas páginas incluso más pequeño.
        result_img.save(dest, compress_level=1)
        
        # Limpiar contexto de la memoria
        del self.contexts[img_path.name]
        
        logger.info(f"  ✓ Render: {img_path.name} → {dest.name}")
        return dest

    async def _traducir_pagina_async(self, bubbles: list[dict]) -> dict[str, str]:
        """Traducción DeepSeek envuelta en async (usa executor para requests síncronas)."""
        if not bubbles:
            return {}

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._traducir_pagina_sync, bubbles)

    def _traducir_pagina_sync(self, bubbles: list[dict]) -> dict[str, str]:
        """Wrapper síncrono para llamar a DeepSeek."""
        entrada = {str(b["id"]): b["src"] for b in bubbles}
        payload = {
            "model": MODELO,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(entrada, ensure_ascii=False)},
            ],
            "temperature": 0.3,
        }

        max_retries = 2
        ultimo_error = None
        for intento in range(max_retries + 1):
            try:
                r = requests.post(
                    API_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=120,
                )
                if r.status_code == 429:
                    retry_after = int(r.headers.get("Retry-After", 60))
                    logger.warning(f"HTTP 429, esperando {retry_after}s...")
                    time.sleep(retry_after)
                    continue
                r.raise_for_status()
                contenido = r.json()["choices"][0]["message"]["content"]
                traducciones = parsear_traduccion(contenido, set(entrada.keys()))
                logger.info(f"Traducción: {len(traducciones)} textos")
                return traducciones

            except (json.JSONDecodeError, ValueError) as e:
                ultimo_error = e
                if intento < max_retries:
                    time.sleep(2 ** intento)
                    continue
            except requests.RequestException as e:
                status = getattr(getattr(e, 'response', None), 'status_code', None)
                if status and 400 <= status < 500 and status not in (408, 429):
                    raise
                if intento < max_retries:
                    time.sleep(2 ** intento)
                    continue
                ultimo_error = e

        raise ValueError(f"Traducción falló tras {max_retries + 1} intentos: {ultimo_error}")