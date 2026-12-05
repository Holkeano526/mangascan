# MangaScan AI — Traductor de manga local (japonés/coreano → español latino)

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-blue.svg)
![License](https://img.shields.io/badge/license-GPL--3.0-blue.svg)
![Model](https://img.shields.io/badge/traducción-DeepSeek_V4_Flash-orange.svg)
![GPU](https://img.shields.io/badge/iGPU_Intel-OpenVINO-0071c5.svg)

Herramienta de código abierto que **detecta, lee, traduce y redibuja** los textos de un manga en PDF y devuelve el PDF en español latino, de forma desatendida.

Todo el procesamiento de imagen (detección de globos, OCR, borrado del texto original y dibujo del texto nuevo) corre **en local**, en CPU y opcionalmente en la **GPU integrada de Intel** con OpenVINO. Solo la traducción se delega a la API de **DeepSeek V4 Flash** (o cualquier API compatible con OpenAI).

Está pensada para un NAS o un HomeLab con poca RAM y sin GPU dedicada.

## Repos hermanos

MangaScan AI y MangaDownloader son **dos repos hermanos**: se desarrollan y despliegan por separado, pero forman una sola herramienta. MangaDownloader **consigue** el manga y este repo lo **traduce**. El bot de Discord de MangaDownloader añade un botón 🌐 Traducir a cada PDF que descarga y usa esta API.

| Repo | Qué hace | En el NAS |
|---|---|---|
| [**MangaDownloader**](https://github.com/Holkeano526/MangaDownloader) | Descarga a PDF desde 14 sitios, `!buscar` en todos a la vez, agrupación de series con DeepSeek. Bot de Discord, web y escritorio | `manga_discord_bot` (receta OMV `manga-downloader`) |
| [**MangaScan AI**](https://github.com/Holkeano526/mangascan) | Traduce el PDF al español latino: detección y borrado en la iGPU, OCR y DeepSeek | `mangascan-ai`, puerto `8001` |

**Contrato entre los dos** (`mangascan_client.py` en MangaDownloader ↔ API de MangaScan):

| Endpoint de MangaScan | Para qué lo usa el bot de MangaDownloader |
|---|---|
| `GET /api/jobs` | Ver si MangaScan responde y si tiene trabajos en cola |
| `POST /api/upload` | Subir el PDF (por la LAN, sin el límite de tamaño de Discord) |
| `GET /api/stream/{task_id}` | Progreso en vivo (SSE) para el embed de Discord |
| `GET /api/download/{task_id}` | Descargar el PDF traducido |
| `POST /api/cancel/{task_id}` y `DELETE /api/jobs/{task_id}` | Botón ⏹️ Cancelar: parar el trabajo y borrarlo de la Biblioteca |

- **Cambiar uno de estos endpoints** (ruta, campos o formato del SSE) obliga a actualizar el otro repo en el mismo ciclo: un PR en cada uno, y desplegar primero MangaScan.
- **Configuración compartida:** el bot apunta a MangaScan con `MANGASCAN_URL` y usa la **misma clave de DeepSeek** (`DEEPSEEK_API_KEY`, modelo `deepseek-flash`) para agrupar series.
- **Independientes:** cada uno funciona solo. Si MangaScan está apagado, el bot descarga igual y el botón 🌐 Traducir avisa de que MangaScan no responde. MangaScan tiene su propia interfaz web para subir PDFs a mano.
- **Mismas convenciones:** documentación en español, diagrama de flujo en `docs/flujo_app.drawio(.svg)`, rama + PR por cambio e imagen base congelada para desplegar en el NAS.

---

## Características

- **Calidad de origen:** cada página se extrae a la **resolución nativa** del escaneo, sin ampliarla ni recomprimirla de más.
- **Visión local:** usa [manga-image-translator](https://github.com/zyddnys/manga-image-translator) para detectar los globos, leer el texto (OCR) y borrarlo de la imagen, sin coste de API.
- **Aceleración por iGPU Intel:** el detector y el borrado (inpainting) corren en la GPU integrada con OpenVINO FP16. Si la GPU no existe o falla, usa la CPU sola.
- **OCR con OpenVINO:** el OCR `48px` puede correr con OpenVINO (en CPU o en la iGPU), con el mismo texto que PyTorch. Si falta algo, vuelve a PyTorch solo.
- **Traducción con contexto:** envía todos los textos de una página juntos en un JSON, para que el modelo traduzca con el contexto de la escena.
- **Validación anti-asiática:** si el modelo devuelve kanji, kana o hanzi en la traducción, la rechaza y reintenta.
- **Tubería en paralelo:** mientras DeepSeek traduce una página, la CPU y la GPU ya trabajan en las siguientes.
- **Apta para un NAS:**
  - Modelos cargados una sola vez y memoria acotada por página.
  - PDF ensamblado en streaming, sin cargar todo el tomo en RAM.
- **Interfaz web 100 % offline:** cola de trabajos, log en vivo, biblioteca y descargas. Las fuentes están autohospedadas: sin CDN ni Google Fonts.

---

## ⚙️ Flujo de la aplicación

<p align="center">
  <img src="docs/flujo_app.drawio.svg" alt="Flujo de MangaScan AI: interfaz web, cola, extracción a resolución nativa, tubería página a página con detección en iGPU, OCR, traducción con DeepSeek, inpainting en iGPU y render, y ensamblaje del PDF" width="100%">
</p>

> El diagrama es un `.drawio.svg`: se ve en GitHub y se edita abriéndolo directamente en [draw.io](https://app.diagrams.net/) o en draw.io Desktop. La fuente también está en [`docs/flujo_app.drawio`](docs/flujo_app.drawio).

Cada tomo pasa por tres fases:

1. **Extracción (una vez).** `pdf_extractor.py` convierte cada página en PNG a la resolución de su imagen escaneada, con 250 DPI como techo. Los PDF de manga suelen ser una imagen por página; renderizarlos a DPI fijo los ampliaba hasta 6,8 veces sin ganar detalle.
2. **Tubería página a página.** `orquestador.py` encadena tres etapas y mantiene hasta 3 páginas detectadas por delante del render. Orden: detectar N → lanzar la traducción de N → renderizar N‑2 → detectar N+1…
   - **A · Detectar** (`detectar_pagina`): detección de texto (DBNet, en la iGPU), OCR (modelo `48px`, CPU) y agrupado de líneas en burbujas.
   - **B · Traducir** (`traducir_pagina`): petición a DeepSeek en un hilo, para que la CPU no espere. Incluye reintentos con *backoff* ante `HTTP 429` y la validación anti-asiática.
   - **C · Renderizar** (`renderizar_pagina`): refinado de la máscara, borrado del texto original (inpainting AOT, en la iGPU) y dibujo del texto en español.
3. **Ensamblaje (una vez).** `pdf_builder.py` comprime las páginas a JPEG y las cose con `img2pdf` en streaming. El PDF final queda en la Biblioteca de la web.

Las páginas sin texto se copian tal cual. Si una página falla, se conserva la original y el resto del tomo sigue.

### Módulos

| Archivo | Función |
|---|---|
| `src/main.py`, `src/api/routes.py` | Servidor FastAPI: interfaz web, subida, log en vivo (SSE), biblioteca, descargas y cancelación. |
| `src/services/queue_manager.py` | Cola de trabajos. Lanza un tomo a la vez en un subproceso. |
| `src/orquestador.py` | Director del pipeline: extracción, tubería por páginas, ensamblaje y resumen. |
| `src/pdf_extractor.py` | PDF → PNG a resolución nativa (`zoom_nativo`). |
| `src/translator_engine.py` | Motor: mantiene vivo manga-image-translator (singleton), separa detección, traducción y render, y llama a DeepSeek. |
| `src/aceleracion.py` | Detector e inpainting en la iGPU Intel (OpenVINO FP16), con caché de kernels y vuelta a CPU. |
| `src/ocr_openvino.py` | OCR `48px` con OpenVINO (encoder y paso del decodificador; el beam search sigue en Python), con vuelta a PyTorch. |
| `src/detector_cascada.py` | Elección del detector: iGPU → cascada INT8 en CPU (INT8 propone, PyTorch confirma las zonas dudosas) → PyTorch. |
| `src/optimizaciones_mit.py` | Parches de velocidad sobre manga-image-translator con **resultado idéntico**, como la colocación de textos vectorizada. |
| `src/pdf_builder.py` | Ensamblaje del PDF sin picos de memoria. |
| `src/rescue.py` | Rehace el PDF final si un trabajo terminó las páginas pero falló al ensamblar. |
| `tools/` | Regenerar los modelos de OpenVINO (`convertir_modelos_openvino.py`, `cuantizar_detector_int8.py`, `convertir_ocr_openvino.py`), evaluar la cascada y comparar el OCR con PyTorch (`verificar_ocr_openvino.py`). |

---

## 🚀 Rendimiento

Medido en un NAS con **Intel Core i5-1135G7** (4 núcleos, iGPU Iris Xe) y 4 CPU asignadas al contenedor, en régimen estable:

| Versión | s/página | Tomo de 151 páginas |
|---|---|---|
| Original (2 CPU, extracción a 250 DPI, pasos en serie) | 49 | 2 h 6 min |
| Resolución nativa + 4 CPU + DeepSeek en paralelo | 13,2 | ~33 min |
| + detector INT8 en cascada + peticiones inmediatas | 10,4 | ~26 min |
| + **detector e inpainting en la iGPU** | **5,2** | **~15 min** |

Las páginas con mucho texto tardan más, porque el OCR corre en CPU. El OCR con OpenVINO lo acelera; ver [OCR con OpenVINO](#ocr-con-openvino-opcional).

**Cómo se comprobó la calidad:**

| Componente | Comparado con PyTorch en CPU |
|---|---|
| Detector en iGPU | 0 de 220 cajas de texto perdidas, sin falsos positivos |
| Inpainting en iGPU | diferencia media 0,004/255 por píxel |
| Parches de `optimizaciones_mit.py` | páginas idénticas píxel a píxel |
| OCR con OpenVINO en CPU | mismo texto y color en todas las líneas: 313 en el NAS y 467 en un PC |

---

## Requisitos

- Docker (recomendado) o Linux con **Python 3.11**.
- Una API key de **DeepSeek** (o de otro proveedor compatible con OpenAI).
- Opcional: CPU Intel con **GPU integrada** (Gen12 / Tiger Lake o posterior) para la aceleración.

---

## 🐳 Instalación con Docker (recomendada)

El motor de visión (`manga-image-translator`) depende de librerías nativas pesadas (PyTorch, numpy 1.26, pydensecrf) que no tienen binarios para Python reciente. **Docker es la forma soportada**: la imagen ya trae Python 3.11 y todo compilado.

1. **Clonar el repositorio**
   ```bash
   git clone https://github.com/Holkeano526/mangascan.git
   cd mangascan
   ```

2. **Configurar la API key** en un archivo `.env` junto a `docker-compose.yml`:
   ```env
   DEEPSEEK_API_KEY=sk-tu_api_key_aqui
   ```
   > ⚠️ **No** la escribas en `docker-compose.yml`: ese archivo está en git y la publicarías.

3. **Levantar el servicio**
   ```bash
   docker compose up --build -d
   ```

4. **Traducir:** abre **http://localhost:8001**, sube un PDF, sigue el progreso en vivo y descárgalo desde la Biblioteca.

> 💡 Los modelos (varios GB) se guardan en `./config`, así no se descargan de nuevo al recrear el contenedor.

### Aceleración con la iGPU Intel (opcional)

1. **Driver en la imagen.** Usa `Dockerfile.nas`, que añade el runtime oficial de Intel (`compute-runtime` + IGC, verificados por SHA-256 en `tools/igpu.sha256`). Debian 13 no lo incluye, y la rama "legacy1" de Intel no reconoce Tiger Lake.
2. **Acceso a la GPU.** En `docker-compose.yml`, descomenta el bloque de la GPU (`/dev/dri` y el grupo `render` del host). El número del grupo se obtiene con `getent group render`.
3. **Modelos.** Genera los modelos de OpenVINO en `./config/models/openvino/` con `tools/convertir_modelos_openvino.py`. Necesita más de 4 GB de RAM; el comando está en la cabecera del script.
4. **Memoria.** Con GPU, da al contenedor **6 GB**: los búferes de la iGPU cuentan como memoria compartida del contenedor (~1,8 GB).

Al arrancar, el log muestra `Detector: iGPU Intel (OpenVINO FP16)` e `Inpainting: iGPU Intel (OpenVINO FP16)`. La primera vez se compilan los kernels (~15 s); después se cargan de la caché en `./config/cache/openvino`.

> Si la GPU la usa también un servidor multimedia (por ejemplo Jellyfin con QSV), MangaScan irá algo más lento mientras coincidan, sin perder calidad.

### OCR con OpenVINO (opcional)

El OCR `48px` lee cada línea con un encoder (ConvNeXt y 4 capas transformer) y un decodificador de 5 capas que escribe carácter a carácter con *beam search* (5 haces). En PyTorch/CPU es la fase más lenta en las páginas con mucho texto. `src/ocr_openvino.py` ejecuta las dos redes con OpenVINO:

- `ocr48_enc.xml`: el encoder entero. También calcula las claves y valores de la memoria para la atención cruzada, que el original recalcula en cada carácter.
- `ocr48_paso.xml`: un paso del decodificador con caché de claves y valores, y el top-5 de caracteres.

El bucle de *beam search* sigue en Python y copia el original línea a línea, incluidos sus desempates. Así el texto sale igual.

**1. Generar los modelos (IR).** Se hace una vez, o si cambian los pesos. Tarda menos de un minuto y no depende del sistema operativo: se puede generar en un PC y copiar al NAS. Dentro del contenedor, en uno aparte para no tocar el servicio:

```bash
docker run --rm --memory 3g --cpus 2 --cpu-shares 512 --user 1000:100   -e HOME=/tmp -v /datos/appdata/mangascan/config:/config   -v /datos/src/mangascan/tools:/tools:ro   --entrypoint python mangascan-ai:latest /tools/convertir_ocr_openvino.py
```

Deja `ocr48_enc.xml/.bin` y `ocr48_paso.xml/.bin` (~200 MB en total) en `/config/models/openvino/`. Sin esos archivos, el OCR sigue en PyTorch como antes.

**2. Comprobar el texto y el tiempo** con un PDF real, antes de activarlo:

```bash
docker run --rm --memory 4g --cpus 4 --cpu-shares 512 --user 1000:100   --device /dev/dri --group-add 992 -e HOME=/tmp -e OMP_NUM_THREADS=4   -v /datos/appdata/mangascan/config:/config   -v /datos/src/mangascan:/src:ro -v /ruta/del/pdf:/pdf:ro   --entrypoint python mangascan-ai:latest /src/tools/verificar_ocr_openvino.py     /pdf/tomo.pdf --paginas 3-12 --modos torch,CPU,GPU,GPU:f16
```

Imprime los segundos por página de cada modo y las líneas cuyo texto cambia respecto a PyTorch. Elige el modo más rápido que dé `0 con texto distinto` (o casi) y fíjalo con `MANGASCAN_OCR_DEVICE`. Si la iGPU cambia texto en `f16`, déjala en `f32`, o usa `CPU`.

**3. Activar.** Con los modelos en su sitio, basta con reiniciar el servicio. `AUTO` usa OpenVINO en CPU; si no puede, PyTorch. La iGPU solo se usa con `MANGASCAN_OCR_DEVICE=GPU`: en el NAS no gana a la CPU sin cambiar texto, y así queda libre para el detector y el inpainting (ver la tabla). El log muestra `OCR 48px: OpenVINO CPU` (o `GPU`), y al final de cada tomo `OCR OpenVINO …: X s/lote, N fallo(s) con vuelta a PyTorch`.

**Vuelta a PyTorch.** Si OpenVINO no está, falta un modelo o no compila, el OCR sigue en PyTorch. Si un lote falla en OpenVINO, ese lote se repite en PyTorch. También se repite si algún haz no termina dentro del máximo de caracteres que caben en la línea, porque eso indica que el dispositivo devuelve basura.

**Resultados en el NAS** (i5-1135G7, iGPU Iris Xe). Se midió en un contenedor desechable con `--cpus=2`, `OMP_NUM_THREADS=2` y sin trabajos en curso. Solo se mide el OCR, sin detección.

| OCR 48px, s/página | 16 págs. en japonés (156 líneas) | 6 págs. en español (157 líneas) | Texto distinto de PyTorch |
|---|---|---|---|
| PyTorch (original) | 3,82 | 5,94 | — |
| **OpenVINO CPU** (`AUTO`) | **2,63** (2,52 en régimen estable) | **4,04** | **0** (y 0 colores) |
| OpenVINO iGPU FP32 (`GPU`) | 2,83 (2,50 en régimen estable) | 5,24 | 0 (y 0 colores) |
| OpenVINO iGPU FP16 (`GPU` + `f16`) | 2,28 (1,92 en régimen estable) | 4,32 | 1–2 líneas, y ~34 colores |

- OpenVINO en CPU lee el OCR **~1,45 veces más rápido** con exactamente el mismo texto.
- La iGPU en FP32 da el mismo texto, pero no es más rápida: compila kernels para cada forma nueva, y la línea, el lote y el número de caracteres cambian todo el rato.
- La iGPU en FP16 es la más rápida, pero cambia alguna línea; por ejemplo `HORMI4A...` → `HORMI4A..` o `そこでしろ` → `そこ`.
- Además, en la tubería el detector y el inpainting ya usan la iGPU mientras el OCR de otra página trabaja.

Por todo eso, `AUTO` usa la CPU. "Régimen estable" es el mejor tiempo de 2 repeticiones; el resto, una sola pasada.

En un PC con Ryzen 7 5700X (4 hilos), 10 páginas con 310 líneas pasaron de 41,7–44,9 s a 23,9–28,4 s, también con 0 diferencias.

> **Aviso de OpenVINO 2026.5 en CPU:** su caché de formas dinámicas (`CPU_RUNTIME_CACHE_CAPACITY`) reutiliza mal algún kernel tras muchas llamadas con formas distintas. Un paso del decodificador devolvía basura: haces que nunca terminaban y texto vacío. `ocr_openvino.py` la desactiva en CPU, y con eso el texto coincide. Si la iGPU mostrara algo parecido, la verificación del paso 2 lo detecta.

### Imagen congelada (despliegue en NAS)

La rama `main` de manga-image-translator exige hoy Python 3.12. Por eso `Dockerfile` la fija al commit `95227a2b`, y el despliegue del NAS usa `Dockerfile.nas` sobre una imagen base ya construida y probada (`mangascan-ai:base-20260817`), a la que solo añade capas.

---

## ⚙️ Variables de entorno

| Variable | Por defecto | Para qué |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | Clave de la API de traducción (obligatoria). |
| `DEEPSEEK_API_URL` | `https://api.deepseek.com/chat/completions` | Cualquier endpoint compatible con OpenAI. |
| `DEEPSEEK_MODEL` | `deepseek-flash` | Nombre del modelo (antes `deepseek-v4-flash`, que DeepSeek ya solo redirige). |
| `MANGASCAN_DETECTOR` | `auto` | `auto` (iGPU → cascada INT8 → PyTorch), `gpu`, `cascada` o `pytorch`. |
| `MANGASCAN_GPU` | `1` | `0` desactiva la iGPU. |
| `MANGASCAN_OCR_DEVICE` | `AUTO` | Dónde corre el OCR `48px`: `AUTO` (OpenVINO CPU → PyTorch), `GPU` (iGPU → PyTorch), `CPU` (igual que `AUTO`) o `TORCH` (el original). |
| `MANGASCAN_OCR_PRECISION` | `f32` | Precisión del OCR en la iGPU: `f32` o `f16`. En CPU siempre es `f32`. |
| `MANGASCAN_ADELANTO` | `3` | Páginas detectadas por delante del render (traducciones simultáneas). |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | `4` | Hilos de inferencia en CPU. Iguálalos a las CPU asignadas y a los núcleos **físicos**: con más hilos que CPU, el contenedor se frena a sí mismo. |

### Usar otra IA (OpenAI, Anthropic, Gemini, modelos locales)

```env
DEEPSEEK_API_URL="https://api.openai.com/v1/chat/completions"
DEEPSEEK_API_KEY="sk-tu_nueva_clave"
DEEPSEEK_MODEL="gpt-4o-mini"
```

Con LM Studio u Ollama, la URL sería del tipo `http://localhost:1234/v1/chat/completions`.

### Ajustar el estilo de la traducción

Edita la constante `SYSTEM_PROMPT` en `src/translator_engine.py`: tono, honoríficos, lenguaje neutro, etc.

### Sensibilidad de la detección

Los umbrales están en `_get_config` de `src/translator_engine.py`: `cfg.detector.text_threshold` y `cfg.detector.box_threshold`. La configuración se comparte entre detección y render, así que solo hay que cambiarla en un sitio. Más detalles en la [documentación de manga-image-translator](https://github.com/zyddnys/manga-image-translator).

---

## 💻 Instalación local (avanzado)

Solo en **Linux con Python 3.11**:

```bash
python3.11 -m venv venv && source venv/bin/activate
git clone https://github.com/zyddnys/manga-image-translator.git
(cd manga-image-translator && git checkout 95227a2bb0fd306cd4f0c104d57284026f991b3a && pip install -r requirements.txt)
export PYTHONPATH="$PWD/manga-image-translator"
pip install .
echo 'DEEPSEEK_API_KEY="sk-tu_api_key_aqui"' > .env
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

También se puede traducir sin la web:

```bash
python -m src.orquestador tomo.pdf --work-dir ./work/tomo --output tomo_es.pdf
```

---

## 🚑 Script de rescate (`rescue.py`)

Si un trabajo tradujo todas las páginas pero falló al **ensamblar el PDF** (por ejemplo, por un reinicio), `rescue.py` rehace el PDF a partir de las páginas ya traducidas, sin volver a traducir:

```bash
docker exec mangascan-ai python src/rescue.py
```

---

## 🧪 Tests

```bash
pip install pytest pymupdf numpy requests Pillow python-dotenv fastapi uvicorn python-multipart
pytest
```

Cubren la lógica pura, sin modelos de ML:
- el parseo de la traducción,
- la resolución nativa,
- la equivalencia exacta de la colocación de textos vectorizada,
- que los módulos importan,
- la elección de dispositivo del OCR y su vuelta a PyTorch.

La CI los ejecuta en cada PR.

---

## ⚠️ Limitaciones conocidas

- **Idiomas:** el OCR `48px` está pensado para japonés y coreano, y algo de chino. No sirve para todos los idiomas asiáticos; con tailandés, por ejemplo, da basura.
- **Onomatopeyas (SFX):** las integradas en el dibujo se respetan tal cual, porque el detector está entrenado con globos convencionales.
- **Globos muy juntos:** se pueden fusionar diálogos contiguos. Ajusta los umbrales de detección.
- **Espacio en disco:** las imágenes intermedias de PDF grandes ocupan bastante hasta que se borran al terminar.

---

**Desarrollado para el procesamiento masivo y desatendido en servidores NAS y HomeLabs.**

## Licencia

**GNU General Public License v3.0 (GPL-3.0).** Se puede usar, modificar y distribuir libremente, siempre que los derivados también sean de código abierto bajo esta licencia. Ver [`LICENSE`](LICENSE).
