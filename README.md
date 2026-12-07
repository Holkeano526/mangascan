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
   - **A · Detectar** (`detectar_lineas` + `leer_pagina`): detección de texto (DBNet, en la iGPU), OCR (modelo `48px`, CPU) y agrupado de líneas en burbujas. Con la detección en la iGPU, el OCR de cada página corre en un hilo aparte mientras la iGPU detecta la siguiente y borra el texto de las anteriores (ver [OCR en CPU](#ocr-en-cpu-ocr_rapidopy)).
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
| `src/render_texto.py` | Escribe el texto traducido en la página (renderer `manga2eng_pillow` de MIT) ~3× más rápido con la **misma imagen píxel a píxel**: fuentes y medidas en caché, sin copias de la página entera. Ver [Render del texto](#render-del-texto-render_textopy). |
| `src/mascara_rapida.py` | Refinado de la máscara de texto (`complete_mask`) ~2,8× más rápido con la **misma máscara bit a bit**. Ver [Refinado de máscara](#refinado-de-máscara-mascara_rapidapy). |
| `src/ocr_etapa.py` | Lo que rodea a las redes en la etapa de detección + OCR, con **resultado idéntico**: colores en numpy, agrupado en burbujas con prefiltro, entrada del detector sin copias. Ver [Etapa de OCR completa](#etapa-de-ocr-completa-ocr_etapapy). |
| `src/ocr_rapido.py` | OCR `48px` más rápido en CPU con **texto idéntico bit a bit**: beam search sin trabajo repetido, agrupado de líneas con prefiltro e hilos propios. |
| `src/inpaint_rapido.py` | Inpainting por bloques (opcional, `MANGASCAN_INPAINT_BLOQUES=1`): los globos de fondo liso se rellenan de su color y el modelo solo corre donde hace falta, en recortes de 256/512 px. Ver [Inpainting por bloques](#inpainting-por-bloques-inpaint_rapidopy). |
| `src/pdf_builder.py` | Ensamblaje del PDF sin picos de memoria. |
| `src/rescue.py` | Rehace el PDF final si un trabajo terminó las páginas pero falló al ensamblar. |
| `tools/` | Regenerar los modelos de OpenVINO (`convertir_modelos_openvino.py`, `cuantizar_detector_int8.py`, `convertir_ocr_openvino.py`, `cuantizar_ocr_openvino.py`) y evaluar la cascada; comparar los modelos de OCR (`bench_ocr.py`) y el OCR en OpenVINO con PyTorch (`verificar_ocr_openvino.py`); perfilar la etapa de OCR completa (`perfil_etapa_ocr.py`); repetir con variantes los lotes reales que llegan al encoder del `48px` (`bench_encoder_48px.py`); medir el refinado de máscara (`bench_mascara.py`), un tomo entero (`bench_tomo.py`) y comparar páginas renderizadas (`comparar_render.py`); comparar el inpainting de página entera con el de bloques (`bench_inpaint.py`); perfilar el render del texto (`perfil_render.py`). |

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

### Optimización de diciembre de 2026 (OCR y tubería, 2 CPU)

Medido en el mismo NAS con el tomo de prueba de 24 páginas (12 en japonés y 12 en español; `tools/bench_tomo.py`, traducción simulada):

| Estado | CPU | s/página | CPU·s/página | Solo OCR |
|---|---|---|---|---|
| Inicio (OCR `48px` en PyTorch) | 4 | 14,2 | 41,6 | ~10,0 s |
| OpenVINO, decodificación y etapa de OCR sin pérdida (#6–#13) | 2 | 11,9 | 19,4 | 6,1 s |
| Modo mixto `ppocr_mixto` (#14, #15) | 2 | 11,4 | 17,5 | 4,2 s |
| Corte del `48px`, máscara y render rápidos (#16, #18, #19) | 2 | ~10,0 | ~15,0 | ~3,7 s |
| + inpainting por bloques (#17) | 2 | ~9,1 | ~14,0 | ~3,7 s |

En total, cada página tarda **~30 % menos** y gasta **~64 % menos CPU**, con la mitad de núcleos (con 4, el NAS llegaba a 91–98 °C). Las dos últimas filas suman lo que midió cada PR por separado.

**Con traducción real** (DeepSeek, 46 páginas):
- El modo mixto bajó de 274 s a 211 s (−23 %), con el 90 % de las burbujas idénticas al `48px`.
- Después, la temperatura del NAS pesa más que el código: la misma mitad tarda entre 179 y 224 s según lo caliente que esté.

Historial completo, cifras, qué se descartó (Rust incluido) y cómo se midió: [docs/optimizacion_dic2026.md](docs/optimizacion_dic2026.md).

**Configuración del NAS en producción** (receta de Compose de OMV):

```yaml
    cpus: "2.0"
    mem_limit: 6g
    environment:
      - OMP_NUM_THREADS=2
      - MKL_NUM_THREADS=2
      - MANGASCAN_DETECTOR=auto        # detector e inpainting en la iGPU
      - MANGASCAN_SOLAPAR_OCR=0
      - MANGASCAN_OCR=ppocr_mixto
      - MANGASCAN_INPAINT_BLOQUES=1
      - MANGASCAN_ADELANTO=6
```

**Cómo se comprobó la calidad:**

| Componente | Comparado con PyTorch en CPU |
|---|---|
| Detector en iGPU | 0 de 220 cajas de texto perdidas, sin falsos positivos |
| Inpainting en iGPU | diferencia media 0,004/255 por píxel |
| Parches de `optimizaciones_mit.py` | páginas idénticas píxel a píxel |
| Render del texto (`render_texto.py`) | las 22 páginas con texto del tomo de prueba idénticas píxel a píxel (medido en el NAS) |
| Refinado de máscara (`mascara_rapida.py`) | misma máscara bit a bit y páginas finales idénticas píxel a píxel en las 22 páginas con texto del tomo de prueba (medido en el NAS) |
| OCR con OpenVINO en CPU | mismo texto y color en todas las líneas: 313 en el NAS y 467 en un PC |
| Etapa de OCR (`ocr_etapa.py`) | 407 líneas y 128 burbujas de 16 páginas con las mismas cajas, texto, probabilidad y colores (medido en el NAS) |
| OCR rápido (`ocr_rapido.py`) | 521 líneas de 27 páginas con el mismo texto, la misma probabilidad (bit a bit) y los mismos colores (medido en el NAS) |

### OCR en CPU (`ocr_rapido.py`)

El OCR `48px` es la fase más lenta en páginas con mucho texto. Perfilado en CPU con 4 hilos, por página densa:

| Parte | Peso antes | Qué se hizo |
|---|---|---|
| Backbone convolucional (ConvNeXt) sobre las líneas recortadas | ~50 % | Nada: es cálculo puro. `channels_last` dio lo mismo, y cambiar el lote cambia el texto (ver abajo). |
| Atención cruzada del decodificador (beam search, 5 haces) | ~25 % | En **cada paso** se volvían a proyectar las claves y valores de toda la línea codificada (`k_proj`/`v_proj` + XPOS), y **5 veces**, una por haz, aunque la línea no cambia. Ahora se proyectan solo cuando cambian las filas del lote (tras el primer paso y cuando termina alguna línea), con la misma forma que el original: proyectar una sola copia por línea era más rápido, pero cambiaba bits de la probabilidad en lotes pequeños. |
| Caché del decodificador | ~2 % | Reservaba 255 posiciones por haz y las copiaba enteras cada vez que una línea terminaba. Ahora crece con la secuencia. |
| Agrupado previo de líneas (`_generate_text_direction`) | ~2-4 % | Comparaba todas las parejas con polígonos de shapely. Un prefiltro exacto descarta las parejas cuyas cajas ya están más lejos que el umbral (un polígono está dentro de su caja). |
| Resto | | `torch.inference_mode` en lugar de `no_grad`. |

Los parches repiten las mismas operaciones en el mismo orden, así que **el resultado es idéntico bit a bit** (texto, probabilidad y colores). Agrupar los 5 haces en una sola multiplicación era igual de rápido, pero cambiaba el último bit de 69 probabilidades: se descartó.

**Solapamiento con la iGPU.** Con la detección en la iGPU, la CPU quedaba ociosa mientras la iGPU detectaba o borraba texto. Ahora el OCR de la página N corre en un hilo aparte mientras el hilo principal detecta la N+1 y renderiza las anteriores (inpainting en la iGPU). Por defecto el OCR usa entonces un hilo menos que el total (3 de 4) para dejar un núcleo al hilo principal y a los demás contenedores; con 3 hilos el OCR tarda algo más que con 4. Si la detección va en CPU no se solapa: detección y OCR se pelearían por los mismos núcleos.

**Probado y descartado:**
- **Tamaño de lote** (`max_chunk_size`, 16 líneas): el relleno de las líneas más cortas entra en el campo receptivo del backbone, así que cambiar el lote **cambia el texto** (con 8: 3 líneas distintas en 27 páginas; con 4: 8) sin ganar velocidad (8: −2 %, 4: +5 %). Se queda en 16.
- **Ordenar las líneas por anchura**: el original ya lo hace.
- Saltar la capa de salida (46 272 caracteres) de los haces terminados: exacto, pero solo ahorra el 0,7 % de las filas.

**Tiempo de OCR por página**, antes → después (27 páginas reales: `a*` de un tomo en inglés, `b*` de uno en japonés). Medido en el NAS (i5-1135G7) en un contenedor desechable desde la imagen de `mangascan-ai` con `--cpus=4` y 4 hilos de PyTorch; mínimo de 2 repeticiones intercaladas original/rápido en el mismo proceso, comparando texto, probabilidad y colores de cada línea:

| Página | Líneas detectadas | Antes (s) | Después (s) | Mejora | Texto idéntico |
|---|---|---|---|---|---|
| `a000` | 4 | 0,63 | 0,51 | 1,24× | sí |
| `a001` | 39 | 5,33 | 4,53 | 1,18× | sí |
| `a002` | 79 | 16,99 | 13,81 | 1,23× | sí |
| `a003` | 73 | 10,41 | 8,70 | 1,20× | sí |
| `a004` | 43 | 6,89 | 5,78 | 1,19× | sí |
| `a005` | 32 | 4,74 | 4,08 | 1,16× | sí |
| `a006` | 20 | 2,96 | 2,66 | 1,11× | sí |
| `a007` | 7 | 0,81 | 0,73 | 1,11× | sí |
| `a008` | 34 | 6,76 | 5,95 | 1,14× | sí |
| `a009` | 8 | 7,10 | 5,50 | 1,29× | sí |
| `b004` | 8 | 5,32 | 4,06 | 1,31× | sí |
| `b016` | 13 | 3,94 | 3,56 | 1,11× | sí |
| `b028` | 7 | 1,31 | 1,16 | 1,13× | sí |
| `b040` | 12 | 3,39 | 3,00 | 1,13× | sí |
| `b052` | 9 | 3,68 | 3,29 | 1,12× | sí |
| `b064` | 9 | 3,38 | 2,86 | 1,18× | sí |
| `b076` | 10 | 2,79 | 2,52 | 1,11× | sí |
| `b088` | 19 | 7,80 | 7,02 | 1,11× | sí |
| `b100` | 2 | 0,61 | 0,60 | 1,02× | sí |
| `b112` | 20 | 7,54 | 6,53 | 1,16× | sí |
| `b124` | 35 | 11,84 | 9,57 | 1,24× | sí |
| `b136` | 2 | 0,64 | 0,54 | 1,19× | sí |
| `b148` | 10 | 3,36 | 2,96 | 1,13× | sí |
| `b160` | 7 | 0,97 | 0,86 | 1,12× | sí |
| `b172` | 15 | 5,32 | 5,00 | 1,06× | sí |
| `b184` | 16 | 6,40 | 5,76 | 1,11× | sí |
| `b196` | 1 | 0,19 | 0,18 | 1,04× | sí |
| **Total** | **534** | **131,08** | **111,71** | **1,17×** | **27/27** |

En el NAS la mejora del OCR solo es de ~1,17× (en un PC de escritorio era ~1,4×): allí pesa más el backbone convolucional, que no cambia.

**Página completa en el NAS** (8 páginas con detector e inpainting en la iGPU, traducción simulada de 1 s por página para no depender de la API; mismo contenedor desechable con `--device /dev/dri`; 2 corridas de cada modo):

| Modo | Corrida 1 | Corrida 2 | Pico de memoria | Burbujas |
|---|---|---|---|---|
| Antes (`main`) | 134,8 s | 134,9 s | 2,8 GB | — |
| OCR rápido, en serie (`MANGASCAN_SOLAPAR_OCR=0`) | 131,6 s | 119,8 s | 2,6 GB | idénticas |
| OCR rápido + solapado con la iGPU (`auto`, OCR con 3 hilos) | 120,8 s | 126,3 s | 2,8 GB | idénticas |

Ganancia de punta a punta: ~7-10 % (unos 135 s → 120-126 s para 8 páginas). El solapamiento no añade casi nada sobre el OCR rápido en serie con 4 CPU: la detección en la iGPU ya es corta y el OCR con 3 hilos es algo más lento. Con un tomo de 24 páginas y el NAS en condiciones comparables, solapar tampoco ganaba y gastaba más CPU: `auto` ya no solapa con menos de 6 CPU (ver [Recursos en el NAS](#recursos-en-el-nas-velocidad-frente-a-impacto)). El texto de las 35 burbujas es el mismo en los 6 resultados. La memoria no crece: la caché del decodificador ya no reserva 255 posiciones por haz.

### Recursos en el NAS: velocidad frente a impacto

¿Cuántas CPU dar a MangaScan y cómo repartirlas para traducir un tomo lo más rápido posible sin frenar el resto del NAS? Se midió en el propio NAS (i5-1135G7, 4 núcleos y 8 hilos, ~11 GB de RAM, ~26 contenedores en marcha) con un tomo de **24 páginas reales** (12 densas de 2059×2880 en japonés y 12 de 1280×1854), con la tubería completa: detección e inpainting en la iGPU, OCR con OpenVINO en CPU y render.

- **Banco:** [`tools/bench_tomo.py`](tools/bench_tomo.py), en un contenedor desechable igual que el de producción (`mangascan-ai:latest`, `/dev/dri`, grupo `render`, `--memory 6g`, mismas variables). La traducción se simula con una espera de 4 s + 0,4 s por burbuja (tope 15 s), parecida a la de DeepSeek en los logs reales. Así no se gasta API y no depende de la red.
- **Impacto:** [`tools/monitor_nas.py`](tools/monitor_nas.py), en el host durante cada corrida. Mide:
  - la latencia HTTP de Jellyfin, Immich, Filebrowser y Uptime Kuma, y la de DNS en Pi-hole;
  - una "sonda de CPU": un bucle fijo de Python en el host;
  - la presión de CPU (PSI) del host y de cada contenedor: el % del tiempo en que algún proceso esperaba CPU;
  - la memoria, la swap, la temperatura, la frecuencia, el throttling térmico y la potencia (RAPL).
- **Condiciones:** antes de cada corrida, el NAS se dejó enfriar por debajo de 80 °C, sin otras mediciones ni trabajos a la vez. El texto leído se comparó con la corrida de producción: **0 burbujas distintas** (de 123) en todas las configuraciones.

| Configuración | `--cpus` | s/página | Tomo de 150 págs. | CPU·s por página | Núcleos medios | Pico de memoria | Swap escrita | PSI CPU host p95 | Sonda CPU p95 | DNS p95 | Jellyfin p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NAS en reposo (sin MangaScan) | — | — | — | — | — | — | 0 | 21 % | 27 ms | 3,3 ms | 6,6 ms |
| Producción actual: OCR solapado con la iGPU (3 hilos) | 4 | 10,45 / 10,44 | 26 min | 31 | 3,0 | 5,1-5,6 GB | 16-27 MB | 42 % | 56-58 ms | 1,9-3,3 ms | 15-18 ms |
| **OCR en serie** (`MANGASCAN_SOLAPAR_OCR=0`) | 4 | 10,53 / 10,74 / 11,32 | 27 min | **26** | 2,4 | 4,9-5,3 GB | 0-4 MB | **6-34 %** | 51-65 ms | 1,5-6,1 ms | 15-50 ms |
| **OCR en serie** | **3** | **11,03** | **28 min** | **22** | 2,0 | 4,9 GB | 0 | **4 %** | 40 ms | 1,3 ms | 22 ms |
| OCR en serie | 2 | 11,95 | 30 min | 19 | 1,6 | 5,0 GB | 0 | 4 % | 32 ms | 7,3 ms | 17 ms |
| OCR solapado | 2 | 13,20 | 33 min | 21 | 1,6 | 4,9 GB | 9 MB | 58 % | 330 ms | 6,9 ms | 47 ms |
| Solapado con 4 hilos de OCR (`MANGASCAN_OCR_HILOS=4`) ¹ | 4 | 11,57 | 29 min | 35 | 3,0 | 5,0 GB | 163 MB | 53 % | 60 ms | 5,2 ms | 18 ms |
| Solapado con 2 hilos de OCR ¹ | 4 | 12,59 | 31 min | 32 | 2,5 | 5,0 GB | 90 MB | 32 % | 60 ms | 3,4 ms | 21 ms |
| `MANGASCAN_ADELANTO=2` | 4 | 10,61 | 27 min | 31 | 2,9 | 5,1 GB | 0 | 42 % | 56 ms | 2,4 ms | 24 ms |
| `MANGASCAN_ADELANTO=5` | 4 | 10,56 | 26 min | 32 | 3,0 | 5,1 GB | 0 | 44 % | 59 ms | 5,9 ms | 28 ms |
| `MANGASCAN_ADELANTO=5`, en serie | 3 | 11,72 | 29 min | 24 | 2,0 | 5,1 GB | 3 MB | 18 % | 41 ms | 5,5 ms | 29 ms |
| `cpu_shares` 128 y nice 10 | 4 | 10,63 | 27 min | 32 | 3,0 | 5,2 GB | 0 | 42 % | 58 ms | 1,6 ms | 12 ms |
| `--memory 5g` | 4 | 10,58 | 26 min | 31 | 3,0 | 5,0 GB (el límite) | 0 | 42 % | 54 ms | 2,3 ms | 12 ms |
| OCR en la iGPU (`MANGASCAN_OCR_DEVICE=GPU`) | 4 | 15,47 | 39 min | 56 | 3,6 | 5,8 GB | 152 MB | 50 % | 80 ms | 5,4 ms | 26 ms |

¹ Corridas de la primera tanda, que empezaron sin enfriar el NAS. La misma configuración de producción salió entonces a 11,77 s/página, frente a 10,45 con el NAS frío: compáralas solo entre sí.

"Tomo de 150 págs." = s/página × 150, con páginas como las de la prueba. "Swap escrita" = páginas que el host sacó a swap durante la corrida. Los p95 son el percentil 95 de muestras cada 1-2 s. Se descartó una corrida (en serie con `ADELANTO=5` y 4 CPU, 19 s/página): coincidió con algo ajeno a MangaScan que llevó 1 GB a swap y bajó la CPU a 0,9 GHz.

**Qué se ve:**

1. **El límite es el calor, no las CPU.** En reposo la CPU del NAS ya está a ~79 °C. Con cualquier configuración, MangaScan la lleva a 91-92 °C (máximo 94-98 °C). El paquete pasa un 35-50 % del tiempo con *throttling* térmico, con solo ~11-12 W de media (el límite de potencia es 28 W): la CPU se frena porque no puede disipar más calor, no por consumo. Por eso pasar de 2 a 4 CPU acelera poco: 11,95 → ~10,5 s/página (+14 %), a cambio de gastar un 40-60 % más de CPU.
2. **Solapar el OCR no compensa con 4 CPU o menos.** Con 4 CPU, solapado y en serie van igual de rápido (10,45 frente a ~10,8 s/página, dentro del ruido). En serie se gasta un ~20 % menos de CPU (26 frente a 31 CPU·s por página), apenas sale nada a swap y la presión de CPU del host baja de ~42 % a 6-34 %. Con 2 CPU, solapar es un 10 % más lento. Motivo: el OCR en su hilo se pelea con la detección y el render (que también tienen parte en CPU) por los núcleos y por el margen térmico. Por eso `auto` ya no solapa con menos de 6 CPU (ver abajo).
3. **Los demás servicios no se frenan de forma notable con ninguna configuración.** Las medianas de DNS (0,5-0,6 ms), Jellyfin (4-5 ms) e Immich (2-3 ms) son las del reposo. Los p95 suben de unos pocos ms a 15-50 ms, que no se nota. La PSI de CPU de Jellyfin, Immich, Pi-hole y qBittorrent se queda en 0-0,5 % (p95): `cpu_shares: 512` ya les da prioridad sobre MangaScan cuando compiten. Bajarlo a 128 (y nice 10) no cambió nada, porque no había competencia que repartir.
4. **Memoria:** el contenedor llega a 4,9-5,6 GB, de los que ~3,6 GB son del proceso (modelos y páginas en curso) y el resto, búferes de la iGPU y caché de archivos. Con `--memory 5g` el pico se queda justo en el límite, sin perder velocidad ni salir a swap, pero sin margen para páginas más grandes: mejor 6 GB. La memoria disponible del host baja de ~7,3 GB a ~2,9 GB durante el tomo.
5. **`MANGASCAN_ADELANTO`** (2, 3 o 5) no cambia nada con 4 CPU, y con 3 CPU, 5 es algo peor. Se queda en 3.
6. **OCR en la iGPU:** un 50 % más lento, con casi el doble de CPU y más memoria. La iGPU ya está ocupada con la detección y el inpainting. `AUTO` (OpenVINO en CPU) sigue siendo lo mejor.

**Configuración recomendada** para el contenedor `mangascan-ai` (receta de OMV; aplícala tú, este PR no toca los compose):

```yaml
    cpus: 3                 # 11,0 s/página (~28 min por tomo de 150); 4 CPU solo ganan ~4 %
    mem_limit: 6g           # pico medido 4,9-5,6 GB (con 5g toca el límite)
    cpu_shares: 512         # los demás contenedores (1024) tienen prioridad cuando compiten
    devices:
      - /dev/dri:/dev/dri
    group_add:
      - "992"
    environment:
      # Quita OMP_NUM_THREADS y MKL_NUM_THREADS (o ponlos a "auto"): src/recursos.py los
      # iguala a las CPU del contenedor. Si los dejas a 4 con cpus: 3, se bajan a 3 con un aviso.
      - MANGASCAN_SOLAPAR_OCR=auto   # con < 6 CPU = en serie (el valor por defecto)
      - MANGASCAN_ADELANTO=3         # el valor por defecto
      - MANGASCAN_OCR_DEVICE=AUTO    # el valor por defecto: OpenVINO en CPU
```

- **`cpus: 3`** es el punto dulce: solo un 2-5 % más lento que con 4, con un 30 % menos de CPU por página y un núcleo entero libre para el resto del NAS.
- **`cpus: 4`** (como ahora) es el más rápido (~10,5-10,8 s/página). Con el código de este PR también va en serie, así que gasta menos CPU que antes sin perder velocidad.
- **`cpus: 2`** es la opción más discreta: +14 % de tiempo (~30 min por tomo).

En los tres casos no hace falta tocar nada más: con `OMP_NUM_THREADS` sin definir, los hilos siguen a `cpus`.

> ⚠️ **Calor.** El NAS ya está a ~79 °C en reposo y llega a 91-98 °C con MangaScan, con *throttling* térmico entre un tercio y la mitad del tiempo. La CPU se protege sola, así que no es peligroso a corto plazo, pero:
> - mientras dura, todo el NAS va más lento: también Jellyfin, Immich y los demás;
> - el calor sostenido acorta la vida del equipo.
>
> Ninguna configuración de software lo evita: hasta con 2 CPU llega a 91-92 °C. Es lo que más rendimiento daría:
> 1. **Mejorar la refrigeración:** limpiar el polvo del disipador y del ventilador, dejar hueco alrededor del equipo y renovar la pasta térmica si tiene años. Si deja de frenarse, MangaScan (y todo lo demás) irá más rápido sin cambiar nada.
> 2. Si no se puede, `cpus: 2` o `cpus: 3` acortan el tiempo a máxima temperatura por página procesada (menos CPU·s por página), aunque el tomo dure algo más.
>
> Para comprobarlo: la temperatura está en `cat /sys/class/thermal/thermal_zone*/temp` (en milésimas de grado), y `tools/monitor_nas.py` da también el % de throttling.

**Repetir las mediciones** (en el NAS, con el servicio libre):

```bash
mkdir -p /tmp/bench-tomo/{pags,out}   # copia aquí unas 20-30 páginas PNG del tomo, en pags/
python3 /datos/src/mangascan/tools/monitor_nas.py --salida /tmp/bench-tomo/out/impacto.json --parar /tmp/bench-tomo/parar &
docker run --rm --name bench-tomo --cpus 3 --memory 6g --cpu-shares 512 --device /dev/dri --group-add 992 \
  --user 1000:100 -e HOME=/tmp -e XDG_CACHE_HOME=/config/cache -e TORCH_HOME=/config/cache/torch \
  -v /datos/appdata/mangascan/config:/config -v /datos/src/mangascan:/repo:ro \
  -v /tmp/bench-tomo/pags:/pags:ro -v /tmp/bench-tomo/out:/out \
  --entrypoint python mangascan-ai:latest /repo/tools/bench_tomo.py /pags --src /repo --salida /out/tomo.json
touch /tmp/bench-tomo/parar; wait
```

`--comparar otro.json` cuenta las burbujas cuyo texto cambia respecto a otra corrida.


### Etapa de OCR completa (`ocr_etapa.py`)

Se perfiló la etapa entera de detección + OCR + agrupado tal como corre en el servicio (`detectar_lineas` + `_leer`: detector en la iGPU, OCR `48px` con OpenVINO en CPU, agrupado en burbujas), para ver cuánto pesa lo que **rodea** a las redes: recortar y enderezar las líneas, normalizar, sacar los colores, agrupar, ordenar, convertir entre PIL, numpy y torch.

Se midió en el NAS (i5-1135G7) en un contenedor desechable con `--cpus 2`, `OMP_NUM_THREADS=2` y la iGPU (`--device /dev/dri`), con el mejor de 2 repeticiones. Se usaron 10 páginas en japonés de 2880×2003 px (143 líneas) y 6 en español de 1280×1854 px (264 líneas). Herramienta: `tools/perfil_etapa_ocr.py` (cronómetros por función y cProfile).

| Parte (s/página) | JA 2880 px | ES 1280 px | Qué es |
|---|---|---|---|
| **Redes del OCR** (encoder + beam search en OpenVINO) | ~6,3 | ~8,9 | red |
| Detector DBNet en la iGPU (con su entrada y salida) | 1,96 | 1,90 | red |
| **Filtro bilateral** antes del detector (`cv2.bilateralFilter(img, 17, 80, 80)`) | **2,28** | **0,99** | preprocesado |
| PNG → numpy (`Image.open` + `load_image`) | 0,11 | 0,05 | conversión |
| Agrupado en burbujas (`textline_merge`) | 0,024 | 0,103 | Python + shapely |
| Recorte y enderezado de líneas (homografía + `warpPerspective`) | 0,004 | 0,009 | OpenCV |
| Agrupado previo de líneas (ya con el prefiltro de `ocr_rapido.py`) | 0,004 | 0,010 | Python |
| Posprocesado de DBNet (contornos, polígonos) | 0,014 | 0,021 | OpenCV |
| Redimensionado para el detector | 0,009 | 0,007 | OpenCV |
| Lotes, normalización y colores del OCR (sin la red) | 0,020 | 0,043 | Python + torch |
| **Etapa completa** | **10,1** | **11,2** | |

Conclusiones:
- Fuera de las redes, **lo único que pesa es el filtro bilateral** que manga-image-translator aplica a la página entera, a resolución original, antes de detectar: el 23 % de la etapa en las páginas grandes y el 9 % en las pequeñas. Todo lo demás junto (recortes, normalización, colores, agrupados, conversiones) se queda en un 1-3 %.
- Las redes del OCR son ~60-80 % de la etapa (las optimizan `ocr_rapido.py`, `ocr_openvino.py` y otras sesiones), y su tiempo varía bastante entre corridas: en una página densa, de 23 a 31 s con la misma red. Por eso las mejoras pequeñas de abajo se miden pieza a pieza (`--componentes`: original y parche en el mismo proceso, con los datos grabados de las mismas páginas) y no sobre el total.

**Parches sin pérdida** (`src/ocr_etapa.py`, activos por defecto; `MANGASCAN_ETAPA_RAPIDA=0` los quita). Tiempos en s/página, original → parche, medidos con `--componentes` (el agrupado incluye la copia de las líneas, igual en los dos):

| Parche | JA | ES | Resultado |
|---|---|---|---|
| Texto y colores de cada línea en numpy: el original hacía ~15 operaciones de torch por carácter (`.item()`, `c[0] * 255`…) | 0,020 → 0,012 | 0,043 → 0,027 | idéntico |
| Prefiltro del agrupado en burbujas: la misma cota exacta que ya usa `ocr_rapido.py` en el agrupado previo (si las cajas están más lejos que el umbral, los polígonos también) | 0,024 → 0,015 | 0,103 → 0,063 | idéntico |
| Entrada del detector (`/127.5 − 1` y transposición) con una sola reserva de memoria y ya contigua para OpenVINO, y sigmoide de la salida en el sitio (`aceleracion.py`) | 0,027 → 0,014 | 0,096 → 0,038 | idéntico bit a bit |
| Línea degenerada (sin área o fuera de la imagen): se lee en blanco en vez de romper el OCR de la página. Idea de un fork de upstream | — | — | idéntico en las demás |

Igualdad en el NAS (código de `main` frente a esta rama). Se compararon las cajas detectadas, el texto, la probabilidad y los colores de cada línea, y el texto, las cajas, los colores, el tamaño de letra y el ángulo de cada burbuja:
- JA: 143 líneas y 98 burbujas, **0 distintas**.
- ES: 264 líneas y 30 burbujas, **0 distintas**.

Además, `tests/test_ocr_etapa.py` compara cada parche con el original.

La ganancia es pequeña (~0,03 s/página en japonés y ~0,11 s/página en español, el 0,3-1 % de la etapa), porque lo que rodea a las redes ya pesaba poco. No hay atajo exacto para el filtro bilateral:
- Su resultado ya depende del número de hilos de OpenCV: en un PC (OpenCV 4.11), con 16 hilos cambian algunos píxeles en ±1 respecto a 1-8 hilos.
- En el contenedor ya usa los hilos disponibles (2 con `--cpus 2`: ~2,0 s en una página de 2880 px; con 1 hilo, 3,1 s; forzar 4 hilos en 2 CPU lo empeora a 2,8 s).
- Filtrar solo los trozos necesarios tampoco da exactamente lo mismo.
- Solo queda la opción con pérdida de abajo.

**Opción con pérdida (desactivada): `MANGASCAN_DET_BILATERAL=reducido`.** Aplica el filtro bilateral **después** de reducir la página al tamaño del detector (2048 px de lado largo), con el radio escalado, en vez de antes:

| | JA 2880 px (se reduce) | ES 1280 px (se amplía) |
|---|---|---|
| Detección, s/página | 4,0 → **2,5** | igual (no cambia nada) |
| Cajas detectadas distintas | 8 de 10 páginas | 0 |
| Burbujas con texto distinto | **7 de 98** (líneas partidas o unidas de otra forma; se pierde una línea corta) | 0 |

Solo actúa en páginas de más de 2048 px. Ahorra ~1,5 s por página en ellas, pero cambia el texto de ~7 % de las burbujas, así que no se activa por defecto.

**Revisión de upstream y forks** (diciembre de 2026):
- `zyddnys/manga-image-translator` no tiene cambios en `ocr/`, `textline_merge/`, `utils/generic.py` ni en el detector desde el commit fijado `95227a2b`.
- Se compararon las ~600 forks con actividad desde 2025 y los derivados conocidos: `hgmzhn/manga-translator-ui`, `BallonsTranslator` y `comic-translate`.
- Nadie ha acelerado el `48px`, el recorte de líneas ni el agrupado más allá de lo que ya hacen `ocr_rapido.py` y `ocr_openvino.py`.

| Hallazgo | Dónde | ¿Mismo resultado? | Decisión |
|---|---|---|---|
| Línea degenerada → recorte en blanco en vez de excepción | [SamuelPelletier@2913a27a4b](https://github.com/SamuelPelletier/manga-image-translator/commit/2913a27a4b) | sí (salvo el caso que antes fallaba) | **portado** |
| Refinado de máscara: filtro bilateral solo en los recortes de cada línea, no en la página entera | [wernerchao@fc64dce](https://github.com/wernerchao/manga-image-translator/commit/fc64dce41c75f01ec1235ba01963b65638d67bb7) | **no bit a bit**: con OpenCV multihilo, ±1 en algunos píxeles | pendiente: es de la fase de render; falta medir si cambia la máscara final |
| Beam search configurable (k=1, búsqueda voraz) | [wernerchao@3b40e74](https://github.com/wernerchao/manga-image-translator/commit/3b40e74897805acb2e9c1c688f9d07ae1ae385cf) | no, cambia el texto | candidato a opción; habría que medir la calidad |
| Color de la burbuja por la línea dominante, desempate de dirección por número de caracteres | [hikarin-dev@83b1c8e4e6](https://github.com/hikarin-dev/manga-image-translator/commit/83b1c8e4e6) | no, cambia los colores | mejora de calidad posible, sin medir |
| Probabilidad de la burbuja dividida por el área de sus líneas (no de toda la página) | [Ephemeral-Dust@53960645e0](https://github.com/Ephemeral-Dust/manga-image-translator/commit/53960645e0) | solo cambia `region.prob`, que el pipeline no usa | no aporta |
| Columnas verticales y bloques solapados en el agrupado | Lypheo `9d6ab3fd8b`, Kruscy `bbaf409efa` | no, cambia las cajas | heurística sin medir |
| DBNet en OpenVINO | lubenweinb728 `39f0f93705` | — | ya lo tenemos (`aceleracion.py`) |

Para repetir el perfil:

```bash
docker run --rm --name bench-etapa --memory 4g --cpus 2 --cpu-shares 512 --user 1000:100 \
  --device /dev/dri --group-add 992 -e HOME=/tmp -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -v /datos/appdata/mangascan/config:/config:ro -v /datos/src/mangascan:/src:ro \
  -v /ruta/del/pdf:/pdf:ro -v /tmp/salida:/out \
  --entrypoint python mangascan-ai:latest /src/tools/perfil_etapa_ocr.py /pdf/tomo.pdf --paginas 3-12 \
  --repeticiones 2 --componentes --salida /out/firma.pkl --cprofile /out/perfil.txt
```

`--comparar a.pkl b.pkl` compara dos firmas (por ejemplo, con `MANGASCAN_ETAPA_RAPIDA=0` y sin ella).

### Inpainting por bloques (`inpaint_rapido.py`)

Antes, el inpainting pasaba siempre la página entera por el modelo (AOT en la iGPU, reducida a 1024 px), aunque casi todo el texto esté en globos blancos. Con `MANGASCAN_INPAINT_BLOQUES=1`, cada bloque de texto se mira por separado:

1. **Anillo**: los píxeles de fondo justo alrededor de la máscara del bloque (radio 0,1 % de la diagonal: 2 px en 1280×1854, 4 px en 2059×2880). Su mediana es el color del fondo. Un píxel es "distinto" si se aleja más de `MANGASCAN_INPAINT_TOL` en algún canal.
2. **Bordes y líneas**: lo distinto que sigue conectado con algo distinto lejos del bloque (el contorno del globo, una línea del dibujo) se **conserva**: no se pinta aunque la máscara lo pise. Si se mete dentro del texto, el bloque va al modelo.
3. **Liso** si lo demás distinto del anillo es casi nada (≤ 0,4 %), el fondo es uniforme (desviación ≤ 5) y los bordes ocupan ≤ 25 % del anillo. Entonces la máscara se rellena con el color del fondo.
4. **El resto va al modelo**: los bloques no lisos y la máscara que no cae en ningún bloque. Se agrupan en recortes de lado fijo 256 o 512 px (escala del modelo). Cada forma nueva compila ~2 s en la iGPU, y después el coste va por área. Si los recortes suman más del 80 % de la página, o algo no cabe en 512 px, se pasa la página entera como antes.

Casos que van al modelo: tramas, degradados, texto sobre dibujo, restos de texto que la máscara no cubre y líneas que cruzan el texto. El texto blanco sobre negro y los globos de color plano se rellenan de su color. Si algo falla, se vuelve al inpainting de siempre.

Medido en el NAS (24 páginas: 12 en japonés 2059×2880 y 12 en español 1280×1854), `bench_tomo.py` con 2 CPU, `ppocr_mixto`, sin solapar el OCR. Media de 3 corridas de cada uno, intercaladas:

| | `main` | Bloques | Cambio |
|---|---|---|---|
| s/página | 10,72 | **9,77** | −8,9 % |
| CPU·s/página | 16,72 | **15,75** | −5,8 % |
| Inpainting s/página (pared) | 1,47 | **0,58** | −60 % |
| Inpainting en la iGPU s/página | 1,37 | **0,49** | −64 % |
| Bloques rellenados sin modelo | — | 78 de 168 (46 %) | |
| Páginas sin ninguna llamada al modelo | — | 5 de 22 con texto | |
| Burbujas con texto distinto | — | 0 | |

**Calidad**: de 24 páginas, 16 cambian algo respecto a `main` (diferencia > 24/255): como mucho el 0,25 % de los píxeles de una página. Revisadas a mano: donde se rellena de color, el resultado es igual o mejor que el modelo (no emborrona el contorno del globo ni deja manchas en fondos de color). En los recortes del modelo, el resultado es equivalente al de la página entera: algunas zonas quedan más limpias y alguna mancha queda un poco más larga. Por eso de momento va **desactivado por defecto**.

Para repetir la comparación:

```bash
MANGASCAN_INPAINT_BLOQUES=1 python tools/bench_inpaint.py /pags --salida /out/inpaint --repeticiones 3
```

Guarda tiempos por página y, por cada bloque que cambia, una tira "original | página entera | por bloques".

### Refinado de máscara (`mascara_rapida.py`)

Antes de borrar el texto, manga-image-translator afina la máscara del detector (`complete_mask` en `mask_refinement/text_mask_utils.py`). Primero asigna cada trazo de la máscara a una línea de texto y luego afina la máscara de cada línea con un CRF denso (pydensecrf). En un perfil de CPU del tomo de prueba era el ~9 % del tiempo activo. Medido parte por parte, casi todo se iba en trabajo que se podía ahorrar:

- **Filtro bilateral de la página entera** (`cv2.bilateralFilter(img, 17, 80, 80)`), aunque el CRF solo lee los recortes de las líneas. Ahora se filtra solo cada recorte, más un margen de 8 px (el radio del filtro). En imágenes de 8 bits cada píxel filtrado depende solo de los vecinos a ≤ 8 px: los pesos de color salen de una tabla fija, sin estadísticas de la imagen. En el borde de la página el recorte llega hasta el borde y se refleja igual que antes, así que cada píxel usado sale con el mismo valor. Los recortes que se solapan (líneas del mismo globo) se filtran juntos si eso ahorra área.
- **Bucle trazo × línea con shapely**, uno a uno en Python (intersección, área, centroide y distancia de cada uno de los cientos de trazos contra cada línea). Ahora solo se calcula la intersección de los pares cuyas cajas se tocan: en el resto da 0, igual que en GEOS. Se usan las funciones vectorizadas de shapely 2 (las mismas operaciones de GEOS, con los mismos argumentos en el mismo orden), y las distancias solo para los trazos que las necesitan.
- El CRF, las dilataciones y la unión final son el código original.

**El resultado es el mismo bit a bit.** `tools/bench_mascara.py` captura lo que recibe el refinado en cada página (con la detección y el OCR reales) y lo repite con el código original y con el nuevo. En el tomo de prueba (12 páginas en japonés de 2880×2003 px y 12 en español de 1280×1854 px; 2 de ellas sin texto, que la tubería no refina) **las 22 máscaras salen idénticas**. Medido en el NAS (2 CPU, mejor de 3):

| Refinado de máscara (s/página) | Original | `mascara_rapida.py` |
|---|---|---|
| Filtro bilateral | 0,374 | 0,074 |
| Asignación de trazos (shapely) y resto | ~0,14 | ~0,016 |
| CRF (pydensecrf) | 0,133 | 0,133 |
| **Total** (`dispatch` completo) | **0,673** | **0,243 (2,8×)** |
| — páginas en español | 0,414 | 0,084 (4,9×) |
| — páginas en japonés | 0,889 | 0,376 (2,4×) |

Tomo completo (`tools/bench_tomo.py`, 24 páginas, traducción simulada, 2 CPU, OCR `ppocr_mixto`, en serie). Las corridas se intercalaron y se esperó a que la CPU bajara de 80 °C antes de cada una:

| Corrida | s/página | CPU·s/página | Render (s, 24 págs.) | Burbujas distintas |
|---|---|---|---|---|
| Original 1 (`MANGASCAN_MASCARA_RAPIDA=0`) | 11,20 | 17,34 | 80,2 | — |
| **Rápida 1** | **10,74** | **16,38** | **67,2** | 0 |
| Original 2 | 10,99 | 16,98 | 78,6 | — |
| **Rápida 2** | **10,90** | **16,49** | **73,5** | 0 |
| Original 3 | 10,86 | 16,78 | 76,4 | — |
| **Rápida 3** | **10,65** | **16,28** | **66,1** | 0 |
| **Media** | 11,02 → **10,76 (−2,3 %)** | 17,03 → **16,38 (−3,8 %)** | 78,4 → **68,9** (−0,39 s/página) | 0 |

En el tercer par se guardaron las páginas finales de los dos modos (`bench_tomo.py --guardar-render`) y se compararon con `tools/comparar_render.py`: **las 22 páginas renderizadas son idénticas píxel a píxel** (las 2 sin texto se copian tal cual).

El ahorro de CPU es mayor que el de tiempo porque el filtro bilateral de OpenCV usaba los 2 hilos. El CRF es ahora más de la mitad de lo que queda (0,13 s/página, ~1 % del total). Saltarlo en los globos lisos o bajarle la resolución cambiaría la máscara, y con tan poca ganancia no compensa añadir una opción con pérdida.

```bash
# 1) Capturar (detección + OCR reales) y 2) medir y comparar, en un contenedor desechable
docker run --rm --cpus 2 --memory 6g --cpu-shares 512 --device /dev/dri --group-add 992 --user 1000:100 \
  -e HOME=/tmp -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e MANGASCAN_OCR=ppocr_mixto \
  -v /datos/appdata/mangascan/config:/config:ro -v /ruta/del/codigo:/bench:ro -v /ruta/paginas:/pags:ro -v /tmp/salida:/out \
  -w /bench --entrypoint python mangascan-ai:latest tools/bench_mascara.py capturar /pags /out/capturas
#    ... tools/bench_mascara.py medir /out/capturas --repeticiones 3 --salida /out/mascara.json
# Páginas finales: bench_tomo.py --guardar-render DIR en cada modo, y luego
#    ... tools/comparar_render.py DIR_original DIR_rapida --diferencias /out/dif
```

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

**Frente al OCR rápido en PyTorch** ([`ocr_rapido.py`](#ocr-en-cpu-ocr_rapidopy)). La tabla anterior compara con el PyTorch original. Con `ocr_rapido.py`, PyTorch ya es más rápido, así que OpenVINO gana menos. Se midió en el NAS con 10 páginas (310 líneas), en las mismas condiciones (`--cpus=2`, mejor de 2 repeticiones):

| OCR 48px | s/página | Texto distinto |
|---|---|---|
| PyTorch con `ocr_rapido.py` | 4,28 | — |
| **OpenVINO CPU** (`AUTO`) | **3,75** (1,14×) | **0** (y 0 colores) |

Las dos mejoras conviven:

- `ocr_rapido.py` cambia el método de la clase.
- OpenVINO sustituye ese método en el modelo ya cargado, y si un lote falla, ese lote vuelve al método rápido de PyTorch.
- La red de OpenVINO se compila al cargar el OCR, cuando el orquestador ya decidió si solapa el OCR con la iGPU (`MANGASCAN_SOLAPAR_OCR`). Por eso usa los mismos hilos que el OCR de PyTorch: `MANGASCAN_OCR_HILOS`, o uno menos que el total al solapar (sin solapar, todos).
- Con `MANGASCAN_OCR` distinto de `48px`, OpenVINO no actúa.

En un PC con Ryzen 7 5700X (4 hilos), 10 páginas con 310 líneas pasaron de 41,7–44,9 s a 23,9–28,4 s, también con 0 diferencias.

> **Aviso de OpenVINO 2026.4/2026.5 en CPU:** su caché de formas dinámicas (`CPU_RUNTIME_CACHE_CAPACITY`) reutiliza mal algún kernel tras muchas llamadas con formas distintas. Un paso del decodificador devolvía basura: haces que nunca terminaban y texto vacío. Se reprodujo también con la 2026.4.1 de la imagen del NAS. `ocr_openvino.py` la desactiva en CPU, y con eso el texto coincide. Si la iGPU mostrara algo parecido, la verificación del paso 2 lo detecta.

#### Acelerar las redes del OCR en CPU: INT8 y ajustes de OpenVINO

Se midió en el NAS qué parte del OCR en OpenVINO pesa más y qué se puede acelerar sin cambiar el texto. `tools/verificar_ocr_openvino.py` desglosa ahora el tiempo de cada red. En 10 páginas en japonés con `--cpus 2`, **el encoder se lleva el ~88 % del tiempo** (≈55 s de ≈62 s), el paso del decodificador ≈8 s, y el Python del *beam search* casi nada.

**Por defecto (sin pérdida): `share_inputs`.** OpenVINO copiaba en cada llamada todas las entradas de numpy. En el paso del decodificador eso son decenas de MB por carácter (la memoria del encoder y la caché de claves y valores). Ahora las lee sin copiar. Da el mismo texto y el mismo color en todas las líneas, y ahorra un ~5–7 %. `MANGASCAN_OCR_COMPARTIR=0` vuelve a copiar.

**Opcional (cambia algo de texto): encoder en INT8.** `tools/cuantizar_ocr_openvino.py` cuantiza con NNCF calibrando con líneas reales de manga (24 páginas de los dos tomos, distintas de las de la prueba). El encoder en INT8 lee el OCR **~2 veces más rápido**, pero cambia ~8 % de las líneas. Está **desactivado**: solo se usa con `MANGASCAN_OCR_MODELOS`.

Medido en el NAS (i5-1135G7, OpenVINO 2026.4.1) en contenedores desechables, sin trabajos en curso, con espera hasta < 80 °C antes de cada tanda y el mejor tiempo de 2 repeticiones. Solo el OCR, sin detección. La referencia es OpenVINO FP32, que da el mismo texto que PyTorch en las 447 líneas:

| OCR 48px, s/página | JA, 10 págs. (170 líneas), 2 CPU | ES, 6 págs. (277 líneas), 2 CPU | JA, 4 CPU | Líneas con texto distinto |
|---|---|---|---|---|
| PyTorch con `ocr_rapido.py` | 8,25–9,67 | 11,93 | 7,92 | 0 |
| OpenVINO FP32, antes (copia las entradas) | 6,26–6,60 | 8,99 | 5,07 | 0 |
| **OpenVINO FP32, ahora (`share_inputs`)** | **5,76–6,27** | **8,40** | **4,79** | **0** (y 0 colores) |
| encoder INT8 (`ocr48_enc_int8m`) | 2,96 | 4,67 | — | 14 + 24 = 38 de 447 (8,5 %) |
| encoder INT8 + paso con pesos INT8 (`ocr48_enc_int8m,ocr48_paso_w8`) | 2,86 | 4,26 | **2,37** | 14 + 23 = 37 de 447 (8,3 %) |
| solo el paso con pesos INT8 (`ocr48_paso_w8`) | 6,22 | 8,54 | 4,91 | 1 + 1 = 2 de 447 |

Los tiempos varían un ~5 % entre tandas, porque el NAS sigue sirviendo a los demás contenedores. Por eso algunas celdas dan un intervalo.

Qué cambia el INT8: casi siempre puntuación (`ENTRADA...` → `ENTRADA..`, `ABURRIDO.` → `ABURRIDO`) o una letra parecida (`jDESCUENTO` → `iDESCUENTO`, `許観` → `評観`). En la letra diminuta, como la de la página de notas del autor en japonés, a veces una línea dudosa desaparece o aparece. Los colores del texto cambian en casi todas las líneas, aunque solo un poco. Si se acepta eso a cambio de la mitad de tiempo de OCR:

```bash
# 1) Datos de calibración (la primera llamada solo los guarda), en una carpeta de pruebas
docker run --rm --memory 4g --cpus 2 --cpu-shares 512 --user 1000:100 \
  -e HOME=/tmp -e OMP_NUM_THREADS=2 -e PYTHONPATH=/nncf \
  -v /datos/appdata/mangascan/config:/config:ro -v /ruta/nncf:/nncf:ro -v /ruta/pruebas:/salida \
  -v /datos/src/mangascan:/src:ro -v /ruta/pdfs:/pdf:ro \
  --entrypoint python mangascan-ai:latest /src/tools/cuantizar_ocr_openvino.py \
    /pdf/tomo_ja.pdf:100-112 /pdf/tomo_es.pdf:40-50 --salida /salida
# 2) Una llamada por variante (cada una cabe en 4 GB), con el mismo docker run:
#      ... cuantizar_ocr_openvino.py x --salida /salida --variantes enc_int8m
#      ... cuantizar_ocr_openvino.py x --salida /salida --variantes paso_w8
# 3) Comprobar con verificar_ocr_openvino.py (-e MANGASCAN_OV_DIR=/salida, con los IR FP32 copiados allí):
#      --modos "CPU,CPU@enc=ocr48_enc_int8m@paso=ocr48_paso_w8"
# 4) Copiar ocr48_enc_int8m.* y ocr48_paso_w8.* a /config/models/openvino/ y fijar
#      MANGASCAN_OCR_MODELOS=ocr48_enc_int8m,ocr48_paso_w8
```

NNCF no viene en la imagen: `pip install --target /ruta/nncf nncf`, y después se borran de esa carpeta `numpy`, `scipy`, `networkx`, `packaging`, `psutil` y `safetensors` para usar los de la imagen. Calibrar todo en un solo proceso superaba los 4 GB. Por eso la primera llamada solo guarda los datos (`calib_ocr48.pkl`, ~700 MB) y sale, y cada variante se cuantiza después en otro proceso, sin PyTorch cargado. Cada variante del encoder tarda ~3 min en el NAS; las de solo pesos, segundos. El script se niega a escribir en `/config/models/openvino`.

**Lo que se probó y no se usa** (todo medido igual, en JA con 2 CPU):

| Prueba | Resultado |
|---|---|
| Encoder INT8 dejando en FP32 el transformer (`int8c`), también las depthwise 7×7 (`int8p`), o con SmoothQuant (`int8t`) | La misma pérdida (10–16 líneas) y algo menos de velocidad (2,9–3,4 s/pág). La pérdida viene de las convoluciones del ConvNeXt, no de una capa concreta. |
| Encoder INT8 sin preset MIXED (`int8`) | Igual de rápido que `int8m`; 17 + 23 líneas distintas. |
| Encoder con solo los pesos en INT8 (`compress_weights`) | Sin ganancia (6,31 s/pág): solo comprime las MatMul, y lo caro son las convoluciones. 6 líneas distintas. |
| Paso INT8 completo / pesos INT4 (grupos de 64) | El mismo ahorro que `paso_w8` (≈1,5 s de 8), con 2 y 8 líneas distintas. |
| `PERFORMANCE_HINT=THROUGHPUT` | 1,56 veces más lento (9,75 s/pág): reparte los hilos en varios *streams*, y el OCR hace una sola petición cada vez. |
| `ENABLE_CPU_PINNING=NO`, `ENABLE_HYPER_THREADING=NO`, `SCHEDULING_CORE_TYPE=PCORE_ONLY` | Dentro del ruido (6,02–6,44 frente a 6,24 s/pág). Se deja lo de por defecto. |
| Caché de formas dinámicas (`CPU_RUNTIME_CACHE_CAPACITY=5000`) solo en el encoder | Sin ganancia (6,53 s/pág). En el paso reproduce el fallo del aviso de arriba. |

Ni las peticiones asíncronas ni las formas estáticas tienen sentido aquí. El *beam search* encadena los pasos, y cada uno necesita el resultado del anterior. Las formas (ancho de línea, número de haces vivos, longitud de la caché) cambian en cada llamada. El relleno sobrante del encoder lo recorta otra rama (beam search y lotes), y ese ahorro se suma a este. Con `MANGASCAN_OCR_MODELOS`, los modos `CPU@...` del verificador y las propiedades `enc.X`/`paso.X` se pueden repetir estas pruebas con otras versiones de OpenVINO.

### Decodificación del OCR (`ocr_decodificacion.py`)

El *beam search* del OCR `48px` con OpenVINO pasa por `src/ocr_decodificacion.py`. Antes de optimizar se perfiló en el NAS (`tools/bench_decodificacion.py --perfil`, contenedor desechable con `--cpus=2`, OpenVINO CPU como en producción):

| Parte | 10 págs. en japonés (170 líneas) | 6 págs. en español (277 líneas) |
|---|---|---|
| Encoder (ConvNeXt + transformer) | 51,3 s (85 %) | 45,8 s (78 %) |
| Paso del decodificador en OpenVINO | 8,4 s (14 %), 34 ms/paso | 12,8 s (22 %), 53 ms/paso |
| Python del *beam search* y armado de lotes | 0,4 s (<1 %) | 0,4 s (<1 %) |

**El bucle en Python no es el cuello de botella**: aunque fuera gratis, el OCR solo iría un 1 % más rápido. Dentro del paso, lo caro es la capa de salida (46 272 caracteres) para cada haz y cada carácter. Y el encoder cuesta en el NAS lo mismo por columna con lote o sin él (1 línea de 512 px: 0,35 s; 4: 1,3 s; 16: 5,1 s): el lote de 16 no ahorra nada, solo evita llamadas.

**Sin pérdida (activado):**
- *Beam search* con el historial de tokens en numpy y sin conversiones torch↔numpy por paso. El top-k entre haces sigue en torch para resolver los empates igual. Texto, probabilidad y colores **idénticos bit a bit**. No acelera de forma medible (el Python era <1 %), pero deja el bucle listo para las opciones de abajo.
- **Menos relleno en el encoder.** manga-image-translator rellena las 16 líneas del lote hasta la más ancha: en las páginas en japonés medidas, solo el 58 % de las columnas que entran al encoder son texto. Ahora cada línea se codifica solo hasta `ancho + 320 px`, en sublotes de anchos parecidos. 320 px es más que el campo receptivo del backbone (~290 px), el transformer enmascara el relleno y se pasan las mismas tablas de posición (XPOS) que con el lote entero, así que el cálculo es el mismo: **0 líneas distintas, ni un bit de probabilidad ni de color** en las 447 líneas. La ganancia medida es pequeña (1 % en japonés, nada en español), porque casi todas las líneas están a menos de 320 px de la más ancha de su lote. Ayuda en lotes que mezclan líneas muy cortas y muy largas. `MANGASCAN_OCR_MARGEN=0` vuelve al lote entero.

**Con pérdida (desactivado por defecto).** Mejor tiempo de 2 repeticiones, mismos lotes, en las mismas condiciones. Las columnas *texto/prob/color* cuentan las líneas distintas del `main` actual (prob y color solo cuando el texto coincide):

| Opción | Japonés: s/pág. | Texto distinto | Español: s/pág. | Texto distinto |
|---|---|---|---|---|
| `main` (5 haces, lote entero) | 5,90 | — | 8,93 | — |
| Margen 320 px (por defecto) | 5,85 | 0 (0 prob, 0 color) | 9,04 | 0 (0 prob, 0 color) |
| `MANGASCAN_OCR_MARGEN=160` | 5,26 (1,12×) | 0 (78 prob) | 8,97 | 0 (9 prob) |
| `MANGASCAN_OCR_MARGEN=64` | 4,74 (1,25×) | 2 | — | — |
| `MANGASCAN_OCR_HACES=3` | 5,17 (1,14×) | 6 | 8,45 (1,06×) | 12 |
| `MANGASCAN_OCR_HACES=1` (greedy) | 5,37 (1,10×) | 14 | 7,92 (1,13×) | 26 |
| `MANGASCAN_OCR_GREEDY=0.9` | 5,82 | 0 | 8,83 | 7 |

- Con un margen menor que el campo receptivo, las últimas columnas de cada línea ven el borde del lote en otro sitio. Con 160 px no cambió ningún texto, pero sí bits de la probabilidad; con 64 px cambian líneas (`HWZJ` → `HW2J`, `|` → `ー`).
- Menos haces cambia bastantes líneas. Muchos cambios son de puntos suspensivos (`ya..` → `ya...`) y algunos parecen mejores (`VER A M` → `VER A MI`), pero otros son peores (`Vamos a` → `Vawios a` con greedy). No es una mejora clara, y ahorra poco porque el encoder pesa mucho más que el decodificador.
- `MANGASCAN_OCR_GREEDY=U` decodifica el lote en greedy y repite con 5 haces solo las líneas con probabilidad < U, reutilizando la salida del encoder. Apenas ahorra: muchas líneas quedan por debajo de 0,9 y se decodifican dos veces.
- `MANGASCAN_OCR_HACES` vale también para PyTorch (`MANGASCAN_OCR_DEVICE=TORCH`). `MANGASCAN_OCR_GREEDY` y el margen solo actúan con OpenVINO. En PyTorch, recortar el relleno cambiaría el resultado: las posiciones XPOS de la memoria van centradas en el ancho del lote, y la consulta del decodificador no, así que cambiar el ancho cambia la distancia relativa entre ambas. Esto explica también por qué cambiar el tamaño de lote cambia el texto.

**Probado y descartado:**
- **Lote menguante.** Retirar las líneas que terminan ya lo hacía el código anterior. Retirar también los haces terminados de una línea viva ahorra menos del 1 % de las filas y cambia la forma de las multiplicaciones.
- **Parar antes** cuando los haces vivos ya no pueden ganar: el original decide en cuanto 2 de los 5 haces terminan, y el elegido puede ser un haz sin terminar, así que parar antes cambiaría el resultado. (Otra cosa es parar las líneas que **ya no pueden pasar el umbral de descarte**: eso no cambia nada y está activado; ver la sección siguiente.)
- **Preasignar la caché de claves/valores.** OpenVINO necesita la entrada contigua, así que habría que copiarla igual en cada paso. Además, ese coste está dentro del <1 % de Python.

Para repetir la medición (cada corrida, con `flock` y sin trabajos en curso):

```bash
docker run --rm --name bench-dec --cpus 2 --memory 4g --cpu-shares 512 --user 1000:100   -e HOME=/tmp -e OMP_NUM_THREADS=2 -e MANGASCAN_OCR_HILOS=2   -v /datos/appdata/mangascan/config:/config -v /datos/src/mangascan:/src:ro -v /ruta/del/pdf:/pdf:ro   --entrypoint python mangascan-ai:latest /src/tools/bench_decodificacion.py /pdf/tomo.pdf --paginas 3-12   --variantes ov,ov-nuevo,ov-nuevo:m160,ov-nuevo:h3 --repeticiones 2 --perfil ov-nuevo
```

### Render del texto (`render_texto.py`)

El último paso de cada página escribe la traducción en los globos con el renderer `manga2eng_pillow` de manga-image-translator. `src/render_texto.py` lo sustituye por una copia que da **la misma imagen, píxel a píxel**, con estos cambios:

- **Fuentes en caché por tamaño.** El original abría la fuente (un `.ttc` CJK de 37 MB) una o dos veces por globo y medía cada palabra con la caché de glifos de FreeType vacía.
- **Medidas en caché** (`getbbox`, `getlength`) por fuente y texto: partir el texto en líneas mide cada palabra varias veces.
- **Borde blanco más barato.** La máscara se calcula con `any` en vez de sumar los 4 canales, y se dilata solo el recuadro del texto (la capa lleva un margen vacío de 4 veces el tamaño de letra por lado).
- **Sin copias de la página entera.** El original pasaba la página de numpy a PIL y vuelta cuatro veces. Ahora cada capa de texto se pega sobre el recorte que ocupa (la mezcla alfa de Pillow es píxel a píxel).
- **Guardado** (`translator_engine.imagen_resultado`): `dump_image` convertía la página a RGBA con el alfa a 255 en todos los píxeles. Ahora se guarda en RGB, con los mismos valores RGB. El PNG pesa un 6 % menos y el PDF sale igual, porque ya convertía cada página a RGB. Con alfa real se usa `dump_image` como antes.

`MANGASCAN_RENDER_RAPIDO=0` vuelve al renderer original (el guardado en RGB se queda).

**Medido en el NAS** (contenedor con 2 CPU, mismas páginas). Para el render aislado se usaron las entradas reales del renderer en el tomo de prueba (22 páginas con texto, 177 globos), y el mejor de 5 repeticiones:

| Paso, s/página | Original | Nuevo |
|---|---|---|
| Escribir el texto (`render_textblock_list_eng`) | 0,521 | **0,164** (0,256 con la caché vacía) |
| Componer y guardar el PNG | 0,278 | **0,217** |
| Píxeles distintos | — | **0** |

Tomo de prueba entero (24 páginas, `tools/bench_tomo.py`, traducción simulada, `MANGASCAN_OCR=ppocr_mixto`, OCR en serie), corridas intercaladas y con la CPU por debajo de 80 °C antes de cada una:

| Corrida | s/página | CPU·s/página | Etapa render (inpainting + texto + guardado), s | Píxeles distintos (22 páginas con texto) |
|---|---|---|---|---|
| main (1.ª / 2.ª) | 11,16 / 11,00 | 17,06 / 17,01 | 79,0 / 77,5 | — |
| esta rama (1.ª / 2.ª) | 10,66 / 11,22 | 16,68 / 17,50 | 68,5 / 71,6 | **0 / 0** |

La etapa de render baja de ~3,3 a ~2,9 s/página (−0,4 s, −12 %) en todas las corridas, también en otras dos parejas medidas con una caché de 64 fuentes (79-81 s → 70,6 s). El total por página varía ±0,3 s entre corridas por la detección, que este cambio no toca, así que esa diferencia queda dentro del ruido. El texto leído coincide en las 177 burbujas.

**Memoria.** La caché guarda hasta 128 tamaños de fuente (en el tomo salen 78). El RSS del proceso sube ~330 MB, pero casi todo es memoria de archivo: FreeType mapea el mismo `.ttc` en cada tamaño, y esas páginas se comparten en la caché del sistema (como mucho, los 37 MB del archivo). La memoria propia sube ~25 MB. El pico de memoria del cgroup sube ~0,1 GB (5,47 GB frente a 5,36-5,40 GB en main).

Para repetirlo (en un contenedor desechable con la imagen; ver `tools/perfil_render.py`):

```bash
# 1) Guardar las entradas reales del renderer durante un tomo (argumentos de bench_tomo tras --)
python tools/perfil_render.py capturar /out/captura -- /pags --salida /out/r.json
# 2) Original contra nuevo: tiempos, desglose y píxeles distintos
python tools/perfil_render.py medir /out/captura --reps 5
# 3) Tomo entero: guardar las páginas y compararlas con las de otra corrida
python tools/bench_tomo.py /pags --guardar-render /out/render_a --salida /out/a.json
python tools/comparar_render.py /out/render_a /out/render_b   # compara en RGB
#### El `48px` en modo mixto: encoder y líneas sin salvación

Con `MANGASCAN_OCR=ppocr_mixto` el `48px` solo relee las líneas dudosas. En un perfil de producción el encoder del `48px` era aún el 33 % de la CPU activa. Para atacarlo, `tools/bench_encoder_48px.py` graba los lotes reales que llegan al `48px` en el tomo de prueba (24 páginas: 12 en japonés y 12 en español, 34 lotes, 322 líneas) y los repite con variantes del encoder, comparando tokens, probabilidad y colores bit a bit. Medido en el NAS (contenedor desechable, 2 CPU, cola con `flock`, espera hasta < 80 °C, mejor de 2 rondas intercaladas):

| Variante (34 lotes, 322 líneas) | Total | Encoder | Paso | Columnas codificadas | Líneas con texto distinto |
|---|---|---|---|---|---|
| Producción (`main`) | 79,9 s | 65,4 s | 13,9 s | 114 389 | — (1 lote falla y se repite en PyTorch: no contado) |
| **Con corte de líneas sin salvación (por defecto)** | **77,0 s** | 64,1 s | **12,3 s** | 114 389 | **0** (0 prob, 0 color) y sin fallo |
| `MANGASCAN_OCR_MARGEN=160` | 76,3 s | 61,4 s | 14,1 s | 105 539 | 0 (87 prob) |
| `MANGASCAN_OCR_MARGEN=96` | 72,7 s | 57,6 s | 14,2 s | 97 622 | 7 |
| Caché de formas en el encoder (`enc.CPU_RUNTIME_CACHE_CAPACITY=5000`) | 80,0 s | 65,2 s | 14,2 s | 114 389 | 0 (130 prob, 61 color) |
| `enc.ENABLE_CPU_PINNING=YES` | 80,7 s | 66,0 s | 14,1 s | 114 389 | 0 |
| **Encoder INT8** (`ocr48_enc_int8m`, otra tanda: base 68,9 / 57,1 s) | **39,3 s** | **26,6 s (2,15×)** | 12,1 s | 114 389 | **46 (14 %)** |
| PyTorch (`ocr_rapido`, el retroceso) | 128,6 s | — | — | — | 0 (251 prob) |

Lo que dicen los números:

- **El relleno ya no es el problema.** De las 114 389 columnas que entran al encoder, 74 813 son texto (65 %): el resto es el margen exacto de 320 px de `codificar()`. Bajar el margen solo ahorra un 1,5 % (160 px) o un 7,5 % (96 px, ya con 7 líneas distintas). Ordenar o agrupar más por anchura no tiene de dónde sacar.
- **Los ajustes de OpenVINO no ganan nada** con 2 CPU: la caché de formas y el *pinning* quedan en el ruido (como ya se vio en [INT8 y ajustes](#acelerar-las-redes-del-ocr-en-cpu-int8-y-ajustes-de-openvino)). Además, la caché cambia bits de la probabilidad.
- **El trabajo repetido sí lo era.** En cada tomo, una línea ilegible (es_012, un garabato de 206 px) hacía que el 48px leyera en bucle. Los haces no terminaban, saltaba la salvaguarda de `decodificar()` y el lote entero se repetía en PyTorch: ~11 s en una sola página. Esa línea acaba con probabilidad 0,0 y se descarta igual.

**Corte de líneas sin salvación (activado, sin pérdida).** Quien llama al `48px` descarta las líneas con probabilidad < `config.prob` (0,2). En el *beam search*, la log-probabilidad de cada haz es la de su padre más la del carácter nuevo, que es ≤ 0. Así que la del mejor haz de una línea nunca sube de un paso al siguiente, y la probabilidad final de la línea nunca supera la de su mejor haz en ningún paso. En cuanto ese mejor haz cae por debajo del umbral (con una holgura de 0,001 en log-probabilidad por el redondeo), la línea deja de decodificarse: se iba a descartar igual. `ocr_etapa.py` deja el umbral en el modelo y `ocr_decodificacion.decodificar()` corta. Las líneas que pasan el umbral salen idénticas: en los 34 lotes, 0 diferencias de texto, de probabilidad y de color. La línea en bucle se corta en el paso 3, y el lote ya no se repite en PyTorch. `MANGASCAN_OCR_CORTE=0` lo desactiva.

**Encoder INT8 en las líneas dudosas (opcional, con pérdida, desactivado).** En modo mixto el `48px` solo ve las líneas dudosas, así que `MANGASCAN_OCR_MODELOS=ocr48_enc_int8m,ocr48_paso` ya es «INT8 solo para las dudosas». El encoder va 2,15 veces más rápido, pero cambia el texto de 46 de las 322 líneas (14 %, más que el ~8 % del `48px` puro): las dudosas son justo las difíciles. Hay mejoras (`PERDON` → `PERDÓN`, `PELiCULA` → `PELICULA`, `な2ですけど` → `なんですけど`, `U-USANDOLO..` → `U-USÁNDOLO…`) y empeoramientos (`ZOOLÓGICO` → `ZOOLOGICO`, `ウト…` → `ウ人…`, `濃厚テリた` → `涙厚`, `若林 ルカ` → `若林 ル`, `iVAMOS!` → `jVAMOS!`). No es neutro, así que no se activa. Para generarlo, ver [INT8 y ajustes](#acelerar-las-redes-del-ocr-en-cpu-int8-y-ajustes-de-openvino) (se calibró con las páginas 20–31 y 18–29 de los mismos tomos, distintas de las de la prueba).

**Tomo completo** (`tools/bench_tomo.py`, 24 páginas, `ppocr_mixto`, traducción simulada, 2 CPU, `MANGASCAN_SOLAPAR_OCR=0`, `main` y rama intercalados el mismo día, espera hasta < 80 °C antes de cada corrida):

| Corrida | s/página | CPU·s/página | OCR s/página | Burbujas iguales a `main` |
|---|---|---|---|---|
| `main` (1) | 11,29 | 17,36 | 4,31 | — |
| **rama (1)** | **10,48** | **16,05** | **3,71** | **177 de 177** |
| `main` (2) | 11,55 | 17,84 | 4,35 | — |
| **rama (2)** | **10,72** | **16,19** | **3,75** | **177 de 177** |
| **Media: `main` → rama** | **11,42 → 10,60 (−7 %)** | **17,60 → 16,12 (−8 %)** | **4,33 → 3,73 (−14 %)** | **354 de 354** |
| rama + encoder INT8 (con pérdida, no activado) | 9,13 | 13,08 | 2,36 | 117 de 176 (59 distintas) |

En `main` el lote de la línea en bucle falló y se repitió en PyTorch en las dos corridas; en la rama, en ninguna (`0 fallo(s) con vuelta a PyTorch`). Con el encoder INT8 el tomo iría un 20 % más rápido, pero un tercio de las burbujas cambia de texto.

Para repetir (en contenedores desechables como los de arriba, con la carpeta de PNG del tomo en `/pags`):

```bash
python tools/bench_encoder_48px.py grabar /pags --salida /out/lotes.pkl          # con MANGASCAN_OCR=ppocr_mixto
python tools/bench_encoder_48px.py repetir /out/lotes.pkl --rondas 2 \
  --variantes "corte=0;base;margen=160;enc.CPU_RUNTIME_CACHE_CAPACITY=5000;enc=ocr48_enc_int8m" --dir-extra /ruta/ir_int8
```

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
| `MANGASCAN_OCR_DEVICE` | `AUTO` | Dónde corre el OCR `48px` (solo ese modelo): `AUTO` (OpenVINO CPU → PyTorch), `GPU` (iGPU → PyTorch), `CPU` (igual que `AUTO`) o `TORCH` (el original). |
| `MANGASCAN_OCR_PRECISION` | `f32` | Precisión del OCR en la iGPU: `f32` o `f16`. En CPU siempre es `f32`. |
| `MANGASCAN_OCR_MODELOS` | `ocr48_enc,ocr48_paso` | Nombres (sin extensión) del encoder y del paso del OCR en OpenVINO, dentro de `/config/models/openvino`. `ocr48_enc_int8m,ocr48_paso_w8` es ~2× más rápido pero cambia ~8 % de las líneas. Ver [INT8](#acelerar-las-redes-del-ocr-en-cpu-int8-y-ajustes-de-openvino). |
| `MANGASCAN_OCR_COMPARTIR` | `1` | `0` hace que OpenVINO copie las entradas del OCR en cada llamada (como antes: mismo texto, algo más lento). |
| `MANGASCAN_OCR` | `48px` | Modelo de OCR: `48px`, `48px_ctc`, `32px`, `mocr`, `ppocr_manga` o `ppocr_mixto`. Ver [Modelos de OCR](#modelos-de-ocr). |
| `MANGASCAN_PPOCR_DIR` | `/config/models/ppocr` | Carpeta del modelo de `MANGASCAN_OCR=ppocr_manga` / `ppocr_mixto` (se descarga solo). |
| `MANGASCAN_OCR_MIXTO_UMBRAL` | `0.9` | Con `ppocr_mixto`: probabilidad mínima por carácter para quedarse con la lectura de PP-OCR; por debajo, la línea la relee el `48px`. Más alto = más líneas al `48px` (más lento, más parecido al `48px`). |
| `MANGASCAN_INPAINT_BLOQUES` | `0` | `1`: inpainting por bloques (globos lisos rellenados de color, modelo solo donde hace falta). Activado en el NAS. Ver [Inpainting por bloques](#inpainting-por-bloques-inpaint_rapidopy). |
| `MANGASCAN_INPAINT_TOL`, `_FUERA`, `_STD`, `_ESTRUCTURA`, `_RECORTES` | `16`, `0.004`, `5`, `0.25`, `0.8` | Umbrales del inpainting por bloques: tolerancia de color (0-255); fracción máxima del anillo distinta del fondo; desviación máxima del fondo; fracción máxima del anillo ocupada por bordes; área máxima de los recortes respecto a la página (por encima, página entera). |
| `MANGASCAN_ADELANTO` | `3` | Páginas detectadas por delante del render (traducciones simultáneas). En el NAS se usa `6`: con 3, la tubería esperaba a DeepSeek 12–20 s cada 46 páginas; con 6, 0–1 s. Cada página de más mantiene viva su máscara: si la memoria se acerca al límite, bajar a 4–5. |
| `MANGASCAN_SOLAPAR_OCR` | `auto` | Correr el OCR en un hilo mientras la iGPU detecta y borra otras páginas. `auto` = solo si el detector va en la iGPU **y** el contenedor tiene 6 CPU o más (con menos, en serie es igual de rápido y gasta menos CPU; ver [Recursos en el NAS](#recursos-en-el-nas-velocidad-frente-a-impacto)); `1` siempre; `0` nunca. |
| `MANGASCAN_OCR_HILOS` | — | Hilos de PyTorch para el OCR. Sin definir: los de `OMP_NUM_THREADS`, o uno menos si el OCR se solapa con la iGPU. |
| `MANGASCAN_RENDER_RAPIDO` | `1` | `0` vuelve al render del texto original de manga-image-translator (misma imagen, más lento). Ver [Render del texto](#render-del-texto-render_textopy). |
| `MANGASCAN_ETAPA_RAPIDA` | `1` | `0` quita los parches de `ocr_etapa.py` (colores, agrupado en burbujas, líneas degeneradas). Mismo resultado, algo más lento. |
| `MANGASCAN_DET_BILATERAL` | — | `reducido`: filtro bilateral del detector tras reducir la página. ~1,5 s menos por página de más de 2048 px, pero **cambia el texto de ~7 % de las burbujas**. Ver [Etapa de OCR completa](#etapa-de-ocr-completa-ocr_etapapy). |
| `MANGASCAN_MASCARA_RAPIDA` | `1` | `0` vuelve al refinado de máscara original de manga-image-translator (misma máscara, más lento). Ver [Refinado de máscara](#refinado-de-máscara-mascara_rapidapy). |
| `MANGASCAN_OCR_RAPIDO` | `1` | `0` vuelve al beam search y al agrupado originales de manga-image-translator (mismo texto, más lento). |
| `MANGASCAN_OCR_MARGEN` | `320` | Relleno (px) a la derecha de cada línea al codificar con OpenVINO. 320 da el mismo resultado bit a bit que el lote entero; `0` vuelve al lote entero. Por debajo de 320 es más rápido, pero puede cambiar texto. Ver [Decodificación del OCR](#decodificación-del-ocr-ocr_decodificacionpy). |
| `MANGASCAN_OCR_HACES` | `5` | Haces del *beam search* (1 = greedy). Con menos de 5 es más rápido, pero **cambia texto**. |
| `MANGASCAN_OCR_GREEDY` | — | Umbral (p. ej. `0.9`): greedy y *beam search* solo para las líneas con menos confianza (OpenVINO). **Cambia texto**. |
| `MANGASCAN_OCR_CORTE` | `1` | El *beam search* del `48px` en OpenVINO deja de leer las líneas que ya no pueden llegar al umbral de descarte (se descartarían igual). Mismo resultado, más rápido; `0` lo desactiva. Ver [El 48px en modo mixto](#el-48px-en-modo-mixto-encoder-y-líneas-sin-salvación). |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | `auto` | Hilos de inferencia en CPU. Sin definir o `auto`: min(CPU del contenedor, núcleos físicos), leyendo la cuota de `cpus:` del cgroup (`src/recursos.py`). Un número mayor que las CPU del contenedor se baja a esas CPU con un aviso: con más hilos que CPU, el contenedor se frena a sí mismo. |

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

### Modelos de OCR

`MANGASCAN_OCR` elige el modelo que lee cada línea de texto. Se puede usar cualquiera de los que trae manga-image-translator, `ppocr_manga` o `ppocr_mixto`:

| Valor | Qué es |
|---|---|
| `48px` (por defecto) | Modelo autorregresivo propio de manga-image-translator: japonés, coreano, inglés y algo de chino. |
| `48px_ctc` | Variante CTC del anterior (modelo antiguo). |
| `32px` | Primer modelo de manga-image-translator, más pequeño. |
| `mocr` | [manga-ocr](https://github.com/kha-white/manga-ocr) (solo **japonés**). Además ejecuta el `48px` para sacar los colores del texto, así que siempre es más lento que él. Descarga unos 450 MB de Hugging Face la primera vez. |
| `ppocr_manga` | [PP-OCRv6 small ajustado a manga](https://huggingface.co/fumetodev/PP-OCRv6_small_rec_manga_ONNX) (21 MB, solo **japonés**), en OpenVINO CPU. **~9 veces más rápido** que el `48px` y lee igual el diálogo impreso, pero no es idéntico: en texto diminuto o a mano falla algo más (69 de 79 líneas iguales en la prueba). Los colores se estiman de los píxeles. No sirve para coreano. Ver [docs/investigacion_ocr.md](docs/investigacion_ocr.md). |
| `ppocr_mixto` | `ppocr_manga` en todas las líneas, y el `48px` relee las que tienen algún carácter dudoso (probabilidad < `MANGASCAN_OCR_MIXTO_UMBRAL`, 0,9). Evita los errores de PP-OCR que cambian el sentido (猥談→装談, も→ゃ, 避妊→遊妊) y conserva donde acierta más que el `48px` (7時, みたい). En 46 páginas japonesas el OCR bajó de 89 s a 31 s (−66 %); en español, −22 %. En coreano casi todo pasa por el `48px` y es un 23 % más lento: ahí conviene `48px`. Ver [el modo mixto](docs/investigacion_ocr.md#modo-mixto-ppocr_mixto). |

Los modelos que faltan se descargan solos en `/config/models` la primera vez que se usan. Un valor desconocido no rompe el arranque: se avisa en el log y se usa `48px`.

**Comparativa (diciembre de 2026).** Se midió con `tools/bench_ocr.py` en el NAS (i5-1135G7), en un contenedor desechable con `--cpus=2` y `OMP_NUM_THREADS=2`. Se compara solo el OCR: la detección es la misma para los cuatro modelos y no cuenta en el tiempo.

*Manga japonés, 16 páginas (157 líneas detectadas):*

| Modelo | OCR s/página | ms/línea | Líneas leídas | Errores de lectura (revisión manual) | Calidad |
|---|---|---|---|---|---|
| **`48px`** | **3,5** | **352** | 155/157 | 2 SFX a mano leídos como basura, 2 kana pequeños | ✅ La mejor en diálogo |
| `48px_ctc` | 34,9 | 3554 | 153/157 | ~5 kanji/kana mal leídos (苔→苦, 饗→響) | ⚠️ Peor que `48px` en todo |
| `32px` | 32,9 | 3349 | 150/157 | ~8 errores y **3 líneas de diálogo perdidas** | ❌ |
| `mocr` | 9,3 | 948 | 157/157 | 3 errores en diálogo y títulos limpios, 1 texto inventado sobre el dibujo; acierta 3 SFX a mano que `48px` no lee | ⚠️ Mejor solo en onomatopeyas |

*Manga en inglés (con algunas viñetas en japonés), 11 páginas (314 líneas detectadas):*

| Modelo | OCR s/página | ms/línea | Líneas leídas | Calidad |
|---|---|---|---|---|
| **`48px`** | **8,6** | **300** | 302/314 | ✅ Lee bien inglés y japonés en la misma página |
| `48px_ctc` | 75,8 | 2656 | 281/314 | ❌ Se salta casi todo el japonés de la página bilingüe |
| `32px` | 63,1 | 2209 | 289/314 | ❌ Añade letras sueltas al final (`PREPARING FORF`) |
| `mocr` | 23,1 | 809 | 314/314 | ❌ Solo sabe japonés: devuelve el inglés sin espacios y con letras cambiadas, y se inventa frases en japonés |

**Recomendación: dejar `48px`.** Es el más rápido en el NAS y el que mejor lee los diálogos en los dos idiomas. `mocr` puede servir para un manga japonés con muchas onomatopeyas escritas a mano, a cambio de tardar unas 2,7 veces más en el OCR. `32px` y `48px_ctc` no aportan nada en ningún caso.

En el NAS, `32px` y `48px_ctc` fueron unas 10 veces más lentos que `48px`. En un PC con 4 hilos libres la diferencia era mucho menor: `32px` incluso fue un 40 % más rápido que `48px`, aunque leyó peor. Ese salto con 2 CPU no se investigó porque la calidad ya los descarta.

**Repetir la medición** con otras páginas (no traduce ni gasta API):

```bash
python tools/bench_ocr.py --pdf manga.pdf --paginas 10,30,50-52 \
    --modelos 48px,48px_ctc,32px,mocr --repeticiones 2 --salida bench_ocr/
```

Deja en `bench_ocr/` estos archivos:
- `resumen.md`: la tabla de tiempos y métricas automáticas (líneas vacías, basura, escritura y parecido con la referencia);
- `lineas.tsv`: lo que leyó cada modelo en cada caja, para revisarlo a mano;
- `resultados.json`: todo en bruto.

Con `--resumir bench_ocr/resultados.json` se rehace el resumen sin volver a ejecutar nada.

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
- la elección de dispositivo del OCR y su vuelta a PyTorch,
- la heurística del inpainting por bloques (`tests/test_inpaint_rapido.py`): globos blancos, de color y negros; ruido JPEG; tramas; degradados; bordes del globo; líneas que cruzan el texto; y los recortes. Funciona con y sin OpenCV.

`tests/test_ocr_rapido.py` comprueba que el beam search y el agrupado del OCR rápido dan exactamente lo mismo que el original (con pesos aleatorios, sin el checkpoint). Necesita torch y manga-image-translator, así que solo corre dentro de la imagen Docker o con el código de manga-image-translator en el `PYTHONPATH`; si faltan, se salta. `tests/test_ocr_etapa.py` hace lo mismo con los parches de `ocr_etapa.py` (red falsa, sin checkpoint).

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
