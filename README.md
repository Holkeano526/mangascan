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
| `src/ocr_etapa.py` | Lo que rodea a las redes en la etapa de detección + OCR, con **resultado idéntico**: colores en numpy, agrupado en burbujas con prefiltro, entrada del detector sin copias. Ver [Etapa de OCR completa](#etapa-de-ocr-completa-ocr_etapapy). |
| `src/ocr_rapido.py` | OCR `48px` más rápido en CPU con **texto idéntico bit a bit**: beam search sin trabajo repetido, agrupado de líneas con prefiltro e hilos propios. |
| `src/pdf_builder.py` | Ensamblaje del PDF sin picos de memoria. |
| `src/rescue.py` | Rehace el PDF final si un trabajo terminó las páginas pero falló al ensamblar. |
| `tools/` | Regenerar los modelos de OpenVINO (`convertir_modelos_openvino.py`, `cuantizar_detector_int8.py`, `convertir_ocr_openvino.py`) y evaluar la cascada; comparar los modelos de OCR (`bench_ocr.py`) y el OCR en OpenVINO con PyTorch (`verificar_ocr_openvino.py`); perfilar la etapa de OCR completa (`perfil_etapa_ocr.py`). |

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

Ganancia de punta a punta: ~7-10 % (unos 135 s → 120-126 s para 8 páginas). El solapamiento no añade casi nada sobre el OCR rápido en serie con 4 CPU: la detección en la iGPU ya es corta y el OCR con 3 hilos es algo más lento. Se deja en `auto` porque libera un núcleo para el resto del NAS sin perder tiempo. El texto de las 35 burbujas es el mismo en los 6 resultados. La memoria no crece: la caché del decodificador ya no reserva 255 posiciones por haz.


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
- La red de OpenVINO se compila al cargar el OCR, cuando el orquestador ya decidió si solapa el OCR con la iGPU (`MANGASCAN_SOLAPAR_OCR`). Por eso usa los mismos hilos que el OCR de PyTorch: `MANGASCAN_OCR_HILOS`, o uno menos que el total al solapar.
- Con `MANGASCAN_OCR` distinto de `48px`, OpenVINO no actúa.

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
| `MANGASCAN_OCR_DEVICE` | `AUTO` | Dónde corre el OCR `48px` (solo ese modelo): `AUTO` (OpenVINO CPU → PyTorch), `GPU` (iGPU → PyTorch), `CPU` (igual que `AUTO`) o `TORCH` (el original). |
| `MANGASCAN_OCR_PRECISION` | `f32` | Precisión del OCR en la iGPU: `f32` o `f16`. En CPU siempre es `f32`. |
| `MANGASCAN_OCR` | `48px` | Modelo de OCR: `48px`, `48px_ctc`, `32px` o `mocr`. Ver [Modelos de OCR](#modelos-de-ocr). |
| `MANGASCAN_ADELANTO` | `3` | Páginas detectadas por delante del render (traducciones simultáneas). |
| `MANGASCAN_SOLAPAR_OCR` | `auto` | Correr el OCR en un hilo mientras la iGPU detecta y borra otras páginas. `auto` = solo si el detector va en la iGPU; `1` siempre; `0` nunca. |
| `MANGASCAN_OCR_HILOS` | — | Hilos de PyTorch para el OCR. Sin definir: los de `OMP_NUM_THREADS`, o uno menos si el OCR se solapa con la iGPU. |
| `MANGASCAN_ETAPA_RAPIDA` | `1` | `0` quita los parches de `ocr_etapa.py` (colores, agrupado en burbujas, líneas degeneradas). Mismo resultado, algo más lento. |
| `MANGASCAN_DET_BILATERAL` | — | `reducido`: filtro bilateral del detector tras reducir la página. ~1,5 s menos por página de más de 2048 px, pero **cambia el texto de ~7 % de las burbujas**. Ver [Etapa de OCR completa](#etapa-de-ocr-completa-ocr_etapapy). |
| `MANGASCAN_OCR_RAPIDO` | `1` | `0` vuelve al beam search y al agrupado originales de manga-image-translator (mismo texto, más lento). |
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

### Modelos de OCR

`MANGASCAN_OCR` elige el modelo que lee cada línea de texto. Se puede usar cualquiera de los que trae manga-image-translator:

| Valor | Qué es |
|---|---|
| `48px` (por defecto) | Modelo autorregresivo propio de manga-image-translator: japonés, coreano, inglés y algo de chino. |
| `48px_ctc` | Variante CTC del anterior (modelo antiguo). |
| `32px` | Primer modelo de manga-image-translator, más pequeño. |
| `mocr` | [manga-ocr](https://github.com/kha-white/manga-ocr) (solo **japonés**). Además ejecuta el `48px` para sacar los colores del texto, así que siempre es más lento que él. Descarga unos 450 MB de Hugging Face la primera vez. |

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
- la elección de dispositivo del OCR y su vuelta a PyTorch.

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
