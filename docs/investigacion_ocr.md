# Investigación: OCR de manga más rápidos que el `48px`

Diciembre de 2026. Se buscaron OCR de japonés para manga, en otros proyectos y en Hugging Face, que pudieran leer las mismas líneas que ya detecta DBNet más rápido que el `48px` de manga-image-translator en la CPU Intel del NAS, que ya va acelerado con OCR rápido y OpenVINO CPU. Los más prometedores se midieron en el NAS.

**Resumen.**

- **PP-OCRv6 small ajustado a manga** ([fumetodev](https://huggingface.co/fumetodev/PP-OCRv6_small_rec_manga_ONNX), Apache-2.0, 21 MB):
  - Es **~9 veces más rápido** que el `48px`: 0,14 frente a 1,31 s de OCR por página.
  - Lee igual 69 de cada 79 líneas.
  - Las 10 que cambian están casi todas en dos páginas difíciles (texto pequeño o escrito a mano), donde también el `48px` falla a menudo.
- **No es sin pérdida.** Queda como opción `MANGASCAN_OCR=ppocr_manga` y el valor por defecto sigue siendo `48px`.
- **Limitaciones:**
  - Solo lee japonés.
  - No predice colores: los estima de los píxeles. Con los colores que usa de verdad el render salen iguales que con el `48px` en las 79 líneas.
- **Los demás candidatos no ganan:**
  - Son más lentos (manga-ocr 2025, 48px CTC).
  - O pierden texto: el PP-OCRv6 de serie se come los kana pequeños; NDLOCR-Lite falla con los signos de sonorización.
- **En producción** se usa el modo mixto (`ppocr_mixto`, sección [Modo mixto](#modo-mixto-ppocr_mixto)). El resumen de toda la optimización está en [optimizacion_dic2026.md](optimizacion_dic2026.md).

## 1. Candidatos

Todos leen una línea ya recortada, así que encajan en el flujo actual: DBNet da las líneas, se agrupan y se decide la dirección (`_generate_text_direction`). Las líneas verticales se giran a horizontal, igual que para el `48px` (`get_transformed_region`). manga-ocr y NDLOCR-Lite reciben la línea vertical en su orientación natural.

| Candidato | Licencia | Tipo | Tamaño | ONNX / OpenVINO | Vertical | Velocidad publicada | ¿Medido? |
|---|---|---|---|---|---|---|---|
| `48px` de manga-image-translator (actual) | GPL-3.0 | Autorregresivo con beam search, predice colores | 204 MB (checkpoint) | Exportado por nosotros (`ocr_openvino.py`) | Girada | — | Referencia |
| 48px CTC de manga-image-translator, ONNX de banned404 | GPL-3.0 | CTC, predice colores | 159 MB | ONNX | Girada | — | ✅ `ctc48` |
| **PP-OCRv6 small rec ajustado a manga** (fumetodev) | Apache-2.0 | CTC (PP-LCNet + SVTR), 5,3 M parámetros | 21 MB | ONNX | Girada | CER 6,2 % → 4,0 % sobre el de serie (422 globos) | ✅ `ppv6manga` / `ppocr_manga` |
| PP-OCRv6 small rec de serie (PaddlePaddle) | Apache-2.0 | CTC, multilingüe (chino/japonés/latín) | 21 MB | ONNX oficial | Girada | — | ✅ `ppv6` |
| PP-OCRv5 mobile / server rec | Apache-2.0 | CTC | 16 / 81 MB | ONNX oficial | Girada | Japonés 54,7 % / 60,4 % de acierto (tabla de PaddleOCR) | ❌ superado por v6 |
| PP-OCR `japan` v3/v4 | Apache-2.0 | CTC | 9,8 MB | Paddle → ONNX | Girada | Japonés 45,7 % | ❌ peor que v5/v6 |
| NDLOCR-Lite, PARSeq tiny (Biblioteca Nacional de la Dieta de Japón) | CC BY 4.0 | PARSeq, tres modelos (30/50/100 caracteres) en cascada | 3 × 37–43 MB | ONNX de formas fijas | Natural | Pensado para CPU | ✅ `ndl` |
| manga-ocr 2025, ONNX de l0wgear | Apache-2.0 | ViT + decodificador autorregresivo | 135 MB | ONNX (encoder + decoder) | Natural (imagen de 224×224) | — | ✅ `mocr25` |
| manga-ocr original (`mocr` de manga-image-translator) | Apache-2.0 | Igual que el anterior, en PyTorch, más el 48px para los colores | 450 MB | No | Natural | 9,3 s/página en el NAS (README) | Ya medido antes |
| Baberu OCR / Hayai OCR (koharu, BallonsTranslator) | Varía | Codificador-decodificador, 115–157 M parámetros | > 400 MB | Algunos | Natural | — | ❌ más grandes que manga-ocr |
| PaddleOCR-VL, MangaLMM, PaddleOCRVLManga | Varía | Modelos de visión y lenguaje (0,9–7 B parámetros) | GB | — | — | Segundos por línea en CPU | ❌ inviables en CPU |
| comic-text-detector | GPL-3.0 | Solo detecta | — | — | — | — | ❌ no es OCR |

Qué usan otros proyectos:

- **koharu:** manga-ocr y sus variantes Baberu/Hayai.
- **Comic Translate:** manga-ocr para japonés y PP-OCRv5 para el resto.
- **BallonsTranslator:** ofrece los 48px/32px de manga-image-translator, manga-ocr, PaddleOCRVLManga, Hayai y 团子 OCR.

Ninguno trae un OCR de japonés más ligero que un CTC de PaddleOCR. El ajuste a manga de fumetodev es el único modelo de ese tamaño entrenado con manga.

## 2. Cómo se midió

- `tools/bench_ocr_alternativas.py`, nuevo, apoyado en `tools/bench_ocr.py`.
- En el NAS (i5-1135G7), en contenedores desechables de la imagen `mangascan-ai:latest`:
  - Límites: `--cpus 2 --memory 4g --cpu-shares 512`, con `OMP_NUM_THREADS=2`.
  - Cada corrida, en serie con las demás (`flock`) y solo con la cola de la app vacía.
- La detección (DBNet) se hace una vez por página y es la misma para todos.
- La referencia es el OCR de la app tal como corre hoy (`translator._run_ocr`: `48px` con OCR rápido y OpenVINO CPU).
- Todos los candidatos corren en OpenVINO CPU con 2 hilos.
- El tiempo es solo el del OCR: una pasada de calentamiento y luego el mínimo de 2 repeticiones.
- Calidad: se cuenta una línea como **igual** si su texto, normalizado, coincide con el del `48px`. Si no, es **distinta**.
- **Colores:** el render no usa los colores tal cual (`TextBlock.get_font_colors`). Si el del fondo apenas se distingue del del texto (el `48px` los da iguales cuando no hay contorno), pinta el contorno blanco o negro. La columna «Colores distintos» compara esos colores efectivos, con un umbral de 64 niveles en algún canal.

## 3. Resultados

### Manga japonés: 16 páginas de un mismo tomo, 80 líneas detectadas

| Candidato | OCR s/página | ms/línea | Líneas con texto | Iguales al `48px` | Distintas | Parecido medio | Colores distintos |
|---|---|---|---|---|---|---|---|
| `48px` (referencia) | 1,31 | 262 | 79/80 | — | — | — | — |
| **`ppocr_manga`** (el integrado) | **0,14** | **28** | 80/80 | 69 | 10 (+1 que el `48px` deja vacía) | 0,93 | **0/79** (primera versión de `colores()`) |
| `ppv6manga`, entrada BGR | 0,13 | 27 | 80/80 | 69 | 10 (+1) | 0,93 | — |
| `ppv6manga`, entrada RGB | 0,13 | 27 | 80/80 | 69 | 10 (+1) | 0,93 | — |
| `ppv6` (PP-OCRv6 de serie) | 0,13 | 27 | 78/80 | 53 | 24 (+2 perdidas) | 0,86 | — |
| `ndl` (NDLOCR-Lite) | 0,30 | 60 | 80/80 | 61 | 18 | 0,85 | — |
| `mocr25` (manga-ocr 2025) | 0,80 | 159 | 80/80 | 68 | 11 | 0,93 | — |
| `ctc48` (48px CTC) | 2,24 | 448 | 78/80 | 69 | 8 (+2 perdidas) | 0,93 | — |

- `ppocr_manga` es `ppv6manga` con los colores estimados por Otsu, tal como corre en la app.
- La entrada RGB y la BGR dan exactamente el mismo texto. Se deja BGR, la de PaddleOCR.
- Carga y compilación en OpenVINO:

  | Candidato | Segundos |
  |---|---|
  | PP-OCRv6 | 1,1–1,4 |
  | manga-ocr 2025 | 5,5 |
  | NDLOCR-Lite (tres modelos de formas fijas) | 36 |

**Las 10 líneas en que `ppocr_manga` difiere del `48px`.** Para comparar, se muestra también lo que leen manga-ocr 2025 y el 48px CTC.

| Página | `48px` | `ppocr_manga` | `mocr25` | `ctc48` | Quién acierta |
|---|---|---|---|---|---|
| 120 | 苦手 | 甘手 | ＃ち主！ | (vacía) | `48px` |
| 120 | 暗譜は | 君語は | 賞賛は | 暗語は | `48px` |
| 120 | (vacía) | END | ＥＭＯ | ENＤ | Rótulo «END»: `ppocr_manga` y `ctc48` |
| 200 | 寄せとけば叹？ | 寄せとけば？ | 寄せとけばＯＫ？ | 寄せとけば吸？ | Nadie del todo; el `48px` mete un carácter chino |
| 240 | す | お | す | (vacía) | `48px` (un solo kana) |
| 301 | 刺繍入 | 刺緒人！ | 刺繍入り | 刺繍入" | `mocr25`; `ppocr_manga` falla |
| 301 | マ・ネングサ | マンネバサ | マンネングサ | マンネングサ | `mocr25`/`ctc48`; fallan los dos primeros |
| 301 | コウヤ、 | コウヤ | コウヤ！ | コウヤ | Igual de bien (solo puntuación) |
| 301 | ポ-千 | ポ-チ | ポーチ | ポ-干 | `ppocr_manga`/`mocr25` («ポーチ») |
| 301 | 向いか | にいか | 同いが | 匂いガ | Probablemente 匂いが: aciertan `48px`/`ctc48` a medias |
| 301 | まもるんの | もるっっ | またママの | (igual) | `48px` |

- La página 301 tiene texto pequeño y apretado alrededor de un dibujo. Allí todos los modelos fallan y se contradicen.
- Fuera de esas dos páginas (120 y 301), `ppocr_manga` solo cambia dos líneas: la 200, donde mejora, y la 240 (un kana suelto).
- En diálogo normal, con globos y texto impreso, lee lo mismo que el `48px`.
- En la prueba de 2 páginas (17 líneas) dio 17/17 iguales.

**PP-OCRv6 de serie.** Pierde los kana pequeños, que el ajuste a manga sí lee:

| `48px` | PP-OCRv6 de serie |
|---|---|
| たっぷり | たぷり |
| 言うじゃねーか | 言うじねか |
| 「俺の普通はこっちだ」 | 俺の普通はこちだ |

**NDLOCR-Lite.** Confunde los signos de sonorización: ぱい → ばい.

### Otros idiomas: 4 páginas de manhwa coreano y 4 de manga en español

Mismo método. En estas páginas el `48px` tarda más, porque hay más líneas por página.

| Idioma | Candidato | OCR s/página | ms/línea | Líneas con texto | Iguales al `48px` | Distintas | Parecido medio |
|---|---|---|---|---|---|---|---|
| Español | `48px` (referencia) | 5,41 | 195 | 107/111 | — | — | — |
| Español | **`ppocr_manga`** | **0,73** | 26 | 111/111 | 71 | 36 | 0,88 |
| Español | `ppv6` | 0,70 | 25 | 109/111 | 75 | 31 | 0,90 |
| Español | `mocr25` | 6,43 | 232 | 111/111 | 26 | 81 | 0,61 |
| Coreano | `48px` (referencia) | 1,57 | 137 | 42/46 | — | — | — |
| Coreano | `ppocr_manga` | 0,29 | 26 | 43/46 | **1** | 38 | 0,13 |
| Coreano | `ppv6` | 0,30 | 26 | 37/46 | 1 | 32 | 0,14 |
| Coreano | `mocr25` | 1,98 | 172 | 46/46 | 1 | 41 | 0,08 |

**Coreano.** Ni PP-OCRv6 ni manga-ocr tienen hangul en su diccionario y devuelven basura (듬뿍 싼다 → 号丛C). Con manhwa hay que seguir con el `48px`.

**Español.** Las diferencias son casi todas de detalle, y van en los dos sentidos:

- **Mejor `ppocr_manga`: las tildes.** El `48px` suele perderlas.

  | `48px` | `ppocr_manga` |
  |---|---|
  | PELICULA | PELÍCULA |
  | HE OIDO | HE OÍDO |
  | "PINGüINO | "PINGÜINO |
  | QUE ESTAS | QUE ESTÁS |
  | 0btuve | Obtuve |

- **Peor `ppocr_manga`: los signos de apertura.**
  - A veces se come el «¡» (¡ENTONCES → ENTONCES).
  - Mete algún carácter japonés en texto latino (¿Eh? → えEh?).
  - Lee basura en dibujos que el `48px` deja vacíos.

- El texto traducido no cambia en la práctica: el traductor entiende igual ambas versiones. Aun así, para manga que no está en japonés, `ppocr_manga` no aporta garantías: se entrenó solo con japonés.

**Colores.** La primera versión de `colores()` tomaba la media de todos los píxeles del texto, y en letra pequeña el antialiasing la aclaraba: daba gris (45–75) donde el `48px` da negro.

- **Efecto:** con los colores efectivos del render, 29 de 107 líneas en español salían distintas.
- **Arreglo:** ahora se queda con el cuartil de píxeles de texto más alejado del fondo.
- **Medida de nuevo** (1 repetición, mismas páginas): **0 de 146 líneas con colores distintos**, tanto los efectivos como el color de texto en bruto. El texto leído no cambia.

### De punta a punta en la app: 3 páginas renderizadas

- **Montaje:** la app real (`detectar_pagina` y `renderizar_pagina` con `fast_mode=False`) con una traducción fija, una vez con `MANGASCAN_OCR=48px` y otra con `ppocr_manga`, en el mismo contenedor limitado.
- **Burbujas:** las mismas 20 en los dos casos.
- **Texto:** cambian 3 burbujas, las mismas líneas de la tabla anterior (苦手→甘手, 暗譜→君語 y 寄せとけば叹？→寄せとけば？).
- **Colores:** el `48px` da texto casi negro (2–10) sin contorno; `ppocr_manga`, en su primera versión, gris oscuro (28–44) sobre fondo blanco (212–251).
- **Imágenes finales:** son **idénticas píxel a píxel** en las 3 páginas.
- **Tiempo de detección + OCR por página:**

  | Página | `48px` | `ppocr_manga` |
  |---|---|---|
  | 40 (incluye el calentamiento) | 27,5 s | 19,6 s |
  | 120 | 14,8 s | 10,7 s |
  | 200 | 14,9 s | 11,7 s |

  Ahí entra la detección con PyTorch y 2 CPU, que es igual en los dos casos.

## 4. Recomendación

- **Dejar `48px` por defecto.** No se encontró ningún OCR más rápido que lea exactamente lo mismo. Con OCR rápido y OpenVINO, el `48px` ya está en ~1,3 s de OCR por página con 2 hilos.
- **Ofrecer `MANGASCAN_OCR=ppocr_manga` como opción** para quien priorice velocidad con manga **solo en japonés**. Integrado en `src/ocr_ppocr.py`:
  - Ahorra ~1,2 s de OCR por página con 2 hilos (algo más de 6 minutos en un tomo de 330 páginas).
  - Lee igual el diálogo impreso.
  - Puede fallar más que el `48px` en texto diminuto o escrito a mano.
  - Los colores salen iguales en la práctica.
  - **No usarlo con manhwa coreano.**
- **No integrar el resto:**
  - `mocr25` es 6 veces más lento que PP-OCRv6 y no es mejor en conjunto.
  - `ctc48` es más lento que el `48px` actual.
  - `ndl` pierde calidad y tarda 36 s en arrancar.
  - El PP-OCRv6 de serie pierde los kana pequeños.

### Cómo se activa

```yaml
environment:
  - MANGASCAN_OCR=ppocr_manga
```

- **Descarga:** el primer arranque baja el modelo (21 MB) y el diccionario a `/config/models/ppocr` y comprueba su SHA-256. Para otra carpeta, `MANGASCAN_PPOCR_DIR`.
- **Hilos:** usa los de `MANGASCAN_OCR_HILOS`, si no los de `OMP_NUM_THREADS`, y si no 2.
- **Vuelta al `48px`:** si el modelo no se puede descargar o cargar, o falla en una página, el OCR de esa página es el `48px`, y se avisa en el log.

### Modo mixto (`ppocr_mixto`)

En una prueba con traducción real (46 páginas de un capítulo japonés), `ppocr_manga` fue un 16 % más rápido de punta a punta. Pero algunos de sus errores **cambiaban el sentido** de la frase:

| PP-OCR leyó | Era | Traducción que salió |
|---|---|---|
| THE装談 | THE猥談 | «la charla **de disfraz**» en vez de «obscena» |
| 優しS | 優しい | «amable y **sádico**» |
| 三人目ゃ / 私も夫ゃ | 三人目も / 私も夫も | cambia quién quiere qué |
| 遊妊 | 避妊 | — |

PP-OCR da la probabilidad de **cada carácter**, y en todos esos errores hay alguno dudoso: 0,31 (装), 0,19 (ゃ), 0,53 (S), 0,53 (遊). En cambio, donde PP-OCR acierta y el `48px` no, suele estar seguro: 7時 (0,99), みたいな (0,96), それじゃん (0,99).

`MANGASCAN_OCR=ppocr_mixto` aprovecha eso, línea a línea:

1. PP-OCR lee todas las líneas de la página.
2. El `48px` relee las líneas **dudosas** y decide (si las descarta, se descartan). Una línea es dudosa si:
   - tiene algún carácter con probabilidad < `MANGASCAN_OCR_MIXTO_UMBRAL` (0,9);
   - tiene coreano: PP-OCR manga lee el hangul a veces con seguridad pero mal (se come espacios);
   - su texto tiene menos de la mitad de caracteres que caben en el recorte (ancho/alto): PP-OCR se salta los glifos que no conoce sin bajar la probabilidad (앞에서… leído «…»).
3. El `48px` recibe en cada línea dudosa la dirección (horizontal o vertical) que le habría dado su grupo en la página entera, y el resultado sale en el mismo orden que con el `48px`.

**Medición** (NAS, contenedor desechable con 2 CPU, `tools/bench_ocr_mixto.py`; tiempo de OCR + agrupado, sin detección):

| Páginas | `48px` | `ppocr_mixto` | Burbujas idénticas |
|---|---|---|---|
| Japonés, 46 | 89,3 s | **30,5 s (−66 %)** | 191 de 220 |
| Español, 8 | 51,1 s | **40,1 s (−22 %)** | 18 de 27 |
| Coreano, 8 | 14,8 s | 18,2 s (+23 %) | 59 de 62 |

- **Japonés:** desaparecen todos los errores de la tabla de arriba, y también 発んでく (飛んでく), 人れて (入れて) y アこジ (アンジ) del `48px`. Las diferencias que quedan son de signos (⁉ / ！？, ７ / 7, ～ / 〜), alargamientos (アリーー / アリー) y ミュ / ミユ. Además lee bien それじゃん, それに… y みたいな, que el `48px` cortaba o leía mal.
- **Español:** lee mejor las tildes (PODRÍA, PELÍCULAS) y 3 globos que el `48px` se saltaba. PP-OCR a veces no emite el espacio entre dos palabras (VOLADOR" O → VOLADORO, QUE ESTO → QUEESTO), aunque le da algo de probabilidad en el hueco (0,11–0,46). Por eso, entre dos caracteres con alguno latino, se inserta un espacio si su probabilidad en el hueco es ≥ 0,1 (`UMBRAL_ESPACIO`). En 24 páginas arregla VOLADOR" O, QUE ESTO y NO ES sin cambiar nada más; el japonés sale idéntico.
- **Coreano:** casi todo pasa por el `48px`, así que no gana tiempo: se pierde ~0,4 s por página en leerlo antes con PP-OCR. Hay 3 diferencias menores (♯ / 井, un «뒷…» perdido y un espacio). Para manhwa coreano conviene seguir con `48px`.
- En la prueba, ~23 % de las líneas japonesas pasaron por el `48px`.

```yaml
environment:
  - MANGASCAN_OCR=ppocr_mixto
  # - MANGASCAN_OCR_MIXTO_UMBRAL=0.9   # más alto = más líneas al 48px
```

Usa el mismo modelo, carpeta e hilos que `ppocr_manga`. Si PP-OCR falla en una página, esa página la lee entera el `48px`.

**Coste del `48px` en modo mixto.** En el tomo de prueba de 24 páginas (12 en japonés y 12 en español), el `48px` relee 322 líneas en 34 lotes, y su encoder es ~80 % de ese tiempo. El relleno ya está recortado al margen exacto (el 65 % de las columnas codificadas son texto), y los ajustes de OpenVINO no ganan nada con 2 CPU. Lo que sí sobraba era trabajo repetido: una línea ilegible que el `48px` leía en bucle hacía repetir su lote entero en PyTorch (~11 s por tomo), aunque luego se descartaba. Ahora el *beam search* deja de leer las líneas que ya no pueden pasar el umbral de descarte (`MANGASCAN_OCR_CORTE`, activado), con el mismo resultado. El encoder INT8 iría 2,15 veces más rápido en las dudosas, pero cambia el 14 % de sus líneas, así que no se activa. Cifras y tabla en el README, sección «El `48px` en modo mixto».

## 5. Cómo reproducirlo

Modelos que espera `--modelos`, por carpeta:

| Carpeta | Origen |
|---|---|
| `ctc/` | [banned404/mit48pxctc-ocr-onnx](https://huggingface.co/banned404/mit48pxctc-ocr-onnx): `mit48pxctc_ocr.onnx` y `alphabet-all-v5.txt` |
| `ppv6m/` | [fumetodev/PP-OCRv6_small_rec_manga_ONNX](https://huggingface.co/fumetodev/PP-OCRv6_small_rec_manga_ONNX): `ppocr-rec-v6-small-manga.onnx`. Más el `inference.yml` de la fila siguiente, que trae el diccionario |
| `ppv6/` | [PaddlePaddle/PP-OCRv6_small_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx): `inference.onnx` e `inference.yml` |
| `ndl/` | Los tres `parseq-ndl-24x*-tiny-*.onnx` de [ndl-lab/ndlocr-lite](https://github.com/ndl-lab/ndlocr-lite), copia en [cimo001/ndl](https://huggingface.co/cimo001/ndl). Más `NDLmoji.yaml` (`src/config/` de ndlocr-lite) |
| `mocr25/` | [l0wgear/manga-ocr-2025-onnx](https://huggingface.co/l0wgear/manga-ocr-2025-onnx): `encoder_model.onnx`, `decoder_model.onnx` y `vocab.txt` |


```bash
# Modelos de los candidatos en una carpeta (ver la cabecera de tools/bench_ocr_alternativas.py)
python tools/bench_ocr_alternativas.py --imagenes PAGINAS/ --modelos MODELOS/ \
    --candidatos 48px,ppocr_manga,ppv6,ndl,mocr25,ctc48 --repeticiones 2 --salida salida/
python tools/bench_ocr_alternativas.py --resumir salida/resultados.json
```

- **Dónde correrlo:** en la imagen `mangascan-ai`, con `/config` montado para que la referencia use los modelos de la app.
- **Salida:** escribe `resultados.json`, `resumen.md` y `diferencias.tsv` (cada línea distinta, con su caja y los dos textos).
