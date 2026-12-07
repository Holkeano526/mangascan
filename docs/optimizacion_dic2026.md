# Optimización del OCR y de la tubería (diciembre de 2026)

Resumen de la optimización de MangaScan AI entre el 5 y el 7 de diciembre de 2026: qué se cambió, cuánto ganó cada cambio, qué se descartó y con qué configuración corre el NAS. El detalle técnico de cada módulo está en el [README](../README.md#-rendimiento). La comparación de modelos de OCR está en [investigacion_ocr.md](investigacion_ocr.md).

## Resultado

Las cifras son del tomo de prueba, en el NAS (i5-1135G7, iGPU Iris Xe), con traducción simulada. Los PR se fusionaron en este orden: #6–#13 en las rondas 1 y 2, #14 y #15 para el modo mixto, y #16–#19 en la ronda 3.

| Estado | CPU del contenedor | s/página | CPU·s/página | Solo OCR |
|---|---|---|---|---|
| Inicio (antes de #6, OCR `48px` en PyTorch) | 4 | 14,2 | 41,6 | ~10,0 s |
| Rondas 1 y 2 (#6–#13), OCR `48px` | 2 | 11,9 | 19,4 | 6,1 s |
| Modo mixto (#14, #15) | 2 | 11,4 | 17,5 | 4,2 s |
| Ronda 3 (#16, #18, #19), suma de las medidas de cada PR | 2 | ~10,0 | ~15,0 | ~3,7 s |
| + inpainting por bloques (#17), suma de medidas | 2 | ~9,1 | ~14,0 | ~3,7 s |

Frente al inicio, cada página tarda **~30 % menos** y gasta **~64 % menos CPU**, con la mitad de núcleos. Con 4 CPU el NAS llegaba a 91–98 °C; con 2 ya no. Las dos últimas filas suman las ganancias que cada PR midió por separado contra `main`: el conjunto no se midió en una sola corrida con traducción simulada.

**Tomo de prueba.** Son 24 páginas:
- 12 de manga japonés (`f4b9ac0e`, págs. 4-15, 2059×2880).
- 12 de manga en español (`97664ad6`, págs. 4-15, 1280×1854).

Se mide con `tools/bench_tomo.py`.

### Con traducción real (DeepSeek)

Las cifras son de *Kobonnou de Yasashii Papa*, primeras 46 páginas, con traducción real:

| Configuración | Tiempo | Notas |
|---|---|---|
| OCR `48px` (antes del modo mixto) | 274 s | 5,96 s/página |
| `ppocr_mixto` | 211 s | −23 %; 199 de 220 burbujas idénticas al `48px` |
| Ronda 3, `MANGASCAN_ADELANTO=3` | 208–222 s | El OCR da el mismo texto que la fila anterior en las 221 burbujas |
| Ronda 3, `MANGASCAN_ADELANTO=6` | 179–224 s | La espera a DeepSeek baja de 12–20 s a 0–1 s |

En traducción real la ronda 3 casi no se nota. **La temperatura del NAS manda.** Cada corrida de 3–4 minutos sube la CPU a 86–90 °C, y entonces el mismo trabajo tarda un 25–30 % más:
- Detector e inpainting en la iGPU: 1,08 → 1,35 s/página.
- Lotes del OCR: 0,51 → 0,76 s.

Esa variación entre corridas es mayor que las ganancias de la ronda 3, que redujo sobre todo el uso de CPU. Para comparar dos traducciones reales hay que empezarlas a la misma temperatura y alternarlas.

En traducción real la etapa más pesada es la iGPU, con unos 2,2 s por página entre detector e inpainting. Por eso se activó el inpainting por bloques.

## Qué se cambió

| PR | Cambio | Ganancia | ¿Mismo resultado? |
|---|---|---|---|
| #6 | OCR `48px` con OpenVINO (CPU o iGPU), con vuelta a PyTorch | OCR ~2× | Sí (texto y color en todas las líneas) |
| #7 | OCR `48px` en CPU: lotes y beam search sin trabajo repetido | | Sí |
| #8 | `MANGASCAN_OCR` para elegir el modelo de OCR y comparativa | — | — |
| #9 | Decodificación: menos relleno en el encoder | | Sí (bit a bit) |
| #10 | Investigación de OCR alternativos; `ppocr_manga` | | No (opcional) |
| #11 | Etapa de OCR: parches alrededor de las redes (colores, agrupado) | | Sí |
| #12 | Recursos: hilos automáticos, OCR en serie con menos de 6 CPU, 2 CPU en el NAS | −58 % CPU·s | Sí |
| #13 | OpenVINO `share_inputs`; INT8 opcional | | Sí (INT8 no, apagado) |
| #14 | **Modo mixto** `ppocr_mixto`: PP-OCR en todas las líneas, el `48px` relee las dudosas | OCR −66 % en japonés | Casi (90 % burbujas idénticas; ver abajo) |
| #15 | PP-OCR recupera los espacios perdidos en texto latino («VOLADOR O») | — | Arreglo |
| #16 | El `48px` deja de leer las líneas que ya no pueden pasar el umbral de descarte | 11,42 → 10,60 s/pág | Sí (354/354 burbujas) |
| #17 | Inpainting por bloques: globos lisos rellenados de color, modelo solo donde hace falta | 10,72 → 9,77 s/pág; iGPU −64 % | No: cambia < 0,25 % de los píxeles |
| #18 | Refinado de máscara: filtro bilateral solo en los recortes, shapely vectorizado | Refinado 0,67 → 0,24 s/pág | Sí (máscara bit a bit) |
| #19 | Render del texto con fuentes y medidas en caché | Render del texto 0,52 → 0,16 s/pág | Sí (píxel a píxel) |

### Por qué el modo mixto

PP-OCRv6 ajustado a manga es mucho más rápido que el `48px`, pero solo comete errores que cambian el sentido (装談 por 猥談, 優しS, ゃ suelta, 遊妊). El modo mixto conserva su lectura solo cuando está seguro. El `48px` relee la línea en cualquiera de estos casos:
- algún carácter tiene probabilidad menor que 0,9 (`MANGASCAN_OCR_MIXTO_UMBRAL`);
- la línea es coreana;
- el texto es demasiado corto para el ancho de la línea.

Resultados frente al `48px` solo, midiendo OCR y agrupado:

| Idioma | `48px` | Mixto | Burbujas idénticas |
|---|---|---|---|
| Japonés, 46 págs | 89,3 s | 30,5 s (−66 %) | 191/220 |
| Español, 8 págs | 51,1 s | 40,1 s (−22 %) | 18/27 |
| Coreano, 8 págs | 14,8 s | 18,2 s (+23 %) | 59/62 |

En coreano es más lento porque casi todo va al `48px`. En español mejoran las tildes y aparecen globos que el `48px` se saltaba.

## Qué se descartó

| Idea | Por qué no |
|---|---|
| PP-OCR solo (`ppocr_manga`) | Errores que cambian el sentido. Sigue disponible como opción. |
| Encoder del `48px` en INT8 | 2,15× más rápido en las líneas dudosas, pero cambia el 14 % de su texto. Se queda como opción (`MANGASCAN_OCR_MODELOS`). |
| Menos haces o greedy en el beam search | Cambia texto. Opciones apagadas: `MANGASCAN_OCR_HACES`, `MANGASCAN_OCR_GREEDY`. |
| Filtro bilateral del detector tras reducir la página | −1,5 s por página grande, pero cambia ~7 % de las burbujas. Opción apagada: `MANGASCAN_DET_BILATERAL=reducido`. |
| Saltar el CRF del refinado de máscara | Cambia la máscara. Lo que queda del CRF es ~1 % del total. |
| Reescribir en Rust | Solo ~7 % del tiempo activo está en código Python; el resto es nativo (OpenVINO, OpenCV, freetype). El techo de ganancia era ~5 %. Los ports de manga-image-translator a Rust revisados no servían: uno no tiene licencia, está casi parado y no usa OpenVINO; el otro no soporta GPU de Intel. |
| 4 CPU | Más rápido, pero el NAS llegaba a 91–98 °C. |

## Perfil de CPU (py-spy, modo mixto, antes de la ronda 3)

| Parte | % del tiempo activo |
|---|---|
| Encoder del `48px` | 33 % |
| PP-OCR | ~10 % |
| Detección | ~10 % |
| Refinado de máscara (CRF y filtro bilateral) | ~9 % |
| Render Pillow | ~8,5 % |
| Decoder del `48px` | ~6 % |
| Inpainting (lado CPU) | ~2 % |
| Código Python | ~7 % |

La ronda 3 atacó las cuatro partes más grandes que se podían reducir sin cambiar el resultado.

## Configuración del NAS en producción

En la receta de Compose de OMV:

```yaml
    cpus: "2.0"
    mem_limit: 6g
    environment:
      - OMP_NUM_THREADS=2
      - MKL_NUM_THREADS=2
      - MANGASCAN_DETECTOR=auto            # detector e inpainting en la iGPU
      - MANGASCAN_SOLAPAR_OCR=0            # con 2 CPU, el OCR en serie es igual de rápido
      - MANGASCAN_OCR=ppocr_mixto          # #14
      - MANGASCAN_INPAINT_BLOQUES=1        # #17
      - MANGASCAN_ADELANTO=6               # 6 traducciones de DeepSeek en curso
```

Las optimizaciones sin pérdida vienen activadas por defecto y no hace falta tocarlas:
- `MANGASCAN_OCR_CORTE`
- `MANGASCAN_MASCARA_RAPIDA`
- `MANGASCAN_RENDER_RAPIDO`
- `MANGASCAN_ETAPA_RAPIDA`
- `MANGASCAN_OCR_RAPIDO`

El pico de memoria ronda 5,4–6 GB. Con `MANGASCAN_ADELANTO=6` aún no se ha medido en un tomo grande. Si se acerca al límite, bajar a 4–5.

## Cómo se midió

- **Solo en el NAS**, nunca en un PC:
  - En contenedores desechables `bench-*` con la imagen de producción y los mismos límites (2 CPU, 6 GB).
  - Con el código montado de cada rama.
- **Una prueba cada vez:**
  - Un candado compartido (`flock /tmp/mangascan-bench.lock`) evita que dos mediciones coincidan.
  - Antes de cada corrida se espera a que la app no tenga trabajos (`/api/jobs` vacío) y a que la CPU baje de 80 °C.
- **Corridas alternadas:** varias de `main` y de la rama, intercaladas, y se compara la media.
- **Calidad:**
  - Texto de cada burbuja.
  - Con `bench_tomo.py --guardar-render` y `tools/comparar_render.py`, páginas finales píxel a píxel.
- **Resultados:** se guardan en `/datos/appdata/mangascan/data/benchmarks/` del NAS.

## Ideas pendientes

- **Detector en la iGPU**, la etapa más pesada en traducción real (~1,1 s/página).
  - Ajustar el tamaño de detección.
  - Probar el detector `ctd` o el detector *mobile* de PP-OCRv5. Este último es arriesgado.
- **MI-GAN** como modelo de inpainting más ligero para los bloques que no son lisos.
- **Calor:** mejor refrigeración del NAS daría más que cualquier cambio de código.
