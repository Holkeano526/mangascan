"""
Render del texto traducido (renderer manga2eng_pillow de MIT) más rápido y con la
MISMA imagen de salida, píxel a píxel.

Es una copia de `render_textblock_list_eng` de
manga_translator/rendering/text_render_pillow_eng.py con estos cambios, ninguno
de los cuales cambia un píxel:

1. Fuentes en caché por (ruta, tamaño). El original abría la fuente (un .ttc de
   37 MB) una o dos veces por burbuja y medía cada palabra con la caché de glifos
   de FreeType vacía.
2. Medidas de texto (`getbbox`, `getlength`) en caché por fuente y texto: la
   partición en líneas mide cada palabra dos veces y vuelve a medirla después.
3. La máscara del borde blanco se calcula con `any` en vez de sumar los 4 canales
   en int64, y se dilata solo el recuadro donde hay texto (la capa lleva un margen
   vacío de 4 veces el tamaño de letra por lado; fuera de ese recuadro la
   dilatación da cero igualmente).
4. Sin copias de la página entera: el original pasaba la página de numpy a PIL y
   vuelta cuatro veces. Aquí se trabaja sobre el array y cada capa de texto se
   pega con Pillow sobre el recorte que ocupa (la mezcla alfa de `paste` es píxel
   a píxel, así que el resultado es el mismo), y solo la parte de la capa con
   alfa > 0 (pegar alfa 0 no cambia nada).

Desactivable con MANGASCAN_RENDER_RAPIDO=0 (vuelve al original de MIT).
"""
from __future__ import annotations

import functools
import logging
import os
from collections import OrderedDict
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

ORIGINAL = None  # render_textblock_list_eng de MIT, guardado al aplicar el parche
_aplicado = False

# Tamaños de fuente distintos que se guardan abiertos (en el tomo de prueba salen
# 78). Cada uno es una cara de FreeType: ~0,3 MB de memoria propia más ~4,5 MB de
# RSS de archivo, porque FreeType mapea el .ttc con mmap en cada cara; esas páginas
# son las mismas del archivo para todas (caché de páginas compartida, como mucho
# los 37 MB del archivo), así que el RSS sube más de lo que de verdad se gasta.
# Medido en el NAS: 64 -> 0,225 s/página, 128 -> 0,167 s/página.
_MAX_FUENTES = 128
# Textos medidos por fuente (palabras y líneas candidatas). Son tuplas pequeñas.
_MAX_MEDIDAS = 4096


class FuenteMedidas(ImageFont.FreeTypeFont):
    """FreeTypeFont idéntica a la de ImageFont.truetype que recuerda las medidas.

    `getbbox` y `getlength` son funciones puras del texto y los parámetros (la
    fuente no tiene estado que las cambie), así que guardarlas no altera nada.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._bbox: OrderedDict = OrderedDict()
        self._largo: OrderedDict = OrderedDict()

    @staticmethod
    def _recordar(cache: OrderedDict, clave, calcular):
        try:
            v = cache[clave]
            cache.move_to_end(clave)
            return v
        except KeyError:
            pass
        except TypeError:  # parámetros no hashables (p. ej. features=[...])
            return calcular()
        v = calcular()
        cache[clave] = v
        if len(cache) > _MAX_MEDIDAS:
            cache.popitem(last=False)
        return v

    def getbbox(self, text, *a, **k):
        clave = (text, a, tuple(sorted(k.items())))
        return self._recordar(self._bbox, clave, lambda: super(FuenteMedidas, self).getbbox(text, *a, **k))

    def getlength(self, text, *a, **k):
        clave = (text, a, tuple(sorted(k.items())))
        return self._recordar(self._largo, clave, lambda: super(FuenteMedidas, self).getlength(text, *a, **k))


@functools.lru_cache(maxsize=_MAX_FUENTES)
def fuente(font_path: str, size: int) -> FuenteMedidas:
    """Equivale a ImageFont.truetype(font_path, size) (mismos índice, codificación
    y motor de maquetación por defecto), pero abierta una sola vez."""
    return FuenteMedidas(font_path, size)


def vaciar_caches() -> None:
    fuente.cache_clear()


def merge_seg_eng(text: str, font, bbox_width, size_ratio=1.2, seg_eng=None) -> List[str]:
    """Igual que text_render_pillow_eng.merge_seg_eng (mide con la caché de la fuente)."""
    grouped = seg_eng(text)
    lines = []
    current_line = ''
    text_max_width = max([font.getbbox(word)[2] - font.getbbox(word)[0] for word in grouped])
    max_width = max(bbox_width, text_max_width) * size_ratio
    for word in grouped:
        test_line = f"{current_line} {word}" if current_line else word
        bbox = font.getbbox(test_line)
        width = bbox[2] - bbox[0]
        if width <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    return lines


@functools.lru_cache(maxsize=64)
def _kernel_elipse(width: int):
    import cv2
    k = 2 * width + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def mascara_borde(capa: Image.Image, sw: int) -> np.ndarray:
    """Igual que widen_mask_opencv_round(np.array(capa).sum(axis=-1) > 0, sw).

    `sum > 0` sobre uint8 es `any`. La dilatación con una elipse de radio sw solo
    puede encender píxeles a distancia <= sw de uno encendido, así que basta con
    dilatar el recuadro del texto ampliado sw por lado (recortado a la capa); el
    resto de la capa queda a cero igual que en el original.
    """
    import cv2
    a = np.asarray(capa)
    mask = a.any(axis=-1) if a.ndim == 3 else a > 0
    out = np.zeros(mask.shape, dtype=bool)
    filas = np.flatnonzero(mask.any(axis=1))
    if filas.size == 0:
        return out
    cols = np.flatnonzero(mask.any(axis=0))
    h, w = mask.shape
    y0, y1 = max(0, int(filas[0]) - sw), min(h, int(filas[-1]) + 1 + sw)
    x0, x1 = max(0, int(cols[0]) - sw), min(w, int(cols[-1]) + 1 + sw)
    roi = np.ascontiguousarray(mask[y0:y1, x0:x1]).astype(np.uint8)
    out[y0:y1, x0:x1] = cv2.dilate(roi, iterations=1, kernel=_kernel_elipse(sw)).astype(bool)
    return out


def pegar_capa(img_array: np.ndarray, capa: Image.Image, x: int, y: int) -> None:
    """Igual que Image.fromarray(img_array).paste(capa, (x, y), mask=capa), en sitio.

    Pega solo la parte de la capa con alfa > 0 sobre el recorte de la página que
    ocupa. `paste` con máscara mezcla cada píxel por separado y con alfa 0 deja el
    destino como estaba, así que el resultado es el mismo que pegar la capa
    entera sobre la página entera.
    """
    caja = capa.getchannel("A").getbbox() if capa.mode == "RGBA" else capa.getbbox()
    if not caja:
        return
    cx0, cy0, cx1, cy1 = caja
    H, W = img_array.shape[:2]
    x0, y0 = max(0, x + cx0), max(0, y + cy0)
    x1, y1 = min(W, x + cx1), min(H, y + cy1)
    if x1 <= x0 or y1 <= y0:
        return
    trozo = capa.crop(caja)
    destino = Image.fromarray(img_array[y0:y1, x0:x1])
    destino.paste(trozo, (x + cx0 - x0, y + cy0 - y0), mask=trozo)
    img_array[y0:y1, x0:x1] = np.asarray(destino)


def render_textblock_list_eng(
    font_path: str,
    img: np.ndarray,
    text_regions,
    font_color=(0, 0, 0),
    stroke_color=(255, 255, 255),
    ballonarea_thresh: float = 2.0,
    downscale_constraint: float = 0.7,
    original_img: np.ndarray = None,
    max_font_size: int = 300,
    bounds_padding: int = 3
) -> np.ndarray:
    """Misma firma y misma salida que text_render_pillow_eng.render_textblock_list_eng."""
    import cv2
    from manga_translator.rendering import text_render_pillow_eng as tr

    seg_eng = tr.seg_eng
    extract_ballon_region = tr.extract_ballon_region

    def calculate_font_values(font, words, delimiter=' '):
        sw = max(font.size // 4, 1)
        line_height = font.getmetrics()[0] - font.getmetrics()[1]
        delimiter_len = int(font.getlength(delimiter))
        word_lengths = [int(font.getlength(w)) for w in words]
        base_length = max(word_lengths, default=-1)
        return sw, line_height, delimiter_len, base_length, word_lengths

    # Initialize enlarge ratios
    for region in text_regions:
        if not hasattr(region, 'enlarge_ratio'):
            region.enlarge_ratio = min(max(region.xywh[2] / region.xywh[3], region.xywh[3] / region.xywh[2]) * 1.5, 3)
        if not hasattr(region, 'enlarged_xyxy'):
            region.enlarged_xyxy = region.xyxy.copy()
            w_diff, h_diff = ((region.xywh[2:] * region.enlarge_ratio - region.xywh[2:]) // 2).astype(int)
            region.enlarged_xyxy[[0,2]] += [-w_diff, w_diff]
            region.enlarged_xyxy[[1,3]] += [-h_diff, h_diff]

    bboxes, rotated_text_layers, sws = [], [], []
    x, y = img.shape[1], img.shape[0]

    for region in text_regions:
        font_size = min(region.font_size, max_font_size)
        ballon_mask, xyxy = extract_ballon_region(original_img, region.xywh, enlarge_ratio=getattr(region, 'enlarge_ratio', 1))
        if isinstance(xyxy, tuple):
            xyxy = list(xyxy)
        font = fuente(font_path, font_size)
        words = merge_seg_eng(region.translation, font, region.xywh[2], seg_eng=seg_eng)
        if not words:
            continue

        sw, line_height, delimiter_len, base_length, word_lengths = calculate_font_values(font, words)
        ballon_area = (ballon_mask > 0).sum()
        rx, ry = 0, 0

        region.angle = -region.angle
        if abs(region.angle) > 3:
            angle_rad = np.deg2rad(region.angle % 360)
            sin_a, cos_a = np.sin(angle_rad), np.cos(angle_rad)
            ballon_mask = np.array(Image.fromarray(ballon_mask).rotate(region.angle, expand=True))

            if 0 < region.angle <= 90:
                ry = abs(ballon_mask.shape[1] * sin_a)
            elif 90 < region.angle <= 180:
                rx, ry = abs(ballon_mask.shape[1] * cos_a), ballon_mask.shape[0]
            elif 180 < region.angle <= 270:
                rx, ry = ballon_mask.shape[1], abs(ballon_mask.shape[0] * cos_a)
            else:
                rx = abs(ballon_mask.shape[0] * sin_a)

        # Resize if needed
        line_width = sum(word_lengths) + delimiter_len * max(0, len(word_lengths) - 1)
        region_area = line_width * line_height
        area_ratio = ballon_area / max(region_area, 1)

        if area_ratio < ballonarea_thresh:
            resize_ratio = min(np.sqrt(ballonarea_thresh / area_ratio), (1/downscale_constraint)**2)
            rx *= resize_ratio
            ry *= resize_ratio
            ballon_mask = cv2.resize(ballon_mask, None, fx=resize_ratio, fy=resize_ratio)

        # Calculate font size multiplier
        region_x, region_y, region_w, region_h = cv2.boundingRect(cv2.findNonZero(ballon_mask))
        if word_lengths:
            longest_word_idx = max(range(len(word_lengths)), key=lambda i: word_lengths[i])
            base_length_word = words[longest_word_idx]
            if base_length_word:
                lines_needed = len(region.translation) / max(len(base_length_word), 1)
                lines_available = max(1, abs(xyxy[3] - xyxy[1]) // line_height + 1)
                font_size_multiplier = max(min(region_w / (base_length + 2*sw), lines_available / lines_needed), downscale_constraint)

                if font_size_multiplier < 1:
                    font_size = int(font_size * font_size_multiplier)
                    font = fuente(font_path, font_size)
                    words = merge_seg_eng(region.translation, font, region.xywh[2], seg_eng=seg_eng)
                    sw, line_height, delimiter_len, base_length, word_lengths = calculate_font_values(font, words)

        # Create text layer
        bbox_center_x, bbox_center_y = (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2
        words_text = '\n'.join(words)
        line_spacing_px = int(font.size * 0.01)
        padding = (font.size + sw) * 4

        # Create temporary layer to measure text size
        temp_img = Image.new('RGBA', (1, 1))
        temp_draw = ImageDraw.Draw(temp_img)
        text_bbox = temp_draw.multiline_textbbox((0, 0), words_text, font=font, spacing=line_spacing_px, align="center")
        text_width = text_bbox[2] - text_bbox[0] + padding
        text_height = text_bbox[3] - text_bbox[1] + padding

        text_layer = Image.new('RGBA', (int(text_width), int(text_height)), (0, 0, 0, 0))
        draw_text = ImageDraw.Draw(text_layer)
        draw_text.multiline_text(
            (text_width // 2, text_height // 2), words_text, font=font,
            fill=font_color, align="center", spacing=line_spacing_px, anchor="mm"
        )

        tx1, ty1, tx2, ty2 = draw_text.textbbox(
            (text_width // 2, text_height // 2), words_text, font=font,
            align="center", spacing=line_spacing_px, anchor="mm"
        )

        rotated_text_layer = text_layer.rotate(region.angle, expand=True, fillcolor=(0, 0, 0, 0))
        rotated_width, rotated_height = rotated_text_layer.size

        # Calculate paste position with bounds checking
        paste_x = bbox_center_x - rotated_width / 2
        paste_y = bbox_center_y - rotated_height / 2

        paste_x = max(bounds_padding - tx1, min(paste_x, x - bounds_padding - tx2))
        paste_y = max(bounds_padding - ty1, min(paste_y, y - bounds_padding - ty2))

        paste_x, paste_y = int(paste_x), int(paste_y)
        bboxes.append([
            [paste_x, paste_y, paste_x + rotated_width, paste_y + rotated_height],
            [paste_x + tx1 - bounds_padding, paste_y + ty1 - bounds_padding,
             paste_x + tx2 + bounds_padding, paste_y + ty2 + bounds_padding]
        ])
        rotated_text_layers.append(rotated_text_layer)
        sws.append(sw)

    # Resolve collisions
    new_bboxes = tr.solve_collisions_spiral_xyxy((x, y), [b[1] for b in bboxes])
    for i, new_bbox in enumerate(new_bboxes):
        offset = [new_bbox[j] - bboxes[i][1][j] for j in range(4)]
        for j in range(4):
            bboxes[i][0][j] += int(offset[j])

    # Apply strokes and paste text
    if img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3:
        img_array = img.copy()  # = np.array(Image.fromarray(img).convert("RGB"))
    else:
        img_array = np.array(Image.fromarray(img).convert("RGB"))

    for rotated_layer, bbox, sw in zip(rotated_text_layers, bboxes, sws):
        paste_x, paste_y = bbox[0][:2]

        # Create stroke mask
        text_mask = mascara_borde(rotated_layer, sw)

        # Clip mask to image bounds
        mask_h, mask_w = text_mask.shape
        y1, y2 = max(0, paste_y), min(y, paste_y + mask_h)
        x1, x2 = max(0, paste_x), min(x, paste_x + mask_w)

        if y2 > y1 and x2 > x1:
            mask_y1 = max(0, -paste_y)
            mask_y2 = mask_y1 + (y2 - y1)
            mask_x1 = max(0, -paste_x)
            mask_x2 = mask_x1 + (x2 - x1)

            img_array[y1:y2, x1:x2][text_mask[mask_y1:mask_y2, mask_x1:mask_x2], :3] = stroke_color

    for layer, bbox in zip(rotated_text_layers, bboxes):
        pegar_capa(img_array, layer, bbox[0][0], bbox[0][1])

    return img_array


def activado() -> bool:
    return os.environ.get("MANGASCAN_RENDER_RAPIDO", "1").strip().lower() not in ("0", "no", "false", "off")


def aplicar() -> None:
    """Sustituye el renderer manga2eng_pillow por esta copia. Idempotente; si la
    librería cambió o está desactivado, no toca nada."""
    global _aplicado, ORIGINAL
    if _aplicado:
        return
    if not activado():
        logger.info("Render de texto rápido desactivado (MANGASCAN_RENDER_RAPIDO=0)")
        return
    try:
        import manga_translator.rendering as rendering
        from manga_translator.rendering import text_render_pillow_eng as tr
        for nombre in ("seg_eng", "extract_ballon_region", "solve_collisions_spiral_xyxy", "render_textblock_list_eng"):
            if not hasattr(tr, nombre):
                raise AttributeError(f"{nombre} no existe")
        if not hasattr(rendering, "render_textblock_list_eng_pillow"):
            raise AttributeError("render_textblock_list_eng_pillow no existe")
        ORIGINAL = tr.render_textblock_list_eng
        tr.render_textblock_list_eng = render_textblock_list_eng
        rendering.render_textblock_list_eng_pillow = render_textblock_list_eng
        _aplicado = True
        logger.info("Optimizaciones MIT: render de texto con fuentes y medidas en caché")
    except Exception as e:
        logger.warning(f"Render de texto rápido no aplicado ({e}); se usa el original")
