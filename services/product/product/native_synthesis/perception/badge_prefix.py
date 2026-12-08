"""Pixel evidence for separating icon OCR noise from genuine badge numbers."""
import re
import cv2
import numpy as np
from ..core.color_lab import rgb_to_lab, delta_e_cie2000


def strip_surface_prefixes(lines, src_rgb, icon_boxes=()):
    """Strip corroborated noise; icon_boxes must be confirmed non-text assets.

    Raw circle/pad anchors and native badge backings do not establish ownership.
    """
    from ..core.units import _estimate_char_em
    if src_rgb is None:
        return
    lab = rgb_to_lab(src_rgb)
    height, width = src_rgb.shape[:2]
    def surface(box):
        x, y, w, h = box
        x0, y0 = max(0, int(x)), max(0, int(y))
        crop = src_rgb[y0:min(height, int(y + h)), x0:min(width, int(x + w))]
        if not crop.size:
            return None
        # Dominant quantized colour rejects dark/white glyphs occupying a minority.
        pixels = crop.reshape(-1, 3)
        colors, counts = np.unique(pixels // 16, axis=0, return_counts=True)
        rgb = np.median(pixels[np.all(pixels // 16 == colors[counts.argmax()], axis=1)], axis=0)
        return rgb, rgb_to_lab(rgb)
    def different(a, b):
        sa, sb = surface(a), surface(b)
        return sa is not None and sb is not None and np.ptp(sa[0]) > 50 and float(delta_e_cie2000(sa[1], sb[1])) > 18
    for line in lines:
        text = line.text.strip()
        x, y, w, h = line.clean_bbox
        match = re.match(r'^([0-9A-Za-z]{1,2})\s*(?=[\u4e00-\u9fff])', text)
        # An ASCII acronym can follow a numeric badge prefix.
        if match is None:
            match = re.match(r'^(\d{1,2})(?=[A-Za-z][A-Za-z\u4e00-\u9fff])', text)
        if match and len(text[match.end():]) >= 3:
            split = min(w * .35, w * _estimate_char_em(match.group()) / _estimate_char_em(text))
            prefix = [x, y, max(1, min(split, .35 * h)), h]
            body = [x + split + .3 * h, y, max(1, w - split - .3 * h), h]
            owns_prefix = any(
                min(x + split, b[0] + b[2]) - max(x, b[0]) >= .3 * split
                and min(y + h, b[1] + b[3]) - max(y, b[1]) >= .5 * h for b in icon_boxes)
            token = match.group(1)
            implausible_digits = False
            if token.isdigit() and len(token) == 2 and int(token) >= 20 and split <= 1.15 * h:
                # Tiny graphic cores have multiple contrasting strokes; a plain
                # coloured badge background is not evidence of hallucinated text.
                crop = lab[max(0, int(y)):min(height, int(y+h)), max(0, int(x)):min(width, int(x+split))]
                background = surface(prefix)
                if crop.size and background is not None:
                    strokes = (delta_e_cie2000(crop, background[1]) >= 18).astype(np.uint8)
                    _, _, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
                    # Two isolated components can simply be two genuine digits.
                    implausible_digits = sum(area >= max(2, .005 * h * h) for area in stats[1:, 4]) >= 3
            corroborated = owns_prefix or line.suspect_icon_ocr or implausible_digits
            if corroborated and different(prefix, body):
                # Find the surface transition rather than retaining the badge padding.
                bg = surface(body)[1]
                cols = np.median(lab[int(y):int(y+h), int(x):int(x+w)], axis=0)
                hits = np.where(delta_e_cie2000(cols, bg) < 12)[0]
                hits = hits[hits >= max(1, int(split * .6))]
                advance = float(hits[0]) if len(hits) else split
                line.text = text[match.end():].strip()
                line.clean_bbox = [x + advance, y, w - advance, h]
                line.stripped_prefix = True
        elif re.fullmatch(r'[0-9A-Za-z]{1,2}', text):
            owned = any(b[0] <= x + w/2 <= b[0]+b[2] and b[1] <= y+h/2 <= b[1]+b[3] for b in icon_boxes)
            siblings = [v for v in lines if v is not line and re.search(r'[\u4e00-\u9fff]', v.text) and 0 <= v.clean_bbox[0] - x - w <= 2*h and abs(v.clean_bbox[1] - y) <= .65*h]
            if owned and any(different(line.clean_bbox, v.clean_bbox) for v in siblings):
                line.suspect_icon_ocr = True
