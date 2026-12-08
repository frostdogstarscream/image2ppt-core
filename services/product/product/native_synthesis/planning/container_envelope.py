"""Keep measured child ink inside its parent and reject empty invented surfaces."""
import numpy as np
from ..core.color_lab import rgb_to_lab, delta_e_cie2000


def enforce_envelopes(bp, ocr, width, height, locked_fields=None):
    scale = min(width, height) / 1080
    for shape in bp.shapes:
        if shape.role not in ('card', 'subcard', 'dropdown_box', 'outer_group_frame') or 'bbox' in (locked_fields or {}).get(shape.id, ()):
            continue
        x, y, w, h = shape.bbox
        boxes = [(ocr[i].get("clean_bbox", ocr[i].get("bbox")) if isinstance(ocr[i], dict) else ocr[i].clean_bbox) for text in bp.text_blocks if text.parent_id == shape.id for i in text.ocr_ids if i in ocr]
        boxes = [b for b in boxes if y - b[3] <= b[1] <= y + h and b[0] < x + w and b[0] + b[2] > x]
        if not boxes:
            continue
        child_left = min(b[0] for b in boxes)
        child_right = max(b[0] + b[2] for b in boxes)
        child_width = max(1, child_right - child_left)
        overlap = max(0, min(x + w, child_right) - max(x, child_left))
        if w < 90 * scale and w <= 1.8 * h:
            continue
        if not (overlap / child_width >= .35 or (overlap / max(1, w) >= .65 and w >= .40 * child_width)):
            continue
        pad = min(12 * min(width, height) / 1080, np.median([b[3] for b in boxes]) * .5)
        left = max(0, min(x, min(b[0] for b in boxes) - pad))
        right = min(width, max(x + w, max(b[0] + b[2] for b in boxes) + pad))
        if right - left > 2.1 * w:
            continue
        shape.bbox = [left, y, right - left, h]


def is_empty_container(shape, bp, src_lab=None):
    parent = next((s for s in bp.shapes if s.id == shape.parent_id), None)
    if parent is None or shape.role not in ('card', 'subcard', 'outer_group_frame'):
        return False
    if any(v.parent_id == shape.id for v in [*bp.text_blocks, *bp.visual_assets, *bp.shapes]):
        return False
    x, y, w, h = shape.bbox
    scale = min(src_lab.shape[:2]) / 1080 if src_lab is not None else 1.0
    if max(w, h) / max(1, min(w, h)) >= 5 or max(w, h) <= 36 * scale or min(w, h) <= 24 * scale:
        return False
    if any(x <= t.bbox[0] + t.bbox[2] / 2 <= x + w and y <= t.bbox[1] + t.bbox[3] / 2 <= y + h for t in [*bp.text_blocks, *bp.visual_assets]):
        return False
    if shape.fill_mode == 'none' or not shape.fill_color or not parent.fill_color:
        return False
    try:
        colors = np.array([list(bytes.fromhex(c.lstrip('#'))) for c in (shape.fill_color, parent.fill_color)], dtype=np.uint8)
        lab = rgb_to_lab(colors)
        if src_lab is not None:
            # Source evidence takes precedence over a VLM's invented weak stroke.
            if _visible_border(shape.bbox, src_lab, scale):
                return False
        elif shape.stroke_color and shape.stroke_width_pt > 0:
            stroke = rgb_to_lab(np.array(list(bytes.fromhex(shape.stroke_color.lstrip('#'))), dtype=np.uint8))
            if float(delta_e_cie2000(stroke, lab[1])) >= 8:
                return False
        return float(delta_e_cie2000(lab[0], lab[1])) < 8
    except ValueError:
        return False


def _visible_border(box, src_lab, scale):
    """Measure a narrow border against both its interior and local exterior."""
    x, y, w, h = box
    height, width = src_lab.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(width, int(x + w)), min(height, int(y + h))
    band = max(1, round(3 * scale))
    crop = src_lab[y0:y1, x0:x1]
    if min(crop.shape[:2]) <= 2 * band:
        return True  # Insufficient pixel evidence is not a deletion license.
    ring = np.ones(crop.shape[:2], dtype=bool)
    ring[band:-band, band:-band] = False
    interior = np.median(crop[~ring], axis=0)
    exterior = src_lab[max(0, y0-band):min(height, y1+band), max(0, x0-band):min(width, x1+band)]
    outside = np.ones(exterior.shape[:2], dtype=bool)
    top, left = y0 - max(0, y0-band), x0 - max(0, x0-band)
    outside[top:top+y1-y0, left:left+x1-x0] = False
    references = [interior]
    if outside.any():
        references.append(np.median(exterior[outside], axis=0))
    return any(float(np.percentile(delta_e_cie2000(crop[ring], ref), 90)) >= 10 for ref in references)


def prune_empty_containers(bp, src_lab=None):
    removed = [s for s in bp.shapes if is_empty_container(s, bp, src_lab)]
    bp.shapes = [s for s in bp.shapes if s not in removed]
    bp.rejected_anchor_ids = list(dict.fromkeys([*bp.rejected_anchor_ids, *[s.anchor_id for s in removed if s.anchor_id]]))
