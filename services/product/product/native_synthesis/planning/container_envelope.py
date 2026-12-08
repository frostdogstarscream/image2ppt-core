"""Keep measured child ink inside its parent and reject empty invented surfaces."""
import numpy as np
from ..core.color_lab import rgb_to_lab, delta_e_cie2000


def enforce_envelopes(bp, ocr, width, height, locked_fields=None):
    for shape in bp.shapes:
        if shape.role not in ('card', 'subcard', 'dropdown_box', 'outer_group_frame') or 'bbox' in (locked_fields or {}).get(shape.id, ()):
            continue
        x, y, w, h = shape.bbox
        boxes = [(ocr[i].get("clean_bbox", ocr[i].get("bbox")) if isinstance(ocr[i], dict) else ocr[i].clean_bbox) for text in bp.text_blocks if text.parent_id == shape.id for i in text.ocr_ids if i in ocr]
        boxes = [b for b in boxes if y - b[3] <= b[1] <= y + h and b[0] < x + w and b[0] + b[2] > x]
        if not boxes:
            continue
        pad = min(12 * min(width, height) / 1080, np.median([b[3] for b in boxes]) * .5)
        left = max(0, min(x, min(b[0] for b in boxes) - pad))
        right = min(width, max(x + w, max(b[0] + b[2] for b in boxes) + pad))
        shape.bbox = [left, y, right - left, h]


def is_empty_container(shape, bp, src_lab=None):
    parent = next((s for s in bp.shapes if s.id == shape.parent_id), None)
    if parent is None or shape.role not in ('card', 'subcard', 'outer_group_frame'):
        return False
    if any(v.parent_id == shape.id for v in [*bp.text_blocks, *bp.visual_assets, *bp.shapes]):
        return False
    x, y, w, h = shape.bbox
    if any(x <= t.bbox[0] + t.bbox[2] / 2 <= x + w and y <= t.bbox[1] + t.bbox[3] / 2 <= y + h for t in [*bp.text_blocks, *bp.visual_assets]):
        return False
    if shape.fill_mode == 'none' or not shape.fill_color or not parent.fill_color:
        return False
    try:
        colors = np.array([list(bytes.fromhex(c.lstrip('#'))) for c in (shape.fill_color, parent.fill_color)], dtype=np.uint8)
        lab = rgb_to_lab(colors)
        return float(delta_e_cie2000(lab[0], lab[1])) < 8
    except ValueError:
        return False


def prune_empty_containers(bp, src_lab=None):
    removed = [s for s in bp.shapes if is_empty_container(s, bp, src_lab)]
    bp.shapes = [s for s in bp.shapes if s not in removed]
    bp.rejected_anchor_ids = list(dict.fromkeys([*bp.rejected_anchor_ids, *[s.anchor_id for s in removed if s.anchor_id]]))
