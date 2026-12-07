"""Style layout: typography primitives."""
from __future__ import annotations

from ..contracts import CVAnchorPack
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import TextBlockSpec
from ..contracts import VisualAssetSpec
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import measure_slant_adj_px
from ..cv_anchors import rgb_to_hex
from ..cv_anchors import rgb_to_lab
from collections.abc import Sequence
from statistics import median
import cv2
import math
import numpy as np
import re


from ..core.units import PX_PER_PT, snap_half_pt


def _hex(rgb: Sequence[float] | np.ndarray) -> str:
    return rgb_to_hex(rgb)


def _estimate_em(text: str, *, ink_width: bool = False) -> float:
    """Estimate character-width sum in normalized em units (CJK=1.0, narrow ASCII=0.35)."""
    total = 0.0
    for ch in text:
        oc = ord(ch)
        if ink_width and ch in '、，。：；！？（）【】《》':
            # The glyph inks only a part of its full-width advance in OCR.
            total += 0.65
        elif (
            0x4E00 <= oc <= 0x9FFF
            or 0x3000 <= oc <= 0x303F
            or 0xFF00 <= oc <= 0xFFEF
            or 0x2E80 <= oc <= 0x2EFF
            or ch in '≤≥'
        ):
            total += 1.0
        elif ch in '·×÷±≈—–…“”‘’':
            total += 0.65
        elif ch in ' \t\u00a0\u2009':
            total += 0.30
        elif ch in '.,:;\'"!|ilIjtfr/\\-()[]{}1':
            total += 0.36
        elif ch.isupper() or ch.isdigit() or ch in 'MW@#%&+=':
            total += 0.60
        elif ch.isascii():
            total += 0.52
        else:
            total += 0.90
    return max(0.5, total)


def _fit_size_pt(
    lines_txt: list[str],
    line_boxes: list[list[float]],
    is_single_line: bool,
    role: str,
    parent_height: float | None = None,
) -> float:
    """Solve editable PPT font size (pt) from OCR height and width with no 32pt cap."""
    heights = [float(lb[3]) for lb in line_boxes if len(lb) >= 4 and float(lb[3]) > 0]
    lines_txt = [line for text in lines_txt for line in text.splitlines() if line.strip()]
    count = len(lines_txt)
    if heights and count > len(heights):
        rows_per_box = count / len(heights)
        heights = [h / (rows_per_box + 0.22 * (rows_per_box - 1)) for h in heights]
        is_single_line = False
    med_h = float(median(heights)) if heights else 18.0
    h_factor = 0.76 if role in ('main_title', 'badge_symbol', 'pill_label', 'section_tag') else 0.74
    pt_h = med_h * h_factor

    em_list = [_estimate_em(t.strip(), ink_width=is_single_line) for t in lines_txt if t.strip()]
    max_em = max(em_list) if em_list else 1.0
    pt_ws: list[float] = []
    for txt, lb in zip(lines_txt, line_boxes):
        if len(lb) < 4 or float(lb[2]) <= 0:
            continue
        em = _estimate_em(txt.strip(), ink_width=is_single_line)
        if em < 2.5:
            continue
        if not is_single_line and em < 0.42 * max_em:
            continue
        raw_w_pt = float(lb[2]) / (PX_PER_PT * em)
        pt_ws.append(max(pt_h * 0.76, min(pt_h * 1.28, raw_w_pt)))

    if pt_ws:
        med_pw = float(median(pt_ws))
        if is_single_line:
            pt = 0.35 * pt_h + 0.65 * med_pw
            if pt_h * 0.80 <= med_pw <= pt_h * 1.22:
                pt = max(med_pw * 0.97, min(med_pw * 1.03, pt))
        else:
            pt = 0.72 * pt_h + 0.28 * med_pw
    else:
        pt = pt_h
    size = snap_half_pt(pt)
    if parent_height and count and role != 'main_title':
        size = min(size, max(0.1, math.floor(10 * parent_height / (count * PX_PER_PT * 1.2)) / 10))
    return size


def _strip_bullet_prefix(text: str) -> tuple[str, bool]:
    s = text.strip()
    m = re.match(r'^([•·▪◦●○\-–—\*]+)\s*(.+)$', s)
    if m:
        return m.group(2).strip(), True
    return s, False


def _pick_fonts(fonts_manifest: dict | None) -> tuple[str, str]:
    manifest = fonts_manifest or {}
    families = [r.get('family', '') for r in manifest.get('fonts', []) if r.get('family')]
    ea = next((f for f in ('微软雅黑', 'Microsoft YaHei', '等线', '黑体', 'SimHei') if f in families), None)
    if ea is None:
        ea = next((r['family'] for r in manifest.get('fonts', []) if r.get('cjk')), '微软雅黑')
    latin = next((f for f in ('Microsoft YaHei', '微软雅黑', 'Arial', 'Segoe UI') if f in families), ea)
    return latin, ea


def _is_locked(locked_fields: dict[str, set[str]] | None, obj_id: str, field: str) -> bool:
    if not locked_fields:
        return False
    aliases = {'size_pt', 'font_size'} if field in ('size_pt', 'font_size') else {field}
    return bool(aliases.intersection(locked_fields.get(obj_id) or set()))


def _enforce_square_bbox(box: Sequence[float], w_img: int, h_img: int) -> list[float]:
    x, y, bw, bh = [float(v) for v in box[:4]]
    d = round(min(float(w_img), float(h_img), max(2.0, 0.5 * (bw + bh))), 2)
    cx = x + bw * 0.5
    cy = y + bh * 0.5
    nx = max(0.0, min(float(w_img) - d, cx - d * 0.5))
    ny = max(0.0, min(float(h_img) - d, cy - d * 0.5))
    return [round(nx, 2), round(ny, 2), d, d]


def _header_label_alignment(label: TextBlockSpec, container: NativeShapeSpec) -> str:
    """Center a lone label when its observed margins support centering."""
    left = label.bbox[0] - container.bbox[0]
    right = container.bbox[0] + container.bbox[2] - label.bbox[0] - label.bbox[2]
    tolerance = max(14.0, container.bbox[2] * 0.16)
    if label.align == 'left' and right - left > tolerance:
        return 'left'
    if label.align == 'right' and left - right > tolerance:
        return 'right'
    return 'center'


def _detect_section_tag_slant(source_rgb: np.ndarray, bbox: list[float]) -> float | None:
    """Measure parallelogram slant offset in px using `+16px` outer background ring."""
    geom, adj = measure_slant_adj_px(source_rgb, bbox, is_lab=False)
    if geom == 'parallelogram' and adj is not None:
        return float(adj)
    return None


def _measure_card_corner_radius(source_rgb: np.ndarray, bbox: list[float], src_lab: np.ndarray | None = None) -> float | None:
    """Detect pill/capsule cards whose corner inset exceeds ~24% of min side (polarity-agnostic)."""
    h_img, w_img = source_rgb.shape[:2]
    x0 = max(0, int(round(bbox[0])))
    y0 = max(0, int(round(bbox[1])))
    x1 = min(w_img, int(round(bbox[0] + bbox[2])))
    y1 = min(h_img, int(round(bbox[1] + bbox[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 28 or bh < 24 or bw < bh * 1.4:
        return None
    lab = src_lab if src_lab is not None else rgb_to_lab(source_rgb)
    patch = lab[y0:y1, x0:x1]
    wx0, wy0 = max(0, x0 - 8), max(0, y0 - 8)
    wx1, wy1 = min(w_img, x1 + 8), min(h_img, y1 + 8)
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = False
    win = lab[wy0:wy1, wx0:wx1]
    outer_bg = np.median(win[ring_m], axis=0) if int(ring_m.sum()) >= 12 else np.median(
        np.vstack([patch[:2, :2].reshape(-1, 3), patch[-2:, :2].reshape(-1, 3)]), axis=0
    )
    mid_y0, mid_y1 = max(1, bh // 3), max(2, (2 * bh) // 3)
    mid_x0, mid_x1 = max(1, bw // 3), max(2, (2 * bw) // 3)
    inner_bg = np.median(patch[mid_y0:mid_y1, mid_x0:mid_x1].reshape(-1, 3), axis=0)
    if float(delta_e_cie2000(outer_bg, inner_bg)) < 6.5:
        return None
    half_span = min(bw // 2, bh)
    row_mid = patch[bh // 2, :half_span]
    fg_mid = np.nonzero(delta_e_cie2000(row_mid, outer_bg) >= 6.5)[0]
    if not len(fg_mid):
        return None
    x_edge_mid = int(fg_mid[0])
    top_band = patch[max(1, int(bh * 0.08)):max(2, int(bh * 0.16)), :half_span]
    fg_top = np.nonzero((delta_e_cie2000(top_band, outer_bg) >= 6.5).any(axis=0))[0]
    if not len(fg_top):
        return None
    inset_x = float(fg_top[0]) - float(x_edge_mid)
    if inset_x >= min(bw, bh) * 0.24:
        return round(min(bw, bh) * 0.48, 1)
    return None


def _build_fg_ink_mask(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    bp: NativeSlideBlueprint,
    anchor_pack: CVAnchorPack | None,
    masks: dict[str, np.ndarray] | None,
    ink_masks: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Construct pixel-accurate glyph stroke mask `(H, W)` bool — NEVER full rectangular
    text/emoji/icon bounding boxes."""
    h_img, w_img = src_rgb.shape[:2]
    fg_ink = np.zeros((h_img, w_img), dtype=bool)

    if masks and 'fg_ink_union' in masks and isinstance(masks['fg_ink_union'], np.ndarray):
        if masks['fg_ink_union'].shape == (h_img, w_img):
            fg_ink |= masks['fg_ink_union'].astype(bool)

    if anchor_pack is not None:
        for ln in anchor_pack.ocr_lines:
            if ln.intrinsic_hint or ln.suspect_icon_ocr:
                continue
            for key_cand in (ln.ink_mask_ref, f'ink:{ln.id}', ln.id):
                if not key_cand:
                    continue
                for mdict in (ink_masks, masks):
                    if mdict and key_cand in mdict and isinstance(mdict[key_cand], np.ndarray) and mdict[key_cand].shape == (h_img, w_img):
                        fg_ink |= mdict[key_cand].astype(bool)
                        break

    elif ink_masks:
        for k, arr in ink_masks.items():
            if isinstance(arr, np.ndarray) and arr.shape == (h_img, w_img) and (k.startswith('ink:') or k.startswith('l')):
                fg_ink |= arr.astype(bool)

    # Supplement stroke-only segmentation for explicit_text blocks lacking precomputed OCR ink masks
    for tb in bp.text_blocks:
        if getattr(tb, 'intrinsic', False):
            continue
        x0 = max(0, int(round(tb.bbox[0])))
        y0 = max(0, int(round(tb.bbox[1])))
        x1 = min(w_img, int(round(tb.bbox[0] + tb.bbox[2])))
        y1 = min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        if int(fg_ink[y0:y1, x0:x1].sum()) >= 6:
            continue
        sub = src_lab[y0:y1, x0:x1]
        ty0, ty1 = max(0, y0 - 2), max(1, min(h_img, y0 + 1))
        by0, by1 = max(0, min(h_img - 1, y1 - 1)), min(h_img, y1 + 2)
        bdr = np.concatenate([src_lab[ty0:ty1, x0:x1].reshape(-1, 3), src_lab[by0:by1, x0:x1].reshape(-1, 3)], axis=0)
        bg_l = np.median(bdr, axis=0)
        de = delta_e_cie2000(sub, bg_l)
        stroke_m = de >= 10.0
        frac = float(stroke_m.mean())
        # Only accept sparse glyph strokes (never mask solid underlying badges/bars)
        if 0.005 <= frac <= 0.52:
            fg_ink[y0:y1, x0:x1] |= stroke_m

    # Light 1px AA dilation around thin strokes
    if fg_ink.any():
        fg_ink = cv2.dilate(fg_ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    return fg_ink


def _augment_shape_local_excl(
    src_lab_crop: np.ndarray,
    base_excl_crop: np.ndarray,
    interior_mask: np.ndarray,
    shape_bbox: Sequence[float],
    icons: list[VisualAssetSpec],
    media_boxes: list[list[float]],
) -> np.ndarray:
    """Exclude icon foreground strokes and nested opaque photos/UI inside `shape_bbox`
    WITHOUT rectangular bbox blinding."""
    bh, bw = src_lab_crop.shape[:2]
    sx0, sy0, sw, sh = [float(v) for v in shape_bbox[:4]]
    excl = base_excl_crop.copy()

    # Mask strictly smaller nested opaque photos/embedded_ui inside large cards
    s_area = max(1.0, sw * sh)
    for mb in media_boxes:
        m_area = mb[2] * mb[3]
        if m_area < 0.72 * s_area and _inter(shape_bbox, mb) > 0.0:
            mx0 = max(0, int(round(mb[0] - sx0)) - 2)
            my0 = max(0, int(round(mb[1] - sy0)) - 2)
            mx1 = min(bw, int(round(mb[0] + mb[2] - sx0)) + 2)
            my1 = min(bh, int(round(mb[1] + mb[3] - sy0)) + 2)
            if mx1 > mx0 and my1 > my0:
                excl[my0:my1, mx0:mx1] = True

    if not icons:
        return excl

    # Estimate container's own outer-ring surface Lab (resisting central icon strokes)
    gy, gx = np.mgrid[0:bh, 0:bw]
    cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
    rad = max(1.0, min(bw, bh) * 0.5)
    r_dist = np.hypot(gx - cx_l, gy - cy_l)
    outer_surf_m = interior_mask & (~excl) & (r_dist >= rad * 0.52)
    if int(outer_surf_m.sum()) < 12:
        outer_surf_m = interior_mask & (~excl)
    if int(outer_surf_m.sum()) < 8:
        return excl
    surf_ref_lab = np.median(src_lab_crop[outer_surf_m], axis=0)

    for ic in icons:
        if _inter(shape_bbox, ic.bbox) <= 0.0:
            continue
        ix0 = max(0, int(round(ic.bbox[0] - sx0)) - 1)
        iy0 = max(0, int(round(ic.bbox[1] - sy0)) - 1)
        ix1 = min(bw, int(round(ic.bbox[0] + ic.bbox[2] - sx0)) + 1)
        iy1 = min(bh, int(round(ic.bbox[1] + ic.bbox[3] - sy0)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        ic_sub = src_lab_crop[iy0:iy1, ix0:ix1]
        ic_strokes = delta_e_cie2000(ic_sub, surf_ref_lab) >= 11.5
        if float(ic_strokes.mean()) <= 0.78:
            ic_strokes = cv2.dilate(ic_strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            excl[iy0:iy1, ix0:ix1] |= ic_strokes

    return excl


def _anchor_text_to_ocr(bp, ocr_by_id, w_img, h_img, locked_fields):
    for tb in bp.text_blocks:
        if _is_locked(locked_fields, tb.id, 'bbox') or _is_locked(locked_fields, tb.id, 'text'):
            continue
        lbs = [ocr_by_id[oid]['bbox'] for oid in tb.ocr_ids if oid in ocr_by_id]
        if not lbs:
            continue
        ux0 = min(float(b[0]) for b in lbs)
        uy0 = min(float(b[1]) for b in lbs)
        ux1 = max(float(b[0]) + float(b[2]) for b in lbs)
        uy1 = max(float(b[1]) + float(b[3]) for b in lbs)
        tcx = tb.bbox[0] + tb.bbox[2] * 0.5
        tcy = tb.bbox[1] + tb.bbox[3] * 0.5
        for va in bp.visual_assets:
            if va.asset_kind != 'icon':
                continue
            ov_y = min(uy1, va.bbox[1] + va.bbox[3]) - max(uy0, va.bbox[1])
            if (
                ov_y >= 0.35 * min(max(1.0, uy1 - uy0), max(1.0, va.bbox[3]))
                and va.bbox[0] <= ux0 + 32.0
                and (va.bbox[0] + va.bbox[2]) < ux1 - 16.0
            ):
                ux0 = max(ux0, va.bbox[0] + va.bbox[2] + 6.0)
                if tb.bbox[0] > va.bbox[0] + va.bbox[2] and tb.bbox[0] < ux1 - 12.0:
                    ux0 = max(ux0, tb.bbox[0])
        ucx = 0.5 * (ux0 + ux1)
        ucy = 0.5 * (uy0 + uy1)
        if ux1 > ux0 + 6.0 and math.hypot(ucx - tcx, ucy - tcy) <= 130.0:
            tb.bbox = _clip_box([ux0, uy0, ux1 - ux0, uy1 - uy0], w_img, h_img)
    return None


def _has_horizontal_text_sibling(tn: dict, text_nodes: Sequence[dict], parent_of: dict[str, str]) -> bool:
    parent = parent_of.get(tn['id'])
    if parent is None:
        return False
    x, y, w, h = tn.get('source_text_bbox') or tn['bbox']
    for peer in text_nodes:
        if peer['id'] == tn['id'] or parent_of.get(peer['id']) != parent:
            continue
        px, py, pw, ph = peer.get('source_text_bbox') or peer['bbox']
        overlap = min(y + h, py + ph) - max(y, py)
        if overlap >= .35 * min(h, ph) and (
                abs(px + pw / 2 - x - w / 2) >= .45 * min(w, pw)
                or px >= x + w or x >= px + pw):
            return True
    return False


def _text_row_center_bounds(tn, text_nodes, parent_of, shape, left, right):
    if not _has_horizontal_text_sibling(tn, text_nodes, parent_of):
        return shape.bbox[0] + shape.bbox[2] / 2, left, right
    x, y, w, h = tn.get('source_text_bbox') or tn['bbox']
    center = x + w / 2
    for peer in text_nodes:
        if peer['id'] == tn['id'] or parent_of.get(peer['id']) != parent_of.get(tn['id']):
            continue
        px, py, pw, ph = peer.get('source_text_bbox') or peer['bbox']
        if min(y + h, py + ph) - max(y, py) < .35 * min(h, ph):
            continue
        # Split free space between source ink boxes, so both neighbors can expand safely.
        if px + pw <= x:
            left = max(left, (px + pw + x) / 2)
        elif px >= x + w:
            right = min(right, (x + w + px) / 2)
    return max(left, min(right, center)), left, right


def _is_numbered_list_item(text: str) -> bool:
    return bool(re.match(r'^\s*(?:\d{1,2}(?:\.(?!\d)|[\u3001\)])|[\uff08(]\d{1,2}[)\uff09]|[\u2460-\u2469])\s*\S', text))


def _group_ocr_lines_into_rows(lines: Sequence[dict]) -> tuple[list[str], list[list[float]]]:
    rows = []
    for line in sorted(lines, key=lambda ln: float(ln['bbox'][1]) + float(ln['bbox'][3]) / 2):
        text = str(line.get('text', '')).strip()
        if not text:
            continue
        x, y, w, h = map(float, line['bbox'])
        for row in rows:
            rx, ry, rw, rh = row['bbox']
            if (min(y + h, ry + rh) - max(y, ry) >= .45 * min(h, rh)
                    or abs(y + h / 2 - ry - rh / 2) <= .42 * min(h, rh)):
                row['parts'].append((text, [x, y, w, h]))
                row['bbox'] = [min(x, rx), min(y, ry), max(x + w, rx + rw) - min(x, rx), max(y + h, ry + rh) - min(y, ry)]
                break
        else:
            rows.append(dict(parts=[(text, [x, y, w, h])], bbox=[x, y, w, h]))
    texts, boxes = [], []
    for row in sorted(rows, key=lambda row: row['bbox'][1] + row['bbox'][3] / 2):
        parts = sorted(row['parts'], key=lambda part: part[1][0])
        joined, previous = parts[0]
        for text, box in parts[1:]:
            gap = box[0] - previous[0] - previous[2]
            cjk_boundary = all('\u4e00' <= char <= '\u9fff' for char in (joined[-1], text[0]))
            separator = '   ' if gap >= .75 * min(previous[3], box[3]) else ('' if joined[-1] in '\uff1a\uff0c\u3001\uff08' or cjk_boundary else ' ')
            joined += separator + text
            previous = box
        texts.append(joined)
        boxes.append(row['bbox'])
    return texts, boxes
