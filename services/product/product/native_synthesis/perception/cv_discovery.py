"""perception / cv_discovery implementation."""
from __future__ import annotations
from ...config import current_config
from ...materialize import write
from ..contracts import CVAnchor, CVAnchorPack, CleanedOCRLine, ThemePaletteSpec
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..core.geometry import box_mask as _box_mask
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box as _clip_box
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import iou as _iou
from ..perception.canvas_field import _estimate_canvas_field_lab
from ..perception.canvas_field import expand_logo_bbox_cc
from ..perception.canvas_field import matching_logo_bounds
from ..perception.canvas_field import measure_boundary_de2000
from ..perception.canvas_field import measure_slant_adj_px
from ..perception.ocr_hygiene import clean_ocr_lines
from ..perception.theme_master import _measure_slide_theme
from PIL import Image
from collections.abc import Sequence
from pathlib import Path
import cv2
import json
import math
import numpy as np
_SHAPE_CATEGORIES = {
    'container',
    'pill_or_banner',
    'circle_or_pad',
    'accent_bar',
    'divider_line',
    'connector_arrow',
    'chart_or_table',
    'scenery',
}

_ASSET_CATEGORIES = {'logo', 'photo', 'embedded_ui', 'icon'}

def dark_banner_surface_bbox(src_lab: np.ndarray, bbox: Sequence[float]) -> list[float]:
    """Trim excess anchor height only when both horizontal edges cross the panel consistently."""
    x, y, width, height = (round(v) for v in bbox)
    original = list(bbox)
    if height < 18 or width < 4 * height or y < 4 or y + height + 4 > src_lab.shape[0]:
        return original
    xs = np.rint(np.linspace(x + .06 * width, x + .94 * width, 77)).astype(int)
    if xs[0] < 0 or xs[-1] >= src_lab.shape[1]:
        return original
    luminance = src_lab[y - 4:y + height + 4, xs, 0]
    surface = np.percentile(luminance[4 + height//4:4 + 3*height//4], 25, axis=0)
    exterior = np.minimum(np.median(luminance[:3], axis=0), np.median(luminance[-3:], axis=0))
    contrast = (surface < 48) & (exterior - surface > 30)
    dark = luminance < (surface + exterior) / 2
    top = dark.argmax(axis=0)
    bottom = len(dark) - dark[::-1].argmax(axis=0)
    supported = contrast & dark.any(axis=0) & (top >= 3) & (bottom <= height + 5)
    if supported.mean() < .85:
        return original
    first = int(np.median(top[supported]))
    last = int(np.median(bottom[supported]))
    aligned = supported & (abs(top - first) <= 1) & (abs(bottom - last) <= 1)
    # Text may interrupt many columns. Require solid runs in other columns
    # and the same two edges across the width, including the text columns.
    if aligned.mean() < .85 or (aligned & (dark.sum(axis=0) == bottom - top)).mean() < .30:
        return original
    measured = last - first
    if not (.72 * height <= measured <= height - max(4, .07 * height)):
        return original
    return [bbox[0], float(y - 4 + first), bbox[2], float(measured)]
def _surface_polarity_hint(src_lab: np.ndarray, bbox: Sequence[float], excl: np.ndarray | None) -> str:
    h, w = src_lab.shape[:2]
    x0, y0 = max(0, int(round(float(bbox[0])))), max(0, int(round(float(bbox[1]))))
    x1, y1 = min(w, int(round(float(bbox[0]) + float(bbox[2])))), min(h, int(round(float(bbox[1]) + float(bbox[3]))))
    if x1 <= x0 or y1 <= y0:
        return 'light'
    sub = src_lab[y0:y1, x0:x1]
    if excl is not None:
        m = ~excl[y0:y1, x0:x1]
        pts = sub[m] if int(m.sum()) >= 8 else sub.reshape(-1, 3)
    else:
        pts = sub.reshape(-1, 3)
    med = np.median(pts, axis=0)
    c_val = float(math.hypot(float(med[1]), float(med[2])))
    if c_val >= 32.0:
        return 'vivid'
    if float(med[0]) < 45.0:
        return 'dark'
    return 'light'
def _detect_corner_geometry(src_lab: np.ndarray, bbox: Sequence[float], excl: np.ndarray | None) -> tuple[str, float | None, float | None]:
    """Infer geometry_hint (`rect`, `roundRect`, `round2SameRect`, `ellipse`, `parallelogram`, `homePlate`, `line`)
    plus `corner_radius_px` and `slant_adj_px`."""
    bx, by, bw, bh = [float(v) for v in bbox[:4]]
    if min(bw, bh) <= 5.0 and max(bw, bh) >= 16.0:
        return 'line', None, None
    slant_geom, slant_adj = measure_slant_adj_px(src_lab, bbox, is_lab=True, excl_mask=excl)
    if slant_geom is not None:
        return slant_geom, None, slant_adj
    aspect = bw / max(1.0, bh)
    h, w = src_lab.shape[:2]
    x0, y0 = max(0, int(round(bx))), max(0, int(round(by)))
    x1, y1 = min(w, int(round(bx + bw))), min(h, int(round(by + bh)))
    cw, ch = x1 - x0, y1 - y0
    if cw < 16 or ch < 16:
        return 'roundRect', None, None
    pad = 8
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
    win = src_lab[wy0:wy1, wx0:wx1]
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = False
    bg_lab = np.median(win[ring_m], axis=0) if int(ring_m.sum()) >= 12 else np.median(win[0, :], axis=0)
    fg = delta_e_cie2000(src_lab[y0:y1, x0:x1], bg_lab) >= 6.0
    # Check circle/ellipse symmetry
    if 0.78 <= aspect <= 1.28 and min(cw, ch) <= 220:
        gy, gx = np.mgrid[0:ch, 0:cw]
        ell = (((gx - 0.5 * (cw - 1)) / max(1.0, 0.5 * cw)) ** 2 + ((gy - 0.5 * (ch - 1)) / max(1.0, 0.5 * ch)) ** 2) <= 1.0
        inter = int((fg & ell).sum())
        uni = int((fg | ell).sum())
        corners_empty = sum(not bool(fg[ry, rx]) for ry in (0, 1, ch - 2, ch - 1) for rx in (0, 1, cw - 2, cw - 1))
        if uni > 0 and (inter / float(uni)) >= 0.80 and corners_empty >= 10:
            return 'ellipse', None, None
    # Check top-rounded vs bottom-flat (`round2SameRect` two-zone header)
    top_corner_bg = int((~fg[:min(6, ch // 3), :min(6, cw // 4)]).sum()) + int((~fg[:min(6, ch // 3), -min(6, cw // 4):]).sum())
    bot_corner_fg = int(fg[-min(4, ch // 4):, :min(6, cw // 4)].sum()) + int(fg[-min(4, ch // 4):, -min(6, cw // 4):].sum())
    if cw >= 80 and ch >= 24 and top_corner_bg >= 10 and bot_corner_fg >= max(16, int(0.80 * 2 * min(4, ch // 4) * min(6, cw // 4))):
        # Verify horizontal seam below bottom edge
        if y1 + 6 < h and y1 >= 4:
            below_de = float(np.median(delta_e_cie2000(src_lab[y1 + 2:y1 + 6, x0 + 6:x1 - 6], src_lab[y1 - 4:y1 - 1, x0 + 6:x1 - 6].mean(axis=0))))
            if below_de >= 8.0:
                return 'round2SameRect', round(min(24.0, 0.22 * min(cw, ch)), 1), None
    if top_corner_bg >= 6:
        est_r = round(min(0.5 * min(cw, ch), max(6.0, math.sqrt(top_corner_bg * 2.2))), 1)
        return 'roundRect', est_r, None
    return 'rect', 0.0, None
def _discover_layerd_candidates(
    src_rgb: np.ndarray,
    layer_dir: str | Path | None,
    fg_ink_union: np.ndarray,
    ocr_lines: list[CleanedOCRLine],
) -> list[tuple[dict, np.ndarray]]:
    """Extract foreground object connected components from LayerD `z >= 1` RGBA layers."""
    if not layer_dir:
        return []
    ldir = Path(layer_dir)
    manifest_p = ldir / 'manifest.json'
    if not manifest_p.is_file():
        return []
    try:
        manifest = json.loads(manifest_p.read_text(encoding='utf-8'))
    except Exception:
        return []
    entries = manifest.get('layers') or []
    if len(entries) < 2:
        return []
    h, w = src_rgb.shape[:2]
    text_boxes = [ln.clean_bbox for ln in ocr_lines if not ln.suspect_icon_ocr]
    out: list[tuple[dict, np.ndarray]] = []
    for entry in entries:
        if int(entry.get('z', 0)) <= 0:
            continue
        fp = ldir / str(entry.get('file', ''))
        if not fp.is_file():
            continue
        rgba = np.asarray(Image.open(fp).convert('RGBA'))
        if rgba.shape[:2] != (h, w):
            continue
        alpha_m = (rgba[..., 3] > 16) & (~fg_ink_union)
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(alpha_m.astype(np.uint8), 8)
        for cid in range(1, n_cc):
            bx, by, bw, bh, area = [int(v) for v in stats[cid]]
            if area < 40 or min(bw, bh) < 5 or bw * bh > int(0.76 * w * h):
                continue
            cbox = [float(bx), float(by), float(bw), float(bh)]
            # Skip pure text residue overlapping text_boxes
            if any(_inter_area(cbox, tb) >= 0.65 * max(1.0, bw * bh) for tb in text_boxes):
                continue
            cmask = lbl == cid
            if bx >= int(0.68 * w) and by <= int(0.15 * h) and bw >= 40:
                cat = 'logo'
            elif min(bw, bh) <= 12 and max(bw, bh) >= 20:
                cat = 'accent_bar'
            elif bw >= 160 and bh >= 95:
                in_cnt = sum(1 for ln in ocr_lines if _inter_area(cbox, ln.clean_bbox) >= 0.55 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]))
                cat = 'embedded_ui' if (in_cnt >= 10 and bw >= 0.20 * w) else ('container' if in_cnt >= 2 else 'photo')
            elif max(bw, bh) <= 110:
                cat = 'icon'
            else:
                cat = 'pill_or_banner'
            out.append(({
                'source_kind': 'layerd_cc',
                'category_hint': cat,
                'source_bbox': cbox,
            }, cmask))
    return out
def _discover_polarity_agnostic_cv_candidates(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    fg_ink_union: np.ndarray,
    ocr_lines: list[CleanedOCRLine],
    static_master_mask: np.ndarray | None,
) -> list[tuple[dict, np.ndarray | None]]:
    """Polarity-agnostic CIELAB edge-wall + deviation + nested interior CC detector.
    Discovers light, dark (`#01264E`), vivid, neutral bordered, and translucent containers/widgets."""
    h, w = src_rgb.shape[:2]
    if h < 24 or w < 24:
        return []
    ink_dil = cv2.dilate(fg_ink_union.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    _, f_lab, _, scenery_guard, _ = _estimate_canvas_field_lab(src_rgb, src_lab, excluded_mask=ink_dil)
    guard = scenery_guard.copy()
    if static_master_mask is not None and static_master_mask.shape == (h, w):
        guard |= static_master_mask
    # Multi-channel Lab Sobel gradient (captures both luminance walls and iso-luminant chroma walls)
    gx_L = cv2.Sobel(src_lab[..., 0], cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_L = cv2.Sobel(src_lab[..., 0], cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gx_a = cv2.Sobel(src_lab[..., 1], cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_a = cv2.Sobel(src_lab[..., 1], cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gx_b = cv2.Sobel(src_lab[..., 2], cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_b = cv2.Sobel(src_lab[..., 2], cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gx_mag = np.sqrt(gx_L * gx_L + 0.7 * (gx_a * gx_a + gx_b * gx_b))
    gy_mag = np.sqrt(gy_L * gy_L + 0.7 * (gy_a * gy_a + gy_b * gy_b))
    h_wall = cv2.morphologyEx(((gy_mag > 1.6) & (gx_mag < 3.0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, min(42, max(12, w // 24))), np.uint8))
    v_wall = cv2.morphologyEx(((gx_mag > 1.6) & (gy_mag < 3.0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((min(34, max(10, h // 24)), 1), np.uint8))
    wall = cv2.morphologyEx(cv2.dilate(h_wall | v_wall, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    candidates: list[tuple[dict, np.ndarray | None]] = []
    def _classify_panel(bx: int, by: int, bw: int, bh: int, source_kind: str, mask_arr: np.ndarray | None = None) -> None:
        if bw < 6 or bh < 6 or (bw * bh) > int(0.82 * w * h):
            return
        if min(bw, bh) < 14 and not (min(bw, bh) >= 2 and max(bw, bh) >= 18):
            return
        cbox = [float(bx), float(by), float(bw), float(bh)]
        in_lines = [
            ln for ln in ocr_lines
            if not ln.suspect_icon_ocr and _inter_area(cbox, ln.clean_bbox) >= 0.50 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3])
        ]
        n_ocr = len(in_lines)
        if min(bw, bh) <= 5 and max(bw, bh) >= 18:
            cat = 'divider_line'
        elif min(bw, bh) <= 16 and max(bw, bh) >= 20 and max(bw, bh) >= 2.2 * min(bw, bh) and n_ocr == 0:
            cat = 'accent_bar'
        elif bw >= int(0.22 * w) and bh >= int(0.24 * h) and n_ocr >= 10:
            med_lh = float(np.median([ln.clean_bbox[3] for ln in in_lines]))
            cat = 'embedded_ui' if med_lh <= 28.0 else 'container'
        else:
            patch_lab = src_lab[by:by + bh, bx:bx + bw]
            non_ink = ~ink_dil[by:by + bh, bx:bx + bw]
            pts_l = patch_lab[non_ink] if int(non_ink.sum()) >= 16 else patch_lab.reshape(-1, 3)
            iqr_L = float(np.percentile(pts_l[:, 0], 85) - np.percentile(pts_l[:, 0], 15))
            edge_dens = float(((gx_mag[by:by + bh, bx:bx + bw] > 5.0) | (gy_mag[by:by + bh, bx:bx + bw] > 5.0)).mean())
            if bw >= 110 and bh >= 75 and iqr_L >= 20.0 and edge_dens >= 0.08 and n_ocr <= 3:
                cat = 'photo'
            elif 0.72 <= (bw / max(1.0, float(bh))) <= 1.38 and max(bw, bh) <= 118 and n_ocr <= 1:
                # Distinguish framed pad/badge vs compact icon
                bde = measure_boundary_de2000(src_lab, cbox, ink_dil, is_ellipse=True)
                if max(bw, bh) <= 44 and n_ocr == 0 and edge_dens >= 0.12:
                    cat = 'icon'
                elif bde >= 4.5 and max(bw, bh) >= 36:
                    cat = 'circle_or_pad'
                else:
                    cat = 'icon'
            elif bh <= 96 and bw >= 1.6 * bh:
                cat = 'pill_or_banner'
            else:
                cat = 'container'
        candidates.append(({
            'source_kind': source_kind,
            'category_hint': cat,
            'source_bbox': cbox,
            'ocr_line_count': n_ocr,
        }, mask_arr))
    # 5A. Closed Sobel-wall rectangular/rounded panels (catches white-on-white & dark-on-dark bordered cards)
    n_wcc, lbl_w, st_w, _ = cv2.connectedComponentsWithStats((wall == 0).astype(np.uint8), 4)
    parent_panels: list[list[int]] = []
    for cid in range(1, n_wcc):
        bx, by, bw, bh, area = [int(v) for v in st_w[cid]]
        if bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1:
            continue
        if bw < 36 or bh < 24 or float(area) < 0.68 * float(bw * bh):
            continue
        _classify_panel(bx, by, bw, bh, 'edge_wall_cc', lbl_w == cid)
        if bw >= 80 and bh >= 32:
            parent_panels.append([bx, by, bw, bh])
    # 5B. Canvas perceptual-deviation components (`de_canvas >= 5.5` excluding bare OCR strokes)
    de_canvas = delta_e_cie2000(src_lab, f_lab)
    dev_mask = (de_canvas >= 5.5) & (~ink_dil) & (~guard)
    # Close small internal gaps inside pills/cards
    dev_closed = cv2.morphologyEx(dev_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    n_dcc, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dev_closed.astype(np.uint8), 8)
    for cid in range(1, n_dcc):
        bx, by, bw, bh, area = [int(v) for v in st_d[cid]]
        if area < 32 or (bw * bh) > int(0.80 * w * h):
            continue
        # Top-right header logo cluster seed
        if bx >= int(0.66 * w) and by <= int(0.14 * h) and bw >= 20 and bh >= 12:
            exp_logo = expand_logo_bbox_cc(src_rgb, [bx, by, bw, bh])
            candidates.append(({
                'source_kind': 'edge_wall_cc',
                'category_hint': 'logo',
                'source_bbox': exp_logo,
            }, _box_mask(exp_logo, h, w)))
            continue
        _classify_panel(bx, by, bw, bh, 'edge_wall_cc', lbl_d == cid)
        if bw >= 80 and bh >= 32:
            parent_panels.append([bx, by, bw, bh])
    # 5C. Recursive interior nested CC scan inside discovered containers & photos
    # (discovers nested subcards, OCR-less '...' pills, right-side pale pads/icons, and photo overlay pills!)
    seen_parents: list[list[int]] = []
    for pbox in sorted(parent_panels, key=lambda b: -(b[2] * b[3])):
        px, py, pw, ph = pbox
        if any(_iou(pbox, sp) >= 0.85 for sp in seen_parents):
            continue
        seen_parents.append(pbox)
        inset = 5 if min(pw, ph) >= 72 else 2
        ix0, iy0 = px + inset, py + inset
        ix1, iy1 = px + pw - inset, py + ph - inset
        if ix1 - ix0 < 32 or iy1 - iy0 < 20:
            continue
        inner_lab = src_lab[iy0:iy1, ix0:ix1]
        inner_non_ink = ~ink_dil[iy0:iy1, ix0:ix1]
        pts = inner_lab[inner_non_ink] if int(inner_non_ink.sum()) >= 24 else inner_lab.reshape(-1, 3)
        p_med_lab = np.median(pts, axis=0)
        de_in = delta_e_cie2000(inner_lab, p_med_lab)
        child_m = (de_in >= 5.0) & inner_non_ink
        child_m = cv2.morphologyEx(child_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        n_in, lbl_in, st_in, _ = cv2.connectedComponentsWithStats(child_m.astype(np.uint8), 8)
        for ic in range(1, n_in):
            cx, cy, cw_c, ch_c, carea = [int(v) for v in st_in[ic]]
            if carea < 24 or (cw_c * ch_c) >= int(0.88 * pw * ph):
                continue
            full_m = np.zeros((h, w), dtype=bool)
            full_m[iy0:iy1, ix0:ix1] = lbl_in == ic
            _classify_panel(ix0 + cx, iy0 + cy, cw_c, ch_c, 'nested_cc', full_m)
    if guard.any():
        gy_s, gx_s = np.nonzero(guard)
        sb = [float(gx_s.min()), float(gy_s.min()), float(gx_s.max() - gx_s.min() + 1), float(gy_s.max() - gy_s.min() + 1)]
        if sb[2] * sb[3] >= 0.02 * float(w * h):
            candidates.append(({
                'source_kind': 'edge_wall_cc',
                'category_hint': 'scenery',
                'source_bbox': sb,
            }, guard))
    from .canvas_field import _pale_container_candidates
    return candidates + _pale_container_candidates(src_lab, f_lab, ink_dil, guard, ocr_lines)
def _assign_containment_and_grids(anchors: list[CVAnchor], ocr_lines: list[CleanedOCRLine]) -> None:
    """Populate `parent_anchor_id`, `cv_grid_group`, and `CleanedOCRLine.host_anchor_id`."""
    host_cats = {'container', 'pill_or_banner', 'circle_or_pad', 'photo'}
    hosts = [a for a in anchors if a.category_hint in host_cats]
    for a in anchors:
        aa = max(1.0, a.source_bbox[2] * a.source_bbox[3])
        best_p: CVAnchor | None = None
        best_area = float('inf')
        for p in hosts:
            if p.id == a.id:
                continue
            pa = max(1.0, p.source_bbox[2] * p.source_bbox[3])
            if pa < aa * 1.22:
                continue
            if _center_in(a.source_bbox, p.source_bbox) and _inter_area(a.source_bbox, p.source_bbox) >= 0.72 * aa:
                if pa < best_area:
                    best_area = pa
                    best_p = p
        a.parent_anchor_id = best_p.id if best_p is not None else None
    for ln in ocr_lines:
        la = max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3])
        best_h: CVAnchor | None = None
        best_h_area = float('inf')
        for p in hosts:
            pa = max(1.0, p.source_bbox[2] * p.source_bbox[3])
            if _center_in(ln.clean_bbox, p.source_bbox) and _inter_area(ln.clean_bbox, p.source_bbox) >= 0.55 * la:
                if pa < best_h_area:
                    best_h_area = pa
                    best_h = p
        ln.host_anchor_id = best_h.id if best_h is not None else None
    # Cluster isomorphic row / col sibling groups (never merging same-row siblings into a vertical column)
    by_bucket: dict[tuple[str, str | None], list[CVAnchor]] = {}
    for a in anchors:
        if a.category_hint in ('scenery', 'logo'):
            continue
        by_bucket.setdefault((a.category_hint, a.parent_anchor_id), []).append(a)
    grp_seq = 1
    for (cat, _), group in by_bucket.items():
        if len(group) < 2:
            continue
        assigned: set[str] = set()
        # 1. Horizontal rows first (`|cy_i - cy_j| <= 10` and matching size)
        for i, ai in enumerate(group):
            if ai.id in assigned:
                continue
            cy_i = ai.source_bbox[1] + 0.5 * ai.source_bbox[3]
            wi, hi = ai.source_bbox[2], ai.source_bbox[3]
            row_peers = [ai]
            for j in range(i + 1, len(group)):
                aj = group[j]
                if aj.id in assigned:
                    continue
                cy_j = aj.source_bbox[1] + 0.5 * aj.source_bbox[3]
                wj, hj = aj.source_bbox[2], aj.source_bbox[3]
                if (
                    abs(cy_i - cy_j) <= 10.0
                    and abs(wi - wj) <= max(16.0, 0.22 * max(wi, wj))
                    and abs(hi - hj) <= max(12.0, 0.20 * max(hi, hj))
                    and _inter_area(ai.source_bbox, aj.source_bbox) == 0.0
                ):
                    row_peers.append(aj)
            if len(row_peers) >= 2:
                gid = f'cv_row_{cat}_{grp_seq:02d}'
                grp_seq += 1
                for m in row_peers:
                    m.cv_grid_group = gid
                    assigned.add(m.id)
        # 2. Vertical columns among remaining unassigned items
        for i, ai in enumerate(group):
            if ai.id in assigned:
                continue
            cx_i = ai.source_bbox[0] + 0.5 * ai.source_bbox[2]
            wi, hi = ai.source_bbox[2], ai.source_bbox[3]
            col_peers = [ai]
            for j in range(i + 1, len(group)):
                aj = group[j]
                if aj.id in assigned:
                    continue
                cx_j = aj.source_bbox[0] + 0.5 * aj.source_bbox[2]
                wj, hj = aj.source_bbox[2], aj.source_bbox[3]
                if (
                    abs(cx_i - cx_j) <= 10.0
                    and abs(wi - wj) <= max(16.0, 0.20 * max(wi, wj))
                    and abs(hi - hj) <= max(14.0, 0.22 * max(hi, hj))
                    and _inter_area(ai.source_bbox, aj.source_bbox) == 0.0
                ):
                    col_peers.append(aj)
            if len(col_peers) >= 2:
                gid = f'cv_col_{cat}_{grp_seq:02d}'
                grp_seq += 1
                for m in col_peers:
                    m.cv_grid_group = gid
                    assigned.add(m.id)
def _resolve_deck_page_entry(deck_master: dict | None, source_sha256: str) -> dict:
    if not isinstance(deck_master, dict):
        return {}
    if 'per_page' in deck_master and isinstance(deck_master['per_page'], list):
        if source_sha256:
            for p in deck_master['per_page']:
                if isinstance(p, dict) and p.get('source_sha256') == source_sha256:
                    return p
            return {}
        return deck_master['per_page'][0] if len(deck_master['per_page']) == 1 else {}
    return deck_master
def build_cv_anchor_pack(
    src_rgb: np.ndarray,
    ocr_lines_or_data: dict | Sequence[dict | CleanedOCRLine] | None,
    *,
    cache_dir: str | Path | None = None,
    source_sha256: str = '',
    layer_dir: str | Path | None = None,
    layout_data: dict | None = None,
    deck_master: dict | None = None,
) -> tuple[CVAnchorPack, dict[str, np.ndarray]]:
    """Fuse LayerD `z>=1` alpha CCs, `PP-DocLayoutV3` `regions`/`boxes`, split OCR anchors,
    `master_logo_bbox`, and polarity-agnostic CIELAB edge/wall + nested CC candidates into an
    immutable `CVAnchorPack` plus an in-memory `masks` dictionary."""
    if not current_config().services.layerd.enabled:
        layer_dir = None
    if not current_config().services.pp_doclayout.enabled:
        layout_data = None
    h, w = src_rgb.shape[:2]
    src_lab = rgb_to_lab(src_rgb)
    cache_root = Path(cache_dir) if cache_dir is not None else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    # 1. Unpack & clean OCR lines
    if isinstance(ocr_lines_or_data, dict):
        raw_lines = list(ocr_lines_or_data.get('lines') or [])
        stripped_bullets = [list(b) for b in (ocr_lines_or_data.get('stripped_bullet_boxes') or []) if len(b) == 4]
    elif isinstance(ocr_lines_or_data, Sequence):
        items = list(ocr_lines_or_data)
        if items and isinstance(items[0], CleanedOCRLine):
            raw_lines = [{'id': x.id, 'text': x.text, 'bbox': x.clean_bbox, 'score': x.score} for x in items]  # type: ignore[union-attr]
        else:
            raw_lines = [dict(x) for x in items if isinstance(x, dict)]
        stripped_bullets = []
    else:
        raw_lines = []
        stripped_bullets = []
    cleaned_ocr, split_anchors, masks = clean_ocr_lines(
        src_rgb, raw_lines, cache_dir=cache_root, stripped_bullets_out=stripped_bullets,
    )
    fg_ink_union = np.zeros((h, w), dtype=bool)
    for ln in cleaned_ocr:
        if not ln.intrinsic_hint and not ln.suspect_icon_ocr and ln.id in masks:
            fg_ink_union |= masks[ln.id]
    masks['fg_ink_union'] = fg_ink_union
    # 2. Resolve deck master & theme palette
    page_master = _resolve_deck_page_entry(deck_master, source_sha256)
    static_master_mask: np.ndarray | None = page_master.get('static_master_mask')
    master_plate: np.ndarray | None = page_master.get('master_plate')
    master_valid_mask: np.ndarray | None = page_master.get('master_valid_mask')
    master_logo_bbox: list[float] | None = page_master.get('master_logo_bbox')
    static_ref: str | None = page_master.get('static_master_mask_ref')
    plate_ref: str | None = page_master.get('master_plate_ref')
    if isinstance(page_master.get('theme'), ThemePaletteSpec):
        theme = page_master['theme'].model_copy(deep=True)
    elif isinstance(page_master.get('theme'), dict):
        theme = ThemePaletteSpec.model_validate(page_master['theme'])
    else:
        theme = _measure_slide_theme(src_rgb, src_lab, raw_lines, master_logo_bbox=master_logo_bbox)
    if static_master_mask is None:
        _, _, _, scenery_guard, _ = _estimate_canvas_field_lab(src_rgb, src_lab, excluded_mask=fg_ink_union)
        if scenery_guard.any():
            static_master_mask = scenery_guard
            static_ref = 'static_master_mask'
    if static_master_mask is not None:
        masks['static_master_mask'] = static_master_mask
        if static_ref:
            masks[static_ref] = static_master_mask
    if master_plate is not None:
        masks['master_plate'] = master_plate
        if plate_ref:
            masks[plate_ref] = master_plate
    if master_valid_mask is not None:
        masks['master_valid_mask'] = master_valid_mask
    # 3. Collect multi-cue anchor proposals (priority order: master_chrome > ocr_split > doclayout > layerd > cv_wall)
    raw_proposals: list[tuple[int, dict, np.ndarray | None]] = []
    if master_logo_bbox is not None and len(master_logo_bbox) == 4:
        exp_m_logo = expand_logo_bbox_cc(src_rgb, master_logo_bbox)
        if measure_boundary_de2000(src_lab, exp_m_logo, None) >= 5.0:
            theme.master_logo_bbox = exp_m_logo
            raw_proposals.append((0, {
                'source_kind': 'master_chrome',
                'category_hint': 'logo',
                'source_bbox': exp_m_logo,
            }, _box_mask(exp_m_logo, h, w)))
    for sa in split_anchors:
        raw_proposals.append((1, {
            'source_kind': sa.source_kind,
            'category_hint': sa.category_hint,
            'source_bbox': list(sa.source_bbox),
            'geometry_hint': sa.geometry_hint,
        }, _box_mask(sa.source_bbox, h, w)))
    layout_regions = ((layout_data or {}).get('regions') or (layout_data or {}).get('boxes') or []) if isinstance(layout_data, dict) else []
    for reg in layout_regions:
        if not isinstance(reg, dict):
            continue
        rb = reg.get('bbox')
        if not rb or len(rb) != 4 or float(reg.get('score', 1.0)) < 0.45:
            continue
        cbox = _clip_box(rb, w, h)
        lbl = str(reg.get('label') or '').lower()
        n_in = sum(1 for ln in cleaned_ocr if _inter_area(cbox, ln.clean_bbox) >= 0.50 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]))
        if lbl in ('header_image', 'seal') or (lbl == 'image' and cbox[0] >= 0.72 * w and cbox[1] <= 0.16 * h):
            cbox = expand_logo_bbox_cc(src_rgb, cbox)
            cat = 'logo'
        elif lbl in ('chart', 'table'):
            cat = 'chart_or_table'
        elif lbl in ('image', 'figure', 'picture'):
            if cbox[2] >= 0.22 * w and cbox[3] >= 0.24 * h and n_in >= 10:
                cat = 'embedded_ui'
            elif cbox[2] >= 120 and cbox[3] >= 75:
                cat = 'photo'
            else:
                cat = 'icon'
        else:
            cat = 'container'
        raw_proposals.append((2, {
            'source_kind': 'doclayout',
            'category_hint': cat,
            'source_bbox': cbox,
            'ocr_line_count': n_in,
        }, _box_mask(cbox, h, w)))
    for d_prop, d_mask in _discover_layerd_candidates(src_rgb, layer_dir, fg_ink_union, cleaned_ocr):
        raw_proposals.append((3, d_prop, d_mask))
    for cv_prop, cv_mask in _discover_polarity_agnostic_cv_candidates(src_rgb, src_lab, fg_ink_union, cleaned_ocr, static_master_mask):
        raw_proposals.append((4, cv_prop, cv_mask))
    # 4. Priority NMS deduplication (`IoU >= 0.80` within compatible family, keeping nested children intact)
    raw_proposals.sort(key=lambda item: (item[0], -(item[1]['source_bbox'][2] * item[1]['source_bbox'][3])))
    accepted: list[tuple[dict, np.ndarray | None]] = []
    for _, prop, pmask in raw_proposals:
        pb = _clip_box(prop['source_bbox'], w, h)
        pcat = prop['category_hint']
        is_shape_fam = pcat in _SHAPE_CATEGORIES
        dup = False
        for kept_prop, _ in accepted:
            kb = kept_prop['source_bbox']
            kcat = kept_prop['category_hint']
            same_fam = (kcat == pcat) or (is_shape_fam and (kcat in _SHAPE_CATEGORIES)) or ((not is_shape_fam) and (kcat in _ASSET_CATEGORIES))
            if same_fam and _iou(pb, kb) >= 0.80:
                dup = True
                break
            if pcat == 'logo' and kcat == 'logo' and _inter_area(pb, kb) >= 0.40 * min(pb[2] * pb[3], kb[2] * kb[3]):
                dup = True
                break
        if not dup:
            prop['source_bbox'] = pb
            accepted.append((prop, pmask))
    # 5. Enrich geometry/contrast attributes and assign `c001..` / `v001..` IDs
    shape_items = [(p, m) for p, m in accepted if p['category_hint'] in _SHAPE_CATEGORIES]
    asset_items = [(p, m) for p, m in accepted if p['category_hint'] in _ASSET_CATEGORIES]
    shape_items.sort(key=lambda xm: (round(xm[0]['source_bbox'][1] / 24.0), xm[0]['source_bbox'][0]))
    asset_items.sort(key=lambda xm: (round(xm[0]['source_bbox'][1] / 24.0), xm[0]['source_bbox'][0]))
    final_anchors: list[CVAnchor] = []
    for idx_c, (prop, pmask) in enumerate(shape_items, 1):
        aid = f'c{idx_c:03d}'
        sb = prop['source_bbox']
        geom, rad_px, slant_px = _detect_corner_geometry(src_lab, sb, fg_ink_union)
        if prop.get('geometry_hint'):
            geom = prop['geometry_hint']
        bde = measure_boundary_de2000(src_lab, sb, fg_ink_union, is_ellipse=(geom == 'ellipse'))
        from .canvas_field import _accept_pale_boundary
        if bde < 4.5 and not _accept_pale_boundary(src_lab, sb, fg_ink_union, cleaned_ocr, prop['category_hint'], bde) and prop['source_kind'] in ('edge_wall_cc', 'nested_cc') and prop['category_hint'] != 'scenery':
            continue
        pol = _surface_polarity_hint(src_lab, sb, fg_ink_union)
        n_ocr = sum(1 for ln in cleaned_ocr if _inter_area(sb, ln.clean_bbox) >= 0.50 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]))
        mref = f'anchor:{aid}'
        resolved_mask = pmask if pmask is not None else _box_mask(sb, h, w)
        masks[aid] = resolved_mask
        masks[mref] = resolved_mask
        final_anchors.append(CVAnchor(
            id=aid,
            source_kind=prop['source_kind'],
            category_hint=prop['category_hint'],
            source_bbox=sb,
            mask_ref=mref,
            geometry_hint=geom,
            corner_radius_px=rad_px,
            slant_adj_px=slant_px,
            surface_polarity=pol,  # type: ignore[arg-type]
            boundary_de2000=bde,
            ocr_line_count=n_ocr,
        ))
    page_logos = [p['source_bbox'] for p, _ in asset_items
                  if p['category_hint'] == 'logo' and p['source_bbox'][1] <= 0.16 * h]
    if (theme.master_logo_bbox is None and page_logos
            and all(matching_logo_bounds(page_logos[0], box) for box in page_logos[1:])):
        theme.master_logo_bbox = list(page_logos[0])
    for idx_v, (prop, pmask) in enumerate(asset_items, 1):
        aid = f'v{idx_v:03d}'
        sb = prop['source_bbox']
        if prop['category_hint'] == 'icon' and max(sb[2], sb[3]) <= 24.0 and any(
            _inter_area(sb, sbb) >= 0.45 * min(max(1.0, sb[2] * sb[3]), max(1.0, sbb[2] * sbb[3]))
            for sbb in stripped_bullets
        ):
            continue
        bde = measure_boundary_de2000(src_lab, sb, fg_ink_union, is_ellipse=False)
        pol = _surface_polarity_hint(src_lab, sb, fg_ink_union)
        n_ocr = sum(1 for ln in cleaned_ocr if _inter_area(sb, ln.clean_bbox) >= 0.50 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]))
        mref = f'anchor:{aid}'
        resolved_mask = pmask if pmask is not None else _box_mask(sb, h, w)
        masks[aid] = resolved_mask
        masks[mref] = resolved_mask
        final_anchors.append(CVAnchor(
            id=aid,
            source_kind=prop['source_kind'],
            category_hint=prop['category_hint'],
            source_bbox=sb,
            mask_ref=mref,
            geometry_hint='rect',
            surface_polarity=pol,  # type: ignore[arg-type]
            boundary_de2000=bde,
            ocr_line_count=n_ocr,
        ))
    # Re-number contiguously after any `boundary_de2000 < 4.5` filter
    c_seq = 1
    v_seq = 1
    for a in final_anchors:
        old_id = a.id
        old_ref = a.mask_ref
        if old_id.startswith('c'):
            new_id = f'c{c_seq:03d}'
            c_seq += 1
        else:
            new_id = f'v{v_seq:03d}'
            v_seq += 1
        if new_id != old_id:
            m_arr = masks.pop(old_id, None)
            if old_ref:
                masks.pop(old_ref, None)
            a.id = new_id
            a.mask_ref = f'anchor:{new_id}'
            if m_arr is not None:
                masks[new_id] = m_arr
                masks[a.mask_ref] = m_arr
    _assign_containment_and_grids(final_anchors, cleaned_ocr)
    # Mark suspect_icon_ocr for short 1-2 char non-CJK lines enclosed inside discovered icon anchors
    icon_boxes = [a.source_bbox for a in final_anchors if a.category_hint == 'icon']
    for ln in cleaned_ocr:
        if not ln.suspect_icon_ocr and 1 <= len(ln.text) <= 2 and not any('\u4e00' <= c <= '\u9fff' for c in ln.text) and not ln.text.isdigit():
            if any(_center_in(ln.clean_bbox, ib) and _inter_area(ln.clean_bbox, ib) >= 0.55 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]) for ib in icon_boxes):
                ln.suspect_icon_ocr = True
    pack = CVAnchorPack(
        schema_version='CVAnchorPack/1',
        source_sha256=source_sha256,
        image_size=(w, h),
        theme=theme,
        anchors=final_anchors,
        ocr_lines=cleaned_ocr,
        stripped_bullet_boxes=stripped_bullets,
        static_master_mask_ref=static_ref,
        master_plate_ref=plate_ref,
    )
    if cache_root is not None and source_sha256:
        write(cache_root / f'anchor-pack-{source_sha256[:16]}.json', pack.model_dump())
    return pack, masks
