"""Materialize typed anchor records from measured source components."""
from __future__ import annotations
from .ocr_hygiene import is_text_stroke_ghost_anchor
from ..contracts import CVAnchor
from ..core.color_lab import delta_e_cie2000
from ..core.geometry import box_mask as _box_mask
from ..core.geometry import inter_area as _inter_area
from ..perception.canvas_field import matching_logo_bounds
from ..perception.canvas_field import measure_boundary_de2000
from ..perception.canvas_field import measure_slant_adj_px
from collections.abc import Sequence
import math
import numpy as np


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
    if 0.78 <= aspect <= 1.28 and min(cw, ch) <= 220:
        gy, gx = np.mgrid[0:ch, 0:cw]
        ell = (((gx - 0.5 * (cw - 1)) / max(1.0, 0.5 * cw)) ** 2 + ((gy - 0.5 * (ch - 1)) / max(1.0, 0.5 * ch)) ** 2) <= 1.0
        inter = int((fg & ell).sum())
        uni = int((fg | ell).sum())
        corners_empty = sum(not bool(fg[ry, rx]) for ry in (0, 1, ch - 2, ch - 1) for rx in (0, 1, cw - 2, cw - 1))
        if uni > 0 and (inter / float(uni)) >= 0.80 and corners_empty >= 10:
            return 'ellipse', None, None
    top_corner_bg = int((~fg[:min(6, ch // 3), :min(6, cw // 4)]).sum()) + int((~fg[:min(6, ch // 3), -min(6, cw // 4):]).sum())
    bot_corner_fg = int(fg[-min(4, ch // 4):, :min(6, cw // 4)].sum()) + int(fg[-min(4, ch // 4):, -min(6, cw // 4):].sum())
    if cw >= 80 and ch >= 24 and top_corner_bg >= 10 and bot_corner_fg >= max(16, int(0.80 * 2 * min(4, ch // 4) * min(6, cw // 4))):
        if y1 + 6 < h and y1 >= 4:
            below_de = float(np.median(delta_e_cie2000(src_lab[y1 + 2:y1 + 6, x0 + 6:x1 - 6], src_lab[y1 - 4:y1 - 1, x0 + 6:x1 - 6].mean(axis=0))))
            if below_de >= 8.0:
                return 'round2SameRect', round(min(24.0, 0.22 * min(cw, ch)), 1), None
    if top_corner_bg >= 6:
        est_r = round(min(0.5 * min(cw, ch), max(6.0, math.sqrt(top_corner_bg * 2.2))), 1)
        return 'roundRect', est_r, None
    return 'rect', 0.0, None


def _materialize_detected_anchors(
    shape_items, src_lab, fg_ink_union, cleaned_ocr, final_anchors, h, w, masks, asset_items, theme,
    stripped_bullets,
):
    for idx_c, (prop, pmask) in enumerate(shape_items, 1):
        sb = prop['source_bbox']
        geom, rad_px, slant_px = _detect_corner_geometry(src_lab, sb, fg_ink_union)
        if prop.get('geometry_hint'):
            geom = prop['geometry_hint']
        bde = measure_boundary_de2000(src_lab, sb, fg_ink_union, is_ellipse=(geom == 'ellipse'))
        if is_text_stroke_ghost_anchor(src_lab, sb, fg_ink_union, cleaned_ocr, prop['category_hint'], prop['source_kind'], boundary_de2000=bde):
            continue
        from .canvas_field import _accept_pale_boundary
        if bde < 4.5 and not _accept_pale_boundary(src_lab, sb, fg_ink_union, cleaned_ocr, prop['category_hint'], bde) and prop['source_kind'] in ('edge_wall_cc', 'nested_cc') and prop['category_hint'] != 'scenery':
            continue
        aid = f'c{len(final_anchors) + 1:03d}'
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
