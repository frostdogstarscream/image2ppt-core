"""perception / canvas_field implementation."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_hex
from ..core.color_lab import rgb_to_lab
from ..core.geometry import clip_box as _clip_box
from ..core.geometry import inter_area as _inter_area
from collections.abc import Sequence
import cv2
import math
import numpy as np


def _estimate_canvas_field_lab(
    src_rgb: np.ndarray,
    src_lab: np.ndarray | None = None,
    excluded_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, str, np.ndarray, bool]:
    """Polarity-agnostic smooth 2D canvas estimator in RGB & Lab.
    Returns `(field_rgb, field_lab, primary_hex, scenery_guard_mask, is_flat)`."""
    h, w = src_rgb.shape[:2]
    lab = src_lab if src_lab is not None else rgb_to_lab(src_rgb)
    if h < 16 or w < 16:
        med = np.median(src_rgb.reshape(-1, 3), axis=0).astype(np.float32)
        f_rgb = np.broadcast_to(med, (h, w, 3)).copy()
        return f_rgb, rgb_to_lab(f_rgb), rgb_to_hex(med), np.zeros((h, w), dtype=bool), True

    m = min(24, max(4, min(h, w) // 20))
    bdr = np.concatenate([
        src_rgb[:m, :].reshape(-1, 3),
        src_rgb[-m:, :].reshape(-1, 3),
        src_rgb[m:-m, :m].reshape(-1, 3),
        src_rgb[m:-m, -m:].reshape(-1, 3),
    ], axis=0)
    quant = (bdr // 4) * 4
    vals, counts = np.unique(quant, axis=0, return_counts=True)
    mode_rgb = vals[counts.argmax()].astype(np.float32)
    near = bdr[np.abs(bdr.astype(np.float32) - mode_rgb).max(axis=1) <= 8.0]
    flat_bg = np.median(near, axis=0).astype(np.float32) if len(near) >= 24 else np.median(bdr, axis=0).astype(np.float32)
    flat_err = float(np.percentile(np.abs(bdr.astype(np.float32) - flat_bg).max(axis=1), 75))
    if np.isfinite(flat_err) and flat_err <= 6.0:
        f_rgb = np.broadcast_to(flat_bg, (h, w, 3)).copy()
        return f_rgb, rgb_to_lab(f_rgb), rgb_to_hex(flat_bg), np.zeros((h, w), dtype=bool), True

    excl = excluded_mask if excluded_mask is not None else np.zeros((h, w), dtype=bool)
    L_chan = lab[..., 0]
    mean5 = cv2.blur(L_chan, (5, 5))
    std5 = np.sqrt(np.maximum(cv2.blur(L_chan * L_chan, (5, 5)) - mean5 * mean5, 0.0))
    smooth_px = (std5 <= 3.0) & (~excl)

    upper_h = max(m + 1, int(0.80 * h))
    margin_mask = np.zeros((h, w), dtype=bool)
    margin_mask[:m, :] = True
    margin_mask[:upper_h, :m] = True
    margin_mask[:upper_h, -m:] = True
    anchor_px = src_rgb[margin_mask & smooth_px]
    if len(anchor_px) < 48:
        anchor_px = src_rgb[:m, :].reshape(-1, 3)
    q_anc = (anchor_px // 4) * 4
    va, ca = np.unique(q_anc, axis=0, return_counts=True)
    mode_anc = va[ca.argmax()].astype(np.float32)
    inliers = anchor_px[np.abs(anchor_px.astype(np.float32) - mode_anc).max(axis=1) <= 22.0]
    ref_rgb = np.median(inliers, axis=0).astype(np.float32) if len(inliers) >= 24 else mode_anc
    ref_lab = rgb_to_lab(ref_rgb)

    cell = 48
    gh = max(2, int(math.ceil(h / cell)))
    gw = max(2, int(math.ceil(w / cell)))
    grid_rgb = np.zeros((gh, gw, 3), dtype=np.float32)
    grid_valid = np.zeros((gh, gw), dtype=bool)
    for gy in range(gh):
        y0, y1 = gy * cell, min(h, (gy + 1) * cell)
        ym = 0.5 * (y0 + y1)
        for gx in range(gw):
            x0, x1 = gx * cell, min(w, (gx + 1) * cell)
            xm = 0.5 * (x0 + x1)
            in_perim = (ym <= 0.15 * h) or (xm <= max(44.0, 0.05 * w)) or (xm >= w - max(44.0, 0.05 * w))
            if not in_perim:
                continue
            sm = smooth_px[y0:y1, x0:x1]
            if int(sm.sum()) < max(16, int(0.18 * (y1 - y0) * (x1 - x0))):
                continue
            med = np.median(src_rgb[y0:y1, x0:x1][sm].astype(np.float32), axis=0)
            if float(delta_e_cie2000(rgb_to_lab(med), ref_lab)) <= 22.0:
                grid_rgb[gy, gx] = med
                grid_valid[gy, gx] = True

    if not grid_valid.any():
        f_rgb = np.broadcast_to(ref_rgb, (h, w, 3)).copy()
    else:
        yy, xx = np.nonzero(grid_valid)
        pts = np.stack([yy, xx], axis=1).astype(np.float32)
        vals_k = grid_rgb[yy, xx]
        for gy in range(gh):
            for gx in range(gw):
                if not grid_valid[gy, gx]:
                    d2 = (pts[:, 0] - gy) ** 2 + (pts[:, 1] - gx) ** 2
                    wgt = 1.0 / np.maximum(d2, 0.25)
                    grid_rgb[gy, gx] = (wgt[:, None] * vals_k).sum(axis=0) / wgt.sum()
        grid_rgb = cv2.GaussianBlur(grid_rgb, (3, 3), 0.8)
        f_rgb = cv2.resize(grid_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    f_lab = rgb_to_lab(f_rgb)
    # Edge-connected textured scenery guard (bottom/corner decorative artwork)
    scenery_guard = np.zeros((h, w), dtype=bool)
    footer_y = int(0.82 * h)
    if h - footer_y >= 16:
        f_de = delta_e_cie2000(lab[footer_y:, :], f_lab[footer_y:, :])
        smooth_card = (std5[footer_y:, :] <= 2.2) & (f_de <= 12.0)
        tex = ((f_de >= 10.0) & (std5[footer_y:, :] > 3.8)) & (~smooth_card)
        if float(tex[-min(6, tex.shape[0]):, :].mean()) >= 0.20:
            n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(
                cv2.dilate(tex.astype(np.uint8), np.ones((5, 5), np.uint8)), 8
            )
            fh_sub = h - footer_y
            for cid in range(1, n_c):
                cy_c, ch_c, cw_c = int(st_c[cid][1]), int(st_c[cid][3]), int(st_c[cid][2])
                if cy_c + ch_c >= fh_sub - 4 and cw_c >= int(0.22 * w):
                    scenery_guard[footer_y:, :][lbl_c == cid] = True
    return f_rgb, f_lab, rgb_to_hex(ref_rgb), scenery_guard, False

def matching_logo_bounds(first: Sequence[float], second: Sequence[float] | None) -> bool:
    """A template logo can extend a local logo only when both identify the same region."""
    if second is None:
        return False
    smaller = min(first[2] * first[3], second[2] * second[3])
    return smaller > 0 and _inter_area(first, second) >= 0.5 * smaller

def expand_logo_bbox_cc(src_rgb: np.ndarray, seed_bbox: Sequence[float]) -> list[float]:
    """Deterministically expand a header brand logo seed outward across nearby ink CCs
    (capturing trailing superscripts/wings such as '5G++' to the right edge)."""
    h, w = src_rgb.shape[:2]
    sb = _clip_box(seed_bbox, w, h)
    sx0, sy0, sw, sh = sb
    sx1, sy1 = sx0 + sw, sy0 + sh
    if sw < 6 or sh < 6:
        return sb

    right_reach = max(sx1 + 96.0, w - 4.0) if sx0 >= 0.55 * w else sx1 + 56.0
    wx0 = max(0, int(math.floor(sx0 - 44.0)))
    wy0 = max(0, int(math.floor(sy0 - 14.0)))
    wx1 = min(w, int(math.ceil(right_reach)))
    wy1 = min(h, int(math.ceil(min(0.22 * h, sy1 + 14.0))) if sy0 <= 0.18 * h else int(math.ceil(sy1 + 14.0)))
    if wx1 - wx0 < 12 or wy1 - wy0 < 10:
        return sb

    win_rgb = src_rgb[wy0:wy1, wx0:wx1]
    win_lab = rgb_to_lab(win_rgb)
    wh, ww = win_lab.shape[:2]

    bdr = np.concatenate([
        win_lab[:2, :].reshape(-1, 3),
        win_lab[-2:, :].reshape(-1, 3),
        win_lab[:, -2:].reshape(-1, 3),
    ], axis=0)
    bg_lab = np.median(bdr, axis=0)
    fg = delta_e_cie2000(win_lab, bg_lab) >= 8.5

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    seed_rel = [sx0 - wx0, sy0 - wy0, sw, sh]
    boxes: list[list[float]] = []
    selected: list[bool] = []
    for cid in range(1, n_cc):
        bx, by, bw_c, bh_c, area = [int(v) for v in stats[cid]]
        if area < 4 or bw_c > int(0.45 * w) or bh_c > int(0.16 * h):
            continue
        # Reject full-span container border lines
        if bw_c >= ww - 4 and bh_c <= 4:
            continue
        cb = [float(bx), float(by), float(bw_c), float(bh_c)]
        boxes.append(cb)
        selected.append(_inter_area(cb, seed_rel) > 0.0)

    if not any(selected):
        return sb

    changed = True
    while changed:
        changed = False
        ux0 = min(b[0] for b, s in zip(boxes, selected) if s)
        uy0 = min(b[1] for b, s in zip(boxes, selected) if s)
        ux1 = max(b[0] + b[2] for b, s in zip(boxes, selected) if s)
        uy1 = max(b[1] + b[3] for b, s in zip(boxes, selected) if s)
        for idx, cb in enumerate(boxes):
            if selected[idx]:
                continue
            cx0, cy0, cw_c, ch_c = cb
            cx1, cy1 = cx0 + cw_c, cy0 + ch_c
            gap_x = max(0.0, max(ux0, cx0) - min(ux1, cx1))
            gap_y = max(0.0, max(uy0, cy0) - min(uy1, cy1))
            if gap_x <= 32.0 and gap_y <= 10.0 and (max(uy1, cy1) - min(uy0, cy0)) <= max(sh * 1.45, 92.0):
                selected[idx] = True
                changed = True

    fx0 = wx0 + min(b[0] for b, s in zip(boxes, selected) if s)
    fy0 = wy0 + min(b[1] for b, s in zip(boxes, selected) if s)
    fx1 = wx0 + max(b[0] + b[2] for b, s in zip(boxes, selected) if s)
    fy1 = wy0 + max(b[1] + b[3] for b, s in zip(boxes, selected) if s)
    return _clip_box([fx0, fy0, fx1 - fx0, fy1 - fy0], w, h)

def measure_boundary_de2000(
    src_lab: np.ndarray,
    bbox: Sequence[float],
    fg_excl_mask: np.ndarray | None = None,
    *,
    is_ellipse: bool = False,
) -> float:
    """Measure perceptual CIEDE2000 boundary contrast of a candidate shape/pad against its
    immediate exterior backdrop while excluding interior foreground ink/icon strokes."""
    h, w = src_lab.shape[:2]
    bx, by, bw, bh = [float(v) for v in bbox[:4]]
    if bw < 3.0 or bh < 3.0:
        return 0.0

    pad_out = max(6, min(14, int(round(0.22 * min(bw, bh))) + 4))
    wx0 = max(0, int(math.floor(bx)) - pad_out)
    wy0 = max(0, int(math.floor(by)) - pad_out)
    wx1 = min(w, int(math.ceil(bx + bw)) + pad_out)
    wy1 = min(h, int(math.ceil(by + bh)) + pad_out)
    if wx1 - wx0 < 6 or wy1 - wy0 < 6:
        return 0.0

    sub_lab = src_lab[wy0:wy1, wx0:wx1]
    excl = fg_excl_mask[wy0:wy1, wx0:wx1] if fg_excl_mask is not None else np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    gy, gx = np.mgrid[wy0:wy1, wx0:wx1]

    if is_ellipse:
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        rx, ry = max(2.0, 0.5 * bw), max(2.0, 0.5 * bh)
        rn = np.hypot((gx - cx) / rx, (gy - cy) / ry)
        outer_m = (rn >= 1.06) & (rn <= 1.06 + pad_out / max(4.0, min(rx, ry))) & (~excl)
        border_m = (rn >= 0.90) & (rn <= 1.05) & (~excl)
        # Exclude central 58% core where frameless icon strokes live
        inner_m = (rn >= 0.58) & (rn < 0.90) & (~excl)
        if int(inner_m.sum()) < 10:
            inner_m = (rn < 0.92) & (~excl)
    else:
        inside = (gx >= bx) & (gx < bx + bw) & (gy >= by) & (gy < by + bh)
        outer_m = (~inside) & (~excl)
        d_edge = np.minimum(
            np.minimum(gx - bx, (bx + bw - 1.0) - gx),
            np.minimum(gy - by, (by + bh - 1.0) - gy),
        )
        border_m = inside & (d_edge <= 2.5) & (~excl)
        if min(bw, bh) >= 28.0:
            ring_hi = min(10.0, 0.24 * min(bw, bh))
            inner_m = inside & (d_edge > 1.5) & (d_edge <= max(4.0, ring_hi)) & (~excl)
        else:
            inner_m = inside & (~excl)

    if int(outer_m.sum()) < 8:
        outer_m = ~((gx >= bx) & (gx < bx + bw) & (gy >= by) & (gy < by + bh))
    if int(outer_m.sum()) == 0:
        return 0.0

    outer_med = np.median(sub_lab[outer_m], axis=0)
    de_surface = 0.0
    if int(inner_m.sum()) >= 6:
        inner_pts = sub_lab[inner_m]
        # Use 35th-65th trimmed median to resist any stray unmasked icon stroke
        inner_med = np.median(inner_pts, axis=0)
        de_surface = float(delta_e_cie2000(inner_med, outer_med))
        # Check if >= 45% of inner ring pixels genuinely differ from outer_med
        frac_diff = float((delta_e_cie2000(inner_pts, outer_med) >= 3.8).mean())
        if frac_diff < 0.35 and min(bw, bh) >= 28.0:
            de_surface = min(de_surface, 3.2)

    de_border = 0.0
    if int(border_m.sum()) >= 12:
        b_de = delta_e_cie2000(sub_lab[border_m], outer_med)
        # Genuine stroked container border spans >= 45% of perimeter
        if float((b_de >= 4.5).mean()) >= 0.45:
            de_border = float(np.percentile(b_de, 60))

    return round(max(de_surface, de_border), 2)

def measure_slant_adj_px(
    src_rgb_or_lab: np.ndarray,
    bbox: Sequence[float],
    *,
    is_lab: bool = False,
    excl_mask: np.ndarray | None = None,
) -> tuple[str | None, float | None]:
    """Measure parallelogram / homePlate slant offset in pixels using a +16px exterior background ring."""
    h, w = src_rgb_or_lab.shape[:2]
    bx, by, bw, bh = [float(v) for v in bbox[:4]]
    if bw < 28.0 or bh < 16.0:
        return None, None

    lab = src_rgb_or_lab if is_lab else rgb_to_lab(src_rgb_or_lab)
    x0, y0 = max(0, int(round(bx))), max(0, int(round(by)))
    x1, y1 = min(w, int(round(bx + bw))), min(h, int(round(by + bh)))
    cw, ch = x1 - x0, y1 - y0
    if cw < 28 or ch < 16:
        return None, None

    pad = 16
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
    win = lab[wy0:wy1, wx0:wx1]
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[max(0, y0 - wy0 - 2):min(wy1 - wy0, y1 - wy0 + 2), max(0, x0 - wx0 - 2):min(wx1 - wx0, x1 - wx0 + 2)] = False
    if excl_mask is not None and excl_mask.shape == (h, w):
        ring_m &= ~excl_mask[wy0:wy1, wx0:wx1]

    if int(ring_m.sum()) >= 16:
        bg_lab = np.median(win[ring_m], axis=0)
    else:
        patch0 = lab[y0:y1, x0:x1]
        corners = np.vstack([
            patch0[:3, :3].reshape(-1, 3),
            patch0[:3, -3:].reshape(-1, 3),
            patch0[-3:, :3].reshape(-1, 3),
            patch0[-3:, -3:].reshape(-1, 3),
        ])
        bg_lab = np.median(corners, axis=0)

    fg = delta_e_cie2000(lab[y0:y1, x0:x1], bg_lab) >= 9.0
    if excl_mask is not None and excl_mask.shape == (h, w):
        fg &= ~excl_mask[y0:y1, x0:x1]
        fg_eval_denom = max(1, int((~excl_mask[y0:y1, x0:x1]).sum()))
        fg_frac = float(fg.sum()) / float(fg_eval_denom)
    else:
        fg_frac = float(fg.mean())
    if fg_frac < 0.58:
        return None, None

    top_rows = fg[max(1, int(ch * 0.12)):max(2, int(ch * 0.28)), :]
    mid_rows = fg[max(1, int(ch * 0.42)):max(2, int(ch * 0.58)), :]
    bot_rows = fg[max(1, int(ch * 0.72)):max(2, int(ch * 0.88)), :]
    tx = np.nonzero(top_rows.any(axis=0))[0]
    mx = np.nonzero(mid_rows.any(axis=0))[0]
    bx_idx = np.nonzero(bot_rows.any(axis=0))[0]
    if len(tx) < 8 or len(bx_idx) < 8:
        return None, None

    dx_left = float(tx[0]) - float(bx_idx[0])
    dx_right = float(tx[-1]) - float(bx_idx[-1])
    top_w = float(tx[-1] - tx[0])
    bot_w = float(bx_idx[-1] - bx_idx[0])
    if (
        ((dx_left >= 5.0 and dx_right >= 5.0) or (dx_left <= -5.0 and dx_right <= -5.0))
        and abs(dx_left - dx_right) <= 5.0
        and abs(top_w - bot_w) <= max(8.0, 0.08 * cw)
    ):
        slant = abs(0.5 * (dx_left + dx_right))
        adj = round(min(min(cw * 0.35, ch * 0.85), max(6.0, slant)), 1)
        return 'parallelogram', adj

    if len(mx) >= 8 and abs(dx_left) <= 4.0:
        taper_top = float(mx[-1]) - float(tx[-1])
        taper_bot = float(mx[-1]) - float(bx_idx[-1])
        right_peak = float(mx[-1]) - max(float(tx[-1]), float(bx_idx[-1]))
        if right_peak >= 6.0 and abs(taper_top - taper_bot) <= 5.0:
            adj = round(min(cw * 0.35, max(6.0, right_peak)), 1)
            return 'homePlate', adj

    return None, None


def _pale_container_candidates(lab, field, ink, guard, ocr):
    """Recall low-contrast corporate surfaces independently of strong edge walls."""
    selected = (delta_e_cie2000(lab, field) >= 3) & (np.linalg.norm(lab[...,1:],axis=2) >= 3.8) & ~ink & ~guard
    closed = cv2.morphologyEx(selected.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    result = []
    for ident in range(1,count):
        x,y,w,h,area = map(int,stats[ident])
        box = [float(x),float(y),float(w),float(h)]
        if w*h > .42*lab.shape[0]*lab.shape[1] or measure_boundary_de2000(lab, box, ink) < 2.6:
            continue
        n_ocr = sum(_inter_area(box,t.clean_bbox) >= .5*t.clean_bbox[2]*t.clean_bbox[3] for t in ocr)
        pixels = lab[y:y+h,x:x+w,0][~ink[y:y+h,x:x+w]]
        if w >= 120 and h >= 32 and area >= .72*w*h and n_ocr and len(pixels) and np.subtract(*np.percentile(pixels,[75,25])) <= 14:
            result.append((dict(source_kind='nested_cc',category_hint='pill_or_banner' if w > 3*h else 'container',
                source_bbox=box,ocr_line_count=n_ocr),labels == ident))
    return result


def _accept_pale_boundary(lab, box, ink, ocr, category, boundary):
    x,y,w,h = map(round,box)
    pixels = lab[max(0,y):y+h,max(0,x):x+w,0][~ink[max(0,y):y+h,max(0,x):x+w]]
    return (boundary >= 2.8 and category in ('container','pill_or_banner') and w >= 80 and h >= 28
        and any(_inter_area(box,t.clean_bbox) >= .5*t.clean_bbox[2]*t.clean_bbox[3] for t in ocr)
        and len(pixels) >= 12 and np.subtract(*np.percentile(pixels,[75,25])) <= 14)
