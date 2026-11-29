"""Expanded native shape discovery & fitting (gradients, preset geometries, white bordered cards, bar series).

Operates strictly within the existing SlideIR `shape` contract (`rect`, `roundRect`,
`ellipse`, `line`, `pentagon`, `chevron`, `fill_gradient`) without modifying the
fixed compiler. Enforces hard safety invariants: never erases unmodeled icons or
unresolved text, while allowing bounded visual tolerances from `tolerance_config`.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from ..contracts import CustomCommand, CustomPath, Gradient, GradientStop, Shadow
from ..tolerance_config import load_tolerance_config


def _build_homeplate_custom_path(
    width: float,
    height: float,
    shoulder_x: float,
    r_tl: float = 0.0,
    r_bl: float = 0.0,
) -> list[CustomPath]:
    """Build exact right-pointing homePlate polygon (OOXML `pentagon` is an upward house)."""
    w = max(2.0, float(width))
    h = max(2.0, float(height))
    sx = max(0.0, min(w, float(shoulder_x)))
    r_tl = max(0.0, min(0.45 * h, 0.45 * sx, float(r_tl)))
    r_bl = max(0.0, min(0.45 * h, 0.45 * sx, float(r_bl)))
    k = 0.55228475
    cmds: list[CustomCommand] = [
        CustomCommand(type='moveTo', x=round(r_tl, 2) if r_tl >= 2.0 else 0.0, y=0.0),
        CustomCommand(type='lineTo', x=round(sx, 2), y=0.0),
        CustomCommand(type='lineTo', x=round(w, 2), y=round(h * 0.5, 2)),
        CustomCommand(type='lineTo', x=round(sx, 2), y=round(h, 2)),
    ]
    if r_bl >= 2.0:
        cmds.append(CustomCommand(type='lineTo', x=round(r_bl, 2), y=round(h, 2)))
        cmds.append(CustomCommand(
            type='cubicBezierTo',
            x1=round(r_bl * (1.0 - k), 2), y1=round(h, 2),
            x2=0.0, y2=round(h - r_bl * (1.0 - k), 2),
            x=0.0, y=round(h - r_bl, 2),
        ))
    else:
        cmds.append(CustomCommand(type='lineTo', x=0.0, y=round(h, 2)))
    if r_tl >= 2.0:
        cmds.append(CustomCommand(type='lineTo', x=0.0, y=round(r_tl, 2)))
        cmds.append(CustomCommand(
            type='cubicBezierTo',
            x1=0.0, y1=round(r_tl * (1.0 - k), 2),
            x2=round(r_tl * (1.0 - k), 2), y2=0.0,
            x=round(r_tl, 2), y=0.0,
        ))
    else:
        cmds.append(CustomCommand(type='lineTo', x=0.0, y=0.0))
    cmds.append(CustomCommand(type='close'))
    return [CustomPath(width=round(w, 2), height=round(h, 2), commands=cmds)]


def _build_left_cap_custom_path(
    width: float,
    height: float,
    r_tl: float = 0.0,
    r_bl: float = 0.0,
) -> list[CustomPath]:
    """Build rectangle with optional rounded top-left / bottom-left corners and flat right join."""
    w = max(2.0, float(width))
    h = max(2.0, float(height))
    r_tl = max(0.0, min(0.45 * h, 0.45 * w, float(r_tl)))
    r_bl = max(0.0, min(0.45 * h, 0.45 * w, float(r_bl)))
    k = 0.55228475
    cmds: list[CustomCommand] = [
        CustomCommand(type='moveTo', x=round(r_tl, 2) if r_tl >= 2.0 else 0.0, y=0.0),
        CustomCommand(type='lineTo', x=round(w, 2), y=0.0),
        CustomCommand(type='lineTo', x=round(w, 2), y=round(h, 2)),
    ]
    if r_bl >= 2.0:
        cmds.append(CustomCommand(type='lineTo', x=round(r_bl, 2), y=round(h, 2)))
        cmds.append(CustomCommand(
            type='cubicBezierTo',
            x1=round(r_bl * (1.0 - k), 2), y1=round(h, 2),
            x2=0.0, y2=round(h - r_bl * (1.0 - k), 2),
            x=0.0, y=round(h - r_bl, 2),
        ))
    else:
        cmds.append(CustomCommand(type='lineTo', x=0.0, y=round(h, 2)))
    if r_tl >= 2.0:
        cmds.append(CustomCommand(type='lineTo', x=0.0, y=round(r_tl, 2)))
        cmds.append(CustomCommand(
            type='cubicBezierTo',
            x1=0.0, y1=round(r_tl * (1.0 - k), 2),
            x2=round(r_tl * (1.0 - k), 2), y2=0.0,
            x=round(r_tl, 2), y=0.0,
        ))
    else:
        cmds.append(CustomCommand(type='lineTo', x=0.0, y=0.0))
    cmds.append(CustomCommand(type='close'))
    return [CustomPath(width=round(w, 2), height=round(h, 2), commands=cmds)]


def hex_rgb(rgb: np.ndarray) -> str:
    vals = np.clip(np.rint(rgb), 0, 255).astype(int)
    return ''.join(f'{int(v):02X}' for v in vals[:3])


def estimate_canvas_bg_flat(plate: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = plate.shape[:2]
    m = min(24, max(4, min(h, w) // 20))
    border = np.concatenate([
        plate[:m, :].reshape(-1, 3),
        plate[-m:, :].reshape(-1, 3),
        plate[m:-m, :m].reshape(-1, 3),
        plate[m:-m, -m:].reshape(-1, 3),
    ], axis=0)
    quant = (border // 2) * 2
    vals, counts = np.unique(quant, axis=0, return_counts=True)
    mode_q = vals[counts.argmax()].astype(float)
    near = border[np.abs(border.astype(float) - mode_q).max(1) <= 6.0]
    bg = np.median(near, axis=0) if len(near) >= 32 else np.median(border, axis=0)
    err = float(np.percentile(np.abs(border.astype(float) - bg).max(1), 75))
    return bg, err


def estimate_canvas_field(
    plate: np.ndarray,
    excluded_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str, np.ndarray, bool]:
    """Return (canvas_field_float_HxWx3, background_hex, scenery_guard_HxW, is_flat).

    When the 4-edge border is uniform (`err <= 6.0`), returns a flat field identical
    to legacy `_estimate_canvas_bg`. When the slide has a smooth sky gradient and/or
    decorative bottom banner (e.g. cityscape silhouette), builds a smooth 2D canvas
    background field and marks non-card footer scenery in `scenery_guard`.
    """
    h, w = plate.shape[:2]
    flat_bg, flat_err = estimate_canvas_bg_flat(plate)
    if np.isfinite(flat_err) and flat_err <= 6.0:
        field = np.broadcast_to(flat_bg.astype(np.float32), (h, w, 3)).copy()
        return field, hex_rgb(flat_bg), np.zeros((h, w), dtype=bool), True

    excl = excluded_mask if excluded_mask is not None else np.zeros((h, w), dtype=bool)
    gray = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean5 = cv2.blur(gray, (5, 5))
    std5 = np.sqrt(np.maximum(cv2.blur(gray * gray, (5, 5)) - mean5 * mean5, 0.0))
    smooth_px = (std5 <= 4.5) & (~excl)

    # Anchor reference color on top + upper-side margins (y < 0.78 * h).
    m = min(28, max(6, min(h, w) // 24))
    upper_h = max(m + 1, int(0.78 * h))
    margin_mask = np.zeros((h, w), dtype=bool)
    margin_mask[:m, :] = True
    margin_mask[:upper_h, :m] = True
    margin_mask[:upper_h, -m:] = True
    anchor_px = plate[margin_mask & smooth_px]
    if len(anchor_px) < 64:
        anchor_px = plate[:m, :].reshape(-1, 3)
    quant = (anchor_px // 4) * 4
    vals, counts = np.unique(quant, axis=0, return_counts=True)
    mode_rgb = vals[counts.argmax()].astype(np.float32)
    inliers = anchor_px[np.abs(anchor_px.astype(np.float32) - mode_rgb).max(1) <= 18.0]
    ref_rgb = np.median(inliers, axis=0).astype(np.float32) if len(inliers) >= 32 else mode_rgb

    # Coarse grid interpolation of smooth background cells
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
            # Only anchor gradient canvas on slide perimeter margins so white interior cards never pollute sky field.
            in_perimeter_margin = (ym <= 0.14 * h) or (xm <= max(44.0, 0.04 * w)) or (xm >= w - max(44.0, 0.04 * w))
            if not in_perimeter_margin:
                continue
            sm = smooth_px[y0:y1, x0:x1]
            if int(sm.sum()) < max(24, int(0.20 * (y1 - y0) * (x1 - x0))):
                continue
            px = plate[y0:y1, x0:x1][sm].astype(np.float32)
            med = np.median(px, axis=0)
            if float(np.abs(med - ref_rgb).max()) <= 24.0:
                grid_rgb[gy, gx] = med
                grid_valid[gy, gx] = True

    if not grid_valid.any():
        field = np.broadcast_to(ref_rgb, (h, w, 3)).copy()
    else:
        yy, xx = np.nonzero(grid_valid)
        known_pts = np.stack([yy, xx], axis=1).astype(np.float32)
        known_vals = grid_rgb[yy, xx]
        for gy in range(gh):
            for gx in range(gw):
                if not grid_valid[gy, gx]:
                    d2 = (known_pts[:, 0] - gy) ** 2 + (known_pts[:, 1] - gx) ** 2
                    wgt = 1.0 / np.maximum(d2, 0.25)
                    grid_rgb[gy, gx] = (wgt[:, None] * known_vals).sum(axis=0) / wgt.sum()
        grid_rgb = cv2.GaussianBlur(grid_rgb, (3, 3), 0.8)
        field = cv2.resize(grid_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    # Scenery guard: protect bottom/edge decorative artwork (e.g. cityscape footer)
    scenery_guard = np.zeros((h, w), dtype=bool)
    footer_y = int(0.895 * h)
    footer_diff = np.abs(plate[footer_y:, :].astype(np.float32) - field[footer_y:, :]).max(2)
    smooth_card_px = (std5[footer_y:, :] <= 2.8) & (footer_diff <= 14.0)
    footer_tex = ((footer_diff > 15.0) | (std5[footer_y:, :] > 5.5)) & (~smooth_card_px)
    if float(footer_tex[-6:, :].mean()) >= 0.25:
        n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(footer_tex.astype('uint8'), np.ones((5, 5), np.uint8)), 8
        )
        f_h = h - footer_y
        for cid in range(1, n_c):
            cy = int(stats_c[cid][1])
            ch = int(stats_c[cid][3])
            cw = int(stats_c[cid][2])
            if cy + ch >= f_h - 4 and cw >= int(0.25 * w):
                scenery_guard[footer_y:, :][lbl_c == cid] = True
        if scenery_guard.any():
            scenery_guard = cv2.dilate(scenery_guard.astype('uint8'), np.ones((3, 3), np.uint8)) > 0

    return field, hex_rgb(ref_rgb), scenery_guard, False


def _split_two_tone_ribbon(plate: np.ndarray, box: list[int]) -> list[tuple[str, list[int]]]:
    """Keep clean two-tone pentagon/chevron ribbons intact for atomic pair fitting; split flat two-part bars."""
    x, y, w, h = box
    if w < 110 or h < 22 or h > 180 or w < 1.8 * h:
        return [('box', box)]
    crop = plate[y:y + h, x:x + w].astype(np.float32)
    iy0, iy1 = max(2, h // 6), min(h - 2, h - h // 6)
    if iy1 - iy0 < 8:
        return [('box', box)]
    band = crop[iy0:iy1, :, :]
    # Measure column-to-column color step consistent across vertical rows
    col_med = np.median(band, axis=0)  # (w, 3)
    step = np.abs(col_med[2:] - col_med[:-2]).max(axis=1)  # len w-2, index i -> x_local = i+1
    margin_x = max(22, int(0.16 * w))
    if w - 2 * margin_x < 16:
        return [('box', box)]
    search = step[margin_x - 1:w - margin_x - 1]
    if len(search) == 0 or float(search.max()) < 22.0:
        return [('box', box)]
    split_local = int(search.argmax()) + margin_x
    left_med = np.median(col_med[max(4, split_local - 24):max(5, split_local - 3)], axis=0)
    right_med = np.median(col_med[min(w - 5, split_local + 3):min(w - 4, split_local + 24)], axis=0)
    if float(np.abs(left_med - right_med).max()) < 22.0:
        return [('box', box)]
    # Verify vertical straightness of the color step across rows
    d_left = np.abs(band[:, max(0, split_local - 4):split_local, :] - left_med).max(axis=2)
    d_right = np.abs(band[:, split_local + 1:min(w, split_local + 5), :] - right_med).max(axis=2)
    if float(np.percentile(d_left, 80)) > 16.0 or float(np.percentile(d_right, 80)) > 16.0:
        return [('box', box)]
    # Verify each half is internally uniform (do not split textured/erased boxes)
    l_half = band[:, max(4, split_local // 4):max(5, split_local - 3), :]
    r_half = band[:, min(w - 5, split_local + 3):max(split_local + 6, w - max(18, h // 2)), :]
    l_uniform = not l_half.size or float(np.percentile(np.abs(l_half - left_med).max(axis=2), 85)) <= 12.0
    r_uniform = not r_half.size or float(np.percentile(np.abs(r_half - right_med).max(axis=2), 85)) <= 12.0
    if not l_uniform:
        return [('box', box)]
    if not r_uniform:
        # Wide multi-cell row (e.g. P04 matrix row) with a uniform high-contrast left row-head cap:
        # emit the uniform left cap independently so it upgrades cleanly to a native shape.
        if w >= 480 and 50 <= split_local <= 260 and float(np.abs(left_med - right_med).max()) >= 28.0:
            return [('box', [x, y, split_local, h]), ('box', [x + split_local, y, w - split_local, h])]
        return [('box', box)]
    # Keep pentagon/chevron ribbons intact so `try_fit_two_tone_ribbon_pair` emits both layers atomically
    par_ref = np.median(crop[:, -2:, :].reshape(-1, 3), axis=0)
    if _detect_preset_geometry(crop, np.broadcast_to(par_ref, crop.shape), np.zeros((h, w), dtype=bool)) is not None:
        return [('box', box)]
    return [
        ('box', [x, y, split_local, h]),
        ('box', [x + split_local, y, w - split_local, h]),
    ]


def _left_corner_sky_ext(
    crop: np.ndarray,
    parent_f: np.ndarray,
    left_fill_rgb: np.ndarray,
    cs_l: int,
) -> np.ndarray:
    """Detect exterior card-corner sky pixels at top-left / bottom-left of a flush-left ribbon.

    When a blue ribbon sits flush against a rounded card corner inside a header band, the
    corner pixels outside the card are canvas sky (e.g. [243,249,254]) rather than the
    header band parent ([225,238,252]). Those pixels differ from `parent_f` by ~15-22 RGB
    but are far from the ribbon fill (`left_fill_rgb`) and connected to `(0, 0)` or `(0, h-1)`.
    """
    h, w = crop.shape[:2]
    sky_ext = np.zeros((h, w), dtype=bool)
    if cs_l < 3 or cs_l > min(h, w):
        return sky_ext
    lf = np.asarray(left_fill_rgb, dtype=np.float64).reshape(1, 1, 3)
    par_med = np.median(parent_f.reshape(-1, 3), axis=0)
    if float(np.abs(lf.reshape(3) - par_med).max()) < 35.0:
        return sky_ext
    lf_luma = float(lf.mean())
    par_luma = float(par_med.mean())
    for cy0, seed_y in ((0, 0), (h - cs_l, cs_l - 1)):
        sub = crop[cy0:cy0 + cs_l, :cs_l]
        sub_par = parent_f[cy0:cy0 + cs_l, :cs_l]
        d_fill = np.abs(sub - lf).max(2)
        d_par = np.abs(sub - sub_par).max(2)
        brighter_than_fill = (sub.mean(2) >= par_luma - 8.0) and (lf_luma <= par_luma - 24.0) if False else (
            (sub.mean(2) >= sub_par.mean(2) - 8.0) & (lf_luma <= par_luma - 24.0)
        )
        is_ext_cand = (d_fill > 26.0) & ((d_par <= 34.0) | brighter_than_fill)
        if not is_ext_cand[seed_y, 0]:
            continue
        bar = (~is_ext_cand).astype(np.uint8)
        ff = bar.copy()
        ff_mask = np.zeros((cs_l + 2, cs_l + 2), np.uint8)
        cv2.floodFill(ff, ff_mask, (0, seed_y), 2)
        sky_ext[cy0:cy0 + cs_l, :cs_l] |= (ff == 2)
    return sky_ext


def try_fit_two_tone_ribbon_pair(
    work_plate: np.ndarray,
    box: list[int],
    parent_patch: np.ndarray,
    direct_children_mask_local: np.ndarray,
) -> list[dict] | None:
    """Fit a two-tone right-pointing ribbon into disjoint side-by-side shapes `(left_cap, right_body)`."""
    x, y, w, h = box
    if w < 110 or h < 22 or h > 180 or w < 1.8 * h:
        return None
    crop = work_plate[y:y + h, x:x + w].astype(np.float64)
    parent_f = parent_patch.astype(np.float64) if parent_patch.ndim == 3 else np.broadcast_to(
        np.asarray(parent_patch, dtype=np.float64), (h, w, 3)
    )
    preset = _detect_preset_geometry(crop, parent_f, direct_children_mask_local)
    if preset is None:
        return None
    geometry, _, ext_mask, _, tip_w = preset
    if geometry not in ('custom', 'homePlate', 'pentagon', 'chevron') or tip_w is None:
        return None
    shoulder_x = float(w) - float(tip_w)
    iy0, iy1 = max(2, h // 6), min(h - 2, h - h // 6)
    if iy1 - iy0 < 8:
        return None
    band = crop[iy0:iy1, :, :]
    col_med = np.median(band, axis=0)
    step = np.abs(col_med[2:] - col_med[:-2]).max(axis=1)
    margin_x = max(22, int(0.16 * w))
    if w - 2 * margin_x < 16:
        return None
    search = step[margin_x - 1:w - margin_x - 1]
    if len(search) == 0 or float(search.max()) < 22.0:
        return None
    split_local = int(search.argmax()) + margin_x
    if split_local < 20 or w - split_local < 40 or float(split_local) >= float(shoulder_x) - 6.0:
        return None

    in_mask = (~ext_mask) & (~direct_children_mask_local)
    perim = np.zeros((h, w), dtype=bool)
    perim[:2, :] = perim[-2:, :] = perim[:, :2] = perim[:, -2:] = True
    cr = min(8, max(4, h // 6))
    perim[:cr, :cr] = perim[-cr:, :cr] = True
    tip_cut = max(split_local + 12, w - h // 2)
    l_interior = in_mask & (~perim)
    l_interior[:, max(1, split_local - 3):] = False
    r_interior = in_mask & (~perim)
    r_interior[:, :min(w - 1, split_local + 3)] = False
    r_interior[:, min(w - 1, tip_cut):] = False
    if int(l_interior.sum()) < 24 or int(r_interior.sum()) < 24:
        return None

    l_rgb = np.rint(np.median(crop[l_interior], axis=0)).astype(int)
    r_rgb = np.rint(np.median(crop[r_interior], axis=0)).astype(int)
    if float(np.abs(l_rgb - r_rgb).max()) < 22.0:
        return None
    par_med = np.median(parent_f.reshape(-1, 3), axis=0)
    if float(np.abs(l_rgb - par_med).max()) < 18.0 or float(np.abs(r_rgb - par_med).max()) < 18.0:
        return None

    crop_l = crop[:, :split_local]
    l_int_sub = l_interior[:, :split_local]
    l_p95 = float(np.percentile(np.abs(crop_l[l_int_sub] - l_rgb.astype(float)).max(1), 95))
    l_grad = None
    l_pred_cap = np.broadcast_to(l_rgb.astype(float), (h, split_local, 3)).copy()
    if l_p95 > 16.0:
        g_res = _fit_linear_gradient(crop_l, l_int_sub, 18.0)
        if g_res is None:
            return None
        l_pred_cap, l_p95, l_grad = g_res
        l_rgb = np.clip(np.rint(np.median(l_pred_cap[l_int_sub], axis=0)).astype(int), 0, 255)

    crop_r = crop[:, split_local:]
    r_int_sub = r_interior[:, split_local:]
    r_p95 = float(np.percentile(np.abs(crop_r[r_int_sub] - r_rgb.astype(float)).max(1), 95))
    r_grad = None
    r_pred_body = np.broadcast_to(r_rgb.astype(float), (h, w - split_local, 3)).copy()
    if r_p95 > 16.0:
        g_res = _fit_linear_gradient(crop_r, r_int_sub, 18.0)
        if g_res is None:
            return None
        r_pred_body, r_p95, r_grad = g_res
        r_rgb = np.clip(np.rint(np.median(r_pred_body[r_int_sub], axis=0)).astype(int), 0, 255)

    comb_pred = np.concatenate([l_pred_cap, r_pred_body], axis=1)
    alt_pred = np.concatenate([
        np.broadcast_to(r_rgb.astype(float), (h, split_local, 3)),
        np.broadcast_to(l_rgb.astype(float), (h, w - split_local, 3)),
    ], axis=1)
    par_seg = _segment_max_err(crop, parent_f, comb_pred)
    seam_seg = _segment_max_err(crop, comb_pred, alt_pred)
    inside_all = (~ext_mask) & (~direct_children_mask_local)
    unexp = (
        inside_all
        & (~perim)
        & (np.abs(crop - comb_pred).max(2) > 16.0)
        & (np.minimum(par_seg, seam_seg) > 18.0)
    )
    if float(unexp.mean()) > 0.045:
        return None

    cs_l = min(14, max(4, h // 4), max(4, split_local // 2))
    sky_ext = _left_corner_sky_ext(crop, parent_f, l_rgb.astype(np.float64), cs_l)
    if sky_ext.any():
        ext_mask = ext_mask | sky_ext
    tl_bg = int(ext_mask[:cs_l, :cs_l].sum())
    bl_bg = int(ext_mask[h - cs_l:, :cs_l].sum())
    r_tl = min(16.0, 0.45 * h, 0.45 * split_local, float(round(math.sqrt(tl_bg / 0.2146)))) if tl_bg >= 4 else 0.0
    r_bl = min(16.0, 0.45 * h, 0.45 * split_local, float(round(math.sqrt(bl_bg / 0.2146)))) if bl_bg >= 4 else 0.0
    if r_tl >= 3.0 or r_bl >= 3.0:
        yy_c, xx_c = np.mgrid[:h, :w]
        if r_tl >= 3.0:
            ext_mask = ext_mask | (
                (yy_c < r_tl) & (xx_c < r_tl)
                & (((xx_c - r_tl) ** 2 + (yy_c - r_tl) ** 2) > (r_tl + 0.5) ** 2)
            )
        if r_bl >= 3.0:
            ext_mask = ext_mask | (
                (yy_c > h - 1 - r_bl) & (xx_c < r_bl)
                & (((xx_c - r_bl) ** 2 + (yy_c - (h - 1 - r_bl)) ** 2) > (r_bl + 0.5) ** 2)
            )
    cap_geom = 'custom' if (r_tl >= 3.0 or r_bl >= 3.0) else 'rect'
    cap_paths = _build_left_cap_custom_path(float(split_local), float(h), r_tl, r_bl) if cap_geom == 'custom' else None
    body_tip_w = max(4.0, float(w) - float(shoulder_x))

    erase_mask = ((~ext_mask) | direct_children_mask_local) & (~sky_ext)
    return [
        {
            'geometry': cap_geom,
            'custom_paths': cap_paths,
            'fill': hex_rgb(l_rgb),
            'fill_rgb': l_rgb,
            'fill_gradient': l_grad,
            'pred_fill': l_pred_cap,
            'line_color': hex_rgb(l_rgb),
            'line_width_pt': 0.0,
            'corner_radius_px': None,
            'adj_px': None,
            'bbox_offset_local': [0.0, 0.0, float(split_local), float(h)],
            'erase_mask_local': erase_mask[:, :split_local],
            'full_erase_mask_local': erase_mask,
        },
        {
            'geometry': 'homePlate',
            'custom_paths': None,
            'fill': hex_rgb(r_rgb),
            'fill_rgb': r_rgb,
            'fill_gradient': r_grad,
            'pred_fill': r_pred_body,
            'line_color': hex_rgb(r_rgb),
            'line_width_pt': 0.0,
            'corner_radius_px': None,
            'adj_px': body_tip_w,
            'bbox_offset_local': [float(split_local), 0.0, float(w - split_local), float(h)],
            'erase_mask_local': erase_mask[:, split_local:],
        },
    ]


def _split_bar_series_on_baseline(
    plate: np.ndarray,
    parent_field: np.ndarray,
    box: list[int],
) -> list[tuple[str, list[int]]] | None:
    """Detect >=3 aligned vertical bars resting on a thin horizontal baseline and split them cleanly."""
    x, y, w, h = box
    if w < 140 or h < 60:
        return None
    crop = plate[y:y + h, x:x + w].astype(np.float32)
    bg = parent_field[y:y + h, x:x + w].astype(np.float32)
    fg = np.abs(crop - bg).max(2) > 11.0
    row_cov = fg.mean(axis=1)
    # Look for a thin horizontal baseline near the bottom (last 18 pixels)
    bot_band = row_cov[max(0, h - 18):]
    high_rows = np.where(bot_band >= 0.65)[0]
    if len(high_rows) == 0 or len(high_rows) > 8:
        return None
    base_y0_local = max(0, h - 18) + int(high_rows.min())
    base_y1_local = max(0, h - 18) + int(high_rows.max()) + 1
    if base_y0_local < 32:
        return None

    above = fg[:max(1, base_y0_local - 1), :]
    n_c, _, stats_c, _ = cv2.connectedComponentsWithStats(above.astype('uint8'), 8)
    bars: list[list[int]] = []
    other_parts: list[tuple[str, list[int]]] = []
    for cid in range(1, n_c):
        bx, by, bw, bh, area = [int(v) for v in stats_c[cid]]
        if area < 80:
            continue
        fill_ratio = area / float(max(1, bw * bh))
        touches_baseline = (by + bh) >= base_y0_local - 4
        if touches_baseline and bw >= 14 and bh >= 16 and fill_ratio >= 0.82:
            bars.append([x + bx, y + by, bw, bh])
        elif area >= 150:
            other_parts.append(('asset_curve', [x + bx, y + by, bw, bh]))

    if len(bars) < 3:
        return None
    # Verify bars have comparable widths (e.g. uniform column chart bars)
    widths = [b[2] for b in bars]
    med_w = float(np.median(widths))
    if sum(abs(bw - med_w) <= max(6.0, 0.25 * med_w) for bw in widths) < 3:
        return None

    base_xs = np.where(fg[base_y0_local:base_y1_local, :].any(axis=0))[0]
    lx0 = x + int(base_xs.min()) if len(base_xs) else x
    lw = int(base_xs.max() - base_xs.min() + 1) if len(base_xs) else w
    baseline_h = max(3, base_y1_local - base_y0_local)
    out: list[tuple[str, list[int]]] = [('line', [lx0, y + base_y0_local, lw, baseline_h])]
    for b in sorted(bars, key=lambda item: item[0]):
        out.append(('box', b))
    out.extend(other_parts)
    return out


def discover_bordered_cards(
    plate: np.ndarray,
    scenery_guard: np.ndarray,
) -> list[tuple[str, list[int]]]:
    """Find axis-aligned white/subtle-fill cards bounded by 1px strokes or shadow edges."""
    h, w = plate.shape[:2]
    gray = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 4.0

    h_edge = ((gy > 1.35) & (gx < 1.8) & (~scenery_guard)).astype('uint8')
    v_edge = ((gx > 1.35) & (gy < 1.8) & (~scenery_guard)).astype('uint8')

    h_long = cv2.morphologyEx(h_edge, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (52, 1)))
    v_long = cv2.morphologyEx(v_edge, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 38)))

    def _extract_chambers(wall_mask: np.ndarray, seen: list[list[int]], *, light_only: bool = False) -> list[tuple[str, list[int]]]:
        inv = (wall_mask == 0).astype('uint8')
        n_c, _, stats_c, _ = cv2.connectedComponentsWithStats(inv, 4)
        out: list[tuple[str, list[int]]] = []
        page_area = float(w * h)
        for cid in range(1, n_c):
            bx, by, bw, bh, area = [int(v) for v in stats_c[cid]]
            if bx <= 2 or by <= 2 or bx + bw >= w - 2 or by + bh >= h - 2:
                continue
            if light_only:
                if bw < 130 or bh < 60:
                    continue
                if float(np.median(gray[by:by + bh, bx:bx + bw])) < 205.0:
                    continue
            elif bw < 110 or bh < 26:
                continue
            rect_area = float(bw * bh)
            if rect_area > 0.68 * page_area or area < 0.72 * rect_area:
                continue
            rx = max(0, bx - 2)
            ry = max(0, by - 2)
            rw = min(w - rx, bw + 4)
            rh = min(h - ry, bh + 4)
            if any(abs(rx - sx) <= 5 and abs(ry - sy) <= 5 and abs(rw - sw) <= 10 and abs(rh - sh) <= 10 for sx, sy, sw, sh in seen):
                continue
            seen.append([rx, ry, rw, rh])
            out.append(('box', [rx, ry, rw, rh]))
        return out

    seen_boxes: list[list[int]] = []
    # Bridge rounded corners (up to 18px radius) so closed card perimeters form sealed loops!
    wall = cv2.dilate(h_long | v_long, np.ones((3, 3), np.uint8))
    wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    raw_chambers = _extract_chambers(wall, seen_boxes)
    results = [item for item in raw_chambers if item[1][3] >= 44]

    # Faint-border / soft-shadow pass via 1D-smoothed directional gradient projection
    gx_proj = (cv2.boxFilter(gx, -1, (1, 25)) > 0.55) & (~scenery_guard)
    gy_proj = (cv2.boxFilter(gy, -1, (25, 1)) > 0.55) & (~scenery_guard)
    h_faint = cv2.morphologyEx(gy_proj.astype('uint8'), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (68, 1)))
    v_faint = cv2.morphologyEx(gx_proj.astype('uint8'), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 52)))
    wall_faint = cv2.dilate(h_faint | v_faint, np.ones((3, 3), np.uint8))
    wall_faint = cv2.morphologyEx(wall_faint, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    faint_chambers = _extract_chambers(wall_faint, seen_boxes, light_only=True)
    raw_chambers.extend(faint_chambers)
    results.extend(faint_chambers)

    # Merge vertically stacked sub-chambers of two-zone cards (e.g. top header strip + lower card body)
    all_chambers = [b for _, b in raw_chambers]
    for i_b, b1 in enumerate(all_chambers):
        for j_b in range(i_b + 1, len(all_chambers)):
            b2 = all_chambers[j_b]
            top_b, bot_b = (b1, b2) if b1[1] <= b2[1] else (b2, b1)
            if abs(top_b[0] - bot_b[0]) <= 8 and abs(top_b[2] - bot_b[2]) <= 12:
                gap_y = bot_b[1] - (top_b[1] + top_b[3])
                if -4 <= gap_y <= 14:
                    ux0 = min(top_b[0], bot_b[0])
                    uy0 = min(top_b[1], bot_b[1])
                    ux1 = max(top_b[0] + top_b[2], bot_b[0] + bot_b[2])
                    uy1 = max(top_b[1] + top_b[3], bot_b[1] + bot_b[3])
                    uw, uh = ux1 - ux0, uy1 - uy0
                    if uh <= 0.68 * h and not any(abs(ux0 - sx) <= 6 and abs(uy0 - sy) <= 6 and abs(uw - sw) <= 10 and abs(uh - sh) <= 10 for sx, sy, sw, sh in seen_boxes):
                        seen_boxes.append([ux0, uy0, uw, uh])
                        results.append(('box', [ux0, uy0, uw, uh]))
    return [item for item in results if item[1][3] >= 44]


def _segment_max_err(px: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    v = c1 - c0
    vv = (v * v).sum(axis=-1)
    t = np.where(vv >= 1.0, ((px - c0) * v).sum(axis=-1) / np.maximum(vv, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = c0 + t[..., None] * v
    return np.abs(px - proj).max(axis=-1)


def _corner_ext_mask(
    crop: np.ndarray,
    parent_patch: np.ndarray,
    cs: int,
    *,
    dilate_barrier: bool,
    thresh: float = 6.5,
    child_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int]]:
    h, w = crop.shape[:2]
    barrier_b = np.abs(crop - parent_patch).max(2) > thresh
    if child_mask is not None:
        barrier_b |= child_mask
    barrier = barrier_b.astype('uint8')
    if dilate_barrier:
        barrier = cv2.dilate(barrier, np.ones((2, 2), np.uint8))
    ext_mask = np.zeros((h, w), dtype=bool)
    ext_counts: list[int] = []
    for cy0, cx0, seed_pt in [
        (0, 0, (0, 0)),
        (0, w - cs, (cs - 1, 0)),
        (h - cs, 0, (0, cs - 1)),
        (h - cs, w - cs, (cs - 1, cs - 1)),
    ]:
        sub_bar = barrier[cy0:cy0 + cs, cx0:cx0 + cs]
        if sub_bar[seed_pt[1], seed_pt[0]] > 0:
            ext_counts.append(0)
            continue
        ff = sub_bar.copy()
        ff_mask = np.zeros((cs + 2, cs + 2), np.uint8)
        cv2.floodFill(ff, ff_mask, seed_pt, 2)
        filled = ff == 2
        ext_mask[cy0:cy0 + cs, cx0:cx0 + cs] |= filled
        ext_counts.append(int(filled.sum()))
    return ext_mask, ext_counts


def _detect_preset_geometry(
    crop: np.ndarray,
    parent_patch: np.ndarray,
    direct_children_mask_local: np.ndarray,
) -> tuple[str, float | None, np.ndarray, list[CustomPath] | None, float | None] | None:
    """Detect `ellipse`, `chevron`, or right-pointing `homePlate` (`custom` polygon) with exterior mask."""
    h, w = crop.shape[:2]
    fg = (np.abs(crop - parent_patch).max(2) > 6.5) | direct_children_mask_local

    # 1. Check `ellipse` for near-circular badges / icon backings
    if min(w, h) >= 24 and 0.72 <= (w / float(h)) <= 1.38:
        yy, xx = np.mgrid[:h, :w]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        ry, rx = max(1.0, h / 2.0 - 0.5), max(1.0, w / 2.0 - 0.5)
        ell_in = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        ell_closed = cv2.morphologyEx(fg.astype('uint8'), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        inter = int((ell_in & ell_closed).sum())
        union = int((ell_in | ell_closed).sum())
        iou = inter / float(max(1, union))
        # Must clearly cut all 4 corners compared to a rectangle
        cs_e = max(4, int(min(w, h) * 0.22))
        corners_bg = [
            int((~ell_closed[:cs_e, :cs_e]).sum()),
            int((~ell_closed[:cs_e, w - cs_e:]).sum()),
            int((~ell_closed[h - cs_e:, :cs_e]).sum()),
            int((~ell_closed[h - cs_e:, w - cs_e:]).sum()),
        ]
        if iou >= 0.87 and min(corners_bg) >= max(6, int(0.18 * cs_e * cs_e)):
            return 'ellipse', None, ~ell_in, None, None

    # 2. Check right-pointing `homePlate` / `chevron` ribbons (e.g. `01 应用成效`, `平台架构`) and pointed cards
    if w >= 52 and 20 <= h <= 240 and w >= 1.2 * h:
        tip_w = min(h // 2 + 6, w // 2)
        if tip_w >= 10:
            fg_closed = cv2.morphologyEx(fg.astype('uint8'), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            tr_bg = int((~fg_closed[:h // 2, w - tip_w:]).sum())
            br_bg = int((~fg_closed[h - h // 2:, w - tip_w:]).sum())
            mid_fg = bool(fg_closed[h // 2, max(0, w - 5):w].any())
            q1_cols = np.flatnonzero(fg_closed[h // 4, :])
            mid_cols = np.flatnonzero(fg_closed[h // 2, :])
            q3_cols = np.flatnonzero(fg_closed[(3 * h) // 4, :])
            has_diag_taper = (
                len(q1_cols) > 0 and len(mid_cols) > 0 and len(q3_cols) > 0
                and (int(mid_cols[-1]) - int(q1_cols[-1])) >= max(6, int(0.18 * tip_w))
                and (int(mid_cols[-1]) - int(q3_cols[-1])) >= max(6, int(0.18 * tip_w))
            )
            tri_area = 0.5 * (h / 2.0) * tip_w
            if (mid_fg
                    and has_diag_taper
                    and tr_bg >= max(14, int(0.08 * tri_area))
                    and br_bg >= max(14, int(0.08 * tri_area))
                    and abs(tr_bg - br_bg) <= max(24, int(0.58 * max(tr_bg, br_bg)))):
                # Estimate tip start x from core foreground so outer AA does not inflate shoulder_x
                diff_par = np.abs(crop - parent_patch).max(2)
                core_thresh = max(5.5, 0.30 * min(200.0, float(np.percentile(diff_par, 90))))
                core_fg = (diff_par > core_thresh) | direct_children_mask_local
                top_fg = np.where(core_fg[min(2, h - 1), :])[0]
                bot_fg = np.where(core_fg[max(0, h - 3), :])[0]
                if len(top_fg) == 0:
                    top_fg = np.where(fg_closed[min(2, h - 1), :])[0]
                if len(bot_fg) == 0:
                    bot_fg = np.where(fg_closed[max(0, h - 3), :])[0]
                if len(top_fg) > 0 and len(bot_fg) > 0:
                    shoulder_x = int(round(0.5 * (top_fg.max() + bot_fg.max())))
                    if w - shoulder_x >= 5:
                        yy, xx = np.mgrid[:h, :w]
                        half_h = max(1.0, (h - 1) / 2.0)
                        dy = np.abs(yy - half_h) / half_h  # 0 at center, 1 at top/bottom
                        max_x = shoulder_x + (1.0 - dy) * (w - 1 - shoulder_x)
                        pent_in = xx <= (max_x + 0.5)
                        # Check left notch for chevron vs flat left edge for right-pointing homePlate
                        left_notch_bg = int((~fg_closed[h // 4:h - h // 4, :min(tip_w, w // 4)]).sum())
                        left_corners_fg = bool(fg_closed[2, :4].any() and fg_closed[h - 3, :4].any())
                        if left_corners_fg and left_notch_bg >= max(16, int(0.25 * tri_area)):
                            notch_w = max(8, w - 1 - shoulder_x)
                            min_x = (1.0 - dy) * notch_w
                            chev_in = pent_in & (xx >= min_x - 0.5)
                            iou_c = int((chev_in & fg_closed).sum()) / float(max(1, int((chev_in | fg_closed).sum())))
                            if iou_c >= 0.84:
                                tip_w_c = max(4.0, float(w) - float(shoulder_x))
                                return 'chevron', None, ~chev_in, None, tip_w_c
                        cs_l = min(14, max(4, h // 4), max(4, shoulder_x // 3))
                        left_sample_mask = (~direct_children_mask_local)[2:max(3, h - 2), 4:max(5, min(w // 2, 40))]
                        left_sample_px = crop[2:max(3, h - 2), 4:max(5, min(w // 2, 40))][left_sample_mask]
                        sky_ext_p = (
                            _left_corner_sky_ext(crop, parent_patch, np.median(left_sample_px, axis=0), cs_l)
                            if len(left_sample_px) >= 12 else np.zeros((h, w), dtype=bool)
                        )
                        fg_eff = fg_closed & (~sky_ext_p)
                        tl_bg = int((~fg_eff[:cs_l, :cs_l]).sum())
                        bl_bg = int((~fg_eff[h - cs_l:, :cs_l]).sum())
                        r_tl = min(16.0, 0.45 * h, 0.45 * shoulder_x, float(round(math.sqrt(tl_bg / 0.2146)))) if tl_bg >= 4 else 0.0
                        r_bl = min(16.0, 0.45 * h, 0.45 * shoulder_x, float(round(math.sqrt(bl_bg / 0.2146)))) if bl_bg >= 4 else 0.0
                        if r_tl >= 3.0:
                            pent_in &= ~((yy < r_tl) & (xx < r_tl) & (((xx - r_tl) ** 2 + (yy - r_tl) ** 2) > (r_tl + 0.5) ** 2))
                        if r_bl >= 3.0:
                            pent_in &= ~((yy > h - 1 - r_bl) & (xx < r_bl) & (((xx - r_bl) ** 2 + (yy - (h - 1 - r_bl)) ** 2) > (r_bl + 0.5) ** 2))
                        pent_in &= ~sky_ext_p
                        iou_p = int((pent_in & fg_eff).sum()) / float(max(1, int((pent_in | fg_eff).sum())))
                        if iou_p >= 0.85:
                            tip_w_p = max(4.0, float(w) - float(shoulder_x))
                            return 'homePlate', None, ~pent_in, None, tip_w_p

    return None


def _fit_multistop_1d_gradient(
    crop: np.ndarray,
    fit_mask: np.ndarray,
    tol_p95: float,
) -> tuple[np.ndarray, float, Gradient] | None:
    """Fallback 4-stop 1D horizontal or vertical linear gradient for multi-stop banners."""
    h, w = crop.shape[:2]
    if int(fit_mask.sum()) < 36:
        return None
    rgb = crop.astype(np.float64)
    offsets = [0, 33333, 66667, 100000]
    fracs = np.array([o / 100000.0 for o in offsets], dtype=np.float64)
    best: tuple[float, np.ndarray, Gradient] | None = None

    for axis_len, angle_deg, is_horiz in ((w, 0.0, True), (h, 90.0, False)):
        if axis_len < 16:
            continue
        prof = np.zeros((axis_len, 3), dtype=np.float64)
        valid = np.zeros(axis_len, dtype=bool)
        for idx in range(axis_len):
            col_m = fit_mask[:, idx] if is_horiz else fit_mask[idx, :]
            if col_m.any():
                vals = rgb[col_m, idx] if is_horiz else rgb[idx, col_m]
                prof[idx] = np.median(vals, axis=0)
                valid[idx] = True
        if int(valid.sum()) < max(8, axis_len // 3):
            continue
        vx = np.flatnonzero(valid).astype(np.float64)
        ax_all = np.arange(axis_len, dtype=np.float64)
        for ch in range(3):
            prof[:, ch] = np.interp(ax_all, vx, prof[valid, ch])
        win = max(1, axis_len // 16)
        stop_cols = []
        for f in fracs:
            c_idx = int(round(f * (axis_len - 1)))
            lo = max(0, c_idx - win // 2)
            hi = min(axis_len, c_idx + win // 2 + 1)
            stop_cols.append(np.median(prof[lo:hi], axis=0))
        stop_arr = np.stack(stop_cols, axis=0)
        if float(np.linalg.norm(stop_arr[-1] - stop_arr[0])) < 10.0 and float(np.linalg.norm(stop_arr.max(0) - stop_arr.min(0))) < 10.0:
            continue
        t_coord = ax_all / max(1.0, float(axis_len - 1))
        line_pred = np.zeros((axis_len, 3), dtype=np.float64)
        for ch in range(3):
            line_pred[:, ch] = np.interp(t_coord, fracs, stop_arr[:, ch])
        pred = np.broadcast_to(
            line_pred[None, :, :] if is_horiz else line_pred[:, None, :],
            (h, w, 3),
        ).copy()
        p95 = float(np.percentile(np.abs(pred - rgb).max(2)[fit_mask], 95))
        if p95 <= tol_p95 and (best is None or p95 < best[0]):
            grad = Gradient(
                angle_deg=angle_deg,
                stops=[GradientStop(offset=off, color=hex_rgb(col)) for off, col in zip(offsets, stop_arr)],
            )
            best = (p95, pred, grad)

    if best is None:
        return None
    return best[1], best[0], best[2]


def _fit_linear_gradient(
    crop: np.ndarray,
    fit_mask: np.ndarray,
    tol_p95: float,
) -> tuple[np.ndarray, float, Gradient | None] | None:
    """Fit 2D linear RGB gradient over `fit_mask` and return (pred_HxWx3, p95_err, Gradient|None)."""
    h, w = crop.shape[:2]
    if int(fit_mask.sum()) < 36:
        return None
    yy, xx = np.mgrid[:h, :w]
    nx = xx.astype(np.float64) / max(1.0, float(w - 1))
    ny = yy.astype(np.float64) / max(1.0, float(h - 1))
    design = np.stack([np.ones_like(nx), nx, ny], axis=2)
    rgb = crop.astype(np.float64)

    keep = fit_mask.copy()
    coeff = None
    for _ in range(5):
        if int(keep.sum()) < 30:
            return _fit_multistop_1d_gradient(crop, fit_mask, tol_p95)
        coeff = np.linalg.lstsq(design[keep], rgb[keep], rcond=None)[0]
        err = np.abs(design @ coeff - rgb).max(2)
        med = float(np.median(err[keep]))
        mad = float(np.median(np.abs(err[keep] - med)))
        nxt = fit_mask & (err <= max(3.5, med + 3.2 * mad))
        if int(nxt.sum()) < 30 or np.array_equal(nxt, keep):
            break
        keep = nxt
    if coeff is None:
        return _fit_multistop_1d_gradient(crop, fit_mask, tol_p95)
    pred = np.clip(design @ coeff, 0.0, 255.0)
    full_err = np.abs(pred - rgb).max(2)
    p95 = float(np.percentile(full_err[fit_mask], 95))
    if p95 > tol_p95:
        return _fit_multistop_1d_gradient(crop, fit_mask, tol_p95)
    if p95 > 9.0:
        ms_res = _fit_multistop_1d_gradient(crop, fit_mask, tol_p95)
        if ms_res is not None and ms_res[1] <= p95 - 1.0:
            return ms_res

    gx = coeff[1]  # RGB delta across full width (nx: 0 -> 1)
    gy = coeff[2]  # RGB delta across full height (ny: 0 -> 1)
    span_x = float(np.linalg.norm(gx))
    span_y = float(np.linalg.norm(gy))
    total_span = math.hypot(span_x, span_y)
    if total_span < 7.5:
        # Essentially flat color
        med_rgb = np.median(pred[fit_mask], axis=0)
        flat_pred = np.broadcast_to(med_rgb, (h, w, 3)).copy()
        flat_p95 = float(np.percentile(np.abs(flat_pred - rgb).max(2)[fit_mask], 95))
        return flat_pred, flat_p95, None

    # Dominant gradient direction in normalized (nx, ny) coordinates -> OOXML angle_deg
    # (0 deg = left->right, 90 deg = top->bottom)
    ux = span_x if abs(gx).max() >= abs(gy).max() else span_x
    # Signed direction from luminance/dominant channel derivative
    dom_ch = int(np.argmax(np.abs(gx) + np.abs(gy)))
    dx, dy = float(gx[dom_ch]), float(gy[dom_ch])
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        dx, dy = span_x, span_y
    angle_rad = math.atan2(dy, dx)
    angle_deg = round(math.degrees(angle_rad) % 360.0, 1)

    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    proj = nx * cos_a + ny * sin_a
    p_min, p_max = float(proj.min()), float(proj.max())
    p_mid = 0.5 * (p_min + p_max)

    def _color_at(t_val: float) -> str:
        # Find pixel closest to projection value t_val along gradient axis
        idx = int(np.argmin(np.abs(proj - t_val)))
        ry, rx = divmod(idx, w)
        return hex_rgb(pred[ry, rx])

    c0 = _color_at(p_min)
    cm = _color_at(p_mid)
    c1 = _color_at(p_max)
    stops = [
        GradientStop(offset=0, color=c0),
        GradientStop(offset=50000, color=cm),
        GradientStop(offset=100000, color=c1),
    ] if cm not in (c0, c1) else [
        GradientStop(offset=0, color=c0),
        GradientStop(offset=100000, color=c1),
    ]
    return pred, p95, Gradient(angle_deg=angle_deg, stops=stops)


def try_fit_native_shape_v2(
    work_plate: np.ndarray,
    box: list[int],
    parent_patch: np.ndarray,
    direct_child_patches: list[np.ndarray],
    direct_children_mask_local: np.ndarray,
    *,
    cand_kind: str = 'box',
) -> dict | None:
    """Fit solid or gradient native `Shape` (`rect`, `roundRect`, `ellipse`, `pentagon`, `chevron`)."""
    tol = load_tolerance_config().get('shape_fitting', {})
    solid_tol = float(tol.get('solid_interior_p95_rgb', 13.5))
    grad_tol = float(tol.get('gradient_interior_p95_rgb', 16.5))
    border_tol = float(tol.get('border_segment_max_rgb', 15.0))
    max_unexp_frac = float(tol.get('max_unexplained_pixel_fraction', 0.035))
    max_comp_side = int(tol.get('max_unexplained_component_min_side_px', 4))
    max_comp_area = int(tol.get('max_unexplained_component_area_px', 20))

    x, y, w, h = box
    crop = work_plate[y:y + h, x:x + w].astype(np.float64)
    parent_f = parent_patch.astype(np.float64) if parent_patch.ndim == 3 else np.broadcast_to(
        np.asarray(parent_patch, dtype=np.float64), (h, w, 3)
    )
    parent_med = np.median(parent_f.reshape(-1, 3), axis=0)

    if cand_kind == 'bullet' and 5 <= w <= 16 and 5 <= h <= 16 and not direct_children_mask_local.any():
        fg = np.abs(crop - parent_f).max(2) > 18.0
        ys_f, xs_f = np.nonzero(fg)
        if len(xs_f) >= 12:
            fy0, fy1 = int(ys_f.min()), int(ys_f.max()) + 1
            fx0, fx1 = int(xs_f.min()), int(xs_f.max()) + 1
            fth, ftw = fy1 - fy0, fx1 - fx0
            if ftw >= 5 and fth >= 5 and 0.65 <= (ftw / float(fth)) <= 1.55:
                fg_t = fg[fy0:fy1, fx0:fx1]
                corners_bg = sum(not bool(fg_t[r_c, c_c]) for r_c in (0, -1) for c_c in (0, -1))
                if corners_bg >= 3:
                    yy, xx = np.mgrid[:fth, :ftw]
                    cy, cx = (fth - 1) / 2.0, (ftw - 1) / 2.0
                    ry, rx = max(1.5, fth / 2.0), max(1.5, ftw / 2.0)
                    ell_t = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                    union = int((fg_t | ell_t).sum())
                    inter = int((fg_t & ell_t).sum())
                    if union > 0 and (inter / float(union)) >= 0.72:
                        ell_full = np.zeros((h, w), dtype=bool)
                        ell_full[fy0:fy1, fx0:fx1] = ell_t
                        core_px = crop[fg & ell_full]
                        med_rgb = np.rint(np.median(core_px, axis=0)).astype(int)
                        contrast = float(np.linalg.norm(med_rgb.astype(np.float64) - parent_med))
                        p90 = float(np.percentile(np.abs(core_px - med_rgb.astype(np.float64)).max(1), 90))
                        if contrast >= 30.0 and p90 <= 18.0:
                            pred_fill = np.broadcast_to(med_rgb.astype(np.float64), (h, w, 3)).copy()
                            return {
                                'geometry': 'ellipse',
                                'fill': hex_rgb(med_rgb),
                                'fill_rgb': med_rgb,
                                'fill_gradient': None,
                                'pred_fill': pred_fill,
                                'line_color': hex_rgb(med_rgb),
                                'line_width_pt': 0.0,
                                'corner_radius_px': None,
                                'erase_mask_local': (fg | ell_full) & (np.abs(crop - parent_f).max(2) > 6.0),
                            }
        return None

    # Thin horizontal/vertical straight arrow connector (`straightConnector1` with `head_end`/`tail_end='triangle'`)
    def _try_fit_arrow_connector() -> dict | None:
        if cand_kind not in ('box', 'line') or direct_children_mask_local.any():
            return None
        if not ((48 <= w and 10 <= h <= 30) or (48 <= h and 10 <= w <= 30)):
            return None
        horiz = w >= h
        crop_o = crop if horiz else crop.transpose(1, 0, 2)
        par_o = parent_f if horiz else parent_f.transpose(1, 0, 2)
        lo, ho = crop_o.shape[1], crop_o.shape[0]
        fg_o = np.abs(crop_o - par_o).max(2) > 8.0
        if float(fg_o.mean()) < 0.08:
            return None
        spans = fg_o.sum(axis=0).astype(int)
        nonzero_cols = np.flatnonzero(spans > 0)
        if len(nonzero_cols) < 24:
            return None
        c_left, c_right = int(nonzero_cols[0]), int(nonzero_cols[-1])
        active_spans = spans[c_left:c_right + 1]
        if len(active_spans) < 24:
            return None
        shaft_thickness = float(np.median(active_spans))
        if not (1.0 <= shaft_thickness <= 6.0):
            return None
        head_tip = int(active_spans.max())
        if head_tip < max(8.0, shaft_thickness * 2.1):
            return None
        # Head must sit strictly at one end (first 28% or last 28% of columns)
        tip_cols = np.flatnonzero(active_spans > shaft_thickness + 2.0)
        if len(tip_cols) < 3 or len(tip_cols) > max(6, int(0.30 * len(active_spans))):
            return None
        at_left = int(tip_cols.max()) <= int(0.32 * len(active_spans))
        at_right = int(tip_cols.min()) >= int(0.68 * len(active_spans))
        if at_left == at_right:
            return None
        core_fg = np.abs(crop_o - par_o).max(2) > 16.0
        if int(core_fg.sum()) < 16:
            return None
        med_rgb = np.rint(np.median(crop_o[core_fg], axis=0)).astype(int)
        if float(np.percentile(np.abs(crop_o[core_fg] - med_rgb.astype(np.float64)).max(1), 90)) > 14.0:
            return None
        shaft_mask = (fg_o[:, c_left:c_right + 1]) & (spans[None, c_left:c_right + 1] <= shaft_thickness + 1.5)
        ys_s = np.nonzero(shaft_mask)[0]
        if len(ys_s) == 0:
            return None
        cy_s = float(0.5 * (ys_s.min() + ys_s.max()))
        half_s = max(1.0, 0.5 * shaft_thickness)
        box_local = ([float(c_left), max(0.0, cy_s - half_s), float(c_right - c_left + 1), float(shaft_thickness)]
                     if horiz else [max(0.0, cy_s - half_s), float(c_left), float(shaft_thickness), float(c_right - c_left + 1)])
        return {
            'geometry': 'straightConnector1',
            'fill': 'none',
            'fill_rgb': med_rgb,
            'fill_gradient': None,
            'pred_fill': crop.copy(),
            'line_color': hex_rgb(med_rgb),
            'line_width_pt': round(max(1.0, shaft_thickness * 0.75), 2),
            'head_end': 'triangle' if at_left else 'none',
            'tail_end': 'triangle' if at_right else 'none',
            'corner_radius_px': None,
            'bbox_offset_local': box_local,
            'erase_mask_local': (np.abs(crop - parent_f).max(2) > 6.0) | direct_children_mask_local,
        }

    arrow_fit = _try_fit_arrow_connector()
    if arrow_fit is not None:
        return arrow_fit

    # Thin divider rules & short vertical/horizontal title accent bars (`line` / thin `rect` bar)
    is_short_accent = (2 <= min(w, h) <= 14 and 14 <= max(w, h) <= 48 and max(w, h) >= 1.9 * min(w, h))
    is_thin_divider = (min(w, h) <= 14 and max(w, h) >= 28 and max(w, h) >= 4.0 * max(1, min(w, h)))
    if cand_kind == 'line' or is_short_accent or is_thin_divider:
        if not is_short_accent and (min(w, h) < 2 or max(w, h) < 28):
            return None
        unclaimed = ~direct_children_mask_local
        if int(unclaimed.sum()) < 16:
            return None
        fg_thresh = 18.0 if is_short_accent else (10.0 if is_thin_divider else 6.0)
        fg = np.abs(crop - parent_f).max(2) > fg_thresh
        min_cov = 0.40 if is_short_accent else (0.14 if is_thin_divider else 0.45)
        if float(fg.mean()) < min_cov:
            return None
        if is_short_accent or is_thin_divider:
            # High-contrast compact accent bar or thin divider rule (e.g. header vertical divider)
            deltas_u = np.abs(crop[fg & unclaimed] - parent_med).max(1)
            hi_cut = float(np.percentile(deltas_u, 55)) if is_thin_divider else 0.0
            core_px = crop[fg & unclaimed][deltas_u >= hi_cut] if is_thin_divider else crop[fg & unclaimed]
            if len(core_px) < 8:
                return None
            med_rgb = np.rint(np.median(core_px, axis=0)).astype(int)
            min_contrast = 24.0 if is_short_accent else 14.0
            if float(np.abs(med_rgb.astype(np.float64) - parent_med).max()) < min_contrast:
                return None
            if float(np.percentile(np.abs(core_px - med_rgb.astype(np.float64)).max(1), 90)) > 25.0:
                return None
            pred_fill = np.broadcast_to(med_rgb.astype(np.float64), (h, w, 3)).copy()
            grad_obj = None
            boff_div = None
            if is_thin_divider:
                yy_d, xx_d = np.nonzero(fg)
                dx0, dy0 = int(xx_d.min()), int(yy_d.min())
                dw0, dh0 = int(xx_d.max() - dx0 + 1), int(yy_d.max() - dy0 + 1)
                if dw0 >= 2 and dh0 >= 2 and (dw0 < w or dh0 < h):
                    boff_div = [float(dx0), float(dy0), float(dw0), float(dh0)]
        else:
            grad_res = _fit_linear_gradient(crop, fg & unclaimed, grad_tol)
            if grad_res is None:
                return None
            pred_fill, _, grad_obj = grad_res
            med_rgb = np.rint(np.median(pred_fill[fg], axis=0)).astype(int)
            boff_div = None
        res_div = {
            'geometry': 'rect',
            'fill': hex_rgb(med_rgb),
            'fill_rgb': med_rgb,
            'fill_gradient': grad_obj,
            'pred_fill': pred_fill,
            'line_color': hex_rgb(med_rgb),
            'line_width_pt': 0.0,
            'corner_radius_px': None,
            'erase_mask_local': fg | direct_children_mask_local,
        }
        if boff_div is not None:
            res_div['bbox_offset_local'] = boff_div
        return res_div

    if w < 24 or h < 18:
        return None

    # 1. Check preset geometry (`ellipse`, `chevron`, or right-pointing `homePlate`/`custom`) vs `rect`/`roundRect`
    preset = _detect_preset_geometry(crop, parent_f, direct_children_mask_local)
    if preset is not None:
        geometry, corner_r, ext_corner_mask, custom_paths, adj_px = preset
        corner_bg_counts = [0, 0, 0, 0]
    else:
        custom_paths = None
        adj_px = None
        if w < 36 or h < 20:
            return None
        ix = min(12, max(3, w // 8))
        iy = min(10, max(3, h // 5))
        if h - 2 * iy < 6 or w - 2 * ix < 10:
            return None
        inner = crop[iy:h - iy, ix:w - ix]
        inner_child = direct_children_mask_local[iy:h - iy, ix:w - ix]
        inner_unclaimed = ~inner_child
        if int(inner_unclaimed.sum()) < 24:
            return None
        fill_med0 = np.median(inner[inner_unclaimed], axis=0)
        same_fill = float(np.abs(fill_med0 - parent_med).max()) <= 6.5
        cs = min(22, max(4, w // 7), max(4, h // 4))
        ext_corner_mask, corner_bg_counts = _corner_ext_mask(
            crop, parent_f, cs, dilate_barrier=same_fill, child_mask=direct_children_mask_local
        )
        if max(corner_bg_counts) > int(0.85 * cs * cs) and max(corner_bg_counts) > 140:
            if (sum(v <= int(0.65 * cs * cs) for v in corner_bg_counts) >= 2
                    and float(parent_med.mean()) >= 238.0
                    and float(np.percentile(np.abs(inner[inner_unclaimed] - fill_med0).max(1), 95)) <= 6.5):
                ext_corner_mask, corner_bg_counts = _corner_ext_mask(
                    crop, parent_f, cs, dilate_barrier=True, thresh=1.5, child_mask=direct_children_mask_local
                )
            else:
                ext_corner_mask, corner_bg_counts = _corner_ext_mask(
                    crop, parent_f, cs, dilate_barrier=True, thresh=2.5, child_mask=direct_children_mask_local
                )
        flood_idxs = [idx for idx, v in enumerate(corner_bg_counts) if v > int(0.85 * cs * cs) and v > 140]
        if len(flood_idxs) == 1 and sum(v <= int(0.65 * cs * cs) for v in corner_bg_counts) >= 3:
            fidx = flood_idxs[0]
            non_flood_round = [v for idx, v in enumerate(corner_bg_counts) if idx != fidx and v >= 8]
            r_sym = float(min(max(4, min(w, h) // 2 - 1), cs, round(math.sqrt(max(0.0, float(np.median(non_flood_round))) / 0.2146)))) if non_flood_round else 0.0
            q_specs = [
                (0, 0, r_sym, r_sym),
                (0, w - cs, r_sym, cs - 1.0 - r_sym),
                (h - cs, 0, cs - 1.0 - r_sym, r_sym),
                (h - cs, w - cs, cs - 1.0 - r_sym, cs - 1.0 - r_sym),
            ]
            qy0, qx0, qcy, qcx = q_specs[fidx]
            ext_corner_mask[qy0:qy0 + cs, qx0:qx0 + cs] = False
            if r_sym >= 4.0:
                qyy, qxx = np.mgrid[:cs, :cs]
                arc_out = np.zeros((cs, cs), dtype=bool)
                if fidx == 0:
                    arc_out = (qyy < r_sym) & (qxx < r_sym) & (((qxx - qcx) ** 2 + (qyy - qcy) ** 2) > (r_sym + 0.5) ** 2)
                elif fidx == 1:
                    arc_out = (qyy < r_sym) & (qxx > qcx) & (((qxx - qcx) ** 2 + (qyy - qcy) ** 2) > (r_sym + 0.5) ** 2)
                elif fidx == 2:
                    arc_out = (qyy > qcy) & (qxx < r_sym) & (((qxx - qcx) ** 2 + (qyy - qcy) ** 2) > (r_sym + 0.5) ** 2)
                else:
                    arc_out = (qyy > qcy) & (qxx > qcx) & (((qxx - qcx) ** 2 + (qyy - qcy) ** 2) > (r_sym + 0.5) ** 2)
                ext_corner_mask[qy0:qy0 + cs, qx0:qx0 + cs] = arc_out
                corner_bg_counts[fidx] = int(arc_out.sum())
            else:
                corner_bg_counts[fidx] = 0
        if max(corner_bg_counts) > int(0.85 * cs * cs) and max(corner_bg_counts) > 140:
            return None
        # Reject diagonal-opposite chamfered polygons or single-cut asymmetric corners,
        # while allowing top-rounded header bands, left/right pill caps, and 3-rounded card bodies.
        tl_c, tr_c, bl_c, br_c = corner_bg_counts
        diag_chamfer = (
            (tl_c >= 20 and br_c >= 20 and tr_c <= 2 and bl_c <= 2)
            or (tr_c >= 20 and bl_c >= 20 and tl_c <= 2 and br_c <= 2)
        )
        single_cut = (
            sum(v >= 20 for v in corner_bg_counts) == 1
            and sum(v <= 2 for v in corner_bg_counts) == 3
        )
        if diag_chamfer or single_cut:
            return None
        round_vals = [v for v in corner_bg_counts if v >= 8]
        avg_corner_px = float(np.median(round_vals if len(round_vals) >= 2 else corner_bg_counts))
        est_r = round(math.sqrt(max(0.0, avg_corner_px) / 0.2146))
        max_r = max(0, min(22, int(min(w, h) // 2) - 1))
        if est_r < 3 or max_r < 3:
            geometry = 'rect'
            corner_r = None
        else:
            geometry = 'roundRect'
            corner_r = float(min(max_r, max(4, est_r)))

    # 2. Define perimeter vs interior zones
    border_t = 3
    perimeter_zone = np.zeros((h, w), dtype=bool)
    perimeter_zone[:border_t, :] = True
    perimeter_zone[-border_t:, :] = True
    perimeter_zone[:, :border_t] = True
    perimeter_zone[:, -border_t:] = True
    if ext_corner_mask.any():
        perimeter_zone |= cv2.dilate(ext_corner_mask.astype('uint8'), np.ones((5, 5), np.uint8)) > 0
    if geometry == 'roundRect' and corner_r is not None and corner_r >= 4.0:
        # Include all 4 geometric rounded-corner arc bands in perimeter_zone so corner AA
        # is never misclassified as interior strong_anom when a corner has subtle shadow/ringing.
        r_arc = float(min(corner_r, h // 3, w // 3))
        yy_r, xx_r = np.mgrid[:h, :w]
        r_inner = max(0.0, r_arc - 2.5)
        for cy_c, cx_c, y_cond, x_cond in [
            (r_arc, r_arc, yy_r <= r_arc + 1.5, xx_r <= r_arc + 1.5),
            (r_arc, w - 1.0 - r_arc, yy_r <= r_arc + 1.5, xx_r >= w - 1.0 - r_arc - 1.5),
            (h - 1.0 - r_arc, r_arc, yy_r >= h - 1.0 - r_arc - 1.5, xx_r <= r_arc + 1.5),
            (h - 1.0 - r_arc, w - 1.0 - r_arc, yy_r >= h - 1.0 - r_arc - 1.5, xx_r >= w - 1.0 - r_arc - 1.5),
        ]:
            perimeter_zone |= y_cond & x_cond & (((xx_r - cx_c) ** 2 + (yy_r - cy_c) ** 2) >= r_inner ** 2)

    interior_unclaimed = (~ext_corner_mask) & (~perimeter_zone) & (~direct_children_mask_local)
    if int(interior_unclaimed.sum()) < 20:
        return None

    # 3. Try flat solid fill first, then 2D linear gradient fill (and retry gradient if flat fails residual safety)
    fill_med = np.median(crop[interior_unclaimed], axis=0)
    flat_dev = np.abs(crop - fill_med).max(2)
    flat_p95 = float(np.percentile(flat_dev[interior_unclaimed], 95))

    fill_attempts: list[tuple[np.ndarray, float, Gradient | None, np.ndarray]] = []
    if flat_p95 <= solid_tol:
        base_rgb = np.rint(fill_med).astype(int)
        best_rgb = base_rgb.copy()
        if direct_child_patches:
            all_child_px = np.concatenate(direct_child_patches, axis=0)
            c_min = all_child_px.min(axis=0)
            c_max = all_child_px.max(axis=0)
            lo_bound = np.ceil(c_max - 10.0).astype(int)
            hi_bound = np.floor(c_min + 10.0).astype(int)
            if np.any(lo_bound <= hi_bound):
                cand_rgb = np.clip(base_rgb, lo_bound, hi_bound)
                if np.abs(cand_rgb - base_rgb).max() <= 7:
                    best_rgb = np.clip(cand_rgb, 0, 255)
        pred_flat = np.broadcast_to(best_rgb.astype(np.float64), (h, w, 3)).copy()
        fill_attempts.append((pred_flat, flat_p95, None, best_rgb))
    if flat_p95 > solid_tol or flat_p95 >= 4.0:
        grad_res = _fit_linear_gradient(crop, interior_unclaimed, grad_tol)
        if grad_res is not None and (grad_res[2] is not None or not fill_attempts):
            g_pred, g_p95, g_obj = grad_res
            g_rgb = np.clip(np.rint(np.median(g_pred[interior_unclaimed], axis=0)).astype(int), 0, 255)
            fill_attempts.append((g_pred, g_p95, g_obj, g_rgb))
    if not fill_attempts:
        return None

    for pred_fill, fit_p95, grad_obj, best_rgb in fill_attempts:
        # Verify child backing patches agree reasonably with predicted shape fill
        if direct_child_patches and grad_obj is None:
            all_child_px = np.concatenate(direct_child_patches, axis=0)
            if float(np.percentile(np.abs(all_child_px - best_rgb.astype(float)).max(1), 75)) > 18.0:
                continue

        # 4. Detect optional 1px border stroke on rectangular/rounded shapes
        has_border = False
        if geometry in ('rect', 'roundRect'):
            edge_strip = min(4, max(2, min(w, h) // 10))
            trim_x = min(20, w // 5)
            trim_y = min(20, h // 5)
            edge_slices = [
                (crop[:edge_strip, trim_x:w - trim_x], pred_fill[:edge_strip, trim_x:w - trim_x], parent_f[:edge_strip, trim_x:w - trim_x]),
                (crop[h - edge_strip:, trim_x:w - trim_x], pred_fill[h - edge_strip:, trim_x:w - trim_x], parent_f[h - edge_strip:, trim_x:w - trim_x]),
                (crop[trim_y:h - trim_y, :edge_strip].transpose(1, 0, 2), pred_fill[trim_y:h - trim_y, :edge_strip].transpose(1, 0, 2), parent_f[trim_y:h - trim_y, :edge_strip].transpose(1, 0, 2)),
                (crop[trim_y:h - trim_y, w - edge_strip:].transpose(1, 0, 2), pred_fill[trim_y:h - trim_y, w - edge_strip:].transpose(1, 0, 2), parent_f[trim_y:h - trim_y, w - edge_strip:].transpose(1, 0, 2)),
            ]
            edge_contrasts = []
            edge_colors = []
            for e_crop, e_fill, e_par in edge_slices:
                if e_crop.shape[1] < 4:
                    continue
                ref_mid = 0.5 * (e_fill + e_par)
                d_e = np.abs(e_crop - ref_mid).max(2)
                idx_peak = d_e.argmax(axis=0)
                cols = np.arange(e_crop.shape[1])
                peak_px = e_crop[idx_peak, cols]
                fill_col = e_fill[idx_peak, cols]
                par_col = e_par[idx_peak, cols]
                peak_d = np.minimum(
                    np.abs(peak_px - fill_col).max(1),
                    np.abs(peak_px - par_col).max(1),
                )
                edge_contrasts.append(float(np.median(peak_d)))
                edge_colors.append(np.median(peak_px, axis=0))
            border_min_c = (
                1.2 if (w >= 140 and h >= 80 and fit_p95 <= 6.0)
                else (1.8 if (w >= 110 and h >= 42 and fit_p95 <= 7.5) else 4.5)
            )
            has_border = sum(c >= border_min_c for c in edge_contrasts) >= 3
            if has_border and grad_obj is not None and len(edge_colors) >= 3:
                if float(np.ptp(np.stack(edge_colors, axis=0), axis=0).max()) > 36.0:
                    has_border = False
        else:
            edge_colors = []

        fill_vs_parent = float(np.percentile(np.abs(pred_fill[interior_unclaimed] - parent_f[interior_unclaimed]).max(1), 75))
        if has_border and edge_colors:
            raw_line = np.median(np.stack(edge_colors, axis=0), axis=0)
            ref_mid_med = 0.5 * (best_rgb.astype(float) + parent_med)
            deblended = np.clip(raw_line + 0.25 * (raw_line - ref_mid_med), 0, 255)
            line_hex = hex_rgb(deblended)
            line_width_pt = 0.75
            line_rgb = np.array([int(line_hex[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)
        else:
            # Borderless shape must visibly contrast with parent background!
            if float(parent_med.min()) >= 242.0 and w >= 110 and h >= 42 and fit_p95 <= 7.5:
                min_fill_c = 2.0
            elif float(best_rgb.min()) >= 244.0 and float(parent_med.mean()) >= 230.0 and w >= 140 and h >= 80 and fit_p95 <= 6.0:
                min_fill_c = 2.2
            elif float(parent_med.mean()) >= 238.0 and float(parent_med.min()) >= 230.0 and w >= 110 and h >= 42 and fit_p95 <= 7.5:
                min_fill_c = 4.5
            elif float(parent_med.min()) < 230.0:
                if y <= 2 and w >= 200 and fill_vs_parent < 22.0:
                    continue
                min_fill_c = 14.0
            else:
                min_fill_c = 6.0
            if fill_vs_parent < min_fill_c:
                continue
            line_hex = hex_rgb(best_rgb)
            line_width_pt = 0.0
            raw_line = best_rgb.astype(np.float64)
            line_rgb = best_rgb.astype(np.float64)

        # 5. Strict unmodeled-object safety check + soft tolerance check across ENTIRE box!
        fill_diff = np.abs(crop - pred_fill).max(2)
        if float(np.percentile(fill_diff[interior_unclaimed], 95)) > (grad_tol if grad_obj else solid_tol):
            continue

        proven_fill = (~ext_corner_mask) & (fill_diff <= max(13.0, (grad_tol if grad_obj else solid_tol) + 1.5))
        if direct_children_mask_local.any():
            child_aa_zone = (
                cv2.dilate(direct_children_mask_local.astype('uint8'), np.ones((5, 5), np.uint8)) > 0
            ) & (~direct_children_mask_local)
            child_aa_rim = child_aa_zone & (~ext_corner_mask) & (fill_diff <= 24.0)
            proven_fill = proven_fill | child_aa_rim
        else:
            child_aa_rim = np.zeros((h, w), dtype=bool)
        if has_border:
            line_b = np.broadcast_to(line_rgb, (h, w, 3))
            raw_b = np.broadcast_to(raw_line, (h, w, 3))
            seg_err = np.minimum.reduce([
                _segment_max_err(crop, parent_f, line_b),
                _segment_max_err(crop, pred_fill, line_b),
                _segment_max_err(crop, parent_f, raw_b),
                _segment_max_err(crop, pred_fill, raw_b),
                _segment_max_err(crop, parent_f, pred_fill),
            ])
        else:
            seg_err = _segment_max_err(crop, parent_f, pred_fill)

        proven_border = perimeter_zone & (~ext_corner_mask) & (seg_err <= border_tol)
        # Allow 1px-thin high-contrast edge ringing overshoot strictly inside perimeter_zone
        if (not has_border) and fill_vs_parent >= 45.0:
            proven_border |= perimeter_zone & (~ext_corner_mask) & (
                (seg_err <= border_tol + 12.0) | (fill_diff <= border_tol + 12.0)
            )

        outer_rim = np.zeros((h, w), dtype=bool)
        outer_rim[:2, :] = True
        outer_rim[-2:, :] = True
        outer_rim[:, :2] = True
        outer_rim[:, -2:] = True
        if ext_corner_mask.any():
            outer_rim |= cv2.dilate(ext_corner_mask.astype('uint8'), np.ones((3, 3), np.uint8)) > 0
        ext_aa_bg = outer_rim & (np.abs(crop - parent_f).max(2) <= 9.0) & (~proven_fill) & (~proven_border)

        explained = direct_children_mask_local | ext_corner_mask | ext_aa_bg | proven_fill | proven_border
        unexplained = ~explained
        unexp_count = int(unexplained.sum())

        failed_safety = False
        if unexp_count > 0:
            if unexp_count / float(w * h) > max_unexp_frac:
                failed_safety = True
            else:
                # HARD SAFETY INVARIANT: Never swallow any compact unmodeled icon/glyph component
                # anywhere inside the interior OR outer margin band!
                n_u, lbl_u, u_stats, _ = cv2.connectedComponentsWithStats(unexplained.astype('uint8'), 8)
                for uid in range(1, n_u):
                    ux, uy, uw, uh, uarea = [int(v) for v in u_stats[uid][:5]]
                    in_box_corner = (
                        (ux < 8 or ux + uw > w - 8)
                        and (uy < 8 or uy + uh > h - 8)
                        and uw <= 8 and uh <= 8
                    )
                    if in_box_corner and uarea <= 12:
                        continue
                    in_perim_only = not bool(((lbl_u == uid) & (~perimeter_zone)).any())
                    if in_perim_only and min(uw, uh) <= 2:
                        continue
                    if (uw >= max_comp_side and uh >= max_comp_side) or uarea >= max_comp_area:
                        failed_safety = True
                        break
        if failed_safety:
            continue

        # Double-check interior anomalies (e.g. internal dashed dividers or small icons)
        anom_thresh = max(22.0, grad_tol + 6.0) if grad_obj is not None else max(14.5, solid_tol + 1.5)
        strong_anom = (~ext_corner_mask) & (~direct_children_mask_local) & (~child_aa_rim) & (~perimeter_zone) & (fill_diff > anom_thresh)
        if strong_anom.any():
            if int(strong_anom.sum()) >= 18:
                continue
            n_a, _, a_stats, _ = cv2.connectedComponentsWithStats(strong_anom.astype('uint8'), 8)
            for aid in range(1, n_a):
                aw_c, ah_c, a_area = int(a_stats[aid][2]), int(a_stats[aid][3]), int(a_stats[aid][4])
                if (aw_c >= 3 and ah_c >= 3 and a_area >= 10) or a_area >= 14:
                    failed_safety = True
                    break
            if failed_safety:
                continue

        erase_mask_local = (direct_children_mask_local | proven_fill | proven_border) & ~ext_corner_mask
        return {
            'geometry': geometry,
            'custom_paths': custom_paths,
            'fill': hex_rgb(best_rgb),
            'fill_rgb': best_rgb,
            'fill_gradient': grad_obj,
            'pred_fill': pred_fill,
            'line_color': line_hex,
            'line_width_pt': line_width_pt,
            'corner_radius_px': corner_r,
            'adj_px': adj_px,
            'erase_mask_local': erase_mask_local,
        }
    return None


def try_fit_two_zone_vertical_card(
    work_plate: np.ndarray,
    box: list[int],
    parent_patch: np.ndarray,
    direct_children_mask_local: np.ndarray,
) -> list[dict] | None:
    """Split a bordered/rounded card with a clean top header band into outer body + inner header shapes."""
    x, y, w, h = [int(v) for v in box]
    if w < 140 or h < 100:
        return None
    crop = work_plate[y:y + h, x:x + w].astype(np.float64)
    parent_f = parent_patch.astype(np.float64) if parent_patch.ndim == 3 else np.broadcast_to(
        np.asarray(parent_patch, dtype=np.float64), (h, w, 3)
    )
    row_lo = max(24, int(round(0.22 * h)))
    row_hi = min(h - 32, int(round(0.55 * h)))
    if row_hi <= row_lo + 4:
        return None
    x0_m, x1_m = min(12, w // 6), max(w - min(12, w // 6), w // 2 + 1)
    row_meds = np.median(crop[:, x0_m:x1_m], axis=1)
    steps = np.abs(row_meds[4:] - row_meds[:-4]).max(axis=1)
    s_lo = max(0, row_lo - 2)
    s_hi = min(len(steps), row_hi - 2)
    if s_hi <= s_lo:
        return None
    cand_split = s_lo + int(np.argmax(steps[s_lo:s_hi])) + 2
    if float(steps[cand_split - 2]) < 8.0:
        return None
    top_med = np.median(row_meds[4:max(5, cand_split - 3)], axis=0)
    bot_med = np.median(row_meds[min(h - 5, cand_split + 4):h - 4], axis=0)
    if float(np.abs(top_med - bot_med).max()) < 12.0:
        return None
    top_band_rows = row_meds[4:max(5, cand_split - 3)]
    if len(top_band_rows) >= 2 and float(np.percentile(np.abs(top_band_rows - top_med).max(axis=1), 85)) > 10.0:
        return None
    split_y = cand_split
    for ry in range(max(16, cand_split - 4), min(h - 24, cand_split + 5)):
        d_top = float(np.abs(row_meds[ry] - top_med).max())
        d_bot = float(np.abs(row_meds[ry] - bot_med).max())
        if d_bot < d_top:
            split_y = ry
            break
    if split_y < 24 or h - split_y < 32:
        return None

    par_top = parent_f[:split_y, :].copy()
    par_top[-2:, :] = top_med
    top_fit = try_fit_native_shape_v2(
        work_plate, [x, y, w, split_y], par_top, [], direct_children_mask_local[:split_y, :], cand_kind='box'
    )
    if top_fit is None:
        return None

    par_bot = parent_f[split_y:, :].copy()
    par_bot[:2, :] = top_med
    bot_fit = try_fit_native_shape_v2(
        work_plate, [x, y + split_y, w, h - split_y], par_bot, [], direct_children_mask_local[split_y:, :], cand_kind='box'
    )
    if bot_fit is not None:
        r_vals = [float(r) for r in (top_fit.get('corner_radius_px'), bot_fit.get('corner_radius_px')) if r is not None]
        outer_r = max(r_vals) if r_vals else None
        outer_geom = 'roundRect' if (outer_r is not None and outer_r >= 4.0) else 'rect'
        outer_fit = {
            'geometry': outer_geom,
            'custom_paths': None,
            'fill': bot_fit['fill'],
            'fill_rgb': bot_fit['fill_rgb'],
            'fill_gradient': bot_fit['fill_gradient'],
            'pred_fill': np.concatenate([top_fit['pred_fill'], bot_fit['pred_fill']], axis=0),
            'line_color': bot_fit['line_color'] if bot_fit['line_width_pt'] > 0 else top_fit['line_color'],
            'line_width_pt': bot_fit['line_width_pt'] if bot_fit['line_width_pt'] > 0 else top_fit['line_width_pt'],
            'corner_radius_px': outer_r if outer_geom == 'roundRect' else None,
            'bbox_offset_local': [0.0, 0.0, float(w), float(h)],
            'full_erase_mask_local': np.concatenate([top_fit['erase_mask_local'], bot_fit['erase_mask_local']], axis=0),
        }
        header_fit = {
            'geometry': outer_geom,
            'custom_paths': None,
            'fill': top_fit['fill'],
            'fill_rgb': top_fit['fill_rgb'],
            'fill_gradient': top_fit['fill_gradient'],
            'pred_fill': top_fit['pred_fill'],
            'line_color': top_fit['fill'],
            'line_width_pt': 0.0,
            'corner_radius_px': outer_r if outer_geom == 'roundRect' else None,
            'bbox_offset_local': [0.0, 0.0, float(w), float(split_y)],
            'full_erase_mask_local': outer_fit['full_erase_mask_local'],
        }
        return [outer_fit, header_fit]

    # Try inset lower body panel inside solid outer card (e.g. light-blue outer roundRect + inset white inner roundRect)
    lower = crop[split_y:, :, :]
    h_l = lower.shape[0]
    if w < 140 or h_l < 44:
        return None
    inner_bot_patch = lower[min(6, h_l // 6):max(min(8, h_l // 6) + 2, h_l - min(18, h_l // 4)), min(24, w // 6):max(w - min(24, w // 6), w // 2 + 1)]
    if inner_bot_patch.size == 0:
        return None
    in_bot_med = np.median(inner_bot_patch.reshape(-1, 3), axis=0)
    if float(np.abs(top_med - in_bot_med).max()) < 12.0:
        return None
    col_l_meds = np.median(lower[min(6, h_l // 6):max(min(8, h_l // 6) + 2, h_l - min(18, h_l // 4)), :], axis=0)
    pad_l = None
    saw_frame_l = False
    for ci in range(0, min(28, w // 6)):
        d_top = float(np.abs(col_l_meds[ci] - top_med).max())
        d_bot = float(np.abs(col_l_meds[ci] - in_bot_med).max())
        if d_top <= 14.0 and d_top < d_bot:
            saw_frame_l = True
        elif saw_frame_l and d_bot <= 9.0:
            pad_l = ci
            break
    pad_r = None
    saw_frame_r = False
    for ci in range(0, min(28, w // 6)):
        col_c = col_l_meds[w - 1 - ci]
        d_top = float(np.abs(col_c - top_med).max())
        d_bot = float(np.abs(col_c - in_bot_med).max())
        if d_top <= 14.0 and d_top < d_bot:
            saw_frame_r = True
        elif saw_frame_r and d_bot <= 9.0:
            pad_r = ci
            break
    if pad_l is None or pad_r is None or not (3 <= pad_l <= 24 and 3 <= pad_r <= 24):
        return None
    inner_w = w - pad_l - pad_r
    if inner_w < 100:
        return None
    row_l_meds = np.median(lower[:, pad_l:w - pad_r], axis=1)
    parent_med_bot = np.median(parent_f[split_y:].reshape(-1, 3), axis=0)
    outer_h_l = h_l
    while outer_h_l > 44 and float(np.abs(row_l_meds[outer_h_l - 1] - top_med).max()) > 16.0 and float(np.abs(row_l_meds[outer_h_l - 1] - parent_med_bot).max()) < float(np.abs(row_l_meds[outer_h_l - 1] - top_med).max()):
        outer_h_l -= 1
    bot_end_l = None
    saw_frame_b = False
    for ri in range(outer_h_l - 1, max(32, outer_h_l - 28), -1):
        d_top = float(np.abs(row_l_meds[ri] - top_med).max())
        d_bot = float(np.abs(row_l_meds[ri] - in_bot_med).max())
        if d_top <= 16.0 and d_top < d_bot:
            saw_frame_b = True
        elif saw_frame_b and d_bot <= 9.0:
            bot_end_l = ri + 1
            break
    if bot_end_l is None or bot_end_l < 36 or (outer_h_l - bot_end_l) < 3:
        return None

    inner_box = [x + pad_l, y + split_y, inner_w, bot_end_l]
    par_in = np.broadcast_to(top_med, (bot_end_l, inner_w, 3)).copy()
    inner_child = direct_children_mask_local[split_y:split_y + bot_end_l, pad_l:pad_l + inner_w]
    inner_fit = try_fit_native_shape_v2(
        work_plate, inner_box, par_in, [], inner_child, cand_kind='box'
    )
    if inner_fit is None:
        return None

    outer_h = split_y + outer_h_l
    outer_child = direct_children_mask_local[:outer_h, :].copy()
    outer_child[split_y:split_y + bot_end_l, pad_l:pad_l + inner_w] |= inner_fit['erase_mask_local']
    outer_fit_res = try_fit_native_shape_v2(
        work_plate, [x, y, w, outer_h], parent_f[:outer_h, :], [], outer_child, cand_kind='box'
    )
    if outer_fit_res is None:
        return None

    full_erase_loc = np.zeros((h, w), dtype=bool)
    full_erase_loc[:outer_h, :] = outer_fit_res['erase_mask_local'] | outer_child
    comb_pred = crop.copy()
    comb_pred[:outer_h, :] = outer_fit_res['pred_fill']
    comb_pred[split_y:split_y + bot_end_l, pad_l:pad_l + inner_w] = inner_fit['pred_fill']
    outer_out = {
        **outer_fit_res,
        'pred_fill': comb_pred,
        'bbox_offset_local': [0.0, 0.0, float(w), float(outer_h)],
        'full_erase_mask_local': full_erase_loc,
    }
    inner_out = {
        **inner_fit,
        'bbox_offset_local': [float(pad_l), float(split_y), float(inner_w), float(bot_end_l)],
        'full_erase_mask_local': full_erase_loc,
    }
    return [outer_out, inner_out]


def soft_shadow_halo_mask(
    work_plate: np.ndarray,
    canvas_field: np.ndarray,
    box: list[int],
    already_claimed: np.ndarray,
    unresolved_guard: np.ndarray,
) -> np.ndarray | None:
    """Detect a smooth exterior drop-shadow halo immediately outside a card so clean backing removes it."""
    tol = load_tolerance_config().get('shape_fitting', {})
    pad = int(tol.get('shadow_halo_pad_px', 7))
    max_diff = float(tol.get('shadow_max_rgb_diff', 28.0))
    if pad <= 0:
        return None
    h_img, w_img = work_plate.shape[:2]
    x, y, w, h = box
    if w < 100 or h < 44:
        return None
    rx0, ry0 = max(0, x - pad), max(0, y - pad)
    rx1, ry1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    ring = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
    ring[y - ry0:y - ry0 + h, x - rx0:x - rx0 + w] = False
    guard_sub = already_claimed[ry0:ry1, rx0:rx1] | unresolved_guard[ry0:ry1, rx0:rx1]
    ring &= ~guard_sub
    if not ring.any():
        return None

    plate_sub = work_plate[ry0:ry1, rx0:rx1].astype(np.float32)
    field_sub = canvas_field[ry0:ry1, rx0:rx1].astype(np.float32)
    diff = np.abs(plate_sub - field_sub).max(2)
    darker_or_tinted = (field_sub.mean(2) - plate_sub.mean(2)) >= -2.0
    # Reject high-frequency strokes inside the shadow ring
    blur_sub = cv2.GaussianBlur(plate_sub, (5, 5), 1.2)
    smooth = np.abs(plate_sub - blur_sub).max(2) <= 5.5
    halo_local = ring & (diff > 1.5) & (diff <= max_diff) & darker_or_tinted & smooth
    if int(halo_local.sum()) < 16:
        return None
    full = np.zeros((h_img, w_img), dtype=bool)
    full[ry0:ry1, rx0:rx1] = halo_local
    return full


def estimate_card_shadow(
    work_plate: np.ndarray,
    canvas_field: np.ndarray,
    halo_mask: np.ndarray | None,
) -> Shadow | None:
    """Derive subtle native `Shadow` from verified exterior shadow pixels before cleanup."""
    if halo_mask is None or int(halo_mask.sum()) < 24:
        return None
    diff_luma = (canvas_field[halo_mask].astype(np.float32) - work_plate[halo_mask].astype(np.float32)).mean(axis=1)
    darkening = float(np.median(diff_luma))
    if not (2.0 <= darkening <= 22.0):
        return None
    opacity = round(min(0.22, max(0.06, darkening / 130.0)), 3)
    return Shadow(color='1A2B44', opacity=opacity, blur_px=6.0, offset_x_px=0.0, offset_y_px=2.0)
