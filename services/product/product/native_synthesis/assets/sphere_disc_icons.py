"""Sphere, disc, and container-aware icon masks."""
from __future__ import annotations
from PIL import Image
from PIL import ImageDraw
from ..contracts import NativeShapeSpec
from collections.abc import Sequence
import cv2
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import hex_to_rgb
import math
import numpy as np
from ..cv_anchors import rgb_to_lab
from .alpha_unmix import _count_raw_cut_edge_px
from .alpha_unmix import _pad_transparent
from .photo_clean import _select_seed_components


def _is_dark_or_vivid_surface(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    shape: NativeShapeSpec,
    style: dict | None,
    text_excl: np.ndarray,
    icon_bbox: Sequence[float],
) -> bool:
    """Polarity-agnostic check for dark or vivid saturated container surfaces (where foreground icons
    are light/white or multi-polar white-disc composites)."""
    # Large cards can contain photos or several surface colors. Measure the
    # backdrop just outside this icon, within the parent, before using its style.
    ix, iy, iw, ih = icon_bbox
    sx, sy, sw, sh = shape.bbox
    if sw * sh > 4 * iw * ih:
        pad = max(3, min(10, round(min(iw, ih) * 0.20)))
        left = max(0, math.ceil(sx), math.floor(ix) - pad)
        top = max(0, math.ceil(sy), math.floor(iy) - pad)
        right = min(source_lab.shape[1], math.floor(sx + sw), math.ceil(ix + iw) + pad)
        bottom = min(source_lab.shape[0], math.floor(sy + sh), math.ceil(iy + ih) + pad)
        if right > left and bottom > top:
            ring = ~text_excl[top:bottom, left:right].copy()
            ring[max(0, math.floor(iy) - top):max(0, math.ceil(iy + ih) - top),
                 max(0, math.floor(ix) - left):max(0, math.ceil(ix + iw) - left)] = False
            neighbors = source_lab[top:bottom, left:right][ring]
            if len(neighbors) >= 12:
                lightness, a, b = np.median(neighbors, axis=0)
                return lightness < 60 or (math.hypot(a, b) >= 30 and lightness < 72)
    st = style or {}
    grad = st.get('fill_gradient')
    if isinstance(grad, dict) and len(grad.get('stops') or []) >= 2:
        c0 = np.array(hex_to_rgb(str(grad['stops'][0].get('color', 'FFFFFF'))), dtype=np.float32)
        c1 = np.array(hex_to_rgb(str(grad['stops'][-1].get('color', 'FFFFFF'))), dtype=np.float32)
        mid_rgb = 0.5 * (c0 + c1)
        lab_m = rgb_to_lab(mid_rgb)
        c_m = float(math.hypot(float(lab_m[1]), float(lab_m[2])))
        if float(lab_m[0]) < 62.0 or (c_m >= 32.0 and float(lab_m[0]) < 74.0):
            return True
    elif st.get('fill') and str(st.get('fill')).upper() != 'NONE':
        c_s = np.array(hex_to_rgb(str(st['fill'])), dtype=np.float32)
        lab_s = rgb_to_lab(c_s)
        c_m = float(math.hypot(float(lab_s[1]), float(lab_s[2])))
        if float(lab_s[0]) < 62.0 or (c_m >= 32.0 and float(lab_s[0]) < 74.0):
            return True

    h_img, w_img = source_rgb.shape[:2]
    x0 = max(0, int(round(shape.bbox[0])))
    y0 = max(0, int(round(shape.bbox[1])))
    x1 = min(w_img, int(round(shape.bbox[0] + shape.bbox[2])))
    y1 = min(h_img, int(round(shape.bbox[1] + shape.bbox[3])))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return False
    sub_lab = source_lab[y0:y1, x0:x1]
    non_txt = ~text_excl[y0:y1, x0:x1]
    pts = sub_lab[non_txt] if int(non_txt.sum()) >= 12 else sub_lab.reshape(-1, 3)
    med_l = np.median(pts, axis=0)
    chroma = float(math.hypot(float(med_l[1]), float(med_l[2])))
    return float(med_l[0]) < 60.0 or (chroma >= 30.0 and float(med_l[0]) < 72.0)


def _has_composite_disc_core(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    slot_bounds: tuple[int, int, int, int],
    parent_lab_med: np.ndarray,
    text_excl: np.ndarray,
    inner_mask: np.ndarray | None = None,
) -> bool:
    """Detect multi-polar composite sub-widgets (e.g. solid white circular disc enclosing a colored
    inner icon over a dark/blue pill) while keeping hollow white outline icons (`P09` museum, `P05`
    hexagon) transparent in the center."""
    ex0, ey0, ex1, ey1 = slot_bounds
    if ex1 - ex0 < 14 or ey1 - ey0 < 14:
        return False
    sub_lab = source_lab[ey0:ey1, ex0:ex1]
    t_sub = text_excl[ey0:ey1, ex0:ex1]
    valid_in = inner_mask if (inner_mask is not None and inner_mask.shape == sub_lab.shape[:2]) else np.ones(sub_lab.shape[:2], dtype=bool)
    disc_m = valid_in & (~t_sub) & (sub_lab[..., 0] >= max(78.0, float(parent_lab_med[0]) + 18.0)) & (delta_e_cie2000(sub_lab, parent_lab_med) >= 14.0)
    white_area = int(disc_m.sum())
    if white_area < 48:
        return False
    closed_d = cv2.morphologyEx(disc_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    inv = (~closed_d).astype(np.uint8)
    pad_i = np.pad(inv, 1, constant_values=1)
    cv2.floodFill(pad_i, None, (0, 0), 2)
    enclosed_hole = (pad_i[1:-1, 1:-1] == 1) & (~t_sub)
    hole_area = int(enclosed_hole.sum())
    if hole_area < 14:
        return False
    disc_med = np.median(sub_lab[disc_m], axis=0)
    hole_pts = sub_lab[enclosed_hole]
    hole_de = delta_e_cie2000(hole_pts, disc_med)
    if int((hole_de >= 16.0).sum()) < 12:
        return False

    # Case 1: Enclosed core is a distinct 3rd color different from parent pill background
    hole_med = np.median(hole_pts, axis=0)
    if float(delta_e_cie2000(hole_med, parent_lab_med)) >= 8.5:
        return True

    # Case 2: Solid white circular/rounded disc pad enclosing a parent-colored stencil icon (`P07` 11 pills),
    # vs a thin 2-3px hollow white outline (`P09` museum icon, `P05` hexagon) where 3x3 erosion strips the stroke
    eroded_white = int((cv2.erode(disc_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).sum())
    sil_u8 = (closed_d | enclosed_hole).astype(np.uint8)
    cnts, _ = cv2.findContours(sil_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 0.0
    if cnts:
        main_cnt = max(cnts, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(main_cnt)))
        if hull_area > 1.0:
            solidity = float(cv2.contourArea(main_cnt)) / hull_area
    return (
        white_area >= int(1.30 * hole_area)
        and eroded_white >= max(40, int(0.35 * white_area))
        and solidity >= 0.82
    )


def _extract_sphere_white_icon(
    source_rgb: np.ndarray,
    parent: NativeShapeSpec,
    w_img: int,
    h_img: int,
) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
    """Image-driven white icon extraction inside 3D colored sphere using radial-quadratic bg subtraction."""
    px, py, pw, ph = [float(v) for v in parent.bbox]
    pad = 14
    sx0 = max(0, int(math.floor(px)) - pad)
    sy0 = max(0, int(math.floor(py)) - pad)
    sx1 = min(w_img, int(math.ceil(px + pw)) + pad)
    sy1 = min(h_img, int(math.ceil(py + ph)) + pad)
    if sx1 <= sx0 + 16 or sy1 <= sy0 + 16:
        return None

    sub = source_rgb[sy0:sy1, sx0:sx1].astype(np.float32)
    sh, sw = sub.shape[:2]
    sat = sub.max(axis=2) - sub.min(axis=2)
    lum = sub.mean(axis=2)
    sph_m = (sat >= 68.0) & (lum <= 204.0)
    if int(sph_m.sum()) < 120:
        sph_m = (sat >= 52.0) & (lum <= 206.0)
    if int(sph_m.sum()) < 120:
        return None

    closed = cv2.morphologyEx(sph_m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    ff = (~closed).astype(np.uint8)
    ff_mask = np.zeros((sh + 2, sw + 2), np.uint8)
    for corner in ((0, 0), (sw - 1, 0), (0, sh - 1), (sw - 1, sh - 1)):
        if ff[corner[1], corner[0]] == 1:
            cv2.floodFill(ff, ff_mask, corner, 2)
    sph_filled = closed | (ff == 1)

    nlab, labs, stats, _ = cv2.connectedComponentsWithStats(sph_filled.astype(np.uint8), 8)
    target_cx = (px + pw * 0.5) - sx0
    target_cy = (py + ph * 0.5) - sy0
    best_k = None
    best_score = -1e9
    for k in range(1, nlab):
        xc, yc, wc, hc, ac = [int(v) for v in stats[k]]
        if ac < 200:
            continue
        dc = math.hypot((xc + wc * 0.5) - target_cx, (yc + hc * 0.5) - target_cy)
        score = float(ac) - dc * 40.0
        if score > best_score:
            best_score = score
            best_k = k
    if best_k is None:
        return None

    xc, yc, wc, hc, _ = [int(v) for v in stats[best_k]]
    bx_c, by_c = xc + wc * 0.5, yc + hc * 0.5
    rad_b = min(wc, hc) * 0.5
    gy0, gx0 = np.mgrid[0:sh, 0:sw]
    inner_geo = np.hypot(gx0.astype(np.float32) - bx_c, gy0.astype(np.float32) - by_c) <= max(10.0, rad_b - 4.0)
    inner_comp = cv2.erode((labs == best_k).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    inner = inner_geo if wc >= 24 and hc >= 24 and 0.72 <= (wc / max(1.0, hc)) <= 1.38 else inner_comp
    if int(inner.sum()) < 80:
        return None

    ys_in, xs_in = np.nonzero(inner)
    ccx = float(xs_in.mean())
    ccy = float(ys_in.mean())
    rad = max(12.0, math.sqrt(float(len(xs_in)) / math.pi))
    iy_min, iy_max = int(ys_in.min()), int(ys_in.max())

    min_c = sub.min(axis=2)
    chr_c = sub.max(axis=2) - min_c
    bg_m = inner & (~((min_c >= 175.0) & (chr_c <= 65.0)))
    if int(bg_m.sum()) < 40:
        bg_m = inner
    by_m, bx_m = np.nonzero(bg_m)
    nx = (bx_m.astype(np.float32) - ccx) / rad
    ny = (by_m.astype(np.float32) - ccy) / rad
    A = np.column_stack([np.ones_like(nx), nx, ny, nx * nx + ny * ny])
    coefs, *_ = np.linalg.lstsq(A, sub[by_m, bx_m], rcond=None)

    gy, gx = np.mgrid[0:sh, 0:sw]
    gnx = (gx.astype(np.float32) - ccx) / rad
    gny = (gy.astype(np.float32) - ccy) / rad
    bg_fit = np.clip(
        coefs[0] + gnx[..., None] * coefs[1] + gny[..., None] * coefs[2] + (gnx * gnx + gny * gny)[..., None] * coefs[3],
        0.0,
        255.0,
    )

    min_lift = min_c - bg_fit.min(axis=2)
    strong = inner & (min_lift >= 50.0) & (min_c >= 205.0)
    weak = inner & (min_lift >= 22.0) & (min_c >= 158.0)
    if not strong.any():
        return None

    nw_lab, w_labs, w_stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), 8)
    fg_cand = np.zeros_like(weak)
    in_h = max(1, iy_max - iy_min)
    for k in range(1, nw_lab):
        xc_k, yc_k, wc_k, hc_k, ac_k = [int(v) for v in w_stats[k]]
        if ac_k < 4:
            continue
        comp_m = (w_labs == k)
        if int((comp_m & strong).sum()) < 1:
            continue
        if (yc_k - iy_min) < 0.14 * in_h and hc_k <= 12 and float(min_lift[comp_m].max()) < 85.0:
            continue
        fg_cand |= comp_m
    if not fg_cand.any():
        return None

    kept = _select_seed_components(fg_cand, (ccx, ccy), max_gap=20.0, min_area=4)
    if not kept.any():
        return None

    dil = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha = np.clip((min_lift - 14.0) / 56.0, 0.0, 1.0)
    alpha[~dil] = 0.0
    alpha[alpha < 0.06] = 0.0
    if int((alpha >= 0.25).sum()) < 16:
        return None
    rgb_w = np.full((sh, sw, 3), 255, dtype=np.uint8)
    raw_rgba = np.dstack([rgb_w, np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)])
    inner_rim_cut = cv2.dilate((~inner).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24, extra_cut_mask=None)
    if int((kept & inner_rim_cut).sum()) >= 6:
        raw_cut += int((kept & inner_rim_cut).sum())
    padded_rgba, final_box = _pad_transparent(raw_rgba, (sx0, sy0, sw, sh), (w_img, h_img))
    return padded_rgba, final_box, raw_cut


def _is_vivid_or_dark_stroke(line_spec: dict | None, shape: NativeShapeSpec | None = None) -> bool:
    """Return True only when a container stroke is genuinely vivid (`sat >= 60`) or dark (`lum <= 185`),
    ignoring faint pastel hairlines like `#CDE0F5`."""
    col = None
    w_pt = 0.0
    if isinstance(line_spec, dict) and line_spec.get('color') not in (None, 'FFFFFF', 'none'):
        col = str(line_spec['color'])
        w_pt = float(line_spec.get('width_pt', 0.0) or 0.0)
    elif shape is not None and shape.stroke_color not in (None, 'FFFFFF', 'none'):
        col = str(shape.stroke_color)
        w_pt = float(shape.stroke_width_pt or 0.0)
    if not col or w_pt < 1.2:
        return False
    try:
        r_c, g_c, b_c = hex_to_rgb(col)
    except Exception:
        return False
    sat = max(r_c, g_c, b_c) - min(r_c, g_c, b_c)
    lum = (r_c + g_c + b_c) / 3.0
    return sat >= 60 or lum <= 185.0


def _container_inner_mask(
    shape: NativeShapeSpec,
    ex0: int,
    ey0: int,
    w: int,
    h: int,
    inset_px: int = 3,
    corner_radius_px: float | None = None,
) -> np.ndarray:
    """Boolean mask inside `shape.bbox` inset by `inset_px` in local `(ex0, ey0, w, h)` pixels."""
    if w <= 0 or h <= 0:
        return np.zeros((max(0, h), max(0, w)), dtype=bool)
    mask_img = Image.new('L', (w, h), 0)
    dr = ImageDraw.Draw(mask_img)
    x0 = shape.bbox[0] - float(ex0) + float(inset_px)
    y0 = shape.bbox[1] - float(ey0) + float(inset_px)
    x1 = shape.bbox[0] + shape.bbox[2] - float(ex0) - float(inset_px)
    y1 = shape.bbox[1] + shape.bbox[3] - float(ey0) - float(inset_px)
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return np.zeros((h, w), dtype=bool)
    if shape.geometry == 'ellipse':
        dr.ellipse([x0, y0, x1, y1], fill=255)
    elif 'round' in (shape.geometry or '').lower():
        if corner_radius_px is not None:
            cr = float(corner_radius_px)
        elif shape.corner_radius_px is not None:
            cr = float(shape.corner_radius_px)
        elif shape.role in ('header_pill', 'banner', 'dropdown_box'):
            cr = min(shape.bbox[2], shape.bbox[3]) * 0.5
        else:
            cr = min(shape.bbox[2], shape.bbox[3]) * 0.18
        rad = max(2.0, min((x1 - x0) * 0.5, (y1 - y0) * 0.5, max(2.0, cr - float(inset_px))))
        dr.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=255)
    else:
        dr.rectangle([x0, y0, x1, y1], fill=255)
    return np.array(mask_img, dtype=np.uint8) >= 128


def _extract_light_disc_icon(
    source_rgb: np.ndarray, source_lab: np.ndarray, bbox: Sequence[float], text_excl: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
    """Keep a low-contrast filled disc enclosing a strongly contrasting icon."""
    x, y, w, h = bbox
    if min(w, h) < 12 or max(w, h) > 120:
        return None
    cx, cy = x + w / 2, y + h / 2
    radius = int(math.ceil(max(w, h) * 1.05))
    height, width = source_rgb.shape[:2]
    x0, y0 = max(0, int(cx) - radius), max(0, int(cy) - radius)
    x1, y1 = min(width, int(cx) + radius + 1), min(height, int(cy) + radius + 1)
    crop = source_rgb[y0:y1, x0:x1]
    labs = source_lab[y0:y1, x0:x1]
    valid = ~text_excl[y0:y1, x0:x1]
    yy, xx = np.indices(crop.shape[:2])
    distance = np.hypot(xx + x0 - cx, yy + y0 - cy)
    exterior = (distance >= 0.90 * radius) & (distance <= radius) & valid
    if exterior.sum() < 24:
        return None
    backing = np.median(labs[exterior], axis=0)
    contrast = delta_e_cie2000(labs, backing)
    if np.median(contrast[exterior]) > 3.0:
        return None
    contours, _ = cv2.findContours(((contrast >= 4.0) & valid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (cx - x0, cy - y0), False) < 0:
            continue
        dx, dy, dw, dh = cv2.boundingRect(contour)
        if not (0.86 <= dw / dh <= 1.16 and min(dw, dh) >= max(18.0, 0.90 * max(w, h))):
            continue
        if dx == 0 or dy == 0 or dx + dw >= crop.shape[1] or dy + dh >= crop.shape[0]:
            continue
        radial = np.hypot((xx - dx - (dw - 1) / 2) / (dw / 2), (yy - dy - (dh - 1) / 2) / (dh / 2))
        measured = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.drawContours(measured, [contour], -1, 1, cv2.FILLED)
        round_area = radial <= 1.0
        if np.count_nonzero(round_area & (measured > 0)) < 0.93 * np.count_nonzero(round_area | (measured > 0)):
            continue
        outside_disc = (radial >= 1.06) & (radial <= 1.18) & valid
        if not outside_disc.any() or np.median(contrast[outside_disc]) >= 3.0:
            continue
        annulus = (radial >= 0.70) & (radial <= 0.90)
        rim_contrast = float(np.median(contrast[annulus]))
        if not 4.0 <= rim_contrast <= 22.0 or np.mean(contrast[annulus] >= 4.0) < 0.82:
            continue
        disc_color = np.median(labs[annulus], axis=0)
        if np.count_nonzero((radial < 0.72) & (delta_e_cie2000(labs, disc_color) >= 18.0)) < 20:
            continue
        # Preserve the original interior, including white holes in the glyph.
        # Unmix only antialiased perimeter pixels against the exterior sample.
        interior = cv2.erode(measured, np.ones((3, 3), np.uint8)) > 0
        edge = cv2.dilate(measured, np.ones((3, 3), np.uint8)) > 0
        alpha = np.where(interior, 1.0, np.where(edge, np.clip(contrast / rim_contrast, 0, 1), 0.0))
        alpha[alpha < 0.10] = 0.0
        bg_rgb = np.median(crop[exterior], axis=0)
        rgb = np.clip((crop - (1 - alpha[..., None]) * bg_rgb) / np.maximum(alpha[..., None], 0.1), 0, 255)
        rgba = np.dstack([np.rint(rgb).astype(np.uint8), np.rint(alpha * 255).astype(np.uint8)])
        padded, box = _pad_transparent(rgba, (x0, y0, x1 - x0, y1 - y0), (width, height), text_excl=text_excl)
        return padded, box, 0
    return None
