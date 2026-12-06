"""Stage 3 deterministic clean-canvas background synthesis: master-template transfer,
stroke-halo scenic text erase, and full source CC + radial drop-shadow footprint erase."""

from __future__ import annotations

from ..core.geometry import union_box as _union_box

from ..core.geometry import inter_area as _inter_area

from collections.abc import Sequence

import json

import math

from pathlib import Path

import cv2

import numpy as np

from PIL import Image

from ...materialize import digest

from ..contracts import CVAnchorPack, NativeSlideBlueprint

from ..cv_anchors import delta_e_cie2000, expand_logo_bbox_cc, matching_logo_bounds, rgb_to_lab


from .. import clean_canvas as _cc_ns

def _mask_bbox(mask: np.ndarray, box: Sequence[float], pad: int = 0) -> None:
    h, w = mask.shape[:2]
    x0 = max(0, int(math.floor(float(box[0]))) - pad)
    y0 = max(0, int(math.floor(float(box[1]))) - pad)
    x1 = min(w, int(math.ceil(float(box[0]) + float(box[2]))) + pad)
    y1 = min(h, int(math.ceil(float(box[1]) + float(box[3]))) + pad)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True


def _lookup_mask(
    key: str | None,
    masks: dict[str, np.ndarray] | None,
    ink_masks: dict[str, np.ndarray] | None,
    shape_hw: tuple[int, int],
) -> np.ndarray | None:
    if not key:
        return None
    for store in (ink_masks, masks):
        if isinstance(store, dict) and key in store:
            arr = store[key]
            if isinstance(arr, np.ndarray) and arr.shape[:2] == shape_hw:
                return arr.astype(bool) if arr.ndim == 2 else None
    return None


def _resolve_master_plate(
    master_plate: np.ndarray | None,
    masks: dict[str, np.ndarray] | None,
    anchor_pack: CVAnchorPack | None,
    shape_hw: tuple[int, int],
) -> np.ndarray | None:
    h, w = shape_hw
    if isinstance(master_plate, np.ndarray) and master_plate.shape == (h, w, 3):
        return master_plate.astype(np.uint8)
    if isinstance(masks, dict):
        mp = masks.get('master_plate')
        if isinstance(mp, np.ndarray) and mp.shape == (h, w, 3):
            return mp.astype(np.uint8)
        if anchor_pack is not None and anchor_pack.master_plate_ref:
            mp2 = masks.get(anchor_pack.master_plate_ref)
            if isinstance(mp2, np.ndarray) and mp2.shape == (h, w, 3):
                return mp2.astype(np.uint8)
    if anchor_pack is not None and anchor_pack.master_plate_ref:
        p = Path(anchor_pack.master_plate_ref)
        if p.is_file():
            with Image.open(p) as im:
                arr = np.asarray(im.convert('RGB'))
            if arr.shape == (h, w, 3):
                return arr
    return None


def _resolve_static_master_mask(
    masks: dict[str, np.ndarray] | None,
    anchor_pack: CVAnchorPack | None,
    shape_hw: tuple[int, int],
) -> np.ndarray | None:
    h, w = shape_hw
    if isinstance(masks, dict):
        sm = masks.get('static_master_mask')
        if isinstance(sm, np.ndarray) and sm.shape == (h, w):
            return sm.astype(bool)
        if anchor_pack is not None and anchor_pack.static_master_mask_ref:
            sm2 = masks.get(anchor_pack.static_master_mask_ref)
            if isinstance(sm2, np.ndarray) and sm2.shape == (h, w):
                return sm2.astype(bool)
    if anchor_pack is not None and anchor_pack.static_master_mask_ref:
        p = Path(anchor_pack.static_master_mask_ref)
        if p.is_file():
            with Image.open(p) as im:
                arr = np.asarray(im.convert('L'))
            if arr.shape == (h, w):
                return arr >= 128
    return None


def _fit_local_exterior_plane(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    ubox: Sequence[float],
    win_bounds: tuple[int, int, int, int],
    excl_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a smooth 2D linear RGB & Lab background model over `win_bounds` from exterior `[ubox - 48, ubox + 48]`."""
    h, w = src_rgb.shape[:2]
    wx0, wy0, wx1, wy1 = win_bounds
    wh, ww = wy1 - wy0, wx1 - wx0

    bx0 = max(0, int(math.floor(float(ubox[0]))) - 48)
    by0 = max(0, int(math.floor(float(ubox[1]))) - 48)
    bx1 = min(w, int(math.ceil(float(ubox[0]) + float(ubox[2]))) + 48)
    by1 = min(h, int(math.ceil(float(ubox[1]) + float(ubox[3]))) + 48)

    ring = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
    ix0 = max(0, int(math.floor(float(ubox[0]))) - 6 - bx0)
    iy0 = max(0, int(math.floor(float(ubox[1]))) - 6 - by0)
    ix1 = min(bx1 - bx0, int(math.ceil(float(ubox[0]) + float(ubox[2]))) + 6 - bx0)
    iy1 = min(by1 - by0, int(math.ceil(float(ubox[1]) + float(ubox[3]))) + 6 - by0)
    if ix1 > ix0 and iy1 > iy0:
        ring[iy0:iy1, ix0:ix1] = False

    ring_clean = ring & (~excl_mask[by0:by1, bx0:bx1])
    if int(ring_clean.sum()) < 24:
        ring_clean = ring
    ry, rx = np.nonzero(ring_clean)
    if len(ry) < 8:
        bdr = np.concatenate([
            src_rgb[wy0:min(wy1, wy0 + 2), wx0:wx1].reshape(-1, 3),
            src_rgb[max(wy0, wy1 - 2):wy1, wx0:wx1].reshape(-1, 3),
        ], axis=0).astype(np.float32)
        med = np.median(bdr, axis=0) if len(bdr) else np.array([255.0, 255.0, 255.0], dtype=np.float32)
        bg_rgb = np.broadcast_to(med, (wh, ww, 3)).copy()
        return bg_rgb, rgb_to_lab(bg_rgb)

    pts_rgb = src_rgb[by0:by1, bx0:bx1][ry, rx].astype(np.float32)
    pts_lab = src_lab[by0:by1, bx0:bx1][ry, rx]
    med_lab = np.median(pts_lab, axis=0)
    de_inlier = delta_e_cie2000(pts_lab, med_lab)
    keep = de_inlier <= max(8.0, float(np.percentile(de_inlier, 75)) * 1.35)
    if int(keep.sum()) >= 16:
        ry, rx, pts_rgb = ry[keep], rx[keep], pts_rgb[keep]

    abs_y = (ry + by0 - wy0).astype(np.float32) / max(1.0, float(wh)) - 0.5
    abs_x = (rx + bx0 - wx0).astype(np.float32) / max(1.0, float(ww)) - 0.5
    A = np.column_stack([np.ones_like(abs_x), abs_x, abs_y])
    coefs, *_ = np.linalg.lstsq(A, pts_rgb, rcond=None)
    gy, gx = np.mgrid[0:wh, 0:ww]
    gy_n = gy.astype(np.float32) / max(1.0, float(wh)) - 0.5
    gx_n = gx.astype(np.float32) / max(1.0, float(ww)) - 0.5
    bg_rgb = np.clip(coefs[0] + gx_n[..., None] * coefs[1] + gy_n[..., None] * coefs[2], 0.0, 255.0)
    return bg_rgb, rgb_to_lab(bg_rgb)


def _expand_footprint_and_shadow(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    ubox: Sequence[float],
    excl_other_seeds: np.ndarray,
    *,
    neighbor_core: np.ndarray | None = None,
    global_protect_mask: np.ndarray | None = None,
    known_core: np.ndarray | None = None,
    residual_protect: np.ndarray | None = None,
    geometry: str | None = None,
    radius: float | None = None,
    line_color: str | None = None,
    grow_x: int = 40,
    grow_y: int = 36,
    shadow_sweep_px: int = 28,
    base_pad: int = 10,
    static_guard: np.ndarray | None = None,
    master_plate: np.ndarray | None = None,
) -> np.ndarray:
    """Grow full source foreground footprint (`DeltaE2000 >= 4.5`) from `ubox` plus a `+28px`
    monotonic radial drop-shadow sweep."""
    h, w = src_rgb.shape[:2]
    ux0, uy0, uw, uh = [float(v) for v in ubox[:4]]
    ux1, uy1 = ux0 + uw, uy0 + uh

    margin_x = max(grow_x, shadow_sweep_px + 8, base_pad)
    margin_y = max(grow_y, shadow_sweep_px + 8, base_pad)
    wx0 = max(0, int(math.floor(ux0)) - margin_x)
    wy0 = max(0, int(math.floor(uy0)) - margin_y)
    wx1 = min(w, int(math.ceil(ux1)) + margin_x)
    wy1 = min(h, int(math.ceil(uy1)) + margin_y)
    if wx1 <= wx0 + 2 or wy1 <= wy0 + 2:
        out = np.zeros((h, w), dtype=bool)
        _cc_ns._mask_bbox(out, ubox, pad=0)
        return out

    wh, ww = wy1 - wy0, wx1 - wx0
    bg_rgb, bg_lab = _cc_ns._fit_local_exterior_plane(src_rgb, src_lab, ubox, (wx0, wy0, wx1, wy1), excl_other_seeds)
    win_rgb = src_rgb[wy0:wy1, wx0:wx1].astype(np.float32)
    win_lab = src_lab[wy0:wy1, wx0:wx1]

    de_ext = delta_e_cie2000(win_lab, bg_lab)
    l2_ext = np.linalg.norm(win_rgb - bg_rgb, axis=2)

    sx0 = max(0, int(math.floor(ux0)) - wx0)
    sy0 = max(0, int(math.floor(uy0)) - wy0)
    sx1 = min(ww, int(math.ceil(ux1)) - wx0)
    sy1 = min(wh, int(math.ceil(uy1)) - wy0)

    seed_core = np.zeros((wh, ww), dtype=bool)
    seed_core[max(0, sy0):min(wh, sy1), max(0, sx0):min(ww, sx1)] = True

    contour_distance = None
    if geometry in ('roundRect', 'ellipse'):
        yy, xx = np.indices(seed_core.shape)
        cx, cy = (sx0 + sx1) / 2, (sy0 + sy1) / 2
        hw, hh = max(0.5, (sx1 - sx0) / 2), max(0.5, (sy1 - sy0) / 2)
        if geometry == 'ellipse':
            seed_core &= ((xx + 0.5 - cx) / hw) ** 2 + ((yy + 0.5 - cy) / hh) ** 2 <= 1
        elif radius is not None:
            r = max(0.0, min(float(radius), hw, hh))
            contour_distance = (
                np.hypot(
                    np.maximum(0, np.abs(xx + 0.5 - cx) - hw + r), np.maximum(0, np.abs(yy + 0.5 - cy) - hh + r)
                )
                - r
            )
            seed_core &= contour_distance <= 0
    if not seed_core.any():
        return np.zeros((h, w), bool)

    grow_box = np.zeros((wh, ww), dtype=bool)
    grow_box[
        max(0, sy0 - grow_y):min(wh, sy1 + grow_y),
        max(0, sx0 - grow_x):min(ww, sx1 + grow_x),
    ] = True

    fg_cand = grow_box & ((de_ext >= 4.5) | (l2_ext >= 12.0))
    # Classify disconnected residuals before any operation can bridge a gap.
    roi = np.s_[wy0:wy1, wx0:wx1]
    blocked = np.zeros_like(seed_core)
    if neighbor_core is not None:
        # Count every owner, then subtract the current object's own rectangular
        # contribution before testing its curved silhouette.
        own_box = np.zeros_like(seed_core)
        own_box[sy0:sy1, sx0:sx1] = True
        blocked |= (neighbor_core[roi] > own_box.astype(np.uint16)) & ~seed_core
    if global_protect_mask is not None:
        blocked |= global_protect_mask[roi]
    fg_cand &= ~blocked
    _, labels = cv2.connectedComponents(fg_cand.astype(np.uint8), connectivity=8)
    attached = np.isin(labels, np.unique(labels[seed_core & fg_cand])) & fg_cand

    # Nearest inner sample supplies the local foreground endpoint of the AA ramp.
    yy, xx = np.indices(seed_core.shape)
    nx = np.clip(xx, max(0, sx0), max(0, sx1 - 1))
    ny = np.clip(yy, max(0, sy0), max(0, sy1 - 1))
    if geometry in ('roundRect', 'ellipse'):
        _, nearest = cv2.distanceTransformWithLabels(
            (~seed_core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        inner_y, inner_x = np.nonzero(seed_core)
        ny, nx = inner_y[nearest - 1], inner_x[nearest - 1]
    distance = contour_distance if contour_distance is not None else np.hypot(xx - nx, yy - ny)
    # Follow only edge-colour-consistent material continuously connected to the measured core.
    fringe = attached & ~seed_core & (distance <= base_pad) & ~blocked
    if fringe.any():
        fringe[fringe] = delta_e_cie2000(win_lab[fringe], win_lab[ny[fringe], nx[fringe]]) <= 22.0
        _, chains = cv2.connectedComponents((seed_core | fringe).astype(np.uint8), connectivity=8)
        fringe &= np.isin(chains, np.unique(chains[seed_core]))
    # An outlined frame may have a thin background-coloured slit between the
    # nominal bbox and its real stroke. Require a long matching parallel edge.
    if line_color and len(line_color) == 6:
        rim = (distance > 0) & (distance <= 8) & fg_cand
        if rim.any():
            line_lab = rgb_to_lab(np.array(list(bytes.fromhex(line_color)), dtype=np.uint8)[None, None])[0, 0]
            rim[rim] = delta_e_cie2000(win_lab[rim], line_lab) <= 22
            _, rim_labels, stats, _ = cv2.connectedComponentsWithStats(rim.astype(np.uint8))
            for label, (left, top, width, height, _) in enumerate(stats[1:], 1):
                horizontal = width >= max(24, 0.25 * uw) and width >= 4 * height
                vertical = height >= max(24, 0.35 * uh) and height >= 4 * width
                if not (horizontal or vertical):
                    continue
                box = np.s_[top:top + height, left:left + width]
                fragment = rim_labels[box] == label
                # A clipped slice of an unrelated component is not a frame stroke.
                source_labels = np.unique(labels[box][fragment])
                components = np.isin(labels, source_labels)
                if (components & ~attached & (distance > 10)).any():
                    continue
                fringe[box] |= fragment
    solid = seed_core | fringe
    if fringe.any():
        distance, nearest = cv2.distanceTransformWithLabels(
            (~solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        inner_y, inner_x = np.nonzero(solid)
        ny, nx = inner_y[nearest - 1], inner_x[nearest - 1]
    direction = win_rgb[ny, nx] - bg_rgb
    length_sq = (direction * direction).sum(axis=2)
    t = ((win_rgb - bg_rgb) * direction).sum(axis=2) / np.maximum(length_sq, 1)
    bright = bg_rgb.mean(axis=2) >= 200
    aa = (distance > 0) & (distance <= np.where(bright, 7, 2)) & (length_sq >= 144) & (t >= np.where(bright, 0.02, 0.05)) & (t <= 1.08) & ~blocked & ~(fg_cand & ~attached)
    if aa.any():
        projected = bg_rgb[aa] + np.clip(t[aa], 0, 1)[:, None] * direction[aa]
        aa[aa] = delta_e_cie2000(win_lab[aa], rgb_to_lab(projected)) <= np.where(bright[aa], 5.0, 3.5)
    # Only ramps that touch the inner edge own their outer samples.
    _, ramps = cv2.connectedComponents((solid | aa).astype(np.uint8), connectivity=8)
    footprint = solid | (aa & np.isin(ramps, np.unique(ramps[seed_core])))
    if global_protect_mask is not None:
        residual = fg_cand & ~attached & ~footprint
        if known_core is not None:
            residual &= ~known_core[roi]
        padding = cv2.dilate(residual.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if residual_protect is None:
            residual_protect = global_protect_mask
        residual_protect[roi] |= padding & ~seed_core & ~(known_core[roi] if known_core is not None else seed_core)

    # +28px monotonic radial drop-shadow sweep around object footprint
    shadow_mask = np.zeros((wh, ww), dtype=bool)
    if shadow_sweep_px > 0 and (~footprint).any():
        dist_out = cv2.distanceTransform((~footprint).astype(np.uint8), cv2.DIST_L2, 5)
        in_sweep = (dist_out > 0.0) & (dist_out <= float(shadow_sweep_px))
        if int(in_sweep.sum()) >= 16:
            r_inner = (dist_out > 0.0) & (dist_out <= 9.0)
            r_outer = (dist_out > 18.0) & (dist_out <= float(shadow_sweep_px) + 6.0)
            med_in = float(np.median(l2_ext[r_inner])) if int(r_inner.sum()) >= 8 else 0.0
            med_out = float(np.median(l2_ext[r_outer])) if int(r_outer.sum()) >= 8 else 0.0
            gray_w = cv2.cvtColor(src_rgb[wy0:wy1, wx0:wx1], cv2.COLOR_RGB2GRAY)
            gx_s = cv2.Sobel(gray_w, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy_s = cv2.Sobel(gray_w, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            grad_mag = np.hypot(gx_s, gy_s)
            soft_shadow_px = (
                in_sweep & ~blocked & ~(fg_cand & ~attached)
                & ((l2_ext >= 5.5) & (de_ext >= 3.0))
                & (l2_ext <= 46.0)
                & (grad_mag <= 14.0)
            )
            if med_in >= med_out + 1.2 or int((soft_shadow_px & r_inner).sum()) >= 12:
                # Keep connected soft-shadow halos attached to footprint_padded
                sh_seed = cv2.dilate(footprint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                n_s, lbl_s, _, _ = cv2.connectedComponentsWithStats(soft_shadow_px.astype(np.uint8), 8)
                for sid in range(1, n_s):
                    scomp = lbl_s == sid
                    if (scomp & sh_seed).any():
                        shadow_mask |= scomp

    local_erase = (footprint | shadow_mask) & ~blocked
    if static_guard is not None and master_plate is not None:
        mp_win = master_plate[wy0:wy1, wx0:wx1].astype(np.float32)
        clean_master = static_guard[wy0:wy1, wx0:wx1] & (np.abs(win_rgb - mp_win).max(axis=2) <= 3.5) & (~seed_core)
        local_erase &= (~clean_master)

    out = np.zeros((h, w), dtype=bool)
    out[wy0:wy1, wx0:wx1] = local_erase
    return out


def _compute_scenic_text_halo_mask(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    tbox: Sequence[float],
    h_line: float,
    existing_stroke_mask: np.ndarray | None = None,
    blocked: np.ndarray | None = None,
) -> np.ndarray:
    """Erase exact glyph stroke CCs dilated by `max(6, round(0.18 * h_line))` px instead of rectangular slabs."""
    h, w = src_rgb.shape[:2]
    r_halo = max(6, min(28, int(round(0.18 * max(8.0, float(h_line))))))
    reach = max(10, min(24, round(0.28 * max(8, h_line))))
    reach_x = max(18, min(36, round(0.60 * max(8, h_line))))
    pad_s = reach_x + r_halo + 8
    wx0 = max(0, int(math.floor(float(tbox[0]))) - pad_s)
    wy0 = max(0, int(math.floor(float(tbox[1]))) - pad_s)
    wx1 = min(w, int(math.ceil(float(tbox[0]) + float(tbox[2]))) + pad_s)
    wy1 = min(h, int(math.ceil(float(tbox[1]) + float(tbox[3]))) + pad_s)
    out = np.zeros((h, w), dtype=bool)
    if wx1 <= wx0 + 2 or wy1 <= wy0 + 2:
        return out

    local = np.s_[wy0:wy1, wx0:wx1]
    box_x, box_y, box_w, box_h = tbox

    def bounds(pad, horizontal=None):
        horizontal = pad if horizontal is None else horizontal
        return np.s_[
            max(0, math.floor(box_y) - pad - wy0) : min(wy1, math.ceil(box_y + box_h) + pad) - wy0,
            max(0, math.floor(box_x) - horizontal - wx0) : min(wx1, math.ceil(box_x + box_w) + horizontal) - wx0,
        ]

    allowed = np.zeros_like(out[local])
    allowed[bounds(reach, reach_x)] = True
    exclude = blocked.copy() if blocked is not None else np.zeros_like(out)
    exclude[local] |= allowed
    if blocked is not None:
        allowed &= ~blocked[local]
    _, background = _cc_ns._fit_local_exterior_plane(src_rgb, src_lab, tbox, (wx0, wy0, wx1, wy1), exclude)
    lab = src_lab[local]
    contrast = delta_e_cie2000(lab, background)
    seed = np.zeros_like(allowed)
    inner = bounds(max(8, round(0.22 * max(8.0, float(h_line)))), max(10, round(0.30 * max(8.0, float(h_line)))))
    if existing_stroke_mask is not None:
        seed[inner] = existing_stroke_mask[local][inner]
    samples = contrast[inner][allowed[inner]]
    threshold = 6.0
    if samples.size and samples.max() >= 6.5:
        scale = 255 / samples.max()
        otsu, _ = cv2.threshold(
            np.rint(samples * scale).astype('uint8'), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        threshold = max(6, min(14, 0.65 * otsu / scale))
        seed[inner] |= contrast[inner] >= threshold
    seed &= allowed
    if not seed.any():
        return out
    stroke_lab = np.median(lab[seed], axis=0)
    grow = allowed & (contrast >= max(4.5, 0.55 * threshold)) & (delta_e_cie2000(lab, stroke_lab) <= 26)
    near_seed = cv2.dilate(seed.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
    _, labels = cv2.connectedComponents((grow | seed).astype('uint8'), connectivity=8)
    selected = np.unique(labels[near_seed & (grow | seed)])
    strokes = np.isin(labels, selected) & allowed
    fringe = cv2.dilate(strokes.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_halo + 1, 2 * r_halo + 1))
    halo = cv2.dilate(strokes.astype('uint8'), kernel).astype(bool)
    # A nearby horizon can differ from the fitted plane without joining the glyph.
    halo &= allowed & (contrast >= 2.5)
    _, fringes = cv2.connectedComponents((halo | (fringe & allowed)).astype('uint8'), connectivity=8)
    out[local] = (fringe | halo) & allowed & np.isin(fringes, np.unique(fringes[strokes]))
    return out


__all__ = [name for name in globals() if not name.startswith("__") and name != "_cc_ns"]
