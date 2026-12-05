"""Stage 3 deterministic clean-canvas background synthesis: master-template transfer,
stroke-halo scenic text erase, and full source CC + radial drop-shadow footprint erase."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..materialize import digest
from .contracts import CVAnchorPack, NativeSlideBlueprint
from .cv_anchors import delta_e_cie2000, expand_logo_bbox_cc, matching_logo_bounds, rgb_to_lab


def _mask_bbox(mask: np.ndarray, box: Sequence[float], pad: int = 0) -> None:
    h, w = mask.shape[:2]
    x0 = max(0, int(math.floor(float(box[0]))) - pad)
    y0 = max(0, int(math.floor(float(box[1]))) - pad)
    x1 = min(w, int(math.ceil(float(box[0]) + float(box[2]))) + pad)
    y1 = min(h, int(math.ceil(float(box[1]) + float(box[3]))) + pad)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True


def _union_box(a: Sequence[float], b: Sequence[float] | None) -> list[float]:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    if b is None or len(b) != 4:
        return [ax0, ay0, aw, ah]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    x0 = min(ax0, bx0)
    y0 = min(ay0, by0)
    x1 = max(ax0 + aw, bx0 + bw)
    y1 = max(ay0 + ah, by0 + bh)
    return [x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)]


def _inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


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
        _mask_bbox(out, ubox, pad=0)
        return out

    wh, ww = wy1 - wy0, wx1 - wx0
    bg_rgb, bg_lab = _fit_local_exterior_plane(src_rgb, src_lab, ubox, (wx0, wy0, wx1, wy1), excl_other_seeds)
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
    _, background = _fit_local_exterior_plane(src_rgb, src_lab, tbox, (wx0, wy0, wx1, wy1), exclude)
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


def _blend_donor_component(
    out: np.ndarray,
    donor: np.ndarray,
    comp: np.ndarray,
    ring: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Blend `donor` into `out` over `comp` using ring exposure offset + seamless/feathered blending."""
    h, w = out.shape[:2]
    x0, y0, bw, bh = bbox
    ring_diff = out[ring].astype(np.float32) - donor[ring].astype(np.float32)
    if len(ring_diff):
        center = np.median(ring_diff, axis=0)
        distance = np.max(np.abs(ring_diff - center), axis=1)
        ring_diff = ring_diff[distance <= np.percentile(distance, 85)]
    med_off = np.clip(np.median(ring_diff, axis=0), -18.0, 18.0) if len(ring_diff) else np.zeros(3, dtype=np.float32)

    px0, py0 = max(0, x0 - 8), max(0, y0 - 8)
    px1, py1 = min(w, x0 + bw + 8), min(h, y0 + bh + 8)
    donor_adj = np.clip(np.rint(donor[py0:py1, px0:px1].astype(np.float32) + med_off[None, None, :]), 0, 255).astype(np.uint8)
    comp_sub = comp[py0:py1, px0:px1]

    # Try OpenCV Poisson seamlessClone when ROI is strictly interior and non-degenerate
    if (
        bw >= 16 and bh >= 16
        and px0 >= 2 and py0 >= 2 and px1 <= w - 2 and py1 <= h - 2
        and not comp_sub[0, :].any() and not comp_sub[-1, :].any()
        and not comp_sub[:, 0].any() and not comp_sub[:, -1].any()
    ):
        mask_u8 = cv2.dilate(comp_sub.astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
        if not mask_u8[0, :].any() and not mask_u8[-1, :].any() and not mask_u8[:, 0].any() and not mask_u8[:, -1].any():
            try:
                ys_m, xs_m = np.nonzero(mask_u8 > 0)
                center = (int((xs_m.min() + xs_m.max()) // 2), int((ys_m.min() + ys_m.max()) // 2))
                cloned = cv2.seamlessClone(donor_adj, out[py0:py1, px0:px1], mask_u8, center, cv2.NORMAL_CLONE)
                # Guard against Poisson drift if boundary ring touched any residual gradient
                drift = float(np.abs(cloned[comp_sub].astype(np.float32) - donor_adj[comp_sub].astype(np.float32)).mean())
                if drift <= 9.0:
                    res = out.copy()
                    res[py0:py1, px0:px1][comp_sub] = cloned[comp_sub]
                    return res
            except cv2.error:
                pass

    # Feathered alpha blend across boundary seam
    res = out.copy()
    dil3 = cv2.dilate(comp_sub.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    alpha = cv2.GaussianBlur(dil3, (7, 7), 1.6)[..., None]
    blended = np.clip(
        np.rint(donor_adj.astype(np.float32) * alpha + res[py0:py1, px0:px1].astype(np.float32) * (1.0 - alpha)),
        0,
        255,
    ).astype(np.uint8)
    upd = dil3 > 0
    res[py0:py1, px0:px1][upd] = blended[upd]
    return res


def _consistent_donor_interior(cand_d, comp, ring, bbox):
    h, w = comp.shape
    x0, y0, bw, bh = bbox
    ry, rx = np.nonzero(ring)
    rx0_p, ry0_p = max(0, x0 - 12), max(0, y0 - 12)
    rx1_p, ry1_p = min(w, x0 + bw + 12), min(h, y0 + bh + 12)
    gray_roi = cv2.cvtColor(cand_d[ry0_p:ry1_p, rx0_p:rx1_p], cv2.COLOR_RGB2GRAY)
    gx_d = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_d = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gmag = np.hypot(gx_d, gy_d)
    c_roi = comp[ry0_p:ry1_p, rx0_p:rx1_p]
    r_roi = ring[ry0_p:ry1_p, rx0_p:rx1_p]
    g_in_p95 = float(np.percentile(gmag[c_roi], 95)) if c_roi.any() else 0.0
    g_in_p99 = float(np.percentile(gmag[c_roi], 99)) if c_roi.any() else 0.0
    g_ring_p95 = float(np.percentile(gmag[r_roi], 95)) if r_roi.any() else 0.0
    ring_med_rgb = np.median(cand_d[ry, rx].astype(np.float32), axis=0)
    in_dists = np.linalg.norm(cand_d[comp].astype(np.float32) - ring_med_rgb, axis=1)
    in_dev_p90 = float(np.percentile(in_dists, 90))
    in_dev_p99 = float(np.percentile(in_dists, 99))
    ring_dev_p90 = float(
        np.percentile(np.linalg.norm(cand_d[ry, rx].astype(np.float32) - ring_med_rgb, axis=1), 90)
    )
    outlier_m = np.zeros((ry1_p - ry0_p, rx1_p - rx0_p), dtype=np.uint8)
    outlier_m[c_roi] = (
        np.linalg.norm(cand_d[ry0_p:ry1_p, rx0_p:rx1_p][c_roi].astype(np.float32) - ring_med_rgb, axis=1)
        > max(18.0, 2.5 * ring_dev_p90 + 8.0)
    ).astype(np.uint8)
    n_out, _, st_out, _ = cv2.connectedComponentsWithStats(outlier_m, 8)
    max_out_cc = max((int(st_out[k_o, 4]) for k_o in range(1, n_out)), default=0)
    return (
        g_in_p95 <= max(8.5, 2.2 * g_ring_p95 + 4.5)
        and g_in_p99 <= max(14.0, 2.5 * g_ring_p95 + 6.0)
        and in_dev_p90 <= max(14.0, 2.2 * ring_dev_p90 + 6.0)
        and in_dev_p99 <= max(24.0, 2.6 * ring_dev_p90 + 10.0)
        and max_out_cc < 16
    )


def _try_donor_fill(
    work: np.ndarray,
    mask: np.ndarray,
    donor_images: list[np.ndarray],
    *,
    master_plate: np.ndarray | None = None,
    master_valid_mask: np.ndarray | None = None,
    scenic_text_mask: np.ndarray | None = None,
    forbidden_donor_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer clean master-plate or sibling donor patches where boundary rings match (`L1 <= 6.0`)
    For glyph-shaped holes, require interior texture to agree with the observed backdrop."""
    if (master_plate is None and not donor_images) or not mask.any():
        return work, mask
    h, w = work.shape[:2]
    original_mask = mask.copy()
    out = work.copy()
    rem = mask.copy()
    if forbidden_donor_mask is not None:
        mask = mask & ~forbidden_donor_mask
        rem = mask.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), 8)
    k15 = np.ones((15, 15), dtype=np.uint8)

    valid_donors = [d for d in donor_images if isinstance(d, np.ndarray) and d.shape[:2] == (h, w)]

    for idx in range(1, num_labels):
        comp = labels == idx
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        x0, y0, bw, bh, _ = [int(v) for v in stats[idx]]
        ring = (cv2.dilate(comp.astype(np.uint8), k15) > 0) & (~rem)
        ry, rx = np.nonzero(ring)
        if len(ry) < 20:
            continue
        ring_src = out[ry, rx].astype(np.float32)

        text_component = scenic_text_mask is not None and scenic_text_mask[comp].mean() >= 0.35

        def suitable_texture(donor, ring_mae):
            if not text_component:
                return True
            area_roi = np.s_[max(0, y0 - 1) : y0 + bh + 1, max(0, x0 - 1) : x0 + bw + 1]
            inner = donor[comp].std(axis=0)
            gray = cv2.cvtColor(donor[area_roi], cv2.COLOR_RGB2GRAY)
            grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 8)
            if inner.max() <= 6 and np.percentile(grad[comp[area_roi]], 95) <= 4.5:
                return True
            return ring_mae <= 3 and np.max(np.abs(inner-ring_src.std(axis=0))) <= 2

        # 1. Cross-slide temporal median master plate.
        if master_plate is not None and master_plate.shape == (h, w, 3):
            mp_cov_ok = True
            if master_valid_mask is not None and master_valid_mask.shape == (h, w):
                mp_cov_ok = float(master_valid_mask[comp].mean()) >= 0.90
            if mp_cov_ok:
                mp_ring = master_plate[ry, rx].astype(np.float32)
                off = np.clip(np.median(ring_src - mp_ring, axis=0), -16.0, 16.0)
                mp_mae = float(np.abs((mp_ring + off[None, :]) - ring_src).mean())
                if mp_mae <= 7.5 and suitable_texture(master_plate, mp_mae):
                    out[comp] = np.clip(master_plate[comp].astype(float)+off,0,255).round().astype(np.uint8)
                    rem[comp] = False
                    continue

        # 2. Sibling slide donors (`boundary L1 <= 6.0`)
        matching: list[tuple[float, np.ndarray]] = []
        for donor in valid_donors:
            d_ring = donor[ry, rx].astype(np.float32)
            off = np.clip(np.median(ring_src - d_ring, axis=0), -10.0, 10.0)
            mae = float(np.abs((d_ring + off[None, :]) - ring_src).mean())
            if mae <= 6.0 and suitable_texture(donor, mae):
                matching.append((mae, donor))
        if not matching:
            continue
        matching.sort(key=lambda item: item[0])

        # Multi-donor consensus: if >=2 siblings agree inside `comp`, interior texture/grid is true master chrome
        chosen_donor: np.ndarray | None = None
        if len(matching) >= 2:
            comp_sub = comp[y0:y0 + bh, x0:x0 + bw]
            d0 = matching[0][1][y0:y0 + bh, x0:x0 + bw].astype(np.float32)
            for _, cand_d in matching[1:5]:
                dc = cand_d[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
                off_dc = np.median(d0[comp_sub] - dc[comp_sub], axis=0)
                agree_p90 = float(np.percentile(np.abs((dc[comp_sub] + off_dc[None, :]) - d0[comp_sub]).mean(axis=1), 90))
                agree_p99 = float(np.percentile(np.abs((dc[comp_sub] + off_dc[None, :]) - d0[comp_sub]).mean(axis=1), 99))
                if (agree_p90 <= 6.0 and agree_p99 <= 10.0
                        and _consistent_donor_interior(matching[0][1], comp, ring, (x0, y0, bw, bh))
                        and _consistent_donor_interior(cand_d, comp, ring, (x0, y0, bw, bh))):
                    med_patch = np.clip(np.rint(0.5 * (d0 + dc + off_dc[None, None, :])), 0, 255).astype(np.uint8)
                    full_d = matching[0][1].copy()
                    full_d[y0:y0 + bh, x0:x0 + bw] = med_patch
                    chosen_donor = full_d
                    break

        # Single-donor check: allow dark-grid / textured plates whose interior gradient matches the boundary ring,
        # while rejecting isolated high-contrast sibling text/cards/lines/pins absent from the ring
        if chosen_donor is None:
            cand_d = matching[0][1]
            if _consistent_donor_interior(cand_d, comp, ring, (x0, y0, bw, bh)):
                chosen_donor = cand_d

        if chosen_donor is not None:
            out = _blend_donor_component(out, chosen_donor, comp, ring, (x0, y0, bw, bh))
            rem[comp] = False

    if forbidden_donor_mask is not None:
        rem |= forbidden_donor_mask & original_mask
    return out, rem


def _load_layerd_prefix_composites(layer_dir, src_rgb):
    """Only trust prefixes of a stack that reconstructs the supplied source."""
    if layer_dir is None:
        return []
    try:
        root = Path(layer_dir)
        rows = sorted(json.loads((root / 'manifest.json').read_text('utf-8'))['layers'], key=lambda row: int(row['z']))
        canvas = Image.new('RGBA', (src_rgb.shape[1], src_rgb.shape[0]))
        prefixes = []
        for index, row in enumerate(rows):
            with Image.open(root / row['file']) as layer:
                if layer.size != canvas.size:
                    return []
                canvas = Image.alpha_composite(canvas, layer.convert('RGBA'))
            if index < len(rows) - 1:
                prefixes.append((index + 1, np.array(canvas)))
        if np.abs(np.asarray(canvas)[..., :3].astype(float) - src_rgb).mean() > 4.0:
            return []
        return prefixes[::-1]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _try_layerd_base_fill(work, mask, layer_dir, *, prefixes=None, excluded=None):
    prefixes = _load_layerd_prefix_composites(layer_dir, work) if prefixes is None else prefixes
    out, rem = work.copy(), mask.copy()
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), 8)
    for label in range(1, count):
        comp = labels == label
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~mask
        if excluded is not None:
            ring &= ~excluded
        if ring.sum() < 20:
            continue
        background = np.median(work[ring], axis=0)
        for _, rgba in prefixes:
            rgb = rgba[..., :3].astype(np.float32)
            difference = np.abs(rgb[ring] - work[ring])
            if difference.mean() > 4.5 or np.percentile(difference, 95) > 12 or not (rgba[comp, 3] >= 245).all():
                continue
            contrast = np.linalg.norm(work.astype(float) - background, axis=2) >= 18
            unchanged = np.linalg.norm(rgb - work, axis=2) < 10
            suspect = contrast & unchanged
            n, cc, stats, _ = cv2.connectedComponentsWithStats(suspect.astype(np.uint8), 8)
            interior = any(stats[k, cv2.CC_STAT_AREA] >= 12 and (comp & (cc == k)).any() and not (ring & (cc == k)).any() for k in range(1, n))
            if (suspect & comp).sum() / max(1, comp.sum()) > .02 and interior:
                continue
            # Reject duplicate foreground on the underlayer, including shifted ink.
            new_ink = np.linalg.norm(rgb - background, axis=2) >= 18
            n, cc, stats, _ = cv2.connectedComponentsWithStats(new_ink.astype(np.uint8), 8)
            if any(stats[k, cv2.CC_STAT_AREA] >= 12 and (comp & (cc == k)).any() and not (ring & (cc == k)).any() for k in range(1, n)):
                continue
            offset = np.clip(np.median(work[ring].astype(float) - rgb[ring], axis=0), -6, 6)
            weight = cv2.GaussianBlur(comp.astype(np.float32), (7, 7), 1.0)
            ink = cv2.dilate(contrast.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            weight[comp & ink] = 1.0
            weight[~comp] = 0
            out = np.clip(out * (1 - weight[..., None]) + (rgb + offset) * weight[..., None], 0, 255).astype(np.uint8)
            rem[comp] = False
            break
    return out, rem


def _pre_scrub_text_and_logos_with_layerd(src_rgb, prefixes, candidates, protect, seeds, neighbor_cores=None):
    work = src_rgb.copy()
    settled = np.zeros(src_rgb.shape[:2], bool)
    settled_ids = set()
    for ident, box, pad in candidates:
        candidate = np.zeros_like(settled)
        _mask_bbox(candidate, box, pad=pad)
        candidate &= ~protect
        seed = np.zeros_like(settled)
        _mask_bbox(seed, box)
        if neighbor_cores is not None:
            candidate &= ~neighbor_cores
        if not candidate.any():
            continue
        ring = cv2.dilate(candidate.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~(candidate | seeds | protect)
        if ring.sum() < 20:
            continue
        gray = cv2.cvtColor(src_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
        hf_src = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
        background = np.median(src_rgb[ring], axis=0)
        contrast = np.linalg.norm(src_rgb.astype(float) - background, axis=2)
        accepted = []
        for below_z, rgba in prefixes:
            pref = rgba[..., :3].astype(np.float32)
            unchanged = (np.linalg.norm(pref - src_rgb, axis=2) < 10) & (contrast >= 18)
            _, components = cv2.connectedComponents(unchanged.astype(np.uint8), 8)
            crossing = np.unique(components[ring & unchanged])
            continuous_line = unchanged & np.isin(components, crossing[crossing != 0])
            # Reconstruct line continuity on the prefix: foreground text can
            # interrupt the source line and its blur affects neighboring pixels.
            pref_line = np.linalg.norm(pref - background, axis=2) >= 18
            _, pref_cc = cv2.connectedComponents(pref_line.astype(np.uint8), 8)
            ring_labels = np.unique(pref_cc[ring & pref_line])
            line_support = pref_line & np.isin(pref_cc, ring_labels[ring_labels != 0])
            continuous_line |= cv2.dilate(line_support.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            old_stroke = seed & candidate & (hf_src > 10) & (contrast >= 18) & ~continuous_line
            if old_stroke.sum() >= 6:
                gray_pref = cv2.cvtColor(pref, cv2.COLOR_RGB2GRAY)
                hf_pref = np.abs(gray_pref - cv2.GaussianBlur(gray_pref, (0, 0), 1.6))
                if (hf_pref[old_stroke] > 6.5).mean() > .04 or (np.linalg.norm(pref[old_stroke] - src_rgb[old_stroke], axis=1) >= 10).mean() < .85:
                    continue
                ring_lab = np.median(rgb_to_lab(src_rgb[ring]), axis=0)
                before = delta_e_cie2000(rgb_to_lab(src_rgb[old_stroke]), ring_lab)
                after = delta_e_cie2000(rgb_to_lab(pref[old_stroke]), ring_lab)
                if (after <= np.maximum(6.0, before * .35)).mean() < .96:
                    continue
            accepted.append((below_z, rgba))
        filled, remaining = _try_layerd_base_fill(work, candidate, None, prefixes=accepted, excluded=seeds)
        if not remaining.any():
            work = filled
            settled |= candidate
            settled_ids.add(ident)
    return work, settled, settled_ids


def _smooth_fill_components(
    work_rgb: np.ndarray,
    fill_mask: np.ndarray,
    excl_ring_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial/smooth prefill ONLY when outer ring is genuinely flat (`grad_p95 <= 3.5` AND
    opposite sides agree `<= 6.0` RGB). Never freezes `rem[inner]=False` across sky/linear gradients."""
    if not fill_mask.any():
        return work_rgb, fill_mask
    h, w = work_rgb.shape[:2]
    work = work_rgb.astype(np.float32).copy()
    rem = fill_mask.copy()
    k15 = np.ones((15, 15), dtype=np.uint8)

    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    gx_full = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_full = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_full = np.hypot(gx_full, gy_full)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fill_mask.astype(np.uint8), 8)
    dilated_excl = cv2.dilate(excl_ring_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    for idx in range(1, num_labels):
        x0, y0, bw, bh, area = [int(v) for v in stats[idx]]
        if area < 16:
            continue
        comp = labels == idx
        pad_r = 24 if max(bw, bh) >= 120 else 12
        rx0, ry0 = max(0, x0 - pad_r), max(0, y0 - pad_r)
        rx1, ry1 = min(w, x0 + bw + pad_r), min(h, y0 + bh + pad_r)
        sub_comp = comp[ry0:ry1, rx0:rx1]
        sub_excl = dilated_excl[ry0:ry1, rx0:rx1]
        ring = (~sub_excl) & (~sub_comp)
        ry, rx = np.nonzero(ring)
        if len(ry) < 24:
            continue

        # 1. Flatness gate: outer ring spatial gradient p95 <= 3.5
        ring_grad_p95 = float(np.percentile(grad_full[ry0:ry1, rx0:rx1][ring], 95))
        if ring_grad_p95 > 3.5:
            continue

        sub_px = work[ry0:ry1, rx0:rx1]
        vals = sub_px[ry, rx]
        med = np.median(vals, axis=0)
        keep = np.linalg.norm(vals - med, axis=1) <= 18.0
        if int(keep.sum()) < 24:
            continue
        ry_c, rx_c, vals_c = ry[keep], rx[keep], vals[keep]

        # 2. Opposite-side agreement gate (<= 6.0 RGB across top/bottom and left/right)
        rh, rw = ry1 - ry0, rx1 - rx0
        cy_rel = (y0 + 0.5 * bh) - ry0
        cx_rel = (x0 + 0.5 * bw) - rx0
        top_pts = vals_c[ry_c < cy_rel]
        bot_pts = vals_c[ry_c >= cy_rel]
        left_pts = vals_c[rx_c < cx_rel]
        right_pts = vals_c[rx_c >= cx_rel]

        max_opp_diff = 0.0
        if len(top_pts) >= 6 and len(bot_pts) >= 6:
            max_opp_diff = max(max_opp_diff, float(np.abs(np.median(top_pts, axis=0) - np.median(bot_pts, axis=0)).max()))
        if len(left_pts) >= 6 and len(right_pts) >= 6:
            max_opp_diff = max(max_opp_diff, float(np.abs(np.median(left_pts, axis=0) - np.median(right_pts, axis=0)).max()))
        if max_opp_diff > 6.0 or float(vals_c.std(axis=0).max()) > 5.0:
            continue

        ny = (ry_c.astype(np.float32) / max(1, rh)) - 0.5
        nx = (rx_c.astype(np.float32) / max(1, rw)) - 0.5
        A = np.column_stack([np.ones_like(nx), nx, ny])
        coefs, *_ = np.linalg.lstsq(A, vals_c, rcond=None)
        gy, gx = np.mgrid[0:rh, 0:rw]
        gy_n = (gy.astype(np.float32) / max(1, rh)) - 0.5
        gx_n = (gx.astype(np.float32) / max(1, rw)) - 0.5
        pred = coefs[0] + gx_n[..., None] * coefs[1] + gy_n[..., None] * coefs[2]
        sub_px[sub_comp] = np.clip(pred[sub_comp], 0.0, 255.0)

        # Settle deep interiors ONLY on strictly uniform solid flats (never across sky/linear gradients)
        if area >= 6000 and ring_grad_p95 <= 1.5 and max_opp_diff <= 2.5 and float(vals_c.std(axis=0).max()) <= 2.5:
            inner = cv2.erode(comp.astype(np.uint8), k15) > 0
            rem[inner] = False

    return np.clip(np.rint(work), 0, 255).astype(np.uint8), rem


def _fit_band_plane_rgb(
    work_f32: np.ndarray,
    ry: np.ndarray,
    rx: np.ndarray,
    band_y0: int,
    band_y1: int,
    band_x0: int,
    band_x1: int,
) -> np.ndarray | None:
    """Fit a robust 2D linear RGB plane over `(band_y0:band_y1, band_x0:band_x1)` from clean coordinates `(ry, rx)`."""
    if len(ry) < 24:
        return None
    pts = work_f32[ry, rx]
    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med[None, :], axis=1)
    keep = dists <= max(8.0, float(np.percentile(dists, 75)) * 1.35)
    if int(keep.sum()) >= 20:
        ry, rx, pts = ry[keep], rx[keep], pts[keep]
    bh = max(1, band_y1 - band_y0)
    bw = max(1, band_x1 - band_x0)
    ny = ((ry.astype(np.float32) - float(band_y0)) / float(bh)) - 0.5
    nx = ((rx.astype(np.float32) - float(band_x0)) / float(bw)) - 0.5
    A = np.column_stack([np.ones_like(nx), nx, ny])
    coefs, *_ = np.linalg.lstsq(A, pts, rcond=None)
    gy, gx = np.mgrid[0:bh, 0:bw]
    gy_n = (gy.astype(np.float32) / float(bh)) - 0.5
    gx_n = (gx.astype(np.float32) / float(bw)) - 0.5
    return np.clip(coefs[0] + gx_n[..., None] * coefs[1] + gy_n[..., None] * coefs[2], 0.0, 255.0)


def _band_smooth_fill_large_holes(
    work_rgb: np.ndarray,
    rem_mask: np.ndarray,
    erase_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill horizontal 96px bands inside giant merged components (`area >= 4000`) when clean exterior
    pixels on both sides of that band form a smooth uniform/gentle-gradient backdrop (`grad_p95 <= 4.5`).
    Avoids handing giant `1700x700` blank-card masks to Big-LaMa where edge colors bleed into grey clouds."""
    if not rem_mask.any():
        return work_rgb, rem_mask
    h, w = work_rgb.shape[:2]
    work = work_rgb.astype(np.float32).copy()
    rem = rem_mask.copy()

    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    gx_full = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_full = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_full = np.hypot(gx_full, gy_full)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), 8)
    for idx in range(1, num_labels):
        x0, y0, bw, bh, area = [int(v) for v in stats[idx]]
        if area < 4000 or (bw < 240 and bh < 180):
            continue
        comp = labels == idx
        band_h = 96
        for by0 in range(y0, y0 + bh, band_h):
            by1 = min(h, min(y0 + bh, by0 + band_h))
            wy0 = max(0, by0 - 16)
            wy1 = min(h, by1 + 16)
            wx0 = max(0, x0 - 64)
            wx1 = min(w, x0 + bw + 64)
            band_hole = comp[by0:by1, wx0:wx1] & rem[by0:by1, wx0:wx1]
            if not band_hole.any():
                continue
            clean_win = (~erase_mask[wy0:wy1, wx0:wx1]) & (~rem[wy0:wy1, wx0:wx1])
            ry_l, rx_l = np.nonzero(clean_win)
            if len(ry_l) < 48:
                continue
            ry = ry_l + wy0
            rx = rx_l + wx0
            mid_x = 0.5 * (wx0 + wx1)
            left_pts = work[ry[rx < mid_x], rx[rx < mid_x]]
            right_pts = work[ry[rx >= mid_x], rx[rx >= mid_x]]
            if len(left_pts) < 16 or len(right_pts) < 16:
                continue
            if float(np.percentile(grad_full[ry, rx], 95)) > 4.5:
                continue
            vals = work[ry, rx]
            iqr = np.percentile(vals, 75, axis=0) - np.percentile(vals, 25, axis=0)
            if float(iqr.max()) > 10.0:
                continue
            if float(np.abs(np.median(left_pts, axis=0) - np.median(right_pts, axis=0)).max()) > 14.0:
                continue
            pred = _fit_band_plane_rgb(work, ry, rx, by0, by1, wx0, wx1)
            if pred is None:
                continue
            # A flat majority across a wide band can hide a local horizon.
            # Compare the fitted surface with clean pixels beside this hole.
            use_rows = (ry >= by0) & (ry < by1)
            sy, sx = ry[use_rows]-by0, rx[use_rows]-wx0
            if not len(sy):
                continue
            bad = np.zeros(band_hole.shape, np.uint8)
            bad[sy, sx] = np.max(np.abs(pred[sy, sx] - work[sy+by0, sx+wx0]), axis=1) > 6.
            if bad.any():
                # Leave pixels near a poorly predicted boundary for the local
                # inpaint backend, with known neighbors available on both sides.
                nearby_bad = cv2.dilate(bad, np.ones((31, 31), np.uint8)) > 0
                band_hole &= ~nearby_bad
            sub_px = work[by0:by1, wx0:wx1]
            sub_px[band_hole] = pred[band_hole]
            rem[by0:by1, wx0:wx1][band_hole] = False

    return np.clip(np.rint(work), 0, 255).astype(np.uint8), rem


def _guard_lama_bright_band_smudge(
    inpainted: np.ndarray,
    dil_mask: np.ndarray,
    erase_mask: np.ndarray,
) -> np.ndarray:
    """Correct bright or dark model artifacts on locally smooth, bright backdrops."""
    if not dil_mask.any():
        return inpainted
    h, w = inpainted.shape[:2]
    out = inpainted.astype(np.float32).copy()
    in_lab = rgb_to_lab(inpainted)
    gray = cv2.cvtColor(inpainted, cv2.COLOR_RGB2GRAY)
    gx_full = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy_full = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_full = np.hypot(gx_full, gy_full)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(dil_mask.astype(np.uint8), 8)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    # The Sobel filter reaches one pixel into the hole at its boundary. Use
    # neighbours whose gradients only depend on known background pixels.
    unknown = cv2.dilate((dil_mask | erase_mask).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    unknown = cv2.dilate(unknown.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        x0, y0 = max(0, x - 10), max(0, y - 10)
        x1, y1 = min(w, x + width + 10), min(h, y + height + 10)
        area = np.s_[y0:y1, x0:x1]
        hole = labels[area] == label
        ring = cv2.dilate(hole.astype(np.uint8), ring_kernel).astype(bool)
        ry, rx = np.nonzero(ring & ~unknown[area])
        if len(ry) < 48:
            continue
        ry += y0
        rx += x0
        if np.percentile(in_lab[ry, rx, 0], 5) < 72 or np.percentile(grad_full[ry, rx], 85) > 5.5:
            continue
        pred = _fit_band_plane_rgb(out, ry, rx, y0, y1, x0, x1)
        if pred is None:
            continue
        residual = np.abs(out[ry, rx] - pred[ry - y0, rx - x0]).max(axis=1)
        if np.percentile(residual, 85) <= 5.5:
            smooth = np.percentile(grad_full[ry, rx], 85) <= 3.5 and np.percentile(residual, 85) <= 4.0
            diff = np.abs(out[area] - pred).max(axis=2)
            repair = hole & (diff > (3.0 if smooth else 9.0))
            weight = cv2.GaussianBlur(hole.astype(np.float32), (5, 5), 0) if smooth else hole.astype(np.float32)
            weight[hole & (diff > 9.0)] = 1.0
            blended = out[area] * (1 - weight[..., None]) + pred * weight[..., None]
            out[area][repair] = blended[repair]

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _repair_under_text_residuals(work, source_lab, records, erased, blocked, seeds, lama_client):
    """Validate the recovered surface locally; keep independently owned pixels untouched."""
    height, width = erased.shape
    for (x, y, w, h), glyph_lab, glyph_mask in records:
        left, top = max(0, math.floor(x) - 4), max(0, math.floor(y) - 4)
        right, bottom = min(width, math.ceil(x + w) + 4), min(height, math.ceil(y + h) + 4)
        if left >= right or top >= bottom:
            continue
        x0, y0 = max(0, left - 20), max(0, top - 20)
        x1, y1 = min(width, right + 20), min(height, bottom + 20)
        roi = np.s_[y0:y1, x0:x1]
        zone = np.zeros((y1 - y0, x1 - x0), bool)
        zone[top - y0 : bottom - y0, left - x0 : right - x0] = True
        ring = ~cv2.dilate(zone.astype('uint8'), np.ones((13, 13), np.uint8)).astype(bool)
        ring &= ~(blocked[roi] | seeds[roi] | erased[roi])
        zone &= ~blocked[roi]
        ry, rx = np.where(ring)
        if len(rx) < 48 or not zone.any():
            continue
        patch = work[roi]
        plane = _fit_band_plane_rgb(patch, ry, rx, 0, y1 - y0, 0, x1 - x0)
        if plane is None:
            continue
        errors = np.abs(patch[ry, rx] - plane[ry, rx]).max(axis=1)
        keep = errors <= np.percentile(errors, 90)
        fitted = _fit_band_plane_rgb(patch, ry[keep], rx[keep], 0, y1 - y0, 0, x1 - x0)
        if fitted is not None:
            plane = fitted
        # A horizontal band continuing on both sides belongs to the backdrop.
        # Interpolate its departure from the plane, retaining the underlying gradient.
        columns = np.arange(x1 - x0)
        for row in range(top - y0, bottom - y0):
            lhs = np.flatnonzero(ring[row] & (columns < left - x0))
            rhs = np.flatnonzero(ring[row] & (columns >= right - x0))
            if min(len(lhs), len(rhs)) < 3:
                continue
            offsets = patch[row] - plane[row]
            a, b = np.median(offsets[lhs], axis=0), np.median(offsets[rhs], axis=0)
            same_band = np.abs(np.median(patch[row, lhs], axis=0) - np.median(patch[row, rhs], axis=0)).max() <= 10
            if same_band or np.abs(a - b).max() <= 10:
                t = np.clip((columns - np.median(lhs)) / (np.median(rhs) - np.median(lhs)), 0, 1)[:, None]
                plane[row] = np.clip(plane[row] + a * (1 - t) + b * t, 0, 255)
        residual = np.abs(patch - plane).max(axis=2)
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 8)
        noise = np.percentile(residual[ring], 85)
        edge = np.percentile(grad[ring], 85)
        lab = rgb_to_lab(patch)
        if max(noise, edge) <= 5.5:
            # A real band edge has high gradient in both the observations and the prediction.
            dirty = zone & (
                (residual > max(8, 2 * noise))
                | (delta_e_cie2000(lab, rgb_to_lab(plane)) > 4.2)
                | ((grad > max(5, 2 * edge)) & (residual > 3))
            )
            replacement = plane
        else:
            if glyph_lab is None:
                continue
            dirty = (
                zone
                & (delta_e_cie2000(lab, glyph_lab) <= 20)
                & (delta_e_cie2000(lab, source_lab[roi]) <= 8)
                & (delta_e_cie2000(lab, np.median(lab[ring], axis=0)) >= 15)
            )
            replacement = None
        # Outside the erase support, require evidence of the original ink.
        owned = np.zeros_like(zone)
        # The compact mask begins at the text record's clipped source bounds.
        gy, gx = max(0, math.floor(y)) - y0, max(0, math.floor(x)) - x0
        gh, gw = glyph_mask.shape
        owned[gy : gy + gh, gx : gx + gw] = glyph_mask
        if glyph_lab is not None:
            near_ink = cv2.dilate(owned.astype('uint8'), np.ones((11, 11), np.uint8)).astype(bool)
            owned |= near_ink & (delta_e_cie2000(source_lab[roi], glyph_lab) <= 20)
        dirty &= owned
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dirty.astype('uint8'), 8)
        if replacement is None or dirty.sum() < 6:
            dirty = np.isin(labels, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 4))
        if not dirty.any():
            continue
        support = zone & owned & cv2.dilate(dirty.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
        if replacement is None:
            replacement = (
                lama_client(patch.copy(), support)
                if lama_client
                else cv2.inpaint(patch, support.astype('uint8') * 255, 3, cv2.INPAINT_TELEA)
            )
        alpha = cv2.GaussianBlur(support.astype(np.float32), (5, 5), 0)
        alpha[dirty] = 1.0
        weight = alpha[support, None]
        patch[support] = np.rint(weight * replacement[support] + (1 - weight) * patch[support]).astype('uint8')


def _fill_highlight_text_bands(work, remaining, forbidden, boxes):
    """Interpolate only marked holes between clean samples on the same scanline."""
    height, width = remaining.shape
    for x, y, w, h in boxes:
        if w < 2 * h or h < 4:
            continue
        left, right = max(0, int(x) - 6), min(width, math.ceil(x + w) + 6)
        top, bottom = max(0, int(y) - 6), min(height, math.ceil(y + h) + 6)
        if right - left < 8 or bottom <= top:
            continue
        pad = max(12, min(48, round(h)))
        bands = [slice(max(0, top - pad), top), slice(bottom, min(height, bottom + pad))]
        peak = 0.0
        for band in bands:
            luminance = work[band, left:right].mean(axis=2)
            for values, blocked in zip(luminance, forbidden[band, left:right]):
                if (~blocked).sum() >= (right - left) / 2:
                    peak = max(peak, float(np.median(values[~blocked])))
        if peak < 205:
            continue
        for row in range(top, bottom):
            holes = remaining[row, left:right]
            if not holes.any():
                continue
            first, last = np.flatnonzero(holes)[[0, -1]] + left
            valid = ~forbidden[row]
            a = np.flatnonzero(valid[max(0, first - 18) : first]) + max(0, first - 18)
            b = np.flatnonzero(valid[last + 1 : last + 19]) + last + 1
            if min(len(a), len(b)) < 3:
                continue
            a, b = a[-5:], b[:5]
            lhs, rhs = (np.median(work[row, idx], axis=0) for idx in (a, b))
            if peak - max(lhs.mean(), rhs.mean()) <= max(18, 1.5 * abs(lhs.mean() - rhs.mean())):
                continue
            xs = np.flatnonzero(holes) + left
            t = np.clip((xs - a.mean()) / (b.mean() - a.mean()), 0, 1)[:, None]
            # Five-pixel median endpoints smooth noise without sampling the highlight vertically.
            work[row, xs] = np.rint(lhs + t * (rhs - lhs)).astype(np.uint8)
            remaining[row, xs] = False


def build_clean_background(
    src_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    shape_styles: dict[str, dict],
    ocr_lines: list[dict],
    work_dir: str | Path,
    *,
    donor_paths: tuple[str | Path, ...] = (),
    layer_dir: str | Path | None = None,
    layerd_prefixes: list[tuple[int, np.ndarray]] | None = None,
    lama_client=None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    ink_masks: dict[str, np.ndarray] | None = None,
    master_plate: np.ndarray | None = None,
    source_bboxes: dict[str, list[float]] | None = None,
    decorations: dict | None = None,
    extra_erase_mask: np.ndarray | None = None,
    confirmed_asset_ids: set[str] | None = None,
    suppressed_shape_ids: set[str] | None = None,
    preserved_shell_shape_ids: set[str] | None = None,
    extracted_assets: Sequence[dict] = (),
    out_filename: str = 'bg-clean.png',
) -> dict:
    """Build native background color or clean deterministic background PNG without UI/text."""
    bg = blueprint.background
    h, w = src_rgb.shape[:2]
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    has_extra_erase = isinstance(extra_erase_mask, np.ndarray) and extra_erase_mask.shape == (h, w) and bool(extra_erase_mask.any())
    if bg.mode != 'scenery_cleanplate' and not bg.scenery_keep_bboxes and not has_extra_erase:
        return {
            'mode': bg.mode,
            'color': bg.primary_color.upper(),
            'asset_id': None,
            'asset_path': None,
            'sha256': None,
        }

    src_lab = rgb_to_lab(src_rgb)
    resolved_master = _resolve_master_plate(master_plate, masks, anchor_pack, (h, w))
    master_valid = _lookup_mask('master_valid_mask', masks, ink_masks, (h, w))
    static_master = _resolve_static_master_mask(masks, anchor_pack, (h, w))

    # Map CV anchor & solver source bboxes for pre-shrunk footprint union
    anchor_by_id = {a.id: a for a in (anchor_pack.anchors if anchor_pack is not None else [])}
    clean_ocr_by_id = {ln.id: ln for ln in (anchor_pack.ocr_lines if anchor_pack is not None else [])}
    raw_ocr_by_id = {str(ln.get('id', '')): ln for ln in (ocr_lines or []) if isinstance(ln, dict) and ln.get('id')}
    src_boxes: dict[str, list[float]] = {k: list(v) for k, v in (source_bboxes or {}).items() if isinstance(v, (list, tuple)) and len(v) == 4}

    def _get_source_union_box(obj_id: str, layout_box: Sequence[float], anchor_id: str | None = None, merge_ids: Sequence[str] = ()) -> list[float]:
        ub = list(float(v) for v in layout_box[:4])
        if obj_id in src_boxes:
            ub = _union_box(ub, src_boxes[obj_id])
        if anchor_id and anchor_id in anchor_by_id:
            ub = _union_box(ub, anchor_by_id[anchor_id].source_bbox)
        for mid in (merge_ids or ()):
            if mid in anchor_by_id:
                ub = _union_box(ub, anchor_by_id[mid].source_bbox)
        return ub

    # Build rough foreground seed union so local background estimators ignore sibling objects
    all_seed_union = np.zeros((h, w), dtype=bool)
    shells = set(preserved_shell_shape_ids or ())
    sup_shapes = set(suppressed_shape_ids or ())
    shape_u_boxes: dict[str, list[float]] = {}
    asset_u_boxes: dict[str, list[float]] = {}
    for s in blueprint.shapes:
        ub = _get_source_union_box(s.id, s.bbox, getattr(s, 'anchor_id', None), getattr(s, 'merge_anchor_ids', ()))
        if s.role == 'header_pill' and anchor_pack is not None and not s.anchor_id:
            # A layout-only pill may have been moved during a previous layout solve.
            # Recover the independent, similarly sized pixel anchor on the same row.
            matches = []
            x, y, width, height = ub
            for anchor in anchor_pack.anchors:
                ax, ay, aw, ah = anchor.source_bbox
                overlap = max(0., min(ax + aw, x + width) - max(ax, x))
                if (anchor.category_hint == 'pill_or_banner' and abs(ay + ah/2 - y - height/2) <= 4
                        and .85 * width <= aw <= 1.1 * width and .7 * height <= ah <= 1.2 * height
                        and overlap >= .45 * width and abs(ax - x) > 4):
                    matches.append(anchor.source_bbox)
            if len(matches) == 1:
                ub = list(matches[0])
        shape_u_boxes[s.id] = ub
        if s.id not in shells:
            _mask_bbox(all_seed_union, ub, pad=8)
    for a in blueprint.visual_assets:
        ub = _get_source_union_box(a.id, a.bbox, getattr(a, 'anchor_id', None), getattr(a, 'merge_anchor_ids', ()))
        if a.asset_kind == 'logo':
            if anchor_pack is not None and ub[1] <= 0.18 * h and matching_logo_bounds(ub, anchor_pack.theme.master_logo_bbox):
                ub = _union_box(ub, anchor_pack.theme.master_logo_bbox)
            ub = _union_box(ub, expand_logo_bbox_cc(src_rgb, ub))
        asset_u_boxes[a.id] = ub
        _mask_bbox(all_seed_union, ub, pad=8)
    for tb in blueprint.text_blocks:
        if not getattr(tb, 'intrinsic', False):
            _mask_bbox(all_seed_union, tb.bbox, pad=6)

    # Preserve declared scenery beyond the known foreground footprints. A
    # deck-wide master mask can omit page-specific waves or decorations.
    untouched_scenery = np.zeros((h, w), dtype=bool)
    for kb in bg.scenery_keep_bboxes:
        if len(kb) == 4:
            _mask_bbox(untouched_scenery, kb, pad=0)
    # Only confirmed owners can supersede declared scenery.
    if static_master is None and untouched_scenery.any():
        static_master = untouched_scenery

    excluded_owners = np.zeros((h, w), dtype=bool)
    for asset in extracted_assets:
        ub = asset_u_boxes.get(asset['id'], asset['bbox'])
        if asset.get('asset_kind') == 'logo' or any(a.id == asset['id'] and a.asset_kind == 'logo' for a in blueprint.visual_assets):
            _mask_bbox(excluded_owners, ub, pad=16)
        elif (confirmed_asset_ids is None or asset['id'] in confirmed_asset_ids) and (ub[1] <= .14*h or (ub[1] >= .72*h and ub[1]+ub[3] >= .75*h)):
            _mask_bbox(excluded_owners, ub, pad=12)
    for shape in blueprint.shapes:
        ub = shape_u_boxes.get(shape.id, shape.bbox)
        if shape.id not in shells and (ub[1] <= .14*h or (ub[1] >= .72*h and ub[1]+ub[3] >= .75*h)):
            _mask_bbox(excluded_owners, ub, pad=12)
    if static_master is not None:
        static_master = static_master.copy() & ~excluded_owners
    if master_valid is not None:
        master_valid = master_valid.copy() & ~excluded_owners
    untouched_scenery &= ~excluded_owners
    erase_mask = np.zeros((h, w), dtype=bool)

    global_protect_mask = np.zeros((h, w), dtype=bool)
    owners = np.zeros((h, w), dtype=np.uint16)

    def count_owner(box, pad=0):
        box = [box[0] - pad, box[1] - pad, box[2] + 2 * pad, box[3] + 2 * pad]
        left, top = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
        right, bottom = min(w, math.ceil(box[0] + box[2])), min(h, math.ceil(box[1] + box[3]))
        if right > left and bottom > top:
            owners[top:bottom, left:right] += 1

    opaque_boxes = []
    opaque_shape_ids = set()
    for s in blueprint.shapes:
        style = shape_styles.get(s.id) or {}
        opaque = (
            s.id not in sup_shapes
            and s.id not in shells
            and s.fill_mode != 'none'
            and style.get('fill', s.fill_color) != 'none'
            and style.get('fill_opacity', s.fill_opacity) >= 0.98
            and all(
                stop.get('opacity', 1.0) >= 0.98 for stop in (style.get('fill_gradient') or {}).get('stops', [])
            )
            and s.geometry != 'line'
        )
        if opaque:
            opaque_boxes.append(s.bbox)
            opaque_shape_ids.add(s.id)

    for sid, box in shape_u_boxes.items():
        if sid not in shells:
            count_owner(box)
    for aid, box in asset_u_boxes.items():
        if confirmed_asset_ids is None or aid in confirmed_asset_ids or f'svec-{aid}' in confirmed_asset_ids:
            count_owner(box)
        elif not any(_inter_area(box, ob) >= 0.8 * box[2] * box[3] for ob in opaque_boxes):
            _mask_bbox(global_protect_mask, box, pad=2)
    for text in blueprint.text_blocks:
        if not text.intrinsic:
            text_box = _get_source_union_box(text.id, text.bbox)
            for oid in text.ocr_ids or []:
                line = clean_ocr_by_id.get(str(oid))
                if line is not None:
                    text_box = _union_box(_union_box(text_box, line.raw_bbox), line.clean_bbox)
                else:
                    raw = raw_ocr_by_id.get(str(oid), {})
                    for key in ('raw_bbox', 'clean_bbox', 'bbox'):
                        if raw.get(key):
                            text_box = _union_box(text_box, raw[key])
            count_owner(text_box, pad=2)
    known_core = owners > 0
    decoration_mask = np.zeros_like(known_core)
    for sid, record in (decorations or {}).items():
        if sid in shells:
            continue
        if 'roi_bbox' in record:
            x, y, rw, rh = record['roi_bbox']
            decoration_mask[y : y + rh, x : x + rw] |= record['local_bool_mask']
    known_core |= decoration_mask
    erase_mask |= decoration_mask
    residual_protect = np.zeros_like(known_core)
    untouched_scenery &= ~known_core
    protection = dict(
        residual_protect=residual_protect,
        neighbor_core=owners,
        global_protect_mask=global_protect_mask,
        known_core=known_core,
    )

    logo_erase_mask = np.zeros_like(erase_mask)
    non_logo_erase_mask = erase_mask.copy()
    icon_repairs = []
    extracted_by_id = {a['id']: a for a in extracted_assets}
    shell_asset_support = {}
    # 1. Erase ONLY confirmed extracted visual assets (NEVER erase unextracted icons/spheres/photos!)
    for a in blueprint.visual_assets:
        if confirmed_asset_ids is not None and a.id not in confirmed_asset_ids and f'svec-{a.id}' not in confirmed_asset_ids:
            continue
        ub = asset_u_boxes[a.id]
        near_shell = a.asset_kind in ('icon', 'hero_cutout') and any(
            _inter_area(ub, [x - 28, y - 28, width + 56, height + 56]) > 0
            for sid in shells
            if sid in shape_u_boxes
            for x, y, width, height in [shape_u_boxes[sid]]
        )
        alpha = None
        if (near_shell or bg.mode == 'scenery_cleanplate') and a.asset_kind in ('logo', 'icon', 'hero_cutout'):
            extracted = extracted_by_id.get(a.id, {})
            path = out_root / extracted.get('path', '')
            if path.is_file():
                ax, ay, aw, ah = map(round, extracted['bbox'])
                if aw <= 0 or ah <= 0:
                    continue
                with Image.open(path) as png:
                    alpha = np.asarray(png.convert('RGBA').getchannel('A').resize((aw, ah))) >= 12
        if near_shell or (alpha is not None and (~alpha).mean() >= 0.15):
            if alpha is not None:
                support = np.zeros_like(erase_mask)
                bx, by, ex, ey = max(0, ax), max(0, ay), min(w, ax + aw), min(h, ay + ah)
                if bx < ex and by < ey:
                    support[by:ey, bx:ex] = alpha[by - ay : ey - ay, bx - ax : ex - ax]
                radius = 5 if a.asset_kind == 'icon' else 3
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
                support = cv2.dilate(support.astype('uint8'), kernel).astype(bool)
                untouched_scenery &= ~support
            else:
                support = _expand_footprint_and_shadow(
                    src_rgb,
                    src_lab,
                    ub,
                    all_seed_union,
                    **protection,
                    grow_x=6,
                    grow_y=6,
                    shadow_sweep_px=0,
                    base_pad=3,
                )
                support &= _compute_scenic_text_halo_mask(src_rgb, src_lab, ub, ub[3], blocked=global_protect_mask)
            shell_asset_support[a.id] = support
            support &= ~global_protect_mask
            if a.asset_kind == 'logo':
                logo_erase_mask |= support
            else:
                non_logo_erase_mask |= support
            erase_mask |= support
            iy, ix = np.where(support)
            if ix.size and a.asset_kind == 'icon':
                x, y = int(ix.min()), int(iy.min())
                w_icon, h_icon = int(np.ptp(ix)) + 1, int(np.ptp(iy)) + 1
                icon_repairs.append(([x, y, w_icon, h_icon], None, support[y : y + h_icon, x : x + w_icon].copy()))
            continue
        if a.asset_kind == 'logo':
            logo_erase_mask |= _expand_footprint_and_shadow(
                src_rgb, src_lab, ub, all_seed_union, **protection,
                grow_x=80, grow_y=24, shadow_sweep_px=16, base_pad=10,
                static_guard=static_master, master_plate=resolved_master,
            )
        else:
            non_logo_erase_mask |= _expand_footprint_and_shadow(
                src_rgb, src_lab, ub, all_seed_union, **protection,
                grow_x=28, grow_y=24, shadow_sweep_px=24, base_pad=12,
                static_guard=static_master, master_plate=resolved_master,
            )

    erase_mask |= logo_erase_mask | non_logo_erase_mask
    blueprint_asset_ids = {asset.id for asset in blueprint.visual_assets}
    for asset in extracted_assets:
        if asset['id'].removeprefix('shell_').removeprefix('va_solid_') in shells:
            continue
        if asset['id'] in blueprint_asset_ids or (confirmed_asset_ids is not None and asset['id'] not in confirmed_asset_ids):
            continue
        ax, ay, aw, ah = map(round, asset['bbox'])
        if aw <= 0 or ah <= 0:
            continue
        alpha = None
        path = out_root / (asset.get('path') or '')
        try:
            if path.is_file():
                with Image.open(path) as png:
                    alpha = np.asarray(png.convert('RGBA').getchannel('A').resize((aw, ah))) >= 12
        except (OSError, ValueError):
            pass
        if alpha is None:
            for mask_key in ('cutout_mask', 'alpha_mask'):
                stored_mask = asset.get(mask_key)
                if stored_mask is not None:
                    stored_mask = np.asarray(stored_mask)
                    if stored_mask.shape == (ah, aw):
                        alpha = stored_mask.astype(bool) if mask_key == 'cutout_mask' or stored_mask.dtype == bool else stored_mask >= 12
                        break
        if alpha is None:
            continue
        support = np.zeros_like(erase_mask)
        bx, by, ex, ey = max(0, ax), max(0, ay), min(w, ax + aw), min(h, ay + ah)
        if bx < ex and by < ey:
            support[by:ey, bx:ex] = alpha[by-ay:ey-ay, bx-ax:ex-ax]
        support = cv2.dilate(support.astype('uint8'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
        support &= ~global_protect_mask
        non_logo_erase_mask |= support
        erase_mask |= support
        untouched_scenery &= ~support

    # 2. Erase emitted native/suppressed shapes (including semi_transparent cards/pills at y >= 0.84*h) with CC + 28px shadow sweep
    for s in blueprint.shapes:
        if s.id in shells:
            continue
        # Note: suppressed childless badges (`solid_badge_fallback`) had their owning PNG in `confirmed_asset_ids` -> safe to erase!
        ub = shape_u_boxes[s.id]
        is_pill_or_badge = s.role in ('header_pill', 'banner', 'section_tag', 'circle_badge', 'arrow_tag', 'connector_arrow', 'subcard', 'dropdown_box')
        gx = 76 if is_pill_or_badge else 30
        if s.geometry == 'ellipse' and s.bbox[2] >= 400:
            gx = max(gx, 96)
        gy = 52 if is_pill_or_badge else 24
        b_pad = 12 if s.role in ('outer_group_frame', 'section_tag', 'connector_arrow') else 10
        decoration = (decorations or {}).get(s.id)
        has_native_shadow = bool((shape_styles.get(s.id) or {}).get('shadow') or s.has_shadow)
        sw_px = 22 if s.role in ('card', 'outer_group_frame') else 28
        if s.role in ('card', 'subcard') and decoration is not None:
            has_support = decoration.get('fitted_shadow') and np.any(decoration.get('local_bool_mask'))
            if not has_native_shadow or has_support:
                sw_px = 0
        style = shape_styles.get(s.id) or {}
        non_logo_erase_mask |= _expand_footprint_and_shadow(
            src_rgb, src_lab, ub, all_seed_union, **protection,
            geometry=s.geometry, line_color=(style.get('line') or {}).get('color') or s.stroke_color,
            radius=style.get('corner_radius_px', s.corner_radius_px),
            grow_x=gx, grow_y=gy,
            shadow_sweep_px=sw_px,
            base_pad=b_pad,
            static_guard=static_master, master_plate=resolved_master,
        )
    erase_mask |= non_logo_erase_mask
    global_protect_mask |= residual_protect & ~erase_mask

    valid_prefixes = isinstance(layerd_prefixes, list) and all(
        isinstance(entry, (tuple, list)) and len(entry) == 2
        and isinstance(entry[1], np.ndarray) and entry[1].shape == (*src_rgb.shape[:2], 4)
        for entry in layerd_prefixes
    )
    prefixes = layerd_prefixes if valid_prefixes else _load_layerd_prefix_composites(layer_dir, src_rgb)
    candidates = []
    for tb in blueprint.text_blocks:
        box = _get_source_union_box(tb.id, tb.bbox)
        for oid in tb.ocr_ids or []:
            if str(oid) in clean_ocr_by_id:
                line = clean_ocr_by_id[str(oid)]
                box = _union_box(_union_box(box, line.raw_bbox), line.clean_bbox)
        if not tb.intrinsic and not any(_inter_area(box, parent) >= .85 * box[2] * box[3] for parent in opaque_boxes):
            candidates.append((tb.id, box, max(8, round(.24 * box[3]))))
    for asset in blueprint.visual_assets:
        box = asset_u_boxes.get(asset.id, asset.bbox)
        if asset.asset_kind == 'logo' and (confirmed_asset_ids is None or asset.id in confirmed_asset_ids) and not any(_inter_area(box, parent) >= .85 * box[2] * box[3] for parent in opaque_boxes):
            box = _union_box(box, expand_logo_bbox_cc(src_rgb, box))
            candidates.append((asset.id, box, 10))
    neighbor_cores = non_logo_erase_mask.copy()
    for asset in blueprint.visual_assets:
        if asset.asset_kind != 'logo' and (confirmed_asset_ids is None or asset.id in confirmed_asset_ids):
            _mask_bbox(neighbor_cores, asset_u_boxes.get(asset.id, asset.bbox))
    for shape in blueprint.shapes:
        if shape.id not in shells:
            _mask_bbox(neighbor_cores, shape_u_boxes.get(shape.id, shape.bbox))
    for asset in extracted_assets:
        if (confirmed_asset_ids is None or asset['id'] in confirmed_asset_ids) and asset['id'].removeprefix('shell_').removeprefix('va_solid_') not in shells:
            _mask_bbox(neighbor_cores, asset['bbox'])
    work_src, layerd_settled_mask, settled_ids = _pre_scrub_text_and_logos_with_layerd(src_rgb, prefixes, candidates, global_protect_mask, all_seed_union, neighbor_cores)
    erase_mask = (erase_mask & ~layerd_settled_mask) | non_logo_erase_mask

    # 3. Stroke-Halo Erase for Scenic/Unparented Text (preserves >80% inter-stroke sky gradient!)
    if anchor_pack is not None:
        for sb_b in anchor_pack.stripped_bullet_boxes:
            if len(sb_b) == 4:
                _mask_bbox(erase_mask, sb_b, pad=6)

    scenic_text_boxes = []
    scenic_records = []
    scenic_mask = np.zeros_like(erase_mask)
    blocked_text = global_protect_mask.copy()
    for s in blueprint.shapes:
        if s.id in shells:
            continue
        if s.id in opaque_shape_ids:
            _mask_bbox(blocked_text, shape_u_boxes[s.id], pad=0)
        elif s.geometry == 'line':
            _mask_bbox(blocked_text, shape_u_boxes[s.id], pad=1)
    for aid, box in asset_u_boxes.items():
        extracted = extracted_by_id.get(aid, {})
        path = out_root / (extracted.get('path') or '')
        alpha = None
        if path.is_file():
            with Image.open(path) as png:
                if 'A' in png.getbands():
                    ax, ay, aw, ah = map(round, extracted.get('bbox', box))
                    if aw > 0 and ah > 0:
                        alpha = np.asarray(png.getchannel('A').resize((aw, ah))) >= 12
        if alpha is None:
            ax, ay, aw, ah = map(round, extracted.get('bbox', box))
            for key in ('alpha_mask', 'cutout_mask'):
                stored = extracted.get(key)
                if stored is not None and np.asarray(stored).shape == (ah, aw):
                    stored = np.asarray(stored)
                    alpha = stored.astype(bool) if key == 'cutout_mask' or stored.dtype == bool else stored >= 12
                    break
        if alpha is not None and (~alpha).mean() >= .10:
            support = np.zeros_like(blocked_text)
            bx, by, ex, ey = max(0, ax), max(0, ay), min(w, ax + aw), min(h, ay + ah)
            if bx < ex and by < ey:
                support[by:ey, bx:ex] = alpha[by-ay:ey-ay, bx-ax:ex-ax]
            blocked_text |= cv2.dilate(support.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        elif aid in shell_asset_support:
            blocked_text |= shell_asset_support[aid]
        else:
            _mask_bbox(blocked_text, box, pad=0)
    for intrinsic in blueprint.text_blocks:
        if intrinsic.intrinsic:
            _mask_bbox(blocked_text, intrinsic.bbox, pad=2)
    for tb in blueprint.text_blocks:
        if getattr(tb, 'intrinsic', False) or tb.id in settled_ids:
            continue
        t_ub = _get_source_union_box(tb.id, tb.bbox)
        t_area = max(1.0, t_ub[2] * t_ub[3])
        is_inside_erased_shape = any(_inter_area(t_ub, box) >= 0.85 * t_area for box in opaque_boxes)
        if is_inside_erased_shape:
            # Parent container's full interior is already erased; add tight margin for any overhanging stroke
            _mask_bbox(erase_mask, t_ub, pad=6)
            continue

        # Unparented scenic/background text: erase exact glyph stroke CCs + max(6, round(0.18 * h_line)) halo
        scenic_text_boxes.append(t_ub)
        text_mask = np.zeros_like(erase_mask)
        handled_by_ocr = False
        for oid in (tb.ocr_ids or []):
            s_oid = str(oid)
            m_ink = _lookup_mask(f'ink:{s_oid}', masks, ink_masks, (h, w))
            if m_ink is None:
                m_ink = _lookup_mask(s_oid, masks, ink_masks, (h, w))
            if s_oid in clean_ocr_by_id:
                ln_box = clean_ocr_by_id[s_oid].clean_bbox
                raw_box = clean_ocr_by_id[s_oid].raw_bbox
                scan_box = _union_box(ln_box, raw_box)
            elif s_oid in raw_ocr_by_id and raw_ocr_by_id[s_oid].get('bbox'):
                scan_box = [float(v) for v in raw_ocr_by_id[s_oid]['bbox'][:4]]
                ln_box = scan_box
            else:
                scan_box = t_ub
                ln_box = t_ub
            text_mask |= _compute_scenic_text_halo_mask(src_rgb, src_lab, scan_box, float(ln_box[3]), m_ink, blocked_text)
            handled_by_ocr = True

        if not handled_by_ocr:
            n_lines = max(1, str(tb.explicit_text or '').count('\n') + 1)
            est_h_line = float(t_ub[3]) / float(n_lines)
            text_mask |= _compute_scenic_text_halo_mask(src_rgb, src_lab, t_ub, est_h_line, None, blocked_text)
        ys, xs = np.where(text_mask)
        glyph_lab = None
        if xs.size:
            t_ub = _union_box(t_ub, [xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1])
            colors = src_lab[ys, xs]
            # Halos include clean background: take the most contrasting stroke samples.
            surrounding = cv2.dilate(text_mask.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
            surrounding &= ~(text_mask | blocked_text)
            if surrounding.any():
                distances = delta_e_cie2000(colors, np.median(src_lab[surrounding], axis=0))
                glyph_lab = np.median(colors[distances >= np.percentile(distances, 75)], axis=0)
            tx, ty, tw, th = t_ub
            glyph_mask = text_mask[
                max(0, math.floor(ty)) : min(h, math.ceil(ty + th)),
                max(0, math.floor(tx)) : min(w, math.ceil(tx + tw)),
            ].copy()
            scenic_records.append((t_ub, glyph_lab, glyph_mask))
        # Only stroke-connected pixels supersede a declared scenery region.
        untouched_scenery &= ~text_mask
        scenic_mask |= text_mask
        erase_mask |= text_mask

    if has_extra_erase:
        untouched_scenery &= ~extra_erase_mask.astype(bool)
        erase_mask |= extra_erase_mask.astype(bool)
    erase_mask = (erase_mask & ~layerd_settled_mask) | non_logo_erase_mask
    erase_mask &= ~global_protect_mask
    erase_mask &= ~untouched_scenery

    # 4. Hierarchical Infill:
    # (1) master_plate / sibling donors -> (2) LayerD z=0 -> (3) flat-ring smooth prefill -> (4) Big-LaMa / Telea
    work = work_src.copy()
    donors: list[np.ndarray] = []
    for dp in donor_paths:
        p = Path(dp)
        if not p.is_file():
            continue
        with Image.open(p) as im:
            if im.size == (w, h):
                donors.append(np.asarray(im.convert('RGB')))

    work, rem_mask = _try_donor_fill(
        work,
        erase_mask,
        donors,
        master_plate=resolved_master,
        master_valid_mask=master_valid,
        scenic_text_mask=scenic_mask,
        forbidden_donor_mask=excluded_owners,
    )

    if layer_dir is not None or prefixes:
        work, rem_mask = _try_layerd_base_fill(work, rem_mask, Path(layer_dir) if layer_dir is not None else None, prefixes=prefixes)

    if bg.mode == 'scenery_cleanplate':
        _fill_highlight_text_bands(work, rem_mask, erase_mask | global_protect_mask, scenic_text_boxes)
    work, rem_mask = _smooth_fill_components(work, rem_mask, erase_mask)
    work, rem_mask = _band_smooth_fill_large_holes(work, rem_mask, erase_mask)

    if rem_mask.any():
        if lama_client is not None:
            dil = cv2.dilate(rem_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if static_master is not None:
                dil &= (erase_mask | (~static_master))
            dil &= ~global_protect_mask
            inpainted = lama_client(work.copy(), dil)
            inpainted = _guard_lama_bright_band_smudge(inpainted, dil, erase_mask)
            work[dil] = inpainted[dil]
        else:
            work = cv2.inpaint(work, rem_mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)

    # Donor feathering and model dilation can also reach beyond erase_mask.
    preserve = ~erase_mask | untouched_scenery | global_protect_mask
    work[preserve] = work_src[preserve]
    settled_restore = layerd_settled_mask & ~non_logo_erase_mask
    work[settled_restore] = work_src[settled_restore]
    _repair_under_text_residuals(
        work,
        src_lab,
        icon_repairs,
        erase_mask,
        global_protect_mask | untouched_scenery,
        all_seed_union,
        lama_client,
    )
    _repair_under_text_residuals(work, src_lab, scenic_records, erase_mask, blocked_text, all_seed_union, lama_client)
    rel_out = Path(out_filename)
    bg_file = out_root / rel_out
    bg_file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(work).save(bg_file, optimize=True, compress_level=9)
    return {
        'mode': 'scenery_cleanplate',
        'color': bg.primary_color.upper(),
        'asset_id': 'bg-clean',
        'asset_path': rel_out.as_posix(),
        'sha256': digest(bg_file),
    }
