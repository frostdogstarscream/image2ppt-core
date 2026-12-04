"""Stage 0 deterministic CV perception engine: CIELAB math, deck master & theme clustering,
polarity-agnostic OCR decoupling, and multi-cue CVAnchorPack synthesis."""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
import warnings

import cv2
import numpy as np
from PIL import Image

from ..materialize import digest, write
from .contracts import CVAnchor, CVAnchorPack, CleanedOCRLine, ThemePaletteSpec
from .ocr_punctuation import recover_trailing_punctuation


# ---------------------------------------------------------------------------
# 1. Fast Vectorized CIELAB & Perceptual Color Distance Helpers (Stages 0-5)
# ---------------------------------------------------------------------------


def rgb_to_hex(rgb: Sequence[float] | np.ndarray) -> str:
    """Format an RGB triplet in [0, 255] as an uppercase 6-hex string."""
    vals = [max(0, min(255, int(round(float(v))))) for v in list(rgb)[:3]]
    return f'{vals[0]:02X}{vals[1]:02X}{vals[2]:02X}'


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Parse a 6-hex string into an (R, G, B) uint8 tuple."""
    s = (hex_str or 'FFFFFF').strip().lstrip('#')
    if len(s) != 6:
        return (255, 255, 255)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def rgb_to_lab(rgb: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert sRGB in [0, 255] of arbitrary shape (..., 3) to CIE L*a*b* float32
    (L* in [0, 100], a* in [-127, 127], b* in [-127, 127])."""
    arr = np.asarray(rgb, dtype=np.float32)
    orig_shape = arr.shape
    if orig_shape[-1] != 3:
        raise ValueError(f'Expected trailing channel dim 3, got {orig_shape}')
    if arr.size == 0:
        return np.empty(orig_shape, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] <= 32760 and arr.shape[1] <= 32760:
        return cv2.cvtColor(np.clip(arr / 255.0, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    flat = np.clip(arr.reshape(-1, 1, 3) / 255.0, 0.0, 1.0)
    if flat.shape[0] <= 32760:
        return cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).reshape(orig_shape)
    parts = [cv2.cvtColor(flat[i:i + 32760], cv2.COLOR_RGB2LAB) for i in range(0, flat.shape[0], 32760)]
    return np.concatenate(parts, axis=0).reshape(orig_shape)


def lab_to_rgb(lab: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert CIE L*a*b* float32 (..., 3) back to uint8 sRGB [0, 255]."""
    arr = np.asarray(lab, dtype=np.float32)
    orig_shape = arr.shape
    if orig_shape[-1] != 3:
        raise ValueError(f'Expected trailing channel dim 3, got {orig_shape}')
    if arr.size == 0:
        return np.empty(orig_shape, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[0] <= 32760 and arr.shape[1] <= 32760:
        rgb01 = cv2.cvtColor(arr, cv2.COLOR_LAB2RGB)
    else:
        flat = arr.reshape(-1, 1, 3)
        if flat.shape[0] <= 32760:
            rgb01 = cv2.cvtColor(flat, cv2.COLOR_LAB2RGB).reshape(orig_shape)
        else:
            parts = [cv2.cvtColor(flat[i:i + 32760], cv2.COLOR_LAB2RGB) for i in range(0, flat.shape[0], 32760)]
            rgb01 = np.concatenate(parts, axis=0).reshape(orig_shape)
    return np.clip(np.rint(rgb01 * 255.0), 0.0, 255.0).astype(np.uint8)


def lab_chroma(lab: np.ndarray) -> np.ndarray:
    """Return CIE C*ab chroma sqrt(a*^2 + b*^2) for Lab array (..., 3)."""
    arr = np.asarray(lab, dtype=np.float32)
    return np.hypot(arr[..., 1], arr[..., 2])


def delta_e_cie2000(lab1: np.ndarray | Sequence[float], lab2: np.ndarray | Sequence[float]) -> np.ndarray:
    """Vectorized CIEDE2000 (kL=kC=kH=1) supporting arbitrary broadcastable shapes (..., 3)."""
    a = np.asarray(lab1, dtype=np.float32)
    b = np.asarray(lab2, dtype=np.float32)
    b_shape = np.broadcast_shapes(a.shape, b.shape)
    out_shape = b_shape[:-1]
    if 0 in out_shape:
        return np.empty(out_shape, dtype=np.float32)
    a_bc = np.broadcast_to(a, b_shape)
    b_bc = np.broadcast_to(b, b_shape)

    L1, a1, b1 = a_bc[..., 0], a_bc[..., 1], a_bc[..., 2]
    L2, a2, b2 = b_bc[..., 0], b_bc[..., 1], b_bc[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    cbar = 0.5 * (c1 + c2)
    cbar7 = cbar ** 7
    c25_7 = np.float32(25.0 ** 7)
    g = 0.5 * (1.0 - np.sqrt(cbar7 / (cbar7 + c25_7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = c2p - c1p

    c_prod = c1p * c2p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(c_prod == 0.0, 0.0, dh)
    dHp = 2.0 * np.sqrt(np.maximum(0.0, c_prod)) * np.sin(np.radians(0.5 * dh))

    Lbar = 0.5 * (L1 + L2)
    Cbar = 0.5 * (c1p + c2p)
    hsum = h1p + h2p
    hbar = np.where(
        np.abs(h1p - h2p) > 180.0,
        np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0)),
        0.5 * hsum,
    )
    hbar = np.where(c_prod == 0.0, hsum, hbar)

    t = (
        1.0
        - 0.17 * np.cos(np.radians(hbar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbar))
        + 0.32 * np.cos(np.radians(3.0 * hbar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbar - 63.0))
    )
    l50_sq = (Lbar - 50.0) ** 2
    sl = 1.0 + (0.015 * l50_sq) / np.sqrt(20.0 + l50_sq)
    sc = 1.0 + 0.045 * Cbar
    sh = 1.0 + 0.015 * Cbar * t

    Cbar7 = Cbar ** 7
    rt = (
        -2.0
        * np.sqrt(Cbar7 / (Cbar7 + c25_7))
        * np.sin(np.radians(60.0 * np.exp(-(((hbar - 275.0) / 25.0) ** 2))))
    )
    de_sq = (dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh)
    return np.sqrt(np.maximum(0.0, de_sq)).astype(np.float32)


def delta_e_rgb(rgb1: np.ndarray | Sequence[float], rgb2: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convenience CIEDE2000 between two sRGB [0, 255] arrays/triplets."""
    return delta_e_cie2000(rgb_to_lab(rgb1), rgb_to_lab(rgb2))


# ---------------------------------------------------------------------------
# 2. Geometry & Canvas Field Primitives
# ---------------------------------------------------------------------------


def _inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, float(a[2]) * float(a[3])) + max(1.0, float(b[2]) * float(b[3])) - inter
    return inter / max(1.0, ua)


def _center_in(inner: Sequence[float], outer: Sequence[float]) -> bool:
    cx = float(inner[0]) + float(inner[2]) * 0.5
    cy = float(inner[1]) + float(inner[3]) * 0.5
    return float(outer[0]) <= cx <= float(outer[0]) + float(outer[2]) and float(outer[1]) <= cy <= float(outer[1]) + float(outer[3])


def _clip_box(box: Sequence[float], w: int, h: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w - 1)), float(box[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(box[1])))
    x1 = min(float(w), max(x0 + 1.0, float(box[0]) + float(box[2])))
    y1 = min(float(h), max(y0 + 1.0, float(box[1]) + float(box[3])))
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]


def _box_mask(box: Sequence[float], h: int, w: int, pad: int = 0) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    x0 = max(0, int(math.floor(float(box[0]))) - pad)
    y0 = max(0, int(math.floor(float(box[1]))) - pad)
    x1 = min(w, int(math.ceil(float(box[0]) + float(box[2]))) + pad)
    y1 = min(h, int(math.ceil(float(box[1]) + float(box[3]))) + pad)
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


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


# ---------------------------------------------------------------------------
# 3. Deck Master & Theme Polarity Pre-Pass
# ---------------------------------------------------------------------------


def _fit_channel_affine(ref_rgb: np.ndarray, src_rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit robust per-channel gain & offset aligning `src_rgb` onto `ref_rgb` over `mask`."""
    gains = np.ones(3, dtype=np.float32)
    offsets = np.zeros(3, dtype=np.float32)
    if int(mask.sum()) < 64:
        return gains, offsets
    r_pts = ref_rgb[mask].astype(np.float32)
    s_pts = src_rgb[mask].astype(np.float32)
    for c in range(3):
        rq25, rq50, rq75 = np.percentile(r_pts[:, c], [25, 50, 75])
        sq25, sq50, sq75 = np.percentile(s_pts[:, c], [25, 50, 75])
        siqr = float(sq75 - sq25)
        riqr = float(rq75 - rq25)
        g = float(np.clip(riqr / siqr, 0.92, 1.08)) if siqr >= 6.0 else 1.0
        off = float(np.clip(rq50 - g * sq50, -12.0, 12.0))
        gains[c] = g
        offsets[c] = off
    return gains, offsets


def _apply_affine(img_rgb: np.ndarray, gains: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    out = img_rgb.astype(np.float32) * gains[None, None, :] + offsets[None, None, :]
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def _geometric_median_stack(samples_f32: np.ndarray, valid_mask: np.ndarray, n_iter: int = 3) -> np.ndarray:
    """Vectorized Weiszfeld temporal geometric median over `(K, H, W, 3)` with `(K, H, W)` bool mask."""
    masked = np.where(valid_mask[..., None], samples_f32, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        est = np.nanmedian(masked, axis=0).astype(np.float32)
    est = np.nan_to_num(est, nan=255.0)
    for _ in range(n_iter):
        diff = samples_f32 - est[None, ...]
        dist = np.sqrt((diff * diff).sum(axis=-1))
        wgt = np.where(valid_mask, 1.0 / np.maximum(dist, 0.5), 0.0).astype(np.float32)
        wsum = wgt.sum(axis=0)
        valid_any = wsum > 0.0
        num = (wgt[..., None] * samples_f32).sum(axis=0)
        est = np.where(valid_any[..., None], num / np.maximum(wsum[..., None], 1e-6), est)
    return np.clip(np.rint(est), 0.0, 255.0).astype(np.uint8)


def _measure_slide_theme(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    raw_ocr_lines: Sequence[dict] | None = None,
    *,
    master_cluster_id: str | None = None,
    master_logo_bbox: list[float] | None = None,
) -> ThemePaletteSpec:
    """Measure polarity, primary canvas hex, dark/light text inks, and accent colors on one slide."""
    h, w = src_rgb.shape[:2]
    _, f_lab, primary_hex, _, _ = _estimate_canvas_field_lab(src_rgb, src_lab)
    canvas_L = float(np.median(f_lab[..., 0]))
    slide_L = src_lab[..., 0]
    dark_frac = float((slide_L < 38.0).mean())
    light_frac = float((slide_L > 72.0).mean())

    if canvas_L < 42.0:
        polarity = 'mixed' if light_frac >= 0.35 else 'dark'
    elif canvas_L >= 62.0:
        polarity = 'mixed' if dark_frac >= 0.25 else 'light'
    else:
        polarity = 'mixed'

    dark_inks: list[np.ndarray] = []
    light_inks: list[np.ndarray] = []
    for ln in (raw_ocr_lines or []):
        bb = ln.get('bbox') if isinstance(ln, dict) else getattr(ln, 'clean_bbox', None)
        if not bb or len(bb) != 4:
            continue
        x0, y0 = max(0, int(round(float(bb[0])))), max(0, int(round(float(bb[1]))))
        x1, y1 = min(w, int(round(float(bb[0]) + float(bb[2])))), min(h, int(round(float(bb[1]) + float(bb[3]))))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        crop_lab = src_lab[y0:y1, x0:x1]
        crop_rgb = src_rgb[y0:y1, x0:x1]
        bdr = np.concatenate([crop_lab[0, :], crop_lab[-1, :]], axis=0)
        bg_l = np.median(bdr, axis=0)
        ink_m = delta_e_cie2000(crop_lab, bg_l) >= 12.0
        if int(ink_m.sum()) < 6:
            continue
        ink_lab_pts = crop_lab[ink_m]
        ink_rgb_pts = crop_rgb[ink_m]
        ink_lab_med = np.median(ink_lab_pts, axis=0)
        ink_rgb_med = np.median(ink_rgb_pts, axis=0)
        if ink_lab_med[0] < bg_l[0] - 12.0 and ink_lab_med[0] < 48.0:
            dark_inks.append(ink_rgb_med)
        elif ink_lab_med[0] > bg_l[0] + 12.0 and ink_lab_med[0] > 75.0:
            hi_L = ink_lab_pts[:, 0] >= float(np.percentile(ink_lab_pts[:, 0], 80))
            hi_rgb_med = np.median(ink_rgb_pts[hi_L] if int(hi_L.sum()) >= 3 else ink_rgb_pts, axis=0)
            hi_lab = rgb_to_lab(hi_rgb_med)
            if float(hi_lab[0]) < 92.0 or float(lab_chroma(hi_lab)) > 10.0:
                hi_rgb_med = np.array([255.0, 255.0, 255.0], dtype=np.float32)
            light_inks.append(hi_rgb_med)

    dark_hex = rgb_to_hex(np.median(np.stack(dark_inks, axis=0), axis=0)) if dark_inks else '1F2937'
    if light_inks:
        cand_light_rgb = np.median(np.stack(light_inks, axis=0), axis=0)
        cand_light_lab = rgb_to_lab(cand_light_rgb)
        light_hex = rgb_to_hex(cand_light_rgb) if (float(cand_light_lab[0]) >= 92.0 and float(lab_chroma(cand_light_lab)) <= 10.0) else 'FFFFFF'
    else:
        light_hex = 'FFFFFF'

    # Sample top vivid accent hues
    step = max(1, int(math.sqrt((h * w) / 40000.0)))
    sub_lab = src_lab[::step, ::step].reshape(-1, 3)
    sub_rgb = src_rgb[::step, ::step].reshape(-1, 3)
    chroma = lab_chroma(sub_lab)
    vivid = chroma >= 28.0
    accents: list[str] = []
    if int(vivid.sum()) >= 20:
        v_rgb = sub_rgb[vivid]
        q_rgb = (v_rgb // 16) * 16 + 8
        u_vals, u_cnts = np.unique(q_rgb, axis=0, return_counts=True)
        order = np.argsort(-u_cnts)
        picked_labs: list[np.ndarray] = []
        for idx in order[:24]:
            cand_rgb = u_vals[idx]
            cand_lab = rgb_to_lab(cand_rgb)
            if all(float(delta_e_cie2000(cand_lab, pl)) >= 18.0 for pl in picked_labs):
                picked_labs.append(cand_lab)
                accents.append(rgb_to_hex(cand_rgb))
                if len(accents) >= 4:
                    break

    return ThemePaletteSpec(
        theme_polarity=polarity,
        canvas_primary_hex=primary_hex,
        measured_dark_ink=dark_hex,
        measured_light_ink=light_hex,
        accent_colors=accents,
        master_cluster_id=master_cluster_id,
        master_logo_bbox=master_logo_bbox,
    )


def _quick_interior_fg_mask(src_rgb: np.ndarray, src_lab: np.ndarray, ocr_lines: Sequence[dict] | None) -> np.ndarray:
    """Build foreground mask of OCR boxes + bounded interior cards/photos (leaving perimeter
    and edge-connected static master artwork unmasked for temporal median extraction)."""
    h, w = src_rgb.shape[:2]
    fg = np.zeros((h, w), dtype=bool)
    for ln in (ocr_lines or []):
        bb = ln.get('bbox') if isinstance(ln, dict) else getattr(ln, 'raw_bbox', None)
        if bb and len(bb) == 4:
            # Keep top-right header area unmasked during raw logo discovery, mask body OCR
            fg |= _box_mask(bb, h, w, pad=6)

    _, f_lab, _, scenery_guard, _ = _estimate_canvas_field_lab(src_rgb, src_lab, excluded_mask=fg)
    de_c = delta_e_cie2000(src_lab, f_lab)
    cand = (de_c >= 7.5) & (~scenery_guard)
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    for cid in range(1, n_cc):
        bx, by, bw, bh, area = [int(v) for v in stats[cid]]
        if area < 120:
            continue
        touches_bottom_or_sides = (by + bh >= h - 3) or (bx <= 2 and bx + bw >= w - 3)
        interior = src_rgb[by+1:by+bh-1, bx+1:bx+bw-1]
        has_text = fg[by:by+bh, bx:bx+bw].any()
        cc_sub = lbl[by:by+bh, bx:bx+bw] == cid
        rect_bar = (bw / max(1, bh) >= 3.0 and area / max(1, bw*bh) >= .82
                    and float(cc_sub[0, :].mean()) >= .85)
        fg_in = fg[by+1:by+bh-1, bx+1:bx+bw-1]
        unm_in = interior[~fg_in] if interior.size and fg_in.shape == interior.shape[:2] else interior.reshape(-1, 3)
        flat_banner = bool(rect_bar and unm_in.size and np.max(np.std(unm_in.astype(float), axis=0)) < 18.0)
        if touches_bottom_or_sides and by >= int(0.75 * h) and not (flat_banner or (rect_bar and has_text)):
            continue
        border_count = sum((bx < 4, by < 4, bx + bw > w - 4, by + bh > h - 4))
        if bw * bh <= (0.88 if border_count < 3 else 0.72) * (w * h):
            fg[lbl == cid] = True
    return fg


def extract_deck_master_and_theme(
    image_paths: Sequence[str | Path],
    cache_dir: str | Path | None = None,
    ocr_per_page: Sequence[dict | list[dict]] | None = None,
) -> dict:
    """Cluster sibling slides by unmasked `Q_0.25(||I_i - I_j||_1) <= 5.0` (with per-channel affine
    normalization), extract temporal geometric-median `master_plate` WITHOUT any Laplacian/std cap,
    compute `static_master_mask`, cross-slide `master_logo_bbox`, and `ThemePaletteSpec`."""
    paths = [Path(p) for p in image_paths]
    n = len(paths)
    if n == 0:
        default_theme = ThemePaletteSpec()
        return {'theme': default_theme, 'clusters': {}, 'per_page': []}

    cache_root = Path(cache_dir) if cache_dir is not None else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    imgs_rgb: list[np.ndarray] = []
    imgs_lab: list[np.ndarray] = []
    shas: list[str] = []
    ocr_lists: list[list[dict]] = []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert('RGB'))
        imgs_rgb.append(rgb)
        imgs_lab.append(rgb_to_lab(rgb))
        shas.append(digest(p) if p.is_file() else f'mem-{i:03d}')
        if ocr_per_page is not None and i < len(ocr_per_page) and ocr_per_page[i] is not None:
            raw_o = ocr_per_page[i]
            ocr_lists.append(list(raw_o.get('lines', [])) if isinstance(raw_o, dict) else list(raw_o))
        else:
            ocr_lists.append([])

    fg_masks = [_quick_interior_fg_mask(imgs_rgb[i], imgs_lab[i], ocr_lists[i]) for i in range(n)]

    # Downsample to <= 480px width for fast pairwise affine + Q_0.25 L1 clustering
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    small_rgb: list[np.ndarray] = []
    small_fg: list[np.ndarray] = []
    for i in range(n):
        hi, wi = imgs_rgb[i].shape[:2]
        sw = min(wi, 480)
        sh = max(8, int(round(hi * (sw / max(1.0, float(wi))))))
        small_rgb.append(cv2.resize(imgs_rgb[i], (sw, sh), interpolation=cv2.INTER_AREA))
        small_fg.append(cv2.resize(fg_masks[i].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0)

    for i in range(n):
        for j in range(i + 1, n):
            if imgs_rgb[i].shape != imgs_rgb[j].shape:
                continue
            unmasked = (~small_fg[i]) & (~small_fg[j])
            if int(unmasked.sum()) < 120:
                unmasked = np.ones(small_fg[i].shape, dtype=bool)
            gains, offsets = _fit_channel_affine(small_rgb[i], small_rgb[j], unmasked)
            j_aligned = _apply_affine(small_rgb[j], gains, offsets)
            l1_sum = np.abs(small_rgb[i].astype(np.float32) - j_aligned.astype(np.float32)).sum(axis=2)
            q25 = float(np.percentile(l1_sum[unmasked], 25))
            if q25 <= 5.0:
                _union(i, j)

    groups_map: dict[int, list[int]] = {}
    for i in range(n):
        groups_map.setdefault(_find(i), []).append(i)

    clusters_out: dict[str, dict] = {}
    per_page: list[dict] = [{} for _ in range(n)]

    for c_idx, (_, members) in enumerate(sorted(groups_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        cid = f'cluster-{c_idx:02d}'
        ref_i = members[0]
        h, w = imgs_rgb[ref_i].shape[:2]

        if len(members) >= 2:
            aligned_list: list[np.ndarray] = []
            inv_affines: list[tuple[np.ndarray, np.ndarray]] = []
            for m_i in members:
                if m_i == ref_i:
                    aligned_list.append(imgs_rgb[m_i])
                    inv_affines.append((np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)))
                else:
                    unm = (~fg_masks[ref_i]) & (~fg_masks[m_i])
                    if int(unm.sum()) < 256:
                        unm = np.ones((h, w), dtype=bool)
                    g, off = _fit_channel_affine(imgs_rgb[ref_i], imgs_rgb[m_i], unm)
                    aligned_list.append(_apply_affine(imgs_rgb[m_i], g, off))
                    inv_g = 1.0 / np.maximum(g, 1e-4)
                    inv_off = -off * inv_g
                    inv_affines.append((inv_g.astype(np.float32), inv_off.astype(np.float32)))

            stack_f32 = np.stack(aligned_list, axis=0).astype(np.float32)  # (K, H, W, 3)
            unmasked_stack = np.stack([~fg_masks[m_i] for m_i in members], axis=0)  # (K, H, W)
            k_cnt = len(members)
            min_static_agree = max(2, int(math.ceil(0.4 * k_cnt)))

            # 1. Raw cross-slide pixel agreement (catches static waves/mountains/grids; exclude foreground at every slide height!)
            raw_med = np.median(stack_f32, axis=0)
            raw_agree = np.abs(stack_f32 - raw_med[None, ...]).max(axis=-1) <= 6.5
            foreground_agree_count = raw_agree.sum(axis=0)
            raw_agree &= unmasked_stack
            raw_agree_cnt = raw_agree.sum(axis=0)

            # 2. Unmasked clean background samples (recovers background behind cards where >=2 siblings expose it)
            unm_cnt = unmasked_stack.sum(axis=0)
            masked_vals = np.where(unmasked_stack[..., None], stack_f32, np.nan)
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                unm_med = np.nanmedian(masked_vals, axis=0)
                unm_mad = np.nanmedian(np.abs(masked_vals - unm_med[None, ...]), axis=0).max(axis=-1)
            unm_valid = (unm_cnt >= 2) & np.isfinite(unm_mad) & (unm_mad <= 4.5)

            use_samples = np.where(unm_valid[None, ...], unmasked_stack, raw_agree)
            master_valid_mask = unm_valid | (raw_agree_cnt >= min_static_agree)
            master_plate = _geometric_median_stack(stack_f32, use_samples, n_iter=3)

            # Fill any remaining uncovered pixels from smooth canvas field of master_plate
            if not master_valid_mask.all():
                f_rgb, _, _, _, _ = _estimate_canvas_field_lab(master_plate, excluded_mask=~master_valid_mask)
                master_plate = np.where(master_valid_mask[..., None], master_plate, np.clip(np.rint(f_rgb), 0, 255).astype(np.uint8))

            # Cross-slide invariant header brand logo detection via connected-component clustering (never quadrant min..max!)
            hdr_h = max(16, int(0.14 * h))
            master_logo_bbox = None
            master_logo_boxes = []
            ocr_mask = np.zeros((h, w), dtype=bool)
            for member in members:
                for line in ocr_lists[member]:
                    box = line.get('bbox') if isinstance(line, dict) else getattr(line, 'raw_bbox', None)
                    if box and len(box) == 4:
                        ocr_mask |= _box_mask(box, h, w, pad=6)
            non_ocr_agree = np.where(ocr_mask, 0, foreground_agree_count)
            raw_med_u8 = np.clip(np.rint(raw_med), 0, 255).astype(np.uint8)
            left_header_artifacts = np.zeros((h, w), dtype=bool)
            for hdr_x0, hdr_x1 in ((int(.62*w), w), (0, int(.28*w))):
                if hdr_x1 - hdr_x0 >= 24:
                    left_corner = hdr_x0 == 0
                    hdr_plate_lab = rgb_to_lab(np.clip(np.rint(raw_med[:hdr_h, hdr_x0:hdr_x1]), 0, 255).astype(np.uint8))
                    outer_border = hdr_plate_lab[:, :2] if left_corner else hdr_plate_lab[:, -2:]
                    bdr_h = np.concatenate([hdr_plate_lab[:2, :].reshape(-1, 3), outer_border.reshape(-1, 3)], axis=0)
                    hdr_bg_lab = np.median(bdr_h, axis=0)
                    graphic_agreement = non_ocr_agree if left_corner else foreground_agree_count
                    hdr_fg_agree = (graphic_agreement[:hdr_h, hdr_x0:hdr_x1] >= min_static_agree) & (
                        delta_e_cie2000(hdr_plate_lab, hdr_bg_lab) >= 8.5
                    )
                    if left_corner:
                        # Even tiny rejected graphics must not survive as master scenery.
                        left_header_artifacts[:hdr_h, hdr_x0:hdr_x1] = hdr_fg_agree
                    if int(hdr_fg_agree.sum()) >= 24:
                        n_lcc, _, st_lcc, _ = cv2.connectedComponentsWithStats(hdr_fg_agree.astype(np.uint8), 8)
                        lcc_boxes = [
                            [float(hdr_x0 + st_lcc[k, 0]), float(st_lcc[k, 1]), float(st_lcc[k, 2]), float(st_lcc[k, 3]), float(st_lcc[k, 4])]
                            for k in range(1, n_lcc)
                            if int(st_lcc[k, 4]) >= 12
                        ]
                        seeds = [b for b in lcc_boxes if b[0] <= int(.12*w) and b[2] >= 10 and b[3] >= 10
                                 and .35 <= b[2] / max(1.0, b[3]) <= 4.0] if left_corner else lcc_boxes
                        if seeds:
                            # Seed at the outer corner; left candidates contain only non-OCR agreement.
                            # Merge nearby components within a bounded logo width.
                            seed_cc = min(seeds, key=lambda b: (b[0] + b[2]*.5, -b[4])) if left_corner else max(seeds, key=lambda b: (b[0] + b[2]*.5, b[4]))
                            cluster = [seed_cc[:4]]
                            changed_c = True
                            while changed_c:
                                changed_c = False
                                ux0_c = min(b[0] for b in cluster)
                                uy0_c = min(b[1] for b in cluster)
                                ux1_c = max(b[0] + b[2] for b in cluster)
                                uy1_c = max(b[1] + b[3] for b in cluster)
                                for cb_c in lcc_boxes:
                                    bb4 = cb_c[:4]
                                    if bb4 in cluster:
                                        continue
                                    gx_gap = max(0.0, max(bb4[0] - ux1_c, ux0_c - (bb4[0] + bb4[2])))
                                    gy_gap = max(0.0, max(bb4[1] - uy1_c, uy0_c - (bb4[1] + bb4[3])))
                                    cand_w = max(ux1_c, bb4[0] + bb4[2]) - min(ux0_c, bb4[0])
                                    if gx_gap <= 28.0 and gy_gap <= 18.0 and cand_w <= 0.28 * w:
                                        cluster.append(bb4)
                                        changed_c = True
                            seed_logo = [
                                min(b[0] for b in cluster),
                                min(b[1] for b in cluster),
                                max(b[0] + b[2] for b in cluster) - min(b[0] for b in cluster),
                                max(b[1] + b[3] for b in cluster) - min(b[1] for b in cluster),
                            ]
                            union_boxes = ([expand_logo_bbox_cc(raw_med_u8, seed_logo)] if left_corner else
                                           [expand_logo_bbox_cc(aligned_list[idx_m], seed_logo) for idx_m in range(k_cnt)])
                            ux0 = min(b[0] for b in union_boxes)
                            uy0 = min(b[1] for b in union_boxes)
                            ux1 = max(b[0] + b[2] for b in union_boxes)
                            uy1 = max(b[1] + b[3] for b in union_boxes)
                            if (ux1 - ux0) <= 0.30 * w:
                                logo_box = _clip_box([ux0, uy0, ux1 - ux0, uy1 - uy0], w, h)
                                master_logo_boxes.append(logo_box)
                                if master_logo_bbox is None:
                                    master_logo_bbox = logo_box

            # Static master scenery mask: invariant non-OCR, non-logo pixels that carry master graphics/scenery
            master_lab = rgb_to_lab(master_plate)
            _, smooth_f_lab, _, _, _ = _estimate_canvas_field_lab(master_plate, master_lab)
            L_m = master_lab[..., 0]
            mean5_m = cv2.blur(L_m, (5, 5))
            std5_m = np.sqrt(np.maximum(cv2.blur(L_m * L_m, (5, 5)) - mean5_m * mean5_m, 0.0))
            scenic_or_textured = (delta_e_cie2000(master_lab, smooth_f_lab) >= 5.0) | (std5_m >= 2.8)
            static_master_mask = (raw_agree_cnt >= min_static_agree) & scenic_or_textured
            if left_header_artifacts.any():
                static_master_mask &= ~left_header_artifacts
                master_valid_mask &= ~left_header_artifacts
                field, _, _, _, _ = _estimate_canvas_field_lab(master_plate, excluded_mask=~master_valid_mask)
                master_plate[left_header_artifacts] = np.clip(np.rint(field[left_header_artifacts]), 0, 255).astype(np.uint8)
            for logo_box in master_logo_boxes:
                logo_mask = _box_mask(logo_box, h, w, pad=12)
                static_master_mask &= ~logo_mask
                master_valid_mask &= ~logo_mask
                field, _, _, _, _ = _estimate_canvas_field_lab(master_plate, excluded_mask=~master_valid_mask)
                master_plate[logo_mask] = np.clip(np.rint(field[logo_mask]), 0, 255).astype(np.uint8)

            plate_path_str: str | None = None
            static_path_str: str | None = None
            if cache_root is not None:
                pp = cache_root / f'master-plate-{cid}.png'
                sp = cache_root / f'static-master-mask-{cid}.png'
                Image.fromarray(master_plate).save(pp)
                Image.fromarray((static_master_mask.astype(np.uint8) * 255)).save(sp)
                plate_path_str = str(pp)
                static_path_str = str(sp)

            all_cluster_ocr = [ln for m_i in members for ln in ocr_lists[m_i]]
            c_theme = _measure_slide_theme(
                master_plate,
                master_lab,
                all_cluster_ocr,
                master_cluster_id=cid,
                master_logo_bbox=master_logo_bbox,
            )
            clusters_out[cid] = {
                'indices': members,
                'theme': c_theme,
                'master_plate': master_plate,
                'master_valid_mask': master_valid_mask,
                'static_master_mask': static_master_mask,
                'master_logo_bbox': master_logo_bbox,
                'master_plate_path': plate_path_str,
                'static_master_mask_path': static_path_str,
            }
            for local_k, m_i in enumerate(members):
                inv_g, inv_off = inv_affines[local_k]
                page_plate = _apply_affine(master_plate, inv_g, inv_off)
                p_theme = _measure_slide_theme(
                    imgs_rgb[m_i],
                    imgs_lab[m_i],
                    ocr_lists[m_i],
                    master_cluster_id=cid,
                    master_logo_bbox=master_logo_bbox,
                )
                per_page[m_i] = {
                    'source_sha256': shas[m_i],
                    'cluster_id': cid,
                    'theme': p_theme,
                    'master_plate': page_plate,
                    'master_valid_mask': master_valid_mask,
                    'static_master_mask': static_master_mask,
                    'master_logo_bbox': master_logo_bbox,
                    'master_plate_ref': plate_path_str or 'master_plate',
                    'static_master_mask_ref': static_path_str or 'static_master_mask',
                }
        else:
            m_i = members[0]
            _, _, _, scenery_guard, _ = _estimate_canvas_field_lab(imgs_rgb[m_i], imgs_lab[m_i], excluded_mask=fg_masks[m_i])
            p_theme = _measure_slide_theme(imgs_rgb[m_i], imgs_lab[m_i], ocr_lists[m_i], master_cluster_id=cid)
            static_path_str = None
            if cache_root is not None and scenery_guard.any():
                sp = cache_root / f'static-master-mask-{cid}.png'
                Image.fromarray((scenery_guard.astype(np.uint8) * 255)).save(sp)
                static_path_str = str(sp)
            clusters_out[cid] = {
                'indices': [m_i],
                'theme': p_theme,
                'master_plate': None,
                'master_valid_mask': None,
                'static_master_mask': scenery_guard if scenery_guard.any() else None,
                'master_logo_bbox': None,
                'master_plate_path': None,
                'static_master_mask_path': static_path_str,
            }
            per_page[m_i] = {
                'source_sha256': shas[m_i],
                'cluster_id': cid,
                'theme': p_theme,
                'master_plate': None,
                'master_valid_mask': None,
                'static_master_mask': scenery_guard if scenery_guard.any() else None,
                'master_logo_bbox': None,
                'master_plate_ref': None,
                'static_master_mask_ref': (static_path_str or 'static_master_mask') if scenery_guard.any() else None,
            }

    largest_cid = next(iter(clusters_out))
    return {
        'theme': clusters_out[largest_cid]['theme'],
        'clusters': clusters_out,
        'per_page': per_page,
    }


# ---------------------------------------------------------------------------
# 4. Polarity-Agnostic OCR Hygiene & Atomic Ink Splitting
# ---------------------------------------------------------------------------


_BULLET_DOTS = set('•·●▪◆▶➤')
_CLOSE_BRACKETS = set('）)')
_OPEN_BRACKETS = set('（(')
_PIPE_CHARS = set('|丨｜')
_BAR_LEAD_CHARS = set('1Il|丨｜')


def _estimate_char_em(text: str) -> float:
    total = 0.0
    for ch in text:
        oc = ord(ch)
        if 0x4E00 <= oc <= 0x9FFF or 0x3000 <= oc <= 0x303F or 0xFF00 <= oc <= 0xFFEF:
            total += 1.0
        elif ch in ' \t\u00a0':
            total += 0.30
        elif ch.isascii():
            total += 0.55
        else:
            total += 0.85
    return max(0.5, total)


def _line_local_bg_lab(src_lab: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Sample local background Lab from the 2px rows immediately above/below `[x0:x1, y0:y1]`."""
    h, w = src_lab.shape[:2]
    ty0, ty1 = max(0, y0 - 2), max(1, min(h, y0 + 1))
    by0, by1 = max(0, min(h - 1, y1 - 1)), min(h, y1 + 2)
    strips = [src_lab[ty0:ty1, x0:x1].reshape(-1, 3), src_lab[by0:by1, x0:x1].reshape(-1, 3)]
    pts = np.concatenate(strips, axis=0)
    return np.median(pts, axis=0)


def _col_runs_from_mask(col_ink: np.ndarray, merge_gap: int = 1) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = int(len(col_ink))
    i = 0
    while i < n:
        if not col_ink[i]:
            i += 1
            continue
        j = i
        while j < n and col_ink[j]:
            j += 1
        if runs and (i - runs[-1][1]) <= merge_gap:
            runs[-1] = (runs[-1][0], j)
        else:
            runs.append((i, j))
        i = j
    return runs


def _deoverlap_ocr_rows_lab(src_lab: np.ndarray, rows: list[dict]) -> None:
    """De-overlap horizontally colliding same-row OCR boxes using CIELAB DeltaE < 8.0 column gaps."""
    h, w = src_lab.shape[:2]
    valid = [r for r in rows if isinstance(r.get('clean_bbox'), list) and len(r['clean_bbox']) == 4]
    valid.sort(key=lambda r: (float(r['clean_bbox'][1]), float(r['clean_bbox'][0])))
    for i in range(len(valid)):
        la = valid[i]
        for j in range(i + 1, len(valid)):
            lb = valid[j]
            la_bb = [float(v) for v in la['clean_bbox']]
            lb_bb = [float(v) for v in lb['clean_bbox']]
            if lb_bb[1] > la_bb[1] + la_bb[3] + 8.0:
                break
            ov_y = min(la_bb[1] + la_bb[3], lb_bb[1] + lb_bb[3]) - max(la_bb[1], lb_bb[1])
            if ov_y < 0.55 * min(la_bb[3], lb_bb[3]):
                continue
            left_r, right_r = (la, lb) if la_bb[0] <= lb_bb[0] else (lb, la)
            x1, y1, w1, h1 = [float(v) for v in left_r['clean_bbox']]
            x2, y2, w2, h2 = [float(v) for v in right_r['clean_bbox']]
            if x2 >= x1 + w1 - 1.0 or x1 >= x2 + w2:
                continue
            rx0, rx1 = max(0, int(math.floor(x1))), min(w, int(math.ceil(x2 + w2)))
            oy0, oy1 = max(0, int(math.floor(max(y1, y2)))), min(h, int(math.ceil(min(y1 + h1, y2 + h2))))
            if rx1 - rx0 < 16 or oy1 - oy0 < 6:
                continue
            bg_lab = _line_local_bg_lab(src_lab, rx0, min(int(y1), int(y2)), rx1, max(int(y1 + h1), int(y2 + h2)))
            band_de = delta_e_cie2000(src_lab[oy0:oy1, rx0:rx1], bg_lab)
            col_ink = (band_de >= 8.0).sum(axis=0) >= 2
            s_lo = max(2, int(round(max(x1 + 6.0, x2 - 48.0))) - rx0)
            s_hi = min(rx1 - rx0 - 2, int(round(min(x1 + w1 + 24.0, x2 + w2 - 6.0))) - rx0)
            if s_hi - s_lo < 6:
                continue
            best_gap: tuple[int, int] | None = None
            cur_s: int | None = None
            for col in range(s_lo, s_hi):
                if not col_ink[col]:
                    if cur_s is None:
                        cur_s = col
                elif cur_s is not None:
                    if (col - cur_s) >= 4 and col_ink[:cur_s].any() and col_ink[col:].any():
                        if best_gap is None or (col - cur_s) > (best_gap[1] - best_gap[0]):
                            best_gap = (cur_s, col)
                    cur_s = None
            if best_gap is None:
                continue
            g0, g1 = best_gap
            new_r1 = float(min(rx0 + g0 + 1, int(round(x2)) - 1))
            new_x2 = float(max(x2, rx0 + g1 - 1))
            if new_r1 - x1 >= 8.0 and new_r1 < x1 + w1 - 0.5:
                left_r['clean_bbox'] = [round(x1, 2), round(y1, 2), round(new_r1 - x1, 2), round(h1, 2)]
            if new_x2 > x2 + 0.5 and (x2 + w2) - new_x2 >= 8.0 and new_x2 >= new_r1:
                right_r['clean_bbox'] = [round(new_x2, 2), round(y2, 2), round((x2 + w2) - new_x2, 2), round(h2, 2)]


def _is_enclosed_by_graphic_contour(src_lab: np.ndarray, clean_bbox: Sequence[float]) -> bool:
    """Return True if a short 1-2 char OCR hit is enclosed inside a closed ring/polygon icon contour."""
    h, w = src_lab.shape[:2]
    bx, by, bw, bh = [float(v) for v in clean_bbox[:4]]
    pad = max(10, int(round(0.65 * max(bw, bh))))
    wx0, wy0 = max(0, int(round(bx)) - pad), max(0, int(round(by)) - pad)
    wx1, wy1 = min(w, int(round(bx + bw)) + pad), min(h, int(round(by + bh)) + pad)
    if wx1 - wx0 < 16 or wy1 - wy0 < 16:
        return False
    win = src_lab[wy0:wy1, wx0:wx1]
    bdr = np.concatenate([win[0, :], win[-1, :], win[:, 0], win[:, -1]], axis=0)
    bg_lab = np.median(bdr, axis=0)
    fg = (delta_e_cie2000(win, bg_lab) >= 9.0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(fg, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    cx_rel = (bx + 0.5 * bw) - wx0
    cy_rel = (by + 0.5 * bh) - wy0
    for idx, cnt in enumerate(contours):
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        if rw < bw * 1.15 or rh < bh * 1.15:
            continue
        if rw > min(140, int(0.18 * w)) or rh > min(140, int(0.18 * h)):
            continue
        aspect = rw / max(1.0, float(rh))
        if not (0.55 <= aspect <= 1.85):
            continue
        # Must enclose the OCR center and have an internal hole (hierarchy child)
        if rx <= cx_rel <= rx + rw and ry <= cy_rel <= ry + rh and hierarchy[0][idx][2] != -1:
            return True
    return False


def _detect_intrinsic_hint(src_lab: np.ndarray, clean_bbox: Sequence[float], text: str) -> bool:
    """Detect unbacked calligraphy/seals or tiny real-world architectural plaques."""
    h, w = src_lab.shape[:2]
    bx, by, bw, bh = [float(v) for v in clean_bbox[:4]]
    x0, y0 = max(0, int(round(bx))), max(0, int(round(by)))
    x1, y1 = min(w, int(round(bx + bw))), min(h, int(round(by + bh)))
    cw, ch = x1 - x0, y1 - y0
    if cw < 4 or ch < 4:
        return False

    pad = 10
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
    win = src_lab[wy0:wy1, wx0:wx1]
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = False
    ring_pts = win[ring_m]
    if len(ring_pts) < 12:
        return False

    ring_std_L = float(np.std(ring_pts[:, 0]))
    ring_iqr_L = float(np.percentile(ring_pts[:, 0], 85) - np.percentile(ring_pts[:, 0], 15))
    # Tiny < 17px architectural facade plaque inside non-uniform region
    if ch < 17 and (ring_std_L >= 4.5 or ring_iqr_L >= 6.0):
        return True
    # High-texture unbacked photo/scenery plaque where surrounding ring is chaotic photo texture
    if ring_std_L >= 20.0 and ring_iqr_L >= 28.0 and len(text.strip()) <= 5 and ch <= 48:
        # Check if backed by a clean uniform UI pill inside the text box
        crop = src_lab[y0:y1, x0:x1]
        bdr_in = np.concatenate([crop[0, :], crop[-1, :]], axis=0)
        bdr_iqr = float(np.percentile(bdr_in[:, 0], 80) - np.percentile(bdr_in[:, 0], 20))
        if bdr_iqr >= 18.0:
            return True
    return False


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


_ICON_MISREAD_PREFIX_CHARS = frozenset('小盘盒图圆口回田品器目日⊕⊗□■○●')


def clean_ocr_lines(
    src_rgb: np.ndarray,
    raw_ocr_lines: Sequence[dict],
    cache_dir: str | Path | None = None,
    *,
    stripped_bullets_out: list[list[float]] | None = None,
) -> tuple[list[CleanedOCRLine], list[CVAnchor], dict[str, np.ndarray]]:
    """De-overlap same-row OCR lines and use polarity-agnostic CIELAB (`DeltaE >= 8.0` vs local
    background) column-run projection to split glued left vertical accent bars, inline `|` dividers,
    and leading icons into `ocr_split_bar`/`ocr_split_icon` `CVAnchor`s while shrinking
    `CleanedOCRLine.clean_bbox` and producing full-slide glyph stroke `ink_masks`."""
    h, w = src_rgb.shape[:2]
    src_lab = rgb_to_lab(src_rgb)

    work_rows: list[dict] = []
    for idx, raw in enumerate(raw_ocr_lines or []):
        if not isinstance(raw, dict):
            continue
        bb = raw.get('bbox')
        txt = str(raw.get('text') or '').strip()
        if not txt or not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        lid = str(raw.get('id') or f'l{idx:03d}')
        clipped = _clip_box(bb, w, h)
        work_rows.append({
            'id': lid,
            'text': txt,
            'raw_bbox': list(clipped),
            'clean_bbox': list(clipped),
            'score': float(raw.get('score', 1.0)),
        })

    for row in work_rows:
        box = row['clean_bbox']
        punctuation = recover_trailing_punctuation(src_rgb, row['text'], box,
            (peer['raw_bbox'] for peer in work_rows if peer is not row))
        if punctuation is not None:
            mark, ink_right = punctuation
            row['text'] += mark
            box[2] = max(box[2], ink_right - box[0])
    _deoverlap_ocr_rows_lab(src_lab, work_rows)

    split_anchors: list[CVAnchor] = []
    cleaned_out: list[CleanedOCRLine] = []
    ink_masks: dict[str, np.ndarray] = {}
    split_seq = 1

    def _emit_split_anchor(kind: str, cat: str, box: list[float], geom: str) -> None:
        nonlocal split_seq
        prefix = 'c_split_' if cat in ('accent_bar', 'divider_line') else 'v_split_'
        aid = f'{prefix}{split_seq:03d}'
        split_seq += 1
        split_anchors.append(CVAnchor(
            id=aid,
            source_kind=kind,  # type: ignore[arg-type]
            category_hint=cat,  # type: ignore[arg-type]
            source_bbox=_clip_box(box, w, h),
            geometry_hint=geom,
            boundary_de2000=12.0,
        ))

    # Pass A: Split inline vertical `|` / `丨` / `｜` multi-pill lines
    after_pipe_rows: list[dict] = []
    for row in work_rows:
        raw_text = row['text']
        cb = row['clean_bbox']
        if (
            row['score'] >= 0.80
            and '\n' not in raw_text
            and any(ch in raw_text for ch in _PIPE_CHARS)
        ):
            segments = re.split(r'[|丨｜]', raw_text)
            if len(segments) >= 2 and all(len(s.replace(' ', '')) >= 2 for s in segments):
                x0, y0 = max(0, int(round(cb[0]))), max(0, int(round(cb[1])))
                x1, y1 = min(w, int(round(cb[0] + cb[2]))), min(h, int(round(cb[1] + cb[3])))
                cw, ch = x1 - x0, y1 - y0
                if cw >= 24 and ch >= 10:
                    bg_lab = _line_local_bg_lab(src_lab, x0, y0, x1, y1)
                    de_crop = delta_e_cie2000(src_lab[y0:y1, x0:x1], bg_lab)
                    runs = _col_runs_from_mask((de_crop >= 8.0).any(axis=0), merge_gap=0)
                    min_gap = max(4, int(round(0.18 * ch)))
                    max_div_w = max(5, int(round(0.16 * ch)))
                    seps: list[tuple[int, int]] = []
                    for ir in range(1, len(runs) - 1):
                        c_l, c_r = runs[ir]
                        if (c_r - c_l) > max_div_w:
                            continue
                        lg = c_l - runs[ir - 1][1]
                        rg = runs[ir + 1][0] - c_r
                        vcov = float((de_crop[:, c_l:c_r] >= 8.0).any(axis=1).mean())
                        if lg >= min_gap and rg >= min_gap and vcov >= 0.42:
                            seps.append((c_l, c_r))
                    if len(seps) == len(segments) - 1:
                        bounds = [(0, seps[0][0])]
                        for isep in range(len(seps) - 1):
                            bounds.append((seps[isep][1], seps[isep + 1][0]))
                        bounds.append((seps[-1][1], cw))
                        sub_rows: list[dict] = []
                        for idx_s, (seg_t, (rx0, rx1)) in enumerate(zip(segments, bounds), 1):
                            nz = np.nonzero((de_crop[:, rx0:rx1] >= 8.5).any(axis=0))[0]
                            if not seg_t.strip() or len(nz) < 3:
                                sub_rows = []
                                break
                            sx0 = x0 + max(0, rx0 + int(nz[0]) - 1)
                            sx1 = min(w, x0 + rx0 + int(nz[-1]) + 2)
                            sub_rows.append({
                                'id': f"{row['id']}__s{idx_s}",
                                'text': seg_t.strip(),
                                'raw_bbox': list(row['raw_bbox']),
                                'clean_bbox': _clip_box([sx0, y0, max(4, sx1 - sx0), ch], w, h),
                                'score': row['score'],
                            })
                        if sub_rows:
                            for s0, s1 in seps:
                                dy_nz = np.nonzero((de_crop[:, s0:s1] >= 8.0).any(axis=1))[0]
                                sy0 = y0 + (int(dy_nz[0]) if len(dy_nz) else 0)
                                sh_d = int(dy_nz[-1] - dy_nz[0] + 1) if len(dy_nz) else ch
                                _emit_split_anchor(
                                    'ocr_split_bar',
                                    'divider_line',
                                    [x0 + s0, sy0, max(2, s1 - s0), max(8, sh_d)],
                                    'line',
                                )
                            after_pipe_rows.extend(sub_rows)
                            continue
        after_pipe_rows.append(row)

    # Pass B: Column-run projection for glued left accent bars, icon+pipe, and leading icons
    for row in after_pipe_rows:
        lid = row['id']
        new_text = row['text']
        cb = list(row['clean_bbox'])
        x0, y0 = max(0, int(round(cb[0]))), max(0, int(round(cb[1])))
        x1, y1 = min(w, int(round(cb[0] + cb[2]))), min(h, int(round(cb[1] + cb[3])))
        cw, ch = x1 - x0, y1 - y0
        stripped_prefix_flag = False
        sub_right: int | None = None

        if cw >= 10 and ch >= 6:
            bg_lab = _line_local_bg_lab(src_lab, x0, y0, x1, y1)
            crop_lab = src_lab[y0:y1, x0:x1]
            de_map = delta_e_cie2000(crop_lab, bg_lab)
            ink_bin = de_map >= 8.0
            runs = _col_runs_from_mask(ink_bin.any(axis=0), merge_gap=1)

            unmatched_close = sum(new_text.count(c) for c in _CLOSE_BRACKETS) > sum(new_text.count(c) for c in _OPEN_BRACKETS)
            stripped_bullet = False
            while new_text and (new_text[0] in _BULLET_DOTS or (unmatched_close and new_text[0] in _CLOSE_BRACKETS)):
                new_text = new_text[1:].lstrip()
                stripped_bullet = True
                stripped_prefix_flag = True
            while new_text and new_text[-1] in _PIPE_CHARS:
                new_text = new_text[:-1].rstrip()

            # Trailing glued vertical divider bar misread as `'1'/'I'/'l'` or trailing pipe (e.g. `'02 |' -> '021'`)
            if len(new_text) >= 2:
                is_top_num_bar = bool(y0 < int(0.16 * h) and re.fullmatch(r'(?:0[1-9]|[12]\d)[1Il|丨｜]', new_text))
                runs_chk = runs
                if is_top_num_bar and (len(runs_chk) < 2 or (runs_chk[-1][0] - runs_chk[-2][1]) < 3):
                    runs_chk = _col_runs_from_mask(ink_bin.any(axis=0), merge_gap=0)
                if len(runs_chk) >= 2:
                    rw_last = runs_chk[-1][1] - runs_chk[-1][0]
                    gap_last = runs_chk[-1][0] - runs_chk[-2][1]
                    bar_last = ink_bin[:, runs_chk[-1][0]:runs_chk[-1][1]]
                    vcov_last = float(bar_last.any(axis=1).mean())
                    min_gap_last = 1 if is_top_num_bar else 3
                    min_vcov_last = 0.52 if is_top_num_bar else 0.55
                    if (
                        1 <= rw_last <= max(6, round(0.24 * ch))
                        and gap_last >= min_gap_last
                        and vcov_last >= min_vcov_last
                        and (new_text[-1] in _BAR_LEAD_CHARS or row['text'].rstrip()[-1:] in _PIPE_CHARS)
                    ):
                        rest_w_no_last = runs_chk[-2][1] - runs_chk[0][0]
                        is_true_bar_char = row['text'].rstrip()[-1:] in _PIPE_CHARS or is_top_num_bar or (
                            rest_w_no_last <= _estimate_char_em(new_text[:-1]) * (1.20 * ch) + 6.0
                        )
                        if is_true_bar_char and (new_text[-1] in _BAR_LEAD_CHARS):
                            _emit_split_anchor('ocr_split_bar', 'divider_line', [x0 + runs_chk[-1][0], y0, max(2, rw_last), ch], 'line')
                            new_text = new_text[:-1].rstrip()
                            sub_right = runs_chk[-2][1]
                            stripped_prefix_flag = True

            sub_left = 0
            if stripped_bullet and len(runs) >= 2 and (runs[0][1] - runs[0][0]) <= max(12, round(0.75 * ch)) and (runs[1][0] - runs[0][1]) >= 2:
                sub_left = runs[1][0]
                if stripped_bullets_out is not None:
                    stripped_bullets_out.append(_clip_box([x0 + runs[0][0], y0, runs[0][1] - runs[0][0], ch], w, h))
            elif len(runs) >= 3 and len(new_text) >= 4 and new_text[1] in _PIPE_CHARS:
                # Pattern `<icon_char>|<CJK...>` (icon + inline vertical pipe + text)
                rw0 = runs[0][1] - runs[0][0]
                gap01 = runs[1][0] - runs[0][1]
                rw1 = runs[1][1] - runs[1][0]
                gap12 = runs[2][0] - runs[1][1]
                vcov1 = float(ink_bin[:, runs[1][0]:runs[1][1]].any(axis=1).mean())
                if 4 <= rw0 <= max(16, round(1.35 * ch)) and gap01 >= 2 and 1 <= rw1 <= max(6, round(0.22 * ch)) and vcov1 >= 0.55 and gap12 >= 2:
                    ic_ys = np.nonzero(ink_bin[:, runs[0][0]:runs[0][1]].any(axis=1))[0]
                    iy0 = y0 + (int(ic_ys[0]) if len(ic_ys) else 0)
                    ih0 = int(ic_ys[-1] - ic_ys[0] + 1) if len(ic_ys) else ch
                    _emit_split_anchor('ocr_split_icon', 'icon', [x0 + runs[0][0], iy0, rw0, max(6, ih0)], 'rect')
                    _emit_split_anchor('ocr_split_bar', 'divider_line', [x0 + runs[1][0], y0, max(2, rw1), ch], 'line')
                    new_text = new_text[2:].lstrip()
                    sub_left = runs[2][0]
                    stripped_prefix_flag = True
            elif len(runs) >= 2:
                rw0 = runs[0][1] - runs[0][0]
                gap01 = runs[1][0] - runs[0][1]
                bar_sub = ink_bin[:, runs[0][0]:runs[0][1]]
                rest_sub = ink_bin[:, runs[1][0]:]
                vcov0 = float(bar_sub.any(axis=1).mean())
                fill0 = float(bar_sub.mean())

                # Case 1: Glued left vertical accent bar (with or without leading '1'/'I'/'|' misread)
                is_bar = False
                if (
                    2 <= rw0 <= max(16, round(0.32 * ch))
                    and gap01 >= 3
                    and vcov0 >= 0.65
                    and fill0 >= 0.68
                    and int(bar_sub.sum()) >= 8
                    and int(rest_sub.sum()) >= 8
                ):
                    bar_lab_med = np.median(crop_lab[:, runs[0][0]:runs[0][1]][bar_sub], axis=0)
                    rest_de = de_map[:, runs[1][0]:]
                    rest_hi = rest_de >= max(10.0, float(np.percentile(rest_de[rest_sub], 70)))
                    rest_pts = crop_lab[:, runs[1][0]:][rest_hi if int(rest_hi.sum()) >= 6 else rest_sub]
                    rest_lab_med = np.median(rest_pts, axis=0)
                    color_de = float(delta_e_cie2000(bar_lab_med, rest_lab_med))
                    row_widths = bar_sub.sum(axis=1)
                    active_w = row_widths[row_widths > 0]
                    w_std = float(np.std(active_w)) if len(active_w) >= 4 else 99.0
                    if color_de >= 12.0 or (len(new_text) >= 2 and new_text[0] in _BAR_LEAD_CHARS and color_de >= 8.0) or (gap01 >= max(8, round(0.22 * ch)) and w_std <= 1.2):
                        is_bar = True
                        bys = np.nonzero(bar_sub.any(axis=1))[0]
                        by0_b = y0 + (int(bys[0]) if len(bys) else 0)
                        bh_b = int(bys[-1] - bys[0] + 1) if len(bys) else ch
                        _emit_split_anchor('ocr_split_bar', 'accent_bar', [x0 + runs[0][0], by0_b, rw0, max(8, bh_b)], 'roundRect')
                        sub_left = runs[1][0]
                        rem_w_bar = cw - runs[1][0]
                        allow_digit_lead_strip = (
                            len(new_text) >= 3 and new_text[0] == '1' and new_text[1] == '0' and new_text[2].isdigit()
                        ) or (
                            len(new_text) >= 2 and rem_w_bar <= _estimate_char_em(new_text[1:]) * (0.88 * ch) + 4.0
                        )
                        if len(new_text) >= 2 and new_text[0] in _BAR_LEAD_CHARS and (
                            (not new_text[1].isdigit()) or allow_digit_lead_strip
                        ):
                            # Protect real '1. 标题' / 'IP形象' unless bar color contrast is genuinely distinct (color_de >= 12) or leading 10x index
                            if color_de >= 12.0 or (len(new_text) >= 3 and new_text[0] == '1' and new_text[1] == '0' and new_text[2].isdigit()):
                                new_text = new_text[1:].lstrip()
                                stripped_prefix_flag = True

                # Case 2: Glued leading icon before text (either silent bbox bloat OR 1-char icon misread)
                if not is_bar:
                    # Find widest gap in the left 48% of the crop separating an icon-sized cluster from text
                    best_k = -1
                    best_gap_w = 0
                    for k_r in range(min(3, len(runs) - 1)):
                        ic_r = runs[k_r][1] - runs[0][0]
                        g_w = runs[k_r + 1][0] - runs[k_r][1]
                        if 8 <= ic_r <= max(18, round(1.45 * ch)) and g_w >= max(6, round(0.22 * ch)) and runs[k_r][1] <= int(0.55 * cw):
                            if g_w > best_gap_w:
                                best_gap_w = g_w
                                best_k = k_r
                    if best_k >= 0:
                        ic_x0_rel, ic_x1_rel = runs[0][0], runs[best_k][1]
                        txt_x0_rel = runs[best_k + 1][0]
                        ic_m = ink_bin[:, ic_x0_rel:ic_x1_rel]
                        tx_m = ink_bin[:, txt_x0_rel:]
                        if int(ic_m.sum()) >= 10 and int(tx_m.sum()) >= 10:
                            ic_ys = np.nonzero(ic_m.any(axis=1))[0]
                            ic_h = int(ic_ys[-1] - ic_ys[0] + 1)
                            ic_w = ic_x1_rel - ic_x0_rel
                            ic_aspect = ic_w / max(1.0, float(ic_h))
                            ic_lab_med = np.median(crop_lab[:, ic_x0_rel:ic_x1_rel][ic_m], axis=0)
                            tx_lab_med = np.median(crop_lab[:, txt_x0_rel:][tx_m], axis=0)
                            ic_tx_de = float(delta_e_cie2000(ic_lab_med, tx_lab_med))

                            rem_w = cw - txt_x0_rel
                            exp_full_w = _estimate_char_em(new_text) * (0.76 * ch)
                            # Subcase 2a: Detector boxed `[icon + gap + text]` while recognizer only read `text`
                            silent_icon_bloat = (
                                0.45 <= ic_aspect <= 1.85
                                and cw >= exp_full_w * 1.42
                                and rem_w >= exp_full_w * 0.72
                                and not (' ' in new_text[:4])
                                and not (len(new_text) >= 2 and _is_ascii_alnum(new_text[0]))
                            )
                            # Subcase 2b: Recognizer misread icon as 1 non-alnum char + space (exclude valid '图 1', '注 ：')
                            has_space_prefix = (
                                len(new_text) >= 3
                                and new_text[1] == ' '
                                and not new_text[0].isascii()
                                and new_text[2] not in ':：'
                                and not new_text[2].isdigit()
                                and 0.45 <= ic_aspect <= 1.85
                            )
                            ic_box_abs = [float(x0 + ic_x0_rel), float(y0 + int(ic_ys[0])), float(ic_w), float(max(8, ic_h))]
                            has_colored_icon_prefix = (
                                len(new_text) >= 4
                                and not new_text[0].isascii()
                                and 0.45 <= ic_aspect <= 1.85
                                and ic_tx_de >= 15.0
                                and best_gap_w >= max(6, round(0.24 * ch))
                                and rem_w <= _estimate_char_em(new_text[1:]) * (0.76 * ch)
                                and (
                                    new_text[0] in _ICON_MISREAD_PREFIX_CHARS
                                    or _is_enclosed_by_graphic_contour(src_lab, ic_box_abs)
                                )
                            )
                            if silent_icon_bloat or has_space_prefix or has_colored_icon_prefix:
                                _emit_split_anchor(
                                    'ocr_split_icon',
                                    'icon',
                                    [x0 + ic_x0_rel, y0 + int(ic_ys[0]), ic_w, max(8, ic_h)],
                                    'rect',
                                )
                                sub_left = txt_x0_rel
                                if has_space_prefix or has_colored_icon_prefix:
                                    step_idx = 2 if has_space_prefix else 1
                                    new_text = new_text[step_idx:].lstrip()
                                    stripped_prefix_flag = True

            eff_right = sub_right if (sub_right is not None and sub_right > sub_left + 6) else cw
            if (sub_left > 0 or sub_right is not None) and (eff_right - sub_left) >= 6:
                sub_ink = ink_bin[:, sub_left:eff_right]
                xs_rem = np.nonzero(sub_ink.any(axis=0))[0]
                if len(xs_rem) >= 2:
                    nx0 = x0 + sub_left + max(0, int(xs_rem[0]) - 1)
                    nx1 = min(w, x0 + sub_left + int(xs_rem[-1]) + 2)
                    cb = _clip_box([nx0, y0, max(4, nx1 - nx0), ch], w, h)
                else:
                    cb = _clip_box([x0 + sub_left, y0, eff_right - sub_left, ch], w, h)

        if not new_text.strip():
            continue

        # Compute exact full-slide stroke mask for cleaned bbox
        fx0, fy0 = max(0, int(round(cb[0]))), max(0, int(round(cb[1])))
        fx1, fy1 = min(w, int(round(cb[0] + cb[2]))), min(h, int(round(cb[1] + cb[3])))
        full_ink = np.zeros((h, w), dtype=bool)
        if fx1 > fx0 and fy1 > fy0:
            bg_f = _line_local_bg_lab(src_lab, fx0, fy0, fx1, fy1)
            de_f = delta_e_cie2000(src_lab[fy0:fy1, fx0:fx1], bg_f)
            thr = max(8.0, min(14.0, 0.36 * float(np.percentile(de_f, 92)))) if de_f.size else 8.0
            full_ink[fy0:fy1, fx0:fx1] = de_f >= thr

        t_clean = new_text.strip()
        non_cjk_short = (
            1 <= len(t_clean) <= 2
            and not any('\u4e00' <= c <= '\u9fff' for c in t_clean)
            and not t_clean.isdigit()
        )
        suspect_icon = False
        if non_cjk_short:
            if row['score'] < 0.82 or _is_enclosed_by_graphic_contour(src_lab, cb):
                suspect_icon = True

        intrinsic_h = _detect_intrinsic_hint(src_lab, cb, t_clean)
        mask_key = f'ink:{lid}'
        ink_masks[lid] = full_ink
        ink_masks[mask_key] = full_ink

        cleaned_out.append(CleanedOCRLine(
            id=lid,
            text=t_clean,
            raw_bbox=row['raw_bbox'],
            clean_bbox=cb,
            ink_mask_ref=mask_key,
            score=round(float(row['score']), 4),
            intrinsic_hint=intrinsic_h,
            suspect_icon_ocr=suspect_icon,
            stripped_prefix=stripped_prefix_flag,
        ))

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)

    return cleaned_out, split_anchors, ink_masks


# ---------------------------------------------------------------------------
# 5. Multi-Cue CV Anchor Discovery & Fusion (`build_cv_anchor_pack`)
# ---------------------------------------------------------------------------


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

    return candidates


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
        if bde < 4.5 and prop['source_kind'] in ('edge_wall_cc', 'nested_cc') and prop['category_hint'] != 'scenery':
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
