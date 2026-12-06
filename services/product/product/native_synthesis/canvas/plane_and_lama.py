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
            pred = _cc_ns._fit_band_plane_rgb(work, ry, rx, by0, by1, wx0, wx1)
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
        pred = _cc_ns._fit_band_plane_rgb(out, ry, rx, y0, y1, x0, x1)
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
        plane = _cc_ns._fit_band_plane_rgb(patch, ry, rx, 0, y1 - y0, 0, x1 - x0)
        if plane is None:
            continue
        errors = np.abs(patch[ry, rx] - plane[ry, rx]).max(axis=1)
        keep = errors <= np.percentile(errors, 90)
        fitted = _cc_ns._fit_band_plane_rgb(patch, ry[keep], rx[keep], 0, y1 - y0, 0, x1 - x0)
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


__all__ = [name for name in globals() if not name.startswith("__") and name != "_cc_ns"]
