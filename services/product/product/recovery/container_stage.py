"""Hierarchical recovery of cards, ribbons, badges, gradient bars, and structural dividers.

Runs after foreground texts and independent icons/illustrations have been staged
onto source-plate.png. Geometric surfaces (solid or linear-gradient `rect`,
`roundRect`, `ellipse`, `pentagon`, `chevron`) become native PowerPoint shapes
(`SceneGraph.surface.shapes` -> SlideIR `shape` nodes); chamfered frames, curves,
and non-parametric dividers become clean movable transparent PNG layers
(`SceneGraph.asset.objects` -> SlideIR `image` nodes) ordered behind foreground
icons and native text.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..contracts import Shape, intersection
from ..materialize import digest, write
from ..object_contracts import ClosedObject
from ..object_extract import rectangle
from ..parallel_contracts import SceneGraph
from ..parallel_fusion import fuse_incremental_scene
from ..parallel_rebuild import adapt, array_sha
from .native_shapes import (
    _fit_linear_gradient,
    _segment_max_err,
    _split_bar_series_on_baseline,
    _split_two_tone_ribbon,
    discover_bordered_cards,
    estimate_canvas_bg_flat,
    estimate_canvas_field,
    estimate_card_shadow,
    hex_rgb as _hex,
    soft_shadow_halo_mask,
    try_fit_native_shape_v2,
    try_fit_two_tone_ribbon_pair,
    try_fit_two_zone_vertical_card,
)


def _estimate_canvas_bg(plate: np.ndarray) -> tuple[np.ndarray, float]:
    return estimate_canvas_bg_flat(plate)


def _split_protruding_ticks(fg_support: np.ndarray, box: list[int], size: tuple[int, int]) -> list[tuple[str, list[int]]]:
    """Separate a thin 2-4px timeline connector tick touching the side of a tall pill bar."""
    w_img, h_img = size
    bx, by, bw, bh = box
    if bw < 80 or bh < 24:
        kind = 'line' if (bw >= 36 and bh <= 10) or (bh >= 36 and bw <= 10) else 'box'
        return [(kind, box)]
    sub = fg_support[by:by + bh, bx:bx + bw]
    col_counts = sub.sum(axis=0)
    max_probe = min(28, bw // 4)
    thin_limit = max(6, int(0.32 * bh)) if (bw >= 130 and bh >= 52) else 6
    body_limit = max(18, int(0.58 * bh))

    results: list[tuple[str, list[int]]] = []
    left_trim = 0
    if col_counts[0] <= thin_limit:
        for cx in range(4, max_probe):
            if col_counts[cx] >= body_limit and np.all(col_counts[:cx - 1] <= thin_limit):
                left_trim = cx
                break
    right_trim = 0
    if col_counts[-1] <= thin_limit:
        for off in range(4, max_probe):
            cx = bw - 1 - off
            if col_counts[cx] >= body_limit and np.all(col_counts[cx + 2:] <= thin_limit):
                right_trim = off
                break

    if left_trim >= 4:
        tick_slice = sub[:, :max(1, left_trim - 1)]
        yy, xx = np.nonzero(tick_slice)
        if len(xx) > 0:
            ty0 = max(0, int(by + yy.min()) - 2)
            ty1 = min(h_img, max(ty0 + 6, int(by + yy.max()) + 3))
            tx0 = max(0, int(bx + xx.min()))
            tx1 = min(w_img, int(bx + left_trim - 1))
            if tx1 - tx0 >= 6:
                results.append(('tick', [tx0, ty0, tx1 - tx0, ty1 - ty0]))
    if right_trim >= 4:
        tick_slice = sub[:, bw - right_trim + 1:]
        yy, xx = np.nonzero(tick_slice)
        if len(xx) > 0:
            ty0 = max(0, int(by + yy.min()) - 2)
            ty1 = min(h_img, max(ty0 + 6, int(by + yy.max()) + 3))
            tx0 = max(0, int(bx + bw - right_trim + 1))
            tx1 = min(w_img, int(bx + bw - right_trim + 1 + xx.max()) + 1)
            if tx1 - tx0 >= 6:
                results.append(('tick', [tx0, ty0, tx1 - tx0, ty1 - ty0]))

    mx0 = bx + left_trim
    mw = bw - left_trim - right_trim
    if mw >= 48:
        main_sub = fg_support[by:by + bh, mx0:mx0 + mw]
        yy, xx = np.nonzero(main_sub)
        if len(xx) > 0:
            my0 = int(by + yy.min())
            mh = int(yy.max() - yy.min() + 1)
            mx_real = int(mx0 + xx.min())
            mw_real = int(xx.max() - xx.min() + 1)
            results.append(('box', [mx_real, my0, mw_real, mh]))
    return results or [('box', box)]


def _discover_candidates(
    work_plate: np.ndarray,
    canvas_field: np.ndarray,
    scenery_guard: np.ndarray,
    *,
    is_flat_canvas: bool = True,
    bar_series: list | None = None,
) -> list[tuple[str, list[int]]]:
    h_img, w_img = work_plate.shape[:2]
    diff = np.abs(work_plate.astype(np.float32) - canvas_field.astype(np.float32)).max(2)
    diff[scenery_guard] = 0.0
    core = diff > (9.5 if is_flat_canvas else 13.5)
    support = diff > (3.8 if is_flat_canvas else 7.5)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype('uint8'), 8)
    found: list[tuple[str, list[int]]] = []
    seen_boxes: list[list[int]] = []

    def _add(kind: str, b: list[int], *, allow_tighter_shadow_box: bool = False):
        x, y, w, h = b
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            return
        if w * h > 0.68 * (w_img * h_img):
            return
        area_b = float(w * h)
        for sx, sy, sw, sh in seen_boxes:
            if abs(x - sx) <= 5 and abs(y - sy) <= 5 and abs(w - sw) <= 10 and abs(h - sh) <= 10:
                if not (allow_tighter_shadow_box and (sw - w >= 7 or sh - h >= 7)):
                    return
            ov = intersection(b, [sx, sy, sw, sh])
            if ov > 0 and ov / max(1.0, area_b + sw * sh - ov) >= 0.86:
                if not (allow_tighter_shadow_box and (sw - w >= 7 or sh - h >= 7)):
                    return
        seen_boxes.append(b)
        found.append((kind, b))

    def _is_compact_bullet(box: list[int]) -> bool:
        bx, by, bw, bh = box
        if not (5 <= bw <= 16 and 5 <= bh <= 16 and 0.65 <= (bw / float(bh)) <= 1.55):
            return False
        rx0, ry0 = max(0, bx - 2), max(0, by - 2)
        rx1, ry1 = min(w_img, bx + bw + 2), min(h_img, by + bh + 2)
        rm = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
        rm[by - ry0:by - ry0 + bh, bx - rx0:bx - rx0 + bw] = False
        rvals = work_plate[ry0:ry1, rx0:rx1][rm]
        if len(rvals) < 12:
            return False
        smed = np.median(rvals.astype(np.float32), axis=0)
        serr = float(np.percentile(np.abs(rvals.astype(np.float32) - smed).max(1), 80))
        if serr > 12.0:
            return False
        fc = work_plate[by:by + bh, bx:bx + bw].astype(np.float32)
        fg = np.abs(fc - smed).max(2) > 18.0
        ys_f, xs_f = np.nonzero(fg)
        if len(xs_f) < 12:
            return False
        fy0, fy1 = int(ys_f.min()), int(ys_f.max()) + 1
        fx0, fx1 = int(xs_f.min()), int(xs_f.max()) + 1
        fth, ftw = fy1 - fy0, fx1 - fx0
        if ftw < 5 or fth < 5 or not (0.65 <= (ftw / float(fth)) <= 1.55):
            return False
        fg_t = fg[fy0:fy1, fx0:fx1]
        if sum(not bool(fg_t[r_c, c_c]) for r_c in (0, -1) for c_c in (0, -1)) < 3:
            return False
        yy, xx = np.mgrid[:fth, :ftw]
        cy, cx = (fth - 1) / 2.0, (ftw - 1) / 2.0
        ry, rx = max(1.5, fth / 2.0), max(1.5, ftw / 2.0)
        ell_t = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        union = int((fg_t | ell_t).sum())
        inter = int((fg_t & ell_t).sum())
        if union == 0 or (inter / float(union)) < 0.72:
            return False
        fg_px = fc[fg]
        if float(np.percentile(np.abs(fg_px - np.median(fg_px, axis=0)).max(1), 90)) > 18.0:
            return False
        return float(np.linalg.norm(np.median(fg_px, axis=0) - smed)) >= 35.0

    def add_series(parts):
        for kind, bbox in parts:
            _add(kind, bbox)
        if bar_series is not None:
            bar_series.append([tuple(bbox) for kind, bbox in parts if kind == 'box'])

    def _scan_nested_children(parent_box: list[int]):
        sx, sy, sw, sh = parent_box
        if sw < 140 or sh < 24:
            return
        pad_in = 6 if sh >= 80 else 2
        if sh - 2 * pad_in >= 20 and sw - 2 * pad_in >= 40:
            inner_crop = work_plate[sy + pad_in:sy + sh - pad_in, sx + pad_in:sx + sw - pad_in]
            inner_med = np.median(inner_crop.reshape(-1, 3), axis=0)
            inner_field = np.broadcast_to(inner_med.astype(np.float32), inner_crop.shape)
            idiff = np.abs(inner_crop.astype(np.float32) - inner_field).max(2)
            large_parent = (sw >= 600 and sh >= 180) or (sw >= 360 and sh >= 220)
            isup = idiff > (2.6 if large_parent else 4.2)
            icore = idiff > (5.0 if large_parent else 9.5)
            if large_parent:
                for _, sub_box in discover_bordered_cards(inner_crop, np.zeros(inner_crop.shape[:2], bool)):
                    cx, cy, cw, ch = sub_box
                    _add('box', [sx + pad_in + cx, sy + pad_in + cy, cw, ch])
            if sw >= 600 and sh >= 180:
                icard = idiff > 6.5
                nc_card, _, st_card, _ = cv2.connectedComponentsWithStats(icard.astype('uint8'), 8)
                for k_c in range(1, nc_card):
                    cx, cy, cw, ch, carea = [int(v) for v in st_card[k_c]]
                    if cw >= 140 and ch >= 100 and carea >= 800 and (cw * ch) < 0.85 * (sw * sh):
                        _add('box', [sx + pad_in + cx, sy + pad_in + cy, cw, ch], allow_tighter_shadow_box=True)
            in_cnt, ilbl, istats, _ = cv2.connectedComponentsWithStats(isup.astype('uint8'), 8)
            for ic in range(1, in_cnt):
                ix, iy, iw, ih, iarea = [int(v) for v in istats[ic]]
                cbox = [sx + pad_in + ix, sy + pad_in + iy, iw, ih]
                if iarea >= 14 and _is_compact_bullet(cbox):
                    _add('bullet', cbox)
                    continue
                is_short_accent = (2 <= min(iw, ih) <= 14 and 14 <= max(iw, ih) <= 48 and max(iw, ih) >= 1.9 * min(iw, ih) and iarea >= 24)
                if not is_short_accent and (iarea < 80 or max(iw, ih) < 32):
                    continue
                if int(((ilbl == ic) & icore).sum()) < 16:
                    continue
                # Check if this child is a baseline-connected bar series (e.g. column 01 bar chart)
                full_inner_field = np.broadcast_to(inner_med.astype(np.float32), work_plate.shape)
                bar_split = _split_bar_series_on_baseline(work_plate, full_inner_field, cbox)
                if bar_split is not None:
                    add_series(bar_split)
                    continue
                if is_short_accent or (min(iw, ih) <= 8 and max(iw, ih) >= 36):
                    _add('line', cbox)
                elif min(iw, ih) >= 18:
                    for r_kind, r_box in _split_two_tone_ribbon(work_plate, cbox):
                        _add(r_kind, r_box)
        else:
            inner_med = np.median(work_plate[sy:sy + sh, sx:sx + sw].reshape(-1, 3), axis=0)

        # High-contrast flush-corner children (e.g. `01 应用成效` pentagon ribbon at card top-left `(sx+1, sy+1)`)
        flush_crop = work_plate[sy + 2:sy + sh - 2, sx + 1:sx + sw - 1].astype(np.float32) if sh > 8 else work_plate[sy:sy + sh, sx:sx + sw].astype(np.float32)
        f_y0 = sy + 2 if sh > 8 else sy
        f_x0 = sx + 1 if sh > 8 else sx
        fdiff = (inner_med.astype(np.float32).mean() - flush_crop.mean(axis=2))
        fsup = (fdiff > 18.0) & (np.abs(flush_crop - inner_med.astype(np.float32)).max(2) > 22.0)
        fn_cnt, _, fstats, _ = cv2.connectedComponentsWithStats(fsup.astype('uint8'), 8)
        for fc in range(1, fn_cnt):
            fx, fy, fw, fh, farea = [int(v) for v in fstats[fc]]
            if farea >= 350 and fw >= 44 and fh >= 20 and not (fw >= sw - 6 and fh >= sh - 6):
                for r_kind, r_box in _split_two_tone_ribbon(work_plate, [f_x0 + fx, f_y0 + fy, fw, fh]):
                    _add(r_kind, r_box)

        # Also check header band strip at top of card (`y = sy .. sy + min(90, sh//3)`)
        max_hdr = min(92, sh // 2)
        if max_hdr >= 28:
            row_meds = np.median(work_plate[sy:sy + max_hdr, sx + 8:sx + sw - 8].astype(np.float32), axis=1)
            row_step = np.abs(row_meds[2:] - row_meds[:-2]).max(axis=1)
            if len(row_step) > 18:
                s_slice = row_step[16:]
                if len(s_slice) > 0 and float(s_slice.max()) >= 5.0:
                    hdr_h = int(s_slice.argmax()) + 17
                    hdr_med = np.median(row_meds[4:max(6, hdr_h - 3)], axis=0)
                    while (
                        hdr_h < max_hdr
                        and float(np.abs(row_meds[hdr_h] - hdr_med).max())
                        < float(np.abs(row_meds[hdr_h] - inner_med).max())
                    ):
                        hdr_h += 1
                    # Accept header band when right edge matches hdr_med even if a dark-blue ribbon covers left edge,
                    # OR when vertical row-to-row profiles inside a horizontal gradient header are smooth.
                    l_strip = np.median(work_plate[sy + 4:sy + max(6, hdr_h - 3), sx + 2:min(sx + sw, sx + 10)].astype(np.float32), axis=(0, 1))
                    r_strip = np.median(work_plate[sy + 4:sy + max(6, hdr_h - 3), max(sx, sx + sw - 10):sx + sw - 2].astype(np.float32), axis=(0, 1))
                    edges_match = (
                        float(np.abs(r_strip - hdr_med).max()) <= 8.0
                        and float(np.abs(r_strip - inner_med).max()) >= 4.0
                    ) or (
                        float(np.abs(l_strip - hdr_med).max()) <= 8.0
                        and not (
                            float(np.abs(l_strip - inner_med).max()) <= 4.0
                            and float(np.abs(r_strip - inner_med).max()) <= 4.0
                        )
                    )
                    hdr_band_rows = row_meds[4:max(6, hdr_h - 3)]
                    smooth_hdr_vert = (len(hdr_band_rows) < 2) or (float(np.median(np.abs(np.diff(hdr_band_rows, axis=0)))) <= 3.5)
                    col_meds = (
                        np.median(work_plate[sy + 4:sy + max(6, hdr_h - 3), sx + 8:sx + sw - 8].astype(np.float32), axis=0)
                        if sw >= 24 else np.empty((0, 3), dtype=np.float32)
                    )
                    smooth_hdr_col = (len(col_meds) < 3) or (float(np.percentile(np.abs(np.diff(col_meds, axis=0)), 85)) <= 4.0)
                    horiz_grad_match = (
                        smooth_hdr_vert
                        and smooth_hdr_col
                        and max(
                            float(np.abs(l_strip - inner_med).max()),
                            float(np.abs(r_strip - inner_med).max()),
                        ) >= 12.0
                    )
                    if (edges_match or horiz_grad_match) and float(np.abs(hdr_med - inner_med).max()) >= 5.0 and 24 <= hdr_h <= 88:
                        _add('box', [sx, sy, sw, hdr_h])
                        # Check flush ribbon or compact accent divider inside header band (exclude 2px outer border)
                        hy_off = 2 if hdr_h > 10 else 0
                        hdr_crop = work_plate[sy + hy_off:sy + hdr_h - hy_off, sx + 1:sx + sw - 1].astype(np.float32)
                        if hdr_crop.shape[0] >= 12 and hdr_crop.shape[1] >= 24:
                            tb_rows = np.concatenate([hdr_crop[1:4], hdr_crop[-4:-1]], axis=0)
                            raw_x_bg = np.median(tb_rows, axis=0, keepdims=True).astype(np.float32)
                            hdr_x_bg = cv2.blur(raw_x_bg, (21, 1))
                        else:
                            hdr_x_bg = hdr_med.reshape(1, 1, 3).astype(np.float32)
                        r_sup = (
                            (((hdr_med.mean() - hdr_crop.mean(axis=2)) > 18.0) & (np.abs(hdr_crop - hdr_med).max(2) > 22.0))
                            | (np.abs(hdr_crop - hdr_x_bg).max(2) > 20.0)
                        )
                        rn, _, rstats, _ = cv2.connectedComponentsWithStats(r_sup.astype('uint8'), 8)
                        for rcid in range(1, rn):
                            rx_l, ry_l, rw_l, rh_l, rarea = [int(v) for v in rstats[rcid]]
                            is_hdr_accent = (
                                2 <= min(rw_l, rh_l) <= 14
                                and 14 <= max(rw_l, rh_l) <= 96
                                and max(rw_l, rh_l) >= 1.9 * min(rw_l, rh_l)
                                and rarea >= 24
                            )
                            if is_hdr_accent:
                                _add('line', [sx + 1 + rx_l, sy + hy_off + ry_l, rw_l, rh_l])
                            elif rarea >= 400 and rw_l >= 60 and rh_l >= 20:
                                for r_kind, r_box in _split_two_tone_ribbon(
                                    work_plate, [sx + 1 + rx_l, sy + hy_off + ry_l, rw_l, rh_l]
                                ):
                                    _add(r_kind, r_box)

    for cid in range(1, n_lbl):
        bx, by, bw, bh, area = [int(v) for v in stats[cid]]
        if area >= 14 and _is_compact_bullet([bx, by, bw, bh]):
            _add('bullet', [bx, by, bw, bh])
            continue
        is_short_accent = (2 <= min(bw, bh) <= 14 and 14 <= max(bw, bh) <= 48 and max(bw, bh) >= 1.9 * min(bw, bh) and area >= 24)
        if not is_short_accent and (area < 72 or max(bw, bh) < 32):
            continue
        comp_mask = labels == cid
        if int((comp_mask & core).sum()) < 16:
            continue
        if is_short_accent:
            _add('line', [bx, by, bw, bh])
            continue
        bar_split = _split_bar_series_on_baseline(work_plate, canvas_field, [bx, by, bw, bh])
        if bar_split is not None:
            add_series(bar_split)
            continue
        for kind, split_box in _split_protruding_ticks(comp_mask, [bx, by, bw, bh], (w_img, h_img)):
            if kind == 'box':
                for r_kind, r_box in _split_two_tone_ribbon(work_plate, split_box):
                    _add(r_kind, r_box)
            else:
                _add(kind, split_box)
            _scan_nested_children(split_box)

    # Discover border-locked cards after diff>3.8 CCs, allowing tighter frames to replace >=7px shadow halos.
    for kind, card_box in discover_bordered_cards(work_plate, scenery_guard):
        _add(kind, card_box, allow_tighter_shadow_box=True)
        _scan_nested_children(card_box)

    cleaned: list[tuple[str, list[int]]] = []
    for kind, b in found:
        x, y, w, h = b
        if kind == 'box' and (w < 24 or h < 18):
            continue
        if kind in ('line', 'tick') and max(w, h) < 8:
            continue
        cleaned.append((kind, b))

    # Innermost / smallest area first so children peel off cleanly onto their parent
    # fill BEFORE the enclosing parent card is evaluated!
    cleaned.sort(key=lambda item: (item[1][2] * item[1][3], item[1][1], item[1][0]))
    return cleaned


def _ring_parent_bg(
    work_plate: np.ndarray,
    box: list[int],
    pad: int = 5,
) -> tuple[np.ndarray, float] | None:
    """Estimate flat parent backing median RGB and 80th-percentile residual from exterior ring."""
    h_img, w_img = work_plate.shape[:2]
    x, y, w, h = [int(v) for v in box]
    rx0, ry0 = max(0, x - pad), max(0, y - pad)
    rx1, ry1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    ring_mask = np.ones((ry1 - ry0, rx1 - rx0), bool)
    ring_mask[y - ry0:y - ry0 + h, x - rx0:x - rx0 + w] = False
    vals = work_plate[ry0:ry1, rx0:rx1][ring_mask]
    if len(vals) < 16:
        return None
    med0 = np.median(vals, axis=0).astype(np.float32)
    inliers = vals[np.abs(vals.astype(np.float32) - med0).max(1) <= 12.0]
    if len(inliers) < max(12, int(0.45 * len(vals))):
        return None
    parent_bg = np.median(inliers, axis=0).astype(np.float32)
    err = float(np.percentile(np.abs(inliers.astype(np.float32) - parent_bg).max(1), 80))
    return parent_bg, err


def _ring_parent_patch(
    work_plate: np.ndarray,
    canvas_field: np.ndarray,
    box: list[int],
    pad: int = 5,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Estimate smooth parent backing patch `(h, w, 3)` and median RGB from exterior ring."""
    h_img, w_img = work_plate.shape[:2]
    x, y, w, h = box
    rx0, ry0 = max(0, x - pad), max(0, y - pad)
    rx1, ry1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    ring_mask = np.ones((ry1 - ry0, rx1 - rx0), bool)
    ring_mask[y - ry0:y - ry0 + h, x - rx0:x - rx0 + w] = False
    vals = work_plate[ry0:ry1, rx0:rx1][ring_mask]
    if len(vals) < 16:
        return None

    # When `box` is a left row-head cap (50..260 x 40..180) inside a multi-cell row (e.g. P04)
    # or a large white card with soft outer drop-shadow (`pad=5` hits shadow pixels), fall back safely.
    if 50 <= w <= 260 and 40 <= h <= 180:
        tl_m = np.zeros_like(ring_mask)
        if y > ry0:
            tl_m[0:y - ry0, :] = True
        if y + h < ry1:
            tl_m[y - ry0 + h:, :] = True
        if x > rx0:
            tl_m[:, 0:x - rx0] = True
        vals_3s = work_plate[ry0:ry1, rx0:rx1][tl_m]
        if len(vals_3s) >= 24:
            cf_patch = canvas_field[y:y + h, x:x + w]
            cf_3s = canvas_field[ry0:ry1, rx0:rx1][tl_m]
            d3 = np.abs(vals_3s.astype(np.float32) - cf_3s).max(1)
            in3 = d3 <= 8.0
            if int(in3.sum()) >= max(16, int(0.65 * len(vals_3s))):
                err3 = float(np.percentile(d3[in3], 80))
                if err3 <= 6.5:
                    return cf_patch.copy(), np.median(cf_patch.reshape(-1, 3), axis=0), err3

    if w >= 140 and h >= 100:
        ox0, oy0 = max(0, x - 14), max(0, y - 14)
        ox1, oy1 = min(w_img, x + w + 14), min(h_img, y + h + 14)
        ix0_r, iy0_r = max(0, x - 6), max(0, y - 6)
        ix1_r, iy1_r = min(w_img, x + w + 6), min(h_img, y + h + 6)
        out_m = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
        out_m[iy0_r - oy0:iy1_r - oy0, ix0_r - ox0:ix1_r - ox0] = False
        out_vals = work_plate[oy0:oy1, ox0:ox1][out_m].astype(np.float32)
        out_cf = canvas_field[oy0:oy1, ox0:ox1][out_m]
        if len(out_vals) >= 48:
            odiff = np.abs(out_vals - out_cf).max(1)
            oin = odiff <= 8.0
            if int(oin.sum()) >= max(32, int(0.55 * len(out_vals))):
                oerr = float(np.percentile(odiff[oin], 80))
                if oerr <= 6.0:
                    fpatch = canvas_field[y:y + h, x:x + w].copy()
                    return fpatch, np.median(fpatch.reshape(-1, 3), axis=0), oerr

    # Flush-left ribbon inside a card header band: right edge sits inside the clean header fill (distinct from canvas sky).
    # Offset +2px past the right tip to clear 1px anti-aliasing halo on single-tone chevron/homePlate tips.
    if 20 <= h <= 96 and 110 <= w <= 360 and x + w + 2 + pad <= w_img:
        r_in = work_plate[y + 3:max(y + 5, y + h - 3), x + w + 2:x + w + 2 + pad].reshape(-1, 3)
        if len(r_in) >= 12:
            rm_in = np.median(r_in.astype(np.float32), axis=0)
            r_err = float(np.percentile(np.abs(r_in.astype(np.float32) - rm_in).max(1), 80))
            cf_med = np.median(canvas_field[y:y + h, x:x + w].reshape(-1, 3), axis=0)
            box_med = np.median(work_plate[y:y + h, x:x + w].reshape(-1, 3).astype(np.float32), axis=0)
            if (r_err <= 4.5
                    and float(np.abs(rm_in - cf_med).max()) >= 10.0
                    and float(np.abs(box_med - rm_in).max()) >= 22.0):
                return np.broadcast_to(rm_in, (h, w, 3)).copy(), rm_in, r_err

    def _try_strip_or_field() -> tuple[np.ndarray, np.ndarray, float] | None:
        # Flush-left ribbon or cap sitting inside a header band (right edge borders the clean header band)
        if 20 <= h <= 96 and w >= 32 and x + w + 2 + pad <= w_img:
            ry_in0, ry_in1 = y + 3, max(y + 5, y + h - 3)
            r_in = work_plate[ry_in0:ry_in1, x + w + 2:x + w + 2 + pad].reshape(-1, 3)
            if len(r_in) >= 12:
                rm_in = np.median(r_in.astype(np.float32), axis=0)
                r_err = float(np.percentile(np.abs(r_in.astype(np.float32) - rm_in).max(1), 80))
                box_med = np.median(work_plate[y:y + h, x:x + w].reshape(-1, 3).astype(np.float32), axis=0)
                if r_err <= 4.5 and float(np.abs(box_med - rm_in).max()) >= 12.0:
                    return np.broadcast_to(rm_in, (h, w, 3)).copy(), rm_in, r_err
        # Full-width top header band sitting directly above clean card body
        if 24 <= h <= 92 and w >= 160 and y + h + pad <= h_img:
            bx_in0, bx_in1 = x + 8, max(x + 12, x + w - 8)
            b_in = work_plate[y + h:y + h + pad, bx_in0:bx_in1].reshape(-1, 3)
            if len(b_in) >= 32:
                bm_in = np.median(b_in.astype(np.float32), axis=0)
                b_err = float(np.percentile(np.abs(b_in.astype(np.float32) - bm_in).max(1), 80))
                box_med = np.median(work_plate[y:y + h, x:x + w].reshape(-1, 3).astype(np.float32), axis=0)
                if b_err <= 4.5 and float(np.abs(box_med - bm_in).max()) >= 4.5:
                    return np.broadcast_to(bm_in, (h, w, 3)).copy(), bm_in, b_err
        # Check flush-corner child inside a card: right + bottom strips agree on parent card fill
        r_strip = work_plate[y:y + h, min(w_img, x + w):min(w_img, x + w + pad)].reshape(-1, 3)
        b_strip = work_plate[min(h_img, y + h):min(h_img, y + h + pad), x:x + w].reshape(-1, 3)
        if len(r_strip) >= 8 and len(b_strip) >= 8:
            rm = np.median(r_strip.astype(np.float32), axis=0)
            bm = np.median(b_strip.astype(np.float32), axis=0)
            if float(np.abs(rm - bm).max()) <= 6.0:
                comb = np.concatenate([r_strip, b_strip], axis=0).astype(np.float32)
                c_med = np.median(comb, axis=0)
                c_err = float(np.percentile(np.abs(comb - c_med).max(1), 80))
                if c_err <= 6.5:
                    return np.broadcast_to(c_med, (h, w, 3)).copy(), c_med, c_err
        # Check if exterior ring matches canvas_field (e.g. along sky gradient or partial shadow)
        f_ring = canvas_field[ry0:ry1, rx0:rx1][ring_mask]
        f_diff = np.abs(vals.astype(np.float32) - f_ring).max(1)
        f_inliers = f_diff <= 14.0
        if int(f_inliers.sum()) >= max(12, int(0.45 * len(vals))):
            patch = canvas_field[y:y + h, x:x + w].copy()
            return patch, np.median(patch.reshape(-1, 3), axis=0), float(np.percentile(f_diff[f_inliers], 80))
        return None

    med0 = np.median(vals, axis=0).astype(np.float32)
    inliers = vals[np.abs(vals.astype(np.float32) - med0).max(1) <= 12.0]
    if len(inliers) < max(12, int(0.45 * len(vals))):
        return _try_strip_or_field()
    parent_bg = np.median(inliers, axis=0).astype(np.float32)
    err = float(np.percentile(np.abs(inliers.astype(np.float32) - parent_bg).max(1), 80))
    if err > 6.5:
        fb = _try_strip_or_field()
        if fb is not None:
            return fb
    # If parent_bg is very close to canvas_field, use smooth canvas_field patch so gradients stay seamless
    field_patch = canvas_field[y:y + h, x:x + w]
    if float(np.abs(np.median(field_patch.reshape(-1, 3), axis=0) - parent_bg).max()) <= 5.5:
        return field_patch.copy(), parent_bg, min(err, 4.5)
    return np.broadcast_to(parent_bg, (h, w, 3)).copy(), parent_bg, err


def _clamped_rect_mask(bbox, size: tuple[int, int], pad: int = 0) -> np.ndarray:
    w_img, h_img = size
    bx, by, bw, bh = [float(v) for v in bbox]
    x0 = max(0, int(math.floor(bx)) - pad)
    y0 = max(0, int(math.floor(by)) - pad)
    x1 = min(w_img, int(math.ceil(bx + bw)) + pad)
    y1 = min(h_img, int(math.ceil(by + bh)) + pad)
    mask = np.zeros((h_img, w_img), dtype=bool)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def attach_bar_groups(selected, series):
    """Only group complete, detected series whose individual native bars were staged."""
    by_box = {tuple(obj['bbox']): oid for oid, obj in selected.items() if obj.get('kind') == 'surface'
              and obj.get('payload', {}).get('geometry') == 'rect'}
    for boxes in series:
        if len(boxes) >= 3 and all(b in by_box for b in boxes):
            members = [by_box[b] for b in boxes]
            selected[members[0]]['move_members'] = members


def _thin_divider_components(
    crop_u8: np.ndarray,
    bg_med: np.ndarray,
    child_mask: np.ndarray,
    *,
    edge_pad: int = 2,
) -> list[dict]:
    """Identify uniform high-contrast thin horizontal/vertical interior divider rules."""
    h, w = crop_u8.shape[:2]
    anom = (np.abs(crop_u8.astype(float) - bg_med).max(2) > 14.0) & (~child_mask)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(anom.astype('uint8'), 8)
    dividers: list[dict] = []
    for cid in range(1, n_cc):
        bx, by, bw, bh, _ = [int(v) for v in cc_stats[cid]]
        if bx <= edge_pad or by <= edge_pad or (bx + bw) >= (w - edge_pad) or (by + bh) >= (h - edge_pad):
            continue
        short_side, long_side = min(bw, bh), max(bw, bh)
        if not (1 <= short_side <= 5 and long_side >= 20 and long_side >= 6 * max(1, short_side)):
            continue
        comp_m = cc_labels == cid
        comp_px = crop_u8[comp_m].astype(float)
        if len(comp_px) < 8:
            continue
        deltas_d = np.abs(comp_px - bg_med).max(axis=1)
        core_cut = float(np.percentile(deltas_d, 55)) if len(deltas_d) >= 4 else 0.0
        core_px = comp_px[deltas_d >= core_cut] if int((deltas_d >= core_cut).sum()) >= 4 else comp_px
        rgb_med = np.median(core_px, axis=0)
        if float(np.percentile(np.abs(core_px - rgb_med).max(axis=1), 90)) > 22.0:
            continue
        if float(np.abs(rgb_med - bg_med).max()) < 18.0:
            continue
        dividers.append({
            'cid': cid,
            'kind': 'divider',
            'bbox_local': [bx, by, bw, bh],
            'mask_local': comp_m,
            'rgb_med': rgb_med,
        })
    return dividers


def _detect_compact_interior_islands(
    work_plate: np.ndarray,
    crop_cur: np.ndarray,
    box: list[int],
    direct_children_mask_local: np.ndarray,
    graph: SceneGraph,
) -> tuple[np.ndarray, list[dict], np.ndarray] | None:
    """Detect <=96x96 (<=12%) non-text interior icons or text-aligned bullet dots and return cleaned retry plate."""
    x, y, w, h = box
    if w < 80 or h < 40:
        return None
    int_m = direct_children_mask_local[4:h - 4, 4:w - 4]
    int_px = crop_cur[4:h - 4, 4:w - 4]
    if int((~int_m).sum()) < 64:
        return None
    bg_med = np.median(int_px[~int_m].astype(float), axis=0)
    anom = (np.abs(crop_cur.astype(float) - bg_med).max(2) > 14.0) & (~direct_children_mask_local)
    if not anom[3:h - 3, 3:w - 3].any():
        return None

    # Collect committed text line anchors inside this card for strict bullet dot matching
    card_line_anchors: list[tuple[float, float]] = []
    for t in graph.text.texts:
        if t.id not in graph.selected:
            continue
        tb = t.bbox
        if intersection([x, y, w, h], tb) < 0.60 * max(1.0, float(tb[2]) * float(tb[3])):
            continue
        n_ln = max(1, len(t.text.split('\n')))
        lh = float(tb[3]) / float(n_ln)
        for idx_ln in range(n_ln):
            card_line_anchors.append((float(tb[0]), float(tb[1]) + (idx_ln + 0.5) * lh))

    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(anom.astype('uint8'), 8)
    near_child = cv2.dilate(direct_children_mask_local.astype('uint8'), np.ones((4, 4), np.uint8)) > 0
    thin_dividers = {
        d['cid']: d for d in _thin_divider_components(crop_cur, bg_med, direct_children_mask_local)
    }
    islands: list[dict] = []
    union_local = np.zeros((h, w), dtype=bool)
    card_area = float(w * h)
    for cid in range(1, n_cc):
        bx, by, bw, bh, area = [int(v) for v in cc_stats[cid]]
        # Ignore outer border/edge components touching the 2px card frame
        if bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2):
            continue
        if cid in thin_dividers:
            div_info = thin_dividers[cid]
            islands.append({
                'kind': 'divider',
                'bbox_local': div_info['bbox_local'],
                'mask_local': div_info['mask_local'],
                'rgb_med': div_info['rgb_med'],
            })
            union_local |= div_info['mask_local']
            continue
        is_compact_icon = min(bw, bh) >= 14 and max(bw, bh) <= 96 and (bw * bh) <= 0.12 * card_area
        aspect = float(bw) / float(max(1, bh))
        fill_f = float(area) / float(max(1, bw * bh))
        dot_cx_end = float(x + bx + bw)
        dot_cy = float(y + by) + bh * 0.5
        is_aligned_dot = (
            4 <= bw <= 16 and 4 <= bh <= 16
            and 0.50 <= aspect <= 1.85 and fill_f >= 0.48
            and any(abs(dot_cy - lcy) <= 6.0 and -6.0 <= (lx0 - dot_cx_end) <= 44.0 for lx0, lcy in card_line_anchors)
        )
        comp_m = cc_labels == cid
        if not is_compact_icon and not is_aligned_dot:
            if min(bw, bh) <= 4 and area <= 42 and float((comp_m & near_child).sum()) >= 0.45 * float(area):
                continue
            if area >= 16:
                return None
            continue
        if is_aligned_dot:
            dot_px = crop_cur[comp_m].astype(float)
            deltas_d = np.abs(dot_px - bg_med).max(axis=1)
            core_cut = float(np.percentile(deltas_d, 60)) if len(deltas_d) >= 4 else 0.0
            dot_med = np.median(dot_px[deltas_d >= core_cut], axis=0)
            seg_d = _segment_max_err(
                dot_px,
                np.broadcast_to(dot_med, dot_px.shape),
                np.broadcast_to(bg_med, dot_px.shape),
            )
            if float(np.percentile(seg_d, 95)) > 22.0:
                return None
            islands.append({
                'kind': 'dot',
                'bbox_local': [bx, by, bw, bh],
                'mask_local': comp_m,
                'rgb_med': dot_med,
            })
        else:
            islands.append({
                'kind': 'icon',
                'bbox_local': [bx, by, bw, bh],
                'mask_local': comp_m,
            })
        union_local |= comp_m

    if not (1 <= len(islands) <= 24):
        return None
    if float(union_local.sum()) > 0.18 * card_area:
        return None

    clean_erase = cv2.dilate(union_local.astype('uint8'), np.ones((3, 3), np.uint8)) > 0
    clean_erase[:3, :] = False
    clean_erase[h - 3:, :] = False
    clean_erase[:, :3] = False
    clean_erase[:, w - 3:] = False
    clean_erase &= ~direct_children_mask_local
    work_try = work_plate.copy()
    bg_u8 = np.clip(np.rint(bg_med), 0, 255).astype(np.uint8)
    work_try[y:y + h, x:x + w][clean_erase] = bg_u8
    return work_try, islands, bg_med


def _hex_to_rgb(hex_str: str | None) -> np.ndarray | None:
    if not hex_str or len(str(hex_str).strip().lstrip('#')) != 6:
        return None
    s = str(hex_str).strip().lstrip('#')
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=float)


def _apply_isomorphic_sibling_consistency(
    *,
    graph: SceneGraph,
    baseline: Path,
    candidates: list[tuple[str, list[int]]],
    work_plate: np.ndarray,
    canvas_field: np.ndarray,
    canvas_hex: str,
    size: tuple[int, int],
    unresolved_guard: np.ndarray,
    already_claimed: np.ndarray,
    surface_claimed_mask: np.ndarray,
    existing_proofs: dict[str, dict],
    backed_by_surface: dict[str, np.ndarray],
    used_ids: set[str],
    staged_new_ids: list[str],
    s_seq: int,
    output: Path,
    refresh_fn,
    skip_box_fn=None,
) -> tuple[SceneGraph, int]:
    """Unify geometry/radius across isomorphic row/column sibling cards and rescue missed siblings."""
    eligible = [
        s for s in graph.surface.shapes
        if s.geometry in ('rect', 'roundRect', 'homePlate')
        and s.bbox[2] >= 40.0 and s.bbox[3] >= 20.0
    ]
    if len(eligible) < 2:
        return graph, s_seq

    used_in_cluster: set[str] = set()
    clusters: list[tuple[str, list[Shape]]] = []
    for axis in ('row', 'col'):
        for seed in eligible:
            if seed.id in used_in_cluster:
                continue
            sx, sy, sw, sh = [float(v) for v in seed.bbox]
            group = [seed]
            for other in eligible:
                if other.id == seed.id or other.id in used_in_cluster:
                    continue
                ox, oy, ow, oh = [float(v) for v in other.bbox]
                if axis == 'row':
                    same_band = abs(sy - oy) <= 6.0 and abs(sh - oh) <= 6.0
                    sim_dim = abs(sw - ow) <= max(16.0, 0.15 * max(sw, ow))
                else:
                    same_band = abs(sx - ox) <= 6.0 and abs(sw - ow) <= 6.0
                    sim_dim = abs(sh - oh) <= max(16.0, 0.15 * max(sh, oh))
                if same_band and sim_dim and other.geometry in ('rect', 'roundRect'):
                    group.append(other)
            if len(group) >= 2:
                clusters.append((axis, group))
                used_in_cluster.update(g.id for g in group)

    w_img, h_img = size
    for axis, group in clusters:
        geoms = [g.geometry for g in group]
        target_geom = 'roundRect' if geoms.count('roundRect') * 2 >= len(geoms) else geoms[0]
        radii = [float(g.corner_radius_px) for g in group if g.geometry == 'roundRect' and g.corner_radius_px is not None]
        target_r = round(float(np.median(radii)), 1) if (target_geom == 'roundRect' and radii) else None
        xs = [float(g.bbox[0]) for g in group]
        ys = [float(g.bbox[1]) for g in group]
        ws = [float(g.bbox[2]) for g in group]
        hs = [float(g.bbox[3]) for g in group]
        med_x, med_y = float(round(float(np.median(xs)))), float(round(float(np.median(ys))))
        med_w, med_h = float(round(float(np.median(ws)))), float(round(float(np.median(hs))))

        for g in group:
            live_g = next((s for s in graph.surface.shapes if s.id == g.id), g)
            live_g.geometry = target_geom
            if target_geom == 'roundRect' and target_r is not None:
                live_g.corner_radius_px = target_r
            elif target_geom == 'rect':
                live_g.corner_radius_px = None
            if axis == 'row':
                if max(abs(y0 - med_y) for y0 in ys) <= 4.0:
                    live_g.bbox[1] = med_y
                if max(abs(h0 - med_h) for h0 in hs) <= 4.0:
                    live_g.bbox[3] = med_h
            else:
                if max(abs(x0 - med_x) for x0 in xs) <= 4.0:
                    live_g.bbox[0] = med_x
                if max(abs(w0 - med_w) for w0 in ws) <= 4.0:
                    live_g.bbox[2] = med_w
            if live_g is not g:
                g.geometry = live_g.geometry
                g.corner_radius_px = live_g.corner_radius_px
                g.bbox = list(live_g.bbox)
            if live_g.id in graph.selected and graph.selected[live_g.id].get('kind') == 'surface':
                graph.selected[live_g.id]['bbox'] = list(live_g.bbox)
                graph.selected[live_g.id]['payload'] = live_g.model_dump()

        # Rescue missed box candidates aligning along the same sibling row/col template
        tmpl = group[0]
        if any(
            s.id != tmpl.id
            and (s.bbox[2] * s.bbox[3]) >= 0.35 * (tmpl.bbox[2] * tmpl.bbox[3])
            and intersection(tmpl.bbox, s.bbox) >= 0.88 * max(1.0, s.bbox[2] * s.bbox[3])
            for s in graph.surface.shapes
        ):
            continue
        tmpl_rgb = _hex_to_rgb(tmpl.fill)
        if tmpl_rgb is None and tmpl.fill_gradient is None:
            continue
        for ck, raw_box in candidates:
            if ck != 'box':
                continue
            kx, ky, kw, kh = [int(v) for v in raw_box]
            kx = max(0, min(w_img - 2, kx))
            ky = max(0, min(h_img - 2, ky))
            kw = max(2, min(w_img - kx, kw))
            kh = max(2, min(h_img - ky, kh))
            if kw < 40 or kh < 20:
                continue
            if skip_box_fn is not None and skip_box_fn([kx, ky, kw, kh]):
                continue
            if axis == 'row':
                if abs(ky - med_y) > 8.0 or abs(kh - med_h) > 8.0 or abs(kw - med_w) > max(18.0, 0.15 * med_w):
                    continue
            else:
                if abs(kx - med_x) > 8.0 or abs(kw - med_w) > 8.0 or abs(kh - med_h) > max(18.0, 0.15 * med_h):
                    continue
            if any(intersection([kx, ky, kw, kh], g.bbox) >= 0.25 * float(kw * kh) for g in graph.surface.shapes):
                continue
            if surface_claimed_mask[ky:ky + kh, kx:kx + kw].mean() >= 0.20:
                continue
            if (rectangle([kx, ky, kw, kh], size) & unresolved_guard).any():
                continue
            ring_res = _ring_parent_patch(work_plate, canvas_field, [kx, ky, kw, kh], pad=5)
            if ring_res is None or ring_res[2] > 7.5:
                continue
            parent_patch_k, _, _ = ring_res
            uncl = ~already_claimed[ky:ky + kh, kx:kx + kw]
            if int(uncl.sum()) < 48:
                continue
            if tmpl.fill_gradient is not None:
                g_res = _fit_linear_gradient(work_plate[ky:ky + kh, kx:kx + kw], uncl, 16.5)
                if g_res is None:
                    continue
                pred_f, _, fitted_grad = g_res
                pred_k = np.clip(np.rint(pred_f), 0, 255).astype(np.uint8)
                fill_hex_k = _hex(np.median(pred_f[uncl], axis=0))
                fill_grad_k = fitted_grad or tmpl.fill_gradient
            else:
                k_px = work_plate[ky:ky + kh, kx:kx + kw][uncl].astype(float)
                match_frac = float((np.abs(k_px - tmpl_rgb).max(axis=1) <= 24.0).mean())
                if match_frac < 0.45:
                    continue
                fill_hex_k = tmpl.fill
                fill_grad_k = None
                pred_k = np.broadcast_to(np.clip(np.rint(tmpl_rgb), 0, 255).astype(np.uint8), (kh, kw, 3)).copy()
            while f's-{s_seq:03d}' in used_ids:
                s_seq += 1
            sid = f's-{s_seq:03d}'
            s_seq += 1
            sb_x = float(kx) if axis == 'row' else med_x
            sb_y = med_y if axis == 'row' else float(ky)
            sb_w = float(kw) if axis == 'row' else med_w
            sb_h = med_h if axis == 'row' else float(kh)
            new_shp = Shape(
                id=sid,
                bbox=[sb_x, sb_y, sb_w, sb_h],
                z=1,
                geometry=target_geom,
                fill=fill_hex_k,
                fill_opacity=tmpl.fill_opacity,
                line_color=tmpl.line_color,
                line_width_pt=tmpl.line_width_pt,
                line_opacity=tmpl.line_opacity,
                corner_radius_px=target_r,
                fill_gradient=fill_grad_k,
                adj_px=tmpl.adj_px,
            )
            fused_try = fuse_incremental_scene(
                baseline,
                base_graph=graph,
                added_shapes=[new_shp],
                background_hex=canvas_hex,
            )
            if fused_try.ownership.get(sid) != 'RESOLVED':
                continue
            erase_loc_k = np.abs(work_plate[ky:ky + kh, kx:kx + kw].astype(float) - parent_patch_k).max(2) > 4.0
            full_erase_k = np.zeros((h_img, w_img), bool)
            full_erase_k[ky:ky + kh, kx:kx + kw] = erase_loc_k
            s_mask_k = full_erase_k & ~already_claimed
            if int(s_mask_k.sum()) < 16:
                continue
            pre_k_crop = work_plate[ky:ky + kh, kx:kx + kw].copy()
            p_u8_k = np.clip(np.rint(parent_patch_k), 0, 255).astype(np.uint8)
            work_plate[ky:ky + kh, kx:kx + kw][erase_loc_k] = p_u8_k[erase_loc_k]
            already_claimed |= s_mask_k
            surface_claimed_mask |= s_mask_k
            used_ids.add(sid)
            graph = fused_try
            refresh_fn(graph, [kx, ky, kw, kh], erase_loc_k, pred_k, {sid}, pre_erase_crop=pre_k_crop)
            proof_k = output / f'{sid}-owner.npz'
            np.savez_compressed(proof_k, mask=s_mask_k, restore_bbox=[kx, ky, kw, kh], backing_patch=p_u8_k)
            existing_proofs[sid] = {'mask': s_mask_k, 'restore_bbox': [kx, ky, kw, kh], 'backing_patch': p_u8_k.astype(float)}
            backed_by_surface[sid] = np.zeros((kh, kw), dtype=bool)
            rec_k = {
                'id': sid, 'kind': 'surface', 'bbox': list(new_shp.bbox), 'restore_bbox': [kx, ky, kw, kh],
                'payload': new_shp.model_dump(), 'method': 'container-surface-v2-sibling-template/1',
                'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                'complete_owner_scope': True, 'mask_sha256': array_sha(s_mask_k.astype('uint8')),
                'owner_evidence': {'file': proof_k.name, 'sha256': digest(proof_k), 'method': 'source-sampled-parent-backing/1'},
            }
            graph.transactions.append(rec_k)
            graph.selected[sid] = rec_k
            staged_new_ids.append(sid)

    # 2x2 / cross-axis template completion for sibling cards sharing (w, h, fill)
    live_eligible = [
        s for s in graph.surface.shapes
        if s.geometry in ('rect', 'roundRect') and s.bbox[2] >= 60.0 and s.bbox[3] >= 36.0
    ]
    for s1_idx, s1 in enumerate(live_eligible):
        if any(
            s.id != s1.id
            and (s.bbox[2] * s.bbox[3]) >= 0.35 * (s1.bbox[2] * s1.bbox[3])
            and intersection(s1.bbox, s.bbox) >= 0.88 * max(1.0, s.bbox[2] * s.bbox[3])
            for s in graph.surface.shapes
        ):
            continue
        rgb1 = _hex_to_rgb(s1.fill)
        if rgb1 is None and s1.fill_gradient is None:
            continue
        x1, y1, w1, h1 = [float(v) for v in s1.bbox]
        for s2 in live_eligible[s1_idx + 1:]:
            rgb2 = _hex_to_rgb(s2.fill)
            if (s1.fill_gradient is None) != (s2.fill_gradient is None):
                continue
            if rgb1 is not None and rgb2 is not None and float(np.abs(rgb1 - rgb2).max()) > 18.0:
                continue
            x2, y2, w2, h2 = [float(v) for v in s2.bbox]
            if abs(w1 - w2) > max(16.0, 0.12 * max(w1, w2)) or abs(h1 - h2) > max(16.0, 0.12 * max(h1, h2)):
                continue
            target_slots = [(x1, y2), (x2, y1)] if (abs(x1 - x2) > 20.0 and abs(y1 - y2) > 20.0) else []
            for tx_s, ty_s in target_slots:
                med_w_g, med_h_g = round(0.5 * (w1 + w2), 1), round(0.5 * (h1 + h2), 1)
                for ck, raw_box in candidates:
                    if ck != 'box':
                        continue
                    kx, ky, kw, kh = [int(v) for v in raw_box]
                    kx = max(0, min(w_img - 2, kx))
                    ky = max(0, min(h_img - 2, ky))
                    kw = max(2, min(w_img - kx, kw))
                    kh = max(2, min(h_img - ky, kh))
                    if skip_box_fn is not None and skip_box_fn([kx, ky, kw, kh]):
                        continue
                    if abs(kx - tx_s) > 12.0 or abs(ky - ty_s) > 12.0:
                        continue
                    if abs(kw - med_w_g) > max(18.0, 0.15 * med_w_g) or abs(kh - med_h_g) > max(18.0, 0.15 * med_h_g):
                        continue
                    if any(intersection([kx, ky, kw, kh], g.bbox) >= 0.25 * float(kw * kh) for g in graph.surface.shapes):
                        continue
                    if surface_claimed_mask[ky:ky + kh, kx:kx + kw].mean() >= 0.20:
                        continue
                    if (rectangle([kx, ky, kw, kh], size) & unresolved_guard).any():
                        continue
                    ring_res = _ring_parent_patch(work_plate, canvas_field, [kx, ky, kw, kh], pad=5)
                    if ring_res is None or ring_res[2] > 7.5:
                        continue
                    parent_patch_k, _, _ = ring_res
                    uncl = ~already_claimed[ky:ky + kh, kx:kx + kw]
                    if int(uncl.sum()) < 48:
                        continue
                    if s1.fill_gradient is not None:
                        g_res = _fit_linear_gradient(work_plate[ky:ky + kh, kx:kx + kw], uncl, 16.5)
                        if g_res is None:
                            continue
                        pred_f, _, fitted_grad = g_res
                        pred_k = np.clip(np.rint(pred_f), 0, 255).astype(np.uint8)
                        fill_hex_k = _hex(np.median(pred_f[uncl], axis=0))
                        fill_grad_k = fitted_grad or s1.fill_gradient
                    else:
                        k_px = work_plate[ky:ky + kh, kx:kx + kw][uncl].astype(float)
                        if float((np.abs(k_px - rgb1).max(axis=1) <= 24.0).mean()) < 0.45:
                            continue
                        fill_hex_k = s1.fill
                        fill_grad_k = None
                        pred_k = np.broadcast_to(np.clip(np.rint(rgb1), 0, 255).astype(np.uint8), (kh, kw, 3)).copy()
                    while f's-{s_seq:03d}' in used_ids:
                        s_seq += 1
                    sid = f's-{s_seq:03d}'
                    s_seq += 1
                    tgt_geom = 'roundRect' if (s1.geometry == 'roundRect' or s2.geometry == 'roundRect') else 'rect'
                    radii_g = [float(r) for r in (s1.corner_radius_px, s2.corner_radius_px) if r is not None]
                    tgt_r = round(float(np.median(radii_g)), 1) if (tgt_geom == 'roundRect' and radii_g) else None
                    new_shp = Shape(
                        id=sid, bbox=[float(kx), float(ky), float(med_w_g), float(med_h_g)], z=1,
                        geometry=tgt_geom, fill=fill_hex_k, fill_opacity=s1.fill_opacity,
                        line_color=s1.line_color, line_width_pt=s1.line_width_pt,
                        line_opacity=s1.line_opacity, corner_radius_px=tgt_r,
                        fill_gradient=fill_grad_k,
                    )
                    fused_try = fuse_incremental_scene(baseline, base_graph=graph, added_shapes=[new_shp], background_hex=canvas_hex)
                    if fused_try.ownership.get(sid) != 'RESOLVED':
                        continue
                    erase_loc_k = np.abs(work_plate[ky:ky + kh, kx:kx + kw].astype(float) - parent_patch_k).max(2) > 4.0
                    full_erase_k = np.zeros((h_img, w_img), bool)
                    full_erase_k[ky:ky + kh, kx:kx + kw] = erase_loc_k
                    s_mask_k = full_erase_k & ~already_claimed
                    if int(s_mask_k.sum()) < 16:
                        continue
                    pre_k_crop = work_plate[ky:ky + kh, kx:kx + kw].copy()
                    p_u8_k = np.clip(np.rint(parent_patch_k), 0, 255).astype(np.uint8)
                    work_plate[ky:ky + kh, kx:kx + kw][erase_loc_k] = p_u8_k[erase_loc_k]
                    already_claimed |= s_mask_k
                    surface_claimed_mask |= s_mask_k
                    used_ids.add(sid)
                    graph = fused_try
                    refresh_fn(graph, [kx, ky, kw, kh], erase_loc_k, pred_k, {sid}, pre_erase_crop=pre_k_crop)
                    proof_k = output / f'{sid}-owner.npz'
                    np.savez_compressed(proof_k, mask=s_mask_k, restore_bbox=[kx, ky, kw, kh], backing_patch=p_u8_k)
                    existing_proofs[sid] = {'mask': s_mask_k, 'restore_bbox': [kx, ky, kw, kh], 'backing_patch': p_u8_k.astype(float)}
                    backed_by_surface[sid] = np.zeros((kh, kw), dtype=bool)
                    rec_k = {
                        'id': sid, 'kind': 'surface', 'bbox': list(new_shp.bbox), 'restore_bbox': [kx, ky, kw, kh],
                        'payload': new_shp.model_dump(), 'method': 'container-surface-v2-grid-template/1',
                        'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                        'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                        'complete_owner_scope': True, 'mask_sha256': array_sha(s_mask_k.astype('uint8')),
                        'owner_evidence': {'file': proof_k.name, 'sha256': digest(proof_k), 'method': 'source-sampled-parent-backing/1'},
                    }
                    graph.transactions.append(rec_k)
                    graph.selected[sid] = rec_k
                    staged_new_ids.append(sid)
    return graph, s_seq


def attach_card_groups(
    selected: dict,
    image_size: tuple[int, int],
    unresolved_guard: np.ndarray | None = None,
) -> None:
    """Safely group eligible leaf cards with strictly contained committed children into `<p:grpSp>`."""
    w_img, h_img = image_size
    page_area = float(max(1, w_img * h_img))

    def _obj_bbox(rec: dict) -> list[float] | None:
        box = rec.get('bbox') or rec.get('restore_bbox') or (rec.get('payload') or {}).get('bbox')
        if isinstance(box, (list, tuple)) and len(box) == 4 and box[2] > 0 and box[3] > 0:
            return [float(v) for v in box]
        return None

    # Refresh non-bar card groups on post-crop re-runs while preserving bar-series / manual groups.
    for oid, obj in list(selected.items()):
        if obj.get('card_move_group'):
            obj.pop('move_members', None)
            obj.pop('card_move_group', None)

    already_grouped: set[str] = {
        mid for obj in selected.values() for mid in (obj.get('move_members') or [])
    }

    cand_cards: list[tuple[float, str, list[float]]] = []
    surface_cards: list[tuple[str, list[float]]] = []
    for oid, obj in selected.items():
        if obj.get('kind') != 'surface':
            continue
        bbox = _obj_bbox(obj)
        if bbox is None:
            continue
        geom = (obj.get('payload') or {}).get('geometry')
        if geom not in ('roundRect', 'rect', 'chevron', 'pentagon', 'homePlate', 'snip1Rect', 'round2SameRect', 'round2DiagRect', 'custom'):
            continue
        _, _, bw, bh = bbox
        if bw >= 80.0 and bh >= 28.0:
            surface_cards.append((oid, bbox))
        if oid in already_grouped:
            continue
        area = bw * bh
        if bw >= 84.0 and bh >= 32.0 and min(bw, bh) >= 28.0 and 0.005 * page_area <= area <= 0.24 * page_area:
            cand_cards.append((area, oid, bbox))

    def _is_multi_card_wrapper(oid: str, sb: list[float]) -> bool:
        sw, sh = sb[2], sb[3]
        inner = []
        for sub_id, sub_b in surface_cards:
            if sub_id == oid:
                continue
            sub_area = sub_b[2] * sub_b[3]
            if intersection(sub_b, sb) >= 0.85 * sub_area:
                inner.append(sub_b)
        if not inner:
            return False
        if len(inner) == 1:
            ib = inner[0]
            return not (ib[2] >= 0.80 * sw and ib[3] <= 0.52 * sh)
        if len(inner) == 2:
            b1, b2 = inner[0], inner[1]
            same_band = abs(b1[1] - b2[1]) <= 6.0 and abs(b1[3] - b2[3]) <= 6.0
            combined_w = b1[2] + b2[2] <= 1.04 * sw
            max_h = max(b1[3], b2[3]) <= 0.52 * sh
            return not (same_band and combined_w and max_h)
        return True

    # Process larger eligible leaf cards before any inner header band so 2-zone cards stay single groups.
    cand_cards.sort(key=lambda item: (-item[0], item[2][1], item[2][0]))
    for s_area, oid, sb in cand_cards:
        if oid in already_grouped:
            continue
        if _is_multi_card_wrapper(oid, sb):
            continue
        if unresolved_guard is not None and (_clamped_rect_mask(sb, image_size, pad=0) & unresolved_guard).any():
            continue

        contained: list[str] = []
        has_crosser = False
        for other_id, other_obj in selected.items():
            if other_id == oid:
                continue
            ob = _obj_bbox(other_obj)
            if ob is None:
                continue
            o_area = ob[2] * ob[3]
            ov = intersection(ob, sb)
            if ov <= 0.0:
                continue
            if ov >= 0.80 * o_area:
                if other_id in already_grouped:
                    if other_obj.get('kind') == 'surface':
                        # Unwrap nested single child group inside an eligible outer card (e.g. two-zone card)
                        grp_host = next(
                            (g for g in selected.values() if other_id in (g.get('move_members') or [])),
                            None,
                        )
                        if grp_host is not None:
                            for old_mid in list(grp_host.get('move_members') or []):
                                already_grouped.discard(old_mid)
                                if old_mid not in contained and old_mid != oid:
                                    contained.append(old_mid)
                            grp_host.pop('move_members', None)
                            grp_host.pop('card_move_group', None)
                            continue
                    has_crosser = True
                    break
                contained.append(other_id)
            elif o_area < 1.15 * s_area and ov > 0.04 * min(o_area, s_area):
                has_crosser = True
                break

        if has_crosser or not contained:
            continue
        if not any(selected[cid].get('kind') in ('text', 'asset') for cid in contained):
            continue
        members = [oid, *contained]
        selected[oid]['move_members'] = members
        selected[oid]['card_move_group'] = True
        already_grouped.update(members)


def stage_containers_and_surfaces(
    baseline_directory: Path | str,
    output_directory: Path | str,
    *,
    skip_ids: set[str] | None = None,
    skip_boxes: list[list[float]] | None = None,
    logo_ids: set[str] | None = None,
    wanted_ids: set[str] | None = None,
) -> tuple[Path, list[str]]:
    """Discover and stage native shapes (`s-*`) and structural frame/curve/line assets (`a-c*`)."""
    from reconstruction import extract_rgba

    skip = skip_ids or set()
    _skip_rects = [list(map(float, b)) for b in (skip_boxes or ()) if isinstance(b, (list, tuple)) and len(b) == 4]

    def _matches_skip_box(b) -> bool:
        if not _skip_rects or not b or len(b) != 4:
            return False
        bx, by, bw, bh = [float(v) for v in b]
        ba = max(1.0, bw * bh)
        for sb in _skip_rects:
            sa = max(1.0, sb[2] * sb[3])
            ov = intersection([bx, by, bw, bh], sb)
            if ov > 0 and (ov / max(1.0, ba + sa - ov)) >= 0.72:
                return True
        return False
    logos = logo_ids or set()
    baseline = Path(baseline_directory).resolve()
    output = Path(output_directory).resolve()
    graph = SceneGraph.model_validate_json((baseline / 'scene.json').read_text('utf8'))
    if digest(baseline / 'source.png') != graph.source_sha256:
        raise ValueError('container stage source binding mismatch')
    rb = graph.raster_backing or {}
    plate_in = (baseline / rb.get('path', 'source-plate.png')).resolve()
    if not plate_in.is_file() or digest(plate_in) != rb.get('sha256'):
        raise ValueError('container stage source-plate binding mismatch')

    work_plate = np.array(Image.open(plate_in).convert('RGB'))
    h_img, w_img = work_plate.shape[:2]
    size = (w_img, h_img)

    # Load existing owner masks and build guard for unresolved/unstaged text & brand logos
    existing_proofs: dict[str, dict] = {}
    already_claimed = np.zeros((h_img, w_img), bool)
    upper_overlay_claimed = np.zeros((h_img, w_img), bool)
    surface_only_claimed = np.zeros((h_img, w_img), bool)
    higher_asset_vis = np.zeros((h_img, w_img), bool)
    higher_crop_vis = np.zeros((h_img, w_img), bool)
    for oid, rec in graph.selected.items():
        ref = rec.get('owner_evidence')
        if ref:
            pfile = (baseline / ref['file']).resolve()
            if digest(pfile) != ref['sha256']:
                raise ValueError('existing owner proof hash mismatch')
            with np.load(pfile, allow_pickle=False) as d:
                m = d['mask'].astype(bool)
                existing_proofs[oid] = {
                    'mask': m,
                    'restore_bbox': [int(v) for v in d['restore_bbox']],
                    'backing_patch': d['backing_patch'].astype(float),
                }
                already_claimed |= m
                if rec.get('kind') == 'text' or (
                    rec.get('kind') == 'asset'
                    and not rec.get('container_layer')
                    and not rec.get('region_crop')
                ):
                    upper_overlay_claimed |= m
                else:
                    surface_only_claimed |= m
        if rec.get('kind') == 'asset' and rec.get('asset_reference'):
            aref = rec['asset_reference']
            ax, ay, aw, ah = [round(v) for v in aref['bbox']]
            apng = np.array(Image.open(baseline / aref['path']).convert('RGBA'))
            if rec.get('region_crop'):
                higher_crop_vis[ay:ay + ah, ax:ax + aw] |= apng[..., 3] > 8
            else:
                higher_asset_vis[ay:ay + ah, ax:ax + aw] |= apng[..., 3] > 8
        elif rec.get('foreground_shape') and oid in existing_proofs:
            higher_asset_vis |= existing_proofs[oid]['mask']

    # Text guard: NEVER erase or cover uncommitted text!
    # Exempt uncommitted/OCR items strictly enclosed inside an already-committed MOVABLE `region_crop`
    # (e.g., an embedded dashboard/UI mockup already extracted cleanly as an editable `image` object).
    movable_crop_boxes = [
        [float(v) for v in (rec.get('restore_bbox') or rec.get('bbox'))]
        for rec in graph.selected.values()
        if rec.get('region_crop') and rec.get('complete_owner_scope') and (rec.get('restore_bbox') or rec.get('bbox'))
    ]

    def _in_movable_crop(box) -> bool:
        area_b = max(1.0, float(box[2]) * float(box[3]))
        return any(intersection(box, cb) >= 0.85 * area_b for cb in movable_crop_boxes)

    # (Draft LayerD asset proposals are NOT blindly rect-blocked here so ribbons/badges/bars
    # can convert to native shapes; pixel-level anomaly checks in `try_fit_native_shape_v2`
    # protect any unmodeled icon/photo pixels.)
    unresolved_guard = np.zeros((h_img, w_img), bool)
    for t in graph.text.texts:
        if t.id not in graph.selected and not _in_movable_crop(t.bbox):
            unresolved_guard |= _clamped_rect_mask(t.bbox, size, pad=4)
    for a in graph.asset.objects:
        if a.id not in graph.selected and (a.id in logos or a.kind == 'logo' or a.text_policy == 'intrinsic_label'):
            unresolved_guard |= _clamped_rect_mask(a.bbox, size, pad=4)

    stripped_boxes_list: list[list[int]] = []
    ocr_guard_file = baseline / 'runtime-ocr-protection.json'
    if ocr_guard_file.is_file():
        ocr_guard = json.loads(ocr_guard_file.read_text('utf8'))
        if ocr_guard.get('source_sha256') and ocr_guard['source_sha256'] != graph.source_sha256:
            raise ValueError('runtime OCR protection source binding mismatch')
        for sbbox in ocr_guard.get('stripped_bullet_boxes', []):
            if isinstance(sbbox, (list, tuple)) and len(sbbox) == 4:
                stripped_boxes_list.append([
                    max(0, int(round(sbbox[0]))), max(0, int(round(sbbox[1]))),
                    max(2, int(round(sbbox[2]))), max(2, int(round(sbbox[3]))),
                ])
        owners_by_ocr: dict[str, list[str]] = {}
        for tid, rec in graph.selected.items():
            if rec.get('kind') == 'text':
                for lid in graph.text.members.get(tid, []):
                    owners_by_ocr.setdefault(lid, []).append(tid)
        for line in ocr_guard.get('lines', []):
            lid = line.get('id')
            lbox = line.get('bbox')
            if not lbox or len(lbox) != 4:
                continue
            owners = owners_by_ocr.get(lid, [])
            if not owners:
                if not _in_movable_crop(lbox):
                    unresolved_guard |= _clamped_rect_mask(lbox, size, pad=3)
            else:
                owner_boxes = [
                    existing_proofs.get(tid, {}).get('restore_bbox')
                    or graph.selected[tid].get('restore_bbox')
                    or graph.selected[tid].get('bbox')
                    for tid in owners
                ]
                l_area = max(1.0, float(lbox[2]) * float(lbox[3]))
                covered = sum(intersection(lbox, rb_box) for rb_box in owner_boxes if rb_box)
                if covered < 0.85 * l_area:
                    line_mask = _clamped_rect_mask(lbox, size, pad=3)
                    owner_union = np.zeros((h_img, w_img), bool)
                    for rb_box in owner_boxes:
                        if rb_box:
                            owner_union |= _clamped_rect_mask(rb_box, size, pad=1)
                    unresolved_guard |= (line_mask & ~owner_union)

    canvas_field, canvas_hex, scenery_guard, is_flat_canvas = estimate_canvas_field(
        work_plate, excluded_mask=(already_claimed | unresolved_guard)
    )
    unresolved_guard |= scenery_guard

    bar_series = []
    candidates = _discover_candidates(
        work_plate, canvas_field, scenery_guard, is_flat_canvas=is_flat_canvas, bar_series=bar_series
    )
    def _snap_ps_box_to_edges(box: list[int], max_search: int = 56) -> list[int]:
        ex0, ey0, ew0, eh0 = box
        if ew0 < 40 or eh0 < 24:
            return box
        in_x0 = ex0 + max(6, ew0 // 5)
        in_x1 = max(in_x0 + 4, ex0 + ew0 - max(6, ew0 // 5))
        in_y0 = ey0 + max(4, eh0 // 4)
        in_y1 = max(in_y0 + 4, ey0 + eh0 - max(4, eh0 // 4))
        sub_c = work_plate[in_y0:in_y1, in_x0:in_x1]
        sub_m = ~already_claimed[in_y0:in_y1, in_x0:in_x1]
        in_med = (
            np.median(sub_c[sub_m].astype(np.float32), axis=0)
            if sub_m.any() else np.median(sub_c.reshape(-1, 3).astype(np.float32), axis=0)
        )

        def _scan_edge(cur_pos: int, step: int, axis: str, span_a: int, span_b: int, max_lim: int) -> int:
            if span_b <= span_a + 12:
                return cur_pos
            best_pos = cur_pos
            start = cur_pos - step * min(10, max(2, (ew0 if axis == 'x' else eh0) // 10))
            end = max(0, cur_pos + step * max_search) if step < 0 else min(max_lim - 1, cur_pos + step * max_search)
            pos = start
            seen_inside = False
            while (pos >= end if step < 0 else pos <= end):
                if axis == 'x':
                    line_px = work_plate[span_a:span_b, pos].astype(np.float32)
                    line_cf = canvas_field[span_a:span_b, pos].astype(np.float32)
                    uncl_l = (~already_claimed[span_a:span_b, pos]) & (~unresolved_guard[span_a:span_b, pos])
                else:
                    line_px = work_plate[pos, span_a:span_b].astype(np.float32)
                    line_cf = canvas_field[pos, span_a:span_b].astype(np.float32)
                    uncl_l = (~already_claimed[pos, span_a:span_b]) & (~unresolved_guard[pos, span_a:span_b])
                if int(uncl_l.sum()) >= 8:
                    med_p = np.median(line_px[uncl_l], axis=0)
                    med_c = np.median(line_cf[uncl_l], axis=0)
                    d_cf = float(np.abs(med_p - med_c).max())
                    d_in = float(np.abs(med_p - in_med).max())
                    if d_cf > 2.5 or d_in <= 14.0:
                        seen_inside = True
                        best_pos = pos
                    elif seen_inside and d_cf <= 2.5 and d_in >= 3.0:
                        return pos - step
                pos += step
            if not seen_inside:
                dim0 = ew0 if axis == 'x' else eh0
                in_lim = max(0, cur_pos - step * min(max_search, max(12, dim0 // 2))) if step > 0 else min(max_lim - 1, cur_pos - step * min(max_search, max(12, dim0 // 2)))
                in_pos = start - step
                while (in_pos >= in_lim if step > 0 else in_pos <= in_lim):
                    if axis == 'x':
                        line_px = work_plate[span_a:span_b, in_pos].astype(np.float32)
                        line_cf = canvas_field[span_a:span_b, in_pos].astype(np.float32)
                        uncl_l = (~already_claimed[span_a:span_b, in_pos]) & (~unresolved_guard[span_a:span_b, in_pos])
                    else:
                        line_px = work_plate[in_pos, span_a:span_b].astype(np.float32)
                        line_cf = canvas_field[in_pos, span_a:span_b].astype(np.float32)
                        uncl_l = (~already_claimed[in_pos, span_a:span_b]) & (~unresolved_guard[in_pos, span_a:span_b])
                    if int(uncl_l.sum()) >= 8:
                        med_p = np.median(line_px[uncl_l], axis=0)
                        med_c = np.median(line_cf[uncl_l], axis=0)
                        if float(np.abs(med_p - med_c).max()) > 2.5 or float(np.abs(med_p - in_med).max()) <= 14.0:
                            return in_pos
                    in_pos -= step
            return best_pos

        sx0 = _scan_edge(ex0, -1, 'x', ey0 + eh0 // 6, ey0 + eh0 - eh0 // 6, w_img)
        sx1 = _scan_edge(ex0 + ew0 - 1, 1, 'x', ey0 + eh0 // 6, ey0 + eh0 - eh0 // 6, w_img) + 1
        sy0 = _scan_edge(ey0, -1, 'y', sx0 + (sx1 - sx0) // 6, sx1 - (sx1 - sx0) // 6, h_img)
        sy1 = _scan_edge(ey0 + eh0 - 1, 1, 'y', sx0 + (sx1 - sx0) // 6, sx1 - (sx1 - sx0) // 6, h_img) + 1
        if sx1 - sx0 >= 32 and sy1 - sy0 >= 20 and (sx1 - sx0) * (sy1 - sy0) <= int(0.68 * w_img * h_img):
            cand_rect = rectangle([sx0, sy0, sx1 - sx0, sy1 - sy0], size)
            if (cand_rect & unresolved_guard).any() and sy1 > int(0.84 * h_img):
                guard_rows = np.flatnonzero(unresolved_guard[sy0:sy1, sx0:sx1].any(axis=1))
                if len(guard_rows) > 0 and int(guard_rows[0]) >= 36:
                    sy1_trim = sy0 + int(guard_rows[0])
                    if not (rectangle([sx0, sy0, sx1 - sx0, sy1_trim - sy0], size) & unresolved_guard).any():
                        return [sx0, sy0, sx1 - sx0, sy1_trim - sy0]
            if not (cand_rect & unresolved_guard).any():
                return [sx0, sy0, sx1 - sx0, sy1 - sy0]
        return box

    for ps_cand in (baseline / 'page-structure.json', baseline.parent / 'page-structure.json'):
        if ps_cand.is_file():
            try:
                ps_data = json.loads(ps_cand.read_text('utf8'))
                existing_boxes = [list(b) for _, b in candidates]
                added_ps = False
                for el in ps_data.get('elements', []):
                    if el.get('category') not in ('card_shape', 'ribbon_shape', 'badge_shape'):
                        continue
                    rb = el.get('bbox')
                    if not rb or len(rb) != 4:
                        continue
                    ex = max(0, int(round(rb[0])))
                    ey = max(0, int(round(rb[1])))
                    ew = min(w_img - ex, int(round(rb[2])))
                    eh = min(h_img - ey, int(round(rb[3])))
                    if ew < 24 or eh < 18 or ew * eh > 0.68 * w_img * h_img:
                        continue
                    ex, ey, ew, eh = _snap_ps_box_to_edges([ex, ey, ew, eh], max_search=56)
                    if ey + eh > int(0.84 * h_img) and (rectangle([ex, ey, ew, eh], size) & scenery_guard).any():
                        g_rows = np.flatnonzero(scenery_guard[ey:ey + eh, ex:ex + ew].any(axis=1))
                        if len(g_rows) > 0 and int(g_rows[0]) >= 28:
                            eh_safe = int(g_rows[0])
                        else:
                            eh_safe = eh
                    else:
                        eh_safe = eh
                    dup = any(
                        (abs(ex - sx) <= 5 and abs(ey - sy) <= 5 and abs(ew - sw) <= 10 and abs(eh - sh) <= 10)
                        or (intersection([ex, ey, ew, eh], [sx, sy, sw, sh]) / max(1.0, float(ew * eh + sw * sh) - intersection([ex, ey, ew, eh], [sx, sy, sw, sh])) >= 0.86)
                        for sx, sy, sw, sh in existing_boxes
                    )
                    if not dup:
                        cbox = [ex, ey, ew, eh]
                        candidates.append(('box', cbox))
                        existing_boxes.append(cbox)
                        added_ps = True
                    # If PageStructure card_shape is a multi-card container band (e.g. P06 1560x240 row), extract sub-cards inside
                    if ew >= 900 and 120 <= eh <= 360:
                        in_pad_w = 4
                        ic_inner = work_plate[ey + in_pad_w:ey + eh - in_pad_w, ex + in_pad_w:ex + ew - in_pad_w]
                        im_sub = np.median(ic_inner.reshape(-1, 3), axis=0)
                        wx0, wy0 = max(0, ex - 4), max(0, ey - 8)
                        wx1, wy1 = min(w_img, ex + ew + 4), min(h_img, ey + eh + 6)
                        ic_wide = work_plate[wy0:wy1, wx0:wx1]
                        for scan_arr, ox_w, oy_w, diff_thr, min_sw, min_sh in (
                            (ic_inner, ex + in_pad_w, ey + in_pad_w, 4.5, 140, 90),
                            (ic_wide, wx0, wy0, 16.0, 120, 80),
                        ):
                            idiff_w = np.abs(scan_arr.astype(np.float32) - im_sub.astype(np.float32)).max(2) > diff_thr
                            nc_w, _, st_w, _ = cv2.connectedComponentsWithStats(idiff_w.astype('uint8'), 8)
                            for k_w in range(1, nc_w):
                                sx_w, sy_w, sw_w, sh_w, sa_w = [int(v) for v in st_w[k_w]]
                                if sw_w >= min_sw and sh_w >= min_sh and sa_w >= 800 and (sw_w * sh_w) < 0.72 * (ew * eh):
                                    sb_w = [ox_w + sx_w, oy_w + sy_w, sw_w, sh_w]
                                    if not any(intersection(sb_w, b) / max(1.0, sw_w * sh_w + b[2] * b[3] - intersection(sb_w, b)) >= 0.86 for b in existing_boxes):
                                        candidates.append(('box', sb_w))
                                        existing_boxes.append(sb_w)
                                        added_ps = True
                    # Scan PageStructure card_shape top band for solid or horizontal-gradient headers (including right-side fade)
                    max_hdr = min(92, eh_safe // 2)
                    if ew >= 140 and eh_safe >= 100 and max_hdr >= 28:
                        in_pad = 6
                        inner_sub = work_plate[ey + in_pad:ey + eh_safe - in_pad, ex + in_pad:ex + ew - in_pad]
                        inner_unc = ~already_claimed[ey + in_pad:ey + eh_safe - in_pad, ex + in_pad:ex + ew - in_pad]
                        inner_med_ps = (
                            np.median(inner_sub[inner_unc].reshape(-1, 3), axis=0)
                            if inner_unc.any() else np.median(inner_sub.reshape(-1, 3), axis=0)
                        )
                        band_sub = work_plate[ey:ey + max_hdr, ex + 8:ex + ew - 8].astype(np.float32)
                        band_unc = ~already_claimed[ey:ey + max_hdr, ex + 8:ex + ew - 8]
                        r_meds = np.array([
                            np.median(band_sub[ri][band_unc[ri]], axis=0) if band_unc[ri].any() else np.median(band_sub[ri], axis=0)
                            for ri in range(max_hdr)
                        ], dtype=np.float32)
                        r_step = np.abs(r_meds[2:] - r_meds[:-2]).max(axis=1)
                        if len(r_step) > 18 and float(r_step[16:].max()) >= 5.0:
                            hh = int(r_step[16:].argmax()) + 17
                            hm = np.median(r_meds[4:max(6, hh - 3)], axis=0)
                            while hh < max_hdr and float(np.abs(r_meds[hh] - hm).max()) < float(np.abs(r_meds[hh] - inner_med_ps).max()):
                                hh += 1
                            if 24 <= hh <= 88:
                                h_win = work_plate[ey + 4:ey + max(6, hh - 3), ex + 8:ex + ew - 8].astype(np.float32)
                                h_unc = ~already_claimed[ey + 4:ey + max(6, hh - 3), ex + 8:ex + ew - 8]
                                ls = np.median(work_plate[ey + 4:ey + max(6, hh - 3), ex + 2:min(ex + ew, ex + 10)].astype(np.float32), axis=(0, 1))
                                rs = np.median(work_plate[ey + 4:ey + max(6, hh - 3), max(ex, ex + ew - 10):ex + ew - 2].astype(np.float32), axis=(0, 1))
                                hb_rows = r_meds[4:max(6, hh - 3)]
                                sm_v = len(hb_rows) < 2 or float(np.median(np.abs(np.diff(hb_rows, axis=0)))) <= 3.5
                                # Fit robust 1D horizontal ramp over right 72% of columns (tolerating left-side icon)
                                cw_h = h_win.shape[1]
                                x_skip = min(cw_h // 3, max(0, int(0.24 * cw_h)))
                                col_pts = []
                                col_vals = []
                                for ci_h in range(x_skip, cw_h):
                                    if h_unc[:, ci_h].any():
                                        col_pts.append(ci_h)
                                        col_vals.append(np.median(h_win[:, ci_h][h_unc[:, ci_h]], axis=0))
                                sm_c = False
                                if len(col_pts) >= 12:
                                    xs_r = np.asarray(col_pts, dtype=np.float32)
                                    ys_r = np.asarray(col_vals, dtype=np.float32)
                                    A_r = np.stack([np.ones_like(xs_r), xs_r], axis=1)
                                    beta_r = np.linalg.lstsq(A_r, ys_r, rcond=None)[0]
                                    err_r = np.abs(A_r @ beta_r - ys_r).max(1)
                                    sm_c = float(np.percentile(err_r, 80)) <= 6.5
                                max_side_diff = max(float(np.abs(ls - inner_med_ps).max()), float(np.abs(rs - inner_med_ps).max()))
                                if sm_v and sm_c and (max_side_diff >= 10.0 or float(np.abs(hm - inner_med_ps).max()) >= 10.0) and float(np.abs(hm - inner_med_ps).max()) >= 5.0:
                                    hbox = [ex, ey, ew, hh]
                                    if not any(intersection(hbox, b) / max(1.0, ew * hh + b[2] * b[3] - intersection(hbox, b)) >= 0.86 for b in existing_boxes):
                                        candidates.append(('box', hbox))
                                        existing_boxes.append(hbox)
                                        added_ps = True
                for sbbox in ps_data.get('stripped_bullet_boxes', []):
                    if isinstance(sbbox, (list, tuple)) and len(sbbox) == 4:
                        bx_s = [max(0, int(round(sbbox[0]))), max(0, int(round(sbbox[1]))), max(2, int(round(sbbox[2]))), max(2, int(round(sbbox[3])))]
                        stripped_boxes_list.append(bx_s)
                        if not any(intersection(bx_s, b) >= 0.65 * max(1, bx_s[2] * bx_s[3]) for b in existing_boxes):
                            candidates.append(('bullet', bx_s))
                            existing_boxes.append(bx_s)
                            added_ps = True
                if added_ps:
                    candidates.sort(key=lambda item: (item[1][2] * item[1][3], item[1][1], item[1][0]))
            except Exception:
                pass
            break
    if stripped_boxes_list:
        existing_all = [list(b) for _, b in candidates]
        added_sb = False
        for bx_s in stripped_boxes_list:
            if not any(intersection(bx_s, b) >= 0.65 * max(1, bx_s[2] * bx_s[3]) for b in existing_all):
                candidates.append(('bullet', bx_s))
                existing_all.append(bx_s)
                added_sb = True
        if added_sb:
            candidates.sort(key=lambda item: (item[1][2] * item[1][3], item[1][1], item[1][0]))
    has_unfolded_left_text = any(
        t.id in graph.selected and t.align == 'left' and not t.spans and not getattr(t, 'bullet_char', None)
        for t in graph.text.texts
    )
    if not candidates and not has_unfolded_left_text:
        return baseline / 'slideir.json', []

    shutil.copytree(baseline, output)
    graph.surface.background = canvas_hex

    backed_by_surface: dict[str, np.ndarray] = {}
    for oid, pinfo in existing_proofs.items():
        rx, ry, rw, rh = pinfo['restore_bbox']
        if graph.selected.get(oid, {}).get('kind') == 'text':
            backed_by_surface[oid] = (
                higher_asset_vis[ry:ry + rh, rx:rx + rw] | higher_crop_vis[ry:ry + rh, rx:rx + rw]
            ).copy()
        else:
            backed_by_surface[oid] = np.zeros((rh, rw), dtype=bool)

    def _render_shape_surface_u8(
        pred_fill_f: np.ndarray,
        parent_u8: np.ndarray,
        *,
        ext_corner_mask: np.ndarray | None = None,
        line_hex: str | None = None,
        line_width_pt: float = 0.0,
    ) -> np.ndarray:
        out_u8 = np.clip(np.rint(pred_fill_f), 0, 255).astype(np.uint8)
        sh_l, sw_l = out_u8.shape[:2]
        if line_width_pt and line_width_pt > 0.0 and line_hex and sh_l >= 4 and sw_l >= 4:
            l_rgb = _hex_to_rgb(line_hex)
            if l_rgb is not None:
                l_u8 = np.clip(np.rint(l_rgb), 0, 255).astype(np.uint8)
                bw_px = max(1, min(2, int(round(float(line_width_pt) * 96.0 / 72.0))))
                ring_m = np.zeros((sh_l, sw_l), dtype=bool)
                if ext_corner_mask is not None and ext_corner_mask.shape == (sh_l, sw_l):
                    inside = ~ext_corner_mask
                    eroded = cv2.erode(
                        inside.astype(np.uint8),
                        np.ones((2 * bw_px + 1, 2 * bw_px + 1), np.uint8),
                        borderType=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ) > 0
                    ring_m = inside & (~eroded)
                else:
                    ring_m[:bw_px, :] = True
                    ring_m[-bw_px:, :] = True
                    ring_m[:, :bw_px] = True
                    ring_m[:, -bw_px:] = True
                out_u8[ring_m] = l_u8
        if ext_corner_mask is not None and ext_corner_mask.shape == (sh_l, sw_l) and parent_u8.shape[:2] == (sh_l, sw_l):
            out_u8[ext_corner_mask] = parent_u8[ext_corner_mask]
        return out_u8

    def _refresh_overlying_backing_patches(
        target_graph: SceneGraph,
        surface_box: list[int],
        rendered_mask_local: np.ndarray,
        pred_fill_u8: np.ndarray,
        new_sids: set[str],
        pre_erase_crop: np.ndarray | None = None,
    ) -> None:
        """Keep overlying objects' owner_evidence backing_patch in sync with newly staged native surfaces."""
        sx, sy, sw, sh = surface_box
        s_area = sw * sh
        for oid, pinfo in existing_proofs.items():
            if oid in new_sids or oid not in target_graph.selected:
                continue
            rec = target_graph.selected[oid]
            ref = rec.get('owner_evidence')
            if not ref or not ref.get('file'):
                continue
            rx, ry, rw, rh = pinfo['restore_bbox']
            if rec.get('kind') == 'surface' and (rw * rh) >= s_area:
                continue
            ox0, oy0 = max(sx, rx), max(sy, ry)
            ox1, oy1 = min(sx + sw, rx + rw), min(sy + sh, ry + rh)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            sl_s = (slice(oy0 - sy, oy1 - sy), slice(ox0 - sx, ox1 - sx))
            sl_r = (slice(oy0 - ry, oy1 - ry), slice(ox0 - rx, ox1 - rx))
            sl_g = (slice(oy0, oy1), slice(ox0, ox1))
            already_backed = backed_by_surface.get(oid)
            if already_backed is None or already_backed.shape != (rh, rw):
                already_backed = np.zeros((rh, rw), dtype=bool)
                backed_by_surface[oid] = already_backed
            cand_mask = pinfo['mask'][sl_g] & rendered_mask_local[sl_s] & (~already_backed[sl_r])
            if not cand_mask.any():
                continue
            old_bp = pinfo['backing_patch']
            if pre_erase_crop is not None and pre_erase_crop.shape[:2] == (sh, sw):
                src_diff = np.abs(pred_fill_u8[sl_s].astype(float) - pre_erase_crop[sl_s].astype(float)).max(axis=2)
                bp_diff = np.abs(pred_fill_u8[sl_s].astype(float) - old_bp[sl_r]).max(axis=2)
                upd = cand_mask & (bp_diff <= 36.0) & ((src_diff <= 32.0) | (bp_diff <= 28.0))
            else:
                color_diff = np.abs(pred_fill_u8[sl_s].astype(float) - old_bp[sl_r]).max(axis=2)
                upd = cand_mask & (color_diff <= 28.0)
            if not upd.any():
                continue
            new_bp_u8 = np.clip(np.rint(old_bp), 0, 255).astype(np.uint8)
            sub_bp = new_bp_u8[sl_r]
            sub_bp[upd] = pred_fill_u8[sl_s][upd]
            new_bp_u8[sl_r] = sub_bp
            already_backed[sl_r] |= upd
            out_proof = output / ref['file']
            np.savez_compressed(
                out_proof,
                mask=pinfo['mask'],
                restore_bbox=pinfo['restore_bbox'],
                backing_patch=new_bp_u8,
            )
            new_sha = digest(out_proof)
            ref['sha256'] = new_sha
            for tx in target_graph.transactions:
                if tx.get('id') == oid and isinstance(tx.get('owner_evidence'), dict) and tx['owner_evidence'].get('file') == ref['file']:
                    tx['owner_evidence']['sha256'] = new_sha
            pinfo['backing_patch'] = new_bp_u8.astype(float)

    used_ids = {x.id for x in [*graph.text.texts, *graph.asset.objects, *graph.surface.shapes]} | set(graph.selected)
    claimed_child_ids: set[str] = set()
    staged_new_ids: list[str] = []
    surface_claimed_mask = np.zeros((h_img, w_img), bool)
    container_asset_mask = np.zeros((h_img, w_img), bool)
    s_seq = sum(1 for k in used_ids if k.startswith('s-')) + 1
    c_seq = sum(1 for k in used_ids if k.startswith('a-c')) + 1
    bullet_claimed_mask = np.zeros((h_img, w_img), dtype=bool)

    def _fold_aligned_bullet_dots_into_texts(
        target_graph: SceneGraph,
        existing_proofs_map: dict[str, dict],
        out_dir: Path,
    ) -> tuple[list[str], set[str]]:
        dot_shapes = [
            s for s in target_graph.surface.shapes
            if s.geometry == 'ellipse'
            and 4.0 <= float(s.bbox[2]) <= 15.0 and 4.0 <= float(s.bbox[3]) <= 15.0
            and 0.50 <= float(s.bbox[2]) / max(1.0, float(s.bbox[3])) <= 1.85
            and s.id in target_graph.selected
            and s.id in existing_proofs_map
        ]
        used_sids: set[str] = set()
        used_plate_boxes: list[list[float]] = []
        src_rgb = np.array(Image.open(baseline / 'source.png').convert('RGB'))

        def _stripped_dots_near_text(tx: float, ty: float, th: float) -> list[dict]:
            if not stripped_boxes_list:
                return []
            found_s: list[dict] = []
            for sbx, sby, sbw, sbh in stripped_boxes_list:
                indent_s = tx - float(sbx)
                if not (3.0 <= indent_s <= 44.0) or float(sbx + sbw) > tx + 2.0:
                    continue
                if sby + sbh < int(math.floor(ty)) - 4 or sby > int(math.ceil(ty + th)) + 4:
                    continue
                sbox_f = [float(sbx), float(sby), float(sbw), float(sbh)]
                if any(intersection(sbox_f, pb) > 0.0 for pb in used_plate_boxes):
                    continue
                if any(intersection(sbox_f, [float(v) for v in ds.bbox]) > 0.0 for ds in dot_shapes):
                    continue
                sx0_i, sy0_i = max(0, sbx), max(0, sby)
                sx1_i, sy1_i = min(w_img, sbx + sbw), min(h_img, sby + sbh)
                if sx1_i - sx0_i < 2 or sy1_i - sy0_i < 2:
                    continue
                bx0, by0 = max(0, sx0_i - 4), max(0, sy0_i - 4)
                bx1, by1 = min(w_img, sx1_i + 4), min(h_img, sy1_i + 4)
                ring_m = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
                ring_m[sy0_i - by0:sy1_i - by0, sx0_i - bx0:sx1_i - bx0] = False
                ring_m &= (~already_claimed[by0:by1, bx0:bx1]) & (~unresolved_guard[by0:by1, bx0:bx1])
                if int(ring_m.sum()) < 8:
                    continue
                ring_px = work_plate[by0:by1, bx0:bx1][ring_m].astype(float)
                bg_dot = np.median(ring_px, axis=0)
                if float(np.percentile(np.abs(ring_px - bg_dot).max(axis=1), 90)) > 20.0:
                    continue
                src_sub = src_rgb[sy0_i:sy1_i, sx0_i:sx1_i].astype(float)
                fg_src = np.abs(src_sub - bg_dot).max(2) > 20.0
                if int(fg_src.sum()) < 4:
                    continue
                dot_rgb = np.median(src_sub[fg_src], axis=0)
                if float(np.abs(dot_rgb - bg_dot).max()) < 22.0:
                    continue
                dil_local = cv2.dilate(fg_src.astype('uint8'), np.ones((3, 3), np.uint8)) > 0
                full_m = np.zeros((h_img, w_img), dtype=bool)
                full_m[sy0_i:sy1_i, sx0_i:sx1_i] = dil_local
                full_m &= (~already_claimed) & (~unresolved_guard)
                if int(full_m.sum()) >= 4:
                    ys_m, xs_m = np.where(full_m)
                    rx0, ry0 = int(xs_m.min()), int(ys_m.min())
                    rx1, ry1 = int(xs_m.max()) + 1, int(ys_m.max()) + 1
                    bg_u8 = np.clip(np.rint(bg_dot), 0, 255).astype(np.uint8)
                    found_s.append({
                        'kind': 'plate',
                        'id': None,
                        'bbox': sbox_f,
                        'restore_bbox': [rx0, ry0, rx1 - rx0, ry1 - ry0],
                        'mask': full_m,
                        'backing_patch': np.broadcast_to(bg_u8, (ry1 - ry0, rx1 - rx0, 3)).copy(),
                        'rgb': dot_rgb,
                        'hex': _hex(dot_rgb),
                    })
                else:
                    found_s.append({
                        'kind': 'plate',
                        'id': None,
                        'bbox': sbox_f,
                        'restore_bbox': None,
                        'mask': None,
                        'backing_patch': None,
                        'rgb': dot_rgb,
                        'hex': _hex(dot_rgb),
                    })
            return found_s

        def _plate_dots_near_text(tx: float, ty: float, th: float) -> list[dict]:
            sx0 = max(0, int(math.floor(tx)) - 44)
            sx1 = max(sx0 + 1, min(w_img, int(math.ceil(tx)) - 1))
            sy0 = max(0, int(math.floor(ty)) - 4)
            sy1 = max(sy0 + 1, min(h_img, int(math.ceil(ty + th)) + 4))
            sw_s, sh_s = sx1 - sx0, sy1 - sy0
            if sw_s < 8 or sh_s < 8:
                return []
            uncl_s = (~already_claimed[sy0:sy1, sx0:sx1]) & (~unresolved_guard[sy0:sy1, sx0:sx1])
            if int(uncl_s.sum()) < 24:
                return []
            strip_px = work_plate[sy0:sy1, sx0:sx1].astype(float)
            bg_strip = np.median(strip_px[uncl_s], axis=0)
            fg_s = (np.abs(strip_px - bg_strip).max(axis=2) > 22.0) & uncl_s
            n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(fg_s.astype('uint8'), 8)
            found: list[dict] = []
            for cid_cc in range(1, n_cc):
                cx, cy, cw, ch, carea = [int(v) for v in st_cc[cid_cc]]
                if carea < 6 or not (3 <= cw <= 13 and 3 <= ch <= 13):
                    continue
                if cx == 0 or cy == 0 or (cx + cw) >= sw_s or (cy + ch) >= sh_s:
                    continue
                ar = float(cw) / float(max(1, ch))
                if not (0.50 <= ar <= 1.85) or (float(carea) / float(max(1, cw * ch))) < 0.42:
                    continue
                gx, gy = sx0 + cx, sy0 + cy
                if any(intersection([gx, gy, cw, ch], pb) > 0.0 for pb in used_plate_boxes):
                    continue
                if any(intersection([gx, gy, cw, ch], [float(v) for v in ds.bbox]) > 0.0 for ds in dot_shapes):
                    continue
                bx0, by0 = max(0, gx - 4), max(0, gy - 4)
                bx1, by1 = min(w_img, gx + cw + 4), min(h_img, gy + ch + 4)
                ring_m = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
                ring_m[gy - by0:gy - by0 + ch, gx - bx0:gx - bx0 + cw] = False
                ring_m &= (~already_claimed[by0:by1, bx0:bx1]) & (~unresolved_guard[by0:by1, bx0:bx1])
                if int(ring_m.sum()) < 10:
                    continue
                ring_px = work_plate[by0:by1, bx0:bx1][ring_m].astype(float)
                bg_dot = np.median(ring_px, axis=0)
                if float(np.percentile(np.abs(ring_px - bg_dot).max(axis=1), 90)) > 18.0:
                    continue
                comp_m = (lbl_cc == cid_cc)
                dot_rgb = np.median(strip_px[comp_m], axis=0)
                if float(np.abs(dot_rgb - bg_dot).max()) < 22.0:
                    continue
                dil_local = cv2.dilate(comp_m.astype('uint8'), np.ones((3, 3), np.uint8)) > 0
                full_m = np.zeros((h_img, w_img), dtype=bool)
                full_m[sy0:sy1, sx0:sx1] = dil_local
                full_m &= (~already_claimed) & (~unresolved_guard)
                ys_m, xs_m = np.where(full_m)
                if len(ys_m) < 6:
                    continue
                rx0, ry0 = int(xs_m.min()), int(ys_m.min())
                rx1, ry1 = int(xs_m.max()) + 1, int(ys_m.max()) + 1
                bg_u8 = np.clip(np.rint(bg_dot), 0, 255).astype(np.uint8)
                found.append({
                    'kind': 'plate',
                    'id': None,
                    'bbox': [float(gx), float(gy), float(cw), float(ch)],
                    'restore_bbox': [rx0, ry0, rx1 - rx0, ry1 - ry0],
                    'mask': full_m,
                    'backing_patch': np.broadcast_to(bg_u8, (ry1 - ry0, rx1 - rx0, 3)).copy(),
                    'rgb': dot_rgb,
                    'hex': _hex(dot_rgb),
                })
            return found

        def _commit_bullet_fold(t, matched_dots: list[dict], removed_set: set[str], folded_list: list[str]) -> bool:
            t_rec = target_graph.selected.get(t.id)
            if not t_rec:
                return False
            t_ref = t_rec.get('owner_evidence')
            if not t_ref or t.id not in existing_proofs_map:
                return False
            tp = existing_proofs_map[t.id]
            tx0, ty0, tw0, th0 = tp['restore_bbox']
            ux0, uy0, ux1, uy1 = tx0, ty0, tx0 + tw0, ty0 + th0
            patches_to_merge: list[tuple[list[int], np.ndarray, np.ndarray]] = []
            dxs_m: list[float] = []
            rgbs_m: list[np.ndarray] = []
            for dinfo in matched_dots:
                dxs_m.append(float(dinfo['bbox'][0]))
                if dinfo['rgb'] is not None:
                    rgbs_m.append(dinfo['rgb'])
                if dinfo['kind'] == 'shape':
                    ds = dinfo['shape']
                    dp = existing_proofs_map[ds.id]
                    drb = dp['restore_bbox']
                    dm_full = dp['mask']
                    dbp = dp['backing_patch']
                    removed_set.add(ds.id)
                    used_sids.add(ds.id)
                elif dinfo.get('mask') is not None and dinfo.get('restore_bbox') is not None:
                    drb = dinfo['restore_bbox']
                    dm_full = dinfo['mask']
                    dbp = dinfo['backing_patch']
                    dx0_p, dy0_p, dw0_p, dh0_p = drb
                    sub_dp = dm_full[dy0_p:dy0_p + dh0_p, dx0_p:dx0_p + dw0_p]
                    work_plate[dy0_p:dy0_p + dh0_p, dx0_p:dx0_p + dw0_p][sub_dp] = dbp[sub_dp]
                    already_claimed[dy0_p:dy0_p + dh0_p, dx0_p:dx0_p + dw0_p][sub_dp] = True
                    bullet_claimed_mask[dy0_p:dy0_p + dh0_p, dx0_p:dx0_p + dw0_p][sub_dp] = True
                    used_plate_boxes.append(dinfo['bbox'])
                else:
                    used_plate_boxes.append(dinfo['bbox'])
                    continue
                dx0_m, dy0_m, dw0_m, dh0_m = drb
                ux0 = min(ux0, dx0_m)
                uy0 = min(uy0, dy0_m)
                ux1 = max(ux1, dx0_m + dw0_m)
                uy1 = max(uy1, dy0_m + dh0_m)
                patches_to_merge.append((drb, dm_full, dbp))

            uw0, uh0 = ux1 - ux0, uy1 - uy0
            u_mask = tp['mask']
            new_sha = t_ref.get('sha256', '')
            new_msha = t_rec.get('mask_sha256')
            if patches_to_merge:
                u_back = np.full((uh0, uw0, 3), 255, dtype=np.uint8)
                if len(tp['backing_patch']):
                    u_back[ty0 - uy0:ty0 - uy0 + th0, tx0 - ux0:tx0 - ux0 + tw0] = np.clip(np.rint(tp['backing_patch']), 0, 255).astype(np.uint8)
                u_mask = tp['mask'].copy()
                for drb, dm_full, dbp in patches_to_merge:
                    dx0_m, dy0_m, dw0_m, dh0_m = drb
                    d_sub_mask = dm_full[dy0_m:dy0_m + dh0_m, dx0_m:dx0_m + dw0_m]
                    d_patch_u8 = np.clip(np.rint(dbp), 0, 255).astype(np.uint8)
                    u_back[dy0_m - uy0:dy0_m - uy0 + dh0_m, dx0_m - ux0:dx0_m - ux0 + dw0_m][d_sub_mask] = d_patch_u8[d_sub_mask]
                    u_mask |= dm_full

                out_t_proof = out_dir / t_ref['file']
                np.savez_compressed(out_t_proof, mask=u_mask, restore_bbox=[ux0, uy0, uw0, uh0], backing_patch=u_back)
                new_sha = digest(out_t_proof)
                new_msha = array_sha(u_mask.astype('uint8'))
                tp['mask'] = u_mask
                tp['restore_bbox'] = [ux0, uy0, uw0, uh0]
                tp['backing_patch'] = u_back.astype(float)
                if t.id in backed_by_surface:
                    old_bbs = backed_by_surface[t.id]
                    new_bbs = np.zeros((uh0, uw0), dtype=bool)
                    if old_bbs.shape == (th0, tw0):
                        new_bbs[ty0 - uy0:ty0 - uy0 + th0, tx0 - ux0:tx0 - ux0 + tw0] = old_bbs
                    backed_by_surface[t.id] = new_bbs
            indent_px = round(min(28.0, max(6.0, float(t.bbox[0]) - float(np.median(dxs_m)))), 2)
            bcolor = matched_dots[0]['hex']
            if rgbs_m:
                bcolor = _hex(np.median(np.stack(rgbs_m, axis=0), axis=0))
            if patches_to_merge:
                t_ref['sha256'] = new_sha
                t_rec['mask_sha256'] = new_msha
                t_rec['restore_bbox'] = [ux0, uy0, uw0, uh0]
            t_rec['bullet_indent_px'] = indent_px
            t.bullet_char = '•'
            t.bullet_color = bcolor
            t_rec['payload'] = t.model_dump()
            for tx_item in target_graph.transactions:
                if tx_item.get('id') == t.id and isinstance(tx_item.get('owner_evidence'), dict):
                    if patches_to_merge:
                        tx_item['owner_evidence']['sha256'] = new_sha
                        tx_item['mask_sha256'] = new_msha
                        tx_item['restore_bbox'] = [ux0, uy0, uw0, uh0]
            folded_list.append(t.id)
            return True

        folded_tids: list[str] = []
        removed_dots: set[str] = set()
        single_pairs: list[tuple[object, dict]] = []
        used_tids: set[str] = set()

        for t in target_graph.text.texts:
            if t.id not in target_graph.selected or t.id not in existing_proofs_map or t.id in used_tids:
                continue
            if t.spans or t.align != 'left' or getattr(t, 'bullet_char', None):
                continue
            lines_t = [ln for ln in t.text.split('\n') if ln.strip()]
            if not lines_t:
                continue
            tx, ty, tw, th = [float(v) for v in t.bbox]
            shape_cands = [
                {
                    'kind': 'shape', 'id': ds.id, 'shape': ds,
                    'bbox': [float(v) for v in ds.bbox],
                    'rgb': _hex_to_rgb(ds.fill), 'hex': ds.fill,
                }
                for ds in dot_shapes if ds.id not in used_sids
            ]
            plate_cands = _plate_dots_near_text(tx, ty, th)
            stripped_cands = _stripped_dots_near_text(tx, ty, th)
            all_cands = [*shape_cands, *plate_cands, *stripped_cands]
            if not all_cands:
                continue

            n_lines = len(lines_t)
            if n_lines >= 2:
                line_h = th / float(n_lines)
                matched: list[dict] = []
                used_local: set[int] = set()
                for li in range(n_lines):
                    lcy = ty + (li + 0.5) * line_h
                    best_idx = -1
                    best_dist = 1e9
                    for idx_c, dc in enumerate(all_cands):
                        if idx_c in used_local:
                            continue
                        dx_b, dy_b, dw_b, dh_b = dc['bbox']
                        indent = tx - dx_b
                        if not (3.0 <= indent <= 42.0) or dx_b + dw_b > tx + 2.0:
                            continue
                        dy_err = abs((dy_b + 0.5 * dh_b) - lcy)
                        if dy_err > max(6.0, 0.42 * line_h):
                            continue
                        if dy_err < best_dist:
                            best_dist = dy_err
                            best_idx = idx_c
                    if best_idx < 0:
                        matched = []
                        break
                    matched.append(all_cands[best_idx])
                    used_local.add(best_idx)
                if len(matched) == n_lines:
                    dxs = [d['bbox'][0] for d in matched]
                    rgbs = [d['rgb'] for d in matched if d['rgb'] is not None]
                    col_spread = (
                        max(float(np.abs(rgbs[i] - rgbs[j]).max()) for i in range(len(rgbs)) for j in range(i + 1, len(rgbs)))
                        if len(rgbs) >= 2 else 0.0
                    )
                    if (max(dxs) - min(dxs)) <= 5.0 and col_spread <= 28.0:
                        if _commit_bullet_fold(t, matched, removed_dots, folded_tids):
                            used_tids.add(t.id)
            else:
                cy_t = ty + 0.5 * th
                best_dot = None
                best_dx = 1e9
                for dc in all_cands:
                    dx_b, dy_b, dw_b, dh_b = dc['bbox']
                    indent = tx - dx_b
                    if not (3.0 <= indent <= 42.0) or dx_b + dw_b > tx + 2.0:
                        continue
                    if abs((dy_b + 0.5 * dh_b) - cy_t) > max(6.0, 0.35 * th):
                        continue
                    if indent < best_dx:
                        best_dx = indent
                        best_dot = dc
                if best_dot is not None:
                    single_pairs.append((t, best_dot))
                    if best_dot['kind'] == 'shape':
                        used_sids.add(best_dot['id'])

        if len(single_pairs) >= 2:
            col_clusters: list[list[tuple[object, dict]]] = []
            used_p: set[int] = set()
            for i_p, p_i in enumerate(single_pairs):
                if i_p in used_p:
                    continue
                rgb_i = p_i[1]['rgb']
                grp = [p_i]
                used_p.add(i_p)
                for j_p, p_j in enumerate(single_pairs):
                    if j_p in used_p:
                        continue
                    if abs(float(p_i[1]['bbox'][0]) - float(p_j[1]['bbox'][0])) > 5.0:
                        continue
                    rgb_j = p_j[1]['rgb']
                    if rgb_i is not None and rgb_j is not None and float(np.abs(rgb_i - rgb_j).max()) > 26.0:
                        continue
                    grp.append(p_j)
                    used_p.add(j_p)
                if len(grp) >= 2:
                    col_clusters.append(grp)
            for grp in col_clusters:
                for t_s, d_s in grp:
                    _commit_bullet_fold(t_s, [d_s], removed_dots, folded_tids)

        if removed_dots:
            target_graph.surface.shapes = [s for s in target_graph.surface.shapes if s.id not in removed_dots]
            for dsid in removed_dots:
                target_graph.selected.pop(dsid, None)
                target_graph.ownership.pop(dsid, None)
            target_graph.transactions = [tx for tx in target_graph.transactions if tx.get('id') not in removed_dots]
        return folded_tids, removed_dots

    # Fold already-visible / stripped bullet dots before fitting enclosing cards so dot rims do not block white cards
    pre_folded_tids, pre_removed_dots = _fold_aligned_bullet_dots_into_texts(graph, existing_proofs, output)

    for cand_kind, raw_box in candidates:
        x, y, w, h = [int(v) for v in raw_box]
        x = max(0, min(w_img - 2, x))
        y = max(0, min(h_img - 2, y))
        w = max(2, min(w_img - x, w))
        h = max(2, min(h_img - y, h))
        if cand_kind == 'bullet' and bullet_claimed_mask[y:y + h, x:x + w].any():
            continue
        rect_area = rectangle([x, y, w, h], size)
        if (rect_area & unresolved_guard).any():
            continue
        if _matches_skip_box([x, y, w, h]):
            continue

        ring_res = _ring_parent_patch(work_plate, canvas_field, [x, y, w, h], pad=5)
        if ring_res is None:
            continue
        parent_patch, parent_bg, parent_err = ring_res
        if parent_err > 7.5:
            continue
        crop_cur = work_plate[y:y + h, x:x + w]
        min_box_diff = 2.5 if (w >= 180 and h >= 120) else 3.5
        if float(np.abs(crop_cur.astype(float) - parent_patch).max()) < min_box_diff:
            continue

        if cand_kind == 'box' and w >= 60 and h >= 24:
            raw_diff_m = np.abs(crop_cur.astype(float) - parent_patch).max(2)
            bright_card_trim = (
                w >= 140 and h >= 100 and float(np.median(crop_cur.reshape(-1, 3), axis=0).min()) >= 245.0
            )
            fg_trim_thr = min(8.0, max(2.2, 0.55 * float(np.percentile(raw_diff_m, 75)))) if bright_card_trim else 8.0
            fg_m = raw_diff_m > fg_trim_thr
            col_frac = fg_m.mean(axis=0)
            row_frac = fg_m.mean(axis=1)
            mid_y0, mid_y1 = max(0, h // 3), min(h, (2 * h) // 3 + 1)
            mid_x0, mid_x1 = max(0, w // 3), min(w, (2 * w) // 3 + 1)
            tl, max_h_trim = 0, min(24, w // 6)
            while tl < max_h_trim and float(col_frac[tl]) <= 0.04 and not fg_m[mid_y0:mid_y1, tl].any():
                tl += 1
            tr = 0
            while tr < max_h_trim and float(col_frac[w - 1 - tr]) <= 0.04 and not fg_m[mid_y0:mid_y1, w - 1 - tr].any():
                tr += 1
            tt, max_v_trim = 0, min(12, h // 4)
            while tt < max_v_trim and float(row_frac[tt]) <= 0.04 and not fg_m[tt, mid_x0:mid_x1].any():
                tt += 1
            tb = 0
            while tb < max_v_trim and float(row_frac[h - 1 - tb]) <= 0.04 and not fg_m[h - 1 - tb, mid_x0:mid_x1].any():
                tb += 1
            if (tl or tr or tt or tb) and (w - tl - tr >= 40) and (h - tt - tb >= 18):
                tx, ty, tw, th = x + tl, y + tt, w - tl - tr, h - tt - tb
                if not (rectangle([tx, ty, tw, th], size) & unresolved_guard).any():
                    ring2 = _ring_parent_patch(work_plate, canvas_field, [tx, ty, tw, th], pad=5)
                    if ring2 is not None and ring2[2] <= 7.5:
                        x, y, w, h = tx, ty, tw, th
                        crop_cur = work_plate[y:y + h, x:x + w]
                        parent_patch, parent_bg, parent_err = ring2
        if cand_kind == 'box' and w >= 220 and 32 <= h <= 96:
            crop_f2 = work_plate[y:y + h, x:x + w].astype(float)
            xm0, xm1 = min(12, max(1, w // 10)), max(min(12, max(1, w // 10)) + 2, w - min(12, max(1, w // 10)))
            r_meds = np.median(crop_f2[:, xm0:xm1], axis=1)
            core_hdr_med = np.median(r_meds[max(0, h // 4):max(1, (3 * h) // 4)], axis=0)
            below_bg = (
                np.median(work_plate[min(h_img - 2, y + h):min(h_img, y + h + 6), x + xm0:x + xm1].reshape(-1, 3).astype(float), axis=0)
                if y + h + 2 <= h_img else parent_bg
            )
            max_trim_b = min(12, h // 4)
            tt2 = 0
            while (
                tt2 < max_trim_b
                and float(np.abs(r_meds[tt2] - parent_bg).max()) <= 12.0
                and float(np.abs(r_meds[tt2] - core_hdr_med).max()) >= 25.0
            ):
                tt2 += 1
            tb2 = 0
            while (
                tb2 < max_trim_b
                and (h - 1 - tb2 > tt2)
                and min(
                    float(np.abs(r_meds[h - 1 - tb2] - parent_bg).max()),
                    float(np.abs(r_meds[h - 1 - tb2] - below_bg).max()),
                ) <= 12.0
                and float(np.abs(r_meds[h - 1 - tb2] - core_hdr_med).max()) >= 25.0
            ):
                tb2 += 1
            tl2, tr2 = 0, 0
            if h - tt2 - tb2 >= 24:
                band_f2 = crop_f2[tt2:h - tb2, :, :]
                ym_h0, ym_h1 = max(0, band_f2.shape[0] // 5), max(1, (4 * band_f2.shape[0]) // 5)
                mid_f2 = band_f2[ym_h0:ym_h1, :, :]
                max_h_trim2 = min(32, w // 6)
                l_core_ref = np.median(mid_f2[:, min(w - 1, max_h_trim2 + 2)], axis=0)
                r_core_ref = np.median(mid_f2[:, max(0, w - 1 - max_h_trim2 - 2)], axis=0)
                while tl2 < max_h_trim2:
                    cf_col = np.median(canvas_field[y + tt2 + ym_h0:y + tt2 + ym_h1, x + tl2], axis=0)
                    if float(np.abs(mid_f2[:, tl2] - cf_col).max()) <= 14.0 and float(np.abs(cf_col - l_core_ref).max()) >= 25.0:
                        tl2 += 1
                    else:
                        break
                while tr2 < max_h_trim2 and (w - 1 - tr2 > tl2):
                    col_i = w - 1 - tr2
                    cf_col = np.median(canvas_field[y + tt2 + ym_h0:y + tt2 + ym_h1, x + col_i], axis=0)
                    if float(np.abs(mid_f2[:, col_i] - cf_col).max()) <= 14.0 and float(np.abs(cf_col - r_core_ref).max()) >= 25.0:
                        tr2 += 1
                    else:
                        break
            if (tt2 or tb2 or tl2 or tr2) and (w - tl2 - tr2) >= 140 and (h - tt2 - tb2) >= 24:
                in_band = r_meds[tt2:h - tb2]
                in_contrast = float(np.abs(np.median(in_band, axis=0) - parent_bg).max())
                if in_contrast >= 35.0:
                    tx, ty, tw, th = x + tl2, y + tt2, w - tl2 - tr2, h - tt2 - tb2
                    if not (rectangle([tx, ty, tw, th], size) & unresolved_guard).any():
                        ring3 = _ring_parent_patch(work_plate, canvas_field, [tx, ty, tw, th], pad=5)
                        if ring3 is not None and ring3[2] <= 7.5:
                            x, y, w, h = tx, ty, tw, th
                            crop_cur = work_plate[y:y + h, x:x + w]
                            parent_patch, parent_bg, parent_err = ring3

        # Prevent thin slivers or torn same-fill scraps from cratering an uncommitted enclosing parent card
        if cand_kind == 'box':
            enclosing_unclaimed = [
                eb for ek, eb in candidates
                if ek == 'box' and eb != raw_box and eb[2] * eb[3] >= 2.2 * (w * h)
                and intersection([x, y, w, h], eb) >= 0.80 * float(w * h)
                and not surface_claimed_mask[max(0, eb[1]):min(h_img, eb[1] + eb[3]), max(0, eb[0]):min(w_img, eb[0] + eb[2])].all()
            ]
            if enclosing_unclaimed:
                is_thin_scrap = min(w, h) <= 14
                largest_eb = max(enclosing_unclaimed, key=lambda b: b[2] * b[3])
                ex, ey, ew, eh = [int(v) for v in largest_eb]
                inner_margin_eb = (
                    abs(x - ex) <= 6 or abs((x + w) - (ex + ew)) <= 6
                    or abs(y - ey) <= 6 or abs((y + h) - (ey + eh)) <= 6
                )
                spans_band = (w >= 0.88 * ew and h <= 0.45 * eh) or (h >= 0.88 * eh and w <= 0.45 * ew)
                if is_thin_scrap and not spans_band:
                    continue
                if inner_margin_eb and 32 <= eh <= 96 and ew >= 240 and h >= 0.72 * eh and w < 0.75 * ew:
                    gx0 = max(ex, x + w - 4)
                    gx1 = min(ex + ew, x + w + 4)
                    gy0, gy1 = max(0, y + 4), min(h_img, max(y + 6, y + h - 4))
                    if gx1 - gx0 >= 4 and gy1 > gy0:
                        seam_cols = np.median(work_plate[gy0:gy1, gx0:gx1].astype(float), axis=0)
                        max_step = float(np.abs(seam_cols[2:] - seam_cols[:-2]).max()) if len(seam_cols) >= 3 else 0.0
                        if max_step < 18.0 and float(np.abs(np.median(seam_cols, axis=0) - parent_bg).max()) >= 25.0:
                            continue
                if inner_margin_eb and ((not spans_band and (w * h) < 0.35 * (ew * eh)) or (spans_band and (w * h) < 0.50 * (ew * eh))):
                    eb_ix0, eb_iy0 = min(w_img - 1, ex + 8), min(h_img - 1, ey + 8)
                    eb_ix1, eb_iy1 = max(eb_ix0 + 2, ex + ew - 8), max(eb_iy0 + 2, ey + eh - 8)
                    eb_sub_claim = already_claimed[eb_iy0:eb_iy1, eb_ix0:eb_ix1]
                    eb_sub_px = work_plate[eb_iy0:eb_iy1, eb_ix0:eb_ix1]
                    eb_valid = eb_sub_px[~eb_sub_claim] if (~eb_sub_claim).any() else eb_sub_px.reshape(-1, 3)
                    cand_sub_claim = already_claimed[y:y + h, x:x + w]
                    cand_valid = crop_cur[~cand_sub_claim] if (~cand_sub_claim).any() else crop_cur.reshape(-1, 3)
                    if len(eb_valid) > 0 and len(cand_valid) > 0:
                        eb_med = np.median(eb_valid.astype(float), axis=0)
                        cand_med = np.median(cand_valid.astype(float), axis=0)
                        is_distinct_subcard = (
                            not spans_band
                            and ew >= 800
                            and eh >= 120
                            and w >= 140
                            and 44 <= h < 0.72 * eh
                            and parent_err <= 5.0
                            and float(np.abs(cand_med - parent_bg).max()) >= 4.5
                        )
                        if not is_distinct_subcard and float(np.abs(cand_med - eb_med).max()) <= 14.0:
                            continue

        # Collect direct staged children sitting inside this container
        direct_patches: list[np.ndarray] = []
        direct_oids: list[str] = []
        for oid, pinfo in existing_proofs.items():
            if oid in claimed_child_ids:
                continue
            rx, ry, rw, rh = pinfo['restore_bbox']
            if intersection([x, y, w, h], [rx, ry, rw, rh]) >= 0.5 * max(1, rw * rh):
                cmask = pinfo['mask'][ry:ry + rh, rx:rx + rw].copy()
                cmask &= ~surface_claimed_mask[ry:ry + rh, rx:rx + rw]
                if graph.selected.get(oid, {}).get('kind') == 'text':
                    cmask &= ~higher_asset_vis[ry:ry + rh, rx:rx + rw]
                    cmask &= ~higher_crop_vis[ry:ry + rh, rx:rx + rw]
                if cmask.any():
                    direct_patches.append(pinfo['backing_patch'][cmask])
                direct_oids.append(oid)

        def _stage_shape_pair(
            pair_fits: list[dict],
            method_name: str,
            is_vertical_two_zone: bool,
            *,
            exclude_union_local: np.ndarray | None = None,
        ) -> bool:
            nonlocal s_seq, graph, already_claimed, surface_claimed_mask
            pair_shapes = []
            pair_sids = []
            cand_s_seq = s_seq
            for p_fit in pair_fits:
                while f's-{cand_s_seq:03d}' in used_ids or f's-{cand_s_seq:03d}' in pair_sids:
                    cand_s_seq += 1
                p_sid = f's-{cand_s_seq:03d}'
                cand_s_seq += 1
                if p_sid in skip or (wanted_ids is not None and p_sid not in wanted_ids):
                    return False
                p_boff = p_fit.get('bbox_offset_local') or [0.0, 0.0, float(w), float(h)]
                pair_shapes.append(Shape(
                    id=p_sid,
                    bbox=[float(x + p_boff[0]), float(y + p_boff[1]), float(p_boff[2]), float(p_boff[3])],
                    z=1,
                    geometry=p_fit['geometry'],
                    fill=p_fit['fill'],
                    fill_gradient=p_fit.get('fill_gradient'),
                    line_color=p_fit['line_color'],
                    line_width_pt=float(p_fit['line_width_pt']),
                    corner_radius_px=p_fit['corner_radius_px'],
                    adj_px=p_fit.get('adj_px'),
                    custom_paths=p_fit.get('custom_paths'),
                ))
                pair_sids.append(p_sid)
            for p_shp in pair_shapes:
                if _matches_skip_box(p_shp.bbox):
                    return False
            if len(pair_shapes) != 2:
                return False
            full_erase = np.zeros((h_img, w_img), bool)
            full_erase_loc = pair_fits[0]['full_erase_mask_local']
            full_erase[y:y + h, x:x + w] = full_erase_loc
            excl_full = np.zeros((h_img, w_img), bool)
            if exclude_union_local is not None and exclude_union_local.any():
                eh_u, ew_u = exclude_union_local.shape[:2]
                excl_full[y:y + eh_u, x:x + ew_u] = exclude_union_local
            s_mask = full_erase & ~already_claimed & ~excl_full
            fused_try = fuse_incremental_scene(
                baseline,
                base_graph=graph,
                added_shapes=pair_shapes,
                background_hex=canvas_hex,
            )
            parent_u8 = np.clip(np.rint(parent_patch), 0, 255).astype(np.uint8)
            child_bg_parent_id: str | None = None
            if is_vertical_two_zone:
                if int(round(pair_shapes[1].bbox[1])) > y:
                    # Inset lower body panel inside outer solid card
                    ibx, iby, ibw, ibh = [int(round(v)) for v in pair_shapes[1].bbox]
                    ox, oy, ow, oh = [int(round(v)) for v in pair_shapes[0].bbox]
                    mask_b = s_mask & rectangle([ibx, iby, ibw, ibh], size)
                    mask_a = s_mask & ~mask_b
                    comb_pred_u8 = _render_shape_surface_u8(
                        pair_fits[0]['pred_fill'], parent_u8,
                        line_hex=pair_shapes[0].line_color, line_width_pt=float(pair_shapes[0].line_width_pt),
                    )
                    outer_fill_u8 = np.broadcast_to(
                        np.clip(np.rint(pair_fits[0]['fill_rgb']), 0, 255).astype(np.uint8), (ibh, ibw, 3)
                    ).copy()
                    child_bg_parent_id = pair_sids[0]
                    pair_proof_specs = [
                        (mask_a, [ox, oy, ow, oh], parent_u8[max(0, oy - y):min(h, oy - y + oh), max(0, ox - x):min(w, ox - x + ow)]),
                        (mask_b, [ibx, iby, ibw, ibh], outer_fill_u8),
                    ]
                else:
                    split_h = int(round(pair_shapes[1].bbox[3]))
                    if not (0 < split_h < h):
                        return False
                    mask_a = s_mask.copy()
                    mask_a[:y + split_h, :] = False
                    mask_b = s_mask.copy()
                    mask_b[y + split_h:, :] = False
                    comb_pred_u8 = np.clip(np.rint(pair_fits[0]['pred_fill']), 0, 255).astype(np.uint8)
                    outer_body_f = np.broadcast_to(np.asarray(pair_fits[0]['fill_rgb'], dtype=float), (h, w, 3)).copy()
                    outer_top_u8 = _render_shape_surface_u8(
                        outer_body_f, parent_u8,
                        line_hex=pair_shapes[0].line_color, line_width_pt=float(pair_shapes[0].line_width_pt),
                    )[:split_h, :].copy()
                    child_bg_parent_id = pair_sids[0]
                    pair_proof_specs = [
                        (mask_a, [x, y + split_h, w, h - split_h], parent_u8[split_h:, :]),
                        (mask_b, [x, y, w, split_h], outer_top_u8),
                    ]
            else:
                split_w = int(round(pair_shapes[0].bbox[2]))
                if not (0 < split_w < w):
                    return False
                mask_a = s_mask.copy()
                mask_a[:, x + split_w:] = False
                mask_b = s_mask.copy()
                mask_b[:, :x + split_w] = False
                comb_pred_u8 = np.clip(
                    np.rint(np.concatenate([pair_fits[0]['pred_fill'], pair_fits[1]['pred_fill']], axis=1)),
                    0, 255,
                ).astype(np.uint8)
                pair_proof_specs = [
                    (mask_a, [x, y, split_w, h], parent_u8[:, :split_w]),
                    (mask_b, [x + split_w, y, w - split_w, h], parent_u8[:, split_w:]),
                ]
            if not (
                int(mask_a.sum()) >= 16
                and int(mask_b.sum()) >= 16
                and all(fused_try.ownership.get(ps) == 'RESOLVED' for ps in pair_sids)
            ):
                return False
            s_seq = cand_s_seq
            used_ids.update(pair_sids)
            pre_erase_box_crop = work_plate[y:y + h, x:x + w].copy()
            work_plate[y:y + h, x:x + w][full_erase_loc] = parent_u8[full_erase_loc]
            already_claimed |= s_mask
            surface_claimed_mask |= s_mask
            claimed_child_ids.update(direct_oids)
            graph = fused_try
            _refresh_overlying_backing_patches(
                graph, [x, y, w, h], full_erase_loc, comb_pred_u8, set(pair_sids),
                pre_erase_crop=pre_erase_box_crop,
            )
            for p_idx, (p_sid, p_shp, (p_mask, p_rbox, p_back)) in enumerate(zip(pair_sids, pair_shapes, pair_proof_specs)):
                p_proof = output / f'{p_sid}-owner.npz'
                np.savez_compressed(p_proof, mask=p_mask, restore_bbox=p_rbox, backing_patch=p_back)
                existing_proofs[p_sid] = {
                    'mask': p_mask,
                    'restore_bbox': p_rbox,
                    'backing_patch': p_back.astype(float),
                }
                backed_by_surface[p_sid] = np.zeros((p_rbox[3], p_rbox[2]), dtype=bool)
                p_payload = p_shp.model_dump()
                if p_idx == 1 and child_bg_parent_id:
                    p_payload['background_parent_id'] = child_bg_parent_id
                record = {
                    'id': p_sid, 'kind': 'surface', 'bbox': list(p_shp.bbox), 'restore_bbox': p_rbox,
                    'payload': p_payload, 'method': method_name,
                    'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                    'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                    'complete_owner_scope': True, 'mask_sha256': array_sha(p_mask.astype('uint8')),
                    'owner_evidence': {'file': p_proof.name, 'sha256': digest(p_proof), 'method': 'source-sampled-parent-backing/1'},
                }
                graph.transactions.append(record)
                graph.selected[p_sid] = record
                staged_new_ids.append(p_sid)
            return True

        direct_children_mask_local = already_claimed[y:y + h, x:x + w].copy()
        ribbon_pair = (
            try_fit_two_tone_ribbon_pair(
                work_plate, [x, y, w, h], parent_patch, direct_children_mask_local
            )
            if cand_kind == 'box' else None
        )
        if ribbon_pair is not None and _stage_shape_pair(ribbon_pair, 'container-surface-v2-two-tone-ribbon/1', False):
            continue
        shape_fit = (
            try_fit_native_shape_v2(
                work_plate, [x, y, w, h], parent_patch, direct_patches,
                direct_children_mask_local, cand_kind=cand_kind,
            )
            if cand_kind in ('box', 'line', 'bullet') else None
        )
        def _emit_divider_shapes(div_list: list[dict], bg_render_u8: np.ndarray) -> None:
            nonlocal s_seq, graph, already_claimed
            for div in div_list:
                bx_l, by_l, bw_l, bh_l = div['bbox_local']
                d_full = np.zeros((h_img, w_img), bool)
                loc_m = div['mask_local']
                d_full[y:y + loc_m.shape[0], x:x + loc_m.shape[1]] = loc_m
                d_claim = d_full & ~already_claimed
                if int(d_claim.sum()) < 4:
                    continue
                while f's-{s_seq:03d}' in used_ids:
                    s_seq += 1
                dsid = f's-{s_seq:03d}'
                s_seq += 1
                if dsid in skip or (wanted_ids is not None and dsid not in wanted_ids):
                    continue
                div_hex = _hex(div['rgb_med'])
                div_shp = Shape(
                    id=dsid,
                    bbox=[float(x + bx_l), float(y + by_l), float(bw_l), float(bh_l)],
                    z=2, geometry='rect', fill=div_hex, line_color=div_hex, line_width_pt=0.0,
                )
                f_div = fuse_incremental_scene(baseline, base_graph=graph, added_shapes=[div_shp], background_hex=canvas_hex)
                if f_div.ownership.get(dsid) != 'RESOLVED':
                    continue
                d_back = bg_render_u8[by_l:by_l + bh_l, bx_l:bx_l + bw_l].copy()
                dpf = output / f'{dsid}-owner.npz'
                np.savez_compressed(dpf, mask=d_claim, restore_bbox=[x + bx_l, y + by_l, bw_l, bh_l], backing_patch=d_back)
                already_claimed |= d_claim
                used_ids.add(dsid)
                graph = f_div
                rec_div = {
                    'id': dsid, 'kind': 'surface', 'bbox': list(div_shp.bbox),
                    'restore_bbox': [x + bx_l, y + by_l, bw_l, bh_l], 'payload': div_shp.model_dump(),
                    'method': 'container-surface-v2-interior-divider/1', 'state': 'STAGED',
                    'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                    'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                    'complete_owner_scope': True, 'mask_sha256': array_sha(d_claim.astype('uint8')),
                    'owner_evidence': {'file': dpf.name, 'sha256': digest(dpf), 'method': 'source-sampled-parent-backing/1'},
                }
                graph.transactions.append(rec_div)
                graph.selected[dsid] = rec_div
                staged_new_ids.append(dsid)

        compact_islands_info = None
        if shape_fit is None and cand_kind == 'box' and w >= 140 and h >= 100:
            tz_dividers: list[dict] = []
            two_zone = try_fit_two_zone_vertical_card(
                work_plate, [x, y, w, h], parent_patch, direct_children_mask_local
            )
            if two_zone is None:
                # Mask out compact top-band icons & thin dividers (e.g. P06 card headers) so two-zone card fits cleanly
                hdr_h_try = min(110, max(44, int(round(0.45 * h))))
                tz_crop = work_plate[y:y + hdr_h_try, x:x + w]
                tz_child = direct_children_mask_local[:hdr_h_try, :]
                if int((~tz_child[3:-3, 3:-3]).sum()) >= 64:
                    tz_bg = np.median(tz_crop[3:-3, 3:-3][~tz_child[3:-3, 3:-3]].astype(float), axis=0)
                    tz_dividers = _thin_divider_components(tz_crop, tz_bg, tz_child)
                    tz_anom = (np.abs(tz_crop.astype(float) - tz_bg).max(2) > 16.0) & (~tz_child)
                    n_tz, lbl_tz, st_tz, _ = cv2.connectedComponentsWithStats(tz_anom.astype('uint8'), 8)
                    tz_icon_mask = np.zeros_like(direct_children_mask_local)
                    tz_found = False
                    for div_t in tz_dividers:
                        tz_icon_mask[:hdr_h_try, :] |= (cv2.dilate(div_t['mask_local'].astype('uint8'), np.ones((3, 3), np.uint8)) > 0)
                        tz_found = True
                    for k_tz in range(1, n_tz):
                        ix_t, iy_t, iw_t, ih_t, ia_t = [int(v) for v in st_tz[k_tz]]
                        if ix_t <= 2 or iy_t <= 2 or (ix_t + iw_t) >= (w - 2) or (iy_t + ih_t) >= (hdr_h_try - 2):
                            continue
                        if min(iw_t, ih_t) >= 14 and max(iw_t, ih_t) <= 84 and ia_t >= 64:
                            tz_icon_mask[:hdr_h_try, :] |= (cv2.dilate((lbl_tz == k_tz).astype('uint8'), np.ones((3, 3), np.uint8)) > 0)
                            tz_found = True
                    if tz_found:
                        two_zone = try_fit_two_zone_vertical_card(
                            work_plate, [x, y, w, h], parent_patch, direct_children_mask_local | tz_icon_mask
                        )
            tz_div_union = np.zeros((h, w), dtype=bool)
            for div_t in tz_dividers:
                lm = div_t['mask_local']
                tz_div_union[:lm.shape[0], :lm.shape[1]] |= lm
            if two_zone is not None and _stage_shape_pair(
                two_zone, 'container-surface-v2-two-zone-card/1', True, exclude_union_local=tz_div_union
            ):
                if tz_dividers:
                    tz_pred_u8 = np.clip(np.rint(two_zone[0]['pred_fill']), 0, 255).astype(np.uint8)
                    _emit_divider_shapes(tz_dividers, tz_pred_u8)
                continue

        if shape_fit is None and cand_kind == 'box' and w >= 80 and h >= 40:
            compact_islands_info = _detect_compact_interior_islands(
                work_plate, crop_cur, [x, y, w, h], direct_children_mask_local, graph
            )
            if compact_islands_info is not None:
                work_plate_try, _, _ = compact_islands_info
                shape_fit = try_fit_native_shape_v2(
                    work_plate_try, [x, y, w, h], parent_patch, direct_patches,
                    direct_children_mask_local, cand_kind=cand_kind,
                )
                if shape_fit is None:
                    compact_islands_info = None

        if shape_fit is not None:
            while f's-{s_seq:03d}' in used_ids:
                s_seq += 1
            sid = f's-{s_seq:03d}'
            s_seq += 1
            if sid in skip or (wanted_ids is not None and sid not in wanted_ids):
                continue
            full_erase = np.zeros((h_img, w_img), bool)
            full_erase[y:y + h, x:x + w] = shape_fit['erase_mask_local']
            island_union_full = np.zeros((h_img, w_img), bool)
            if compact_islands_info is not None:
                for isl in compact_islands_info[1]:
                    island_union_full[y:y + h, x:x + w] |= isl['mask_local']

            # Optional soft drop-shadow cleanup outside top-level cards on sky/canvas
            halo_mask = None
            halo_clean = None
            card_shadow = None
            cf_med_local = np.median(canvas_field[y:y + h, x:x + w].reshape(-1, 3), axis=0)
            on_canvas_directly = float(np.abs(parent_bg - cf_med_local).max()) <= 6.5
            if not is_flat_canvas and on_canvas_directly and w >= 120 and h >= 60:
                halo_mask = soft_shadow_halo_mask(
                    work_plate, canvas_field, [x, y, w, h], already_claimed, unresolved_guard
                )
                if halo_mask is not None and halo_mask.any():
                    halo_clean = halo_mask & ~already_claimed
                    if halo_clean.any():
                        card_shadow = estimate_card_shadow(work_plate, canvas_field, halo_clean)

            s_mask = full_erase & ~already_claimed & ~island_union_full
            if int(s_mask.sum()) < 16:
                continue

            boff = shape_fit.get('bbox_offset_local')
            sbbox = ([float(x + boff[0]), float(y + boff[1]), float(boff[2]), float(boff[3])]
                     if boff else [float(x), float(y), float(w), float(h)])
            shape_obj = Shape(
                id=sid,
                bbox=sbbox,
                z=1,
                geometry=shape_fit['geometry'],
                fill=shape_fit['fill'],
                fill_opacity=shape_fit.get('fill_opacity'),
                line_color=shape_fit['line_color'],
                line_width_pt=float(shape_fit['line_width_pt']),
                line_opacity=shape_fit.get('line_opacity'),
                line_dash=shape_fit.get('line_dash'),
                head_end=shape_fit.get('head_end'),
                tail_end=shape_fit.get('tail_end'),
                corner_radius_px=shape_fit['corner_radius_px'],
                adj_px=shape_fit.get('adj_px'),
                fill_gradient=shape_fit.get('fill_gradient'),
                shadow=card_shadow,
                custom_paths=shape_fit.get('custom_paths'),
            )
            fused_try = fuse_incremental_scene(
                baseline,
                base_graph=graph,
                added_shapes=[shape_obj],
                background_hex=canvas_hex,
            )
            if fused_try.ownership.get(sid) != 'RESOLVED':
                continue

            pre_retry_crop = crop_cur.copy() if compact_islands_info is not None else None
            pre_erase_s_crop = work_plate[y:y + h, x:x + w].copy()
            parent_u8 = np.clip(np.rint(parent_patch), 0, 255).astype(np.uint8)
            erase_loc = shape_fit['erase_mask_local']
            work_plate[y:y + h, x:x + w][erase_loc] = parent_u8[erase_loc]
            restore_box = [x, y, w, h]
            backing_save = parent_u8

            if halo_clean is not None and halo_clean.any():
                field_u8 = np.clip(np.rint(canvas_field), 0, 255).astype(np.uint8)
                work_plate[halo_clean] = field_u8[halo_clean]
                s_mask = s_mask | halo_clean
                yy_m, xx_m = np.nonzero(s_mask)
                mx0, my0 = int(xx_m.min()), int(yy_m.min())
                mw0, mh0 = int(xx_m.max() - mx0 + 1), int(yy_m.max() - my0 + 1)
                restore_box = [mx0, my0, mw0, mh0]
                backing_save = np.clip(np.rint(canvas_field[my0:my0 + mh0, mx0:mx0 + mw0]), 0, 255).astype(np.uint8)

            already_claimed |= s_mask
            surface_claimed_mask |= s_mask
            claimed_child_ids.update(direct_oids)
            used_ids.add(sid)

            graph = fused_try
            pred_u8 = _render_shape_surface_u8(
                shape_fit['pred_fill'], parent_u8,
                line_hex=shape_fit['line_color'], line_width_pt=float(shape_fit['line_width_pt']),
            )
            _refresh_overlying_backing_patches(graph, [x, y, w, h], erase_loc, pred_u8, {sid}, pre_erase_crop=pre_erase_s_crop)
            proof_file = output / f'{sid}-owner.npz'
            np.savez_compressed(proof_file, mask=s_mask, restore_bbox=restore_box, backing_patch=backing_save)
            existing_proofs[sid] = {
                'mask': s_mask,
                'restore_bbox': restore_box,
                'backing_patch': backing_save.astype(float),
            }
            backed_by_surface[sid] = np.zeros((restore_box[3], restore_box[2]), dtype=bool)
            record = {
                'id': sid,
                'kind': 'surface',
                'bbox': [float(x), float(y), float(w), float(h)],
                'restore_bbox': restore_box,
                'payload': shape_obj.model_dump(),
                'method': 'container-surface-v2-gradient-preset/1',
                'state': 'STAGED',
                'quality': 'REVIEW_REQUIRED',
                'human_acceptance': False,
                'source_sha256': graph.source_sha256,
                'original_owner': 'source-plate',
                'complete_owner_scope': True,
                'mask_sha256': array_sha(s_mask.astype('uint8')),
                'owner_evidence': {
                    'file': proof_file.name,
                    'sha256': digest(proof_file),
                    'method': 'source-sampled-parent-backing/1',
                },
            }
            graph.transactions.append(record)
            graph.selected[sid] = record
            staged_new_ids.append(sid)

            if compact_islands_info is not None and pre_retry_crop is not None:
                for isl in compact_islands_info[1]:
                    bx_l, by_l, bw_l, bh_l = isl['bbox_local']
                    isl_full = np.zeros((h_img, w_img), bool)
                    isl_full[y:y + h, x:x + w] = isl['mask_local']
                    isl_claim = isl_full & ~already_claimed
                    if int(isl_claim.sum()) < 4:
                        continue
                    if isl['kind'] in ('dot', 'divider'):
                        while f's-{s_seq:03d}' in used_ids:
                            s_seq += 1
                        dsid = f's-{s_seq:03d}'
                        s_seq += 1
                        if dsid in skip or (wanted_ids is not None and dsid not in wanted_ids):
                            continue
                        dot_hex = _hex(isl['rgb_med'])
                        is_dot = isl['kind'] == 'dot'
                        dot_shp = Shape(
                            id=dsid,
                            bbox=[float(x + bx_l), float(y + by_l), float(bw_l), float(bh_l)],
                            z=2, geometry='ellipse' if is_dot else 'rect',
                            fill=dot_hex, line_color=dot_hex, line_width_pt=0.0,
                        )
                        f_dot = fuse_incremental_scene(baseline, base_graph=graph, added_shapes=[dot_shp], background_hex=canvas_hex)
                        if f_dot.ownership.get(dsid) != 'RESOLVED':
                            continue
                        dot_back = pred_u8[by_l:by_l + bh_l, bx_l:bx_l + bw_l].copy()
                        dpf = output / f'{dsid}-owner.npz'
                        np.savez_compressed(dpf, mask=isl_claim, restore_bbox=[x + bx_l, y + by_l, bw_l, bh_l], backing_patch=dot_back)
                        already_claimed |= isl_claim
                        used_ids.add(dsid)
                        graph = f_dot
                        rec_d = {
                            'id': dsid, 'kind': 'surface', 'bbox': list(dot_shp.bbox),
                            'restore_bbox': [x + bx_l, y + by_l, bw_l, bh_l], 'payload': dot_shp.model_dump(),
                            'method': 'container-surface-v2-bullet-dot/1' if is_dot else 'container-surface-v2-interior-divider/1',
                            'state': 'STAGED',
                            'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                            'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                            'complete_owner_scope': True, 'mask_sha256': array_sha(isl_claim.astype('uint8')),
                            'owner_evidence': {'file': dpf.name, 'sha256': digest(dpf), 'method': 'source-sampled-parent-backing/1'},
                        }
                        graph.transactions.append(rec_d)
                        graph.selected[dsid] = rec_d
                        staged_new_ids.append(dsid)
                    else:
                        ix0 = max(0, bx_l - 1)
                        iy0 = max(0, by_l - 1)
                        ix1 = min(w, bx_l + bw_l + 1)
                        iy1 = min(h, by_l + bh_l + 1)
                        iw_l, ih_l = ix1 - ix0, iy1 - iy0
                        if iw_l < 14 or ih_l < 14:
                            continue
                        ic_crop = pre_retry_crop[iy0:iy1, ix0:ix1]
                        ic_bg = pred_u8[iy0:iy1, ix0:ix1].astype(float)
                        ic_mask = (np.abs(ic_crop.astype(float) - ic_bg).max(2) > 5.0) & (~upper_overlay_claimed[y + iy0:y + iy1, x + ix0:x + ix1])
                        if int(ic_mask.sum()) < 16:
                            continue
                        ic_rgba = extract_rgba(ic_crop, ic_bg, ic_mask)
                        ic_a = ic_rgba[..., 3]
                        ic_vis = ic_a > 0
                        if float(ic_vis.sum()) / float(max(1, ic_a.size)) < 0.20:
                            continue
                        if float((ic_a >= 200).sum()) / float(max(1, int(ic_vis.sum()))) < 0.15:
                            continue
                        while f'a-c{c_seq:02d}' in used_ids:
                            c_seq += 1
                        iaid = f'a-c{c_seq:02d}'
                        c_seq += 1
                        if iaid in skip or (wanted_ids is not None and iaid not in wanted_ids):
                            continue
                        iobj = ClosedObject(
                            id=iaid, kind='decoration', bbox=[x + ix0, y + iy0, iw_l, ih_l],
                            layers=['layer-00.png'], components=['whole'],
                            parts=[{'name': 'whole', 'bbox': [x + ix0, y + iy0, iw_l, ih_l], 'layers': ['layer-00.png']}],
                            exclusions=[], replaces=[], required_owners=[],
                            text_policy='exclude_independent_text', intrinsic_text='',
                            description='compact card interior icon', prompt_en='compact card interior icon',
                        )
                        f_ico = fuse_incremental_scene(baseline, base_graph=graph, added_assets=[iobj], background_hex=canvas_hex)
                        if f_ico.ownership.get(iaid) != 'RESOLVED':
                            continue
                        full_iv = np.zeros((h_img, w_img), bool)
                        full_iv[y + iy0:y + iy1, x + ix0:x + ix1] = ic_vis
                        imask = full_iv & ~already_claimed
                        if int(imask.sum()) < 12:
                            continue
                        ipng = output / f'{iaid}.png'
                        Image.fromarray(ic_rgba).save(ipng)
                        iback = pred_u8[iy0:iy1, ix0:ix1].copy()
                        ipf = output / f'{iaid}-owner.npz'
                        np.savez_compressed(ipf, mask=imask, restore_bbox=[x + ix0, y + iy0, iw_l, ih_l], backing_patch=iback)
                        already_claimed |= imask
                        used_ids.add(iaid)
                        graph = f_ico
                        rec_i = {
                            'id': iaid, 'kind': 'asset', 'container_layer': False,
                            'bbox': [x + ix0, y + iy0, iw_l, ih_l], 'restore_bbox': [x + ix0, y + iy0, iw_l, ih_l],
                            'payload': {'method': 'cleaned-card-interior-icon/1'}, 'state': 'STAGED',
                            'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                            'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                            'complete_owner_scope': True, 'mask_sha256': array_sha(imask.astype('uint8')),
                            'asset_reference': {'path': ipng.name, 'sha256': digest(ipng), 'source_sha256': graph.source_sha256,
                                                'bbox': [x + ix0, y + iy0, iw_l, ih_l], 'crop_offset': [x + ix0, y + iy0]},
                            'owner_evidence': {'file': ipf.name, 'sha256': digest(ipf), 'method': 'source-derived-backing-and-ink/1'},
                        }
                        graph.transactions.append(rec_i)
                        graph.selected[iaid] = rec_i
                        staged_new_ids.append(iaid)
        else:
            if cand_kind == 'bullet':
                continue

            hpad = 4 if cand_kind == 'box' else (0 if cand_kind == 'tick' else 2)
            px0 = max(0, x - hpad)
            py0 = max(0, y - (3 if h < 6 else 1))
            px1 = min(w_img, x + w + hpad)
            py1 = min(h_img, max(py0 + 6, y + h + (3 if h < 6 else 1)))
            ax, ay, aw, ah = px0, py0, px1 - px0, py1 - py0
            if (rectangle([ax, ay, aw, ah], size) & unresolved_guard).any():
                continue
            acrop = work_plate[ay:ay + ah, ax:ax + aw]
            parent_uint8 = np.clip(np.rint(parent_bg), 0, 255).astype(np.uint8)
            parent_patch_a = np.broadcast_to(parent_uint8.astype(float), (ah, aw, 3))

            fg_local = np.abs(acrop.astype(float) - parent_patch_a).max(2) > 3.0
            if not fg_local.any():
                continue

            # 2.5D layering invariant: NEVER punch upper committed text/icon holes out of lower container graphics
            surface_local_excl = (surface_only_claimed | surface_claimed_mask | container_asset_mask)[ay:ay + ah, ax:ax + aw]
            fg_local &= ~surface_local_excl
            rgba = extract_rgba(acrop, parent_patch_a, fg_local)
            is_fg_decor = False
            hollow_promoted = False
            if cand_kind == 'asset_curve':
                rgba[surface_local_excl, 3] = 0
                fg_local &= ~surface_local_excl
            elif cand_kind == 'box':
                if surface_claimed_mask[ay:ay + ah, ax:ax + aw].any():
                    continue
                enclosing_parents = [
                    eb for ek, eb in candidates
                    if ek == 'box' and eb != raw_box and eb[2] * eb[3] >= 3 * (w * h)
                    and intersection([x, y, w, h], eb) >= 0.85 * float(w * h)
                ]
                straddles_larger_box = any(
                    0.05 * float(aw * ah) < intersection([ax, ay, aw, ah], eb) < 0.90 * float(aw * ah)
                    for ek, eb in candidates
                    if ek == 'box' and eb != raw_box and eb[2] * eb[3] >= 2 * (aw * ah)
                )
                hollow_ok = False
                enclosed = np.zeros((ah, aw), dtype=bool)
                interior_solid = np.zeros((ah, aw), dtype=bool)
                inner_fill_med = None
                border_stroke_rgb = None
                anom_cnt_h = 0
                if aw >= 60 and ah >= 32 and not straddles_larger_box:
                    closed_border = cv2.dilate(fg_local.astype('uint8'), np.ones((3, 3), np.uint8))
                    ext_ff = closed_border.copy()
                    ff_mask = np.zeros((ah + 2, aw + 2), np.uint8)
                    for sx_pt in range(aw):
                        if ext_ff[0, sx_pt] == 0:
                            cv2.floodFill(ext_ff, ff_mask, (sx_pt, 0), 2)
                        if ext_ff[ah - 1, sx_pt] == 0:
                            cv2.floodFill(ext_ff, ff_mask, (sx_pt, ah - 1), 2)
                    for sy_pt in range(ah):
                        if ext_ff[sy_pt, 0] == 0:
                            cv2.floodFill(ext_ff, ff_mask, (0, sy_pt), 2)
                        if ext_ff[sy_pt, aw - 1] == 0:
                            cv2.floodFill(ext_ff, ff_mask, (aw - 1, sy_pt), 2)
                    enclosed = ext_ff != 2
                    interior_solid = cv2.erode(
                        enclosed.astype('uint8'), np.ones((3, 3), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0,
                    ) > 0
                    inner_core = cv2.erode(
                        enclosed.astype('uint8'), np.ones((7, 7), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0,
                    ) > 0
                    child_local_a = already_claimed[ay:ay + ah, ax:ax + aw]
                    unclaimed_inner = inner_core & ~child_local_a
                    if int(interior_solid.sum()) >= 16 and int(inner_core.sum()) >= 16 and unclaimed_inner.any():
                        hollow_ok = True
                        faint_border_used = False
                        inner_fill_med = np.median(acrop[unclaimed_inner].astype(float), axis=0)
                        border_ring = enclosed & ~inner_core
                        border_px = acrop[border_ring & ~child_local_a].astype(float)
                        parent_f = parent_bg.astype(float)
                        border_cands = border_px[
                            (np.abs(border_px - inner_fill_med).max(1) > 12.0)
                            & (np.abs(border_px - parent_f).max(1) > 8.0)
                        ] if len(border_px) > 0 else np.empty((0, 3), float)
                        if len(border_cands) < 24 and float(inner_fill_med.min()) >= 245.0 and aw >= 130 and ah >= 80 and len(border_px) > 0:
                            faint_cands = border_px[
                                (np.abs(border_px - inner_fill_med).max(1) >= 4.0)
                                & ((inner_fill_med - border_px).max(1) >= 3.5)
                            ]
                            if len(faint_cands) >= 48:
                                border_cands = faint_cands
                                faint_border_used = True
                        if len(border_cands) < 24:
                            hollow_ok = False
                        else:
                            b_dists = np.abs(border_cands - inner_fill_med).max(1)
                            peak_cands = border_cands[b_dists >= np.percentile(b_dists, 70)]
                            border_stroke_rgb = np.median(peak_cands, axis=0)
                            all_unclaimed = enclosed & ~child_local_a
                            if all_unclaimed.any():
                                all_px = acrop[all_unclaimed].astype(float)
                                min_err = np.minimum.reduce([
                                    _segment_max_err(all_px, parent_f, border_stroke_rgb),
                                    _segment_max_err(all_px, inner_fill_med, border_stroke_rgb),
                                    _segment_max_err(all_px, parent_f, inner_fill_med),
                                ])
                                if float(min_err.max()) > 25.0:
                                    hollow_ok = False
                            if hollow_ok:
                                inner_anom = unclaimed_inner & (np.abs(acrop.astype(float) - inner_fill_med).max(2) > 11.0)
                                anom_cnt_h = int(inner_anom.sum())
                                if inner_anom.any():
                                    if float(_segment_max_err(acrop[inner_anom].astype(float), inner_fill_med, border_stroke_rgb).max()) > 25.0:
                                        hollow_ok = False
                                    elif int((cv2.erode(
                                        inner_anom.astype('uint8'), np.ones((4, 4), np.uint8),
                                        borderType=cv2.BORDER_CONSTANT, borderValue=0,
                                    ) > 0).sum()) > 0:
                                        hollow_ok = False
                                    else:
                                        n_ac, _, astats, _ = cv2.connectedComponentsWithStats(inner_anom.astype('uint8'), 8)
                                        if any(min(int(astats[cid_i][2]), int(astats[cid_i][3])) > 4 for cid_i in range(1, n_ac)):
                                            hollow_ok = False
                        if hollow_ok and inner_fill_med is not None and border_stroke_rgb is not None:
                            ys_e, xs_e = np.where(enclosed)
                            nx0, ny0 = int(xs_e.min()), int(ys_e.min())
                            nx1, ny1 = int(xs_e.max()) + 1, int(ys_e.max()) + 1
                            nw_h, nh_h = nx1 - nx0, ny1 - ny0
                            sub_enc = enclosed[ny0:ny1, nx0:nx1]
                            fill_ratio_h = float(sub_enc.sum()) / float(max(1, nw_h * nh_h))
                            cs_h = min(14, max(4, nh_h // 4), max(4, nw_h // 4))
                            c_fills = [
                                int(sub_enc[:cs_h, :cs_h].sum()),
                                int(sub_enc[:cs_h, nw_h - cs_h:].sum()),
                                int(sub_enc[nh_h - cs_h:, :cs_h].sum()),
                                int(sub_enc[nh_h - cs_h:, nw_h - cs_h:].sum()),
                            ]
                            sym_corners = (max(c_fills) - min(c_fills)) <= max(32, int(0.30 * cs_h * cs_h))
                            if fill_ratio_h >= 0.93 and sym_corners and anom_cnt_h <= (8 if faint_border_used else 4):
                                while f's-{s_seq:03d}' in used_ids:
                                    s_seq += 1
                                h_sid = f's-{s_seq:03d}'
                                s_seq += 1
                                if h_sid not in skip and (wanted_ids is None or h_sid in wanted_ids) and not _matches_skip_box([ax + nx0, ay + ny0, nw_h, nh_h]):
                                    avg_bg_c = float(np.median([cs_h * cs_h - c for c in c_fills]))
                                    geom_h = 'roundRect' if avg_bg_c >= 8.0 else 'rect'
                                    cr_h = min(24.0, round(math.sqrt(avg_bg_c / 0.2146), 1)) if geom_h == 'roundRect' else None
                                    h_shp = Shape(
                                        id=h_sid,
                                        bbox=[float(ax + nx0), float(ay + ny0), float(nw_h), float(nh_h)],
                                        z=1, geometry=geom_h, fill=_hex(inner_fill_med),
                                        line_color=_hex(border_stroke_rgb), line_width_pt=1.0,
                                        corner_radius_px=cr_h,
                                    )
                                    fused_h = fuse_incremental_scene(baseline, base_graph=graph, added_shapes=[h_shp], background_hex=canvas_hex)
                                    full_enc = np.zeros((h_img, w_img), bool)
                                    full_enc[ay:ay + ah, ax:ax + aw] = enclosed
                                    h_mask = full_enc & ~already_claimed
                                    if fused_h.ownership.get(h_sid) == 'RESOLVED' and int(h_mask.sum()) >= 16:
                                        pre_erase_h_crop = work_plate[ay:ay + ah, ax:ax + aw].copy()
                                        work_plate[ay:ay + ah, ax:ax + aw][enclosed] = parent_uint8
                                        already_claimed |= h_mask
                                        surface_claimed_mask |= h_mask
                                        claimed_child_ids.update(direct_oids)
                                        used_ids.add(h_sid)
                                        graph = fused_h
                                        hback = np.broadcast_to(parent_uint8, (ah, aw, 3)).copy()
                                        pred_h = _render_shape_surface_u8(
                                            np.broadcast_to(np.clip(np.rint(inner_fill_med), 0, 255).astype(float), (ah, aw, 3)),
                                            hback, line_hex=_hex(border_stroke_rgb), line_width_pt=1.0,
                                        )
                                        _refresh_overlying_backing_patches(
                                            graph, [ax, ay, aw, ah], enclosed, pred_h, {h_sid},
                                            pre_erase_crop=pre_erase_h_crop,
                                        )
                                        hpf = output / f'{h_sid}-owner.npz'
                                        np.savez_compressed(hpf, mask=h_mask, restore_bbox=[ax, ay, aw, ah], backing_patch=hback)
                                        existing_proofs[h_sid] = {'mask': h_mask, 'restore_bbox': [ax, ay, aw, ah], 'backing_patch': hback.astype(float)}
                                        backed_by_surface[h_sid] = np.zeros((ah, aw), dtype=bool)
                                        rec_h = {
                                            'id': h_sid, 'kind': 'surface', 'bbox': list(h_shp.bbox),
                                            'restore_bbox': [ax, ay, aw, ah], 'payload': h_shp.model_dump(),
                                            'method': 'container-surface-v2-hollow-card/1', 'state': 'STAGED',
                                            'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
                                            'source_sha256': graph.source_sha256, 'original_owner': 'source-plate',
                                            'complete_owner_scope': True, 'mask_sha256': array_sha(h_mask.astype('uint8')),
                                            'owner_evidence': {'file': hpf.name, 'sha256': digest(hpf), 'method': 'source-sampled-parent-backing/1'},
                                        }
                                        graph.transactions.append(rec_h)
                                        graph.selected[h_sid] = rec_h
                                        staged_new_ids.append(h_sid)
                                        hollow_promoted = True
                            if not hollow_promoted:
                                rgba[interior_solid, :3] = acrop[interior_solid]
                                rgba[interior_solid, 3] = 255
                                fg_local |= enclosed
                if hollow_promoted:
                    continue
                if not hollow_ok:
                    # Compact foreground corner decoration inside a clean larger container (e.g. subtle banner wave)
                    if w * h <= 22000 and parent_err <= 3.5 and enclosing_parents:
                        ep = max(enclosing_parents, key=lambda b: b[2] * b[3])
                        ax = max(ep[0] + 2, x - 2)
                        ay = max(ep[1] + 2, y - 2)
                        px1_c = min(ep[0] + ep[2] - 2, x + w + 2)
                        py1_c = min(ep[1] + ep[3] - 2, y + h + 2)
                        aw, ah = px1_c - ax, py1_c - ay
                        if aw < 14 or ah < 14 or (rectangle([ax, ay, aw, ah], size) & unresolved_guard).any():
                            continue
                        acrop = work_plate[ay:ay + ah, ax:ax + aw]
                        parent_patch_a = np.broadcast_to(parent_uint8.astype(float), (ah, aw, 3))
                        surf_excl_d = (surface_only_claimed | surface_claimed_mask | container_asset_mask)[ay:ay + ah, ax:ax + aw]
                        fg_local = (np.abs(acrop.astype(float) - parent_patch_a).max(2) > 4.0) & (~surf_excl_d)
                        if int(fg_local.sum()) < 24:
                            continue
                        rgba = extract_rgba(acrop, parent_patch_a, fg_local)
                        is_fg_decor = True
                    else:
                        continue

            alpha_arr = rgba[..., 3]
            vis_local = alpha_arr > 0
            opaque_local = alpha_arr >= 200
            total_px = max(1, int(alpha_arr.size))
            trans_frac = 1.0 - float((alpha_arr >= 8).sum()) / float(total_px)
            vis_frac = float(vis_local.sum()) / float(total_px)
            opaque_frac_vis = float(opaque_local.sum()) / float(max(1, int(vis_local.sum())))
            if aw < 14 or ah < 14 or _matches_skip_box([ax, ay, aw, ah]):
                continue
            if int(vis_local.sum()) < 12 or trans_frac >= 0.94 or vis_frac < 0.20 or opaque_frac_vis < 0.15:
                continue
            full_vis = np.zeros((h_img, w_img), bool)
            full_vis[ay:ay + ah, ax:ax + aw] = vis_local
            a_mask = full_vis & ~already_claimed
            if int(a_mask.sum()) < 12:
                continue

            while f'a-c{c_seq:02d}' in used_ids:
                c_seq += 1
            aid = f'a-c{c_seq:02d}'
            c_seq += 1
            if aid in skip or (wanted_ids is not None and aid not in wanted_ids):
                continue

            kind_str = 'decoration' if (cand_kind in ('line', 'tick') or is_fg_decor) else 'illustration'
            c_obj = ClosedObject(
                id=aid,
                kind=kind_str,
                bbox=[ax, ay, aw, ah],
                layers=['layer-00.png'],
                components=['whole'],
                parts=[{'name': 'whole', 'bbox': [ax, ay, aw, ah], 'layers': ['layer-00.png']}],
                exclusions=[],
                replaces=[],
                required_owners=[],
                text_policy='exclude_independent_text',
                intrinsic_text='',
                description=f'whole independent container {cand_kind}',
                prompt_en=f'whole independent container {cand_kind}',
            )
            fused_try = fuse_incremental_scene(
                baseline,
                base_graph=graph,
                added_assets=[c_obj],
                background_hex=canvas_hex,
            )
            if fused_try.ownership.get(aid) != 'RESOLVED':
                continue

            work_plate[ay:ay + ah, ax:ax + aw][vis_local] = parent_uint8
            already_claimed |= a_mask
            if not is_fg_decor:
                container_asset_mask |= a_mask
            claimed_child_ids.update(direct_oids)
            used_ids.add(aid)

            png_file = output / f'{aid}.png'
            Image.fromarray(rgba).save(png_file)
            proof_file = output / f'{aid}-owner.npz'
            bpatch_a = np.broadcast_to(parent_uint8, (ah, aw, 3)).copy()
            np.savez_compressed(
                proof_file,
                mask=a_mask,
                restore_bbox=[ax, ay, aw, ah],
                backing_patch=bpatch_a,
            )
            existing_proofs[aid] = {
                'mask': a_mask,
                'restore_bbox': [ax, ay, aw, ah],
                'backing_patch': bpatch_a.astype(float),
            }
            for oid_ov, pinfo_ov in existing_proofs.items():
                if oid_ov == aid or oid_ov not in fused_try.selected:
                    continue
                rx_o, ry_o, rw_o, rh_o = pinfo_ov['restore_bbox']
                ox0, oy0 = max(ax, rx_o), max(ay, ry_o)
                ox1, oy1 = min(ax + aw, rx_o + rw_o), min(ay + ah, ry_o + rh_o)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                sl_a_o = (slice(oy0 - ay, oy1 - ay), slice(ox0 - ax, ox1 - ax))
                sl_r_o = (slice(oy0 - ry_o, oy1 - ry_o), slice(ox0 - rx_o, ox1 - rx_o))
                sl_g_o = (slice(oy0, oy1), slice(ox0, ox1))
                prot_px = opaque_local[sl_a_o] & pinfo_ov['mask'][sl_g_o]
                if prot_px.any():
                    backed_by_surface.setdefault(oid_ov, np.zeros((rh_o, rw_o), dtype=bool))[sl_r_o] |= prot_px
            graph = fused_try
            record = {
                'id': aid,
                'kind': 'asset',
                'container_layer': (cand_kind != 'asset_curve') and (not is_fg_decor),
                'bbox': [ax, ay, aw, ah],
                'restore_bbox': [ax, ay, aw, ah],
                'payload': {'method': 'cleaned-plate-container-unmix/1'},
                'state': 'STAGED',
                'quality': 'REVIEW_REQUIRED',
                'human_acceptance': False,
                'source_sha256': graph.source_sha256,
                'original_owner': 'source-plate',
                'complete_owner_scope': True,
                'mask_sha256': array_sha(a_mask.astype('uint8')),
                'asset_reference': {
                    'path': png_file.name,
                    'sha256': digest(png_file),
                    'source_sha256': graph.source_sha256,
                    'bbox': [ax, ay, aw, ah],
                    'crop_offset': [ax, ay],
                },
                'owner_evidence': {
                    'file': proof_file.name,
                    'sha256': digest(proof_file),
                    'method': 'source-derived-backing-and-ink/1',
                },
            }
            graph.transactions.append(record)
            graph.selected[aid] = record
            staged_new_ids.append(aid)

    graph, s_seq = _apply_isomorphic_sibling_consistency(
        graph=graph,
        baseline=baseline,
        candidates=candidates,
        work_plate=work_plate,
        canvas_field=canvas_field,
        canvas_hex=canvas_hex,
        size=size,
        unresolved_guard=unresolved_guard,
        already_claimed=already_claimed,
        surface_claimed_mask=surface_claimed_mask,
        existing_proofs=existing_proofs,
        backed_by_surface=backed_by_surface,
        used_ids=used_ids,
        staged_new_ids=staged_new_ids,
        s_seq=s_seq,
        output=output,
        refresh_fn=_refresh_overlying_backing_patches,
        skip_box_fn=_matches_skip_box,
    )

    post_folded_tids, post_removed_dots = _fold_aligned_bullet_dots_into_texts(graph, existing_proofs, output)
    folded_bullet_tids = [*pre_folded_tids, *post_folded_tids]
    removed_bullet_dots = pre_removed_dots | post_removed_dots
    if removed_bullet_dots:
        staged_new_ids = [sid for sid in staged_new_ids if sid not in removed_bullet_dots]
    if not staged_new_ids and not folded_bullet_tids:
        shutil.rmtree(output, ignore_errors=True)
        return baseline / 'slideir.json', []
    attach_bar_groups(graph.selected, bar_series)
    attach_card_groups(graph.selected, size, unresolved_guard)

    # Assign explicit outer-to-inner z values on surface shapes
    sorted_shapes = sorted(graph.surface.shapes, key=lambda s: -(s.bbox[2] * s.bbox[3]))
    z_map = {s.id: idx for idx, s in enumerate(sorted_shapes, 1)}
    for s in graph.surface.shapes:
        s.z = z_map[s.id]
        if s.id in graph.selected and graph.selected[s.id].get('kind') == 'surface':
            graph.selected[s.id]['payload'] = s.model_dump()

    plate_rgba = np.dstack([work_plate, np.full((h_img, w_img), 255, dtype=np.uint8)])
    Image.fromarray(plate_rgba).save(output / 'source-plate.png')
    graph.raster_backing = {
        'path': 'source-plate.png',
        'sha256': digest(output / 'source-plate.png'),
        'source_sha256': graph.source_sha256,
        'bbox': [0, 0, *graph.image_size],
    }

    if (baseline / 'ownership.npz').is_file() and (baseline / 'ownership.json').is_file():
        with np.load(baseline / 'ownership.npz', allow_pickle=False) as ow_data:
            ownership_map = ow_data['ownership'].copy()
            uncertain_text = ow_data['uncertain_text'].copy()
        ownership_map[bullet_claimed_mask] = 1
        ownership_map[surface_claimed_mask] = 2
        ownership_map[container_asset_mask] = 0
        np.savez_compressed(output / 'ownership.npz', ownership=ownership_map, uncertain_text=uncertain_text)
        ow_meta = json.loads((baseline / 'ownership.json').read_text('utf8'))
        ow_meta['map_sha256'] = digest(output / 'ownership.npz')
        write(output / 'ownership.json', ow_meta)

    for oid, rec in graph.selected.items():
        ref = rec.get('owner_evidence')
        if isinstance(ref, dict) and ref.get('file'):
            pfile = output / ref['file']
            assert pfile.is_file() and digest(pfile) == ref.get('sha256'), (
                f'owner proof sha mismatch for {oid}: {ref.get("file")}'
            )

    ir = adapt(graph, output)
    write(output / 'scene.json', graph.model_dump())
    write(output / 'slideir.json', ir)
    return output / 'slideir.json', staged_new_ids
