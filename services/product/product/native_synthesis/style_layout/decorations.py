"""Style layout: decorations."""
from __future__ import annotations

from ..core.color_lab import parse_hex as _parse_hex
from ..core.color_lab import rel_lum as _rel_lum
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import delta_e_rgb
from ..cv_anchors import lab_chroma
from ..cv_anchors import measure_boundary_de2000
from ..cv_anchors import rgb_to_lab
from collections.abc import Sequence
import copy
import cv2
import hashlib
import math
import numpy as np
from .typography_primitives import (_hex)
from .containment_dag import (crossing_frames)


def _measure_container_tone(
    source_rgb: np.ndarray,
    bbox: Sequence[float],
    fg_excl: np.ndarray | None = None,
    *,
    is_ellipse: bool = False,
    src_lab: np.ndarray | None = None,
) -> tuple[str, np.ndarray]:
    """Polarity-agnostic container surface measurement in sRGB & CIELAB.
    Never expands thin bars into exterior sky and never drops dark pixels on bright charts."""
    h_img, w_img = source_rgb.shape[:2]
    x0 = max(0, int(round(float(bbox[0]))))
    y0 = max(0, int(round(float(bbox[1]))))
    x1 = min(w_img, max(x0 + 1, int(round(float(bbox[0]) + float(bbox[2])))))
    y1 = min(h_img, max(y0 + 1, int(round(float(bbox[1]) + float(bbox[3])))))
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    lab_full = src_lab if src_lab is not None else rgb_to_lab(source_rgb)

    if min(bw, bh) <= 20:
        # Sample strictly INSIDE [x0:x1, y0:y1], using exterior ring ONLY as contrast reference
        sub_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32)
        sub_lab = lab_full[y0:y1, x0:x1]
        excl_b = fg_excl[y0:y1, x0:x1] if fg_excl is not None else np.zeros((bh, bw), dtype=bool)
        unmasked_m = ~excl_b
        pts_rgb = sub_rgb[unmasked_m] if int(unmasked_m.sum()) >= max(6, int(0.25 * bw * bh)) else sub_rgb.reshape(-1, 3)
        pts_lab = sub_lab[unmasked_m] if int(unmasked_m.sum()) >= max(6, int(0.25 * bw * bh)) else sub_lab.reshape(-1, 3)

        wx0, wy0 = max(0, x0 - 8), max(0, y0 - 8)
        wx1, wy1 = min(w_img, x1 + 8), min(h_img, y1 + 8)
        ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
        ring_m[max(0, y0 - wy0 - 1):min(wy1 - wy0, y1 - wy0 + 1), max(0, x0 - wx0 - 1):min(wx1 - wx0, x1 - wx0 + 1)] = False
        win_lab = lab_full[wy0:wy1, wx0:wx1]
        if int(ring_m.sum()) >= 8 and len(pts_lab) >= 4:
            ext_lab = np.median(win_lab[ring_m], axis=0)
            de_ext = delta_e_cie2000(pts_lab, ext_lab)
            if float(de_ext.max()) >= 5.0:
                core_m = de_ext >= np.percentile(de_ext, 50)
                if int(core_m.sum()) >= 3:
                    pts_rgb = pts_rgb[core_m]
                    pts_lab = pts_lab[core_m]

        med_rgb_b = np.median(pts_rgb, axis=0) if len(pts_rgb) else np.array([128.0, 128.0, 128.0], dtype=np.float32)
        med_lab_b = np.median(pts_lab, axis=0) if len(pts_lab) else rgb_to_lab(med_rgb_b)
        L_b = float(med_lab_b[0])
        C_b = float(lab_chroma(med_lab_b))
        if L_b < 58.0 or (C_b >= 34.0 and L_b < 78.0):
            return 'dark', med_rgb_b
        if L_b >= 80.0 and C_b < 24.0:
            return 'pale', med_rgb_b
        return 'mid', med_rgb_b

    patch = source_rgb[y0:y1, x0:x1].astype(np.float32)
    patch_lab = lab_full[y0:y1, x0:x1]
    excl = fg_excl[y0:y1, x0:x1] if fg_excl is not None else np.zeros((bh, bw), dtype=bool)

    if is_ellipse:
        gy, gx = np.mgrid[0:bh, 0:bw]
        cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
        rad = max(1.0, min(bw, bh) * 0.5)
        r_dist = np.hypot(gx - cx_l, gy - cy_l)
        interior = r_dist <= (rad * 0.80)
        clean_int = interior & (~excl) & (r_dist >= rad * 0.32)
        if int(clean_int.sum()) < 20:
            clean_int = interior & (~excl)
        if int(clean_int.sum()) < 16:
            clean_int = interior & (r_dist >= rad * 0.45)
        if int(clean_int.sum()) < 8:
            clean_int = interior
    else:
        pad = min(4, max(1, min(bw, bh) // 6))
        interior = np.zeros((bh, bw), dtype=bool)
        interior[pad:max(pad + 1, bh - pad), pad:max(pad + 1, bw - pad)] = True
        clean_int = interior & (~excl)
        if int(clean_int.sum()) < 16:
            clean_int = interior

    pts = patch[clean_int]
    pts_l = patch_lab[clean_int]
    if len(pts) == 0:
        med_all = np.median(patch.reshape(-1, 3), axis=0)
        return ('dark' if _rel_lum(med_all) < 0.35 else 'pale'), med_all

    med_rgb = np.median(pts, axis=0)
    med_lab = np.median(pts_l, axis=0)
    L_val = float(med_lab[0])
    C_val = float(lab_chroma(med_lab))
    if L_val < 58.0 or (C_val >= 34.0 and L_val < 78.0):
        return 'dark', med_rgb
    if L_val >= 80.0 and C_val < 24.0:
        return 'pale', med_rgb
    return 'mid', med_rgb


def _render_analytic_style_patch(
    bw: int,
    bh: int,
    style: dict,
    backdrop_rgb: np.ndarray,
) -> np.ndarray:
    """Synthesize `(bh, bw, 3)` float32 RGB surface predicted by `style` over `backdrop_rgb`."""
    fg = style.get('fill_gradient')
    if fg and fg.get('stops') and len(fg['stops']) >= 2:
        ang = float(fg.get('angle_deg', 90.0)) % 360.0
        gy, gx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        if abs(ang - 90.0) <= 1e-2:
            u = gy / max(1.0, float(bh - 1))
        elif abs(ang) <= 1e-2 or abs(ang - 360.0) <= 1e-2:
            u = gx / max(1.0, float(bw - 1))
        else:
            rad = math.radians(ang)
            proj = (gx - 0.5 * (bw - 1)) * math.cos(rad) + (gy - 0.5 * (bh - 1)) * math.sin(rad)
            p_min, p_max = float(proj.min()), float(proj.max())
            u = (proj - p_min) / max(1e-5, p_max - p_min)
        u = np.clip(u, 0.0, 1.0)
        stops = fg['stops']
        s0, s1 = stops[0], stops[-1]
        c0 = np.asarray(_parse_hex(s0.get('color')) or (255, 255, 255), dtype=np.float32)
        c1 = np.asarray(_parse_hex(s1.get('color')) or (255, 255, 255), dtype=np.float32)
        op0 = float(s0.get('opacity', style.get('fill_opacity', 1.0)))
        op1 = float(s1.get('opacity', style.get('fill_opacity', 1.0)))
        col_u = c0[None, None, :] * (1.0 - u[..., None]) + c1[None, None, :] * u[..., None]
        op_u = op0 * (1.0 - u[..., None]) + op1 * u[..., None]
        return np.broadcast_to(col_u * op_u + backdrop_rgb * (1.0 - op_u), (bh, bw, 3)).astype(np.float32).copy()

    fill_rgb = np.asarray(_parse_hex(style.get('fill')) or (255, 255, 255), dtype=np.float32)
    op = float(style.get('fill_opacity', 1.0))
    return np.broadcast_to(fill_rgb[None, None, :] * op + backdrop_rgb * (1.0 - op), (bh, bw, 3)).astype(np.float32).copy()


_OFFICE_SHADOW_KERNEL = {
    0: [],
    4: [0.3431, 0.1225, 0.0245],
    8: [0.4167, 0.2941, 0.1716, 0.098, 0.049, 0.0245],
    12: [0.4412, 0.3431, 0.2696, 0.1961, 0.1225, 0.0735, 0.049, 0.0245, 0.0245],
    16: [0.4657, 0.3922, 0.3186, 0.2451, 0.1961, 0.1471, 0.1225, 0.0735, 0.049, 0.0245, 0.0245, 0.0245],
    20: [
        0.4657,
        0.4167,
        0.3431,
        0.2941,
        0.2451,
        0.1961,
        0.1716,
        0.1225,
        0.098,
        0.0735,
        0.049,
        0.049,
        0.0245,
        0.0245,
    ],
    24: [
        0.4657,
        0.4167,
        0.3676,
        0.3431,
        0.2941,
        0.2451,
        0.2206,
        0.1716,
        0.1471,
        0.1225,
        0.098,
        0.0735,
        0.049,
        0.049,
        0.0245,
        0.0245,
        0.0245,
    ],
}


def _edge_strips(rgb, excluded, shape, depths):
    """Sample parallel normals; each row is an independent tangent position."""
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    for side in ('top', 'bottom', 'left', 'right'):
        horizontal = side in ('top', 'bottom')
        length = w if horizontal else h
        inset = max(3, int(length * 0.2), int(shape.corner_radius_px or 0) + 2)
        along = np.arange(inset, length - inset)[:, None]
        if len(along) < 6:
            continue
        if horizontal:
            xx = x + along
            yy = y - depths - 1 if side == 'top' else y + h + depths
        else:
            yy = y + along
            xx = x - depths - 1 if side == 'left' else x + w + depths
        yy, xx = np.broadcast_arrays(yy, xx)
        if xx.min() < 0 or yy.min() < 0 or xx.max() >= rgb.shape[1] or yy.max() >= rgb.shape[0]:
            continue
        valid = ~excluded[yy, xx].any(axis=1)
        if valid.sum() >= 6:
            yield side, rgb[yy[valid], xx[valid]].astype(float)


def _ridge_outline(rgb, excluded, shape):
    votes = {}
    depths = np.arange(-7, 7)
    for side, strip in _edge_strips(rgb, excluded, shape, depths):
        train = np.median(strip[::2], axis=0)
        held = np.median(strip[1::2], axis=0)
        noise = np.median(np.abs(strip[:, :2] - train[:2])) + 0.05
        best = None
        for start in range(3, 10):
            for width in (1, 2):
                end = start + width
                # Extrapolate the outer slow trend through the candidate band.
                inner = np.median(train[:start], axis=0)
                outer = train[end] + (train[end] - train[end + 1]) * (width + 1) / 2
                peak = train[start:end].mean(axis=0)
                # Both immediate neighbors must return to their fitted side of the step.
                if np.linalg.norm(train[start - 1] - inner) > max(2.0, 3 * noise) or np.linalg.norm(
                    train[end] - outer
                ) > max(2.0, 3 * noise):
                    continue
                if np.dot(peak - inner, peak - outer) <= 0:
                    continue
                contrast = min(float(delta_e_rgb(peak, inner)), float(delta_e_rgb(peak, outer)))
                if contrast < max(1.0, 3 * np.median(np.abs(np.diff(rgb_to_lab(train[:3]), axis=0)))):
                    continue
                baseline = np.minimum(
                    abs(held[start:end] - inner).mean(axis=1), abs(held[start:end] - outer).mean(axis=1)
                ).mean()
                improvement = baseline - abs(held[start:end] - peak).mean()
                if (
                    improvement > noise
                    and improvement >= 0.2 * baseline
                    and (best is None or improvement * width > best[0])
                ):
                    best = improvement * width, width, peak
        if best:
            votes[side] = best
    if len(votes) < 2:
        return None
    for a, b in [('top', 'bottom'), ('left', 'right')]:
        if (
            a in votes
            and b in votes
            and (votes[a][1] != votes[b][1] or delta_e_rgb(votes[a][2], votes[b][2]) > 3.5)
        ):
            return None
    colors = [v[2] for v in votes.values()]
    return {
        'color': _hex(np.median(colors, axis=0)),
        'width_pt': 0.75 * float(np.median([v[1] for v in votes.values()])),
    }


def _card_decoration(rgb, shape, excluded, style):
    """Return source-owned decor pixels in a tight ROI and a safe rendering choice."""
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    height, width = rgb.shape[:2]
    x0, y0 = max(0, x - 52), max(0, y - 52)
    x1, y1 = min(width, x + w + 52), min(height, y + h + 52)
    if x0 >= x1 or y0 >= y1:
        return {}
    yy, xx = np.mgrid[y0:y1, x0:x1]
    core = (xx >= x) & (xx < x + w) & (yy >= y) & (yy < y + h)
    if shape.geometry == 'roundRect' and shape.corner_radius_px:
        radius = min(shape.corner_radius_px, w / 2, h / 2)
        core &= (
            np.hypot(
                np.maximum(0, abs(xx + 0.5 - x - w / 2) - w / 2 + radius),
                np.maximum(0, abs(yy + 0.5 - y - h / 2) - h / 2 + radius),
            )
            <= radius
        )
    crop = rgb[y0:y1, x0:x1]
    blocked = excluded[y0:y1, x0:x1]
    support = np.zeros_like(core)
    record = {}
    if style.get('line'):
        rim = core & ~(cv2.erode(core.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)) & ~blocked
        color = _parse_hex(style['line'].get('color'))
        if color and rim.any():
            support[rim] = delta_e_rgb(crop[rim], color) <= 3.5
    # Outward distances include a far band beyond twice the largest fitted blur.
    profiles = {}
    backgrounds = {}
    dark_evidence = False
    # Estimate each normal against its own far band. A gradual change along the
    # card edge is part of the background and does not invalidate that normal.
    for distance in (52, 36, 28, 20, 16, 12):
        for side, strip in _edge_strips(rgb, excluded, shape, np.arange(distance)):
            if side in profiles:
                continue
            far = np.median(strip[:, -4:], axis=1)
            profile = np.median(strip - far[:, None, :], axis=0)
            if np.percentile(abs(profile[-4:]), 95) > 3 or profile.mean() > 1:
                continue
            # Ignore normals which pass the clean backing and run into a second edge.
            level = profile.mean(axis=1)
            if np.max(level[3:]) - level[-1] > 3 or np.any(level[8:] < level[:4].min() - 2):
                continue
            backgrounds[side] = np.median(far, axis=0)
            profiles[side] = profile
            dark_evidence |= np.square(profile[1:]).sum() >= 4 and profile[1:8].mean() < -1.0
    if len(profiles) >= 2:
        baseline = np.stack(list(backgrounds.values())).mean(axis=0)
        # Two independent long normals suffice when a page edge or neighbor
        # truncates a third. A short direction must not cap every blur candidate.
        usable_depth = sorted((len(profile) for profile in profiles.values()), reverse=True)[1]
        fit_sides = list(profiles)
        depth = min(32, min(len(profiles[side]) for side in fit_sides) - 4)
        observed = np.stack([profiles[side][:depth] for side in fit_sides])
        best = None
        # A measured edge can be one pixel inside the actual outline. The solid
        # outline is not a sample of the exterior shadow response.
        use = np.ones((*observed.shape[:2], 1), bool)
        use[:, 0, 0] = observed[:, 0].mean(axis=1) <= observed[:, 1].mean(axis=1) + 1
        energy = np.square(observed * use).sum()
        if energy >= 4 and np.max(abs(observed)) >= 1:
            for blur, half in _OFFICE_SHADOW_KERNEL.items():
                if usable_depth <= 2 * blur:
                    continue
                right = np.pad(half, (0, 64 - len(half)))
                kernel = np.r_[1 - right[::-1], right]
                for dx in (-3, 0, 3):
                    for dy in (0, 1, 2, 3, 4, 6):
                        shifts = {'top': -dy, 'bottom': dy, 'left': -dx, 'right': dx}
                        for alignment in (-1, 0, 1):
                            weights = np.array([kernel[64 + np.arange(depth) - shifts[side] - alignment] for side in fit_sides])[
                                :, :, None
                            ]
                            weights = weights * use
                            norm = np.square(weights).sum()
                            if norm <= 0:
                                continue
                            delta = (weights * observed).sum(axis=(0, 1)) / norm
                            error = np.square((observed - weights * delta) * use).sum()
                            if best is None or error < best[0]:
                                best = error, blur, dx, dy, alignment, delta
        if best is not None:
            err, blur, dx, dy, alignment, delta = best
            opacity = float(
                max(np.max(-delta / np.maximum(baseline, 1)), 0.02)
            )
            color = np.clip(baseline + delta / opacity, 0, 255)
            neutral = np.ptp(delta) <= max(4.0, abs(delta).max() * 0.3)
            # Alpha/color are underdetermined: a mildly tinted darkening can be
            # represented by a pale, higher-alpha shadow with identical RGB delta.
            # Do not use this ambiguity to explain any brightening channel.
            if not neutral and float(delta.max()) <= 0:
                for candidate_opacity in (0.15, 0.25, 0.4, 0.65):
                    if float(lab_chroma(rgb_to_lab(color))) <= 35.0:
                        break
                    if candidate_opacity > opacity:
                        opacity = candidate_opacity
                        color = np.clip(baseline + delta / opacity, 0, 255)
            shifts = {'top': -dy, 'bottom': dy, 'left': -dx, 'right': dx}
            half = np.pad(_OFFICE_SHADOW_KERNEL[blur], (0, 64 - len(_OFFICE_SHADOW_KERNEL[blur])))
            kernel = np.r_[1 - half[::-1], half]
            prediction = np.stack(
                [
                    backgrounds[side] + kernel[64 + np.arange(depth) - shifts[side] - alignment, None] * delta
                    for side in fit_sides
                ]
            )
            actual = np.stack([backgrounds[side] + profiles[side][:depth] for side in fit_sides])
            de95 = np.percentile(delta_e_rgb(prediction.clip(0, 255), actual)[use[:, :, 0]], 95)
            fitted_samples = observed[use[:, :, 0]]
            mild_tint = fitted_samples.max() <= 4 and np.ptp(fitted_samples, axis=1).max() <= 24
            if (dark_evidence and (neutral or mild_tint) and delta.mean() < 0
                    and float(delta.max()) <= 3.0 and opacity <= 0.65
                    and (neutral or float(lab_chroma(rgb_to_lab(color))) <= 35.0)
                    and err <= 0.75 * energy and de95 <= 3.5):
                record['fitted_shadow'] = True
                style['shadow'] = {
                    'color': _hex(color),
                    'opacity': min(1.0, opacity),
                    'blur_px': blur,
                    'offset_x_px': dx,
                    'offset_y_px': dy,
                }
                dist = np.hypot(
                    np.maximum.reduce([x + dx - xx, xx - (x + w - 1 + dx), np.zeros_like(xx)]),
                    np.maximum.reduce([y + dy - yy, yy - (y + h - 1 + dy), np.zeros_like(yy)]),
                )
                support |= (
                    ~core
                    & ~blocked
                    & (dist <= max(1, len(_OFFICE_SHADOW_KERNEL[blur])))
                    & (np.abs(crop - baseline).max(axis=2) >= 1)
                )
            elif (
                not neutral
                and (shape.geometry == 'rect' or (shape.geometry == 'roundRect' and shape.corner_radius_px))
                and len(profiles) == 4
                and np.ptp(list(backgrounds.values()), axis=0).max() <= 2
            ):
                # Require a single connected, narrow glow against a uniform backing.
                outside = ~core & (abs(crop - baseline).max(axis=2) > 2)
                count, labels = cv2.connectedComponents((outside | core).astype(np.uint8))
                connected = labels == labels[core][0] if core.any() else core
                flat = style.get('fill') and style.get('fill') != 'none' and not style.get('fill_gradient')
                if flat and (core & ~blocked).any():
                    # Only registered ink and overlays can be discarded inside a
                    # solid card. Preserve an ambiguous interior as a native gap.
                    flat = np.percentile(delta_e_rgb(crop[core & ~blocked], _parse_hex(style['fill'])), 95) <= 3.5
                if (
                    flat
                    and count == 2
                    and outside.any()
                    and not (blocked & outside).any()
                    and not (outside[[0, -1]].any() or outside[:, [0, -1]].any())
                ):
                    # Solve the minimum valid matte against the known background.
                    diff = crop.astype(float) - baseline
                    alpha = (
                        np.maximum(-diff / np.maximum(baseline, 1), diff / np.maximum(255 - baseline, 1))
                        .max(axis=2)
                        .clip(0, 1)
                    )
                    rgba = np.zeros((*core.shape, 4), np.uint8)
                    rgba[:, :, :3] = np.clip(
                        baseline + diff / np.maximum(alpha[:, :, None], 1 / 255), 0, 255
                    ).round()
                    rgba[:, :, 3] = np.where(outside, (alpha * 255).round(), 0)
                    rgba[core] = [*_parse_hex(style['fill']), 255]
                    by, bx = np.where(core | outside)
                    cut = rgba[by.min() : by.max() + 1, bx.min() : bx.max() + 1].copy()
                    a = cut[:, :, 3]
                    if (
                        min(a.shape) >= 14
                        and np.mean(a < 8) < 0.88
                        and (a >= 200).sum() / max(1, (a > 0).sum()) >= 0.35
                    ):
                        support |= outside & connected
                        record.update(
                            card_rgba=cut,
                            card_bbox=[int(x0 + bx.min()), int(y0 + by.min()), cut.shape[1], cut.shape[0]],
                        )
    if (shape.has_shadow or dark_evidence) and 'card_rgba' not in record and not record.get('fitted_shadow'):
        record['diagnostic'] = 'unfitted_shadow_gap'
    by, bx = np.where(support)
    if len(by):
        roi = (int(x0 + bx.min()), int(y0 + by.min()), int(bx.max() - bx.min() + 1), int(by.max() - by.min() + 1))
        mask = support[by.min() : by.max() + 1, bx.min() : bx.max() + 1].copy()
    else:
        roi = (x0, y0, 0, 0)
        mask = np.empty((0, 0), bool)
    record.update(
        roi_bbox=roi, local_bool_mask=mask, digest=hashlib.sha256(str(roi).encode() + mask.tobytes()).hexdigest()
    )
    return record


def measure_decoration(rgb, shape, blueprint, ink, style, previous=None, locks=None):
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    x0, y0 = max(0, x - 52), max(0, y - 52)
    x1, y1 = min(rgb.shape[1], x + w + 52), min(rgb.shape[0], y + h + 52)
    excluded = ink.copy()
    for peer in [*blueprint.shapes, *blueprint.visual_assets]:
        if peer.id == shape.id or _inter(shape.bbox, peer.bbox) >= 0.95 * shape.bbox[2] * shape.bbox[3]:
            continue
        px, py, pw, ph = [int(round(v)) for v in peer.bbox]
        excluded[max(0, py - 4) : max(0, py + ph + 4), max(0, px - 4) : max(0, px + pw + 4)] = True
    crop = np.s_[y0:y1, x0:x1]
    signature = hashlib.sha256(rgb[crop].tobytes() + excluded[crop].tobytes())
    crossing_headers = [
        header
        for header in blueprint.shapes
        if (header.fill_mode == 'none' or header.fill_opacity < 0.9) and crossing_frames(header, [shape])
    ]

    signature.update(
        repr(
            (
                shape.bbox,
                shape.geometry,
                shape.role,
                shape.stroke_color,
                shape.stroke_width_pt,
                [(header.id, header.bbox) for header in crossing_headers],
                shape.has_shadow,
                shape.corner_radius_px,
                style.get('fill'),
                style.get('fill_gradient'),
            )
        ).encode()
    )
    fingerprint = signature.hexdigest()
    if previous and previous.get('fingerprint') == fingerprint:
        for field in ('line', 'shadow'):
            style.pop(field, None)
            if previous.get(field):
                style[field] = copy.deepcopy(previous[field])
        reused = copy.deepcopy(previous)
        reused['locks'] = sorted((locks or {}).get(shape.id, ()))
        return reused

    def suppress_unsupported_cut():
        line = style.get('line') or {}
        colour = _parse_hex(line.get('color'))
        if not crossing_headers or not colour or shape.stroke_color:
            return
        for header in crossing_headers:
            hx, hy, hw, hh = map(round, header.bbox)
            probes = []
            if hy + 3 <= y <= hy + hh - 3:
                probes.append(rgb[max(0, y - 1) : y + 2, max(0, hx + 3, x) : min(hx + hw - 3, x + w)])
            for edge in (x, x + w):
                if hx + 3 <= edge <= hx + hw - 3:
                    probes.append(rgb[max(0, hy + 3, y) : min(hy + hh - 3, y + h), max(0, edge - 1) : edge + 2])
            if any(band.size for band in probes) and not any(
                band.size and (delta_e_rgb(band, colour) <= 4).mean() >= 0.15 for band in probes
            ):
                style.pop('line', None)
                break

    record = {}
    if shape.role in ('card', 'subcard'):
        if min(w, h) >= 18 and not shape.stroke_color:
            style.pop('line', None)
            line = _ridge_outline(rgb, excluded, shape)
            if line:
                style['line'] = line
        suppress_unsupported_cut()
        record = _card_decoration(rgb, shape, excluded, style)
    else:
        suppress_unsupported_cut()
    if shape.role not in ('card', 'subcard') and style.get('line') and w > 0 and h > 0:
        left, top = max(0, x), max(0, y)
        right, bottom = min(rgb.shape[1], x + w), min(rgb.shape[0], y + h)
        line_color = _parse_hex(style['line'].get('color'))
        if line_color and right > left and bottom > top:
            roi = (left, top, right - left, bottom - top)
            local = np.s_[top:bottom, left:right]
            mask = (~excluded[local]) & (delta_e_rgb(rgb[local], line_color) <= 3.5)
            if shape.geometry != 'line' and min(w, h) > 4:
                mask[2:-2, 2:-2] = False
            record.update(
                roi_bbox=roi,
                local_bool_mask=mask,
                digest=hashlib.sha256(str(roi).encode() + mask.tobytes()).hexdigest(),
            )
    if 'roi_bbox' not in record:
        record.update(
            roi_bbox=(x0, y0, 0, 0),
            local_bool_mask=np.empty((0, 0), bool),
            digest=hashlib.sha256(str((x0, y0, 0, 0)).encode()).hexdigest(),
        )
    record.update(
        id=shape.id,
        fingerprint=fingerprint,
        source_roi_sha256=hashlib.sha256(rgb[crop].tobytes()).hexdigest(),
        fill=style.get('fill'),
        fill_gradient=copy.deepcopy(style.get('fill_gradient')),
        measurement_bbox=list(shape.bbox),
        geometry=shape.geometry,
        confidence='source_supported' if record['local_bool_mask'].any() else 'no_decoration_support',
        locks=sorted((locks or {}).get(shape.id, ())),
        line=style.get('line'),
        shadow=style.get('shadow'),
    )
    return record


def _measure_icon_pad_contrast(s, va, pcard, src_lab, excl_pads, w_img, h_img):
    bde = measure_boundary_de2000(src_lab, s.bbox, excl_pads, is_ellipse=(s.geometry == 'ellipse'))
    pc_x0 = max(0, int(round(pcard.bbox[0] + 5.0)))
    pc_y0 = max(0, int(round(pcard.bbox[1] + 5.0)))
    pc_x1 = min(w_img, int(round(pcard.bbox[0] + pcard.bbox[2] - 5.0)))
    pc_y1 = min(h_img, int(round(pcard.bbox[1] + pcard.bbox[3] - 5.0)))
    ux0 = min(s.bbox[0], va.bbox[0])
    uy0 = min(s.bbox[1], va.bbox[1])
    ux1 = max(s.bbox[0] + s.bbox[2], va.bbox[0] + va.bbox[2])
    uy1 = max(s.bbox[1] + s.bbox[3], va.bbox[1] + va.bbox[3])
    pad_vs_card_de = bde
    if pc_x1 - pc_x0 >= 32 and pc_y1 - pc_y0 >= 24:
        card_sub_lab = src_lab[pc_y0:pc_y1, pc_x0:pc_x1]
        card_non_ink = ~excl_pads[pc_y0:pc_y1, pc_x0:pc_x1]
        # Mask out ±24px around union(pad, icon) to get pure parent-card reference surface
        ref_m = card_non_ink.copy()
        ex0 = max(0, int(round(ux0 - 24.0)) - pc_x0)
        ey0 = max(0, int(round(uy0 - 24.0)) - pc_y0)
        ex1 = min(pc_x1 - pc_x0, int(round(ux1 + 24.0)) - pc_x0)
        ey1 = min(pc_y1 - pc_y0, int(round(uy1 + 24.0)) - pc_y0)
        ref_m[ey0:ey1, ex0:ex1] = False
        band_y0 = max(0, int(round(uy0 - 16.0)) - pc_y0)
        band_y1 = min(pc_y1 - pc_y0, int(round(uy1 + 16.0)) - pc_y0)
        band_ref_m = np.zeros_like(ref_m)
        band_ref_m[band_y0:band_y1, :] = ref_m[band_y0:band_y1, :]
        use_ref_m = band_ref_m if int(band_ref_m.sum()) >= 40 else ref_m

        if int(use_ref_m.sum()) >= 24:
            card_ref_lab = np.median(card_sub_lab[use_ref_m], axis=0)
            cand_des: list[float] = []
            # Probe 1: non-ink ring around icon inside pcard (`va ± 14px`)
            rx0 = max(pc_x0, int(round(va.bbox[0] - 14.0)))
            ry0 = max(pc_y0, int(round(va.bbox[1] - 14.0)))
            rx1 = min(pc_x1, int(round(va.bbox[0] + va.bbox[2] + 14.0)))
            ry1 = min(pc_y1, int(round(va.bbox[1] + va.bbox[3] + 14.0)))
            if rx1 > rx0 + 8 and ry1 > ry0 + 8:
                r_non_ink = ~excl_pads[ry0:ry1, rx0:rx1]
                if int(r_non_ink.sum()) >= 16:
                    cand_des.append(float(delta_e_cie2000(np.median(src_lab[ry0:ry1, rx0:rx1][r_non_ink], axis=0), card_ref_lab)))
            # Probe 2: non-ink interior of `s ∩ pcard`
            sx0_c = max(pc_x0, int(round(s.bbox[0] + 3.0)))
            sy0_c = max(pc_y0, int(round(s.bbox[1] + 3.0)))
            sx1_c = min(pc_x1, int(round(s.bbox[0] + s.bbox[2] - 3.0)))
            sy1_c = min(pc_y1, int(round(s.bbox[1] + s.bbox[3] - 3.0)))
            if sx1_c > sx0_c + 8 and sy1_c > sy0_c + 8:
                s_non_ink = ~excl_pads[sy0_c:sy1_c, sx0_c:sx1_c]
                if int(s_non_ink.sum()) >= 16:
                    cand_des.append(float(delta_e_cie2000(np.median(src_lab[sy0_c:sy1_c, sx0_c:sx1_c][s_non_ink], axis=0), card_ref_lab)))
            if cand_des:
                pad_vs_card_de = max(cand_des)
    return bde, pad_vs_card_de
