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
        text_component = scenic_text_mask is not None and scenic_text_mask[comp].mean() >= .35
        if text_component:
            from ..core.color_lab import rgb_to_lab, delta_e_cie2000
            near_ring = (cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~rem
            if near_ring.sum() >= 12:
                work_lab = rgb_to_lab(out)
                local_ring = ring & (delta_e_cie2000(work_lab, np.median(work_lab[near_ring], axis=0)) <= 4.5)
                if local_ring.sum() >= 20:
                    ring = local_ring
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
            if not mp_cov_ok and not text_component and area >= 1200:
                sub_valid = comp & master_valid_mask
                sub_ring = (cv2.dilate(sub_valid.astype(np.uint8), k15) > 0) & ~rem & master_valid_mask
                if sub_valid.sum() >= 160 and sub_ring.sum() >= 20:
                    observed = out[sub_ring].astype(float)
                    predicted = master_plate[sub_ring].astype(float)
                    off = np.clip(np.median(observed - predicted, axis=0), -16, 16)
                    if np.abs(predicted + off - observed).mean() <= 7.5:
                        out[sub_valid] = np.clip(master_plate[sub_valid].astype(float) + off, 0, 255).round().astype(np.uint8)
                        rem[sub_valid] = False
                        comp = comp & rem
                        if not comp.any():
                            continue
                        ys_c, xs_c = np.nonzero(comp)
                        x0, y0 = int(xs_c.min()), int(ys_c.min())
                        bw, bh = int(xs_c.max()-x0+1), int(ys_c.max()-y0+1)
                        area = int(len(ys_c))
                        ring = (cv2.dilate(comp.astype(np.uint8), k15) > 0) & ~rem
                        if forbidden_donor_mask is not None:
                            ring &= ~forbidden_donor_mask
                        ry, rx = np.nonzero(ring)
                        if len(ry) < 20:
                            continue
                        ring_src = out[ry, rx].astype(np.float32)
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
                        and _cc_ns._consistent_donor_interior(matching[0][1], comp, ring, (x0, y0, bw, bh))
                        and _cc_ns._consistent_donor_interior(cand_d, comp, ring, (x0, y0, bw, bh))):
                    med_patch = np.clip(np.rint(0.5 * (d0 + dc + off_dc[None, None, :])), 0, 255).astype(np.uint8)
                    full_d = matching[0][1].copy()
                    full_d[y0:y0 + bh, x0:x0 + bw] = med_patch
                    chosen_donor = full_d
                    break

        # Single-donor check: allow dark-grid / textured plates whose interior gradient matches the boundary ring,
        # while rejecting isolated high-contrast sibling text/cards/lines/pins absent from the ring
        if chosen_donor is None:
            cand_d = matching[0][1]
            if _cc_ns._consistent_donor_interior(cand_d, comp, ring, (x0, y0, bw, bh)):
                chosen_donor = cand_d

        if chosen_donor is not None:
            out = _cc_ns._blend_donor_component(out, chosen_donor, comp, ring, (x0, y0, bw, bh))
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


def _try_layerd_base_fill(work, mask, layer_dir, *, prefixes=None, excluded=None, prefix_rgb=None, background_cache=None):
    prefixes = _cc_ns._load_layerd_prefix_composites(layer_dir, work) if prefixes is None else prefixes
    out, rem = work.copy(), mask.copy()
    if not prefixes or not mask.any():
        return out, rem
    work_f32 = work.astype(np.float32)
    prefix_rgb = {} if prefix_rgb is None else prefix_rgb
    background_cache = {} if background_cache is None else background_cache
    prepared = []
    for _, rgba in prefixes:
        if id(rgba) not in prefix_rgb:
            prefix_rgb[id(rgba)] = rgba[..., :3].astype(np.float32)
        prepared.append((rgba, prefix_rgb[id(rgba)]))
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), 8)
    for label in range(1, count):
        comp = labels == label
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~mask
        if excluded is not None:
            ring &= ~excluded
        if ring.sum() < 20:
            continue
        background = np.median(work_f32[ring], axis=0)
        # Uint8 colors and their half-integer medians have exact float32 squares.
        difference_rgb = work_f32 - background
        contrast = np.einsum('ijk,ijk->ij', difference_rgb, difference_rgb) >= 324.0
        for rgba, rgb in prepared:
            difference = np.abs(rgb[ring] - work[ring])
            if difference.mean() > 4.5 or np.percentile(difference, 95) > 12 or not (rgba[comp, 3] >= 245).all():
                continue
            unchanged_comp = ((rgb[comp] - work_f32[comp])**2).sum(axis=1) < 100.0
            if (contrast[comp] & unchanged_comp).mean() > .02:
                difference_rgb = rgb - work_f32
                suspect = contrast & (np.einsum('ijk,ijk->ij', difference_rgb, difference_rgb) < 100.0)
                _, cc, stats, _ = cv2.connectedComponentsWithStats(suspect.astype(np.uint8), 8)
                comp_ids = set(np.unique(cc[comp])) - set(np.unique(cc[ring])) - {0}
                if any(stats[k, cv2.CC_STAT_AREA] >= 12 for k in comp_ids):
                    continue
            # Reject duplicate foreground on the underlayer, including shifted ink.
            cache_key = (id(rgba), tuple(background))
            if cache_key not in background_cache:
                if len(background_cache) >= 16:
                    background_cache.clear()
                new_ink = ((rgb - background)**2).sum(axis=2) >= 324.0
                _, cc, stats, _ = cv2.connectedComponentsWithStats(new_ink.astype(np.uint8), 8)
                background_cache[cache_key] = (new_ink, cc, stats)
            _, cc, stats = background_cache[cache_key]
            comp_ids = set(np.unique(cc[comp])) - set(np.unique(cc[ring])) - {0}
            if any(stats[k, cv2.CC_STAT_AREA] >= 12 for k in comp_ids):
                continue
            offset = np.clip(np.median(work[ring].astype(float) - rgb[ring], axis=0), -6, 6)
            weight = cv2.GaussianBlur(comp.astype(np.float32), (7, 7), 1.0)
            ink = cv2.dilate(contrast.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            weight[comp & ink] = 1.0
            weight[~comp] = 0
            blend_weight = weight[comp, None]
            out[comp] = np.clip(out[comp] * (1 - blend_weight) + (rgb[comp] + offset) * blend_weight, 0, 255).astype(np.uint8)
            rem[comp] = False
            break
    return out, rem


def _pre_scrub_text_and_logos_with_layerd(src_rgb, prefixes, candidates, protect, seeds, neighbor_cores=None):
    work = src_rgb.copy()
    settled = np.zeros(src_rgb.shape[:2], bool)
    settled_ids = set()
    if not prefixes or not candidates:
        return work, settled, settled_ids
    src_f32 = src_rgb.astype(np.float32)
    gray = cv2.cvtColor(src_f32, cv2.COLOR_RGB2GRAY)
    hf_src = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
    prepared = []
    for below_z, rgba in prefixes:
        pref = rgba[..., :3].astype(np.float32)
        unchanged_base = ((pref - src_f32)**2).sum(axis=2) < 100.0
        gray_pref = cv2.cvtColor(pref, cv2.COLOR_RGB2GRAY)
        hf_pref = np.abs(gray_pref - cv2.GaussianBlur(gray_pref, (0, 0), 1.6))
        prepared.append((below_z, rgba, pref, unchanged_base, hf_pref))
    source_cache, background_cache = {}, {}
    prefix_rgb = {id(rgba): pref for _, rgba, pref, _, _ in prepared}
    for ident, box, pad in candidates:
        candidate = np.zeros_like(settled)
        _cc_ns._mask_bbox(candidate, box, pad=pad)
        candidate &= ~protect
        seed = np.zeros_like(settled)
        _cc_ns._mask_bbox(seed, box)
        if neighbor_cores is not None:
            candidate &= ~neighbor_cores
        if not candidate.any():
            continue
        ring = cv2.dilate(candidate.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~(candidate | seeds | protect)
        if ring.sum() < 20:
            continue
        background = np.median(src_f32[ring], axis=0)
        background_key = tuple(background)
        if background_key not in source_cache:
            # Bound retained full-frame maps on gradients with many ring colors.
            if len(source_cache) >= 4:
                source_cache.clear()
                background_cache.clear()
            contrast = ((src_f32 - background)**2).sum(axis=2) >= 324.0
            source_cache[background_key] = (contrast, {})
        contrast, unchanged_maps = source_cache[background_key]
        possible_stroke = seed & candidate & (hf_src > 10) & contrast
        stroke_count = possible_stroke.sum()
        if stroke_count >= 6:
            x, y, w, h = cv2.boundingRect(possible_stroke.astype(np.uint8))
            # Keep global labels; only crop the final 9px dilation with its halo.
            stroke_roi = np.s_[max(0,y-4):y+h+4, max(0,x-4):x+w+4]
        accepted = []
        for below_z, rgba, pref, unchanged_base, hf_pref in prepared:
            if stroke_count < 6:
                accepted.append((below_z, rgba))
                continue
            if id(rgba) not in unchanged_maps:
                unchanged = unchanged_base & contrast
                _, components = cv2.connectedComponents(unchanged.astype(np.uint8), 8)
                unchanged_maps[id(rgba)] = (unchanged, components)
            unchanged, components = unchanged_maps[id(rgba)]
            crossing = np.unique(components[ring & unchanged])
            continuous_line = unchanged[stroke_roi] & np.isin(components[stroke_roi], crossing[crossing != 0])
            # Reconstruct line continuity on the prefix: foreground text can
            # interrupt the source line and its blur affects neighboring pixels.
            cache_key = (id(rgba), background_key)
            if cache_key not in background_cache:
                if len(background_cache) >= 16:
                    background_cache.clear()
                pref_line = ((pref - background)**2).sum(axis=2) >= 324.0
                _, pref_cc, stats, _ = cv2.connectedComponentsWithStats(pref_line.astype(np.uint8), 8)
                background_cache[cache_key] = (pref_line, pref_cc, stats)
            pref_line, pref_cc, _ = background_cache[cache_key]
            ring_labels = np.unique(pref_cc[ring & pref_line])
            line_support = pref_line[stroke_roi] & np.isin(pref_cc[stroke_roi], ring_labels[ring_labels != 0])
            continuous_line |= cv2.dilate(line_support.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            old_stroke = possible_stroke[stroke_roi] & ~continuous_line
            if old_stroke.sum() >= 6:
                if (hf_pref[stroke_roi][old_stroke] > 6.5).mean() > .04 or (np.linalg.norm(pref[stroke_roi][old_stroke] - src_rgb[stroke_roi][old_stroke], axis=1) >= 10).mean() < .85:
                    continue
                ring_lab = np.median(rgb_to_lab(src_rgb[ring]), axis=0)
                before = delta_e_cie2000(rgb_to_lab(src_rgb[stroke_roi][old_stroke]), ring_lab)
                after = delta_e_cie2000(rgb_to_lab(pref[stroke_roi][old_stroke]), ring_lab)
                if (after <= np.maximum(6.0, before * .35)).mean() < .96:
                    continue
            accepted.append((below_z, rgba))
        filled, remaining = _cc_ns._try_layerd_base_fill(work, candidate, None, prefixes=accepted, excluded=seeds, prefix_rgb=prefix_rgb, background_cache=background_cache)
        if not remaining.any():
            work = filled
            settled |= candidate
            if not (seed & ~candidate).any():
                settled_ids.add(ident)
    return work, settled, settled_ids




def _asset_alpha_support(asset, box, out_root, canvas_shape):
    """Resolve sparse cutout support in canvas coordinates, including stored masks."""
    ax, ay, aw, ah = map(round, asset.get('bbox', box))
    if min(aw, ah) <= 0:
        return None
    alpha = None
    rel = asset.get('path') or ''
    for path in ((out_root / rel, out_root.parent / rel) if rel else ()):
        if path.is_file():
            with Image.open(path) as png:
                if 'A' in png.getbands():
                    alpha = np.asarray(png.getchannel('A').resize((aw, ah))) >= 12
                    break
    if alpha is None:
        for key in ('alpha_mask', 'cutout_mask'):
            stored = asset.get(key)
            if stored is not None:
                arr = np.asarray(stored)
                alpha = arr.astype(bool) if key == 'cutout_mask' or arr.dtype == bool else arr >= 12
                alpha = cv2.resize(alpha.astype(np.uint8), (aw, ah), interpolation=cv2.INTER_NEAREST) > 0
                break
    if alpha is None or (~alpha).mean() < .10:
        return None
    support = np.zeros(canvas_shape, bool)
    height, width = canvas_shape
    bx, by, ex, ey = max(0, ax), max(0, ay), min(width, ax+aw), min(height, ay+ah)
    if bx < ex and by < ey:
        support[by:ey,bx:ex] = alpha[by-ay:ey-ay,bx-ax:ex-ax]
    return cv2.dilate(support.astype(np.uint8), np.ones((3,3), np.uint8)) > 0

__all__ = [name for name in globals() if not name.startswith("__") and name != "_cc_ns"]
