"""Style layout: surface sampling."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import delta_e_rgb
from ..core.color_lab import lab_chroma
from ..core.color_lab import rgb_to_lab

from ..contracts import NativeShapeSpec
from ..contracts import VisualAssetSpec
from ..core.color_lab import hls_shift as _hls_shift
from ..core.color_lab import parse_hex as _parse_hex
from ..core.color_lab import rel_lum as _rel_lum
from ..core.geometry import center_in as _center_in
from collections.abc import Sequence
import copy
import cv2
import math
import numpy as np
from .typography_primitives import (_augment_shape_local_excl, _hex, _is_locked)
from .containment_dag import (_cluster_grid_siblings)
from .decorations import (_render_analytic_style_patch, _ridge_outline)


def _sample_shape_style(
    source_rgb: np.ndarray,
    shape: NativeShapeSpec,
    fg_exclusion: np.ndarray,
    *,
    sample_bbox: Sequence[float] | None = None,
    src_lab: np.ndarray | None = None,
    icons: list[VisualAssetSpec] | None = None,
    media_boxes: list[list[float]] | None = None,
    measure_outline: bool = True,
    locked_fields: dict[str, set[str]] | None = None,
) -> tuple[dict, dict | None]:
    """Polarity-agnostic CIELAB fill, gradient, opacity, stroke, and shadow sampler.
    Zero light-surface lightness clamps (`#01264E` stays `#01264E`); `ds = 0` when `C* < 6.0`.
    Returns `(style_dict, recon_suspect_entry_or_None)`."""
    h_img, w_img = source_rgb.shape[:2]
    sbox = sample_bbox if sample_bbox is not None else shape.bbox
    x0 = max(0, int(round(float(sbox[0]))))
    y0 = max(0, int(round(float(sbox[1]))))
    x1 = min(w_img, max(x0 + 1, int(round(float(sbox[0]) + float(sbox[2])))))
    y1 = min(h_img, max(y0 + 1, int(round(float(sbox[1]) + float(sbox[3])))))
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    lab_full = src_lab if src_lab is not None else rgb_to_lab(source_rgb)
    patch = source_rgb[y0:y1, x0:x1]
    patch_lab = lab_full[y0:y1, x0:x1]

    if shape.geometry == 'line' or shape.role == 'divider_line':
        if _is_locked(locked_fields, shape.id, 'stroke_color') and shape.stroke_color:
            lcol = shape.stroke_color.upper()
        else:
            wx0, wy0 = max(0, x0 - 6), max(0, y0 - 6)
            wx1, wy1 = min(w_img, x1 + 6), min(h_img, y1 + 6)
            ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
            ring_m[max(0, y0 - wy0):min(wy1 - wy0, y1 - wy0), max(0, x0 - wx0):min(wx1 - wx0, x1 - wx0)] = False
            win_lab = lab_full[wy0:wy1, wx0:wx1]
            pts_line = patch.reshape(-1, 3).astype(np.float32)
            if int(ring_m.sum()) >= 8 and len(pts_line) >= 4:
                ext_l = np.median(win_lab[ring_m], axis=0)
                de_l = delta_e_cie2000(patch_lab.reshape(-1, 3), ext_l)
                if float(de_l.max()) >= 5.0:
                    pts_line = pts_line[de_l >= np.percentile(de_l, 55)]
            med_col = _hex(np.median(pts_line, axis=0))
            lcol = shape.stroke_color.upper() if shape.stroke_color else med_col
        line_spec: dict = {'color': lcol, 'width_pt': max(1.0, float(shape.stroke_width_pt or 1.5))}
        if getattr(shape, 'stroke_dash', 'solid') in ('dash', 'dot'):
            line_spec['dash'] = shape.stroke_dash
        return {'fill': 'none', 'line': line_spec}, None

    if shape.fill_mode == 'none':
        line = (
            {'color': shape.stroke_color, 'width_pt': shape.stroke_width_pt or 1.0}
            if shape.stroke_color
            else _ridge_outline(source_rgb, fg_exclusion, shape)
        )
        return {'fill': 'none', **({'line': line} if line else {})}, None

    r_px, adj_px, ext_rgb, ext_lab = _measure_shape_sampling_region(shape, x0, y0, w_img, x1, h_img, y1, fg_exclusion, source_rgb, lab_full)
    if (
        max(bw, bh) <= 80
        and shape.geometry in ('chevron', 'parallelogram', 'upArrow', 'rightArrow')
        and not _is_locked(locked_fields, shape.id, 'fill_color')
    ):
        contrast = delta_e_cie2000(patch_lab, ext_lab)
        strokes = contrast >= 14
        if fg_exclusion is not None:
            strokes &= ~fg_exclusion[y0:y1, x0:x1]
        if np.median(contrast) < 10 and strokes.sum() >= max(4, 0.02 * bw * bh):
            style = {'fill': _hex(np.median(patch[strokes], axis=0)), 'fill_opacity': 1.0}
            if adj_px is not None:
                style['adj_px'] = adj_px
            return style, None

    interior, badge_icons, base_excl, clean_int = _shape_sampling_masks(shape, x0, y0, x1, y1, fg_exclusion, bw, bh, patch_lab, icons, sbox, media_boxes)
    if int(clean_int.sum()) < max(8, int(0.05 * interior.sum())) and not (shape.role == 'circle_badge' and bool(badge_icons) and int(clean_int.sum()) >= 12):
        clean_int = interior

    # Honor explicit locked fill overrides immediately
    out_l = {}
    if _is_locked(locked_fields, shape.id, 'fill_color') and _parse_hex(shape.fill_color):
        c0_l = shape.fill_color.upper()
        op_l = round(float(shape.fill_opacity), 3) if _is_locked(locked_fields, shape.id, 'fill_opacity') else 1.0
        out_l: dict = {'fill': c0_l, 'fill_opacity': op_l}
        if _is_locked(locked_fields, shape.id, 'fill_color_end') and shape.fill_color_end:
            c1_l = shape.fill_color_end.upper()
            out_l['fill_gradient'] = {
                'angle_deg': float(shape.gradient_angle_deg if shape.gradient_angle_deg is not None else 90.0),
                'stops': [{'offset': 0, 'color': c0_l, 'opacity': op_l}, {'offset': 100000, 'color': c1_l, 'opacity': op_l}],
            }
        if r_px is not None:
            out_l['corner_radius_px'] = r_px
        if adj_px is not None:
            out_l['adj_px'] = adj_px
        if shape.stroke_color and (shape.stroke_width_pt > 0 or _is_locked(locked_fields, shape.id, 'stroke_color')):
            out_l['line'] = {'color': shape.stroke_color.upper(), 'width_pt': max(0.75, float(shape.stroke_width_pt or 1.0))}
        # Decorations are measured independently of a fill lock.

    result = _sample_bar_or_arrow(
        bw, bh, shape, patch, patch_lab, clean_int, ext_lab, ext_rgb, r_px, adj_px, out_l,
    )
    if result is not None:
        return result

    # 3. General containers, pills, frames, badges, dropdowns — polarity-agnostic Lab fitting
    yy, xx = np.nonzero(clean_int)
    pts = patch[yy, xx].astype(np.float32)
    pts_lab = patch_lab[yy, xx]

    # Trim extreme 5% L* specular/shadow tails on larger sample sets
    if len(pts) >= 40:
        L_pts = pts_lab[:, 0]
        lo_L, hi_L = np.percentile(L_pts, [5, 95])
        trim_m = (L_pts >= lo_L) & (L_pts <= hi_L)
        if int(trim_m.sum()) >= 20:
            yy_t, xx_t, pts_t, lab_t = yy[trim_m], xx[trim_m], pts[trim_m], pts_lab[trim_m]
        else:
            yy_t, xx_t, pts_t, lab_t = yy, xx, pts, pts_lab
    else:
        yy_t, xx_t, pts_t, lab_t = yy, xx, pts, pts_lab

    bg_std = float(np.mean(np.std(pts_t, axis=0))) if len(pts_t) >= 8 else 0.0
    med_rgb = np.median(pts_t, axis=0) if len(pts_t) else ext_rgb.copy()
    med_lab = np.median(lab_t, axis=0) if len(lab_t) else ext_lab.copy()
    L_med = float(med_lab[0])
    C_med = float(lab_chroma(med_lab))

    # Check horizontal alpha-fade pills (polarity-agnostic: compares against `ext_lab` on both light & dark slides)
    stop_ops: tuple[float, float] | None = None
    fade_hex: str | None = None
    if shape.role in ('header_pill', 'banner', 'section_tag') and bw >= max(160.0, 2.8 * bh) and len(yy) >= 24:
        left_m = xx <= max(1.0, bw * 0.22)
        mid_m = (xx > bw * 0.25) & (xx < bw * 0.55)
        right_m = xx >= bw * 0.58
        if int(left_m.sum()) >= 4 and int(mid_m.sum()) >= 4 and int(right_m.sum()) >= 6:
            de_l = float(np.median(delta_e_cie2000(pts_lab[left_m], ext_lab)))
            de_m = float(np.median(delta_e_cie2000(pts_lab[mid_m], ext_lab)))
            de_r = float(np.median(delta_e_cie2000(pts_lab[right_m], ext_lab)))
            if de_l <= 11.0 and de_r >= 20.0 and de_r - de_l >= 14.0 and de_l < de_m < de_r:
                r_pts = pts[right_m]
                r_de = delta_e_cie2000(pts_lab[right_m], ext_lab)
                r_core = r_pts[r_de >= np.percentile(r_de, 40)]
                fade_hex = _hex(np.median(r_core if len(r_core) >= 4 else r_pts, axis=0))
                stop_ops = (0.0, 1.0)
            elif de_r <= 11.0 and de_l >= 20.0 and de_l - de_r >= 14.0 and de_r < de_m < de_l:
                l_pts = pts[left_m]
                l_de = delta_e_cie2000(pts_lab[left_m], ext_lab)
                l_core = l_pts[l_de >= np.percentile(l_de, 40)]
                fade_hex = _hex(np.median(l_core if len(l_core) >= 4 else l_pts, axis=0))
                stop_ops = (1.0, 0.0)

    if fade_hex is not None and stop_ops is not None:
        out_fade: dict = {
            'fill': fade_hex,
            'fill_opacity': 1.0,
            'fill_gradient': {
                'angle_deg': 0.0,
                'stops': [
                    {'offset': 0, 'color': fade_hex, 'opacity': stop_ops[0]},
                    {'offset': 100000, 'color': fade_hex, 'opacity': stop_ops[1]},
                ],
            },
        }
        if r_px is not None:
            out_fade['corner_radius_px'] = r_px
        if adj_px is not None:
            out_fade['adj_px'] = adj_px
        return {**out_fade, **out_l}, None

    return _fit_container_fill_and_stroke(
        yy_t, xx_t, pts_t, med_rgb, shape, bh, locked_fields, bg_std, L_med, C_med, bw, r_px, adj_px,
        base_excl, patch, med_lab, measure_outline, source_rgb, fg_exclusion, clean_int, ext_rgb, out_l,
    )


def _is_horz_alpha_fade(st: dict) -> bool:
    fg = st.get('fill_gradient') or {}
    return fg.get('angle_deg') == 0.0 and any(float(sp.get('opacity', 1.0)) < 0.5 for sp in fg.get('stops', []))


def _unify_grid_styles(
    shapes: list[NativeShapeSpec],
    style_by_id: dict[str, dict],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Share uniform fill/opacity/stroke/corner_radius across isomorphic siblings ONLY when
    their measured CIELAB surfaces belong to the same polarity cluster (`ΔE2000 <= 18.0`),
    never overwriting locked shapes or blending dark/vivid spheres into pale outliers."""
    groups = _cluster_grid_siblings(shapes)
    for members in groups.values():
        # Color and direction may encode values or categories even when bars
        # and gradient bands share their geometric grid.
        members = [m for m in members if m.role != 'accent_bar' and m.fill_mode != 'linear_gradient']
        if len(members) < 2:
            continue
        non_fade = [m for m in members if not _is_horz_alpha_fade(style_by_id[m.id])]
        rep_pool = non_fade or members
        labs = [
            rgb_to_lab(np.asarray(_parse_hex(style_by_id[m.id].get('fill')) or (255, 255, 255), dtype=np.float32))
            for m in rep_pool
        ]
        med_lab = np.median(np.stack(labs, axis=0), axis=0)
        inliers = [m for m, lb in zip(rep_pool, labs) if float(delta_e_cie2000(lb, med_lab)) <= 18.0]
        if len(inliers) < max(2, int(math.ceil(0.6 * len(rep_pool)))):
            # Heterogeneous colored badges/cards (intentionally distinct hues) — do not overwrite!
            continue

        scored = []
        for m in inliers:
            st = style_by_id[m.id]
            rgb = _parse_hex(st.get('fill')) or (255, 255, 255)
            scored.append((_rel_lum(rgb), m.id, st))
        scored.sort(key=lambda x: x[0])
        rep = copy.deepcopy(scored[len(scored) // 2][2])

        shadow_count = sum(style_by_id[m.id].get('shadow') is not None for m in inliers)
        if len(inliers) >= 3 and shadow_count <= len(inliers) / 3:
            for m in inliers:
                if not m.has_shadow and not _is_locked(locked_fields, m.id, 'shadow'):
                    style_by_id[m.id].pop('shadow', None)

        for m in inliers:
            if _is_locked(locked_fields, m.id, 'fill_color') or _is_locked(locked_fields, m.id, 'stroke_color'):
                continue
            cur = style_by_id[m.id]
            if _is_horz_alpha_fade(cur) and non_fade:
                continue
            merged = copy.deepcopy(rep)
            # Fill similarity does not establish an outline or a cast shadow.
            for key in ('line', 'shadow'):
                if key in cur:
                    merged[key] = copy.deepcopy(cur[key])
                else:
                    merged.pop(key, None)
            if _is_locked(locked_fields, m.id, 'corner_radius_px') and m.corner_radius_px is not None and m.geometry == 'roundRect':
                merged['corner_radius_px'] = min(float(m.corner_radius_px), min(m.bbox[2], m.bbox[3]) / 2.0)
            elif cur.get('corner_radius_px') is not None and m.geometry == 'roundRect':
                merged['corner_radius_px'] = min(
                    float(rep.get('corner_radius_px') or cur['corner_radius_px']),
                    min(m.bbox[2], m.bbox[3]) / 2.0,
                )
            elif m.geometry != 'roundRect':
                merged.pop('corner_radius_px', None)
            if _is_locked(locked_fields, m.id, 'adj_px') and m.adj_px is not None:
                merged['adj_px'] = float(m.adj_px)
            style_by_id[m.id] = merged


def _sample_photo_overlay_pill(tb, va, source_rgb, src_lab, fg_ink_mask, w_img, h_img, tcx, tcy):
    tx0, ty0 = max(0, int(round(tb.bbox[0]))), max(0, int(round(tb.bbox[1])))
    tx1, ty1 = min(w_img, int(round(tb.bbox[0] + tb.bbox[2]))), min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
    if tx1 <= tx0 + 8 or ty1 <= ty0 + 6:
        return None

    px0, py0 = max(0, int(round(va.bbox[0]))), max(0, int(round(va.bbox[1])))
    px1, py1 = min(w_img, int(round(va.bbox[0] + va.bbox[2]))), min(h_img, int(round(va.bbox[1] + va.bbox[3])))
    if px1 <= px0 + 40 or py1 <= py0 + 28:
        return None

    # Sample local non-ink capsule surface in the margin ring around `tb.bbox`
    # (excludes unmasked explicit_text strokes inside `[tx0+2:tx1-2, ty0+2:ty1-2]`)
    rx0, ry0 = max(px0, tx0 - 12), max(py0, ty0 - 6)
    rx1, ry1 = min(px1, tx1 + 12), min(py1, ty1 + 6)
    ring_lab = src_lab[ry0:ry1, rx0:rx1]
    ring_rgb = source_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    ring_ink = fg_ink_mask[ry0:ry1, rx0:rx1]
    margin_m = ~ring_ink
    in_tx0 = max(0, (tx0 + 2) - rx0)
    in_ty0 = max(0, (ty0 + 2) - ry0)
    in_tx1 = min(rx1 - rx0, max(in_tx0, (tx1 - 2) - rx0))
    in_ty1 = min(ry1 - ry0, max(in_ty0, (ty1 - 2) - ry0))
    outer_rim_m = margin_m.copy()
    outer_rim_m[in_ty0:in_ty1, in_tx0:in_tx1] = False
    non_ink = outer_rim_m if int(outer_rim_m.sum()) >= 24 else margin_m
    if int(non_ink.sum()) < 24:
        return None
    surf_lab = np.median(ring_lab[non_ink], axis=0)
    surf_rgb = np.median(ring_rgb[non_ink], axis=0)
    iqr_L = float(np.percentile(ring_lab[non_ink][:, 0], 80) - np.percentile(ring_lab[non_ink][:, 0], 20))
    if iqr_L > 22.0:
        return None

    # Must contain real contrasting text strokes (or contrasting color_hint) inside tb.bbox
    # (prevents misclassifying synthetic solid white blocks with zero text strokes as pills)
    tb_lab = src_lab[ty0:ty1, tx0:tx1]
    tb_de_surf = delta_e_cie2000(tb_lab, surf_lab)
    has_stroke_contrast = float(np.percentile(tb_de_surf, 90)) >= 15.0
    hint_rgb = _parse_hex(tb.color_hint)
    has_hint_contrast = bool(hint_rgb is not None and float(delta_e_rgb(hint_rgb, surf_rgb)) >= 22.0)
    if not (has_stroke_contrast or has_hint_contrast):
        return None

    # Capsule surface must contrast against surrounding photo outside the band
    band_y0 = max(0, int(round(tb.bbox[1] - 18.0)) - py0)
    band_y1 = min(py1 - py0, int(round(tb.bbox[1] + tb.bbox[3] + 18.0)) - py0)
    if band_y1 <= band_y0 + 16:
        return None
    v_lab = src_lab[py0:py1, px0:px1]
    out_band_m = np.ones((py1 - py0, px1 - px0), dtype=bool)
    out_band_m[band_y0:band_y1, :] = False
    if int(out_band_m.sum()) >= 32:
        photo_bg_lab = np.median(v_lab[out_band_m], axis=0)
        if float(delta_e_cie2000(surf_lab, photo_bg_lab)) < 7.5:
            return None

    band_lab = v_lab[band_y0:band_y1, :]
    pill_surf = (delta_e_cie2000(band_lab, surf_lab) <= 13.5).astype(np.uint8)
    closed = cv2.morphologyEx(pill_surf, cv2.MORPH_CLOSE, np.ones((9, 29), np.uint8))
    n_lab, labs, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    lx_t = max(0, min(px1 - px0 - 1, int(round(tcx - px0))))
    ly_t = max(0, min(band_y1 - band_y0 - 1, int(round(tcy - py0 - band_y0))))
    k_hit = int(labs[ly_t, lx_t])
    if k_hit <= 0:
        hits = [k for k in range(1, n_lab) if int(stats[k, 0]) <= lx_t <= int(stats[k, 0] + stats[k, 2])]
        if not hits:
            return None
        k_hit = max(hits, key=lambda k: int(stats[k, 4]))

    px_p = float(px0 + int(stats[k_hit, 0]))
    py_p = float(py0 + band_y0 + int(stats[k_hit, 1]))
    pw_p = float(int(stats[k_hit, 2]))
    ph_p = float(int(stats[k_hit, 3]))
    if not (pw_p >= tb.bbox[2] + 16.0 and 24.0 <= ph_p <= 76.0 and pw_p <= va.bbox[2] * 0.95):
        return None
    return px_p, py_p, pw_p, ph_p, surf_lab, surf_rgb



def _measure_icon_pad_width(orig_box, va, pcard, sib_text_x0, in_y0, in_y1, src_lab, excl_pads, w_img, h_img):
    meas_pw = max(orig_box[2], va.bbox[2] + 28.0)
    sx_l = max(0, int(round(pcard.bbox[0] + 4.0)))
    sx_r = min(w_img, int(round(sib_text_x0)))
    sy_t = max(0, int(round(in_y0)))
    sy_b = min(h_img, int(round(in_y1)))
    if sx_r > sx_l + 40 and sy_b > sy_t + 24:
        slot_lab = src_lab[sy_t:sy_b, sx_l:sx_r]
        non_ink = ~excl_pads[sy_t:sy_b, sx_l:sx_r]
        ref_cols = slot_lab[:, -6:][non_ink[:, -6:]] if int(non_ink[:, -6:].sum()) >= 12 else slot_lab[:, -6:].reshape(-1, 3)
        if len(ref_cols) >= 8:
            ref_card_lab = np.median(ref_cols, axis=0)
            active_c: list[int] = []
            for col_i in range(slot_lab.shape[1]):
                col_m = non_ink[:, col_i]
                if int(col_m.sum()) >= 6:
                    col_med = np.median(slot_lab[:, col_i][col_m], axis=0)
                    if float(delta_e_cie2000(col_med, ref_card_lab)) >= 4.5:
                        active_c.append(col_i)
            if len(active_c) >= 24:
                meas_pw = float(max(active_c) - min(active_c) + 1)
    return meas_pw


def _measure_shape_sampling_region(shape, x0, y0, w_img, x1, h_img, y1, fg_exclusion, source_rgb, lab_full):
    # Estimate radius & adj defaults synchronized with scripts/ir.mjs & scripts/pptx_xml.py
    lw_cur, lh_cur = max(1.0, float(shape.bbox[2])), max(1.0, float(shape.bbox[3]))
    r_px = shape.corner_radius_px
    adj_px = shape.adj_px
    if shape.geometry == 'roundRect':
        if r_px is None:
            if shape.role in ('header_pill', 'banner'):
                r_px = min(lw_cur, lh_cur) * 0.45
            elif shape.role == 'dropdown_box':
                r_px = min(10.0, min(lw_cur, lh_cur) * 0.24)
            elif shape.role == 'subcard' and max(lw_cur, lh_cur) <= 138.0:
                r_px = 16.0
            elif shape.role in ('section_tag', 'accent_bar'):
                r_px = min(10.0, min(lw_cur, lh_cur) * 0.45)
            else:
                r_px = min(18.0, min(lw_cur, lh_cur) * 0.14)
        r_px = round(min(float(r_px), min(lw_cur, lh_cur) / 2.0), 1)
    else:
        r_px = None

    if adj_px is None:
        if shape.geometry == 'homePlate':
            adj_px = round(min(lw_cur, lh_cur) * 0.28, 1)
        elif shape.geometry == 'round2DiagRect':
            adj_px = round(min(lw_cur, lh_cur) * 0.38, 1)
        elif shape.geometry == 'round2SameRect':
            base_r = shape.corner_radius_px if shape.corner_radius_px is not None else min(24.0, min(lw_cur, lh_cur) * 0.22)
            adj_px = round(min(min(lw_cur, lh_cur) * 0.48, float(base_r)), 1)
        elif shape.geometry == 'parallelogram':
            adj_px = round(min(lw_cur * 0.25, lh_cur * 0.45), 1)

    # Exterior backdrop estimate around shape
    wx0, wy0 = max(0, x0 - 10), max(0, y0 - 10)
    wx1, wy1 = min(w_img, x1 + 10), min(h_img, y1 + 10)
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[max(0, y0 - wy0 - 1):min(wy1 - wy0, y1 - wy0 + 1), max(0, x0 - wx0 - 1):min(wx1 - wx0, x1 - wx0 + 1)] = False
    if fg_exclusion is not None:
        ring_m &= ~fg_exclusion[wy0:wy1, wx0:wx1]
    win_rgb = source_rgb[wy0:wy1, wx0:wx1].astype(np.float32)
    win_lab = lab_full[wy0:wy1, wx0:wx1]
    ext_rgb = np.median(win_rgb[ring_m], axis=0) if int(ring_m.sum()) >= 8 else np.median(win_rgb.reshape(-1, 3), axis=0)
    ext_lab = rgb_to_lab(ext_rgb)

    return r_px, adj_px, ext_rgb, ext_lab


def _shape_sampling_masks(shape, x0, y0, x1, y1, fg_exclusion, bw, bh, patch_lab, icons, sbox, media_boxes):
    # Build interior mask and augment local stroke/media exclusion
    pad = min(4, max(1, min(bw, bh) // 8)) if min(bw, bh) > 8 else 0
    badge_icons = [
        ic for ic in (icons or [])
        if shape.role == 'circle_badge'
        and _center_in(ic.bbox, sbox)
        and max(float(ic.bbox[2]), float(ic.bbox[3])) <= 0.94 * max(float(bw), float(bh))
    ]
    has_large_badge_icon = any(
        max(float(ic.bbox[2]), float(ic.bbox[3])) >= 0.42 * min(float(bw), float(bh))
        for ic in badge_icons
    )
    if shape.role == 'circle_badge':
        gy, gx = np.mgrid[0:bh, 0:bw]
        cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
        rad = max(1.0, min(bw, bh) * 0.5)
        r_dist = np.hypot(gx - cx_l, gy - cy_l)
        interior = r_dist <= (rad * (0.90 if has_large_badge_icon else 0.80))
    elif shape.geometry == 'ellipse':
        gy, gx = np.mgrid[0:bh, 0:bw]
        cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
        interior = (((gx - cx_l) / max(1.0, bw * 0.44)) ** 2 + ((gy - cy_l) / max(1.0, bh * 0.44)) ** 2) <= 1.0
    else:
        interior = np.zeros((bh, bw), dtype=bool)
        if pad > 0 and bh > 2 * pad and bw > 2 * pad:
            interior[pad:bh - pad, pad:bw - pad] = True
        else:
            interior[:, :] = True
        if shape.geometry in ('parallelogram', 'homePlate', 'round2DiagRect', 'snip1Rect'):
            slant_m = max(6, int(round(float(shape.adj_px or min(bw * 0.22, bh * 0.45)))) + 2)
            if bw > 2 * slant_m + 8:
                interior[:, :slant_m] = False
                interior[:, bw - slant_m:] = False
        elif shape.geometry in ('roundRect', 'round2SameRect'):
            c_rad = float(shape.corner_radius_px if shape.corner_radius_px is not None else min(bw, bh) * 0.18)
            if c_rad >= 6.0 and bw > 2 * c_rad + 8 and bh > 12:
                cr_i = max(2, int(round(min(c_rad * 0.55, bh * 0.40))))
                interior[:cr_i, :cr_i] = False
                interior[:cr_i, max(0, bw - cr_i):] = False
                if shape.geometry == 'roundRect':
                    interior[max(0, bh - cr_i):, :cr_i] = False
                    interior[max(0, bh - cr_i):, max(0, bw - cr_i):] = False

    base_excl = fg_exclusion[y0:y1, x0:x1] if fg_exclusion is not None else np.zeros((bh, bw), dtype=bool)
    excl = _augment_shape_local_excl(patch_lab, base_excl, interior, sbox, icons or [], media_boxes or [])

    if shape.role == 'circle_badge':
        gy, gx = np.mgrid[0:bh, 0:bw]
        rad = max(1.0, min(bw, bh) * 0.5)
        r_dist = np.hypot(gx - (bw - 1) * 0.5, gy - (bh - 1) * 0.5)
        if badge_icons:
            # Exclude enclosed child icon interior (`s_pad_300` around `a_icon_cube_b`) while preserving outer annulus
            ic_box_excl = excl.copy()
            ring_min = max(3, int(round(min(bw, bh) * 0.08)))
            for ic in badge_icons:
                ix0_b = max(ring_min, int(round(float(ic.bbox[0]) - float(sbox[0]))))
                iy0_b = max(ring_min, int(round(float(ic.bbox[1]) - float(sbox[1]))))
                ix1_b = min(bw - ring_min, int(round(float(ic.bbox[0] + ic.bbox[2]) - float(sbox[0]))))
                iy1_b = min(bh - ring_min, int(round(float(ic.bbox[1] + ic.bbox[3]) - float(sbox[1]))))
                if ix1_b > ix0_b and iy1_b > iy0_b:
                    ic_box_excl[iy0_b:iy1_b, ix0_b:ix1_b] = True
            cand_annulus = interior & (~ic_box_excl)
            if int(cand_annulus.sum()) >= 16:
                excl = ic_box_excl
                clean_int = cand_annulus
            else:
                clean_int = interior & (~excl) & (r_dist >= rad * 0.42)
            if int(clean_int.sum()) < 16:
                clean_int = interior & (~excl)
            if int(clean_int.sum()) < 12:
                clean_int = interior & (r_dist >= rad * 0.50)
        else:
            clean_int = interior & (~excl) & (r_dist >= rad * 0.25)
            min_clean_badge = max(20, int(0.12 * interior.sum()))
            if int(clean_int.sum()) < min_clean_badge:
                clean_int = interior & (r_dist >= rad * 0.42)
            if int(clean_int.sum()) < 16:
                clean_int = interior
    else:
        clean_int = interior & (~excl)
    return interior, badge_icons, base_excl, clean_int


def _sample_bar_or_arrow(
    bw, bh, shape, patch, patch_lab, clean_int, ext_lab, ext_rgb, r_px, adj_px, out_l,
):
    # 1. Thin accent bars (`min(bw, bh) <= 20` — polarity-agnostic, supports vivid, neon, charcoal, silver, white)
    if ((min(bw, bh) <= 20 and shape.role in ('accent_bar', 'section_tag', 'banner', 'header_pill'))
            or (min(bw,bh)<18 and shape.role in ('card','subcard'))):
        if min(bw, bh) <= 10 and shape.role in ('accent_bar', 'section_tag'):
            pts_bar = patch.reshape(-1, 3).astype(np.float32)
            lab_bar = patch_lab.reshape(-1, 3)
            pct_core = 65
        else:
            pts_bar = patch[clean_int].astype(np.float32)
            lab_bar = patch_lab[clean_int]
            pct_core = 45
        if len(lab_bar) >= 6:
            de_b = delta_e_cie2000(lab_bar, ext_lab)
            if float(de_b.max()) >= 5.0:
                keep_b = de_b >= np.percentile(de_b, pct_core)
                if int(keep_b.sum()) >= 4:
                    pts_bar = pts_bar[keep_b]
        med_b = np.median(pts_bar, axis=0) if len(pts_bar) else ext_rgb
        out_bar: dict = {'fill': _hex(med_b), 'fill_opacity': 1.0}
        if bh >= bw * 1.8 and bh >= 16:
            top_b = np.median(patch[:max(2, bh // 3), :].reshape(-1, 3).astype(np.float32), axis=0)
            bot_b = np.median(patch[-max(2, bh // 3):, :].reshape(-1, 3).astype(np.float32), axis=0)
            if float(delta_e_rgb(top_b, bot_b)) >= 9.0 and float(delta_e_cie2000(rgb_to_lab(top_b), ext_lab)) >= 6.0 and float(delta_e_cie2000(rgb_to_lab(bot_b), ext_lab)) >= 6.0:
                c0_b, c1_b = _hex(top_b), _hex(bot_b)
                out_bar['fill'] = c0_b
                out_bar['fill_gradient'] = {
                    'angle_deg': 90.0,
                    'stops': [{'offset': 0, 'color': c0_b, 'opacity': 1.0}, {'offset': 100000, 'color': c1_b, 'opacity': 1.0}],
                }
        if r_px is not None:
            out_bar['corner_radius_px'] = r_px
        if adj_px is not None:
            out_bar['adj_px'] = adj_px
        return {**out_bar, **out_l}, None

    # 2. Connector arrows — sample core pixels contrasting with exterior backdrop (ZERO `_rel_lum > 0.30` crush!)
    if shape.role == 'connector_arrow':
        flat_rgb = patch.reshape(-1, 3).astype(np.float32)
        flat_lab = patch_lab.reshape(-1, 3)
        de_ar = delta_e_cie2000(flat_lab, ext_lab)
        fg_ar = de_ar >= 10.0
        if int(fg_ar.sum()) >= 6:
            de_fg = de_ar[fg_ar]
            rgb_fg = flat_rgb[fg_ar]
            # Core 45% highest-contrast pixels resist exterior sky/dark AA rim dilution
            core_ar = rgb_fg[de_fg >= np.percentile(de_fg, 55)]
            ar_rgb = np.median(core_ar if len(core_ar) >= 3 else rgb_fg, axis=0)
            c0 = _hex(ar_rgb)
        else:
            c0 = (shape.fill_color or _hex(ext_rgb)).upper()
        out_ar: dict = {'fill': c0, 'fill_opacity': 1.0}
        if r_px is not None:
            out_ar['corner_radius_px'] = r_px
        if adj_px is not None:
            out_ar['adj_px'] = adj_px
        return {**out_ar, **out_l}, None


def _fit_container_fill_and_stroke(
    yy_t, xx_t, pts_t, med_rgb, shape, bh, locked_fields, bg_std, L_med, C_med, bw, r_px, adj_px,
    base_excl, patch, med_lab, measure_outline, source_rgb, fg_exclusion, clean_int, ext_rgb, out_l,
):
    # Spatial gradient stop estimation without ANY light-surface min_l/max_l clamps
    if len(yy_t) >= 16:
        y_p28, y_p72 = np.percentile(yy_t, [28, 72])
        x_p28, x_p72 = np.percentile(xx_t, [28, 72])
        top_rgb = np.median(pts_t[yy_t <= y_p28], axis=0) if (yy_t <= y_p28).any() else med_rgb
        bot_rgb = np.median(pts_t[yy_t >= y_p72], axis=0) if (yy_t >= y_p72).any() else med_rgb
        left_rgb = np.median(pts_t[xx_t <= x_p28], axis=0) if (xx_t <= x_p28).any() else med_rgb
        right_rgb = np.median(pts_t[xx_t >= x_p72], axis=0) if (xx_t >= x_p72).any() else med_rgb
        # Prevent unseparated top header strips from fitting a full-height linear gradient across a flat card body
        if shape.role in ('card', 'subcard') and bh >= 140:
            mid_m = (yy_t >= bh * 0.36) & (yy_t <= bh * 0.68)
            bot_m2 = yy_t >= bh * 0.70
            if int(mid_m.sum()) >= 6 and int(bot_m2.sum()) >= 6:
                mid_rgb_chk = np.median(pts_t[mid_m], axis=0)
                bot_rgb_chk = np.median(pts_t[bot_m2], axis=0)
                de_mid_bot = float(delta_e_cie2000(rgb_to_lab(mid_rgb_chk), rgb_to_lab(bot_rgb_chk)))
                de_top_mid = float(delta_e_cie2000(rgb_to_lab(top_rgb), rgb_to_lab(mid_rgb_chk)))
                if de_mid_bot <= 4.5 and de_top_mid >= 12.0:
                    top_rgb = mid_rgb_chk
    else:
        top_rgb = bot_rgb = left_rgb = right_rgb = med_rgb

    dv_de = float(delta_e_rgb(top_rgb, bot_rgb))
    dh_de = float(delta_e_rgb(left_rgb, right_rgb))

    # Adaptive opacity on semi_transparent / outer_group_frame over textured backdrops
    if _is_locked(locked_fields, shape.id, 'fill_opacity'):
        base_op = round(float(shape.fill_opacity), 2)
    elif shape.id.startswith('sh_ppill_'):
        base_op = 0.96
    elif shape.role == 'outer_group_frame':
        if shape.geometry == 'ellipse':
            base_op = round(max(0.68, min(0.95, 0.96 - max(0.0, bg_std - 10.0) * 0.012)), 2)
        else:
            base_op = 1.0 if bg_std < 18.0 else round(max(0.75, min(0.95, 0.98 - (bg_std - 16.0) * 0.01)), 2)
    elif shape.fill_mode == 'semi_transparent':
        base_op = round(max(0.62, min(0.95, 0.96 - (bg_std - 12.0) * 0.012)), 2) if bg_std >= 12.0 else 1.0
    elif shape.role == 'circle_badge' and L_med >= 82.0 and C_med < 22.0 and bg_std >= 8.0:
        base_op = 0.88
    else:
        base_op = 1.0

    want_subtle_grad = shape.fill_mode in ('semi_transparent', 'linear_gradient')
    if shape.id.startswith('sh_ppill_') and dv_de < 4.5 and dh_de < 4.5:
        want_subtle_grad = False

    ds_subtle = 0.0 if C_med < 6.0 else 0.02
    horizontal_plan = shape.fill_mode == 'linear_gradient' and float(shape.gradient_angle_deg or 0) % 180 == 0
    if horizontal_plan and dh_de >= 2.0 and dh_de >= 1.5 * dv_de and len(xx_t) >= 16:
        # Each robust color sample lies inside the shape. Fit the distance
        # between the samples before evaluating the gradient at its two ends.
        left_x = float(np.median(xx_t[xx_t <= x_p28]))
        right_x = float(np.median(xx_t[xx_t >= x_p72]))
        gradient = (right_rgb - left_rgb) / max(1.0, right_x - left_x)
        c0 = _hex(np.clip(left_rgb - left_x * gradient, 0, 255))
        c1 = _hex(np.clip(right_rgb + (bw - 1.0 - right_x) * gradient, 0, 255))
        ang = 0.0
    elif dv_de >= dh_de and dv_de >= 4.0:
        c0, c1, ang = _hex(top_rgb), _hex(bot_rgb), 90.0
    elif dh_de > dv_de and dh_de >= 4.5 and shape.role in ('header_pill', 'banner', 'section_tag', 'arrow_tag'):
        c0, c1, ang = _hex(left_rgb), _hex(right_rgb), 0.0
    elif want_subtle_grad:
        # Polarity-preserving micro-gradient (~1.5% L shift, zero baby-blue clamp!)
        c0 = _hls_shift(top_rgb, dl=0.015, ds=0.0)
        c1 = _hls_shift(bot_rgb, dl=-0.015, ds=ds_subtle)
        ang = 90.0
    else:
        c0 = _hex(med_rgb)
        c1 = c0
        ang = float(shape.gradient_angle_deg if shape.gradient_angle_deg is not None else 90.0)

    out: dict = {'fill': c0, 'fill_opacity': base_op}
    if c0 != c1 or shape.fill_mode == 'linear_gradient':
        if c0 == c1:
            c1 = _hls_shift(med_rgb, dl=-0.02 if L_med >= 20.0 else 0.02, ds=ds_subtle)
        out['fill_gradient'] = {
            'angle_deg': float(ang),
            'stops': [
                {'offset': 0, 'color': c0, 'opacity': base_op},
                {'offset': 100000, 'color': c1, 'opacity': base_op},
            ],
        }

    if r_px is not None:
        out['corner_radius_px'] = r_px
    if adj_px is not None:
        out['adj_px'] = adj_px

    # Polarity-adaptive border sampling / synthesis (zero hardcoded blueish 'DDE8F8'!)
    dash_val = getattr(shape, 'stroke_dash', 'solid')
    if _is_locked(locked_fields, shape.id, 'stroke_color') and shape.stroke_color:
        out['line'] = {'color': shape.stroke_color.upper(), 'width_pt': max(0.75, float(shape.stroke_width_pt or 1.0))}
    elif shape.role == 'circle_badge':
        # Check if outer rim of circle_badge genuinely has a bright/contrasting ring
        gy_b, gx_b = np.mgrid[0:bh, 0:bw]
        rad_b = max(1.0, min(bw, bh) * 0.5)
        rn_b = np.hypot(gx_b - (bw - 1) * 0.5, gy_b - (bh - 1) * 0.5) / rad_b
        rim_m = (rn_b >= 0.88) & (rn_b <= 1.02) & (~base_excl)
        if shape.stroke_color and shape.stroke_width_pt > 0:
            b_col = shape.stroke_color.upper()
            b_w = max(1.4, float(shape.stroke_width_pt or 2.0))
            out['line'] = {'color': b_col, 'width_pt': b_w}
        elif int(rim_m.sum()) >= 12:
            rim_med_rgb = np.median(patch[rim_m].astype(np.float32), axis=0)
            rim_de_in = float(delta_e_cie2000(rgb_to_lab(rim_med_rgb), med_lab))
            if rim_de_in >= 5.5:
                out['line'] = {'color': _hex(rim_med_rgb), 'width_pt': 2.0 if C_med >= 28.0 else 1.5}
    elif shape.role in ('card', 'subcard', 'dropdown_box', 'outer_group_frame') and not shape.id.startswith('sh_ppill_'):
        if shape.stroke_color and shape.stroke_width_pt > 0:
            out['line'] = {'color': shape.stroke_color.upper(), 'width_pt': float(shape.stroke_width_pt)}
        elif measure_outline:
            line = _ridge_outline(source_rgb, fg_exclusion, shape)
            if line:
                out['line'] = line
    elif shape.stroke_color and shape.stroke_width_pt > 0:
        out['line'] = {'color': shape.stroke_color.upper(), 'width_pt': float(shape.stroke_width_pt)}

    if 'line' in out and dash_val in ('dash', 'dot'):
        out['line']['dash'] = dash_val

    if shape.has_shadow:
        sh_col = _hls_shift(med_rgb, dl=-0.30 if L_med >= 35.0 else -0.15, ds=0.0 if C_med < 6.0 else 0.10, max_l=0.35)
        sh_op = 0.14 if shape.role in ('header_pill', 'banner', 'circle_badge') else 0.08
        out['shadow'] = {'color': sh_col, 'opacity': sh_op, 'blur_px': 8.0, 'offset_x_px': 0.0, 'offset_y_px': 3.0}

    # Analytic fill reconstruction error check for small widgets (`max(bw, bh) <= 160px`)
    suspect_info: dict | None = None
    if max(bw, bh) <= 160 and int(clean_int.sum()) >= 20:
        pred_patch = _render_analytic_style_patch(bw, bh, out, ext_rgb[None, None, :])
        obs_pts = patch[clean_int].astype(np.float32)
        prd_pts = pred_patch[clean_int]
        mae = float(np.abs(obs_pts - prd_pts).mean())
        de_vals = delta_e_cie2000(rgb_to_lab(obs_pts), rgb_to_lab(prd_pts))
        de_p90 = float(np.percentile(de_vals, 90))
        if de_p90 > 14.0 or mae > 18.0:
            suspect_info = {'mae': round(mae, 2), 'de2000_p90': round(de_p90, 2), 'suspect': True}

    if out_l and 'fill_gradient' not in out_l:
        out.pop('fill_gradient', None)
    out.update(out_l)
    return out, suspect_info
