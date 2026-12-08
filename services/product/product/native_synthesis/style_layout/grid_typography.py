"""Fit sibling text consistently within source grid cells."""
from __future__ import annotations
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..core.geometry import container_usable_chord_x as _container_usable_chord_x
from ..core.geometry import inter_area as _inter
from .font_metrics import estimate_wrapped_lines
from statistics import median
import math
from .typography_primitives import PX_PER_PT, _estimate_em, _is_locked


def _right_obstacle_limit_x(
    tn: dict,
    pid: str | None,
    p_sh: NativeShapeSpec | None,
    text_nodes: list[dict],
    bp: NativeSlideBlueprint,
    parent_of: dict[str, str],
    host_of: dict[str, str] | None,
    w_img: int,
    *,
    return_obstacle_only: bool = False,
) -> float:
    """Compute rightward horizontal limit for `tn` considering BOTH sibling `text_nodes` AND
    sibling `visual_assets` (`P06 va_photo_4`) / child `shapes`, plus exact container chords."""
    if p_sh is not None:
        _, p_right = _container_usable_chord_x(p_sh, tn['bbox'][1], tn['bbox'][1] + tn['bbox'][3], pad_x=8.0)
    else:
        p_right = float(w_img - 8)

    hosted_set: set[str] = set()
    if host_of:
        cur_h = host_of.get(tn['id'])
        while cur_h and cur_h not in hosted_set:
            hosted_set.add(cur_h)
            cur_h = host_of.get(cur_h)

    ty0, ty1 = float(tn['bbox'][1]), float(tn['bbox'][1] + tn['bbox'][3])
    tx0 = float(tn['bbox'][0])
    obs_limit = float('inf')

    for o in text_nodes:
        if o is tn or parent_of.get(o['id']) != pid:
            continue
        if (min(ty1, o['bbox'][1] + o['bbox'][3]) - max(ty0, o['bbox'][1])) >= 4.0 and o['bbox'][0] > tx0 + 10.0:
            obs_limit = min(obs_limit, float(o['bbox'][0]) - 6.0)

    # Check ALL sibling visual assets (photos, embedded_ui, icons, logos) — fixes P06 text-into-photo overflow!
    src_tb = tn.get('source_text_bbox')
    src_x0 = float(src_tb[0]) if src_tb and len(src_tb) == 4 else None
    src_x1 = float(src_tb[0] + src_tb[2]) if src_tb and len(src_tb) == 4 else None
    for va in bp.visual_assets:
        if va.id in hosted_set:
            continue
        same_scope = (parent_of.get(va.id) == pid) or (
            p_sh is not None and _inter(va.bbox, p_sh.bbox) >= 0.35 * max(1.0, va.bbox[2] * va.bbox[3])
        )
        if not same_scope:
            continue
        ov_y_va = min(ty1, va.bbox[1] + va.bbox[3]) - max(ty0, va.bbox[1])
        min_ov_req = 4.0 if va.asset_kind in ('photo', 'embedded_ui', 'hero_cutout') else max(8.0, 0.40 * min(ty1 - ty0, float(va.bbox[3])))
        spans_over_icon = (
            va.asset_kind == 'icon'
            and src_x0 is not None
            and src_x1 is not None
            and src_x0 + 4.0 < float(va.bbox[0])
            and float(va.bbox[0] + va.bbox[2]) + 4.0 < src_x1
        )
        if not spans_over_icon and ov_y_va >= min_ov_req and va.bbox[0] > tx0 + 10.0:
            pad_va = 10.0 if va.asset_kind in ('photo', 'embedded_ui', 'hero_cutout') else 6.0
            obs_limit = min(obs_limit, float(va.bbox[0]) - pad_va)

    for s2 in bp.shapes:
        if (p_sh is not None and s2.id == p_sh.id) or s2.id in hosted_set or s2.role == 'outer_group_frame':
            continue
        if parent_of.get(s2.id) != pid:
            continue
        if (min(ty1, s2.bbox[1] + s2.bbox[3]) - max(ty0, s2.bbox[1])) >= 4.0 and s2.bbox[0] > tx0 + 10.0:
            obs_limit = min(obs_limit, float(s2.bbox[0]) - 8.0)

    if return_obstacle_only:
        return obs_limit
    return min(p_right, obs_limit)


def _fit_grouped_text_sizes(text_nodes, locked_fields, parent_of, shape_map, bp, host_of, w_img, tb_map):
    for tn in text_nodes:
        if _is_locked(locked_fields, tn['id'], 'bbox'):
            continue
        pid = parent_of.get(tn['id'])
        p_sh = shape_map.get(pid) if pid else None
        obs_lim = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img, return_obstacle_only=True)
        right_lim = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img)
        # Shrink an existing width ONLY when an actual sibling obstacle blocks it (`P06 va_photo_4`),
        # NEVER asymmetrically clipping a centered label against its own container `pad_x=8.0` wall!
        src_bb = tn.get('source_text_bbox')
        src_rx1 = (float(src_bb[0]) + float(src_bb[2])) if (src_bb and len(src_bb) == 4) else None
        if (
            math.isfinite(obs_lim)
            and not tn.get('_cross_card_spanning')
            and tn['bbox'][0] + tn['bbox'][2] > obs_lim + 1.0
            and obs_lim - tn['bbox'][0] >= 28.0
            and (src_rx1 is None or obs_lim >= src_rx1 - 12.0)
        ):
            tn['bbox'][2] = round(obs_lim - tn['bbox'][0], 1)

        is_single_src_line = (
            tn.get('align') == 'left'
            and '\n' not in tn['text']
            and 'paragraphs' not in tn
            and (
                not tn.get('wrap', False)
                or float((src_bb or tn['bbox'])[3]) <= 1.75 * float(tn['font']['size_pt']) * PX_PER_PT
            )
        )
        if is_single_src_line and not _is_locked(locked_fields, tn['id'], 'bbox'):
            est_em = _estimate_em(tn['text'])
            need_w = round(est_em * 1.06 * (tn['font']['size_pt'] * PX_PER_PT) + 16.0, 1)
            if tn['bbox'][2] < need_w and right_lim > tn['bbox'][0] + tn['bbox'][2]:
                tn['bbox'][2] = round(max(tn['bbox'][2], min(need_w, right_lim - tn['bbox'][0])), 1)

    body_fit_buckets: dict[str, list[dict]] = {}
    for tn in text_nodes:
        tb = tb_map.get(tn['id'])
        pid_f = parent_of.get(tn['id'])
        p_sh_f = shape_map.get(pid_f) if pid_f else None
        is_wrapped_in_card = bool(tn.get('wrap', True) and p_sh_f is not None and p_sh_f.role in ('card', 'subcard') and len(tn['text']) >= 12)
        if '\n' not in tn['text'] and 'paragraphs' not in tn and not is_wrapped_in_card:
            continue
        bk = f'grid:{tb.grid_group}' if tb and tb.grid_group else f'text:{tn["id"]}'
        body_fit_buckets.setdefault(bk, []).append(tn)

    fit_groups = []
    for bucket in body_fit_buckets.values():
        sizes = [tn['font']['size_pt'] for tn in bucket]
        if max(sizes) - min(sizes) > max(4.0, 0.28 * median(sizes)):
            fit_groups.extend([tn] for tn in bucket)
        else:
            fit_groups.append(bucket)
    for blist in fit_groups:
        fit_pt = None
        para_mult_override: float | None = None
        for tn in blist:
            lines_t = [ln for ln in tn['text'].splitlines() if ln.strip()]
            if not lines_t:
                continue
            max_em = max(_estimate_em(ln) for ln in lines_t)
            if max_em <= 1.0:
                continue
            cur_pt = tn['font']['size_pt']
            bullet_extra = 22.0 if 'paragraphs' in tn else 0.0
            has_explicit_breaks = ('\n' in tn['text']) or ('paragraphs' in tn)
            if has_explicit_breaks:
                need_w = max_em * 1.03 * (cur_pt * PX_PER_PT) + 14.0 + bullet_extra
                if need_w > tn['bbox'][2] and not _is_locked(locked_fields, tn['id'], 'bbox'):
                    pid = parent_of.get(tn['id'])
                    p_sh = shape_map.get(pid) if pid else None
                    right_lim = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img)
                    max_avail_w = max(tn['bbox'][2], right_lim - tn['bbox'][0])
                    if max_avail_w > tn['bbox'][2]:
                        tn['bbox'][2] = round(min(need_w, max_avail_w), 1)
                est_w = max_em * 1.01 * (cur_pt * PX_PER_PT) + bullet_extra
                if est_w > tn['bbox'][2] * 0.99:
                    raw_cand = round(((tn['bbox'][2] - bullet_extra) * 0.985) / (max_em * 1.01 * PX_PER_PT), 1)
                    floor_pt = 5.5 if cur_pt < 8.5 else 8.5
                    cand_pt = min(cur_pt, max(floor_pt, round(cur_pt * 0.72, 1), min(round(cur_pt - 0.5, 1), raw_cand)))
                    fit_pt = cand_pt if fit_pt is None else min(fit_pt, cand_pt)

            # Vertical fit check for wrapped multi-line & bullet-list bodies inside card/subcard
            pid = parent_of.get(tn['id'])
            p_sh = shape_map.get(pid) if pid else None
            if p_sh is not None and p_sh.role in ('card', 'subcard') and (len(lines_t) == 1 and tn.get('wrap', True) or len(lines_t) >= 2):
                eff_pt = fit_pt if fit_pt is not None else cur_pt
                if tn.get('paragraphs'):
                    line_pt = max(p.get('line_spacing_pt', eff_pt * 1.38)
                                  + p.get('space_before_pt', 0) + p.get('space_after_pt', 0)
                                  for p in tn['paragraphs'])
                else:
                    line_pt = eff_pt * 1.32
                line_px = line_pt * PX_PER_PT
                avail_h = (p_sh.bbox[1] + p_sh.bbox[3] - 6.0) - tn['bbox'][1]
                text_x, text_y, text_w, _ = tn['bbox']
                obstacles = [a for a in bp.visual_assets if a.asset_kind == 'icon']
                obstacles.extend(s for s in bp.shapes if s.role in ('subcard', 'dropdown_box', 'banner'))
                for sibling in obstacles:
                    sx, sy, sw, _ = sibling.bbox
                    if (parent_of.get(sibling.id) == pid and sy > text_y + 12.0
                            and min(text_x + text_w, sx + sw) > max(text_x, sx)):
                        avail_h = min(avail_h, sy - 6.0 - text_y)
                avail_h = max(avail_h, 24.0) if len(lines_t) >= 2 else max(avail_h, tn['bbox'][3])
                if avail_h >= min(line_px * 1.4, 28.0):
                    avail_w_text = max(24.0, tn['bbox'][2] - bullet_extra - 4.0)
                    est_rows = sum(
                        estimate_wrapped_lines(ln, avail_w_text, eff_pt, tn['font'].get('ea', ''))
                        for ln in lines_t
                    )
                    if est_rows * line_px > avail_h + 4.0:
                        right_lim_v = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img)
                        if not _is_locked(locked_fields, tn['id'], 'bbox') and right_lim_v > tn['bbox'][0] + tn['bbox'][2] + 4.0:
                            max_row_need = max(_estimate_em(ln) for ln in lines_t) * 1.03 * (eff_pt * PX_PER_PT) + bullet_extra + 10.0
                            tn['bbox'][2] = round(max(tn['bbox'][2], min(max_row_need, right_lim_v - tn['bbox'][0])), 1)
                            avail_w_text = max(24.0, tn['bbox'][2] - bullet_extra - 4.0)
                            est_rows = sum(
                                estimate_wrapped_lines(ln, avail_w_text, eff_pt, tn['font'].get('ea', ''))
                                for ln in lines_t
                            )
                        if 'paragraphs' in tn and est_rows * (eff_pt * PX_PER_PT * 1.20) <= avail_h + 3.0:
                            para_mult_override = 1.20 if para_mult_override is None else min(para_mult_override, 1.20)
                            if not _is_locked(locked_fields, tn['id'], 'bbox'):
                                tn['bbox'][3] = round(max(tn['bbox'][3], avail_h), 1)
                        elif est_rows * line_px > avail_h + 4.0:
                            v_pt = min(cur_pt, max(5.5 if cur_pt < 9.5 else 9.5, round(cur_pt * 0.76, 1), round(eff_pt * (avail_h / max(1.0, est_rows * line_px)) * 0.97, 1)))
                            if v_pt < cur_pt:
                                fit_pt = v_pt if fit_pt is None else min(fit_pt, v_pt)
                            if not _is_locked(locked_fields, tn['id'], 'bbox'):
                                tn['bbox'][3] = round(max(tn['bbox'][3], avail_h), 1)
        if fit_pt is not None or para_mult_override is not None:
            for tn in blist:
                if fit_pt is not None and not _is_locked(locked_fields, tn['id'], 'size_pt') and fit_pt < tn['font']['size_pt']:
                    tn['font']['size_pt'] = fit_pt
                    eff_m = para_mult_override if para_mult_override is not None else 1.40
                    if 'line_spacing_pt' in tn:
                        tn['line_spacing_pt'] = min(tn['line_spacing_pt'], round(fit_pt * min(1.32, eff_m), 1))
                    for p in tn.get('paragraphs', []):
                        p['font']['size_pt'] = fit_pt
                        p['line_spacing_pt'] = min(p['line_spacing_pt'], round(fit_pt * eff_m, 1))
                elif para_mult_override is not None:
                    cur_s = float(tn['font']['size_pt'])
                    for p in tn.get('paragraphs', []):
                        p['line_spacing_pt'] = min(p['line_spacing_pt'], round(cur_s * para_mult_override, 1))
