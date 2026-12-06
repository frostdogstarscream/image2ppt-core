"""Style layout: scenery and runs."""
from __future__ import annotations

from ..core.color_lab import contrast_ratio as _contrast_ratio
from ..core.color_lab import parse_hex as _parse_hex
from ..core.color_lab import rgb_to_hex as _rgb_to_hex
from ..core.geometry import center_in as _center_in
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import lab_to_rgb
from ..cv_anchors import measure_boundary_de2000
from ..cv_anchors import rgb_to_lab
from collections.abc import Sequence
import math
import numpy as np
from .typography_primitives import (_estimate_em)
from .decorations import (_render_analytic_style_patch)


def _preserved_scenery_shells(source, lab, bp, parents, styles, decorations, ink, *, eligible_ids=None, content_source: np.ndarray | None = None):
    """Keep difficult text-bearing scenery surfaces only within the page plate budget."""
    if bp.background.mode != 'scenery_cleanplate':
        return []
    from ...scorecard import content_mask

    height, width = source.shape[:2]

    def roi(box, pad=0):
        x, y, w, h = box
        return np.s_[
            max(0, round(y) - pad) : max(0, min(height, round(y + h) + pad)),
            max(0, round(x) - pad) : max(0, min(width, round(x + w) + pad)),
        ]

    excluded = np.zeros((height, width), bool) if ink is None else ink.copy()
    content = content_mask(content_source if content_source is not None else source)
    for box in bp.background.scenery_keep_bboxes:
        content[roi(box)] = False
    owners = np.zeros(content.shape, np.int16)
    for item in bp.text_blocks:
        owners[roi(item.bbox)] += 1
    for asset in bp.visual_assets:
        occupied = np.zeros_like(content)
        occupied[roi(asset.bbox)] = True
        if asset.asset_kind == 'hero_cutout':
            # The extractor clips lower overlaid panels out of a hero's alpha.
            ax, ay, aw, ah = asset.bbox
            for panel in bp.shapes:
                x, y, w, h = panel.bbox
                if (
                    panel.role in ('card', 'subcard', 'banner', 'header_pill')
                    and panel.fill_mode != 'none'
                    and y >= ay + 0.48 * ah
                    and w >= 0.30 * aw
                ):
                    occupied[roi(panel.bbox, 5)] = False
        owners += occupied
        excluded |= occupied
    # Preserve the native row containers required for transparent table promotion.
    table_hosts = set()
    rows_by_host = {}
    for divider in bp.shapes:
        if divider.role == 'divider_line' and divider.bbox[3] > 3 * divider.bbox[2]:
            row = parents.get(divider.id) or divider.parent_id
            if row and parents.get(row):
                rows_by_host.setdefault(parents[row], set()).add(row)
    for host, rows in rows_by_host.items():
        if len(rows) >= 3:
            table_hosts.update(rows)
            table_hosts.add(host)

    lineage = {}
    shape_parents = {s.id: {s.parent_id, parents.get(s.id)} - {None} for s in bp.shapes}
    for sid, direct in shape_parents.items():
        ancestors = set()
        pending = list(direct)
        while pending:
            ancestor = pending.pop()
            if ancestor not in ancestors:
                ancestors.add(ancestor)
                pending.extend(shape_parents.get(ancestor, ()))
        lineage[sid] = ancestors

    candidates = []
    movable_shells = set()
    sibling_residuals = {}
    for shape in bp.shapes:
        box = shape.bbox
        area = roi(box)
        if shape.fill_mode != 'none' and shape.geometry != 'line':
            owners[area] += 1
        if eligible_ids is not None and shape.id not in eligible_ids:
            continue
        if (
            shape.fill_mode == 'none'
            or shape.geometry == 'line'
            or shape.role not in ('card', 'subcard', 'banner', 'header_pill', 'section_tag')
        ):
            continue
        children = [
            t
            for t in bp.text_blocks
            if not t.intrinsic
            and t.role != 'badge_symbol'
            and (parents.get(t.id) == shape.id or t.parent_id == shape.id)
        ]
        if (
            shape.id in table_hosts
            or not children
            or any(
                a.asset_kind in ('photo', 'embedded_ui') and (a.parent_id == shape.id or _center_in(a.bbox, box))
                for a in bp.visual_assets
            )
        ):
            continue
        if any(s.role == 'accent_bar' and parents.get(s.id) == shape.id for s in bp.shapes) and len(children) >= 4:
            continue  # leave candidates for chart/table promotion
        x, y, w, h = box
        patch = source[area].astype(float)
        ph, pw = patch.shape[:2]
        specular = False
        if shape.role == 'card' and min(ph, pw) >= 12:
            yy, xx = np.mgrid[:ph, :pw]
            valid_global = ~excluded.copy()
            for other in bp.shapes:
                other_area = other.bbox[2] * other.bbox[3]
                if other.id != shape.id and (other.parent_id == shape.id or parents.get(other.id) == shape.id
                        or (other_area < .75 * w * h and _inter(other.bbox, box) >= .65 * other_area)):
                    valid_global[roi(other.bbox)] = False
            valid = valid_global[area]
            design = np.stack([np.ones_like(xx), xx/max(1, pw), yy/max(1, ph)], axis=-1)
            if valid.sum() >= 24:
                coef = np.linalg.lstsq(design[valid], patch[valid], rcond=None)[0]
                residual = np.abs(patch[valid] - design[valid] @ coef).mean()
                rim_mask = (xx < 5) | (yy < 5) | (xx >= pw-5) | (yy >= ph-5)
                rim_values = lab[area][rim_mask & valid, 1:]
                if len(rim_values) >= 12:
                    span = np.linalg.norm(np.percentile(rim_values, 90, axis=0)-np.percentile(rim_values, 10, axis=0))
                    specular = residual >= 13.5 and span >= 18
                    sibling_residuals[shape.id] = residual >= 6.0 or span >= 10.0
        if specular:
            movable_shells.add(shape.id)
            candidates.append((1000.0, shape.id, area))
            continue
        frosted = shape.fill_mode == 'semi_transparent'
        on_hero = shape.role != 'card' and any(
            a.asset_kind == 'hero_cutout' and _inter(box, a.bbox) >= 0.10 * w * h for a in bp.visual_assets
        )
        if min(w, h) < 12 or not (frosted or on_hero):
            continue
        core = ~excluded[area].copy()
        core[:3] = core[-3:] = False
        core[:, :3] = core[:, -3:] = False
        if core.sum() < 24:
            continue

        # A neighboring cell is not evidence of this panel's backdrop or rim.
        boundary_excluded = excluded.copy()
        for other in bp.shapes:
            if other.id != shape.id and other.id not in lineage[shape.id] and shape.id not in lineage[other.id]:
                boundary_excluded[roi(other.bbox)] = True

        def samples(bb, *, boundary=True):
            sl = roi(bb)
            return lab[sl][~(boundary_excluded if boundary else excluded)[sl]]

        sides = [
            [x - 3, y + h * 0.2, 7, h * 0.6],
            [x + w - 3, y + h * 0.2, 7, h * 0.6],
            [x + w * 0.2, y - 3, w * 0.6, 7],
            [x + w * 0.2, y + h - 3, w * 0.6, 7],
        ]
        outer = [
            [x - 9, y + h * 0.2, 5, h * 0.6],
            [x + w + 4, y + h * 0.2, 5, h * 0.6],
            [x + w * 0.2, y - 9, w * 0.6, 5],
            [x + w * 0.2, y + h + 4, w * 0.6, 5],
        ]
        inner = [
            [x + 5, y + h * 0.2, 4, h * 0.6],
            [x + w - 9, y + h * 0.2, 4, h * 0.6],
            [x + w * 0.2, y + 5, w * 0.6, 4],
            [x + w * 0.2, y + h - 9, w * 0.6, 4],
        ]
        rim = np.concatenate([samples(b) for b in sides])
        surround = np.concatenate([samples(b) for b in outer])
        if min(len(rim), len(surround)) < 12:
            continue
        outside = np.median(surround, axis=0)
        inside = np.median(lab[area][core], axis=0)
        hh, ww = core.shape
        analytic = _render_analytic_style_patch(ww, hh, styles[shape.id], lab_to_rgb(outside))
        mae = np.abs(analytic[core] - source[area][core]).mean()
        de90 = np.percentile(delta_e_cie2000(rgb_to_lab(analytic)[core], lab[area][core]), 90)
        steps = [
            float(delta_e_cie2000(np.median(a, axis=0), np.median(b, axis=0)))
            for ib, ob in zip(inner, outer)
            if len(a := samples(ib, boundary=False)) >= 6 and len(b := samples(ob)) >= 6
        ]
        open_edge = len(steps) >= 2 and min(steps) < 2.8 and max(steps) >= 2.8 and max(steps) - min(steps) >= 1.6
        glow = np.percentile(rim[:, 0], 85) >= max(inside[0], outside[0]) + 1.6
        mismatch = mae >= 11 or de90 >= 9.5
        # A specified vivid linear surface with an independently visible boundary remains native.
        if (
            shape.host_id
            and shape.fill_mode == 'linear_gradient'
            and shape.role in ('banner', 'header_pill', 'section_tag')
            and styles[shape.id].get('fill_gradient')
            and measure_boundary_de2000(lab, box, ink) >= 6.5
        ):
            continue
        text_area = sum(_inter(box, t.bbox) for t in children)
        if (
            shape.fill_mode == 'semi_transparent'
            and text_area >= 0.5 * w * h
            and (w * h <= 1.65 * text_area or h <= 68)
            and measure_boundary_de2000(lab, box, ink) < 2.2
        ):
            candidates.append((float(mae + de90), shape.id, area))
            continue
        if (mae <= 1.0 and de90 <= 1.0) or (mae <= 4.5 and de90 <= 3.8 and not glow and not open_edge):
            continue
        if (
            frosted
            and (
                open_edge
                or mismatch
                or glow
                and (
                    mae >= 6
                    or de90 >= 5
                    or decorations.get(shape.id, {}).get('diagnostic') == 'unfitted_shadow_gap'
                )
            )
        ) or (on_hero and mae >= 18 and de90 >= 14):
            candidates.append((float(mae + de90), shape.id, area))
    total = max(1, int(content.sum()))
    plate = int((content & (owners == 0)).sum())
    accepted = []
    for _, sid, area in sorted(candidates, key=lambda item: -item[0]):
        extra = int((content[area] & (owners[area] == 1)).sum())
        if sid in movable_shells or (plate + extra) / total <= 0.32:
            owners[area] -= 1
            plate += extra
            accepted.append(sid)
    initial = set(accepted)
    cards = [s for s in bp.shapes if s.role == 'card']
    for shape in cards:
        if shape.id in initial or not sibling_residuals.get(shape.id):
            continue
        siblings = [s for s in cards if s.id in initial and
                    ((shape.grid_group and shape.grid_group == s.grid_group) or
                     (abs(shape.bbox[1] - s.bbox[1]) <= .25 * max(shape.bbox[3], s.bbox[3])
                      and .55 <= shape.bbox[2] / max(1, s.bbox[2]) <= 1.85
                      and .55 <= shape.bbox[3] / max(1, s.bbox[3]) <= 1.85))]
        if len(siblings) < 2:
            continue
        area = roi(shape.bbox)
        extra = int((content[area] & (owners[area] == 1)).sum())
        if (plate + extra) / total <= .32:
            owners[area] -= 1
            plate += extra
            accepted.append(shape.id)
    return accepted


def _detect_line_multicolor_runs(
    crop_rgb: np.ndarray,
    crop_lab: np.ndarray,
    bg_lab: np.ndarray,
    txt: str,
    base_hex: str,
    bold_flag: bool,
    *,
    bg_lab_field: np.ndarray | None = None,
    surface_rgb=None,
    ink_mask=None,
    size_pt=16.0,
) -> list[dict] | None:
    """Detect highlight color spans inside a single-line image band in CIELAB."""
    if '\n' in txt or not 2 <= len(txt.strip()) <= 38 or txt.lstrip().startswith(('•', '·')):
        return None
    eff_bg_lab = bg_lab_field if bg_lab_field is not None else bg_lab
    de = delta_e_cie2000(crop_lab, eff_bg_lab)
    ink_m = de >= 16.0
    surface_rgb = lab_to_rgb(bg_lab) if surface_rgb is None else surface_rgb
    surface_lab = rgb_to_lab(surface_rgb)
    ink_m &= delta_e_cie2000(crop_lab, surface_lab) >= 18
    if ink_mask is not None and np.count_nonzero(ink_mask & ink_m) >= max(8, 0.20 * ink_m.sum()):
        ink_m &= ink_mask

    def readable(color):
        rgb = _parse_hex(color)
        if rgb is None:
            return False
        de_s = float(delta_e_cie2000(rgb_to_lab(rgb), surface_lab))
        min_cr = 2.35 if (size_pt >= 18 or de_s >= 34.0) else 2.85
        return _contrast_ratio(rgb, surface_rgb) >= min_cr and de_s >= 22.0

    cols_with_ink = np.nonzero(ink_m.sum(axis=0) >= 1)[0]
    if len(cols_with_ink) < 12:
        return None
    ix0, ix1 = int(cols_with_ink[0]), int(cols_with_ink[-1]) + 1
    ems = [_estimate_em(ch) for ch in txt]
    tot_em = max(0.5, sum(ems))
    span_w = float(max(1, ix1 - ix0))

    char_rgb: list[np.ndarray | None] = []
    char_lab: list[np.ndarray | None] = []
    char_bg_rgb: list[np.ndarray | None] = []
    acc = 0.0
    for ch, em in zip(txt, ems):
        cx0 = ix0 + int(round((acc / tot_em) * span_w))
        acc += em
        cx1 = ix0 + int(round((acc / tot_em) * span_w))
        cx1 = max(cx0 + 1, min(ix1, cx1))
        if ch.isspace():
            char_rgb.append(None)
            char_lab.append(None)
            char_bg_rgb.append(None)
            continue
        sub_m = ink_m[:, cx0:cx1]
        if int(sub_m.sum()) < 4:
            char_rgb.append(None)
            char_lab.append(None)
            char_bg_rgb.append(None)
            continue
        pts_c = crop_rgb[:, cx0:cx1][sub_m]
        d_c = de[:, cx0:cx1][sub_m]
        strong_m = d_c >= np.percentile(d_c, 45)
        med_c = np.median(pts_c[strong_m] if int(strong_m.sum()) >= 2 else pts_c, axis=0)
        col_bg = lab_to_rgb(
            np.median(eff_bg_lab[:, cx0:cx1], axis=(0, 1))
            if eff_bg_lab.ndim == 3
            else bg_lab
        )
        char_rgb.append(med_c)
        char_lab.append(rgb_to_lab(med_c))
        char_bg_rgb.append(col_bg)

    valid_labs = [c for c in char_lab if c is not None]
    if len(valid_labs) < 2:
        return None
    base_lab = np.median(np.vstack(valid_labs), axis=0)
    distant = max(valid_labs, key=lambda c: float(delta_e_cie2000(c, base_lab)))
    if float(delta_e_cie2000(base_lab, distant)) < 20:
        return None
    is_hi = [bool(c is not None and float(delta_e_cie2000(c, distant)) < float(delta_e_cie2000(c, base_lab))) for c in char_lab]
    if sum(is_hi) < 1 or sum(is_hi) == len(valid_labs):
        return None

    non_hi_rgbs = [char_rgb[i] for i in range(len(txt)) if not is_hi[i] and char_rgb[i] is not None]
    non_hi_hex = _rgb_to_hex(np.median(np.vstack(non_hi_rgbs), axis=0)) if non_hi_rgbs else base_hex

    if not readable(non_hi_hex):
        if not readable(base_hex):
            return None
        non_hi_hex = base_hex
    for idx in range(1, len(txt) - 1):
        if txt[idx].isspace() and is_hi[idx - 1] and is_hi[idx + 1]:
            is_hi[idx] = True

    runs: list[dict] = []
    cur_buf: list[str] = []
    cur_hi = is_hi[0]
    hi_rgbs: list[np.ndarray] = []
    hi_bgs: list[np.ndarray] = []

    def _flush_run(r_txt: str, r_hi: bool, r_rgbs: list[np.ndarray], r_bgs: list[np.ndarray]) -> None:
        if r_hi and r_rgbs:
            cand_rgb_f = np.median(np.vstack(r_rgbs), axis=0)
            cand_rgb_t = (int(round(cand_rgb_f[0])), int(round(cand_rgb_f[1])), int(round(cand_rgb_f[2])))
            if r_bgs:
                bg_f = np.median(np.vstack(r_bgs), axis=0)
                bg_t = (int(round(bg_f[0])), int(round(bg_f[1])), int(round(bg_f[2])))
                de_local = float(delta_e_cie2000(rgb_to_lab(cand_rgb_f), rgb_to_lab(bg_f)))
                min_cr_local = 2.35 if (size_pt >= 18 or de_local >= 34.0) else 2.85
                if _contrast_ratio(cand_rgb_t, bg_t) < min_cr_local or de_local < 22.0:
                    run_col = non_hi_hex
                else:
                    run_col = _rgb_to_hex(cand_rgb_f)
            else:
                run_col = _rgb_to_hex(cand_rgb_f)
        else:
            run_col = non_hi_hex
        if not readable(run_col):
            run_col = non_hi_hex
        if runs and runs[-1]['color'] == run_col:
            runs[-1]['text'] += r_txt
        else:
            runs.append({'text': r_txt, 'color': run_col, 'bold': bold_flag})

    for idx, ch in enumerate(txt):
        if is_hi[idx] != cur_hi and cur_buf:
            _flush_run(''.join(cur_buf), cur_hi, hi_rgbs, hi_bgs)
            cur_buf = []
            hi_rgbs = []
            hi_bgs = []
            cur_hi = is_hi[idx]
        cur_buf.append(ch)
        if is_hi[idx] and char_rgb[idx] is not None:
            hi_rgbs.append(char_rgb[idx])  # type: ignore[arg-type]
            if char_bg_rgb[idx] is not None:
                hi_bgs.append(char_bg_rgb[idx])  # type: ignore[arg-type]
    if cur_buf:
        _flush_run(''.join(cur_buf), cur_hi, hi_rgbs, hi_bgs)

    if len(runs) >= 4 and size_pt < 28:
        non_hi_lab = rgb_to_lab(_parse_hex(non_hi_hex))
        for run in runs:
            if run['color'] != non_hi_hex:
                color_lab = rgb_to_lab(_parse_hex(run['color']))
                if np.linalg.norm(color_lab[1:]) < 22 or delta_e_cie2000(color_lab, non_hi_lab) < 24:
                    return None
    if len(runs) >= 2 and any(r['color'] != non_hi_hex for r in runs) and ''.join(r['text'] for r in runs) == txt:
        return runs
    return None


def _detect_multicolor_runs(
    source_rgb: np.ndarray,
    text_node: dict,
    enclosing_style: dict | None,
    *,
    src_lab: np.ndarray | None = None,
    enclosing_bbox: Sequence[float] | None = None,
    fg_ink_mask=None,
) -> list[dict] | None:
    """Detect highlight color spans on single-line text (or populate per-paragraph `runs` on multi-line)."""
    bb = text_node.get('source_text_bbox') or text_node.get('bbox')
    if not bb or len(bb) != 4:
        return None
    h_img, w_img = source_rgb.shape[:2]
    x0, y0 = max(0, int(math.floor(bb[0]))), max(0, int(math.floor(bb[1])))
    x1, y1 = min(w_img, int(math.ceil(bb[0] + bb[2]))), min(h_img, int(math.ceil(bb[1] + bb[3])))
    if x1 <= x0 + 24 or y1 <= y0 + 8:
        return None

    lab_full = src_lab if src_lab is not None else rgb_to_lab(source_rgb)
    crop_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32)
    crop_lab = lab_full[y0:y1, x0:x1]

    p_y0 = max(0, int(math.floor(float(enclosing_bbox[1])))) if enclosing_bbox else 0
    p_y1 = min(h_img, int(math.ceil(float(enclosing_bbox[1]) + float(enclosing_bbox[3])))) if enclosing_bbox else h_img
    top_y0 = max(p_y0, y0 - 4)
    bot_y1 = min(p_y1, y1 + 4)
    rim_top = lab_full[top_y0:y0, x0:x1] if y0 > top_y0 else crop_lab[:2, :, :]
    rim_bot = lab_full[y1:bot_y1, x0:x1] if bot_y1 > y1 else crop_lab[-2:, :, :]
    top_flat = rim_top.reshape(-1, 3)
    bot_flat = rim_bot.reshape(-1, 3)
    top_span = float(delta_e_cie2000(np.percentile(top_flat, 90, axis=0), np.percentile(top_flat, 10, axis=0)))
    bot_span = float(delta_e_cie2000(np.percentile(bot_flat, 90, axis=0), np.percentile(bot_flat, 10, axis=0)))
    # If one rim grazes an underline/accent bar while the opposite rim is clean, trust the clean rim.
    if top_span <= 14.0 and bot_span >= 24.0:
        clean_rim_2d = rim_top
    elif bot_span <= 14.0 and top_span >= 24.0:
        clean_rim_2d = rim_bot
    else:
        clean_rim_2d = np.concatenate([rim_top, rim_bot], axis=0)
    rim = clean_rim_2d.reshape(-1, 3)
    rim_col_med = np.median(clean_rim_2d, axis=0)
    rim_span = float(delta_e_cie2000(np.percentile(rim, 90, axis=0), np.percentile(rim, 10, axis=0)))
    has_grad_bg = bool(enclosing_style and enclosing_style.get('fill_gradient')) or rim_span >= 10.0
    bg_lab_field: np.ndarray | None = None
    if has_grad_bg:
        bg_lab_field = np.broadcast_to(rim_col_med[None, :, :], crop_lab.shape).copy()
        bg_lab = np.median(rim, axis=0)
    else:
        bg_rgb = None
        if enclosing_style and enclosing_style.get('fill') and enclosing_style.get('fill') != 'none':
            bg_rgb = _parse_hex(str(enclosing_style['fill']))
        if bg_rgb is not None:
            bg_lab = rgb_to_lab(np.asarray(bg_rgb, dtype=np.float32))
        else:
            bg_lab = np.median(rim, axis=0)

    txt = str(text_node.get('text', ''))
    base_hex = str(text_node.get('color') or 'FFFFFF').upper()
    bold_flag = bool(text_node.get('bold', False))

    ink_crop = fg_ink_mask[y0:y1, x0:x1] if fg_ink_mask is not None else None
    run_args = dict(
        surface_rgb=text_node.get('_surface_bg_rgb'), size_pt=text_node.get('font', {}).get('size_pt', 16)
    )
    if 'paragraphs' in text_node:
        paras = text_node['paragraphs']
        n_p = len(paras)
        if n_p >= 1:
            bh_tot = y1 - y0
            for idx_p, p in enumerate(paras):
                py0 = int(round(idx_p * bh_tot / n_p))
                py1 = int(round((idx_p + 1) * bh_tot / n_p))
                if py1 - py0 >= 8:
                    sub_bg_f = bg_lab_field[py0:py1] if bg_lab_field is not None else None
                    pruns = _detect_line_multicolor_runs(
                        crop_rgb[py0:py1],
                        crop_lab[py0:py1],
                        bg_lab,
                        str(p.get('text', '')),
                        str(p.get('color', base_hex)).upper(),
                        bool(p.get('bold', bold_flag)),
                        bg_lab_field=sub_bg_f,
                        ink_mask=ink_crop[py0:py1] if ink_crop is not None else None,
                        **run_args,
                    )
                    if pruns:
                        p['runs'] = pruns
        return None

    if '\n' in txt:
        lines_t = txt.split('\n')
        n_l = len(lines_t)
        bh_tot = y1 - y0
        found_any = False
        per_line_runs: list[list[dict] | None] = []
        for idx_l, lt in enumerate(lines_t):
            ly0 = int(round(idx_l * bh_tot / n_l))
            ly1 = int(round((idx_l + 1) * bh_tot / n_l))
            sub_bg_f = bg_lab_field[ly0:ly1] if bg_lab_field is not None else None
            lruns = (
                _detect_line_multicolor_runs(
                    crop_rgb[ly0:ly1],
                    crop_lab[ly0:ly1],
                    bg_lab,
                    lt,
                    base_hex,
                    bold_flag,
                    bg_lab_field=sub_bg_f,
                    ink_mask=ink_crop[ly0:ly1] if ink_crop is not None else None,
                    **run_args,
                )
                if (ly1 - ly0 >= 8)
                else None
            )
            if lruns:
                found_any = True
            per_line_runs.append(lruns)
        if found_any and all(lt for lt in lines_t):
            lsp = float(text_node.get('line_spacing_pt') or round(float(text_node['font']['size_pt']) * 1.35, 1))
            text_node['paragraphs'] = [
                {
                    'text': lt,
                    'font': dict(text_node['font']),
                    'bold': bold_flag,
                    'color': base_hex,
                    'align': text_node.get('align', 'left'),
                    'line_spacing_pt': lsp,
                    **({'runs': lr} if lr else {}),
                }
                for lt, lr in zip(lines_t, per_line_runs)
            ]
        return None

    return _detect_line_multicolor_runs(
        crop_rgb,
        crop_lab,
        bg_lab,
        txt,
        base_hex,
        bold_flag,
        bg_lab_field=bg_lab_field,
        ink_mask=ink_crop,
        **run_args,
    )
