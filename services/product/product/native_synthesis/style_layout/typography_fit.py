"""Style layout: typography fit."""
from __future__ import annotations

from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import TextBlockSpec
from ..contracts import ThemePaletteSpec
from ..core.color_lab import adjust_ink_for_contrast_lab as _adjust_ink_for_contrast_lab
from ..core.color_lab import contrast_ratio as _contrast_ratio
from ..core.color_lab import parse_hex as _parse_hex
from ..core.color_lab import rel_lum as _rel_lum
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import container_usable_chord_x as _container_usable_chord_x
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import delta_e_rgb
from ..cv_anchors import rgb_to_lab
from collections.abc import Sequence
from statistics import median
import math
import numpy as np
import re
from .typography_primitives import (PX_PER_PT, _estimate_em, _fit_size_pt, _header_label_alignment, _hex, _is_locked, _strip_bullet_prefix)


def _eval_shape_rgba_at_point(shape: NativeShapeSpec, style: dict, px: float, py: float) -> tuple[np.ndarray, float] | None:
    if not style or style.get('fill') == 'none':
        return None
    sx, sy, sw, sh = [float(v) for v in shape.bbox[:4]]
    fg = style.get('fill_gradient')
    if fg and fg.get('stops') and len(fg['stops']) >= 2:
        ang = float(fg.get('angle_deg', 90.0)) % 360.0
        if abs(ang) <= 1e-2 or abs(ang - 360.0) <= 1e-2:
            u = max(0.0, min(1.0, (px - sx) / max(1.0, sw)))
        elif abs(ang - 90.0) <= 1e-2:
            u = max(0.0, min(1.0, (py - sy) / max(1.0, sh)))
        else:
            u = 0.5
        s0, s1 = fg['stops'][0], fg['stops'][-1]
        c0 = np.asarray(_parse_hex(s0.get('color')) or (255, 255, 255), dtype=np.float32)
        c1 = np.asarray(_parse_hex(s1.get('color')) or (255, 255, 255), dtype=np.float32)
        op0 = float(s0.get('opacity', style.get('fill_opacity', 1.0)))
        op1 = float(s1.get('opacity', style.get('fill_opacity', 1.0)))
        col_u = c0 * (1.0 - u) + c1 * u
        op_u = op0 * (1.0 - u) + op1 * u
        return col_u, max(0.0, min(1.0, op_u))

    col = _parse_hex(style.get('fill'))
    if col is None:
        return None
    op = float(style.get('fill_opacity', 1.0))
    return np.asarray(col, dtype=np.float32), max(0.0, min(1.0, op))


def _composite_ancestor_bg_rgb(
    source_rgb: np.ndarray,
    fg_ink_mask: np.ndarray | None,
    tb_bbox: Sequence[float],
    tid: str,
    host_of: dict[str, str],
    shape_by_id: dict[str, NativeShapeSpec],
    shape_styles: dict[str, dict],
    photo_ids: set[str],
    canvas_primary_hex: str,
) -> tuple[int, int, int]:
    """Compute true composited backdrop RGB `B_local` at `tb_bbox` center by walking up
    the unified `host_of` ancestor chain from canvas/photo through translucent/fade shapes."""
    h_img, w_img = source_rgb.shape[:2]
    tcx = float(tb_bbox[0]) + float(tb_bbox[2]) * 0.5
    tcy = float(tb_bbox[1]) + float(tb_bbox[3]) * 0.5

    chain: list[str] = []
    cur = host_of.get(tid)
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        cur = host_of.get(cur)
    chain.reverse()  # root -> immediate host

    # Base backdrop: sample local non-ink source pixels around text box (reflects true sky/dark/photo canvas)
    rx0 = max(0, int(round(tb_bbox[0])) - 4)
    ry0 = max(0, int(round(tb_bbox[1])) - 4)
    rx1 = min(w_img, int(round(tb_bbox[0] + tb_bbox[2])) + 4)
    ry1 = min(h_img, int(round(tb_bbox[1] + tb_bbox[3])) + 4)
    base_rgb = np.asarray(_parse_hex(canvas_primary_hex) or (255, 255, 255), dtype=np.float32)
    if rx1 > rx0 and ry1 > ry0:
        sub = source_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
        if fg_ink_mask is not None:
            non_ink = ~fg_ink_mask[ry0:ry1, rx0:rx1]
            if int(non_ink.sum()) >= 12:
                base_rgb = np.median(sub[non_ink], axis=0)
            else:
                base_rgb = np.median(sub.reshape(-1, 3), axis=0)
        else:
            base_rgb = np.median(sub.reshape(-1, 3), axis=0)

    comp = base_rgb.copy()
    for anc_id in chain:
        if anc_id in photo_ids:
            # Photo pixels are already captured in `base_rgb` when no opaque shape sits above
            comp = base_rgb.copy()
            continue
        sh = shape_by_id.get(anc_id)
        st = shape_styles.get(anc_id)
        if sh is None or st is None:
            continue
        rgba = _eval_shape_rgba_at_point(sh, st, tcx, tcy)
        if rgba is not None:
            col_u, op_u = rgba
            comp = comp * (1.0 - op_u) + col_u * op_u

    return (
        max(0, min(255, int(round(float(comp[0]))))),
        max(0, min(255, int(round(float(comp[1]))))),
        max(0, min(255, int(round(float(comp[2]))))),
    )


def _collect_accent_bars(shapes: list[NativeShapeSpec]) -> list[NativeShapeSpec]:
    out: list[NativeShapeSpec] = []
    for s in shapes:
        w_s, h_s = float(s.bbox[2]), float(s.bbox[3])
        if s.role == 'accent_bar':
            out.append(s)
        elif s.geometry != 'line' and s.role in ('section_tag', 'card', 'subcard') and (
            (w_s <= 26.0 and h_s >= 16.0 and h_s >= 1.8 * w_s)
            or (h_s <= 14.0 and w_s >= 28.0 and w_s >= 2.5 * h_s)
        ):
            out.append(s)
    return out


def _collect_sibling_obstacles_for_text(
    tb: TextBlockSpec,
    pid: str | None,
    enclosing_shape: NativeShapeSpec | None,
    host_of: dict[str, str],
    parent_of: dict[str, str],
    bp: NativeSlideBlueprint,
) -> tuple[list[list[float]], list[list[float]]]:
    """Gather `(all_peer_boxes, hard_media_and_bar_boxes)` sharing `tb`'s container/band,
    including sibling `photo` thumbnails (`P06 va_photo_4`) that do NOT host `tb`."""
    hosted_ancestors: set[str] = set()
    cur_h = host_of.get(tb.id)
    while cur_h and cur_h not in hosted_ancestors:
        hosted_ancestors.add(cur_h)
        cur_h = host_of.get(cur_h)

    peers: list[list[float]] = []
    hard_obs: list[list[float]] = []

    if pid is not None and enclosing_shape is not None:
        pbox = enclosing_shape.bbox
        for t2 in bp.text_blocks:
            if t2.id != tb.id and parent_of.get(t2.id) == pid:
                peers.append(list(t2.bbox))
        for s2 in bp.shapes:
            if s2.id == pid or s2.id in hosted_ancestors or s2.role == 'outer_group_frame':
                continue
            s2_area = max(1.0, s2.bbox[2] * s2.bbox[3])
            if parent_of.get(s2.id) == pid or (
                s2_area < 0.75 * (pbox[2] * pbox[3]) and _inter(s2.bbox, pbox) >= 0.45 * s2_area
            ):
                peers.append(list(s2.bbox))
                hard_obs.append(list(s2.bbox))
        for a2 in bp.visual_assets:
            if a2.id in hosted_ancestors:
                continue
            a2_area = max(1.0, a2.bbox[2] * a2.bbox[3])
            if parent_of.get(a2.id) == pid or (
                a2_area < 0.80 * (pbox[2] * pbox[3]) and _inter(a2.bbox, pbox) >= 0.40 * a2_area
            ):
                peers.append(list(a2.bbox))
                hard_obs.append(list(a2.bbox))
    else:
        for t2 in bp.text_blocks:
            if t2.id != tb.id and parent_of.get(t2.id) is None:
                peers.append(list(t2.bbox))
        for a2 in bp.visual_assets:
            if a2.id in hosted_ancestors:
                continue
            if parent_of.get(a2.id) is None and a2.asset_kind in ('icon', 'photo', 'embedded_ui', 'logo'):
                peers.append(list(a2.bbox))
                hard_obs.append(list(a2.bbox))

    return peers, hard_obs


def _calibrate_text_block(
    source_rgb: np.ndarray,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray | None,
    tb: TextBlockSpec,
    ocr_by_id: dict[str, dict],
    enclosing_shape: NativeShapeSpec | None,
    enclosing_style: dict | None,
    same_parent_peers: list[list[float]],
    accent_bar_shapes: list[NativeShapeSpec],
    slide_size: tuple[int, int],
    latin_font: str,
    ea_font: str,
    *,
    font_faces: Sequence[dict] = (),
    host_of: dict[str, str],
    shape_by_id: dict[str, NativeShapeSpec],
    shape_styles: dict[str, dict],
    photo_ids: set[str],
    theme: ThemePaletteSpec,
    preserved_shell: bool = False,
    gutter_icons: Sequence = (),
    sole_text_in_card: bool = False,
    text_count_in_parent: int = 1,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    w_img, h_img = slide_size
    text_locked = _is_locked(locked_fields, tb.id, 'text')
    bbox_locked = _is_locked(locked_fields, tb.id, 'bbox')
    color_locked = _is_locked(locked_fields, tb.id, 'color')
    size_locked = _is_locked(locked_fields, tb.id, 'size_pt')
    align_locked = _is_locked(locked_fields, tb.id, 'align')
    bold_locked = _is_locked(locked_fields, tb.id, 'bold')

    lines = [ocr_by_id[oid] for oid in tb.ocr_ids if oid in ocr_by_id]
    raw_lines_txt: list[str] = []
    line_boxes: list[list[float]] = []

    if text_locked and tb.explicit_text:
        for part in str(tb.explicit_text).splitlines():
            if part.strip():
                raw_lines_txt.append(part.strip())
        per_h = max(10.0, float(tb.bbox[3]) / max(1, len(raw_lines_txt)))
        line_boxes = [[float(tb.bbox[0]), float(tb.bbox[1]), float(tb.bbox[2]), per_h] for _ in raw_lines_txt]
    elif lines:
        lines.sort(key=lambda ln: (float(ln['bbox'][1]), float(ln['bbox'][0])))
        for ln in lines:
            raw_t = str(ln.get('text', '')).strip()
            if not raw_t:
                continue
            lb = [float(v) for v in ln['bbox']]
            if line_boxes:
                px, py, pw, ph = line_boxes[-1]
                ov_y_row = min(py + ph, lb[1] + lb[3]) - max(py, lb[1])
                if ov_y_row >= 0.45 * min(ph, lb[3]) and lb[0] >= px + pw * 0.65:
                    raw_lines_txt[-1] = f'{raw_lines_txt[-1]}   {raw_t}'
                    nx0 = min(px, lb[0])
                    ny0 = min(py, lb[1])
                    nx1 = max(px + pw, lb[0] + lb[2])
                    ny1 = max(py + ph, lb[1] + lb[3])
                    line_boxes[-1] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                    continue
            raw_lines_txt.append(raw_t)
            line_boxes.append(lb)
    elif tb.explicit_text:
        for part in str(tb.explicit_text).splitlines():
            if part.strip():
                raw_lines_txt.append(part.strip())
        per_h = max(10.0, float(tb.bbox[3]) / max(1, len(raw_lines_txt)))
        line_boxes = [[float(tb.bbox[0]), float(tb.bbox[1]), float(tb.bbox[2]), per_h] for _ in raw_lines_txt]

    if not raw_lines_txt:
        raw_lines_txt = [' ']
        line_boxes = [[float(tb.bbox[0]), float(tb.bbox[1]), float(tb.bbox[2]), max(10.0, float(tb.bbox[3]))]]
    elif not tb.intrinsic and not text_locked:
        from ..blueprint import _correct_domain_ocr
        raw_lines_txt = [_correct_domain_ocr(s) for s in raw_lines_txt]

    orig_source_text = '\n'.join(
        str(ocr_by_id[oid].get('text', '')).strip()
        for oid in tb.ocr_ids
        if oid in ocr_by_id and str(ocr_by_id[oid].get('text', '')).strip()
    ) if lines else '\n'.join(raw_lines_txt)
    override_reasons: list[str] = []
    if text_locked and '\n'.join(raw_lines_txt) != orig_source_text:
        override_reasons.append('vlm_review_ocr_correction')

    vert_accent_boxes = [s.bbox for s in accent_bar_shapes if s.bbox[2] <= 26.0 and s.bbox[3] >= 16.0]
    horz_accent_boxes = [s.bbox for s in accent_bar_shapes if s.bbox[3] <= 14.0 and s.bbox[2] >= 28.0]

    if not text_locked and len(raw_lines_txt) == 1 and tb.explicit_text:
        exp_s = str(tb.explicit_text).strip()
        cur_s = raw_lines_txt[0]
        if (
            len(cur_s) == len(exp_s) + 1
            and cur_s[0] in ('1', 'I', 'l', '|', '丨')
            and cur_s[1:].lstrip() == exp_s
            and line_boxes
            and any(
                ab[0] <= line_boxes[0][0] + 18.0
                and (min(line_boxes[0][1] + line_boxes[0][3], ab[1] + ab[3]) - max(line_boxes[0][1], ab[1])) >= 6.0
                for ab in vert_accent_boxes
            )
        ):
            raw_lines_txt[0] = exp_s
            line_boxes[0] = [float(v) for v in tb.bbox]
            override_reasons.append('accent_bar_ocr_prefix_strip')

    if not text_locked and tb.role == 'section_tag' and len(raw_lines_txt) == 1:
        spaced = re.sub(r'^(\d{2})([\u4e00-\u9fffA-Za-z])', r'\1 \2', raw_lines_txt[0])
        if spaced != raw_lines_txt[0]:
            raw_lines_txt[0] = spaced
            override_reasons.append('section_tag_index_spacing')

    # Offline or external OCR can return one paragraph rectangle for several physical lines.
    expanded_text, expanded_boxes = [], []
    for text, box in zip(raw_lines_txt, line_boxes):
        rows = [row for row in text.splitlines() if row.strip()]
        if not rows:
            continue
        x, y, w, h = box
        ink_h = h / (len(rows) + 0.22 * (len(rows) - 1))
        for index, row in enumerate(rows):
            expanded_text.append(row)
            expanded_boxes.append([x, y + index * 1.22 * ink_h, w, ink_h])
    if len(expanded_text) > len(raw_lines_txt):
        raw_lines_txt, line_boxes = expanded_text, expanded_boxes
    bullet_lines = [_strip_bullet_prefix(t) for t in raw_lines_txt]
    has_bullets = tb.is_bullet_list or tb.role == 'bullet_list' or sum(1 for _, b in bullet_lines if b) >= 2
    graphical_list = has_bullets and gutter_icons and not any(b for _, b in bullet_lines)
    if graphical_list:
        has_bullets = False
    from ..blueprint import _union_boxes

    ink_box = _union_boxes([ln['bbox'] for ln in lines], w_img, h_img) if lines and not bbox_locked else tb.bbox
    if preserved_shell:
        enclosing_shape = None
    is_single_line = len(raw_lines_txt) == 1 and not has_bullets

    locked_sz = getattr(tb, 'size_pt', None) if size_locked else None
    size_pt = round(float(locked_sz), 1) if locked_sz else _fit_size_pt(raw_lines_txt, line_boxes, is_single_line, tb.role,
        enclosing_shape.bbox[3] if enclosing_shape else None)
    bold = bool(tb.bold)
    if 'bold' not in tb.model_fields_set and not bold_locked:
        bold = tb.role in ('main_title', 'section_tag', 'card_title', 'pill_label', 'badge_symbol')
    t_align = tb.align

    # True composited ancestor surface & polarity-preserving ink measurement (ZERO #0F3A80 navy!)
    bg_rgb = _composite_ancestor_bg_rgb(
        source_rgb, fg_ink_mask, tb.bbox, tb.id, host_of, shape_by_id, shape_styles, photo_ids, theme.canvas_primary_hex
    )
    if preserved_shell or enclosing_shape is None:
        x, y, ww, hh = map(round, _clip_box(ink_box, w_img, h_img))
        pixels = source_rgb[y : y + hh, x : x + ww]
        if fg_ink_mask is not None:
            pixels = pixels[~fg_ink_mask[y : y + hh, x : x + ww]]
        if pixels.size >= 36:
            bg_rgb = tuple(np.median(pixels.reshape(-1, 3), axis=0))
    bg_lab = rgb_to_lab(np.asarray(bg_rgb, dtype=np.float32))

    if color_locked and _parse_hex(tb.color_hint):
        fg_rgb = _parse_hex(tb.color_hint)  # type: ignore[assignment]
        fg_hex = _hex(fg_rgb)

    else:
        x0 = max(0, int(round(tb.bbox[0])))
        y0 = max(0, int(round(tb.bbox[1])))
        x1 = min(w_img, int(round(tb.bbox[0] + tb.bbox[2])))
        y1 = min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
        sampled_fg: tuple[int, int, int] | None = None
        if x1 > x0 and y1 > y0:
            crop_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32)
            crop_lab = src_lab[y0:y1, x0:x1]
            de_bg = delta_e_cie2000(crop_lab, bg_lab)
            if fg_ink_mask is not None and int(fg_ink_mask[y0:y1, x0:x1].sum()) >= 6:
                m_ink = fg_ink_mask[y0:y1, x0:x1] & (de_bg >= 8.0)
            else:
                m_ink = de_bg >= 18.0
                if int(m_ink.sum()) < 6:
                    m_ink = de_bg >= max(10.0, float(np.percentile(de_bg, 75)))
            if int(m_ink.sum()) >= 6:
                de_ink = de_bg[m_ink]
                pts_ink = crop_rgb[m_ink]
                # Exclude faint AA fringe while preserving ALL distinct strong ink colors (e.g. white + gold spans)
                strong_ink = pts_ink[de_ink >= max(14.0, float(np.median(de_ink)))]
                pool_ink = strong_ink if len(strong_ink) >= 4 else pts_ink
                q_bins = (pool_ink.astype(np.int32) // 24)
                keys = q_bins[:, 0] * 144 + q_bins[:, 1] * 12 + q_bins[:, 2]
                uniq_k, counts_k = np.unique(keys, return_counts=True)
                dom_key = int(uniq_k[int(np.argmax(counts_k))])
                dom_seed = np.median(pool_ink[keys == dom_key], axis=0)
                in_mode = np.linalg.norm(pool_ink - dom_seed[None, :], axis=1) <= 44.0
                med_ink = np.median(pool_ink[in_mode] if int(in_mode.sum()) >= 3 else pool_ink, axis=0)
                sampled_fg = (int(round(float(med_ink[0]))), int(round(float(med_ink[1]))), int(round(float(med_ink[2]))))

        hinted = _parse_hex(tb.color_hint) if tb.color_hint else None
        min_cr = 3.0 if (size_pt >= 20.0 or (size_pt >= 16.0 and bold)) else 4.0

        if sampled_fg is not None:
            fg_lab_s = rgb_to_lab(np.asarray(sampled_fg, dtype=np.float32))
            polarity = 1 if float(fg_lab_s[0]) >= float(bg_lab[0]) else -1
            if hinted is not None and float(delta_e_rgb(sampled_fg, hinted)) <= 16.0 and _contrast_ratio(hinted, bg_rgb) >= min_cr:
                fg_rgb = hinted
            else:
                fg_rgb = _adjust_ink_for_contrast_lab(sampled_fg, bg_rgb, min_cr, polarity, theme)
        elif hinted is not None and _contrast_ratio(hinted, bg_rgb) >= 3.0:
            fg_rgb = hinted
        else:
            # Synthetic or blank-crop fallback: use measured theme light/dark ink (never hardcoded navy!)
            light_fb = _parse_hex(theme.measured_light_ink) or (255, 255, 255)
            dark_fb = _parse_hex(theme.measured_dark_ink) or (31, 41, 55)
            fg_rgb = light_fb if _rel_lum(bg_rgb) < 0.45 else dark_fb

        if enclosing_shape is not None and enclosing_shape.role == 'circle_badge' and _rel_lum(bg_rgb) < 0.45 and sampled_fg is None:
            fg_rgb = _parse_hex(theme.measured_light_ink) or (255, 255, 255)
            if not bold_locked and 'bold' not in tb.model_fields_set:
                bold = True
            if not align_locked:
                t_align = 'center'
        fg_hex = _hex(fg_rgb)

    fit_display_title = tb.role == 'main_title' and size_pt >= 72.0 and len(lines) == 1
    fit_compact_label = len(line_boxes) >= 2 and tb.role in ('section_tag', 'pill_label', 'card_title')
    if lines and not size_locked and not text_locked and (fit_display_title or fit_compact_label):
        # OCR boxes include padding. Measure the colored glyphs and compare
        # them with the same editable face, before sharing sizes across labels.
        from ...parallel_font_match import face
        record = next((f for f in font_faces if f.get('family') == ea_font and f.get('bold') == bold
                       and f.get('file')), None)
        if record is not None:
            try:
                font = face(record['file'], record.get('index', 0), 96)
            except (OSError, ValueError):
                font = None
            sizes = []
            for content, box in zip(raw_lines_txt, line_boxes):
                x, y, width, height = (round(v) for v in _clip_box(box, w_img, h_img))
                crop = source_rgb[y:y+height, x:x+width].astype(float)
                if font is None or not crop.size:
                    continue
                ink = np.abs(crop - np.asarray(_parse_hex(fg_hex))).max(axis=2) <= 40.0
                ys, xs = np.nonzero(ink)
                if len(xs) < 12 or len(xs) > 0.70 * width * height:
                    continue
                glyph = font.getmask(content).getbbox()
                if glyph and np.ptp(xs) > 0.45 * width and np.ptp(ys) > 0.40 * height:
                    sizes.append(96 / PX_PER_PT * min((np.ptp(xs)+1)/(glyph[2]-glyph[0]),
                                                       (np.ptp(ys)+1)/(glyph[3]-glyph[1])))
            if len(sizes) == len(line_boxes) and min(sizes) >= 0.80 * max(sizes):
                measured_size = float(median(sizes))
                if fit_display_title:
                    if size_pt < measured_size <= 1.7 * size_pt:
                        size_pt = round(measured_size, 1)
                else:
                    size_pt = round(min(size_pt, max(8.5, measured_size)), 1)

    # Joint obstacle-aware slot partitioning (with exact ellipse chords & accent-bar/photo clearances)
    bx, by, bw, bh = [float(v) for v in tb.bbox]
    tb_cx = bx + bw * 0.5
    max_em = max((_estimate_em(t) for t in raw_lines_txt), default=1.0)
    if preserved_shell and lines and not size_locked:
        # Under perspective a tall ink rectangle can greatly overestimate glyph advance.
        advances = [
            b[2] / (PX_PER_PT * _estimate_em(t)) for t, b in zip(raw_lines_txt, line_boxes) if _estimate_em(t) >= 3
        ]
        if advances:
            size_pt = min(size_pt, round(float(np.median(advances)), 1))
    est_text_w = PX_PER_PT * size_pt * max_em
    want_w = max(bw, est_text_w + max(8.0, bw * 0.08)) if is_single_line else max(bw, est_text_w + 8.0)
    if text_locked and not bbox_locked and is_single_line:
        # When text was edited (e.g. stripped leading misread char), fit natural text width cleanly
        want_w = max(24.0, est_text_w + 12.0)
    pad_w = max(8.0, want_w - bw)

    v_anchor = 'middle' if is_single_line else 'top'
    if bbox_locked:
        new_x, new_y, new_w, new_h = bx, by, bw, bh
    else:
        new_x, new_y, new_w, new_h = bx, max(0.0, by - 2.0), bw, bh + 4.0

        # Clear any overlapping horizontal underline accent bar
        for hb in horz_accent_boxes:
            if (min(bx + bw, hb[0] + hb[2]) - max(bx, hb[0])) >= 12.0 and _inter([bx, new_y, bw, new_h], hb) > 0.0:
                hb_cy = hb[1] + hb[3] * 0.5
                if (by + bh * 0.5) <= hb_cy:
                    new_h = max(12.0, min(new_h, hb[1] - 3.0 - new_y))
                else:
                    ny_cand = hb[1] + hb[3] + 4.0
                    new_h = max(12.0, (new_y + new_h) - ny_cand)
                    new_y = ny_cand

        if enclosing_shape is not None:
            sx, sy, sw, sh = enclosing_shape.bbox
            # Clamp ellipse vertical band away from extreme top/bottom curvature (`P05`)
            if enclosing_shape.geometry == 'ellipse' and text_count_in_parent >= 2:
                min_ey = sy + max(4.0, 0.10 * sh)
                max_ey1 = sy + sh - max(4.0, 0.10 * sh)
                if new_y + new_h > max_ey1:
                    new_y = max(min_ey, max_ey1 - new_h)
                    new_h = max(14.0, min(new_h, max_ey1 - new_y))
                elif new_y < min_ey:
                    new_y = min_ey

            chord_x0, chord_x1 = _container_usable_chord_x(enclosing_shape, new_y, new_y + new_h, pad_x=8.0)

            has_horz_peer = any(
                (min(by + bh, pb[1] + pb[3]) - max(by, pb[1])) > 4.0
                and (
                    pb[0] + pb[2] < bx + 8.0
                    or pb[0] > bx + bw - 8.0
                    or (
                        pb[2] <= 90.0
                        and (
                            (pb[0] <= bx + 36.0 and pb[0] + pb[2] < bx + bw - 36.0)
                            or (pb[0] > bx + 36.0 and pb[0] + pb[2] >= bx + bw - 36.0)
                        )
                    )
                )
                for pb in same_parent_peers
            )
            pure_center_roles = ('circle_badge', 'header_pill', 'section_tag')
            compact_center = enclosing_shape.role in ('card', 'subcard') and sh <= 200 and t_align == 'center'
            short_label = not has_bullets and len(raw_lines_txt) <= 3
            if (
                text_count_in_parent == 1
                and not same_parent_peers and short_label
                and (enclosing_shape.role in pure_center_roles or compact_center)
            ):
                if not align_locked and not compact_center:
                    t_align = _header_label_alignment(tb, enclosing_shape)
                v_anchor = 'middle'
                cx_in0, cx_in1 = _container_usable_chord_x(enclosing_shape, sy + 1.0, sy + sh - 1.0, pad_x=2.0)
                new_x = max(cx_in0, bx) if t_align == 'left' else cx_in0
                new_y = sy + 1.0
                right_edge = min(cx_in1, bx + bw) if t_align == 'right' else cx_in1
                new_w = max(12.0, right_edge - new_x)
                new_h = max(12.0, sh - 2.0)
            elif has_horz_peer or t_align != 'center':
                vert_ov_peers = [pb for pb in same_parent_peers if (min(by + bh, pb[1] + pb[3]) - max(by, pb[1])) >= 4.0]
                left_peers = [
                    pb for pb in vert_ov_peers
                    if not (pb[2] > 76.0 and pb[0] + pb[2] > bx + 0.42 * bw)
                    and not (pb[2] <= 8.0 and bx + 20.0 < pb[0] < bx + bw - 20.0)
                    and (
                        (pb[0] + pb[2]) <= bx + min(36.0, 0.42 * bw)
                        or (pb[2] <= 76.0 and pb[0] <= bx + 20.0 and (pb[0] + pb[2]) < bx + bw - 28.0)
                    )
                ]
                right_peers = [
                    pb for pb in vert_ov_peers
                    if pb[0] >= bx + max(bw - 36.0, 0.58 * bw)
                ]
                min_x0 = chord_x0
                if left_peers:
                    min_x0 = max(min_x0, max(pb[0] + pb[2] for pb in left_peers) + 10.0)
                for ab in vert_accent_boxes:
                    if ab[0] <= bx + 20.0 and ab[0] + ab[2] >= bx - 32.0 and (min(by + bh, ab[1] + ab[3]) - max(by, ab[1])) >= 5.0:
                        min_x0 = max(min_x0, ab[0] + ab[2] + 10.0)
                max_x1 = chord_x1
                if right_peers:
                    max_x1 = min(max_x1, min(pb[0] for pb in right_peers) - 8.0)
                new_x = max(bx, min_x0)
                if new_x > max_x1 - 16.0:
                    new_x = max(chord_x0, min_x0)
                avail_w = max(16.0, max_x1 - new_x)
                new_w = min(avail_w, max(min(bw, avail_w), min(want_w, avail_w)))
                if (t_align == 'left' and enclosing_shape.role in ('card', 'subcard')
                        and 56 <= sh <= 165 and text_count_in_parent == 1 and not same_parent_peers
                        and not has_bullets and len(raw_lines_txt) <= 4):
                    new_y, new_h, v_anchor = sy + 6.0, sh - 12.0, 'middle'
                elif text_count_in_parent == 1 and is_single_line and enclosing_shape.role in ('banner', 'header_pill', 'dropdown_box', 'subcard', 'section_tag'):
                    new_y = sy + 1.0
                    new_h = max(14.0, sh - 2.0)
                    v_anchor = 'middle'
                    if not align_locked and enclosing_shape.role in ('banner', 'header_pill') and left_peers:
                        t_align = 'left'
                elif text_count_in_parent >= 2:
                    pad_v = max(6.0, 0.10 * sh) if enclosing_shape.geometry == 'ellipse' else 2.0
                    new_y = max(sy + pad_v, by - 2.0)
                    new_h = min(sy + sh - new_y - pad_v, bh + 4.0)
                    if new_h < 14.0:
                        new_h = min(bh + 4.0, max(14.0, sh - 2.0 * pad_v))
            else:
                cx_in0, cx_in1 = _container_usable_chord_x(enclosing_shape, new_y, new_y + new_h, pad_x=4.0)
                if bw <= (cx_in1 - cx_in0):
                    new_x = cx_in0
                    new_w = max(12.0, cx_in1 - cx_in0)
                else:
                    new_x = max(0.0, bx - pad_w * 0.5)
                    new_w = min(float(w_img) - new_x, bw + pad_w)
                if (
                    text_count_in_parent == 1
                    and is_single_line
                    and (
                        enclosing_shape.role in ('banner', 'header_pill', 'dropdown_box', 'section_tag', 'circle_badge')
                        or (not same_parent_peers and enclosing_shape.role == 'subcard')
                        or sole_text_in_card
                    )
                ):
                    new_y = sy + 1.0
                    new_h = max(14.0, sh - 2.0)
                    v_anchor = 'middle'
                elif sole_text_in_card:
                    new_y = sy + 6.0
                    new_h = max(20.0, sh - 12.0)
                    v_anchor = 'middle'
                elif text_count_in_parent >= 2:
                    pad_v = max(6.0, 0.10 * sh) if enclosing_shape.geometry == 'ellipse' else 2.0
                    new_y = max(sy + pad_v, by - 2.0)
                    new_h = min(sy + sh - new_y - pad_v, bh + 4.0)
                    if new_h < 14.0:
                        new_h = min(bh + 4.0, max(14.0, sh - 2.0 * pad_v))
        else:
            # Unparented canvas text: enforce >= 10-14px clearance past any left vertical accent bar (NEVER reverted!)
            min_x0 = 0.0
            for ab in vert_accent_boxes:
                ov_y = min(by + bh, ab[1] + ab[3]) - max(by, ab[1])
                if ov_y >= 6.0 and ab[0] <= bx + 24.0 and (ab[0] + ab[2]) >= bx - 36.0:
                    gap_b = 12.0 if tb.role == 'main_title' else 10.0
                    min_x0 = max(min_x0, ab[0] + ab[2] + gap_b)
            for pb in same_parent_peers:
                ov_y = min(by + bh, pb[1] + pb[3]) - max(by, pb[1])
                if ov_y >= 6.0 and (pb[0] + pb[2]) <= bx + 24.0 and (pb[0] + pb[2]) >= bx - 24.0 and pb[2] <= 72.0:
                    min_x0 = max(min_x0, pb[0] + pb[2] + 8.0)

            if t_align == 'center':
                if min_x0 <= 0.0:
                    new_x = max(0.0, bx - pad_w * 0.5)
                    new_w = min(float(w_img) - new_x, bw + pad_w)
                else:
                    new_x = max(bx, min_x0)
                    new_w = min(float(w_img) - new_x - 8.0, want_w)
                if is_single_line and tb.role in ('main_title', 'subtitle', 'footer'):
                    ornaments = [s.bbox for s in shape_by_id.values()
                                 if s.role in ('accent_bar', 'divider_line') and s.parent_id is None
                                 and s.bbox[1] < by + bh and s.bbox[1] + s.bbox[3] > by]
                    left = max((p[0] + p[2] for p in ornaments if p[0] + p[2] <= bx), default=None)
                    right = min((p[0] for p in ornaments if p[0] >= bx + bw), default=None)
                    peers = [p for p in same_parent_peers if p[1] < by + bh and p[1] + p[3] > by]
                    if left is not None and right is not None:
                        slot_center = (left + right) / 2
                        available = right - left - 16
                        occupied = any(p[0] < right and p[0] + p[2] > left for p in peers)
                        if not occupied and abs(slot_center - tb_cx) <= 20 and available > 0:
                            new_w = available if available <= 1.6 * bw else min(new_w, available)
                            new_x = slot_center - new_w / 2
                            v_anchor = 'middle'
                    elif not ornaments and not peers and min_x0 <= 0 and abs(tb_cx - w_img / 2) <= 22:
                        new_x = (w_img - new_w) / 2
            else:
                max_x1 = float(w_img - 8)
                for pb in same_parent_peers:
                    if pb[0] > bx + bw * 0.55 and pb[1] < by + bh and (pb[1] + pb[3]) > by:
                        max_x1 = min(max_x1, pb[0] - 8.0)
                new_x = max(bx, min_x0)
                avail_u = max(24.0, max_x1 - new_x)
                new_w = min(avail_u, max(min(bw, avail_u), want_w))

        if sole_text_in_card and enclosing_shape is not None and has_bullets:
            new_y = enclosing_shape.bbox[1] + 6.0
            new_h = max(20.0, enclosing_shape.bbox[3] - 12.0)
            v_anchor = 'middle'
    if preserved_shell and not bbox_locked:
        new_x, new_y, bw, bh = ink_box
        available = min(
            [float(w_img) - new_x]
            + [
                p[0] - new_x - 4
                for p in same_parent_peers
                if p[0] >= new_x + bw and p[1] < new_y + bh and p[1] + p[3] > new_y
            ]
        )
        if not size_locked and est_text_w + 14 > available:
            size_pt *= max(0.94, min(1, (available - 14) / max(1, est_text_w)))
        new_w = min(available, max(bw, PX_PER_PT * size_pt * max_em + 14))
        if t_align == 'center':
            new_x = max(0, new_x + (bw - new_w) / 2)
        new_h, v_anchor = bh, 'top'
    if graphical_list and not bbox_locked:
        start = max(new_x, max(b[0] + b[2] for b in gutter_icons) + 8)
        new_w = max(12, new_w - (start - new_x))
        new_x = start
    single_wrap = (
        len(raw_lines_txt) > 1
        or has_bullets
        or (tb.role in ('body', 'subtitle') and (enclosing_shape is None or enclosing_shape.role not in ('dropdown_box', 'header_pill', 'banner', 'section_tag')))
    )
    if is_single_line and len(raw_lines_txt[0]) <= 24 and tb.role not in ('bullet_list',):
        single_wrap = False
    out: dict = {
        'id': tb.id,
        'bbox': _clip_box([new_x, new_y, new_w, new_h], w_img, h_img),
        'source_text_bbox': _clip_box(ink_box, w_img, h_img),
        '_surface_bg_rgb': list(bg_rgb),
        'orig_bbox': _clip_box(tb.bbox, w_img, h_img),
        'source_text': orig_source_text,
        'explicit_text': str(tb.explicit_text or '').strip(),
        'ocr_ids': list(tb.ocr_ids),
        'font': {'latin': latin_font, 'ea': ea_font, 'size_pt': size_pt},
        'bold': bold,
        'color': fg_hex,
        'align': t_align,
        'wrap': single_wrap,
        'insets': [0.0, 0.0, 0.0, 0.0],
        'vertical_anchor': v_anchor,
    }
    source_pitch_pt = None
    if len(lines) >= 2 and len(line_boxes) >= 2 and not text_locked:
        centers = [b[1] + b[3] / 2 for b in line_boxes]
        gaps = np.diff(centers)
        pitch_px = float(median(gaps))
        # Side-by-side OCR fragments and irregular subheadings are not a
        # leading measurement. Distinct, evenly spaced source rows are.
        if (pitch_px >= 0.85 * median(b[3] for b in line_boxes)
                and min(gaps) >= 0.80 * pitch_px and max(gaps) <= 1.20 * pitch_px):
            source_pitch_pt = pitch_px / PX_PER_PT
    if has_bullets and len(bullet_lines) >= 1:
        after_pt = 2.5
        line_spacing = round(size_pt * 1.42, 1)
        if source_pitch_pt is not None and size_pt <= source_pitch_pt <= 2.5 * size_pt:
            line_spacing = round(source_pitch_pt - after_pt, 1)
        cleaned = [(t if t.startswith(('\u2009', ' ')) else ('\u2009' + t)) for t, _ in bullet_lines if t]
        # Theme-aware bullet dot color (samples top theme accent if contrasting, else fg_hex)
        dot_color = fg_hex
        for acc_hex in (theme.accent_colors or []):
            acc_rgb = _parse_hex(acc_hex)
            if acc_rgb and _contrast_ratio(acc_rgb, bg_rgb) >= 2.6:
                dot_color = acc_hex.upper()
                break
        out['text'] = '\n'.join(cleaned)
        if out['text'] != orig_source_text and 'bullet_prefix_to_native' not in override_reasons:
            override_reasons.append('bullet_prefix_to_native')
        out['paragraphs'] = [
            {
                'text': line_txt if line_txt.startswith(('\u2009', ' ')) else ('\u2009' + line_txt),
                'font': {'latin': latin_font, 'ea': ea_font, 'size_pt': size_pt},
                'bold': False,
                'color': fg_hex,
                'align': 'left',
                'line_spacing_pt': line_spacing,
                'space_before_pt': 0.0,
                'space_after_pt': after_pt,
                **({'bullet': {'char': '•', 'color': dot_color, 'size_pct': 130}} if is_b or tb.is_bullet_list else {}),
            }
            for line_txt, is_b in bullet_lines if line_txt
        ]
    else:
        out['text'] = '\n'.join(raw_lines_txt)
        if len(raw_lines_txt) > 1:
            out['line_spacing_pt'] = round(size_pt * 1.35, 1)
            if source_pitch_pt is not None:
                min_pitch = 0.9 if tb.role in ('section_tag', 'pill_label', 'card_title') else 1.08
                if min_pitch * size_pt <= source_pitch_pt <= 1.8 * size_pt:
                    # OCR edges are quantized in pixels. Round the upper limit
                    # outward so a partial point does not squeeze the next row.
                    out['line_spacing_pt'] = min(out['line_spacing_pt'], float(math.ceil(source_pitch_pt)))
    if out['text'] != orig_source_text:
        if not override_reasons:
            override_reasons.append('text_calibration')
        out['text_override_reason'] = ';'.join(override_reasons)
    return out
