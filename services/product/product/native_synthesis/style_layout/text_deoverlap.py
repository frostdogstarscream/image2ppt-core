"""Style layout: text deoverlap."""
from __future__ import annotations

from ..contracts import NativeShapeSpec, NativeSlideBlueprint
from ..core.units import canvas_scale
from ..core.color_lab import parse_hex as _parse_hex
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import container_usable_chord_x as _container_usable_chord_x
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000, measure_boundary_de2000, rgb_to_lab
import copy
import math
import cv2
import numpy as np
import re
from .typography_primitives import (PX_PER_PT, _estimate_em, _is_locked, _has_horizontal_text_sibling, _text_row_center_bounds)
from .text_grid import (_align_text_grid, _lock_measured_font_sizes, _set_text_size, _unify_text_siblings)
from .scenery_and_runs import (_detect_multicolor_runs)
from .containment_dag import (_resolve_unified_host_dag)
from .surface_sampling import (_sample_shape_style)


def _deoverlap_sibling_texts(
    text_nodes: list[dict],
    slide_size: tuple[int, int],
    *,
    bp: NativeSlideBlueprint | None = None,
    parent_of: dict[str, str] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Resolve vertical/horizontal text-box collisions while preserving row symmetry and ellipse chords."""
    w_img, h_img = slide_size
    ordered = sorted(text_nodes, key=lambda t: (float(t['bbox'][1]), float(t['bbox'][0])))
    shape_map = {s.id: s for s in bp.shapes} if bp is not None else {}
    row_peers: dict[str, list[str]] = {}
    def clamp_parent_bottom(tn, old_y, old_h, collision_bottom=None):
        host = shape_map.get((parent_of or {}).get(tn['id']))
        if host is None or host.geometry == 'ellipse':
            return
        top, bottom = float(host.bbox[1]), float(host.bbox[1] + host.bbox[3])
        if old_y < top - 6.0 or old_y + old_h > bottom + 4.0:
            return
        max_y1 = bottom - 1.0
        n_lines = max(1, len(str(tn.get('text') or '').splitlines()))
        min_h = min(float(tn['bbox'][3]), max(16.0, float(tn.get('line_spacing_pt') or float(tn['font']['size_pt']) * 1.42) * PX_PER_PT * n_lines + 4.0))
        if tn['bbox'][1] + tn['bbox'][3] > max_y1:
            if max_y1 - tn['bbox'][1] >= min_h:
                tn['bbox'][3] = round(max_y1 - tn['bbox'][1], 2)
            elif collision_bottom is not None and max_y1 - min_h >= collision_bottom:
                tn['bbox'][1], tn['bbox'][3] = round(max_y1 - min_h, 2), round(min_h, 2)
    if bp is not None and parent_of is not None:
        by_role: dict[str, list[NativeShapeSpec]] = {}
        for s in bp.shapes:
            if s.role in ('card', 'subcard'):
                by_role.setdefault(s.role, []).append(s)
        for slist in by_role.values():
            rows: list[list[NativeShapeSpec]] = []
            for s in sorted(slist, key=lambda m: m.bbox[1]):
                placed = False
                for r in rows:
                    if abs(s.bbox[1] - r[0].bbox[1]) <= 12.0 and abs(s.bbox[3] - r[0].bbox[3]) <= 18.0:
                        r.append(s)
                        placed = True
                        break
                if not placed:
                    rows.append([s])
            for r in rows:
                if len(r) >= 2:
                    rids = [m.id for m in r]
                    for m in r:
                        row_peers[m.id] = rids
    for i in range(len(ordered)):
        a = ordered[i]
        ax, ay, aw, ah = [float(v) for v in a['bbox']]
        a_lines = max(1, len(a['text'].splitlines()))
        tight_ah = round(min(ah, max(16.0, float(a.get('line_spacing_pt') or a['font']['size_pt'] * 1.48) * PX_PER_PT * a_lines + 4.0)), 2)
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            bx, by, bw, bh = [float(v) for v in b['bbox']]
            same_row = abs(ay + ah / 2 - by - bh / 2) <= .45 * min(ah, bh)
            if same_row:
                left, right = (a, b) if ax <= bx else (b, a)
                lx, ly, lw, lh = map(float, left['bbox'])
                rx, ry, rw, rh = map(float, right['bbox'])
                if lx < rx and not left.get('wrap', True) and rx - lx - lw < 16:
                    current_pt = float(left['font']['size_pt'])
                    original_pt = left.setdefault('_pre_deoverlap_pt', current_pt)
                    em = max((_estimate_em(line) for line in left['text'].splitlines()), default=0)
                    estimated = em * current_pt * PX_PER_PT * (1.06 if left.get('bold') else 1.0)
                    left_limit = float(w_img) - 4
                    left_parent = shape_map.get((parent_of or {}).get(left['id']))
                    if left_parent is not None:
                        left_limit = min(left_limit, left_parent.bbox[0] + left_parent.bbox[2] - 4)
                    if estimated > min(rx - 6, left_limit) - lx:
                        right_limit = float(w_img) - 4
                        parent = shape_map.get((parent_of or {}).get(right['id']))
                        if parent is not None:
                            right_limit = min(right_limit, parent.bbox[0] + parent.bbox[2] - 4)
                        for other in ordered:
                            ox, oy, ow, oh = other['bbox']
                            if other is not right and other is not left and ox > rx and abs(oy + oh / 2 - ry - rh / 2) <= .45 * min(oh, rh):
                                right_limit = min(right_limit, ox - 4)
                        if not _is_locked(locked_fields, right['id'], 'bbox'):
                            shift = max(0.0, min(24.0, estimated - (rx - lx - 6), right_limit - rx - rw))
                            rx += shift
                            right['bbox'][0] = rx
                        available = min(rx - 6, left_limit) - lx
                        if estimated > available and not _is_locked(locked_fields, left['id'], 'size_pt'):
                            _set_text_size(left, min(current_pt, max(8.0, .78 * original_pt, current_pt * available / estimated)))
                        if not _is_locked(locked_fields, left['id'], 'bbox'):
                            left['bbox'][2] = max(0.0, min(rx - 4, left_limit) - lx)
                ax, ay, aw, ah = map(float, a['bbox'])
                bx, by, bw, bh = map(float, b['bbox'])
            x_ov = min(ax + aw, bx + bw) - max(ax, bx)
            if x_ov <= 2.0:
                continue
            y_ov = (ay + ah) - by
            if y_ov <= 2.0:
                continue
            if abs((ay + ah * 0.5) - (by + bh * 0.5)) <= 0.45 * min(max(1.0, ah), max(1.0, bh)) and abs(ax - bx) >= 16.0:
                if ax < bx and not _is_locked(locked_fields, a['id'], 'bbox'):
                    aw = round(max(20.0, bx - ax - 4.0), 2)
                    a['bbox'][2] = aw
                elif bx <= ax and not _is_locked(locked_fields, b['id'], 'bbox'):
                    b['bbox'][2] = round(max(20.0, ax - bx - 4.0), 2)
                continue
            if x_ov < 0.45 * min(max(1.0, aw), max(1.0, bw)):
                continue
            if not _is_locked(locked_fields, a['id'], 'bbox'):
                a['bbox'][3] = tight_ah
                ah = tight_ah
            if ay + ah + 2.0 > by and not _is_locked(locked_fields, b['id'], 'bbox'):
                new_by = round(min(float(h_img) - bh, ay + ah + 3.0), 2)
                if new_by > by:
                    delta_y = new_by - by
                    b['bbox'][1] = new_by
                    if parent_of is not None:
                        b_pid = parent_of.get(b['id'])
                        p_sh_b = shape_map.get(b_pid) if b_pid else None
                        if p_sh_b is not None and p_sh_b.geometry == 'ellipse':
                            # Keep pushed text inside ellipse bottom chord (`P05`)
                            max_ey1 = p_sh_b.bbox[1] + p_sh_b.bbox[3] - max(5.0, 0.10 * p_sh_b.bbox[3])
                            if b['bbox'][1] + b['bbox'][3] > max_ey1:
                                b['bbox'][3] = round(max(14.0, max_ey1 - b['bbox'][1]), 2)
                            cx0_e, cx1_e = _container_usable_chord_x(p_sh_b, b['bbox'][1], b['bbox'][1] + b['bbox'][3], pad_x=6.0)
                            nx_e = max(b['bbox'][0], cx0_e)
                            nw_e = max(24.0, min(b['bbox'][0] + b['bbox'][2], cx1_e) - nx_e)
                            b['bbox'] = _clip_box([nx_e, b['bbox'][1], nw_e, b['bbox'][3]], w_img, h_img)
                        if b_pid and b_pid in row_peers:
                            for p_tn in ordered:
                                if p_tn is b or _is_locked(locked_fields, p_tn['id'], 'bbox'):
                                    continue
                                if parent_of.get(p_tn['id']) in row_peers[b_pid] and abs(p_tn['bbox'][1] - by) <= 4.0:
                                    old_y, old_h = p_tn['bbox'][1], p_tn['bbox'][3]
                                    p_tn['bbox'][1] = round(min(float(h_img) - p_tn['bbox'][3], p_tn['bbox'][1] + delta_y), 2)
                                    clamp_parent_bottom(p_tn, old_y, old_h)
                        clamp_parent_bottom(b, by, bh, ay + ah + 1.0)


def _enforce_ellipse_chord_bounds(
    text_nodes: list[dict],
    bp: NativeSlideBlueprint,
    parent_of: dict[str, str],
    slide_size: tuple[int, int],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Ensure every text node inside an `ellipse` container (`P05 sh_top_oval`) stays strictly
    within the rising ellipse chord at its vertical band (even after `lock_post_asset_alignment`)."""
    w_img, h_img = slide_size
    scale = canvas_scale(w_img, h_img)
    shape_map = {s.id: s for s in bp.shapes}
    for tn in text_nodes:
        if _is_locked(locked_fields, tn['id'], 'bbox'):
            continue
        pid = parent_of.get(tn['id'])
        p_sh = shape_map.get(pid) if pid else None
        if p_sh is None or p_sh.geometry != 'ellipse':
            continue
        text = str(tn.get('text') or '').strip()
        if p_sh.role == 'circle_badge' and (min(p_sh.bbox[2:]) < 72 * scale or
                (len(text) <= 2 and not any('\u4e00' <= c <= '\u9fff' for c in text))):
            continue
        sx, sy, sw, sh = p_sh.bbox
        min_ey = sy + max(4.0 * scale, 0.10 * sh)
        max_ey1 = sy + sh - max(5.0 * scale, 0.10 * sh)
        tx, ty, tw, th = [float(v) for v in tn['bbox']]
        if ty < min_ey:
            ty = min_ey
        if ty + th > max_ey1:
            if max_ey1 - ty >= 16.0 * scale:
                th = max_ey1 - ty
            else:
                ty = max(min_ey, max_ey1 - min(th, max(16.0 * scale, 0.34 * sh)))
                th = max(14.0 * scale, max_ey1 - ty)
        cx0, cx1 = _container_usable_chord_x(p_sh, ty, ty + th, pad_x=8.0 * scale, scale=scale)
        nx = max(tx, cx0)
        nx1 = min(tx + tw, cx1)
        if nx1 - nx < 36.0 * scale and not _has_horizontal_text_sibling(tn, text_nodes, parent_of):
            nx = cx0
            nx1 = cx1
        fitted_width = max(24.0 * scale, nx1 - nx)
        if (tn.get('align') == 'center' or nx1 - nx < 24.0 * scale) and not _has_horizontal_text_sibling(tn, text_nodes, parent_of):
            nx = sx + sw / 2 - fitted_width / 2
        tn['bbox'] = _clip_box([nx, ty, fitted_width, th], w_img, h_img)


def _strip_glued_cjk_icon_prefixes(
    text_nodes: list[dict],
    extracted_assets: list[dict],
    *,
    photo_boxes: list[list[float]] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Strip non-word symbol prefixes with icon overlap; preserve CJK characters."""
    icons = [a for a in extracted_assets if a.get('asset_kind') in ('icon', 'vector_icon')]
    if not icons:
        return
    for tn in text_nodes:
        if _is_locked(locked_fields, tn['id'], 'text'):
            continue
        reason = str(tn.get('text_override_reason') or '')
        if 'icon' in reason or 'glyph_strip' in reason or 'prefix_strip' in reason:
            continue
        txt = str(tn.get('text') or '').strip()
        if '\n' in txt or len(txt) < 4:
            continue
        ch0 = txt[0]
        if ch0 not in '⊕⊗□■○●':
            continue
        src_bb = tn.get('source_text_bbox') or tn['bbox']
        # A modeled icon on a photo label can itself be transcribed as the first glyph.
        # Preserve continuous prose elsewhere, even when a provisional icon box drifts over it.
        on_photo = any(_center_in(src_bb, pb) for pb in (photo_boxes or ()))
        sz = float((tn.get('font') or {}).get('size_pt') or 14.0)
        char_px_est = max(14.0, PX_PER_PT * sz)
        if len(txt) <= 5 and float(src_bb[2]) > (len(txt) + 0.75) * char_px_est:
            continue
        if tn.get('explicit_text') == txt and len(txt) <= 6:
            continue
        char_w = float(src_bb[2]) / max(1, len(txt))
        first_box = [float(src_bb[0]), float(src_bb[1]), char_w * 1.15, float(src_bb[3])]
        f_area = max(1.0, first_box[2] * first_box[3])
        if any(
            (min(first_box[1] + first_box[3], ic['bbox'][1] + ic['bbox'][3]) - max(first_box[1], ic['bbox'][1])) >= 0.55 * min(first_box[3], max(1.0, ic['bbox'][3]))
            and _inter(first_box, ic['bbox']) >= 0.35 * min(f_area, max(1.0, ic['bbox'][2] * ic['bbox'][3]))
            and (ic['bbox'][0] + ic['bbox'][2]) > (src_bb[0] + 2.0)
            for ic in icons
        ):
            stripped = txt[1:].lstrip()
            if not stripped:
                continue
            tag = 'photo_icon_glyph_strip' if on_photo else 'icon_glyph_prefix_strip'
            tn['text'] = stripped
            tn['text_override_reason'] = f'{reason};{tag}' if reason else tag
            if not _is_locked(locked_fields, tn['id'], 'bbox') and tn['bbox'][0] < first_box[0] + char_w * 0.7:
                shift = char_w
                tn['bbox'][0] = round(tn['bbox'][0] + shift, 1)
                tn['bbox'][2] = round(max(20.0, tn['bbox'][2] - shift), 1)


def _fit_nonwrapping_single_line_texts(
    measured: dict,
    slide_size: tuple[int, int],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Widen or gently scale single-line non-wrapping text inside `dropdown_box`/`subcard`."""
    scale = canvas_scale(*slide_size)
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured['parent_of']
    shape_by_id = {s.id: s for s in bp.shapes}
    extracted = measured.get('extracted_assets') or [
        {'id': a.id, 'asset_kind': a.asset_kind, 'bbox': list(a.bbox)} for a in bp.visual_assets
    ]
    for tn in measured.get('text_nodes', []):
        txt = str(tn.get('text') or '').strip()
        if not txt or tn.get('wrap') or '\n' in txt:
            continue
        pid = parent_of.get(tn['id'])
        p_sh = shape_by_id.get(pid) if pid else None
        if (
            p_sh is None
            or (p_sh.role not in ('dropdown_box', 'subcard', 'header_pill', 'banner', 'section_tag', 'card', 'circle_badge') and p_sh.geometry != 'ellipse')
            or pid in measured.get('preserved_shell_shape_ids', ())
        ):
            continue
        sz = float(tn.get('font', {}).get('size_pt') or 14.0)
        if p_sh.role == 'circle_badge' and (min(p_sh.bbox[2:]) < 72 * scale or
                (len(txt) <= 2 and not any('\u4e00' <= c <= '\u9fff' for c in txt))):
            continue
        est_w = PX_PER_PT * sz * _estimate_em(txt) + 8.0 * scale
        if (p_sh.bbox[2] <= max(360 * scale, est_w * 1.10) and tn.get('bold')
                and any('\u4e00' <= char <= '\u9fff' for char in txt)
                and (p_sh.role in ('subcard', 'header_pill', 'circle_badge', 'section_tag') or p_sh.geometry == 'ellipse')):
            est_w = PX_PER_PT * sz * _estimate_em(txt) * 1.10 + 8.0 * scale
        left_limit, right_limit = _container_usable_chord_x(p_sh, tn['bbox'][1], tn['bbox'][1] + tn['bbox'][3], pad_x=6.0 * scale, scale=scale)
        right_icons = [
            ic for ic in extracted
            if ic.get('asset_kind') in ('icon', 'vector_icon')
            and (parent_of.get(ic['id']) == pid or _center_in(ic['bbox'], p_sh.bbox))
            and ic['bbox'][0] - tn['bbox'][0] >= .65 * (tn.get('source_text_bbox') or tn['bbox'])[2]
            and (min(tn['bbox'][1] + tn['bbox'][3], ic['bbox'][1] + ic['bbox'][3]) - max(tn['bbox'][1], ic['bbox'][1])) >= 4.0 * scale
        ]
        if right_icons:
            # The adjacent raster icon can occupy the entire boundary pixel.
            right_limit = min(right_limit, min(ic['bbox'][0] for ic in right_icons) - math.ceil(4.0 * scale))
        if not _is_locked(locked_fields, tn['id'], 'bbox'):
            if p_sh.role == 'dropdown_box' and est_w > (right_limit - tn['bbox'][0]) and tn['bbox'][0] > p_sh.bbox[0] + 16.0 * scale:
                tn['bbox'][0] = round(max(p_sh.bbox[0] + 16.0 * scale, tn['bbox'][0] - 8.0 * scale, right_limit - est_w), 1)
            max_box_w = round(max(24.0 * scale, right_limit - tn['bbox'][0]), 1)
            if tn.get('align') == 'center' and (p_sh.role in ('header_pill', 'banner', 'section_tag', 'circle_badge', 'subcard') or p_sh.geometry == 'ellipse'):
                # Preserve exact horizontal center on centered pills/tags!
                center, left_limit, right_limit = _text_row_center_bounds(tn, measured.get('text_nodes', []), parent_of, p_sh, left_limit, right_limit)
                available = max(scale, 2 * min(center - left_limit, right_limit - center))
                width = min(available, max(tn['bbox'][2], est_w))
                tn['bbox'][0] = round(center - width / 2, 2)
                tn['bbox'][2] = round(width, 2)
            elif tn['bbox'][2] > max_box_w:
                tn['bbox'][2] = max_box_w
            elif est_w > tn['bbox'][2] and max_box_w > tn['bbox'][2]:
                tn['bbox'][2] = round(min(est_w, max_box_w), 1)
        if est_w > tn['bbox'][2] + 1.5 * scale and not _is_locked(locked_fields, tn['id'], 'size_pt'):
            floor_pt = (5.5 if sz < 10.5 * scale else 10.5) * scale
            new_pt = min(sz, round(max(floor_pt, sz * (tn['bbox'][2] / est_w) * 0.96), 1))
            tn['font']['size_pt'] = new_pt
            for p in tn.get('paragraphs', []):
                p['font']['size_pt'] = new_pt


def _guard_display_backings(measured, source):
    """Remove unsupported title plates and panels cutting across owned hero pixels."""
    bp = measured['blueprint']
    if bp.background.mode not in ('scenery_cleanplate', 'linear_gradient'):
        return
    lab = rgb_to_lab(source)
    height, width = source.shape[:2]
    removed = set(measured.get('suppressed_shape_ids', []))
    protected_assets = [a for a in bp.visual_assets if a.asset_kind in ('photo', 'embedded_ui', 'hero_cutout', 'logo')]
    for shape in bp.shapes:
        if shape.id in measured.get('preserved_shell_shape_ids', ()):
            continue
        if shape.role not in ('card', 'subcard', 'banner') or shape.fill_mode == 'none':
            continue
        if any(_inter(shape.bbox, a.bbox) >= .85 * a.bbox[2] * a.bbox[3] for a in protected_assets):
            continue
        x, y, w, h = shape.bbox
        crop = lab[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))]
        if not crop.size:
            continue
        interior = np.median(crop.reshape(-1, 3), axis=0)
        ring = np.zeros((height, width), bool)
        ring[max(0, round(y)-5):min(height, round(y+h)+5), max(0, round(x)-5):min(width, round(x+w)+5)] = True
        ring[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))] = False
        contrast = float(delta_e_cie2000(interior, np.median(lab[ring], axis=0))) if ring.any() else 0.0
        light_text = any(_center_in(n['bbox'], shape.bbox)
                         and _parse_hex(n.get('color', '000000')) is not None
                         and rgb_to_lab(_parse_hex(n.get('color', '000000')))[0] >= 75
                         for n in measured['text_nodes'])
        light_on_dark = light_text and (interior[0] <= 72 or np.linalg.norm(interior[1:]) >= 22)
        titles = [n for n in measured['text_nodes']
                  if n['font']['size_pt'] >= 34.0 or
                  ('\n' not in str(n.get('text', ''))
                   and not n.get('wrap') and len(n.get('paragraphs') or []) <= 1 and n['bbox'][3] >= 56.0)]
        partial_hero = any(a.asset_kind == 'hero_cutout' and a.bbox[2]*a.bbox[3] >= 45000
                           and 0.18 <= _inter(shape.bbox, a.bbox)/(a.bbox[2]*a.bbox[3]) <= 0.88
                           for a in bp.visual_assets)
        from .containment_dag import _display_backing_evidence
        owned, children, bde, ridge, clean, edges, scenic, sibling = _display_backing_evidence(measured, source, lab, shape)
        if bde >= 10 or children or len(owned) >= 2 or sibling:
            continue
        partial_hero = partial_hero and (not owned or (bde < 3.2 and ridge is None and not clean))
        sliced_stat = bde < 3.5 and ridge is None and any(n['bbox'][3] >= 52 and re.fullmatch(r'[\d,.%+\s]+', n['text'])
                          and not (measured.get('parent_of', {}).get(n['id']) or n.get('parent_id')
                                   or next((t.parent_id for t in bp.text_blocks if t.id == n['id']), None))
                          and .15 <= _inter(shape.bbox, n.get('source_text_bbox', n['bbox'])) / max(1, np.prod(n.get('source_text_bbox', n['bbox'])[2:])) <= .78
                          for n in measured['text_nodes'])
        if (partial_hero or sliced_stat) and not (shape.role == 'banner' and light_on_dark):
            removed.add(shape.id)
            continue
        if contrast >= 16 or light_on_dark:
            continue
        if not any(_inter(shape.bbox, n['bbox']) >= 0.9*n['bbox'][2]*n['bbox'][3] for n in titles):
            continue
        if bde < 3.5 and ridge is None and len(edges) >= 2 and all(v < 4 for v in edges) and scenic:
            removed.add(shape.id)
    measured['suppressed_shape_ids'] = sorted(removed)
    bp.shapes = [s for s in bp.shapes if s.id not in removed]
    for mapping in ('parent_of', 'host_of'):
        measured[mapping] = {k: v for k, v in measured.get(mapping, {}).items() if k not in removed and v not in removed}
    outer = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    outer_color = np.median(outer, axis=0)
    intrinsic = {t.id for t in bp.text_blocks if t.intrinsic}
    shapes = {s.id: s for s in bp.shapes}
    asset_ids = {a.id for a in bp.visual_assets}
    protected_assets = [a for a in bp.visual_assets if a.asset_kind in ('photo', 'embedded_ui', 'hero_cutout', 'logo')]
    shell_ids = set(measured.get('preserved_shell_shape_ids', ()))
    for node in measured['text_nodes']:
        if (measured['host_of'].get(node['id']) in asset_ids
                or any(_inter(node['bbox'], a.bbox) > 0 or
                       _inter(node.get('source_text_bbox', node['bbox']), a.bbox) > 0 for a in protected_assets)):
            continue
        enclosing = [s for s in shapes.values() if
                     _inter(node['bbox'], s.bbox) >= .999 * node['bbox'][2] * node['bbox'][3]
                     and (s.id in shell_ids or (s.fill_mode != 'none' and
                          measured.get('shape_styles', {}).get(s.id, {}).get('fill') != 'none'))]
        if enclosing:
            existing = next((s for s in enclosing if s.id.startswith('sh_auto_banner_')), None)
            if existing:
                measured['parent_of'][node['id']] = existing.id
                measured['host_of'][node['id']] = existing.id
            continue
        color = _parse_hex(node.get('color', '000000'))
        parent = shapes.get(measured['parent_of'].get(node['id']))
        if (node['id'] in intrinsic or color is None or rgb_to_lab(color)[0] < 82
                or (parent is not None and parent.fill_mode != 'none'
                    and measured.get('shape_styles', {}).get(parent.id, {}).get('fill') != 'none')):
            continue
        x, y, w, h = node.get('source_text_bbox', node['bbox'])
        crop = lab[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))]
        if not crop.size:
            continue
        backdrop = np.median(crop.reshape(-1, 3), axis=0)
        if not (backdrop[0] <= 68 or np.linalg.norm(backdrop[1:]) >= 26) or delta_e_cie2000(backdrop, outer_color) < 22:
            continue
        mask = (delta_e_cie2000(lab, backdrop) < 16).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        region = labels[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))]
        ids, counts = np.unique(region[region > 0], return_counts=True)
        if not len(ids):
            continue
        bx, by, bw, bh, area = stats[ids[np.argmax(counts)]]
        candidate_box = [int(bx), int(by), int(bw), int(bh)]
        if (bw < w * .8 or bh < h * .8 or bw * bh > width * height * .35
                or area < .55 * bw * bh
                or any(_inter(candidate_box, a.bbox) > 0 for a in protected_assets)):
            continue
        existing = next((s for s in shapes.values() if s.id.startswith('sh_auto_banner_')
                         and _inter(candidate_box, s.bbox) / max(1, bw * bh + s.bbox[2] * s.bbox[3] - _inter(candidate_box, s.bbox)) >= .70), None)
        if existing:
            measured['parent_of'][node['id']] = existing.id
            measured['host_of'][node['id']] = existing.id
            continue
        sid = 'sh_auto_banner_' + node['id']
        shape = NativeShapeSpec(id=sid, role='banner', geometry='roundRect', bbox=[int(bx), int(by), int(bw), int(bh)])
        exclusion = lab[..., 0] >= 82
        style, _ = _sample_shape_style(source, shape, exclusion, src_lab=lab)
        bp.shapes.append(shape)
        shapes[sid] = shape
        measured.setdefault('shape_styles', {})[sid] = style
        measured['parent_of'][node['id']] = sid
        measured['host_of'][node['id']] = sid
        for other in measured['text_nodes']:
            if (other['id'] not in intrinsic and not measured['parent_of'].get(other['id'])
                    and measured['host_of'].get(other['id']) not in asset_ids
                    and _inter(other['bbox'], shape.bbox) >= .999 * other['bbox'][2] * other['bbox'][3]):
                measured['parent_of'][other['id']] = sid
                measured['host_of'][other['id']] = sid


def _lock_sibling_kpis(measured, slide_size, locked_fields=None):
    locked_fields = locked_fields if locked_fields is not None else measured.get('_locked_fields')
    cards = [s for s in measured['blueprint'].shapes if s.role == 'card']
    nodes = measured['text_nodes']
    visited = set()
    for card in cards:
        if card.id in visited:
            continue
        group = [s for s in cards if (card.grid_group and s.grid_group == card.grid_group) or
                 (abs(s.bbox[1]-card.bbox[1]) <= .2*card.bbox[3]
                  and .75 <= s.bbox[3]/card.bbox[3] <= 1.33 and .65 <= s.bbox[2]/card.bbox[2] <= 1.54)]
        if not 2 <= len(group) <= 5:
            continue
        visited.update(s.id for s in group)
        stats = []
        for host in group:
            candidates = [n for n in nodes if len(n['text'].strip()) <= 8 and _center_in(n['bbox'], host.bbox)
                          and n['bbox'][1] < host.bbox[1]+.6*host.bbox[3]]
            if candidates:
                stats.append((host, max(candidates, key=lambda n: n.get('source_text_bbox', n['bbox'])[3])))
        if len(stats) < 2:
            continue
        median = float(np.median([n['font']['size_pt'] for _, n in stats]))
        for host, node in stats:
            if (_is_locked(locked_fields, node['id'], 'font_size')
                    or not re.fullmatch(r'[+-]?\d[\d,.]*[%+]?', node['text'].strip())
                    or len(node['text'].strip()) < 2
                    or (node['text'].strip().isdigit() and len(node['text'].strip()) <= 3)
                    or node['font']['size_pt'] >= .78*median):
                continue
            em_sum = max(0.5, sum(_estimate_em(c) for c in node['text']))
            available = min(slide_size[0], host.bbox[0]+host.bbox[2])-node['bbox'][0]
            nx, ny, nw, nh = node['bbox']
            for asset in measured['blueprint'].visual_assets:
                ax, ay, aw, ah = asset.bbox
                ov_h = min(ay+ah, ny+nh) - max(ay, ny)
                # Ignore thin baseline underlines (`ah < 0.35*nh`); only side-by-side modules clamp width.
                if ax >= nx + min(nw, 32.0) and ah >= .35*nh and ov_h >= .35*nh:
                    available = min(available, ax-nx-4)
            for neighbor in nodes:
                ux, uy, uw, uh = neighbor['bbox']
                if neighbor is not node and ux >= nx + nw and min(uy + uh, ny + nh) - max(uy, ny) >= .35 * nh:
                    available = min(available, ux - nx - 4)
            target = min(.92*median, available / (em_sum * (96.0/72.0) * 1.06))
            if target >= max(node['font']['size_pt']*1.2, .72*median):
                required = em_sum*target*(96.0/72.0)*1.06
                _set_text_size(node, round(target, 1))
                node['bbox'][2] = round(max(node['bbox'][2], required), 1)
                node['wrap'] = False


def _sync_text_styles_dict(text_nodes: list[dict]) -> dict[str, dict]:
    text_styles: dict[str, dict] = {}
    for tn in text_nodes:
        st = copy.deepcopy(tn)
        st['size_pt'] = float(tn['font']['size_pt'])
        text_styles[tn['id']] = st
    return text_styles


def _deduplicate_source_substrings(measured, locked_fields=None):
    bp = measured['blueprint']
    blocks = {block.id: block for block in bp.text_blocks}
    removed = set()
    nodes = measured['text_nodes']
    for small in nodes:
        sid = small['id']
        block = blocks.get(sid)
        raw_text = str(small.get('text', '')).strip()
        if raw_text.isdigit() and 1 <= len(raw_text) <= 3:
            continue
        if (locked_fields or {}).get(sid) or (block is not None and block.intrinsic):
            continue
        text = re.sub(r'[\s丨|·•:：]', '', str(small.get('text', '')))
        box = small.get('source_text_bbox') or small['bbox']
        for large in nodes:
            other = blocks.get(large['id'])
            if other is not None and other.intrinsic:
                continue
            full = re.sub(r'[\s丨|·•:：]', '', str(large.get('text', '')))
            if not text or text == full or text not in full:
                continue
            outer = large.get('source_text_bbox') or large['bbox']
            band = max(0, min(box[1]+box[3], outer[1]+outer[3])-max(box[1], outer[1])) / max(1, min(box[3], outer[3]))
            shared = bool(block and other and set(block.ocr_ids) & set(other.ocr_ids))
            if band >= .60 and _inter(box, outer) > 0 and (_inter(box, outer) >= .85 * box[2] * box[3] or shared):
                removed.add(sid)
                break
    nodes[:] = [node for node in nodes if node['id'] not in removed]
    bp.text_blocks = [block for block in bp.text_blocks if block.id not in removed]
    for key in ('parent_of', 'host_of'):
        for sid in removed:
            measured.get(key, {}).pop(sid, None)


def _guard_section_columns(bp, source_rgb, shape_styles, locked_fields=None, *, measured=None, surface_ink_mask=None):
    measured = measured or {}
    parent_of = measured.get('parent_of') or {}
    tags = [shape for shape in bp.shapes if shape.role in ('section_tag', 'header_pill')]
    widths = {shape.id: shape.bbox[2] for shape in tags}
    for shape in tags:
        if (locked_fields or {}).get(shape.id):
            continue
        x, y, width, height = shape.bbox
        peers = [s for s in tags if abs(s.bbox[0]-x) <= 12 and .65 <= s.bbox[3]/max(1, height) <= 1.55]
        if len(peers) < 3 or len({round(s.bbox[1] / max(1, height)) for s in peers}) < 3:
            continue
        median = float(np.median([widths[s.id] for s in peers]))
        obstacles = [s.bbox for s in [*bp.shapes, *bp.visual_assets]
                     if s.id != shape.id and s.bbox[0] >= x + median
                     and s.parent_id != shape.id and parent_of.get(s.id) != shape.id
                     and _inter(shape.bbox, s.bbox) > 0]
        if width > 1.45 * median and obstacles:
            shape.bbox[2] = min(median, min(b[0]-x for b in obstacles))
            for node in measured.get('text_nodes', []):
                if not _center_in(node.get('source_text_bbox') or node['bbox'], shape.bbox):
                    for key in ('parent_of', 'host_of'):
                        mapping = measured.get(key, {})
                        if mapping.get(node['id']) == shape.id:
                            mapping.pop(node['id'])
            if source_rgb is not None:
                exclusion = surface_ink_mask if surface_ink_mask is not None else (measured.get('masks') or {}).get('fg_ink_mask')
                if exclusion is None:
                    exclusion = np.zeros(source_rgb.shape[:2], dtype=bool)
                style, _ = _sample_shape_style(source_rgb, shape, exclusion)
                shape_styles[shape.id] = style


def _finalize_layout(
    measured: dict,
    slide_size: tuple[int, int],
    *,
    source_rgb: np.ndarray | None = None,
    surface_rgb: np.ndarray | None = None,
    surface_ink_mask: np.ndarray | None = None,
    extracted_assets: list[dict] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    """Single canonical layout/text finalization pass WITHOUT `_enforce_displacement_cap`
    reverting legitimate obstacle clearances."""
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured['parent_of']
    host_of: dict[str, str] = measured.get('host_of') or _resolve_unified_host_dag(
        bp.shapes, bp.visual_assets, bp.text_blocks, parent_of=parent_of
    )
    measured['host_of'] = host_of
    text_nodes: list[dict] = measured['text_nodes']
    shape_styles: dict[str, dict] = measured.get('shape_styles', {})
    from ..planning.column_split import column_layout_locks
    lf = column_layout_locks(text_nodes, bp, locked_fields if locked_fields is not None else measured.get('_locked_fields'))
    for text_node in text_nodes:
        source_box = text_node.get('source_text_bbox', text_node['bbox'])
        area = max(1.0, source_box[2] * source_box[3])
        cards = [shape for shape in bp.shapes if shape.role in ('card', 'subcard') and _inter(source_box, shape.bbox) >= .20 * area]
        if parent_of.get(text_node['id']) not in {shape.id for shape in cards} and any(a.id != b.id and a.parent_id == b.parent_id and abs(a.bbox[0] - b.bbox[0]) >= min(a.bbox[2], b.bbox[2]) * .5 for a in cards for b in cards):
            text_node['_cross_card_spanning'] = True
    _guard_section_columns(bp, surface_rgb if surface_rgb is not None else source_rgb, shape_styles, lf, measured=measured, surface_ink_mask=surface_ink_mask)
    _deduplicate_source_substrings(measured, lf)
    shell_ids = set(measured.get('preserved_shell_shape_ids', ()))
    shell_slots = {
        n['id']: (list(n['bbox']), n['font']['size_pt']) for n in text_nodes if parent_of.get(n['id']) in shell_ids
    }
    _unify_text_siblings(text_nodes, bp.text_blocks, locked_fields=lf)
    _align_text_grid(text_nodes, bp, parent_of, slide_size, shape_styles=shape_styles, host_of=host_of, locked_fields=lf)
    _deoverlap_sibling_texts(text_nodes, slide_size, bp=bp, parent_of=parent_of, locked_fields=lf)
    photo_boxes = [list(a.bbox) for a in bp.visual_assets if a.asset_kind == 'photo']
    if extracted_assets is not None:
        measured['extracted_assets'] = extracted_assets
        from ..asset_cutout import lock_post_asset_alignment
        lock_post_asset_alignment(measured, extracted_assets, slide_size)
        _strip_glued_cjk_icon_prefixes(text_nodes, extracted_assets, photo_boxes=photo_boxes, locked_fields=lf)
        _deoverlap_sibling_texts(text_nodes, slide_size, bp=bp, parent_of=parent_of, locked_fields=lf)
    else:
        bp_icon_dicts = [
            {'id': a.id, 'asset_kind': a.asset_kind, 'bbox': list(a.bbox)}
            for a in bp.visual_assets if a.asset_kind == 'icon'
        ]
        if bp_icon_dicts:
            _strip_glued_cjk_icon_prefixes(text_nodes, bp_icon_dicts, photo_boxes=photo_boxes, locked_fields=lf)
            _deoverlap_sibling_texts(text_nodes, slide_size, bp=bp, parent_of=parent_of, locked_fields=lf)
    _enforce_ellipse_chord_bounds(text_nodes, bp, parent_of, slide_size, locked_fields=lf)
    _lock_measured_font_sizes(measured, bp, parent_of, lf)
    _fit_nonwrapping_single_line_texts(measured, slide_size, locked_fields=lf)
    for node in text_nodes:
        if node['id'] in shell_slots:
            node['bbox'], max_pt = shell_slots[node['id']]
            node['font']['size_pt'] = min(node['font']['size_pt'], max_pt)
            for paragraph in node.get('paragraphs', []):
                paragraph['font']['size_pt'] = node['font']['size_pt']
    if source_rgb is not None:
        src_lab = rgb_to_lab(source_rgb)
        sh_by_id_mc = {s.id: s for s in bp.shapes}
        for tn in text_nodes:
            pid = parent_of.get(tn['id'])
            enc_style = shape_styles.get(pid) if pid else None
            enc_sh = sh_by_id_mc.get(pid) if pid else None
            runs = _detect_multicolor_runs(
                source_rgb,
                tn,
                enc_style,
                src_lab=src_lab,
                fg_ink_mask=(measured.get('masks') or {}).get('fg_ink_union'),
                enclosing_bbox=(enc_sh.bbox if enc_sh is not None else None),
            )
            if runs and 'paragraphs' not in tn and '\n' not in tn['text']:
                tn['runs'] = runs
                tn['paragraph_runs'] = runs
            else:
                tn.pop('runs', None)
                tn.pop('paragraph_runs', None)
    _lock_sibling_kpis(measured, slide_size, locked_fields=lf)
    for tn in text_nodes:
        if tn.get('_cross_card_spanning'):
            continue
        if _is_locked(lf, tn['id'], 'bbox'):
            continue
        tx, ty, tw, th = tn['bbox']
        candidates = [sh for sh in bp.shapes
                      if sh.role in ('card', 'subcard') and sh.geometry != 'line'
                      and sh.id not in measured.get('suppressed_shape_ids', [])
                      and sh.bbox[2] <= 0.75 * slide_size[0]
                      and sh.bbox[0] < tx + min(20.0, 0.25 * tw) < sh.bbox[0] + sh.bbox[2]
                      and sh.bbox[1] < ty + 0.5 * th < sh.bbox[1] + sh.bbox[3]]
        if not candidates or tn.get('_cross_card_spanning'):
            continue
        source_box = tn.get('source_text_bbox', tn['bbox'])
        source_area = max(1.0, source_box[2] * source_box[3])
        parent_id = parent_of.get(tn['id'])
        parent = next((shape for shape in bp.shapes if shape.id == parent_id), None)
        owned = []
        for candidate in candidates:
            siblings = [shape for shape in bp.shapes if shape.role in ('card', 'subcard') and shape.parent_id == candidate.parent_id and shape.id not in measured.get('suppressed_shape_ids', [])]
            spans = sum(_inter(source_box, shape.bbox) >= .20 * source_area for shape in siblings) >= 2
            if parent_id == candidate.id or ((parent is None or parent.role == 'outer_group_frame') and _inter(source_box, candidate.bbox) >= .65 * source_area and not spans):
                owned.append(candidate)
        if not owned:
            continue
        sh = min(owned, key=lambda shape: shape.bbox[2] * shape.bbox[3])
        _, right_limit = _container_usable_chord_x(sh, ty, ty + th, pad_x=8.0)
        cx = sh.bbox[0] + 0.5 * sh.bbox[2]
        centered_on_sh = (
            tn.get('align') == 'center'
            and parent_id == sh.id
            and abs((tx + 0.5 * tw) - cx) <= 6.0
        )
        if centered_on_sh:
            left_lim2, right_lim2 = _container_usable_chord_x(sh, ty, ty + th, pad_x=2.0)
            if tx < left_lim2 - 0.5 or tx + tw > right_lim2 + 0.5:
                new_w = round(max(24.0, 2.0 * min(cx - left_lim2, right_lim2 - cx)), 1)
                tn['bbox'][0] = round(cx - new_w / 2.0, 2)
                tn['bbox'][2] = new_w
            else:
                continue
        elif tx + tw > right_limit + 2.0:
            new_w = round(max(24.0, right_limit - tx), 1)
            tn['bbox'][2] = new_w
        else:
            continue
        txt = str(tn.get('text', ''))
        size = tn['font']['size_pt']
        est_w = PX_PER_PT * size * _estimate_em(txt) + 8.0
        if not tn.get('wrap') and '\n' not in txt and est_w > new_w + 1.5 and not _is_locked(lf, tn['id'], 'font_size') and not _is_locked(lf, tn['id'], 'size_pt'):
            _set_text_size(tn, min(size, round(max(5.5 if size < 10.5 else 10.5, size * new_w / est_w * 0.96), 1)))
    if source_rgb is not None:
        _guard_display_backings(measured, source_rgb)
    for node in text_nodes:
        text = str(node.get('text', '')).strip()
        x, y, w, h = node['bbox']
        if text.isdigit() and 1 <= len(text) <= 3 and (y >= .85 * slide_size[1] or (y <= .14 * slide_size[1] and (x <= .14 * slide_size[0] or x >= .85 * slide_size[0]))):
            width = max(w, 2.2 * node['font']['size_pt'] * 96 / 72)
            alignment = node.get('align', 'left')
            factor = .5 if alignment == 'center' else 1 if alignment == 'right' else 0
            width = min(width, slide_size[0])
            for neighbor in text_nodes:
                if neighbor is node:
                    continue
                nx, ny, nw, nh = neighbor['bbox']
                if min(y+h, ny+nh) > max(y, ny):
                    if nx >= x+w and factor < 1:
                        width = min(width, w + (nx-x-w)/(1-factor))
                    elif nx+nw <= x and factor > 0:
                        width = min(width, w + (x-nx-nw)/factor)
            node['bbox'] = [max(0, min(x-factor*(width-w), slide_size[0]-width)), y, width, h]
            node['wrap'] = False
    for node in text_nodes:
        node.pop('_cross_card_spanning', None)
    measured['text_styles'] = _sync_text_styles_dict(text_nodes)
    return measured
