"""Style layout: text grid."""
from __future__ import annotations
from .grid_typography import (
    _right_obstacle_limit_x, _fit_grouped_text_sizes,
)

from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import TextBlockSpec
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import container_usable_chord_x as _container_usable_chord_x
from ..core.geometry import inter_area as _inter
from ..core.units import snap_half_pt
from .font_metrics import estimate_wrapped_lines
from statistics import median
import math
from .typography_primitives import (PX_PER_PT, _estimate_em, _header_label_alignment, _is_locked)
from .containment_dag import (_cluster_grid_siblings)
from .typography_fit import (_collect_accent_bars, _collect_sibling_obstacles_for_text)
from .surface_sampling import (_is_horz_alpha_fade)
from .badge_composites import (_is_row_bar_homeplate)


def _font_peer_groups(bp, parent_of, nodes):
    clusters = _cluster_grid_siblings(bp.shapes)
    card_groups = {
        shape.id: group
        for group, shapes in clusters.items()
        for shape in shapes
        if shape.role in ('card', 'subcard', 'header_pill', 'section_tag')
    }
    rows = [sorted(row, key=lambda s: s.bbox[0]) for row in clusters.values()
            if all(s.role == row[0].role and s.role in ('card', 'subcard') for s in row)
            and max(s.bbox[1] for s in row) - min(s.bbox[1] for s in row) <= 12]
    rows.sort(key=lambda row: row[0].bbox[1])
    for index, lower in enumerate(rows):
        for upper in reversed(rows[:index]):
            if len(upper) != len(lower):
                continue
            if all(a.role == b.role and parent_of.get(a.id, a.parent_id) == parent_of.get(b.id, b.parent_id)
                   and 0 <= b.bbox[1] - a.bbox[1] - a.bbox[3] <= max(24, a.bbox[3])
                   and all(abs(a.bbox[i] - b.bbox[i]) <= 12 for i in (0, 2, 3))
                   for a, b in zip(upper, lower)):
                for shape in lower:
                    card_groups[shape.id] = card_groups[upper[0].id]
                break
    groups = {}
    for block in bp.text_blocks:
        parent = parent_of.get(block.id) or block.parent_id
        group = ('grid', block.grid_group) if block.grid_group else ('card', card_groups.get(parent))
        if not group[1]:
            group = ('parent', parent)
        if group[1]:
            groups.setdefault((*group, block.role), []).append(block.id)
    sizes = {node['id']: node['font']['size_pt'] for node in nodes if node.get('type', 'text') == 'text' and node.get('font')}
    result = []
    for ids in groups.values():
        members = [key for key in ids if key in sizes]
        points = [sizes[key] for key in members]
        if len(points) >= 2 and max(points) - min(points) <= max(4.0, 0.28 * median(points)):
            result.append(members)
    return result


def _set_text_size(node, size):
    node['font']['size_pt'] = size
    paragraphs = node.get('paragraphs', [])
    nested_runs = [run for para in paragraphs for run in para.get('runs', [])]
    for span in [*paragraphs, *node.get('runs', []), *nested_runs]:
        if 'font' in span:
            span['font']['size_pt'] = size


def _lock_measured_font_sizes(measured, bp, parent_of, locks):
    nodes = {n['id']: n for n in measured['text_nodes']}
    shapes = {s.id: s for s in bp.shapes}
    ceilings = {}
    for block in bp.text_blocks:
        node = nodes.get(block.id)
        parent = shapes.get(parent_of.get(block.id) or block.parent_id)
        if node and parent and block.role != 'main_title':
            count = max(1, sum(bool(line.strip()) for line in node['text'].splitlines()))
            ceilings[block.id] = max(0.1, math.floor(10 * parent.bbox[3] / (count * PX_PER_PT * 1.2)) / 10)
            if not _is_locked(locks, block.id, 'size_pt'):
                _set_text_size(node, min(ceilings[block.id], node['font']['size_pt']))
    groups = measured['font_peer_groups'] = _font_peer_groups(bp, parent_of, nodes.values())
    for ids in groups:
        peers = [nodes[k] for k in ids if k in nodes]
        if len(peers) < 2:
            continue
        locked = {n['font']['size_pt'] for n in peers if _is_locked(locks, n['id'], 'size_pt')}
        if len(locked) > 1:
            continue
        size = next(iter(locked)) if locked else round(median(n['font']['size_pt'] for n in peers), 1)
        for n in peers:
            size = min(size, ceilings.get(n['id'], size))
            if n.get('wrap', n.get('allow_wrap')) is False and n.get('text'):
                width_limit = n['bbox'][2] / max(1, _estimate_em(n['text']) * PX_PER_PT)
                size = min(size, max(n['font']['size_pt'], width_limit))
        for n in peers:
            if not _is_locked(locks, n['id'], 'size_pt'):
                _set_text_size(n, snap_half_pt(size, floor=0.5, ceiling=math.floor(size * 2) / 2))


def _unify_text_siblings(
    text_nodes: list[dict],
    blueprint_texts: list[TextBlockSpec],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Standardize font sizes across same-`grid_group` or same-role text peers (honoring `locked_fields`)."""
    bp_map = {t.id: t for t in blueprint_texts}
    buckets: dict[str, list[dict]] = {}
    for tn in text_nodes:
        tb = bp_map.get(tn['id'])
        if tb and tb.grid_group:
            buckets.setdefault(f'tgg:{tb.grid_group}', []).append(tn)
        elif tb and tb.parent_id:
            buckets.setdefault(f'parent:{tb.parent_id}:{tb.role}', []).append(tn)

    for bkey, items in buckets.items():
        if len(items) < 2:
            continue
        sizes = [it['font']['size_pt'] for it in items]
        med = round(median(sizes), 1)
        limit = max(4.0, 0.28 * med) if bkey.startswith('tgg:') else max(3.5, 0.25 * med)
        if max(sizes) - min(sizes) <= limit:
            for it in items:
                if _is_locked(locked_fields, it['id'], 'size_pt'):
                    continue
                tb = bp_map[it['id']]
                if (med > it['font']['size_pt'] and tb.ocr_ids and '\n' in it['text']
                        and tb.role in ('section_tag', 'pill_label', 'card_title')):
                    continue
                ceiling = min(sizes)
                _set_text_size(it, snap_half_pt(ceiling, floor=0.5, ceiling=math.floor(ceiling * 2) / 2))
                if 'paragraphs' in it:
                    for p in it['paragraphs']:
                        # Explicit spacing follows source rows independently
                        # of the type size shared by a group of labels.
                        p.setdefault('line_spacing_pt', round(it['font']['size_pt'] * 1.42, 1))


def _align_text_grid(
    text_nodes: list[dict],
    bp: NativeSlideBlueprint,
    parent_of: dict[str, str],
    slide_size: tuple[int, int],
    shape_styles: dict[str, dict] | None = None,
    *,
    host_of: dict[str, str] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Enforce exact column X, row Y, and composite row symmetry across text nodes while
    strictly respecting accent bars, sibling photos (`P06`), ellipse chords (`P05`), and `locked_fields`."""
    w_img, h_img = slide_size
    tb_map = {t.id: t for t in bp.text_blocks}
    shape_map = {s.id: s for s in bp.shapes}

    # 1. Header subtitle / main_title left alignment with vertical accent-bar guard
    accent_bars = [s.bbox for s in _collect_accent_bars(bp.shapes) if s.bbox[2] <= 26.0 and s.bbox[3] >= 16.0]
    titles = [t for t in text_nodes if tb_map.get(t['id']) and tb_map[t['id']].role == 'main_title' and t['bbox'][1] < 240]
    subs = [t for t in text_nodes if tb_map.get(t['id']) and tb_map[t['id']].role == 'subtitle' and t['bbox'][1] < 260]
    home_tags, row_bar_tag_ids, all_hp_titles = _align_titles_and_cards(
        titles, subs, locked_fields, accent_bars, bp, parent_of, text_nodes, w_img, h_img, host_of,
    )

    if len(all_hp_titles) >= 2:
        min_hp_pt = round(min(float(t['font']['size_pt']) for t in all_hp_titles), 1)
        for t in all_hp_titles:
            if not _is_locked(locked_fields, t['id'], 'size_pt'):
                t['font']['size_pt'] = min_hp_pt

    # Center labels inside standalone / top-corner `homePlate` ribbons (`s_arch_tag`, `s_adv_tag`, `s_tag1..3_label`)
    _align_control_labels(
        home_tags, row_bar_tag_ids, text_nodes, parent_of, bp, locked_fields, w_img, h_img, shape_map,
        tb_map, host_of, shape_styles,
    )

    # 5. Cross-card Column X and Row Y grid snapping
    children_tns: dict[str, list[dict]] = {}
    for tn in text_nodes:
        pid = parent_of.get(tn['id'])
        if pid:
            children_tns.setdefault(pid, []).append(tn)

    _align_sibling_grid_members(children_tns, locked_fields, bp, tb_map, h_img)

    # 6. Obstacle-aware width expansion (respects sibling photos `P06`, icons, and chords `P05`!)
    _fit_grouped_text_sizes(text_nodes, locked_fields, parent_of, shape_map, bp, host_of, w_img, tb_map)

    # Vertical anti-collision fit for top wrapped/multi-line canvas or intro subtitles
    for tn in text_nodes:
        tb_v = tb_map.get(tn['id'])
        if tb_v is None or tb_v.role not in ('body', 'subtitle') or 'paragraphs' in tn:
            continue
        ty0 = float(tn['bbox'][1])
        if not (tb_v.role == 'subtitle' or (ty0 < 0.30 * float(h_img) and float(tn['bbox'][2]) >= 0.40 * float(w_img))):
            continue
        if len(str(tn.get('text', '')).strip()) < 24 or not (tn.get('wrap', True) or '\n' in str(tn.get('text', ''))):
            continue
        if _is_locked(locked_fields, tn['id'], 'size_pt'):
            continue
        lines_v = [ln for ln in str(tn['text']).splitlines() if ln.strip()]
        if not lines_v:
            continue
        tx0, tx1 = float(tn['bbox'][0]), float(tn['bbox'][0] + tn['bbox'][2])
        tcx = 0.5 * (tx0 + tx1)
        pid_v = parent_of.get(tn['id'])
        p_sh_v = shape_map.get(pid_v) if pid_v else None
        bound_y1 = (p_sh_v.bbox[1] + p_sh_v.bbox[3] - 6.0) if p_sh_v is not None else float(h_img - 8)
        for obs in [*bp.shapes, *bp.visual_assets]:
            if getattr(obs, 'id', None) == pid_v or getattr(obs, 'role', None) == 'outer_group_frame':
                continue
            ob = obs.bbox
            if ob[1] >= ty0 + 24.0 and (min(tx1, ob[0] + ob[2]) - max(tx0, ob[0])) >= 80.0:
                tcy = ty0 + float(tn['bbox'][3]) * 0.5
                if not (ob[0] <= tcx <= ob[0] + ob[2] and ob[1] <= tcy <= ob[1] + ob[3]):
                    bound_y1 = min(bound_y1, float(ob[1]) - 6.0)
        avail_h_v = bound_y1 - ty0
        if not (36.0 <= avail_h_v < 320.0):
            continue
        avail_w_v = max(24.0, float(tn['bbox'][2]) - (22.0 if 'paragraphs' in tn else 0.0) - 6.0)

        def _rows_for(pt_val: float) -> int:
            return sum(estimate_wrapped_lines(ln, avail_w_v, pt_val, tn['font'].get('ea', '')) for ln in lines_v)

        cur_pt_v = float(tn['font']['size_pt'])
        min_pt_v = max(11.5, round(cur_pt_v * 0.70, 1))
        cand_v = cur_pt_v
        while cand_v > min_pt_v + 0.05 and _rows_for(cand_v) * (cand_v * PX_PER_PT * 1.36) > avail_h_v + 2.0:
            cand_v = round(max(min_pt_v, cand_v - 0.5), 1)
        if cand_v < cur_pt_v - 0.1:
            tn['font']['size_pt'] = cand_v
            if 'line_spacing_pt' in tn:
                tn['line_spacing_pt'] = round(cand_v * 1.32, 1)
            for p in tn.get('paragraphs', []):
                p['font']['size_pt'] = cand_v
                p['line_spacing_pt'] = round(cand_v * 1.36, 1)
            tn['bbox'][3] = round(min(float(tn['bbox'][3]), avail_h_v), 1)


def _align_titles_and_cards(
    titles, subs, locked_fields, accent_bars, bp, parent_of, text_nodes, w_img, h_img, host_of,
):
    if len(titles) == 1 and len(subs) == 1 and not _is_locked(locked_fields, subs[0]['id'], 'bbox'):
        if abs(titles[0]['bbox'][0] - subs[0]['bbox'][0]) <= 36.0:
            bars_on_sub = [
                ab for ab in accent_bars
                if (min(subs[0]['bbox'][1] + subs[0]['bbox'][3], ab[1] + ab[3]) - max(subs[0]['bbox'][1], ab[1])) >= 6.0
                and (titles[0]['bbox'][0] - 8.0) <= ab[0] <= (subs[0]['bbox'][0] + 12.0)
            ]
            if not bars_on_sub:
                subs[0]['bbox'][0] = titles[0]['bbox'][0]
            else:
                bar = bars_on_sub[0]
                subs[0]['bbox'][0] = max(subs[0]['bbox'][0], round(bar[0] + bar[2] + 12.0, 1))

    # 2. Composite homePlate row cards (strictly single-row horizontal bar cards; top-corner
    # header ribbons on tall multi-row cards keep their own height & center only their own label)
    home_tags = [s for s in bp.shapes if s.role == 'arrow_tag' and s.geometry == 'homePlate']
    row_bar_tag_ids: set[str] = set()
    all_hp_titles: list[dict] = []
    for card in [s for s in bp.shapes if s.role == 'card']:
        cx0, cy0, cw, ch = card.bbox
        row_tags = [
            at for at in home_tags
            if _is_row_bar_homeplate(at, card) and (
                parent_of.get(at.id) == card.id or (
                    at.bbox[2] <= 0.72 * cw
                    and (min(at.bbox[1] + at.bbox[3], cy0 + ch) - max(at.bbox[1], cy0)) >= 0.45 * at.bbox[3]
                    and (min(at.bbox[0] + at.bbox[2], cx0 + cw) - max(at.bbox[0], cx0)) >= 0.50 * at.bbox[2]
                )
            )
        ]
        if not row_tags:
            continue
        at = row_tags[0]
        row_bar_tag_ids.add(at.id)
        row_badges = [
            cb for cb in bp.shapes
            if cb.role == 'circle_badge'
            and abs((cb.bbox[1] + cb.bbox[3] * 0.5) - (cy0 + ch * 0.5)) <= 42.0
            and abs(cb.bbox[0] + cb.bbox[2] * 0.5 - cx0) <= cb.bbox[2] * 0.90
        ]
        title_left = (row_badges[0].bbox[0] + row_badges[0].bbox[2] + 10.0) if row_badges else (cx0 + 18.0)
        at_right = at.bbox[0] + at.bbox[2]
        child_tns = [tn for tn in text_nodes if parent_of.get(tn['id']) == card.id or parent_of.get(tn['id']) == at.id]
        for tn in child_tns:
            if _is_locked(locked_fields, tn['id'], 'bbox'):
                continue
            if tn['bbox'][0] < at_right - 15.0:
                tx = round(title_left, 1)
                tw = round(max(36.0, at_right - tx - 16.0), 1)
                tn['bbox'] = _clip_box([tx, cy0 + 4.0, tw, max(16.0, ch - 8.0)], w_img, h_img)
                tn['vertical_anchor'] = 'middle'
                if not _is_locked(locked_fields, tn['id'], 'align'):
                    tn['align'] = 'left'
                tn['wrap'] = False
                em_t = _estimate_em(str(tn['text']).strip())
                if not _is_locked(locked_fields, tn['id'], 'size_pt') and em_t * float(tn['font']['size_pt']) * PX_PER_PT > tw:
                    tn['font']['size_pt'] = round(max(14.0, tw / (em_t * PX_PER_PT)), 1)
                all_hp_titles.append(tn)
            else:
                src_x0 = float((tn.get('source_text_bbox') or tn['bbox'])[0])
                rx = round(max(src_x0, at_right + 14.0), 1)
                r_lim = _right_obstacle_limit_x(tn, card.id, card, text_nodes, bp, parent_of, host_of, w_img)
                rw = round(max(40.0, min(cx0 + cw - 10.0, r_lim) - rx), 1)
                tn['bbox'] = _clip_box([rx, cy0 + 4.0, rw, max(16.0, ch - 8.0)], w_img, h_img)
                tn['vertical_anchor'] = 'middle'
    return home_tags, row_bar_tag_ids, all_hp_titles


def _align_control_labels(
    home_tags, row_bar_tag_ids, text_nodes, parent_of, bp, locked_fields, w_img, h_img, shape_map,
    tb_map, host_of, shape_styles,
):
    for at in home_tags:
        if at.id in row_bar_tag_ids:
            continue
        at_kids = [tn for tn in text_nodes if parent_of.get(tn['id']) == at.id]
        has_at_ic = any(parent_of.get(a.id) == at.id for a in bp.visual_assets)
        if len(at_kids) == 1 and not has_at_ic and '\n' not in at_kids[0]['text'] and not _is_locked(locked_fields, at_kids[0]['id'], 'bbox'):
            cx_at0, cx_at1 = _container_usable_chord_x(at, at.bbox[1] + 2.0, at.bbox[1] + at.bbox[3] - 2.0, pad_x=6.0)
            tw_at = max(24.0, cx_at1 - cx_at0)
            at_kids[0]['bbox'] = _clip_box([cx_at0, at.bbox[1] + 2.0, tw_at, max(14.0, at.bbox[3] - 4.0)], w_img, h_img)
            if not _is_locked(locked_fields, at_kids[0]['id'], 'align'):
                at_kids[0]['align'] = 'center'
            at_kids[0]['vertical_anchor'] = 'middle'
            at_kids[0]['wrap'] = False
            em_at = _estimate_em(str(at_kids[0]['text']).strip())
            if not _is_locked(locked_fields, at_kids[0]['id'], 'size_pt') and em_at * float(at_kids[0]['font']['size_pt']) * PX_PER_PT > tw_at:
                at_kids[0]['font']['size_pt'] = round(max(12.0, tw_at / (em_at * PX_PER_PT)), 1)

    # 3. Dropdown rows (strict vertical row-band & left-icon clearance guards)
    for db in [s for s in bp.shapes if s.role == 'dropdown_box']:
        dx, dy, dw, dh = db.bbox
        pcard = shape_map.get(parent_of.get(db.id, ''))
        if pcard is not None:
            for tn in text_nodes:
                if _is_locked(locked_fields, tn['id'], 'bbox'):
                    continue
                if parent_of.get(tn['id']) != pcard.id:
                    continue
                if '\n' in str(tn.get('text') or '') or 'paragraphs' in tn:
                    continue
                src_bb = tn.get('source_text_bbox') or tn['bbox']
                sx0_t, sy0_t, sw_t, sh_t = [float(v) for v in src_bb]
                ov_y_db = min(sy0_t + sh_t, dy + dh) - max(sy0_t, dy)
                cy_diff_db = abs((sy0_t + 0.5 * sh_t) - (dy + 0.5 * dh))
                if not (
                    ov_y_db >= 0.45 * min(sh_t, dh)
                    and cy_diff_db <= max(14.0, 0.55 * dh)
                    and sx0_t < dx - 4.0
                    and (sx0_t + sw_t) <= dx + 12.0
                    and (dx - (sx0_t + sw_t)) <= 180.0
                ):
                    continue
                avail_lw = max(24.0, dx - sx0_t - 12.0)
                if pcard.bbox[3] > 2.0 * dh:
                    row_y0, row_h = dy + 1.0, max(16.0, dh - 2.0)
                else:
                    row_y0, row_h = pcard.bbox[1] + 4.0, max(16.0, pcard.bbox[3] - 8.0)
                tn['bbox'] = _clip_box([sx0_t, row_y0, avail_lw, row_h], w_img, h_img)
                tn['vertical_anchor'] = 'middle'
                tn['wrap'] = False
                em_l = _estimate_em(str(tn['text']).strip())
                if not _is_locked(locked_fields, tn['id'], 'size_pt') and em_l * float(tn['font']['size_pt']) * PX_PER_PT > avail_lw:
                    tn['font']['size_pt'] = round(max(12.0, avail_lw / (em_l * PX_PER_PT)), 1)
        left_db_icons = [
            a for a in bp.visual_assets
            if a.asset_kind == 'icon'
            and dx - 2.0 <= (a.bbox[0] + 0.5 * a.bbox[2]) <= dx + 0.35 * dw
            and dy - 2.0 <= (a.bbox[1] + 0.5 * a.bbox[3]) <= dy + dh + 2.0
        ]
        right_db_icons = [
            a for a in bp.visual_assets
            if a.asset_kind == 'icon'
            and (dx + 0.65 * dw) <= (a.bbox[0] + 0.5 * a.bbox[2]) <= dx + dw + 2.0
            and dy - 2.0 <= (a.bbox[1] + 0.5 * a.bbox[3]) <= dy + dh + 2.0
        ]
        in_x0 = max(dx + 16.0, max((ic.bbox[0] + ic.bbox[2] + 8.0 for ic in left_db_icons), default=dx + 16.0))
        in_x1 = min(dx + dw - 14.0, min((ic.bbox[0] - 6.0 for ic in right_db_icons), default=dx + dw - 38.0))
        in_w = max(40.0, in_x1 - in_x0)
        db_tns = [
            tn for tn in text_nodes
            if parent_of.get(tn['id']) == db.id
            or (
                dx - 6 <= tn['bbox'][0] + tn['bbox'][2] * 0.5 <= dx + dw + 6
                and dy - 6 <= tn['bbox'][1] + tn['bbox'][3] * 0.5 <= dy + dh + 6
            )
        ]
        for tn in db_tns:
            if _is_locked(locked_fields, tn['id'], 'bbox'):
                continue
            tn['bbox'] = _clip_box([in_x0, dy + 1.0, in_w, max(14.0, dh - 2.0)], w_img, h_img)
            if not _is_locked(locked_fields, tn['id'], 'align'):
                tn['align'] = 'left'
            tn['vertical_anchor'] = 'middle'
            tn['wrap'] = False

    # Lone short labels share the container's vertical axis and usable chord.
    for shape in bp.shapes:
        compact_card = shape.role in ('card', 'subcard') and shape.bbox[3] <= 200
        if not compact_card and shape.role not in ('circle_badge', 'header_pill', 'section_tag'):
            continue
        kids = [node for node in text_nodes if parent_of.get(node['id']) == shape.id]
        if len(kids) != 1:
            continue
        node = kids[0]
        label = tb_map[node['id']]
        lines = node['text'].splitlines()
        if (not 1 <= len(lines) <= 3 or label.is_bullet_list or label.role == 'bullet_list'
                or any(p.get('bullet') for p in node.get('paragraphs', []))
                or _is_locked(locked_fields, label.id, 'bbox')):
            continue
        if compact_card and node['align'] != 'center':
            continue
        peers, _ = _collect_sibling_obstacles_for_text(label, shape.id, shape, host_of or {}, parent_of, bp)
        if peers:
            continue
        sx, sy, sw, sh = shape.bbox
        pad_y = 4.0 if compact_card else 2.0
        y0, y1 = sy + pad_y, sy + sh - pad_y
        x0, x1 = _container_usable_chord_x(shape, y0, y1, pad_x=2.0)
        source = node.get('source_text_bbox') or node['bbox']
        ink_center = source[0] + source[2] / 2
        align = node['align']
        if not compact_card and not _is_locked(locked_fields, label.id, 'align'):
            align = _header_label_alignment(label, shape)
        if align == 'left':
            x0 = max(x0, source[0])
        elif align == 'right':
            x1 = min(x1, source[0] + source[2])
        elif (shape.role == 'header_pill' and abs(sx + sw / 2 - ink_center) >= 40
              and _is_horz_alpha_fade((shape_styles or {}).get(shape.id) or {})):
            label_width = min(max(source[2] + 32, 120), max(80, sx + sw - ink_center) * 2)
            x0 = max(sx + 4, min(sx + sw - label_width - 4, ink_center - label_width / 2))
            x1 = x0 + label_width
        node['bbox'] = _clip_box([x0, y0, max(12, x1-x0), max(12, y1-y0)], w_img, h_img)
        node['align'] = align
        node['vertical_anchor'] = 'middle'
        node['wrap'] = len(lines) > 1


def _align_sibling_grid_members(children_tns, locked_fields, bp, tb_map, h_img):
    for pid, kids in children_tns.items():
        if len(kids) >= 2:
            lefts = [t for t in kids if t['align'] == 'left' and not _is_locked(locked_fields, t['id'], 'bbox')]
            if len(lefts) >= 2 and (max(t['bbox'][0] for t in lefts) - min(t['bbox'][0] for t in lefts)) <= 22.0:
                snapped_x = round(median(t['bbox'][0] for t in lefts), 1)
                for t in lefts:
                    dx = snapped_x - t['bbox'][0]
                    t['bbox'][0] = snapped_x
                    t['bbox'][2] = round(max(20.0, t['bbox'][2] - dx), 1)

    groups = _cluster_grid_siblings(bp.shapes)
    for members in groups.values():
        cols: list[list[NativeShapeSpec]] = []
        for m in sorted(members, key=lambda s: s.bbox[0]):
            placed = False
            for c in cols:
                if abs(m.bbox[0] - c[0].bbox[0]) <= 12.0 and abs(m.bbox[2] - c[0].bbox[2]) <= 24.0:
                    c.append(m)
                    placed = True
                    break
            if not placed:
                cols.append([m])

        for col in cols:
            if len(col) < 2:
                continue
            col_tns = [t for m in col for t in children_tns.get(m.id, []) if t['align'] == 'left' and not _is_locked(locked_fields, t['id'], 'bbox')]
            x_slots: list[list[dict]] = []
            for t in sorted(col_tns, key=lambda n: n['bbox'][0]):
                placed = False
                for sl in x_slots:
                    if abs(t['bbox'][0] - sl[0]['bbox'][0]) <= 28.0:
                        sl.append(t)
                        placed = True
                        break
                if not placed:
                    x_slots.append([t])
            for sl in x_slots:
                if len(sl) < 2:
                    continue
                mx = round(median(t['bbox'][0] for t in sl), 1)
                for t in sl:
                    old_x1 = t['bbox'][0] + t['bbox'][2]
                    t['bbox'][0] = mx
                    t['bbox'][2] = round(max(24.0, old_x1 - mx), 1)

        rows: list[list[NativeShapeSpec]] = []
        for m in sorted(members, key=lambda s: s.bbox[1]):
            placed = False
            for r in rows:
                if abs(m.bbox[1] - r[0].bbox[1]) <= 12.0 and abs(m.bbox[3] - r[0].bbox[3]) <= 24.0:
                    r.append(m)
                    placed = True
                    break
            if not placed:
                rows.append([m])

        for row in rows:
            if len(row) < 2:
                continue
            by_trole: dict[str, list[dict]] = {}
            for m in row:
                for t in children_tns.get(m.id, []):
                    if _is_locked(locked_fields, t['id'], 'bbox'):
                        continue
                    tb = tb_map.get(t['id'])
                    by_trole.setdefault(tb.role if tb else 'body', []).append(t)
            for tlist in by_trole.values():
                if len(tlist) < 2:
                    continue
                ybands: list[list[dict]] = []
                for t in sorted(tlist, key=lambda n: n['bbox'][1]):
                    placed = False
                    for yb in ybands:
                        if abs(t['bbox'][1] - yb[0]['bbox'][1]) <= 28.0:
                            yb.append(t)
                            placed = True
                            break
                    if not placed:
                        ybands.append([t])
                for yb in ybands:
                    if len(yb) < 2:
                        continue
                    my = round(median(t['bbox'][1] for t in yb), 1)
                    mh = round(max(t['bbox'][3] for t in yb), 1)
                    for t in yb:
                        t['bbox'][1] = my
                        t['bbox'][3] = min(mh, round(float(h_img) - my, 1))
