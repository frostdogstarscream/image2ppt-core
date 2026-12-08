"""Stage 6 SlideIR 0.1 DAG-topological emitter synchronized with `scripts/ir.mjs` & `scripts/pptx_xml.py`."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..core.suppression import _is_text_in_asset_cavity
from ..style_layout.containment_dag import crossing_frames
from .resource_staging import stage_ir_resources
import product.native_synthesis.emit.group_order as _helpers_group_order
from ..core.geometry import clamp_canvas_bbox as _clamp_canvas_bbox
from ..core.geometry import square_canvas_bbox as _square_canvas_bbox
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import center_in as _center_in
from ..core.state import clone_measured_state, _clone_asset_record
from ..core.suppression import resolve_effective_suppressed_text_ids
import copy
import re
import numpy as np
from pathlib import Path
from ...materialize import digest, write
from ..contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint
def normalize_ir_inputs(measured, asset_bundle, extracted_assets, cw, ch):
    measured = clone_measured_state(measured)
    asset_bundle = copy.deepcopy(asset_bundle)
    extracted_assets = copy.deepcopy(extracted_assets)
    eff_bundle = asset_bundle if asset_bundle is not None else measured.get('_asset_bundle')
    assets_list, suppressed_shape_ids, suppressed_text_ids, discovered_dividers = _helpers_group_order._unpack_asset_bundle(
        eff_bundle, extracted_assets
    )
    suppressed_text_ids = resolve_effective_suppressed_text_ids(
        measured, {'assets': assets_list, 'suppressed_text_ids': suppressed_text_ids})
    measured['suppressed_text_ids'] = sorted(suppressed_text_ids)
    shells = set(
        eff_bundle.preserved_shell_shape_ids
        if isinstance(eff_bundle, AssetBundle)
        else (
            (eff_bundle or {}).get('preserved_shell_shape_ids', ())
            if isinstance(eff_bundle, dict)
            else measured.get('preserved_shell_shape_ids', ())
        )
    )
    bp: NativeSlideBlueprint = measured['blueprint']
    local_shapes: list[NativeShapeSpec] = [
        s.model_copy(deep=True) for s in bp.shapes if s.id not in suppressed_shape_ids
    ]
    local_shape_styles: dict[str, dict] = {
        sid: copy.deepcopy(st) for sid, st in measured.get('shape_styles', {}).items() if sid not in suppressed_shape_ids
    }
    local_texts: list[dict] = [
        copy.deepcopy(tn) for tn in measured.get('text_nodes', []) if tn['id'] not in suppressed_text_ids
    ]
    child_hosts = set((measured.get('parent_of') or {}).values()) | set((measured.get('host_of') or {}).values())
    child_hosts.update(item.parent_id for item in [*bp.shapes, *bp.text_blocks, *bp.visual_assets] if item.parent_id)
    retained_shapes = []
    local_shapes = _filter_and_restore_dividers(
        local_shapes, local_shape_styles, child_hosts, retained_shapes, discovered_dividers,
        suppressed_shape_ids,
    )
    bp_va_by_id = {va.id: va for va in bp.visual_assets}
    shape_by_id = {s.id: s for s in local_shapes}
    text_by_id = {tn['id']: tn for tn in local_texts}
    asset_by_id = {a['id']: a for a in assets_list}
    photo_ids = {a['id'] for a in assets_list if a.get('asset_kind') == 'photo'}
    photos_sorted_small_first = sorted(
        [a for a in assets_list if a.get('asset_kind') == 'photo'],
        key=lambda a: float(a['bbox'][2]) * float(a['bbox'][3]),
    )
    raw_host_map: dict[str, str] = {}
    raw_parent_of: dict[str, str] = dict(measured.get('parent_of') or {})
    has_measured_hosts = measured.get('host_of') is not None or measured.get('parent_of') is not None
    if measured.get('host_of') is not None:
        raw_host_map.update(measured['host_of'])
    else:
        raw_host_map.update(raw_parent_of)
    for item in [*local_shapes, *local_texts]:
        ident = item['id'] if isinstance(item, dict) else item.id
        box = item['bbox'] if isinstance(item, dict) else item.bbox
        old = shape_by_id.get(raw_host_map.get(ident))
        if old is not None and not _center_in(box, old.bbox):
            area = max(1, box[2]*box[3])
            for candidate in local_shapes:
                x, y, w, h = candidate.bbox
                overlap = max(0, min(x+w, box[0]+box[2])-max(x, box[0])) * max(0, min(y+h, box[1]+box[3])-max(y, box[1]))
                if candidate.id != ident and candidate.role == old.role and candidate.parent_id == old.parent_id and _center_in(box, candidate.bbox) and overlap >= .85*area:
                    raw_host_map[ident] = candidate.id
                    raw_parent_of[ident] = candidate.id
                    break
    def _resolve_valid_host(item_id: str, fallback_pid: str | None = None) -> str | None:
        cur = raw_host_map.get(item_id) or fallback_pid
        visited: set[str] = {item_id}
        while cur is not None:
            if cur in visited:
                return None
            visited.add(cur)
            if cur in shape_by_id or cur in photo_ids:
                return cur
            cur = raw_host_map.get(cur) or raw_parent_of.get(cur)
        return None
    host_of: dict[str, str | None] = {}
    measured_shape_ids = {s.id for s in bp.shapes}
    for s in local_shapes:
        fallback = None
        if not has_measured_hosts or s.id not in measured_shape_ids:
            fallback = s.host_id or s.parent_id
        host_of[s.id] = _resolve_valid_host(s.id, fallback)
    for a in assets_list:
        bp_va = bp_va_by_id.get(a['id'])
        fb_p = bp_va.parent_id if bp_va is not None and not has_measured_hosts else None
        if a['id'] not in raw_host_map and bp_va is None:
            fb_p = a.get('parent_id')
        host_of[a['id']] = _resolve_valid_host(a['id'], fb_p)
    for tn in local_texts:
        tn.pop('_pre_deoverlap_pt', None)
        host_of[tn['id']] = _resolve_valid_host(tn['id'])
    def _host_area(hid: str | None) -> float:
        if hid is None:
            return float('inf')
        if hid in shape_by_id:
            sb = shape_by_id[hid].bbox
            return float(sb[2]) * float(sb[3])
        if hid in asset_by_id:
            ab = asset_by_id[hid]['bbox']
            return float(ab[2]) * float(ab[3])
        return float('inf')
    _assign_ir_hosts(
        local_shapes, host_of, _host_area, photos_sorted_small_first, assets_list, photo_ids,
        _resolve_valid_host, local_texts,
    )
    def _is_photo_descendant(nid: str) -> bool:
        cur_p = host_of.get(nid)
        seen_d: set[str] = set()
        while cur_p is not None and cur_p not in seen_d:
            if cur_p in photo_ids:
                return True
            seen_d.add(cur_p)
            cur_p = host_of.get(cur_p)
        return False
    def _layer_rank(item_kind: str, obj_id: str) -> tuple[int, float, float, float]:
        if item_kind == 'shape':
            s = shape_by_id[obj_id]
            area = float(s.bbox[2]) * float(s.bbox[3])
            if obj_id in shells:
                return (7, -area, float(s.bbox[1]), float(s.bbox[0]))
            if s.role == 'outer_group_frame':
                return (0, -area, float(s.bbox[1]), float(s.bbox[0]))
            if s.role == 'divider_line' or s.geometry == 'line':
                return (6, -area, float(s.bbox[1]), float(s.bbox[0]))
            if _is_photo_descendant(obj_id) or s.id.startswith('sh_ppill_'):
                return (4, -area, float(s.bbox[1]), float(s.bbox[0]))
            if s.role == 'connector_arrow':
                return (5, 0.0, float(s.bbox[1]), float(s.bbox[0]))
            if s.role == 'card' or (
                s.fill_mode == 'semi_transparent'
                and s.role not in ('subcard', 'dropdown_box', 'header_pill', 'banner', 'section_tag', 'circle_badge', 'arrow_tag', 'accent_bar')
            ):
                return (1, -area, float(s.bbox[1]), float(s.bbox[0]))
            if s.role in ('subcard', 'dropdown_box'):
                return (2, -area, float(s.bbox[1]), float(s.bbox[0]))
            return (5, -area, float(s.bbox[1]), float(s.bbox[0]))
        if item_kind == 'asset':
            a = asset_by_id[obj_id]
            ab = a['bbox']
            area = float(ab[2]) * float(ab[3])
            if a.get('asset_kind') in ('photo', 'embedded_ui', 'hero_cutout', 'logo'):
                return (3, -area, float(ab[1]), float(ab[0]))
            return (6, -area, float(ab[1]), float(ab[0]))
        tn = text_by_id[obj_id]
        tb = tn['bbox']
        return (7, -(float(tb[2]) * float(tb[3])), float(tb[1]), float(tb[0]))
    _position_crossing_headers_and_text(
        local_shapes, host_of, local_shape_styles, local_texts, shape_by_id, ch, cw, shells,
    )
    children: dict[str | None, list[tuple[str, str]]] = {}
    for s in local_shapes:
        pid = host_of.get(s.id)
        if pid not in shape_by_id and pid not in photo_ids:
            pid = None
        children.setdefault(pid, []).append(('shape', s.id))
    for a in assets_list:
        pid = host_of.get(a['id'])
        if pid not in shape_by_id and pid not in photo_ids:
            pid = None
        children.setdefault(pid, []).append(('asset', a['id']))
    for tn in local_texts:
        pid = host_of.get(tn['id'])
        if pid not in shape_by_id and pid not in photo_ids:
            pid = None
        children.setdefault(pid, []).append(('text', tn['id']))
    for k in children:
        children[k].sort(key=lambda item: _layer_rank(item[0], item[1]))
    return {
        'measured': measured,
        'bp': bp,
        'assets_list': assets_list,
        'shells': shells,
        'local_shape_styles': local_shape_styles,
        'shape_by_id': shape_by_id,
        'text_by_id': text_by_id,
        'asset_by_id': asset_by_id,
        'bp_va_by_id': bp_va_by_id,
        'photo_ids': photo_ids,
        'host_of': host_of,
        'children': children,
    }

def normalize_ir_groups(ir_nodes, ir_groups):
    """Keep only exclusive, contiguous groups accepted by the fixed compiler."""
    node_idx_map = {n['id']: idx for idx, n in enumerate(ir_nodes)}
    verified_groups: list[dict] = []
    group_leaves_map: dict[str, list[int]] = {}
    claimed_members: set[str] = set()
    for grp in ir_groups:
        mids = [m for m in grp['member_ids'] if (m in node_idx_map or m in group_leaves_map) and m not in claimed_members]
        if len(mids) < 2 or len(set(mids)) != len(mids):
            continue
        leaves: list[int] = []
        for m in mids:
            if m in node_idx_map:
                leaves.append(node_idx_map[m])
            else:
                leaves.extend(group_leaves_map[m])
        leaves_sorted = sorted(leaves)
        if leaves_sorted[-1] - leaves_sorted[0] + 1 == len(leaves_sorted):
            claimed_members.update(mids)
            group_leaves_map[grp['id']] = leaves_sorted
            verified_groups.append({'id': grp['id'], 'member_ids': mids})
    return verified_groups

def _is_cjk_capable_font(family: str) -> bool:
    """Recognize CJK family names; an EA slot alone is not glyph-coverage evidence."""
    name = ' '.join(family.split()).casefold()
    latin_only = (
        'Arial', 'Calibri', 'Helvetica', 'Times New Roman', 'Segoe UI', 'Verdana',
        'Tahoma', 'Trebuchet MS', 'Georgia', 'Courier New', 'Consolas', 'Cambria',
        'Candara', 'Corbel', 'Impact', 'Roboto', 'Inter', 'Open Sans', 'Lato',
    )
    if any(name.startswith(prefix.casefold()) for prefix in latin_only):
        return False
    cjk_families = (
        'Microsoft YaHei', '微软雅黑', 'YaHei', 'SimHei', '黑体', 'SimSun', '宋体',
        'NSimSun', 'FangSong', '仿宋', 'KaiTi', '楷体', 'DengXian', '等线',
        'PingFang', '苹方', 'Heiti', 'Songti', 'Source Han', '思源',
        'Noto Sans CJK', 'Noto Serif CJK', 'Noto Sans SC', 'Noto Sans TC',
        'HarmonyOS', 'MiSans', 'PuHuiTi', 'WenQuanYi', 'STHeiti', 'STKaiti',
        'STSong', 'Malgun', 'Meiryo', 'Yu Gothic', 'MS Gothic',
        'Yu Mincho', 'Gulim', 'Batang',
    )
    return any(name.startswith(prefix.casefold()) for prefix in cjk_families)


def normalize_presentation_fonts(slides):
    """Return independent SlideIR copies with one family across a complete deck."""
    from collections import Counter
    normalized = copy.deepcopy(slides)
    fonts = []
    east_asian = Counter()
    latin = Counter()
    cjk = False

    def visit(value):
        nonlocal cjk
        if isinstance(value, dict):
            font = value.get('font')
            if isinstance(font, dict):
                fonts.append(font)
                weight = max(1, len(str(value.get('text') or value.get('rows') or value.get('title') or '')))
                if font.get('ea') and _is_cjk_capable_font(font['ea']):
                    east_asian[font['ea']] += weight
                if font.get('latin'):
                    latin[font['latin']] += weight
                    if _is_cjk_capable_font(font['latin']):
                        east_asian[font['latin']] += weight
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and re.search(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]', value):
            cjk = True

    for slide in normalized:
        visit(slide.get('nodes', []))
    if fonts:
        # A Latin family repeated in the EA slot does not provide CJK glyph coverage.
        if east_asian:
            family = east_asian.most_common(1)[0][0]
        elif cjk:
            family = 'Microsoft YaHei'
        else:
            family = latin.most_common(1)[0][0] if latin else 'Arial'
        for font in fonts:
            font['latin'] = font['ea'] = family
    return normalized





def _filter_and_restore_dividers(
    local_shapes, local_shape_styles, child_hosts, retained_shapes, discovered_dividers,
    suppressed_shape_ids,
):
    for shape in local_shapes:
        duplicate = False
        fill = local_shape_styles.get(shape.id, {}).get('fill', shape.fill_color)
        if shape.id not in child_hosts and isinstance(fill, str) and len(fill.lstrip('#')) == 6:
            color = rgb_to_lab(np.array([int(fill.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)]))
            for peer in retained_shapes:
                other_fill = local_shape_styles.get(peer.id, {}).get('fill', peer.fill_color)
                if peer.parent_id != shape.parent_id or peer.role != shape.role or peer.geometry != shape.geometry or not isinstance(other_fill, str) or len(other_fill.lstrip('#')) != 6:
                    continue
                x, y, w, h = shape.bbox
                a, b, c, d = peer.bbox
                overlap = max(0, min(x+w, a+c)-max(x, a))*max(0, min(y+h, b+d)-max(y, b))
                other_color = rgb_to_lab(np.array([int(other_fill.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)]))
                if overlap / max(1, w*h+c*d-overlap) >= .85 and float(delta_e_cie2000(color, other_color)) <= 6:
                    duplicate = True
                    break
        if not duplicate:
            retained_shapes.append(shape)
    local_shapes = retained_shapes
    seen_sids = {s.id for s in local_shapes}
    for div_spec in discovered_dividers:
        if div_spec.id in suppressed_shape_ids or div_spec.id in seen_sids:
            continue
        seen_sids.add(div_spec.id)
        local_shapes.append(div_spec)
        if div_spec.id not in local_shape_styles:
            ln_d: dict = {
                'color': str(div_spec.stroke_color or 'FFFFFF').lstrip('#').upper(),
                'width_pt': max(1.0, float(div_spec.stroke_width_pt or 1.5)),
            }
            if getattr(div_spec, 'stroke_dash', 'solid') in ('dash', 'dot'):
                ln_d['dash'] = div_spec.stroke_dash
            local_shape_styles[div_spec.id] = {'fill': 'none', 'line': ln_d}
    return local_shapes


def _assign_ir_hosts(
    local_shapes, host_of, _host_area, photos_sorted_small_first, assets_list, photo_ids,
    _resolve_valid_host, local_texts,
):
    for s in local_shapes:
        if s.role == 'outer_group_frame':
            continue
        s_area = max(1.0, float(s.bbox[2]) * float(s.bbox[3]))
        cur_h = host_of.get(s.id)
        cur_area = _host_area(cur_h)
        for ph in photos_sorted_small_first:
            pbox = ph['bbox']
            p_area = max(1.0, float(pbox[2]) * float(pbox[3]))
            current_shape = next((item for item in local_shapes if item.id == cur_h), None)
            if (current_shape is not None and cur_area < p_area
                    and _inter_area(current_shape.bbox, pbox) >= .80 * cur_area):
                continue
            overlay = (s.role in ('header_pill', 'section_tag', 'subcard', 'banner', 'circle_badge', 'arrow_tag')
                       and s_area < 0.20 * p_area and _inter_area(s.bbox, pbox) >= 0.80 * s_area)
            ancestor = ph['id']
            seen = set()
            while ancestor is not None and ancestor not in seen and ancestor != s.id:
                seen.add(ancestor)
                ancestor = host_of.get(ancestor)
            if overlay and ancestor != s.id:
                host_of[s.id] = ph['id']
                break
            if p_area <= s_area * 1.12 or p_area >= cur_area:
                continue
            if _center_in(s.bbox, pbox) and _inter_area(s.bbox, pbox) >= 0.50 * s_area:
                host_of[s.id] = ph['id']
                break
    for a in assets_list:
        if a.get('asset_kind') == 'photo':
            if host_of.get(a['id']) in photo_ids:
                host_of[a['id']] = _resolve_valid_host(host_of[a['id']])  # type: ignore[arg-type]
                if host_of.get(a['id']) in photo_ids:
                    host_of[a['id']] = None
            continue
        if a.get('asset_kind') not in ('icon', 'vector_icon'):
            continue
        abox = a['bbox']
        a_area = max(1.0, float(abox[2]) * float(abox[3]))
        cur_h = host_of.get(a['id'])
        cur_area = _host_area(cur_h)
        for ph in photos_sorted_small_first:
            pbox = ph['bbox']
            p_area = max(1.0, float(pbox[2]) * float(pbox[3]))
            if p_area <= a_area * 1.10 or p_area >= cur_area:
                continue
            if _center_in(abox, pbox) and _inter_area(abox, pbox) >= 0.50 * a_area:
                host_of[a['id']] = ph['id']
                break
    for tn in local_texts:
        tbox = tn['bbox']
        t_area = max(1.0, float(tbox[2]) * float(tbox[3]))
        cur_h = host_of.get(tn['id'])
        cur_area = _host_area(cur_h)
        for ph in photos_sorted_small_first:
            pbox = ph['bbox']
            p_area = max(1.0, float(pbox[2]) * float(pbox[3]))
            if p_area <= t_area * 1.08 or p_area >= cur_area:
                continue
            if _center_in(tbox, pbox) and _inter_area(tbox, pbox) >= 0.50 * t_area:
                host_of[tn['id']] = ph['id']
                break
    for nid in list(host_of):
        seen_chain = {nid}
        cur_p = host_of.get(nid)
        while cur_p is not None:
            if cur_p in seen_chain:
                host_of[nid] = None
                break
            seen_chain.add(cur_p)
            cur_p = host_of.get(cur_p)


def _position_crossing_headers_and_text(
    local_shapes, host_of, local_shape_styles, local_texts, shape_by_id, ch, cw, shells,
):
    for header in local_shapes:
        frames = crossing_frames(header, local_shapes)
        if not frames:
            continue
        chains = []
        for frame in frames:
            chain = [frame.id]
            while host_of.get(chain[-1]) and host_of[chain[-1]] not in chain:
                chain.append(host_of[chain[-1]])
            chains.append(chain)
        if all(header.id not in chain for chain in chains):
            host_of[header.id] = next((k for k in chains[0] if all(k in chain for chain in chains)), None)
        style = local_shape_styles.setdefault(header.id, {})
        if style.get('fill') in ('none', None):
            style['fill'] = header.fill_color or 'FFFFFF'
        style['fill_opacity'] = 1.0
        for stop in (style.get('fill_gradient') or {}).get('stops', []):
            stop['opacity'] = 1.0
    for tn in local_texts:
        hid = host_of.get(tn['id'])
        if hid in shape_by_id:
            tbox = tn.get('source_text_bbox') or tn['bbox']
            hx, hy, hw, hh = shape_by_id[hid].bbox
            host = shape_by_id[hid]
            corner_page = (
                re.fullmatch(r'P?\d{1,3}(?:/\d{1,3})?', tn.get('text', '').strip())
                and tbox[1] >= .91 * ch and tbox[2] <= 120 and tbox[3] <= 56
                and (tbox[0] + tbox[2] <= .14 * cw or tbox[0] >= .86 * cw)
            )
            if (corner_page and not (host.role == 'circle_badge' and hw <= 120 and hh <= 120)
                    and ((hw >= .25 * cw and hh >= .18 * ch)
                         or (hid in shells and hy + hh >= .96 * ch))):
                host_of[tn['id']] = None
                continue
            cx, cy = tbox[0] + tbox[2] / 2, tbox[1] + tbox[3] / 2
            if (not (hx - 6 <= cx <= hx + hw + 6 and hy - 6 <= cy <= hy + hh + 6)
                    and _inter_area(tbox, [hx, hy, hw, hh]) < .5 * tbox[2] * tbox[3]):
                host_of[tn['id']] = None
                visited = {hid}
                ancestor = host_of.get(hid)
                while ancestor is not None and ancestor not in visited:
                    visited.add(ancestor)
                    if ancestor in shape_by_id:
                        abox = shape_by_id[ancestor].bbox
                        if _center_in(tbox, abox) and _inter_area(tbox, abox) >= .5 * tbox[2] * tbox[3]:
                            host_of[tn['id']] = ancestor
                            break
                    ancestor = host_of.get(ancestor)

__all__ = [name for name in globals() if not name.startswith('__')]
