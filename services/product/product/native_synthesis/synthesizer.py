"""Stage 6 SlideIR 0.1 DAG-topological emitter synchronized with `scripts/ir.mjs` & `scripts/pptx_xml.py`."""
from __future__ import annotations

import copy
import re
import os
import hashlib
import numpy as np
from PIL import Image
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from ..materialize import digest, write
from .contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint
from .asset_cutout import _is_text_in_asset_cavity


_ADJ_GEOMETRIES = frozenset({
    'homePlate',
    'snip1Rect',
    'round2SameRect',
    'round2DiagRect',
    'parallelogram',
    'chevron',
    'trapezoid',
})
_VALID_IMAGE_CLIPS = frozenset({'rect', 'roundRect', 'ellipse'})
_VALID_LINE_KEYS = frozenset({'color', 'width_pt', 'opacity', 'dash', 'head_end', 'tail_end'})
_VALID_PARAGRAPH_KEYS = frozenset({
    'text',
    'font',
    'bold',
    'color',
    'align',
    'line_spacing_pt',
    'space_before_pt',
    'space_after_pt',
    'left_indent_px',
    'bullet',
    'runs',
})


def _order_visible_text(nodes, groups, assets):
    """Sort nested groups as atomic blocks, keeping each group's leaves contiguous."""
    by_id = {n['id']: n for n in nodes}
    group_by_id = {g['id']: g for g in groups}
    children = {g['id']: list(g['member_ids']) for g in groups}
    members = {m for values in children.values() for m in values}
    children[None] = [n['id'] for n in nodes if n['id'] not in members] + [g['id'] for g in groups if g['id'] not in members]
    def leaves(ident):
        if ident in by_id:
            return {ident}
        return set().union(*(leaves(m) for m in children.get(ident, [])))
    edges = set()
    for text in nodes:
        if text['type'] != 'text':
            continue
        tx, ty, tw, th = text['bbox']
        backings = [n for n in nodes if n['type'] == 'shape' and n.get('fill', 'none') != 'none'
                    and _center_in(text['bbox'], n['bbox']) and n['bbox'][2]*n['bbox'][3] >= tw*th]
        backing = min(backings, key=lambda n: n['bbox'][2]*n['bbox'][3], default=None)
        for shape in nodes:
            if shape['type'] != 'shape' or shape.get('fill', 'none') == 'none' or float(shape.get('fill_opacity') if shape.get('fill_opacity') is not None else 1) < .5:
                continue
            x, y, w, h = shape['bbox']
            overlap = max(0, min(x+w, tx+tw)-max(x, tx))*max(0, min(y+h, ty+th)-max(y, ty))
            if overlap >= .18 * tw * th:
                edges.add((shape['id'], text['id']))
            if backing is not None and backing['id'] != shape['id']:
                bx, by, bw, bh = backing['bbox']
                backing_overlap = max(0, min(x+w, bx+bw)-max(x, bx))*max(0, min(y+h, by+bh)-max(y, by))
                if backing_overlap >= .5 * bw * bh and shape['z'] > backing['z']:
                    edges.add((shape['id'], backing['id']))
        for asset in assets:
            image = by_id.get(asset['id'])
            if image is not None and asset.get('asset_kind') != 'photo' and (asset['id'].startswith(('shell_', 'va_solid_')) or asset.get('is_hollow_ring') or asset.get('mode') == 'solid_core_png' or 'solid-core' in str(asset.get('description', '')).lower()):
                x, y, w, h = image['bbox']
                overlap = max(0, min(x+w, tx+tw)-max(x, tx))*max(0, min(y+h, ty+th)-max(y, ty))
                if overlap >= .18 * tw * th:
                    edges.add((image['id'], text['id']))
            if asset.get('is_hollow_ring') and asset['id'] in by_id and _is_text_in_asset_cavity(text, asset):
                edges.add((asset['id'], text['id']))
    def arrange(parent):
        units = children[parent]
        unit_leaves = {u: leaves(u) for u in units}
        owner = {leaf: u for u, values in unit_leaves.items() for leaf in values}
        dependencies = {u: set() for u in units}
        for before, after in edges:
            a, b = owner.get(before), owner.get(after)
            if a is not None and b is not None and a != b:
                dependencies[b].add(a)
        ordered = []
        pending = sorted(units, key=lambda u: min((by_id[v]['z'] for v in unit_leaves[u]), default=0))
        while pending:
            ready = next((u for u in pending if not dependencies[u].intersection(pending)), None)
            if ready is None:
                # Overlapping sibling groups can impose contradictory z ranges.
                # Detach only their conflicting backings; retain all other members.
                detached = {before for before, after in edges if owner.get(before) in pending
                            and owner.get(after) in pending and owner.get(before) != owner.get(after)}
                for group_id in group_by_id:
                    children[group_id] = [m for m in children[group_id] if m not in detached]
                children[None] = list(dict.fromkeys([*children[None], *sorted(detached)]))
                raise ValueError('retry_group_order')
            pending.remove(ready)
            ordered.extend(arrange(ready) if ready in group_by_id else [by_id[ready]])
        return ordered
    while True:
        try:
            nodes[:] = arrange(None)
            break
        except ValueError as error:
            if str(error) != 'retry_group_order':
                raise
    # Replace trivial groups by their remaining leaf/subgroup references.
    for group in groups:
        group['member_ids'] = children[group['id']]
    for group in list(groups):
        if len(group['member_ids']) < 2:
            for parent in groups:
                parent['member_ids'] = [child for member in parent['member_ids']
                    for child in (group['member_ids'] if member == group['id'] else [member])]
            groups.remove(group)


def _clamp_canvas_bbox(bbox: list[float] | tuple[float, ...], canvas_w: int, canvas_h: int) -> list[float]:
    w = max(1.0, float(canvas_w))
    h = max(1.0, float(canvas_h))
    x0 = max(0.0, min(w - 1.0, float(bbox[0])))
    y0 = max(0.0, min(h - 1.0, float(bbox[1])))
    bw = max(1.0, min(w - x0, float(bbox[2])))
    bh = max(1.0, min(h - y0, float(bbox[3])))
    return [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)]


def _square_canvas_bbox(bbox: list[float] | tuple[float, ...], canvas_w: int, canvas_h: int) -> list[float]:
    w = max(1.0, float(canvas_w))
    h = max(1.0, float(canvas_h))
    x0, y0, bw, bh = [float(v) for v in bbox[:4]]
    d = max(1.0, min(w, h, round(0.5 * (bw + bh), 2)))
    cx = x0 + 0.5 * bw
    cy = y0 + 0.5 * bh
    nx = max(0.0, min(w - d, cx - 0.5 * d))
    ny = max(0.0, min(h - d, cy - 0.5 * d))
    return [round(nx, 2), round(ny, 2), round(d, 2), round(d, 2)]


def _inter_area(a: list[float], b: list[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _center_in(inner: list[float], outer: list[float]) -> bool:
    cx = float(inner[0]) + 0.5 * float(inner[2])
    cy = float(inner[1]) + 0.5 * float(inner[3])
    return float(outer[0]) <= cx <= float(outer[0]) + float(outer[2]) and float(outer[1]) <= cy <= float(outer[1]) + float(outer[3])


def _shape_to_ir_node(shape: NativeShapeSpec, style: dict, z: int, ev_id: str, canvas_size: tuple[int, int]) -> dict:
    cw, ch = canvas_size
    bb = _clamp_canvas_bbox(shape.bbox, cw, ch)
    if shape.geometry == 'line':
        bw_l, bh_l = float(shape.bbox[2]), float(shape.bbox[3])
        if bh_l >= 1.8 * max(0.01, bw_l) or (bw_l <= 8.0 and bh_l >= 14.0):
            bb = [round(max(0.0, min(float(cw) - 0.01, float(shape.bbox[0]) + 0.5 * bw_l)), 2), bb[1], 0.01, bb[3]]
        elif bw_l >= 1.8 * max(0.01, bh_l) or (bh_l <= 8.0 and bw_l >= 14.0):
            bb = [bb[0], round(max(0.0, min(float(ch) - 0.01, float(shape.bbox[1]) + 0.5 * bh_l)), 2), bb[2], 0.01]
    elif shape.role == 'circle_badge' and shape.geometry == 'ellipse':
        bb = _square_canvas_bbox(bb, cw, ch)

    fill_val = str(style.get('fill', 'FFFFFF'))
    if fill_val != 'none':
        fill_val = fill_val.lstrip('#').upper()

    node: dict = {
        'id': shape.id,
        'type': 'shape',
        'geometry': shape.geometry,
        'bbox': bb,
        'z': z,
        'evidence_ids': [ev_id],
        'fill': fill_val,
    }
    if style.get('fill_opacity') is not None and fill_val != 'none':
        node['fill_opacity'] = round(max(0.0, min(1.0, float(style['fill_opacity']))), 3)

    if shape.geometry == 'custom' and style.get('custom_paths'):
        node['custom_paths'] = copy.deepcopy(style['custom_paths'])

    raw_line = style.get('line')
    if isinstance(raw_line, dict) and raw_line.get('color'):
        ln_clean: dict = {k: v for k, v in raw_line.items() if k in _VALID_LINE_KEYS and v is not None}
        ln_clean['color'] = str(ln_clean['color']).lstrip('#').upper()
        ln_clean['width_pt'] = round(max(0.0, float(ln_clean.get('width_pt', 1.0))), 2)
        if 'dash' not in ln_clean and getattr(shape, 'stroke_dash', 'solid') in ('dash', 'dot'):
            ln_clean['dash'] = shape.stroke_dash
        node['line'] = ln_clean

    # `corner_radius_px` strictly ONLY on `roundRect`
    if shape.geometry == 'roundRect' and style.get('corner_radius_px') is not None:
        node['corner_radius_px'] = round(max(0.0, min(float(style['corner_radius_px']), min(bb[2], bb[3]) / 2.0)), 2)

    # `adj_px` strictly ONLY on supported adjustable presets
    adj_val = style.get('adj_px') if style.get('adj_px') is not None else shape.adj_px
    if adj_val is not None and shape.geometry in _ADJ_GEOMETRIES:
        node['adj_px'] = round(max(0.0, min(float(adj_val), max(bb[2], bb[3]))), 1)

    if style.get('fill_gradient') and fill_val != 'none':
        fg = style['fill_gradient']
        stops = fg.get('stops') or []
        if len(stops) >= 2:
            clean_stops = []
            for idx_s, sp in enumerate(stops):
                off = 0 if idx_s == 0 else (100000 if idx_s == len(stops) - 1 else int(round(float(sp.get('offset', 50000)))))
                st_item: dict = {
                    'offset': off,
                    'color': str(sp.get('color', fill_val)).lstrip('#').upper(),
                }
                if sp.get('opacity') is not None:
                    st_item['opacity'] = round(max(0.0, min(1.0, float(sp['opacity']))), 3)
                clean_stops.append(st_item)
            if all(clean_stops[i]['offset'] > clean_stops[i - 1]['offset'] for i in range(1, len(clean_stops))):
                node['fill_gradient'] = {
                    'angle_deg': float(fg.get('angle_deg', 90.0)),
                    'stops': clean_stops,
                }

    if isinstance(style.get('shadow'), dict):
        sh = style['shadow']
        if sh.get('color'):
            node['shadow'] = {
                'color': str(sh['color']).lstrip('#').upper(),
                'opacity': round(max(0.0, min(1.0, float(sh.get('opacity', 0.12)))), 3),
                'blur_px': round(max(0.0, min(120.0, float(sh.get('blur_px', 8.0)))), 2),
                'offset_x_px': round(max(-120.0, min(120.0, float(sh.get('offset_x_px', 0.0)))), 2),
                'offset_y_px': round(max(-120.0, min(120.0, float(sh.get('offset_y_px', 3.0)))), 2),
            }
    return node


def _normalize_paragraph_runs(raw_runs: list[dict] | None, para_text: str, default_bold: bool) -> list[dict] | None:
    if not raw_runs or not isinstance(raw_runs, list):
        return None
    cleaned: list[dict] = []
    for r in raw_runs:
        if not isinstance(r, dict):
            return None
        rt = str(r.get('text') or '')
        if not rt or '\n' in rt:
            return None
        item: dict = {'text': rt, 'bold': bool(r.get('bold', default_bold))}
        if r.get('color'):
            item['color'] = str(r['color']).lstrip('#').upper()
        if isinstance(r.get('font'), dict):
            item['font'] = {
                'latin': str(r['font']['latin']),
                'ea': str(r['font']['ea']),
                'size_pt': float(r['font']['size_pt']),
            }
        cleaned.append(item)
    if cleaned and ''.join(x['text'] for x in cleaned) == para_text:
        return cleaned
    return None


def _unpack_asset_bundle(
    asset_bundle: AssetBundle | dict | None,
    extracted_assets: list[dict] | None,
) -> tuple[list[dict], set[str], set[str], list[NativeShapeSpec]]:
    suppressed_shapes: set[str] = set()
    suppressed_texts: set[str] = set()
    dividers: list[NativeShapeSpec] = []
    bundle_assets: list[dict] = []

    if isinstance(asset_bundle, AssetBundle):
        bundle_assets = [copy.deepcopy(a) for a in asset_bundle.assets]
        suppressed_shapes.update(str(x) for x in asset_bundle.suppressed_shape_ids)
        suppressed_texts.update(str(x) for x in asset_bundle.suppressed_text_ids)
        dividers = [d.model_copy(deep=True) for d in asset_bundle.discovered_dividers]
    elif isinstance(asset_bundle, dict):
        bundle_assets = [copy.deepcopy(a) for a in (asset_bundle.get('assets') or [])]
        suppressed_shapes.update(str(x) for x in (asset_bundle.get('suppressed_shape_ids') or []))
        suppressed_texts.update(str(x) for x in (asset_bundle.get('suppressed_text_ids') or []))
        for raw_d in (asset_bundle.get('discovered_dividers') or []):
            if isinstance(raw_d, NativeShapeSpec):
                dividers.append(raw_d.model_copy(deep=True))
            elif isinstance(raw_d, dict):
                dividers.append(NativeShapeSpec.model_validate(raw_d))

    if extracted_assets is not None:
        assets_list = [copy.deepcopy(a) for a in extracted_assets]
    else:
        assets_list = bundle_assets

    return assets_list, suppressed_shapes, suppressed_texts, dividers


def _stage_source(source: Path, expected_sha: str, directory: Path) -> Path:
    """Keep earlier IRs' source references intact when two inputs share a filename."""
    preferred = directory / source.name
    if not source.is_file():
        source = preferred
    if digest(source) != expected_sha:
        raise ValueError('source image does not match its declared SHA-256')
    if source.resolve() == preferred.resolve():
        return preferred
    candidates = (preferred, directory / f'source-{expected_sha}{source.suffix}')
    for candidate in candidates:
        if candidate.is_file() and digest(candidate) == expected_sha:
            return candidate
    with NamedTemporaryFile(dir=directory, prefix='.source-', delete=False) as handle:
        staged = Path(handle.name)
    try:
        shutil.copyfile(source, staged)
        if digest(staged) != expected_sha:
            raise ValueError('source image changed while copying')
        for candidate in candidates:
            try:
                # Publish complete bytes atomically without replacing an older binding.
                if os.name == 'nt':
                    staged.rename(candidate)
                else:
                    os.link(staged, candidate)
                return candidate
            except FileExistsError:
                if digest(candidate) == expected_sha:
                    return candidate
        raise ValueError('bundled source already exists with a different SHA-256')
    finally:
        staged.unlink(missing_ok=True)


def synthesize_slide_ir(
    source_path: str | Path,
    source_sha256: str,
    image_size: tuple[int, int],
    target_size: tuple[int, int],
    measured: dict,
    bg_result: dict,
    extracted_assets: list[dict] | None = None,
    ocr_lines: list[dict] | None = None,
    out_dir: str | Path = '.',
    asset_bundle: AssetBundle | dict | None = None,
    layout_data: dict | None = None,
    promotion_report: list[dict] | None = None,
) -> tuple[dict, Path]:
    """Assemble validated SlideIR 0.1 JSON via topological DFS over the unified
    `shapes | host_photos` DAG without mutating `measured` or `extracted_assets`."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    staged_source = _stage_source(Path(source_path), source_sha256, out_root)

    cw, ch = int(image_size[0]), int(image_size[1])
    eff_bundle = asset_bundle if asset_bundle is not None else measured.get('_asset_bundle')
    assets_list, suppressed_shape_ids, suppressed_text_ids, discovered_dividers = _unpack_asset_bundle(
        eff_bundle, extracted_assets
    )
    for asset in assets_list:
        if asset.get('is_hollow_ring'):
            for text in measured.get('text_nodes', []):
                if _is_text_in_asset_cavity(text, asset):
                    suppressed_text_ids.discard(text['id'])
    for bundle in (eff_bundle, measured.get('_asset_bundle')):
        if isinstance(bundle, AssetBundle):
            bundle.suppressed_text_ids = sorted(suppressed_text_ids)
        elif isinstance(bundle, dict):
            bundle['suppressed_text_ids'] = sorted(suppressed_text_ids)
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
    # Non-mutating copies of blueprint shapes, styles, text nodes, and containment maps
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

    from .cv_anchors import rgb_to_lab, delta_e_cie2000
    child_hosts = set((measured.get('parent_of') or {}).values()) | set((measured.get('host_of') or {}).values())
    child_hosts.update(item.parent_id for item in [*bp.shapes, *bp.text_blocks, *bp.visual_assets] if item.parent_id)
    retained_shapes = []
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

    bp_va_by_id = {va.id: va for va in bp.visual_assets}
    shape_by_id = {s.id: s for s in local_shapes}
    text_by_id = {tn['id']: tn for tn in local_texts}
    asset_by_id = {a['id']: a for a in assets_list}

    photo_ids = {a['id'] for a in assets_list if a.get('asset_kind') == 'photo'}
    photos_sorted_small_first = sorted(
        [a for a in assets_list if a.get('asset_kind') == 'photo'],
        key=lambda a: float(a['bbox'][2]) * float(a['bbox'][3]),
    )

    # Build unified `host_of` DAG over `shapes | host_photos`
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

    # Walk past any suppressed host IDs cleanly without losing ancestor containment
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
        # An unassigned measured object is a root. Only new dividers and legacy
        # inputs lacking a containment result need their blueprint parent.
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

    # Ensure every overlay shape, icon, divider, and text sitting inside a `photo` is hosted
    # by that `photo` (or a smaller overlay shape inside that `photo`) so it ALWAYS emits at `z > photo.z`!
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
            # Prevent one photo from swallowing a sibling thumbnail photo unless no other host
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

    # Break any potential cycle in `host_of`
    for nid in list(host_of):
        seen_chain = {nid}
        cur_p = host_of.get(nid)
        while cur_p is not None:
            if cur_p in seen_chain:
                host_of[nid] = None
                break
            seen_chain.add(cur_p)
            cur_p = host_of.get(cur_p)

    def _is_photo_descendant(nid: str) -> bool:
        cur_p = host_of.get(nid)
        seen_d: set[str] = set()
        while cur_p is not None and cur_p not in seen_d:
            if cur_p in photo_ids:
                return True
            seen_d.add(cur_p)
            cur_p = host_of.get(cur_p)
        return False

    # Exact 8-tier topological layer ranks:
    # outer_group_frame(0) -> card(1) -> subcard(2) -> photo(3) -> photo_overlay_shape(4)
    # -> badge/banner/tag(5) -> icon/divider(6) -> text(7)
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

    # A crossing label must paint above every intersecting frame, including frames in different groups.
    from .style_measure import crossing_frames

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

    ir_nodes: list[dict] = []
    ir_evidence: list[dict] = []
    ir_assets: list[dict] = []
    ir_groups: list[dict] = []

    if bg_result.get('asset_id') and bg_result.get('asset_path'):
        bg_ev_id = 'ev-bg-clean'
        ir_evidence.append({
            'id': bg_ev_id,
            'kind': 'image',
            'bbox': [0.0, 0.0, float(cw), float(ch)],
            'description': 'Clean scenery background plate with UI shapes and text removed',
        })
        ir_assets.append({
            'id': bg_result['asset_id'],
            'path': bg_result['asset_path'],
            'purpose': 'cleaned_background',
            'sha256': bg_result['sha256'],
            'contains_evidence_ids': [bg_ev_id],
            'description': 'Clean scenery background plate',
        })

    z_seq = 1
    used_group_ids: set[str] = set()
    all_reserved_ids = set(shape_by_id) | set(text_by_id) | set(asset_by_id)
    for a_v in assets_list:
        if a_v.get('asset_kind') == 'vector_icon' and a_v.get('shape') is not None:
            all_reserved_ids.add(str(a_v['shape'].id))

    def _alloc_group_id(base_gid: str) -> str:
        gid = base_gid
        n = 2
        while gid in used_group_ids or gid in all_reserved_ids:
            gid = f'{base_gid}-{n}'
            n += 1
        used_group_ids.add(gid)
        return gid

    def _emit_subtree(kind: str, obj_id: str) -> str | None:
        nonlocal z_seq
        if kind == 'shape':
            s = shape_by_id[obj_id]
            if obj_id in shells:
                members = [ref for ck, cid in children.get(obj_id, []) if (ref := _emit_subtree(ck, cid))]
                if len(members) < 2:
                    return members[0] if members else None
                group = _alloc_group_id(f'grp-{obj_id}')
                ir_groups.append({'id': group, 'member_ids': members})
                return group
            st = local_shape_styles.get(s.id) or {'fill': s.fill_color or 'FFFFFF', 'fill_opacity': s.fill_opacity}
            ir_node = _shape_to_ir_node(s, st, z_seq, f'ev-{s.id}', (cw, ch))
            record = measured.get('decorations', {}).get(s.id, {})
            rgba = record.get('card_rgba')
            if rgba is not None:
                alpha = rgba[:, :, 3]
                # Check at the only emission point, including 14--19 px strips.
                if (
                    min(alpha.shape) >= 14
                    and np.mean(alpha < 8) < 0.88
                    and np.any(alpha == 255)
                    and (alpha >= 200).sum() / max(1, (alpha > 0).sum()) >= 0.35
                ):
                    key = hashlib.sha256(rgba.tobytes() + str(rgba.shape).encode()).hexdigest()
                    path = out_root / 'assets' / f'card-{key}.png'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        with NamedTemporaryFile(dir=path.parent, prefix='.card-', delete=False) as handle:
                            staged = Path(handle.name)
                        try:
                            Image.fromarray(rgba).save(staged, format='PNG')
                            os.replace(staged, path)
                        finally:
                            staged.unlink(missing_ok=True)
                    ir_assets.append(
                        {
                            'id': f'ast-card-{s.id}',
                            'path': path.relative_to(out_root).as_posix(),
                            'purpose': 'module',
                            'sha256': digest(path),
                            'contains_evidence_ids': [],
                            'description': 'Text-free card with integral glow',
                        }
                    )
                    ir_node = {
                        'id': s.id,
                        'type': 'image',
                        'bbox': record['card_bbox'],
                        'z': z_seq,
                        'evidence_ids': [f'ev-{s.id}'],
                        'asset_id': f'ast-card-{s.id}',
                    }
            ir_evidence.append({
                'id': f'ev-{s.id}',
                'kind': 'shape',
                'bbox': _clamp_canvas_bbox(s.bbox, cw, ch) if s.geometry == 'line' else list(ir_node['bbox']),
                'description': (f'Text-free raster {s.role} with integral glow' if ir_node['type']=='image'
                                else f'Native {s.role} ({s.geometry})'),
            })
            ir_nodes.append(ir_node)
            z_seq += 1

            sub_members = [s.id]
            for ck, cid in children.get(s.id, []):
                child_ref = _emit_subtree(ck, cid)
                if child_ref:
                    sub_members.append(child_ref)
            if (s.id in measured.get('source_panel_ids', ()) and host_of.get(s.id) is None
                    and len(sub_members) >= 3):
                # The surrounding border is an independent slide decoration.
                gid = _alloc_group_id(f'ui-{s.id}')
                ir_groups.append({'id': gid, 'member_ids': sub_members[1:]})
                return gid
            if len(sub_members) >= 2:
                gid = _alloc_group_id(f'grp-{s.id}')
                ir_groups.append({'id': gid, 'member_ids': sub_members})
                return gid
            return s.id

        if kind == 'asset':
            a = asset_by_id[obj_id]
            ev_id = f"ev-{a['id']}"
            if a.get('asset_kind') == 'vector_icon':
                vec = a['shape']
                vbb = _clamp_canvas_bbox(vec.bbox, cw, ch)
                ir_evidence.append({
                    'id': ev_id,
                    'kind': 'shape',
                    'bbox': vbb,
                    'description': 'Vectorized native monochrome icon',
                })
                node_id = str(vec.id)
                ir_nodes.append({
                    'id': node_id,
                    'type': 'shape',
                    'geometry': 'custom',
                    'bbox': vbb,
                    'z': z_seq,
                    'evidence_ids': [ev_id],
                    'fill': str(vec.fill).lstrip('#').upper(),
                    'custom_paths': [
                        p.model_dump(exclude_none=True) if hasattr(p, 'model_dump') else copy.deepcopy(p)
                        for p in (vec.custom_paths or [])
                    ],
                })
                z_seq += 1
                return node_id

            bp_va = bp_va_by_id.get(a['id'])
            raw_clip = a.get('clip_geometry') or (bp_va.photo_clip if (bp_va and bp_va.asset_kind == 'photo') else None)
            clip_geom = raw_clip if raw_clip in _VALID_IMAGE_CLIPS else None

            if clip_geom == 'ellipse':
                abb = _square_canvas_bbox(a['bbox'], cw, ch)
            else:
                abb = _clamp_canvas_bbox(a['bbox'], cw, ch)

            ir_evidence.append({
                'id': ev_id,
                'kind': 'image',
                'bbox': list(abb),
                'description': str(a.get('description') or a['asset_kind']),
            })
            asset_key = f"ast-{a['id']}"
            ir_assets.append({
                'id': asset_key,
                'path': a['path'],
                'purpose': 'module',
                'sha256': a['sha256'],
                'contains_evidence_ids': [],
                'description': str(a.get('description') or a['asset_kind']),
            })
            img_node: dict = {
                'id': a['id'],
                'type': 'image',
                'bbox': abb,
                'z': z_seq,
                'evidence_ids': [ev_id],
                'asset_id': asset_key,
            }
            if clip_geom is not None:
                img_node['clip_geometry'] = clip_geom
            if clip_geom != 'ellipse' and a.get('corner_radius_px') is not None:
                img_node['corner_radius_px'] = round(max(0.0, min(float(a['corner_radius_px']), min(abb[2], abb[3]) / 2.0)), 2)
            if isinstance(a.get('crop'), list) and len(a['crop']) == 4:
                img_node['crop'] = [float(v) for v in a['crop']]
            ir_nodes.append(img_node)
            z_seq += 1

            # Emit any photo-hosted overlay shapes, icons, and texts immediately at contiguous `z > photo.z`
            if a['id'] in photo_ids and children.get(a['id']):
                photo_members = [a['id']]
                for ck, cid in children.get(a['id'], []):
                    child_ref = _emit_subtree(ck, cid)
                    if child_ref:
                        photo_members.append(child_ref)
                if len(photo_members) >= 2:
                    gid = _alloc_group_id(f"grp-photo-{a['id']}")
                    ir_groups.append({'id': gid, 'member_ids': photo_members})
                    return gid
            return a['id']

        tn = text_by_id[obj_id]
        ev_id = f"ev-{tn['id']}"
        t_text = str(tn['text'])
        ev_text = str(tn.get('source_text') or t_text)
        tbb = _clamp_canvas_bbox(tn['bbox'], cw, ch)
        ev_bb = _clamp_canvas_bbox(tn.get('source_text_bbox') or tbb, cw, ch)
        ir_evidence.append({
            'id': ev_id,
            'kind': 'text',
            'bbox': ev_bb,
            'text': ev_text,
        })
        font_spec = {
            'latin': str(tn['font']['latin']),
            'ea': str(tn['font']['ea']),
            'size_pt': round(max(1.0, min(400.0, float(tn['font']['size_pt']))), 1),
        }
        t_color = str(tn['color']).lstrip('#').upper()
        t_bold = bool(tn.get('bold', False))
        t_align = tn.get('align', 'left') if tn.get('align') in ('left', 'center', 'right') else 'left'

        t_node: dict = {
            'id': tn['id'],
            'type': 'text',
            'bbox': tbb,
            'z': z_seq,
            'evidence_ids': [ev_id],
            'text': t_text,
            'font': font_spec,
            'bold': t_bold,
            'color': t_color,
            'align': t_align,
            'wrap': bool(tn.get('wrap', False)),
            'insets': [max(0.0, float(v)) for v in (tn.get('insets') or [0.0, 0.0, 0.0, 0.0])[:4]],
            'vertical_anchor': tn.get('vertical_anchor') if tn.get('vertical_anchor') in ('top', 'middle', 'bottom') else 'top',
        }
        if ev_text != t_text:
            t_node['text_override_reason'] = str(tn.get('text_override_reason') or 'ocr_text_normalization')
        if tn.get('source_text_bbox'):
            t_node['source_text_bbox'] = ev_bb

        is_multiline = '\n' in t_text
        raw_paras = tn.get('paragraphs')
        paragraph_runs = tn.get('paragraph_runs') or (measured.get('text_styles', {}).get(tn['id'], {}).get('paragraph_runs'))
        if paragraph_runs and not is_multiline:
            raw_paras = [{'text': t_text, 'font': font_spec, 'bold': t_bold,
                          'color': t_color, 'align': t_align, 'runs': paragraph_runs}]

        if raw_paras or is_multiline:
            # Multi-line contract (`ir.mjs:61-91`): NEVER emit top-level `runs` alongside `paragraphs`;
            # put `runs` and `line_spacing_pt` inside each `paragraphs[i]` item!
            default_lsp = round(float(tn.get('line_spacing_pt') or (font_spec['size_pt'] * 1.35)), 1)
            lines_split = t_text.split('\n')
            built_paras: list[dict] = []

            if isinstance(raw_paras, list) and len(raw_paras) == len(lines_split) and all(
                isinstance(p, dict) and p.get('text') and '\n' not in str(p.get('text')) for p in raw_paras
            ):
                for p_raw, line_s in zip(raw_paras, lines_split):
                    p_clean: dict = {k: copy.deepcopy(v) for k, v in p_raw.items() if k in _VALID_PARAGRAPH_KEYS and v is not None}
                    p_clean['text'] = line_s
                    p_clean['font'] = {
                        'latin': str((p_clean.get('font') or font_spec)['latin']),
                        'ea': str((p_clean.get('font') or font_spec)['ea']),
                        'size_pt': round(max(1.0, min(400.0, float((p_clean.get('font') or font_spec)['size_pt']))), 1),
                    }
                    p_clean['bold'] = bool(p_clean.get('bold', t_bold))
                    p_clean['color'] = str(p_clean.get('color') or t_color).lstrip('#').upper()
                    if p_clean.get('align') not in ('left', 'center', 'right'):
                        p_clean['align'] = t_align
                    p_clean['line_spacing_pt'] = round(max(1.0, float(p_clean.get('line_spacing_pt') or default_lsp)), 1)
                    if 'runs' in p_clean:
                        norm_r = _normalize_paragraph_runs(p_clean.get('runs'), line_s, p_clean['bold'])
                        if norm_r:
                            p_clean['runs'] = norm_r
                        else:
                            p_clean.pop('runs', None)
                    built_paras.append(p_clean)
            elif all(len(ls) > 0 for ls in lines_split):
                for line_s in lines_split:
                    built_paras.append({
                        'text': line_s,
                        'font': dict(font_spec),
                        'bold': t_bold,
                        'color': t_color,
                        'align': t_align,
                        'line_spacing_pt': default_lsp,
                    })

            if built_paras and '\n'.join(p['text'] for p in built_paras) == t_text:
                t_node['paragraphs'] = built_paras
            if tn.get('line_spacing_pt'):
                t_node['line_spacing_pt'] = round(max(1.0, float(tn['line_spacing_pt'])), 1)
        else:
            # Single-line contract: emit BOTH `runs` AND `line_spacing_pt` independently (no `elif` exclusion!)
            if tn.get('runs') and isinstance(tn['runs'], list):
                valid_runs = [
                    {
                        'text': str(r['text']),
                        'color': str(r.get('color') or t_color).lstrip('#').upper(),
                        'bold': bool(r.get('bold', t_bold)),
                    }
                    for r in tn['runs']
                    if isinstance(r, dict) and r.get('text') and '\n' not in str(r['text'])
                ]
                if valid_runs and ''.join(r['text'] for r in valid_runs) == t_text:
                    t_node['runs'] = valid_runs
            if tn.get('line_spacing_pt'):
                t_node['line_spacing_pt'] = round(max(1.0, float(tn['line_spacing_pt'])), 1)

        if (tn.get('character_spacing_pt') is not None
                and not t_node.get('runs') and not t_node.get('paragraphs')
                and '\n' not in t_node['text']):
            t_node['character_spacing_pt'] = tn['character_spacing_pt']
        for paragraph in t_node.get('paragraphs', []):
            if paragraph.get('bullet'):
                prefix = re.match(r'^\s*(?:(?:[\u25aa\u2022\u25cf\u25c6]\s*)|(?:-\s+))+', paragraph.get('text', ''))
                if prefix and paragraph['text'][prefix.end():].strip():
                    count = prefix.end()
                    paragraph['text'] = paragraph['text'][count:]
                    for run in paragraph.get('runs', []):
                        removed = min(count, len(run.get('text', '')))
                        run['text'] = run.get('text', '')[removed:]
                        count -= removed
                    if 'runs' in paragraph:
                        paragraph['runs'] = [r for r in paragraph['runs'] if r.get('text')]
                        if not paragraph['runs']:
                            paragraph.pop('runs')
        if t_node.get('paragraphs'):
            t_node['text'] = '\n'.join(p['text'] for p in t_node['paragraphs'])
        if ev_text != t_node['text'] and not t_node.get('text_override_reason'):
            t_node['text_override_reason'] = str(tn.get('text_override_reason') or 'native_bullet_prefix_strip')
        ir_nodes.append(t_node)
        z_seq += 1
        return tn['id']

    for tk, tid in children.get(None, []):
        _emit_subtree(tk, tid)

    _order_visible_text(ir_nodes, ir_groups, assets_list)
    for new_z, node_item in enumerate(ir_nodes, 1):
        node_item['z'] = new_z

    # Defensive contiguity & single-membership check matching `scripts/ir.mjs:332-346`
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
    bg_color = str(bg_result.get('color') or 'FFFFFF').lstrip('#').upper()
    ir = {
        'schema_version': '0.1',
        'source_image': staged_source.name,
        'source_sha256': source_sha256,
        'canvas': {
            'source_px': [cw, ch],
            'target_px': [int(target_size[0]), int(target_size[1])],
        },
        'background': {
            'color': bg_color,
            **({'asset_id': bg_result['asset_id']} if bg_result.get('asset_id') else {}),
        },
        'review_status': 'source_checked',
        'review_notes': [f'{Path(source_path).name} native_synthesis reconstruction'],
        'nodes': ir_nodes,
        'evidence': ir_evidence,
        'assets': ir_assets,
        'groups': verified_groups,
        'unresolved_evidence_ids': [],
    }
    for sid,record in measured.get('decorations', {}).items():
        if record.get('diagnostic') and sid in shape_by_id:
            ir['review_notes'].append(f"{sid}: {record['diagnostic']}")
        if record.get('card_rgba') is not None and any(n['id']==sid and n['type']=='image' for n in ir_nodes):
            ir['review_notes'].append(f"{sid}: raster card with integral glow; native text retained")
    from .data_graphics import promote_data_graphics
    promote_data_graphics(ir, bp, layout_data, ocr_lines, staged_source, promotion_report)
    for node in ir['nodes']:
        calibrated = measured.get('_calibrated_tables', {}).get(node['id'])
        if node.get('type') != 'table' or calibrated is None:
            continue
        if (node.get('rows'), len(node.get('column_tracks', ())), len(node.get('row_heights', ()))) == (
            calibrated.get('rows'), len(calibrated.get('column_tracks', ())), len(calibrated.get('row_heights', ()))
        ):
            for field in ('bbox', 'column_tracks', 'row_heights', 'cell_styles'):
                if field in calibrated:
                    node[field] = copy.deepcopy(calibrated[field])
    ir_path = out_root / 'slideir.json'
    write(ir_path, ir)
    return ir, ir_path
