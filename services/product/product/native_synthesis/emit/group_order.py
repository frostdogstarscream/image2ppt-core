"""Stage 6 SlideIR 0.1 DAG-topological emitter synchronized with `scripts/ir.mjs` & `scripts/pptx_xml.py`."""

from __future__ import annotations
from ..core.suppression import _is_text_in_asset_cavity

from ..core.geometry import clamp_canvas_bbox as _clamp_canvas_bbox

from ..core.geometry import square_canvas_bbox as _square_canvas_bbox

from ..core.geometry import inter_area as _inter_area

from ..core.geometry import center_in as _center_in

import copy

import re

import os

import hashlib

import numpy as np

from PIL import Image

from pathlib import Path

import shutil

from tempfile import NamedTemporaryFile

from ...materialize import digest, write

from ..contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint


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


def _resolve_staged_source_name(source_path, source_sha256, out_root=None):
    source = Path(source_path)
    if out_root is None:
        return source.name
    for name in (source.name, f'source-{source_sha256[:12]}{source.suffix}', f'source-{source_sha256}{source.suffix}'):
        candidate = Path(out_root) / name
        if not os.path.lexists(candidate) or (candidate.is_file() and digest(candidate) == source_sha256):
            return name
    raise ValueError('Staged source image filename conflict in output directory')


def _stage_source(source: Path, expected_sha: str, directory: Path) -> Path:
    """Keep earlier IRs' source references intact when two inputs share a filename."""
    preferred = directory / source.name
    if not source.is_file():
        source = preferred
    if digest(source) != expected_sha:
        raise ValueError('source image does not match its declared SHA-256')
    candidate = directory / _resolve_staged_source_name(source, expected_sha, directory)
    if candidate.is_file() and digest(candidate) == expected_sha:
        return candidate
    with NamedTemporaryFile(dir=directory, prefix='.source-', delete=False) as handle:
        staged = Path(handle.name)
    try:
        shutil.copyfile(source, staged)
        if digest(staged) != expected_sha:
            raise ValueError('source image changed while copying')
        # A concurrent publisher may claim the basename before our atomic publish.
        for _ in range(3):
            try:
                # Publish complete bytes atomically without replacing an older binding.
                if os.name == 'nt':
                    staged.rename(candidate)
                else:
                    os.link(staged, candidate)
                return candidate
            except FileExistsError:
                if candidate.is_file() and digest(candidate) == expected_sha:
                    return candidate
                candidate = directory / _resolve_staged_source_name(source, expected_sha, directory)
        raise ValueError('bundled source already exists with a different SHA-256')
    finally:
        staged.unlink(missing_ok=True)




__all__ = [name for name in globals() if not name.startswith("__")]
