"""Stage 6 SlideIR 0.1 DAG-topological emitter synchronized with `scripts/ir.mjs` & `scripts/pptx_xml.py`."""
from __future__ import annotations
from ..core.suppression import _is_text_in_asset_cavity
from .ir_normalize import normalize_ir_groups
from .resource_staging import encode_card_resource, stage_card_bytes
import product.native_synthesis.emit.group_order as _helpers_group_order
from ..core.geometry import clamp_canvas_bbox as _clamp_canvas_bbox
from ..core.geometry import square_canvas_bbox as _square_canvas_bbox
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import center_in as _center_in
from ..core.units import snap_half_pt
import math
import copy
import hashlib
import re
import numpy as np
from pathlib import Path
from ...materialize import digest, write
from ..contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint
_VALID_IMAGE_CLIPS = frozenset({'rect', 'roundRect', 'ellipse'})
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
def serialize_font(font):
    """Snap down when nearest-half rounding would exceed the measured ceiling."""
    size = max(1., min(400., float(font['size_pt'])))
    ceiling = math.floor(size * 2) / 2
    return {'latin': str(font['latin']), 'ea': str(font['ea']),
            'size_pt': snap_half_pt(size, floor=1., ceiling=ceiling)}


def serialize_ir_nodes(normalized, bg_result, out_root=None, cw=None, ch=None):
    """Four positional arguments build in memory. A supplied output root also stages cards."""
    if ch is None:
        out_root, cw, ch = None, out_root, cw
    elif cw is None:
        out_root, cw = None, out_root
    if cw is None or ch is None:
        raise TypeError('serialize_ir_nodes requires both cw and ch')
    measured = normalized['measured']
    bp = normalized['bp']
    assets_list = normalized['assets_list']
    shells = normalized['shells']
    local_shape_styles = normalized['local_shape_styles']
    shape_by_id = normalized['shape_by_id']
    text_by_id = normalized['text_by_id']
    asset_by_id = normalized['asset_by_id']
    bp_va_by_id = normalized['bp_va_by_id']
    photo_ids = normalized['photo_ids']
    host_of = normalized['host_of']
    children = normalized['children']
    ir_nodes: list[dict] = []
    ir_evidence: list[dict] = []
    ir_assets: list[dict] = []
    ir_groups: list[dict] = []
    _serialize_background_asset(bg_result, ir_evidence, cw, ch, ir_assets)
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
            ir_node = _helpers_group_order._shape_to_ir_node(s, st, z_seq, f'ev-{s.id}', (cw, ch))
            record = measured.get('decorations', {}).get(s.id, {})
            rgba = record.get('card_rgba')
            if rgba is not None:
                alpha = rgba[:, :, 3]
                if (
                    min(alpha.shape) >= 14
                    and np.mean(alpha < 8) < 0.88
                    and np.any(alpha == 255)
                    and (alpha >= 200).sum() / max(1, (alpha > 0).sum()) >= 0.35
                ):
                    relative_path, payload = encode_card_resource(rgba)
                    png_sha = hashlib.sha256(payload).hexdigest()
                    if out_root is not None:
                        stage_card_bytes(Path(out_root) / relative_path, payload, png_sha)
                    ir_assets.append(
                        {
                            'id': f'ast-card-{s.id}',
                            'path': relative_path,
                            'purpose': 'module',
                            'sha256': png_sha,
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
        font_spec = serialize_font(tn['font'])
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
        _serialize_text_paragraphs(
            raw_paras, is_multiline, tn, font_spec, t_text, t_bold, t_color, t_align, t_node,
        )
        if t_node.get('paragraphs'):
            t_node['text'] = '\n'.join(p['text'] for p in t_node['paragraphs'])
        if ev_text != t_node['text'] and not t_node.get('text_override_reason'):
            t_node['text_override_reason'] = str(tn.get('text_override_reason') or 'native_bullet_prefix_strip')
        ir_nodes.append(t_node)
        z_seq += 1
        return tn['id']
    for tk, tid in children.get(None, []):
        _emit_subtree(tk, tid)
    _helpers_group_order._order_visible_text(ir_nodes, ir_groups, assets_list)
    for new_z, node_item in enumerate(ir_nodes, 1):
        node_item['z'] = new_z
    verified_groups = normalize_ir_groups(ir_nodes, ir_groups)
    return ir_nodes, ir_evidence, ir_assets, verified_groups




def _serialize_background_asset(bg_result, ir_evidence, cw, ch, ir_assets):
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


def _serialize_text_paragraphs(
    raw_paras, is_multiline, tn, font_spec, t_text, t_bold, t_color, t_align, t_node,
):
    if raw_paras or is_multiline:
        default_lsp = round(float(tn.get('line_spacing_pt') or (font_spec['size_pt'] * 1.35)), 1)
        lines_split = t_text.split('\n')
        built_paras: list[dict] = []
        if isinstance(raw_paras, list) and len(raw_paras) == len(lines_split) and all(
            isinstance(p, dict) and p.get('text') and '\n' not in str(p.get('text')) for p in raw_paras
        ):
            for p_raw, line_s in zip(raw_paras, lines_split):
                p_clean: dict = {k: copy.deepcopy(v) for k, v in p_raw.items() if k in _VALID_PARAGRAPH_KEYS and v is not None}
                p_clean['text'] = line_s
                p_clean['font'] = serialize_font(p_clean.get('font') or font_spec)
                p_clean['bold'] = bool(p_clean.get('bold', t_bold))
                p_clean['color'] = str(p_clean.get('color') or t_color).lstrip('#').upper()
                if p_clean.get('align') not in ('left', 'center', 'right'):
                    p_clean['align'] = t_align
                p_clean['line_spacing_pt'] = round(max(1.0, float(p_clean.get('line_spacing_pt') or default_lsp)), 1)
                if 'runs' in p_clean:
                    norm_r = _helpers_group_order._normalize_paragraph_runs(p_clean.get('runs'), line_s, p_clean['bold'])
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
            prefix = re.match(r'^\s*(?:(?:[\u25aa\u2022\u25cf\u25c6]\s*)|(?:-\s+))+', paragraph.get('text', '')) or re.match(r'^\u2009+', paragraph.get('text', ''))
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

__all__ = [name for name in globals() if not name.startswith('__')]
