"""Recover display text backings from measured source colors."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..contracts import NativeShapeSpec
from ..core.color_lab import parse_hex as _parse_hex
from ..core.geometry import center_in as _center_in
from ..core.geometry import inter_area as _inter
import cv2
import numpy as np
import re
from .surface_sampling import _sample_shape_style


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
