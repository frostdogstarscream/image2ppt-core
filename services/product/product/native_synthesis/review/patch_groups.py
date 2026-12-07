"""Phase 5A deterministic regional quality gate & Phase 5C atomic disjoint PatchGroup rollback."""

from __future__ import annotations
from ..core.suppression import resolve_effective_suppressed_text_ids
from . import gate_checks as _helpers_gate_checks

from ..core.lineage import EntityLineage

from ..core.state import normalize_asset_bundle

import math

from pathlib import Path

from ...parallel_office import _node_bleed_margin_px

from ..contracts import AssetBundle, CropRefinementPatch, NativeSlideBlueprint, RefinementPatch

import json  # noqa: E402

from .. import regional_gate as _legacy_ns

def _unpack_state(state: dict) -> tuple[dict, AssetBundle, dict | None, dict | None, Path | None]:
    measured = state['measured'] if 'measured' in state and isinstance(state['measured'], dict) else state
    bundle = normalize_asset_bundle(state.get('asset_bundle') or state.get('extracted_assets'), measured)
    bg_result = state.get('bg_result')
    ir = state.get('ir')
    bundle.suppressed_text_ids = sorted(resolve_effective_suppressed_text_ids(measured, bundle, ir))
    wdir = Path(state['work_dir']) if state.get('work_dir') is not None else None
    return measured, bundle, bg_result, ir, wdir

def _collect_object_inventory(measured: dict, bundle: AssetBundle) -> dict[str, dict]:
    bp: NativeSlideBlueprint = measured['blueprint']
    styles: dict[str, dict] = measured.get('shape_styles') or {}
    sup_s = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
    sup_t = resolve_effective_suppressed_text_ids(measured, bundle)
    inv: dict[str, dict] = {}

    for s in bp.shapes:
        st = styles.get(s.id) or {}
        inv[s.id] = {
            'kind': 'shape',
            'bbox': list(s.bbox),
            'suppressed': s.id in sup_s,
            'sig': (
                s.role,
                s.geometry,
                tuple(round(float(x), 1) for x in s.bbox),
                st.get('fill'),
                round(float(st.get('fill_opacity', 1.0)), 3) if st.get('fill_opacity') is not None else 1.0,
                json.dumps(st.get('fill_gradient'), sort_keys=True) if st.get('fill_gradient') else '',
                json.dumps(st.get('line'), sort_keys=True) if st.get('line') else '',
                json.dumps(st.get('shadow'), sort_keys=True),
                (measured.get('decorations', {}).get(s.id) or {}).get('digest'),
                st.get('corner_radius_px'),
                st.get('adj_px'),
                s.id in bundle.suppressed_shape_ids,
                s.id in bundle.preserved_shell_shape_ids,
            ),
            'node_hint': {'line': st.get('line'), 'shadow': st.get('shadow')},
        }
    for d in bundle.discovered_dividers:
        inv[d.id] = {
            'kind': 'divider',
            'bbox': list(d.bbox),
            'suppressed': d.id in sup_s,
            'sig': ('divider', tuple(round(float(x), 1) for x in d.bbox), d.stroke_color),
            'node_hint': {},
        }
    for tn in (measured.get('text_nodes') or []):
        tid = str(tn['id'])
        inv[tid] = {
            'kind': 'text',
            'bbox': list(tn['bbox']),
            'suppressed': tid in sup_t,
            'text': str(tn.get('text') or ''),
            'override_reason': tn.get('text_override_reason'),
            'sig': (
                tuple(round(float(x), 1) for x in tn['bbox']),
                str(tn.get('text') or ''),
                str(tn.get('color') or ''),
                round(float((tn.get('font') or {}).get('size_pt', 14.0)), 1),
                tn.get('align'),
                bool(tn.get('bold', False)),
                tid in sup_t,
            ),
            'node_hint': {},
        }
    bundle_by_id = {str(a['id']): a for a in bundle.assets if isinstance(a, dict) and 'id' in a}
    for va in bp.visual_assets:
        a_rec = bundle_by_id.get(va.id)
        bb = list(a_rec['bbox']) if a_rec and a_rec.get('bbox') else list(va.bbox)
        inv[va.id] = {
            'kind': 'asset',
            'bbox': bb,
            'suppressed': a_rec is None,
            'sig': (
                va.asset_kind,
                tuple(round(float(x), 1) for x in bb),
                (a_rec or {}).get('sha256'),
                (a_rec or {}).get('asset_kind'),
                a_rec is None,
            ),
            'node_hint': {},
        }
    for aid, a_rec in bundle_by_id.items():
        if aid not in inv and a_rec.get('bbox'):
            inv[aid] = {
                'kind': 'asset',
                'bbox': list(a_rec['bbox']),
                'suppressed': False,
                'sig': (
                    a_rec.get('asset_kind'),
                    tuple(round(float(x), 1) for x in a_rec['bbox']),
                    a_rec.get('sha256'),
                ),
                'node_hint': {},
            }
    return inv

def build_disjoint_patch_groups(
    pass1_state: dict,
    pass2_state: dict,
    image_size: tuple[int, int],
    patch: CropRefinementPatch | RefinementPatch | None = None,
) -> list[dict]:
    """Give each changed source object its own verification window. Replacement layers share a decision."""
    w, h = int(image_size[0]), int(image_size[1])
    m1, b1, _, _, _ = _unpack_state(pass1_state)
    m2, b2, _, _, _ = _unpack_state(pass2_state)

    inv1 = _collect_object_inventory(m1, b1)
    inv2 = _collect_object_inventory(m2, b2)

    explicit_ids: set[str] = set()
    if patch is not None:
        explicit_ids.update(sp.id for sp in (patch.shape_patches or []))
        explicit_ids.update(tp.id for tp in (patch.text_patches or []))
        explicit_ids.update(s.id for s in (patch.added_shapes or []))
        explicit_ids.update(t.id for t in (patch.added_texts or []))
        explicit_ids.update(patch.dropped_ids or [])
        if isinstance(patch, CropRefinementPatch):
            explicit_ids.update(ap.id for ap in (patch.asset_patches or []))
            explicit_ids.update(aa.id for aa in (patch.added_assets or []))
    pack = m1.get('anchor_pack') or m2.get('anchor_pack')
    ocr = {line.id: line.text for line in pack.ocr_lines} if pack is not None else {}
    verified_text = {}
    for tb in m2['blueprint'].text_blocks:
        if tb.ocr_ids and all(oid in ocr for oid in tb.ocr_ids):
            verified_text[tb.id] = _helpers_gate_checks._norm_text(''.join(ocr[oid] for oid in tb.ocr_ids))

    src_bbs_1 = m1.get('source_bboxes') or {}
    src_bbs_2 = m2.get('source_bboxes') or {}

    changed_items: list[tuple[str, tuple[int, int, int, int], bool]] = []
    for oid in sorted(set(inv1) | set(inv2)):
        r1 = inv1.get(oid)
        r2 = inv2.get(oid)
        if r1 is not None and r2 is not None and r1['sig'] == r2['sig'] and oid not in explicit_ids:
            continue
        boxes: list[list[float]] = []
        hint = {}
        if r1 is not None and r1.get('bbox'):
            boxes.append(r1['bbox'])
            hint = r1.get('node_hint') or hint
        if r2 is not None and r2.get('bbox'):
            boxes.append(r2['bbox'])
            hint = r2.get('node_hint') or hint
        if oid in src_bbs_1:
            boxes.append(list(src_bbs_1[oid]))
        if oid in src_bbs_2:
            boxes.append(list(src_bbs_2[oid]))
        if not boxes:
            continue
        pad = min(24, max(12, _node_bleed_margin_px(hint) + 8))
        wx0 = max(0, min(int(math.floor(b[0])) - pad for b in boxes))
        wy0 = max(0, min(int(math.floor(b[1])) - pad for b in boxes))
        wx1 = min(w, max(int(math.ceil(b[0] + b[2])) + pad for b in boxes))
        wy1 = min(h, max(int(math.ceil(b[1] + b[3])) + pad for b in boxes))
        if wx1 <= wx0 or wy1 <= wy0:
            continue

        expected = verified_text.get(oid)
        is_tfix = bool(expected and r2 and r2['kind'] == 'text'
                       and _helpers_gate_checks._norm_text(r2.get('text', '')) == expected
                       and (r1 is None or _helpers_gate_checks._norm_text(r1.get('text', '')) != expected))
        changed_items.append((oid, (wx0, wy0, wx1, wy1), is_tfix))

    if not changed_items:
        return []

    # Padding is for measuring antialiasing and shadows. Its intersection with a
    # neighbour is not evidence that the two changes must be accepted together.
    # A generated raster/vector replacement, however, must follow its original.
    owners = {oid: oid for oid, _, _ in changed_items}

    def root(oid):
        while owners[oid] != oid:
            owners[oid] = owners[owners[oid]]
            oid = owners[oid]
        return oid

    lineage = EntityLineage()
    for measured in (m1, m2):
        registry = measured.get('lineage') or EntityLineage()
        lineage.sources.update(registry.sources)
        lineage.kinds.update(registry.kinds)
    for oid in owners:
        native_id = lineage.source_for(oid)
        if native_id in owners:
            owners[root(oid)] = root(native_id)
        for measured in (m1, m2):
            parent = (measured.get('parent_of') or {}).get(oid) or (measured.get('host_of') or {}).get(oid)
            if parent in owners and ((parent in inv1) != (parent in inv2)):
                owners[root(oid)] = root(parent)

    grouped = {}
    for oid, window, text_fix in changed_items:
        owner = root(oid)
        group = grouped.setdefault(owner, {'window': window, 'object_ids': [], 'has_verified_text_fix': False})
        left, top, right, bottom = group['window']
        x0, y0, x1, y1 = window
        group['window'] = (min(left, x0), min(top, y0), max(right, x1), max(bottom, y1))
        group['object_ids'].append(oid)
        group['has_verified_text_fix'] |= text_fix

    out_groups = []
    for seq, group in enumerate(sorted(grouped.values(), key=lambda g: (g['window'][1], g['window'][0])), 1):
        x0, y0, x1, y1 = group['window']
        out_groups.append({**group, 'group_id': f'pg-{seq:02d}',
                           'bbox': [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]})
    return out_groups

__all__ = [name for name in globals() if not name.startswith("__") and name != "_legacy_ns"]
