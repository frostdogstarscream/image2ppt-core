"""Phase 5A deterministic regional quality gate & Phase 5C atomic disjoint PatchGroup rollback."""

from __future__ import annotations
from ..assets.widget_solid_core import duplicate_badge_icons
from ..core.color_lab import rgb_to_lab
from ..emit.data_graphics import normalized_label, text_ownership
from .gate_checks import _native_layout_conflicts
from .gate_checks import _office_card_overflows
from ..core.suppression import resolve_effective_suppressed_text_ids
import product.native_synthesis.review.gate_checks as _helpers_gate_checks
import product.native_synthesis.review.patch_groups as _helpers_patch_groups
from ..core.lineage import EntityLineage

from ..core.geometry import inter_area as _inter_area

from ..core.geometry import clip_xywh as _clip_xywh

from ..core.state import _clone_asset_record

from ..core.state import clone_measured_state

import copy

import math

from pathlib import Path

import cv2

import numpy as np

from PIL import Image

from ...scorecard import inspect_pptx


from ..contracts import AssetBundle, CropRefinementPatch, NativeSlideBlueprint, RefinementPatch, contains_pictograph



def _merge_accepted_groups_into_state(
    pass1_state: dict,
    pass2_state: dict,
    accepted_ids: set[str],
    accepted_windows: list[tuple[int, int, int, int]],
) -> dict:
    """Atomically merge ONLY `accepted_ids` from `pass2_state` onto immutable `pass1_state`,
    reverting all rejected groups cleanly to `pass1_state`."""
    m1_orig, b1_orig, bg1, ir1_orig, wdir = _helpers_patch_groups._unpack_state(pass1_state)
    m2_orig, b2_orig, bg2, ir2_orig, wdir2 = _helpers_patch_groups._unpack_state(pass2_state)
    eff_wdir = wdir2 or wdir

    m_merged = clone_measured_state(m1_orig)
    bp1: NativeSlideBlueprint = m_merged['blueprint']
    bp2: NativeSlideBlueprint = m2_orig['blueprint']

    # 1. Merge shapes (`blueprint.shapes` + `shape_styles` + `parent_of` + `host_of`)
    s2_by_id = {s.id: s for s in bp2.shapes}
    new_shapes = []
    seen_sids: set[str] = set()
    new_tbs, seen_tids = _merge_shape_and_text_specs(
        bp1, accepted_ids, s2_by_id, new_shapes, seen_sids, m2_orig, m_merged, bp2, accepted_windows,
    )
    for t2 in bp2.text_blocks:
        if t2.id in accepted_ids and t2.id not in seen_tids:
            new_tbs.append(t2.model_copy(deep=True))
            seen_tids.add(t2.id)
    bp1.text_blocks = new_tbs

    tn2_by_id = {str(t['id']): t for t in (m2_orig.get('text_nodes') or [])}
    new_tns: list[dict] = []
    seen_tn_ids: set[str] = set()
    for tn1 in (m_merged.get('text_nodes') or []):
        tid = str(tn1['id'])
        if tid in accepted_ids:
            if tid in tn2_by_id:
                new_tns.append(copy.deepcopy(tn2_by_id[tid]))
                seen_tn_ids.add(tid)
        else:
            new_tns.append(copy.deepcopy(tn1))
            seen_tn_ids.add(tid)
    for tn2 in (m2_orig.get('text_nodes') or []):
        tid = str(tn2['id'])
        if tid in accepted_ids and tid not in seen_tn_ids:
            new_tns.append(copy.deepcopy(tn2))
            seen_tn_ids.add(tid)
    m_merged['text_nodes'] = new_tns

    # 3. Merge visual_assets & AssetBundle (keeping Pass-1 asset paths for rejected groups!)
    va2_by_id = {a.id: a for a in bp2.visual_assets}
    new_vas = []
    seen_vids: set[str] = set()
    for v1 in bp1.visual_assets:
        if v1.id in accepted_ids:
            if v1.id in va2_by_id:
                new_vas.append(va2_by_id[v1.id].model_copy(deep=True))
                seen_vids.add(v1.id)
        else:
            new_vas.append(v1.model_copy(deep=True))
            seen_vids.add(v1.id)
    for v2 in bp2.visual_assets:
        if v2.id in accepted_ids and v2.id not in seen_vids:
            new_vas.append(v2.model_copy(deep=True))
            seen_vids.add(v2.id)
    bp1.visual_assets = new_vas

    a2_by_id = {str(a['id']): a for a in b2_orig.assets if isinstance(a, dict) and 'id' in a}
    merged_assets: list[dict] = []
    seen_aids: set[str] = set()
    for a1 in b1_orig.assets:
        aid = str(a1['id'])
        if aid in accepted_ids:
            if aid in a2_by_id:
                merged_assets.append(_clone_asset_record(a2_by_id[aid]))
                seen_aids.add(aid)
        else:
            merged_assets.append(_clone_asset_record(a1))
            seen_aids.add(aid)
    for a2 in b2_orig.assets:
        aid = str(a2['id'])
        if aid in accepted_ids and aid not in seen_aids:
            merged_assets.append(_clone_asset_record(a2))
            seen_aids.add(aid)


    duplicates = duplicate_badge_icons(merged_assets, bp1, preferred=accepted_ids)
    merged_assets = [a for a in merged_assets if a['id'] not in duplicates]
    bp1.visual_assets = [a for a in bp1.visual_assets if a.id not in duplicates]
    sup_s_merged = [
        sid for sid in b1_orig.suppressed_shape_ids if sid not in accepted_ids
    ] + [
        sid for sid in b2_orig.suppressed_shape_ids if sid in accepted_ids
    ]
    # Only undo suppression attributable to a replacement lost in this merge.
    # An accepted removal without a Pass-2 replacement is intentional (drop).
    lineage = m_merged.setdefault('lineage', EntityLineage())
    for state in (m1_orig, m2_orig):
        registry = state.get('lineage') or EntityLineage()
        for representation, source in registry.sources.items():
            lineage.record(source, representation, registry.kinds[representation])
    rejected_replacements = {
        aid for aid in a2_by_id if aid not in accepted_ids
        and lineage.source_for(aid) in accepted_ids
    }
    replacement_ids = {aid for aid in duplicates | rejected_replacements
                       if lineage.source_for(aid) != aid}
    surviving_ids = {a['id'] for a in merged_assets}
    restored_ids = lineage.released_sources(replacement_ids - surviving_ids, surviving_ids)
    restored_ids &= set(sup_s_merged)
    merged_shapes = {shape.id: shape for shape in bp1.shapes}
    restored_ids = {sid for sid in restored_ids if not any(
        sid in merged_shapes and asset.get('is_composite_widget') and _inter_area(merged_shapes[sid].bbox, asset['bbox']) > 0
        for asset in merged_assets)}
    sup_s_merged = [sid for sid in sup_s_merged if sid not in restored_ids]
    sup_t_merged = [
        tid for tid in sorted(resolve_effective_suppressed_text_ids(m1_orig, b1_orig, ir1_orig)) if tid not in accepted_ids
    ] + [
        tid for tid in sorted(resolve_effective_suppressed_text_ids(m2_orig, b2_orig, ir2_orig)) if tid in accepted_ids
    ]
    divs_merged = [
        d.model_copy(deep=True) for d in b1_orig.discovered_dividers if d.id not in accepted_ids
    ] + [
        d.model_copy(deep=True) for d in b2_orig.discovered_dividers if d.id in accepted_ids
    ]

    # Update parent_of & host_of for accepted objects
    active_all_ids = seen_sids | seen_tids | seen_vids | {d.id for d in divs_merged} | {a['id'] for a in merged_assets}
    p2_map = m2_orig.get('parent_of') or {}
    h2_map = m2_orig.get('host_of') or {}
    for oid in accepted_ids:
        if oid in active_all_ids:
            if oid in p2_map and p2_map[oid] in (seen_sids | seen_vids):
                m_merged.setdefault('parent_of', {})[oid] = p2_map[oid]
            else:
                m_merged.get('parent_of', {}).pop(oid, None)
            if 'host_of' in m2_orig:
                if oid in h2_map and h2_map[oid] in (seen_sids | seen_vids):
                    m_merged.setdefault('host_of', {})[oid] = h2_map[oid]
                else:
                    m_merged.get('host_of', {}).pop(oid, None)

    merged_bundle = AssetBundle(
        assets=merged_assets,
        preserved_shell_shape_ids=[s for s in b1_orig.preserved_shell_shape_ids if s not in accepted_ids]
        + [s for s in b2_orig.preserved_shell_shape_ids if s in accepted_ids]
        + [s for s in b1_orig.preserved_shell_shape_ids if s in restored_ids and s in accepted_ids
           and s not in b2_orig.preserved_shell_shape_ids],
        suppressed_shape_ids=list(dict.fromkeys(sup_s_merged)),
        suppressed_text_ids=list(dict.fromkeys(sup_t_merged)),
        discovered_dividers=divs_merged,
    )
    for oid in accepted_ids:
        if oid in (m2_orig.get('source_bboxes') or {}):
            m_merged.setdefault('source_bboxes', {})[oid] = list(m2_orig['source_bboxes'][oid])
        elif oid not in active_all_ids:
            m_merged.get('source_bboxes', {}).pop(oid, None)

    merged_bundle.suppressed_text_ids = sorted(resolve_effective_suppressed_text_ids(m_merged, merged_bundle))
    m_merged['suppressed_text_ids'] = list(merged_bundle.suppressed_text_ids)
    m_merged['preserved_shell_shape_ids'] = list(merged_bundle.preserved_shell_shape_ids)
    m_merged['_asset_bundle'] = merged_bundle
    m_merged['extracted_assets'] = merged_assets

    # 4. Regionally blend `bg-clean.png` when both pass1 and pass2 have cleanplate PNGs
    merged_bg = copy.deepcopy(bg1) if bg1 is not None else copy.deepcopy(bg2)
    if (
        eff_wdir is not None
        and bg1 is not None
        and bg2 is not None
        and bg1.get('asset_path')
        and bg2.get('asset_path')
        and bg1.get('sha256') != bg2.get('sha256')
        and accepted_windows
    ):
        p1_bg_file = eff_wdir / str(bg1['asset_path'])
        p2_bg_file = eff_wdir / str(bg2['asset_path'])
        if p1_bg_file.is_file() and p2_bg_file.is_file():
            arr1 = np.asarray(Image.open(p1_bg_file).convert('RGB')).copy()
            arr2 = np.asarray(Image.open(p2_bg_file).convert('RGB'))
            if arr1.shape == arr2.shape:
                for wx0, wy0, wx1, wy1 in accepted_windows:
                    arr1[wy0:wy1, wx0:wx1] = arr2[wy0:wy1, wx0:wx1]
                hybrid_rel = 'pass2_cand/bg-clean-merged.png'
                hybrid_file = eff_wdir / hybrid_rel
                hybrid_file.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr1).save(hybrid_file)
                from ...materialize import digest
                merged_bg = {
                    **bg2,
                    'asset_path': hybrid_rel,
                    'sha256': digest(hybrid_file),
                }

    return {
        'measured': m_merged,
        'asset_bundle': merged_bundle,
        'extracted_assets': merged_assets,
        'bg_result': merged_bg,
        'work_dir': eff_wdir,
    }

def verify_and_merge_patch_groups(
    src_rgb: np.ndarray,
    pass1_render_rgb: np.ndarray,
    pass2_render_rgb: np.ndarray,
    pass1_state: dict,
    pass2_state: dict,
    patch_groups: list[dict] | CropRefinementPatch | RefinementPatch | None = None,
    *,
    pass2_pptx_path: str | Path | None = None,
    pass1_pptx_path: str | Path | None = None,
    slide: int = 1,
) -> dict:
    """Phase 5C disjoint `PatchGroup` verification & atomic rollback to immutable `pass1_state`."""
    h, w = src_rgb.shape[:2]
    r1 = cv2.resize(pass1_render_rgb, (w, h), interpolation=cv2.INTER_AREA) if pass1_render_rgb.shape[:2] != (h, w) else pass1_render_rgb
    r2 = cv2.resize(pass2_render_rgb, (w, h), interpolation=cv2.INTER_AREA) if pass2_render_rgb.shape[:2] != (h, w) else pass2_render_rgb

    m1, b1, bg1, ir1, wdir1 = _helpers_patch_groups._unpack_state(pass1_state)
    m2, b2, bg2, ir2, wdir2 = _helpers_patch_groups._unpack_state(pass2_state)

    patch_hint: CropRefinementPatch | RefinementPatch | None = pass2_state.get('patch')
    if isinstance(patch_groups, (CropRefinementPatch, RefinementPatch)):
        patch_hint = patch_groups
        groups = _helpers_patch_groups.build_disjoint_patch_groups(pass1_state, pass2_state, (w, h), patch=patch_hint)
    elif isinstance(patch_groups, list):
        groups = copy.deepcopy(patch_groups)
    else:
        patch_hint = pass2_state.get('patch') if isinstance(pass2_state, dict) else None
        groups = _helpers_patch_groups.build_disjoint_patch_groups(pass1_state, pass2_state, (w, h), patch=patch_hint)

    if not groups:
        return {
            'accepted_groups': [],
            'rejected_groups': [],
            'all_accepted': False,
            'any_accepted': False,
            'any_rejected': False,
            'merged_state': {
                'measured': clone_measured_state(m1),
                'asset_bundle': b1,
                'extracted_assets': [_clone_asset_record(a) for a in b1.assets],
                'bg_result': copy.deepcopy(bg1),
                'work_dir': wdir1,
            },
            'patch_groups': [],
        }

    # Evaluate exploded_view violations on pass2 candidate
    ev2 = _helpers_gate_checks._inspect_ir_and_assets_exploded_view(ir2, m2['blueprint'], b2, wdir2 or wdir1)
    ev2.setdefault('occluded_text_count', 0)
    ev2.setdefault('occluded_text_names', [])
    sc2 = None
    pev1 = None
    pev2 = {}
    ev1 = _helpers_gate_checks._inspect_ir_and_assets_exploded_view(ir1, m1['blueprint'], b1, wdir1)
    pev1, sc2, pev2 = _inspect_candidate_office_objects(
        pass1_pptx_path, pass2_pptx_path, pev1, w, h, slide, src_rgb, ev1, sc2, pev2, ev2,
    )

    src_lab = rgb_to_lab(src_rgb)
    r1_lab = rgb_to_lab(r1)
    r2_lab = rgb_to_lab(r2)
    tn1_by_id = {str(t['id']): t for t in (m1.get('text_nodes') or [])}
    tn2_by_id = {str(t['id']): t for t in (m2.get('text_nodes') or [])}
    active1, owners1, _ = text_ownership(m1, ir1)
    # Promotion transfers a source label; a revised measurement cannot rewrite that source to match a bad field.
    source_texts = {**tn2_by_id, **tn1_by_id}
    if patch_hint is not None:
        for revision in patch_hint.text_patches or []:
            if (revision.id in tn2_by_id and getattr(revision, 'text', None) is not None
                    and normalized_label(revision.text) == normalized_label(tn2_by_id[revision.id].get('text', ''))):
                source_texts[revision.id] = tn2_by_id[revision.id]
    compiled_fields = None if pass2_pptx_path is None else (sc2 or {}).get('objects', [])
    active2, owners2, missing2 = text_ownership({'text_nodes': source_texts.values()}, ir2, compiled_fields)
    if ir2 is not None:
        for tid in owners1.keys() & active2.keys():
            if normalized_label(active2[tid].get('text', '')) != normalized_label(source_texts[tid].get('text', '')):
                missing2.add(tid)
    effective_suppressed2 = resolve_effective_suppressed_text_ids(m2, b2, ir2)
    missing2 -= effective_suppressed2
    layout1 = pass1_state.get('office_text_lines') or {}
    layout2 = pass2_state.get('office_text_lines') or {}
    source_rows = _helpers_gate_checks._source_text_rows(m1['blueprint'], m1.get('anchor_pack')) if layout1 and layout2 else {}
    layout_regressions = _helpers_gate_checks._office_text_regressions(active1, active2, layout1, layout2, source_rows)
    layout_regressions.update({tid: f'unmatched_ocr:{tid}' for tid in missing2})
    before_layout = _native_layout_conflicts(m1, ir1, layout1)
    after_layout = _native_layout_conflicts(m2, ir2, layout2)
    for pair in after_layout['text_on_text_overlap_pairs']:
        if pair not in before_layout['text_on_text_overlap_pairs']:
            for tid in pair:
                layout_regressions[tid] = 'text_on_text_overlap'
    before_frame_overflow = set(_native_layout_conflicts(m1, ir1, None)['severe_card_overflow_names'])
    frame_overflow_delta = (
        set(_native_layout_conflicts(m2, ir2, None)['severe_card_overflow_names'])
        - before_frame_overflow
    )
    frame_overflow_delta |= set(pev2.get('severe_card_overflow_names', ())) - (
        set(pev1.get('severe_card_overflow_names', ())) if pev1 is not None else before_frame_overflow
    )
    for tid in (set(after_layout['severe_card_overflow_names']) - set(before_layout['severe_card_overflow_names'])) | frame_overflow_delta:
        layout_regressions[tid] = 'severe_card_overflow'
    previous_spill = _office_card_overflows(m1, layout1, m1.get('anchor_pack'))
    for tid, spill in _office_card_overflows(m2, layout2, m2.get('anchor_pack')).items():
        if spill > previous_spill.get(tid, 0) + 1.0:
            layout_regressions[tid] = f'text_outside_card:{tid}({spill}px)'
    # A PNG and its native vector representation have the same source identity.
    # A newly recovered, unrelated picture must not compensate for a lost picture.
    def live_assets(ir, bundle):
        live = {str(rec['id']).removeprefix('svec-') for rec in bundle.assets if rec.get('id')}
        nodes = (ir or {}).get('nodes') or []
        live.update(n['id'][5:] for n in nodes if str(n.get('id', '')).startswith('svec-'))
        return live

    lost_assets = live_assets(ir1, b1) - live_assets(ir2, b2)
    active_shapes = {
        s.id
        for s in m2['blueprint'].shapes
        if s.id not in b2.suppressed_shape_ids and s.id not in b2.preserved_shell_shape_ids
    }
    lost_assets = {aid for aid in lost_assets if not (aid.startswith('va_solid_') and aid[9:] in active_shapes)}
    inventory1 = _helpers_patch_groups._collect_object_inventory(m1, b1)
    inventory2 = _helpers_patch_groups._collect_object_inventory(m2, b2)
    before_errors = np.abs(src_rgb.astype(np.float32) - r1).mean(axis=2)
    after_errors = np.abs(src_rgb.astype(np.float32) - r2).mean(axis=2)
    damaged_references = []
    for oid, old in inventory1.items():
        if old.get('suppressed'):
            continue
        box = (m1.get('source_bboxes') or {}).get(oid) or old['bbox']
        x, y, width, height = _clip_xywh(box, w, h)
        crop = np.s_[int(y):int(math.ceil(y + height)), int(x):int(math.ceil(x + width))]
        before = float(before_errors[crop].mean())
        if before <= 2.5 and float(after_errors[crop].mean()) > before + 2.5:
            damaged_references.append((oid, box))

    polarity_regressions = {}
    for tid, new_text in tn2_by_id.items():
        if tid in effective_suppressed2 or tid not in active2:
            continue
        old_text = tn1_by_id.get(tid) if tid in active1 else None
        src_box = new_text.get('source_text_bbox') or new_text.get('orig_bbox') or new_text['bbox']
        fg, bg, _, _ = _helpers_gate_checks._text_ink_region(src_lab, src_box)
        if abs(fg - bg) < 14.0:
            continue
        sign = 1.0 if fg > bg else -1.0
        minimum = min(18.0, abs(fg - bg) * 0.5)
        new_fg, new_bg, _, _ = _helpers_gate_checks._text_ink_region(r2_lab, src_box, new_text)
        after = _helpers_gate_checks._visible_text_contrast(new_text, new_fg, new_bg, sign)
        before = minimum
        if old_text is not None:
            old_fg, old_bg, _, _ = _helpers_gate_checks._text_ink_region(r1_lab, src_box, old_text)
            before = _helpers_gate_checks._visible_text_contrast(old_text, old_fg, old_bg, sign)
        if after < minimum and after < min(before, minimum) - 1.0:
            polarity_regressions[tid] = new_text['bbox']

    evaluated: list[dict] = []
    accepted_groups: list[dict] = []
    rejected_groups: list[dict] = []
    accepted_obj_ids: set[str] = set()
    accepted_wins: list[tuple[int, int, int, int]] = []
    all_group_oids = {str(x) for group in groups for x in (group.get('object_ids') or [])}
    ir2_by_id = {node['id']: node for node in (ir2 or {}).get('nodes', [])}
    new_dup_backing = set(ev2['duplicate_backing_names']) - set(
        (pev1 if pev1 is not None else ev1).get('duplicate_backing_names', ())
    )

    _evaluate_patch_groups(
        groups, w, h, layout1, layout2, before_errors, after_errors, m1, b1, ir1, m2, b2, ir2, ev2,
        inventory2, inventory1, ir2_by_id, new_dup_backing, all_group_oids, tn2_by_id, lost_assets,
        damaged_references, polarity_regressions, layout_regressions, tn1_by_id, missing2, owners1,
        owners2, ev1, evaluated, accepted_groups, accepted_obj_ids, accepted_wins, rejected_groups,
    )

    if len(accepted_groups) == len(evaluated):
        merged_state = {
            'measured': clone_measured_state(m2),
            'asset_bundle': b2,
            'extracted_assets': [_clone_asset_record(a) for a in b2.assets],
            'bg_result': copy.deepcopy(bg2),
            'work_dir': wdir2 or wdir1,
        }
    elif not accepted_groups:
        merged_state = {
            'measured': clone_measured_state(m1),
            'asset_bundle': b1,
            'extracted_assets': [_clone_asset_record(a) for a in b1.assets],
            'bg_result': copy.deepcopy(bg1),
            'work_dir': wdir1,
        }
    else:
        merged_state = _merge_accepted_groups_into_state(pass1_state, pass2_state, accepted_obj_ids, accepted_wins)

    return {
        'accepted_groups': accepted_groups,
        'rejected_groups': rejected_groups,
        'all_accepted': len(accepted_groups) == len(evaluated),
        'any_accepted': len(accepted_groups) > 0,
        'any_rejected': len(rejected_groups) > 0,
        'merged_state': merged_state,
        'patch_groups': evaluated,
        'checks': {'inspect_pptx_error': [ev.get('inspect_pptx_error') for ev in (ev1, ev2) if ev.get('inspect_pptx_error')]},
    }




def _merge_shape_and_text_specs(
    bp1, accepted_ids, s2_by_id, new_shapes, seen_sids, m2_orig, m_merged, bp2, accepted_windows,
):
    for s1 in bp1.shapes:
        if s1.id in accepted_ids:
            if s1.id in s2_by_id:
                new_shapes.append(s2_by_id[s1.id].model_copy(deep=True))
                seen_sids.add(s1.id)
                if s1.id in (m2_orig.get('shape_styles') or {}):
                    m_merged.setdefault('shape_styles', {})[s1.id] = copy.deepcopy(m2_orig['shape_styles'][s1.id])
            else:
                # Dropped in accepted group
                m_merged.get('shape_styles', {}).pop(s1.id, None)
                m_merged.get('parent_of', {}).pop(s1.id, None)
                if 'host_of' in m_merged:
                    m_merged['host_of'].pop(s1.id, None)
        else:
            new_shapes.append(s1.model_copy(deep=True))
            seen_sids.add(s1.id)

    for s2 in bp2.shapes:
        if s2.id in accepted_ids and s2.id not in seen_sids:
            new_shapes.append(s2.model_copy(deep=True))
            seen_sids.add(s2.id)
            if s2.id in (m2_orig.get('shape_styles') or {}):
                m_merged.setdefault('shape_styles', {})[s2.id] = copy.deepcopy(m2_orig['shape_styles'][s2.id])
    records = m_merged.setdefault('decorations', {})
    for sid in accepted_ids:
        records.pop(sid, None)
        if sid in m2_orig.get('decorations', {}):
            records[sid] = copy.deepcopy(m2_orig['decorations'][sid])
    m_merged['_refresh_decorations'] = [
        shape.id
        for shape in new_shapes
        if shape.role in ('card', 'subcard')
        and any(
            _inter_area(
                [shape.bbox[0] - 52, shape.bbox[1] - 52, shape.bbox[2] + 104, shape.bbox[3] + 104],
                [x, y, r - x, b - y],
            )
            for x, y, r, b in accepted_windows
        )
    ]
    bp1.shapes = new_shapes

    # 2. Merge text_blocks & text_nodes
    tb2_by_id = {t.id: t for t in bp2.text_blocks}
    new_tbs = []
    seen_tids: set[str] = set()
    for t1 in bp1.text_blocks:
        if t1.id in accepted_ids:
            if t1.id in tb2_by_id:
                new_tbs.append(tb2_by_id[t1.id].model_copy(deep=True))
                seen_tids.add(t1.id)
            else:
                m_merged.get('parent_of', {}).pop(t1.id, None)
        else:
            new_tbs.append(t1.model_copy(deep=True))
            seen_tids.add(t1.id)
    return new_tbs, seen_tids


def _inspect_candidate_office_objects(
    pass1_pptx_path, pass2_pptx_path, pev1, w, h, slide, src_rgb, ev1, sc2, pev2, ev2,
):
    if (pass1_pptx_path is not None and pass2_pptx_path is not None
            and Path(pass1_pptx_path).is_file() and Path(pass2_pptx_path).is_file()):
        try:
            pev1 = inspect_pptx(pass1_pptx_path, (w, h), slide=slide, source=src_rgb).get('exploded_view', {})
        except Exception as exc:
            ev1['inspect_pptx_error'] = str(exc)
            pev1 = None
    if pass2_pptx_path is not None and Path(pass2_pptx_path).is_file():
        try:
            sc2 = inspect_pptx(pass2_pptx_path, (w, h), slide=slide, source=src_rgb)
            pev2 = sc2.get('exploded_view') or {}
            ev2['duplicate_backing_names'] = pev2.get('duplicate_backing_names', [])
            ev2['duplicate_backing_count'] = len(ev2['duplicate_backing_names'])
            ev2['nogrp_lock_count'] = max(ev2['nogrp_lock_count'], int(pev2.get('nogrp_lock_count', 0)))
            ev2['ghost_png_count'] = max(ev2['ghost_png_count'], int(pev2.get('ghost_png_count', 0)))
            ev2['text_punch_hole_count'] = max(ev2['text_punch_hole_count'], int(pev2.get('text_punch_hole_count', 0)))
            ev2['occluded_text_count'] = max(ev2['occluded_text_count'], int(pev2.get('occluded_text_count', 0)))
            for gnm in pev2.get('ghost_png_names') or []:
                if gnm not in ev2['ghost_png_names']:
                    ev2['ghost_png_names'].append(gnm)
            for pnm in pev2.get('text_punch_hole_names') or []:
                if pnm not in ev2['text_punch_hole_names']:
                    ev2['text_punch_hole_names'].append(pnm)
            for onm in pev2.get('occluded_text_names') or []:
                if onm not in ev2['occluded_text_names']:
                    ev2['occluded_text_names'].append(onm)
        except Exception as exc:
            ev2['inspect_pptx_error'] = str(exc)
    return pev1, sc2, pev2


def _evaluate_patch_groups(
    groups, w, h, layout1, layout2, before_errors, after_errors, m1, b1, ir1, m2, b2, ir2, ev2,
    inventory2, inventory1, ir2_by_id, new_dup_backing, all_group_oids, tn2_by_id, lost_assets,
    damaged_references, polarity_regressions, layout_regressions, tn1_by_id, missing2, owners1,
    owners2, ev1, evaluated, accepted_groups, accepted_obj_ids, accepted_wins, rejected_groups,
):
    for g in groups:
        if 'window' in g and len(g['window']) == 4:
            wx0, wy0, wx1, wy1 = [int(v) for v in g['window']]
        else:
            gb = g['bbox']
            wx0, wy0 = max(0, int(math.floor(float(gb[0])))), max(0, int(math.floor(float(gb[1]))))
            wx1, wy1 = min(w, int(math.ceil(float(gb[0]) + float(gb[2])))), min(h, int(math.ceil(float(gb[1]) + float(gb[3]))))
        for oid in g.get('object_ids', []):
            for x, y, width, height in [*layout1.get(oid, []), *layout2.get(oid, [])]:
                wx0, wy0 = min(wx0, math.floor(x)), min(wy0, math.floor(y))
                wx1, wy1 = max(wx1, math.ceil(x + width)), max(wy1, math.ceil(y + height))
        win = (max(0, wx0), max(0, wy0), min(w, max(wx0 + 1, wx1)), min(h, max(wy0 + 1, wy1)))
        oids = [str(x) for x in (g.get('object_ids') or [])]
        oids_set = set(oids)

        mae_before = float(before_errors[win[1]:win[3], win[0]:win[2]].mean())
        mae_after = float(after_errors[win[1]:win[3], win[0]:win[2]].mean())

        ov_before_list = _helpers_gate_checks.compute_sibling_overlaps(m1, b1, window=win, ir=ir1)
        ov_after_list = _helpers_gate_checks.compute_sibling_overlaps(m2, b2, window=win, ir=ir2)
        overlap_before = len(ov_before_list)
        overlap_after = len(ov_after_list)
        patched_overlap_after = sum(1 for ov in ov_after_list if any(oid in oids_set for oid in ov['ids']))

        backing_cnt = 0
        for name in ev2['duplicate_backing_names']:
            victim_box = (inventory2.get(name) or inventory1.get(name) or ir2_by_id.get(name) or {}).get('bbox')
            if name in oids_set or (
                name in new_dup_backing and name not in all_group_oids and victim_box
                and any(_inter_area(victim_box, rec['bbox']) > 0 for oid in oids
                        for rec in (inventory1.get(oid), inventory2.get(oid), ir2_by_id.get(oid)) if rec and rec.get('bbox'))
            ):
                backing_cnt += 1
        ghost_cnt = sum(1 for nm in ev2['ghost_png_names'] if nm in oids_set)
        sliver_cnt = sum(1 for nm in ev2['sliver_ids'] if nm in oids_set)
        punch_cnt = sum(1 for nm in ev2['text_punch_hole_names'] if nm in oids_set)
        occluded_cnt = sum(
            1 for nm in ev2.get('occluded_text_names', [])
            if nm in oids_set or (nm in tn2_by_id and _inter_area(tn2_by_id[nm]['bbox'], [float(win[0]), float(win[1]), float(win[2] - win[0]), float(win[3] - win[1])]) > 0.0)
        )
        nogrp_cnt = int(ev2['nogrp_lock_count'])
        picto_cnt = sum(
            1 for oid in oids
            if oid in tn2_by_id and contains_pictograph(str(tn2_by_id[oid].get('text') or ''))
        )

        dropped_ids = sorted(lost_assets.intersection(oid.removeprefix('svec-') for oid in oids))
        dropped_live_cnt = len(dropped_ids)

        # Check each member's own source extent as well as the padded window.
        # A large improvement at the left edge cannot excuse damage to a member on the right.
        regressed_ids = []
        for oid in oids:
            old = inventory1.get(oid)
            new = inventory2.get(oid)
            if old is None or new is None or old.get('suppressed'):
                continue
            object_box = (m1.get('source_bboxes') or {}).get(oid) or old['bbox']
            x, y, width, height = _clip_xywh(object_box, w, h)
            crop = np.s_[int(y):int(math.ceil(y + height)), int(x):int(math.ceil(x + width))]
            object_before = float(before_errors[crop].mean())
            object_after = float(after_errors[crop].mean())
            if object_after > object_before + 2.5:
                regressed_ids.append(oid)

        # Attribute damage only to a changed object's actual footprint. Padding
        # shared by independent neighbours must not make their decisions inseparable.
        for neighbor, box in damaged_references:
            if neighbor in oids_set:
                continue
            if any(_inter_area(box, rec['bbox']) > 0.0 for oid in oids
                   for rec in (inventory1.get(oid), inventory2.get(oid)) if rec):
                regressed_ids.append(neighbor)

        polarity_ids = [
            tid for tid, box in polarity_regressions.items()
            if tid in oids_set or any(_inter_area(box, rec['bbox']) > 0.0 for oid in oids
                                      for rec in (inventory1.get(oid), inventory2.get(oid)) if rec)
        ]
        polarity_inv_cnt = len(polarity_ids)
        affected_text = set(oids)
        p_map2 = m2.get('parent_of') or {}
        p_map1 = m1.get('parent_of') or {}
        for tid in layout_regressions:
            if tid in all_group_oids:
                continue
            pid = p_map2.get(tid) or p_map1.get(tid)
            if pid and pid in all_group_oids:
                if pid in oids_set:
                    affected_text.add(tid)
                continue
            box = (tn2_by_id.get(tid) or tn1_by_id.get(tid) or {}).get('bbox')
            if box and any(_inter_area(box, rec['bbox']) > 0 for oid in oids
                           for rec in (inventory1.get(oid), inventory2.get(oid), ir2_by_id.get(oid)) if rec and rec.get('bbox')):
                affected_text.add(tid)
        for tid in missing2:
            box = (tn1_by_id.get(tid) or tn2_by_id.get(tid) or {}).get('bbox')
            if (owners1.get(tid) in oids_set or owners2.get(tid) in oids_set
                    or box and any(_inter_area(box, rec['bbox']) > 0 for oid in oids
                                   for rec in (inventory1.get(oid), inventory2.get(oid)) if rec)):
                affected_text.add(tid)
        layout_issues = [layout_regressions[oid] for oid in sorted(affected_text) if oid in layout_regressions]

        has_text_fix = bool(g.get('has_verified_text_fix', False)) and picto_cnt == 0 and polarity_inv_cnt == 0
        mae_ok = (mae_after <= mae_before - 0.5) or (has_text_fix and mae_after <= mae_before + 2.5)
        overlap_ok = (overlap_after <= overlap_before) and (patched_overlap_after == 0)
        exploded_ok = (
            backing_cnt == 0 and ghost_cnt == 0
            and sliver_cnt == 0
            and nogrp_cnt == 0
            and punch_cnt == 0
            and picto_cnt == 0
            and occluded_cnt == 0
            and dropped_live_cnt == 0
            and polarity_inv_cnt == 0
            and not regressed_ids
            and not layout_issues
        )

        reasons: list[str] = list(layout_issues)
        if not mae_ok:
            reasons.append(f'mae_regressed({mae_before:.2f}->{mae_after:.2f})')
        if not overlap_ok:
            reasons.append(f'overlap_violation(before={overlap_before},after={overlap_after},patched={patched_overlap_after})')
        if polarity_inv_cnt > 0:
            reasons.append('polarity_inversion:' + ','.join(sorted(polarity_ids)))
        if regressed_ids:
            reasons.append('object_mae_regressed:' + ','.join(regressed_ids))
        if dropped_live_cnt > 0:
            reasons.append(f'dropped_live_asset({dropped_live_cnt})')
        if occluded_cnt > 0:
            reasons.append(f'occluded_text({occluded_cnt})')
        if backing_cnt:
            reasons.append(f'duplicate_backing({backing_cnt})')
        if not (ghost_cnt == 0 and sliver_cnt == 0 and nogrp_cnt == 0 and punch_cnt == 0 and picto_cnt == 0):
            reasons.append(f'safety_violation(ghost={ghost_cnt},sliver={sliver_cnt},nogrp={nogrp_cnt},punch={punch_cnt},picto={picto_cnt})')

        accepted = bool(mae_ok and overlap_ok and exploded_ok)
        rec = {
            **g,
            'window': win,
            'mae_before': round(mae_before, 3),
            'mae_after': round(mae_after, 3),
            'mae_delta': round(mae_after - mae_before, 3),
            'overlap_before': overlap_before,
            'exploded_view_before': sum(
                sum(name in oids_set for name in ev1.get(key, []))
                for key in ('duplicate_backing_names', 'ghost_png_names', 'sliver_ids', 'text_punch_hole_names')),
            'overlap_after': overlap_after,
            'patched_overlap_after': patched_overlap_after,
            'exploded_view_violations': backing_cnt + ghost_cnt + sliver_cnt + nogrp_cnt + punch_cnt + picto_cnt,
            'accepted': accepted,
            'reject_reasons': reasons,
        }
        evaluated.append(rec)
        if accepted:
            accepted_groups.append(rec)
            accepted_obj_ids.update(oids)
            accepted_wins.append(win)
        else:
            rejected_groups.append(rec)

__all__ = [name for name in globals() if not name.startswith("__")]
