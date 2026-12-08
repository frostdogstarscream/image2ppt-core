"""1-shot whole-slide visual self-review & deterministic locked-field patch application."""
from __future__ import annotations
from .patch_geometry import (
    _box_edge_strength, _matches_cv_anchor, _apply_shape_corrections, _apply_text_corrections,
)
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import hex_to_rgb
from ..core.color_lab import rgb_to_lab
from ..core.state import clone_measured_state
from ..perception.canvas_field import measure_boundary_de2000
from ..style_layout.decorations import measure_decoration
from ..style_layout.solver import refine_and_measure
from ..style_layout.solver import solve_style_and_layout
from ..style_layout.text_deoverlap import _sync_text_styles_dict
from ..style_layout.typography_primitives import _strip_bullet_prefix
from .gate_checks import _lab_otsu_fg_bg
from .gate_checks import compute_sibling_overlaps
import product.native_synthesis.review.patch_request as _helpers_patch_request
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import iou as _iou
from ..core.color_lab import contrast_ratio_rgb as _contrast_ratio_rgb
from ..core.ink_masks import build_pixel_fg_ink_mask
from ..core.ink_masks import build_shape_surface_excl_mask
from ..core.ink_masks import sample_clean_surface_rgb_lab
import inspect
import copy
import math
import numpy as np
from ..contracts import AssetPatch, CVAnchor, CVAnchorPack, CropRefinementPatch, NativeSlideBlueprint, RefinementPatch, contains_pictograph, strip_hallucinated_pictographs
def _call_stage2_solver(
    source_rgb: np.ndarray,
    bp: NativeSlideBlueprint,
    ocr_lines: list[dict],
    fonts_manifest: dict,
    *,
    anchor_pack: CVAnchorPack | None,
    masks: dict[str, np.ndarray] | None,
    surface_rgb=None,
    surface_settled_mask=None,
    previous_decorations: dict | None = None,
    locked_fields: dict[str, set[str]],
) -> dict:
    solve_fn = solve_style_and_layout
    if callable(solve_fn) and anchor_pack is not None:
        sig = inspect.signature(solve_fn)
        kw = {}
        for k, v in (('surface_rgb', surface_rgb), ('surface_settled_mask', surface_settled_mask), ('masks', masks), ('ink_masks', masks), ('previous_decorations', previous_decorations), ('locked_fields', locked_fields)):
            if k in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kw[k] = v
        return solve_fn(source_rgb, anchor_pack, bp, ocr_lines, fonts_manifest, **kw)
    ref_fn = refine_and_measure
    sig = inspect.signature(ref_fn)
    kw = {}
    for k, v in (('surface_rgb', surface_rgb), ('surface_settled_mask', surface_settled_mask), ('anchor_pack', anchor_pack), ('masks', masks), ('ink_masks', masks), ('previous_decorations', previous_decorations), ('locked_fields', locked_fields)):
        if k in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            kw[k] = v
    return ref_fn(source_rgb, bp, ocr_lines, fonts_manifest, **kw)
def apply_refinement_patch(
    source_rgb: np.ndarray,
    measured: dict,
    patch: RefinementPatch | CropRefinementPatch,
    ocr_lines: list[dict],
    fonts_manifest: dict,
    *,
    ir: dict | None = None,
    surface_rgb=None,
    surface_settled_mask=None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
) -> tuple[dict, bool]:
    """Apply `RefinementPatch` / `CropRefinementPatch` without mutating input `measured`.
    Applies BOTH shape and text patches into `locked_fields` BEFORE Stage-2 constraint solving."""
    has_asset_edits = isinstance(patch, CropRefinementPatch) and bool(patch.asset_patches or patch.added_assets)
    if patch.verdict in ('SKIPPED', 'UNAVAILABLE') or not (
        patch.shape_patches
        or patch.text_patches
        or patch.added_shapes
        or patch.added_texts
        or patch.dropped_ids
        or has_asset_edits
    ):
        return clone_measured_state(measured), False
    base_state = clone_measured_state(measured)
    bp: NativeSlideBlueprint = base_state['blueprint']
    pack: CVAnchorPack | None = anchor_pack or base_state.get('anchor_pack')
    eff_masks: dict[str, np.ndarray] | None = masks or base_state.get('masks')
    rejected_patch_items: list[str] = list(base_state.get('rejected_patch_items', []))
    h_img, w_img = source_rgb.shape[:2]
    src_lab = rgb_to_lab(source_rgb)
    gray_src = np.asarray(source_rgb, dtype=np.float32).mean(axis=2)
    fg_ink_mask = build_pixel_fg_ink_mask(
        source_rgb, bp, ocr_lines, anchor_pack=pack, masks=eff_masks, src_lab=src_lab,
    )
    anchor_list: list[CVAnchor] = list(pack.anchors) if pack is not None else []
    anchor_by_id: dict[str, CVAnchor] = {a.id: a for a in anchor_list}
    dark_ink_hex = (pack.theme.measured_dark_ink if pack is not None else '1F2937').upper()
    light_ink_hex = (pack.theme.measured_light_ink if pack is not None else 'FFFFFF').upper()
    pre_overlaps = compute_sibling_overlaps(base_state, ir=ir)
    overlapping_ids: set[str] = {oid for ov in pre_overlaps for oid in ov['ids']}
    orig_tn_by_id = {str(t['id']): t for t in base_state.get('text_nodes', [])}
    locked_fields: dict[str, set[str]] = {
        k: set(v) for k, v in (base_state.get('_locked_fields') or base_state.get('locked_fields') or {}).items()
    }
    any_effective_change = False
    def _lock(oid: str, *fnames: str) -> None:
        s = locked_fields.setdefault(oid, set())
        s.update(fnames)
    dropped = set(patch.dropped_ids or [])
    any_effective_change, accepted_asset_patches, non_intrinsic_text_centers, icon_centers, enforced_shapes = _apply_inventory_changes(
        dropped, bp, any_effective_change, base_state, patch, anchor_by_id, _lock, rejected_patch_items,
    )
    sp_by_id = {s.id: s for s in bp.shapes}
    valid_geoms = {
        'rect', 'roundRect', 'ellipse', 'parallelogram', 'homePlate', 'chevron',
        'upArrow', 'downArrow', 'rightArrow', 'leftArrow', 'line', 'snip1Rect',
        'round2SameRect', 'round2DiagRect',
    }
    any_effective_change = _apply_shape_corrections(
        patch, sp_by_id, bp, src_lab, rejected_patch_items, enforced_shapes, anchor_by_id,
        non_intrinsic_text_centers, icon_centers, overlapping_ids, anchor_list, fg_ink_mask, gray_src,
        _lock, any_effective_change, valid_geoms,
    )
    tb_by_id = {t.id: t for t in bp.text_blocks}
    enforced_texts: dict[str, dict] = {}
    any_effective_change = _apply_text_corrections(
        patch, tb_by_id, orig_tn_by_id, enforced_texts, anchor_by_id, pack, overlapping_ids,
        anchor_list, enforced_shapes, rejected_patch_items, _lock, any_effective_change,
    )
    touched_shapes: set[str] = {sp.id for sp in (patch.shape_patches or [])} | {ash.id for ash in (patch.added_shapes or [])}
    bbox_patched_shapes: set[str] = {
        sp.id for sp in (patch.shape_patches or [])
        if sp.bbox is not None or sp.anchor_id is not None
    } | {ash.id for ash in (patch.added_shapes or [])}
    touched_texts: set[str] = {tp.id for tp in (patch.text_patches or [])} | {at.id for at in (patch.added_texts or [])}
    orig_parent_of = base_state.get('parent_of') or {}
    for s_un in bp.shapes:
        if s_un.id not in touched_shapes and s_un.id in (base_state.get('shape_styles') or {}):
            _lock(s_un.id, 'bbox', 'fill_color', 'stroke_color', 'geometry', 'corner_radius_px', 'adj_px')
    touched_shape_boxes = [
        list(s_un.bbox) for s_un in bp.shapes
        if s_un.id in bbox_patched_shapes or s_un.id in touched_shapes
    ]
    frozen_text_ids: set[str] = set()
    for t_un in bp.text_blocks:
        if t_un.id in touched_texts:
            continue
        p_tid = orig_parent_of.get(t_un.id) or t_un.parent_id
        if p_tid in bbox_patched_shapes:
            continue
        if any(_inter_area(t_un.bbox, sb_t) >= 0.40 * max(1.0, float(t_un.bbox[2]) * float(t_un.bbox[3])) for sb_t in touched_shape_boxes):
            continue
        _lock(t_un.id, 'bbox', 'size_pt', 'color', 'align', 'bold')
        if t_un.id in orig_tn_by_id:
            frozen_text_ids.add(t_un.id)
    updated = _call_stage2_solver(
        source_rgb,
        bp,
        ocr_lines,
        fonts_manifest,
        anchor_pack=pack,
        surface_rgb=surface_rgb,
        surface_settled_mask=surface_settled_mask,
        masks=eff_masks,
        previous_decorations=base_state.get('decorations'),
        locked_fields=locked_fields,
    )
    for sid, style in (base_state.get('shape_styles') or {}).items():
        if sid not in touched_shapes and style.get('fill_gradient') and sid in updated['shape_styles']:
            for field in ('fill', 'fill_opacity', 'fill_gradient'):
                if field in style:
                    updated['shape_styles'][sid][field] = style[field]
    updated['text_nodes'] = [
        orig_tn_by_id[tn['id']] if tn['id'] in frozen_text_ids else tn
        for tn in updated['text_nodes']
    ]
    fg_ink_up = build_pixel_fg_ink_mask(
        source_rgb, updated['blueprint'], ocr_lines, anchor_pack=pack, masks=eff_masks, src_lab=src_lab,
    )
    sp_by_id_up = {s.id: s for s in updated['blueprint'].shapes}
    surf_rgb = surface_rgb if isinstance(surface_rgb, np.ndarray) and surface_rgb.shape == source_rgb.shape else source_rgb
    surf_lab = rgb_to_lab(surf_rgb)
    settled = surface_settled_mask.astype(bool) if isinstance(surface_settled_mask, np.ndarray) and surface_settled_mask.shape == fg_ink_up.shape else np.zeros_like(fg_ink_up, dtype=bool)
    surf_ink_mask = fg_ink_up.astype(bool) & ~settled
    parent_of_up = updated.get('parent_of') or {}
    tn_by_id = {str(t['id']): t for t in updated['text_nodes']}
    _smallest_opaque_enclosing_shape, _apply_verified_fill = _prepare_verified_fills(
        enforced_shapes, sp_by_id_up, updated, surf_ink_mask, surf_rgb, surf_lab,
        rejected_patch_items, parent_of_up, dark_ink_hex, source_rgb, src_lab, fg_ink_up, w_img, h_img,
        light_ink_hex,
    )
    for sid, ef in enforced_shapes.items():
        if ef.get('fill_color'):
            _apply_verified_fill(sid, str(ef['fill_color']), ef.get('fill_color_end'))
    any_effective_change = _apply_verified_text_styles(
        enforced_texts, tn_by_id, sp_by_id_up, parent_of_up, _smallest_opaque_enclosing_shape, updated,
        source_rgb, src_lab, fg_ink_up, w_img, h_img, rejected_patch_items, _lock, any_effective_change,
    )
    updated['_locked_fields'] = updated['locked_fields'] = locked_fields
    if base_state.get('_calibrated_tables'):
        updated['_calibrated_tables'] = copy.deepcopy(base_state['_calibrated_tables'])
    if 'source_panel_ids' in base_state:
        updated['source_panel_ids'] = copy.deepcopy(base_state['source_panel_ids'])
    updated['rejected_patch_items'] = rejected_patch_items
    if accepted_asset_patches:
        updated['asset_patches'] = accepted_asset_patches
    if not any_effective_change:
        noop_state = clone_measured_state(measured)
        noop_state['rejected_patch_items'] = rejected_patch_items
        return noop_state, False
    for shape in updated['blueprint'].shapes:
        record = updated.get('decorations', {}).get(shape.id)
        style = updated['shape_styles'].get(shape.id)
        if record and style and (record.get('fill') != style.get('fill')
                                 or record.get('measurement_bbox') != shape.bbox
                                 or record.get('fill_gradient') != style.get('fill_gradient')):
            updated['decorations'][shape.id] = measure_decoration(
                surf_rgb, shape, updated['blueprint'], surf_ink_mask, style, locks=locked_fields)
    updated['text_styles'] = _sync_text_styles_dict(updated['text_nodes'])
    return updated, True



def _apply_inventory_changes(
    dropped, bp, any_effective_change, base_state, patch, anchor_by_id, _lock, rejected_patch_items,
):
    if dropped:
        n_before = len(bp.shapes) + len(bp.text_blocks) + len(bp.visual_assets)
        bp.shapes = [s for s in bp.shapes if s.id not in dropped]
        bp.text_blocks = [t for t in bp.text_blocks if t.id not in dropped]
        bp.visual_assets = [a for a in bp.visual_assets if a.id not in dropped]
        if len(bp.shapes) + len(bp.text_blocks) + len(bp.visual_assets) < n_before:
            any_effective_change = True
    accepted_asset_patches: list[AssetPatch] = list(base_state.get('asset_patches') or [])
    if isinstance(patch, CropRefinementPatch):
        existing_vids = {a.id for a in bp.visual_assets}
        for aa in (patch.added_assets or []):
            if aa.id in existing_vids:
                continue
            aa_copy = aa.model_copy(deep=True)
            if aa_copy.anchor_id and aa_copy.anchor_id in anchor_by_id:
                aa_copy.bbox = list(anchor_by_id[aa_copy.anchor_id].source_bbox)
                aa_copy.bbox_source = 'cv_anchor'
            bp.visual_assets.append(aa_copy)
            existing_vids.add(aa_copy.id)
            _lock(aa_copy.id, 'bbox')
            any_effective_change = True
        va_by_id = {a.id: a for a in bp.visual_assets}
        for ap in (patch.asset_patches or []):
            ap_copy = ap.model_copy(deep=True)
            if ap_copy.re_extract_mode == 'drop':
                if ap_copy.id in va_by_id:
                    bp.visual_assets = [a for a in bp.visual_assets if a.id != ap_copy.id]
                    any_effective_change = True
                accepted_asset_patches.append(ap_copy)
                continue
            va_t = va_by_id.get(ap_copy.id)
            if ap_copy.anchor_id and ap_copy.anchor_id in anchor_by_id:
                ap_copy.bbox = list(anchor_by_id[ap_copy.anchor_id].source_bbox)
            if va_t is not None:
                if ap_copy.bbox is not None:
                    va_t.bbox = [round(float(v), 2) for v in ap_copy.bbox]
                    _lock(va_t.id, 'bbox')
                if ap_copy.overlay_erase_ids:
                    va_t.overlay_erase_ids = list(dict.fromkeys([*va_t.overlay_erase_ids, *ap_copy.overlay_erase_ids]))
                if ap_copy.intrinsic_keep_bboxes:
                    va_t.intrinsic_keep_bboxes = list(ap_copy.intrinsic_keep_bboxes)
                if ap_copy.re_extract_mode in ('solid_core_png', 'solid_composite_png'):
                    va_t.is_composite_widget = True
            accepted_asset_patches.append(ap_copy)
            any_effective_change = True
    existing_tids = {t.id for t in bp.text_blocks}
    for at in (patch.added_texts or []):
        if at.id in existing_tids:
            continue
        at_copy = at.model_copy(deep=True)
        at_copy.explicit_text = strip_hallucinated_pictographs(at_copy.explicit_text)
        at_copy.ocr_correction = strip_hallucinated_pictographs(at_copy.ocr_correction)
        if not at_copy.explicit_text and not at_copy.ocr_correction and not at_copy.ocr_ids:
            rejected_patch_items.append(f'added_text:{at.id}:empty_or_pictograph')
            continue
        bp.text_blocks.append(at_copy)
        existing_tids.add(at_copy.id)
        _lock(at_copy.id, 'text', 'align', 'bold')
        if at_copy.color_hint:
            _lock(at_copy.id, 'color')
        any_effective_change = True
    media_boxes = [
        a.bbox for a in bp.visual_assets
        if a.asset_kind in ('photo', 'hero_cutout', 'embedded_ui')
    ]
    non_intrinsic_text_centers = [
        (t.bbox[0] + t.bbox[2] * 0.5, t.bbox[1] + t.bbox[3] * 0.5)
        for t in bp.text_blocks
        if not getattr(t, 'intrinsic', False)
    ]
    icon_centers = [
        (a.bbox[0] + a.bbox[2] * 0.5, a.bbox[1] + a.bbox[3] * 0.5)
        for a in bp.visual_assets
        if a.asset_kind == 'icon'
    ]
    existing_sids = {s.id for s in bp.shapes}
    enforced_shapes: dict[str, dict] = {}
    for ash in (patch.added_shapes or []):
        if ash.id in existing_sids:
            continue
        ash_copy = ash.model_copy(deep=True)
        if ash_copy.anchor_id and ash_copy.anchor_id in anchor_by_id:
            ash_copy.bbox = list(anchor_by_id[ash_copy.anchor_id].source_bbox)
            ash_copy.bbox_source = 'cv_anchor'
        parent = next((s for s in bp.shapes if s.id == ash.parent_id), None)
        if parent is not None and parent.role == 'divider_line' and ash.role == 'accent_bar':
            x, y, w, h = ash_copy.bbox
            if not any(x <= cx <= x + w and y <= cy <= y + h
                       for cx, cy in non_intrinsic_text_centers + icon_centers):
                rejected_patch_items.append(f'added_shape:{ash.id}:empty_divider_child')
                continue
        scx = ash_copy.bbox[0] + ash_copy.bbox[2] * 0.5
        scy = ash_copy.bbox[1] + ash_copy.bbox[3] * 0.5
        in_media = any(
            mb[0] <= scx <= mb[0] + mb[2] and mb[1] <= scy <= mb[1] + mb[3]
            for mb in media_boxes
        )
        if in_media:
            sb = ash_copy.bbox
            encloses_child = any(
                sb[0] - 4.0 <= cx <= sb[0] + sb[2] + 4.0 and sb[1] - 4.0 <= cy <= sb[1] + sb[3] + 4.0
                for cx, cy in (non_intrinsic_text_centers + icon_centers)
            )
            if not encloses_child:
                rejected_patch_items.append(f'added_shape:{ash_copy.id}:empty_media_overlay')
                continue
        bp.shapes.append(ash_copy)
        existing_sids.add(ash_copy.id)
        _lock(ash_copy.id, 'bbox', 'geometry')
        enforced_shapes[ash_copy.id] = {
            'bbox': list(ash_copy.bbox),
            'geometry': ash_copy.geometry,
            'fill_color': ash_copy.fill_color,
            'fill_color_end': ash_copy.fill_color_end,
            'fill_opacity': ash_copy.fill_opacity if ash_copy.fill_mode == 'semi_transparent' else None,
            'stroke_color': ash_copy.stroke_color,
            'stroke_width_pt': ash_copy.stroke_width_pt if ash_copy.stroke_width_pt > 0 else None,
            'corner_radius_px': ash_copy.corner_radius_px,
            'adj_px': ash_copy.adj_px,
        }
        any_effective_change = True
    return any_effective_change, accepted_asset_patches, non_intrinsic_text_centers, icon_centers, enforced_shapes


def _prepare_verified_fills(
    enforced_shapes, sp_by_id_up, updated, surf_ink_mask, surf_rgb, surf_lab,
    rejected_patch_items, parent_of_up, dark_ink_hex, source_rgb, src_lab, fg_ink_up, w_img, h_img,
    light_ink_hex,
):
    for sid, ef in enforced_shapes.items():
        sh_obj = sp_by_id_up.get(sid)
        st = updated['shape_styles'].setdefault(sid, {'fill': 'FFFFFF'})
        if sh_obj is not None:
            if 'bbox' in ef and ef['bbox'] is not None:
                sh_obj.bbox = list(ef['bbox'])
            if 'geometry' in ef and ef['geometry'] is not None:
                sh_obj.geometry = ef['geometry']
        if ef.get('fill_opacity') is not None and st.get('fill') != 'none':
            st['fill_opacity'] = round(float(ef['fill_opacity']), 3)
        if ef.get('stroke_color') is not None:
            st.setdefault('line', {'width_pt': 1.0})['color'] = str(ef['stroke_color']).upper()
        if ef.get('stroke_width_pt') is not None:
            if float(ef['stroke_width_pt']) <= 0.0:
                st.pop('line', None)
            else:
                st.setdefault('line', {'color': 'FFFFFF'})['width_pt'] = float(ef['stroke_width_pt'])
        if ef.get('corner_radius_px') is not None:
            st['corner_radius_px'] = float(ef['corner_radius_px'])
        if ef.get('adj_px') is not None:
            st['adj_px'] = float(ef['adj_px'])
    def _smallest_opaque_enclosing_shape(tx_p: float, ty_p: float) -> str | None:
        cands = []
        for s_cand in updated['blueprint'].shapes:
            st_s = updated['shape_styles'].get(s_cand.id) or {}
            f_s = str(st_s.get('fill') or s_cand.fill_color or 'none')
            op_s = float(st_s.get('fill_opacity', s_cand.fill_opacity if s_cand.fill_opacity is not None else 1.0))
            if f_s == 'none' or op_s <= 0.15 or s_cand.geometry == 'line':
                continue
            if (
                s_cand.bbox[0] <= tx_p <= s_cand.bbox[0] + s_cand.bbox[2]
                and s_cand.bbox[1] <= ty_p <= s_cand.bbox[1] + s_cand.bbox[3]
            ):
                cands.append(s_cand)
        return min(cands, key=lambda x: x.bbox[2] * x.bbox[3]).id if cands else None
    def _apply_verified_fill(sh_id: str, fill_hex: str, fill_end_hex: str | None = None) -> bool:
        st = updated['shape_styles'].get(sh_id)
        sh_obj = sp_by_id_up.get(sh_id)
        if not st or sh_obj is None:
            return False
        sh_excl = build_shape_surface_excl_mask(sh_obj, sh_obj.bbox, surf_ink_mask, updated['blueprint'])
        med_rgb, med_lab, clean_cnt = sample_clean_surface_rgb_lab(
            surf_rgb, surf_lab, sh_obj.bbox, sh_excl, is_ellipse=(sh_obj.geometry == 'ellipse'),
        )
        req_rgb_t = hex_to_rgb(fill_hex)
        req_rgb = np.array(req_rgb_t, dtype=np.float32)
        req_lab = rgb_to_lab(req_rgb)
        rgb_dist = float(np.linalg.norm(req_rgb - med_rgb))
        de_dist = float(delta_e_cie2000(req_lab, med_lab))
        if clean_cnt >= 8 and rgb_dist > 65.0 and de_dist > 24.0:
            rejected_patch_items.append(f'shape_fill:{sh_id}:{fill_hex}:pixel_mismatch')
            return False
        st['fill'] = fill_hex.upper()
        if fill_end_hex:
            if 'fill_gradient' in st and st['fill_gradient'].get('stops'):
                st['fill_gradient']['stops'][0]['color'] = fill_hex.upper()
                st['fill_gradient']['stops'][-1]['color'] = fill_end_hex.upper()
            else:
                st['fill_gradient'] = {
                    'angle_deg': float(sh_obj.gradient_angle_deg or 90.0),
                    'stops': [
                        {'offset': 0, 'color': fill_hex.upper(), 'opacity': 1.0},
                        {'offset': 100000, 'color': fill_end_hex.upper(), 'opacity': 1.0},
                    ],
                }
        else:
            if sh_obj.fill_mode == 'linear_gradient' and 'fill_gradient' in st and st['fill_gradient'].get('stops'):
                for sp_g in st['fill_gradient']['stops']:
                    sp_g['color'] = fill_hex.upper()
            else:
                st.pop('fill_gradient', None)
        surf_L = float(req_lab[0])
        sh_area = float(sh_obj.bbox[2]) * float(sh_obj.bbox[3])
        for tn_c in updated['text_nodes']:
            tx = tn_c['bbox'][0] + tn_c['bbox'][2] * 0.5
            ty = tn_c['bbox'][1] + tn_c['bbox'][3] * 0.5
            if parent_of_up.get(tn_c['id']) != sh_id:
                continue
            if _smallest_opaque_enclosing_shape(tx, ty) != sh_id:
                continue
            if any(
                va_m.asset_kind in ('photo', 'embedded_ui')
                and (va_m.bbox[2] * va_m.bbox[3]) < sh_area
                and va_m.bbox[0] <= tx <= va_m.bbox[0] + va_m.bbox[2]
                and va_m.bbox[1] <= ty <= va_m.bbox[1] + va_m.bbox[3]
                for va_m in updated['blueprint'].visual_assets
            ):
                continue
            cur_c = hex_to_rgb(str(tn_c.get('color') or dark_ink_hex))
            if _contrast_ratio_rgb(cur_c, req_rgb_t) < 3.8:
                _, local_tbg_lab, t_cnt = sample_clean_surface_rgb_lab(
                    source_rgb, src_lab, tn_c['bbox'], fg_ink_up, is_ellipse=False,
                )
                if t_cnt >= 8 and float(delta_e_cie2000(local_tbg_lab, req_lab)) > 18.0:
                    continue
                src_tbb = tn_c.get('source_text_bbox') or tn_c.get('orig_bbox') or tn_c['bbox']
                sx0_c = max(0, int(round(float(src_tbb[0]))))
                sy0_c = max(0, int(round(float(src_tbb[1]))))
                sx1_c = min(w_img, int(round(float(src_tbb[0]) + float(src_tbb[2]))))
                sy1_c = min(h_img, int(round(float(src_tbb[1]) + float(src_tbb[3]))))
                L_fg_s, L_bg_s = (
                    _lab_otsu_fg_bg(src_lab[sy0_c:sy1_c, sx0_c:sx1_c])[:2]
                    if (sx1_c - sx0_c >= 4 and sy1_c - sy0_c >= 4)
                    else (0.0, 0.0)
                )
                if abs(L_fg_s - L_bg_s) >= 10.0:
                    best_hex = light_ink_hex if L_fg_s > L_bg_s else dark_ink_hex
                else:
                    best_hex = dark_ink_hex if surf_L >= 62.0 else light_ink_hex
                if _contrast_ratio_rgb(hex_to_rgb(best_hex), req_rgb_t) < 3.8:
                    best_hex = '1F2937' if surf_L >= 62.0 else 'FFFFFF'
                tn_c['color'] = best_hex
                for p in tn_c.get('paragraphs', []):
                    p['color'] = best_hex
        return True
    return _smallest_opaque_enclosing_shape, _apply_verified_fill


def _apply_verified_text_styles(
    enforced_texts, tn_by_id, sp_by_id_up, parent_of_up, _smallest_opaque_enclosing_shape, updated,
    source_rgb, src_lab, fg_ink_up, w_img, h_img, rejected_patch_items, _lock, any_effective_change,
):
    for tid, ef_t in enforced_texts.items():
        tn = tn_by_id.get(tid)
        if not tn:
            continue
        if 'bbox' in ef_t and ef_t['bbox'] is not None:
            tn['bbox'] = list(ef_t['bbox'])
            host = sp_by_id_up.get(parent_of_up.get(tid) or '')
            src_bb = tn.get('source_text_bbox') or tn['bbox']
            if (
                host is not None
                and host.role in ('card', 'subcard', 'header_pill', 'section_tag', 'banner', 'arrow_tag', 'dropdown_box')
                and not tn.get('wrap')
                and '\n' not in str(tn.get('text', ''))
                and tn.get('vertical_anchor') == 'middle'
                and host.bbox[0] - 4 <= src_bb[0]
                and src_bb[0] + src_bb[2] <= host.bbox[0] + host.bbox[2] + 4
                and host.bbox[1] - 4 <= src_bb[1]
                and src_bb[1] + src_bb[3] <= host.bbox[1] + host.bbox[3] + 4
            ):
                hx, hy, hw, hh = host.bbox
                tx, ty, tw, th = tn['bbox'][0], tn['bbox'][1], min(tn['bbox'][2], hw), min(tn['bbox'][3], hh)
                tn['bbox'] = [round(min(max(hx, tx), hx + hw - tw), 2),
                              round(min(max(hy, ty), hy + hh - th), 2), round(tw, 2), round(th, 2)]
        if 'size_pt' in ef_t:
            tn['font']['size_pt'] = ef_t['size_pt']
            for p in tn.get('paragraphs', []):
                p['font']['size_pt'] = ef_t['size_pt']
        if 'align' in ef_t:
            tn['align'] = ef_t['align']
            for p in tn.get('paragraphs', []):
                p['align'] = ef_t['align']
        if 'bold' in ef_t:
            tn['bold'] = ef_t['bold']
        if 'req_color' in ef_t:
            req_hex = str(ef_t['req_color']).upper()
            cand_rgb = hex_to_rgb(req_hex)
            cand_L = float(rgb_to_lab(np.array(cand_rgb, dtype=np.float32))[0])
            tx_c = tn['bbox'][0] + tn['bbox'][2] * 0.5
            ty_c = tn['bbox'][1] + tn['bbox'][3] * 0.5
            pid_c = _smallest_opaque_enclosing_shape(tx_c, ty_c) or parent_of_up.get(tid)
            bg_rgb_c: tuple[int, int, int] | None = None
            if pid_c:
                p_fill = str((updated['shape_styles'].get(pid_c) or {}).get('fill') or '')
                if len(p_fill) == 6:
                    bg_rgb_c = hex_to_rgb(p_fill)
            med_bg_rgb, _, _ = sample_clean_surface_rgb_lab(
                source_rgb, src_lab, tn['bbox'], fg_ink_up, is_ellipse=False,
            )
            src_bg_rgb: tuple[int, int, int] = tuple(int(round(float(v))) for v in med_bg_rgb[:3])  # type: ignore[assignment]
            src_tbb = tn.get('source_text_bbox') or tn.get('orig_bbox') or tn['bbox']
            sx0_t = max(0, int(round(float(src_tbb[0]))))
            sy0_t = max(0, int(round(float(src_tbb[1]))))
            sx1_t = min(w_img, int(round(float(src_tbb[0]) + float(src_tbb[2]))))
            sy1_t = min(h_img, int(round(float(src_tbb[1]) + float(src_tbb[3]))))
            L_fg_s, L_bg_s = (
                _lab_otsu_fg_bg(src_lab[sy0_t:sy1_t, sx0_t:sx1_t])[:2]
                if (sx1_t - sx0_t >= 4 and sy1_t - sy0_t >= 4)
                else (0.0, 0.0)
            )
            polarity_inverted = (
                abs(L_fg_s - L_bg_s) >= 14.0
                and ((cand_L - L_bg_s) * (L_fg_s - L_bg_s) <= 0.0 or abs(cand_L - L_bg_s) < 12.0)
            )
            low_shape_cr = bg_rgb_c is not None and _contrast_ratio_rgb(cand_rgb, bg_rgb_c) < 3.0
            low_src_cr = _contrast_ratio_rgb(cand_rgb, src_bg_rgb) < 3.0
            if low_shape_cr or low_src_cr:
                rejected_patch_items.append(f'text_patch_color:{tid}:{req_hex}:low_contrast')
            elif polarity_inverted:
                rejected_patch_items.append(f'text_patch_color:{tid}:{req_hex}:polarity_inversion')
            else:
                tn['color'] = req_hex
                for p in tn.get('paragraphs', []):
                    p['color'] = req_hex
                _lock(tid, 'color')
                any_effective_change = True
        if 'text' in ef_t:
            new_txt = ef_t['text']
            tn['source_text'] = ef_t['source_text']
            tn['text_override_reason'] = 'vlm_review_ocr_correction'
            old_paras = tn.get('paragraphs')
            if old_paras:
                strip_bul_fn = _strip_bullet_prefix
                raw_lines_n = [ln_s.strip() for ln_s in new_txt.splitlines() if ln_s.strip()]
                tpl = old_paras[0]
                has_bul = bool(tpl.get('bullet'))
                if has_bul and callable(strip_bul_fn):
                    lines_n = [strip_bul_fn(ln_s)[0] for ln_s in raw_lines_n]
                else:
                    lines_n = raw_lines_n
                tn['text'] = '\n'.join(lines_n)
                tn['paragraphs'] = [
                    {
                        'text': ln_s,
                        'font': dict(tpl['font']),
                        'bold': tpl.get('bold', tn.get('bold', False)),
                        'color': tn['color'],
                        'align': tpl.get('align', tn.get('align', 'left')),
                        'line_spacing_pt': tpl.get('line_spacing_pt', round(tn['font']['size_pt'] * 1.42, 1)),
                        'space_before_pt': tpl.get('space_before_pt', 0.0),
                        'space_after_pt': tpl.get('space_after_pt', 2.5),
                        **({'bullet': dict(tpl['bullet'])} if tpl.get('bullet') else {}),
                    }
                    for ln_s in lines_n
                ]
            else:
                tn['text'] = new_txt
    return any_effective_change

__all__ = [name for name in globals() if not name.startswith("__")]
