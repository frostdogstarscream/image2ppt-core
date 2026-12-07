"""Phase 5A deterministic regional quality gate & Phase 5C atomic disjoint PatchGroup rollback."""

from __future__ import annotations

from ..core.geometry import inter_area as _inter_area

from ..core.geometry import ioa as _ioa

from ..core.geometry import iou as _iou

from ..core.geometry import center_in as _center_in

from ..core.geometry import clip_xywh as _clip_xywh

from ..core.state import _clone_asset_record

from ..core.state import clone_measured_state

from ..core.state import normalize_asset_bundle

from collections.abc import Sequence

import copy

from difflib import SequenceMatcher

import math

from pathlib import Path

import re

import cv2

import numpy as np

from PIL import Image, ImageDraw

from ...parallel_office import _node_bleed_margin_px

from ...scorecard import inspect_pptx, text_layout_conflicts

from ..data_graphics import normalized_label, text_ownership

from ..contracts import (
    AssetBundle,
    CVAnchorPack,
    CropRefinementPatch,
    FailingRegion,
    NativeShapeSpec,
    NativeSlideBlueprint,
    RefinementPatch,
    contains_pictograph,
)

from ..cv_anchors import delta_e_cie2000, hex_to_rgb, rgb_to_lab

_SLIVER_EXEMPT_ROLES = {'accent_bar', 'divider_line', 'connector_arrow', 'arrow_tag'}

_SLIVER_EXEMPT_GEOMS = {'line', 'upArrow', 'downArrow', 'leftArrow', 'rightArrow'}

import json  # noqa: E402


from .. import regional_gate as _legacy_ns

def evaluate_regional_gate(
    src_rgb: np.ndarray,
    render_rgb: np.ndarray,
    solved_measured: dict,
    asset_bundle: AssetBundle | dict | list[dict] | None,
    anchor_pack: CVAnchorPack | None,
    ir: dict | None,
    *,
    pptx_path: str | Path | None = None,
    slide: int = 1,
    work_dir: str | Path | None = None,
    office_text_lines: dict | None = None,
) -> dict:
    """Phase 5A deterministic 0-VLM regional self-check gate."""
    h, w = src_rgb.shape[:2]
    if render_rgb.shape[:2] != (h, w):
        rnd = cv2.resize(render_rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        rnd = render_rgb

    bp: NativeSlideBlueprint = solved_measured['blueprint']
    parent_of: dict[str, str] = solved_measured.get('parent_of') or {}
    host_of: dict[str, str] = solved_measured.get('host_of') or {}
    shape_styles: dict[str, dict] = solved_measured.get('shape_styles') or {}
    masks: dict[str, np.ndarray] = solved_measured.get('masks') or {}
    pack: CVAnchorPack | None = anchor_pack or solved_measured.get('anchor_pack')
    bundle = normalize_asset_bundle(asset_bundle, solved_measured)
    wdir = Path(work_dir) if work_dir is not None else None

    src_lab = rgb_to_lab(src_rgb)
    rnd_lab = rgb_to_lab(rnd)
    de_map = delta_e_cie2000(src_lab, rnd_lab)
    abs_diff_rgb = np.abs(src_rgb.astype(np.float32) - rnd.astype(np.float32))
    mae_map = abs_diff_rgb.mean(axis=2)
    max_ch_diff = abs_diff_rgb.max(axis=2)
    global_mae = float(mae_map.mean())

    sup_shapes = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
    sup_texts = set(bundle.suppressed_text_ids)
    raw_regions: list[FailingRegion] = []
    reg_seq = 1

    def _emit_region(
        bbox: Sequence[float],
        triggers: list[str],
        object_ids: list[str],
        mae_val: float = 0.0,
        de_val: float = 0.0,
    ) -> None:
        nonlocal reg_seq
        cb = _clip_xywh(bbox, w, h)
        if mae_val <= 0.0 or de_val <= 0.0:
            ix0, iy0 = int(cb[0]), int(cb[1])
            ix1, iy1 = min(w, int(math.ceil(cb[0] + cb[2]))), min(h, int(math.ceil(cb[1] + cb[3])))
            if ix1 > ix0 and iy1 > iy0:
                if mae_val <= 0.0:
                    mae_val = float(mae_map[iy0:iy1, ix0:ix1].mean())
                if de_val <= 0.0:
                    de_val = float(np.percentile(de_map[iy0:iy1, ix0:ix1], 95))
        raw_regions.append(FailingRegion(
            region_id=f'reg-{reg_seq:03d}',
            bbox=cb,
            triggers=list(dict.fromkeys(triggers)),
            object_ids=list(dict.fromkeys(object_ids)),
            mae=round(mae_val, 3),
            de2000_p95=round(de_val, 3),
        ))
        reg_seq += 1

    # 1. Lab Otsu Contrast Polarity & Pictograph Check on Text Nodes + Build Valid Glyph Mask
    glyph_mask = np.zeros((h, w), dtype=bool)
    fg_ink_union = masks.get('fg_ink_union')
    polarity_failures = 0
    pictograph_failures = 0
    source_rows = _legacy_ns._source_text_rows(bp, pack) if office_text_lines else {}
    office_wrap_ids = []
    card_overflows = _legacy_ns._office_card_overflows(solved_measured, office_text_lines, pack)
    ir_nodes_by_id = {str(n.get('id', '')): n for n in ((ir or {}).get('nodes') or [])}
    inspected = None
    if pptx_path is not None and Path(pptx_path).is_file():
        inspected = inspect_pptx(pptx_path, (w, h), slide=slide, source=src_rgb)
    active, owners, invalid_text = text_ownership(solved_measured, ir, inspected['objects'] if inspected else None)
    invalid_text -= sup_texts
    photo_nodes_z = {
        a.id: int(ir_nodes_by_id[a.id].get('z', 0))
        for a in bp.visual_assets
        if a.asset_kind == 'photo' and a.id in ir_nodes_by_id
    }

    for tn in (solved_measured.get('text_nodes') or []):
        tid = str(tn['id'])
        if tid in sup_texts:
            continue
        txt = str(tn.get('text') or '')
        rnd_bb = _clip_xywh(tn['bbox'], w, h)
        src_bb = _clip_xywh(tn.get('source_text_bbox') or tn.get('orig_bbox') or tn['bbox'], w, h)

        if tid in invalid_text:
            _emit_region(src_bb, ['unmatched_ocr'], [tid])
        if tid not in active:
            _, _, strokes, region = _legacy_ns._text_ink_region(src_lab, src_bb)
            glyph_mask[region] |= cv2.dilate(strokes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            continue
        t_trigs: list[str] = []
        displayed = (office_text_lines or {}).get(tid)
        if tid in card_overflows:
            t_trigs.append('text_outside_card')
        if displayed and tid in source_rows and len(displayed) > source_rows[tid]:
            t_trigs.append('extra_rendered_line')
            office_wrap_ids.append(tid)
        if contains_pictograph(txt):
            pictograph_failures += 1
            t_trigs.append('hallucinated_pictograph')

        glyph_regions = []
        if min(src_bb[2:]) >= 6 and min(rnd_bb[2:]) >= 6:
            L_fg_s, L_bg_s, src_strokes, src_region = _legacy_ns._text_ink_region(src_lab, src_bb)
            L_fg_r, L_bg_r, rnd_strokes, rnd_region = _legacy_ns._text_ink_region(rnd_lab, src_bb, tn)
            glyph_regions = [(src_region, src_strokes), (rnd_region, rnd_strokes)]
            src_delta = L_fg_s - L_bg_s
            if abs(src_delta) >= 14.0:
                pol_s = 1 if src_delta > 0 else -1
                contrast = _legacy_ns._visible_text_contrast(tn, L_fg_r, L_bg_r, pol_s)
                if contrast < min(18.0, 0.50 * abs(src_delta)):
                    polarity_failures += 1
                    t_trigs.append('contrast_polarity_inversion')

        # Check P10 photo z-order occlusion
        for ph_id, ph_z in photo_nodes_z.items():
            ph_spec = next((a for a in bp.visual_assets if a.id == ph_id), None)
            if ph_spec and _center_in(rnd_bb, ph_spec.bbox) and tid in ir_nodes_by_id:
                if int(ir_nodes_by_id[tid].get('z', 0)) < ph_z:
                    t_trigs.append('photo_overlay_occluded')

        if t_trigs:
            _emit_region(rnd_bb, t_trigs, [tid])
        else:
            # Valid text node -> mask its glyph stroke edges for container/tile surface MAE checks
            k5 = np.ones((5, 5), np.uint8)
            for region, strokes in glyph_regions:
                glyph_mask[region] |= cv2.dilate(strokes.astype(np.uint8), k5) > 0

    if fg_ink_union is not None and fg_ink_union.shape == (h, w) and pictograph_failures == 0 and polarity_failures == 0:
        glyph_mask |= cv2.dilate(fg_ink_union.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    # 2. Asset Cutout Quality, Clipped Edges (`raw_cut_edge_px > 0`), Hollowed Slots & Icon-vs-Parent Contrast
    bundle_by_id = {str(a['id']): a for a in bundle.assets if isinstance(a, dict) and 'id' in a}
    svec_nodes = {
        str(n['id'])[5:]: n
        for n in ((ir or {}).get('nodes') or [])
        if str(n.get('id', '')).startswith('svec-')
    }
    cut_edge_count = 0
    missing_asset_count = 0
    invisible_icon_count = 0
    hollowed_icon_count = 0

    for va in bp.visual_assets:
        a_rec = bundle_by_id.get(va.id)
        svec_node = svec_nodes.get(va.id)
        if a_rec is None and svec_node is None:
            if va.asset_kind in ('icon', 'logo', 'photo', 'embedded_ui'):
                missing_asset_count += 1
                _emit_region(va.bbox, ['missing_visual_asset'], [va.id])
            continue

        cur_bb = _clip_xywh(
            (a_rec.get('bbox') if a_rec and a_rec.get('bbox') else (svec_node['bbox'] if svec_node else va.bbox)),
            w,
            h,
        )
        a_trigs: list[str] = []

        # (a) Clipped border check
        raw_cut_px = int((a_rec or {}).get('raw_cut_edge_px', 0) or 0)
        if (a_rec or {}).get('border_clipped') is True:
            raw_cut_px = max(raw_cut_px, 3)
        if va.asset_kind in ('logo', 'icon') and raw_cut_px == 0:
            raw_cut_px = _legacy_ns._check_source_cut_edge_px(src_lab, cur_bb, fg_ink_union=fg_ink_union)
        if raw_cut_px > 0:
            cut_edge_count += 1
            a_trigs.append('raw_cut_edge')

        # (b) Hollowed / tiny icon check (`P07` 11x15px scraps)
        if va.asset_kind == 'icon':
            vx0, vy0 = max(0, int(va.bbox[0])), max(0, int(va.bbox[1]))
            vx1, vy1 = min(w, int(math.ceil(va.bbox[0] + va.bbox[2]))), min(h, int(math.ceil(va.bbox[1] + va.bbox[3])))
            src_slot_std = float(src_rgb[vy0:vy1, vx0:vx1].astype(np.float32).std()) if (vx1 > vx0 and vy1 > vy0) else 0.0
            slot_area = max(1.0, float(va.bbox[2]) * float(va.bbox[3]))
            ext_area = float(cur_bb[2]) * float(cur_bb[3])
            if src_slot_std >= 14.0 and (
                ext_area < 0.28 * slot_area
                or (min(cur_bb[2], cur_bb[3]) < 15.0 and min(va.bbox[2], va.bbox[3]) >= 22.0)
            ):
                hollowed_icon_count += 1
                a_trigs.append('hollowed_or_tiny_icon')

            # (c) Icon-vs-Parent `de2000 < 10.0` invisibility (`P02`, `P07`, `P09`)
            ix0, iy0 = int(cur_bb[0]), int(cur_bb[1])
            ix1, iy1 = min(w, int(math.ceil(cur_bb[0] + cur_bb[2]))), min(h, int(math.ceil(cur_bb[1] + cur_bb[3])))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4 and src_slot_std >= 16.0:
                pid = parent_of.get(va.id) or va.parent_id
                p_hex = str((shape_styles.get(pid or '') or {}).get('fill') or '')
                if len(p_hex) == 6:
                    parent_lab = rgb_to_lab(np.array(hex_to_rgb(p_hex), dtype=np.float32))
                else:
                    rx0_p, ry0_p = max(0, ix0 - 6), max(0, iy0 - 6)
                    rx1_p, ry1_p = min(w, ix1 + 6), min(h, iy1 + 6)
                    ring_m = np.ones((ry1_p - ry0_p, rx1_p - rx0_p), dtype=bool)
                    ring_m[(iy0 - ry0_p):(iy1 - ry0_p), (ix0 - rx0_p):(ix1 - rx0_p)] = False
                    parent_lab = (
                        np.median(rnd_lab[ry0_p:ry1_p, rx0_p:rx1_p][ring_m], axis=0)
                        if ring_m.any()
                        else np.median(rnd_lab[iy0:iy1, ix0:ix1].reshape(-1, 3), axis=0)
                    )
                if svec_node is not None and len(str(svec_node.get('fill') or '')) == 6:
                    ic_lab = rgb_to_lab(np.array(hex_to_rgb(str(svec_node['fill'])), dtype=np.float32))
                    ic_de = float(delta_e_cie2000(ic_lab, parent_lab))
                else:
                    de_sub = delta_e_cie2000(rnd_lab[iy0:iy1, ix0:ix1], parent_lab)
                    ic_de = float(np.percentile(de_sub, 85)) if de_sub.size else 0.0
                if ic_de < 10.0:
                    invisible_icon_count += 1
                    a_trigs.append('icon_parent_low_contrast')

        if a_trigs:
            oid_list = [va.id] + ([f'svec-{va.id}'] if svec_node is not None else [])
            _emit_region(cur_bb, a_trigs, oid_list)

    # 3. Object Bleed Windows (`parallel_office._node_bleed_margin_px`)
    high_obj_error_count = 0
    photo_boxes = [
        _clip_xywh(bundle_by_id[a.id]['bbox'] if a.id in bundle_by_id and bundle_by_id[a.id].get('bbox') else a.bbox, w, h)
        for a in bp.visual_assets
        if a.asset_kind in ('photo', 'embedded_ui')
    ]
    photo_mask = np.zeros((h, w), dtype=bool)
    for pb in photo_boxes:
        photo_mask[int(pb[1]):min(h, int(math.ceil(pb[1] + pb[3]))), int(pb[0]):min(w, int(math.ceil(pb[0] + pb[2])))] = True

    eval_nodes = list((ir or {}).get('nodes') or [])
    if not eval_nodes:
        for s in bp.shapes:
            if s.id not in sup_shapes:
                st = shape_styles.get(s.id) or {}
                eval_nodes.append({'id': s.id, 'type': 'shape', 'bbox': s.bbox, 'line': st.get('line'), 'shadow': st.get('shadow')})
        for a in bundle.assets:
            if isinstance(a, dict) and a.get('bbox'):
                eval_nodes.append({'id': a['id'], 'type': 'image', 'bbox': a['bbox']})

    for node in eval_nodes:
        ntype = node.get('type')
        nid = str(node.get('id', ''))
        if ntype == 'text' or nid in ('bg-clean', 'source-plate'):
            continue
        nb = node.get('bbox')
        if not nb or len(nb) != 4:
            continue
        if float(nb[2]) * float(nb[3]) >= 0.78 * (w * h):
            continue
        bleed = _node_bleed_margin_px(node)
        wx0 = max(0, int(math.floor(float(nb[0]))) - bleed)
        wy0 = max(0, int(math.floor(float(nb[1]))) - bleed)
        wx1 = min(w, int(math.ceil(float(nb[0]) + float(nb[2]))) + bleed)
        wy1 = min(h, int(math.ceil(float(nb[1]) + float(nb[3]))) + bleed)
        if wx1 - wx0 < 6 or wy1 - wy0 < 6:
            continue

        valid_m = ~glyph_mask[wy0:wy1, wx0:wx1]
        if ntype == 'shape':
            # Exclude enclosed photo interiors when scoring an outer container card
            valid_m = valid_m & (~photo_mask[wy0:wy1, wx0:wx1])
        if int(valid_m.sum()) < 16:
            continue

        obj_mae = float(mae_map[wy0:wy1, wx0:wx1][valid_m].mean())
        obj_de95 = float(np.percentile(de_map[wy0:wy1, wx0:wx1][valid_m], 95))
        obj_trigs: list[str] = []
        if obj_mae > 14.0 or obj_de95 > 18.0:
            high_obj_error_count += 1
            obj_trigs.append('high_object_visual_error')

        # Check if shape overlay on photo is occluded below photo z
        if ntype == 'shape':
            for ph_id, ph_z in photo_nodes_z.items():
                ph_spec = next((a for a in bp.visual_assets if a.id == ph_id), None)
                if ph_spec and (host_of.get(nid) == ph_id or _center_in(nb, ph_spec.bbox)):
                    if float(nb[2]) * float(nb[3]) < 0.65 * (ph_spec.bbox[2] * ph_spec.bbox[3]) and int(node.get('z', 0)) < ph_z:
                        obj_trigs.append('photo_overlay_occluded')

        if obj_trigs:
            _emit_region([wx0, wy0, wx1 - wx0, wy1 - wy0], obj_trigs, [nid], mae_val=obj_mae, de_val=obj_de95)

    # 4. Overlapping 240x180 (60px stride) Tile Grid
    tw_tile, th_tile, stride = min(240, w), min(180, h), 60
    xs = sorted(set(list(range(0, max(1, w - tw_tile + 1), stride)) + [max(0, w - tw_tile)]))
    ys = sorted(set(list(range(0, max(1, h - th_tile + 1), stride)) + [max(0, h - th_tile)]))
    tile_failures = 0
    all_obj_boxes = [(str(n.get('id', '')), n.get('bbox')) for n in eval_nodes if n.get('bbox')]

    for ty in ys:
        for tx in xs:
            tx1, ty1 = min(w, tx + tw_tile), min(h, ty + th_tile)
            valid_t = ~glyph_mask[ty:ty1, tx:tx1]
            if int(valid_t.sum()) < 64:
                continue
            t_mae = float(mae_map[ty:ty1, tx:tx1][valid_t].mean())
            t_de95 = float(np.percentile(de_map[ty:ty1, tx:tx1][valid_t], 95))
            severe_frac = float((max_ch_diff[ty:ty1, tx:tx1][valid_t] > 32.0).mean())
            if t_mae > 14.0 or (t_de95 > 18.0 and severe_frac >= 0.025):
                tile_failures += 1
                t_box = [float(tx), float(ty), float(tx1 - tx), float(ty1 - ty)]
                ov_ids = [oid for oid, ob in all_obj_boxes if oid and _inter_area(t_box, ob) > 0.0]
                _emit_region(t_box, ['high_tile_visual_error'], ov_ids, mae_val=t_mae, de_val=t_de95)

    # 5. Sibling `IoA > 0.08` Overlaps
    sibling_overlaps = _legacy_ns.compute_sibling_overlaps(solved_measured, bundle, ir=ir)
    for ov in sibling_overlaps:
        _emit_region(ov['bbox'], [ov['kind']], ov['ids'])

    # 6. Unmatched Non-Intrinsic OCR Lines
    unmatched_ocr_ids: list[str] = sorted(invalid_text)
    if pack is not None and pack.ocr_lines:
        ui_and_logo_boxes = [
            a.bbox for a in bp.visual_assets
            if a.asset_kind in ('embedded_ui', 'logo')
        ]
        if pack.theme.master_logo_bbox:
            ui_and_logo_boxes.append(pack.theme.master_logo_bbox)
        native_texts = [
            (tid, node['bbox'], normalized_label(node.get('text', '')), False)
            for tid, node in active.items()
            if tid not in sup_texts and tid not in invalid_text
        ]
        native_texts.extend(
            (node['id'], node.get('source_text_bbox') or node['bbox'], normalized_label(node['text']), True)
            for node in solved_measured.get('text_nodes', ())
            if node['id'] in owners and node['id'] not in invalid_text
        )
        for ln in pack.ocr_lines:
            if ln.intrinsic_hint or ln.suspect_icon_ocr or ln.score < 0.72:
                continue
            ref = normalized_label(ln.text)
            if not ref:
                continue
            lbb = ln.clean_bbox
            if any(_inter_area(lbb, ub) >= 0.55 * max(1.0, lbb[2] * lbb[3]) for ub in ui_and_logo_boxes):
                continue
            ref_core = ref.strip('•·●▪◆▶➤|丨｜')
            is_short_core = (2 <= len(ref_core) <= 6) and any(c.isalnum() for c in ref_core)
            matched_any = False
            for _, nbb, ntxt, field in native_texts:
                if _inter_area(lbb, nbb) <= 0.15 * max(1.0, lbb[2] * lbb[3]):
                    continue
                if field or re.fullmatch(r'[-+0-9.,%]+', ref):
                    if ref == ntxt:
                        matched_any = True
                        break
                    continue
                if is_short_core:
                    if ref_core in ntxt:
                        matched_any = True
                        break
                else:
                    ratio = sum(b.size for b in SequenceMatcher(None, ref, ntxt, autojunk=False).get_matching_blocks()) / max(1, len(ref))
                    if ratio >= 0.50:
                        matched_any = True
                        break
            if not matched_any:
                unmatched_ocr_ids.append(ln.id)
                _emit_region(lbb, ['unmatched_ocr'], [ln.id])

    # 7. `exploded_view` & Sliver Checks (`inspect_pptx` + IR/PNG direct check)
    ev_info = _legacy_ns._inspect_ir_and_assets_exploded_view(ir, bp, bundle, wdir)
    ev_info.setdefault('occluded_text_count', 0)
    ev_info.setdefault('occluded_text_names', [])
    if pptx_path is not None and Path(pptx_path).is_file():
        try:
            pptx_sc = inspected
            pev = pptx_sc.get('exploded_view') or {}
            ev_info['duplicate_backing_names'] = pev.get('duplicate_backing_names', [])
            ev_info['duplicate_backing_count'] = len(ev_info['duplicate_backing_names'])
            ev_info['nogrp_lock_count'] = max(ev_info['nogrp_lock_count'], int(pev.get('nogrp_lock_count', 0)))
            ev_info['ghost_png_count'] = max(ev_info['ghost_png_count'], int(pev.get('ghost_png_count', 0)))
            ev_info['washed_out_asset_count'] = max(ev_info['washed_out_asset_count'], int(pev.get('washed_out_asset_count', 0)))
            ev_info['text_punch_hole_count'] = max(ev_info['text_punch_hole_count'], int(pev.get('text_punch_hole_count', 0)))
            ev_info['occluded_text_count'] = max(ev_info['occluded_text_count'], int(pev.get('occluded_text_count', 0)))
            for gnm in pev.get('ghost_png_names') or []:
                if gnm not in ev_info['ghost_png_names']:
                    ev_info['ghost_png_names'].append(gnm)
            for pnm in pev.get('text_punch_hole_names') or []:
                if pnm not in ev_info['text_punch_hole_names']:
                    ev_info['text_punch_hole_names'].append(pnm)
            for onm in pev.get('occluded_text_names') or []:
                if onm not in ev_info['occluded_text_names']:
                    ev_info['occluded_text_names'].append(onm)
        except Exception as exc:
            ev_info['inspect_pptx_error'] = str(exc)

    layout = _legacy_ns._native_layout_conflicts(solved_measured, ir, office_text_lines)
    ev_info.update(layout)
    for pair in layout['text_on_text_overlap_pairs']:
        _emit_region((ir_nodes_by_id.get(pair[0]) or {}).get('bbox', [0, 0, 120, 48]), ['text_on_text_overlap'], pair)
    for name in layout['severe_card_overflow_names']:
        _emit_region((ir_nodes_by_id.get(name) or {}).get('bbox', [0, 0, 120, 48]), ['severe_card_overflow'], [name])

    for onm in ev_info['occluded_text_names']:
        n_o = ir_nodes_by_id.get(onm)
        _emit_region((n_o or {}).get('bbox') or [0, 0, 120, 48], ['exploded_view_occluded_text'], [onm])

    for name in ev_info['duplicate_backing_names']:
        node = ir_nodes_by_id.get(name) or bundle_by_id.get(name) or {}
        _emit_region(node.get('bbox') or [0,0,64,64], ['duplicate_backing'], [name])
    for gid in ev_info['ghost_png_names']:
        n_g = ir_nodes_by_id.get(gid) or bundle_by_id.get(gid)
        _emit_region((n_g or {}).get('bbox') or [0, 0, 64, 64], ['exploded_view_ghost_png'], [gid])
    for sid in ev_info['sliver_ids']:
        n_s = ir_nodes_by_id.get(sid) or bundle_by_id.get(sid)
        _emit_region((n_s or {}).get('bbox') or [0, 0, 32, 32], ['exploded_view_sliver'], [sid])
    for pid_h in ev_info['text_punch_hole_names']:
        n_p = ir_nodes_by_id.get(pid_h) or bundle_by_id.get(pid_h)
        _emit_region((n_p or {}).get('bbox') or [0, 0, 64, 64], ['exploded_view_text_punch_hole'], [pid_h])
    if ev_info['nogrp_lock_count'] > 0:
        _emit_region([0, 0, min(w, 320), min(h, 240)], ['exploded_view_nogrp_lock'], [])

    # Consolidate heavily overlapping `raw_regions` (`IoU >= 0.55` or identical object_ids)
    merged_regions: list[FailingRegion] = []
    for reg in raw_regions:
        placed = False
        for m in merged_regions:
            same_single_obj = bool(reg.object_ids and reg.object_ids == m.object_ids and 'high_tile_visual_error' not in reg.triggers)
            if same_single_obj or _iou(reg.bbox, m.bbox) >= 0.55:
                ux0 = min(m.bbox[0], reg.bbox[0])
                uy0 = min(m.bbox[1], reg.bbox[1])
                ux1 = max(m.bbox[0] + m.bbox[2], reg.bbox[0] + reg.bbox[2])
                uy1 = max(m.bbox[1] + m.bbox[3], reg.bbox[1] + reg.bbox[3])
                m.bbox = _clip_xywh([ux0, uy0, ux1 - ux0, uy1 - uy0], w, h)
                m.triggers = list(dict.fromkeys([*m.triggers, *reg.triggers]))
                m.object_ids = list(dict.fromkeys([*m.object_ids, *reg.object_ids]))
                m.mae = round(max(m.mae, reg.mae), 3)
                m.de2000_p95 = round(max(m.de2000_p95, reg.de2000_p95), 3)
                placed = True
                break
        if not placed:
            merged_regions.append(reg.model_copy(deep=True))

    merged_regions.sort(key=lambda r: (-r.mae, -r.de2000_p95, r.bbox[1], r.bbox[0]))
    for idx_r, r in enumerate(merged_regions, 1):
        r.region_id = f'reg-{idx_r:03d}'

    checks = {
        'inspect_pptx_error': ev_info.get('inspect_pptx_error'),
        'global_mae': round(global_mae, 3),
        'high_object_error_count': high_obj_error_count,
        'high_tile_error_count': tile_failures,
        'contrast_polarity_failures': polarity_failures,
        'extra_rendered_line_ids': office_wrap_ids,
        'text_outside_card_px': card_overflows,
        'hallucinated_pictograph_count': pictograph_failures,
        'raw_cut_edge_count': cut_edge_count,
        'missing_asset_count': missing_asset_count,
        'invisible_icon_count': invisible_icon_count,
        'hollowed_icon_count': hollowed_icon_count,
        'sibling_overlap_count': len(sibling_overlaps),
        'unmatched_ocr_count': len(unmatched_ocr_ids),
        'unmatched_ocr_ids': unmatched_ocr_ids,
        'exploded_view': ev_info,
    }
    return {
        'verdict': 'PASS' if not merged_regions else 'REVISE',
        'failing_regions': merged_regions,
        'global_mae': round(global_mae, 3),
        'checks': checks,
    }


__all__ = [name for name in globals() if not name.startswith("__") and name != "_legacy_ns"]
