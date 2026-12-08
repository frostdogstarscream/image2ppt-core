"""Style layout: solver."""
from __future__ import annotations
from .shape_grounding import (
    _ground_shape_anchors, _align_tier_frames, _recover_step_headers,
)
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..perception.cv_discovery import build_cv_anchor_pack
from ..perception.ocr_hygiene import clean_ocr_lines
from ..planning.sanitize_rules import _is_valid_ocr_typo_fix
from ..core.state import SlideState

from ..contracts import CVAnchorPack
from ..contracts import CleanedOCRLine
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import inter_area as _inter
from collections.abc import Sequence
import copy
import cv2
import hashlib
import math
import numpy as np
from .grid_alignment import (_align_isomorphic_shapes, _align_marks, _align_stacked_cards, _anchor_shapes_to_child_ocr, _normalize_multicolumn_table_layout, _snap_box_to_sobel, _snap_vivid_sphere_if_present)
from .typography_primitives import (_build_fg_ink_mask, _detect_section_tag_slant, _enforce_square_bbox, _is_locked, _measure_card_corner_radius, _pick_fonts)
from .typography_fit import (_calibrate_text_block, _collect_accent_bars, _collect_sibling_obstacles_for_text)
from .badge_composites import (_center_oval_pedestals, _complete_photo_overlay_pills, _complete_row_icon_pads, _convert_dropdown_chevrons_to_icons, _lock_row_card_composites, _normalize_icon_pads, _snap_bloated_badges, _snap_connector_arrows)
from .text_deoverlap import (_finalize_layout, _sync_text_styles_dict)
from .containment_dag import (_ground_source_boxes, _resolve_shape_children, _resolve_unified_host_dag)
from .scenery_and_runs import (_preserved_scenery_shells)
from .surface_sampling import (_sample_shape_style, _unify_grid_styles)
from .decorations import (measure_decoration)


def solve_style_and_layout(
    src_rgb: np.ndarray,
    anchor_pack: CVAnchorPack | None,
    blueprint: NativeSlideBlueprint,
    ocr_lines: Sequence[dict | CleanedOCRLine] | None,
    fonts_data: dict | None,
    *,
    masks: dict[str, np.ndarray] | None = None,
    ink_masks: dict[str, np.ndarray] | None = None,
    surface_rgb: np.ndarray | None = None,
    surface_settled_mask: np.ndarray | None = None,
    previous_decorations: dict | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    """Stage 2 Immutable Single-Pass Constraint Solver:
    - Deep-copies all caller inputs on entry (zero in-place mutation);
    - Grounds shapes/assets/texts to `CVAnchorPack` while preserving immutable `source_bboxes`;
    - Samples surfaces with pixel-level `fg_ink_mask` (zero light-theme/navy-blue hardcodes, `ds=0` on `C* < 6`);
    - Flags `shape_recon_suspect` on `<=160px` widgets (`DeltaE2000_p90 > 14.0` or `MAE > 18.0`);
    - Solves unified `host_of` (`shapes | photos`), bounded (`<=8px`) grid alignment, `1:1` circles,
      exact-chord obstacle slot partitioning, and polarity-adaptive typography."""
    h_img, w_img = src_rgb.shape[:2]
    src_lab = rgb_to_lab(src_rgb)

    # 1. Strict deep-copy immutability on entry
    bp = blueprint.model_copy(deep=True)
    lf: dict[str, set[str]] = {str(k): set(v) for k, v in (locked_fields or {}).items()}
    fonts_copy = copy.deepcopy(fonts_data) if fonts_data is not None else {}
    local_masks: dict[str, np.ndarray] = {}
    if masks:
        local_masks.update(masks)
    if ink_masks:
        local_masks.update(ink_masks)

    raw_ocr_dicts: list[dict] = []
    pack, ocr_by_id = _prepare_solver_ocr(
        ocr_lines, raw_ocr_dicts, anchor_pack, src_rgb, local_masks, h_img, w_img, bp,
    )

    # Bind explicit CV anchors where unlocked & capture immutable pre-layout `source_bboxes`
    source_bboxes = _ground_source_boxes(bp, pack, src_lab, w_img, h_img, lf, local_masks)

    # 2. Pixel-accurate `fg_ink_mask` (NEVER full rectangular text/emoji/icon boxes!)
    fg_ink_mask = _build_fg_ink_mask(src_rgb, src_lab, bp, pack, local_masks, ink_masks)
    surf_rgb = surface_rgb if isinstance(surface_rgb, np.ndarray) and surface_rgb.shape == src_rgb.shape else src_rgb
    surf_lab = rgb_to_lab(surf_rgb) if surf_rgb is not src_rgb else src_lab
    settled = surface_settled_mask if isinstance(surface_settled_mask, np.ndarray) and surface_settled_mask.shape == fg_ink_mask.shape else np.zeros_like(fg_ink_mask)
    surf_ink_mask = fg_ink_mask & ~settled.astype(bool)

    local_masks['fg_ink_mask'] = fg_ink_mask
    local_masks.setdefault('fg_ink_union', fg_ink_mask)

    # 3. Structural grounding, photo capsule recovery, slant (`+16px` ring), and Sobel/grid solving
    _convert_dropdown_chevrons_to_icons(bp, ocr_by_id, w_img, h_img, locked_fields=lf)
    _complete_photo_overlay_pills(bp, src_rgb, src_lab, fg_ink_mask, w_img, h_img)
    _anchor_shapes_to_child_ocr(bp, ocr_by_id, w_img, h_img, locked_fields=lf)
    _snap_bloated_badges(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)

    circle_badges = [cb for cb in bp.shapes if cb.role == 'circle_badge']
    grounded_sample_bboxes = _ground_shape_anchors(
        bp, lf, src_rgb, circle_badges, src_lab, w_img, h_img, fg_ink_mask, source_bboxes,
    )

    _complete_row_icon_pads(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)
    _align_isomorphic_shapes(bp.shapes, bp.visual_assets, bp.text_blocks, w_img, h_img, src_lab=src_lab,
                             fg_ink_mask=fg_ink_mask, source_bboxes=source_bboxes, locked_fields=lf)
    _center_oval_pedestals(bp, w_img, h_img, locked_fields=lf)
    _normalize_icon_pads(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)
    _lock_row_card_composites(bp, w_img, h_img, source_bboxes=source_bboxes, locked_fields=lf)

    _align_tier_frames(bp, lf, w_img, src_lab, fg_ink_mask, h_img)

    # Ensure newly synthesized shapes/assets have entries in `source_bboxes`
    for item_any in [*bp.shapes, *bp.visual_assets, *bp.text_blocks]:
        source_bboxes.setdefault(item_any.id, list(item_any.bbox))

    icon_specs, media_boxes = _recover_step_headers(
        bp, lf, w_img, h_img, surf_ink_mask, surf_lab, settled, source_bboxes,
    )

    shape_recon_suspect, shape_styles, decorations = _measure_solved_shapes(
        bp, lf, src_lab, source_bboxes, grounded_sample_bboxes, media_boxes, surf_rgb, surf_ink_mask,
        surf_lab, icon_specs, previous_decorations, ocr_by_id, w_img, h_img,
    )

    # 5. Unified containment DAG (`parent_of` + `host_of`) & joint obstacle typography calibration
    shape_by_id = {s.id: s for s in bp.shapes}
    parent_of = _resolve_shape_children(bp.shapes, bp.visual_assets, bp.text_blocks)
    host_of = _resolve_unified_host_dag(bp.shapes, bp.visual_assets, bp.text_blocks, parent_of=parent_of)
    shells = _preserved_scenery_shells(surf_rgb, surf_lab, bp, parent_of, shape_styles, decorations, surf_ink_mask, content_source=src_rgb)
    shell_shapes = [s for s in bp.shapes if s.id in shells]
    for block in bp.text_blocks:
        if block.parent_id in shells:
            host_of[block.id] = parent_of[block.id] = block.parent_id
    for asset in bp.visual_assets:
        if asset.asset_kind != 'icon' or asset.parent_id or parent_of.get(asset.id):
            continue
        ax, ay, aw, ah = asset.bbox
        adjacent = [
            s
            for s in shell_shapes
            if abs((ay + ah / 2) - (s.bbox[1] + s.bbox[3] / 2)) <= 0.55 * s.bbox[3]
            and max(s.bbox[0] - ax - aw, ax - s.bbox[0] - s.bbox[2]) <= 24
        ]
        if len(adjacent) == 1:
            host_of[asset.id] = parent_of[asset.id] = adjacent[0].id
    latin_font, ea_font = _pick_fonts(fonts_copy)
    accent_bar_shapes = _collect_accent_bars(bp.shapes)
    photo_ids = {a.id for a in bp.visual_assets if a.asset_kind == 'photo'}

    text_counts_by_parent: dict[str, int] = {}
    for t_c in bp.text_blocks:
        p_c = parent_of.get(t_c.id)
        if p_c:
            text_counts_by_parent[p_c] = text_counts_by_parent.get(p_c, 0) + 1

    text_nodes: list[dict] = []
    bullet_dot_drop_ids = _measure_text_and_bullets(
        bp, parent_of, shape_by_id, shape_styles, host_of, shells, text_counts_by_parent, text_nodes,
        src_rgb, src_lab, fg_ink_mask, ocr_by_id, accent_bar_shapes, w_img, h_img, latin_font, ea_font,
        fonts_copy, photo_ids, pack, lf,
    )
    if bullet_dot_drop_ids:
        bp.visual_assets = [va for va in bp.visual_assets if va.id not in bullet_dot_drop_ids]
        host_of = {k: v for k, v in host_of.items() if k not in bullet_dot_drop_ids}
        parent_of = {k: v for k, v in parent_of.items() if k not in bullet_dot_drop_ids}

    measured: dict = SlideState({
        'blueprint': bp,
        'parent_of': parent_of,
        'host_of': host_of,
        'shape_styles': shape_styles,
        'text_nodes': text_nodes,
        'text_styles': _sync_text_styles_dict(text_nodes),
        'source_bboxes': source_bboxes,
        'preserved_shell_shape_ids': shells,
        'shape_recon_suspect': shape_recon_suspect,
        'decorations': decorations,
        'masks': local_masks,
        'anchor_pack': pack,
        '_locked_fields': lf,
    })
    return _finalize_layout(measured, (w_img, h_img), source_rgb=src_rgb, surface_rgb=surf_rgb, surface_ink_mask=surf_ink_mask, locked_fields=lf)


def refine_and_measure(
    src_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    ocr_lines: Sequence[dict | CleanedOCRLine] | None = None,
    fonts_data: dict | None = None,
    *,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    ink_masks: dict[str, np.ndarray] | None = None,
    surface_rgb: np.ndarray | None = None,
    surface_settled_mask: np.ndarray | None = None,
    previous_decorations: dict | None = None,
    locked_fields: dict[str, set[str]] | None = None,
    fonts_manifest: dict | None = None,
) -> dict:
    """Backward-compatible wrapper delegating cleanly to `solve_style_and_layout`
    (auto-building `CVAnchorPack` when `anchor_pack is None`, zero caller input mutation)."""
    use_fonts = fonts_data if fonts_data is not None else fonts_manifest
    return solve_style_and_layout(
        src_rgb,
        anchor_pack,
        blueprint,
        ocr_lines,
        use_fonts,
        masks=masks,
        ink_masks=ink_masks,
        previous_decorations=previous_decorations,
        surface_rgb=surface_rgb,
        surface_settled_mask=surface_settled_mask,
        locked_fields=locked_fields,
    )


def _prepare_solver_ocr(ocr_lines, raw_ocr_dicts, anchor_pack, src_rgb, local_masks, h_img, w_img, bp):
    for idx_o, item in enumerate(ocr_lines or []):
        if isinstance(item, CleanedOCRLine):
            raw_ocr_dicts.append({
                'id': item.id,
                'text': item.text,
                'bbox': list(item.clean_bbox),
                'raw_bbox': list(item.raw_bbox),
                'score': float(item.score),
            })
        elif isinstance(item, dict):
            bb_o = item.get('clean_bbox') or item.get('bbox')
            if bb_o and len(bb_o) == 4:
                raw_ocr_dicts.append({
                    'id': str(item.get('id') or f'l{idx_o:03d}'),
                    'text': str(item.get('text') or ''),
                    'bbox': [float(v) for v in bb_o],
                    'raw_bbox': [float(v) for v in (item.get('bbox') or bb_o)],
                    'score': float(item.get('score', 1.0)),
                })

    if anchor_pack is None:
        pack, built_masks = build_cv_anchor_pack(src_rgb, raw_ocr_dicts)
        for k_m, v_m in built_masks.items():
            local_masks.setdefault(k_m, v_m)
    else:
        pack = anchor_pack.model_copy(deep=True)
        if 'fg_ink_union' not in local_masks and (pack.ocr_lines or raw_ocr_dicts):
            _, _, built_inks = clean_ocr_lines(
                src_rgb,
                raw_ocr_dicts or [{'id': x.id, 'text': x.text, 'bbox': x.clean_bbox, 'score': x.score} for x in pack.ocr_lines],
            )
            fg_u = np.zeros((h_img, w_img), dtype=bool)
            for ln_c in pack.ocr_lines:
                if not ln_c.intrinsic_hint and not ln_c.suspect_icon_ocr and ln_c.id in built_inks:
                    fg_u |= built_inks[ln_c.id]
            local_masks.update(built_inks)
            local_masks['fg_ink_union'] = fg_u

    from ..perception.ocr_hygiene import strip_surface_prefixes
    strip_surface_prefixes(pack.ocr_lines, src_rgb, [a.bbox for a in bp.visual_assets if a.asset_kind == "icon"])

    # Build unified clean OCR lookup table (`CleanedOCRLine.clean_bbox` preferred over raw glued boxes)
    ocr_by_id: dict[str, dict] = {}
    for d_o in raw_ocr_dicts:
        ocr_by_id[d_o['id']] = dict(d_o)
    for cln in pack.ocr_lines:
        ocr_by_id[cln.id] = {
            'id': cln.id,
            'text': cln.text,
            'bbox': list(cln.clean_bbox),
            'raw_bbox': list(cln.raw_bbox),
            'score': float(cln.score),
        }

    # Apply validated blueprint OCR corrections to local `ocr_by_id` without mutating inputs

    for corr in bp.ocr_corrections:
        if corr.ocr_id in ocr_by_id and corr.corrected_text and not corr.is_logo_brand:
            row = ocr_by_id[corr.ocr_id]
            if _is_valid_ocr_typo_fix(row['text'], corr.corrected_text, score=row['score']):
                row['text'] = corr.corrected_text.strip()
    for tb_c in bp.text_blocks:
        correction = tb_c.ocr_correction or tb_c.explicit_text
        if correction and len(tb_c.ocr_ids) == 1 and tb_c.ocr_ids[0] in ocr_by_id:
            row = ocr_by_id[tb_c.ocr_ids[0]]
            if _is_valid_ocr_typo_fix(row['text'], correction, score=row['score']):
                row['text'] = correction.strip()
    return pack, ocr_by_id


def _measure_solved_shapes(
    bp, lf, src_lab, source_bboxes, grounded_sample_bboxes, media_boxes, surf_rgb, surf_ink_mask,
    surf_lab, icon_specs, previous_decorations, ocr_by_id, w_img, h_img,
):
    # 4. Sample shape styles with pixel-level `fg_ink_mask` & flag `shape_recon_suspect` (`<=160px`)
    shape_styles: dict[str, dict] = {}
    shape_recon_suspect: dict[str, dict] = {}
    decorations = {}

    _align_stacked_cards(bp, lf)
    _align_marks(bp, src_lab, source_bboxes, grounded_sample_bboxes, lf)
    for s in bp.shapes:
        s_src_bb = source_bboxes.get(s.id)
        if s_src_bb and s.role in ('header_pill', 'banner', 'section_tag') and float(s.bbox[2]) >= 1.25 * max(1.0, float(s_src_bb[2])):
            s_samp_bb = s.bbox
        else:
            s_samp_bb = s_src_bb or grounded_sample_bboxes.get(s.id, s.bbox)
        s_area_c = max(1.0, float(s_samp_bb[2]) * float(s_samp_bb[3]))
        s_media_boxes = list(media_boxes)
        if s.role in ('card', 'subcard', 'outer_group_frame') and s_area_c >= 4000.0:
            for c_sh in bp.shapes:
                if c_sh.id == s.id or c_sh.role == 'outer_group_frame':
                    continue
                c_area = max(1.0, float(c_sh.bbox[2]) * float(c_sh.bbox[3]))
                if c_area <= 0.65 * s_area_c and _inter(c_sh.bbox, s_samp_bb) >= 0.65 * c_area:
                    s_media_boxes.append(list(c_sh.bbox))
        st_dict, suspect = _sample_shape_style(
            surf_rgb,
            s,
            surf_ink_mask,
            sample_bbox=s_samp_bb,
            measure_outline=s.role not in ('card','subcard'),
            src_lab=surf_lab,
            icons=icon_specs,
            media_boxes=s_media_boxes,
            locked_fields=lf,
        )
        decorations[s.id] = measure_decoration(surf_rgb, s, bp, surf_ink_mask, st_dict,
                                               (previous_decorations or {}).get(s.id), lf)
        shape_styles[s.id] = st_dict
        if suspect is not None:
            shape_recon_suspect[s.id] = suspect

    _unify_grid_styles(bp.shapes, shape_styles, locked_fields=lf)
    for shape in bp.shapes:
        style = shape_styles[shape.id]
        record = decorations[shape.id]
        removed_shadow = bool(record.get('shadow')) and not style.get('shadow')
        if record['fill'] != style.get('fill') or record.get('fill_gradient') != style.get('fill_gradient'):
            decorations[shape.id] = measure_decoration(surf_rgb, shape, bp, surf_ink_mask, style, locks=lf)
        if removed_shadow:
            style.pop('shadow', None)
            decorations[shape.id].pop('shadow', None)
            decorations[shape.id].pop('fitted_shadow', None)
            if not style.get('line'):
                decorations[shape.id]['local_bool_mask'] = np.empty((0, 0), dtype=bool)
                decorations[shape.id]['roi_bbox'] = (0, 0, 0, 0)
                decorations[shape.id]['digest'] = hashlib.sha256(b'').hexdigest()

    from ..planning.container_envelope import enforce_envelopes, prune_empty_containers
    enforce_envelopes(bp, ocr_by_id, w_img, h_img, lf)
    prune_empty_containers(bp, src_lab)
    return shape_recon_suspect, shape_styles, decorations


def _measure_text_and_bullets(
    bp, parent_of, shape_by_id, shape_styles, host_of, shells, text_counts_by_parent, text_nodes,
    src_rgb, src_lab, fg_ink_mask, ocr_by_id, accent_bar_shapes, w_img, h_img, latin_font, ea_font,
    fonts_copy, photo_ids, pack, lf,
):
    for tb in bp.text_blocks:
        pid = parent_of.get(tb.id)
        enc_shape = shape_by_id.get(pid) if pid else None
        enc_style = shape_styles.get(pid) if pid else None
        same_parent_peers, _ = _collect_sibling_obstacles_for_text(tb, pid, enc_shape, host_of, parent_of, bp)
        if pid in shells:
            same_parent_peers.extend(
                a.bbox for a in bp.visual_assets if a.asset_kind in ('photo', 'embedded_ui', 'icon')
            )
        t_count = text_counts_by_parent.get(pid or '', 1)
        sole_in_card = bool(enc_shape is not None and enc_shape.role == 'card' and t_count == 1 and not same_parent_peers)
        text_nodes.append(
            _calibrate_text_block(
                src_rgb,
                src_lab,
                fg_ink_mask,
                tb,
                ocr_by_id,
                enc_shape,
                enc_style,
                same_parent_peers,
                accent_bar_shapes,
                (w_img, h_img),
                latin_font,
                ea_font,
                font_faces=fonts_copy.get('fonts', []),
                host_of=host_of,
                shape_by_id=shape_by_id,
                shape_styles=shape_styles,
                photo_ids=photo_ids,
                theme=pack.theme,
                preserved_shell=pid in shells,
                gutter_icons=[
                    a.bbox
                    for a in bp.visual_assets
                    if a.asset_kind == 'icon'
                    and max(a.bbox[2:]) >= 18
                    and tb.bbox[0] - 80 <= a.bbox[0]
                    and a.bbox[0] + a.bbox[2] <= tb.bbox[0] + 20
                    and min(tb.bbox[1] + tb.bbox[3], a.bbox[1] + a.bbox[3]) > max(tb.bbox[1], a.bbox[1])
                ],
                sole_text_in_card=sole_in_card,
                text_count_in_parent=t_count,
                locked_fields=lf,
            )
        )

    # Deduplicate tiny VLM-emitted bullet-dot icon assets against native <a:buChar> paragraphs
    bullet_dot_drop_ids: set[str] = set()
    tb_by_id_dedup = {tb.id: tb for tb in bp.text_blocks}
    for tn in text_nodes:
        if not any('bullet' in p for p in (tn.get('paragraphs') or ())):
            continue
        tb_d = tb_by_id_dedup.get(tn['id'])
        src_bb = (tb_d.bbox if tb_d is not None else tn.get('source_text_bbox')) or tn['bbox']
        sx0, sy0, _, sh_d = [float(v) for v in src_bb]
        for va in bp.visual_assets:
            if va.asset_kind != 'icon' or va.id.startswith('va_dd_'):
                continue
            if va.bbox[2] <= 18.0 and va.bbox[3] <= 18.0:
                vx0, vy0, vw, vh = [float(v) for v in va.bbox]
                in_gutter_x = (sx0 - 48.0) <= vx0 and (vx0 + vw) <= (sx0 + 12.0)
                ov_y_dot = min(sy0 + sh_d + 8.0, vy0 + vh) - max(sy0 - 4.0, vy0)
                if in_gutter_x and ov_y_dot >= 0.5 * vh:
                    bullet_dot_drop_ids.add(va.id)
                    if pack is not None:
                        pack.stripped_bullet_boxes.append(list(va.bbox))
    return bullet_dot_drop_ids
