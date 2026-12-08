"""Style layout: solver."""
from __future__ import annotations
from ..core.state import SlideState

from ..contracts import CVAnchorPack
from ..contracts import CleanedOCRLine
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import inter_area as _inter
from ..cv_anchors import build_cv_anchor_pack
from ..cv_anchors import clean_ocr_lines
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import rgb_to_lab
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
    from ..blueprint import _is_valid_ocr_typo_fix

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
    for s in bp.shapes:
        if (s.role == 'section_tag' and s.bbox[1] < 160.0 and s.bbox[2] > s.bbox[3] * 1.6) or s.geometry == 'parallelogram':
            if not _is_locked(lf, s.id, 'geometry'):
                slant_px = _detect_section_tag_slant(src_rgb, s.bbox)
                if slant_px is not None:
                    s.geometry = 'parallelogram'
                    if not _is_locked(lf, s.id, 'adj_px'):
                        s.adj_px = slant_px
                elif s.role == 'section_tag' and s.geometry != 'round2SameRect':
                    s.geometry = 'round2DiagRect'
        elif s.role == 'card' and s.geometry == 'roundRect' and s.corner_radius_px is None and s.bbox[3] <= 180.0:
            if not _is_locked(lf, s.id, 'corner_radius_px'):
                has_left_badge = any(
                    cb.bbox[0] < s.bbox[0] + s.bbox[3] * 0.45
                    and cb.bbox[0] + cb.bbox[2] > s.bbox[0] - 20.0
                    and (min(cb.bbox[1] + cb.bbox[3], s.bbox[1] + s.bbox[3]) - max(cb.bbox[1], s.bbox[1])) >= 0.45 * min(cb.bbox[3], s.bbox[3])
                    for cb in circle_badges
                )
                if has_left_badge:
                    s.corner_radius_px = round(min(s.bbox[2], s.bbox[3]) * 0.48, 1)
                else:
                    meas_r = _measure_card_corner_radius(src_rgb, s.bbox, src_lab=src_lab)
                    if meas_r is not None:
                        s.corner_radius_px = meas_r

    _normalize_multicolumn_table_layout(bp, w_img, h_img, src_lab=src_lab, locked_fields=lf)

    gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    grounded_sample_bboxes: dict[str, list[float]] = {}
    for s in bp.shapes:
        if _is_locked(lf, s.id, 'bbox') or s.bbox_source == 'cv_anchor' or s.id.startswith('sh_ppill_'):
            if s.role == 'circle_badge' and s.geometry == 'ellipse' and not _is_locked(lf, s.id, 'bbox'):
                s.bbox = _enforce_square_bbox(s.bbox, w_img, h_img)
            grounded_sample_bboxes[s.id] = list(s.bbox)
            continue
        if s.role in ('card', 'subcard', 'header_pill', 'banner', 'outer_group_frame', 'dropdown_box') and s.geometry in ('rect', 'roundRect', 'round2SameRect'):
            orig_box = list(s.bbox)
            snapped = _snap_box_to_sobel(gray, orig_box, max_shift=8)
            if s.role in ('header_pill', 'banner') and snapped[3] < max(34.0, orig_box[3] * 0.80):
                snapped = [snapped[0], orig_box[1], snapped[2], orig_box[3]]
            elif s.role == 'dropdown_box' and snapped[3] < max(46.0, orig_box[3] * 0.88):
                snapped = [snapped[0], orig_box[1], snapped[2], orig_box[3]]
            elif s.role == 'card' and orig_box[3] <= 76.0 and snapped[3] < max(56.0, orig_box[3] * 0.90):
                snapped = [snapped[0], orig_box[1], snapped[2], orig_box[3]]
            s.bbox = snapped
        elif s.role == 'circle_badge' and s.geometry == 'ellipse':
            s.bbox = _snap_vivid_sphere_if_present(src_rgb, src_lab, s.bbox, fg_ink_mask=fg_ink_mask)
            source_bboxes[s.id] = list(s.bbox)
        grounded_sample_bboxes[s.id] = list(s.bbox)

    # Recover outer circular pad ring when a `circle_badge` was tightly boxed onto its enclosed child `icon` (`s_pad_300`)
    for s in bp.shapes:
        if s.role != 'circle_badge' or s.geometry != 'ellipse' or _is_locked(lf, s.id, 'bbox'):
            continue
        c_ics = [
            va_c for va_c in bp.visual_assets
            if va_c.asset_kind == 'icon' and (va_c.parent_id == s.id or _center_in(va_c.bbox, s.bbox))
        ]
        if len(c_ics) != 1:
            continue
        va_c = c_ics[0]
        s_area_c = max(1.0, float(s.bbox[2]) * float(s.bbox[3]))
        va_area_c = float(va_c.bbox[2]) * float(va_c.bbox[3])
        va_d = max(float(va_c.bbox[2]), float(va_c.bbox[3]))
        s_d = max(float(s.bbox[2]), float(s.bbox[3]))
        if va_area_c < 0.55 * s_area_c and va_d < 0.74 * s_d:
            continue
        icx_c = float(va_c.bbox[0]) + 0.5 * float(va_c.bbox[2])
        icy_c = float(va_c.bbox[1]) + 0.5 * float(va_c.bbox[3])
        max_scan_r = int(round(0.5 * (va_d + 40.0))) + 14
        wx0_c, wy0_c = max(0, int(round(icx_c)) - max_scan_r), max(0, int(round(icy_c)) - max_scan_r)
        wx1_c, wy1_c = min(w_img, int(round(icx_c)) + max_scan_r), min(h_img, int(round(icy_c)) + max_scan_r)
        if wx1_c - wx0_c < 28 or wy1_c - wy0_c < 28:
            continue
        sub_l = src_lab[wy0_c:wy1_c, wx0_c:wx1_c]
        sub_no_ink = ~fg_ink_mask[wy0_c:wy1_c, wx0_c:wx1_c]
        gy_c, gx_c = np.mgrid[wy0_c:wy1_c, wx0_c:wx1_c]
        rr_c = np.hypot(gx_c.astype(np.float32) - icx_c, gy_c.astype(np.float32) - icy_c)
        ic_r_core = 0.52 * va_d
        ic_pts_m = rr_c <= max(4.0, 0.45 * va_d)
        ic_med_l = np.median(sub_l[ic_pts_m], axis=0) if int(ic_pts_m.sum()) >= 8 else None
        best_pad_r: float | None = None
        best_pad_de = 0.0
        r_start = max(int(round(ic_r_core + 6.0)), int(round(0.5 * s_d + 2.0)))
        r_stop = int(round(0.5 * (va_d + 38.0))) + 1
        for cand_r in range(r_start, max(r_start, r_stop), 2):
            in_m = (rr_c >= ic_r_core + 2.0) & (rr_c <= cand_r - 2.0) & sub_no_ink
            out_m = (rr_c >= cand_r + 3.0) & (rr_c <= cand_r + 12.0) & sub_no_ink
            if int(in_m.sum()) < 20 or int(out_m.sum()) < 20:
                continue
            in_pts_c = sub_l[in_m]
            out_pts_c = sub_l[out_m]
            in_med_c = np.median(in_pts_c, axis=0)
            out_med_c = np.median(out_pts_c, axis=0)
            iqr_c = float(np.percentile(in_pts_c[:, 0], 80) - np.percentile(in_pts_c[:, 0], 20))
            if iqr_c > 16.0:
                continue
            if ic_med_l is not None and float(delta_e_cie2000(in_med_c, ic_med_l)) < 6.0:
                continue
            de_step_c = float(delta_e_cie2000(in_med_c, out_med_c))
            bdr_m_c = (rr_c >= cand_r - 2.0) & (rr_c <= cand_r + 2.0) & sub_no_ink
            de_bdr_c = float(delta_e_cie2000(np.median(sub_l[bdr_m_c], axis=0), out_med_c)) if int(bdr_m_c.sum()) >= 12 else 0.0
            score_c = max(de_step_c, de_bdr_c)
            if score_c >= 2.6 and score_c > best_pad_de:
                best_pad_de = score_c
                best_pad_r = float(cand_r)
        if best_pad_r is not None and 2.0 * best_pad_r > s_d + 4.0:
            s.bbox = _enforce_square_bbox([icx_c - best_pad_r, icy_c - best_pad_r, 2.0 * best_pad_r, 2.0 * best_pad_r], w_img, h_img)
            s.bbox_source = 'vlm_fallback'
            grounded_sample_bboxes[s.id] = list(s.bbox)
            source_bboxes[s.id] = list(s.bbox)

    _complete_row_icon_pads(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)
    _align_isomorphic_shapes(bp.shapes, bp.visual_assets, bp.text_blocks, w_img, h_img, src_lab=src_lab,
                             fg_ink_mask=fg_ink_mask, source_bboxes=source_bboxes, locked_fields=lf)
    _center_oval_pedestals(bp, w_img, h_img, locked_fields=lf)
    _normalize_icon_pads(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)
    _lock_row_card_composites(bp, w_img, h_img, source_bboxes=source_bboxes, locked_fields=lf)

    # Straddling tier header_pills & outer_group_frame coordination
    tier_pills = [s for s in bp.shapes if s.role == 'header_pill']
    outer_frames = [s for s in bp.shapes if s.role == 'outer_group_frame']
    for tp in tier_pills:
        for o in outer_frames:
            if (
                (min(tp.bbox[0] + tp.bbox[2], o.bbox[0] + o.bbox[2]) - max(tp.bbox[0], o.bbox[0])) >= 40.0
                and abs(tp.bbox[1] - o.bbox[1]) <= 36.0
            ):
                tp_tbs = [
                    t for t in bp.text_blocks
                    if t.parent_id == tp.id or _inter(t.bbox, tp.bbox) >= 0.35 * max(1.0, t.bbox[2] * t.bbox[3])
                ]
                if tp_tbs and not _is_locked(lf, tp.id, 'bbox'):
                    t_cy = 0.5 * (min(t.bbox[1] for t in tp_tbs) + max(t.bbox[1] + t.bbox[3] for t in tp_tbs))
                    tp.bbox[1] = round(max(0.0, t_cy - tp.bbox[3] * 0.5), 1)
                if not _is_locked(lf, o.id, 'bbox'):
                    o_bottom = o.bbox[1] + o.bbox[3]
                    new_oy0 = round(tp.bbox[1] + tp.bbox[3] * 0.42, 1)
                    if o_bottom - new_oy0 >= 60.0:
                        o.bbox[1] = new_oy0
                        o.bbox[3] = round(o_bottom - new_oy0, 1)
                tp_cx = tp.bbox[0] + tp.bbox[2] * 0.5
                o_cx = o.bbox[0] + o.bbox[2] * 0.5
                if not _is_locked(lf, tp.id, 'bbox') and tp.bbox[2] >= 120.0 and o.bbox[2] >= 400.0 and abs(tp_cx - o_cx) <= 110.0:
                    tp.bbox[0] = round(max(0.0, min(float(w_img) - tp.bbox[2], o_cx - tp.bbox[2] * 0.5)), 1)

    _snap_connector_arrows(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)

    tier_pills = [s for s in bp.shapes if s.role == 'header_pill']
    outer_frames = [s for s in bp.shapes if s.role == 'outer_group_frame']
    subcards = sorted([s for s in bp.shapes if s.role in ('card', 'subcard') and s.bbox[2] < 0.65 * w_img], key=lambda m: (m.bbox[1], m.bbox[0]))
    sub_rows: list[list[NativeShapeSpec]] = []
    for s in subcards:
        placed = False
        for row in sub_rows:
            if abs(s.bbox[1] - row[0].bbox[1]) <= 14.0 and s.role == row[0].role:
                row.append(s)
                placed = True
                break
        if not placed:
            sub_rows.append([s])
    for row in sub_rows:
        max_dy = max(
            (
                (tp.bbox[1] + tp.bbox[3] + 5.0) - s.bbox[1]
                for s in row
                for tp in tier_pills
                if (min(s.bbox[0] + s.bbox[2], tp.bbox[0] + tp.bbox[2]) - max(s.bbox[0], tp.bbox[0])) > 20.0
                and tp.bbox[1] < s.bbox[1] < tp.bbox[1] + tp.bbox[3] + 5.0
            ),
            default=0.0,
        )
        if 0.0 < max_dy <= 32.0 and min(s.bbox[3] for s in row) - max_dy >= 60.0:
            for s in row:
                if _is_locked(lf, s.id, 'bbox'):
                    continue
                new_sy = round(s.bbox[1] + max_dy, 1)
                kid_bot = max((tb.bbox[1] + tb.bbox[3] + 10.0 for tb in bp.text_blocks if tb.parent_id == s.id), default=s.bbox[1] + s.bbox[3])
                new_ey = max(s.bbox[1] + s.bbox[3], kid_bot)
                s.bbox = _clip_box([s.bbox[0], new_sy, s.bbox[2], max(60.0, new_ey - new_sy)], w_img, h_img)

    frame_boxes = {frame.id: list(frame.bbox) for frame in outer_frames}
    consensus_boxes = dict(frame_boxes)
    for o in outer_frames:
        original = frame_boxes[o.id]
        peers = [box for ident, box in consensus_boxes.items() if box[2] >= .50 * w_img
                 and original[2] >= .50 * w_img and abs(box[0] - original[0]) <= 24
                 and (ident == o.id or min(box[1] + box[3], original[1] + original[3])
                      <= max(box[1], original[1]))]
        if _is_locked(lf, o.id, 'bbox'):
            continue
        if len(peers) >= 2:
            left = float(np.median([box[0] for box in peers]))
            right = float(np.median([box[0] + box[2] for box in peers]))
            agree = sum(abs(box[0] + box[2] - right) <= 24 for box in peers)
            if agree >= .60 * len(peers) and abs(right - (original[0] + original[2])) <= .25 * original[2]:
                o.bbox = _clip_box([left, original[1], right - left, original[3]], w_img, h_img)
                frame_boxes[o.id] = list(o.bbox)
                original = frame_boxes[o.id]
        o_kids = []
        for child in bp.shapes:
            if child.id == o.id or child.role not in ('card', 'subcard', 'banner', 'header_pill', 'section_tag'):
                continue
            if child.parent_id not in (None, o.id):
                continue
            if child.parent_id is None:
                center_y = child.bbox[1] + child.bbox[3] / 2
                if not original[1] <= center_y <= original[1] + original[3]:
                    continue
                if any(ident != o.id and _center_in(child.bbox, box) for ident, box in frame_boxes.items()):
                    continue
            if min(child.bbox[1] + child.bbox[3], o.bbox[1] + o.bbox[3]) <= max(child.bbox[1], o.bbox[1]):
                continue
            if min(child.bbox[0] + child.bbox[2], o.bbox[0] + o.bbox[2]) - max(child.bbox[0], o.bbox[0]) >= 40:
                o_kids.append(child)
        if o_kids:
            need_x1 = max(c.bbox[0] + c.bbox[2] for c in o_kids) + 12.0
            need_y1 = max(c.bbox[1] + c.bbox[3] for c in o_kids) + 12.0
            for ident, peer in frame_boxes.items():
                if ident == o.id:
                    continue
                if peer[0] >= original[0] + original[2] and min(need_y1, peer[1] + peer[3]) > max(o.bbox[1], peer[1]):
                    need_x1 = min(need_x1, peer[0])
                if peer[1] >= original[1] + original[3] and min(need_x1, peer[0] + peer[2]) > max(o.bbox[0], peer[0]):
                    need_y1 = min(need_y1, peer[1])
            if o.bbox[0] + o.bbox[2] < need_x1 <= min(w_img, o.bbox[0] + 1.25 * o.bbox[2]):
                o.bbox[2] = need_x1 - o.bbox[0]
            if need_y1 > o.bbox[1] + o.bbox[3]:
                o.bbox = _clip_box([o.bbox[0], o.bbox[1], o.bbox[2], need_y1 - o.bbox[1]], w_img, h_img)

    # Ensure newly synthesized shapes/assets have entries in `source_bboxes`
    for item_any in [*bp.shapes, *bp.visual_assets, *bp.text_blocks]:
        source_bboxes.setdefault(item_any.id, list(item_any.bbox))

    # 3b. Separate crisp two-zone step-header + flat-body cards (e.g. `unseen_jiandu P01 s_col1..5` + narrow `s_hdr1..5`)
    icon_specs = [va for va in bp.visual_assets if va.asset_kind == 'icon']
    media_boxes = [list(va.bbox) for va in bp.visual_assets if va.asset_kind in ('photo', 'embedded_ui')]
    used_shape_ids = {s.id for s in bp.shapes}
    added_hdr_shapes: list[NativeShapeSpec] = []
    for s in bp.shapes:
        if s.role != 'card' or s.bbox[2] < 140.0 or s.bbox[3] < 160.0 or _is_locked(lf, s.id, 'bbox'):
            continue
        sx0 = max(0, int(round(s.bbox[0])))
        sy0 = max(0, int(round(s.bbox[1])))
        sx1 = min(w_img, int(round(s.bbox[0] + s.bbox[2])))
        sy1 = min(h_img, int(round(s.bbox[1] + s.bbox[3])))
        sw_i, sh_i = sx1 - sx0, sy1 - sy0
        if sw_i < 120 or sh_i < 160:
            continue
        excl_card = surf_ink_mask[sy0:sy1, sx0:sx1].copy()
        for mb in media_boxes:
            mx0 = max(0, int(math.floor(mb[0])) - sx0)
            my0 = max(0, int(math.floor(mb[1])) - sy0)
            mx1 = min(sw_i, int(math.ceil(mb[0] + mb[2])) - sx0)
            my1 = min(sh_i, int(math.ceil(mb[1] + mb[3])) - sy0)
            if mx1 > mx0 and my1 > my0:
                excl_card[my0:my1, mx0:mx1] = True
        sub_lab_c = surf_lab[sy0:sy1, sx0:sx1]
        y_b0, y_b1 = int(round(0.32 * sh_i)), int(round(0.94 * sh_i))
        body_clean = ~excl_card[y_b0:y_b1, 8:max(9, sw_i - 8)]
        if int(body_clean.sum()) < 80:
            continue
        body_pts = sub_lab_c[y_b0:y_b1, 8:max(9, sw_i - 8)][body_clean]
        body_med_lab = np.median(body_pts, axis=0)
        # Rows of glyphs and icons can occupy a minority of a flat card body.
        if float(np.percentile(delta_e_cie2000(body_pts, body_med_lab), 75)) > 6.5:
            continue
        max_top_h = min(104, int(round(0.28 * sh_i)))
        hdr_h_det = 0
        for tb in bp.text_blocks:
            tx, ty, tw, th = tb.bbox
            local_settled = settled[max(0, int(ty)):max(0, int(ty+th)), max(0, int(tx)):max(0, int(tx+tw))]
            if local_settled.size and local_settled.mean() >= .9:
                continue
            if _inter(tb.bbox, [sx0, sy0, sw_i, max_top_h]) > 0:
                excl_card[max(0, math.floor(ty) - sy0):max(0, math.ceil(ty + th) - sy0),
                          max(0, math.floor(tx) - sx0):max(0, math.ceil(tx + tw) - sx0)] = True
        reference_row = np.median(sub_lab_c[6:12, 8:sw_i - 8], axis=0)
        for ry_c in range(6, max_top_h + 12):
            if ry_c >= sh_i - 24:
                break
            row_m = ~excl_card[ry_c, 8:max(9, sw_i - 8)]
            if int(row_m.sum()) < max(16, int(0.18 * sw_i)):
                break
            r_pts = sub_lab_c[ry_c, 8:max(9, sw_i - 8)][row_m]
            r_de = delta_e_cie2000(r_pts, body_med_lab)
            same_band = delta_e_cie2000(r_pts, reference_row[row_m]) <= 18.0
            if float((r_de >= 12.0).mean()) >= 0.80 and same_band.mean() >= 0.65:
                hdr_h_det = ry_c + 1
            else:
                break
        if hdr_h_det < 28 or hdr_h_det > max_top_h:
            continue
        post_m = ~excl_card[hdr_h_det + 4:min(sh_i, hdr_h_det + 22), 8:max(9, sw_i - 8)]
        media_below = any(
            abs(my - (sy0 + hdr_h_det)) <= 16
            and min(sx1, mx + mw) - max(sx0, mx) >= 0.75 * sw_i
            for mx, my, mw, _ in media_boxes
        )
        if not media_below:
            if int(post_m.sum()) < 24:
                continue
            post_de = delta_e_cie2000(sub_lab_c[hdr_h_det + 4:min(sh_i, hdr_h_det + 22), 8:sw_i - 8][post_m], body_med_lab)
            if np.median(post_de) > 6.5:
                continue
        existing_hp = next(
            (
                hp for hp in bp.shapes
                if hp.id != s.id
                and hp.role in ('header_pill', 'banner', 'section_tag')
                and abs(hp.bbox[1] - s.bbox[1]) <= 24.0
                and hp.bbox[1] + hp.bbox[3] <= s.bbox[1] + float(hdr_h_det) + 14.0
                and s.bbox[0] - 8.0 <= hp.bbox[0]
                and hp.bbox[0] + hp.bbox[2] <= s.bbox[0] + s.bbox[2] + 8.0
            ),
            None,
        )
        # A grounded proposal can include a page gutter. Measure the sustained
        # colored columns inside the band, away from its rounded top corners.
        band_slice = slice(max(6, hdr_h_det // 3), hdr_h_det - 3)
        valid = ~excl_card[band_slice]
        visible = (delta_e_cie2000(sub_lab_c[band_slice], body_med_lab) >= 12.0) & valid
        hits = (valid.sum(axis=0) >= 3) & (visible.sum(axis=0) >= 0.65 * valid.sum(axis=0))
        runs = np.flatnonzero(np.convolve(hits.astype(int), np.ones(5, dtype=int), mode='valid') == 5)
        left, right = sx0, sx1
        if len(runs) and runs[-1] + 5 - runs[0] >= 0.75 * sw_i:
            left, right = sx0 + int(runs[0]), sx0 + int(runs[-1]) + 5
            if media_below and any(
                abs(my - (sy0 + hdr_h_det)) <= 16 and abs(mx - left) <= 6 and abs(mx + mw - right) <= 6
                for mx, my, mw, _ in media_boxes
            ):
                s.bbox = [float(left), s.bbox[1], float(right - left), s.bbox[3]]
                source_bboxes[s.id] = list(s.bbox)
        new_hdr_bb = [float(left), float(sy0), float(right - left), float(hdr_h_det)]
        if existing_hp is not None:
            if not _is_locked(lf, existing_hp.id, 'bbox') and existing_hp.bbox[2] < 0.88 * s.bbox[2]:
                existing_hp.bbox = list(new_hdr_bb)
                if s.geometry == 'roundRect':
                    existing_hp.geometry = 'round2SameRect'
                existing_hp.fill_mode = 'linear_gradient'
                source_bboxes[existing_hp.id] = list(new_hdr_bb)
        else:
            has_top_text = any(
                tb.bbox[1] >= s.bbox[1] - 4.0
                and tb.bbox[1] + tb.bbox[3] <= s.bbox[1] + float(hdr_h_det) + 8.0
                and _inter(tb.bbox, new_hdr_bb) >= 0.50 * max(1.0, tb.bbox[2] * tb.bbox[3])
                for tb in bp.text_blocks
            )
            if has_top_text:
                nid_h = f'sh_hdr_{s.id}'
                while nid_h in used_shape_ids:
                    nid_h += '_h'
                used_shape_ids.add(nid_h)
                new_hp = NativeShapeSpec(
                    id=nid_h,
                    role='header_pill',
                    geometry=('round2SameRect' if s.geometry == 'roundRect' else 'rect'),
                    bbox=list(new_hdr_bb),
                    parent_id=s.id,
                    grid_group=(f'{s.grid_group}_hdr' if s.grid_group else None),
                    fill_mode='linear_gradient',
                    corner_radius_px=s.corner_radius_px,
                )
                added_hdr_shapes.append(new_hp)
                source_bboxes[nid_h] = list(new_hdr_bb)
    if added_hdr_shapes:
        bp.shapes.extend(added_hdr_shapes)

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
