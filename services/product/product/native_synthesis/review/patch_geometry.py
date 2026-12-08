"""Ground patch geometry against verified source anchors."""
from __future__ import annotations
from ..perception.canvas_field import measure_boundary_de2000
import product.native_synthesis.review.patch_request as _helpers_patch_request
from ..core.geometry import iou as _iou
import math
import numpy as np
from ..contracts import CVAnchor, contains_pictograph, strip_hallucinated_pictographs


def _box_edge_strength(gray: np.ndarray, bbox: list[float]) -> float:
    """Mean 4-edge gradient magnitude around `bbox` perimeter (+/-2 px band)."""
    h, w = gray.shape[:2]
    x0 = max(1, min(w - 2, int(round(bbox[0]))))
    y0 = max(1, min(h - 2, int(round(bbox[1]))))
    x1 = max(x0 + 2, min(w - 1, int(round(bbox[0] + bbox[2]))))
    y1 = max(y0 + 2, min(h - 1, int(round(bbox[1] + bbox[3]))))
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.hypot(gx, gy)
    top = grad[max(0, y0 - 2):min(h, y0 + 3), x0:x1]
    bot = grad[max(0, y1 - 2):min(h, y1 + 3), x0:x1]
    lft = grad[y0:y1, max(0, x0 - 2):min(w, x0 + 3)]
    rgt = grad[y0:y1, max(0, x1 - 2):min(w, x1 + 3)]
    vals = [float(a.mean()) for a in (top, bot, lft, rgt) if a.size > 0]
    return float(sum(vals) / max(1, len(vals)))


def _matches_cv_anchor(
    bbox: list[float],
    anchor_id: str | None,
    anchor_by_id: dict[str, CVAnchor],
    anchors: list[CVAnchor],
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray,
    *,
    is_ellipse: bool = False,
) -> CVAnchor | bool:
    if anchor_id and anchor_id in anchor_by_id:
        return anchor_by_id[anchor_id]
    for anc in anchors:
        if _iou(bbox, anc.source_bbox) >= 0.48 and anc.boundary_de2000 >= 4.5:
            return anc
    bde = measure_boundary_de2000(src_lab, bbox, fg_ink_mask, is_ellipse=is_ellipse)
    return bde >= 7.5


def _apply_shape_corrections(
    patch, sp_by_id, bp, src_lab, rejected_patch_items, enforced_shapes, anchor_by_id,
    non_intrinsic_text_centers, icon_centers, overlapping_ids, anchor_list, fg_ink_mask, gray_src,
    _lock, any_effective_change, valid_geoms,
):
    for sp in (patch.shape_patches or []):
        target = sp_by_id.get(sp.id)
        if target is None:
            continue
        from ..planning.container_envelope import is_empty_container
        candidate = target.model_copy(deep=True)
        for key in ("bbox", "fill_color", "stroke_width_pt", "stroke_color", "geometry"):
            if getattr(sp, key, None) is not None:
                setattr(candidate, key, getattr(sp, key))
        if is_empty_container(candidate, bp, src_lab):
            rejected_patch_items.append(f"shape_patch:{sp.id}:empty_inner_container")
            continue
        ef = enforced_shapes.setdefault(sp.id, {})
        cand_bbox = list(sp.bbox) if sp.bbox is not None else None
        matched_anc = None
        if sp.anchor_id and sp.anchor_id in anchor_by_id:
            matched_anc = anchor_by_id[sp.anchor_id]
            cand_bbox = list(matched_anc.source_bbox)
        if target.role == 'divider_line' and target.geometry == 'line' and target.fill_mode == 'none':
            x, y, w, h = cand_bbox or target.bbox
            if (sp.geometry in ('rect', 'roundRect') or (sp.fill_color is not None and str(sp.fill_color).lower() != 'none')) and not any(
                x <= cx <= x + w and y <= cy <= y + h
                for cx, cy in non_intrinsic_text_centers + icon_centers
            ):
                rejected_patch_items.append(f'shape_patch:{sp.id}:empty_divider_fill')
                continue
        if cand_bbox is not None:
            max_delta = max(abs(float(a) - float(b)) for a, b in zip(cand_bbox, target.bbox))
            resolves_overlap = sp.id in overlapping_ids
            anc_match = matched_anc or _matches_cv_anchor(
                cand_bbox, sp.anchor_id, anchor_by_id, anchor_list, src_lab, fg_ink_mask,
                is_ellipse=(target.geometry == 'ellipse'),
            )
            old_edge = _box_edge_strength(gray_src, target.bbox)
            new_edge = _box_edge_strength(gray_src, cand_bbox)
            if (
                not resolves_overlap
                and not anc_match
                and max_delta > 12.0
                and new_edge < 0.85 * old_edge
            ):
                rejected_patch_items.append(
                    f'shape_patch_bbox:{sp.id}:weaker_edge({new_edge:.1f}<{0.85 * old_edge:.1f})'
                )
            else:
                target.bbox = [round(float(v), 2) for v in cand_bbox]
                if isinstance(anc_match, CVAnchor):
                    target.anchor_id = anc_match.id
                    target.bbox_source = 'cv_anchor'
                ef['bbox'] = list(target.bbox)
                _lock(sp.id, 'bbox')
                any_effective_change = True
        if sp.geometry is not None and sp.geometry in valid_geoms:
            target.geometry = sp.geometry  # type: ignore[assignment]
            ef['geometry'] = sp.geometry
            _lock(sp.id, 'geometry')
            any_effective_change = True
        if sp.fill_color is not None:
            target.fill_color = sp.fill_color.upper()
            ef['fill_color'] = sp.fill_color.upper()
            _lock(sp.id, 'fill_color')
            if sp.fill_color_end is not None:
                target.fill_color_end = sp.fill_color_end.upper()
                ef['fill_color_end'] = sp.fill_color_end.upper()
                _lock(sp.id, 'fill_color_end')
            any_effective_change = True
        if sp.fill_opacity is not None:
            target.fill_opacity = float(sp.fill_opacity)
            ef['fill_opacity'] = float(sp.fill_opacity)
            _lock(sp.id, 'fill_opacity')
            any_effective_change = True
        if sp.stroke_color is not None:
            target.stroke_color = sp.stroke_color.upper()
            ef['stroke_color'] = sp.stroke_color.upper()
            _lock(sp.id, 'stroke_color')
            any_effective_change = True
        if sp.stroke_width_pt is not None:
            target.stroke_width_pt = float(sp.stroke_width_pt)
            ef['stroke_width_pt'] = float(sp.stroke_width_pt)
            _lock(sp.id, 'stroke_color')
            any_effective_change = True
        if sp.corner_radius_px is not None:
            target.corner_radius_px = float(sp.corner_radius_px)
            ef['corner_radius_px'] = float(sp.corner_radius_px)
            _lock(sp.id, 'corner_radius_px')
            any_effective_change = True
        if sp.adj_px is not None:
            target.adj_px = float(sp.adj_px)
            ef['adj_px'] = float(sp.adj_px)
            _lock(sp.id, 'adj_px')
            any_effective_change = True
    return any_effective_change


def _apply_text_corrections(
    patch, tb_by_id, orig_tn_by_id, enforced_texts, anchor_by_id, pack, overlapping_ids,
    anchor_list, enforced_shapes, rejected_patch_items, _lock, any_effective_change,
):
    for tp in (patch.text_patches or []):
        tb_t = tb_by_id.get(tp.id)
        orig_tn = orig_tn_by_id.get(tp.id)
        if tb_t is None and orig_tn is None:
            continue
        ef_t = enforced_texts.setdefault(tp.id, {})
        cand_t_bbox = list(tp.bbox) if tp.bbox is not None else None
        if tp.anchor_id and tp.anchor_id in anchor_by_id:
            cand_t_bbox = list(anchor_by_id[tp.anchor_id].source_bbox)
        elif tp.anchor_id and pack is not None:
            cln_m = next((c for c in pack.ocr_lines if c.id == tp.anchor_id), None)
            if cln_m is not None:
                cand_t_bbox = list(cln_m.clean_bbox)
        if cand_t_bbox is not None:
            ref_bb = (
                (orig_tn.get('orig_bbox') or orig_tn['bbox'])
                if orig_tn is not None
                else tb_t.bbox  # type: ignore[union-attr]
            )
            cx_old, cy_old = ref_bb[0] + ref_bb[2] * 0.5, ref_bb[1] + ref_bb[3] * 0.5
            cx_new, cy_new = float(cand_t_bbox[0]) + float(cand_t_bbox[2]) * 0.5, float(cand_t_bbox[1]) + float(cand_t_bbox[3]) * 0.5
            resolves_overlap = tp.id in overlapping_ids or (tb_t is not None and (tb_t.parent_id or '') in overlapping_ids)
            has_anchor = bool(tp.anchor_id) or any(_iou(cand_t_bbox, a.source_bbox) >= 0.45 for a in anchor_list)
            in_new_pill = any(
                ef_s.get('bbox') is not None
                and ef_s['bbox'][0] - 4.0 <= cx_new <= ef_s['bbox'][0] + ef_s['bbox'][2] + 4.0
                and ef_s['bbox'][1] - 4.0 <= cy_new <= ef_s['bbox'][1] + ef_s['bbox'][3] + 4.0
                for ef_s in enforced_shapes.values()
            )
            shifted_far = (
                abs(float(cand_t_bbox[0]) - ref_bb[0]) > 12.0
                or abs(float(cand_t_bbox[1]) - ref_bb[1]) > 12.0
                or math.hypot(cx_new - cx_old, cy_new - cy_old) > 12.0
            )
            if shifted_far and not resolves_overlap and not has_anchor and not in_new_pill:
                rejected_patch_items.append(f'text_patch_bbox:{tp.id}:shift>12px')
            else:
                clean_tbb = [round(float(v), 2) for v in cand_t_bbox]
                if tb_t is not None:
                    tb_t.bbox = list(clean_tbb)
                ef_t['bbox'] = list(clean_tbb)
                _lock(tp.id, 'bbox')
                any_effective_change = True
        if tp.size_pt is not None:
            ef_t['size_pt'] = round(float(tp.size_pt), 1)
            _lock(tp.id, 'size_pt')
            any_effective_change = True
        if tp.color is not None:
            ef_t['req_color'] = tp.color.upper()
        if tp.align is not None:
            if tb_t is not None:
                tb_t.align = tp.align
            ef_t['align'] = tp.align
            _lock(tp.id, 'align')
            any_effective_change = True
        if tp.bold is not None:
            if tb_t is not None:
                tb_t.bold = bool(tp.bold)
            ef_t['bold'] = bool(tp.bold)
            _lock(tp.id, 'bold')
            any_effective_change = True
        if tp.text is not None:
            cleaned_txt = strip_hallucinated_pictographs(tp.text)
            new_txt = (cleaned_txt or '').strip()
            if new_txt and not contains_pictograph(new_txt):
                tb_exp = str(tb_t.explicit_text or '') if tb_t is not None else ''
                old_raw = str((orig_tn or {}).get('source_text') or (orig_tn or {}).get('text') or tb_exp or '')
                cur_txt = str((orig_tn or {}).get('text') or old_raw)
                if any(_helpers_patch_request._is_pure_formatting_edit(c_old, new_txt) for c_old in (old_raw, cur_txt, tb_exp) if c_old):
                    rejected_patch_items.append(f'text_patch_text:{tp.id}:pure_formatting')
                else:
                    if tb_t is not None:
                        tb_t.explicit_text = new_txt
                        if tb_t.ocr_ids:
                            tb_t.ocr_correction = new_txt
                    ef_t['text'] = new_txt
                    ef_t['source_text'] = old_raw or new_txt
                    _lock(tp.id, 'text')
                    any_effective_change = True
    return any_effective_change
