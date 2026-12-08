"""planning / blueprint_sanitize implementation."""
from __future__ import annotations
from .sanitize_text import (
    _ground_text_around_dividers, _recover_unclaimed_text,
)
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import expand_logo_bbox_cc
from ..perception.canvas_field import matching_logo_bounds
from ..perception.canvas_field import measure_boundary_de2000
from ..perception.ocr_hygiene import clean_ocr_lines
from ..contracts import CVAnchor, CVAnchorPack, CleanedOCRLine, NativeShapeSpec, NativeSlideBlueprint, TextBlockSpec, VisualAssetSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_size as _clip_box
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import iou as _iou
from ..core.geometry import union_boxes as _union_boxes
from ..planning.guide_render import _load_static_master_mask
from ..planning.sanitize_rules import _ground_compact_children
from ..planning.sanitize_rules import _is_ocr_covered_by_clean_texts
from ..planning.sanitize_rules import _is_valid_ocr_typo_fix
from ..planning.sanitize_rules import _release_sibling_anchor_collisions
from ..planning.sanitize_rules import _rescue_visual_surfaces
from ..planning.sanitize_rules import _trim_text_bbox_against_obstacles
from ..planning.sanitize_rules import rejects_anchor_geometry
import numpy as np
import re


def sanitize_blueprint(
    blueprint: NativeSlideBlueprint,
    ocr_lines: list[dict],
    image_size: tuple[int, int],
    *,
    src_rgb: np.ndarray | None = None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
) -> NativeSlideBlueprint:
    """Pure, non-mutating Stage 1 blueprint sanitizer:
    - Snaps `anchor_id` / `merge_anchor_ids` objects to exact `CVAnchor.source_bbox`;
    - Snaps header logos to `master_logo_bbox` / outward CC extent;
    - Drops VLM-fallback phantom `icon_pad` / `circle_badge` / thin-bar shapes with `boundary_de2000 < 4.5`;
    - Rescues misclassified small `embedded_ui` (`<= 6` OCR lines on clean card surface) into editable cards + text;
    - Enforces `icon` vs `badge_symbol` mutual exclusion on badges & drops emoji-stripped empty texts;
    - Reconciles text bboxes via `CleanedOCRLine.clean_bbox`, trims against bars/dividers/icons, and injects missed `ocr_split_bar`/`ocr_split_icon`;
    - Protects `icon` & `suspect_icon_ocr` from `t-rec-*` and replaces `0.84*h` with `static_master_mask` + `intrinsic_hint`."""
    w, h = int(image_size[0]), int(image_size[1])
    bp = blueprint.model_copy(deep=True)
    bp.background.scenery_keep_bboxes = [_clip_box(b, w, h) for b in bp.background.scenery_keep_bboxes if len(b) == 4]

    # 1. Build non-mutating cleaned OCR table + split anchors + ink mask
    src_lab = rgb_to_lab(src_rgb) if src_rgb is not None else None
    fg_ink_mask: np.ndarray | None = None
    split_anchors: list[CVAnchor] = []

    local_ocr_list, split_anchors, fg_ink_mask = _collect_sanitizer_anchors(
        anchor_pack, ocr_lines, split_anchors, bp, w, h, masks, fg_ink_mask, src_rgb,
    )

    from ..perception.ocr_hygiene import strip_surface_prefixes
    badge_anchors = [a for a in (anchor_pack.anchors if anchor_pack else []) if a.category_hint == "circle_or_pad" and a.surface_polarity == "vivid"]
    # A coloured pad is a backing surface, not confirmation of a non-text icon.
    strip_surface_prefixes(local_ocr_list, src_rgb, [a.bbox for a in bp.visual_assets if a.asset_kind == "icon"])
    for line in local_ocr_list:
        if not line.suspect_icon_ocr:
            continue
        anchor = next((a for a in badge_anchors if a.id == line.host_anchor_id), None)
        if anchor is not None and not any(_center_in(line.clean_bbox, a.bbox) for a in bp.visual_assets):
            bp.visual_assets.append(VisualAssetSpec(id=f"badge_{anchor.id}", asset_kind="icon", bbox=list(anchor.source_bbox), anchor_id=anchor.id))
            bp.shapes = [s for s in bp.shapes if s.anchor_id != anchor.id]
    for text in bp.text_blocks:
        owned = [line for line in local_ocr_list if line.id in text.ocr_ids]
        if any(line.suspect_icon_ocr or line.stripped_prefix for line in owned):
            text.ocr_ids = [line.id for line in owned if not line.suspect_icon_ocr]
            text.explicit_text = "\n".join(line.text for line in owned if not line.suspect_icon_ocr) or None

    ocr_by_id: dict[str, CleanedOCRLine] = {ln.id: ln for ln in local_ocr_list}
    # Map base parent ID `l001` -> `['l001__s1', 'l001__s2']` in case VLM referenced pre-split OCR ID
    split_children_by_base: dict[str, list[str]] = {}
    for ln in local_ocr_list:
        if '__s' in ln.id:
            base_oid = ln.id.split('__s', 1)[0]
            split_children_by_base.setdefault(base_oid, []).append(ln.id)

    logo_ocr_ids: set[str] = set()
    accepted_corrections = []
    for corr in bp.ocr_corrections:
        target_ln = ocr_by_id.get(corr.ocr_id)
        if target_ln is None:
            continue
        if corr.is_logo_brand:
            logo_ocr_ids.add(corr.ocr_id)
            accepted_corrections.append(corr)
            continue
        if corr.corrected_text and _is_valid_ocr_typo_fix(target_ln.text, corr.corrected_text, score=target_ln.score):
            target_ln.text = corr.corrected_text.strip()
            accepted_corrections.append(corr)
    bp.ocr_corrections = accepted_corrections

    # 2. Deduplicate IDs (preserving parent_id/host_id references) and snap `anchor_id` / `merge_anchor_ids` bboxes
    seen_ids: set[str] = set()
    id_remap: dict[str, str] = {}

    def _uniq(prefix: str, raw_id: str) -> str:
        cand = re.sub(r'[^A-Za-z0-9_-]', '_', raw_id or prefix)[:60] or prefix
        base = cand
        n = 2
        while cand in seen_ids:
            cand = f'{base}_{n}'
            n += 1
        seen_ids.add(cand)
        if raw_id and raw_id not in id_remap:
            id_remap[raw_id] = cand
        return cand

    rejected_aids = set(bp.rejected_anchor_ids or [])
    anchor_by_id: dict[str, CVAnchor] = {
        a.id: a for a in (anchor_pack.anchors if anchor_pack else []) if a.id not in rejected_aids
    }
    _release_sibling_anchor_collisions(bp.shapes)
    compact_hosts = _ground_compact_children(bp, anchor_by_id, w, h)
    raw_children_by_parent: dict[str, list[list[float]]] = {}
    for ch_item in (*bp.shapes, *bp.visual_assets, *bp.text_blocks):
        p_raw = getattr(ch_item, 'parent_id', None)
        if p_raw and len(ch_item.bbox) == 4:
            raw_children_by_parent.setdefault(p_raw, []).append(_clip_box(ch_item.bbox, w, h))

    planned_shapes = [(s.id, s.role, s.parent_id, s.grid_group, _clip_box(s.bbox, w, h)) for s in bp.shapes]
    independent_texts = [t for t in bp.text_blocks if t.parent_id and not t.intrinsic and t.ocr_ids]
    _sanitize_entity_geometry(
        bp, _uniq, w, h, anchor_by_id, raw_children_by_parent, planned_shapes, src_lab, fg_ink_mask,
        compact_hosts, anchor_pack, independent_texts, src_rgb, ocr_by_id, split_children_by_base,
    )

    for item_r in (*bp.shapes, *bp.visual_assets, *bp.text_blocks):
        if getattr(item_r, 'parent_id', None) in id_remap:
            item_r.parent_id = id_remap[item_r.parent_id]  # type: ignore[index]
        if getattr(item_r, 'host_id', None) in id_remap:
            item_r.host_id = id_remap[item_r.host_id]  # type: ignore[index]

    from .column_split import split_columns, split_badge_headings
    bp.text_blocks = split_badge_headings(bp, ocr_by_id, w, h)
    bp.text_blocks = split_columns(bp.text_blocks, ocr_by_id, w, h)

    # 3. Rescue misclassified small `embedded_ui` (`<= 6` OCR lines on clean card surface) BEFORE protected purge
    _blocked_by_ui_or_logo, _in_protected_ui_header, claimed_ocr_ids, logo_only_boxes, suppressed_tb_ids, ui_logo_boxes, ui_only_boxes = _rescue_visual_surfaces(_uniq, anchor_by_id, bp, fg_ink_mask, h, local_ocr_list, logo_ocr_ids, ocr_by_id, src_lab, src_rgb, w)

    icon_boxes = [a.bbox for a in bp.visual_assets if a.asset_kind == 'icon']
    protected_boxes = ui_logo_boxes + icon_boxes

    # 7. Inject missed `ocr_split_bar` / `ocr_split_icon` anchors from Stage 0 OCR decoupling
    shape_hosts = [s for s in bp.shapes if s.role in ('card', 'subcard', 'header_pill', 'banner', 'outer_group_frame')]
    _claim_split_anchors(
        split_anchors, w, h, shape_hosts, ui_logo_boxes, bp, _uniq, icon_boxes, protected_boxes,
    )

    bar_boxes = [
        s.bbox for s in bp.shapes
        if (s.geometry == 'line' or s.role in ('divider_line', 'accent_bar', 'section_tag', 'card'))
        and s.bbox[2] <= 26.0
        and s.bbox[3] >= max(12.0, s.bbox[2] * 1.4)
    ]

    # 8. Sanitize & reconcile `text_blocks` using `CleanedOCRLine.clean_bbox` (never raw glued boxes)
    clean_texts: list[TextBlockSpec] = []
    pre_trim_boxes: dict[str, list[float]] = {}
    intrinsic_ocr_ids: set[str] = set()
    intrinsic_bboxes: list[list[float]] = []

    clean_texts = _ground_text_around_dividers(
        bp, suppressed_tb_ids, intrinsic_bboxes, ocr_by_id, intrinsic_ocr_ids, _blocked_by_ui_or_logo,
        icon_boxes, claimed_ocr_ids, w, h, src_rgb, bar_boxes, pre_trim_boxes, clean_texts, _uniq,
    )

    # 9. Reconcile unclaimed OCR lines (`static_master_mask` + `intrinsic_hint` replaces hardcoded `0.84*h`)
    static_master_mask = _load_static_master_mask(anchor_pack, w, h, masks=masks)
    non_reclaim_boxes = (
        [a.bbox for a in bp.visual_assets if a.asset_kind in ('photo', 'hero_cutout', 'icon', 'embedded_ui', 'logo')]
        + [list(kb) for kb in (bp.background.scenery_keep_bboxes or [])]
    )
    # Scope `overlay_pill_boxes` strictly to dedicated overlay pills/banners/small subcards (never giant outer card frames)
    overlay_pill_boxes = [
        s.bbox for s in bp.shapes
        if s.role in ('header_pill', 'banner', 'section_tag', 'arrow_tag', 'dropdown_box')
        or (s.role == 'subcard' and (s.bbox[2] * s.bbox[3]) <= 0.14 * float(w * h))
    ]

    seq = 1
    _recover_unclaimed_text(
        local_ocr_list, claimed_ocr_ids, intrinsic_ocr_ids, w, h, logo_only_boxes, icon_boxes,
        _in_protected_ui_header, ui_only_boxes, overlay_pill_boxes, intrinsic_bboxes,
        static_master_mask, non_reclaim_boxes, clean_texts, ocr_by_id, seq, seen_ids, bar_boxes, bp,
    )

    from .container_envelope import enforce_envelopes, prune_empty_containers
    enforce_envelopes(bp, ocr_by_id, w, h)
    prune_empty_containers(bp, src_lab)
    return bp


def _collect_sanitizer_anchors(
    anchor_pack, ocr_lines, split_anchors, bp, w, h, masks, fg_ink_mask, src_rgb,
):
    if anchor_pack is not None:
        local_ocr_list = [ln.model_copy(deep=True) for ln in anchor_pack.ocr_lines]
        split_anchors = [
            a.model_copy(deep=True)
            for a in anchor_pack.anchors
            if a.source_kind in ('ocr_split_bar', 'ocr_split_icon') and a.id not in set(bp.rejected_anchor_ids)
        ]
        # Supplement any caller-provided ocr_lines missing from anchor_pack (never resurrect pre-split bases or dropped bullets!)
        known_oids = {ln.id for ln in local_ocr_list}
        split_bases = {ln.id.split('__s', 1)[0] for ln in local_ocr_list if '__s' in ln.id}
        for raw_ln in (ocr_lines or []):
            oid_r = str(raw_ln.get('id', ''))
            bb_r = raw_ln.get('clean_bbox') or raw_ln.get('bbox')
            txt_r = str(raw_ln.get('text', '')).strip().lstrip('•·●▪◆▶➤|丨｜').strip()
            if oid_r and oid_r not in known_oids and oid_r not in split_bases and txt_r and bb_r and len(bb_r) == 4:
                cb_r = _clip_box([float(v) for v in bb_r], w, h)
                local_ocr_list.append(CleanedOCRLine(
                    id=oid_r,
                    text=str(raw_ln.get('text', '')).strip(),
                    raw_bbox=cb_r,
                    clean_bbox=cb_r,
                    score=float(raw_ln.get('score', 1.0)),
                ))
        if masks and 'fg_ink_union' in masks and masks['fg_ink_union'].shape == (h, w):
            fg_ink_mask = masks['fg_ink_union'].copy()
        elif src_rgb is not None:
            _, _, ink_dict = clean_ocr_lines(src_rgb, [{'id': x.id, 'text': x.text, 'bbox': x.clean_bbox, 'score': x.score} for x in local_ocr_list])
            fg_ink_mask = np.zeros((h, w), dtype=bool)
            for x in local_ocr_list:
                if not x.intrinsic_hint and not x.suspect_icon_ocr and x.id in ink_dict:
                    fg_ink_mask |= ink_dict[x.id]
    elif src_rgb is not None and ocr_lines:
        local_ocr_list, split_anchors, ink_dict = clean_ocr_lines(src_rgb, ocr_lines)
        fg_ink_mask = np.zeros((h, w), dtype=bool)
        for x in local_ocr_list:
            if not x.intrinsic_hint and not x.suspect_icon_ocr and x.id in ink_dict:
                fg_ink_mask |= ink_dict[x.id]
    else:
        local_ocr_list = []
        for raw_ln in (ocr_lines or []):
            oid_r = str(raw_ln.get('id', ''))
            bb_r = raw_ln.get('clean_bbox') or raw_ln.get('bbox')
            txt_r = str(raw_ln.get('text', '')).strip()
            if oid_r and txt_r and bb_r and len(bb_r) == 4:
                cb_r = _clip_box([float(v) for v in bb_r], w, h)
                local_ocr_list.append(CleanedOCRLine(
                    id=oid_r,
                    text=txt_r,
                    raw_bbox=_clip_box([float(v) for v in (raw_ln.get('bbox') or bb_r)], w, h),
                    clean_bbox=cb_r,
                    score=float(raw_ln.get('score', 1.0)),
                    intrinsic_hint=bool(raw_ln.get('intrinsic_hint', False)),
                    suspect_icon_ocr=bool(raw_ln.get('suspect_icon_ocr', False)),
                ))
    return local_ocr_list, split_anchors, fg_ink_mask


def _sanitize_entity_geometry(
    bp, _uniq, w, h, anchor_by_id, raw_children_by_parent, planned_shapes, src_lab, fg_ink_mask,
    compact_hosts, anchor_pack, independent_texts, src_rgb, ocr_by_id, split_children_by_base,
):
    for s in bp.shapes:
        orig_raw_sid = s.id
        s.id = _uniq('s', s.id)
        orig_bb = _clip_box(s.bbox, w, h)
        bound = [
            anchor_by_id[aid]
            for aid in ([s.anchor_id] if s.anchor_id else []) + list(s.merge_anchor_ids)
            if aid and aid in anchor_by_id
        ]
        if bound:
            cand_bb = _union_boxes([a.source_bbox for a in bound], w, h)
            orig_area = max(1.0, orig_bb[2] * orig_bb[3])
            cand_area = max(1.0, cand_bb[2] * cand_bb[3])
            ch_bbs = raw_children_by_parent.get(orig_raw_sid, [])
            unsafe_geometry = rejects_anchor_geometry(
                s, orig_bb, cand_bb, ch_bbs,
                [(ident, role, box) for ident, role, parent, group, box in planned_shapes],
            )
            exp_cand = [cand_bb[0] - 6.0, cand_bb[1] - 6.0, cand_bb[2] + 12.0, cand_bb[3] + 12.0]
            slices_or_orphans_child = any(
                (_center_in(cbb, orig_bb) and not _center_in(cbb, cand_bb))
                or (
                    _inter_area(cbb, cand_bb) >= 0.15 * max(1.0, cbb[2] * cbb[3])
                    and not _center_in(cbb, exp_cand)
                )
                for cbb in ch_bbs
            )
            # Also check OCR children when VLM copied a truncated CVAnchor bbox directly (`orig_bb == cand_bb`)
            if not slices_or_orphans_child and ch_bbs:
                min_cy0 = min(cbb[1] for cbb in ch_bbs)
                max_cy1 = max(cbb[1] + cbb[3] for cbb in ch_bbs)
                if min_cy0 < cand_bb[1] - 6.0 or max_cy1 > cand_bb[1] + cand_bb[3] + 8.0:
                    slices_or_orphans_child = True
            crosses_peer = s.role == 'outer_group_frame' and any(
                peer_id != orig_raw_sid and role == s.role and parent == s.parent_id and group == s.grid_group
                and _inter_area(peer, orig_bb) <= .10 * peer[2] * peer[3]
                and _inter_area(peer, cand_bb) >= .45 * peer[2] * peer[3]
                for peer_id, role, parent, group, peer in planned_shapes
            )
            # OCR component boxes can sit fully inside a colored section header.
            from .sanitize_rules import shrinks_continuous_pill_surface
            shrinks_visible_header = shrinks_continuous_pill_surface(src_lab, s, orig_bb, cand_bb, fg_ink_mask)
            bad_fragment = orig_area >= 36.0 and (
                cand_area < 0.42 * orig_area
                or cand_area > 2.6 * orig_area
                or (_inter_area(cand_bb, orig_bb) <= 0.0 and orig_area >= 400.0)
                or slices_or_orphans_child
                or crosses_peer or shrinks_visible_header
                or unsafe_geometry
            )
            if bad_fragment:
                s.anchor_id = None
                s.merge_anchor_ids = []
                s.bbox_source = 'vlm_fallback'
                if slices_or_orphans_child and ch_bbs and not (crosses_peer or shrinks_visible_header or unsafe_geometry):
                    kid_u = _union_boxes(ch_bbs, w, h)
                    exp_u = [max(0.0, kid_u[0] - 8.0), max(0.0, kid_u[1] - 6.0), min(w, kid_u[0] + kid_u[2] + 8.0) - max(0.0, kid_u[0] - 8.0), min(h, kid_u[1] + kid_u[3] + 8.0) - max(0.0, kid_u[1] - 6.0)]
                    expanded = _union_boxes([orig_bb, cand_bb, exp_u], w, h)
                    if (
                        orig_raw_sid in compact_hosts
                        and max(orig_bb[2:]) <= 160
                        and any(expanded[k] > 1.35 * orig_bb[k] for k in (2, 3))
                    ):
                        expanded = orig_bb
                    s.bbox = expanded
                else:
                    s.bbox = orig_bb
            else:
                s.bbox = cand_bb
                s.bbox_source = 'cv_anchor'
                primary_a = bound[0]
                if (
                    s.adj_px is None
                    and primary_a.slant_adj_px is not None
                    and primary_a.geometry_hint in ('parallelogram', 'homePlate')
                    and s.role in ('section_tag', 'arrow_tag', 'header_pill')
                    and s.bbox[3] <= 90.0
                ):
                    s.geometry = primary_a.geometry_hint  # type: ignore[assignment]
                    s.adj_px = primary_a.slant_adj_px
                if s.corner_radius_px is None and primary_a.corner_radius_px is not None and s.geometry == 'roundRect':
                    s.corner_radius_px = primary_a.corner_radius_px
        else:
            s.bbox = orig_bb

    master_logo_bb = anchor_pack.theme.master_logo_bbox if anchor_pack else None
    for a in bp.visual_assets:
        a.id = _uniq('a', a.id)
        orig_va_bb = _clip_box(a.bbox, w, h)
        bound_v = [
            anchor_by_id[aid]
            for aid in ([a.anchor_id] if a.anchor_id else []) + list(a.merge_anchor_ids)
            if aid and aid in anchor_by_id
        ]
        if bound_v:
            cand_va_bb = _union_boxes([anc.source_bbox for anc in bound_v], w, h)
            orig_va_area = max(1.0, orig_va_bb[2] * orig_va_bb[3])
            cand_va_area = max(1.0, cand_va_bb[2] * cand_va_bb[3])
            swallows_editable_text = a.asset_kind == 'embedded_ui' and any(
                t.parent_id != a.id and not _center_in(t.bbox, orig_va_bb)
                and _inter_area(t.bbox, orig_va_bb) < .15 * t.bbox[2] * t.bbox[3]
                and _inter_area(t.bbox, cand_va_bb) >= .60 * t.bbox[2] * t.bbox[3]
                for t in independent_texts
            )
            if a.asset_kind != 'logo' and orig_va_area >= 36.0 and (
                cand_va_area < 0.42 * orig_va_area
                or cand_va_area > 2.8 * orig_va_area
                or (_inter_area(cand_va_bb, orig_va_bb) <= 0.0 and orig_va_area >= 400.0)
                or swallows_editable_text
            ):
                a.anchor_id = None
                a.merge_anchor_ids = []
                a.bbox_source = 'vlm_fallback'
                a.bbox = orig_va_bb
            else:
                a.bbox = cand_va_bb
                a.bbox_source = 'cv_anchor'
        else:
            a.bbox = orig_va_bb

        # Snap top header logo to `master_logo_bbox` or outward CC extent (prevents clipping '5G++' wings)
        if a.asset_kind == 'logo' and a.bbox[1] <= 0.20 * h:
            if matching_logo_bounds(a.bbox, master_logo_bb):
                merged_l = _union_boxes([a.bbox, list(master_logo_bb)], w, h)
                a.bbox = expand_logo_bbox_cc(src_rgb, merged_l) if src_rgb is not None else merged_l
            elif src_rgb is not None:
                a.bbox = expand_logo_bbox_cc(src_rgb, a.bbox)

    for t in bp.text_blocks:
        t.id = _uniq('t', t.id)
        t.bbox = _clip_box(t.bbox, w, h)
        # Expand pre-split parent OCR IDs if VLM referenced base ID
        expanded_oids: list[str] = []
        for oid in t.ocr_ids:
            if oid in ocr_by_id:
                expanded_oids.append(oid)
            elif oid in split_children_by_base:
                expanded_oids.extend(split_children_by_base[oid])
        t.ocr_ids = expanded_oids
        if t.ocr_correction and len(t.ocr_ids) == 1 and t.ocr_ids[0] in ocr_by_id:
            ln0 = ocr_by_id[t.ocr_ids[0]]
            if _is_valid_ocr_typo_fix(ln0.text, t.ocr_correction, score=ln0.score):
                ln0.text = t.ocr_correction.strip()
            else:
                t.ocr_correction = None


def _claim_split_anchors(
    split_anchors, w, h, shape_hosts, ui_logo_boxes, bp, _uniq, icon_boxes, protected_boxes,
):
    for sa in split_anchors:
        sbb = _clip_box(sa.source_bbox, w, h)
        s_area = max(1.0, sbb[2] * sbb[3])
        parent_sh = min(
            (sh for sh in shape_hosts if _center_in(sbb, sh.bbox) and _inter_area(sbb, sh.bbox) >= 0.70 * s_area),
            key=lambda sh: sh.bbox[2] * sh.bbox[3],
            default=None,
        )
        pid = parent_sh.id if parent_sh is not None else None
        if any(_center_in(sbb, pb) and _inter_area(sbb, pb) >= 0.65 * s_area for pb in ui_logo_boxes):
            continue

        if sa.source_kind == 'ocr_split_bar':
            already_bar = any(
                _inter_area(sbb, s.bbox) >= 0.25 * min(s_area, max(1.0, s.bbox[2] * s.bbox[3]))
                or (
                    abs((sbb[0] + 0.5 * sbb[2]) - (s.bbox[0] + 0.5 * s.bbox[2])) <= 12.0
                    and (min(sbb[1] + sbb[3], s.bbox[1] + s.bbox[3]) - max(sbb[1], s.bbox[1])) >= 0.40 * min(sbb[3], s.bbox[3])
                    and min(s.bbox[2], s.bbox[3]) <= 24.0
                )
                for s in bp.shapes
            )
            if not already_bar:
                if sa.category_hint == 'divider_line' or sbb[2] <= 4.0:
                    bp.shapes.append(NativeShapeSpec(
                        id=_uniq('sh_split_div', f'sh_split_div_{sa.id}'),
                        role='divider_line',
                        geometry='line',
                        bbox=sbb,
                        anchor_id=sa.id,
                        bbox_source='cv_anchor',
                        parent_id=pid,
                        fill_mode='none',
                        stroke_width_pt=1.5,
                    ))
                else:
                    bp.shapes.append(NativeShapeSpec(
                        id=_uniq('sh_split_bar', f'sh_split_bar_{sa.id}'),
                        role='section_tag',
                        geometry='roundRect',
                        bbox=sbb,
                        anchor_id=sa.id,
                        bbox_source='cv_anchor',
                        parent_id=pid,
                        fill_mode='linear_gradient',
                    ))
        elif sa.source_kind == 'ocr_split_icon':
            already_ic = any(
                va.asset_kind == 'icon'
                and (
                    _inter_area(sbb, va.bbox) >= 0.20 * min(s_area, max(1.0, va.bbox[2] * va.bbox[3]))
                    or (
                        abs((sbb[0] + 0.5 * sbb[2]) - (va.bbox[0] + 0.5 * va.bbox[2])) <= 14.0
                        and abs((sbb[1] + 0.5 * sbb[3]) - (va.bbox[1] + 0.5 * va.bbox[3])) <= 14.0
                    )
                )
                for va in bp.visual_assets
            )
            if not already_ic:
                new_va = VisualAssetSpec(
                    id=_uniq('va_split_ic', f'va_split_ic_{sa.id}'),
                    asset_kind='icon',
                    bbox=sbb,
                    anchor_id=sa.id,
                    bbox_source='cv_anchor',
                    parent_id=pid,
                )
                bp.visual_assets.append(new_va)
                icon_boxes.append(new_va.bbox)
                protected_boxes.append(new_va.bbox)
