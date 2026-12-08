"""planning / blueprint_sanitize implementation."""
from __future__ import annotations
from ..contracts import CVAnchor, CVAnchorPack, CleanedOCRLine, NativeShapeSpec, NativeSlideBlueprint, TextBlockSpec, VisualAssetSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_size as _clip_box
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import iou as _iou
from ..core.geometry import union_boxes as _union_boxes
from ..cv_anchors import clean_ocr_lines, expand_logo_bbox_cc, matching_logo_bounds, measure_boundary_de2000, rgb_to_lab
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

    for tb in bp.text_blocks:
        if tb.id in suppressed_tb_ids:
            continue
        if getattr(tb, 'intrinsic', False):
            intrinsic_bboxes.append(tb.bbox)
            for oid in tb.ocr_ids:
                if oid in ocr_by_id:
                    intrinsic_ocr_ids.add(oid)
            continue

        orig_tb_bbox = list(tb.bbox)
        valid_ids: list[str] = []
        for oid in tb.ocr_ids:
            ln = ocr_by_id.get(oid)
            if ln is None:
                continue
            lbb = ln.clean_bbox
            # Exclude OCR inside `embedded_ui` / `logo` (keep protected top header_pill/section_tag labels)
            if _blocked_by_ui_or_logo(lbb, min_frac=0.60):
                continue
            # Exclude false-positive `suspect_icon_ocr` inside `icon` boxes
            if ln.suspect_icon_ocr and any(_center_in(lbb, ib) and _inter_area(lbb, ib) >= 0.55 * max(1.0, lbb[2] * lbb[3]) for ib in icon_boxes):
                claimed_ocr_ids.add(oid)
                continue
            if oid not in claimed_ocr_ids:
                valid_ids.append(oid)
                claimed_ocr_ids.add(oid)

        tb.ocr_ids = valid_ids
        if tb.ocr_ids:
            boxes = [ocr_by_id[oid].clean_bbox for oid in tb.ocr_ids]
            u_box = _union_boxes(boxes, w, h)
            # If raw uncleaned OCR box was passed without `src_rgb` and VLM already trimmed past a left bar/icon, honor clean left edge
            if src_rgb is None and orig_tb_bbox[0] > u_box[0] + 4.0 and (orig_tb_bbox[0] + orig_tb_bbox[2]) <= (u_box[0] + u_box[2] + 12.0):
                if any(
                    (ob[0] + ob[2]) <= orig_tb_bbox[0] + 4.0 and _inter_area(ob, u_box) > 0.0
                    for ob in (icon_boxes + bar_boxes)
                ):
                    u_box = _clip_box([orig_tb_bbox[0], u_box[1], (u_box[0] + u_box[2]) - orig_tb_bbox[0], u_box[3]], w, h)
            pre_trim_boxes[tb.id] = list(u_box)
            tb.bbox = _trim_text_bbox_against_obstacles(u_box, icon_boxes, bar_boxes, w, h)
            # Only propagate Stage 0 prefix stripping to explicit_text when a real prefix was stripped;
            # conversely, propagate valid VLM typo fixes in explicit_text back to ocr_by_id!
            if len(tb.ocr_ids) == 1 and tb.explicit_text:
                ln_one = ocr_by_id[tb.ocr_ids[0]]
                c_txt = ln_one.text
                exp_s = tb.explicit_text.strip()
                if ln_one.stripped_prefix and c_txt and exp_s != c_txt and exp_s.endswith(c_txt):
                    tb.explicit_text = c_txt
                elif _is_valid_ocr_typo_fix(c_txt, exp_s, score=ln_one.score) and not ln_one.stripped_prefix:
                    ln_one.text = exp_s
                elif c_txt and exp_s != c_txt and ln_one.score >= .95:
                    tb.explicit_text = c_txt
        elif not (tb.explicit_text or '').strip():
            # Drops empty `TextBlockSpec`s including emoji-stripped blocks (`explicit_text='📚' -> None`)
            continue
        elif _blocked_by_ui_or_logo(tb.bbox, min_frac=0.60):
            continue
        else:
            pre_trim_boxes[tb.id] = list(tb.bbox)
            tb.bbox = _trim_text_bbox_against_obstacles(tb.bbox, icon_boxes, bar_boxes, w, h)

        clean_texts.append(tb)

    # Split single-line `TextBlockSpec` straddling a vertical `divider_line` on `'|'` / `'丨'` / `'｜'` (`P07`)
    div_shapes = [
        s for s in bp.shapes
        if (s.geometry == 'line' or s.role == 'divider_line')
        and s.bbox[2] <= 8.0
        and s.bbox[3] >= 14.0
    ]
    if div_shapes:
        split_clean_texts: list[TextBlockSpec] = []
        for tb in clean_texts:
            split_bb = pre_trim_boxes.get(tb.id, tb.bbox)
            eff_txt = (tb.explicit_text or '').strip()
            if not eff_txt and tb.ocr_ids:
                eff_txt = ' '.join(ocr_by_id[o].text.strip() for o in tb.ocr_ids if o in ocr_by_id).strip()
            if eff_txt and '\n' not in eff_txt and any(ch in eff_txt for ch in ('|', '丨', '｜')):
                parts = [p.strip() for p in re.split(r'\s*[|丨｜]\s*', eff_txt) if p.strip()]
                d_hit = next(
                    (
                        d_sh for d_sh in div_shapes
                        if (min(split_bb[1] + split_bb[3], d_sh.bbox[1] + d_sh.bbox[3]) - max(split_bb[1], d_sh.bbox[1])) >= 0.5 * min(split_bb[3], d_sh.bbox[3])
                        and (split_bb[0] + 24.0) <= d_sh.bbox[0] <= (split_bb[0] + split_bb[2] - 24.0)
                    ),
                    None,
                )
                if len(parts) == 2 and d_hit is not None:
                    d_x0 = float(d_hit.bbox[0])
                    d_x1 = float(d_hit.bbox[0] + d_hit.bbox[2])
                    lb_bb = _clip_box([split_bb[0], split_bb[1], max(20.0, d_x0 - 8.0 - split_bb[0]), split_bb[3]], w, h)
                    rb_bb = _clip_box([d_x1 + 10.0, split_bb[1], max(20.0, (split_bb[0] + split_bb[2]) - (d_x1 + 10.0)), split_bb[3]], w, h)
                    split_clean_texts.append(TextBlockSpec(
                        id=_uniq('tb_div_l', f'{tb.id}_l'),
                        ocr_ids=[],
                        explicit_text=parts[0],
                        bbox=lb_bb,
                        parent_id=tb.parent_id,
                        grid_group=tb.grid_group,
                        role=tb.role,
                        align=tb.align,
                        bold=tb.bold,
                        color_hint=tb.color_hint,
                    ))
                    split_clean_texts.append(TextBlockSpec(
                        id=_uniq('tb_div_r', f'{tb.id}_r'),
                        ocr_ids=[],
                        explicit_text=parts[1],
                        bbox=rb_bb,
                        parent_id=tb.parent_id,
                        grid_group=tb.grid_group,
                        role=tb.role,
                        align='left',
                        bold=tb.bold,
                        color_hint=tb.color_hint,
                    ))
                    continue
            split_clean_texts.append(tb)
        clean_texts = split_clean_texts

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
    for ln in local_ocr_list:
        oid = ln.id
        txt = ln.text.strip()
        if not oid or not txt:
            continue
        if oid in claimed_ocr_ids or oid in intrinsic_ocr_ids:
            continue
        if ln.suspect_icon_ocr or float(ln.score) < 0.72:
            continue
        lbb = _clip_box(ln.clean_bbox, w, h)
        l_area = max(1.0, lbb[2] * lbb[3])
        if any(_center_in(lbb, pb) and _inter_area(lbb, pb) >= 0.55 * l_area for pb in (logo_only_boxes + icon_boxes)):
            continue
        ui_hdr_hit = _in_protected_ui_header(lbb)
        if ui_hdr_hit is None and any(_center_in(lbb, ub) and _inter_area(lbb, ub) >= 0.55 * l_area for ub in ui_only_boxes):
            continue

        in_overlay_pill = (ui_hdr_hit is not None) or any(_inter_area(lbb, pb_s) >= 0.50 * l_area for pb_s in overlay_pill_boxes)
        in_intrinsic = ln.intrinsic_hint or any(
            _iou(ibb, lbb) >= 0.40 or _inter_area(ibb, lbb) >= 0.60 * l_area for ibb in intrinsic_bboxes
        )
        in_static_master = False
        if static_master_mask is not None:
            sx0, sy0 = max(0, int(round(lbb[0]))), max(0, int(round(lbb[1])))
            sx1, sy1 = min(w, int(round(lbb[0] + lbb[2]))), min(h, int(round(lbb[1] + lbb[3])))
            if sx1 > sx0 and sy1 > sy0:
                in_static_master = float(static_master_mask[sy0:sy1, sx0:sx1].mean()) >= 0.55

        in_non_reclaim = any(_center_in(lbb, nb) for nb in non_reclaim_boxes) or in_static_master
        if in_intrinsic or (in_non_reclaim and not in_overlay_pill):
            if ln.intrinsic_hint:
                intrinsic_bboxes.append(lbb)
            continue

        if _is_ocr_covered_by_clean_texts(lbb, txt, clean_texts, ocr_by_id):
            continue

        while f't-rec-{seq:03d}' in seen_ids:
            seq += 1
        tid = f't-rec-{seq:03d}'
        seen_ids.add(tid)
        trimmed_lbb = _trim_text_bbox_against_obstacles(lbb, icon_boxes, bar_boxes, w, h)
        enclosing_sh = ui_hdr_hit or min(
            (
                s for s in bp.shapes
                if s.role in ('card', 'subcard', 'header_pill', 'banner', 'section_tag', 'dropdown_box')
                and _center_in(trimmed_lbb, s.bbox)
                and _inter_area(trimmed_lbb, s.bbox) >= 0.55 * max(1.0, trimmed_lbb[2] * trimmed_lbb[3])
            ),
            key=lambda s: s.bbox[2] * s.bbox[3],
            default=None,
        )
        is_footer_band = trimmed_lbb[1] >= 0.86 * h and trimmed_lbb[3] <= 32.0
        rec_role = 'pill_label' if ui_hdr_hit is not None else ('main_title' if (trimmed_lbb[3] >= 40 and trimmed_lbb[1] < 0.25 * h) else ('footer' if is_footer_band else 'body'))
        rec_align = 'center' if (ui_hdr_hit is not None or (trimmed_lbb[1] > 0.80 * h and abs((trimmed_lbb[0] + trimmed_lbb[2] * 0.5) - w * 0.5) < 0.12 * w)) else 'left'
        rec_bold = bool(ui_hdr_hit is not None or trimmed_lbb[3] >= 36)
        clean_texts.append(TextBlockSpec(
            id=tid,
            ocr_ids=[oid],
            bbox=trimmed_lbb,
            parent_id=enclosing_sh.id if enclosing_sh is not None else None,
            role=rec_role,
            align=rec_align,
            bold=rec_bold,
        ))

    bp.text_blocks = clean_texts

    # 10. Deterministically populate `photo` `overlay_erase_ids` + `intrinsic_keep_bboxes` & `host_id`
    for ph in bp.visual_assets:
        if ph.asset_kind != 'photo':
            continue
        ph_area = max(1.0, ph.bbox[2] * ph.bbox[3])
        erase_ids: list[str] = list(ph.overlay_erase_ids or [])
        for s in bp.shapes:
            s_area = max(1.0, s.bbox[2] * s.bbox[3])
            if s_area < 0.68 * ph_area and (
                s.host_id == ph.id
                or s.parent_id == ph.id
                or (_center_in(s.bbox, ph.bbox) and _inter_area(s.bbox, ph.bbox) >= 0.50 * s_area)
            ):
                if s.host_id is None:
                    s.host_id = ph.id
                if s.id not in erase_ids:
                    erase_ids.append(s.id)
        for ic in bp.visual_assets:
            if ic.asset_kind == 'icon':
                ic_area = max(1.0, ic.bbox[2] * ic.bbox[3])
                if ic.parent_id == ph.id or (_center_in(ic.bbox, ph.bbox) and _inter_area(ic.bbox, ph.bbox) >= 0.50 * ic_area):
                    if ic.id not in erase_ids:
                        erase_ids.append(ic.id)
        for tb in bp.text_blocks:
            tb_area = max(1.0, tb.bbox[2] * tb.bbox[3])
            if tb.parent_id == ph.id or (_center_in(tb.bbox, ph.bbox) and _inter_area(tb.bbox, ph.bbox) >= 0.50 * tb_area):
                if tb.id not in erase_ids:
                    erase_ids.append(tb.id)
        ph.overlay_erase_ids = erase_ids

        keep_bbs: list[list[float]] = [
            _clip_box(kb, w, h) for kb in (ph.intrinsic_keep_bboxes or [])
            if len(kb) == 4 and (float(kb[2]) * float(kb[3])) < 0.25 * ph_area
        ]
        for ibb in intrinsic_bboxes:
            if (ibb[2] * ibb[3]) < 0.25 * ph_area and _inter_area(ibb, ph.bbox) >= 0.40 * max(1.0, ibb[2] * ibb[3]):
                if not any(_iou(ibb, ek) >= 0.60 for ek in keep_bbs):
                    keep_bbs.append(_clip_box(ibb, w, h))
        for ln in local_ocr_list:
            lbb_k = ln.clean_bbox
            if ln.intrinsic_hint and (lbb_k[2] * lbb_k[3]) < 0.25 * ph_area and _inter_area(lbb_k, ph.bbox) >= 0.40 * max(1.0, lbb_k[2] * lbb_k[3]):
                if not any(_iou(lbb_k, ek) >= 0.60 for ek in keep_bbs):
                    keep_bbs.append(_clip_box(lbb_k, w, h))
        ph.intrinsic_keep_bboxes = keep_bbs

    from .container_envelope import enforce_envelopes, prune_empty_containers
    enforce_envelopes(bp, ocr_by_id, w, h)
    prune_empty_containers(bp, src_lab)
    return bp
