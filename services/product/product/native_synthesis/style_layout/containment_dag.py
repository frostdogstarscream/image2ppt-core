"""Style layout: containment dag."""
from __future__ import annotations
from ..perception.canvas_field import measure_boundary_de2000
from ..perception.cv_discovery import dark_banner_surface_bbox
from ..planning.sanitize_rules import _ground_compact_children
from ..planning.sanitize_rules import _release_sibling_anchor_collisions
from ..planning.sanitize_rules import rejects_anchor_geometry

from ..contracts import CVAnchor
from ..contracts import NativeShapeSpec
from ..contracts import TextBlockSpec
from ..contracts import VisualAssetSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import inter_area as _inter
from .typography_primitives import (_is_locked)


def _resolve_shape_children(
    shapes: list[NativeShapeSpec],
    assets: list[VisualAssetSpec],
    texts: list[TextBlockSpec],
) -> dict[str, str]:
    """Map every element id (shape/asset/text) to its smallest enclosing shape parent."""
    parent_of: dict[str, str] = {}
    ordered_shapes = sorted(shapes, key=lambda s: (1 if s.role == 'outer_group_frame' else 0, s.bbox[2] * s.bbox[3]))
    for item in [*shapes, *assets, *texts]:
        area = max(1.0, item.bbox[2] * item.bbox[3])
        explicit_p = getattr(item, 'parent_id', None)
        chosen = None
        if explicit_p and explicit_p != item.id:
            old_parent = next((s for s in shapes if s.id == explicit_p), None)
            if old_parent is not None and not _center_in(item.bbox, old_parent.bbox):
                replacement = next((s for s in ordered_shapes if s.id != item.id
                    and s.role == old_parent.role and s.parent_id == old_parent.parent_id
                    and _center_in(item.bbox, s.bbox) and _inter(item.bbox, s.bbox) >= .85 * area), None)
                if replacement is not None:
                    explicit_p = replacement.id
                    item.parent_id = replacement.id
            match = next((s for s in shapes if s.id == explicit_p), None)
            if match is not None and match.bbox[2] * match.bbox[3] > area * 1.05:
                better_non_frame = any(
                    cand.id != item.id
                    and cand.role != 'outer_group_frame'
                    and cand.bbox[2] * cand.bbox[3] > area * 1.04
                    and _inter(item.bbox, cand.bbox) >= 0.55 * area
                    for cand in ordered_shapes
                )
                better_nested_badge = (
                    isinstance(item, VisualAssetSpec)
                    and item.asset_kind == 'icon'
                    and match.role == 'card'
                    and any(
                        cand.id != item.id
                        and cand.role == 'circle_badge'
                        and (cand.bbox[2] * cand.bbox[3]) > area * 1.04
                        and (cand.bbox[2] * cand.bbox[3]) < 0.45 * (match.bbox[2] * match.bbox[3])
                        and _center_in(item.bbox, cand.bbox)
                        and _inter(item.bbox, cand.bbox) >= 0.65 * area
                        for cand in ordered_shapes
                    )
                )
                better_nested_subcontainer = (
                    isinstance(item, TextBlockSpec)
                    and match.role in ('card', 'outer_group_frame')
                    and any(
                        cand.id != item.id
                        and cand.role in ('subcard', 'header_pill', 'banner', 'arrow_tag', 'section_tag', 'dropdown_box')
                        and area * 1.05 < (cand.bbox[2] * cand.bbox[3]) < 0.78 * (match.bbox[2] * match.bbox[3])
                        and _center_in(item.bbox, cand.bbox)
                        and _inter(item.bbox, cand.bbox) >= 0.60 * area
                        for cand in ordered_shapes
                    )
                )
                if not (match.role == 'outer_group_frame' and better_non_frame) and not better_nested_badge and not better_nested_subcontainer:
                    mb = match.bbox
                    if match.role in ('header_pill', 'banner', 'section_tag', 'arrow_tag', 'circle_badge'):
                        exp_mb = [mb[0] - 24.0, mb[1] - 28.0, mb[2] + 48.0, mb[3] + 56.0]
                        if _inter(item.bbox, exp_mb) >= 0.35 * area:
                            chosen = match.id
                    if chosen is None and _inter(item.bbox, mb) >= 0.45 * area:
                        chosen = match.id
        if chosen is None:
            item_role = getattr(item, 'role', None)
            for cand in ordered_shapes:
                if cand.id == item.id:
                    continue
                cand_area = cand.bbox[2] * cand.bbox[3]
                if item_role in ('outer_group_frame', 'header_pill', 'banner') and cand.role == 'outer_group_frame':
                    if cand.geometry == 'ellipse' or cand_area <= area * 1.35:
                        continue
                if item_role == 'outer_group_frame' and cand.role in ('header_pill', 'banner', 'card', 'subcard'):
                    continue
                if cand_area <= area * 1.04:
                    continue
                cb = cand.bbox
                if cand.role in ('subcard', 'header_pill', 'arrow_tag', 'card') and cb[3] <= (240.0 if cand.role == 'subcard' else 80.0) and isinstance(item, TextBlockSpec):
                    cb = [cb[0], cb[1] - 6.0, cb[2], cb[3] + 12.0]
                if _inter(item.bbox, cb) >= (0.55 * area if cb is not cand.bbox else 0.65 * area):
                    chosen = cand.id
                    break
        if chosen is not None:
            parent_of[item.id] = chosen
    return parent_of


def _resolve_unified_host_dag(
    shapes: list[NativeShapeSpec],
    assets: list[VisualAssetSpec],
    texts: list[TextBlockSpec],
    parent_of: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct unified cycle-free containment DAG `host_of` across BOTH `shapes` AND
    host `photo` assets (`host_id` or spatial containment)."""
    p_shapes = parent_of if parent_of is not None else _resolve_shape_children(shapes, assets, texts)
    shape_by_id = {s.id: s for s in shapes}
    photos = sorted(
        [a for a in assets if a.asset_kind == 'photo'],
        key=lambda a: a.bbox[2] * a.bbox[3],
    )
    photo_by_id = {p.id: p for p in photos}
    host_of: dict[str, str] = dict(p_shapes)

    # 1. Host overlay shapes (`sh_ppill_*`, `host_id`, or small non-frame shapes enclosed inside a photo)
    for s in shapes:
        if s.role == 'outer_group_frame':
            continue
        s_area = max(1.0, s.bbox[2] * s.bbox[3])
        cur_p = host_of.get(s.id)
        cur_p_area = (shape_by_id[cur_p].bbox[2] * shape_by_id[cur_p].bbox[3]) if cur_p in shape_by_id else float('inf')

        explicit_h = getattr(s, 'host_id', None) or (s.parent_id if s.parent_id in photo_by_id else None)
        if explicit_h and explicit_h in photo_by_id:
            ph = photo_by_id[explicit_h]
            ph_area = max(1.0, ph.bbox[2] * ph.bbox[3])
            if (s_area * 1.08 < ph_area < cur_p_area
                    and _center_in(s.bbox, ph.bbox) and _inter(s.bbox, ph.bbox) >= 0.50 * s_area):
                host_of[s.id] = ph.id
                continue

        for ph in photos:
            ph_area = max(1.0, ph.bbox[2] * ph.bbox[3])
            if ph_area <= s_area * 1.15 or ph_area >= cur_p_area:
                continue
            if _center_in(s.bbox, ph.bbox) and _inter(s.bbox, ph.bbox) >= 0.55 * s_area:
                host_of[s.id] = ph.id
                if s.host_id is None:
                    s.host_id = ph.id
                break

    # 2. Host icons and texts directly over photos when not already inside a smaller overlay shape
    for item in [*assets, *texts]:
        if getattr(item, 'asset_kind', None) == 'photo':
            continue
        it_area = max(1.0, item.bbox[2] * item.bbox[3])
        cur_p = host_of.get(item.id)
        cur_p_area = (shape_by_id[cur_p].bbox[2] * shape_by_id[cur_p].bbox[3]) if cur_p in shape_by_id else float('inf')

        explicit_p = getattr(item, 'parent_id', None)
        if explicit_p and explicit_p in photo_by_id:
            ph = photo_by_id[explicit_p]
            ph_area = max(1.0, ph.bbox[2] * ph.bbox[3])
            if (it_area * 1.05 < ph_area < cur_p_area
                    and _center_in(item.bbox, ph.bbox) and _inter(item.bbox, ph.bbox) >= 0.50 * it_area):
                host_of[item.id] = ph.id
                continue

        for ph in photos:
            ph_area = max(1.0, ph.bbox[2] * ph.bbox[3])
            if ph_area <= it_area * 1.10 or ph_area >= cur_p_area:
                continue
            if _center_in(item.bbox, ph.bbox) and _inter(item.bbox, ph.bbox) >= 0.50 * it_area:
                host_of[item.id] = ph.id
                break

    # 3. Guarantee strict DAG acyclicity
    for node_id in list(host_of):
        seen = {node_id}
        cur = host_of.get(node_id)
        while cur is not None:
            if cur in seen:
                host_of.pop(node_id, None)
                break
            seen.add(cur)
            cur = host_of.get(cur)

    return host_of


def _cluster_grid_siblings(shapes: list[NativeShapeSpec]) -> dict[str, list[NativeShapeSpec]]:
    """Group sibling shapes by explicit `grid_group` or non-overlapping same-role rows/columns.
    Clusters horizontal `auto_row`s BEFORE vertical `auto_col`s and strictly forbids merging
    overlapping or same-row pills into an `auto_col` (`P05`)."""
    groups: dict[str, list[NativeShapeSpec]] = {}
    ungrouped: list[NativeShapeSpec] = []
    for s in shapes:
        if s.role in ('outer_group_frame', 'connector_arrow', 'divider_line'):
            continue
        if s.grid_group:
            groups.setdefault(f'gg:{s.grid_group}', []).append(s)
        else:
            ungrouped.append(s)

    by_role: dict[str, list[NativeShapeSpec]] = {}
    for s in ungrouped:
        by_role.setdefault(s.role, []).append(s)

    for role, items in by_role.items():
        if len(items) < 2:
            continue
        used: set[str] = set()
        # 1. Horizontal rows FIRST (`auto_row`) — prevents same-row pills from getting stolen by `auto_col`
        for a in sorted(items, key=lambda x: (x.bbox[1], x.bbox[0])):
            if a.id in used:
                continue
            cy_a = a.bbox[1] + 0.5 * a.bbox[3]
            row = [a]
            for b in sorted(items, key=lambda x: x.bbox[0]):
                if b.id == a.id or b.id in used:
                    continue
                cy_b = b.bbox[1] + 0.5 * b.bbox[3]
                if (
                    abs(cy_b - cy_a) <= 18.0
                    and abs(b.bbox[2] - a.bbox[2]) <= max(24.0, 0.25 * max(a.bbox[2], b.bbox[2]))
                    and abs(b.bbox[3] - a.bbox[3]) <= max(20.0, 0.25 * max(a.bbox[3], b.bbox[3]))
                    and all(_inter(b.bbox, r_mem.bbox) <= 0.05 * min(b.bbox[2] * b.bbox[3], r_mem.bbox[2] * r_mem.bbox[3]) for r_mem in row)
                ):
                    row.append(b)
            if len(row) >= 2:
                groups[f'auto_row:{role}:{a.id}'] = sorted(row, key=lambda s: s.bbox[0])
                used.update(s.id for s in row)

        # 2. Vertical columns SECOND (`auto_col`) — strictly requires zero vertical overlap (`y_gap >= 4px`)
        for a in sorted(items, key=lambda x: (x.bbox[0], x.bbox[1])):
            if a.id in used:
                continue
            col = [a]
            for b in sorted(items, key=lambda x: x.bbox[1]):
                if b.id == a.id or b.id in used:
                    continue
                if (
                    abs(b.bbox[0] - a.bbox[0]) <= 18.0
                    and abs(b.bbox[2] - a.bbox[2]) <= max(24.0, 0.25 * max(a.bbox[2], b.bbox[2]))
                    and abs(b.bbox[3] - a.bbox[3]) <= max(22.0, 0.35 * max(a.bbox[3], b.bbox[3]))
                    and all(
                        max(b.bbox[1], c_mem.bbox[1]) - min(b.bbox[1] + b.bbox[3], c_mem.bbox[1] + c_mem.bbox[3]) >= 4.0
                        for c_mem in col
                    )
                ):
                    col.append(b)
            if len(col) >= 2:
                groups[f'auto_col:{role}:{a.id}'] = sorted(col, key=lambda s: s.bbox[1])
                used.update(s.id for s in col)

    return {k: v for k, v in groups.items() if len(v) >= 2}


def crossing_frames(header, shapes):
    if header.role not in ('header_pill', 'section_tag', 'arrow_tag', 'banner') and header.geometry != 'round2SameRect':
        return []
    x, y, w, h = header.bbox
    result = []
    for frame in shapes:
        fx, fy, fw, fh = frame.bbox
        if frame.id == header.id or frame.role not in ('outer_group_frame', 'card') or fw * fh < 1.5 * w * h:
            continue
        overlap_x = min(x + w, fx + fw) - max(x, fx)
        overlap_y = min(y + h, fy + fh) - max(y, fy)
        if (y - 2 <= fy <= y + h - 2 and overlap_x >= min(16, w / 2)) or (
            overlap_y >= min(12, h / 2) and any(x - 2 <= side <= x + w + 2 for side in (fx, fx + fw))
        ):
            result.append(frame)
    return result


def _ground_source_boxes(bp, pack, src_lab, w_img, h_img, lf, local_masks):
    rejected_aids = set(bp.rejected_anchor_ids or [])
    anchor_by_id: dict[str, CVAnchor] = {a.id: a for a in pack.anchors if a.id not in rejected_aids}
    _release_sibling_anchor_collisions(bp.shapes)
    _ground_compact_children(bp, anchor_by_id, w_img, h_img, lf)
    source_bboxes: dict[str, list[float]] = {}
    anchor_peers = [(s.id, s.role, list(s.bbox)) for s in bp.shapes]

    for s in bp.shapes:
        orig_bb = _clip_box(s.bbox, w_img, h_img)
        bound = [
            anchor_by_id[aid]
            for aid in ([s.anchor_id] if s.anchor_id else []) + list(s.merge_anchor_ids)
            if aid and aid in anchor_by_id
        ]
        if bound and not _is_locked(lf, s.id, 'bbox'):
            ux0 = min(a.source_bbox[0] for a in bound)
            uy0 = min(a.source_bbox[1] for a in bound)
            ux1 = max(a.source_bbox[0] + a.source_bbox[2] for a in bound)
            uy1 = max(a.source_bbox[1] + a.source_bbox[3] for a in bound)
            cand_bb = _clip_box([ux0, uy0, ux1 - ux0, uy1 - uy0], w_img, h_img)
            orig_area = max(1.0, orig_bb[2] * orig_bb[3])
            cand_area = max(1.0, cand_bb[2] * cand_bb[3])
            inter_c = _inter(cand_bb, orig_bb)
            iou_c = inter_c / max(1.0, orig_area + cand_area - inter_c)
            exp_cand = [cand_bb[0] - 4.0, cand_bb[1] - 4.0, cand_bb[2] + 8.0, cand_bb[3] + 8.0]
            explicit_kids_in_orig = [
                it for it in [*bp.shapes, *bp.visual_assets, *bp.text_blocks]
                if it.id != s.id and getattr(it, 'parent_id', None) == s.id and _center_in(it.bbox, orig_bb)
            ]
            unsafe_geometry = rejects_anchor_geometry(
                s, orig_bb, cand_bb, [it.bbox for it in explicit_kids_in_orig], anchor_peers,
            )
            shrinks_onto_inner_icon = bool(
                s.role == 'circle_badge'
                and cand_area < 0.78 * orig_area
                and any(
                    va_k.asset_kind == 'icon'
                    and (va_k.parent_id == s.id or _center_in(va_k.bbox, orig_bb))
                    and (va_k.bbox[2] * va_k.bbox[3]) >= 0.52 * cand_area
                    for va_k in bp.visual_assets
                )
            )
            from ..planning.sanitize_rules import shrinks_continuous_pill_surface
            shrinks_pill = shrinks_continuous_pill_surface(src_lab, s, orig_bb, cand_bb, local_masks.get('fg_ink_union'))
            if shrinks_pill or cand_area < 0.42 * orig_area or iou_c < 0.38 or unsafe_geometry or shrinks_onto_inner_icon:
                s.bbox = orig_bb
                s.anchor_id = None
                s.merge_anchor_ids = []
                s.bbox_source = 'vlm_fallback'
            else:
                s.bbox = cand_bb
                s.bbox_source = 'cv_anchor'
                p_anc = bound[0]
                if (len(bound) == 1 and p_anc.category_hint == 'pill_or_banner' and p_anc.surface_polarity == 'dark'
                        and s.role in ('banner', 'header_pill', 'section_tag') and s.fill_mode != 'none'
                        and s.geometry in ('rect', 'roundRect', 'round2SameRect', 'round2DiagRect')):
                    s.bbox = dark_banner_surface_bbox(src_lab, s.bbox)
                if (
                    not _is_locked(lf, s.id, 'geometry')
                    and p_anc.geometry_hint in ('parallelogram', 'homePlate', 'round2SameRect')
                    and (p_anc.geometry_hint == 'round2SameRect' or (s.role in ('section_tag', 'arrow_tag', 'header_pill') and s.bbox[3] <= 90.0))
                ):
                    s.geometry = p_anc.geometry_hint  # type: ignore[assignment]
                if not _is_locked(lf, s.id, 'adj_px') and s.adj_px is None and p_anc.slant_adj_px is not None and s.geometry in ('parallelogram', 'homePlate'):
                    s.adj_px = p_anc.slant_adj_px
                if not _is_locked(lf, s.id, 'corner_radius_px') and s.corner_radius_px is None and p_anc.corner_radius_px is not None and s.geometry == 'roundRect':
                    s.corner_radius_px = p_anc.corner_radius_px
        else:
            s.bbox = orig_bb
        if (
            s.bbox_source == 'vlm_fallback'
            and s.role in ('header_pill', 'section_tag', 'banner')
            and not _is_locked(lf, s.id, 'bbox')
            and s.fill_mode != 'none'
        ):
            grounded = dark_banner_surface_bbox(src_lab, s.bbox)
            if grounded != s.bbox and measure_boundary_de2000(
                src_lab, grounded, local_masks.get('fg_ink_union')
            ) > measure_boundary_de2000(src_lab, s.bbox, local_masks.get('fg_ink_union')):
                s.bbox = grounded
        source_bboxes[s.id] = list(s.bbox)

    for va in bp.visual_assets:
        orig_vb = _clip_box(va.bbox, w_img, h_img)
        bound_v = [
            anchor_by_id[aid]
            for aid in ([va.anchor_id] if va.anchor_id else []) + list(va.merge_anchor_ids)
            if aid and aid in anchor_by_id
        ]
        if bound_v and not _is_locked(lf, va.id, 'bbox'):
            ux0 = min(a.source_bbox[0] for a in bound_v)
            uy0 = min(a.source_bbox[1] for a in bound_v)
            ux1 = max(a.source_bbox[0] + a.source_bbox[2] for a in bound_v)
            uy1 = max(a.source_bbox[1] + a.source_bbox[3] for a in bound_v)
            cand_vb = _clip_box([ux0, uy0, ux1 - ux0, uy1 - uy0], w_img, h_img)
            orig_v_area = max(1.0, orig_vb[2] * orig_vb[3])
            cand_v_area = max(1.0, cand_vb[2] * cand_vb[3])
            inter_v = _inter(cand_vb, orig_vb)
            iou_v = inter_v / max(1.0, orig_v_area + cand_v_area - inter_v)
            if cand_v_area < 0.42 * orig_v_area or cand_v_area > 2.6 * orig_v_area or iou_v < 0.38:
                va.bbox = orig_vb
                va.anchor_id = None
                va.merge_anchor_ids = []
                va.bbox_source = 'vlm_fallback'
            else:
                va.bbox = cand_vb
                va.bbox_source = 'cv_anchor'
        else:
            va.bbox = orig_vb
        source_bboxes[va.id] = list(va.bbox)

    for tb in bp.text_blocks:
        tb.bbox = _clip_box(tb.bbox, w_img, h_img)
        source_bboxes[tb.id] = list(tb.bbox)
    return source_bboxes


def _display_backing_evidence(measured, source, lab, shape):
    """Measure a card's surface independently of its owned foreground content."""
    import cv2
    import numpy as np
    from ..core.color_lab import delta_e_cie2000
    from ..planning.sanitize_rules import _is_clean_overlay_card_surface
    from ..perception.ridge_outline import _ridge_outline
    bp = measured['blueprint']
    height, width = source.shape[:2]
    masks = measured.get('masks') or {}
    ink = masks.get('fg_ink_union')
    if ink is None:
        ink = masks.get('fg_ink_mask', measured.get('fg_ink_mask'))
    excluded = np.zeros((height, width), bool) if ink is None else ink.astype(bool).copy()
    def roi(box):
        x, y, w, h = map(round, box)
        return np.s_[max(0, y):max(0, min(height, y+h)), max(0, x):max(0, min(width, x+w))]
    parents = measured.get('parent_of', {})
    intrinsic = {t.id for t in bp.text_blocks if t.intrinsic}
    explicit_parents = {t.id: t.parent_id for t in bp.text_blocks}
    owned = []
    for node in measured['text_nodes']:
        box = node.get('source_text_bbox', node['bbox'])
        if node['id'] not in intrinsic and (parents.get(node['id']) == shape.id
                or node.get('parent_id') == shape.id or explicit_parents.get(node['id']) == shape.id
                or _inter(box, shape.bbox) >= .8 * box[2] * box[3]):
            owned.append(node)
        sl = roi(box)
        crop = source[sl]
        if crop.size:
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            _, strokes = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if .005 < (strokes > 0).mean() < .65:
                excluded[sl] |= cv2.dilate(strokes, np.ones((3, 3), np.uint8)) > 0
    children = []
    for item in [*bp.shapes, *bp.visual_assets]:
        area = item.bbox[2] * item.bbox[3]
        if item.id != shape.id and (item.parent_id == shape.id or parents.get(item.id) == shape.id
                or (area < .75 * shape.bbox[2] * shape.bbox[3] and _inter(item.bbox, shape.bbox) >= .8 * area)):
            excluded[roi(item.bbox)] = True
            if getattr(item, 'role', '') in ('accent_bar', 'subcard', 'header_pill', 'circle_badge', 'dropdown_box', 'divider_line'):
                children.append(item)
    boundary = measure_boundary_de2000(lab, shape.bbox, excluded)
    ridge = _ridge_outline(source, excluded, shape)
    clean = _is_clean_overlay_card_surface(lab, shape.bbox, excluded)
    x, y, w, h = shape.bbox
    def samples(box):
        sl = roi(box)
        return lab[sl][~excluded[sl]]
    edges = []
    for outer, inner in [([x-6,y,5,h],[x+2,y,5,h]), ([x+w+1,y,5,h],[x+w-7,y,5,h]),
                         ([x,y-6,w,5],[x,y+2,w,5]), ([x,y+h+1,w,5],[x,y+h-7,w,5])]:
        a, b = samples(outer), samples(inner)
        if len(a) >= 5 and len(b) >= 5:
            edges.append(float(delta_e_cie2000(np.median(a, axis=0), np.median(b, axis=0))))
    # Smooth scenic drift can bias the aggregate ring median despite open in-bounds sides.
    if len(edges) >= 2 and max(edges) < 4 and ridge is None:
        boundary = min(boundary, max(edges))
    pixels = samples(shape.bbox)
    scenic = len(pixels) >= 12 and (pixels.std(axis=0).max() > 11 or
        np.linalg.norm(np.percentile(pixels[:,1:],90,axis=0)-np.percentile(pixels[:,1:],10,axis=0)) > 14)
    sibling = any(peer.id != shape.id and peer.role == shape.role
        and (abs(peer.bbox[0]-x) <= 18 or abs(peer.bbox[1]-y) <= 18)
        and .68 <= peer.bbox[2]/max(1,w) <= 1.48 and .68 <= peer.bbox[3]/max(1,h) <= 1.48
        and boundary >= 2.8 and measure_boundary_de2000(lab, peer.bbox, excluded) >= 2.8 for peer in bp.shapes)
    return owned, children, boundary, ridge, clean, edges, scenic, sibling
