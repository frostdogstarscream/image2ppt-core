"""Place a calibrated text block within measured bounds."""
from __future__ import annotations
from ..core.geometry import container_usable_chord_x as _container_usable_chord_x
from ..core.geometry import inter_area as _inter
from .typography_primitives import PX_PER_PT, _header_label_alignment


def _place_calibrated_text_box(
    bbox_locked, bx, by, bw, bh, horz_accent_boxes, enclosing_shape, text_count_in_parent,
    same_parent_peers, t_align, has_bullets, raw_lines_txt, align_locked, tb, v_anchor,
    vert_accent_boxes, want_w, is_single_line, pad_w, w_img, sole_text_in_card, shape_by_id, tb_cx,
    preserved_shell, ink_box, size_locked, est_text_w, size_pt, max_em,
):
    if bbox_locked:
        new_x, new_y, new_w, new_h = bx, by, bw, bh
    else:
        new_x, new_y, new_w, new_h = bx, max(0.0, by - 2.0), bw, bh + 4.0

        # Clear any overlapping horizontal underline accent bar
        for hb in horz_accent_boxes:
            if (min(bx + bw, hb[0] + hb[2]) - max(bx, hb[0])) >= 12.0 and _inter([bx, new_y, bw, new_h], hb) > 0.0:
                hb_cy = hb[1] + hb[3] * 0.5
                if (by + bh * 0.5) <= hb_cy:
                    new_h = max(12.0, min(new_h, hb[1] - 3.0 - new_y))
                else:
                    ny_cand = hb[1] + hb[3] + 4.0
                    new_h = max(12.0, (new_y + new_h) - ny_cand)
                    new_y = ny_cand

        if enclosing_shape is not None:
            sx, sy, sw, sh = enclosing_shape.bbox
            # Clamp ellipse vertical band away from extreme top/bottom curvature (`P05`)
            if enclosing_shape.geometry == 'ellipse' and text_count_in_parent >= 2:
                min_ey = sy + max(4.0, 0.10 * sh)
                max_ey1 = sy + sh - max(4.0, 0.10 * sh)
                if new_y + new_h > max_ey1:
                    new_y = max(min_ey, max_ey1 - new_h)
                    new_h = max(14.0, min(new_h, max_ey1 - new_y))
                elif new_y < min_ey:
                    new_y = min_ey

            chord_x0, chord_x1 = _container_usable_chord_x(enclosing_shape, new_y, new_y + new_h, pad_x=8.0)

            has_horz_peer = any(
                (min(by + bh, pb[1] + pb[3]) - max(by, pb[1])) > 4.0
                and (
                    pb[0] + pb[2] < bx + 8.0
                    or pb[0] > bx + bw - 8.0
                    or (
                        pb[2] <= 90.0
                        and (
                            (pb[0] <= bx + 36.0 and pb[0] + pb[2] < bx + bw - 36.0)
                            or (pb[0] > bx + 36.0 and pb[0] + pb[2] >= bx + bw - 36.0)
                        )
                    )
                )
                for pb in same_parent_peers
            )
            pure_center_roles = ('circle_badge', 'header_pill', 'section_tag')
            compact_center = enclosing_shape.role in ('card', 'subcard') and sh <= 200 and t_align == 'center'
            short_label = not has_bullets and len(raw_lines_txt) <= 3
            if (
                text_count_in_parent == 1
                and not same_parent_peers and short_label
                and (enclosing_shape.role in pure_center_roles or compact_center)
            ):
                if not align_locked and not compact_center:
                    t_align = _header_label_alignment(tb, enclosing_shape)
                v_anchor = 'middle'
                cx_in0, cx_in1 = _container_usable_chord_x(enclosing_shape, sy + 1.0, sy + sh - 1.0, pad_x=2.0)
                new_x = max(cx_in0, bx) if t_align == 'left' else cx_in0
                new_y = sy + 1.0
                right_edge = min(cx_in1, bx + bw) if t_align == 'right' else cx_in1
                new_w = max(12.0, right_edge - new_x)
                new_h = max(12.0, sh - 2.0)
            elif has_horz_peer or t_align != 'center':
                vert_ov_peers = [pb for pb in same_parent_peers if (min(by + bh, pb[1] + pb[3]) - max(by, pb[1])) >= 4.0]
                left_peers = [
                    pb for pb in vert_ov_peers
                    if not (pb[2] > 76.0 and pb[0] + pb[2] > bx + 0.42 * bw)
                    and not (pb[2] <= 8.0 and bx + 20.0 < pb[0] < bx + bw - 20.0)
                    and (
                        (pb[0] + pb[2]) <= bx + min(36.0, 0.42 * bw)
                        or (pb[2] <= 76.0 and pb[0] <= bx + 20.0 and (pb[0] + pb[2]) < bx + bw - 28.0)
                    )
                ]
                right_peers = [
                    pb for pb in vert_ov_peers
                    if pb[0] >= bx + max(bw - 36.0, 0.58 * bw)
                ]
                min_x0 = chord_x0
                if left_peers:
                    min_x0 = max(min_x0, max(pb[0] + pb[2] for pb in left_peers) + 10.0)
                for ab in vert_accent_boxes:
                    if ab[0] <= bx + 20.0 and ab[0] + ab[2] >= bx - 32.0 and (min(by + bh, ab[1] + ab[3]) - max(by, ab[1])) >= 5.0:
                        min_x0 = max(min_x0, ab[0] + ab[2] + 10.0)
                max_x1 = chord_x1
                if right_peers:
                    max_x1 = min(max_x1, min(pb[0] for pb in right_peers) - 8.0)
                new_x = max(bx, min_x0)
                if new_x > max_x1 - 16.0:
                    new_x = max(chord_x0, min_x0)
                avail_w = max(16.0, max_x1 - new_x)
                new_w = min(avail_w, max(min(bw, avail_w), min(want_w, avail_w)))
                if (t_align == 'left' and enclosing_shape.role in ('card', 'subcard')
                        and 56 <= sh <= 165 and text_count_in_parent == 1 and not same_parent_peers
                        and not has_bullets and len(raw_lines_txt) <= 4):
                    new_y, new_h, v_anchor = sy + 6.0, sh - 12.0, 'middle'
                elif text_count_in_parent == 1 and is_single_line and enclosing_shape.role in ('banner', 'header_pill', 'dropdown_box', 'subcard', 'section_tag'):
                    new_y = sy + 1.0
                    new_h = max(14.0, sh - 2.0)
                    v_anchor = 'middle'
                    if not align_locked and enclosing_shape.role in ('banner', 'header_pill') and left_peers:
                        t_align = 'left'
                elif text_count_in_parent >= 2:
                    pad_v = max(6.0, 0.10 * sh) if enclosing_shape.geometry == 'ellipse' else 2.0
                    new_y = max(sy + pad_v, by - 2.0)
                    new_h = min(sy + sh - new_y - pad_v, bh + 4.0)
                    if new_h < 14.0:
                        new_h = min(bh + 4.0, max(14.0, sh - 2.0 * pad_v))
            else:
                cx_in0, cx_in1 = _container_usable_chord_x(enclosing_shape, new_y, new_y + new_h, pad_x=4.0)
                if bw <= (cx_in1 - cx_in0):
                    new_x = cx_in0
                    new_w = max(12.0, cx_in1 - cx_in0)
                else:
                    new_x = max(0.0, bx - pad_w * 0.5)
                    new_w = min(float(w_img) - new_x, bw + pad_w)
                if (
                    text_count_in_parent == 1
                    and is_single_line
                    and (
                        enclosing_shape.role in ('banner', 'header_pill', 'dropdown_box', 'section_tag', 'circle_badge')
                        or (not same_parent_peers and enclosing_shape.role == 'subcard')
                        or sole_text_in_card
                    )
                ):
                    new_y = sy + 1.0
                    new_h = max(14.0, sh - 2.0)
                    v_anchor = 'middle'
                elif sole_text_in_card:
                    new_y = sy + 6.0
                    new_h = max(20.0, sh - 12.0)
                    v_anchor = 'middle'
                elif text_count_in_parent >= 2:
                    pad_v = max(6.0, 0.10 * sh) if enclosing_shape.geometry == 'ellipse' else 2.0
                    new_y = max(sy + pad_v, by - 2.0)
                    new_h = min(sy + sh - new_y - pad_v, bh + 4.0)
                    if new_h < 14.0:
                        new_h = min(bh + 4.0, max(14.0, sh - 2.0 * pad_v))
        else:
            # Unparented canvas text: enforce >= 10-14px clearance past any left vertical accent bar (NEVER reverted!)
            min_x0 = 0.0
            for ab in vert_accent_boxes:
                ov_y = min(by + bh, ab[1] + ab[3]) - max(by, ab[1])
                if ov_y >= 6.0 and ab[0] <= bx + 24.0 and (ab[0] + ab[2]) >= bx - 36.0:
                    gap_b = 12.0 if tb.role == 'main_title' else 10.0
                    min_x0 = max(min_x0, ab[0] + ab[2] + gap_b)
            for pb in same_parent_peers:
                ov_y = min(by + bh, pb[1] + pb[3]) - max(by, pb[1])
                if ov_y >= 6.0 and (pb[0] + pb[2]) <= bx + 24.0 and (pb[0] + pb[2]) >= bx - 24.0 and pb[2] <= 72.0:
                    min_x0 = max(min_x0, pb[0] + pb[2] + 8.0)

            if t_align == 'center':
                if min_x0 <= 0.0:
                    new_x = max(0.0, bx - pad_w * 0.5)
                    new_w = min(float(w_img) - new_x, bw + pad_w)
                else:
                    new_x = max(bx, min_x0)
                    new_w = min(float(w_img) - new_x - 8.0, want_w)
                if is_single_line and tb.role in ('main_title', 'subtitle', 'footer'):
                    ornaments = [s.bbox for s in shape_by_id.values()
                                 if s.role in ('accent_bar', 'divider_line') and s.parent_id is None
                                 and s.bbox[1] < by + bh and s.bbox[1] + s.bbox[3] > by]
                    left = max((p[0] + p[2] for p in ornaments if p[0] + p[2] <= bx), default=None)
                    right = min((p[0] for p in ornaments if p[0] >= bx + bw), default=None)
                    peers = [p for p in same_parent_peers if p[1] < by + bh and p[1] + p[3] > by]
                    if left is not None and right is not None:
                        slot_center = (left + right) / 2
                        available = right - left - 16
                        occupied = any(p[0] < right and p[0] + p[2] > left for p in peers)
                        if not occupied and abs(slot_center - tb_cx) <= 20 and available > 0:
                            new_w = available if available <= 1.6 * bw else min(new_w, available)
                            new_x = slot_center - new_w / 2
                            v_anchor = 'middle'
                    elif not ornaments and not peers and min_x0 <= 0 and abs(tb_cx - w_img / 2) <= 22:
                        new_x = (w_img - new_w) / 2
            else:
                max_x1 = float(w_img - 8)
                for pb in same_parent_peers:
                    if pb[0] > bx + bw * 0.55 and pb[1] < by + bh and (pb[1] + pb[3]) > by:
                        max_x1 = min(max_x1, pb[0] - 8.0)
                new_x = max(bx, min_x0)
                avail_u = max(24.0, max_x1 - new_x)
                new_w = min(avail_u, max(min(bw, avail_u), want_w))

        if sole_text_in_card and enclosing_shape is not None and has_bullets:
            new_y = enclosing_shape.bbox[1] + 6.0
            new_h = max(20.0, enclosing_shape.bbox[3] - 12.0)
            v_anchor = 'middle'
    if preserved_shell and not bbox_locked:
        new_x, new_y, bw, bh = ink_box
        available = min(
            [float(w_img) - new_x]
            + [
                p[0] - new_x - 4
                for p in same_parent_peers
                if p[0] >= new_x + bw and p[1] < new_y + bh and p[1] + p[3] > new_y
            ]
        )
        if not size_locked and est_text_w + 14 > available:
            size_pt *= max(0.94, min(1, (available - 14) / max(1, est_text_w)))
        new_w = min(available, max(bw, PX_PER_PT * size_pt * max_em + 14))
        if t_align == 'center':
            new_x = max(0, new_x + (bw - new_w) / 2)
        new_h, v_anchor = bh, 'top'
    return new_x, new_y, new_w, new_h, bw, t_align, v_anchor, size_pt
