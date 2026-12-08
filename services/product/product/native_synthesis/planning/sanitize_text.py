"""Assign cleaned OCR to native text while respecting occupied regions."""
from __future__ import annotations
from ..contracts import TextBlockSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_size as _clip_box
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import iou as _iou
from ..core.geometry import union_boxes as _union_boxes
from ..planning.sanitize_rules import _is_ocr_covered_by_clean_texts
from ..planning.sanitize_rules import _is_valid_ocr_typo_fix
from ..planning.sanitize_rules import _trim_text_bbox_against_obstacles
import re


def _ground_text_around_dividers(
    bp, suppressed_tb_ids, intrinsic_bboxes, ocr_by_id, intrinsic_ocr_ids, _blocked_by_ui_or_logo,
    icon_boxes, claimed_ocr_ids, w, h, src_rgb, bar_boxes, pre_trim_boxes, clean_texts, _uniq,
):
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
    return clean_texts


def _recover_unclaimed_text(
    local_ocr_list, claimed_ocr_ids, intrinsic_ocr_ids, w, h, logo_only_boxes, icon_boxes,
    _in_protected_ui_header, ui_only_boxes, overlay_pill_boxes, intrinsic_bboxes,
    static_master_mask, non_reclaim_boxes, clean_texts, ocr_by_id, seq, seen_ids, bar_boxes, bp,
):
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
