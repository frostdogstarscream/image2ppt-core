"""Style layout: badge composites."""
from __future__ import annotations

from ..blueprint import has_visible_ellipse_surface
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import VisualAssetSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import lab_chroma
from statistics import median
import cv2
import math
import numpy as np
from .typography_primitives import (_enforce_square_bbox, _hex, _is_locked)
from .decorations import (_measure_icon_pad_contrast)
from .surface_sampling import (_measure_icon_pad_width, _sample_photo_overlay_pill)
from .containment_dag import (_resolve_shape_children)


def _complete_photo_overlay_pills(
    bp: NativeSlideBlueprint,
    source_rgb: np.ndarray,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray,
    w_img: int,
    h_img: int,
) -> None:
    """Polarity-agnostic capsule recovery inside `photo` assets (`P10` white thumb pills AND
    dark/translucent photo caption bars), binding `host_id = va.id` and discovering left icons."""
    photo_vas = [a for a in bp.visual_assets if a.asset_kind == 'photo']
    if not photo_vas:
        return
    used_sids = {s.id for s in bp.shapes}
    used_aids = {a.id for a in bp.visual_assets}
    created_pills: list[NativeShapeSpec] = []

    for tb in bp.text_blocks:
        if getattr(tb, 'intrinsic', False):
            continue
        tcx = tb.bbox[0] + tb.bbox[2] * 0.5
        tcy = tb.bbox[1] + tb.bbox[3] * 0.5
        va = min(
            (a for a in photo_vas if _center_in(tb.bbox, a.bbox)),
            key=lambda a: a.bbox[2] * a.bbox[3],
            default=None,
        )
        if va is None:
            continue
        already_in_shape = any(
            s.role != 'outer_group_frame'
            and s.bbox[2] * s.bbox[3] < 0.72 * (va.bbox[2] * va.bbox[3])
            and s.bbox[0] - 4.0 <= tcx <= s.bbox[0] + s.bbox[2] + 4.0
            and s.bbox[1] - 4.0 <= tcy <= s.bbox[1] + s.bbox[3] + 4.0
            for s in bp.shapes
        )
        if already_in_shape:
            continue

        sample = _sample_photo_overlay_pill(tb, va, source_rgb, src_lab, fg_ink_mask, w_img, h_img, tcx, tcy)
        if sample is None:
            continue
        px_p, py_p, pw_p, ph_p, surf_lab, surf_rgb = sample

        sid = f'sh_ppill_{tb.id}'
        while sid in used_sids:
            sid += '_p'
        used_sids.add(sid)
        fill_hex = 'FFFFFF' if (float(surf_lab[0]) >= 90.0 and float(lab_chroma(surf_lab)) < 8.0) else _hex(surf_rgb)
        pill_sh = NativeShapeSpec(
            id=sid,
            role='subcard',
            geometry='roundRect',
            bbox=_clip_box([px_p, py_p, pw_p, ph_p], w_img, h_img),
            parent_id=va.parent_id,
            host_id=va.id,
            fill_mode='solid',
            fill_color=fill_hex,
            corner_radius_px=round(ph_p * 0.5, 1),
        )
        bp.shapes.append(pill_sh)
        created_pills.append(pill_sh)
        tb.parent_id = sid
        if sid not in va.overlay_erase_ids:
            va.overlay_erase_ids.append(sid)

        # Polarity-agnostic left icon discovery inside the recovered capsule
        ix_l = max(0, int(round(pill_sh.bbox[0] + 6.0)))
        ix_r = min(w_img, int(round(min(pill_sh.bbox[0] + pill_sh.bbox[2] * 0.45, pill_sh.bbox[0] + 68.0))))
        iy_t = max(0, int(round(pill_sh.bbox[1] + 4.0)))
        iy_b = min(h_img, int(round(pill_sh.bbox[1] + pill_sh.bbox[3] - 4.0)))
        if ix_r > ix_l + 12 and iy_b > iy_t + 12:
            ic_lab_p = src_lab[iy_t:iy_b, ix_l:ix_r]
            ic_m = delta_e_cie2000(ic_lab_p, surf_lab) >= 14.0
            n_ic, _, istats, _ = cv2.connectedComponentsWithStats(ic_m.astype(np.uint8), 8)
            ic_cands = [
                istats[k] for k in range(1, n_ic)
                if int(istats[k, 4]) >= 18 and 10 <= int(istats[k, 2]) <= 46 and 10 <= int(istats[k, 3]) <= 46
            ]
            if ic_cands:
                best_st = min(ic_cands, key=lambda st_row: int(st_row[0]))
                iw, ih = float(int(best_st[2])), float(int(best_st[3]))
                ic_bb = _clip_box([float(ix_l + int(best_st[0])), float(iy_t + int(best_st[1])), iw, ih], w_img, h_img)
                has_ic = any(
                    a.asset_kind == 'icon'
                    and pill_sh.bbox[0] <= (a.bbox[0] + a.bbox[2] * 0.5) <= pill_sh.bbox[0] + pill_sh.bbox[2]
                    and pill_sh.bbox[1] <= (a.bbox[1] + a.bbox[3] * 0.5) <= pill_sh.bbox[1] + pill_sh.bbox[3]
                    for a in bp.visual_assets
                )
                if not has_ic:
                    aid = f'va_ppill_ic_{tb.id}'
                    while aid in used_aids:
                        aid += '_i'
                    used_aids.add(aid)
                    bp.visual_assets.append(VisualAssetSpec(id=aid, asset_kind='icon', bbox=ic_bb, parent_id=sid))
                    if aid not in va.overlay_erase_ids:
                        va.overlay_erase_ids.append(aid)

    if len(created_pills) >= 2:
        rows_p: list[list[NativeShapeSpec]] = []
        for p in sorted(created_pills, key=lambda s: s.bbox[1]):
            placed = False
            for r in rows_p:
                if abs(p.bbox[1] - r[0].bbox[1]) <= 12.0:
                    r.append(p)
                    placed = True
                    break
            if not placed:
                rows_p.append([p])
        for r in rows_p:
            if len(r) < 2:
                continue
            med_y = round(float(median(p.bbox[1] for p in r)), 1)
            med_h = round(float(median(p.bbox[3] for p in r)), 1)
            for p in r:
                p.bbox = _clip_box([p.bbox[0], med_y, p.bbox[2], med_h], w_img, h_img)
                p.corner_radius_px = round(med_h * 0.5, 1)


def _convert_dropdown_chevrons_to_icons(
    bp: NativeSlideBlueprint,
    ocr_by_id: dict[str, dict],
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Convert `dropdown_box` trailing chevron tokens ('v', '∨', etc.) into icon assets."""
    dbs = [s for s in bp.shapes if s.role == 'dropdown_box']
    if not dbs:
        return
    drop_tids: set[str] = set()
    used_aids = {a.id for a in bp.visual_assets}
    for tb in bp.text_blocks:
        if _is_locked(locked_fields, tb.id, 'text') or _is_locked(locked_fields, tb.id, 'bbox'):
            continue
        txt_raw = (tb.explicit_text or '').strip()
        if not txt_raw and tb.ocr_ids:
            txt_raw = ' '.join(str(ocr_by_id[oid].get('text', '')).strip() for oid in tb.ocr_ids if oid in ocr_by_id).strip()
        tcx = tb.bbox[0] + tb.bbox[2] * 0.5
        tcy = tb.bbox[1] + tb.bbox[3] * 0.5
        for db in dbs:
            dx, dy, dw, dh = db.bbox
            in_db = (tb.parent_id == db.id) or (dx - 4.0 <= tcx <= dx + dw + 4.0 and dy - 4.0 <= tcy <= dy + dh + 4.0)
            if not in_db:
                continue
            is_chev = txt_raw in ('v', 'V', '∨', '▼', '▾', '⌄', '﹀') or (
                tb.role == 'badge_symbol' and txt_raw in ('v', 'V', '∨', '▼', '▾', '⌄', '﹀', '>', '›')
            )
            if is_chev:
                drop_tids.add(tb.id)
                has_icon = any(
                    a.asset_kind == 'icon'
                    and (a.bbox[0] + a.bbox[2] * 0.5) >= dx + dw * 0.70
                    and abs((a.bbox[1] + a.bbox[3] * 0.5) - (dy + dh * 0.5)) <= dh * 0.70
                    for a in bp.visual_assets
                )
                if not has_icon:
                    aid = f'va_dd_{tb.id}'
                    while aid in used_aids:
                        aid += '_i'
                    used_aids.add(aid)
                    bp.visual_assets.append(VisualAssetSpec(
                        id=aid,
                        asset_kind='icon',
                        bbox=_clip_box([dx + dw - 34.0, dy + 6.0, 24.0, max(14.0, dh - 12.0)], w_img, h_img),
                        parent_id=db.id,
                    ))
                break
    if drop_tids:
        bp.text_blocks = [t for t in bp.text_blocks if t.id not in drop_tids]


def _snap_bloated_badges(
    bp: NativeSlideBlueprint,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray,
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Polarity-agnostic tight snap of bloated `vlm_fallback` `header_pill`/`section_tag` boxes."""
    for s in bp.shapes:
        if _is_locked(locked_fields, s.id, 'bbox') or s.bbox_source == 'cv_anchor':
            continue
        if s.role not in ('header_pill', 'section_tag') or s.geometry == 'ellipse':
            continue
        bx, by, bw, bh = [float(v) for v in s.bbox]
        if not (40.0 <= bw <= 220.0 and 28.0 <= bh <= 125.0) or (bw / max(1.0, bh)) > 3.2:
            continue
        x0, y0 = max(0, int(math.floor(bx))), max(0, int(math.floor(by)))
        x1, y1 = min(w_img, int(math.ceil(bx + bw))), min(h_img, int(math.ceil(by + bh)))
        if x1 <= x0 + 20 or y1 <= y0 + 20:
            continue
        wx0, wy0 = max(0, x0 - 8), max(0, y0 - 8)
        wx1, wy1 = min(w_img, x1 + 8), min(h_img, y1 + 8)
        win = src_lab[wy0:wy1, wx0:wx1]
        ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
        ring_m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = False
        bg_lab = np.median(win[ring_m], axis=0) if int(ring_m.sum()) >= 12 else np.median(win[0, :], axis=0)
        fg_m = delta_e_cie2000(src_lab[y0:y1, x0:x1], bg_lab) >= 12.0
        n_lab, _, stats, _ = cv2.connectedComponentsWithStats(fg_m.astype(np.uint8), 8)
        keep_ks = [k for k in range(1, n_lab) if int(stats[k, 4]) >= 120]
        if not keep_ks:
            continue
        area_tot = sum(int(stats[k, 4]) for k in keep_ks)
        fill_ratio = area_tot / max(1.0, bw * bh)
        if not (0.18 <= fill_ratio <= 0.74):
            continue
        vx0 = min(int(stats[k, 0]) for k in keep_ks)
        vy0 = min(int(stats[k, 1]) for k in keep_ks)
        vx1 = max(int(stats[k, 0]) + int(stats[k, 2]) for k in keep_ks)
        vy1 = max(int(stats[k, 1]) + int(stats[k, 3]) for k in keep_ks)
        vw, vh = float(vx1 - vx0), float(vy1 - vy0)
        if vw >= 36.0 and vh >= 26.0:
            s.bbox = _clip_box([float(x0 + vx0), float(y0 + vy0), vw, vh], w_img, h_img)


def _complete_row_icon_pads(
    bp: NativeSlideBlueprint,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray,
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Polarity-agnostic completion of missing circular icon pads in same-parent horizontal icon rows
    (never pairs dropdown chevrons or synthesizes pads overlapping text blocks)."""
    shape_by_id = {s.id: s for s in bp.shapes}
    parent_of = _resolve_shape_children(bp.shapes, bp.visual_assets, bp.text_blocks)
    icons = []
    for a in bp.visual_assets:
        if a.asset_kind != 'icon' or a.id.startswith('va_dd_'):
            continue
        pid_a = parent_of.get(a.id)
        if pid_a and shape_by_id.get(pid_a) and shape_by_id[pid_a].role in ('dropdown_box', 'header_pill', 'banner', 'section_tag'):
            continue
        icons.append(a)
    if len(icons) < 3:
        return
    def _detect_circle_pad_lab(ic: VisualAssetSpec, ref_r: float | None = None) -> tuple[bool, float]:
        icx = ic.bbox[0] + ic.bbox[2] * 0.5
        icy = ic.bbox[1] + ic.bbox[3] * 0.5
        r_test = ref_r if (ref_r is not None and 28.0 <= ref_r <= 58.0) else 42.0
        pad_r = int(round(r_test * 1.45)) + 6
        x0 = max(0, int(round(icx)) - pad_r)
        y0 = max(0, int(round(icy)) - pad_r)
        x1 = min(w_img, int(round(icx)) + pad_r)
        y1 = min(h_img, int(round(icy)) + pad_r)
        if x1 <= x0 + 24 or y1 <= y0 + 24:
            return False, r_test * 2.0
        sub_lab = src_lab[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(gx.astype(np.float32) - icx, gy.astype(np.float32) - icy)
        # Mask central icon bbox strokes
        ic_core_r = max(12.0, 0.52 * max(ic.bbox[2], ic.bbox[3]))
        non_ink = (rr >= ic_core_r) & (~fg_ink_mask[y0:y1, x0:x1])
        best_r = r_test
        if ref_r is None:
            best_de = 0.0
            for cand_r in range(34, 56, 2):
                in_m = (rr >= max(ic_core_r, cand_r * 0.55)) & (rr <= cand_r * 0.88) & non_ink
                out_m = (rr >= cand_r + 3.0) & (rr <= cand_r + 12.0) & non_ink
                if int(in_m.sum()) >= 16 and int(out_m.sum()) >= 16:
                    de_step = float(delta_e_cie2000(np.median(sub_lab[in_m], axis=0), np.median(sub_lab[out_m], axis=0)))
                    if de_step > best_de:
                        best_de = de_step
                        best_r = float(cand_r)
            if best_de < 2.4:
                return False, r_test * 2.0
        in_ring = (rr >= max(ic_core_r, best_r * 0.52)) & (rr <= best_r * 0.88) & non_ink
        out_ring = (rr >= best_r * 1.08) & (rr <= best_r * 1.38) & non_ink
        if int(in_ring.sum()) < 16 or int(out_ring.sum()) < 16:
            return False, best_r * 2.0
        in_pts = sub_lab[in_ring]
        out_pts = sub_lab[out_ring]
        de_ring = float(delta_e_cie2000(np.median(in_pts, axis=0), np.median(out_pts, axis=0)))
        in_iqr = float(np.percentile(in_pts[:, 0], 80) - np.percentile(in_pts[:, 0], 20))
        border_m = (rr >= best_r - 2.0) & (rr <= best_r + 2.0) & (~fg_ink_mask[y0:y1, x0:x1])
        de_bdr = float(delta_e_cie2000(np.median(sub_lab[border_m], axis=0), np.median(out_pts, axis=0))) if int(border_m.sum()) >= 12 else 0.0
        ok = (max(de_ring, de_bdr) >= 2.4) and (in_iqr <= 14.0)
        return ok, best_r * 2.0
    rows: list[list[VisualAssetSpec]] = []
    for ic in sorted(icons, key=lambda a: (a.bbox[1], a.bbox[0])):
        cy_i = ic.bbox[1] + ic.bbox[3] * 0.5
        d_i = max(float(ic.bbox[2]), float(ic.bbox[3]))
        p_i = ic.parent_id or parent_of.get(ic.id)
        role_i = shape_by_id[p_i].role if (p_i and p_i in shape_by_id) else None
        placed = False
        for r in rows:
            cy_r = r[0].bbox[1] + r[0].bbox[3] * 0.5
            d_r = max(float(r[0].bbox[2]), float(r[0].bbox[3]))
            p_r = r[0].parent_id or parent_of.get(r[0].id)
            role_r = shape_by_id[p_r].role if (p_r and p_r in shape_by_id) else None
            compat_parent = (p_i == p_r) or (role_i in (None, 'circle_badge') and role_r in (None, 'circle_badge'))
            if (
                compat_parent
                and abs(cy_i - cy_r) <= 18.0
                and max(d_i, d_r) <= 1.8 * max(4.0, min(d_i, d_r))
            ):
                r.append(ic)
                placed = True
                break
        if not placed:
            rows.append([ic])
    used_sids = {s.id for s in bp.shapes}
    for row in rows:
        if len(row) < 3:
            continue
        padded_pairs: list[tuple[VisualAssetSpec, NativeShapeSpec]] = []
        unpadded: list[VisualAssetSpec] = []
        for ic in row:
            pid = parent_of.get(ic.id)
            p_sh = shape_by_id.get(pid) if pid else None
            if p_sh is not None and p_sh.role == 'circle_badge' and p_sh.geometry == 'ellipse':
                padded_pairs.append((ic, p_sh))
            else:
                unpadded.append(ic)
        if not padded_pairs or not unpadded:
            continue
        meas_diams: list[float] = []
        for ic, _ in padded_pairs:
            ok_d, d_det = _detect_circle_pad_lab(ic, None)
            if ok_d:
                meas_diams.append(d_det)
        existing_d = float(median(max(p.bbox[2], p.bbox[3]) for _, p in padded_pairs))
        target_d = round(max(existing_d, float(median(meas_diams)) if meas_diams else existing_d), 1)
        if existing_d < 72.0 and meas_diams:
            for ic, p_sh in padded_pairs:
                if not _is_locked(locked_fields, p_sh.id, 'bbox') and p_sh.bbox_source != 'cv_anchor':
                    icx, icy = ic.bbox[0] + ic.bbox[2] * 0.5, ic.bbox[1] + ic.bbox[3] * 0.5
                    p_sh.bbox = _clip_box([icx - target_d * 0.5, icy - target_d * 0.5, target_d, target_d], w_img, h_img)
        ref_pad = padded_pairs[0][1]
        base_gg = ref_pad.grid_group or f'row_badges_{ref_pad.id}'
        for _, p_sh in padded_pairs:
            p_sh.grid_group = p_sh.grid_group or base_gg
        ref_r = target_d * 0.5
        for ic in unpadded:
            ok_pad, _ = _detect_circle_pad_lab(ic, ref_r=ref_r)
            if not ok_pad:
                continue
            icx, icy = ic.bbox[0] + ic.bbox[2] * 0.5, ic.bbox[1] + ic.bbox[3] * 0.5
            cand_bb = _clip_box([icx - ref_r, icy - ref_r, target_d, target_d], w_img, h_img)
            if any(
                _inter(cand_bb, tb.bbox) >= 0.10 * max(1.0, tb.bbox[2] * tb.bbox[3])
                for tb in bp.text_blocks
                if not getattr(tb, 'intrinsic', False)
            ):
                continue
            sid = f'sh_pad_{ic.id}'
            while sid in used_sids:
                sid += '_p'
            used_sids.add(sid)
            new_pad = NativeShapeSpec(
                id=sid,
                role='circle_badge',
                geometry='ellipse',
                bbox=cand_bb,
                grid_group=base_gg,
                fill_mode=ref_pad.fill_mode,
                stroke_color=ref_pad.stroke_color,
                stroke_width_pt=ref_pad.stroke_width_pt,
            )
            bp.shapes.append(new_pad)
            ic.parent_id = sid


def _normalize_icon_pads(
    bp: NativeSlideBlueprint,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray,
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Drop hallucinated pads over frameless icons (`boundary_de2000 < 4.5` with interior icon
    strokes excluded, fixing `P04`), and size genuine backing pads via polarity-agnostic
    CIEDE2000 (zero `B - R >= 5.0` blue bias!)."""
    parent_of = _resolve_shape_children(bp.shapes, bp.visual_assets, bp.text_blocks)
    shape_by_id = {s.id: s for s in bp.shapes}
    drop_ids: set[str] = set()
    # Build exclusion mask including actual icon strokes inside icon bboxes
    excl_pads = fg_ink_mask.copy()
    for va_i in bp.visual_assets:
        if va_i.asset_kind == 'icon':
            ix0, iy0 = max(0, int(round(va_i.bbox[0]))), max(0, int(round(va_i.bbox[1])))
            ix1, iy1 = min(w_img, int(round(va_i.bbox[0] + va_i.bbox[2]))), min(h_img, int(round(va_i.bbox[1] + va_i.bbox[3])))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                ic_sub = src_lab[iy0:iy1, ix0:ix1]
                bdr_ic = np.concatenate([ic_sub[0, :], ic_sub[-1, :], ic_sub[:, 0], ic_sub[:, -1]], axis=0)
                excl_pads[iy0:iy1, ix0:ix1] |= delta_e_cie2000(ic_sub, np.median(bdr_ic, axis=0)) >= 9.5
    norm_pads: list[tuple[NativeShapeSpec, NativeShapeSpec]] = []
    for s in bp.shapes:
        if _is_locked(locked_fields, s.id, 'bbox'):
            continue
        if s.role not in ('subcard', 'card') or max(s.bbox[2], s.bbox[3]) > 142.0:
            continue
        pid = parent_of.get(s.id)
        pcard = shape_by_id.get(pid) if pid else None
        if pcard is None or pcard.role != 'card' or pcard.bbox[2] * pcard.bbox[3] <= s.bbox[2] * s.bbox[3] * 2.2:
            continue
        child_texts = [t for t in bp.text_blocks if parent_of.get(t.id) == s.id]
        child_icons = [a for a in bp.visual_assets if parent_of.get(a.id) == s.id and a.asset_kind == 'icon']
        if child_texts or len(child_icons) != 1:
            continue
        va = child_icons[0]
        if s.bbox_source == 'vlm_fallback' and not s.anchor_id:
            bde, pad_vs_card_de = _measure_icon_pad_contrast(s, va, pcard, src_lab, excl_pads, w_img, h_img)
            if (bde < 4.5 and pad_vs_card_de < 4.2
                    and not (s.geometry == 'ellipse' and has_visible_ellipse_surface(src_lab, s.bbox, excl_pads))):
                drop_ids.add(s.id)
                va.parent_id = pcard.id
                continue
        orig_box = [float(v) for v in s.bbox]
        sib_text_x0 = min(
            (
                t.bbox[0] for t in bp.text_blocks
                if parent_of.get(t.id) == pcard.id and t.bbox[0] > va.bbox[0] + va.bbox[2] * 0.4
            ),
            default=pcard.bbox[0] + pcard.bbox[2] - 8.0,
        )
        in_x0 = pcard.bbox[0] + 10.0
        slot_x1 = max(in_x0 + 52.0, sib_text_x0 - 12.0)
        in_y0 = pcard.bbox[1] + 8.0
        in_y1 = pcard.bbox[1] + pcard.bbox[3] - 8.0
        meas_pw = _measure_icon_pad_width(orig_box, va, pcard, sib_text_x0, in_y0, in_y1, src_lab, excl_pads, w_img, h_img)
        if s.bbox_source == 'cv_anchor':
            pw = min(96.0, max(36.0, orig_box[2]))
            ph = min(96.0, max(36.0, orig_box[3]))
            px_c = max(pcard.bbox[0] + 6.0, min(slot_x1 - pw, orig_box[0]))
            py_c = max(pcard.bbox[1] + 4.0, min(pcard.bbox[1] + pcard.bbox[3] - ph - 4.0, orig_box[1]))
            s.bbox = _clip_box([px_c, py_c, pw, ph], w_img, h_img)
        else:
            pw = round(min(slot_x1 - in_x0, max(68.0, min(88.0, meas_pw))), 1)
            ph = round(min(in_y1 - in_y0, max(68.0, min(88.0, pw))), 1)
            cx_s = min(slot_x1 - pw * 0.5, max(in_x0 + pw * 0.5, va.bbox[0] + va.bbox[2] * 0.5))
            cy_s = pcard.bbox[1] + pcard.bbox[3] * 0.5
            s.bbox = _clip_box([cx_s - pw * 0.5, cy_s - ph * 0.5, pw, ph], w_img, h_img)
            if s.bbox[2] > 96.0:
                s.bbox[2] = 96.0
            if s.bbox[3] > 96.0:
                s.bbox[3] = 96.0
        s.role = 'subcard'
        if s.corner_radius_px is None and s.geometry == 'roundRect':
            s.corner_radius_px = 14.0
        s.grid_group = s.grid_group or 'icon_pads'
        va.parent_id = s.id
        norm_pads.append((s, pcard))
    if len(norm_pads) >= 2:
        col_clusters: list[list[tuple[NativeShapeSpec, NativeShapeSpec]]] = []
        for item in norm_pads:
            placed = False
            for grp in col_clusters:
                if abs(item[1].bbox[0] - grp[0][1].bbox[0]) <= 16.0:
                    grp.append(item)
                    placed = True
                    break
            if not placed:
                col_clusters.append([item])
        for grp in col_clusters:
            if len(grp) < 2:
                continue
            med_pw = round(float(median(p.bbox[2] for p, _ in grp)), 1)
            med_ph = round(float(median(p.bbox[3] for p, _ in grp)), 1)
            med_dx = round(float(median(p.bbox[0] - c.bbox[0] for p, c in grp)), 1)
            for p, c in grp:
                if _is_locked(locked_fields, p.id, 'bbox'):
                    continue
                px_u = max(c.bbox[0] + 6.0, c.bbox[0] + med_dx)
                py_u = c.bbox[1] + c.bbox[3] * 0.5 - med_ph * 0.5
                p.bbox = _clip_box([px_u, py_u, med_pw, med_ph], w_img, h_img)
    if drop_ids:
        bp.shapes = [s for s in bp.shapes if s.id not in drop_ids]


def _center_oval_pedestals(
    bp: NativeSlideBlueprint,
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    ovals = [s for s in bp.shapes if s.role == 'header_pill' and s.geometry == 'ellipse' and s.bbox[2] >= 450.0]
    peds = [s for s in bp.shapes if s.role == 'outer_group_frame' and s.geometry == 'ellipse']
    for ov in ovals:
        ocx = ov.bbox[0] + ov.bbox[2] * 0.5
        obottom = ov.bbox[1] + ov.bbox[3]
        for ped in peds:
            if _is_locked(locked_fields, ped.id, 'bbox'):
                continue
            if _inter(ov.bbox, ped.bbox) > 0:
                pw = max(ped.bbox[2], ov.bbox[2] + 40.0)
                ph = max(ped.bbox[3], 64.0)
                py = max(ov.bbox[1] + 12.0, obottom - ph + 20.0)
                ped.bbox = _clip_box([ocx - pw * 0.5, py, pw, ph], w_img, h_img)


def _is_row_bar_homeplate(at: NativeShapeSpec, pcard: NativeShapeSpec) -> bool:
    """True strictly for single-row horizontal bar cards (`pcard.h <= 135` and `at.h >= 0.48 * pcard.h`),
    NEVER for top-corner `homePlate` header ribbons on tall multi-row cards (`ai-workbench` P01/P03)."""
    ch = float(pcard.bbox[3])
    ah = float(at.bbox[3])
    return ch <= 135.0 and ah >= 0.48 * ch


def _lock_row_card_composites(
    bp: NativeSlideBlueprint,
    w_img: int,
    h_img: int,
    *,
    source_bboxes: dict[str, list[float]] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Lock `homePlate` `arrow_tag`s, `dropdown_box`es, and slanted row photos WITHOUT yanking
    `circle_badge` spheres off their grounded Y centers (`|dy| <= 8px` hard cap fixes `P03`)
    and WITHOUT stretching top-corner `homePlate` header ribbons on tall cards."""
    parent_of = _resolve_shape_children(bp.shapes, bp.visual_assets, bp.text_blocks)
    shape_by_id = {s.id: s for s in bp.shapes}
    cards = [s for s in bp.shapes if s.role == 'card']
    for at in [s for s in bp.shapes if s.role == 'arrow_tag' and s.geometry == 'homePlate']:
        pcard = shape_by_id.get(parent_of.get(at.id, ''))
        if pcard is None or pcard.role != 'card':
            cand = [
                c for c in cards
                if at.bbox[2] <= 0.72 * c.bbox[2]
                and (min(at.bbox[1] + at.bbox[3], c.bbox[1] + c.bbox[3]) - max(at.bbox[1], c.bbox[1])) >= 0.45 * at.bbox[3]
                and (min(at.bbox[0] + at.bbox[2], c.bbox[0] + c.bbox[2]) - max(at.bbox[0], c.bbox[0])) >= 0.50 * at.bbox[2]
            ]
            pcard = cand[0] if cand else None
        if pcard is None or not _is_row_bar_homeplate(at, pcard):
            continue
        card_x0, card_y0, card_w, card_h = pcard.bbox
        card_cy = card_y0 + card_h * 0.5
        at_x1 = at.bbox[0] + at.bbox[2]
        left_tbs = [t for t in bp.text_blocks if _inter(t.bbox, pcard.bbox) > 0 and t.bbox[0] < at_x1 - 10.0]
        right_tbs = [t for t in bp.text_blocks if _inter(t.bbox, pcard.bbox) > 0 and t.bbox[0] >= at_x1 - 10.0]
        if left_tbs:
            need_x1 = max(t.bbox[0] + t.bbox[2] + 18.0 for t in left_tbs)
            max_x1 = min((t.bbox[0] - 10.0 for t in right_tbs), default=card_x0 + card_w * 0.68)
            at_x1 = max(at_x1, min(max_x1, need_x1))
        left_cb = next(
            (
                cb for cb in bp.shapes
                if cb.role == 'circle_badge'
                and abs((cb.bbox[1] + cb.bbox[3] * 0.5) - card_cy) <= 42.0
                and abs((cb.bbox[0] + cb.bbox[2] * 0.5) - card_x0) <= cb.bbox[2] * 0.95
            ),
            None,
        )
        if left_cb is not None:
            cb_cx = round(left_cb.bbox[0] + left_cb.bbox[2] * 0.5, 1)
            cb_cy = round(left_cb.bbox[1] + left_cb.bbox[3] * 0.5, 1)
            # Authoritative sphere Y: align card to sphere (if unlocked), NEVER yank sphere > 8px!
            if abs(cb_cy - card_cy) <= 42.0 and not _is_locked(locked_fields, pcard.id, 'bbox'):
                card_cy = cb_cy
                card_y0 = round(card_cy - card_h * 0.5, 1)
            if not _is_locked(locked_fields, left_cb.id, 'bbox'):
                src_cb = (source_bboxes or {}).get(left_cb.id, left_cb.bbox)
                src_cb_cy = src_cb[1] + src_cb[3] * 0.5
                target_cb_cy = max(src_cb_cy - 8.0, min(src_cb_cy + 8.0, card_cy))
                left_cb.bbox = _enforce_square_bbox(
                    [cb_cx - left_cb.bbox[2] * 0.5, target_cb_cy - left_cb.bbox[3] * 0.5, left_cb.bbox[2], left_cb.bbox[3]],
                    w_img, h_img,
                )
            card_x1 = card_x0 + card_w
            if not _is_locked(locked_fields, pcard.id, 'bbox'):
                pcard.bbox = _clip_box([cb_cx, card_y0, max(60.0, card_x1 - cb_cx), card_h], w_img, h_img)
            at_x0 = cb_cx
        else:
            at_x0 = at.bbox[0]
        if not _is_locked(locked_fields, at.id, 'bbox'):
            at.bbox = _clip_box([at_x0, pcard.bbox[1], max(40.0, at_x1 - at_x0), pcard.bbox[3]], w_img, h_img)
    dbs = [s for s in bp.shapes if s.role == 'dropdown_box']
    if len(dbs) >= 2:
        med_dx = round(median(d.bbox[0] for d in dbs), 1)
        med_dw = round(median(d.bbox[2] for d in dbs), 1)
        med_dh = round(max(44.0, median(d.bbox[3] for d in dbs)), 1)
        p_cards = [pc_cand for pc_cand in [shape_by_id.get(parent_of.get(d.id, '')) for d in dbs] if pc_cand is not None and pc_cand.role == 'card']
        uniform_pc_h = round(max(58.0, max((pc.bbox[3] for pc in p_cards), default=58.0)), 1) if p_cards else 58.0
        for d in dbs:
            pc = shape_by_id.get(parent_of.get(d.id, ''))
            if pc is not None and pc.role == 'card':
                pc_cy = pc.bbox[1] + pc.bbox[3] * 0.5
                if not _is_locked(locked_fields, pc.id, 'bbox'):
                    pc.bbox = _clip_box([pc.bbox[0], pc_cy - uniform_pc_h * 0.5, pc.bbox[2], uniform_pc_h], w_img, h_img)
                if not _is_locked(locked_fields, d.id, 'bbox'):
                    h_d = round(min(uniform_pc_h - 12.0, med_dh), 1)
                    d.bbox = _clip_box([med_dx, pc_cy - h_d * 0.5, med_dw, h_d], w_img, h_img)
            elif not _is_locked(locked_fields, d.id, 'bbox'):
                d.bbox = _clip_box([med_dx, d.bbox[1], med_dw, med_dh], w_img, h_img)
    for va in bp.visual_assets:
        if _is_locked(locked_fields, va.id, 'bbox'):
            continue
        if va.asset_kind != 'photo' or va.photo_clip not in ('parallelogram_right', 'parallelogram_left'):
            continue
        va_area = max(1.0, va.bbox[2] * va.bbox[3])
        match_c = next(
            (
                c for c in cards
                if _inter(va.bbox, c.bbox) >= 0.45 * va_area
                and abs(va.bbox[0] - c.bbox[0]) <= 32.0
                and va.bbox[3] >= 0.55 * c.bbox[3]
            ),
            None,
        )
        if match_c is not None:
            va.bbox = _clip_box([match_c.bbox[0], match_c.bbox[1], va.bbox[2], match_c.bbox[3]], w_img, h_img)


def _snap_connector_arrows(
    bp: NativeSlideBlueprint,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray,
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Polarity-agnostic connector arrow snapping using CIEDE2000 against local canvas
    (captures dark blue, pale-blue, bright cyan, and white arrows alike)."""
    conns = [s for s in bp.shapes if s.role == 'connector_arrow' and not _is_locked(locked_fields, s.id, 'bbox')]
    if not conns:
        return
    excl = fg_ink_mask.copy()
    for item in bp.visual_assets:
        x0, y0 = max(0, int(math.floor(item.bbox[0])) - 2), max(0, int(math.floor(item.bbox[1])) - 2)
        x1, y1 = min(w_img, int(math.ceil(item.bbox[0] + item.bbox[2])) + 2), min(h_img, int(math.ceil(item.bbox[1] + item.bbox[3])) + 2)
        excl[y0:y1, x0:x1] = True
    for s in bp.shapes:
        if s.role in ('header_pill', 'banner', 'circle_badge', 'section_tag', 'card', 'subcard', 'dropdown_box'):
            x0, y0 = max(0, int(math.floor(s.bbox[0])) - 2), max(0, int(math.floor(s.bbox[1])) - 2)
            x1, y1 = min(w_img, int(math.ceil(s.bbox[0] + s.bbox[2])) + 2), min(h_img, int(math.ceil(s.bbox[1] + s.bbox[3])) + 2)
            excl[y0:y1, x0:x1] = True
    cands_by_id: dict[str, list[tuple[float, float, float, float]]] = {}
    for c in conns:
        if c.bbox_source == 'cv_anchor':
            cands_by_id[c.id] = [(c.bbox[0] + c.bbox[2] * 0.5, c.bbox[1] + c.bbox[3] * 0.5, max(26.0, c.bbox[2]), max(16.0, c.bbox[3]))]
            continue
        sx0 = max(0, int(round(c.bbox[0])) - 140)
        sy0 = max(0, int(round(c.bbox[1])) - 26)
        sx1 = min(w_img, int(round(c.bbox[0] + c.bbox[2])) + 140)
        sy1 = min(h_img, int(round(c.bbox[1] + c.bbox[3])) + 26)
        if sx1 <= sx0 + 10 or sy1 <= sy0 + 10:
            cands_by_id[c.id] = []
            continue
        sub_lab = src_lab[sy0:sy1, sx0:sx1]
        sub_excl = excl[sy0:sy1, sx0:sx1]
        unm = sub_lab[~sub_excl]
        if len(unm) < 32:
            cands_by_id[c.id] = []
            continue
        bg_lab = np.median(unm, axis=0)
        arrow_m = (delta_e_cie2000(sub_lab, bg_lab) >= 11.0) & (~sub_excl)
        hline = cv2.morphologyEx(arrow_m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 45), np.uint8)) > 0
        vline = cv2.morphologyEx(arrow_m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((45, 1), np.uint8)) > 0
        arrow_m = arrow_m & (~hline) & (~vline)
        nlab, _, stats, _ = cv2.connectedComponentsWithStats(arrow_m.astype(np.uint8), 8)
        cands: list[tuple[float, float, float, float]] = []
        for k in range(1, nlab):
            xc, yc, wc, hc, ac = [int(v) for v in stats[k]]
            if not (30 <= ac <= 3600 and 12 <= wc <= 85 and 8 <= hc <= 75):
                continue
            ratio = wc / max(1.0, float(hc))
            if not (0.35 <= ratio <= 4.5):
                continue
            ccx, ccy = sx0 + xc + wc * 0.5, sy0 + yc + hc * 0.5
            cands.append((ccx, ccy, max(26.0, float(wc)), max(16.0, float(hc))))
        cands_by_id[c.id] = cands
    vert_conns = [c for c in conns if c.geometry in ('upArrow', 'downArrow')]
    col_cx: float | None = None
    col_hits = 0
    if len(vert_conns) >= 2:
        all_xs = [cand[0] for c in vert_conns for cand in cands_by_id.get(c.id, [])]
        best_score: tuple[int, float] | None = None
        for probe_x in all_xs:
            matched_dists = []
            for c in vert_conns:
                c_cx = c.bbox[0] + c.bbox[2] * 0.5
                near = [cand for cand in cands_by_id.get(c.id, []) if abs(cand[0] - probe_x) <= 14.0]
                if near:
                    matched_dists.append(abs(probe_x - c_cx))
            if len(matched_dists) >= 2:
                sc = (len(matched_dists), -float(median(matched_dists)))
                if best_score is None or sc > best_score:
                    best_score = sc
                    col_cx = float(probe_x)
                    col_hits = len(matched_dists)
    for c in conns:
        cx, cy = c.bbox[0] + c.bbox[2] * 0.5, c.bbox[1] + c.bbox[3] * 0.5
        cands = cands_by_id.get(c.id, [])
        if not cands:
            continue
        best = None
        if col_cx is not None and col_hits >= 2 and c in vert_conns:
            col_cands = [cand for cand in cands if abs(cand[0] - col_cx) <= 18.0]
            if col_cands:
                best = min(col_cands, key=lambda cand: abs(cand[1] - cy))
        if best is None:
            best = min(cands, key=lambda cand: math.hypot(cand[0] - cx, cand[1] - cy))
        ccx, ccy, nw, nh = best
        c.bbox = _clip_box([ccx - nw * 0.5, ccy - nh * 0.5, nw, nh], w_img, h_img)
    if len(vert_conns) >= 2:
        axis_cx = round(col_cx, 1) if (col_cx is not None and col_hits >= 2) else round(median(c.bbox[0] + c.bbox[2] * 0.5 for c in vert_conns), 1)
        uw = round(max(26.0, median(c.bbox[2] for c in vert_conns)), 1)
        uh = round(max(16.0, median(c.bbox[3] for c in vert_conns)), 1)
        obstacles = [s.bbox for s in bp.shapes if s.role in ('header_pill', 'banner')]
        for c in vert_conns:
            c_cx = c.bbox[0] + c.bbox[2] * 0.5
            ccy = c.bbox[1] + c.bbox[3] * 0.5
            use_cx = axis_cx if abs(c_cx - axis_cx) <= 95.0 else c_cx
            ax0, ay0, ax1, ay1 = use_cx - uw * 0.5, ccy - uh * 0.5, use_cx + uw * 0.5, ccy + uh * 0.5
            cur_uh = uh
            for ob in obstacles:
                if min(ax1, ob[0] + ob[2]) - max(ax0, ob[0]) > 4.0 and min(ay1, ob[1] + ob[3]) - max(ay0, ob[1]) > 0.0:
                    ob_cy = ob[1] + ob[3] * 0.5
                    if ccy < ob_cy:
                        max_y1 = ob[1] - 3.0
                        cur_uh = max(15.0, min(cur_uh, max_y1 - ay0))
                        ccy = max_y1 - cur_uh * 0.5
                    else:
                        min_y0 = ob[1] + ob[3] + 3.0
                        cur_uh = max(15.0, min(cur_uh, ay1 - min_y0))
                        ccy = min_y0 + cur_uh * 0.5
                    ay0, ay1 = ccy - cur_uh * 0.5, ccy + cur_uh * 0.5
            c.bbox = _clip_box([use_cx - uw * 0.5, ccy - cur_uh * 0.5, uw, cur_uh], w_img, h_img)
