"""Complete photo pill and dropdown control geometry."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import lab_chroma
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import VisualAssetSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from statistics import median
import cv2
import numpy as np
from .typography_primitives import _hex, _is_locked
from .surface_sampling import _sample_photo_overlay_pill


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
