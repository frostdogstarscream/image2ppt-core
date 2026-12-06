"""Photo overlay cleanup, subject filtering, and photo-grid discovery."""
from __future__ import annotations
from ..contracts import CleanedOCRLine
from ..contracts import NativeSlideBlueprint
from collections.abc import Sequence
from ..contracts import VisualAssetSpec
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import cv2
import math
from statistics import median
import numpy as np
from .alpha_unmix import _rounded_rect_alpha


def _extract_embedded_ui(crop_rgb: np.ndarray) -> np.ndarray:
    """Clip whole phone/software UI mockup to crisp rounded-bezel RGBA with 100% opaque center."""
    h, w = crop_rgb.shape[:2]
    corner_bg = np.median(crop_rgb[:min(6, h), :min(6, w)].reshape(-1, 3), axis=0)
    top_edge = crop_rgb[0, :max(8, w // 3)]
    first_bezel = next((i for i, p in enumerate(top_edge) if np.linalg.norm(p.astype(np.float32) - corner_bg) > 22.0), None)
    radius = float(first_bezel) if (first_bezel is not None and 8 <= first_bezel <= 0.25 * min(w, h)) else round(min(w, h) * 0.095, 1)
    alpha = _rounded_rect_alpha(w, h, radius)
    my0, my1 = int(h * 0.15), int(h * 0.85)
    mx0, mx1 = int(w * 0.15), int(w * 0.85)
    alpha[my0:my1, mx0:mx1] = 255
    return np.dstack([crop_rgb, alpha])


def _clean_photo_overlays(
    crop_rgb: np.ndarray,
    photo_box: Sequence[float],
    blueprint: NativeSlideBlueprint,
    *,
    photo_id: str = '',
    overlay_erase_ids: Sequence[str] = (),
    intrinsic_keep_bboxes: Sequence[Sequence[float]] = (),
    cleaned_ocr_lines: Sequence[CleanedOCRLine] = (),
    source_bboxes: dict[str, list[float]] | None = None,
    host_of: dict[str, str] | None = None,
    extra_icon_boxes: Sequence[Sequence[float]] = (),
    lama_client=None,
    clean_blueprint_icons: bool = True,
    clean_all_overlays: bool = True,
) -> np.ndarray:
    """Inpaint overlaid UI pills, icons, and non-intrinsic labels off scenic photos using
    `overlay_erase_ids` + hosted non-intrinsic children minus `intrinsic_keep_bboxes`."""
    px0, py0, pw, ph = [int(round(float(v))) for v in photo_box[:4]]
    h, w = crop_rgb.shape[:2]
    if h < 8 or w < 8:
        return crop_rgb

    erase_id_set = {str(x) for x in (overlay_erase_ids or ()) if x}
    s_boxes = source_bboxes or {}
    hosts = host_of or {}
    p_box_f = [float(px0), float(py0), float(pw), float(ph)]
    p_area = max(1.0, float(pw * ph))

    def _src_box(oid: str, fallback: Sequence[float]) -> list[float]:
        sb = s_boxes.get(oid)
        if sb and len(sb) == 4:
            return _union_box(fallback, sb)
        return [float(v) for v in fallback[:4]]

    def _inside_photo(box: Sequence[float], thresh: float = 0.65) -> bool:
        ba = max(1.0, float(box[2]) * float(box[3]))
        if ba >= 0.48 * p_area:
            return False
        return _inter_area_box(box, p_box_f) >= thresh * ba

    boxes_to_clean: list[tuple[list[float], int]] = []

    # 1. Explicit `overlay_erase_ids` across shapes, assets, text blocks, and OCR lines
    for sh in blueprint.shapes:
        sb = list(sh.bbox)
        is_hosted = (
            sh.id in erase_id_set
            or (bool(photo_id) and (getattr(sh, 'host_id', None) == photo_id or hosts.get(sh.id) == photo_id))
            or (
                clean_all_overlays
                and sh.role in ('subcard', 'header_pill', 'banner', 'section_tag', 'circle_badge', 'dropdown_box')
                and _inside_photo(sb, 0.75)
            )
        )
        if is_hosted and _inside_photo(sb, 0.25):
            boxes_to_clean.append((sb, 0))

    for b in extra_icon_boxes:
        if _inside_photo(b, 0.35):
            boxes_to_clean.append(([float(v) for v in b[:4]], 0))

    if clean_blueprint_icons or erase_id_set:
        for a in blueprint.visual_assets:
            if a.id == photo_id:
                continue
            ab = list(a.bbox) if a.asset_kind == 'icon' else _src_box(a.id, a.bbox)
            if a.id in erase_id_set or (clean_blueprint_icons and a.asset_kind == 'icon' and _inside_photo(ab, 0.50)):
                boxes_to_clean.append((ab, 0 if a.asset_kind == 'icon' else 4))

    for tb in blueprint.text_blocks:
        if getattr(tb, 'intrinsic', False) and tb.id not in erase_id_set:
            continue
        tb_b = _src_box(tb.id, tb.bbox)
        if (
            tb.id in erase_id_set
            or any(str(oid) in erase_id_set for oid in (tb.ocr_ids or []))
            or hosts.get(tb.id) == photo_id
            or (clean_all_overlays and _inside_photo(tb_b, 0.55))
        ):
            boxes_to_clean.append((tb_b, 4))

    for ln in cleaned_ocr_lines:
        if ln.id in erase_id_set and _inside_photo(ln.raw_bbox, 0.25):
            boxes_to_clean.append((list(ln.raw_bbox), 4))

    mask = np.zeros((h, w), dtype=bool)
    for b, pad_b in boxes_to_clean:
        ix0 = max(0, int(math.floor(b[0] - px0)) - pad_b)
        iy0 = max(0, int(math.floor(b[1] - py0)) - pad_b)
        ix1 = min(w, int(math.ceil(b[0] + b[2] - px0)) + pad_b)
        iy1 = min(h, int(math.ceil(b[1] + b[3] - py0)) + pad_b)
        if ix1 > ix0 + 2 and iy1 > iy0 + 2:
            area_ratio = ((ix1 - ix0) * (iy1 - iy0)) / float(max(1, w * h))
            if area_ratio < 0.48:
                mask[iy0:iy1, ix0:ix1] = True

    if not mask.any():
        return crop_rgb

    # Build intrinsic protection mask (`intrinsic_keep_bboxes` + `tb.intrinsic` + unhosted `ln.intrinsic_hint`)
    keep_mask = np.zeros((h, w), dtype=bool)
    max_keep_area = 0.25 * float(max(1, w * h))
    keep_boxes: list[Sequence[float]] = [
        kb for kb in (intrinsic_keep_bboxes or ())
        if len(kb) == 4 and (float(kb[2]) * float(kb[3])) < max_keep_area
    ]
    for tb in blueprint.text_blocks:
        if getattr(tb, 'intrinsic', False) and tb.id not in erase_id_set and (float(tb.bbox[2]) * float(tb.bbox[3])) < max_keep_area:
            keep_boxes.append(tb.bbox)

    erased_pill_boxes = [b for b, _ in boxes_to_clean]
    claimed_ocr = {str(oid) for tb in blueprint.text_blocks if not getattr(tb, 'intrinsic', False) for oid in (tb.ocr_ids or [])}
    for ln in cleaned_ocr_lines:
        if ln.id in erase_id_set or ln.id in claimed_ocr:
            continue
        if (ln.clean_bbox[2] * ln.clean_bbox[3]) >= max_keep_area:
            continue
        if ln.intrinsic_hint and not any(_inter_area_box(ln.clean_bbox, pb) >= 0.50 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]) for pb in erased_pill_boxes):
            keep_boxes.append(ln.clean_bbox)

    for kb in keep_boxes:
        if len(kb) != 4:
            continue
        kx0 = max(0, int(math.floor(float(kb[0]) - px0)) - 3)
        ky0 = max(0, int(math.floor(float(kb[1]) - py0)) - 3)
        kx1 = min(w, int(math.ceil(float(kb[0]) + float(kb[2]) - px0)) + 3)
        ky1 = min(h, int(math.ceil(float(kb[1]) + float(kb[3]) - py0)) + 3)
        if kx1 > kx0 and ky1 > ky0:
            keep_mask[ky0:ky1, kx0:kx1] = True

    # Explicit non-intrinsic overlay_erase_ids ALWAYS override accidental keep_mask coverage!
    for tb_e in blueprint.text_blocks:
        if tb_e.id in erase_id_set and not getattr(tb_e, 'intrinsic', False) and len(tb_e.bbox) == 4:
            ex0_t = max(0, int(math.floor(float(tb_e.bbox[0]) - px0)) - 2)
            ey0_t = max(0, int(math.floor(float(tb_e.bbox[1]) - py0)) - 2)
            ex1_t = min(w, int(math.ceil(float(tb_e.bbox[0]) + float(tb_e.bbox[2]) - px0)) + 2)
            ey1_t = min(h, int(math.ceil(float(tb_e.bbox[1]) + float(tb_e.bbox[3]) - py0)) + 2)
            if ex1_t > ex0_t and ey1_t > ey0_t:
                keep_mask[ey0_t:ey1_t, ex0_t:ex1_t] = False

    mask &= (~keep_mask)
    if not mask.any():
        return crop_rgb

    dil = (cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~keep_mask)
    if not dil.any():
        return crop_rgb
    if lama_client is not None:
        try:
            filled = lama_client(crop_rgb.copy(), dil)
            return np.where(dil[..., None], filled, crop_rgb)
        except Exception:
            pass
    return cv2.inpaint(crop_rgb, dil.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)


def _select_seed_components(
    fg_mask: np.ndarray,
    seed_xy: tuple[float, float],
    *,
    max_gap: float = 34.0,
    min_area: int = 6,
    confirmed_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Keep primary connected component near seed plus neighboring icon sub-strokes."""
    h, w = fg_mask.shape
    nlab, labs, stats, _ = cv2.connectedComponentsWithStats(fg_mask.astype(np.uint8), 8)
    cands: list[tuple[int, int, int, int, int, float]] = []
    sx, sy = seed_xy
    for k in range(1, nlab):
        xc, yc, wc, hc, ac = [int(v) for v in stats[k]]
        if ac < min_area:
            continue
        dx = max(0.0, xc - sx, sx - (xc + wc))
        dy = max(0.0, yc - sy, sy - (yc + hc))
        d_seed = math.hypot(dx, dy)
        cands.append((k, xc, yc, wc, hc, d_seed))
    if not cands:
        return fg_mask
    cands.sort(key=lambda c: c[5])
    anchor = cands[0]
    chosen = {anchor[0]}
    changed = True
    while changed:
        changed = False
        for c in cands:
            if c[0] in chosen:
                continue
            # Detached rays, dots and accents can be distant from the seed but
            # still close to the subject and wholly inside its visual anchor.
            in_anchor = (
                confirmed_box is not None
                and confirmed_box[0] <= c[1] and confirmed_box[1] <= c[2]
                and c[1] + c[3] <= confirmed_box[2] and c[2] + c[4] <= confirmed_box[3]
            )
            if c[5] > max_gap * 1.45 and not in_anchor:
                continue
            for o in cands:
                if o[0] not in chosen:
                    continue
                gx = max(0.0, c[1] - (o[1] + o[3]), o[1] - (c[1] + c[3]))
                gy = max(0.0, c[2] - (o[2] + o[4]), o[2] - (c[2] + c[4]))
                if math.hypot(gx, gy) <= max_gap:
                    chosen.add(c[0])
                    changed = True
                    break
    out = np.zeros((h, w), dtype=bool)
    for k in chosen:
        out |= (labs == k)
    return out


def _filter_hero_primary_subject(alpha_u8: np.ndarray) -> np.ndarray:
    """Filter `hero_cutout` alpha matte to primary subject CCs before promoting `alpha >= 170`
    interiors to `255` (eliminates detached floating bokeh/glow islands)."""
    h, w = alpha_u8.shape[:2]
    vis = alpha_u8 >= 16
    if not vis.any():
        return alpha_u8

    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), 8)
    if n_cc <= 1:
        return alpha_u8

    areas = [int(stats[cid, cv2.CC_STAT_AREA]) for cid in range(1, n_cc)]
    main_idx = 1 + int(np.argmax(areas))
    main_area = int(stats[main_idx, cv2.CC_STAT_AREA])
    kept = lbl == main_idx

    if n_cc > 2 and main_area >= 64:
        dist_from_main = cv2.distanceTransform((~kept).astype(np.uint8), cv2.DIST_L2, 5)
        min_keep_area = max(120, int(round(0.01 * main_area)))
        for cid in range(1, n_cc):
            if cid == main_idx:
                continue
            c_area = int(stats[cid, cv2.CC_STAT_AREA])
            if c_area < min_keep_area:
                continue
            comp = lbl == cid
            if float(dist_from_main[comp].min()) <= 10.0:
                kept |= comp

    keep_band = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cleaned = np.where(keep_band, alpha_u8, 0).astype(np.uint8)

    # Hole-fill `alpha >= 170` strictly within kept primary subject CCs
    solid = (cleaned >= 170) & kept
    if solid.any():
        n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), 8)
        main_s_area = max((int(st_s[i, cv2.CC_STAT_AREA]) for i in range(1, n_s)), default=0)
        solid_filt = np.zeros_like(solid)
        for sid in range(1, n_s):
            if int(st_s[sid, cv2.CC_STAT_AREA]) >= max(64, int(round(0.008 * main_s_area))):
                solid_filt |= (lbl_s == sid)
        if solid_filt.any():
            inv = (~solid_filt).astype(np.uint8)
            h_pad = np.pad(inv, 1, constant_values=1)
            cv2.floodFill(h_pad, None, (0, 0), 0)
            filled = solid_filt | (h_pad[1:-1, 1:-1] > 0)
            cleaned = np.where(filled, 255, cleaned).astype(np.uint8)

    return cleaned


def _trim_photo_border_bands(crop_rgb: np.ndarray) -> tuple[np.ndarray, int, int, int, int]:
    """Strip accidental pale card-gap separator bands and inter-photo edge bleed from photo crops."""
    h, w = crop_rgb.shape[:2]
    if h < 60 or w < 60:
        return crop_rgb, 0, 0, w, h

    cx0, cx1 = int(w * 0.15), max(int(w * 0.15) + 8, int(w * 0.85))
    mid_h = crop_rgb[:, cx0:cx1].astype(np.float32)
    row_lum = np.median(mid_h.mean(axis=2), axis=1)
    row_chr = np.median(mid_h.max(axis=2) - mid_h.min(axis=2), axis=1)
    row_std = mid_h.mean(axis=2).std(axis=1)
    is_pale_r = (row_lum > 224.0) & (row_chr < 24.0) & (row_std < 18.0)

    y0, y1 = 0, h
    bot_lim = int(h * 0.76)
    run = 0
    for r in range(bot_lim, h):
        if is_pale_r[r]:
            run += 1
            if run >= 3:
                cand_y1 = r - run + 1
                if cand_y1 - y0 >= 40:
                    y1 = cand_y1
                break
        else:
            run = 0

    top_lim = int(h * 0.20)
    run = 0
    for r in range(top_lim - 1, -1, -1):
        if is_pale_r[r]:
            run += 1
            if run >= 3:
                cand_y0 = r + run
                if y1 - cand_y0 >= 40:
                    y0 = cand_y0
                break
        else:
            run = 0

    mid_v = crop_rgb[y0:y1, :].astype(np.float32)
    col_lum = np.median(mid_v.mean(axis=2), axis=0)
    col_chr = np.median(mid_v.max(axis=2) - mid_v.min(axis=2), axis=0)
    col_std = mid_v.mean(axis=2).std(axis=0)
    is_pale_c = (col_lum > 224.0) & (col_chr < 24.0) & (col_std < 18.0)

    x0, x1 = 0, w
    right_lim = int(w * 0.80)
    run = 0
    for c in range(right_lim, w):
        if is_pale_c[c]:
            run += 1
            if run >= 3 and (c - run + 1 - x0) >= 40:
                x1 = c - run + 1
                break
        else:
            run = 0
    left_lim = int(w * 0.20)
    run = 0
    for c in range(left_lim - 1, -1, -1):
        if is_pale_c[c]:
            run += 1
            if run >= 3 and (x1 - (c + run)) >= 40:
                x0 = c + run
                break
        else:
            run = 0

    if (x0, y0, x1, y1) != (0, 0, w, h):
        # On pale illustrations a row can be mostly white while a continuous
        # subject crosses it. Unlike a separator this stroke spans the cut.
        light = (crop_rgb.min(axis=2) > 225) & (np.ptp(crop_rgb, axis=2) < 27)
        if light.mean() >= .65:
            paper = np.percentile(crop_rgb[light], 75, axis=0)
            marks = np.max(np.abs(crop_rgb.astype(np.float32) - paper), axis=2) >= 12
            _, labels, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8))
            inside = np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=len(stats))
            for label, (_, _, sw, sh, area) in enumerate(stats[1:], 1):
                if max(sw, sh) >= .25 * min(w, h) and min(inside[label], area-inside[label]) >= 12:
                    return crop_rgb, 0, 0, w, h
    return crop_rgb[y0:y1, x0:x1], x0, y0, x1 - x0, y1 - y0


def _homologous_row_slots(blueprint, kind, tolerance):
    """Infer source slots only from a pair of agreeing peers in separate like-sized cards."""
    shapes = {s.id: s for s in blueprint.shapes}
    items = [a for a in blueprint.visual_assets if a.asset_kind == kind and a.parent_id in shapes]
    slots = {}
    for item in items:
        parent = shapes[item.parent_id]
        x, y, w, h = item.bbox
        px, py, pw, ph = parent.bbox
        peers = []
        for other in items:
            if other.parent_id == item.parent_id:
                continue
            host = shapes[other.parent_id]
            hx, hy, hw, hh = host.bbox
            ax, ay, aw, ah = other.bbox
            if (
                host.role == parent.role
                and abs(hy - py) <= 0.12 * ph
                and abs(hw - pw) <= 0.15 * pw
                and abs(hh - ph) <= 0.15 * ph
                and abs((ax - hx) - (x - px)) <= max(32, 0.15 * pw)
                and abs((ay - hy) - (y - py)) <= min(48, 0.16 * ph)
            ):
                peers.append((other.parent_id, [ax - hx, ay - hy, aw, ah]))
        peers.sort(key=lambda peer: abs((peer[1][1] + peer[1][3] / 2) - (y - py + h / 2)))
        for i, (host_a, a) in enumerate(peers):
            for host_b, b in peers[i + 1 :]:
                if host_a == host_b or any(abs(a[k] - b[k]) > tolerance * max(a[k], b[k]) for k in (2, 3)):
                    continue
                if abs(a[0] - b[0]) > 20 or abs(a[1] - b[1]) > min(20, 0.25 * a[3]):
                    continue
                dx, dy, ww, hh = np.mean([a, b], axis=0)
                aligned = (
                    abs((y - py + h / 2) - (dy + hh / 2)) <= 48
                    if kind == 'icon'
                    else abs(y - py - dy) <= max(12, 0.48 * hh)
                )
                if aligned:
                    slots[item.id] = [px + dx, py + dy, ww, hh]
                    break
            if item.id in slots:
                break
    return slots


def _unify_photo_grid_bboxes(blueprint: NativeSlideBlueprint) -> None:
    """Align sibling framed photo tiles on shared rows/columns on a local working blueprint copy."""
    photos = [a for a in blueprint.visual_assets if a.asset_kind == 'photo' and a.photo_clip not in ('parallelogram_right', 'parallelogram_left')]
    if len(photos) < 2:
        return
    cols: list[list[VisualAssetSpec]] = []
    for p in sorted(photos, key=lambda v: v.bbox[0]):
        placed = False
        for c in cols:
            if abs(p.bbox[0] - c[0].bbox[0]) <= 18.0 and abs(p.bbox[2] - c[0].bbox[2]) <= 24.0:
                c.append(p)
                placed = True
                break
        if not placed:
            cols.append([p])
    for c in cols:
        if len(c) >= 2:
            mx = round(median(p.bbox[0] for p in c), 1)
            mw = round(median(p.bbox[2] for p in c), 1)
            for p in c:
                p.bbox = [mx, p.bbox[1], mw, p.bbox[3]]

    rows: list[list[VisualAssetSpec]] = []
    for p in sorted(photos, key=lambda v: v.bbox[1]):
        placed = False
        for r in rows:
            if abs(p.bbox[1] - r[0].bbox[1]) <= 18.0 and abs(p.bbox[3] - r[0].bbox[3]) <= 24.0:
                r.append(p)
                placed = True
                break
        if not placed:
            rows.append([p])
    for r in rows:
        if len(r) >= 2:
            my = round(median(p.bbox[1] for p in r), 1)
            mh = round(median(p.bbox[3] for p in r), 1)
            for p in r:
                p.bbox = [p.bbox[0], my, p.bbox[2], mh]


def _discover_photo_white_icons_readonly(
    source_rgb: np.ndarray,
    work_bp: NativeSlideBlueprint,
    work_parent_of: dict[str, str],
) -> None:
    """Auto-discover overlaid white icons beside labels on photo tiles into `work_bp` ONLY
    (never mutating caller's `blueprint`, `parent_of`, or `measured`)."""
    h_img, w_img = source_rgb.shape[:2]
    for va in list(work_bp.visual_assets):
        if va.asset_kind != 'photo':
            continue
        px, py, pw, ph = [float(v) for v in va.bbox]
        for tb in work_bp.text_blocks:
            if work_parent_of.get(tb.id) is not None:
                continue
            tcx = tb.bbox[0] + tb.bbox[2] * 0.5
            tcy = tb.bbox[1] + tb.bbox[3] * 0.5
            if not (px <= tcx <= px + pw and py <= tcy <= py + ph):
                continue
            ty0_t = max(0, int(round(tb.bbox[1])))
            ty1_t = min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
            tx0_t = max(0, int(round(tb.bbox[0])))
            tx1_t = min(w_img, int(round(tb.bbox[0] + tb.bbox[2])))
            if ty1_t > ty0_t and tx1_t > tx0_t:
                if float(np.percentile(source_rgb[ty0_t:ty1_t, tx0_t:tx1_t].mean(axis=2), 75)) >= 215.0:
                    continue
            if tb.bbox[0] - px > pw * 0.52:
                continue
            rx0 = max(0, int(round(px + 6)))
            ry0 = max(0, int(round(max(py + 4, tb.bbox[1] - 16))))
            rx1 = min(w_img, int(round(min(px + min(88.0, pw * 0.45), tb.bbox[0] + 24.0))))
            ry1 = min(h_img, int(round(min(py + ph - 4, tb.bbox[1] + tb.bbox[3] + 12))))
            if rx1 <= rx0 + 18 or ry1 <= ry0 + 18:
                continue
            sub = source_rgb[ry0:ry1, rx0:rx1]
            white_m = (sub.min(axis=2) >= 205) & ((sub.max(axis=2).astype(np.int16) - sub.min(axis=2).astype(np.int16)) <= 36)
            col_proj = white_m.sum(axis=0)
            active_cols = np.nonzero(col_proj >= 2)[0]
            if not len(active_cols):
                continue
            start_c = int(active_cols[0])
            if rx0 + start_c > px + 44:
                continue
            end_c = start_c
            zero_run = 0
            for c in range(start_c, len(col_proj)):
                if col_proj[c] >= 2:
                    end_c = c
                    zero_run = 0
                else:
                    zero_run += 1
                    if zero_run >= 4:
                        break
            slot_m = white_m[:, start_c:end_c + 1]
            ys, xs = np.nonzero(slot_m)
            if len(ys) < 55:
                continue
            ux0 = rx0 + start_c + int(xs.min())
            uy0 = ry0 + int(ys.min())
            uw = int(xs.max() - xs.min()) + 1
            uh = int(ys.max() - ys.min()) + 1
            fill_ratio = len(ys) / float(max(1, uw * uh))
            if not (16 <= uw <= 60 and 16 <= uh <= 60 and 0.50 <= (uw / float(uh)) <= 1.85 and 0.10 <= fill_ratio <= 0.78):
                continue
            cand_bb = [float(ux0), float(uy0), float(uw), float(uh)]
            near_ic = next(
                (
                    a for a in work_bp.visual_assets
                    if a.asset_kind == 'icon'
                    and (
                        _inter_area_box(cand_bb, a.bbox) >= 0.10 * min(uw * uh, a.bbox[2] * a.bbox[3])
                        or (abs(a.bbox[0] - ux0) <= 36.0 and abs(a.bbox[1] - uy0) <= 42.0)
                    )
                ),
                None,
            )
            if near_ic is not None:
                near_ic.bbox = cand_bb
            else:
                new_id = f'va_picon_{va.id}'
                n_idx = 2
                used_ids = {a.id for a in work_bp.visual_assets}
                while new_id in used_ids:
                    new_id = f'va_picon_{va.id}_{n_idx}'
                    n_idx += 1
                spec = VisualAssetSpec(id=new_id, asset_kind='icon', bbox=cand_bb, parent_id=work_parent_of.get(va.id))
                work_bp.visual_assets.append(spec)
                if va.id in work_parent_of:
                    work_parent_of[new_id] = work_parent_of[va.id]


def _clean_hero_overlay_pills(crop, alpha, box, blueprint, suppressed, *, lama_client=None):
    """Clean native overlay surfaces from hero RGB without changing alpha support."""
    x, y, w, h = box
    selected = []
    for shape in blueprint.shapes:
        area = shape.bbox[2] * shape.bbox[3]
        if (area <= 0 or shape.id in suppressed or shape.id.startswith('shell_') or shape.fill_mode == 'none'
                or shape.role not in ('header_pill', 'subcard', 'section_tag', 'banner', 'circle_badge')
                or area > .18*w*h or _inter_area_box(shape.bbox, box) < .70*area):
            continue
        sx, sy, sw, sh = shape.bbox
        pixels = alpha[max(0,round(sy-y)):min(h,round(sy+sh-y)), max(0,round(sx-x)):min(w,round(sx+sw-x))]
        if (pixels >= 32).sum() >= .25*area:
            selected.append(shape)
    if not selected:
        return crop
    ids = [s.id for s in selected]
    ids += [t.id for t in blueprint.text_blocks if not t.intrinsic and any(
        t.parent_id == s.id or _inter_area_box(t.bbox,s.bbox) >= .8*t.bbox[2]*t.bbox[3] for s in selected)]
    return _clean_photo_overlays(crop, box, blueprint, overlay_erase_ids=ids,
        clean_blueprint_icons=False, clean_all_overlays=False, lama_client=lama_client)
