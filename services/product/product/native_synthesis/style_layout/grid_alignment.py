"""Style layout: grid alignment."""
from __future__ import annotations

from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import TextBlockSpec
from ..contracts import VisualAssetSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import inter_area as _inter
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import lab_chroma
from ..cv_anchors import measure_boundary_de2000
from statistics import median
import cv2
import math
import numpy as np
from .typography_primitives import (_anchor_text_to_ocr, _enforce_square_bbox, _is_locked)
from .containment_dag import (_cluster_grid_siblings, _resolve_shape_children, crossing_frames)


def _snap_box_to_sobel(gray: np.ndarray, box: list[float], max_shift: int = 8) -> list[float]:
    """Snap rectangular card edges within `+/-max_shift` px toward strongest local 1D gradient peak."""
    h, w = gray.shape
    x, y, bw, bh = [float(v) for v in box]
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    def _best_x(cx: float, y0: int, y1: int) -> float:
        lo = max(1, int(round(cx)) - max_shift)
        hi = min(w - 2, int(round(cx)) + max_shift)
        if hi <= lo or y1 <= y0 + 4:
            return cx
        prof = gx[y0:y1, lo:hi + 1].mean(axis=0)
        idx = int(np.argmax(prof))
        return float(lo + idx) if float(prof[idx]) > 14.0 else cx

    def _best_y(cy: float, x0: int, x1: int) -> float:
        lo = max(1, int(round(cy)) - max_shift)
        hi = min(h - 2, int(round(cy)) + max_shift)
        if hi <= lo or x1 <= x0 + 4:
            return cy
        prof = gy[lo:hi + 1, x0:x1].mean(axis=1)
        idx = int(np.argmax(prof))
        return float(lo + idx) if float(prof[idx]) > 14.0 else cy

    y_mid0 = max(0, int(round(y + bh * 0.2)))
    y_mid1 = min(h, int(round(y + bh * 0.8)))
    x_mid0 = max(0, int(round(x + bw * 0.2)))
    x_mid1 = min(w, int(round(x + bw * 0.8)))

    nx0 = _best_x(x, y_mid0, y_mid1)
    nx1 = _best_x(x + bw, y_mid0, y_mid1)
    ny0 = _best_y(y, x_mid0, x_mid1)
    ny1 = _best_y(y + bh, x_mid0, x_mid1)
    if nx1 - nx0 >= 14 and ny1 - ny0 >= 14:
        return [round(nx0, 2), round(ny0, 2), round(nx1 - nx0, 2), round(ny1 - ny0, 2)]
    return list(box)


def _snap_vivid_sphere_if_present(
    source_rgb: np.ndarray,
    src_lab: np.ndarray,
    box: list[float],
    fg_ink_mask: np.ndarray | None = None,
) -> list[float]:
    """Snap a `vlm_fallback` `circle_badge` ONLY when its interior genuinely contains a
    high-chroma disk (`C* >= 28`), strictly disabled on pale/low-saturation pads (`P02`)."""
    h_img, w_img = source_rgb.shape[:2]
    x, y, bw, bh = [float(v) for v in box]
    ix0, iy0 = max(0, int(round(x))), max(0, int(round(y)))
    ix1, iy1 = min(w_img, int(round(x + bw))), min(h_img, int(round(y + bh)))
    if ix1 - ix0 < 16 or iy1 - iy0 < 16:
        return _enforce_square_bbox(box, w_img, h_img)

    in_lab = src_lab[iy0:iy1, ix0:ix1]
    in_excl = fg_ink_mask[iy0:iy1, ix0:ix1] if fg_ink_mask is not None else np.zeros((iy1 - iy0, ix1 - ix0), dtype=bool)
    pts_in = in_lab[~in_excl] if int((~in_excl).sum()) >= 16 else in_lab.reshape(-1, 3)
    chroma_in = lab_chroma(pts_in)
    # Pale / neutral / low-saturation pads (`P02` F9FCFF / D6EBFC) MUST NOT snap to card borders!
    if float((chroma_in >= 28.0).mean()) < 0.25:
        return _enforce_square_bbox(box, w_img, h_img)

    pad = 16
    sx0, sy0 = max(0, ix0 - pad), max(0, iy0 - pad)
    sx1, sy1 = min(w_img, ix1 + pad), min(h_img, iy1 + pad)
    win_lab = src_lab[sy0:sy1, sx0:sx1]
    bdr = np.concatenate([win_lab[0, :], win_lab[-1, :], win_lab[:, 0], win_lab[:, -1]], axis=0)
    bg_lab = np.median(bdr, axis=0)
    disk_m = (lab_chroma(win_lab) >= 26.0) & (delta_e_cie2000(win_lab, bg_lab) >= 12.0)
    if int(disk_m.sum()) >= 100:
        closed = cv2.morphologyEx(disk_m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        ff = (~closed).astype(np.uint8)
        sh_w, sw_w = ff.shape
        mask = np.zeros((sh_w + 2, sw_w + 2), np.uint8)
        for corner in ((0, 0), (sw_w - 1, 0), (0, sh_w - 1), (sw_w - 1, sh_w - 1)):
            if 0 <= corner[0] < sw_w and 0 <= corner[1] < sh_w and ff[corner[1], corner[0]] == 1:
                cv2.floodFill(ff, mask, corner, 2)
        disk_m = closed | (ff == 1)
        nlab, _, stats, _ = cv2.connectedComponentsWithStats(disk_m.astype(np.uint8), 8)
        orig_cx, orig_cy = x + 0.5 * bw, y + 0.5 * bh
        best_bb = None
        best_area = 0
        for k in range(1, nlab):
            xc, yc, wc, hc, ac = [int(v) for v in stats[k]]
            if ac < 100:
                continue
            ccx, ccy = sx0 + xc + wc * 0.5, sy0 + yc + hc * 0.5
            ratio = wc / max(1.0, float(hc))
            fill_ratio = float(ac) / max(1.0, float(wc * hc))
            if (
                0.72 <= ratio <= 1.38
                and fill_ratio >= 0.45
                and math.hypot(ccx - orig_cx, ccy - orig_cy) <= 16.0
                and ac > best_area
            ):
                best_area = ac
                best_bb = (ccx, ccy, max(float(wc), float(hc)))
        if best_bb is not None:
            ccx, ccy, diam = best_bb
            if max(0.78 * min(bw, bh), 24.0) <= diam <= 1.45 * max(bw, bh):
                rad = round(0.5 * diam, 1)
                return _clip_box([ccx - rad, ccy - rad, 2.0 * rad, 2.0 * rad], w_img, h_img)

    return _enforce_square_bbox(box, w_img, h_img)


def _align_isomorphic_shapes(
    shapes: list[NativeShapeSpec],
    assets: list[VisualAssetSpec],
    texts: list[TextBlockSpec],
    w: int,
    h: int,
    *,
    src_lab: np.ndarray | None = None,
    fg_ink_mask: np.ndarray | None = None,
    source_bboxes: dict[str, list[float]] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Align sibling shapes on shared rows/columns within a bounded `<=8px` tolerance on
    CV-anchored nodes, enforce `1:1` circles, and translate enclosed children cleanly."""
    parent_of = _resolve_shape_children(shapes, assets, texts)
    children_map: dict[str, list] = {}
    for item in [*shapes, *assets, *texts]:
        pid = parent_of.get(item.id)
        if pid:
            children_map.setdefault(pid, []).append(item)

    def _cap_shift(s: NativeShapeSpec, target_val: float, cur_val: float, axis_idx: int, all_group_vals: list[float] | None = None) -> float:
        delta = target_val - cur_val
        outlier_rescue = bool(
            all_group_vals is not None
            and len(all_group_vals) >= 3
            and sum(1 for v in all_group_vals if abs(v - target_val) <= 12.0) >= int(math.ceil(0.6 * len(all_group_vals)))
            and abs(cur_val - target_val) > 16.0
        )
        if outlier_rescue:
            return target_val
        if s.bbox_source == 'cv_anchor' and source_bboxes and s.id in source_bboxes:
            base_v = float(source_bboxes[s.id][axis_idx])
            clamped = max(base_v - 8.0, min(base_v + 8.0, target_val))
            return clamped
        if abs(delta) > 8.0 and not s.grid_group:
            return cur_val + math.copysign(8.0, delta)
        return target_val

    groups = _cluster_grid_siblings(shapes)
    for _, members in groups.items():
        rows: list[list[NativeShapeSpec]] = []
        for s in sorted(members, key=lambda m: m.bbox[1]):
            placed = False
            for r in rows:
                if abs((s.bbox[1] + 0.5 * s.bbox[3]) - (r[0].bbox[1] + 0.5 * r[0].bbox[3])) <= max(16.0, 0.32 * min(s.bbox[3], r[0].bbox[3])):
                    r.append(s)
                    placed = True
                    break
            if not placed:
                rows.append([s])

        cols: list[list[NativeShapeSpec]] = []
        for s in sorted(members, key=lambda m: m.bbox[0]):
            placed = False
            for c in cols:
                if (
                    abs(s.bbox[0] - c[0].bbox[0]) <= max(16.0, 0.32 * min(s.bbox[2], c[0].bbox[2]))
                    and all(max(s.bbox[1], cm.bbox[1]) - min(s.bbox[1] + s.bbox[3], cm.bbox[1] + cm.bbox[3]) >= 4.0 for cm in c)
                ):
                    c.append(s)
                    placed = True
                    break
            if not placed:
                cols.append([s])

        ws = sorted(m.bbox[2] for m in members)
        hs = sorted(m.bbox[3] for m in members)
        mw = float(median(ws))
        mh = float(median(hs))
        w_iqr = (ws[(3 * len(ws)) // 4] - ws[len(ws) // 4]) if len(ws) >= 3 else (ws[-1] - ws[0])
        h_iqr = (hs[(3 * len(hs)) // 4] - hs[len(hs) // 4]) if len(hs) >= 3 else (hs[-1] - hs[0])
        med_w = mw if (w_iqr <= max(24.0, 0.22 * mw) and (len(ws) >= 3 or (ws[-1] - ws[0]) <= max(28.0, 0.25 * mw))) else None
        med_h = mh if (h_iqr <= max(20.0, 0.22 * mh) and (len(hs) >= 3 or (hs[-1] - hs[0]) <= max(24.0, 0.25 * mh))) else None

        deltas: dict[str, tuple[float, float]] = {m.id: (0.0, 0.0) for m in members}
        for c in cols:
            if len(c) >= 2:
                col_xs = [s.bbox[0] for s in c]
                col_ws = [s.bbox[2] for s in c]
                col_hs = [s.bbox[3] for s in c]
                mx = round(median(col_xs), 1)
                cw = round(med_w if med_w is not None else median(col_ws), 1)
                c_med_h = round(med_h if med_h is not None else median(col_hs), 1)
                for s in c:
                    if _is_locked(locked_fields, s.id, 'bbox'):
                        continue
                    nx = round(_cap_shift(s, mx, s.bbox[0], 0, col_xs), 1)
                    nw = s.bbox[2]
                    visible_label_edge = (src_lab is not None and abs(cw - nw) > 2.0
                                          and s.role in ('header_pill', 'section_tag', 'banner')
                                          and measure_boundary_de2000(src_lab, s.bbox, fg_ink_mask) >= 10)
                    if not visible_label_edge and not (s.role == 'accent_bar' and nw > s.bbox[3]):
                        nw = round(_cap_shift(s, cw, nw, 2, ws), 1)
                    nh_c = s.bbox[3]
                    if h_iqr <= max(20.0, 0.22 * mh) and not (s.role == 'accent_bar' and nh_c > s.bbox[2]):
                        nh_c = round(_cap_shift(s, c_med_h, s.bbox[3], 3, hs), 1)
                    deltas[s.id] = (nx - s.bbox[0], deltas[s.id][1])
                    min_dim_c = 2.0 if (s.role in ('accent_bar', 'divider_line', 'connector_arrow', 'arrow_tag') or s.geometry == 'line') else 14.0
                    s.bbox = [nx, s.bbox[1], max(min_dim_c, nw), max(min_dim_c, nh_c)]
        for r in rows:
            if len(r) >= 2:
                row_ys = [s.bbox[1] for s in r]
                my = round(median(row_ys), 1)
                ch = round(med_h if med_h is not None else median(s.bbox[3] for s in r), 1)
                for s in r:
                    if _is_locked(locked_fields, s.id, 'bbox'):
                        continue
                    ny = s.bbox[1]
                    nh = s.bbox[3]
                    if not (s.role == 'accent_bar' and nh > s.bbox[2]):
                        ny = round(_cap_shift(s, my, ny, 1, row_ys), 1)
                        nh = round(_cap_shift(s, ch, nh, 3, hs), 1)
                    deltas[s.id] = (deltas[s.id][0], ny - s.bbox[1])
                    min_dim_r = 2.0 if (s.role in ('accent_bar', 'divider_line', 'connector_arrow', 'arrow_tag') or s.geometry == 'line') else 14.0
                    s.bbox = [s.bbox[0], ny, s.bbox[2], max(min_dim_r, nh)]
        # Ensure grid shapes still enclose their declared/contained text blocks horizontally & vertically
        for s in members:
            if _is_locked(locked_fields, s.id, 'bbox'):
                continue
            kids_tb = [ch_it for ch_it in children_map.get(s.id, []) if isinstance(ch_it, TextBlockSpec)]
            if kids_tb:
                need_x1 = max(tb.bbox[0] + tb.bbox[2] for tb in kids_tb) + 8.0
                need_y1 = max(tb.bbox[1] + tb.bbox[3] for tb in kids_tb) + 8.0
                if need_x1 > s.bbox[0] + s.bbox[2] and (need_x1 - s.bbox[0]) <= 1.65 * s.bbox[2]:
                    s.bbox = [s.bbox[0], s.bbox[1], round(min(float(w) - s.bbox[0], need_x1 - s.bbox[0]), 1), s.bbox[3]]
                if need_y1 > s.bbox[1] + s.bbox[3] and (need_y1 - s.bbox[1]) <= 1.65 * s.bbox[3]:
                    s.bbox = [s.bbox[0], s.bbox[1], s.bbox[2], round(min(float(h) - s.bbox[1], need_y1 - s.bbox[1]), 1)]
        member_ids = {m.id for m in members}
        for s in members:
            dx, dy = deltas[s.id]
            if abs(dx) < 0.5 and abs(dy) < 0.5:
                continue
            for ch_item in children_map.get(s.id, []):
                if ch_item.id in member_ids or _is_locked(locked_fields, ch_item.id, 'bbox'):
                    continue
                ch_item.bbox = _clip_box([ch_item.bbox[0] + dx, ch_item.bbox[1] + dy, ch_item.bbox[2], ch_item.bbox[3]], w, h)
    # Enforce 1:1 square bounds on ALL circle_badge ellipses and ellipse-clipped photos (`P03`)
    for s in shapes:
        if s.role == 'circle_badge' and s.geometry == 'ellipse' and not _is_locked(locked_fields, s.id, 'bbox'):
            s.bbox = _enforce_square_bbox(s.bbox, w, h)
    for va in assets:
        if va.asset_kind == 'photo' and va.photo_clip == 'ellipse' and not _is_locked(locked_fields, va.id, 'bbox'):
            va.bbox = _enforce_square_bbox(va.bbox, w, h)


def _anchor_shapes_to_child_ocr(
    bp: NativeSlideBlueprint,
    ocr_by_id: dict[str, dict],
    w_img: int,
    h_img: int,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Anchor text boxes & small single-label pills/subcards to clean OCR bounds, and place
    OCR-less trailing `'...'` pills (`P05 sh_res_pill_7`) at `prev_x1 + med_gap` regardless
    of whether a child icon (`va_icon_dots`) is attached."""
    _anchor_text_to_ocr(bp, ocr_by_id, w_img, h_img, locked_fields)
    frame_ids = {s.id for s in bp.shapes if s.role == 'outer_group_frame'}
    for s in bp.shapes:
        if s.role != 'header_pill' or s.bbox[3] > 75.0:
            continue
        if any(tb.parent_id == s.id for tb in bp.text_blocks):
            continue
        scx, scy = s.bbox[0] + s.bbox[2] * 0.5, s.bbox[1] + s.bbox[3] * 0.5
        cands = [
            tb for tb in bp.text_blocks
            if (tb.parent_id is None or tb.parent_id in frame_ids)
            and tb.bbox[2] <= s.bbox[2] + 36.0
            and abs((tb.bbox[0] + tb.bbox[2] * 0.5) - scx) <= 65.0
            and abs((tb.bbox[1] + tb.bbox[3] * 0.5) - scy) <= 44.0
        ]
        if cands:
            best_tb = min(cands, key=lambda t: math.hypot((t.bbox[0] + t.bbox[2] * 0.5) - scx, (t.bbox[1] + t.bbox[3] * 0.5) - scy))
            best_tb.parent_id = s.id
    small_subs = sorted(
        [s for s in bp.shapes if s.role in ('subcard', 'dropdown_box') and s.bbox[2] <= 220.0 and s.bbox[3] <= 68.0],
        key=lambda m: (m.bbox[1], m.bbox[0]),
    )
    pill_rows: list[list[NativeShapeSpec]] = []
    for s in small_subs:
        placed = False
        for r in pill_rows:
            if abs(s.bbox[1] - r[0].bbox[1]) <= 18.0:
                r.append(s)
                placed = True
                break
        if not placed:
            pill_rows.append([s])
    for r in pill_rows:
        if len(r) < 3:
            continue
        r.sort(key=lambda m: m.bbox[0])
        row_cy = median(m.bbox[1] + m.bbox[3] * 0.5 for m in r)
        min_rx = r[0].bbox[0] - 24.0
        max_rx = r[-1].bbox[0] + r[-1].bbox[2] + 90.0
        row_tbs = sorted(
            [
                tb for tb in bp.text_blocks
                if (tb.parent_id is None or tb.parent_id in frame_ids)
                and tb.bbox[2] <= 145.0 and tb.bbox[3] <= 52.0
                and min_rx <= tb.bbox[0] <= max_rx
                and abs((tb.bbox[1] + tb.bbox[3] * 0.5) - row_cy) <= 52.0
            ],
            key=lambda t: t.bbox[0],
        )
        if len(row_tbs) == len(r):
            for s_item, tb_item in zip(r, row_tbs):
                tb_item.parent_id = s_item.id
        else:
            used_s: set[str] = {tb.parent_id for tb in bp.text_blocks if tb.parent_id}
            for tb_item in row_tbs:
                tcx = tb_item.bbox[0] + tb_item.bbox[2] * 0.5
                avail = [s_item for s_item in r if s_item.id not in used_s and abs((s_item.bbox[0] + s_item.bbox[2] * 0.5) - tcx) <= 170.0]
                if avail:
                    pick = min(avail, key=lambda s_item: abs((s_item.bbox[0] + s_item.bbox[2] * 0.5) - tcx))
                    tb_item.parent_id = pick.id
                    used_s.add(pick.id)
        row_ics = sorted(
            [
                va for va in bp.visual_assets
                if va.asset_kind == 'icon'
                and (va.parent_id is None or va.parent_id in frame_ids)
                and va.bbox[2] <= 70.0 and va.bbox[3] <= 70.0
                and min_rx <= va.bbox[0] <= max_rx
                and abs((va.bbox[1] + va.bbox[3] * 0.5) - row_cy) <= 52.0
            ],
            key=lambda v: v.bbox[0],
        )
        used_ic_s: set[str] = {va.parent_id for va in bp.visual_assets if va.asset_kind == 'icon' and va.parent_id}
        if 1 <= len(row_ics) <= len(r) and not used_ic_s.intersection(m.id for m in r):
            for s_item, va_item in zip(r[:len(row_ics)], row_ics):
                va_item.parent_id = s_item.id
    anchored_subcards: list[NativeShapeSpec] = []
    for s in bp.shapes:
        if _is_locked(locked_fields, s.id, 'bbox') or s.bbox_source == 'cv_anchor':
            if s.role in ('subcard', 'dropdown_box') and s.bbox[2] <= 220.0 and s.bbox[3] <= 85.0:
                if any(tb.ocr_ids for tb in bp.text_blocks if tb.parent_id == s.id):
                    anchored_subcards.append(s)
            continue
        if s.role not in ('header_pill', 'subcard', 'dropdown_box') or s.bbox[3] > 85.0:
            continue
        ctexts = [tb for tb in bp.text_blocks if tb.parent_id == s.id]
        if len(ctexts) != 1 or not ctexts[0].ocr_ids:
            continue
        tb = ctexts[0]
        tx, ty, tw, th = tb.bbox
        sx, sy, sw, sh = s.bbox
        tcx, tcy = tx + tw * 0.5, ty + th * 0.5
        scx, scy = sx + sw * 0.5, sy + sh * 0.5
        cicons = [va for va in bp.visual_assets if va.parent_id == s.id and va.asset_kind == 'icon']
        if s.role == 'header_pill':
            if cicons:
                if abs(tcy - scy) > 6.0 or (tx + tw) > (sx + sw - 6.0) or min(v.bbox[0] for v in cicons) < sx + 4.0:
                    req_x0 = min(sx, min(v.bbox[0] for v in cicons) - 12.0)
                    req_x1 = max(sx + sw, tx + tw + 16.0)
                    nh = max(sh, th + 10.0)
                    ny = (tcy - nh * 0.5) if abs(tcy - scy) > 6.0 else sy
                    s.bbox = _clip_box([req_x0, ny, req_x1 - req_x0, nh], w_img, h_img)
            elif abs(tcy - scy) > 6.0 and abs(tcx - scx) <= 90.0:
                nw = max(sw, tw + 56.0)
                nh = max(sh, th + 10.0)
                nx = tcx - nw * 0.5
                ny = tcy - nh * 0.5
                s.bbox = _clip_box([nx, ny, nw, nh], w_img, h_img)
            continue
        if len(cicons) > 1:
            continue
        outside_y = ty < sy + 1.0 or (ty + th) > (sy + sh) - 1.0 or abs(tcy - scy) > 8.0
        outside_x = tx < sx + 4.0 or (tx + tw) > (sx + sw) - 2.0
        if outside_y or outside_x:
            va = cicons[0] if cicons else None
            icon_slot = (max(42.0, va.bbox[2] + 22.0) if va else 0.0)
            nw = max(sw, tw + icon_slot + 34.0)
            nh = max(sh, th + 16.0)
            ny = tcy - nh * 0.5
            nx = (tx - icon_slot - 14.0) if va is not None else (tcx - nw * 0.5)
            dx, dy = nx - sx, ny - sy
            if abs(dx) <= 260.0 and abs(dy) <= 90.0:
                s.bbox = _clip_box([nx, ny, nw, nh], w_img, h_img)
                anchored_subcards.append(s)
                if va is not None and not _is_locked(locked_fields, va.id, 'bbox'):
                    vw, vh = max(32.0, va.bbox[2]), max(32.0, va.bbox[3])
                    ix = s.bbox[0] + 14.0
                    iy = (s.bbox[1] + s.bbox[3] * 0.5) - vh * 0.5
                    va.bbox = _clip_box([ix, iy, vw, vh], w_img, h_img)
        else:
            anchored_subcards.append(s)
    # Place OCR-less trailing '...' pills (`P05 sh_res_pill_7`) at `prev_x1 + med_gap` on `row_y`,
    # EVEN WHEN a child icon (`va_icon_dots`) is attached!
    if len(anchored_subcards) >= 2:
        row_sorted = sorted(anchored_subcards, key=lambda s: s.bbox[0])
        row_y = round(median(s.bbox[1] for s in row_sorted), 1)
        row_h = round(median(s.bbox[3] for s in row_sorted), 1)
        gaps = [
            row_sorted[i + 1].bbox[0] - (row_sorted[i].bbox[0] + row_sorted[i].bbox[2])
            for i in range(len(row_sorted) - 1)
            if 4.0 <= row_sorted[i + 1].bbox[0] - (row_sorted[i].bbox[0] + row_sorted[i].bbox[2]) <= 40.0
        ]
        med_gap = round(float(median(gaps)), 1) if gaps else 12.0
        med_gap = max(8.0, min(28.0, med_gap))
        row_gg = next((p.grid_group for p in row_sorted if p.grid_group), None) or f'pill_row_{row_sorted[0].id}'
        for p in row_sorted:
            if not p.grid_group:
                p.grid_group = row_gg
        for s in bp.shapes:
            if (
                not _is_locked(locked_fields, s.id, 'bbox')
                and s.bbox_source != 'cv_anchor'
                and s.role in ('subcard', 'dropdown_box')
                and s not in row_sorted
                and s.bbox[2] <= 220.0
                and abs(s.bbox[1] - row_y) <= 68.0
                and abs(s.bbox[3] - row_h) <= 26.0
                and not any(tb.ocr_ids for tb in bp.text_blocks if tb.parent_id == s.id)
            ):
                # Check if s is trailing or colliding with a row member
                left_peers = [p for p in row_sorted if p.bbox[0] <= s.bbox[0] + s.bbox[2] * 0.65]
                if not left_peers:
                    continue
                prev_x1 = max(p.bbox[0] + p.bbox[2] for p in left_peers)
                collides = any(_inter(s.bbox, p.bbox) > 0.0 or abs(s.bbox[0] - p.bbox[0]) <= 24.0 for p in row_sorted)
                nx = round(prev_x1 + med_gap, 1) if (collides or s.bbox[0] < prev_x1 + 6.0) else round(s.bbox[0], 1)
                outer = next(
                    (o for o in bp.shapes if o.role == 'outer_group_frame' and o.bbox[0] <= prev_x1 <= o.bbox[0] + o.bbox[2] + 30.0),
                    None,
                )
                nw = s.bbox[2]
                if outer is not None:
                    nw = min(nw, max(64.0, (outer.bbox[0] + outer.bbox[2] - 16.0) - nx))
                if nx + nw <= float(w_img - 12):
                    s.bbox = _clip_box([nx, row_y, nw, row_h], w_img, h_img)
                    s.grid_group = s.grid_group or row_gg
                    row_sorted.append(s)
                    for tb in bp.text_blocks:
                        if tb.parent_id == s.id and not _is_locked(locked_fields, tb.id, 'bbox'):
                            tb.bbox = _clip_box([nx + 10.0, row_y + 8.0, max(20.0, nw - 20.0), max(18.0, row_h - 16.0)], w_img, h_img)
                    for va in bp.visual_assets:
                        if va.parent_id == s.id and va.asset_kind == 'icon' and not _is_locked(locked_fields, va.id, 'bbox'):
                            icx = s.bbox[0] + s.bbox[2] * 0.5
                            icy = s.bbox[1] + s.bbox[3] * 0.5
                            va.bbox = _clip_box([icx - va.bbox[2] * 0.5, icy - va.bbox[3] * 0.5, va.bbox[2], va.bbox[3]], w_img, h_img)
        for o in bp.shapes:
            if o.role != 'outer_group_frame' or _is_locked(locked_fields, o.id, 'bbox'):
                continue
            children_in_o = [
                p for p in row_sorted
                if p.bbox[0] >= o.bbox[0] - 10.0
                and (p.bbox[0] + p.bbox[2]) <= (o.bbox[0] + o.bbox[2] + 30.0)
                and abs(p.bbox[1] - o.bbox[1]) <= (o.bbox[3] + 40.0)
            ]
            if children_in_o:
                o_need_y1 = max(p.bbox[1] + p.bbox[3] for p in children_in_o) + 14.0
                if o_need_y1 > o.bbox[1] + o.bbox[3]:
                    o.bbox = _clip_box([o.bbox[0], o.bbox[1], o.bbox[2], o_need_y1 - o.bbox[1]], w_img, h_img)


def _normalize_multicolumn_table_layout(
    bp: NativeSlideBlueprint,
    w_img: int,
    h_img: int,
    src_lab: np.ndarray | None = None,
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Split merged full-width table row bars under `K >= 2` column headers using polarity-agnostic Lab contrast."""
    hpills = sorted([s for s in bp.shapes if s.role == 'header_pill' and s.bbox[3] <= 80.0], key=lambda p: p.bbox[1])
    if len(hpills) < 2:
        return
    top_band: list[NativeShapeSpec] = []
    for p in hpills:
        cand = sorted([q for q in hpills if abs(q.bbox[1] - p.bbox[1]) <= 18.0], key=lambda s: s.bbox[0])
        if len(cand) >= 2 and 0.08 * h_img <= p.bbox[1] <= 0.48 * h_img:
            top_band = cand
            break
    if len(top_band) < 2:
        return
    span_x0 = top_band[0].bbox[0]
    span_x1 = top_band[-1].bbox[0] + top_band[-1].bbox[2]
    if (span_x1 - span_x0) < 0.45 * w_img:
        return
    hdr_bot = max(p.bbox[1] + p.bbox[3] for p in top_band)
    row_cards = [s for s in bp.shapes if s.role == 'card' and s.bbox[1] >= hdr_bot - 12.0 and not _is_locked(locked_fields, s.id, 'bbox')]
    tall_col_cards = [
        rc for rc in bp.shapes
        if rc.role in ('card', 'subcard', 'outer_group_frame')
        and rc.bbox[2] < 0.55 * w_img
        and rc.bbox[3] >= 180.0
        and (rc.bbox[1] + rc.bbox[3]) > hdr_bot + 40.0
    ]
    vert_dividers = [
        dv for dv in bp.shapes
        if (dv.role == 'divider_line' or dv.geometry == 'line')
        and dv.bbox[3] >= 2.0 * max(1.0, dv.bbox[2])
    ]
    def _is_splittable_table_row(c: NativeShapeSpec) -> bool:
        if c.bbox[2] < 0.65 * w_img or c.bbox[0] > top_band[0].bbox[0] + 60.0:
            return False
        above_cols = [
            rc for rc in tall_col_cards
            if rc.id != c.id and rc.bbox[1] < c.bbox[1] - 10.0 and (rc.bbox[1] + rc.bbox[3]) <= c.bbox[1] + 28.0
        ]
        if len(above_cols) >= 2:
            return False
        if any(_center_in(dv.bbox, c.bbox) for dv in vert_dividers if dv.id != c.id):
            return False
        return True
    merged_rows = [c for c in row_cards if _is_splittable_table_row(c)]
    if merged_rows:
        tx0 = round(median(c.bbox[0] for c in merged_rows), 1)
        tx1 = round(median(c.bbox[0] + c.bbox[2] for c in merged_rows), 1)
        snapped_headers = False
        if src_lab is not None:
            hy0 = max(0, int(round(median(p.bbox[1] for p in top_band))))
            hy1 = min(h_img, hy0 + int(round(median(p.bbox[3] for p in top_band))))
            hx0 = max(0, int(round(span_x0)) - 36)
            hx1 = min(w_img, int(round(span_x1)) + 36)
            if hy1 > hy0 + 8 and hx1 > hx0 + 80:
                sub_lab = src_lab[hy0:hy1, hx0:hx1]
                bg_row_y = max(0, hy0 - 6)
                bg_lab = np.median(src_lab[bg_row_y:max(bg_row_y + 2, hy0 - 1), hx0:hx1].reshape(-1, 3), axis=0)
                col_de = np.percentile(delta_e_cie2000(sub_lab, bg_lab), 75, axis=0)
                active_col = col_de >= 16.0
                runs: list[tuple[int, int]] = []
                start_c: int | None = None
                for ci, val in enumerate(active_col):
                    if val and start_c is None:
                        start_c = ci
                    elif not val and start_c is not None:
                        if ci - start_c >= 80:
                            runs.append((hx0 + start_c, hx0 + ci))
                        start_c = None
                if start_c is not None and (len(active_col) - start_c) >= 80:
                    runs.append((hx0 + start_c, hx0 + len(active_col)))
                if (
                    len(runs) == len(top_band)
                    and all(
                        abs(runs[k][0] - top_band[k].bbox[0]) <= 68.0
                        and abs((runs[k][1] - runs[k][0]) - top_band[k].bbox[2]) <= 95.0
                        for k in range(len(top_band))
                    )
                ):
                    for k, p in enumerate(top_band):
                        if not _is_locked(locked_fields, p.id, 'bbox'):
                            p.bbox = _clip_box([float(runs[k][0]), p.bbox[1], float(runs[k][1] - runs[k][0]), p.bbox[3]], w_img, h_img)
                    tx0 = min(tx0, top_band[0].bbox[0])
                    tx1 = max(tx1, top_band[-1].bbox[0] + top_band[-1].bbox[2])
                    snapped_headers = True
        items_in_tbl = [
            it for it in [*bp.visual_assets, *bp.text_blocks]
            if tx0 - 10 <= it.bbox[0] and (it.bbox[0] + it.bbox[2]) <= tx1 + 10 and it.bbox[1] >= hdr_bot - 5.0
        ]
        splits = [tx0]
        gap = 8.0
        for k in range(len(top_band) - 1):
            lcx = top_band[k].bbox[0] + top_band[k].bbox[2] * 0.5
            rcx = top_band[k + 1].bbox[0] + top_band[k + 1].bbox[2] * 0.5
            mid = 0.5 * ((top_band[k].bbox[0] + top_band[k].bbox[2]) + top_band[k + 1].bbox[0])
            best_split = mid
            if not (snapped_headers and top_band[k + 1].bbox[0] >= top_band[k].bbox[0] + top_band[k].bbox[2] - 2.0):
                left_edges = [it.bbox[0] + it.bbox[2] for it in items_in_tbl if it.bbox[0] + it.bbox[2] * 0.5 < mid + 45.0 and it.bbox[0] > lcx - 160.0]
                right_edges = [it.bbox[0] for it in items_in_tbl if it.bbox[0] + it.bbox[2] * 0.5 > mid - 45.0 and it.bbox[0] < rcx + 80.0]
                if left_edges and right_edges:
                    max_l = max((e for e in left_edges if e <= mid + 60.0), default=mid)
                    min_r = min((e for e in right_edges if e >= max_l - 8.0), default=mid)
                    if min_r > max_l:
                        best_split = 0.5 * (max_l + min_r)
            splits.append(round(best_split, 1))
        splits.append(tx1)
        col_bounds = [
            (
                round(splits[k] + (gap * 0.5 if k > 0 else 0.0), 1),
                round(splits[k + 1] - (gap * 0.5 if k + 1 < len(top_band) else 0.0), 1),
            )
            for k in range(len(top_band))
        ]
        hdr_y = round(median(p.bbox[1] for p in top_band), 1)
        hdr_h = round(median(p.bbox[3] for p in top_band), 1)
        for k, p in enumerate(top_band):
            if not _is_locked(locked_fields, p.id, 'bbox'):
                cx0, cx1 = col_bounds[k]
                p.bbox = _clip_box([cx0, hdr_y, max(40.0, cx1 - cx0), hdr_h], w_img, h_img)
        merged_ids = {c.id for c in merged_rows}
        new_cards: list[NativeShapeSpec] = []
        reparent_rows: list[tuple[NativeShapeSpec, list[NativeShapeSpec]]] = []
        for c in merged_rows:
            row_cols: list[NativeShapeSpec] = []
            for k, (cx0, cx1) in enumerate(col_bounds):
                nc = NativeShapeSpec(
                    id=f'{c.id}_c{k + 1}',
                    role='card',
                    geometry=c.geometry,
                    bbox=_clip_box([cx0, c.bbox[1], max(40.0, cx1 - cx0), c.bbox[3]], w_img, h_img),
                    parent_id=c.parent_id,
                    grid_group=f'tbl_col_{k + 1}',
                    fill_mode='semi_transparent',
                    fill_color=c.fill_color,
                    stroke_color=c.stroke_color,
                    stroke_width_pt=c.stroke_width_pt,
                    has_shadow=c.has_shadow,
                )
                new_cards.append(nc)
                row_cols.append(nc)
            reparent_rows.append((c, row_cols))
        bp.shapes = [s for s in bp.shapes if s.id not in merged_ids] + new_cards
        for item in [*bp.shapes, *bp.visual_assets, *bp.text_blocks]:
            if item.parent_id not in merged_ids:
                continue
            icx = item.bbox[0] + item.bbox[2] * 0.5
            for old_c, cols_for_row in reparent_rows:
                if item.parent_id == old_c.id:
                    pick = min(cols_for_row, key=lambda cc: abs((cc.bbox[0] + cc.bbox[2] * 0.5) - icx))
                    item.parent_id = pick.id
                    break
    else:
        hdr_y = round(median(p.bbox[1] for p in top_band), 1)
        hdr_h = round(median(p.bbox[3] for p in top_band), 1)
        for p in top_band:
            if _is_locked(locked_fields, p.id, 'bbox'):
                continue
            px0, px1 = p.bbox[0], p.bbox[0] + p.bbox[2]
            pcx = 0.5 * (px0 + px1)
            col_cards = [
                c for c in row_cards
                if c.bbox[2] < 0.60 * w_img and c.bbox[0] - 24 <= pcx <= c.bbox[0] + c.bbox[2] + 24
            ]
            if len(col_cards) >= 2:
                cx0 = round(median(c.bbox[0] for c in col_cards), 1)
                cw = round(median(c.bbox[2] for c in col_cards), 1)
                if p.bbox[0] > cx0 + 100.0 and abs((p.bbox[0] + p.bbox[2]) - (cx0 + cw)) <= 60.0:
                    p_x0 = round(p.bbox[0], 1)
                    p.bbox = _clip_box([p_x0, hdr_y, max(80.0, (cx0 + cw) - p_x0), hdr_h], w_img, h_img)
                else:
                    p.bbox = _clip_box([cx0, hdr_y, cw, hdr_h], w_img, h_img)
            else:
                p.bbox = _clip_box([p.bbox[0], hdr_y, p.bbox[2], hdr_h], w_img, h_img)


def _align_stacked_cards(bp, locks):
    columns = []
    for card in sorted((s for s in bp.shapes if s.role in ('card', 'subcard')), key=lambda s: s.bbox[1]):
        x, y, w, h = card.bbox
        for col in columns:
            last = col[-1]
            if (
                last.role == card.role
                and last.parent_id == card.parent_id
                and y >= last.bbox[1] + last.bbox[3] - 2
                and abs(x - median(s.bbox[0] for s in col)) <= 24
                and abs(w - median(s.bbox[2] for s in col)) <= 24
            ):
                col.append(card)
                break
        else:
            columns.append([card])
    for col in columns:
        if len(col) >= 3:
            x, w = (median(s.bbox[i] for s in col) for i in (0, 2))
            for s in col:
                if abs(s.bbox[0] - x) <= 24 and abs(s.bbox[2] - w) <= 24 and not _is_locked(locks, s.id, 'bbox'):
                    s.bbox[0], s.bbox[2] = x, w


def _align_marks(bp, src_lab, source_boxes, sample_boxes, locks):
    dots = [s for s in bp.shapes if s.geometry == 'ellipse' and 0.8 <= s.bbox[2] / max(1, s.bbox[3]) <= 1.25]
    slashes = [s for s in bp.shapes if s.geometry == 'parallelogram' and max(s.bbox[2:]) <= 80]
    for s in bp.shapes:
        if _is_locked(locks, s.id, 'bbox'):
            continue
        x, y, w, h = s.bbox
        if s.geometry == 'line' and h > 4 * max(1, w):
            near = [
                dot
                for dot in dots
                if abs(dot.bbox[0] + dot.bbox[2] / 2 - x - w / 2) <= 14
                and y - dot.bbox[3] <= dot.bbox[1] + dot.bbox[3] / 2 <= y + h + dot.bbox[3]
            ]
            for dot in near:
                peers = sorted(
                    [
                        p
                        for p in near
                        if abs(p.bbox[2] - dot.bbox[2]) <= 2
                        and abs(p.bbox[0] + p.bbox[2] / 2 - dot.bbox[0] - dot.bbox[2] / 2) <= 3
                    ],
                    key=lambda p: p.bbox[1],
                )
                if len(peers) >= 3 and all(b.bbox[1] >= a.bbox[1] + a.bbox[3] for a, b in zip(peers, peers[1:])):
                    s.bbox[0] = median(p.bbox[0] + p.bbox[2] / 2 for p in peers) - w / 2
                    break
        if s.geometry == 'round2SameRect':
            matches = [
                f
                for f in crossing_frames(s, bp.shapes)
                if abs(f.bbox[0] - x) <= 12 and abs(f.bbox[2] - w) <= 24 and abs(f.bbox[1] - y) <= 8
            ]
            if len(matches) == 1:
                f = matches[0]
                s.bbox = [f.bbox[0], f.bbox[1], f.bbox[2], max(1, y + h - f.bbox[1])]
        if s not in slashes or not any(
            p.id != s.id and abs(p.bbox[1] - y) <= h and abs(p.bbox[0] - x) <= w + p.bbox[2] + 8 for p in slashes
        ):
            continue
        # Recover a connected slanted stroke of the same colour as the marked half.
        ix, iy = max(0, round(x)), max(0, round(y))
        x0, y0 = max(0, ix - 8), max(0, iy - round(h))
        patch = src_lab[y0 : min(src_lab.shape[0], iy + round(2 * h)), x0 : min(src_lab.shape[1], ix + round(w) + 8)]
        if not patch.size:
            continue
        bg = np.median(np.concatenate((patch[0], patch[-1])), axis=0)
        core = patch[iy - y0 : iy - y0 + max(1, round(h)), ix - x0 : ix - x0 + max(1, round(w))]
        ink = core[delta_e_cie2000(core, bg) >= 10] if core.size else []
        if len(ink) < 4:
            continue
        mask = (delta_e_cie2000(patch, np.median(ink, axis=0)) <= 6).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        inside = labels[iy - y0 : iy - y0 + round(h), ix - x0 : ix - x0 + round(w)]
        ids = inside[inside > 0]
        if ids.size:
            dx, dy, nw, nh, area = stats[np.bincount(ids).argmax()]
            if area >= 5 and nh >= h and nw <= 1.8 * w + 3 and nh <= 2.5 * h + 3:
                s.bbox = [float(x0 + dx), float(y0 + dy), float(nw), float(nh)]
                source_boxes[s.id] = sample_boxes[s.id] = list(s.bbox)
