"""Align holders and cells of multi-column tables."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_extent as _clip_box
from statistics import median
import numpy as np
from .typography_primitives import _is_locked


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
