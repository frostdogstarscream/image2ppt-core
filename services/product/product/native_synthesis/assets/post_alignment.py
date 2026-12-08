"""Post-extraction alignment locks and decoupled text exclusion masks."""
from __future__ import annotations
from ..contracts import CleanedOCRLine
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from collections.abc import Sequence
from ..core.geometry import inter_area as _inter_area_box
import cv2
import math
from statistics import median
import numpy as np
from .alpha_unmix import _is_multi_cjk_word


def lock_post_asset_alignment(
    measured: dict,
    extracted_assets: list[dict],
    slide_size: tuple[int, int],
) -> None:
    """Standalone post-asset alignment helper (with ellipse chord bounds) for explicit callers."""
    w_img, h_img = slide_size
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured['parent_of']
    text_nodes: list[dict] = measured['text_nodes']
    shape_by_id = {s.id: s for s in bp.shapes}

    def _chord_span(sh: NativeShapeSpec, y_top: float, y_bot: float, inset: float = 16.0) -> tuple[float, float]:
        if sh.geometry != 'ellipse':
            return sh.bbox[0] + inset, sh.bbox[0] + sh.bbox[2] - inset
        cx = sh.bbox[0] + sh.bbox[2] * 0.5
        cy = sh.bbox[1] + sh.bbox[3] * 0.5
        rx = max(8.0, sh.bbox[2] * 0.5 - inset)
        ry = max(6.0, sh.bbox[3] * 0.5 - 4.0)
        dy_max = max(abs(y_top - cy), abs(y_bot - cy))
        ratio = min(0.92, dy_max / max(1.0, ry))
        half_w = rx * math.sqrt(max(0.05, 1.0 - ratio * ratio))
        return cx - half_w, cx + half_w

    def _set_asset_bbox(a: dict, nb: list[float]) -> None:
        nb_c = [
            round(max(0.0, min(float(w_img - 1), nb[0])), 1),
            round(max(0.0, min(float(h_img - 1), nb[1])), 1),
            round(max(2.0, min(float(w_img), nb[2])), 1),
            round(max(2.0, min(float(h_img), nb[3])), 1),
        ]
        a['bbox'] = nb_c
        if a.get('asset_kind') == 'vector_icon' and a.get('shape') is not None:
            a['shape'].bbox = list(nb_c)

    _align_asset_host_shapes(bp, extracted_assets, parent_of, text_nodes, _set_asset_bbox, _chord_span)

    photos = [a for a in extracted_assets if a['asset_kind'] == 'photo']
    matched_photo_tns: list[dict] = []
    for pa in photos:
        px, py, pw, ph = pa['bbox']
        p_icons = [
            ic for ic in extracted_assets
            if ic['asset_kind'] in ('icon', 'vector_icon')
            and parent_of.get(ic['id']) is None
            and not any(
                s.role != 'outer_group_frame'
                and s.bbox[0] <= ic['bbox'][0] + ic['bbox'][2] * 0.5 <= s.bbox[0] + s.bbox[2]
                and s.bbox[1] <= ic['bbox'][1] + ic['bbox'][3] * 0.5 <= s.bbox[1] + s.bbox[3]
                for s in bp.shapes
            )
            and px - 6.0 <= ic['bbox'][0] + ic['bbox'][2] * 0.5 <= px + pw + 6.0
            and py - 6.0 <= ic['bbox'][1] + ic['bbox'][3] * 0.5 <= py + ph + 6.0
        ]
        p_tns = [
            tn for tn in text_nodes
            if px <= tn['bbox'][0] + tn['bbox'][2] * 0.5 <= px + pw
            and py <= tn['bbox'][1] + tn['bbox'][3] * 0.5 <= py + ph
        ]
        if not p_icons:
            continue
        ic = p_icons[0]
        iw, ih = float(ic['bbox'][2]), float(ic['bbox'][3])
        if max(iw, ih) > 44.0:
            scale = 44.0 / max(iw, ih)
            iw, ih = round(iw * scale, 1), round(ih * scale, 1)
        ar = iw / max(1.0, ih)
        if not (0.48 <= ar <= 1.90):
            continue
        in_bottom = (ic['bbox'][1] + ic['bbox'][3] * 0.5) > (py + ph * 0.55)
        iy = round((py + ph - ih - 12.0) if in_bottom else (py + 12.0), 1)
        _set_asset_bbox(ic, [px + 12.0, iy, iw, ih])
        icy = ic['bbox'][1] + ic['bbox'][3] * 0.5
        for tn in p_tns:
            if abs((tn['bbox'][1] + tn['bbox'][3] * 0.5) - icy) <= 32.0:
                tx = round(px + 12.0 + iw + 10.0, 1)
                tw = round(max(40.0, px + pw - tx - 8.0), 1)
                th = round(max(24.0, max(ih, 34.0)), 1)
                tn['bbox'] = [tx, round(icy - th * 0.5, 1), tw, th]
                tn['vertical_anchor'] = 'middle'
                tn['align'] = 'left'
                tn['wrap'] = False
                tn['color'] = 'FFFFFF'
                tn['bold'] = True
                matched_photo_tns.append(tn)
    if len(matched_photo_tns) >= 2:
        med_pt = round(median(float(t['font']['size_pt']) for t in matched_photo_tns), 1)
        for tn in matched_photo_tns:
            if abs(float(tn['font']['size_pt']) - med_pt) <= 12.0:
                tn['font']['size_pt'] = med_pt

    for ic in extracted_assets:
        if ic['asset_kind'] not in ('icon', 'vector_icon'):
            continue
        pid = parent_of.get(ic['id'])
        p_sh = shape_by_id.get(pid) if pid else None
        if p_sh is None:
            continue
        psx, psy, psw, psh = p_sh.bbox
        pcy = psy + psh * 0.5
        if p_sh.role == 'subcard' and max(psw, psh) <= 142.0 and not any(parent_of.get(t['id']) == p_sh.id for t in text_nodes):
            _set_asset_bbox(ic, [psx + psw * 0.5 - ic['bbox'][2] * 0.5, pcy - ic['bbox'][3] * 0.5, ic['bbox'][2], ic['bbox'][3]])
        elif p_sh.role == 'subcard' and psh <= 74.0:
            if ic['bbox'][0] < psx + 8.0:
                new_psx = round(max(0.0, ic['bbox'][0] - 10.0), 1)
                if psx - new_psx <= 26.0:
                    p_sh.bbox = [new_psx, round(psy, 1), round(psw + (psx - new_psx), 1), round(psh, 1)]
                    psx, psy, psw, psh = p_sh.bbox
            ix = max(psx + 10.0, ic['bbox'][0])
            _set_asset_bbox(ic, [ix, pcy - ic['bbox'][3] * 0.5, ic['bbox'][2], ic['bbox'][3]])
            for tn in text_nodes:
                if parent_of.get(tn['id']) == p_sh.id:
                    tx = max(tn['bbox'][0], ic['bbox'][0] + ic['bbox'][2] + 8.0)
                    source_box = tn.get('source_text_bbox') or tn['bbox']
                    if ic['bbox'][0] + ic['bbox'][2] > source_box[0] + min(1.8 * ic['bbox'][2] + 24 * min(slide_size) / 1080, .35 * source_box[2]):
                        continue
                    tw = max(20.0, psx + psw - 8.0 - tx)
                    if tw < .65 * source_box[2]:
                        continue
                    tn['bbox'] = [round(tx, 1), round(psy + 1.0, 1), round(tw, 1), round(max(14.0, psh - 2.0), 1)]
                    tn['align'] = 'left'
                    for p in tn.get('paragraphs', []):
                        p['align'] = 'left'
                    tn['vertical_anchor'] = 'middle'
                    tn['wrap'] = False

    for ic in extracted_assets:
        if ic['asset_kind'] not in ('icon', 'vector_icon'):
            continue
        raw_bb = ic.get('raw_bbox')
        if not raw_bb:
            continue
        pid = parent_of.get(ic['id'])
        p_sh = shape_by_id.get(pid) if pid else None
        cap = (
            12.0
            if (p_sh is not None and (p_sh.role == 'circle_badge' or (p_sh.role == 'subcard' and max(p_sh.bbox[2], p_sh.bbox[3]) <= 142.0)))
            else 8.0
        )
        rcx = float(raw_bb[0]) + float(raw_bb[2]) * 0.5
        rcy = float(raw_bb[1]) + float(raw_bb[3]) * 0.5
        ccx = float(ic['bbox'][0]) + float(ic['bbox'][2]) * 0.5
        ccy = float(ic['bbox'][1]) + float(ic['bbox'][3]) * 0.5
        if math.hypot(ccx - rcx, ccy - rcy) > cap:
            _set_asset_bbox(ic, list(raw_bb))
            measured.setdefault('layout_shift_reverted', []).append(f"icon:{ic['id']}")


def _build_decoupled_text_excl(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    work_bp: NativeSlideBlueprint,
    cleaned_ocr: Sequence[CleanedOCRLine],
    masks: dict[str, np.ndarray] | None,
    icon_boxes: Sequence[Sequence[float]],
) -> np.ndarray:
    """Build `text_excl` strictly from decoupled pure-text `CleanedOCRLine.clean_bbox` and stroke
    `masks` — NEVER raw glued `ocr_lines` (prevents `P09 l008` icon disappearance!)."""
    h_img, w_img = source_rgb.shape[:2]
    text_excl = np.zeros((h_img, w_img), dtype=bool)

    # 1. Exact glyph stroke masks from Stage 0 `clean_ocr_lines` / `CVAnchorPack`
    for ln in cleaned_ocr:
        if ln.suspect_icon_ocr or ln.intrinsic_hint:
            continue
        lt = str(ln.text or '').strip()
        if (
            len(lt) <= 2
            and not _is_multi_cjk_word(lt)
            and any(_inter_area_box(ln.clean_bbox, ib) >= 0.30 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3]) for ib in icon_boxes)
        ):
            continue
        m_arr = None
        if isinstance(masks, dict):
            m_arr = masks.get(f'ink:{ln.id}')
            if m_arr is None:
                m_arr = masks.get(ln.id)
        if isinstance(m_arr, np.ndarray) and m_arr.shape == (h_img, w_img):
            dil = cv2.dilate(m_arr.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            text_excl |= dil
        else:
            x0 = max(0, int(math.floor(ln.clean_bbox[0])) - 1)
            y0 = max(0, int(math.floor(ln.clean_bbox[1])) - 1)
            x1 = min(w_img, int(math.ceil(ln.clean_bbox[0] + ln.clean_bbox[2])) + 1)
            y1 = min(h_img, int(math.ceil(ln.clean_bbox[1] + ln.clean_bbox[3])) + 1)
            if x1 > x0 and y1 > y0:
                text_excl[y0:y1, x0:x1] = True

    # 2. Explicit-text-only blocks (when no OCR ids are attached, e.g. synthetic fixtures)
    for tb in work_bp.text_blocks:
        if tb.ocr_ids or getattr(tb, 'intrinsic', False) or tb.role == 'badge_symbol':
            continue
        t_txt = str(tb.explicit_text or '').strip()
        if (
            len(t_txt) <= 2
            and not _is_multi_cjk_word(t_txt)
            and any(_inter_area_box(tb.bbox, ib) >= 0.35 * max(1.0, tb.bbox[2] * tb.bbox[3]) for ib in icon_boxes)
        ):
            continue
        bx0 = max(0, int(math.floor(tb.bbox[0])) - 2)
        by0 = max(0, int(math.floor(tb.bbox[1])) - 2)
        bx1 = min(w_img, int(math.ceil(tb.bbox[0] + tb.bbox[2])) + 2)
        by1 = min(h_img, int(math.ceil(tb.bbox[1] + tb.bbox[3])) + 2)
        if bx1 <= bx0 + 2 or by1 <= by0 + 2:
            continue
        # If explicit_text box overlaps an icon seed (e.g. glued '盘 楚汉文化'), only mask right of icon!
        ov_icons = [ib for ib in icon_boxes if _inter_area_box(tb.bbox, ib) > 0.0 and ib[0] <= tb.bbox[0] + 12.0]
        if ov_icons:
            bx0 = max(bx0, int(math.ceil(max(ib[0] + ib[2] for ib in ov_icons))) + 2)
        if bx1 > bx0:
            text_excl[by0:by1, bx0:bx1] = True

    # 3. Unmask icon seed slots when a glued `[icon + label]` OCR box / ink mask extends across an icon seed (`P08 v_icon_qinzi`!)
    for ib in icon_boxes:
        ix, iy, iw, ih = [float(v) for v in ib[:4]]
        if iw <= 2.0 or ih <= 2.0:
            continue
        glued_wide_ocr = [
            ln for ln in cleaned_ocr
            if _inter_area_box(ib, ln.clean_bbox) > 0.0
            and ln.clean_bbox[0] <= ix + iw * 0.75
            and (ln.clean_bbox[0] + ln.clean_bbox[2]) > (ix + iw + 12.0)
        ]
        if not glued_wide_ocr:
            continue
        clear_x0 = max(0, int(math.floor(ix)) - 10)
        ocr_y0 = min(ln.clean_bbox[1] for ln in glued_wide_ocr)
        ocr_y1 = max(ln.clean_bbox[1] + ln.clean_bbox[3] for ln in glued_wide_ocr)
        clear_y0 = max(0, int(math.floor(min(iy, ocr_y0))) - 10)
        clear_y1 = min(h_img, int(math.ceil(max(iy + ih, ocr_y1))) + 10)
        scan_x1 = min(w_img, int(math.ceil(ix + max(iw + 36.0, 62.0))))
        clear_x1 = min(w_img, int(math.ceil(ix + iw)) + 18)
        if scan_x1 > clear_x0 + 16 and clear_y1 > clear_y0:
            col_ink = text_excl[clear_y0:clear_y1, clear_x0:scan_x1].sum(axis=0)
            nz_cols = np.nonzero(col_ink > 0)[0]
            if len(nz_cols) > 0:
                c0_ink = int(nz_cols[0])
                min_span = max(c0_ink + 12, int(round((ix - clear_x0) + iw * 0.55)))
                for c_idx in range(min_span, len(col_ink) - 1):
                    if col_ink[c_idx] == 0 and col_ink[c_idx + 1] == 0:
                        clear_x1 = clear_x0 + c_idx + 1
                        break
        if clear_x1 > clear_x0 and clear_y1 > clear_y0:
            text_excl[clear_y0:clear_y1, clear_x0:clear_x1] = False

    return text_excl


def _align_asset_host_shapes(bp, extracted_assets, parent_of, text_nodes, _set_asset_bbox, _chord_span):
    for s in bp.shapes:
        if s.role not in ('banner', 'header_pill', 'section_tag') or s.bbox[2] < 180.0:
            continue
        scx = s.bbox[0] + s.bbox[2] * 0.5
        scy = s.bbox[1] + s.bbox[3] * 0.5
        icons = [
            a for a in extracted_assets
            if a['asset_kind'] in ('icon', 'vector_icon')
            and (parent_of.get(a['id']) == s.id or (
                s.bbox[0] <= a['bbox'][0] + a['bbox'][2] * 0.5 <= s.bbox[0] + s.bbox[2]
                and s.bbox[1] <= a['bbox'][1] + a['bbox'][3] * 0.5 <= s.bbox[1] + s.bbox[3]
            ))
        ]
        divs = [
            d for d in bp.shapes
            if d.role == 'divider_line' and (parent_of.get(d.id) == s.id or (
                s.bbox[0] <= d.bbox[0] <= s.bbox[0] + s.bbox[2]
                and s.bbox[1] <= d.bbox[1] + d.bbox[3] * 0.5 <= s.bbox[1] + s.bbox[3]
            ))
        ]
        tns = sorted(
            [tn for tn in text_nodes if parent_of.get(tn['id']) == s.id],
            key=lambda n: (n.get('source_text_bbox') or n['bbox'])[1],
        )
        if not icons and not divs:
            continue
        if len(tns) >= 2:
            max_ic_x1 = max((ic['bbox'][0] + ic['bbox'][2] for ic in icons), default=s.bbox[0] + 12.0)
            bot_src_x0 = (tns[1].get('source_text_bbox') or tns[1]['bbox'])[0]
            if bot_src_x0 < max_ic_x1 + 10.0:
                top_cy = s.bbox[1] + s.bbox[3] * 0.32
                for ic in icons:
                    _set_asset_bbox(ic, [ic['bbox'][0], top_cy - ic['bbox'][3] * 0.5, ic['bbox'][2], ic['bbox'][3]])
                for d in divs:
                    dh = round(min(26.0, max(16.0, s.bbox[3] * 0.28)), 1)
                    dx = max(d.bbox[0], (max(ic['bbox'][0] + ic['bbox'][2] for ic in icons) + 12.0) if icons else d.bbox[0])
                    d.bbox = [round(dx, 1), round(top_cy - dh * 0.5, 1), d.bbox[2], dh]
                guard_x = max(
                    [ic['bbox'][0] + ic['bbox'][2] for ic in icons] + [d.bbox[0] + d.bbox[2] for d in divs],
                    default=s.bbox[0] + 12.0,
                ) + 14.0
                top_tn = tns[0]
                _, r_lim0 = _chord_span(s, s.bbox[1] + 6.0, s.bbox[1] + 6.0 + max(18.0, s.bbox[3] * 0.45))
                tx0 = max(top_tn['bbox'][0], guard_x)
                if top_tn['align'] == 'center' and guard_x < scx:
                    tx0 = guard_x
                    top_tn['align'] = 'left'
                tw0 = max(48.0, min(top_tn['bbox'][2], r_lim0 - tx0))
                top_tn['bbox'] = [round(tx0, 1), round(s.bbox[1] + 6.0, 1), round(tw0, 1), round(max(18.0, s.bbox[3] * 0.45), 1)]
                top_tn['vertical_anchor'] = 'middle'
                top_tn['wrap'] = False
                for idx_b, b_tn in enumerate(tns[1:]):
                    by_b = s.bbox[1] + s.bbox[3] * (0.53 + 0.22 * idx_b)
                    bh_b = max(18.0, s.bbox[3] * (0.36 if len(tns) == 2 else 0.20))
                    l_ch, r_ch = _chord_span(s, by_b, by_b + bh_b, inset=20.0)
                    b_tn['bbox'] = [round(l_ch, 1), round(by_b, 1), round(max(60.0, r_ch - l_ch), 1), round(bh_b, 1)]
                    b_tn['align'] = 'center'
                    b_tn['vertical_anchor'] = 'middle'
                    b_tn['wrap'] = False
            else:
                for ic in icons:
                    _set_asset_bbox(ic, [ic['bbox'][0], scy - ic['bbox'][3] * 0.5, ic['bbox'][2], ic['bbox'][3]])
                for d in divs:
                    dh = round(min(44.0, max(18.0, s.bbox[3] * 0.48)), 1)
                    dx = max(d.bbox[0], (max(ic['bbox'][0] + ic['bbox'][2] for ic in icons) + 12.0) if icons else d.bbox[0])
                    d.bbox = [round(dx, 1), round(scy - dh * 0.5, 1), d.bbox[2], dh]
                guard_x = max(
                    [ic['bbox'][0] + ic['bbox'][2] for ic in icons] + [d.bbox[0] + d.bbox[2] for d in divs],
                    default=s.bbox[0] + 12.0,
                ) + 14.0
                y0_t, h0_t = s.bbox[1] + 10.0, max(18.0, s.bbox[3] * 0.40)
                y1_t, h1_t = s.bbox[1] + s.bbox[3] * 0.54, max(18.0, s.bbox[3] * 0.32)
                _, r_ch0 = _chord_span(s, y0_t, y0_t + h0_t, inset=20.0)
                _, r_ch1 = _chord_span(s, y1_t, y1_t + h1_t, inset=20.0)
                avail_w0 = max(60.0, r_ch0 - guard_x)
                avail_w1 = max(60.0, r_ch1 - guard_x)
                sb0 = tns[0].get('source_text_bbox') or tns[0]['bbox']
                sb1 = tns[1].get('source_text_bbox') or tns[1]['bbox']
                use_center_stack = abs((sb0[0] + sb0[2] * 0.5) - (sb1[0] + sb1[2] * 0.5)) <= 42.0
                line_align = 'center' if use_center_stack else 'left'
                tns[0]['bbox'] = [round(guard_x, 1), round(y0_t, 1), round(avail_w0, 1), round(h0_t, 1)]
                tns[0]['align'] = line_align
                tns[0]['vertical_anchor'] = 'middle'
                tns[0]['wrap'] = False
                tns[1]['bbox'] = [round(guard_x, 1), round(y1_t, 1), round(avail_w1, 1), round(h1_t, 1)]
                tns[1]['align'] = line_align
                tns[1]['vertical_anchor'] = 'middle'
                tns[1]['wrap'] = False
        else:
            for ic in icons:
                _set_asset_bbox(ic, [ic['bbox'][0], scy - ic['bbox'][3] * 0.5, ic['bbox'][2], ic['bbox'][3]])
            for d in divs:
                dh = round(min(28.0, max(16.0, s.bbox[3] * 0.42)), 1)
                dx = d.bbox[0]
                if icons:
                    dx = max(dx, max(ic['bbox'][0] + ic['bbox'][2] for ic in icons) + 12.0)
                d.bbox = [round(dx, 1), round(scy - dh * 0.5, 1), d.bbox[2], dh]
            guard_x = max(
                [ic['bbox'][0] + ic['bbox'][2] for ic in icons] + [d.bbox[0] + d.bbox[2] for d in divs],
                default=s.bbox[0] + 12.0,
            ) + 14.0
            for tn in tns:
                if '\n' in tn['text']:
                    continue
                _, r_ch = _chord_span(s, s.bbox[1] + 2.0, s.bbox[1] + s.bbox[3] - 2.0, inset=12.0)
                tx = max(tn['bbox'][0], guard_x)
                if tn['align'] == 'center' and tx > guard_x - 2.0 and guard_x < scx:
                    tx = guard_x
                    tn['align'] = 'left'
                tw = max(24.0, min(tn['bbox'][2], r_ch - tx))
                tn['bbox'] = [round(tx, 1), round(s.bbox[1] + 2.0, 1), round(tw, 1), round(max(16.0, s.bbox[3] - 4.0), 1)]
                tn['vertical_anchor'] = 'middle'
                tn['wrap'] = False
