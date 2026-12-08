"""perception / ocr_hygiene implementation."""
from __future__ import annotations
from ..contracts import CVAnchor, CleanedOCRLine
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..core.geometry import clip_box as _clip_box
from ..ocr_punctuation import recover_trailing_punctuation
from collections.abc import Sequence
from pathlib import Path
import cv2
import math
import numpy as np
import re

_ICON_MISREAD_PREFIX_CHARS = frozenset('⊕⊗□■○●')

_OPEN_BRACKETS = set('（(')

_CLOSE_BRACKETS = set('）)')
_BAR_LEAD_CHARS = set('1Il|丨｜')
_PIPE_CHARS = set('|丨｜')
_BULLET_DOTS = set('•·●▪◆▶➤')

def _estimate_char_em(text: str) -> float:
    total = 0.0
    for ch in text:
        oc = ord(ch)
        if 0x4E00 <= oc <= 0x9FFF or 0x3000 <= oc <= 0x303F or 0xFF00 <= oc <= 0xFFEF:
            total += 1.0
        elif ch in ' \t\u00a0':
            total += 0.30
        elif ch.isascii():
            total += 0.55
        else:
            total += 0.85
    return max(0.5, total)

def _line_local_bg_lab(src_lab: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Sample local background Lab from the 2px rows immediately above/below `[x0:x1, y0:y1]`."""
    h, w = src_lab.shape[:2]
    ty0, ty1 = max(0, y0 - 2), max(1, min(h, y0 + 1))
    by0, by1 = max(0, min(h - 1, y1 - 1)), min(h, y1 + 2)
    strips = [src_lab[ty0:ty1, x0:x1].reshape(-1, 3), src_lab[by0:by1, x0:x1].reshape(-1, 3)]
    pts = np.concatenate(strips, axis=0)
    return np.median(pts, axis=0)

def _col_runs_from_mask(col_ink: np.ndarray, merge_gap: int = 1) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = int(len(col_ink))
    i = 0
    while i < n:
        if not col_ink[i]:
            i += 1
            continue
        j = i
        while j < n and col_ink[j]:
            j += 1
        if runs and (i - runs[-1][1]) <= merge_gap:
            runs[-1] = (runs[-1][0], j)
        else:
            runs.append((i, j))
        i = j
    return runs

def _deoverlap_ocr_rows_lab(src_lab: np.ndarray, rows: list[dict]) -> None:
    """De-overlap horizontally colliding same-row OCR boxes using CIELAB DeltaE < 8.0 column gaps."""
    h, w = src_lab.shape[:2]
    valid = [r for r in rows if isinstance(r.get('clean_bbox'), list) and len(r['clean_bbox']) == 4]
    valid.sort(key=lambda r: (float(r['clean_bbox'][1]), float(r['clean_bbox'][0])))
    for i in range(len(valid)):
        la = valid[i]
        for j in range(i + 1, len(valid)):
            lb = valid[j]
            la_bb = [float(v) for v in la['clean_bbox']]
            lb_bb = [float(v) for v in lb['clean_bbox']]
            if lb_bb[1] > la_bb[1] + la_bb[3] + 8.0:
                break
            ov_y = min(la_bb[1] + la_bb[3], lb_bb[1] + lb_bb[3]) - max(la_bb[1], lb_bb[1])
            if ov_y < 0.55 * min(la_bb[3], lb_bb[3]):
                continue
            left_r, right_r = (la, lb) if la_bb[0] <= lb_bb[0] else (lb, la)
            x1, y1, w1, h1 = [float(v) for v in left_r['clean_bbox']]
            x2, y2, w2, h2 = [float(v) for v in right_r['clean_bbox']]
            if x2 >= x1 + w1 - 1.0 or x1 >= x2 + w2:
                continue
            rx0, rx1 = max(0, int(math.floor(x1))), min(w, int(math.ceil(x2 + w2)))
            oy0, oy1 = max(0, int(math.floor(max(y1, y2)))), min(h, int(math.ceil(min(y1 + h1, y2 + h2))))
            if rx1 - rx0 < 16 or oy1 - oy0 < 6:
                continue
            bg_lab = _line_local_bg_lab(src_lab, rx0, min(int(y1), int(y2)), rx1, max(int(y1 + h1), int(y2 + h2)))
            band_de = delta_e_cie2000(src_lab[oy0:oy1, rx0:rx1], bg_lab)
            col_ink = (band_de >= 8.0).sum(axis=0) >= 2
            s_lo = max(2, int(round(max(x1 + 6.0, x2 - 48.0))) - rx0)
            s_hi = min(rx1 - rx0 - 2, int(round(min(x1 + w1 + 24.0, x2 + w2 - 6.0))) - rx0)
            if s_hi - s_lo < 6:
                continue
            best_gap: tuple[int, int] | None = None
            cur_s: int | None = None
            for col in range(s_lo, s_hi):
                if not col_ink[col]:
                    if cur_s is None:
                        cur_s = col
                elif cur_s is not None:
                    if (col - cur_s) >= 4 and col_ink[:cur_s].any() and col_ink[col:].any():
                        if best_gap is None or (col - cur_s) > (best_gap[1] - best_gap[0]):
                            best_gap = (cur_s, col)
                    cur_s = None
            if best_gap is None:
                continue
            g0, g1 = best_gap
            new_r1 = float(min(rx0 + g0 + 1, int(round(x2)) - 1))
            new_x2 = float(max(x2, rx0 + g1 - 1))
            if new_r1 - x1 >= 8.0 and new_r1 < x1 + w1 - 0.5:
                left_r['clean_bbox'] = [round(x1, 2), round(y1, 2), round(new_r1 - x1, 2), round(h1, 2)]
            if new_x2 > x2 + 0.5 and (x2 + w2) - new_x2 >= 8.0 and new_x2 >= new_r1:
                right_r['clean_bbox'] = [round(new_x2, 2), round(y2, 2), round((x2 + w2) - new_x2, 2), round(h2, 2)]

def _is_enclosed_by_graphic_contour(src_lab: np.ndarray, clean_bbox: Sequence[float]) -> bool:
    """Return True if a short 1-2 char OCR hit is enclosed inside a closed ring/polygon icon contour."""
    h, w = src_lab.shape[:2]
    bx, by, bw, bh = [float(v) for v in clean_bbox[:4]]
    pad = max(10, int(round(0.65 * max(bw, bh))))
    wx0, wy0 = max(0, int(round(bx)) - pad), max(0, int(round(by)) - pad)
    wx1, wy1 = min(w, int(round(bx + bw)) + pad), min(h, int(round(by + bh)) + pad)
    if wx1 - wx0 < 16 or wy1 - wy0 < 16:
        return False
    win = src_lab[wy0:wy1, wx0:wx1]
    bdr = np.concatenate([win[0, :], win[-1, :], win[:, 0], win[:, -1]], axis=0)
    bg_lab = np.median(bdr, axis=0)
    fg = (delta_e_cie2000(win, bg_lab) >= 9.0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(fg, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    cx_rel = (bx + 0.5 * bw) - wx0
    cy_rel = (by + 0.5 * bh) - wy0
    for idx, cnt in enumerate(contours):
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        if rw < bw * 1.15 or rh < bh * 1.15:
            continue
        if rw > min(140, int(0.18 * w)) or rh > min(140, int(0.18 * h)):
            continue
        aspect = rw / max(1.0, float(rh))
        if not (0.55 <= aspect <= 1.85):
            continue
        # Must enclose the OCR center and have an internal hole (hierarchy child)
        if rx <= cx_rel <= rx + rw and ry <= cy_rel <= ry + rh and hierarchy[0][idx][2] != -1:
            return True
    return False

def _detect_intrinsic_hint(src_lab: np.ndarray, clean_bbox: Sequence[float], text: str) -> bool:
    """Detect unbacked calligraphy/seals or tiny real-world architectural plaques."""
    h, w = src_lab.shape[:2]
    bx, by, bw, bh = [float(v) for v in clean_bbox[:4]]
    x0, y0 = max(0, int(round(bx))), max(0, int(round(by)))
    x1, y1 = min(w, int(round(bx + bw))), min(h, int(round(by + bh)))
    cw, ch = x1 - x0, y1 - y0
    if cw < 4 or ch < 4:
        return False

    pad = 10
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
    win = src_lab[wy0:wy1, wx0:wx1]
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = False
    ring_pts = win[ring_m]
    if len(ring_pts) < 12:
        return False

    ring_std_L = float(np.std(ring_pts[:, 0]))
    ring_iqr_L = float(np.percentile(ring_pts[:, 0], 85) - np.percentile(ring_pts[:, 0], 15))
    # Tiny < 17px architectural facade plaque inside non-uniform region
    if ch < 17 * min(w, h) / 1080.0 and ring_std_L >= 12.0:
        return True
    # High-texture unbacked photo/scenery plaque where surrounding ring is chaotic photo texture
    if ring_std_L >= 20.0 and ring_iqr_L >= 28.0 and len(text.strip()) <= 5 and ch <= 48:
        # Check if backed by a clean uniform UI pill inside the text box
        crop = src_lab[y0:y1, x0:x1]
        bdr_in = np.concatenate([crop[0, :], crop[-1, :]], axis=0)
        bdr_iqr = float(np.percentile(bdr_in[:, 0], 80) - np.percentile(bdr_in[:, 0], 20))
        if bdr_iqr >= 18.0:
            return True
    return False

def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()

def clean_ocr_lines(
    src_rgb: np.ndarray,
    raw_ocr_lines: Sequence[dict],
    cache_dir: str | Path | None = None,
    *,
    stripped_bullets_out: list[list[float]] | None = None,
) -> tuple[list[CleanedOCRLine], list[CVAnchor], dict[str, np.ndarray]]:
    """De-overlap same-row OCR lines and use polarity-agnostic CIELAB (`DeltaE >= 8.0` vs local
    background) column-run projection to split glued left vertical accent bars, inline `|` dividers,
    and leading icons into `ocr_split_bar`/`ocr_split_icon` `CVAnchor`s while shrinking
    `CleanedOCRLine.clean_bbox` and producing full-slide glyph stroke `ink_masks`."""
    h, w = src_rgb.shape[:2]
    src_lab = rgb_to_lab(src_rgb)

    work_rows: list[dict] = []
    for idx, raw in enumerate(raw_ocr_lines or []):
        if not isinstance(raw, dict):
            continue
        bb = raw.get('bbox')
        txt = str(raw.get('text') or '').strip()
        if not txt or not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        lid = str(raw.get('id') or f'l{idx:03d}')
        clipped = _clip_box(bb, w, h)
        work_rows.append({
            'id': lid,
            'text': txt,
            'raw_bbox': list(clipped),
            'clean_bbox': list(clipped),
            'score': float(raw.get('score', 1.0)),
        })

    for row in work_rows:
        box = row['clean_bbox']
        punctuation = recover_trailing_punctuation(src_rgb, row['text'], box,
            (peer['raw_bbox'] for peer in work_rows if peer is not row))
        if punctuation is not None:
            mark, ink_right = punctuation
            row['text'] += mark
            box[2] = max(box[2], ink_right - box[0])
    _deoverlap_ocr_rows_lab(src_lab, work_rows)

    split_anchors: list[CVAnchor] = []
    cleaned_out: list[CleanedOCRLine] = []
    ink_masks: dict[str, np.ndarray] = {}
    split_seq = 1

    def _emit_split_anchor(kind: str, cat: str, box: list[float], geom: str) -> None:
        nonlocal split_seq
        prefix = 'c_split_' if cat in ('accent_bar', 'divider_line') else 'v_split_'
        aid = f'{prefix}{split_seq:03d}'
        split_seq += 1
        split_anchors.append(CVAnchor(
            id=aid,
            source_kind=kind,  # type: ignore[arg-type]
            category_hint=cat,  # type: ignore[arg-type]
            source_bbox=_clip_box(box, w, h),
            geometry_hint=geom,
            boundary_de2000=12.0,
        ))

    # Pass A: Split inline vertical `|` / `丨` / `｜` multi-pill lines
    after_pipe_rows: list[dict] = []
    for row in work_rows:
        raw_text = row['text']
        cb = row['clean_bbox']
        if (
            row['score'] >= 0.80
            and '\n' not in raw_text
            and any(ch in raw_text for ch in _PIPE_CHARS)
        ):
            segments = re.split(r'[|丨｜]', raw_text)
            if len(segments) >= 2 and all(len(s.replace(' ', '')) >= 2 for s in segments):
                x0, y0 = max(0, int(round(cb[0]))), max(0, int(round(cb[1])))
                x1, y1 = min(w, int(round(cb[0] + cb[2]))), min(h, int(round(cb[1] + cb[3])))
                cw, ch = x1 - x0, y1 - y0
                if cw >= 24 and ch >= 10:
                    bg_lab = _line_local_bg_lab(src_lab, x0, y0, x1, y1)
                    de_crop = delta_e_cie2000(src_lab[y0:y1, x0:x1], bg_lab)
                    runs = _col_runs_from_mask((de_crop >= 8.0).any(axis=0), merge_gap=0)
                    min_gap = max(4, int(round(0.18 * ch)))
                    max_div_w = max(5, int(round(0.16 * ch)))
                    seps: list[tuple[int, int]] = []
                    for ir in range(1, len(runs) - 1):
                        c_l, c_r = runs[ir]
                        if (c_r - c_l) > max_div_w:
                            continue
                        lg = c_l - runs[ir - 1][1]
                        rg = runs[ir + 1][0] - c_r
                        vcov = float((de_crop[:, c_l:c_r] >= 8.0).any(axis=1).mean())
                        if lg >= min_gap and rg >= min_gap and vcov >= 0.42:
                            seps.append((c_l, c_r))
                    if len(seps) == len(segments) - 1:
                        bounds = [(0, seps[0][0])]
                        for isep in range(len(seps) - 1):
                            bounds.append((seps[isep][1], seps[isep + 1][0]))
                        bounds.append((seps[-1][1], cw))
                        sub_rows: list[dict] = []
                        for idx_s, (seg_t, (rx0, rx1)) in enumerate(zip(segments, bounds), 1):
                            nz = np.nonzero((de_crop[:, rx0:rx1] >= 8.5).any(axis=0))[0]
                            if not seg_t.strip() or len(nz) < 3:
                                sub_rows = []
                                break
                            sx0 = x0 + max(0, rx0 + int(nz[0]) - 1)
                            sx1 = min(w, x0 + rx0 + int(nz[-1]) + 2)
                            sub_rows.append({
                                'id': f"{row['id']}__s{idx_s}",
                                'text': seg_t.strip(),
                                'raw_bbox': list(row['raw_bbox']),
                                'clean_bbox': _clip_box([sx0, y0, max(4, sx1 - sx0), ch], w, h),
                                'score': row['score'],
                            })
                        if sub_rows:
                            for s0, s1 in seps:
                                dy_nz = np.nonzero((de_crop[:, s0:s1] >= 8.0).any(axis=1))[0]
                                sy0 = y0 + (int(dy_nz[0]) if len(dy_nz) else 0)
                                sh_d = int(dy_nz[-1] - dy_nz[0] + 1) if len(dy_nz) else ch
                                _emit_split_anchor(
                                    'ocr_split_bar',
                                    'divider_line',
                                    [x0 + s0, sy0, max(2, s1 - s0), max(8, sh_d)],
                                    'line',
                                )
                            after_pipe_rows.extend(sub_rows)
                            continue
        after_pipe_rows.append(row)

    # Pass B: Column-run projection for glued left accent bars, icon+pipe, and leading icons
    for row in after_pipe_rows:
        lid = row['id']
        new_text = row['text']
        cb = list(row['clean_bbox'])
        x0, y0 = max(0, int(round(cb[0]))), max(0, int(round(cb[1])))
        x1, y1 = min(w, int(round(cb[0] + cb[2]))), min(h, int(round(cb[1] + cb[3])))
        cw, ch = x1 - x0, y1 - y0
        stripped_prefix_flag = False
        sub_right: int | None = None

        if cw >= 10 and ch >= 6:
            bg_lab = _line_local_bg_lab(src_lab, x0, y0, x1, y1)
            crop_lab = src_lab[y0:y1, x0:x1]
            de_map = delta_e_cie2000(crop_lab, bg_lab)
            ink_bin = de_map >= 8.0
            runs = _col_runs_from_mask(ink_bin.any(axis=0), merge_gap=1)

            unmatched_close = sum(new_text.count(c) for c in _CLOSE_BRACKETS) > sum(new_text.count(c) for c in _OPEN_BRACKETS)
            stripped_bullet = False
            while new_text and (new_text[0] in _BULLET_DOTS or (unmatched_close and new_text[0] in _CLOSE_BRACKETS)):
                new_text = new_text[1:].lstrip()
                stripped_bullet = True
                stripped_prefix_flag = True
            had_trailing_pipe = bool(row['text'].rstrip()[-1:] in _PIPE_CHARS)
            while new_text and new_text[-1] in _PIPE_CHARS:
                new_text = new_text[:-1].rstrip()

            # Trailing glued vertical divider bar misread as `'1'/'I'/'l'` or trailing pipe (e.g. `'02 |' -> '021'`)
            if (had_trailing_pipe and new_text) or (len(new_text) >= 2 and not (new_text.endswith('1') and re.fullmatch(r'(?:\d{1,2}|(?:19|20)\d1)', new_text))):
                is_top_num_bar = bool(y0 < int(0.16 * h) and re.fullmatch(r'(?:0[1-9]|[12]\d)[1Il|丨｜]', new_text))
                runs_chk = runs
                if is_top_num_bar and (len(runs_chk) < 2 or (runs_chk[-1][0] - runs_chk[-2][1]) < 3):
                    runs_chk = _col_runs_from_mask(ink_bin.any(axis=0), merge_gap=0)
                if len(runs_chk) >= 2:
                    rw_last = runs_chk[-1][1] - runs_chk[-1][0]
                    gap_last = runs_chk[-1][0] - runs_chk[-2][1]
                    bar_last = ink_bin[:, runs_chk[-1][0]:runs_chk[-1][1]]
                    vcov_last = float(bar_last.any(axis=1).mean())
                    min_gap_last = 1 if is_top_num_bar else 3
                    min_vcov_last = 0.52 if is_top_num_bar else 0.55
                    if (
                        1 <= rw_last <= max(6, round(0.24 * ch))
                        and gap_last >= min_gap_last
                        and vcov_last >= min_vcov_last
                        and (new_text[-1] in _BAR_LEAD_CHARS or row['text'].rstrip()[-1:] in _PIPE_CHARS)
                    ):
                        rest_w_no_last = runs_chk[-2][1] - runs_chk[0][0]
                        is_true_bar_char = row['text'].rstrip()[-1:] in _PIPE_CHARS or is_top_num_bar or (
                            rest_w_no_last <= _estimate_char_em(new_text[:-1]) * (1.20 * ch) + 6.0
                        )
                        if had_trailing_pipe or (is_true_bar_char and new_text[-1] in _BAR_LEAD_CHARS):
                            _emit_split_anchor('ocr_split_bar', 'divider_line', [x0 + runs_chk[-1][0], y0, max(2, rw_last), ch], 'line')
                            if not had_trailing_pipe:
                                new_text = new_text[:-1].rstrip()
                            sub_right = runs_chk[-2][1]
                            stripped_prefix_flag = True

            sub_left = 0
            if stripped_bullet and len(runs) >= 2 and (runs[0][1] - runs[0][0]) <= max(12, round(0.75 * ch)) and (runs[1][0] - runs[0][1]) >= 2:
                sub_left = runs[1][0]
                if stripped_bullets_out is not None:
                    stripped_bullets_out.append(_clip_box([x0 + runs[0][0], y0, runs[0][1] - runs[0][0], ch], w, h))
            elif len(runs) >= 3 and len(new_text) >= 4 and new_text[1] in _PIPE_CHARS:
                # Pattern `<icon_char>|<CJK...>` (icon + inline vertical pipe + text)
                rw0 = runs[0][1] - runs[0][0]
                gap01 = runs[1][0] - runs[0][1]
                rw1 = runs[1][1] - runs[1][0]
                gap12 = runs[2][0] - runs[1][1]
                vcov1 = float(ink_bin[:, runs[1][0]:runs[1][1]].any(axis=1).mean())
                if 4 <= rw0 <= max(16, round(1.35 * ch)) and gap01 >= 2 and 1 <= rw1 <= max(6, round(0.22 * ch)) and vcov1 >= 0.55 and gap12 >= 2:
                    ic_ys = np.nonzero(ink_bin[:, runs[0][0]:runs[0][1]].any(axis=1))[0]
                    iy0 = y0 + (int(ic_ys[0]) if len(ic_ys) else 0)
                    ih0 = int(ic_ys[-1] - ic_ys[0] + 1) if len(ic_ys) else ch
                    _emit_split_anchor('ocr_split_icon', 'icon', [x0 + runs[0][0], iy0, rw0, max(6, ih0)], 'rect')
                    _emit_split_anchor('ocr_split_bar', 'divider_line', [x0 + runs[1][0], y0, max(2, rw1), ch], 'line')
                    new_text = new_text[2:].lstrip()
                    sub_left = runs[2][0]
                    stripped_prefix_flag = True
            elif len(runs) >= 2:
                rw0 = runs[0][1] - runs[0][0]
                gap01 = runs[1][0] - runs[0][1]
                bar_sub = ink_bin[:, runs[0][0]:runs[0][1]]
                rest_sub = ink_bin[:, runs[1][0]:]
                vcov0 = float(bar_sub.any(axis=1).mean())
                fill0 = float(bar_sub.mean())

                # Case 1: Glued left vertical accent bar (with or without leading '1'/'I'/'|' misread)
                is_bar = False
                if (
                    2 <= rw0 <= max(16, round(0.32 * ch))
                    and gap01 >= 3
                    and vcov0 >= 0.65
                    and fill0 >= 0.68
                    and int(bar_sub.sum()) >= 8
                    and int(rest_sub.sum()) >= 8
                ):
                    bar_lab_med = np.median(crop_lab[:, runs[0][0]:runs[0][1]][bar_sub], axis=0)
                    rest_de = de_map[:, runs[1][0]:]
                    rest_hi = rest_de >= max(10.0, float(np.percentile(rest_de[rest_sub], 70)))
                    rest_pts = crop_lab[:, runs[1][0]:][rest_hi if int(rest_hi.sum()) >= 6 else rest_sub]
                    rest_lab_med = np.median(rest_pts, axis=0)
                    color_de = float(delta_e_cie2000(bar_lab_med, rest_lab_med))
                    row_widths = bar_sub.sum(axis=1)
                    active_w = row_widths[row_widths > 0]
                    w_std = float(np.std(active_w)) if len(active_w) >= 4 else 99.0
                    if color_de >= 12.0 or (len(new_text) >= 2 and new_text[0] in _BAR_LEAD_CHARS and color_de >= 8.0) or (gap01 >= max(8, round(0.22 * ch)) and w_std <= 1.2):
                        is_bar = True
                        bys = np.nonzero(bar_sub.any(axis=1))[0]
                        by0_b = y0 + (int(bys[0]) if len(bys) else 0)
                        bh_b = int(bys[-1] - bys[0] + 1) if len(bys) else ch
                        _emit_split_anchor('ocr_split_bar', 'accent_bar', [x0 + runs[0][0], by0_b, rw0, max(8, bh_b)], 'roundRect')
                        sub_left = runs[1][0]
                        rem_w_bar = cw - runs[1][0]
                        allow_digit_lead_strip = (
                            re.fullmatch(r'10[1-9]', new_text) is not None
                            and color_de >= 14.0 and gap01 >= max(5, round(0.35 * ch))
                        )
                        if len(new_text) >= 2 and new_text[0] in _BAR_LEAD_CHARS and (new_text[0] != '1' or allow_digit_lead_strip) and (
                            (not new_text[1].isdigit()) or allow_digit_lead_strip
                        ):
                            # Protect real '1. 标题' / 'IP形象' unless bar color contrast is genuinely distinct (color_de >= 12) or leading 10x index
                            if color_de >= 12.0 or (len(new_text) >= 3 and new_text[0] == '1' and new_text[1] == '0' and new_text[2].isdigit()):
                                new_text = new_text[1:].lstrip()
                                stripped_prefix_flag = True

                # Case 2: Glued leading icon before text (either silent bbox bloat OR 1-char icon misread)
                if not is_bar:
                    # Find widest gap in the left 48% of the crop separating an icon-sized cluster from text
                    best_k = -1
                    best_gap_w = 0
                    for k_r in range(min(3, len(runs) - 1)):
                        ic_r = runs[k_r][1] - runs[0][0]
                        g_w = runs[k_r + 1][0] - runs[k_r][1]
                        if 8 <= ic_r <= max(18, round(1.45 * ch)) and g_w >= max(6, round(0.22 * ch)) and runs[k_r][1] <= int(0.55 * cw):
                            if g_w > best_gap_w:
                                best_gap_w = g_w
                                best_k = k_r
                    if best_k >= 0:
                        ic_x0_rel, ic_x1_rel = runs[0][0], runs[best_k][1]
                        txt_x0_rel = runs[best_k + 1][0]
                        ic_m = ink_bin[:, ic_x0_rel:ic_x1_rel]
                        tx_m = ink_bin[:, txt_x0_rel:]
                        if int(ic_m.sum()) >= 10 and int(tx_m.sum()) >= 10:
                            ic_ys = np.nonzero(ic_m.any(axis=1))[0]
                            ic_h = int(ic_ys[-1] - ic_ys[0] + 1)
                            ic_w = ic_x1_rel - ic_x0_rel
                            ic_aspect = ic_w / max(1.0, float(ic_h))
                            ic_lab_med = np.median(crop_lab[:, ic_x0_rel:ic_x1_rel][ic_m], axis=0)
                            tx_lab_med = np.median(crop_lab[:, txt_x0_rel:][tx_m], axis=0)
                            ic_tx_de = float(delta_e_cie2000(ic_lab_med, tx_lab_med))

                            rem_w = cw - txt_x0_rel
                            exp_full_w = _estimate_char_em(new_text) * (0.76 * ch)
                            # Subcase 2a: Detector boxed `[icon + gap + text]` while recognizer only read `text`
                            silent_icon_bloat = (
                                0.45 <= ic_aspect <= 1.85
                                and cw >= exp_full_w * 1.42
                                and rem_w >= exp_full_w * 0.72
                                and not (' ' in new_text[:4])
                                and not (len(new_text) >= 2 and _is_ascii_alnum(new_text[0]))
                            )
                            # Subcase 2b: Recognizer misread icon as 1 non-alnum char + space (exclude valid '图 1', '注 ：')
                            has_space_prefix = (
                                len(new_text) >= 3
                                and new_text[1] == ' '
                                and new_text[0] in _ICON_MISREAD_PREFIX_CHARS
                                and new_text[2] not in ':：'
                                and not new_text[2].isdigit()
                                and 0.45 <= ic_aspect <= 1.85
                            )
                            ic_box_abs = [float(x0 + ic_x0_rel), float(y0 + int(ic_ys[0])), float(ic_w), float(max(8, ic_h))]
                            has_colored_icon_prefix = (
                                len(new_text) >= 4
                                and new_text[0] in _ICON_MISREAD_PREFIX_CHARS
                                and 0.45 <= ic_aspect <= 1.85
                                and ic_tx_de >= 15.0
                                and best_gap_w >= max(6, round(0.24 * ch))
                                and rem_w <= _estimate_char_em(new_text[1:]) * (0.76 * ch)
                                and (
                                    new_text[0] in _ICON_MISREAD_PREFIX_CHARS
                                    or _is_enclosed_by_graphic_contour(src_lab, ic_box_abs)
                                )
                            )
                            if silent_icon_bloat or has_space_prefix or has_colored_icon_prefix:
                                _emit_split_anchor(
                                    'ocr_split_icon',
                                    'icon',
                                    [x0 + ic_x0_rel, y0 + int(ic_ys[0]), ic_w, max(8, ic_h)],
                                    'rect',
                                )
                                sub_left = txt_x0_rel
                                if has_space_prefix or has_colored_icon_prefix:
                                    step_idx = 2 if has_space_prefix else 1
                                    new_text = new_text[step_idx:].lstrip()
                                    stripped_prefix_flag = True

            eff_right = sub_right if (sub_right is not None and sub_right > sub_left + 6) else cw
            if (sub_left > 0 or sub_right is not None) and (eff_right - sub_left) >= 6:
                sub_ink = ink_bin[:, sub_left:eff_right]
                xs_rem = np.nonzero(sub_ink.any(axis=0))[0]
                if len(xs_rem) >= 2:
                    nx0 = x0 + sub_left + max(0, int(xs_rem[0]) - 1)
                    nx1 = min(w, x0 + sub_left + int(xs_rem[-1]) + 2)
                    cb = _clip_box([nx0, y0, max(4, nx1 - nx0), ch], w, h)
                else:
                    cb = _clip_box([x0 + sub_left, y0, eff_right - sub_left, ch], w, h)

        if not new_text.strip():
            continue

        # Compute exact full-slide stroke mask for cleaned bbox
        fx0, fy0 = max(0, int(round(cb[0]))), max(0, int(round(cb[1])))
        fx1, fy1 = min(w, int(round(cb[0] + cb[2]))), min(h, int(round(cb[1] + cb[3])))
        full_ink = np.zeros((h, w), dtype=bool)
        if fx1 > fx0 and fy1 > fy0:
            bg_f = _line_local_bg_lab(src_lab, fx0, fy0, fx1, fy1)
            de_f = delta_e_cie2000(src_lab[fy0:fy1, fx0:fx1], bg_f)
            thr = max(8.0, min(14.0, 0.36 * float(np.percentile(de_f, 92)))) if de_f.size else 8.0
            full_ink[fy0:fy1, fx0:fx1] = de_f >= thr

        t_clean = new_text.strip()
        non_cjk_short = (
            1 <= len(t_clean) <= 2
            and not any('\u4e00' <= c <= '\u9fff' for c in t_clean)
            and not t_clean.isdigit()
        )
        suspect_icon = False
        if non_cjk_short:
            if row['score'] < 0.82 or _is_enclosed_by_graphic_contour(src_lab, cb):
                suspect_icon = True

        intrinsic_h = _detect_intrinsic_hint(src_lab, cb, t_clean)
        mask_key = f'ink:{lid}'
        ink_masks[lid] = full_ink
        ink_masks[mask_key] = full_ink

        cleaned_out.append(CleanedOCRLine(
            id=lid,
            text=t_clean,
            raw_bbox=row['raw_bbox'],
            clean_bbox=cb,
            ink_mask_ref=mask_key,
            score=round(float(row['score']), 4),
            intrinsic_hint=intrinsic_h,
            suspect_icon_ocr=suspect_icon,
            stripped_prefix=stripped_prefix_flag,
        ))

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)

    return cleaned_out, split_anchors, ink_masks


DOCLAYOUT_TEXT_LABELS = frozenset({
    'text', 'paragraph_title', 'doc_title', 'title', 'header', 'footer',
    'caption', 'footnote', 'figure_title', 'abstract', 'reference', 'number',
    'aside_text', 'formula_number', 'page_number',
})


def is_text_stroke_ghost_anchor(src_lab: np.ndarray, cbox: list[float],
                                ink_mask: np.ndarray, ocr_lines: list[CleanedOCRLine],
                                category: str, source_kind: str,
                                boundary_de2000: float | None = None) -> bool:
    """Reject OCR-sized strokes only when no distinct container surface exists."""
    if category not in ('container', 'pill_or_banner', 'accent_bar'):
        return False
    if source_kind in ('master_chrome', 'ocr_split_bar') or not ocr_lines:
        return False
    height, width = src_lab.shape[:2]
    x, y, bw, bh = cbox
    x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x1, y1 = min(width, int(np.ceil(x + bw))), min(height, int(np.ceil(y + bh)))
    if x1 <= x0 or y1 <= y0:
        return False
    coverage = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    max_line_h = 0.0
    for line in ocr_lines:
        if line.suspect_icon_ocr:
            continue
        lx, ly, lw, lh = line.clean_bbox
        left, top = max(x0, int(np.floor(lx - 2))), max(y0, int(np.floor(ly - 2)))
        right, bottom = min(x1, int(np.ceil(lx + lw + 2))), min(y1, int(np.ceil(ly + lh + 2)))
        if right > left and bottom > top:
            coverage[top-y0:bottom-y0, left-x0:right-x0] = True
            max_line_h = max(max_line_h, lh)
    if coverage.mean() < 0.40 or not (bh <= 24.0 or bh <= 1.65 * max_line_h):
        return False
    interior = ~ink_mask[y0:y1, x0:x1].astype(bool)
    rx0, ry0, rx1, ry1 = max(0, x0-3), max(0, y0-3), min(width, x1+3), min(height, y1+3)
    ring = ~ink_mask[ry0:ry1, rx0:rx1].astype(bool)
    ring[y0-ry0:y1-ry0, x0-rx0:x1-rx0] = False
    if not ring.any():
        return False
    outside_lab = np.median(src_lab[ry0:ry1, rx0:rx1][ring], axis=0)
    crop = src_lab[y0:y1, x0:x1]
    perimeter = np.ones(interior.shape, dtype=bool)
    perimeter[2:-2, 2:-2] = False
    if interior.mean() < 0.12 or interior.sum() < 12:
        # A reversed ink mask may classify a solid badge fill as text.
        samples = crop[perimeter]
        spread = np.percentile(samples, 85, axis=0) - np.percentile(samples, 15, axis=0)
        if np.all(spread <= 10.0) and delta_e_cie2000(np.median(samples, axis=0), outside_lab) >= 10.0:
            return False
        return True
    inside_pixels = crop[interior]
    inside_lab = np.median(inside_pixels, axis=0)
    if bh >= 16.0 and bw >= 24.0:
        # Ignore OCR ink, but retain border pixels outside the OCR footprint.
        usable = interior | ~coverage
        sides = [(slice(0, 2), slice(None)), (slice(-2, None), slice(None)),
                 (slice(None), slice(0, 2)), (slice(None), slice(-2, None))]
        distinct_sides = 0
        continuous_sides = 0
        for side in sides:
            valid = usable[side]
            if not valid.any():
                continue
            pixels = crop[side][valid]
            contrast = np.maximum(delta_e_cie2000(pixels, outside_lab),
                                  delta_e_cie2000(pixels, inside_lab))
            if np.median(contrast) >= 8.0:
                distinct_sides += 1
            # Require distributed perimeter support, not isolated glyph pixels.
            edge_contrast = np.maximum(delta_e_cie2000(crop[side], outside_lab),
                                       delta_e_cie2000(crop[side], inside_lab))
            supported = valid & (edge_contrast >= 8.0)
            axis = 0 if supported.shape[0] == 2 else 1
            if np.mean(np.any(supported, axis=axis)) >= 0.75:
                continuous_sides += 1
        if distinct_sides >= 3 or ((boundary_de2000 or 0.0) >= 12.0 and continuous_sides == 4):
            return False
    lightness_iqr = np.percentile(inside_pixels[:, 0], 75) - np.percentile(inside_pixels[:, 0], 25)
    threshold = 4.5 if bh >= 15.0 and lightness_iqr <= 6.0 and interior.mean() >= 0.30 else 10.0
    return bool(delta_e_cie2000(inside_lab, outside_lab) < threshold)


def strip_surface_prefixes(lines, src_rgb, icon_boxes=()):
    """Strip only badge-surface noise, never numbers sharing the text surface."""
    if src_rgb is None:
        return
    lab = rgb_to_lab(src_rgb)
    height, width = src_rgb.shape[:2]
    def surface(box):
        x, y, w, h = box
        x0, y0 = max(0, int(x)), max(0, int(y))
        crop = src_rgb[y0:min(height, int(y + h)), x0:min(width, int(x + w))]
        if not crop.size:
            return None
        # Dominant quantized colour rejects dark/white glyphs occupying a minority.
        pixels = crop.reshape(-1, 3)
        colors, counts = np.unique(pixels // 16, axis=0, return_counts=True)
        rgb = np.median(pixels[np.all(pixels // 16 == colors[counts.argmax()], axis=1)], axis=0)
        return rgb, rgb_to_lab(rgb)
    def different(a, b):
        sa, sb = surface(a), surface(b)
        return sa is not None and sb is not None and np.ptp(sa[0]) > 50 and float(delta_e_cie2000(sa[1], sb[1])) > 18
    for line in lines:
        text = line.text.strip()
        x, y, w, h = line.clean_bbox
        match = re.match(r'^([0-9A-Za-z]{1,2})\s*(?=[\u4e00-\u9fff])', text)
        # An ASCII acronym can follow a numeric badge prefix.
        if match is None:
            match = re.match(r'^(\d{1,2})(?=[A-Za-z][A-Za-z\u4e00-\u9fff])', text)
        if match and len(text[match.end():]) >= 3:
            split = min(w * .35, w * _estimate_char_em(match.group()) / _estimate_char_em(text))
            prefix = [x, y, max(1, min(split, .35 * h)), h]
            body = [x + split + .3 * h, y, max(1, w - split - .3 * h), h]
            if different(prefix, body):
                # Find the surface transition rather than retaining the badge padding.
                bg = surface(body)[1]
                cols = np.median(lab[int(y):int(y+h), int(x):int(x+w)], axis=0)
                hits = np.where(delta_e_cie2000(cols, bg) < 12)[0]
                hits = hits[hits >= max(1, int(split * .6))]
                advance = float(hits[0]) if len(hits) else split
                line.text = text[match.end():].strip()
                line.clean_bbox = [x + advance, y, w - advance, h]
                line.stripped_prefix = True
        elif re.fullmatch(r'[0-9A-Za-z]{1,2}', text):
            owned = any(b[0] <= x + w/2 <= b[0]+b[2] and b[1] <= y+h/2 <= b[1]+b[3] for b in icon_boxes)
            siblings = [v for v in lines if v is not line and re.search(r'[\u4e00-\u9fff]', v.text) and 0 <= v.clean_bbox[0] - x - w <= 2*h and abs(v.clean_bbox[1] - y) <= .65*h]
            if owned and any(different(line.clean_bbox, v.clean_bbox) for v in siblings):
                line.suspect_icon_ocr = True
