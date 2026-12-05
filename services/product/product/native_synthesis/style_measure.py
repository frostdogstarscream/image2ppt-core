"""Stage 2 immutable single-pass style & layout constraint solver (polarity-agnostic CIELAB)."""
from __future__ import annotations

from collections.abc import Sequence
import colorsys
import copy
import hashlib
import math
import re
from statistics import median

import cv2
import numpy as np

from .contracts import (
    CVAnchor,
    CVAnchorPack,
    CleanedOCRLine,
    NativeShapeSpec,
    NativeSlideBlueprint,
    TextBlockSpec,
    ThemePaletteSpec,
    VisualAssetSpec,
)
from .cv_anchors import (
    build_cv_anchor_pack,
    clean_ocr_lines,
    dark_banner_surface_bbox,
    delta_e_cie2000,
    delta_e_rgb,
    lab_chroma,
    lab_to_rgb,
    measure_boundary_de2000,
    measure_slant_adj_px,
    rgb_to_hex,
    rgb_to_lab,
)
from .blueprint import has_visible_ellipse_surface


PX_PER_PT = 96.0 / 72.0


# ---------------------------------------------------------------------------
# 1. Chroma-Safe Color & Typography Primitives
# ---------------------------------------------------------------------------


def _rgb_to_hex(rgb: tuple[float, float, float] | list[float] | np.ndarray) -> str:
    return rgb_to_hex(rgb)


def _hex(rgb: Sequence[float] | np.ndarray) -> str:
    return rgb_to_hex(rgb)


def _parse_hex(h: str | None) -> tuple[int, int, int] | None:
    if not h:
        return None
    s = str(h).strip().lstrip('#')
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None


def _rel_lum(rgb: Sequence[float]) -> float:
    def _c(u: float) -> float:
        u = max(0.0, min(1.0, float(u) / 255.0))
        return u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4

    return 0.2126 * _c(rgb[0]) + 0.7152 * _c(rgb[1]) + 0.0722 * _c(rgb[2])


def _contrast_ratio(c1: Sequence[float], c2: Sequence[float]) -> float:
    l1, l2 = _rel_lum(c1), _rel_lum(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _surface_chroma_cstar(rgb: Sequence[float] | np.ndarray) -> float:
    lab = rgb_to_lab(np.asarray(rgb, dtype=np.float32)[:3])
    return float(lab_chroma(lab))


def _hls_shift(
    rgb: tuple[float, float, float] | list[float] | np.ndarray,
    dl: float = 0.0,
    ds: float = 0.0,
    *,
    min_l: float = 0.0,
    max_l: float = 1.0,
    min_s: float = 0.0,
    max_s: float = 1.0,
) -> str:
    """Shift HLS lightness/saturation while locking `ds = 0` when CIELAB `C* < 6.0`
    so neutral whites, slates, and charcoals never acquire colour tint."""
    vals = [max(0.0, min(255.0, float(v))) for v in list(rgb)[:3]]
    c_star = _surface_chroma_cstar(vals)
    r, g, b = vals[0] / 255.0, vals[1] / 255.0, vals[2] / 255.0
    h, l_val, s_val = colorsys.rgb_to_hls(r, g, b)
    l2 = max(min_l, min(max_l, l_val + dl))
    if c_star < 6.0:
        # Lock chroma strictly: preserve neutral gray/black/white without saturation drift
        s2 = s_val if c_star >= 2.5 else 0.0
    else:
        s2 = max(min_s, min(max_s, s_val + ds))
    rr, gg, bb = colorsys.hls_to_rgb(h, l2, s2)
    return _rgb_to_hex((rr * 255.0, gg * 255.0, bb * 255.0))


def _blend_hex(c1: str, c2: str, w2: float = 0.5) -> str:
    p1 = _parse_hex(c1) or (255, 255, 255)
    p2 = _parse_hex(c2) or (255, 255, 255)
    w1 = 1.0 - w2
    return _hex((p1[0] * w1 + p2[0] * w2, p1[1] * w1 + p2[1] * w2, p1[2] * w1 + p2[2] * w2))


def _adjust_ink_for_contrast_lab(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
    min_cr: float,
    polarity: int,
    theme: ThemePaletteSpec | None = None,
) -> tuple[int, int, int]:
    """Adjust ONLY CIELAB `L*` along `polarity` (`+1` lighter, `-1` darker) preserving
    source hue/chroma `(a*, b*)`; fall back to `theme.measured_light_ink`/`measured_dark_ink`
    only if `min_cr` is unreachable along `polarity`."""
    if _contrast_ratio(fg_rgb, bg_rgb) >= min_cr:
        return fg_rgb

    fg_lab = rgb_to_lab(np.asarray(fg_rgb, dtype=np.float32))
    L0, a0, b0 = float(fg_lab[0]), float(fg_lab[1]), float(fg_lab[2])
    if math.hypot(a0, b0) < 4.5:
        a0, b0 = 0.0, 0.0

    target_L = 99.5 if polarity >= 0 else 2.0
    best_rgb: tuple[int, int, int] | None = None
    for step_i in range(1, 25):
        u = step_i / 24.0
        L_cand = L0 + (target_L - L0) * u
        rgb_arr = lab_to_rgb(np.array([L_cand, a0, b0], dtype=np.float32))
        cand = (int(rgb_arr[0]), int(rgb_arr[1]), int(rgb_arr[2]))
        if _contrast_ratio(cand, bg_rgb) >= min_cr:
            best_rgb = cand
            break

    if best_rgb is not None:
        return best_rgb

    pure_light = (255, 255, 255)
    theme_dark = _parse_hex(theme.measured_dark_ink if theme else '1F2937') or (31, 41, 55)
    pure_dark = theme_dark if _rel_lum(theme_dark) <= 0.08 else (23, 32, 46)
    # A measured light glyph on mid-tone artwork can have legitimate contrast
    # below the target even in pure white. Preserve the source polarity.
    if polarity >= 0:
        return pure_light
    return pure_dark if _rel_lum(pure_dark) < _rel_lum(bg_rgb) else (0, 0, 0)


def _estimate_em(text: str, *, ink_width: bool = False) -> float:
    """Estimate character-width sum in normalized em units (CJK=1.0, narrow ASCII=0.35)."""
    total = 0.0
    for ch in text:
        oc = ord(ch)
        if ink_width and ch in '、，。：；！？（）【】《》':
            # The glyph inks only a part of its full-width advance in OCR.
            total += 0.65
        elif (
            0x4E00 <= oc <= 0x9FFF
            or 0x3000 <= oc <= 0x303F
            or 0xFF00 <= oc <= 0xFFEF
            or 0x2E80 <= oc <= 0x2EFF
            or ch in '≤≥'
        ):
            total += 1.0
        elif ch in '·×÷±≈—–…“”‘’':
            total += 0.65
        elif ch in ' \t\u00a0\u2009':
            total += 0.30
        elif ch in '.,:;\'"!|ilIjtfr/\\-()[]{}1':
            total += 0.36
        elif ch.isupper() or ch.isdigit() or ch in 'MW@#%&+=':
            total += 0.60
        elif ch.isascii():
            total += 0.52
        else:
            total += 0.90
    return max(0.5, total)


def _fit_size_pt(
    lines_txt: list[str],
    line_boxes: list[list[float]],
    is_single_line: bool,
    role: str,
    parent_height: float | None = None,
) -> float:
    """Solve editable PPT font size (pt) from OCR height and width with no 32pt cap."""
    heights = [float(lb[3]) for lb in line_boxes if len(lb) >= 4 and float(lb[3]) > 0]
    lines_txt = [line for text in lines_txt for line in text.splitlines() if line.strip()]
    count = len(lines_txt)
    if heights and count > len(heights):
        rows_per_box = count / len(heights)
        heights = [h / (rows_per_box + 0.22 * (rows_per_box - 1)) for h in heights]
        is_single_line = False
    med_h = float(median(heights)) if heights else 18.0
    h_factor = 0.76 if role in ('main_title', 'badge_symbol', 'pill_label', 'section_tag') else 0.74
    pt_h = med_h * h_factor

    em_list = [_estimate_em(t.strip(), ink_width=is_single_line) for t in lines_txt if t.strip()]
    max_em = max(em_list) if em_list else 1.0
    pt_ws: list[float] = []
    for txt, lb in zip(lines_txt, line_boxes):
        if len(lb) < 4 or float(lb[2]) <= 0:
            continue
        em = _estimate_em(txt.strip(), ink_width=is_single_line)
        if em < 2.5:
            continue
        if not is_single_line and em < 0.42 * max_em:
            continue
        raw_w_pt = float(lb[2]) / (PX_PER_PT * em)
        pt_ws.append(max(pt_h * 0.76, min(pt_h * 1.28, raw_w_pt)))

    if pt_ws:
        med_pw = float(median(pt_ws))
        if is_single_line:
            pt = 0.35 * pt_h + 0.65 * med_pw
            if pt_h * 0.80 <= med_pw <= pt_h * 1.22:
                pt = max(med_pw * 0.97, min(med_pw * 1.03, pt))
        else:
            pt = 0.72 * pt_h + 0.28 * med_pw
    else:
        pt = pt_h
    size = round(max(8.5, min(72.0, pt)), 1)
    if parent_height and count and role != 'main_title':
        size = min(size, max(0.1, math.floor(10 * parent_height / (count * PX_PER_PT * 1.2)) / 10))
    return size


def _strip_bullet_prefix(text: str) -> tuple[str, bool]:
    s = text.strip()
    m = re.match(r'^([•·▪◦●○\-–—\*]+)\s*(.+)$', s)
    if m:
        return m.group(2).strip(), True
    return s, False


def _pick_fonts(fonts_manifest: dict | None) -> tuple[str, str]:
    manifest = fonts_manifest or {}
    families = [r.get('family', '') for r in manifest.get('fonts', []) if r.get('family')]
    ea = next((f for f in ('微软雅黑', 'Microsoft YaHei', '等线', '黑体', 'SimHei') if f in families), None)
    if ea is None:
        ea = next((r['family'] for r in manifest.get('fonts', []) if r.get('cjk')), '微软雅黑')
    latin = next((f for f in ('Microsoft YaHei', '微软雅黑', 'Arial', 'Segoe UI') if f in families), ea)
    return latin, ea


# ---------------------------------------------------------------------------
# 2. Geometry, Chord & Mask Helpers
# ---------------------------------------------------------------------------


def _clip_box(b: Sequence[float], w: int, h: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w - 1)), float(b[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(b[1])))
    bw = max(1.0, float(b[2]))
    bh = max(1.0, float(b[3]))
    x1 = min(float(w), x0 + bw)
    y1 = min(float(h), y0 + bh)
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]


def _inter(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _center_in(inner: Sequence[float], outer: Sequence[float]) -> bool:
    cx = float(inner[0]) + float(inner[2]) * 0.5
    cy = float(inner[1]) + float(inner[3]) * 0.5
    return float(outer[0]) <= cx <= float(outer[0]) + float(outer[2]) and float(outer[1]) <= cy <= float(outer[1]) + float(outer[3])


def _is_locked(locked_fields: dict[str, set[str]] | None, obj_id: str, field: str) -> bool:
    if not locked_fields:
        return False
    return field in (locked_fields.get(obj_id) or set())


def _enforce_square_bbox(box: Sequence[float], w_img: int, h_img: int) -> list[float]:
    x, y, bw, bh = [float(v) for v in box[:4]]
    d = round(min(float(w_img), float(h_img), max(2.0, 0.5 * (bw + bh))), 2)
    cx = x + bw * 0.5
    cy = y + bh * 0.5
    nx = max(0.0, min(float(w_img) - d, cx - d * 0.5))
    ny = max(0.0, min(float(h_img) - d, cy - d * 0.5))
    return [round(nx, 2), round(ny, 2), d, d]


def _header_label_alignment(label: TextBlockSpec, container: NativeShapeSpec) -> str:
    """Center a lone label when its observed margins support centering."""
    left = label.bbox[0] - container.bbox[0]
    right = container.bbox[0] + container.bbox[2] - label.bbox[0] - label.bbox[2]
    tolerance = max(14.0, container.bbox[2] * 0.16)
    if label.align == 'left' and right - left > tolerance:
        return 'left'
    if label.align == 'right' and left - right > tolerance:
        return 'right'
    return 'center'


def _container_usable_chord_x(
    shape: NativeShapeSpec,
    band_y0: float,
    band_y1: float,
    pad_x: float = 8.0,
) -> tuple[float, float]:
    """Compute usable `[x0, x1]` inside `shape` at vertical band `[band_y0, band_y1]`
    respecting exact ellipse chords, parallelogram slants, and homePlate tips."""
    sx, sy, sw, sh = [float(v) for v in shape.bbox[:4]]
    if shape.geometry == 'ellipse':
        cx = sx + 0.5 * sw
        cy = sy + 0.5 * sh
        rx = max(6.0, 0.5 * sw - max(4.0, pad_x * 0.75))
        ry = max(6.0, 0.5 * sh - 3.0)
        # Evaluate worst-case vertical offset across the inner 70% of the text band
        by0_in = band_y0 + min(3.0, 0.15 * max(0.0, band_y1 - band_y0))
        by1_in = band_y1 - min(3.0, 0.15 * max(0.0, band_y1 - band_y0))
        dy_max = min(0.92 * ry, max(abs(by0_in - cy), abs(by1_in - cy)))
        chord_half = rx * math.sqrt(max(0.12, 1.0 - (dy_max / ry) ** 2))
        return round(cx - chord_half, 2), round(cx + chord_half, 2)

    if shape.geometry == 'parallelogram':
        slant = float(shape.adj_px) if shape.adj_px is not None else min(sw * 0.22, sh * 0.42)
        inset = min(sw * 0.28, slant * 0.55 + pad_x * 0.5)
        return round(sx + inset, 2), round(max(sx + inset + 16.0, sx + sw - inset), 2)

    if shape.geometry in ('homePlate', 'chevron'):
        tip = float(shape.adj_px) if shape.adj_px is not None else min(sw, sh) * 0.28
        left_in = pad_x + (tip * 0.45 if shape.geometry == 'chevron' else 0.0)
        right_in = max(pad_x + 4.0, tip * 0.68)
        return round(sx + left_in, 2), round(max(sx + left_in + 16.0, sx + sw - right_in), 2)

    return round(sx + pad_x, 2), round(max(sx + pad_x + 12.0, sx + sw - pad_x), 2)


def _detect_section_tag_slant(source_rgb: np.ndarray, bbox: list[float]) -> float | None:
    """Measure parallelogram slant offset in px using `+16px` outer background ring."""
    geom, adj = measure_slant_adj_px(source_rgb, bbox, is_lab=False)
    if geom == 'parallelogram' and adj is not None:
        return float(adj)
    return None


def _measure_card_corner_radius(source_rgb: np.ndarray, bbox: list[float], src_lab: np.ndarray | None = None) -> float | None:
    """Detect pill/capsule cards whose corner inset exceeds ~24% of min side (polarity-agnostic)."""
    h_img, w_img = source_rgb.shape[:2]
    x0 = max(0, int(round(bbox[0])))
    y0 = max(0, int(round(bbox[1])))
    x1 = min(w_img, int(round(bbox[0] + bbox[2])))
    y1 = min(h_img, int(round(bbox[1] + bbox[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 28 or bh < 24 or bw < bh * 1.4:
        return None
    lab = src_lab if src_lab is not None else rgb_to_lab(source_rgb)
    patch = lab[y0:y1, x0:x1]
    wx0, wy0 = max(0, x0 - 8), max(0, y0 - 8)
    wx1, wy1 = min(w_img, x1 + 8), min(h_img, y1 + 8)
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = False
    win = lab[wy0:wy1, wx0:wx1]
    outer_bg = np.median(win[ring_m], axis=0) if int(ring_m.sum()) >= 12 else np.median(
        np.vstack([patch[:2, :2].reshape(-1, 3), patch[-2:, :2].reshape(-1, 3)]), axis=0
    )
    mid_y0, mid_y1 = max(1, bh // 3), max(2, (2 * bh) // 3)
    mid_x0, mid_x1 = max(1, bw // 3), max(2, (2 * bw) // 3)
    inner_bg = np.median(patch[mid_y0:mid_y1, mid_x0:mid_x1].reshape(-1, 3), axis=0)
    if float(delta_e_cie2000(outer_bg, inner_bg)) < 6.5:
        return None
    half_span = min(bw // 2, bh)
    row_mid = patch[bh // 2, :half_span]
    fg_mid = np.nonzero(delta_e_cie2000(row_mid, outer_bg) >= 6.5)[0]
    if not len(fg_mid):
        return None
    x_edge_mid = int(fg_mid[0])
    top_band = patch[max(1, int(bh * 0.08)):max(2, int(bh * 0.16)), :half_span]
    fg_top = np.nonzero((delta_e_cie2000(top_band, outer_bg) >= 6.5).any(axis=0))[0]
    if not len(fg_top):
        return None
    inset_x = float(fg_top[0]) - float(x_edge_mid)
    if inset_x >= min(bw, bh) * 0.24:
        return round(min(bw, bh) * 0.48, 1)
    return None


def _build_fg_ink_mask(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    bp: NativeSlideBlueprint,
    anchor_pack: CVAnchorPack | None,
    masks: dict[str, np.ndarray] | None,
    ink_masks: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Construct pixel-accurate glyph stroke mask `(H, W)` bool — NEVER full rectangular
    text/emoji/icon bounding boxes."""
    h_img, w_img = src_rgb.shape[:2]
    fg_ink = np.zeros((h_img, w_img), dtype=bool)

    if masks and 'fg_ink_union' in masks and isinstance(masks['fg_ink_union'], np.ndarray):
        if masks['fg_ink_union'].shape == (h_img, w_img):
            fg_ink |= masks['fg_ink_union'].astype(bool)

    if anchor_pack is not None:
        for ln in anchor_pack.ocr_lines:
            if ln.intrinsic_hint or ln.suspect_icon_ocr:
                continue
            for key_cand in (ln.ink_mask_ref, f'ink:{ln.id}', ln.id):
                if not key_cand:
                    continue
                for mdict in (ink_masks, masks):
                    if mdict and key_cand in mdict and isinstance(mdict[key_cand], np.ndarray) and mdict[key_cand].shape == (h_img, w_img):
                        fg_ink |= mdict[key_cand].astype(bool)
                        break

    elif ink_masks:
        for k, arr in ink_masks.items():
            if isinstance(arr, np.ndarray) and arr.shape == (h_img, w_img) and (k.startswith('ink:') or k.startswith('l')):
                fg_ink |= arr.astype(bool)

    # Supplement stroke-only segmentation for explicit_text blocks lacking precomputed OCR ink masks
    for tb in bp.text_blocks:
        if getattr(tb, 'intrinsic', False):
            continue
        x0 = max(0, int(round(tb.bbox[0])))
        y0 = max(0, int(round(tb.bbox[1])))
        x1 = min(w_img, int(round(tb.bbox[0] + tb.bbox[2])))
        y1 = min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        if int(fg_ink[y0:y1, x0:x1].sum()) >= 6:
            continue
        sub = src_lab[y0:y1, x0:x1]
        ty0, ty1 = max(0, y0 - 2), max(1, min(h_img, y0 + 1))
        by0, by1 = max(0, min(h_img - 1, y1 - 1)), min(h_img, y1 + 2)
        bdr = np.concatenate([src_lab[ty0:ty1, x0:x1].reshape(-1, 3), src_lab[by0:by1, x0:x1].reshape(-1, 3)], axis=0)
        bg_l = np.median(bdr, axis=0)
        de = delta_e_cie2000(sub, bg_l)
        stroke_m = de >= 10.0
        frac = float(stroke_m.mean())
        # Only accept sparse glyph strokes (never mask solid underlying badges/bars)
        if 0.005 <= frac <= 0.52:
            fg_ink[y0:y1, x0:x1] |= stroke_m

    # Light 1px AA dilation around thin strokes
    if fg_ink.any():
        fg_ink = cv2.dilate(fg_ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    return fg_ink


def _augment_shape_local_excl(
    src_lab_crop: np.ndarray,
    base_excl_crop: np.ndarray,
    interior_mask: np.ndarray,
    shape_bbox: Sequence[float],
    icons: list[VisualAssetSpec],
    media_boxes: list[list[float]],
) -> np.ndarray:
    """Exclude icon foreground strokes and nested opaque photos/UI inside `shape_bbox`
    WITHOUT rectangular bbox blinding."""
    bh, bw = src_lab_crop.shape[:2]
    sx0, sy0, sw, sh = [float(v) for v in shape_bbox[:4]]
    excl = base_excl_crop.copy()

    # Mask strictly smaller nested opaque photos/embedded_ui inside large cards
    s_area = max(1.0, sw * sh)
    for mb in media_boxes:
        m_area = mb[2] * mb[3]
        if m_area < 0.72 * s_area and _inter(shape_bbox, mb) > 0.0:
            mx0 = max(0, int(round(mb[0] - sx0)) - 2)
            my0 = max(0, int(round(mb[1] - sy0)) - 2)
            mx1 = min(bw, int(round(mb[0] + mb[2] - sx0)) + 2)
            my1 = min(bh, int(round(mb[1] + mb[3] - sy0)) + 2)
            if mx1 > mx0 and my1 > my0:
                excl[my0:my1, mx0:mx1] = True

    if not icons:
        return excl

    # Estimate container's own outer-ring surface Lab (resisting central icon strokes)
    gy, gx = np.mgrid[0:bh, 0:bw]
    cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
    rad = max(1.0, min(bw, bh) * 0.5)
    r_dist = np.hypot(gx - cx_l, gy - cy_l)
    outer_surf_m = interior_mask & (~excl) & (r_dist >= rad * 0.52)
    if int(outer_surf_m.sum()) < 12:
        outer_surf_m = interior_mask & (~excl)
    if int(outer_surf_m.sum()) < 8:
        return excl
    surf_ref_lab = np.median(src_lab_crop[outer_surf_m], axis=0)

    for ic in icons:
        if _inter(shape_bbox, ic.bbox) <= 0.0:
            continue
        ix0 = max(0, int(round(ic.bbox[0] - sx0)) - 1)
        iy0 = max(0, int(round(ic.bbox[1] - sy0)) - 1)
        ix1 = min(bw, int(round(ic.bbox[0] + ic.bbox[2] - sx0)) + 1)
        iy1 = min(bh, int(round(ic.bbox[1] + ic.bbox[3] - sy0)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        ic_sub = src_lab_crop[iy0:iy1, ix0:ix1]
        ic_strokes = delta_e_cie2000(ic_sub, surf_ref_lab) >= 11.5
        if float(ic_strokes.mean()) <= 0.78:
            ic_strokes = cv2.dilate(ic_strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            excl[iy0:iy1, ix0:ix1] |= ic_strokes

    return excl


# ---------------------------------------------------------------------------
# 3. Polarity-Agnostic Surface Tone, Style Sampling & Analytic Error Gate
# ---------------------------------------------------------------------------


def _measure_container_tone(
    source_rgb: np.ndarray,
    bbox: Sequence[float],
    fg_excl: np.ndarray | None = None,
    *,
    is_ellipse: bool = False,
    src_lab: np.ndarray | None = None,
) -> tuple[str, np.ndarray]:
    """Polarity-agnostic container surface measurement in sRGB & CIELAB.
    Never expands thin bars into exterior sky and never drops dark pixels on bright charts."""
    h_img, w_img = source_rgb.shape[:2]
    x0 = max(0, int(round(float(bbox[0]))))
    y0 = max(0, int(round(float(bbox[1]))))
    x1 = min(w_img, max(x0 + 1, int(round(float(bbox[0]) + float(bbox[2])))))
    y1 = min(h_img, max(y0 + 1, int(round(float(bbox[1]) + float(bbox[3])))))
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    lab_full = src_lab if src_lab is not None else rgb_to_lab(source_rgb)

    if min(bw, bh) <= 20:
        # Sample strictly INSIDE [x0:x1, y0:y1], using exterior ring ONLY as contrast reference
        sub_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32)
        sub_lab = lab_full[y0:y1, x0:x1]
        excl_b = fg_excl[y0:y1, x0:x1] if fg_excl is not None else np.zeros((bh, bw), dtype=bool)
        unmasked_m = ~excl_b
        pts_rgb = sub_rgb[unmasked_m] if int(unmasked_m.sum()) >= max(6, int(0.25 * bw * bh)) else sub_rgb.reshape(-1, 3)
        pts_lab = sub_lab[unmasked_m] if int(unmasked_m.sum()) >= max(6, int(0.25 * bw * bh)) else sub_lab.reshape(-1, 3)

        wx0, wy0 = max(0, x0 - 8), max(0, y0 - 8)
        wx1, wy1 = min(w_img, x1 + 8), min(h_img, y1 + 8)
        ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
        ring_m[max(0, y0 - wy0 - 1):min(wy1 - wy0, y1 - wy0 + 1), max(0, x0 - wx0 - 1):min(wx1 - wx0, x1 - wx0 + 1)] = False
        win_lab = lab_full[wy0:wy1, wx0:wx1]
        if int(ring_m.sum()) >= 8 and len(pts_lab) >= 4:
            ext_lab = np.median(win_lab[ring_m], axis=0)
            de_ext = delta_e_cie2000(pts_lab, ext_lab)
            if float(de_ext.max()) >= 5.0:
                core_m = de_ext >= np.percentile(de_ext, 50)
                if int(core_m.sum()) >= 3:
                    pts_rgb = pts_rgb[core_m]
                    pts_lab = pts_lab[core_m]

        med_rgb_b = np.median(pts_rgb, axis=0) if len(pts_rgb) else np.array([128.0, 128.0, 128.0], dtype=np.float32)
        med_lab_b = np.median(pts_lab, axis=0) if len(pts_lab) else rgb_to_lab(med_rgb_b)
        L_b = float(med_lab_b[0])
        C_b = float(lab_chroma(med_lab_b))
        if L_b < 58.0 or (C_b >= 34.0 and L_b < 78.0):
            return 'dark', med_rgb_b
        if L_b >= 80.0 and C_b < 24.0:
            return 'pale', med_rgb_b
        return 'mid', med_rgb_b

    patch = source_rgb[y0:y1, x0:x1].astype(np.float32)
    patch_lab = lab_full[y0:y1, x0:x1]
    excl = fg_excl[y0:y1, x0:x1] if fg_excl is not None else np.zeros((bh, bw), dtype=bool)

    if is_ellipse:
        gy, gx = np.mgrid[0:bh, 0:bw]
        cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
        rad = max(1.0, min(bw, bh) * 0.5)
        r_dist = np.hypot(gx - cx_l, gy - cy_l)
        interior = r_dist <= (rad * 0.80)
        clean_int = interior & (~excl) & (r_dist >= rad * 0.32)
        if int(clean_int.sum()) < 20:
            clean_int = interior & (~excl)
        if int(clean_int.sum()) < 16:
            clean_int = interior & (r_dist >= rad * 0.45)
        if int(clean_int.sum()) < 8:
            clean_int = interior
    else:
        pad = min(4, max(1, min(bw, bh) // 6))
        interior = np.zeros((bh, bw), dtype=bool)
        interior[pad:max(pad + 1, bh - pad), pad:max(pad + 1, bw - pad)] = True
        clean_int = interior & (~excl)
        if int(clean_int.sum()) < 16:
            clean_int = interior

    pts = patch[clean_int]
    pts_l = patch_lab[clean_int]
    if len(pts) == 0:
        med_all = np.median(patch.reshape(-1, 3), axis=0)
        return ('dark' if _rel_lum(med_all) < 0.35 else 'pale'), med_all

    med_rgb = np.median(pts, axis=0)
    med_lab = np.median(pts_l, axis=0)
    L_val = float(med_lab[0])
    C_val = float(lab_chroma(med_lab))
    if L_val < 58.0 or (C_val >= 34.0 and L_val < 78.0):
        return 'dark', med_rgb
    if L_val >= 80.0 and C_val < 24.0:
        return 'pale', med_rgb
    return 'mid', med_rgb


def _render_analytic_style_patch(
    bw: int,
    bh: int,
    style: dict,
    backdrop_rgb: np.ndarray,
) -> np.ndarray:
    """Synthesize `(bh, bw, 3)` float32 RGB surface predicted by `style` over `backdrop_rgb`."""
    fg = style.get('fill_gradient')
    if fg and fg.get('stops') and len(fg['stops']) >= 2:
        ang = float(fg.get('angle_deg', 90.0)) % 360.0
        gy, gx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        if abs(ang - 90.0) <= 1e-2:
            u = gy / max(1.0, float(bh - 1))
        elif abs(ang) <= 1e-2 or abs(ang - 360.0) <= 1e-2:
            u = gx / max(1.0, float(bw - 1))
        else:
            rad = math.radians(ang)
            proj = (gx - 0.5 * (bw - 1)) * math.cos(rad) + (gy - 0.5 * (bh - 1)) * math.sin(rad)
            p_min, p_max = float(proj.min()), float(proj.max())
            u = (proj - p_min) / max(1e-5, p_max - p_min)
        u = np.clip(u, 0.0, 1.0)
        stops = fg['stops']
        s0, s1 = stops[0], stops[-1]
        c0 = np.asarray(_parse_hex(s0.get('color')) or (255, 255, 255), dtype=np.float32)
        c1 = np.asarray(_parse_hex(s1.get('color')) or (255, 255, 255), dtype=np.float32)
        op0 = float(s0.get('opacity', style.get('fill_opacity', 1.0)))
        op1 = float(s1.get('opacity', style.get('fill_opacity', 1.0)))
        col_u = c0[None, None, :] * (1.0 - u[..., None]) + c1[None, None, :] * u[..., None]
        op_u = op0 * (1.0 - u[..., None]) + op1 * u[..., None]
        return np.broadcast_to(col_u * op_u + backdrop_rgb * (1.0 - op_u), (bh, bw, 3)).astype(np.float32).copy()

    fill_rgb = np.asarray(_parse_hex(style.get('fill')) or (255, 255, 255), dtype=np.float32)
    op = float(style.get('fill_opacity', 1.0))
    return np.broadcast_to(fill_rgb[None, None, :] * op + backdrop_rgb * (1.0 - op), (bh, bw, 3)).astype(np.float32).copy()


# Normalized exterior step responses measured at 96 dpi with PowerPoint 16,
# 1280x720 export, black shadow at 16% opacity on white. Negative distances
# use the complementary half of the kernel.
_OFFICE_SHADOW_KERNEL = {
    0: [],
    4: [0.3431, 0.1225, 0.0245],
    8: [0.4167, 0.2941, 0.1716, 0.098, 0.049, 0.0245],
    12: [0.4412, 0.3431, 0.2696, 0.1961, 0.1225, 0.0735, 0.049, 0.0245, 0.0245],
    16: [0.4657, 0.3922, 0.3186, 0.2451, 0.1961, 0.1471, 0.1225, 0.0735, 0.049, 0.0245, 0.0245, 0.0245],
    20: [
        0.4657,
        0.4167,
        0.3431,
        0.2941,
        0.2451,
        0.1961,
        0.1716,
        0.1225,
        0.098,
        0.0735,
        0.049,
        0.049,
        0.0245,
        0.0245,
    ],
    24: [
        0.4657,
        0.4167,
        0.3676,
        0.3431,
        0.2941,
        0.2451,
        0.2206,
        0.1716,
        0.1471,
        0.1225,
        0.098,
        0.0735,
        0.049,
        0.049,
        0.0245,
        0.0245,
        0.0245,
    ],
}


def _edge_strips(rgb, excluded, shape, depths):
    """Sample parallel normals; each row is an independent tangent position."""
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    for side in ('top', 'bottom', 'left', 'right'):
        horizontal = side in ('top', 'bottom')
        length = w if horizontal else h
        inset = max(3, int(length * 0.2), int(shape.corner_radius_px or 0) + 2)
        along = np.arange(inset, length - inset)[:, None]
        if len(along) < 6:
            continue
        if horizontal:
            xx = x + along
            yy = y - depths - 1 if side == 'top' else y + h + depths
        else:
            yy = y + along
            xx = x - depths - 1 if side == 'left' else x + w + depths
        yy, xx = np.broadcast_arrays(yy, xx)
        if xx.min() < 0 or yy.min() < 0 or xx.max() >= rgb.shape[1] or yy.max() >= rgb.shape[0]:
            continue
        valid = ~excluded[yy, xx].any(axis=1)
        if valid.sum() >= 6:
            yield side, rgb[yy[valid], xx[valid]].astype(float)


def _ridge_outline(rgb, excluded, shape):
    votes = {}
    depths = np.arange(-7, 7)
    for side, strip in _edge_strips(rgb, excluded, shape, depths):
        train = np.median(strip[::2], axis=0)
        held = np.median(strip[1::2], axis=0)
        noise = np.median(np.abs(strip[:, :2] - train[:2])) + 0.05
        best = None
        for start in range(3, 10):
            for width in (1, 2):
                end = start + width
                # Extrapolate the outer slow trend through the candidate band.
                inner = np.median(train[:start], axis=0)
                outer = train[end] + (train[end] - train[end + 1]) * (width + 1) / 2
                peak = train[start:end].mean(axis=0)
                # Both immediate neighbors must return to their fitted side of the step.
                if np.linalg.norm(train[start - 1] - inner) > max(2.0, 3 * noise) or np.linalg.norm(
                    train[end] - outer
                ) > max(2.0, 3 * noise):
                    continue
                if np.dot(peak - inner, peak - outer) <= 0:
                    continue
                contrast = min(float(delta_e_rgb(peak, inner)), float(delta_e_rgb(peak, outer)))
                if contrast < max(1.0, 3 * np.median(np.abs(np.diff(rgb_to_lab(train[:3]), axis=0)))):
                    continue
                baseline = np.minimum(
                    abs(held[start:end] - inner).mean(axis=1), abs(held[start:end] - outer).mean(axis=1)
                ).mean()
                improvement = baseline - abs(held[start:end] - peak).mean()
                if (
                    improvement > noise
                    and improvement >= 0.2 * baseline
                    and (best is None or improvement * width > best[0])
                ):
                    best = improvement * width, width, peak
        if best:
            votes[side] = best
    if len(votes) < 2:
        return None
    for a, b in [('top', 'bottom'), ('left', 'right')]:
        if (
            a in votes
            and b in votes
            and (votes[a][1] != votes[b][1] or delta_e_rgb(votes[a][2], votes[b][2]) > 3.5)
        ):
            return None
    colors = [v[2] for v in votes.values()]
    return {
        'color': _hex(np.median(colors, axis=0)),
        'width_pt': 0.75 * float(np.median([v[1] for v in votes.values()])),
    }


def _card_decoration(rgb, shape, excluded, style):
    """Return source-owned decor pixels in a tight ROI and a safe rendering choice."""
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    height, width = rgb.shape[:2]
    x0, y0 = max(0, x - 52), max(0, y - 52)
    x1, y1 = min(width, x + w + 52), min(height, y + h + 52)
    if x0 >= x1 or y0 >= y1:
        return {}
    yy, xx = np.mgrid[y0:y1, x0:x1]
    core = (xx >= x) & (xx < x + w) & (yy >= y) & (yy < y + h)
    if shape.geometry == 'roundRect' and shape.corner_radius_px:
        radius = min(shape.corner_radius_px, w / 2, h / 2)
        core &= (
            np.hypot(
                np.maximum(0, abs(xx + 0.5 - x - w / 2) - w / 2 + radius),
                np.maximum(0, abs(yy + 0.5 - y - h / 2) - h / 2 + radius),
            )
            <= radius
        )
    crop = rgb[y0:y1, x0:x1]
    blocked = excluded[y0:y1, x0:x1]
    support = np.zeros_like(core)
    record = {}
    if style.get('line'):
        rim = core & ~(cv2.erode(core.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)) & ~blocked
        color = _parse_hex(style['line'].get('color'))
        if color and rim.any():
            support[rim] = delta_e_rgb(crop[rim], color) <= 3.5
    # Outward distances include a far band beyond twice the largest fitted blur.
    profiles = {}
    backgrounds = {}
    dark_evidence = False
    # Estimate each normal against its own far band. A gradual change along the
    # card edge is part of the background and does not invalidate that normal.
    for distance in (52, 36, 28, 20, 16, 12):
        for side, strip in _edge_strips(rgb, excluded, shape, np.arange(distance)):
            if side in profiles:
                continue
            far = np.median(strip[:, -4:], axis=1)
            profile = np.median(strip - far[:, None, :], axis=0)
            if np.percentile(abs(profile[-4:]), 95) > 3 or profile.mean() > 1:
                continue
            # Ignore normals which pass the clean backing and run into a second edge.
            level = profile.mean(axis=1)
            if np.max(level[3:]) - level[-1] > 3 or np.any(level[8:] < level[:4].min() - 2):
                continue
            backgrounds[side] = np.median(far, axis=0)
            profiles[side] = profile
            dark_evidence |= np.square(profile[1:]).sum() >= 4 and profile[1:8].mean() < -1.0
    if len(profiles) >= 2:
        baseline = np.stack(list(backgrounds.values())).mean(axis=0)
        # Two independent long normals suffice when a page edge or neighbor
        # truncates a third. A short direction must not cap every blur candidate.
        usable_depth = sorted((len(profile) for profile in profiles.values()), reverse=True)[1]
        fit_sides = list(profiles)
        depth = min(32, min(len(profiles[side]) for side in fit_sides) - 4)
        observed = np.stack([profiles[side][:depth] for side in fit_sides])
        best = None
        # A measured edge can be one pixel inside the actual outline. The solid
        # outline is not a sample of the exterior shadow response.
        use = np.ones((*observed.shape[:2], 1), bool)
        use[:, 0, 0] = observed[:, 0].mean(axis=1) <= observed[:, 1].mean(axis=1) + 1
        energy = np.square(observed * use).sum()
        if energy >= 4 and np.max(abs(observed)) >= 1:
            for blur, half in _OFFICE_SHADOW_KERNEL.items():
                if usable_depth <= 2 * blur:
                    continue
                right = np.pad(half, (0, 64 - len(half)))
                kernel = np.r_[1 - right[::-1], right]
                for dx in (-3, 0, 3):
                    for dy in (0, 1, 2, 3, 4, 6):
                        shifts = {'top': -dy, 'bottom': dy, 'left': -dx, 'right': dx}
                        for alignment in (-1, 0, 1):
                            weights = np.array([kernel[64 + np.arange(depth) - shifts[side] - alignment] for side in fit_sides])[
                                :, :, None
                            ]
                            weights = weights * use
                            norm = np.square(weights).sum()
                            if norm <= 0:
                                continue
                            delta = (weights * observed).sum(axis=(0, 1)) / norm
                            error = np.square((observed - weights * delta) * use).sum()
                            if best is None or error < best[0]:
                                best = error, blur, dx, dy, alignment, delta
        if best is not None:
            err, blur, dx, dy, alignment, delta = best
            opacity = float(
                max(np.max(-delta / np.maximum(baseline, 1)), 0.02)
            )
            color = np.clip(baseline + delta / opacity, 0, 255)
            neutral = np.ptp(delta) <= max(4.0, abs(delta).max() * 0.3)
            # Alpha/color are underdetermined: a mildly tinted darkening can be
            # represented by a pale, higher-alpha shadow with identical RGB delta.
            # Do not use this ambiguity to explain any brightening channel.
            if not neutral and float(delta.max()) <= 0:
                for candidate_opacity in (0.15, 0.25, 0.4, 0.65):
                    if float(lab_chroma(rgb_to_lab(color))) <= 35.0:
                        break
                    if candidate_opacity > opacity:
                        opacity = candidate_opacity
                        color = np.clip(baseline + delta / opacity, 0, 255)
            shifts = {'top': -dy, 'bottom': dy, 'left': -dx, 'right': dx}
            half = np.pad(_OFFICE_SHADOW_KERNEL[blur], (0, 64 - len(_OFFICE_SHADOW_KERNEL[blur])))
            kernel = np.r_[1 - half[::-1], half]
            prediction = np.stack(
                [
                    backgrounds[side] + kernel[64 + np.arange(depth) - shifts[side] - alignment, None] * delta
                    for side in fit_sides
                ]
            )
            actual = np.stack([backgrounds[side] + profiles[side][:depth] for side in fit_sides])
            de95 = np.percentile(delta_e_rgb(prediction.clip(0, 255), actual)[use[:, :, 0]], 95)
            fitted_samples = observed[use[:, :, 0]]
            mild_tint = fitted_samples.max() <= 4 and np.ptp(fitted_samples, axis=1).max() <= 24
            if (dark_evidence and (neutral or mild_tint) and delta.mean() < 0
                    and float(delta.max()) <= 3.0 and opacity <= 0.65
                    and (neutral or float(lab_chroma(rgb_to_lab(color))) <= 35.0)
                    and err <= 0.75 * energy and de95 <= 3.5):
                record['fitted_shadow'] = True
                style['shadow'] = {
                    'color': _hex(color),
                    'opacity': min(1.0, opacity),
                    'blur_px': blur,
                    'offset_x_px': dx,
                    'offset_y_px': dy,
                }
                dist = np.hypot(
                    np.maximum.reduce([x + dx - xx, xx - (x + w - 1 + dx), np.zeros_like(xx)]),
                    np.maximum.reduce([y + dy - yy, yy - (y + h - 1 + dy), np.zeros_like(yy)]),
                )
                support |= (
                    ~core
                    & ~blocked
                    & (dist <= max(1, len(_OFFICE_SHADOW_KERNEL[blur])))
                    & (np.abs(crop - baseline).max(axis=2) >= 1)
                )
            elif (
                not neutral
                and (shape.geometry == 'rect' or (shape.geometry == 'roundRect' and shape.corner_radius_px))
                and len(profiles) == 4
                and np.ptp(list(backgrounds.values()), axis=0).max() <= 2
            ):
                # Require a single connected, narrow glow against a uniform backing.
                outside = ~core & (abs(crop - baseline).max(axis=2) > 2)
                count, labels = cv2.connectedComponents((outside | core).astype(np.uint8))
                connected = labels == labels[core][0] if core.any() else core
                flat = style.get('fill') and style.get('fill') != 'none' and not style.get('fill_gradient')
                if flat and (core & ~blocked).any():
                    # Only registered ink and overlays can be discarded inside a
                    # solid card. Preserve an ambiguous interior as a native gap.
                    flat = np.percentile(delta_e_rgb(crop[core & ~blocked], _parse_hex(style['fill'])), 95) <= 3.5
                if (
                    flat
                    and count == 2
                    and outside.any()
                    and not (blocked & outside).any()
                    and not (outside[[0, -1]].any() or outside[:, [0, -1]].any())
                ):
                    # Solve the minimum valid matte against the known background.
                    diff = crop.astype(float) - baseline
                    alpha = (
                        np.maximum(-diff / np.maximum(baseline, 1), diff / np.maximum(255 - baseline, 1))
                        .max(axis=2)
                        .clip(0, 1)
                    )
                    rgba = np.zeros((*core.shape, 4), np.uint8)
                    rgba[:, :, :3] = np.clip(
                        baseline + diff / np.maximum(alpha[:, :, None], 1 / 255), 0, 255
                    ).round()
                    rgba[:, :, 3] = np.where(outside, (alpha * 255).round(), 0)
                    rgba[core] = [*_parse_hex(style['fill']), 255]
                    by, bx = np.where(core | outside)
                    cut = rgba[by.min() : by.max() + 1, bx.min() : bx.max() + 1].copy()
                    a = cut[:, :, 3]
                    if (
                        min(a.shape) >= 14
                        and np.mean(a < 8) < 0.88
                        and (a >= 200).sum() / max(1, (a > 0).sum()) >= 0.35
                    ):
                        support |= outside & connected
                        record.update(
                            card_rgba=cut,
                            card_bbox=[int(x0 + bx.min()), int(y0 + by.min()), cut.shape[1], cut.shape[0]],
                        )
    if (shape.has_shadow or dark_evidence) and 'card_rgba' not in record and not record.get('fitted_shadow'):
        record['diagnostic'] = 'unfitted_shadow_gap'
    by, bx = np.where(support)
    if len(by):
        roi = (int(x0 + bx.min()), int(y0 + by.min()), int(bx.max() - bx.min() + 1), int(by.max() - by.min() + 1))
        mask = support[by.min() : by.max() + 1, bx.min() : bx.max() + 1].copy()
    else:
        roi = (x0, y0, 0, 0)
        mask = np.empty((0, 0), bool)
    record.update(
        roi_bbox=roi, local_bool_mask=mask, digest=hashlib.sha256(str(roi).encode() + mask.tobytes()).hexdigest()
    )
    return record


def measure_decoration(rgb, shape, blueprint, ink, style, previous=None, locks=None):
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    x0, y0 = max(0, x - 52), max(0, y - 52)
    x1, y1 = min(rgb.shape[1], x + w + 52), min(rgb.shape[0], y + h + 52)
    excluded = ink.copy()
    for peer in [*blueprint.shapes, *blueprint.visual_assets]:
        if peer.id == shape.id or _inter(shape.bbox, peer.bbox) >= 0.95 * shape.bbox[2] * shape.bbox[3]:
            continue
        px, py, pw, ph = [int(round(v)) for v in peer.bbox]
        excluded[max(0, py - 4) : max(0, py + ph + 4), max(0, px - 4) : max(0, px + pw + 4)] = True
    crop = np.s_[y0:y1, x0:x1]
    signature = hashlib.sha256(rgb[crop].tobytes() + excluded[crop].tobytes())
    crossing_headers = [
        header
        for header in blueprint.shapes
        if (header.fill_mode == 'none' or header.fill_opacity < 0.9) and crossing_frames(header, [shape])
    ]

    signature.update(
        repr(
            (
                shape.bbox,
                shape.geometry,
                shape.role,
                shape.stroke_color,
                shape.stroke_width_pt,
                [(header.id, header.bbox) for header in crossing_headers],
                shape.has_shadow,
                shape.corner_radius_px,
                style.get('fill'),
                style.get('fill_gradient'),
            )
        ).encode()
    )
    fingerprint = signature.hexdigest()
    if previous and previous.get('fingerprint') == fingerprint:
        for field in ('line', 'shadow'):
            style.pop(field, None)
            if previous.get(field):
                style[field] = copy.deepcopy(previous[field])
        reused = copy.deepcopy(previous)
        reused['locks'] = sorted((locks or {}).get(shape.id, ()))
        return reused

    def suppress_unsupported_cut():
        line = style.get('line') or {}
        colour = _parse_hex(line.get('color'))
        if not crossing_headers or not colour or shape.stroke_color:
            return
        for header in crossing_headers:
            hx, hy, hw, hh = map(round, header.bbox)
            probes = []
            if hy + 3 <= y <= hy + hh - 3:
                probes.append(rgb[max(0, y - 1) : y + 2, max(0, hx + 3, x) : min(hx + hw - 3, x + w)])
            for edge in (x, x + w):
                if hx + 3 <= edge <= hx + hw - 3:
                    probes.append(rgb[max(0, hy + 3, y) : min(hy + hh - 3, y + h), max(0, edge - 1) : edge + 2])
            if any(band.size for band in probes) and not any(
                band.size and (delta_e_rgb(band, colour) <= 4).mean() >= 0.15 for band in probes
            ):
                style.pop('line', None)
                break

    record = {}
    if shape.role in ('card', 'subcard'):
        if min(w, h) >= 18 and not shape.stroke_color:
            style.pop('line', None)
            line = _ridge_outline(rgb, excluded, shape)
            if line:
                style['line'] = line
        suppress_unsupported_cut()
        record = _card_decoration(rgb, shape, excluded, style)
    else:
        suppress_unsupported_cut()
    if shape.role not in ('card', 'subcard') and style.get('line') and w > 0 and h > 0:
        left, top = max(0, x), max(0, y)
        right, bottom = min(rgb.shape[1], x + w), min(rgb.shape[0], y + h)
        line_color = _parse_hex(style['line'].get('color'))
        if line_color and right > left and bottom > top:
            roi = (left, top, right - left, bottom - top)
            local = np.s_[top:bottom, left:right]
            mask = (~excluded[local]) & (delta_e_rgb(rgb[local], line_color) <= 3.5)
            if shape.geometry != 'line' and min(w, h) > 4:
                mask[2:-2, 2:-2] = False
            record.update(
                roi_bbox=roi,
                local_bool_mask=mask,
                digest=hashlib.sha256(str(roi).encode() + mask.tobytes()).hexdigest(),
            )
    if 'roi_bbox' not in record:
        record.update(
            roi_bbox=(x0, y0, 0, 0),
            local_bool_mask=np.empty((0, 0), bool),
            digest=hashlib.sha256(str((x0, y0, 0, 0)).encode()).hexdigest(),
        )
    record.update(
        id=shape.id,
        fingerprint=fingerprint,
        source_roi_sha256=hashlib.sha256(rgb[crop].tobytes()).hexdigest(),
        fill=style.get('fill'),
        fill_gradient=copy.deepcopy(style.get('fill_gradient')),
        measurement_bbox=list(shape.bbox),
        geometry=shape.geometry,
        confidence='source_supported' if record['local_bool_mask'].any() else 'no_decoration_support',
        locks=sorted((locks or {}).get(shape.id, ())),
        line=style.get('line'),
        shadow=style.get('shadow'),
    )
    return record


def _sample_shape_style(
    source_rgb: np.ndarray,
    shape: NativeShapeSpec,
    fg_exclusion: np.ndarray,
    *,
    sample_bbox: Sequence[float] | None = None,
    src_lab: np.ndarray | None = None,
    icons: list[VisualAssetSpec] | None = None,
    media_boxes: list[list[float]] | None = None,
    measure_outline: bool = True,
    locked_fields: dict[str, set[str]] | None = None,
) -> tuple[dict, dict | None]:
    """Polarity-agnostic CIELAB fill, gradient, opacity, stroke, and shadow sampler.
    Zero light-surface lightness clamps (`#01264E` stays `#01264E`); `ds = 0` when `C* < 6.0`.
    Returns `(style_dict, recon_suspect_entry_or_None)`."""
    h_img, w_img = source_rgb.shape[:2]
    sbox = sample_bbox if sample_bbox is not None else shape.bbox
    x0 = max(0, int(round(float(sbox[0]))))
    y0 = max(0, int(round(float(sbox[1]))))
    x1 = min(w_img, max(x0 + 1, int(round(float(sbox[0]) + float(sbox[2])))))
    y1 = min(h_img, max(y0 + 1, int(round(float(sbox[1]) + float(sbox[3])))))
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    lab_full = src_lab if src_lab is not None else rgb_to_lab(source_rgb)
    patch = source_rgb[y0:y1, x0:x1]
    patch_lab = lab_full[y0:y1, x0:x1]

    if shape.geometry == 'line' or shape.role == 'divider_line':
        if _is_locked(locked_fields, shape.id, 'stroke_color') and shape.stroke_color:
            lcol = shape.stroke_color.upper()
        else:
            wx0, wy0 = max(0, x0 - 6), max(0, y0 - 6)
            wx1, wy1 = min(w_img, x1 + 6), min(h_img, y1 + 6)
            ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
            ring_m[max(0, y0 - wy0):min(wy1 - wy0, y1 - wy0), max(0, x0 - wx0):min(wx1 - wx0, x1 - wx0)] = False
            win_lab = lab_full[wy0:wy1, wx0:wx1]
            pts_line = patch.reshape(-1, 3).astype(np.float32)
            if int(ring_m.sum()) >= 8 and len(pts_line) >= 4:
                ext_l = np.median(win_lab[ring_m], axis=0)
                de_l = delta_e_cie2000(patch_lab.reshape(-1, 3), ext_l)
                if float(de_l.max()) >= 5.0:
                    pts_line = pts_line[de_l >= np.percentile(de_l, 55)]
            med_col = _hex(np.median(pts_line, axis=0))
            lcol = shape.stroke_color.upper() if shape.stroke_color else med_col
        line_spec: dict = {'color': lcol, 'width_pt': max(1.0, float(shape.stroke_width_pt or 1.5))}
        if getattr(shape, 'stroke_dash', 'solid') in ('dash', 'dot'):
            line_spec['dash'] = shape.stroke_dash
        return {'fill': 'none', 'line': line_spec}, None

    if shape.fill_mode == 'none':
        line = (
            {'color': shape.stroke_color, 'width_pt': shape.stroke_width_pt or 1.0}
            if shape.stroke_color
            else _ridge_outline(source_rgb, fg_exclusion, shape)
        )
        return {'fill': 'none', **({'line': line} if line else {})}, None

    # Estimate radius & adj defaults synchronized with scripts/ir.mjs & scripts/pptx_xml.py
    lw_cur, lh_cur = max(1.0, float(shape.bbox[2])), max(1.0, float(shape.bbox[3]))
    r_px = shape.corner_radius_px
    adj_px = shape.adj_px
    if shape.geometry == 'roundRect':
        if r_px is None:
            if shape.role in ('header_pill', 'banner'):
                r_px = min(lw_cur, lh_cur) * 0.45
            elif shape.role == 'dropdown_box':
                r_px = min(10.0, min(lw_cur, lh_cur) * 0.24)
            elif shape.role == 'subcard' and max(lw_cur, lh_cur) <= 138.0:
                r_px = 16.0
            elif shape.role in ('section_tag', 'accent_bar'):
                r_px = min(10.0, min(lw_cur, lh_cur) * 0.45)
            else:
                r_px = min(18.0, min(lw_cur, lh_cur) * 0.14)
        r_px = round(min(float(r_px), min(lw_cur, lh_cur) / 2.0), 1)
    else:
        r_px = None

    if adj_px is None:
        if shape.geometry == 'homePlate':
            adj_px = round(min(lw_cur, lh_cur) * 0.28, 1)
        elif shape.geometry == 'round2DiagRect':
            adj_px = round(min(lw_cur, lh_cur) * 0.38, 1)
        elif shape.geometry == 'round2SameRect':
            base_r = shape.corner_radius_px if shape.corner_radius_px is not None else min(24.0, min(lw_cur, lh_cur) * 0.22)
            adj_px = round(min(min(lw_cur, lh_cur) * 0.48, float(base_r)), 1)
        elif shape.geometry == 'parallelogram':
            adj_px = round(min(lw_cur * 0.25, lh_cur * 0.45), 1)

    # Exterior backdrop estimate around shape
    wx0, wy0 = max(0, x0 - 10), max(0, y0 - 10)
    wx1, wy1 = min(w_img, x1 + 10), min(h_img, y1 + 10)
    ring_m = np.ones((wy1 - wy0, wx1 - wx0), dtype=bool)
    ring_m[max(0, y0 - wy0 - 1):min(wy1 - wy0, y1 - wy0 + 1), max(0, x0 - wx0 - 1):min(wx1 - wx0, x1 - wx0 + 1)] = False
    if fg_exclusion is not None:
        ring_m &= ~fg_exclusion[wy0:wy1, wx0:wx1]
    win_rgb = source_rgb[wy0:wy1, wx0:wx1].astype(np.float32)
    win_lab = lab_full[wy0:wy1, wx0:wx1]
    ext_rgb = np.median(win_rgb[ring_m], axis=0) if int(ring_m.sum()) >= 8 else np.median(win_rgb.reshape(-1, 3), axis=0)
    ext_lab = rgb_to_lab(ext_rgb)

    if (
        max(bw, bh) <= 80
        and shape.geometry in ('chevron', 'parallelogram', 'upArrow', 'rightArrow')
        and not _is_locked(locked_fields, shape.id, 'fill_color')
    ):
        contrast = delta_e_cie2000(patch_lab, ext_lab)
        strokes = contrast >= 14
        if fg_exclusion is not None:
            strokes &= ~fg_exclusion[y0:y1, x0:x1]
        if np.median(contrast) < 10 and strokes.sum() >= max(4, 0.02 * bw * bh):
            style = {'fill': _hex(np.median(patch[strokes], axis=0)), 'fill_opacity': 1.0}
            if adj_px is not None:
                style['adj_px'] = adj_px
            return style, None

    # Build interior mask and augment local stroke/media exclusion
    pad = min(4, max(1, min(bw, bh) // 8)) if min(bw, bh) > 8 else 0
    badge_icons = [
        ic for ic in (icons or [])
        if shape.role == 'circle_badge'
        and _center_in(ic.bbox, sbox)
        and max(float(ic.bbox[2]), float(ic.bbox[3])) <= 0.94 * max(float(bw), float(bh))
    ]
    has_large_badge_icon = any(
        max(float(ic.bbox[2]), float(ic.bbox[3])) >= 0.42 * min(float(bw), float(bh))
        for ic in badge_icons
    )
    if shape.role == 'circle_badge':
        gy, gx = np.mgrid[0:bh, 0:bw]
        cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
        rad = max(1.0, min(bw, bh) * 0.5)
        r_dist = np.hypot(gx - cx_l, gy - cy_l)
        interior = r_dist <= (rad * (0.90 if has_large_badge_icon else 0.80))
    elif shape.geometry == 'ellipse':
        gy, gx = np.mgrid[0:bh, 0:bw]
        cx_l, cy_l = (bw - 1) * 0.5, (bh - 1) * 0.5
        interior = (((gx - cx_l) / max(1.0, bw * 0.44)) ** 2 + ((gy - cy_l) / max(1.0, bh * 0.44)) ** 2) <= 1.0
    else:
        interior = np.zeros((bh, bw), dtype=bool)
        if pad > 0 and bh > 2 * pad and bw > 2 * pad:
            interior[pad:bh - pad, pad:bw - pad] = True
        else:
            interior[:, :] = True
        if shape.geometry in ('parallelogram', 'homePlate', 'round2DiagRect', 'snip1Rect'):
            slant_m = max(6, int(round(float(shape.adj_px or min(bw * 0.22, bh * 0.45)))) + 2)
            if bw > 2 * slant_m + 8:
                interior[:, :slant_m] = False
                interior[:, bw - slant_m:] = False
        elif shape.geometry in ('roundRect', 'round2SameRect'):
            c_rad = float(shape.corner_radius_px if shape.corner_radius_px is not None else min(bw, bh) * 0.18)
            if c_rad >= 6.0 and bw > 2 * c_rad + 8 and bh > 12:
                cr_i = max(2, int(round(min(c_rad * 0.55, bh * 0.40))))
                interior[:cr_i, :cr_i] = False
                interior[:cr_i, max(0, bw - cr_i):] = False
                if shape.geometry == 'roundRect':
                    interior[max(0, bh - cr_i):, :cr_i] = False
                    interior[max(0, bh - cr_i):, max(0, bw - cr_i):] = False

    base_excl = fg_exclusion[y0:y1, x0:x1] if fg_exclusion is not None else np.zeros((bh, bw), dtype=bool)
    excl = _augment_shape_local_excl(patch_lab, base_excl, interior, sbox, icons or [], media_boxes or [])

    if shape.role == 'circle_badge':
        gy, gx = np.mgrid[0:bh, 0:bw]
        rad = max(1.0, min(bw, bh) * 0.5)
        r_dist = np.hypot(gx - (bw - 1) * 0.5, gy - (bh - 1) * 0.5)
        if badge_icons:
            # Exclude enclosed child icon interior (`s_pad_300` around `a_icon_cube_b`) while preserving outer annulus
            ic_box_excl = excl.copy()
            ring_min = max(3, int(round(min(bw, bh) * 0.08)))
            for ic in badge_icons:
                ix0_b = max(ring_min, int(round(float(ic.bbox[0]) - float(sbox[0]))))
                iy0_b = max(ring_min, int(round(float(ic.bbox[1]) - float(sbox[1]))))
                ix1_b = min(bw - ring_min, int(round(float(ic.bbox[0] + ic.bbox[2]) - float(sbox[0]))))
                iy1_b = min(bh - ring_min, int(round(float(ic.bbox[1] + ic.bbox[3]) - float(sbox[1]))))
                if ix1_b > ix0_b and iy1_b > iy0_b:
                    ic_box_excl[iy0_b:iy1_b, ix0_b:ix1_b] = True
            cand_annulus = interior & (~ic_box_excl)
            if int(cand_annulus.sum()) >= 16:
                excl = ic_box_excl
                clean_int = cand_annulus
            else:
                clean_int = interior & (~excl) & (r_dist >= rad * 0.42)
            if int(clean_int.sum()) < 16:
                clean_int = interior & (~excl)
            if int(clean_int.sum()) < 12:
                clean_int = interior & (r_dist >= rad * 0.50)
        else:
            clean_int = interior & (~excl) & (r_dist >= rad * 0.25)
            min_clean_badge = max(20, int(0.12 * interior.sum()))
            if int(clean_int.sum()) < min_clean_badge:
                clean_int = interior & (r_dist >= rad * 0.42)
            if int(clean_int.sum()) < 16:
                clean_int = interior
    else:
        clean_int = interior & (~excl)
    if int(clean_int.sum()) < max(8, int(0.05 * interior.sum())) and not (shape.role == 'circle_badge' and bool(badge_icons) and int(clean_int.sum()) >= 12):
        clean_int = interior

    # Honor explicit locked fill overrides immediately
    out_l = {}
    if _is_locked(locked_fields, shape.id, 'fill_color') and _parse_hex(shape.fill_color):
        c0_l = shape.fill_color.upper()
        op_l = round(float(shape.fill_opacity), 3) if _is_locked(locked_fields, shape.id, 'fill_opacity') else 1.0
        out_l: dict = {'fill': c0_l, 'fill_opacity': op_l}
        if _is_locked(locked_fields, shape.id, 'fill_color_end') and shape.fill_color_end:
            c1_l = shape.fill_color_end.upper()
            out_l['fill_gradient'] = {
                'angle_deg': float(shape.gradient_angle_deg if shape.gradient_angle_deg is not None else 90.0),
                'stops': [{'offset': 0, 'color': c0_l, 'opacity': op_l}, {'offset': 100000, 'color': c1_l, 'opacity': op_l}],
            }
        if r_px is not None:
            out_l['corner_radius_px'] = r_px
        if adj_px is not None:
            out_l['adj_px'] = adj_px
        if shape.stroke_color and (shape.stroke_width_pt > 0 or _is_locked(locked_fields, shape.id, 'stroke_color')):
            out_l['line'] = {'color': shape.stroke_color.upper(), 'width_pt': max(0.75, float(shape.stroke_width_pt or 1.0))}
        # Decorations are measured independently of a fill lock.

    # 1. Thin accent bars (`min(bw, bh) <= 20` — polarity-agnostic, supports vivid, neon, charcoal, silver, white)
    if ((min(bw, bh) <= 20 and shape.role in ('accent_bar', 'section_tag', 'banner', 'header_pill'))
            or (min(bw,bh)<18 and shape.role in ('card','subcard'))):
        if min(bw, bh) <= 10 and shape.role in ('accent_bar', 'section_tag'):
            pts_bar = patch.reshape(-1, 3).astype(np.float32)
            lab_bar = patch_lab.reshape(-1, 3)
            pct_core = 65
        else:
            pts_bar = patch[clean_int].astype(np.float32)
            lab_bar = patch_lab[clean_int]
            pct_core = 45
        if len(lab_bar) >= 6:
            de_b = delta_e_cie2000(lab_bar, ext_lab)
            if float(de_b.max()) >= 5.0:
                keep_b = de_b >= np.percentile(de_b, pct_core)
                if int(keep_b.sum()) >= 4:
                    pts_bar = pts_bar[keep_b]
        med_b = np.median(pts_bar, axis=0) if len(pts_bar) else ext_rgb
        out_bar: dict = {'fill': _hex(med_b), 'fill_opacity': 1.0}
        if bh >= bw * 1.8 and bh >= 16:
            top_b = np.median(patch[:max(2, bh // 3), :].reshape(-1, 3).astype(np.float32), axis=0)
            bot_b = np.median(patch[-max(2, bh // 3):, :].reshape(-1, 3).astype(np.float32), axis=0)
            if float(delta_e_rgb(top_b, bot_b)) >= 9.0 and float(delta_e_cie2000(rgb_to_lab(top_b), ext_lab)) >= 6.0 and float(delta_e_cie2000(rgb_to_lab(bot_b), ext_lab)) >= 6.0:
                c0_b, c1_b = _hex(top_b), _hex(bot_b)
                out_bar['fill'] = c0_b
                out_bar['fill_gradient'] = {
                    'angle_deg': 90.0,
                    'stops': [{'offset': 0, 'color': c0_b, 'opacity': 1.0}, {'offset': 100000, 'color': c1_b, 'opacity': 1.0}],
                }
        if r_px is not None:
            out_bar['corner_radius_px'] = r_px
        if adj_px is not None:
            out_bar['adj_px'] = adj_px
        return {**out_bar, **out_l}, None

    # 2. Connector arrows — sample core pixels contrasting with exterior backdrop (ZERO `_rel_lum > 0.30` crush!)
    if shape.role == 'connector_arrow':
        flat_rgb = patch.reshape(-1, 3).astype(np.float32)
        flat_lab = patch_lab.reshape(-1, 3)
        de_ar = delta_e_cie2000(flat_lab, ext_lab)
        fg_ar = de_ar >= 10.0
        if int(fg_ar.sum()) >= 6:
            de_fg = de_ar[fg_ar]
            rgb_fg = flat_rgb[fg_ar]
            # Core 45% highest-contrast pixels resist exterior sky/dark AA rim dilution
            core_ar = rgb_fg[de_fg >= np.percentile(de_fg, 55)]
            ar_rgb = np.median(core_ar if len(core_ar) >= 3 else rgb_fg, axis=0)
            c0 = _hex(ar_rgb)
        else:
            c0 = (shape.fill_color or _hex(ext_rgb)).upper()
        out_ar: dict = {'fill': c0, 'fill_opacity': 1.0}
        if r_px is not None:
            out_ar['corner_radius_px'] = r_px
        if adj_px is not None:
            out_ar['adj_px'] = adj_px
        return {**out_ar, **out_l}, None

    # 3. General containers, pills, frames, badges, dropdowns — polarity-agnostic Lab fitting
    yy, xx = np.nonzero(clean_int)
    pts = patch[yy, xx].astype(np.float32)
    pts_lab = patch_lab[yy, xx]

    # Trim extreme 5% L* specular/shadow tails on larger sample sets
    if len(pts) >= 40:
        L_pts = pts_lab[:, 0]
        lo_L, hi_L = np.percentile(L_pts, [5, 95])
        trim_m = (L_pts >= lo_L) & (L_pts <= hi_L)
        if int(trim_m.sum()) >= 20:
            yy_t, xx_t, pts_t, lab_t = yy[trim_m], xx[trim_m], pts[trim_m], pts_lab[trim_m]
        else:
            yy_t, xx_t, pts_t, lab_t = yy, xx, pts, pts_lab
    else:
        yy_t, xx_t, pts_t, lab_t = yy, xx, pts, pts_lab

    bg_std = float(np.mean(np.std(pts_t, axis=0))) if len(pts_t) >= 8 else 0.0
    med_rgb = np.median(pts_t, axis=0) if len(pts_t) else ext_rgb.copy()
    med_lab = np.median(lab_t, axis=0) if len(lab_t) else ext_lab.copy()
    L_med = float(med_lab[0])
    C_med = float(lab_chroma(med_lab))

    # Check horizontal alpha-fade pills (polarity-agnostic: compares against `ext_lab` on both light & dark slides)
    stop_ops: tuple[float, float] | None = None
    fade_hex: str | None = None
    if shape.role in ('header_pill', 'banner', 'section_tag') and bw >= max(160.0, 2.8 * bh) and len(yy) >= 24:
        left_m = xx <= max(1.0, bw * 0.22)
        mid_m = (xx > bw * 0.25) & (xx < bw * 0.55)
        right_m = xx >= bw * 0.58
        if int(left_m.sum()) >= 4 and int(mid_m.sum()) >= 4 and int(right_m.sum()) >= 6:
            de_l = float(np.median(delta_e_cie2000(pts_lab[left_m], ext_lab)))
            de_m = float(np.median(delta_e_cie2000(pts_lab[mid_m], ext_lab)))
            de_r = float(np.median(delta_e_cie2000(pts_lab[right_m], ext_lab)))
            if de_l <= 11.0 and de_r >= 20.0 and de_r - de_l >= 14.0 and de_l < de_m < de_r:
                r_pts = pts[right_m]
                r_de = delta_e_cie2000(pts_lab[right_m], ext_lab)
                r_core = r_pts[r_de >= np.percentile(r_de, 40)]
                fade_hex = _hex(np.median(r_core if len(r_core) >= 4 else r_pts, axis=0))
                stop_ops = (0.0, 1.0)
            elif de_r <= 11.0 and de_l >= 20.0 and de_l - de_r >= 14.0 and de_r < de_m < de_l:
                l_pts = pts[left_m]
                l_de = delta_e_cie2000(pts_lab[left_m], ext_lab)
                l_core = l_pts[l_de >= np.percentile(l_de, 40)]
                fade_hex = _hex(np.median(l_core if len(l_core) >= 4 else l_pts, axis=0))
                stop_ops = (1.0, 0.0)

    if fade_hex is not None and stop_ops is not None:
        out_fade: dict = {
            'fill': fade_hex,
            'fill_opacity': 1.0,
            'fill_gradient': {
                'angle_deg': 0.0,
                'stops': [
                    {'offset': 0, 'color': fade_hex, 'opacity': stop_ops[0]},
                    {'offset': 100000, 'color': fade_hex, 'opacity': stop_ops[1]},
                ],
            },
        }
        if r_px is not None:
            out_fade['corner_radius_px'] = r_px
        if adj_px is not None:
            out_fade['adj_px'] = adj_px
        return {**out_fade, **out_l}, None

    # Spatial gradient stop estimation without ANY light-surface min_l/max_l clamps
    if len(yy_t) >= 16:
        y_p28, y_p72 = np.percentile(yy_t, [28, 72])
        x_p28, x_p72 = np.percentile(xx_t, [28, 72])
        top_rgb = np.median(pts_t[yy_t <= y_p28], axis=0) if (yy_t <= y_p28).any() else med_rgb
        bot_rgb = np.median(pts_t[yy_t >= y_p72], axis=0) if (yy_t >= y_p72).any() else med_rgb
        left_rgb = np.median(pts_t[xx_t <= x_p28], axis=0) if (xx_t <= x_p28).any() else med_rgb
        right_rgb = np.median(pts_t[xx_t >= x_p72], axis=0) if (xx_t >= x_p72).any() else med_rgb
        # Prevent unseparated top header strips from fitting a full-height linear gradient across a flat card body
        if shape.role in ('card', 'subcard') and bh >= 140:
            mid_m = (yy_t >= bh * 0.36) & (yy_t <= bh * 0.68)
            bot_m2 = yy_t >= bh * 0.70
            if int(mid_m.sum()) >= 6 and int(bot_m2.sum()) >= 6:
                mid_rgb_chk = np.median(pts_t[mid_m], axis=0)
                bot_rgb_chk = np.median(pts_t[bot_m2], axis=0)
                de_mid_bot = float(delta_e_cie2000(rgb_to_lab(mid_rgb_chk), rgb_to_lab(bot_rgb_chk)))
                de_top_mid = float(delta_e_cie2000(rgb_to_lab(top_rgb), rgb_to_lab(mid_rgb_chk)))
                if de_mid_bot <= 4.5 and de_top_mid >= 12.0:
                    top_rgb = mid_rgb_chk
    else:
        top_rgb = bot_rgb = left_rgb = right_rgb = med_rgb

    dv_de = float(delta_e_rgb(top_rgb, bot_rgb))
    dh_de = float(delta_e_rgb(left_rgb, right_rgb))

    # Adaptive opacity on semi_transparent / outer_group_frame over textured backdrops
    if _is_locked(locked_fields, shape.id, 'fill_opacity'):
        base_op = round(float(shape.fill_opacity), 2)
    elif shape.id.startswith('sh_ppill_'):
        base_op = 0.96
    elif shape.role == 'outer_group_frame':
        if shape.geometry == 'ellipse':
            base_op = round(max(0.68, min(0.95, 0.96 - max(0.0, bg_std - 10.0) * 0.012)), 2)
        else:
            base_op = 1.0 if bg_std < 18.0 else round(max(0.75, min(0.95, 0.98 - (bg_std - 16.0) * 0.01)), 2)
    elif shape.fill_mode == 'semi_transparent':
        base_op = round(max(0.62, min(0.95, 0.96 - (bg_std - 12.0) * 0.012)), 2) if bg_std >= 12.0 else 1.0
    elif shape.role == 'circle_badge' and L_med >= 82.0 and C_med < 22.0 and bg_std >= 8.0:
        base_op = 0.88
    else:
        base_op = 1.0

    want_subtle_grad = shape.fill_mode in ('semi_transparent', 'linear_gradient')
    if shape.id.startswith('sh_ppill_') and dv_de < 4.5 and dh_de < 4.5:
        want_subtle_grad = False

    ds_subtle = 0.0 if C_med < 6.0 else 0.02
    horizontal_plan = shape.fill_mode == 'linear_gradient' and float(shape.gradient_angle_deg or 0) % 180 == 0
    if horizontal_plan and dh_de >= 2.0 and dh_de >= 1.5 * dv_de and len(xx_t) >= 16:
        # Each robust color sample lies inside the shape. Fit the distance
        # between the samples before evaluating the gradient at its two ends.
        left_x = float(np.median(xx_t[xx_t <= x_p28]))
        right_x = float(np.median(xx_t[xx_t >= x_p72]))
        gradient = (right_rgb - left_rgb) / max(1.0, right_x - left_x)
        c0 = _hex(np.clip(left_rgb - left_x * gradient, 0, 255))
        c1 = _hex(np.clip(right_rgb + (bw - 1.0 - right_x) * gradient, 0, 255))
        ang = 0.0
    elif dv_de >= dh_de and dv_de >= 4.0:
        c0, c1, ang = _hex(top_rgb), _hex(bot_rgb), 90.0
    elif dh_de > dv_de and dh_de >= 4.5 and shape.role in ('header_pill', 'banner', 'section_tag', 'arrow_tag'):
        c0, c1, ang = _hex(left_rgb), _hex(right_rgb), 0.0
    elif want_subtle_grad:
        # Polarity-preserving micro-gradient (~1.5% L shift, zero baby-blue clamp!)
        c0 = _hls_shift(top_rgb, dl=0.015, ds=0.0)
        c1 = _hls_shift(bot_rgb, dl=-0.015, ds=ds_subtle)
        ang = 90.0
    else:
        c0 = _hex(med_rgb)
        c1 = c0
        ang = float(shape.gradient_angle_deg if shape.gradient_angle_deg is not None else 90.0)

    out: dict = {'fill': c0, 'fill_opacity': base_op}
    if c0 != c1 or shape.fill_mode == 'linear_gradient':
        if c0 == c1:
            c1 = _hls_shift(med_rgb, dl=-0.02 if L_med >= 20.0 else 0.02, ds=ds_subtle)
        out['fill_gradient'] = {
            'angle_deg': float(ang),
            'stops': [
                {'offset': 0, 'color': c0, 'opacity': base_op},
                {'offset': 100000, 'color': c1, 'opacity': base_op},
            ],
        }

    if r_px is not None:
        out['corner_radius_px'] = r_px
    if adj_px is not None:
        out['adj_px'] = adj_px

    # Polarity-adaptive border sampling / synthesis (zero hardcoded blueish 'DDE8F8'!)
    dash_val = getattr(shape, 'stroke_dash', 'solid')
    if _is_locked(locked_fields, shape.id, 'stroke_color') and shape.stroke_color:
        out['line'] = {'color': shape.stroke_color.upper(), 'width_pt': max(0.75, float(shape.stroke_width_pt or 1.0))}
    elif shape.role == 'circle_badge':
        # Check if outer rim of circle_badge genuinely has a bright/contrasting ring
        gy_b, gx_b = np.mgrid[0:bh, 0:bw]
        rad_b = max(1.0, min(bw, bh) * 0.5)
        rn_b = np.hypot(gx_b - (bw - 1) * 0.5, gy_b - (bh - 1) * 0.5) / rad_b
        rim_m = (rn_b >= 0.88) & (rn_b <= 1.02) & (~base_excl)
        if shape.stroke_color and shape.stroke_width_pt > 0:
            b_col = shape.stroke_color.upper()
            b_w = max(1.4, float(shape.stroke_width_pt or 2.0))
            out['line'] = {'color': b_col, 'width_pt': b_w}
        elif int(rim_m.sum()) >= 12:
            rim_med_rgb = np.median(patch[rim_m].astype(np.float32), axis=0)
            rim_de_in = float(delta_e_cie2000(rgb_to_lab(rim_med_rgb), med_lab))
            if rim_de_in >= 5.5:
                out['line'] = {'color': _hex(rim_med_rgb), 'width_pt': 2.0 if C_med >= 28.0 else 1.5}
    elif shape.role in ('card', 'subcard', 'dropdown_box', 'outer_group_frame') and not shape.id.startswith('sh_ppill_'):
        if shape.stroke_color and shape.stroke_width_pt > 0:
            out['line'] = {'color': shape.stroke_color.upper(), 'width_pt': float(shape.stroke_width_pt)}
        elif measure_outline:
            line = _ridge_outline(source_rgb, fg_exclusion, shape)
            if line:
                out['line'] = line
    elif shape.stroke_color and shape.stroke_width_pt > 0:
        out['line'] = {'color': shape.stroke_color.upper(), 'width_pt': float(shape.stroke_width_pt)}

    if 'line' in out and dash_val in ('dash', 'dot'):
        out['line']['dash'] = dash_val

    if shape.has_shadow:
        sh_col = _hls_shift(med_rgb, dl=-0.30 if L_med >= 35.0 else -0.15, ds=0.0 if C_med < 6.0 else 0.10, max_l=0.35)
        sh_op = 0.14 if shape.role in ('header_pill', 'banner', 'circle_badge') else 0.08
        out['shadow'] = {'color': sh_col, 'opacity': sh_op, 'blur_px': 8.0, 'offset_x_px': 0.0, 'offset_y_px': 3.0}

    # Analytic fill reconstruction error check for small widgets (`max(bw, bh) <= 160px`)
    suspect_info: dict | None = None
    if max(bw, bh) <= 160 and int(clean_int.sum()) >= 20:
        pred_patch = _render_analytic_style_patch(bw, bh, out, ext_rgb[None, None, :])
        obs_pts = patch[clean_int].astype(np.float32)
        prd_pts = pred_patch[clean_int]
        mae = float(np.abs(obs_pts - prd_pts).mean())
        de_vals = delta_e_cie2000(rgb_to_lab(obs_pts), rgb_to_lab(prd_pts))
        de_p90 = float(np.percentile(de_vals, 90))
        if de_p90 > 14.0 or mae > 18.0:
            suspect_info = {'mae': round(mae, 2), 'de2000_p90': round(de_p90, 2), 'suspect': True}

    if out_l and 'fill_gradient' not in out_l:
        out.pop('fill_gradient', None)
    out.update(out_l)
    return out, suspect_info


def _is_horz_alpha_fade(st: dict) -> bool:
    fg = st.get('fill_gradient') or {}
    return fg.get('angle_deg') == 0.0 and any(float(sp.get('opacity', 1.0)) < 0.5 for sp in fg.get('stops', []))


def _unify_grid_styles(
    shapes: list[NativeShapeSpec],
    style_by_id: dict[str, dict],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Share uniform fill/opacity/stroke/corner_radius across isomorphic siblings ONLY when
    their measured CIELAB surfaces belong to the same polarity cluster (`ΔE2000 <= 18.0`),
    never overwriting locked shapes or blending dark/vivid spheres into pale outliers."""
    groups = _cluster_grid_siblings(shapes)
    for members in groups.values():
        # Color and direction may encode values or categories even when bars
        # and gradient bands share their geometric grid.
        members = [m for m in members if m.role != 'accent_bar' and m.fill_mode != 'linear_gradient']
        if len(members) < 2:
            continue
        non_fade = [m for m in members if not _is_horz_alpha_fade(style_by_id[m.id])]
        rep_pool = non_fade or members
        labs = [
            rgb_to_lab(np.asarray(_parse_hex(style_by_id[m.id].get('fill')) or (255, 255, 255), dtype=np.float32))
            for m in rep_pool
        ]
        med_lab = np.median(np.stack(labs, axis=0), axis=0)
        inliers = [m for m, lb in zip(rep_pool, labs) if float(delta_e_cie2000(lb, med_lab)) <= 18.0]
        if len(inliers) < max(2, int(math.ceil(0.6 * len(rep_pool)))):
            # Heterogeneous colored badges/cards (intentionally distinct hues) — do not overwrite!
            continue

        scored = []
        for m in inliers:
            st = style_by_id[m.id]
            rgb = _parse_hex(st.get('fill')) or (255, 255, 255)
            scored.append((_rel_lum(rgb), m.id, st))
        scored.sort(key=lambda x: x[0])
        rep = copy.deepcopy(scored[len(scored) // 2][2])

        shadow_count = sum(style_by_id[m.id].get('shadow') is not None for m in inliers)
        if len(inliers) >= 3 and shadow_count <= len(inliers) / 3:
            for m in inliers:
                if not m.has_shadow and not _is_locked(locked_fields, m.id, 'shadow'):
                    style_by_id[m.id].pop('shadow', None)

        for m in inliers:
            if _is_locked(locked_fields, m.id, 'fill_color') or _is_locked(locked_fields, m.id, 'stroke_color'):
                continue
            cur = style_by_id[m.id]
            if _is_horz_alpha_fade(cur) and non_fade:
                continue
            merged = copy.deepcopy(rep)
            # Fill similarity does not establish an outline or a cast shadow.
            for key in ('line', 'shadow'):
                if key in cur:
                    merged[key] = copy.deepcopy(cur[key])
                else:
                    merged.pop(key, None)
            if _is_locked(locked_fields, m.id, 'corner_radius_px') and m.corner_radius_px is not None and m.geometry == 'roundRect':
                merged['corner_radius_px'] = min(float(m.corner_radius_px), min(m.bbox[2], m.bbox[3]) / 2.0)
            elif cur.get('corner_radius_px') is not None and m.geometry == 'roundRect':
                merged['corner_radius_px'] = min(
                    float(rep.get('corner_radius_px') or cur['corner_radius_px']),
                    min(m.bbox[2], m.bbox[3]) / 2.0,
                )
            elif m.geometry != 'roundRect':
                merged.pop('corner_radius_px', None)
            if _is_locked(locked_fields, m.id, 'adj_px') and m.adj_px is not None:
                merged['adj_px'] = float(m.adj_px)
            style_by_id[m.id] = merged


# ---------------------------------------------------------------------------
# 4. Unified Containment DAG & Bounded Grid / Composite Alignment
# ---------------------------------------------------------------------------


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

        tx0, ty0 = max(0, int(round(tb.bbox[0]))), max(0, int(round(tb.bbox[1])))
        tx1, ty1 = min(w_img, int(round(tb.bbox[0] + tb.bbox[2]))), min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
        if tx1 <= tx0 + 8 or ty1 <= ty0 + 6:
            continue

        px0, py0 = max(0, int(round(va.bbox[0]))), max(0, int(round(va.bbox[1])))
        px1, py1 = min(w_img, int(round(va.bbox[0] + va.bbox[2]))), min(h_img, int(round(va.bbox[1] + va.bbox[3])))
        if px1 <= px0 + 40 or py1 <= py0 + 28:
            continue

        # Sample local non-ink capsule surface in the margin ring around `tb.bbox`
        # (excludes unmasked explicit_text strokes inside `[tx0+2:tx1-2, ty0+2:ty1-2]`)
        rx0, ry0 = max(px0, tx0 - 12), max(py0, ty0 - 6)
        rx1, ry1 = min(px1, tx1 + 12), min(py1, ty1 + 6)
        ring_lab = src_lab[ry0:ry1, rx0:rx1]
        ring_rgb = source_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
        ring_ink = fg_ink_mask[ry0:ry1, rx0:rx1]
        margin_m = ~ring_ink
        in_tx0 = max(0, (tx0 + 2) - rx0)
        in_ty0 = max(0, (ty0 + 2) - ry0)
        in_tx1 = min(rx1 - rx0, max(in_tx0, (tx1 - 2) - rx0))
        in_ty1 = min(ry1 - ry0, max(in_ty0, (ty1 - 2) - ry0))
        outer_rim_m = margin_m.copy()
        outer_rim_m[in_ty0:in_ty1, in_tx0:in_tx1] = False
        non_ink = outer_rim_m if int(outer_rim_m.sum()) >= 24 else margin_m
        if int(non_ink.sum()) < 24:
            continue
        surf_lab = np.median(ring_lab[non_ink], axis=0)
        surf_rgb = np.median(ring_rgb[non_ink], axis=0)
        iqr_L = float(np.percentile(ring_lab[non_ink][:, 0], 80) - np.percentile(ring_lab[non_ink][:, 0], 20))
        if iqr_L > 22.0:
            continue

        # Must contain real contrasting text strokes (or contrasting color_hint) inside tb.bbox
        # (prevents misclassifying synthetic solid white blocks with zero text strokes as pills)
        tb_lab = src_lab[ty0:ty1, tx0:tx1]
        tb_de_surf = delta_e_cie2000(tb_lab, surf_lab)
        has_stroke_contrast = float(np.percentile(tb_de_surf, 90)) >= 15.0
        hint_rgb = _parse_hex(tb.color_hint)
        has_hint_contrast = bool(hint_rgb is not None and float(delta_e_rgb(hint_rgb, surf_rgb)) >= 22.0)
        if not (has_stroke_contrast or has_hint_contrast):
            continue

        # Capsule surface must contrast against surrounding photo outside the band
        band_y0 = max(0, int(round(tb.bbox[1] - 18.0)) - py0)
        band_y1 = min(py1 - py0, int(round(tb.bbox[1] + tb.bbox[3] + 18.0)) - py0)
        if band_y1 <= band_y0 + 16:
            continue
        v_lab = src_lab[py0:py1, px0:px1]
        out_band_m = np.ones((py1 - py0, px1 - px0), dtype=bool)
        out_band_m[band_y0:band_y1, :] = False
        if int(out_band_m.sum()) >= 32:
            photo_bg_lab = np.median(v_lab[out_band_m], axis=0)
            if float(delta_e_cie2000(surf_lab, photo_bg_lab)) < 7.5:
                continue

        band_lab = v_lab[band_y0:band_y1, :]
        pill_surf = (delta_e_cie2000(band_lab, surf_lab) <= 13.5).astype(np.uint8)
        closed = cv2.morphologyEx(pill_surf, cv2.MORPH_CLOSE, np.ones((9, 29), np.uint8))
        n_lab, labs, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
        lx_t = max(0, min(px1 - px0 - 1, int(round(tcx - px0))))
        ly_t = max(0, min(band_y1 - band_y0 - 1, int(round(tcy - py0 - band_y0))))
        k_hit = int(labs[ly_t, lx_t])
        if k_hit <= 0:
            hits = [k for k in range(1, n_lab) if int(stats[k, 0]) <= lx_t <= int(stats[k, 0] + stats[k, 2])]
            if not hits:
                continue
            k_hit = max(hits, key=lambda k: int(stats[k, 4]))

        px_p = float(px0 + int(stats[k_hit, 0]))
        py_p = float(py0 + band_y0 + int(stats[k_hit, 1]))
        pw_p = float(int(stats[k_hit, 2]))
        ph_p = float(int(stats[k_hit, 3]))
        if not (pw_p >= tb.bbox[2] + 16.0 and 24.0 <= ph_p <= 76.0 and pw_p <= va.bbox[2] * 0.95):
            continue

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
    for tb in bp.text_blocks:
        if _is_locked(locked_fields, tb.id, 'bbox') or _is_locked(locked_fields, tb.id, 'text'):
            continue
        lbs = [ocr_by_id[oid]['bbox'] for oid in tb.ocr_ids if oid in ocr_by_id]
        if not lbs:
            continue
        ux0 = min(float(b[0]) for b in lbs)
        uy0 = min(float(b[1]) for b in lbs)
        ux1 = max(float(b[0]) + float(b[2]) for b in lbs)
        uy1 = max(float(b[1]) + float(b[3]) for b in lbs)
        tcx = tb.bbox[0] + tb.bbox[2] * 0.5
        tcy = tb.bbox[1] + tb.bbox[3] * 0.5
        for va in bp.visual_assets:
            if va.asset_kind != 'icon':
                continue
            ov_y = min(uy1, va.bbox[1] + va.bbox[3]) - max(uy0, va.bbox[1])
            if (
                ov_y >= 0.35 * min(max(1.0, uy1 - uy0), max(1.0, va.bbox[3]))
                and va.bbox[0] <= ux0 + 32.0
                and (va.bbox[0] + va.bbox[2]) < ux1 - 16.0
            ):
                ux0 = max(ux0, va.bbox[0] + va.bbox[2] + 6.0)
                if tb.bbox[0] > va.bbox[0] + va.bbox[2] and tb.bbox[0] < ux1 - 12.0:
                    ux0 = max(ux0, tb.bbox[0])
        ucx = 0.5 * (ux0 + ux1)
        ucy = 0.5 * (uy0 + uy1)
        if ux1 > ux0 + 6.0 and math.hypot(ucx - tcx, ucy - tcy) <= 130.0:
            tb.bbox = _clip_box([ux0, uy0, ux1 - ux0, uy1 - uy0], w_img, h_img)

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
            bde = measure_boundary_de2000(src_lab, s.bbox, excl_pads, is_ellipse=(s.geometry == 'ellipse'))
            pc_x0 = max(0, int(round(pcard.bbox[0] + 5.0)))
            pc_y0 = max(0, int(round(pcard.bbox[1] + 5.0)))
            pc_x1 = min(w_img, int(round(pcard.bbox[0] + pcard.bbox[2] - 5.0)))
            pc_y1 = min(h_img, int(round(pcard.bbox[1] + pcard.bbox[3] - 5.0)))
            ux0 = min(s.bbox[0], va.bbox[0])
            uy0 = min(s.bbox[1], va.bbox[1])
            ux1 = max(s.bbox[0] + s.bbox[2], va.bbox[0] + va.bbox[2])
            uy1 = max(s.bbox[1] + s.bbox[3], va.bbox[1] + va.bbox[3])
            pad_vs_card_de = bde
            if pc_x1 - pc_x0 >= 32 and pc_y1 - pc_y0 >= 24:
                card_sub_lab = src_lab[pc_y0:pc_y1, pc_x0:pc_x1]
                card_non_ink = ~excl_pads[pc_y0:pc_y1, pc_x0:pc_x1]
                # Mask out ±24px around union(pad, icon) to get pure parent-card reference surface
                ref_m = card_non_ink.copy()
                ex0 = max(0, int(round(ux0 - 24.0)) - pc_x0)
                ey0 = max(0, int(round(uy0 - 24.0)) - pc_y0)
                ex1 = min(pc_x1 - pc_x0, int(round(ux1 + 24.0)) - pc_x0)
                ey1 = min(pc_y1 - pc_y0, int(round(uy1 + 24.0)) - pc_y0)
                ref_m[ey0:ey1, ex0:ex1] = False
                band_y0 = max(0, int(round(uy0 - 16.0)) - pc_y0)
                band_y1 = min(pc_y1 - pc_y0, int(round(uy1 + 16.0)) - pc_y0)
                band_ref_m = np.zeros_like(ref_m)
                band_ref_m[band_y0:band_y1, :] = ref_m[band_y0:band_y1, :]
                use_ref_m = band_ref_m if int(band_ref_m.sum()) >= 40 else ref_m

                if int(use_ref_m.sum()) >= 24:
                    card_ref_lab = np.median(card_sub_lab[use_ref_m], axis=0)
                    cand_des: list[float] = []
                    # Probe 1: non-ink ring around icon inside pcard (`va ± 14px`)
                    rx0 = max(pc_x0, int(round(va.bbox[0] - 14.0)))
                    ry0 = max(pc_y0, int(round(va.bbox[1] - 14.0)))
                    rx1 = min(pc_x1, int(round(va.bbox[0] + va.bbox[2] + 14.0)))
                    ry1 = min(pc_y1, int(round(va.bbox[1] + va.bbox[3] + 14.0)))
                    if rx1 > rx0 + 8 and ry1 > ry0 + 8:
                        r_non_ink = ~excl_pads[ry0:ry1, rx0:rx1]
                        if int(r_non_ink.sum()) >= 16:
                            cand_des.append(float(delta_e_cie2000(np.median(src_lab[ry0:ry1, rx0:rx1][r_non_ink], axis=0), card_ref_lab)))
                    # Probe 2: non-ink interior of `s ∩ pcard`
                    sx0_c = max(pc_x0, int(round(s.bbox[0] + 3.0)))
                    sy0_c = max(pc_y0, int(round(s.bbox[1] + 3.0)))
                    sx1_c = min(pc_x1, int(round(s.bbox[0] + s.bbox[2] - 3.0)))
                    sy1_c = min(pc_y1, int(round(s.bbox[1] + s.bbox[3] - 3.0)))
                    if sx1_c > sx0_c + 8 and sy1_c > sy0_c + 8:
                        s_non_ink = ~excl_pads[sy0_c:sy1_c, sx0_c:sx1_c]
                        if int(s_non_ink.sum()) >= 16:
                            cand_des.append(float(delta_e_cie2000(np.median(src_lab[sy0_c:sy1_c, sx0_c:sx1_c][s_non_ink], axis=0), card_ref_lab)))
                    if cand_des:
                        pad_vs_card_de = max(cand_des)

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

        meas_pw = max(orig_box[2], va.bbox[2] + 28.0)
        sx_l = max(0, int(round(pcard.bbox[0] + 4.0)))
        sx_r = min(w_img, int(round(sib_text_x0)))
        sy_t = max(0, int(round(in_y0)))
        sy_b = min(h_img, int(round(in_y1)))
        if sx_r > sx_l + 40 and sy_b > sy_t + 24:
            slot_lab = src_lab[sy_t:sy_b, sx_l:sx_r]
            non_ink = ~excl_pads[sy_t:sy_b, sx_l:sx_r]
            ref_cols = slot_lab[:, -6:][non_ink[:, -6:]] if int(non_ink[:, -6:].sum()) >= 12 else slot_lab[:, -6:].reshape(-1, 3)
            if len(ref_cols) >= 8:
                ref_card_lab = np.median(ref_cols, axis=0)
                active_c: list[int] = []
                for col_i in range(slot_lab.shape[1]):
                    col_m = non_ink[:, col_i]
                    if int(col_m.sum()) >= 6:
                        col_med = np.median(slot_lab[:, col_i][col_m], axis=0)
                        if float(delta_e_cie2000(col_med, ref_card_lab)) >= 4.5:
                            active_c.append(col_i)
                if len(active_c) >= 24:
                    meas_pw = float(max(active_c) - min(active_c) + 1)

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


# ---------------------------------------------------------------------------
# 5. Joint Obstacle Slot Partitioning & Polarity-Adaptive Typography
# ---------------------------------------------------------------------------


def _eval_shape_rgba_at_point(shape: NativeShapeSpec, style: dict, px: float, py: float) -> tuple[np.ndarray, float] | None:
    if not style or style.get('fill') == 'none':
        return None
    sx, sy, sw, sh = [float(v) for v in shape.bbox[:4]]
    fg = style.get('fill_gradient')
    if fg and fg.get('stops') and len(fg['stops']) >= 2:
        ang = float(fg.get('angle_deg', 90.0)) % 360.0
        if abs(ang) <= 1e-2 or abs(ang - 360.0) <= 1e-2:
            u = max(0.0, min(1.0, (px - sx) / max(1.0, sw)))
        elif abs(ang - 90.0) <= 1e-2:
            u = max(0.0, min(1.0, (py - sy) / max(1.0, sh)))
        else:
            u = 0.5
        s0, s1 = fg['stops'][0], fg['stops'][-1]
        c0 = np.asarray(_parse_hex(s0.get('color')) or (255, 255, 255), dtype=np.float32)
        c1 = np.asarray(_parse_hex(s1.get('color')) or (255, 255, 255), dtype=np.float32)
        op0 = float(s0.get('opacity', style.get('fill_opacity', 1.0)))
        op1 = float(s1.get('opacity', style.get('fill_opacity', 1.0)))
        col_u = c0 * (1.0 - u) + c1 * u
        op_u = op0 * (1.0 - u) + op1 * u
        return col_u, max(0.0, min(1.0, op_u))

    col = _parse_hex(style.get('fill'))
    if col is None:
        return None
    op = float(style.get('fill_opacity', 1.0))
    return np.asarray(col, dtype=np.float32), max(0.0, min(1.0, op))


def _composite_ancestor_bg_rgb(
    source_rgb: np.ndarray,
    fg_ink_mask: np.ndarray | None,
    tb_bbox: Sequence[float],
    tid: str,
    host_of: dict[str, str],
    shape_by_id: dict[str, NativeShapeSpec],
    shape_styles: dict[str, dict],
    photo_ids: set[str],
    canvas_primary_hex: str,
) -> tuple[int, int, int]:
    """Compute true composited backdrop RGB `B_local` at `tb_bbox` center by walking up
    the unified `host_of` ancestor chain from canvas/photo through translucent/fade shapes."""
    h_img, w_img = source_rgb.shape[:2]
    tcx = float(tb_bbox[0]) + float(tb_bbox[2]) * 0.5
    tcy = float(tb_bbox[1]) + float(tb_bbox[3]) * 0.5

    chain: list[str] = []
    cur = host_of.get(tid)
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        cur = host_of.get(cur)
    chain.reverse()  # root -> immediate host

    # Base backdrop: sample local non-ink source pixels around text box (reflects true sky/dark/photo canvas)
    rx0 = max(0, int(round(tb_bbox[0])) - 4)
    ry0 = max(0, int(round(tb_bbox[1])) - 4)
    rx1 = min(w_img, int(round(tb_bbox[0] + tb_bbox[2])) + 4)
    ry1 = min(h_img, int(round(tb_bbox[1] + tb_bbox[3])) + 4)
    base_rgb = np.asarray(_parse_hex(canvas_primary_hex) or (255, 255, 255), dtype=np.float32)
    if rx1 > rx0 and ry1 > ry0:
        sub = source_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
        if fg_ink_mask is not None:
            non_ink = ~fg_ink_mask[ry0:ry1, rx0:rx1]
            if int(non_ink.sum()) >= 12:
                base_rgb = np.median(sub[non_ink], axis=0)
            else:
                base_rgb = np.median(sub.reshape(-1, 3), axis=0)
        else:
            base_rgb = np.median(sub.reshape(-1, 3), axis=0)

    comp = base_rgb.copy()
    for anc_id in chain:
        if anc_id in photo_ids:
            # Photo pixels are already captured in `base_rgb` when no opaque shape sits above
            comp = base_rgb.copy()
            continue
        sh = shape_by_id.get(anc_id)
        st = shape_styles.get(anc_id)
        if sh is None or st is None:
            continue
        rgba = _eval_shape_rgba_at_point(sh, st, tcx, tcy)
        if rgba is not None:
            col_u, op_u = rgba
            comp = comp * (1.0 - op_u) + col_u * op_u

    return (
        max(0, min(255, int(round(float(comp[0]))))),
        max(0, min(255, int(round(float(comp[1]))))),
        max(0, min(255, int(round(float(comp[2]))))),
    )


def _collect_accent_bars(shapes: list[NativeShapeSpec]) -> list[NativeShapeSpec]:
    out: list[NativeShapeSpec] = []
    for s in shapes:
        w_s, h_s = float(s.bbox[2]), float(s.bbox[3])
        if s.role == 'accent_bar':
            out.append(s)
        elif s.geometry != 'line' and s.role in ('section_tag', 'card', 'subcard') and (
            (w_s <= 26.0 and h_s >= 16.0 and h_s >= 1.8 * w_s)
            or (h_s <= 14.0 and w_s >= 28.0 and w_s >= 2.5 * h_s)
        ):
            out.append(s)
    return out


def _collect_sibling_obstacles_for_text(
    tb: TextBlockSpec,
    pid: str | None,
    enclosing_shape: NativeShapeSpec | None,
    host_of: dict[str, str],
    parent_of: dict[str, str],
    bp: NativeSlideBlueprint,
) -> tuple[list[list[float]], list[list[float]]]:
    """Gather `(all_peer_boxes, hard_media_and_bar_boxes)` sharing `tb`'s container/band,
    including sibling `photo` thumbnails (`P06 va_photo_4`) that do NOT host `tb`."""
    hosted_ancestors: set[str] = set()
    cur_h = host_of.get(tb.id)
    while cur_h and cur_h not in hosted_ancestors:
        hosted_ancestors.add(cur_h)
        cur_h = host_of.get(cur_h)

    peers: list[list[float]] = []
    hard_obs: list[list[float]] = []

    if pid is not None and enclosing_shape is not None:
        pbox = enclosing_shape.bbox
        for t2 in bp.text_blocks:
            if t2.id != tb.id and parent_of.get(t2.id) == pid:
                peers.append(list(t2.bbox))
        for s2 in bp.shapes:
            if s2.id == pid or s2.id in hosted_ancestors or s2.role == 'outer_group_frame':
                continue
            s2_area = max(1.0, s2.bbox[2] * s2.bbox[3])
            if parent_of.get(s2.id) == pid or (
                s2_area < 0.75 * (pbox[2] * pbox[3]) and _inter(s2.bbox, pbox) >= 0.45 * s2_area
            ):
                peers.append(list(s2.bbox))
                hard_obs.append(list(s2.bbox))
        for a2 in bp.visual_assets:
            if a2.id in hosted_ancestors:
                continue
            a2_area = max(1.0, a2.bbox[2] * a2.bbox[3])
            if parent_of.get(a2.id) == pid or (
                a2_area < 0.80 * (pbox[2] * pbox[3]) and _inter(a2.bbox, pbox) >= 0.40 * a2_area
            ):
                peers.append(list(a2.bbox))
                hard_obs.append(list(a2.bbox))
    else:
        for t2 in bp.text_blocks:
            if t2.id != tb.id and parent_of.get(t2.id) is None:
                peers.append(list(t2.bbox))
        for a2 in bp.visual_assets:
            if a2.id in hosted_ancestors:
                continue
            if parent_of.get(a2.id) is None and a2.asset_kind in ('icon', 'photo', 'embedded_ui', 'logo'):
                peers.append(list(a2.bbox))
                hard_obs.append(list(a2.bbox))

    return peers, hard_obs


def _calibrate_text_block(
    source_rgb: np.ndarray,
    src_lab: np.ndarray,
    fg_ink_mask: np.ndarray | None,
    tb: TextBlockSpec,
    ocr_by_id: dict[str, dict],
    enclosing_shape: NativeShapeSpec | None,
    enclosing_style: dict | None,
    same_parent_peers: list[list[float]],
    accent_bar_shapes: list[NativeShapeSpec],
    slide_size: tuple[int, int],
    latin_font: str,
    ea_font: str,
    *,
    font_faces: Sequence[dict] = (),
    host_of: dict[str, str],
    shape_by_id: dict[str, NativeShapeSpec],
    shape_styles: dict[str, dict],
    photo_ids: set[str],
    theme: ThemePaletteSpec,
    preserved_shell: bool = False,
    gutter_icons: Sequence = (),
    sole_text_in_card: bool = False,
    text_count_in_parent: int = 1,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    w_img, h_img = slide_size
    text_locked = _is_locked(locked_fields, tb.id, 'text')
    bbox_locked = _is_locked(locked_fields, tb.id, 'bbox')
    color_locked = _is_locked(locked_fields, tb.id, 'color')
    size_locked = _is_locked(locked_fields, tb.id, 'size_pt')
    align_locked = _is_locked(locked_fields, tb.id, 'align')
    bold_locked = _is_locked(locked_fields, tb.id, 'bold')

    lines = [ocr_by_id[oid] for oid in tb.ocr_ids if oid in ocr_by_id]
    raw_lines_txt: list[str] = []
    line_boxes: list[list[float]] = []

    if text_locked and tb.explicit_text:
        for part in str(tb.explicit_text).splitlines():
            if part.strip():
                raw_lines_txt.append(part.strip())
        per_h = max(10.0, float(tb.bbox[3]) / max(1, len(raw_lines_txt)))
        line_boxes = [[float(tb.bbox[0]), float(tb.bbox[1]), float(tb.bbox[2]), per_h] for _ in raw_lines_txt]
    elif lines:
        lines.sort(key=lambda ln: (float(ln['bbox'][1]), float(ln['bbox'][0])))
        for ln in lines:
            raw_t = str(ln.get('text', '')).strip()
            if not raw_t:
                continue
            lb = [float(v) for v in ln['bbox']]
            if line_boxes:
                px, py, pw, ph = line_boxes[-1]
                ov_y_row = min(py + ph, lb[1] + lb[3]) - max(py, lb[1])
                if ov_y_row >= 0.45 * min(ph, lb[3]) and lb[0] >= px + pw * 0.65:
                    raw_lines_txt[-1] = f'{raw_lines_txt[-1]}   {raw_t}'
                    nx0 = min(px, lb[0])
                    ny0 = min(py, lb[1])
                    nx1 = max(px + pw, lb[0] + lb[2])
                    ny1 = max(py + ph, lb[1] + lb[3])
                    line_boxes[-1] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                    continue
            raw_lines_txt.append(raw_t)
            line_boxes.append(lb)
    elif tb.explicit_text:
        for part in str(tb.explicit_text).splitlines():
            if part.strip():
                raw_lines_txt.append(part.strip())
        per_h = max(10.0, float(tb.bbox[3]) / max(1, len(raw_lines_txt)))
        line_boxes = [[float(tb.bbox[0]), float(tb.bbox[1]), float(tb.bbox[2]), per_h] for _ in raw_lines_txt]

    if not raw_lines_txt:
        raw_lines_txt = [' ']
        line_boxes = [[float(tb.bbox[0]), float(tb.bbox[1]), float(tb.bbox[2]), max(10.0, float(tb.bbox[3]))]]
    elif not tb.intrinsic and not text_locked:
        from .blueprint import _correct_domain_ocr
        raw_lines_txt = [_correct_domain_ocr(s) for s in raw_lines_txt]

    orig_source_text = '\n'.join(
        str(ocr_by_id[oid].get('text', '')).strip()
        for oid in tb.ocr_ids
        if oid in ocr_by_id and str(ocr_by_id[oid].get('text', '')).strip()
    ) if lines else '\n'.join(raw_lines_txt)
    override_reasons: list[str] = []
    if text_locked and '\n'.join(raw_lines_txt) != orig_source_text:
        override_reasons.append('vlm_review_ocr_correction')

    vert_accent_boxes = [s.bbox for s in accent_bar_shapes if s.bbox[2] <= 26.0 and s.bbox[3] >= 16.0]
    horz_accent_boxes = [s.bbox for s in accent_bar_shapes if s.bbox[3] <= 14.0 and s.bbox[2] >= 28.0]

    if not text_locked and len(raw_lines_txt) == 1 and tb.explicit_text:
        exp_s = str(tb.explicit_text).strip()
        cur_s = raw_lines_txt[0]
        if (
            len(cur_s) == len(exp_s) + 1
            and cur_s[0] in ('1', 'I', 'l', '|', '丨')
            and cur_s[1:].lstrip() == exp_s
            and line_boxes
            and any(
                ab[0] <= line_boxes[0][0] + 18.0
                and (min(line_boxes[0][1] + line_boxes[0][3], ab[1] + ab[3]) - max(line_boxes[0][1], ab[1])) >= 6.0
                for ab in vert_accent_boxes
            )
        ):
            raw_lines_txt[0] = exp_s
            line_boxes[0] = [float(v) for v in tb.bbox]
            override_reasons.append('accent_bar_ocr_prefix_strip')

    if not text_locked and tb.role == 'section_tag' and len(raw_lines_txt) == 1:
        spaced = re.sub(r'^(\d{2})([\u4e00-\u9fffA-Za-z])', r'\1 \2', raw_lines_txt[0])
        if spaced != raw_lines_txt[0]:
            raw_lines_txt[0] = spaced
            override_reasons.append('section_tag_index_spacing')

    # Offline or external OCR can return one paragraph rectangle for several physical lines.
    expanded_text, expanded_boxes = [], []
    for text, box in zip(raw_lines_txt, line_boxes):
        rows = [row for row in text.splitlines() if row.strip()]
        if not rows:
            continue
        x, y, w, h = box
        ink_h = h / (len(rows) + 0.22 * (len(rows) - 1))
        for index, row in enumerate(rows):
            expanded_text.append(row)
            expanded_boxes.append([x, y + index * 1.22 * ink_h, w, ink_h])
    if len(expanded_text) > len(raw_lines_txt):
        raw_lines_txt, line_boxes = expanded_text, expanded_boxes
    bullet_lines = [_strip_bullet_prefix(t) for t in raw_lines_txt]
    has_bullets = tb.is_bullet_list or tb.role == 'bullet_list' or sum(1 for _, b in bullet_lines if b) >= 2
    graphical_list = has_bullets and gutter_icons and not any(b for _, b in bullet_lines)
    if graphical_list:
        has_bullets = False
    from .blueprint import _union_boxes

    ink_box = _union_boxes([ln['bbox'] for ln in lines], w_img, h_img) if lines and not bbox_locked else tb.bbox
    if preserved_shell:
        enclosing_shape = None
    is_single_line = len(raw_lines_txt) == 1 and not has_bullets

    locked_sz = getattr(tb, 'size_pt', None) if size_locked else None
    size_pt = round(float(locked_sz), 1) if locked_sz else _fit_size_pt(raw_lines_txt, line_boxes, is_single_line, tb.role,
        enclosing_shape.bbox[3] if enclosing_shape else None)
    bold = bool(tb.bold)
    if 'bold' not in tb.model_fields_set and not bold_locked:
        bold = tb.role in ('main_title', 'section_tag', 'card_title', 'pill_label', 'badge_symbol')
    t_align = tb.align

    # True composited ancestor surface & polarity-preserving ink measurement (ZERO #0F3A80 navy!)
    bg_rgb = _composite_ancestor_bg_rgb(
        source_rgb, fg_ink_mask, tb.bbox, tb.id, host_of, shape_by_id, shape_styles, photo_ids, theme.canvas_primary_hex
    )
    if preserved_shell or enclosing_shape is None:
        x, y, ww, hh = map(round, _clip_box(ink_box, w_img, h_img))
        pixels = source_rgb[y : y + hh, x : x + ww]
        if fg_ink_mask is not None:
            pixels = pixels[~fg_ink_mask[y : y + hh, x : x + ww]]
        if pixels.size >= 36:
            bg_rgb = tuple(np.median(pixels.reshape(-1, 3), axis=0))
    bg_lab = rgb_to_lab(np.asarray(bg_rgb, dtype=np.float32))

    if color_locked and _parse_hex(tb.color_hint):
        fg_rgb = _parse_hex(tb.color_hint)  # type: ignore[assignment]
        fg_hex = _hex(fg_rgb)

    else:
        x0 = max(0, int(round(tb.bbox[0])))
        y0 = max(0, int(round(tb.bbox[1])))
        x1 = min(w_img, int(round(tb.bbox[0] + tb.bbox[2])))
        y1 = min(h_img, int(round(tb.bbox[1] + tb.bbox[3])))
        sampled_fg: tuple[int, int, int] | None = None
        if x1 > x0 and y1 > y0:
            crop_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32)
            crop_lab = src_lab[y0:y1, x0:x1]
            de_bg = delta_e_cie2000(crop_lab, bg_lab)
            if fg_ink_mask is not None and int(fg_ink_mask[y0:y1, x0:x1].sum()) >= 6:
                m_ink = fg_ink_mask[y0:y1, x0:x1] & (de_bg >= 8.0)
            else:
                m_ink = de_bg >= 18.0
                if int(m_ink.sum()) < 6:
                    m_ink = de_bg >= max(10.0, float(np.percentile(de_bg, 75)))
            if int(m_ink.sum()) >= 6:
                de_ink = de_bg[m_ink]
                pts_ink = crop_rgb[m_ink]
                # Exclude faint AA fringe while preserving ALL distinct strong ink colors (e.g. white + gold spans)
                strong_ink = pts_ink[de_ink >= max(14.0, float(np.median(de_ink)))]
                pool_ink = strong_ink if len(strong_ink) >= 4 else pts_ink
                q_bins = (pool_ink.astype(np.int32) // 24)
                keys = q_bins[:, 0] * 144 + q_bins[:, 1] * 12 + q_bins[:, 2]
                uniq_k, counts_k = np.unique(keys, return_counts=True)
                dom_key = int(uniq_k[int(np.argmax(counts_k))])
                dom_seed = np.median(pool_ink[keys == dom_key], axis=0)
                in_mode = np.linalg.norm(pool_ink - dom_seed[None, :], axis=1) <= 44.0
                med_ink = np.median(pool_ink[in_mode] if int(in_mode.sum()) >= 3 else pool_ink, axis=0)
                sampled_fg = (int(round(float(med_ink[0]))), int(round(float(med_ink[1]))), int(round(float(med_ink[2]))))

        hinted = _parse_hex(tb.color_hint) if tb.color_hint else None
        min_cr = 3.0 if (size_pt >= 20.0 or (size_pt >= 16.0 and bold)) else 4.0

        if sampled_fg is not None:
            fg_lab_s = rgb_to_lab(np.asarray(sampled_fg, dtype=np.float32))
            polarity = 1 if float(fg_lab_s[0]) >= float(bg_lab[0]) else -1
            if hinted is not None and float(delta_e_rgb(sampled_fg, hinted)) <= 16.0 and _contrast_ratio(hinted, bg_rgb) >= min_cr:
                fg_rgb = hinted
            else:
                fg_rgb = _adjust_ink_for_contrast_lab(sampled_fg, bg_rgb, min_cr, polarity, theme)
        elif hinted is not None and _contrast_ratio(hinted, bg_rgb) >= 3.0:
            fg_rgb = hinted
        else:
            # Synthetic or blank-crop fallback: use measured theme light/dark ink (never hardcoded navy!)
            light_fb = _parse_hex(theme.measured_light_ink) or (255, 255, 255)
            dark_fb = _parse_hex(theme.measured_dark_ink) or (31, 41, 55)
            fg_rgb = light_fb if _rel_lum(bg_rgb) < 0.45 else dark_fb

        if enclosing_shape is not None and enclosing_shape.role == 'circle_badge' and _rel_lum(bg_rgb) < 0.45 and sampled_fg is None:
            fg_rgb = _parse_hex(theme.measured_light_ink) or (255, 255, 255)
            if not bold_locked and 'bold' not in tb.model_fields_set:
                bold = True
            if not align_locked:
                t_align = 'center'
        fg_hex = _hex(fg_rgb)

    fit_display_title = tb.role == 'main_title' and size_pt >= 72.0 and len(lines) == 1
    fit_compact_label = len(line_boxes) >= 2 and tb.role in ('section_tag', 'pill_label', 'card_title')
    if lines and not size_locked and not text_locked and (fit_display_title or fit_compact_label):
        # OCR boxes include padding. Measure the colored glyphs and compare
        # them with the same editable face, before sharing sizes across labels.
        from ..parallel_font_match import face
        record = next((f for f in font_faces if f.get('family') == ea_font and f.get('bold') == bold
                       and f.get('file')), None)
        if record is not None:
            try:
                font = face(record['file'], record.get('index', 0), 96)
            except (OSError, ValueError):
                font = None
            sizes = []
            for content, box in zip(raw_lines_txt, line_boxes):
                x, y, width, height = (round(v) for v in _clip_box(box, w_img, h_img))
                crop = source_rgb[y:y+height, x:x+width].astype(float)
                if font is None or not crop.size:
                    continue
                ink = np.abs(crop - np.asarray(_parse_hex(fg_hex))).max(axis=2) <= 40.0
                ys, xs = np.nonzero(ink)
                if len(xs) < 12 or len(xs) > 0.70 * width * height:
                    continue
                glyph = font.getmask(content).getbbox()
                if glyph and np.ptp(xs) > 0.45 * width and np.ptp(ys) > 0.40 * height:
                    sizes.append(96 / PX_PER_PT * min((np.ptp(xs)+1)/(glyph[2]-glyph[0]),
                                                       (np.ptp(ys)+1)/(glyph[3]-glyph[1])))
            if len(sizes) == len(line_boxes) and min(sizes) >= 0.80 * max(sizes):
                measured_size = float(median(sizes))
                if fit_display_title:
                    if size_pt < measured_size <= 1.7 * size_pt:
                        size_pt = round(measured_size, 1)
                else:
                    size_pt = round(min(size_pt, max(8.5, measured_size)), 1)

    # Joint obstacle-aware slot partitioning (with exact ellipse chords & accent-bar/photo clearances)
    bx, by, bw, bh = [float(v) for v in tb.bbox]
    tb_cx = bx + bw * 0.5
    max_em = max((_estimate_em(t) for t in raw_lines_txt), default=1.0)
    if preserved_shell and lines and not size_locked:
        # Under perspective a tall ink rectangle can greatly overestimate glyph advance.
        advances = [
            b[2] / (PX_PER_PT * _estimate_em(t)) for t, b in zip(raw_lines_txt, line_boxes) if _estimate_em(t) >= 3
        ]
        if advances:
            size_pt = min(size_pt, round(float(np.median(advances)), 1))
    est_text_w = PX_PER_PT * size_pt * max_em
    want_w = max(bw, est_text_w + max(8.0, bw * 0.08)) if is_single_line else max(bw, est_text_w + 8.0)
    if text_locked and not bbox_locked and is_single_line:
        # When text was edited (e.g. stripped leading misread char), fit natural text width cleanly
        want_w = max(24.0, est_text_w + 12.0)
    pad_w = max(8.0, want_w - bw)

    v_anchor = 'middle' if is_single_line else 'top'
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
    if graphical_list and not bbox_locked:
        start = max(new_x, max(b[0] + b[2] for b in gutter_icons) + 8)
        new_w = max(12, new_w - (start - new_x))
        new_x = start
    single_wrap = (
        len(raw_lines_txt) > 1
        or has_bullets
        or (tb.role in ('body', 'subtitle') and (enclosing_shape is None or enclosing_shape.role not in ('dropdown_box', 'header_pill', 'banner', 'section_tag')))
    )
    if is_single_line and len(raw_lines_txt[0]) <= 24 and tb.role not in ('bullet_list',):
        single_wrap = False

    out: dict = {
        'id': tb.id,
        'bbox': _clip_box([new_x, new_y, new_w, new_h], w_img, h_img),
        'source_text_bbox': _clip_box(ink_box, w_img, h_img),
        '_surface_bg_rgb': list(bg_rgb),
        'orig_bbox': _clip_box(tb.bbox, w_img, h_img),
        'source_text': orig_source_text,
        'explicit_text': str(tb.explicit_text or '').strip(),
        'ocr_ids': list(tb.ocr_ids),
        'font': {'latin': latin_font, 'ea': ea_font, 'size_pt': size_pt},
        'bold': bold,
        'color': fg_hex,
        'align': t_align,
        'wrap': single_wrap,
        'insets': [0.0, 0.0, 0.0, 0.0],
        'vertical_anchor': v_anchor,
    }
    source_pitch_pt = None
    if len(lines) >= 2 and len(line_boxes) >= 2 and not text_locked:
        centers = [b[1] + b[3] / 2 for b in line_boxes]
        gaps = np.diff(centers)
        pitch_px = float(median(gaps))
        # Side-by-side OCR fragments and irregular subheadings are not a
        # leading measurement. Distinct, evenly spaced source rows are.
        if (pitch_px >= 0.85 * median(b[3] for b in line_boxes)
                and min(gaps) >= 0.80 * pitch_px and max(gaps) <= 1.20 * pitch_px):
            source_pitch_pt = pitch_px / PX_PER_PT
    if has_bullets and len(bullet_lines) >= 1:
        after_pt = 2.5
        line_spacing = round(size_pt * 1.42, 1)
        if source_pitch_pt is not None and size_pt <= source_pitch_pt <= 2.5 * size_pt:
            line_spacing = round(source_pitch_pt - after_pt, 1)
        cleaned = [(t if t.startswith(('\u2009', ' ')) else ('\u2009' + t)) for t, _ in bullet_lines if t]
        # Theme-aware bullet dot color (samples top theme accent if contrasting, else fg_hex)
        dot_color = fg_hex
        for acc_hex in (theme.accent_colors or []):
            acc_rgb = _parse_hex(acc_hex)
            if acc_rgb and _contrast_ratio(acc_rgb, bg_rgb) >= 2.6:
                dot_color = acc_hex.upper()
                break
        out['text'] = '\n'.join(cleaned)
        if out['text'] != orig_source_text and 'bullet_prefix_to_native' not in override_reasons:
            override_reasons.append('bullet_prefix_to_native')
        out['paragraphs'] = [
            {
                'text': line_txt if line_txt.startswith(('\u2009', ' ')) else ('\u2009' + line_txt),
                'font': {'latin': latin_font, 'ea': ea_font, 'size_pt': size_pt},
                'bold': False,
                'color': fg_hex,
                'align': 'left',
                'line_spacing_pt': line_spacing,
                'space_before_pt': 0.0,
                'space_after_pt': after_pt,
                **({'bullet': {'char': '•', 'color': dot_color, 'size_pct': 130}} if is_b or tb.is_bullet_list else {}),
            }
            for line_txt, is_b in bullet_lines if line_txt
        ]
    else:
        out['text'] = '\n'.join(raw_lines_txt)
        if len(raw_lines_txt) > 1:
            out['line_spacing_pt'] = round(size_pt * 1.35, 1)
            if source_pitch_pt is not None:
                min_pitch = 0.9 if tb.role in ('section_tag', 'pill_label', 'card_title') else 1.08
                if min_pitch * size_pt <= source_pitch_pt <= 1.8 * size_pt:
                    # OCR edges are quantized in pixels. Round the upper limit
                    # outward so a partial point does not squeeze the next row.
                    out['line_spacing_pt'] = min(out['line_spacing_pt'], float(math.ceil(source_pitch_pt)))

    if out['text'] != orig_source_text:
        if not override_reasons:
            override_reasons.append('text_calibration')
        out['text_override_reason'] = ';'.join(override_reasons)
    return out


def _preserved_scenery_shells(source, lab, bp, parents, styles, decorations, ink, *, eligible_ids=None, content_source: np.ndarray | None = None):
    """Keep difficult text-bearing scenery surfaces only within the page plate budget."""
    if bp.background.mode != 'scenery_cleanplate':
        return []
    from ..scorecard import content_mask

    height, width = source.shape[:2]

    def roi(box, pad=0):
        x, y, w, h = box
        return np.s_[
            max(0, round(y) - pad) : max(0, min(height, round(y + h) + pad)),
            max(0, round(x) - pad) : max(0, min(width, round(x + w) + pad)),
        ]

    excluded = np.zeros((height, width), bool) if ink is None else ink.copy()
    content = content_mask(content_source if content_source is not None else source)
    for box in bp.background.scenery_keep_bboxes:
        content[roi(box)] = False
    owners = np.zeros(content.shape, np.int16)
    for item in bp.text_blocks:
        owners[roi(item.bbox)] += 1
    for asset in bp.visual_assets:
        occupied = np.zeros_like(content)
        occupied[roi(asset.bbox)] = True
        if asset.asset_kind == 'hero_cutout':
            # The extractor clips lower overlaid panels out of a hero's alpha.
            ax, ay, aw, ah = asset.bbox
            for panel in bp.shapes:
                x, y, w, h = panel.bbox
                if (
                    panel.role in ('card', 'subcard', 'banner', 'header_pill')
                    and panel.fill_mode != 'none'
                    and y >= ay + 0.48 * ah
                    and w >= 0.30 * aw
                ):
                    occupied[roi(panel.bbox, 5)] = False
        owners += occupied
        excluded |= occupied
    # Preserve the native row containers required for transparent table promotion.
    table_hosts = set()
    rows_by_host = {}
    for divider in bp.shapes:
        if divider.role == 'divider_line' and divider.bbox[3] > 3 * divider.bbox[2]:
            row = parents.get(divider.id) or divider.parent_id
            if row and parents.get(row):
                rows_by_host.setdefault(parents[row], set()).add(row)
    for host, rows in rows_by_host.items():
        if len(rows) >= 3:
            table_hosts.update(rows)
            table_hosts.add(host)

    lineage = {}
    shape_parents = {s.id: {s.parent_id, parents.get(s.id)} - {None} for s in bp.shapes}
    for sid, direct in shape_parents.items():
        ancestors = set()
        pending = list(direct)
        while pending:
            ancestor = pending.pop()
            if ancestor not in ancestors:
                ancestors.add(ancestor)
                pending.extend(shape_parents.get(ancestor, ()))
        lineage[sid] = ancestors

    candidates = []
    movable_shells = set()
    sibling_residuals = {}
    for shape in bp.shapes:
        box = shape.bbox
        area = roi(box)
        if shape.fill_mode != 'none' and shape.geometry != 'line':
            owners[area] += 1
        if eligible_ids is not None and shape.id not in eligible_ids:
            continue
        if (
            shape.fill_mode == 'none'
            or shape.geometry == 'line'
            or shape.role not in ('card', 'subcard', 'banner', 'header_pill', 'section_tag')
        ):
            continue
        children = [
            t
            for t in bp.text_blocks
            if not t.intrinsic
            and t.role != 'badge_symbol'
            and (parents.get(t.id) == shape.id or t.parent_id == shape.id)
        ]
        if (
            shape.id in table_hosts
            or not children
            or any(
                a.asset_kind in ('photo', 'embedded_ui') and (a.parent_id == shape.id or _center_in(a.bbox, box))
                for a in bp.visual_assets
            )
        ):
            continue
        if any(s.role == 'accent_bar' and parents.get(s.id) == shape.id for s in bp.shapes) and len(children) >= 4:
            continue  # leave candidates for chart/table promotion
        x, y, w, h = box
        patch = source[area].astype(float)
        ph, pw = patch.shape[:2]
        specular = False
        if shape.role == 'card' and min(ph, pw) >= 12:
            yy, xx = np.mgrid[:ph, :pw]
            valid = ~excluded[area]
            design = np.stack([np.ones_like(xx), xx/max(1, pw), yy/max(1, ph)], axis=-1)
            if valid.sum() >= 24:
                coef = np.linalg.lstsq(design[valid], patch[valid], rcond=None)[0]
                residual = np.abs(patch[valid] - design[valid] @ coef).mean()
                rim_mask = (xx < 5) | (yy < 5) | (xx >= pw-5) | (yy >= ph-5)
                rim_values = lab[area][rim_mask & valid, 1:]
                if len(rim_values) >= 12:
                    span = np.linalg.norm(np.percentile(rim_values, 90, axis=0)-np.percentile(rim_values, 10, axis=0))
                    specular = residual >= 13.5 and span >= 18
                    sibling_residuals[shape.id] = residual >= 6.0 or span >= 10.0
        if specular:
            movable_shells.add(shape.id)
            candidates.append((1000.0, shape.id, area))
            continue
        frosted = shape.fill_mode == 'semi_transparent'
        on_hero = shape.role != 'card' and any(
            a.asset_kind == 'hero_cutout' and _inter(box, a.bbox) >= 0.10 * w * h for a in bp.visual_assets
        )
        if min(w, h) < 12 or not (frosted or on_hero):
            continue
        core = ~excluded[area].copy()
        core[:3] = core[-3:] = False
        core[:, :3] = core[:, -3:] = False
        if core.sum() < 24:
            continue

        # A neighboring cell is not evidence of this panel's backdrop or rim.
        boundary_excluded = excluded.copy()
        for other in bp.shapes:
            if other.id != shape.id and other.id not in lineage[shape.id] and shape.id not in lineage[other.id]:
                boundary_excluded[roi(other.bbox)] = True

        def samples(bb, *, boundary=True):
            sl = roi(bb)
            return lab[sl][~(boundary_excluded if boundary else excluded)[sl]]

        sides = [
            [x - 3, y + h * 0.2, 7, h * 0.6],
            [x + w - 3, y + h * 0.2, 7, h * 0.6],
            [x + w * 0.2, y - 3, w * 0.6, 7],
            [x + w * 0.2, y + h - 3, w * 0.6, 7],
        ]
        outer = [
            [x - 9, y + h * 0.2, 5, h * 0.6],
            [x + w + 4, y + h * 0.2, 5, h * 0.6],
            [x + w * 0.2, y - 9, w * 0.6, 5],
            [x + w * 0.2, y + h + 4, w * 0.6, 5],
        ]
        inner = [
            [x + 5, y + h * 0.2, 4, h * 0.6],
            [x + w - 9, y + h * 0.2, 4, h * 0.6],
            [x + w * 0.2, y + 5, w * 0.6, 4],
            [x + w * 0.2, y + h - 9, w * 0.6, 4],
        ]
        rim = np.concatenate([samples(b) for b in sides])
        surround = np.concatenate([samples(b) for b in outer])
        if min(len(rim), len(surround)) < 12:
            continue
        outside = np.median(surround, axis=0)
        inside = np.median(lab[area][core], axis=0)
        hh, ww = core.shape
        analytic = _render_analytic_style_patch(ww, hh, styles[shape.id], lab_to_rgb(outside))
        mae = np.abs(analytic[core] - source[area][core]).mean()
        de90 = np.percentile(delta_e_cie2000(rgb_to_lab(analytic)[core], lab[area][core]), 90)
        steps = [
            float(delta_e_cie2000(np.median(a, axis=0), np.median(b, axis=0)))
            for ib, ob in zip(inner, outer)
            if len(a := samples(ib, boundary=False)) >= 6 and len(b := samples(ob)) >= 6
        ]
        open_edge = len(steps) >= 2 and min(steps) < 2.8 and max(steps) >= 2.8 and max(steps) - min(steps) >= 1.6
        glow = np.percentile(rim[:, 0], 85) >= max(inside[0], outside[0]) + 1.6
        mismatch = mae >= 11 or de90 >= 9.5
        # A specified vivid linear surface with an independently visible boundary remains native.
        if (
            shape.host_id
            and shape.fill_mode == 'linear_gradient'
            and shape.role in ('banner', 'header_pill', 'section_tag')
            and styles[shape.id].get('fill_gradient')
            and measure_boundary_de2000(lab, box, ink) >= 6.5
        ):
            continue
        text_area = sum(_inter(box, t.bbox) for t in children)
        if (
            shape.fill_mode == 'semi_transparent'
            and text_area >= 0.5 * w * h
            and (w * h <= 1.65 * text_area or h <= 68)
            and measure_boundary_de2000(lab, box, ink) < 6.5
        ):
            candidates.append((float(mae + de90), shape.id, area))
            continue
        if (mae <= 1.0 and de90 <= 1.0) or (mae <= 4.5 and de90 <= 3.8 and not glow and not open_edge):
            continue
        if (
            frosted
            and (
                open_edge
                or mismatch
                or glow
                and (
                    mae >= 6
                    or de90 >= 5
                    or decorations.get(shape.id, {}).get('diagnostic') == 'unfitted_shadow_gap'
                )
            )
        ) or (on_hero and mae >= 18 and de90 >= 14):
            candidates.append((float(mae + de90), shape.id, area))
    total = max(1, int(content.sum()))
    plate = int((content & (owners == 0)).sum())
    accepted = []
    for _, sid, area in sorted(candidates, key=lambda item: -item[0]):
        extra = int((content[area] & (owners[area] == 1)).sum())
        if sid in movable_shells or (plate + extra) / total <= 0.32:
            owners[area] -= 1
            plate += extra
            accepted.append(sid)
    initial = set(accepted)
    cards = [s for s in bp.shapes if s.role == 'card']
    for shape in cards:
        if shape.id in initial or not sibling_residuals.get(shape.id):
            continue
        siblings = [s for s in cards if s.id in initial and
                    ((shape.grid_group and shape.grid_group == s.grid_group) or
                     (abs(shape.bbox[1] - s.bbox[1]) <= .25 * max(shape.bbox[3], s.bbox[3])
                      and .55 <= shape.bbox[2] / max(1, s.bbox[2]) <= 1.85
                      and .55 <= shape.bbox[3] / max(1, s.bbox[3]) <= 1.85))]
        if len(siblings) < 2:
            continue
        area = roi(shape.bbox)
        extra = int((content[area] & (owners[area] == 1)).sum())
        if (plate + extra) / total <= .32:
            owners[area] -= 1
            plate += extra
            accepted.append(shape.id)
    return accepted


def _detect_line_multicolor_runs(
    crop_rgb: np.ndarray,
    crop_lab: np.ndarray,
    bg_lab: np.ndarray,
    txt: str,
    base_hex: str,
    bold_flag: bool,
    *,
    bg_lab_field: np.ndarray | None = None,
    surface_rgb=None,
    ink_mask=None,
    size_pt=16.0,
) -> list[dict] | None:
    """Detect highlight color spans inside a single-line image band in CIELAB."""
    if '\n' in txt or not 2 <= len(txt.strip()) <= 38 or txt.lstrip().startswith(('•', '·')):
        return None
    eff_bg_lab = bg_lab_field if bg_lab_field is not None else bg_lab
    de = delta_e_cie2000(crop_lab, eff_bg_lab)
    ink_m = de >= 16.0
    surface_rgb = lab_to_rgb(bg_lab) if surface_rgb is None else surface_rgb
    surface_lab = rgb_to_lab(surface_rgb)
    ink_m &= delta_e_cie2000(crop_lab, surface_lab) >= 18
    if ink_mask is not None and np.count_nonzero(ink_mask & ink_m) >= max(8, 0.20 * ink_m.sum()):
        ink_m &= ink_mask

    def readable(color):
        rgb = _parse_hex(color)
        if rgb is None:
            return False
        de_s = float(delta_e_cie2000(rgb_to_lab(rgb), surface_lab))
        min_cr = 2.35 if (size_pt >= 18 or de_s >= 34.0) else 2.85
        return _contrast_ratio(rgb, surface_rgb) >= min_cr and de_s >= 22.0

    cols_with_ink = np.nonzero(ink_m.sum(axis=0) >= 1)[0]
    if len(cols_with_ink) < 12:
        return None
    ix0, ix1 = int(cols_with_ink[0]), int(cols_with_ink[-1]) + 1
    ems = [_estimate_em(ch) for ch in txt]
    tot_em = max(0.5, sum(ems))
    span_w = float(max(1, ix1 - ix0))

    char_rgb: list[np.ndarray | None] = []
    char_lab: list[np.ndarray | None] = []
    char_bg_rgb: list[np.ndarray | None] = []
    acc = 0.0
    for ch, em in zip(txt, ems):
        cx0 = ix0 + int(round((acc / tot_em) * span_w))
        acc += em
        cx1 = ix0 + int(round((acc / tot_em) * span_w))
        cx1 = max(cx0 + 1, min(ix1, cx1))
        if ch.isspace():
            char_rgb.append(None)
            char_lab.append(None)
            char_bg_rgb.append(None)
            continue
        sub_m = ink_m[:, cx0:cx1]
        if int(sub_m.sum()) < 4:
            char_rgb.append(None)
            char_lab.append(None)
            char_bg_rgb.append(None)
            continue
        pts_c = crop_rgb[:, cx0:cx1][sub_m]
        d_c = de[:, cx0:cx1][sub_m]
        strong_m = d_c >= np.percentile(d_c, 45)
        med_c = np.median(pts_c[strong_m] if int(strong_m.sum()) >= 2 else pts_c, axis=0)
        col_bg = lab_to_rgb(
            np.median(eff_bg_lab[:, cx0:cx1], axis=(0, 1))
            if eff_bg_lab.ndim == 3
            else bg_lab
        )
        char_rgb.append(med_c)
        char_lab.append(rgb_to_lab(med_c))
        char_bg_rgb.append(col_bg)

    valid_labs = [c for c in char_lab if c is not None]
    if len(valid_labs) < 2:
        return None
    base_lab = np.median(np.vstack(valid_labs), axis=0)
    distant = max(valid_labs, key=lambda c: float(delta_e_cie2000(c, base_lab)))
    if float(delta_e_cie2000(base_lab, distant)) < 20:
        return None
    is_hi = [bool(c is not None and float(delta_e_cie2000(c, distant)) < float(delta_e_cie2000(c, base_lab))) for c in char_lab]
    if sum(is_hi) < 1 or sum(is_hi) == len(valid_labs):
        return None

    non_hi_rgbs = [char_rgb[i] for i in range(len(txt)) if not is_hi[i] and char_rgb[i] is not None]
    non_hi_hex = _rgb_to_hex(np.median(np.vstack(non_hi_rgbs), axis=0)) if non_hi_rgbs else base_hex

    if not readable(non_hi_hex):
        if not readable(base_hex):
            return None
        non_hi_hex = base_hex
    for idx in range(1, len(txt) - 1):
        if txt[idx].isspace() and is_hi[idx - 1] and is_hi[idx + 1]:
            is_hi[idx] = True

    runs: list[dict] = []
    cur_buf: list[str] = []
    cur_hi = is_hi[0]
    hi_rgbs: list[np.ndarray] = []
    hi_bgs: list[np.ndarray] = []

    def _flush_run(r_txt: str, r_hi: bool, r_rgbs: list[np.ndarray], r_bgs: list[np.ndarray]) -> None:
        if r_hi and r_rgbs:
            cand_rgb_f = np.median(np.vstack(r_rgbs), axis=0)
            cand_rgb_t = (int(round(cand_rgb_f[0])), int(round(cand_rgb_f[1])), int(round(cand_rgb_f[2])))
            if r_bgs:
                bg_f = np.median(np.vstack(r_bgs), axis=0)
                bg_t = (int(round(bg_f[0])), int(round(bg_f[1])), int(round(bg_f[2])))
                de_local = float(delta_e_cie2000(rgb_to_lab(cand_rgb_f), rgb_to_lab(bg_f)))
                min_cr_local = 2.35 if (size_pt >= 18 or de_local >= 34.0) else 2.85
                if _contrast_ratio(cand_rgb_t, bg_t) < min_cr_local or de_local < 22.0:
                    run_col = non_hi_hex
                else:
                    run_col = _rgb_to_hex(cand_rgb_f)
            else:
                run_col = _rgb_to_hex(cand_rgb_f)
        else:
            run_col = non_hi_hex
        if not readable(run_col):
            run_col = non_hi_hex
        if runs and runs[-1]['color'] == run_col:
            runs[-1]['text'] += r_txt
        else:
            runs.append({'text': r_txt, 'color': run_col, 'bold': bold_flag})

    for idx, ch in enumerate(txt):
        if is_hi[idx] != cur_hi and cur_buf:
            _flush_run(''.join(cur_buf), cur_hi, hi_rgbs, hi_bgs)
            cur_buf = []
            hi_rgbs = []
            hi_bgs = []
            cur_hi = is_hi[idx]
        cur_buf.append(ch)
        if is_hi[idx] and char_rgb[idx] is not None:
            hi_rgbs.append(char_rgb[idx])  # type: ignore[arg-type]
            if char_bg_rgb[idx] is not None:
                hi_bgs.append(char_bg_rgb[idx])  # type: ignore[arg-type]
    if cur_buf:
        _flush_run(''.join(cur_buf), cur_hi, hi_rgbs, hi_bgs)

    if len(runs) >= 4 and size_pt < 28:
        non_hi_lab = rgb_to_lab(_parse_hex(non_hi_hex))
        for run in runs:
            if run['color'] != non_hi_hex:
                color_lab = rgb_to_lab(_parse_hex(run['color']))
                if np.linalg.norm(color_lab[1:]) < 22 or delta_e_cie2000(color_lab, non_hi_lab) < 24:
                    return None
    if len(runs) >= 2 and any(r['color'] != non_hi_hex for r in runs) and ''.join(r['text'] for r in runs) == txt:
        return runs
    return None


def _detect_multicolor_runs(
    source_rgb: np.ndarray,
    text_node: dict,
    enclosing_style: dict | None,
    *,
    src_lab: np.ndarray | None = None,
    enclosing_bbox: Sequence[float] | None = None,
    fg_ink_mask=None,
) -> list[dict] | None:
    """Detect highlight color spans on single-line text (or populate per-paragraph `runs` on multi-line)."""
    bb = text_node.get('source_text_bbox') or text_node.get('bbox')
    if not bb or len(bb) != 4:
        return None
    h_img, w_img = source_rgb.shape[:2]
    x0, y0 = max(0, int(math.floor(bb[0]))), max(0, int(math.floor(bb[1])))
    x1, y1 = min(w_img, int(math.ceil(bb[0] + bb[2]))), min(h_img, int(math.ceil(bb[1] + bb[3])))
    if x1 <= x0 + 24 or y1 <= y0 + 8:
        return None

    lab_full = src_lab if src_lab is not None else rgb_to_lab(source_rgb)
    crop_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32)
    crop_lab = lab_full[y0:y1, x0:x1]

    p_y0 = max(0, int(math.floor(float(enclosing_bbox[1])))) if enclosing_bbox else 0
    p_y1 = min(h_img, int(math.ceil(float(enclosing_bbox[1]) + float(enclosing_bbox[3])))) if enclosing_bbox else h_img
    top_y0 = max(p_y0, y0 - 4)
    bot_y1 = min(p_y1, y1 + 4)
    rim_top = lab_full[top_y0:y0, x0:x1] if y0 > top_y0 else crop_lab[:2, :, :]
    rim_bot = lab_full[y1:bot_y1, x0:x1] if bot_y1 > y1 else crop_lab[-2:, :, :]
    top_flat = rim_top.reshape(-1, 3)
    bot_flat = rim_bot.reshape(-1, 3)
    top_span = float(delta_e_cie2000(np.percentile(top_flat, 90, axis=0), np.percentile(top_flat, 10, axis=0)))
    bot_span = float(delta_e_cie2000(np.percentile(bot_flat, 90, axis=0), np.percentile(bot_flat, 10, axis=0)))
    # If one rim grazes an underline/accent bar while the opposite rim is clean, trust the clean rim.
    if top_span <= 14.0 and bot_span >= 24.0:
        clean_rim_2d = rim_top
    elif bot_span <= 14.0 and top_span >= 24.0:
        clean_rim_2d = rim_bot
    else:
        clean_rim_2d = np.concatenate([rim_top, rim_bot], axis=0)
    rim = clean_rim_2d.reshape(-1, 3)
    rim_col_med = np.median(clean_rim_2d, axis=0)
    rim_span = float(delta_e_cie2000(np.percentile(rim, 90, axis=0), np.percentile(rim, 10, axis=0)))
    has_grad_bg = bool(enclosing_style and enclosing_style.get('fill_gradient')) or rim_span >= 10.0
    bg_lab_field: np.ndarray | None = None
    if has_grad_bg:
        bg_lab_field = np.broadcast_to(rim_col_med[None, :, :], crop_lab.shape).copy()
        bg_lab = np.median(rim, axis=0)
    else:
        bg_rgb = None
        if enclosing_style and enclosing_style.get('fill') and enclosing_style.get('fill') != 'none':
            bg_rgb = _parse_hex(str(enclosing_style['fill']))
        if bg_rgb is not None:
            bg_lab = rgb_to_lab(np.asarray(bg_rgb, dtype=np.float32))
        else:
            bg_lab = np.median(rim, axis=0)

    txt = str(text_node.get('text', ''))
    base_hex = str(text_node.get('color') or 'FFFFFF').upper()
    bold_flag = bool(text_node.get('bold', False))

    ink_crop = fg_ink_mask[y0:y1, x0:x1] if fg_ink_mask is not None else None
    run_args = dict(
        surface_rgb=text_node.get('_surface_bg_rgb'), size_pt=text_node.get('font', {}).get('size_pt', 16)
    )
    if 'paragraphs' in text_node:
        paras = text_node['paragraphs']
        n_p = len(paras)
        if n_p >= 1:
            bh_tot = y1 - y0
            for idx_p, p in enumerate(paras):
                py0 = int(round(idx_p * bh_tot / n_p))
                py1 = int(round((idx_p + 1) * bh_tot / n_p))
                if py1 - py0 >= 8:
                    sub_bg_f = bg_lab_field[py0:py1] if bg_lab_field is not None else None
                    pruns = _detect_line_multicolor_runs(
                        crop_rgb[py0:py1],
                        crop_lab[py0:py1],
                        bg_lab,
                        str(p.get('text', '')),
                        str(p.get('color', base_hex)).upper(),
                        bool(p.get('bold', bold_flag)),
                        bg_lab_field=sub_bg_f,
                        ink_mask=ink_crop[py0:py1] if ink_crop is not None else None,
                        **run_args,
                    )
                    if pruns:
                        p['runs'] = pruns
        return None

    if '\n' in txt:
        lines_t = txt.split('\n')
        n_l = len(lines_t)
        bh_tot = y1 - y0
        found_any = False
        per_line_runs: list[list[dict] | None] = []
        for idx_l, lt in enumerate(lines_t):
            ly0 = int(round(idx_l * bh_tot / n_l))
            ly1 = int(round((idx_l + 1) * bh_tot / n_l))
            sub_bg_f = bg_lab_field[ly0:ly1] if bg_lab_field is not None else None
            lruns = (
                _detect_line_multicolor_runs(
                    crop_rgb[ly0:ly1],
                    crop_lab[ly0:ly1],
                    bg_lab,
                    lt,
                    base_hex,
                    bold_flag,
                    bg_lab_field=sub_bg_f,
                    ink_mask=ink_crop[ly0:ly1] if ink_crop is not None else None,
                    **run_args,
                )
                if (ly1 - ly0 >= 8)
                else None
            )
            if lruns:
                found_any = True
            per_line_runs.append(lruns)
        if found_any and all(lt for lt in lines_t):
            lsp = float(text_node.get('line_spacing_pt') or round(float(text_node['font']['size_pt']) * 1.35, 1))
            text_node['paragraphs'] = [
                {
                    'text': lt,
                    'font': dict(text_node['font']),
                    'bold': bold_flag,
                    'color': base_hex,
                    'align': text_node.get('align', 'left'),
                    'line_spacing_pt': lsp,
                    **({'runs': lr} if lr else {}),
                }
                for lt, lr in zip(lines_t, per_line_runs)
            ]
        return None

    return _detect_line_multicolor_runs(
        crop_rgb,
        crop_lab,
        bg_lab,
        txt,
        base_hex,
        bold_flag,
        bg_lab_field=bg_lab_field,
        ink_mask=ink_crop,
        **run_args,
    )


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


def _font_peer_groups(bp, parent_of, nodes):
    clusters = _cluster_grid_siblings(bp.shapes)
    card_groups = {
        shape.id: group
        for group, shapes in clusters.items()
        for shape in shapes
        if shape.role in ('card', 'subcard', 'header_pill', 'section_tag')
    }
    rows = [sorted(row, key=lambda s: s.bbox[0]) for row in clusters.values()
            if all(s.role == row[0].role and s.role in ('card', 'subcard') for s in row)
            and max(s.bbox[1] for s in row) - min(s.bbox[1] for s in row) <= 12]
    rows.sort(key=lambda row: row[0].bbox[1])
    for index, lower in enumerate(rows):
        for upper in reversed(rows[:index]):
            if len(upper) != len(lower):
                continue
            if all(a.role == b.role and parent_of.get(a.id, a.parent_id) == parent_of.get(b.id, b.parent_id)
                   and 0 <= b.bbox[1] - a.bbox[1] - a.bbox[3] <= max(24, a.bbox[3])
                   and all(abs(a.bbox[i] - b.bbox[i]) <= 12 for i in (0, 2, 3))
                   for a, b in zip(upper, lower)):
                for shape in lower:
                    card_groups[shape.id] = card_groups[upper[0].id]
                break
    groups = {}
    for block in bp.text_blocks:
        parent = parent_of.get(block.id) or block.parent_id
        group = ('grid', block.grid_group) if block.grid_group else ('card', card_groups.get(parent))
        if not group[1]:
            group = ('parent', parent)
        if group[1]:
            groups.setdefault((*group, block.role), []).append(block.id)
    sizes = {node['id']: node['font']['size_pt'] for node in nodes if node.get('type', 'text') == 'text' and node.get('font')}
    result = []
    for ids in groups.values():
        members = [key for key in ids if key in sizes]
        points = [sizes[key] for key in members]
        if len(points) >= 2 and max(points) - min(points) <= max(4.0, 0.28 * median(points)):
            result.append(members)
    return result


def _set_text_size(node, size):
    node['font']['size_pt'] = size
    paragraphs = node.get('paragraphs', [])
    nested_runs = [run for para in paragraphs for run in para.get('runs', [])]
    for span in [*paragraphs, *node.get('runs', []), *nested_runs]:
        if 'font' in span:
            span['font']['size_pt'] = size


def _lock_measured_font_sizes(measured, bp, parent_of, locks):
    nodes = {n['id']: n for n in measured['text_nodes']}
    shapes = {s.id: s for s in bp.shapes}
    ceilings = {}
    for block in bp.text_blocks:
        node = nodes.get(block.id)
        parent = shapes.get(parent_of.get(block.id) or block.parent_id)
        if node and parent and block.role != 'main_title':
            count = max(1, sum(bool(line.strip()) for line in node['text'].splitlines()))
            ceilings[block.id] = max(0.1, math.floor(10 * parent.bbox[3] / (count * PX_PER_PT * 1.2)) / 10)
            if not _is_locked(locks, block.id, 'size_pt'):
                _set_text_size(node, min(ceilings[block.id], node['font']['size_pt']))
    groups = measured['font_peer_groups'] = _font_peer_groups(bp, parent_of, nodes.values())
    for ids in groups:
        peers = [nodes[k] for k in ids if k in nodes]
        if len(peers) < 2:
            continue
        locked = {n['font']['size_pt'] for n in peers if _is_locked(locks, n['id'], 'size_pt')}
        if len(locked) > 1:
            continue
        size = next(iter(locked)) if locked else round(median(n['font']['size_pt'] for n in peers), 1)
        for n in peers:
            size = min(size, ceilings.get(n['id'], size))
            if n.get('wrap', n.get('allow_wrap')) is False and n.get('text'):
                width_limit = n['bbox'][2] / max(1, _estimate_em(n['text']) * PX_PER_PT)
                size = min(size, max(n['font']['size_pt'], width_limit))
        for n in peers:
            if not _is_locked(locks, n['id'], 'size_pt'):
                _set_text_size(n, round(size, 1))


def _unify_text_siblings(
    text_nodes: list[dict],
    blueprint_texts: list[TextBlockSpec],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Standardize font sizes across same-`grid_group` or same-role text peers (honoring `locked_fields`)."""
    bp_map = {t.id: t for t in blueprint_texts}
    buckets: dict[str, list[dict]] = {}
    for tn in text_nodes:
        tb = bp_map.get(tn['id'])
        if tb and tb.grid_group:
            buckets.setdefault(f'tgg:{tb.grid_group}', []).append(tn)
        elif tb:
            buckets.setdefault(f'trole:{tb.role}', []).append(tn)

    for bkey, items in buckets.items():
        if len(items) < 2:
            continue
        sizes = [it['font']['size_pt'] for it in items]
        med = round(median(sizes), 1)
        limit = max(4.0, 0.28 * med) if bkey.startswith('tgg:') else max(3.5, 0.25 * med)
        if max(sizes) - min(sizes) <= limit:
            for it in items:
                if _is_locked(locked_fields, it['id'], 'size_pt'):
                    continue
                tb = bp_map[it['id']]
                if (med > it['font']['size_pt'] and tb.ocr_ids and '\n' in it['text']
                        and tb.role in ('section_tag', 'pill_label', 'card_title')):
                    continue
                it['font']['size_pt'] = med
                if 'paragraphs' in it:
                    for p in it['paragraphs']:
                        p['font']['size_pt'] = med
                        # Explicit spacing follows source rows independently
                        # of the type size shared by a group of labels.
                        p.setdefault('line_spacing_pt', round(med * 1.42, 1))


def _right_obstacle_limit_x(
    tn: dict,
    pid: str | None,
    p_sh: NativeShapeSpec | None,
    text_nodes: list[dict],
    bp: NativeSlideBlueprint,
    parent_of: dict[str, str],
    host_of: dict[str, str] | None,
    w_img: int,
    *,
    return_obstacle_only: bool = False,
) -> float:
    """Compute rightward horizontal limit for `tn` considering BOTH sibling `text_nodes` AND
    sibling `visual_assets` (`P06 va_photo_4`) / child `shapes`, plus exact container chords."""
    if p_sh is not None:
        _, p_right = _container_usable_chord_x(p_sh, tn['bbox'][1], tn['bbox'][1] + tn['bbox'][3], pad_x=8.0)
    else:
        p_right = float(w_img - 8)

    hosted_set: set[str] = set()
    if host_of:
        cur_h = host_of.get(tn['id'])
        while cur_h and cur_h not in hosted_set:
            hosted_set.add(cur_h)
            cur_h = host_of.get(cur_h)

    ty0, ty1 = float(tn['bbox'][1]), float(tn['bbox'][1] + tn['bbox'][3])
    tx0 = float(tn['bbox'][0])
    obs_limit = float('inf')

    for o in text_nodes:
        if o is tn or parent_of.get(o['id']) != pid:
            continue
        if (min(ty1, o['bbox'][1] + o['bbox'][3]) - max(ty0, o['bbox'][1])) >= 4.0 and o['bbox'][0] > tx0 + 10.0:
            obs_limit = min(obs_limit, float(o['bbox'][0]) - 6.0)

    # Check ALL sibling visual assets (photos, embedded_ui, icons, logos) — fixes P06 text-into-photo overflow!
    src_tb = tn.get('source_text_bbox')
    src_x0 = float(src_tb[0]) if src_tb and len(src_tb) == 4 else None
    src_x1 = float(src_tb[0] + src_tb[2]) if src_tb and len(src_tb) == 4 else None
    for va in bp.visual_assets:
        if va.id in hosted_set:
            continue
        same_scope = (parent_of.get(va.id) == pid) or (
            p_sh is not None and _inter(va.bbox, p_sh.bbox) >= 0.35 * max(1.0, va.bbox[2] * va.bbox[3])
        )
        if not same_scope:
            continue
        ov_y_va = min(ty1, va.bbox[1] + va.bbox[3]) - max(ty0, va.bbox[1])
        min_ov_req = 4.0 if va.asset_kind in ('photo', 'embedded_ui', 'hero_cutout') else max(8.0, 0.40 * min(ty1 - ty0, float(va.bbox[3])))
        spans_over_icon = (
            va.asset_kind == 'icon'
            and src_x0 is not None
            and src_x1 is not None
            and src_x0 + 4.0 < float(va.bbox[0])
            and float(va.bbox[0] + va.bbox[2]) + 4.0 < src_x1
        )
        if not spans_over_icon and ov_y_va >= min_ov_req and va.bbox[0] > tx0 + 10.0:
            pad_va = 10.0 if va.asset_kind in ('photo', 'embedded_ui', 'hero_cutout') else 6.0
            obs_limit = min(obs_limit, float(va.bbox[0]) - pad_va)

    for s2 in bp.shapes:
        if (p_sh is not None and s2.id == p_sh.id) or s2.id in hosted_set or s2.role == 'outer_group_frame':
            continue
        if parent_of.get(s2.id) != pid:
            continue
        if (min(ty1, s2.bbox[1] + s2.bbox[3]) - max(ty0, s2.bbox[1])) >= 4.0 and s2.bbox[0] > tx0 + 10.0:
            obs_limit = min(obs_limit, float(s2.bbox[0]) - 8.0)

    if return_obstacle_only:
        return obs_limit
    return min(p_right, obs_limit)


def _align_text_grid(
    text_nodes: list[dict],
    bp: NativeSlideBlueprint,
    parent_of: dict[str, str],
    slide_size: tuple[int, int],
    shape_styles: dict[str, dict] | None = None,
    *,
    host_of: dict[str, str] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Enforce exact column X, row Y, and composite row symmetry across text nodes while
    strictly respecting accent bars, sibling photos (`P06`), ellipse chords (`P05`), and `locked_fields`."""
    w_img, h_img = slide_size
    tb_map = {t.id: t for t in bp.text_blocks}
    shape_map = {s.id: s for s in bp.shapes}

    # 1. Header subtitle / main_title left alignment with vertical accent-bar guard
    accent_bars = [s.bbox for s in _collect_accent_bars(bp.shapes) if s.bbox[2] <= 26.0 and s.bbox[3] >= 16.0]
    titles = [t for t in text_nodes if tb_map.get(t['id']) and tb_map[t['id']].role == 'main_title' and t['bbox'][1] < 240]
    subs = [t for t in text_nodes if tb_map.get(t['id']) and tb_map[t['id']].role == 'subtitle' and t['bbox'][1] < 260]
    if len(titles) == 1 and len(subs) == 1 and not _is_locked(locked_fields, subs[0]['id'], 'bbox'):
        if abs(titles[0]['bbox'][0] - subs[0]['bbox'][0]) <= 36.0:
            bars_on_sub = [
                ab for ab in accent_bars
                if (min(subs[0]['bbox'][1] + subs[0]['bbox'][3], ab[1] + ab[3]) - max(subs[0]['bbox'][1], ab[1])) >= 6.0
                and (titles[0]['bbox'][0] - 8.0) <= ab[0] <= (subs[0]['bbox'][0] + 12.0)
            ]
            if not bars_on_sub:
                subs[0]['bbox'][0] = titles[0]['bbox'][0]
            else:
                bar = bars_on_sub[0]
                subs[0]['bbox'][0] = max(subs[0]['bbox'][0], round(bar[0] + bar[2] + 12.0, 1))

    # 2. Composite homePlate row cards (strictly single-row horizontal bar cards; top-corner
    # header ribbons on tall multi-row cards keep their own height & center only their own label)
    home_tags = [s for s in bp.shapes if s.role == 'arrow_tag' and s.geometry == 'homePlate']
    row_bar_tag_ids: set[str] = set()
    all_hp_titles: list[dict] = []
    for card in [s for s in bp.shapes if s.role == 'card']:
        cx0, cy0, cw, ch = card.bbox
        row_tags = [
            at for at in home_tags
            if _is_row_bar_homeplate(at, card) and (
                parent_of.get(at.id) == card.id or (
                    at.bbox[2] <= 0.72 * cw
                    and (min(at.bbox[1] + at.bbox[3], cy0 + ch) - max(at.bbox[1], cy0)) >= 0.45 * at.bbox[3]
                    and (min(at.bbox[0] + at.bbox[2], cx0 + cw) - max(at.bbox[0], cx0)) >= 0.50 * at.bbox[2]
                )
            )
        ]
        if not row_tags:
            continue
        at = row_tags[0]
        row_bar_tag_ids.add(at.id)
        row_badges = [
            cb for cb in bp.shapes
            if cb.role == 'circle_badge'
            and abs((cb.bbox[1] + cb.bbox[3] * 0.5) - (cy0 + ch * 0.5)) <= 42.0
            and abs(cb.bbox[0] + cb.bbox[2] * 0.5 - cx0) <= cb.bbox[2] * 0.90
        ]
        title_left = (row_badges[0].bbox[0] + row_badges[0].bbox[2] + 10.0) if row_badges else (cx0 + 18.0)
        at_right = at.bbox[0] + at.bbox[2]
        child_tns = [tn for tn in text_nodes if parent_of.get(tn['id']) == card.id or parent_of.get(tn['id']) == at.id]
        for tn in child_tns:
            if _is_locked(locked_fields, tn['id'], 'bbox'):
                continue
            if tn['bbox'][0] < at_right - 15.0:
                tx = round(title_left, 1)
                tw = round(max(36.0, at_right - tx - 16.0), 1)
                tn['bbox'] = _clip_box([tx, cy0 + 4.0, tw, max(16.0, ch - 8.0)], w_img, h_img)
                tn['vertical_anchor'] = 'middle'
                if not _is_locked(locked_fields, tn['id'], 'align'):
                    tn['align'] = 'left'
                tn['wrap'] = False
                em_t = _estimate_em(str(tn['text']).strip())
                if not _is_locked(locked_fields, tn['id'], 'size_pt') and em_t * float(tn['font']['size_pt']) * PX_PER_PT > tw:
                    tn['font']['size_pt'] = round(max(14.0, tw / (em_t * PX_PER_PT)), 1)
                all_hp_titles.append(tn)
            else:
                src_x0 = float((tn.get('source_text_bbox') or tn['bbox'])[0])
                rx = round(max(src_x0, at_right + 14.0), 1)
                r_lim = _right_obstacle_limit_x(tn, card.id, card, text_nodes, bp, parent_of, host_of, w_img)
                rw = round(max(40.0, min(cx0 + cw - 10.0, r_lim) - rx), 1)
                tn['bbox'] = _clip_box([rx, cy0 + 4.0, rw, max(16.0, ch - 8.0)], w_img, h_img)
                tn['vertical_anchor'] = 'middle'

    if len(all_hp_titles) >= 2:
        min_hp_pt = round(min(float(t['font']['size_pt']) for t in all_hp_titles), 1)
        for t in all_hp_titles:
            if not _is_locked(locked_fields, t['id'], 'size_pt'):
                t['font']['size_pt'] = min_hp_pt

    # Center labels inside standalone / top-corner `homePlate` ribbons (`s_arch_tag`, `s_adv_tag`, `s_tag1..3_label`)
    for at in home_tags:
        if at.id in row_bar_tag_ids:
            continue
        at_kids = [tn for tn in text_nodes if parent_of.get(tn['id']) == at.id]
        has_at_ic = any(parent_of.get(a.id) == at.id for a in bp.visual_assets)
        if len(at_kids) == 1 and not has_at_ic and '\n' not in at_kids[0]['text'] and not _is_locked(locked_fields, at_kids[0]['id'], 'bbox'):
            cx_at0, cx_at1 = _container_usable_chord_x(at, at.bbox[1] + 2.0, at.bbox[1] + at.bbox[3] - 2.0, pad_x=6.0)
            tw_at = max(24.0, cx_at1 - cx_at0)
            at_kids[0]['bbox'] = _clip_box([cx_at0, at.bbox[1] + 2.0, tw_at, max(14.0, at.bbox[3] - 4.0)], w_img, h_img)
            if not _is_locked(locked_fields, at_kids[0]['id'], 'align'):
                at_kids[0]['align'] = 'center'
            at_kids[0]['vertical_anchor'] = 'middle'
            at_kids[0]['wrap'] = False
            em_at = _estimate_em(str(at_kids[0]['text']).strip())
            if not _is_locked(locked_fields, at_kids[0]['id'], 'size_pt') and em_at * float(at_kids[0]['font']['size_pt']) * PX_PER_PT > tw_at:
                at_kids[0]['font']['size_pt'] = round(max(12.0, tw_at / (em_at * PX_PER_PT)), 1)

    # 3. Dropdown rows (strict vertical row-band & left-icon clearance guards)
    for db in [s for s in bp.shapes if s.role == 'dropdown_box']:
        dx, dy, dw, dh = db.bbox
        pcard = shape_map.get(parent_of.get(db.id, ''))
        if pcard is not None:
            for tn in text_nodes:
                if _is_locked(locked_fields, tn['id'], 'bbox'):
                    continue
                if parent_of.get(tn['id']) != pcard.id:
                    continue
                if '\n' in str(tn.get('text') or '') or 'paragraphs' in tn:
                    continue
                src_bb = tn.get('source_text_bbox') or tn['bbox']
                sx0_t, sy0_t, sw_t, sh_t = [float(v) for v in src_bb]
                ov_y_db = min(sy0_t + sh_t, dy + dh) - max(sy0_t, dy)
                cy_diff_db = abs((sy0_t + 0.5 * sh_t) - (dy + 0.5 * dh))
                if not (
                    ov_y_db >= 0.45 * min(sh_t, dh)
                    and cy_diff_db <= max(14.0, 0.55 * dh)
                    and sx0_t < dx - 4.0
                    and (sx0_t + sw_t) <= dx + 12.0
                    and (dx - (sx0_t + sw_t)) <= 180.0
                ):
                    continue
                avail_lw = max(24.0, dx - sx0_t - 12.0)
                if pcard.bbox[3] > 2.0 * dh:
                    row_y0, row_h = dy + 1.0, max(16.0, dh - 2.0)
                else:
                    row_y0, row_h = pcard.bbox[1] + 4.0, max(16.0, pcard.bbox[3] - 8.0)
                tn['bbox'] = _clip_box([sx0_t, row_y0, avail_lw, row_h], w_img, h_img)
                tn['vertical_anchor'] = 'middle'
                tn['wrap'] = False
                em_l = _estimate_em(str(tn['text']).strip())
                if not _is_locked(locked_fields, tn['id'], 'size_pt') and em_l * float(tn['font']['size_pt']) * PX_PER_PT > avail_lw:
                    tn['font']['size_pt'] = round(max(12.0, avail_lw / (em_l * PX_PER_PT)), 1)
        left_db_icons = [
            a for a in bp.visual_assets
            if a.asset_kind == 'icon'
            and dx - 2.0 <= (a.bbox[0] + 0.5 * a.bbox[2]) <= dx + 0.35 * dw
            and dy - 2.0 <= (a.bbox[1] + 0.5 * a.bbox[3]) <= dy + dh + 2.0
        ]
        right_db_icons = [
            a for a in bp.visual_assets
            if a.asset_kind == 'icon'
            and (dx + 0.65 * dw) <= (a.bbox[0] + 0.5 * a.bbox[2]) <= dx + dw + 2.0
            and dy - 2.0 <= (a.bbox[1] + 0.5 * a.bbox[3]) <= dy + dh + 2.0
        ]
        in_x0 = max(dx + 16.0, max((ic.bbox[0] + ic.bbox[2] + 8.0 for ic in left_db_icons), default=dx + 16.0))
        in_x1 = min(dx + dw - 14.0, min((ic.bbox[0] - 6.0 for ic in right_db_icons), default=dx + dw - 38.0))
        in_w = max(40.0, in_x1 - in_x0)
        db_tns = [
            tn for tn in text_nodes
            if parent_of.get(tn['id']) == db.id
            or (
                dx - 6 <= tn['bbox'][0] + tn['bbox'][2] * 0.5 <= dx + dw + 6
                and dy - 6 <= tn['bbox'][1] + tn['bbox'][3] * 0.5 <= dy + dh + 6
            )
        ]
        for tn in db_tns:
            if _is_locked(locked_fields, tn['id'], 'bbox'):
                continue
            tn['bbox'] = _clip_box([in_x0, dy + 1.0, in_w, max(14.0, dh - 2.0)], w_img, h_img)
            if not _is_locked(locked_fields, tn['id'], 'align'):
                tn['align'] = 'left'
            tn['vertical_anchor'] = 'middle'
            tn['wrap'] = False

    # Lone short labels share the container's vertical axis and usable chord.
    for shape in bp.shapes:
        compact_card = shape.role in ('card', 'subcard') and shape.bbox[3] <= 200
        if not compact_card and shape.role not in ('circle_badge', 'header_pill', 'section_tag'):
            continue
        kids = [node for node in text_nodes if parent_of.get(node['id']) == shape.id]
        if len(kids) != 1:
            continue
        node = kids[0]
        label = tb_map[node['id']]
        lines = node['text'].splitlines()
        if (not 1 <= len(lines) <= 3 or label.is_bullet_list or label.role == 'bullet_list'
                or any(p.get('bullet') for p in node.get('paragraphs', []))
                or _is_locked(locked_fields, label.id, 'bbox')):
            continue
        if compact_card and node['align'] != 'center':
            continue
        peers, _ = _collect_sibling_obstacles_for_text(label, shape.id, shape, host_of or {}, parent_of, bp)
        if peers:
            continue
        sx, sy, sw, sh = shape.bbox
        pad_y = 4.0 if compact_card else 2.0
        y0, y1 = sy + pad_y, sy + sh - pad_y
        x0, x1 = _container_usable_chord_x(shape, y0, y1, pad_x=2.0)
        source = node.get('source_text_bbox') or node['bbox']
        ink_center = source[0] + source[2] / 2
        align = node['align']
        if not compact_card and not _is_locked(locked_fields, label.id, 'align'):
            align = _header_label_alignment(label, shape)
        if align == 'left':
            x0 = max(x0, source[0])
        elif align == 'right':
            x1 = min(x1, source[0] + source[2])
        elif (shape.role == 'header_pill' and abs(sx + sw / 2 - ink_center) >= 40
              and _is_horz_alpha_fade((shape_styles or {}).get(shape.id) or {})):
            label_width = min(max(source[2] + 32, 120), max(80, sx + sw - ink_center) * 2)
            x0 = max(sx + 4, min(sx + sw - label_width - 4, ink_center - label_width / 2))
            x1 = x0 + label_width
        node['bbox'] = _clip_box([x0, y0, max(12, x1-x0), max(12, y1-y0)], w_img, h_img)
        node['align'] = align
        node['vertical_anchor'] = 'middle'
        node['wrap'] = len(lines) > 1

    # 5. Cross-card Column X and Row Y grid snapping
    children_tns: dict[str, list[dict]] = {}
    for tn in text_nodes:
        pid = parent_of.get(tn['id'])
        if pid:
            children_tns.setdefault(pid, []).append(tn)

    for pid, kids in children_tns.items():
        if len(kids) >= 2:
            lefts = [t for t in kids if t['align'] == 'left' and not _is_locked(locked_fields, t['id'], 'bbox')]
            if len(lefts) >= 2 and (max(t['bbox'][0] for t in lefts) - min(t['bbox'][0] for t in lefts)) <= 22.0:
                snapped_x = round(median(t['bbox'][0] for t in lefts), 1)
                for t in lefts:
                    dx = snapped_x - t['bbox'][0]
                    t['bbox'][0] = snapped_x
                    t['bbox'][2] = round(max(20.0, t['bbox'][2] - dx), 1)

    groups = _cluster_grid_siblings(bp.shapes)
    for members in groups.values():
        cols: list[list[NativeShapeSpec]] = []
        for m in sorted(members, key=lambda s: s.bbox[0]):
            placed = False
            for c in cols:
                if abs(m.bbox[0] - c[0].bbox[0]) <= 12.0 and abs(m.bbox[2] - c[0].bbox[2]) <= 24.0:
                    c.append(m)
                    placed = True
                    break
            if not placed:
                cols.append([m])

        for col in cols:
            if len(col) < 2:
                continue
            col_tns = [t for m in col for t in children_tns.get(m.id, []) if t['align'] == 'left' and not _is_locked(locked_fields, t['id'], 'bbox')]
            x_slots: list[list[dict]] = []
            for t in sorted(col_tns, key=lambda n: n['bbox'][0]):
                placed = False
                for sl in x_slots:
                    if abs(t['bbox'][0] - sl[0]['bbox'][0]) <= 28.0:
                        sl.append(t)
                        placed = True
                        break
                if not placed:
                    x_slots.append([t])
            for sl in x_slots:
                if len(sl) < 2:
                    continue
                mx = round(median(t['bbox'][0] for t in sl), 1)
                for t in sl:
                    old_x1 = t['bbox'][0] + t['bbox'][2]
                    t['bbox'][0] = mx
                    t['bbox'][2] = round(max(24.0, old_x1 - mx), 1)

        rows: list[list[NativeShapeSpec]] = []
        for m in sorted(members, key=lambda s: s.bbox[1]):
            placed = False
            for r in rows:
                if abs(m.bbox[1] - r[0].bbox[1]) <= 12.0 and abs(m.bbox[3] - r[0].bbox[3]) <= 24.0:
                    r.append(m)
                    placed = True
                    break
            if not placed:
                rows.append([m])

        for row in rows:
            if len(row) < 2:
                continue
            by_trole: dict[str, list[dict]] = {}
            for m in row:
                for t in children_tns.get(m.id, []):
                    if _is_locked(locked_fields, t['id'], 'bbox'):
                        continue
                    tb = tb_map.get(t['id'])
                    by_trole.setdefault(tb.role if tb else 'body', []).append(t)
            for tlist in by_trole.values():
                if len(tlist) < 2:
                    continue
                ybands: list[list[dict]] = []
                for t in sorted(tlist, key=lambda n: n['bbox'][1]):
                    placed = False
                    for yb in ybands:
                        if abs(t['bbox'][1] - yb[0]['bbox'][1]) <= 28.0:
                            yb.append(t)
                            placed = True
                            break
                    if not placed:
                        ybands.append([t])
                for yb in ybands:
                    if len(yb) < 2:
                        continue
                    my = round(median(t['bbox'][1] for t in yb), 1)
                    mh = round(max(t['bbox'][3] for t in yb), 1)
                    for t in yb:
                        t['bbox'][1] = my
                        t['bbox'][3] = min(mh, round(float(h_img) - my, 1))

    # 6. Obstacle-aware width expansion (respects sibling photos `P06`, icons, and chords `P05`!)
    for tn in text_nodes:
        if _is_locked(locked_fields, tn['id'], 'bbox'):
            continue
        pid = parent_of.get(tn['id'])
        p_sh = shape_map.get(pid) if pid else None
        obs_lim = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img, return_obstacle_only=True)
        right_lim = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img)
        # Shrink an existing width ONLY when an actual sibling obstacle blocks it (`P06 va_photo_4`),
        # NEVER asymmetrically clipping a centered label against its own container `pad_x=8.0` wall!
        src_bb = tn.get('source_text_bbox')
        src_rx1 = (float(src_bb[0]) + float(src_bb[2])) if (src_bb and len(src_bb) == 4) else None
        if (
            math.isfinite(obs_lim)
            and not tn.get('_cross_card_spanning')
            and tn['bbox'][0] + tn['bbox'][2] > obs_lim + 1.0
            and obs_lim - tn['bbox'][0] >= 28.0
            and (src_rx1 is None or obs_lim >= src_rx1 - 12.0)
        ):
            tn['bbox'][2] = round(obs_lim - tn['bbox'][0], 1)

        is_single_src_line = (
            tn.get('align') == 'left'
            and '\n' not in tn['text']
            and 'paragraphs' not in tn
            and (
                not tn.get('wrap', False)
                or float((src_bb or tn['bbox'])[3]) <= 1.75 * float(tn['font']['size_pt']) * PX_PER_PT
            )
        )
        if is_single_src_line and not _is_locked(locked_fields, tn['id'], 'bbox'):
            est_em = _estimate_em(tn['text'])
            need_w = round(est_em * 1.06 * (tn['font']['size_pt'] * PX_PER_PT) + 16.0, 1)
            if tn['bbox'][2] < need_w and right_lim > tn['bbox'][0] + tn['bbox'][2]:
                tn['bbox'][2] = round(max(tn['bbox'][2], min(need_w, right_lim - tn['bbox'][0])), 1)

    body_fit_buckets: dict[str, list[dict]] = {}
    for tn in text_nodes:
        tb = tb_map.get(tn['id'])
        pid_f = parent_of.get(tn['id'])
        p_sh_f = shape_map.get(pid_f) if pid_f else None
        is_wrapped_in_card = bool(tn.get('wrap', True) and p_sh_f is not None and p_sh_f.role in ('card', 'subcard') and len(tn['text']) >= 12)
        if '\n' not in tn['text'] and 'paragraphs' not in tn and not is_wrapped_in_card:
            continue
        bk = f'grid:{tb.grid_group}' if tb and tb.grid_group else f'text:{tn["id"]}'
        body_fit_buckets.setdefault(bk, []).append(tn)

    fit_groups = []
    for bucket in body_fit_buckets.values():
        sizes = [tn['font']['size_pt'] for tn in bucket]
        if max(sizes) - min(sizes) > max(4.0, 0.28 * median(sizes)):
            fit_groups.extend([tn] for tn in bucket)
        else:
            fit_groups.append(bucket)
    for blist in fit_groups:
        fit_pt = None
        para_mult_override: float | None = None
        for tn in blist:
            lines_t = [ln for ln in tn['text'].splitlines() if ln.strip()]
            if not lines_t:
                continue
            max_em = max(_estimate_em(ln) for ln in lines_t)
            if max_em <= 1.0:
                continue
            cur_pt = tn['font']['size_pt']
            bullet_extra = 22.0 if 'paragraphs' in tn else 0.0
            has_explicit_breaks = ('\n' in tn['text']) or ('paragraphs' in tn)
            if has_explicit_breaks:
                need_w = max_em * 1.03 * (cur_pt * PX_PER_PT) + 14.0 + bullet_extra
                if need_w > tn['bbox'][2] and not _is_locked(locked_fields, tn['id'], 'bbox'):
                    pid = parent_of.get(tn['id'])
                    p_sh = shape_map.get(pid) if pid else None
                    right_lim = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img)
                    max_avail_w = max(tn['bbox'][2], right_lim - tn['bbox'][0])
                    if max_avail_w > tn['bbox'][2]:
                        tn['bbox'][2] = round(min(need_w, max_avail_w), 1)
                est_w = max_em * 1.01 * (cur_pt * PX_PER_PT) + bullet_extra
                if est_w > tn['bbox'][2] * 0.99:
                    raw_cand = round(((tn['bbox'][2] - bullet_extra) * 0.985) / (max_em * 1.01 * PX_PER_PT), 1)
                    cand_pt = max(8.5, round(cur_pt * 0.72, 1), min(round(cur_pt - 0.5, 1), raw_cand))
                    fit_pt = cand_pt if fit_pt is None else min(fit_pt, cand_pt)

            # Vertical fit check for wrapped multi-line & bullet-list bodies inside card/subcard
            pid = parent_of.get(tn['id'])
            p_sh = shape_map.get(pid) if pid else None
            if p_sh is not None and p_sh.role in ('card', 'subcard') and (len(lines_t) == 1 and tn.get('wrap', True) or len(lines_t) >= 2):
                eff_pt = fit_pt if fit_pt is not None else cur_pt
                if tn.get('paragraphs'):
                    line_pt = max(p.get('line_spacing_pt', eff_pt * 1.38)
                                  + p.get('space_before_pt', 0) + p.get('space_after_pt', 0)
                                  for p in tn['paragraphs'])
                else:
                    line_pt = eff_pt * 1.32
                line_px = line_pt * PX_PER_PT
                avail_h = (p_sh.bbox[1] + p_sh.bbox[3] - 6.0) - tn['bbox'][1]
                text_x, text_y, text_w, _ = tn['bbox']
                obstacles = [a for a in bp.visual_assets if a.asset_kind == 'icon']
                obstacles.extend(s for s in bp.shapes if s.role in ('subcard', 'dropdown_box', 'banner'))
                for sibling in obstacles:
                    sx, sy, sw, _ = sibling.bbox
                    if (parent_of.get(sibling.id) == pid and sy > text_y + 12.0
                            and min(text_x + text_w, sx + sw) > max(text_x, sx)):
                        avail_h = min(avail_h, sy - 6.0 - text_y)
                avail_h = max(avail_h, 24.0) if len(lines_t) >= 2 else max(avail_h, tn['bbox'][3])
                if avail_h >= min(line_px * 1.4, 28.0):
                    avail_w_text = max(24.0, tn['bbox'][2] - bullet_extra - 4.0)
                    est_rows = sum(
                        max(1, int(math.ceil((_estimate_em(ln) * 1.01 * (eff_pt * PX_PER_PT)) / avail_w_text)))
                        for ln in lines_t
                    )
                    if est_rows * line_px > avail_h + 4.0:
                        right_lim_v = _right_obstacle_limit_x(tn, pid, p_sh, text_nodes, bp, parent_of, host_of, w_img)
                        if not _is_locked(locked_fields, tn['id'], 'bbox') and right_lim_v > tn['bbox'][0] + tn['bbox'][2] + 4.0:
                            max_row_need = max(_estimate_em(ln) for ln in lines_t) * 1.03 * (eff_pt * PX_PER_PT) + bullet_extra + 10.0
                            tn['bbox'][2] = round(max(tn['bbox'][2], min(max_row_need, right_lim_v - tn['bbox'][0])), 1)
                            avail_w_text = max(24.0, tn['bbox'][2] - bullet_extra - 4.0)
                            est_rows = sum(
                                max(1, int(math.ceil((_estimate_em(ln) * 1.01 * (eff_pt * PX_PER_PT)) / avail_w_text)))
                                for ln in lines_t
                            )
                        if 'paragraphs' in tn and est_rows * (eff_pt * PX_PER_PT * 1.20) <= avail_h + 3.0:
                            para_mult_override = 1.20 if para_mult_override is None else min(para_mult_override, 1.20)
                            if not _is_locked(locked_fields, tn['id'], 'bbox'):
                                tn['bbox'][3] = round(max(tn['bbox'][3], avail_h), 1)
                        elif est_rows * line_px > avail_h + 4.0:
                            v_pt = max(9.5, round(cur_pt * 0.76, 1), round(eff_pt * (avail_h / max(1.0, est_rows * line_px)) * 0.97, 1))
                            if v_pt < cur_pt:
                                fit_pt = v_pt if fit_pt is None else min(fit_pt, v_pt)
                            if not _is_locked(locked_fields, tn['id'], 'bbox'):
                                tn['bbox'][3] = round(max(tn['bbox'][3], avail_h), 1)
        if fit_pt is not None or para_mult_override is not None:
            for tn in blist:
                if fit_pt is not None and not _is_locked(locked_fields, tn['id'], 'size_pt') and fit_pt < tn['font']['size_pt']:
                    tn['font']['size_pt'] = fit_pt
                    eff_m = para_mult_override if para_mult_override is not None else 1.40
                    if 'line_spacing_pt' in tn:
                        tn['line_spacing_pt'] = min(tn['line_spacing_pt'], round(fit_pt * min(1.32, eff_m), 1))
                    for p in tn.get('paragraphs', []):
                        p['font']['size_pt'] = fit_pt
                        p['line_spacing_pt'] = min(p['line_spacing_pt'], round(fit_pt * eff_m, 1))
                elif para_mult_override is not None:
                    cur_s = float(tn['font']['size_pt'])
                    for p in tn.get('paragraphs', []):
                        p['line_spacing_pt'] = min(p['line_spacing_pt'], round(cur_s * para_mult_override, 1))

    # Vertical anti-collision fit for top wrapped/multi-line canvas or intro subtitles
    for tn in text_nodes:
        tb_v = tb_map.get(tn['id'])
        if tb_v is None or tb_v.role not in ('body', 'subtitle') or 'paragraphs' in tn:
            continue
        ty0 = float(tn['bbox'][1])
        if not (tb_v.role == 'subtitle' or (ty0 < 0.30 * float(h_img) and float(tn['bbox'][2]) >= 0.40 * float(w_img))):
            continue
        if len(str(tn.get('text', '')).strip()) < 24 or not (tn.get('wrap', True) or '\n' in str(tn.get('text', ''))):
            continue
        if _is_locked(locked_fields, tn['id'], 'size_pt'):
            continue
        lines_v = [ln for ln in str(tn['text']).splitlines() if ln.strip()]
        if not lines_v:
            continue
        tx0, tx1 = float(tn['bbox'][0]), float(tn['bbox'][0] + tn['bbox'][2])
        tcx = 0.5 * (tx0 + tx1)
        pid_v = parent_of.get(tn['id'])
        p_sh_v = shape_map.get(pid_v) if pid_v else None
        bound_y1 = (p_sh_v.bbox[1] + p_sh_v.bbox[3] - 6.0) if p_sh_v is not None else float(h_img - 8)
        for obs in [*bp.shapes, *bp.visual_assets]:
            if getattr(obs, 'id', None) == pid_v or getattr(obs, 'role', None) == 'outer_group_frame':
                continue
            ob = obs.bbox
            if ob[1] >= ty0 + 24.0 and (min(tx1, ob[0] + ob[2]) - max(tx0, ob[0])) >= 80.0:
                tcy = ty0 + float(tn['bbox'][3]) * 0.5
                if not (ob[0] <= tcx <= ob[0] + ob[2] and ob[1] <= tcy <= ob[1] + ob[3]):
                    bound_y1 = min(bound_y1, float(ob[1]) - 6.0)
        avail_h_v = bound_y1 - ty0
        if not (36.0 <= avail_h_v < 320.0):
            continue
        avail_w_v = max(24.0, float(tn['bbox'][2]) - (22.0 if 'paragraphs' in tn else 0.0) - 6.0)

        def _rows_for(pt_val: float) -> int:
            return sum(max(1, int(math.ceil((_estimate_em(ln) * pt_val * PX_PER_PT * 1.05) / avail_w_v))) for ln in lines_v)

        cur_pt_v = float(tn['font']['size_pt'])
        min_pt_v = max(11.5, round(cur_pt_v * 0.70, 1))
        cand_v = cur_pt_v
        while cand_v > min_pt_v + 0.05 and _rows_for(cand_v) * (cand_v * PX_PER_PT * 1.36) > avail_h_v + 2.0:
            cand_v = round(max(min_pt_v, cand_v - 0.5), 1)
        if cand_v < cur_pt_v - 0.1:
            tn['font']['size_pt'] = cand_v
            if 'line_spacing_pt' in tn:
                tn['line_spacing_pt'] = round(cand_v * 1.32, 1)
            for p in tn.get('paragraphs', []):
                p['font']['size_pt'] = cand_v
                p['line_spacing_pt'] = round(cand_v * 1.36, 1)
            tn['bbox'][3] = round(min(float(tn['bbox'][3]), avail_h_v), 1)


def _deoverlap_sibling_texts(
    text_nodes: list[dict],
    slide_size: tuple[int, int],
    *,
    bp: NativeSlideBlueprint | None = None,
    parent_of: dict[str, str] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Resolve vertical/horizontal text-box collisions while preserving row symmetry and ellipse chords."""
    w_img, h_img = slide_size
    ordered = sorted(text_nodes, key=lambda t: (float(t['bbox'][1]), float(t['bbox'][0])))
    shape_map = {s.id: s for s in bp.shapes} if bp is not None else {}

    row_peers: dict[str, list[str]] = {}
    def clamp_parent_bottom(tn, old_y, old_h, collision_bottom=None):
        host = shape_map.get((parent_of or {}).get(tn['id']))
        if host is None or host.geometry == 'ellipse':
            return
        top, bottom = float(host.bbox[1]), float(host.bbox[1] + host.bbox[3])
        if old_y < top - 6.0 or old_y + old_h > bottom + 4.0:
            return
        max_y1 = bottom - 1.0
        n_lines = max(1, len(str(tn.get('text') or '').splitlines()))
        min_h = min(float(tn['bbox'][3]), max(16.0, float(tn['font']['size_pt']) * 1.42 * n_lines + 4.0))
        if tn['bbox'][1] + tn['bbox'][3] > max_y1:
            if max_y1 - tn['bbox'][1] >= min_h:
                tn['bbox'][3] = round(max_y1 - tn['bbox'][1], 2)
            elif collision_bottom is not None and max_y1 - min_h >= collision_bottom:
                tn['bbox'][1], tn['bbox'][3] = round(max_y1 - min_h, 2), round(min_h, 2)
    if bp is not None and parent_of is not None:
        by_role: dict[str, list[NativeShapeSpec]] = {}
        for s in bp.shapes:
            if s.role in ('card', 'subcard'):
                by_role.setdefault(s.role, []).append(s)
        for slist in by_role.values():
            rows: list[list[NativeShapeSpec]] = []
            for s in sorted(slist, key=lambda m: m.bbox[1]):
                placed = False
                for r in rows:
                    if abs(s.bbox[1] - r[0].bbox[1]) <= 12.0 and abs(s.bbox[3] - r[0].bbox[3]) <= 18.0:
                        r.append(s)
                        placed = True
                        break
                if not placed:
                    rows.append([s])
            for r in rows:
                if len(r) >= 2:
                    rids = [m.id for m in r]
                    for m in r:
                        row_peers[m.id] = rids

    for i in range(len(ordered)):
        a = ordered[i]
        ax, ay, aw, ah = [float(v) for v in a['bbox']]
        a_lines = max(1, len(a['text'].splitlines()))
        tight_ah = round(min(ah, max(16.0, a['font']['size_pt'] * 1.48 * a_lines + 4.0)), 2)
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            bx, by, bw, bh = [float(v) for v in b['bbox']]
            same_row = abs(ay + ah / 2 - by - bh / 2) <= .45 * min(ah, bh)
            if same_row:
                left, right = (a, b) if ax <= bx else (b, a)
                lx, ly, lw, lh = map(float, left['bbox'])
                rx, ry, rw, rh = map(float, right['bbox'])
                if lx < rx and not left.get('wrap', True) and rx - lx - lw < 16:
                    current_pt = float(left['font']['size_pt'])
                    original_pt = left.setdefault('_pre_deoverlap_pt', current_pt)
                    em = max((_estimate_em(line) for line in left['text'].splitlines()), default=0)
                    estimated = em * current_pt * PX_PER_PT * (1.06 if left.get('bold') else 1.0)
                    left_limit = float(w_img) - 4
                    left_parent = shape_map.get((parent_of or {}).get(left['id']))
                    if left_parent is not None:
                        left_limit = min(left_limit, left_parent.bbox[0] + left_parent.bbox[2] - 4)
                    if estimated > min(rx - 6, left_limit) - lx:
                        right_limit = float(w_img) - 4
                        parent = shape_map.get((parent_of or {}).get(right['id']))
                        if parent is not None:
                            right_limit = min(right_limit, parent.bbox[0] + parent.bbox[2] - 4)
                        for other in ordered:
                            ox, oy, ow, oh = other['bbox']
                            if other is not right and other is not left and ox > rx and abs(oy + oh / 2 - ry - rh / 2) <= .45 * min(oh, rh):
                                right_limit = min(right_limit, ox - 4)
                        if not _is_locked(locked_fields, right['id'], 'bbox'):
                            shift = max(0.0, min(24.0, estimated - (rx - lx - 6), right_limit - rx - rw))
                            rx += shift
                            right['bbox'][0] = rx
                        available = min(rx - 6, left_limit) - lx
                        if estimated > available and not _is_locked(locked_fields, left['id'], 'size_pt'):
                            _set_text_size(left, min(current_pt, max(8.0, .78 * original_pt, current_pt * available / estimated)))
                        if not _is_locked(locked_fields, left['id'], 'bbox'):
                            left['bbox'][2] = max(0.0, min(rx - 4, left_limit) - lx)
                ax, ay, aw, ah = map(float, a['bbox'])
                bx, by, bw, bh = map(float, b['bbox'])
            x_ov = min(ax + aw, bx + bw) - max(ax, bx)
            if x_ov <= 2.0:
                continue
            y_ov = (ay + ah) - by
            if y_ov <= 2.0:
                continue
            if abs((ay + ah * 0.5) - (by + bh * 0.5)) <= 0.45 * min(max(1.0, ah), max(1.0, bh)) and abs(ax - bx) >= 16.0:
                if ax < bx and not _is_locked(locked_fields, a['id'], 'bbox'):
                    aw = round(max(20.0, bx - ax - 4.0), 2)
                    a['bbox'][2] = aw
                elif bx <= ax and not _is_locked(locked_fields, b['id'], 'bbox'):
                    b['bbox'][2] = round(max(20.0, ax - bx - 4.0), 2)
                continue
            if x_ov < 0.45 * min(max(1.0, aw), max(1.0, bw)):
                continue
            if not _is_locked(locked_fields, a['id'], 'bbox'):
                a['bbox'][3] = tight_ah
                ah = tight_ah
            if ay + ah + 2.0 > by and not _is_locked(locked_fields, b['id'], 'bbox'):
                new_by = round(min(float(h_img) - bh, ay + ah + 3.0), 2)
                if new_by > by:
                    delta_y = new_by - by
                    b['bbox'][1] = new_by
                    if parent_of is not None:
                        b_pid = parent_of.get(b['id'])
                        p_sh_b = shape_map.get(b_pid) if b_pid else None
                        if p_sh_b is not None and p_sh_b.geometry == 'ellipse':
                            # Keep pushed text inside ellipse bottom chord (`P05`)
                            max_ey1 = p_sh_b.bbox[1] + p_sh_b.bbox[3] - max(5.0, 0.10 * p_sh_b.bbox[3])
                            if b['bbox'][1] + b['bbox'][3] > max_ey1:
                                b['bbox'][3] = round(max(14.0, max_ey1 - b['bbox'][1]), 2)
                            cx0_e, cx1_e = _container_usable_chord_x(p_sh_b, b['bbox'][1], b['bbox'][1] + b['bbox'][3], pad_x=6.0)
                            nx_e = max(b['bbox'][0], cx0_e)
                            nw_e = max(24.0, min(b['bbox'][0] + b['bbox'][2], cx1_e) - nx_e)
                            b['bbox'] = _clip_box([nx_e, b['bbox'][1], nw_e, b['bbox'][3]], w_img, h_img)
                        if b_pid and b_pid in row_peers:
                            for p_tn in ordered:
                                if p_tn is b or _is_locked(locked_fields, p_tn['id'], 'bbox'):
                                    continue
                                if parent_of.get(p_tn['id']) in row_peers[b_pid] and abs(p_tn['bbox'][1] - by) <= 4.0:
                                    old_y, old_h = p_tn['bbox'][1], p_tn['bbox'][3]
                                    p_tn['bbox'][1] = round(min(float(h_img) - p_tn['bbox'][3], p_tn['bbox'][1] + delta_y), 2)
                                    clamp_parent_bottom(p_tn, old_y, old_h)
                        clamp_parent_bottom(b, by, bh, ay + ah + 1.0)


def _enforce_ellipse_chord_bounds(
    text_nodes: list[dict],
    bp: NativeSlideBlueprint,
    parent_of: dict[str, str],
    slide_size: tuple[int, int],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Ensure every text node inside an `ellipse` container (`P05 sh_top_oval`) stays strictly
    within the rising ellipse chord at its vertical band (even after `lock_post_asset_alignment`)."""
    w_img, h_img = slide_size
    shape_map = {s.id: s for s in bp.shapes}
    for tn in text_nodes:
        if _is_locked(locked_fields, tn['id'], 'bbox'):
            continue
        pid = parent_of.get(tn['id'])
        p_sh = shape_map.get(pid) if pid else None
        if p_sh is None or p_sh.geometry != 'ellipse':
            continue
        text = str(tn.get('text') or '').strip()
        if p_sh.role == 'circle_badge' and (min(p_sh.bbox[2:]) < 72 or
                (len(text) <= 2 and not any('\u4e00' <= c <= '\u9fff' for c in text))):
            continue
        sx, sy, sw, sh = p_sh.bbox
        min_ey = sy + max(4.0, 0.10 * sh)
        max_ey1 = sy + sh - max(5.0, 0.10 * sh)
        tx, ty, tw, th = [float(v) for v in tn['bbox']]
        if ty < min_ey:
            ty = min_ey
        if ty + th > max_ey1:
            if max_ey1 - ty >= 16.0:
                th = max_ey1 - ty
            else:
                ty = max(min_ey, max_ey1 - min(th, max(16.0, 0.34 * sh)))
                th = max(14.0, max_ey1 - ty)
        cx0, cx1 = _container_usable_chord_x(p_sh, ty, ty + th, pad_x=8.0)
        nx = max(tx, cx0)
        nx1 = min(tx + tw, cx1)
        if nx1 - nx < 36.0:
            nx = cx0
            nx1 = cx1
        fitted_width = max(24.0, nx1 - nx)
        if tn.get('align') == 'center' or nx1 - nx < 24.0:
            nx = sx + sw / 2 - fitted_width / 2
        tn['bbox'] = _clip_box([nx, ty, fitted_width, th], w_img, h_img)


def _strip_glued_cjk_icon_prefixes(
    text_nodes: list[dict],
    extracted_assets: list[dict],
    *,
    photo_boxes: list[list[float]] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Strip single leading CJK char erroneously read by OCR over an adjacent icon."""
    icons = [a for a in extracted_assets if a.get('asset_kind') in ('icon', 'vector_icon')]
    if not icons:
        return
    for tn in text_nodes:
        if _is_locked(locked_fields, tn['id'], 'text'):
            continue
        reason = str(tn.get('text_override_reason') or '')
        if 'icon' in reason or 'glyph_strip' in reason or 'prefix_strip' in reason:
            continue
        txt = str(tn.get('text') or '').strip()
        if '\n' in txt or len(txt) < 4:
            continue
        ch0 = txt[0]
        if not ('\u4e00' <= ch0 <= '\u9fff'):
            continue
        src_bb = tn.get('source_text_bbox') or tn['bbox']
        # A modeled icon on a photo label can itself be transcribed as the first glyph.
        # Preserve continuous prose elsewhere, even when a provisional icon box drifts over it.
        on_photo = any(_center_in(src_bb, pb) for pb in (photo_boxes or ()))
        if '\u4e00' <= txt[1] <= '\u9fff' and not on_photo:
            continue
        sz = float((tn.get('font') or {}).get('size_pt') or 14.0)
        char_px_est = max(14.0, PX_PER_PT * sz)
        if len(txt) <= 5 and float(src_bb[2]) > (len(txt) + 0.75) * char_px_est:
            continue
        if tn.get('explicit_text') == txt and len(txt) <= 6 and ch0 not in ('小', '盘', '盒', '图', '圆', '口', '回', '田', '品', '器'):
            continue
        char_w = float(src_bb[2]) / max(1, len(txt))
        first_box = [float(src_bb[0]), float(src_bb[1]), char_w * 1.15, float(src_bb[3])]
        f_area = max(1.0, first_box[2] * first_box[3])
        if any(
            (min(first_box[1] + first_box[3], ic['bbox'][1] + ic['bbox'][3]) - max(first_box[1], ic['bbox'][1])) >= 0.55 * min(first_box[3], max(1.0, ic['bbox'][3]))
            and _inter(first_box, ic['bbox']) >= 0.35 * min(f_area, max(1.0, ic['bbox'][2] * ic['bbox'][3]))
            and (ic['bbox'][0] + ic['bbox'][2]) > (src_bb[0] + 2.0)
            for ic in icons
        ):
            stripped = txt[1:].lstrip()
            if not stripped:
                continue
            tag = 'photo_icon_glyph_strip' if on_photo else 'icon_glyph_prefix_strip'
            tn['text'] = stripped
            tn['text_override_reason'] = f'{reason};{tag}' if reason else tag
            if not _is_locked(locked_fields, tn['id'], 'bbox') and tn['bbox'][0] < first_box[0] + char_w * 0.7:
                shift = char_w
                tn['bbox'][0] = round(tn['bbox'][0] + shift, 1)
                tn['bbox'][2] = round(max(20.0, tn['bbox'][2] - shift), 1)


def _fit_nonwrapping_single_line_texts(
    measured: dict,
    slide_size: tuple[int, int],
    *,
    locked_fields: dict[str, set[str]] | None = None,
) -> None:
    """Widen or gently scale single-line non-wrapping text inside `dropdown_box`/`subcard`."""
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured['parent_of']
    shape_by_id = {s.id: s for s in bp.shapes}
    extracted = measured.get('extracted_assets') or [
        {'id': a.id, 'asset_kind': a.asset_kind, 'bbox': list(a.bbox)} for a in bp.visual_assets
    ]

    for tn in measured.get('text_nodes', []):
        txt = str(tn.get('text') or '').strip()
        if not txt or tn.get('wrap') or '\n' in txt:
            continue
        pid = parent_of.get(tn['id'])
        p_sh = shape_by_id.get(pid) if pid else None
        if (
            p_sh is None
            or (p_sh.role not in ('dropdown_box', 'subcard', 'header_pill', 'banner', 'section_tag', 'card', 'circle_badge') and p_sh.geometry != 'ellipse')
            or pid in measured.get('preserved_shell_shape_ids', ())
        ):
            continue
        sz = float(tn.get('font', {}).get('size_pt') or 14.0)
        if p_sh.role == 'circle_badge' and (min(p_sh.bbox[2:]) < 72 or
                (len(txt) <= 2 and not any('\u4e00' <= c <= '\u9fff' for c in txt))):
            continue
        est_w = PX_PER_PT * sz * _estimate_em(txt) + 8.0
        if (p_sh.bbox[2] <= 360 and tn.get('bold')
                and any('\u4e00' <= char <= '\u9fff' for char in txt)
                and (p_sh.role in ('subcard', 'header_pill', 'circle_badge', 'section_tag') or p_sh.geometry == 'ellipse')):
            est_w = PX_PER_PT * sz * _estimate_em(txt) * 1.10 + 8.0
        _, right_limit = _container_usable_chord_x(p_sh, tn['bbox'][1], tn['bbox'][1] + tn['bbox'][3], pad_x=6.0)
        right_icons = [
            ic for ic in extracted
            if ic.get('asset_kind') in ('icon', 'vector_icon')
            and (parent_of.get(ic['id']) == pid or _center_in(ic['bbox'], p_sh.bbox))
            and ic['bbox'][0] > tn['bbox'][0]
            and (min(tn['bbox'][1] + tn['bbox'][3], ic['bbox'][1] + ic['bbox'][3]) - max(tn['bbox'][1], ic['bbox'][1])) >= 4.0
        ]
        if right_icons:
            right_limit = min(right_limit, min(ic['bbox'][0] for ic in right_icons) - 4.0)

        if not _is_locked(locked_fields, tn['id'], 'bbox'):
            if p_sh.role == 'dropdown_box' and est_w > (right_limit - tn['bbox'][0]) and tn['bbox'][0] > p_sh.bbox[0] + 16.0:
                tn['bbox'][0] = round(max(p_sh.bbox[0] + 16.0, tn['bbox'][0] - 8.0, right_limit - est_w), 1)
            max_box_w = round(max(24.0, right_limit - tn['bbox'][0]), 1)
            if tn.get('align') == 'center' and (p_sh.role in ('header_pill', 'banner', 'section_tag', 'circle_badge', 'subcard') or p_sh.geometry == 'ellipse'):
                # Preserve exact horizontal center on centered pills/tags!
                left_limit, _ = _container_usable_chord_x(
                    p_sh, tn['bbox'][1], tn['bbox'][1] + tn['bbox'][3], pad_x=6.0
                )
                center = p_sh.bbox[0] + p_sh.bbox[2] / 2
                available = max(1.0, 2 * min(center - left_limit, right_limit - center))
                width = min(available, max(tn['bbox'][2], est_w))
                tn['bbox'][0] = round(center - width / 2, 2)
                tn['bbox'][2] = round(width, 2)
            elif tn['bbox'][2] > max_box_w:
                tn['bbox'][2] = max_box_w
            elif est_w > tn['bbox'][2] and max_box_w > tn['bbox'][2]:
                tn['bbox'][2] = round(min(est_w, max_box_w), 1)

        if est_w > tn['bbox'][2] + 1.5 and not _is_locked(locked_fields, tn['id'], 'size_pt'):
            new_pt = round(max(10.5, sz * (tn['bbox'][2] / est_w) * 0.96), 1)
            tn['font']['size_pt'] = new_pt
            for p in tn.get('paragraphs', []):
                p['font']['size_pt'] = new_pt


def _guard_display_backings(measured, source):
    """Remove unsupported title plates and panels cutting across owned hero pixels."""
    bp = measured['blueprint']
    if bp.background.mode not in ('scenery_cleanplate', 'linear_gradient'):
        return
    lab = rgb_to_lab(source)
    height, width = source.shape[:2]
    removed = set(measured.get('suppressed_shape_ids', []))
    protected_assets = [a for a in bp.visual_assets if a.asset_kind in ('photo', 'embedded_ui', 'hero_cutout', 'logo')]
    for shape in bp.shapes:
        if shape.id in measured.get('preserved_shell_shape_ids', ()):
            continue
        if shape.role not in ('card', 'subcard', 'banner') or shape.fill_mode == 'none':
            continue
        if (any(_inter(shape.bbox, a.bbox) >= .85 * a.bbox[2] * a.bbox[3] for a in protected_assets)
                or measure_boundary_de2000(lab, shape.bbox, np.zeros(source.shape[:2], bool)) >= 10):
            continue
        x, y, w, h = shape.bbox
        crop = lab[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))]
        if not crop.size:
            continue
        interior = np.median(crop.reshape(-1, 3), axis=0)
        ring = np.zeros((height, width), bool)
        ring[max(0, round(y)-5):min(height, round(y+h)+5), max(0, round(x)-5):min(width, round(x+w)+5)] = True
        ring[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))] = False
        contrast = float(delta_e_cie2000(interior, np.median(lab[ring], axis=0))) if ring.any() else 0.0
        light_text = any(_center_in(n['bbox'], shape.bbox)
                         and _parse_hex(n.get('color', '000000')) is not None
                         and rgb_to_lab(_parse_hex(n.get('color', '000000')))[0] >= 75
                         for n in measured['text_nodes'])
        light_on_dark = light_text and (interior[0] <= 72 or np.linalg.norm(interior[1:]) >= 22)
        titles = [n for n in measured['text_nodes']
                  if n['font']['size_pt'] >= 34.0 or
                  ('\n' not in str(n.get('text', ''))
                   and not n.get('wrap') and len(n.get('paragraphs') or []) <= 1 and n['bbox'][3] >= 56.0)]
        partial_hero = any(a.asset_kind == 'hero_cutout' and a.bbox[2]*a.bbox[3] >= 45000
                           and 0.18 <= _inter(shape.bbox, a.bbox)/(a.bbox[2]*a.bbox[3]) <= 0.88
                           for a in bp.visual_assets)
        sliced_stat = any(n['bbox'][3] >= 52 and re.fullmatch(r'[\d,.%+\s]+', n['text'])
                          and 0 < _inter(shape.bbox, n['bbox']) < 0.95*n['bbox'][2]*n['bbox'][3]
                          for n in measured['text_nodes'])
        if (partial_hero or sliced_stat) and not (shape.role == 'banner' and light_on_dark):
            removed.add(shape.id)
            continue
        if contrast >= 16 or light_on_dark:
            continue
        if not any(_inter(shape.bbox, n['bbox']) >= 0.9*n['bbox'][2]*n['bbox'][3] for n in titles):
            continue
        edges = []
        for outer, inner in ((crop[:, :3], crop[:, 7:12]), (crop[:, -3:], crop[:, -12:-7]),
                             (crop[:3], crop[7:12]), (crop[-3:], crop[-12:-7])):
            if outer.size and inner.size:
                edges.append(float(delta_e_cie2000(np.median(outer.reshape(-1, 3), axis=0),
                                                  np.median(inner.reshape(-1, 3), axis=0))))
        chroma_span = np.linalg.norm(np.percentile(crop[..., 1:], 90, axis=(0, 1)) - np.percentile(crop[..., 1:], 10, axis=(0, 1)))
        if sum(v < 6 for v in edges) >= 2 and (crop.std(axis=(0, 1)).max() > 11 or chroma_span > 14):
            removed.add(shape.id)
    measured['suppressed_shape_ids'] = sorted(removed)
    bp.shapes = [s for s in bp.shapes if s.id not in removed]
    for mapping in ('parent_of', 'host_of'):
        measured[mapping] = {k: v for k, v in measured.get(mapping, {}).items() if k not in removed and v not in removed}
    outer = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    outer_color = np.median(outer, axis=0)
    intrinsic = {t.id for t in bp.text_blocks if t.intrinsic}
    shapes = {s.id: s for s in bp.shapes}
    asset_ids = {a.id for a in bp.visual_assets}
    protected_assets = [a for a in bp.visual_assets if a.asset_kind in ('photo', 'embedded_ui', 'hero_cutout', 'logo')]
    shell_ids = set(measured.get('preserved_shell_shape_ids', ()))
    for node in measured['text_nodes']:
        if (measured['host_of'].get(node['id']) in asset_ids
                or any(_inter(node['bbox'], a.bbox) > 0 or
                       _inter(node.get('source_text_bbox', node['bbox']), a.bbox) > 0 for a in protected_assets)):
            continue
        enclosing = [s for s in shapes.values() if
                     _inter(node['bbox'], s.bbox) >= .999 * node['bbox'][2] * node['bbox'][3]
                     and (s.id in shell_ids or (s.fill_mode != 'none' and
                          measured.get('shape_styles', {}).get(s.id, {}).get('fill') != 'none'))]
        if enclosing:
            existing = next((s for s in enclosing if s.id.startswith('sh_auto_banner_')), None)
            if existing:
                measured['parent_of'][node['id']] = existing.id
                measured['host_of'][node['id']] = existing.id
            continue
        color = _parse_hex(node.get('color', '000000'))
        parent = shapes.get(measured['parent_of'].get(node['id']))
        if (node['id'] in intrinsic or color is None or rgb_to_lab(color)[0] < 82
                or (parent is not None and parent.fill_mode != 'none'
                    and measured.get('shape_styles', {}).get(parent.id, {}).get('fill') != 'none')):
            continue
        x, y, w, h = node.get('source_text_bbox', node['bbox'])
        crop = lab[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))]
        if not crop.size:
            continue
        backdrop = np.median(crop.reshape(-1, 3), axis=0)
        if not (backdrop[0] <= 68 or np.linalg.norm(backdrop[1:]) >= 26) or delta_e_cie2000(backdrop, outer_color) < 22:
            continue
        mask = (delta_e_cie2000(lab, backdrop) < 16).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        region = labels[max(0, round(y)):min(height, round(y+h)), max(0, round(x)):min(width, round(x+w))]
        ids, counts = np.unique(region[region > 0], return_counts=True)
        if not len(ids):
            continue
        bx, by, bw, bh, area = stats[ids[np.argmax(counts)]]
        candidate_box = [int(bx), int(by), int(bw), int(bh)]
        if (bw < w * .8 or bh < h * .8 or bw * bh > width * height * .35
                or area < .55 * bw * bh
                or any(_inter(candidate_box, a.bbox) > 0 for a in protected_assets)):
            continue
        existing = next((s for s in shapes.values() if s.id.startswith('sh_auto_banner_')
                         and _inter(candidate_box, s.bbox) / max(1, bw * bh + s.bbox[2] * s.bbox[3] - _inter(candidate_box, s.bbox)) >= .70), None)
        if existing:
            measured['parent_of'][node['id']] = existing.id
            measured['host_of'][node['id']] = existing.id
            continue
        sid = 'sh_auto_banner_' + node['id']
        shape = NativeShapeSpec(id=sid, role='banner', geometry='roundRect', bbox=[int(bx), int(by), int(bw), int(bh)])
        exclusion = lab[..., 0] >= 82
        style, _ = _sample_shape_style(source, shape, exclusion, src_lab=lab)
        bp.shapes.append(shape)
        shapes[sid] = shape
        measured.setdefault('shape_styles', {})[sid] = style
        measured['parent_of'][node['id']] = sid
        measured['host_of'][node['id']] = sid
        for other in measured['text_nodes']:
            if (other['id'] not in intrinsic and not measured['parent_of'].get(other['id'])
                    and measured['host_of'].get(other['id']) not in asset_ids
                    and _inter(other['bbox'], shape.bbox) >= .999 * other['bbox'][2] * other['bbox'][3]):
                measured['parent_of'][other['id']] = sid
                measured['host_of'][other['id']] = sid


def _lock_sibling_kpis(measured, slide_size, locked_fields=None):
    locked_fields = locked_fields if locked_fields is not None else measured.get('_locked_fields')
    cards = [s for s in measured['blueprint'].shapes if s.role == 'card']
    nodes = measured['text_nodes']
    visited = set()
    for card in cards:
        if card.id in visited:
            continue
        group = [s for s in cards if (card.grid_group and s.grid_group == card.grid_group) or
                 (abs(s.bbox[1]-card.bbox[1]) <= .2*card.bbox[3]
                  and .75 <= s.bbox[3]/card.bbox[3] <= 1.33 and .65 <= s.bbox[2]/card.bbox[2] <= 1.54)]
        if not 2 <= len(group) <= 5:
            continue
        visited.update(s.id for s in group)
        stats = []
        for host in group:
            candidates = [n for n in nodes if len(n['text'].strip()) <= 8 and _center_in(n['bbox'], host.bbox)
                          and n['bbox'][1] < host.bbox[1]+.6*host.bbox[3]]
            if candidates:
                stats.append((host, max(candidates, key=lambda n: n.get('source_text_bbox', n['bbox'])[3])))
        if len(stats) < 2:
            continue
        median = float(np.median([n['font']['size_pt'] for _, n in stats]))
        for host, node in stats:
            if (_is_locked(locked_fields, node['id'], 'font_size')
                    or not re.fullmatch(r'[+-]?\d[\d,.]*[%+]?', node['text'].strip())
                    or len(node['text'].strip()) < 2
                    or (node['text'].strip().isdigit() and len(node['text'].strip()) <= 3)
                    or node['font']['size_pt'] >= .78*median):
                continue
            em_sum = max(0.5, sum(_estimate_em(c) for c in node['text']))
            available = min(slide_size[0], host.bbox[0]+host.bbox[2])-node['bbox'][0]
            nx, ny, nw, nh = node['bbox']
            for asset in measured['blueprint'].visual_assets:
                ax, ay, aw, ah = asset.bbox
                ov_h = min(ay+ah, ny+nh) - max(ay, ny)
                # Ignore thin baseline underlines (`ah < 0.35*nh`); only side-by-side modules clamp width.
                if ax >= nx + min(nw, 32.0) and ah >= .35*nh and ov_h >= .35*nh:
                    available = min(available, ax-nx-4)
            for neighbor in nodes:
                ux, uy, uw, uh = neighbor['bbox']
                if neighbor is not node and ux >= nx + nw and min(uy + uh, ny + nh) - max(uy, ny) >= .35 * nh:
                    available = min(available, ux - nx - 4)
            target = min(.92*median, available / (em_sum * (96.0/72.0) * 1.06))
            if target >= max(node['font']['size_pt']*1.2, .72*median):
                required = em_sum*target*(96.0/72.0)*1.06
                _set_text_size(node, round(target, 1))
                node['bbox'][2] = round(max(node['bbox'][2], required), 1)
                node['wrap'] = False


def _sync_text_styles_dict(text_nodes: list[dict]) -> dict[str, dict]:
    text_styles: dict[str, dict] = {}
    for tn in text_nodes:
        st = copy.deepcopy(tn)
        st['size_pt'] = float(tn['font']['size_pt'])
        text_styles[tn['id']] = st
    return text_styles


def _deduplicate_source_substrings(measured, locked_fields=None):
    bp = measured['blueprint']
    blocks = {block.id: block for block in bp.text_blocks}
    removed = set()
    nodes = measured['text_nodes']
    for small in nodes:
        sid = small['id']
        block = blocks.get(sid)
        raw_text = str(small.get('text', '')).strip()
        if raw_text.isdigit() and 1 <= len(raw_text) <= 3:
            continue
        if (locked_fields or {}).get(sid) or (block is not None and block.intrinsic):
            continue
        text = re.sub(r'[\s丨|·•:：]', '', str(small.get('text', '')))
        box = small.get('source_text_bbox') or small['bbox']
        for large in nodes:
            other = blocks.get(large['id'])
            if other is not None and other.intrinsic:
                continue
            full = re.sub(r'[\s丨|·•:：]', '', str(large.get('text', '')))
            if not text or text == full or text not in full:
                continue
            outer = large.get('source_text_bbox') or large['bbox']
            band = max(0, min(box[1]+box[3], outer[1]+outer[3])-max(box[1], outer[1])) / max(1, min(box[3], outer[3]))
            shared = bool(block and other and set(block.ocr_ids) & set(other.ocr_ids))
            if band >= .60 and _inter(box, outer) > 0 and (_inter(box, outer) >= .85 * box[2] * box[3] or shared):
                removed.add(sid)
                break
    nodes[:] = [node for node in nodes if node['id'] not in removed]
    bp.text_blocks = [block for block in bp.text_blocks if block.id not in removed]
    for key in ('parent_of', 'host_of'):
        for sid in removed:
            measured.get(key, {}).pop(sid, None)


def _guard_section_columns(bp, source_rgb, shape_styles, locked_fields=None, *, measured=None, surface_ink_mask=None):
    measured = measured or {}
    parent_of = measured.get('parent_of') or {}
    tags = [shape for shape in bp.shapes if shape.role in ('section_tag', 'header_pill')]
    widths = {shape.id: shape.bbox[2] for shape in tags}
    for shape in tags:
        if (locked_fields or {}).get(shape.id):
            continue
        x, y, width, height = shape.bbox
        peers = [s for s in tags if abs(s.bbox[0]-x) <= 12 and .65 <= s.bbox[3]/max(1, height) <= 1.55]
        if len(peers) < 3 or len({round(s.bbox[1] / max(1, height)) for s in peers}) < 3:
            continue
        median = float(np.median([widths[s.id] for s in peers]))
        obstacles = [s.bbox for s in [*bp.shapes, *bp.visual_assets]
                     if s.id != shape.id and s.bbox[0] >= x + median
                     and s.parent_id != shape.id and parent_of.get(s.id) != shape.id
                     and _inter(shape.bbox, s.bbox) > 0]
        if width > 1.45 * median and obstacles:
            shape.bbox[2] = min(median, min(b[0]-x for b in obstacles))
            for node in measured.get('text_nodes', []):
                if not _center_in(node.get('source_text_bbox') or node['bbox'], shape.bbox):
                    for key in ('parent_of', 'host_of'):
                        mapping = measured.get(key, {})
                        if mapping.get(node['id']) == shape.id:
                            mapping.pop(node['id'])
            if source_rgb is not None:
                exclusion = surface_ink_mask if surface_ink_mask is not None else (measured.get('masks') or {}).get('fg_ink_mask')
                if exclusion is None:
                    exclusion = np.zeros(source_rgb.shape[:2], dtype=bool)
                style, _ = _sample_shape_style(source_rgb, shape, exclusion)
                shape_styles[shape.id] = style


def _finalize_layout(
    measured: dict,
    slide_size: tuple[int, int],
    *,
    source_rgb: np.ndarray | None = None,
    surface_rgb: np.ndarray | None = None,
    surface_ink_mask: np.ndarray | None = None,
    extracted_assets: list[dict] | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    """Single canonical layout/text finalization pass WITHOUT `_enforce_displacement_cap`
    reverting legitimate obstacle clearances."""
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured['parent_of']
    host_of: dict[str, str] = measured.get('host_of') or _resolve_unified_host_dag(
        bp.shapes, bp.visual_assets, bp.text_blocks, parent_of=parent_of
    )
    measured['host_of'] = host_of
    text_nodes: list[dict] = measured['text_nodes']
    shape_styles: dict[str, dict] = measured.get('shape_styles', {})
    lf = locked_fields if locked_fields is not None else measured.get('_locked_fields')
    for text_node in text_nodes:
        source_box = text_node.get('source_text_bbox', text_node['bbox'])
        area = max(1.0, source_box[2] * source_box[3])
        cards = [shape for shape in bp.shapes if shape.role in ('card', 'subcard') and _inter(source_box, shape.bbox) >= .20 * area]
        if parent_of.get(text_node['id']) not in {shape.id for shape in cards} and any(a.id != b.id and a.parent_id == b.parent_id and abs(a.bbox[0] - b.bbox[0]) >= min(a.bbox[2], b.bbox[2]) * .5 for a in cards for b in cards):
            text_node['_cross_card_spanning'] = True
    _guard_section_columns(bp, surface_rgb if surface_rgb is not None else source_rgb, shape_styles, lf, measured=measured, surface_ink_mask=surface_ink_mask)
    _deduplicate_source_substrings(measured, lf)

    shell_ids = set(measured.get('preserved_shell_shape_ids', ()))
    shell_slots = {
        n['id']: (list(n['bbox']), n['font']['size_pt']) for n in text_nodes if parent_of.get(n['id']) in shell_ids
    }
    _unify_text_siblings(text_nodes, bp.text_blocks, locked_fields=lf)
    _align_text_grid(text_nodes, bp, parent_of, slide_size, shape_styles=shape_styles, host_of=host_of, locked_fields=lf)
    _deoverlap_sibling_texts(text_nodes, slide_size, bp=bp, parent_of=parent_of, locked_fields=lf)

    photo_boxes = [list(a.bbox) for a in bp.visual_assets if a.asset_kind == 'photo']
    if extracted_assets is not None:
        measured['extracted_assets'] = extracted_assets
        from .asset_cutout import lock_post_asset_alignment
        lock_post_asset_alignment(measured, extracted_assets, slide_size)
        _strip_glued_cjk_icon_prefixes(text_nodes, extracted_assets, photo_boxes=photo_boxes, locked_fields=lf)
        _deoverlap_sibling_texts(text_nodes, slide_size, bp=bp, parent_of=parent_of, locked_fields=lf)
    else:
        bp_icon_dicts = [
            {'id': a.id, 'asset_kind': a.asset_kind, 'bbox': list(a.bbox)}
            for a in bp.visual_assets if a.asset_kind == 'icon'
        ]
        if bp_icon_dicts:
            _strip_glued_cjk_icon_prefixes(text_nodes, bp_icon_dicts, photo_boxes=photo_boxes, locked_fields=lf)
            _deoverlap_sibling_texts(text_nodes, slide_size, bp=bp, parent_of=parent_of, locked_fields=lf)

    _enforce_ellipse_chord_bounds(text_nodes, bp, parent_of, slide_size, locked_fields=lf)
    _lock_measured_font_sizes(measured, bp, parent_of, lf)
    _fit_nonwrapping_single_line_texts(measured, slide_size, locked_fields=lf)

    for node in text_nodes:
        if node['id'] in shell_slots:
            node['bbox'], max_pt = shell_slots[node['id']]
            node['font']['size_pt'] = min(node['font']['size_pt'], max_pt)
            for paragraph in node.get('paragraphs', []):
                paragraph['font']['size_pt'] = node['font']['size_pt']
    if source_rgb is not None:
        src_lab = rgb_to_lab(source_rgb)
        sh_by_id_mc = {s.id: s for s in bp.shapes}
        for tn in text_nodes:
            pid = parent_of.get(tn['id'])
            enc_style = shape_styles.get(pid) if pid else None
            enc_sh = sh_by_id_mc.get(pid) if pid else None
            runs = _detect_multicolor_runs(
                source_rgb,
                tn,
                enc_style,
                src_lab=src_lab,
                fg_ink_mask=(measured.get('masks') or {}).get('fg_ink_union'),
                enclosing_bbox=(enc_sh.bbox if enc_sh is not None else None),
            )
            if runs and 'paragraphs' not in tn and '\n' not in tn['text']:
                tn['runs'] = runs
                tn['paragraph_runs'] = runs
            else:
                tn.pop('runs', None)
                tn.pop('paragraph_runs', None)

    _lock_sibling_kpis(measured, slide_size, locked_fields=lf)
    for tn in text_nodes:
        if tn.get('_cross_card_spanning'):
            continue
        if _is_locked(lf, tn['id'], 'bbox'):
            continue
        tx, ty, tw, th = tn['bbox']
        candidates = [sh for sh in bp.shapes
                      if sh.role in ('card', 'subcard') and sh.geometry != 'line'
                      and sh.id not in measured.get('suppressed_shape_ids', [])
                      and sh.bbox[2] <= 0.75 * slide_size[0]
                      and sh.bbox[0] < tx + min(20.0, 0.25 * tw) < sh.bbox[0] + sh.bbox[2]
                      and sh.bbox[1] < ty + 0.5 * th < sh.bbox[1] + sh.bbox[3]]
        if not candidates or tn.get('cross_card_spanning'):
            continue
        source_box = tn.get('source_text_bbox', tn['bbox'])
        source_area = max(1.0, source_box[2] * source_box[3])
        parent_id = parent_of.get(tn['id'])
        parent = next((shape for shape in bp.shapes if shape.id == parent_id), None)
        owned = []
        for candidate in candidates:
            siblings = [shape for shape in bp.shapes if shape.role in ('card', 'subcard') and shape.parent_id == candidate.parent_id and shape.id not in measured.get('suppressed_shape_ids', [])]
            spans = sum(_inter(source_box, shape.bbox) >= .20 * source_area for shape in siblings) >= 2
            if parent_id == candidate.id or ((parent is None or parent.role == 'outer_group_frame') and _inter(source_box, candidate.bbox) >= .65 * source_area and not spans):
                owned.append(candidate)
        if not owned:
            continue
        sh = min(owned, key=lambda shape: shape.bbox[2] * shape.bbox[3])
        _, right_limit = _container_usable_chord_x(sh, ty, ty + th, pad_x=8.0)
        cx = sh.bbox[0] + 0.5 * sh.bbox[2]
        centered_on_sh = (
            tn.get('align') == 'center'
            and parent_id == sh.id
            and abs((tx + 0.5 * tw) - cx) <= 6.0
        )
        if centered_on_sh:
            left_lim2, right_lim2 = _container_usable_chord_x(sh, ty, ty + th, pad_x=2.0)
            if tx < left_lim2 - 0.5 or tx + tw > right_lim2 + 0.5:
                new_w = round(max(24.0, 2.0 * min(cx - left_lim2, right_lim2 - cx)), 1)
                tn['bbox'][0] = round(cx - new_w / 2.0, 2)
                tn['bbox'][2] = new_w
            else:
                continue
        elif tx + tw > right_limit + 2.0:
            new_w = round(max(24.0, right_limit - tx), 1)
            tn['bbox'][2] = new_w
        else:
            continue
        txt = str(tn.get('text', ''))
        size = tn['font']['size_pt']
        est_w = PX_PER_PT * size * _estimate_em(txt) + 8.0
        if not tn.get('wrap') and '\n' not in txt and est_w > new_w + 1.5 and not _is_locked(lf, tn['id'], 'font_size') and not _is_locked(lf, tn['id'], 'size_pt'):
            _set_text_size(tn, round(max(10.5, size * new_w / est_w * 0.96), 1))
    if source_rgb is not None:
        _guard_display_backings(measured, source_rgb)
    for node in text_nodes:
        text = str(node.get('text', '')).strip()
        x, y, w, h = node['bbox']
        if text.isdigit() and 1 <= len(text) <= 3 and (y >= .85 * slide_size[1] or (y <= .14 * slide_size[1] and (x <= .14 * slide_size[0] or x >= .85 * slide_size[0]))):
            width = max(w, 2.2 * node['font']['size_pt'] * 96 / 72)
            alignment = node.get('align', 'left')
            factor = .5 if alignment == 'center' else 1 if alignment == 'right' else 0
            width = min(width, slide_size[0])
            for neighbor in text_nodes:
                if neighbor is node:
                    continue
                nx, ny, nw, nh = neighbor['bbox']
                if min(y+h, ny+nh) > max(y, ny):
                    if nx >= x+w and factor < 1:
                        width = min(width, w + (nx-x-w)/(1-factor))
                    elif nx+nw <= x and factor > 0:
                        width = min(width, w + (x-nx-nw)/factor)
            node['bbox'] = [max(0, min(x-factor*(width-w), slide_size[0]-width)), y, width, h]
            node['wrap'] = False
    for node in text_nodes:
        node.pop('_cross_card_spanning', None)
    measured['text_styles'] = _sync_text_styles_dict(text_nodes)
    return measured


# ---------------------------------------------------------------------------
# 6. Public Stage 2 Entry Points (`solve_style_and_layout` & `refine_and_measure`)
# ---------------------------------------------------------------------------


def solve_style_and_layout(
    src_rgb: np.ndarray,
    anchor_pack: CVAnchorPack | None,
    blueprint: NativeSlideBlueprint,
    ocr_lines: Sequence[dict | CleanedOCRLine] | None,
    fonts_data: dict | None,
    *,
    masks: dict[str, np.ndarray] | None = None,
    ink_masks: dict[str, np.ndarray] | None = None,
    surface_rgb: np.ndarray | None = None,
    surface_settled_mask: np.ndarray | None = None,
    previous_decorations: dict | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    """Stage 2 Immutable Single-Pass Constraint Solver:
    - Deep-copies all caller inputs on entry (zero in-place mutation);
    - Grounds shapes/assets/texts to `CVAnchorPack` while preserving immutable `source_bboxes`;
    - Samples surfaces with pixel-level `fg_ink_mask` (zero light-theme/navy-blue hardcodes, `ds=0` on `C* < 6`);
    - Flags `shape_recon_suspect` on `<=160px` widgets (`DeltaE2000_p90 > 14.0` or `MAE > 18.0`);
    - Solves unified `host_of` (`shapes | photos`), bounded (`<=8px`) grid alignment, `1:1` circles,
      exact-chord obstacle slot partitioning, and polarity-adaptive typography."""
    h_img, w_img = src_rgb.shape[:2]
    src_lab = rgb_to_lab(src_rgb)

    # 1. Strict deep-copy immutability on entry
    bp = blueprint.model_copy(deep=True)
    lf: dict[str, set[str]] = {str(k): set(v) for k, v in (locked_fields or {}).items()}
    fonts_copy = copy.deepcopy(fonts_data) if fonts_data is not None else {}
    local_masks: dict[str, np.ndarray] = {}
    if masks:
        local_masks.update(masks)
    if ink_masks:
        local_masks.update(ink_masks)

    raw_ocr_dicts: list[dict] = []
    for idx_o, item in enumerate(ocr_lines or []):
        if isinstance(item, CleanedOCRLine):
            raw_ocr_dicts.append({
                'id': item.id,
                'text': item.text,
                'bbox': list(item.clean_bbox),
                'raw_bbox': list(item.raw_bbox),
                'score': float(item.score),
            })
        elif isinstance(item, dict):
            bb_o = item.get('clean_bbox') or item.get('bbox')
            if bb_o and len(bb_o) == 4:
                raw_ocr_dicts.append({
                    'id': str(item.get('id') or f'l{idx_o:03d}'),
                    'text': str(item.get('text') or ''),
                    'bbox': [float(v) for v in bb_o],
                    'raw_bbox': [float(v) for v in (item.get('bbox') or bb_o)],
                    'score': float(item.get('score', 1.0)),
                })

    if anchor_pack is None:
        pack, built_masks = build_cv_anchor_pack(src_rgb, raw_ocr_dicts)
        for k_m, v_m in built_masks.items():
            local_masks.setdefault(k_m, v_m)
    else:
        pack = anchor_pack.model_copy(deep=True)
        if 'fg_ink_union' not in local_masks and (pack.ocr_lines or raw_ocr_dicts):
            _, _, built_inks = clean_ocr_lines(
                src_rgb,
                raw_ocr_dicts or [{'id': x.id, 'text': x.text, 'bbox': x.clean_bbox, 'score': x.score} for x in pack.ocr_lines],
            )
            fg_u = np.zeros((h_img, w_img), dtype=bool)
            for ln_c in pack.ocr_lines:
                if not ln_c.intrinsic_hint and not ln_c.suspect_icon_ocr and ln_c.id in built_inks:
                    fg_u |= built_inks[ln_c.id]
            local_masks.update(built_inks)
            local_masks['fg_ink_union'] = fg_u

    # Build unified clean OCR lookup table (`CleanedOCRLine.clean_bbox` preferred over raw glued boxes)
    ocr_by_id: dict[str, dict] = {}
    for d_o in raw_ocr_dicts:
        ocr_by_id[d_o['id']] = dict(d_o)
    for cln in pack.ocr_lines:
        ocr_by_id[cln.id] = {
            'id': cln.id,
            'text': cln.text,
            'bbox': list(cln.clean_bbox),
            'raw_bbox': list(cln.raw_bbox),
            'score': float(cln.score),
        }

    # Apply validated blueprint OCR corrections to local `ocr_by_id` without mutating inputs
    from .blueprint import _ground_compact_children, _is_valid_ocr_typo_fix

    for corr in bp.ocr_corrections:
        if corr.ocr_id in ocr_by_id and corr.corrected_text and not corr.is_logo_brand:
            row = ocr_by_id[corr.ocr_id]
            if _is_valid_ocr_typo_fix(row['text'], corr.corrected_text, score=row['score']):
                row['text'] = corr.corrected_text.strip()
    for tb_c in bp.text_blocks:
        correction = tb_c.ocr_correction or tb_c.explicit_text
        if correction and len(tb_c.ocr_ids) == 1 and tb_c.ocr_ids[0] in ocr_by_id:
            row = ocr_by_id[tb_c.ocr_ids[0]]
            if _is_valid_ocr_typo_fix(row['text'], correction, score=row['score']):
                row['text'] = correction.strip()

    # Bind explicit CV anchors where unlocked & capture immutable pre-layout `source_bboxes`
    rejected_aids = set(bp.rejected_anchor_ids or [])
    anchor_by_id: dict[str, CVAnchor] = {a.id: a for a in pack.anchors if a.id not in rejected_aids}
    from .blueprint import _release_sibling_anchor_collisions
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
            from .blueprint import rejects_anchor_geometry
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
            if cand_area < 0.42 * orig_area or iou_c < 0.38 or unsafe_geometry or shrinks_onto_inner_icon:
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

    # 2. Pixel-accurate `fg_ink_mask` (NEVER full rectangular text/emoji/icon boxes!)
    fg_ink_mask = _build_fg_ink_mask(src_rgb, src_lab, bp, pack, local_masks, ink_masks)
    surf_rgb = surface_rgb if isinstance(surface_rgb, np.ndarray) and surface_rgb.shape == src_rgb.shape else src_rgb
    surf_lab = rgb_to_lab(surf_rgb) if surf_rgb is not src_rgb else src_lab
    settled = surface_settled_mask if isinstance(surface_settled_mask, np.ndarray) and surface_settled_mask.shape == fg_ink_mask.shape else np.zeros_like(fg_ink_mask)
    surf_ink_mask = fg_ink_mask & ~settled.astype(bool)

    local_masks['fg_ink_mask'] = fg_ink_mask
    local_masks.setdefault('fg_ink_union', fg_ink_mask)

    # 3. Structural grounding, photo capsule recovery, slant (`+16px` ring), and Sobel/grid solving
    _convert_dropdown_chevrons_to_icons(bp, ocr_by_id, w_img, h_img, locked_fields=lf)
    _complete_photo_overlay_pills(bp, src_rgb, src_lab, fg_ink_mask, w_img, h_img)
    _anchor_shapes_to_child_ocr(bp, ocr_by_id, w_img, h_img, locked_fields=lf)
    _snap_bloated_badges(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)

    circle_badges = [cb for cb in bp.shapes if cb.role == 'circle_badge']
    for s in bp.shapes:
        if (s.role == 'section_tag' and s.bbox[1] < 160.0 and s.bbox[2] > s.bbox[3] * 1.6) or s.geometry == 'parallelogram':
            if not _is_locked(lf, s.id, 'geometry'):
                slant_px = _detect_section_tag_slant(src_rgb, s.bbox)
                if slant_px is not None:
                    s.geometry = 'parallelogram'
                    if not _is_locked(lf, s.id, 'adj_px'):
                        s.adj_px = slant_px
                elif s.role == 'section_tag' and s.geometry != 'round2SameRect':
                    s.geometry = 'round2DiagRect'
        elif s.role == 'card' and s.geometry == 'roundRect' and s.corner_radius_px is None and s.bbox[3] <= 180.0:
            if not _is_locked(lf, s.id, 'corner_radius_px'):
                has_left_badge = any(
                    cb.bbox[0] < s.bbox[0] + s.bbox[3] * 0.45
                    and cb.bbox[0] + cb.bbox[2] > s.bbox[0] - 20.0
                    and (min(cb.bbox[1] + cb.bbox[3], s.bbox[1] + s.bbox[3]) - max(cb.bbox[1], s.bbox[1])) >= 0.45 * min(cb.bbox[3], s.bbox[3])
                    for cb in circle_badges
                )
                if has_left_badge:
                    s.corner_radius_px = round(min(s.bbox[2], s.bbox[3]) * 0.48, 1)
                else:
                    meas_r = _measure_card_corner_radius(src_rgb, s.bbox, src_lab=src_lab)
                    if meas_r is not None:
                        s.corner_radius_px = meas_r

    _normalize_multicolumn_table_layout(bp, w_img, h_img, src_lab=src_lab, locked_fields=lf)

    gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    grounded_sample_bboxes: dict[str, list[float]] = {}
    for s in bp.shapes:
        if _is_locked(lf, s.id, 'bbox') or s.bbox_source == 'cv_anchor' or s.id.startswith('sh_ppill_'):
            if s.role == 'circle_badge' and s.geometry == 'ellipse' and not _is_locked(lf, s.id, 'bbox'):
                s.bbox = _enforce_square_bbox(s.bbox, w_img, h_img)
            grounded_sample_bboxes[s.id] = list(s.bbox)
            continue
        if s.role in ('card', 'subcard', 'header_pill', 'banner', 'outer_group_frame', 'dropdown_box') and s.geometry in ('rect', 'roundRect', 'round2SameRect'):
            orig_box = list(s.bbox)
            snapped = _snap_box_to_sobel(gray, orig_box, max_shift=8)
            if s.role in ('header_pill', 'banner') and snapped[3] < max(34.0, orig_box[3] * 0.80):
                snapped = [snapped[0], orig_box[1], snapped[2], orig_box[3]]
            elif s.role == 'dropdown_box' and snapped[3] < max(46.0, orig_box[3] * 0.88):
                snapped = [snapped[0], orig_box[1], snapped[2], orig_box[3]]
            elif s.role == 'card' and orig_box[3] <= 76.0 and snapped[3] < max(56.0, orig_box[3] * 0.90):
                snapped = [snapped[0], orig_box[1], snapped[2], orig_box[3]]
            s.bbox = snapped
        elif s.role == 'circle_badge' and s.geometry == 'ellipse':
            s.bbox = _snap_vivid_sphere_if_present(src_rgb, src_lab, s.bbox, fg_ink_mask=fg_ink_mask)
            source_bboxes[s.id] = list(s.bbox)
        grounded_sample_bboxes[s.id] = list(s.bbox)

    # Recover outer circular pad ring when a `circle_badge` was tightly boxed onto its enclosed child `icon` (`s_pad_300`)
    for s in bp.shapes:
        if s.role != 'circle_badge' or s.geometry != 'ellipse' or _is_locked(lf, s.id, 'bbox'):
            continue
        c_ics = [
            va_c for va_c in bp.visual_assets
            if va_c.asset_kind == 'icon' and (va_c.parent_id == s.id or _center_in(va_c.bbox, s.bbox))
        ]
        if len(c_ics) != 1:
            continue
        va_c = c_ics[0]
        s_area_c = max(1.0, float(s.bbox[2]) * float(s.bbox[3]))
        va_area_c = float(va_c.bbox[2]) * float(va_c.bbox[3])
        va_d = max(float(va_c.bbox[2]), float(va_c.bbox[3]))
        s_d = max(float(s.bbox[2]), float(s.bbox[3]))
        if va_area_c < 0.55 * s_area_c and va_d < 0.74 * s_d:
            continue
        icx_c = float(va_c.bbox[0]) + 0.5 * float(va_c.bbox[2])
        icy_c = float(va_c.bbox[1]) + 0.5 * float(va_c.bbox[3])
        max_scan_r = int(round(0.5 * (va_d + 40.0))) + 14
        wx0_c, wy0_c = max(0, int(round(icx_c)) - max_scan_r), max(0, int(round(icy_c)) - max_scan_r)
        wx1_c, wy1_c = min(w_img, int(round(icx_c)) + max_scan_r), min(h_img, int(round(icy_c)) + max_scan_r)
        if wx1_c - wx0_c < 28 or wy1_c - wy0_c < 28:
            continue
        sub_l = src_lab[wy0_c:wy1_c, wx0_c:wx1_c]
        sub_no_ink = ~fg_ink_mask[wy0_c:wy1_c, wx0_c:wx1_c]
        gy_c, gx_c = np.mgrid[wy0_c:wy1_c, wx0_c:wx1_c]
        rr_c = np.hypot(gx_c.astype(np.float32) - icx_c, gy_c.astype(np.float32) - icy_c)
        ic_r_core = 0.52 * va_d
        ic_pts_m = rr_c <= max(4.0, 0.45 * va_d)
        ic_med_l = np.median(sub_l[ic_pts_m], axis=0) if int(ic_pts_m.sum()) >= 8 else None
        best_pad_r: float | None = None
        best_pad_de = 0.0
        r_start = max(int(round(ic_r_core + 6.0)), int(round(0.5 * s_d + 2.0)))
        r_stop = int(round(0.5 * (va_d + 38.0))) + 1
        for cand_r in range(r_start, max(r_start, r_stop), 2):
            in_m = (rr_c >= ic_r_core + 2.0) & (rr_c <= cand_r - 2.0) & sub_no_ink
            out_m = (rr_c >= cand_r + 3.0) & (rr_c <= cand_r + 12.0) & sub_no_ink
            if int(in_m.sum()) < 20 or int(out_m.sum()) < 20:
                continue
            in_pts_c = sub_l[in_m]
            out_pts_c = sub_l[out_m]
            in_med_c = np.median(in_pts_c, axis=0)
            out_med_c = np.median(out_pts_c, axis=0)
            iqr_c = float(np.percentile(in_pts_c[:, 0], 80) - np.percentile(in_pts_c[:, 0], 20))
            if iqr_c > 16.0:
                continue
            if ic_med_l is not None and float(delta_e_cie2000(in_med_c, ic_med_l)) < 6.0:
                continue
            de_step_c = float(delta_e_cie2000(in_med_c, out_med_c))
            bdr_m_c = (rr_c >= cand_r - 2.0) & (rr_c <= cand_r + 2.0) & sub_no_ink
            de_bdr_c = float(delta_e_cie2000(np.median(sub_l[bdr_m_c], axis=0), out_med_c)) if int(bdr_m_c.sum()) >= 12 else 0.0
            score_c = max(de_step_c, de_bdr_c)
            if score_c >= 2.6 and score_c > best_pad_de:
                best_pad_de = score_c
                best_pad_r = float(cand_r)
        if best_pad_r is not None and 2.0 * best_pad_r > s_d + 4.0:
            s.bbox = _enforce_square_bbox([icx_c - best_pad_r, icy_c - best_pad_r, 2.0 * best_pad_r, 2.0 * best_pad_r], w_img, h_img)
            s.bbox_source = 'vlm_fallback'
            grounded_sample_bboxes[s.id] = list(s.bbox)
            source_bboxes[s.id] = list(s.bbox)

    _complete_row_icon_pads(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)
    _align_isomorphic_shapes(bp.shapes, bp.visual_assets, bp.text_blocks, w_img, h_img, src_lab=src_lab,
                             fg_ink_mask=fg_ink_mask, source_bboxes=source_bboxes, locked_fields=lf)
    _center_oval_pedestals(bp, w_img, h_img, locked_fields=lf)
    _normalize_icon_pads(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)
    _lock_row_card_composites(bp, w_img, h_img, source_bboxes=source_bboxes, locked_fields=lf)

    # Straddling tier header_pills & outer_group_frame coordination
    tier_pills = [s for s in bp.shapes if s.role == 'header_pill']
    outer_frames = [s for s in bp.shapes if s.role == 'outer_group_frame']
    for tp in tier_pills:
        for o in outer_frames:
            if (
                (min(tp.bbox[0] + tp.bbox[2], o.bbox[0] + o.bbox[2]) - max(tp.bbox[0], o.bbox[0])) >= 40.0
                and abs(tp.bbox[1] - o.bbox[1]) <= 36.0
            ):
                tp_tbs = [
                    t for t in bp.text_blocks
                    if t.parent_id == tp.id or _inter(t.bbox, tp.bbox) >= 0.35 * max(1.0, t.bbox[2] * t.bbox[3])
                ]
                if tp_tbs and not _is_locked(lf, tp.id, 'bbox'):
                    t_cy = 0.5 * (min(t.bbox[1] for t in tp_tbs) + max(t.bbox[1] + t.bbox[3] for t in tp_tbs))
                    tp.bbox[1] = round(max(0.0, t_cy - tp.bbox[3] * 0.5), 1)
                if not _is_locked(lf, o.id, 'bbox'):
                    o_bottom = o.bbox[1] + o.bbox[3]
                    new_oy0 = round(tp.bbox[1] + tp.bbox[3] * 0.42, 1)
                    if o_bottom - new_oy0 >= 60.0:
                        o.bbox[1] = new_oy0
                        o.bbox[3] = round(o_bottom - new_oy0, 1)
                tp_cx = tp.bbox[0] + tp.bbox[2] * 0.5
                o_cx = o.bbox[0] + o.bbox[2] * 0.5
                if not _is_locked(lf, tp.id, 'bbox') and tp.bbox[2] >= 120.0 and o.bbox[2] >= 400.0 and abs(tp_cx - o_cx) <= 110.0:
                    tp.bbox[0] = round(max(0.0, min(float(w_img) - tp.bbox[2], o_cx - tp.bbox[2] * 0.5)), 1)

    _snap_connector_arrows(bp, src_lab, fg_ink_mask, w_img, h_img, locked_fields=lf)

    tier_pills = [s for s in bp.shapes if s.role == 'header_pill']
    outer_frames = [s for s in bp.shapes if s.role == 'outer_group_frame']
    subcards = sorted([s for s in bp.shapes if s.role in ('card', 'subcard') and s.bbox[2] < 0.65 * w_img], key=lambda m: (m.bbox[1], m.bbox[0]))
    sub_rows: list[list[NativeShapeSpec]] = []
    for s in subcards:
        placed = False
        for row in sub_rows:
            if abs(s.bbox[1] - row[0].bbox[1]) <= 14.0 and s.role == row[0].role:
                row.append(s)
                placed = True
                break
        if not placed:
            sub_rows.append([s])
    for row in sub_rows:
        max_dy = max(
            (
                (tp.bbox[1] + tp.bbox[3] + 5.0) - s.bbox[1]
                for s in row
                for tp in tier_pills
                if (min(s.bbox[0] + s.bbox[2], tp.bbox[0] + tp.bbox[2]) - max(s.bbox[0], tp.bbox[0])) > 20.0
                and tp.bbox[1] < s.bbox[1] < tp.bbox[1] + tp.bbox[3] + 5.0
            ),
            default=0.0,
        )
        if 0.0 < max_dy <= 32.0 and min(s.bbox[3] for s in row) - max_dy >= 60.0:
            for s in row:
                if _is_locked(lf, s.id, 'bbox'):
                    continue
                new_sy = round(s.bbox[1] + max_dy, 1)
                kid_bot = max((tb.bbox[1] + tb.bbox[3] + 10.0 for tb in bp.text_blocks if tb.parent_id == s.id), default=s.bbox[1] + s.bbox[3])
                new_ey = max(s.bbox[1] + s.bbox[3], kid_bot)
                s.bbox = _clip_box([s.bbox[0], new_sy, s.bbox[2], max(60.0, new_ey - new_sy)], w_img, h_img)

    frame_boxes = {frame.id: list(frame.bbox) for frame in outer_frames}
    consensus_boxes = dict(frame_boxes)
    for o in outer_frames:
        original = frame_boxes[o.id]
        peers = [box for ident, box in consensus_boxes.items() if box[2] >= .50 * w_img
                 and original[2] >= .50 * w_img and abs(box[0] - original[0]) <= 24
                 and (ident == o.id or min(box[1] + box[3], original[1] + original[3])
                      <= max(box[1], original[1]))]
        if _is_locked(lf, o.id, 'bbox'):
            continue
        if len(peers) >= 2:
            left = float(np.median([box[0] for box in peers]))
            right = float(np.median([box[0] + box[2] for box in peers]))
            agree = sum(abs(box[0] + box[2] - right) <= 24 for box in peers)
            if agree >= .60 * len(peers) and abs(right - (original[0] + original[2])) <= .25 * original[2]:
                o.bbox = _clip_box([left, original[1], right - left, original[3]], w_img, h_img)
                frame_boxes[o.id] = list(o.bbox)
                original = frame_boxes[o.id]
        o_kids = []
        for child in bp.shapes:
            if child.id == o.id or child.role not in ('card', 'subcard', 'banner', 'header_pill', 'section_tag'):
                continue
            if child.parent_id not in (None, o.id):
                continue
            if child.parent_id is None:
                center_y = child.bbox[1] + child.bbox[3] / 2
                if not original[1] <= center_y <= original[1] + original[3]:
                    continue
                if any(ident != o.id and _center_in(child.bbox, box) for ident, box in frame_boxes.items()):
                    continue
            if min(child.bbox[1] + child.bbox[3], o.bbox[1] + o.bbox[3]) <= max(child.bbox[1], o.bbox[1]):
                continue
            if min(child.bbox[0] + child.bbox[2], o.bbox[0] + o.bbox[2]) - max(child.bbox[0], o.bbox[0]) >= 40:
                o_kids.append(child)
        if o_kids:
            need_x1 = max(c.bbox[0] + c.bbox[2] for c in o_kids) + 12.0
            need_y1 = max(c.bbox[1] + c.bbox[3] for c in o_kids) + 12.0
            for ident, peer in frame_boxes.items():
                if ident == o.id:
                    continue
                if peer[0] >= original[0] + original[2] and min(need_y1, peer[1] + peer[3]) > max(o.bbox[1], peer[1]):
                    need_x1 = min(need_x1, peer[0])
                if peer[1] >= original[1] + original[3] and min(need_x1, peer[0] + peer[2]) > max(o.bbox[0], peer[0]):
                    need_y1 = min(need_y1, peer[1])
            if o.bbox[0] + o.bbox[2] < need_x1 <= min(w_img, o.bbox[0] + 1.25 * o.bbox[2]):
                o.bbox[2] = need_x1 - o.bbox[0]
            if need_y1 > o.bbox[1] + o.bbox[3]:
                o.bbox = _clip_box([o.bbox[0], o.bbox[1], o.bbox[2], need_y1 - o.bbox[1]], w_img, h_img)

    # Ensure newly synthesized shapes/assets have entries in `source_bboxes`
    for item_any in [*bp.shapes, *bp.visual_assets, *bp.text_blocks]:
        source_bboxes.setdefault(item_any.id, list(item_any.bbox))

    # 3b. Separate crisp two-zone step-header + flat-body cards (e.g. `unseen_jiandu P01 s_col1..5` + narrow `s_hdr1..5`)
    icon_specs = [va for va in bp.visual_assets if va.asset_kind == 'icon']
    media_boxes = [list(va.bbox) for va in bp.visual_assets if va.asset_kind in ('photo', 'embedded_ui')]
    used_shape_ids = {s.id for s in bp.shapes}
    added_hdr_shapes: list[NativeShapeSpec] = []
    for s in bp.shapes:
        if s.role != 'card' or s.bbox[2] < 140.0 or s.bbox[3] < 160.0 or _is_locked(lf, s.id, 'bbox'):
            continue
        sx0 = max(0, int(round(s.bbox[0])))
        sy0 = max(0, int(round(s.bbox[1])))
        sx1 = min(w_img, int(round(s.bbox[0] + s.bbox[2])))
        sy1 = min(h_img, int(round(s.bbox[1] + s.bbox[3])))
        sw_i, sh_i = sx1 - sx0, sy1 - sy0
        if sw_i < 120 or sh_i < 160:
            continue
        excl_card = surf_ink_mask[sy0:sy1, sx0:sx1].copy()
        for mb in media_boxes:
            mx0 = max(0, int(math.floor(mb[0])) - sx0)
            my0 = max(0, int(math.floor(mb[1])) - sy0)
            mx1 = min(sw_i, int(math.ceil(mb[0] + mb[2])) - sx0)
            my1 = min(sh_i, int(math.ceil(mb[1] + mb[3])) - sy0)
            if mx1 > mx0 and my1 > my0:
                excl_card[my0:my1, mx0:mx1] = True
        sub_lab_c = surf_lab[sy0:sy1, sx0:sx1]
        y_b0, y_b1 = int(round(0.32 * sh_i)), int(round(0.94 * sh_i))
        body_clean = ~excl_card[y_b0:y_b1, 8:max(9, sw_i - 8)]
        if int(body_clean.sum()) < 80:
            continue
        body_pts = sub_lab_c[y_b0:y_b1, 8:max(9, sw_i - 8)][body_clean]
        body_med_lab = np.median(body_pts, axis=0)
        # Rows of glyphs and icons can occupy a minority of a flat card body.
        if float(np.percentile(delta_e_cie2000(body_pts, body_med_lab), 75)) > 6.5:
            continue
        max_top_h = min(104, int(round(0.28 * sh_i)))
        hdr_h_det = 0
        for tb in bp.text_blocks:
            tx, ty, tw, th = tb.bbox
            local_settled = settled[max(0, int(ty)):max(0, int(ty+th)), max(0, int(tx)):max(0, int(tx+tw))]
            if local_settled.size and local_settled.mean() >= .9:
                continue
            if _inter(tb.bbox, [sx0, sy0, sw_i, max_top_h]) > 0:
                excl_card[max(0, math.floor(ty) - sy0):max(0, math.ceil(ty + th) - sy0),
                          max(0, math.floor(tx) - sx0):max(0, math.ceil(tx + tw) - sx0)] = True
        reference_row = np.median(sub_lab_c[6:12, 8:sw_i - 8], axis=0)
        for ry_c in range(6, max_top_h + 12):
            if ry_c >= sh_i - 24:
                break
            row_m = ~excl_card[ry_c, 8:max(9, sw_i - 8)]
            if int(row_m.sum()) < max(16, int(0.18 * sw_i)):
                break
            r_pts = sub_lab_c[ry_c, 8:max(9, sw_i - 8)][row_m]
            r_de = delta_e_cie2000(r_pts, body_med_lab)
            same_band = delta_e_cie2000(r_pts, reference_row[row_m]) <= 18.0
            if float((r_de >= 12.0).mean()) >= 0.80 and same_band.mean() >= 0.65:
                hdr_h_det = ry_c + 1
            else:
                break
        if hdr_h_det < 28 or hdr_h_det > max_top_h:
            continue
        post_m = ~excl_card[hdr_h_det + 4:min(sh_i, hdr_h_det + 22), 8:max(9, sw_i - 8)]
        media_below = any(
            abs(my - (sy0 + hdr_h_det)) <= 16
            and min(sx1, mx + mw) - max(sx0, mx) >= 0.75 * sw_i
            for mx, my, mw, _ in media_boxes
        )
        if not media_below:
            if int(post_m.sum()) < 24:
                continue
            post_de = delta_e_cie2000(sub_lab_c[hdr_h_det + 4:min(sh_i, hdr_h_det + 22), 8:sw_i - 8][post_m], body_med_lab)
            if np.median(post_de) > 6.5:
                continue
        existing_hp = next(
            (
                hp for hp in bp.shapes
                if hp.id != s.id
                and hp.role in ('header_pill', 'banner', 'section_tag')
                and abs(hp.bbox[1] - s.bbox[1]) <= 24.0
                and hp.bbox[1] + hp.bbox[3] <= s.bbox[1] + float(hdr_h_det) + 14.0
                and s.bbox[0] - 8.0 <= hp.bbox[0]
                and hp.bbox[0] + hp.bbox[2] <= s.bbox[0] + s.bbox[2] + 8.0
            ),
            None,
        )
        # A grounded proposal can include a page gutter. Measure the sustained
        # colored columns inside the band, away from its rounded top corners.
        band_slice = slice(max(6, hdr_h_det // 3), hdr_h_det - 3)
        valid = ~excl_card[band_slice]
        visible = (delta_e_cie2000(sub_lab_c[band_slice], body_med_lab) >= 12.0) & valid
        hits = (valid.sum(axis=0) >= 3) & (visible.sum(axis=0) >= 0.65 * valid.sum(axis=0))
        runs = np.flatnonzero(np.convolve(hits.astype(int), np.ones(5, dtype=int), mode='valid') == 5)
        left, right = sx0, sx1
        if len(runs) and runs[-1] + 5 - runs[0] >= 0.75 * sw_i:
            left, right = sx0 + int(runs[0]), sx0 + int(runs[-1]) + 5
            if media_below and any(
                abs(my - (sy0 + hdr_h_det)) <= 16 and abs(mx - left) <= 6 and abs(mx + mw - right) <= 6
                for mx, my, mw, _ in media_boxes
            ):
                s.bbox = [float(left), s.bbox[1], float(right - left), s.bbox[3]]
                source_bboxes[s.id] = list(s.bbox)
        new_hdr_bb = [float(left), float(sy0), float(right - left), float(hdr_h_det)]
        if existing_hp is not None:
            if not _is_locked(lf, existing_hp.id, 'bbox') and existing_hp.bbox[2] < 0.88 * s.bbox[2]:
                existing_hp.bbox = list(new_hdr_bb)
                if s.geometry == 'roundRect':
                    existing_hp.geometry = 'round2SameRect'
                existing_hp.fill_mode = 'linear_gradient'
                source_bboxes[existing_hp.id] = list(new_hdr_bb)
        else:
            has_top_text = any(
                tb.bbox[1] >= s.bbox[1] - 4.0
                and tb.bbox[1] + tb.bbox[3] <= s.bbox[1] + float(hdr_h_det) + 8.0
                and _inter(tb.bbox, new_hdr_bb) >= 0.50 * max(1.0, tb.bbox[2] * tb.bbox[3])
                for tb in bp.text_blocks
            )
            if has_top_text:
                nid_h = f'sh_hdr_{s.id}'
                while nid_h in used_shape_ids:
                    nid_h += '_h'
                used_shape_ids.add(nid_h)
                new_hp = NativeShapeSpec(
                    id=nid_h,
                    role='header_pill',
                    geometry=('round2SameRect' if s.geometry == 'roundRect' else 'rect'),
                    bbox=list(new_hdr_bb),
                    parent_id=s.id,
                    grid_group=(f'{s.grid_group}_hdr' if s.grid_group else None),
                    fill_mode='linear_gradient',
                    corner_radius_px=s.corner_radius_px,
                )
                added_hdr_shapes.append(new_hp)
                source_bboxes[nid_h] = list(new_hdr_bb)
    if added_hdr_shapes:
        bp.shapes.extend(added_hdr_shapes)

    # 4. Sample shape styles with pixel-level `fg_ink_mask` & flag `shape_recon_suspect` (`<=160px`)
    shape_styles: dict[str, dict] = {}
    shape_recon_suspect: dict[str, dict] = {}
    decorations = {}

    _align_stacked_cards(bp, lf)
    _align_marks(bp, src_lab, source_bboxes, grounded_sample_bboxes, lf)
    for s in bp.shapes:
        s_src_bb = source_bboxes.get(s.id)
        if s_src_bb and s.role in ('header_pill', 'banner', 'section_tag') and float(s.bbox[2]) >= 1.25 * max(1.0, float(s_src_bb[2])):
            s_samp_bb = s.bbox
        else:
            s_samp_bb = s_src_bb or grounded_sample_bboxes.get(s.id, s.bbox)
        s_area_c = max(1.0, float(s_samp_bb[2]) * float(s_samp_bb[3]))
        s_media_boxes = list(media_boxes)
        if s.role in ('card', 'subcard', 'outer_group_frame') and s_area_c >= 4000.0:
            for c_sh in bp.shapes:
                if c_sh.id == s.id or c_sh.role == 'outer_group_frame':
                    continue
                c_area = max(1.0, float(c_sh.bbox[2]) * float(c_sh.bbox[3]))
                if c_area <= 0.65 * s_area_c and _inter(c_sh.bbox, s_samp_bb) >= 0.65 * c_area:
                    s_media_boxes.append(list(c_sh.bbox))
        st_dict, suspect = _sample_shape_style(
            surf_rgb,
            s,
            surf_ink_mask,
            sample_bbox=s_samp_bb,
            measure_outline=s.role not in ('card','subcard'),
            src_lab=surf_lab,
            icons=icon_specs,
            media_boxes=s_media_boxes,
            locked_fields=lf,
        )
        decorations[s.id] = measure_decoration(surf_rgb, s, bp, surf_ink_mask, st_dict,
                                               (previous_decorations or {}).get(s.id), lf)
        shape_styles[s.id] = st_dict
        if suspect is not None:
            shape_recon_suspect[s.id] = suspect

    _unify_grid_styles(bp.shapes, shape_styles, locked_fields=lf)
    for shape in bp.shapes:
        style = shape_styles[shape.id]
        record = decorations[shape.id]
        removed_shadow = bool(record.get('shadow')) and not style.get('shadow')
        if record['fill'] != style.get('fill') or record.get('fill_gradient') != style.get('fill_gradient'):
            decorations[shape.id] = measure_decoration(surf_rgb, shape, bp, surf_ink_mask, style, locks=lf)
        if removed_shadow:
            style.pop('shadow', None)
            decorations[shape.id].pop('shadow', None)
            decorations[shape.id].pop('fitted_shadow', None)
            if not style.get('line'):
                decorations[shape.id]['local_bool_mask'] = np.empty((0, 0), dtype=bool)
                decorations[shape.id]['roi_bbox'] = (0, 0, 0, 0)
                decorations[shape.id]['digest'] = hashlib.sha256(b'').hexdigest()

    # 5. Unified containment DAG (`parent_of` + `host_of`) & joint obstacle typography calibration
    shape_by_id = {s.id: s for s in bp.shapes}
    parent_of = _resolve_shape_children(bp.shapes, bp.visual_assets, bp.text_blocks)
    host_of = _resolve_unified_host_dag(bp.shapes, bp.visual_assets, bp.text_blocks, parent_of=parent_of)
    shells = _preserved_scenery_shells(surf_rgb, surf_lab, bp, parent_of, shape_styles, decorations, surf_ink_mask, content_source=src_rgb)
    shell_shapes = [s for s in bp.shapes if s.id in shells]
    for block in bp.text_blocks:
        if block.parent_id in shells:
            host_of[block.id] = parent_of[block.id] = block.parent_id
    for asset in bp.visual_assets:
        if asset.asset_kind != 'icon' or asset.parent_id or parent_of.get(asset.id):
            continue
        ax, ay, aw, ah = asset.bbox
        adjacent = [
            s
            for s in shell_shapes
            if abs((ay + ah / 2) - (s.bbox[1] + s.bbox[3] / 2)) <= 0.55 * s.bbox[3]
            and max(s.bbox[0] - ax - aw, ax - s.bbox[0] - s.bbox[2]) <= 24
        ]
        if len(adjacent) == 1:
            host_of[asset.id] = parent_of[asset.id] = adjacent[0].id
    latin_font, ea_font = _pick_fonts(fonts_copy)
    accent_bar_shapes = _collect_accent_bars(bp.shapes)
    photo_ids = {a.id for a in bp.visual_assets if a.asset_kind == 'photo'}

    text_counts_by_parent: dict[str, int] = {}
    for t_c in bp.text_blocks:
        p_c = parent_of.get(t_c.id)
        if p_c:
            text_counts_by_parent[p_c] = text_counts_by_parent.get(p_c, 0) + 1

    text_nodes: list[dict] = []
    for tb in bp.text_blocks:
        pid = parent_of.get(tb.id)
        enc_shape = shape_by_id.get(pid) if pid else None
        enc_style = shape_styles.get(pid) if pid else None
        same_parent_peers, _ = _collect_sibling_obstacles_for_text(tb, pid, enc_shape, host_of, parent_of, bp)
        if pid in shells:
            same_parent_peers.extend(
                a.bbox for a in bp.visual_assets if a.asset_kind in ('photo', 'embedded_ui', 'icon')
            )
        t_count = text_counts_by_parent.get(pid or '', 1)
        sole_in_card = bool(enc_shape is not None and enc_shape.role == 'card' and t_count == 1 and not same_parent_peers)
        text_nodes.append(
            _calibrate_text_block(
                src_rgb,
                src_lab,
                fg_ink_mask,
                tb,
                ocr_by_id,
                enc_shape,
                enc_style,
                same_parent_peers,
                accent_bar_shapes,
                (w_img, h_img),
                latin_font,
                ea_font,
                font_faces=fonts_copy.get('fonts', []),
                host_of=host_of,
                shape_by_id=shape_by_id,
                shape_styles=shape_styles,
                photo_ids=photo_ids,
                theme=pack.theme,
                preserved_shell=pid in shells,
                gutter_icons=[
                    a.bbox
                    for a in bp.visual_assets
                    if a.asset_kind == 'icon'
                    and max(a.bbox[2:]) >= 18
                    and tb.bbox[0] - 80 <= a.bbox[0]
                    and a.bbox[0] + a.bbox[2] <= tb.bbox[0] + 20
                    and min(tb.bbox[1] + tb.bbox[3], a.bbox[1] + a.bbox[3]) > max(tb.bbox[1], a.bbox[1])
                ],
                sole_text_in_card=sole_in_card,
                text_count_in_parent=t_count,
                locked_fields=lf,
            )
        )

    # Deduplicate tiny VLM-emitted bullet-dot icon assets against native <a:buChar> paragraphs
    bullet_dot_drop_ids: set[str] = set()
    tb_by_id_dedup = {tb.id: tb for tb in bp.text_blocks}
    for tn in text_nodes:
        if not any('bullet' in p for p in (tn.get('paragraphs') or ())):
            continue
        tb_d = tb_by_id_dedup.get(tn['id'])
        src_bb = (tb_d.bbox if tb_d is not None else tn.get('source_text_bbox')) or tn['bbox']
        sx0, sy0, _, sh_d = [float(v) for v in src_bb]
        for va in bp.visual_assets:
            if va.asset_kind != 'icon' or va.id.startswith('va_dd_'):
                continue
            if va.bbox[2] <= 18.0 and va.bbox[3] <= 18.0:
                vx0, vy0, vw, vh = [float(v) for v in va.bbox]
                in_gutter_x = (sx0 - 48.0) <= vx0 and (vx0 + vw) <= (sx0 + 12.0)
                ov_y_dot = min(sy0 + sh_d + 8.0, vy0 + vh) - max(sy0 - 4.0, vy0)
                if in_gutter_x and ov_y_dot >= 0.5 * vh:
                    bullet_dot_drop_ids.add(va.id)
                    if pack is not None:
                        pack.stripped_bullet_boxes.append(list(va.bbox))
    if bullet_dot_drop_ids:
        bp.visual_assets = [va for va in bp.visual_assets if va.id not in bullet_dot_drop_ids]
        host_of = {k: v for k, v in host_of.items() if k not in bullet_dot_drop_ids}
        parent_of = {k: v for k, v in parent_of.items() if k not in bullet_dot_drop_ids}

    measured: dict = {
        'blueprint': bp,
        'parent_of': parent_of,
        'host_of': host_of,
        'shape_styles': shape_styles,
        'text_nodes': text_nodes,
        'text_styles': _sync_text_styles_dict(text_nodes),
        'source_bboxes': source_bboxes,
        'preserved_shell_shape_ids': shells,
        'shape_recon_suspect': shape_recon_suspect,
        'decorations': decorations,
        'masks': local_masks,
        'anchor_pack': pack,
        '_locked_fields': lf,
    }
    return _finalize_layout(measured, (w_img, h_img), source_rgb=src_rgb, surface_rgb=surf_rgb, surface_ink_mask=surf_ink_mask, locked_fields=lf)


def refine_and_measure(
    src_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    ocr_lines: Sequence[dict | CleanedOCRLine] | None = None,
    fonts_data: dict | None = None,
    *,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    ink_masks: dict[str, np.ndarray] | None = None,
    surface_rgb: np.ndarray | None = None,
    surface_settled_mask: np.ndarray | None = None,
    previous_decorations: dict | None = None,
    locked_fields: dict[str, set[str]] | None = None,
    fonts_manifest: dict | None = None,
) -> dict:
    """Backward-compatible wrapper delegating cleanly to `solve_style_and_layout`
    (auto-building `CVAnchorPack` when `anchor_pack is None`, zero caller input mutation)."""
    use_fonts = fonts_data if fonts_data is not None else fonts_manifest
    return solve_style_and_layout(
        src_rgb,
        anchor_pack,
        blueprint,
        ocr_lines,
        use_fonts,
        masks=masks,
        ink_masks=ink_masks,
        previous_decorations=previous_decorations,
        surface_rgb=surface_rgb,
        surface_settled_mask=surface_settled_mask,
        locked_fields=locked_fields,
    )
