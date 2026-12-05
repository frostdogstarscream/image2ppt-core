"""Stage 4 read-only visual asset extraction, quantitative pixel reconstruction error gate,
and solid-core transparent PNG `<p:pic>` fallback."""
from __future__ import annotations

from collections.abc import Sequence
import math
import shutil
try:
    from . import svg_vectorizer
except ImportError:
    svg_vectorizer = None

from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..contracts import Shape
from ..materialize import digest
from ..recovery.vector_icons import try_vectorize_monochrome_icon
from .contracts import (
    AssetBundle,
    AssetPatch,
    CVAnchorPack,
    CleanedOCRLine,
    NativeShapeSpec,
    NativeSlideBlueprint,
    VisualAssetSpec,
)
from .cv_anchors import (
    clean_ocr_lines,
    delta_e_cie2000,
    expand_logo_bbox_cc,
    matching_logo_bounds,
    hex_to_rgb,
    measure_boundary_de2000,
    rgb_to_lab,
)


def _inter_area_box(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _union_box(a: Sequence[float], b: Sequence[float] | None) -> list[float]:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    if b is None or len(b) != 4:
        return [ax0, ay0, aw, ah]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    x0 = min(ax0, bx0)
    y0 = min(ay0, by0)
    x1 = max(ax0 + aw, bx0 + bw)
    y1 = max(ay0 + ah, by0 + bh)
    return [x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)]


def _clip_box(box: Sequence[float], w_img: int, h_img: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w_img - 1)), float(box[0])))
    y0 = max(0.0, min(float(max(0, h_img - 1)), float(box[1])))
    x1 = min(float(w_img), max(x0 + 1.0, float(box[0]) + float(box[2])))
    y1 = min(float(h_img), max(y0 + 1.0, float(box[1]) + float(box[3])))
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]


def _is_multi_cjk_word(s: str) -> bool:
    t = s.strip()
    return len(t) >= 2 and all('\u4e00' <= ch <= '\u9fff' for ch in t)


def _rounded_rect_alpha(w: int, h: int, radius: float) -> np.ndarray:
    """Render 4x supersampled anti-aliased rounded-rect alpha mask."""
    ss = 4
    r = max(0.0, min(float(radius), min(w, h) / 2.0))
    canvas = Image.new('L', (w * ss, h * ss), 0)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=r * ss, fill=255)
    resized = canvas.resize((w, h), Image.Resampling.LANCZOS)
    return np.array(resized, dtype=np.uint8)


def _measure_parallelogram_slant(crop_rgb: np.ndarray, right_slant: bool = True) -> float:
    """Estimate horizontal skew shift (top-to-bottom dx) along left/right edges of slanted thumbnail."""
    h, w = crop_rgb.shape[:2]
    if h < 20 or w < 20:
        return round(min(28.0, h * 0.22), 1)
    bg = crop_rgb[0, 0].astype(np.float32) if right_slant else crop_rgb[h - 1, 0].astype(np.float32)
    diff = np.linalg.norm(crop_rgb.astype(np.float32) - bg, axis=2) > 22.0
    xs_top = np.nonzero(diff[max(2, int(0.1 * h))])[0]
    xs_bot = np.nonzero(diff[min(h - 3, int(0.9 * h))])[0]
    if len(xs_top) and len(xs_bot):
        shift = abs(float(xs_top[0]) - float(xs_bot[0]))
        if 4.0 <= shift <= 0.45 * w:
            return round(shift, 1)
    return round(min(28.0, h * 0.22), 1)


def _parallelogram_alpha(w: int, h: int, slant_px: float, right_slant: bool = True) -> np.ndarray:
    ss = 4
    s = max(0.0, min(float(slant_px), w * 0.42))
    canvas = Image.new('L', (w * ss, h * ss), 0)
    draw = ImageDraw.Draw(canvas)
    if right_slant:
        pts = [(s * ss, 0), ((w - 1) * ss, 0), ((w - 1 - s) * ss, (h - 1) * ss), (0, (h - 1) * ss)]
    else:
        pts = [(0, 0), ((w - 1 - s) * ss, 0), ((w - 1) * ss, (h - 1) * ss), (s * ss, (h - 1) * ss)]
    draw.polygon(pts, fill=255)
    return np.array(canvas.resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)


def _fit_bg_plane(crop_rgb: np.ndarray, rim_px: int = 2) -> np.ndarray:
    """Fit a smooth 2D planar background across a crop from its outer perimeter rim pixels."""
    h, w = crop_rgb.shape[:2]
    if h <= 2 or w <= 2:
        med = np.median(crop_rgb.reshape(-1, 3), axis=0).astype(np.float32)
        return np.broadcast_to(med, (h, w, 3)).copy()
    ring = np.zeros((h, w), dtype=bool)
    r = max(1, min(rim_px, max(1, min(h, w) // 5)))
    ring[:r, :] = True
    ring[-r:, :] = True
    ring[:, :r] = True
    ring[:, -r:] = True
    ry, rx = np.nonzero(ring)
    pts = crop_rgb[ry, rx].astype(np.float32)

    med = np.median(pts, axis=0)
    d = np.linalg.norm(pts - med, axis=1)
    keep = d <= max(20.0, float(np.percentile(d, 70)) * 1.4)
    if int(keep.sum()) >= 8:
        ry, rx, pts = ry[keep], rx[keep], pts[keep]

    ny = (ry.astype(np.float32) / max(1, h)) - 0.5
    nx = (rx.astype(np.float32) / max(1, w)) - 0.5
    A = np.column_stack([np.ones_like(nx), nx, ny])
    coefs, *_ = np.linalg.lstsq(A, pts, rcond=None)
    gy, gx = np.mgrid[0:h, 0:w]
    gy_n = (gy.astype(np.float32) / max(1, h)) - 0.5
    gx_n = (gx.astype(np.float32) / max(1, w)) - 0.5
    plane = coefs[0] + gx_n[..., None] * coefs[1] + gy_n[..., None] * coefs[2]
    return np.clip(plane, 0.0, 255.0)


def _count_raw_cut_edge_px(
    rgba: np.ndarray,
    *,
    alpha_thr: int = 24,
    extra_cut_mask: np.ndarray | None = None,
) -> int:
    """Count foreground pixels (`alpha > 24`) severed along the raw pre-pad crop border
    or an internal container mask boundary."""
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return 0
    h, w = rgba.shape[:2]
    if h < 2 or w < 2:
        return 0
    a = rgba[..., 3]
    top_n = int((a[0, :] > alpha_thr).sum())
    bot_n = int((a[-1, :] > alpha_thr).sum())
    left_n = int((a[1:-1, 0] > alpha_thr).sum()) if h > 2 else 0
    right_n = int((a[1:-1, -1] > alpha_thr).sum()) if h > 2 else 0
    cut_px = top_n + bot_n + left_n + right_n
    if extra_cut_mask is not None and extra_cut_mask.shape == (h, w):
        interior_cut = extra_cut_mask.copy()
        interior_cut[0, :] = False
        interior_cut[-1, :] = False
        interior_cut[:, 0] = False
        interior_cut[:, -1] = False
        cut_px += int(((a > alpha_thr) & interior_cut).sum())
    return cut_px


def _pad_transparent(
    rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    canvas_wh: tuple[int, int],
    pad_px: int = 3,
    text_excl: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Tightly crop to visible ink then add a transparent border."""
    fx, fy, fw, fh = bbox
    w_img, h_img = canvas_wh
    if text_excl is not None:
        excluded = text_excl[fy : fy + fh, fx : fx + fw]
        if excluded.any():
            rgba = rgba.copy()
            rgba[cv2.dilate(excluded.astype('uint8'), np.ones((3, 3), np.uint8)).astype(bool)] = 0
    vis = rgba[..., 3] >= 12
    if vis.any():
        ys, xs = np.nonzero(vis)
        tx0, ty0 = int(xs.min()), int(ys.min())
        tx1, ty1 = int(xs.max()) + 1, int(ys.max()) + 1
        rgba = rgba[ty0:ty1, tx0:tx1]
        fx += tx0
        fy += ty0
        fw, fh = tx1 - tx0, ty1 - ty0

    left = min(pad_px, max(0, fx))
    top = min(pad_px, max(0, fy))
    right = min(pad_px, max(0, w_img - (fx + fw)))
    bottom = min(pad_px, max(0, h_img - (fy + fh)))
    if left or top or right or bottom:
        rgba = np.pad(rgba, ((top, bottom), (left, right), (0, 0)), mode='constant', constant_values=0)
    return rgba, (fx - left, fy - top, rgba.shape[1], rgba.shape[0])


def _ensure_min_rgba_canvas(
    rgba: np.ndarray,
    bbox: tuple[int, int, int, int] | Sequence[float],
    canvas_wh: tuple[int, int],
    min_side: int = 14,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Symmetrically pad RGBA canvas bbox to `min(w, h) >= min_side` within `canvas_wh` so `<14px` slivers never leak."""
    fx, fy, fw, fh = [int(round(float(v))) for v in bbox[:4]]
    h_a, w_a = rgba.shape[:2]
    fw, fh = w_a, h_a
    w_img, h_img = canvas_wh
    target_w = min(w_img, max(fw, min_side))
    target_h = min(h_img, max(fh, min_side))
    need_w = max(0, target_w - fw)
    need_h = max(0, target_h - fh)
    if need_w == 0 and need_h == 0:
        return rgba, (fx, fy, fw, fh)

    pad_l = min(need_w // 2, max(0, fx))
    pad_r = min(need_w - pad_l, max(0, w_img - (fx + fw)))
    if pad_l + pad_r < need_w:
        extra_l = min(need_w - (pad_l + pad_r), max(0, fx - pad_l))
        pad_l += extra_l
        extra_r = min(need_w - (pad_l + pad_r), max(0, w_img - (fx + fw + pad_r)))
        pad_r += extra_r

    pad_t = min(need_h // 2, max(0, fy))
    pad_b = min(need_h - pad_t, max(0, h_img - (fy + fh)))
    if pad_t + pad_b < need_h:
        extra_t = min(need_h - (pad_t + pad_b), max(0, fy - pad_t))
        pad_t += extra_t
        extra_b = min(need_h - (pad_t + pad_b), max(0, h_img - (fy + fh + pad_b)))
        pad_b += extra_b

    if pad_l or pad_r or pad_t or pad_b:
        rgba = np.pad(rgba, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode='constant', constant_values=0)
    return rgba, (fx - pad_l, fy - pad_t, int(rgba.shape[1]), int(rgba.shape[0]))


def _iou_box(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _inter_area_box(a, b)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, float(a[2])) * max(0.0, float(a[3])) + max(0.0, float(b[2])) * max(0.0, float(b[3])) - inter
    return inter / max(1e-6, ua)


def _is_displaced_icon_scrap(
    cand_bbox: Sequence[float],
    seed_bbox: Sequence[float],
) -> bool:
    """Reject displaced icon scraps with zero overlap on `seed_bbox` and center distance `> 0.65 * max(bw, bh)`."""
    if _inter_area_box(cand_bbox, seed_bbox) > 0.0:
        return False
    bx, by, bw, bh = [float(v) for v in seed_bbox[:4]]
    cx, cy = bx + bw * 0.5, by + bh * 0.5
    ccx = float(cand_bbox[0]) + float(cand_bbox[2]) * 0.5
    ccy = float(cand_bbox[1]) + float(cand_bbox[3]) * 0.5
    return math.hypot(ccx - cx, ccy - cy) > 0.65 * max(1.0, bw, bh)


def measure_icon_cutout_quality(
    rgba: np.ndarray,
    bbox: tuple[int, int, int, int] | Sequence[float],
    source_rgb: np.ndarray,
    *,
    pre_pad_rgba: np.ndarray | None = None,
    extra_cut_mask: np.ndarray | None = None,
    backing_rgb: np.ndarray | None = None,
) -> dict:
    """Measure transparent icon edge clipping (`raw_cut_edge_px` BEFORE `_pad_transparent`)
    and composited reconstruction MAE."""
    if rgba is None or rgba.size == 0 or rgba.ndim != 3 or rgba.shape[2] != 4:
        return {'border_clipped': True, 'raw_cut_edge_px': 999, 'recon_mae': 999.0, 'fg_fraction': 0.0}
    bx, by, bw, bh = [int(round(float(v))) for v in bbox[:4]]
    h_img, w_img = source_rgb.shape[:2]
    ix0, iy0 = max(0, bx), max(0, by)
    ix1, iy1 = min(w_img, bx + bw), min(h_img, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return {'border_clipped': True, 'raw_cut_edge_px': 999, 'recon_mae': 999.0, 'fg_fraction': 0.0}
    crop = source_rgb[iy0:iy1, ix0:ix1].astype(np.float32)
    sub = rgba[(iy0 - by):(iy1 - by), (ix0 - bx):(ix1 - bx)]
    if sub.shape[:2] != crop.shape[:2]:
        return {'border_clipped': True, 'raw_cut_edge_px': 999, 'recon_mae': 999.0, 'fg_fraction': 0.0}
    sh, sw = sub.shape[:2]

    # 1. Measure raw_cut_edge_px BEFORE _pad_transparent when unpadded RGBA is supplied (or on raw sub)
    raw_target = pre_pad_rgba if pre_pad_rgba is not None else sub
    raw_cut_edge_px = _count_raw_cut_edge_px(raw_target, alpha_thr=24, extra_cut_mask=extra_cut_mask)

    # 2. When only post-pad RGBA is provided, detect hard-sliced strokes (`alpha >= 210` right at the `alpha >= 12`
    # outer boundary where the next pixel has `alpha < 12`!) continuing seamlessly into `source_rgb`
    vis_any = sub[..., 3] >= 12
    if pre_pad_rgba is None and raw_cut_edge_px == 0 and vis_any.any() and sh >= 6 and sw >= 6:
        vy_h, vx_h = np.nonzero(vis_any)
        vx0_h, vx1_h = int(vx_h.min()), int(vx_h.max())
        vy0_h, vy1_h = int(vy_h.min()), int(vy_h.max())
        ox0, oy0 = max(0, ix0 - 4), max(0, iy0 - 4)
        ox1, oy1 = min(w_img, ix1 + 4), min(h_img, iy1 + 4)
        ring_mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
        ring_mask[(iy0 - oy0):(iy1 - oy0), (ix0 - ox0):(ix1 - ox0)] = False
        ring_pts = source_rgb[oy0:oy1, ox0:ox1][ring_mask].astype(np.float32)
        bg_ref = np.median(ring_pts, axis=0) if len(ring_pts) >= 8 else np.median(crop.reshape(-1, 3), axis=0)

        def _count_severed_span(in_rgb: np.ndarray, out_rgb: np.ndarray, a_vec: np.ndarray) -> int:
            if len(a_vec) == 0:
                return 0
            hard_m = a_vec >= 210
            same_stroke = np.max(np.abs(in_rgb - out_rgb), axis=1) <= 18.0
            non_bg = np.linalg.norm(out_rgb - bg_ref[None, :], axis=1) >= 35.0
            cnt = int((hard_m & same_stroke & non_bg).sum())
            return cnt if cnt >= 4 else 0

        sev_px = 0
        if vx0_h > 0 and ix0 + vx0_h - 1 >= 0:
            sev_px += _count_severed_span(
                crop[vy0_h:vy1_h + 1, vx0_h],
                source_rgb[iy0 + vy0_h:iy0 + vy1_h + 1, ix0 + vx0_h - 1].astype(np.float32),
                sub[vy0_h:vy1_h + 1, vx0_h, 3],
            )
        if vx1_h < sw - 1 and ix0 + vx1_h + 1 < w_img:
            sev_px += _count_severed_span(
                crop[vy0_h:vy1_h + 1, vx1_h],
                source_rgb[iy0 + vy0_h:iy0 + vy1_h + 1, ix0 + vx1_h + 1].astype(np.float32),
                sub[vy0_h:vy1_h + 1, vx1_h, 3],
            )
        if vy0_h > 0 and iy0 + vy0_h - 1 >= 0:
            sev_px += _count_severed_span(
                crop[vy0_h, vx0_h:vx1_h + 1],
                source_rgb[iy0 + vy0_h - 1, ix0 + vx0_h:ix0 + vx1_h + 1].astype(np.float32),
                sub[vy0_h, vx0_h:vx1_h + 1, 3],
            )
        if vy1_h < sh - 1 and iy0 + vy1_h + 1 < h_img:
            sev_px += _count_severed_span(
                crop[vy1_h, vx0_h:vx1_h + 1],
                source_rgb[iy0 + vy1_h + 1, ix0 + vx0_h:ix0 + vx1_h + 1].astype(np.float32),
                sub[vy1_h, vx0_h:vx1_h + 1, 3],
            )
        if sev_px > 0:
            raw_cut_edge_px += sev_px

    vis_110 = sub[..., 3] >= 110
    border_clipped = raw_cut_edge_px >= 3
    if not border_clipped and sh >= 6 and sw >= 6:
        border_clipped = any(
            int(edge.sum()) >= 3
            for edge in (vis_110[0, :], vis_110[-1, :], vis_110[:, 0], vis_110[:, -1])
        )

    if backing_rgb is not None and backing_rgb.shape[:2] == (sh, sw):
        bg_plane = backing_rgb.astype(np.float32)
    else:
        bg_m = sub[..., 3] == 0
        if int(bg_m.sum()) >= 12:
            by_m, bx_m = np.nonzero(bg_m)
            ny = (by_m.astype(np.float32) / max(1, sh)) - 0.5
            nx = (bx_m.astype(np.float32) / max(1, sw)) - 0.5
            A = np.column_stack([np.ones_like(nx), nx, ny])
            coefs, *_ = np.linalg.lstsq(A, crop[by_m, bx_m], rcond=None)
            gy, gx = np.mgrid[0:sh, 0:sw]
            gy_n = (gy.astype(np.float32) / max(1, sh)) - 0.5
            gx_n = (gx.astype(np.float32) / max(1, sw)) - 0.5
            bg_plane = np.clip(coefs[0] + gx_n[..., None] * coefs[1] + gy_n[..., None] * coefs[2], 0.0, 255.0)
        else:
            bg_plane = _fit_bg_plane(source_rgb[iy0:iy1, ix0:ix1], rim_px=2)

    alpha = sub[..., 3].astype(np.float32) / 255.0
    recon = sub[..., :3].astype(np.float32) * alpha[..., None] + bg_plane * (1.0 - alpha[..., None])
    recon_mae = float(np.abs(recon - crop).mean())
    fg_fraction = float((sub[..., 3] >= 32).mean())
    return {
        'border_clipped': bool(border_clipped),
        'raw_cut_edge_px': int(raw_cut_edge_px),
        'recon_mae': round(recon_mae, 2),
        'fg_fraction': round(fg_fraction, 4),
    }


def _unmix_fg_solid_core(
    crop_rgb: np.ndarray,
    *,
    bg_override_rgb: np.ndarray | None = None,
    close_enclosed_holes: bool = False,
    excl_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Solid-core foreground RGBA extractor: preserves 100% `alpha=255` + raw `crop_rgb` on all
    solid stroke/interior cores (`erode(3x3)` or `DeltaE >= 11.0`), applying color-unmixing strictly
    on the 2-3px outer anti-aliased boundary ring. Never crushes medium-contrast multi-color strokes."""
    h, w = crop_rgb.shape[:2]
    if h < 2 or w < 2:
        return np.dstack([crop_rgb, np.full((h, w), 255, dtype=np.uint8)]), 0

    bg_plane = (
        bg_override_rgb.astype(np.float32)
        if (bg_override_rgb is not None and bg_override_rgb.shape == (h, w, 3))
        else _fit_bg_plane(crop_rgb, rim_px=3)
    )
    px = crop_rgb.astype(np.float32)
    crop_lab = rgb_to_lab(crop_rgb)
    bg_lab = rgb_to_lab(bg_plane)

    de = delta_e_cie2000(crop_lab, bg_lab)
    dist = np.linalg.norm(px - bg_plane, axis=2)
    if excl_mask is not None and excl_mask.shape == (h, w):
        de = np.where(excl_mask, 0.0, de)
        dist = np.where(excl_mask, 0.0, dist)

    max_de = float(de.max())
    max_d = float(dist.max())
    if max_de < 5.0 and max_d < 12.0:
        return np.dstack([crop_rgb, np.zeros((h, w), dtype=np.uint8)]), 0

    fg_strong = (de >= 7.0) | (dist >= 18.0)
    fg_weak = (de >= 4.2) | (dist >= 11.0)
    if not fg_strong.any():
        fg_strong = de >= max(4.5, max_de * 0.55)
    if not fg_strong.any():
        return np.dstack([crop_rgb, np.zeros((h, w), dtype=np.uint8)]), 0

    # Hysteresis CC growth from strong foreground seeds
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_weak.astype(np.uint8), 8)
    sil = np.zeros((h, w), dtype=bool)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        comp = lbl == cid
        if (comp & fg_strong).any():
            sil |= comp

    if not sil.any():
        return np.dstack([crop_rgb, np.zeros((h, w), dtype=np.uint8)]), 0

    if close_enclosed_holes:
        closed = cv2.morphologyEx(sil.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        inv = (~closed).astype(np.uint8)
        pad_inv = np.pad(inv, 1, constant_values=1)
        cv2.floodFill(pad_inv, None, (0, 0), 2)
        sil_filled = pad_inv[1:-1, 1:-1] != 2
    else:
        # Close only 1px internal stroke pinholes while keeping background letter counters transparent
        sil_filled = cv2.morphologyEx(sil.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)) > 0

    eroded_core = cv2.erode(sil_filled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # Also lock thin crisp multi-color strokes (de >= 12.5) inside sil_filled to solid alpha=255
    solid_core = sil_filled & (eroded_core | (de >= 12.5) | (dist >= 32.0))

    # 2-3px outer AA ring around silhouette
    aa_outer = cv2.dilate(sil_filled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    aa_band = aa_outer & (~solid_core)
    if excl_mask is not None and excl_mask.shape == (h, w):
        aa_band &= (~excl_mask)

    # Local reference contrast from nearby core pixels (prevents deep-blue strokes from crushing medium-contrast strokes)
    core_de_map = np.where(solid_core, np.maximum(de, 12.0), 0.0).astype(np.float32)
    local_ref_de = cv2.dilate(core_de_map, np.ones((7, 7), np.uint8))
    local_ref_de = np.maximum(local_ref_de, 12.0)

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[solid_core] = 1.0
    if aa_band.any():
        lo_de = 2.6
        a_ring = np.clip((de - lo_de) / np.maximum(6.0, local_ref_de * 0.78 - lo_de), 0.0, 1.0)
        alpha[aa_band] = np.where(a_ring[aa_band] >= 0.06, a_ring[aa_band], 0.0)

    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    raw_cut = _count_raw_cut_edge_px(np.dstack([crop_rgb, alpha_u8]), alpha_thr=24)

    # Boundary-only AA unmixing (`16 <= alpha_u8 <= 245`); solid core keeps exact raw `crop_rgb`
    rgb_out = crop_rgb.copy()
    unmix_m = (alpha_u8 >= 16) & (alpha_u8 <= 245) & (~solid_core)
    if unmix_m.any():
        a_u = np.maximum(alpha[unmix_m], 0.18)[:, None]
        unmixed = (px[unmix_m] - (1.0 - alpha[unmix_m])[:, None] * bg_plane[unmix_m]) / a_u
        rgb_out[unmix_m] = np.clip(np.rint(unmixed), 0, 255).astype(np.uint8)

    return np.dstack([rgb_out, alpha_u8]), raw_cut


def _scenic_logo_ink(source, box):
    """Separate compact dark brand strokes from broad, light scenic bands in a padded crop."""
    x, y, w, h = box
    pad = min(32, max(8, round(h / 3)))
    left, top = max(0, x - pad), max(0, y - pad)
    crop = source[top : min(source.shape[0], y + h + pad), left : min(source.shape[1], x + w + pad)]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 190:
        return None
    radius = max(6, min(22, round(min(w, h) / 5)))
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    local_light = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, element)
    contrast = cv2.subtract(local_light, gray)
    cores = ((contrast >= 40) & (gray < np.median(gray) - 42)).astype('uint8')
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cores)
    # Exclude scenery entering the observation at its edge, and structures from outside the logo.
    candidates = []
    for k in range(1, n):
        cx, cy, cw, ch, count = stats[k]
        if (
            count < 4
            or min(cx, cy) <= 0
            or cx + cw >= gray.shape[1]
            or cy + ch >= gray.shape[0]
            or not (x <= left + cx + cw / 2 <= x + w and y - pad <= top + cy + ch / 2 <= y + h)
        ):
            continue
        candidates.append(k)
    if not candidates:
        return None
    main = max(candidates, key=lambda k: stats[k, cv2.CC_STAT_AREA])
    mx, my, mw, mh, _ = stats[main]
    near = max(mw, mh) * 0.35
    group = [
        k
        for k in candidates
        if _inter_area_box(stats[k, :4], [mx - near, my - near, mw + 2 * near, mh + 2 * near]) > 0
    ]
    core = np.isin(labels, group).astype('uint8')
    if core.sum() < 40 or core.sum() > 0.48 * gray.size:
        return None
    fringe = cv2.dilate(core, np.ones((5, 5), np.uint8)).astype(bool) & (contrast >= 5)
    rgba = np.dstack([crop, (fringe * 255).astype('uint8')])
    return _pad_transparent(
        rgba, (left, top, crop.shape[1], crop.shape[0]), (source.shape[1], source.shape[0]), pad_px=2
    )


def _unmix_fg_planar(
    crop_rgb: np.ndarray,
    *,
    tight_crop: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Solid-core planar foreground RGBA extractor preserving medium-contrast multi-color strokes."""
    h, w = crop_rgb.shape[:2]
    rgba, _ = _unmix_fg_solid_core(crop_rgb, close_enclosed_holes=False)
    alpha_u8 = rgba[..., 3]
    if not (alpha_u8 >= 16).any():
        return np.dstack([crop_rgb, np.full((h, w), 255, dtype=np.uint8)]), (0, 0, w, h)

    if tight_crop:
        vis = alpha_u8 >= 24
        nlab, labs, stats, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), 8)
        cx, cy = w * 0.5, h * 0.5
        keep = np.zeros_like(vis)
        for idx in range(1, nlab):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            bx, by, bw_c, bh_c, _ = [int(v) for v in stats[idx]]
            near_center = (bx - 4 <= cx <= bx + bw_c + 4) and (by - 4 <= cy <= by + bh_c + 4)
            touches_edge = bx == 0 or by == 0 or (bx + bw_c) >= w or (by + bh_c) >= h
            if area >= 6 and (not touches_edge or near_center or area >= 20):
                keep |= (labs == idx)
        if keep.any():
            ys, xs = np.nonzero(keep)
            tx0 = max(0, int(xs.min()) - 2)
            ty0 = max(0, int(ys.min()) - 2)
            tx1 = min(w, int(xs.max()) + 3)
            ty1 = min(h, int(ys.max()) + 3)
            return rgba[ty0:ty1, tx0:tx1], (tx0, ty0, tx1 - tx0, ty1 - ty0)
    return rgba, (0, 0, w, h)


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
            or getattr(sh, 'host_id', None) == photo_id
            or hosts.get(sh.id) == photo_id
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


def duplicate_badge_icons(records, blueprint, preferred=()):
    """Resolve competing glyphs within one compact badge, retaining its solid composite first."""
    slots = {
        s.id: s.bbox for s in blueprint.shapes if s.role in ('subcard', 'circle_badge') and max(s.bbox[2:]) <= 160
    }
    parents = {a.id: a.parent_id for a in blueprint.visual_assets}
    retained = {}
    duplicates = set()
    icons = sorted(
        (a for a in records if a.get('asset_kind') == 'icon'),
        key=lambda a: (not a.get('is_composite_widget'), a['id'] not in preferred),
    )
    for icon in icons:
        box = icon['bbox']
        area = max(1, box[2] * box[3])
        slot = parents.get(icon['id'])
        if slot not in slots:
            slot = next((sid for sid, sb in slots.items() if _inter_area_box(box, sb) >= 0.65 * area), None)
        if slot is None:
            continue
        peers = retained.setdefault(slot, [])
        if any(_inter_area_box(box, peer) >= 0.65 * min(area, peer[2] * peer[3]) for peer in peers):
            duplicates.add(icon['id'])
        else:
            peers.append(box)
    return duplicates


def _sibling_icon_bounds(box, siblings):
    """Separate adjacent rows and columns at the midpoint of the gap between seeds."""
    x, y, width, height = box
    right, bottom = x + width, y + height
    limits = {}
    others = []
    for other in siblings:
        if _iou_box(box, other) >= 0.25:
            continue
        ox, oy, ow, oh = other
        others.append(other)
        if min(right, ox + ow) > max(x, ox):
            if oy >= bottom:
                limits['bottom_limit_y'] = min(limits.get('bottom_limit_y', math.inf), (bottom + oy) / 2)
            elif oy + oh <= y:
                limits['top_limit_y'] = max(limits.get('top_limit_y', -math.inf), (y + oy + oh) / 2)
        if min(bottom, oy + oh) > max(y, oy):
            if ox >= right:
                limits['right_limit_x'] = min(limits.get('right_limit_x', math.inf), (right + ox) / 2)
            elif ox + ow <= x:
                limits['left_limit_x'] = max(limits.get('left_limit_x', -math.inf), (x + ox + ow) / 2)
    return limits, others


def _icon_clearance(box, text_boxes):
    x, y, w, h = box
    limits = {}

    def constrain(key, value, op):
        limits[key] = op(limits.get(key, value), value)

    for tx, ty, tw, th in text_boxes:
        horizontal_overlap = min(x + w, tx + tw) - max(x, tx)
        vertical_overlap = min(y + h, ty + th) - max(y, ty)
        # A diagonal label can enter both search bands. Clip the facing side
        # rather than slicing the icon across its other axis as well.
        if horizontal_overlap >= max(4.0, 0.25 * min(w, tw)) and horizontal_overlap > vertical_overlap:
            if ty + th / 2 >= y + 0.75 * h and ty - 2 > y + 0.25 * h:
                constrain('bottom_limit_y', ty - 2, min)
            elif ty + th / 2 <= y + 0.25 * h and ty + th + 2 < y + 0.75 * h:
                constrain('top_limit_y', ty + th + 2, max)
        if vertical_overlap >= max(4.0, 0.25 * min(h, th)) and vertical_overlap > horizontal_overlap:
            if tx + tw / 2 >= x + 0.75 * w and tx - 2 > x + 0.25 * w:
                constrain('right_limit_x', tx - 2, min)
            elif tx + tw / 2 <= x + 0.25 * w and tx + tw + 2 < x + 0.75 * w:
                constrain('left_limit_x', tx + tw + 2, max)
    return limits


def _expand_asset_bbox_outward_cc(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    seed_bbox: Sequence[float],
    *,
    asset_kind: str,
    text_excl: np.ndarray | None = None,
    container_excl: np.ndarray | None = None,
    pad_px_override: float | None = None,
    right_limit_x: float | None = None,
    left_limit_x: float | None = None,
    top_limit_y: float | None = None,
    bottom_limit_y: float | None = None,
) -> list[float]:
    """Expand source crop box outward along foreground CCs (`DeltaE2000 >= 5.0`), up to
    `+80px` X / `+24px` Y on logos and `+20px` on icons (or `AssetPatch.pad_px`)."""
    h_img, w_img = source_rgb.shape[:2]
    sb = _clip_box(seed_bbox, w_img, h_img)
    sx0, sy0, sw, sh = sb
    sx1, sy1 = sx0 + sw, sy0 + sh

    if asset_kind == 'icon':
        sx0 = max(sx0, left_limit_x) if left_limit_x is not None else sx0
        sy0 = max(sy0, top_limit_y) if top_limit_y is not None else sy0
        sx1 = min(sx1, right_limit_x) if right_limit_x is not None else sx1
        sy1 = min(sy1, bottom_limit_y) if bottom_limit_y is not None else sy1
        if sx1 <= sx0 or sy1 <= sy0:
            return [sx0, sy0, 0.0, 0.0]
        sw, sh = sx1 - sx0, sy1 - sy0
        sb = [sx0, sy0, sw, sh]
    if asset_kind == 'logo':
        sb = _union_box(sb, expand_logo_bbox_cc(source_rgb, sb))
        sx0, sy0, sw, sh = sb
        sx1, sy1 = sx0 + sw, sy0 + sh
        max_dx = max(80.0, float(pad_px_override or 0.0))
        max_dy = max(24.0, float(pad_px_override or 0.0))
    else:
        max_dx = max(20.0, float(pad_px_override or 0.0))
        max_dy = max(20.0, float(pad_px_override or 0.0))

    wx0 = max(0, int(math.floor(sx0 - max_dx)))
    wy0 = max(0, int(math.floor(sy0 - max_dy)))
    wx1 = min(w_img, int(math.ceil(sx1 + max_dx)))
    wy1 = min(h_img, int(math.ceil(sy1 + max_dy)))
    if left_limit_x is not None:
        wx0 = max(wx0, math.ceil(left_limit_x))
    if top_limit_y is not None:
        wy0 = max(wy0, math.ceil(top_limit_y))
    if bottom_limit_y is not None:
        wy1 = min(wy1, math.floor(bottom_limit_y))
    if right_limit_x is not None:
        wx1 = min(wx1, int(math.ceil(right_limit_x)))
    if wx1 - wx0 < 8 or wy1 - wy0 < 8:
        return sb

    win_rgb = source_rgb[wy0:wy1, wx0:wx1]
    win_lab = source_lab[wy0:wy1, wx0:wx1]
    wh, ww = win_rgb.shape[:2]
    if container_excl is not None and asset_kind != 'logo':
        in_cont = ~container_excl[wy0:wy1, wx0:wx1]
        if text_excl is not None:
            in_cont_bg = in_cont & (~text_excl[wy0:wy1, wx0:wx1])
        else:
            in_cont_bg = in_cont
        if int(in_cont_bg.sum()) >= 24:
            # Estimate background strictly from container interior mode (never exterior slide sky outside pill/oval!)
            pts_c = win_rgb[in_cont_bg]
            q_c = (pts_c.astype(np.int32) // 8) * 8 + 4
            u_v, u_n = np.unique(q_c, axis=0, return_counts=True)
            mode_c = u_v[u_n.argmax()].astype(np.float32)
            inl_c = np.linalg.norm(pts_c.astype(np.float32) - mode_c, axis=1) <= 20.0
            med_c = np.median(pts_c[inl_c], axis=0).astype(np.float32) if int(inl_c.sum()) >= 8 else mode_c
            bg_plane = np.broadcast_to(med_c, (wh, ww, 3)).copy()
        else:
            bg_plane = _fit_bg_plane(win_rgb, rim_px=3)
    else:
        bg_plane = _fit_bg_plane(win_rgb, rim_px=3)
    bg_lab = rgb_to_lab(bg_plane)
    de = delta_e_cie2000(win_lab, bg_lab)
    if asset_kind == 'logo':
        fg = de >= 5.0
    else:
        srx0 = max(0, min(ww - 1, int(round(sx0 - wx0))))
        sry0 = max(0, min(wh - 1, int(round(sy0 - wy0))))
        srx1 = max(srx0 + 1, min(ww, int(round(sx1 - wx0))))
        sry1 = max(sry0 + 1, min(wh, int(round(sy1 - wy0))))
        seed_de = de[sry0:sry1, srx0:srx1]
        seed_p85 = float(np.percentile(seed_de, 85)) if seed_de.size > 0 else 6.5
        fg = de >= min(16.0, max(6.5, seed_p85 * 0.32))
    if text_excl is not None and asset_kind != 'logo':
        fg &= (~text_excl[wy0:wy1, wx0:wx1])
    if container_excl is not None and asset_kind != 'logo':
        fg &= (~container_excl[wy0:wy1, wx0:wx1])

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    seed_rel = [sx0 - wx0, sy0 - wy0, sw, sh]
    boxes: list[list[float]] = []
    selected: list[bool] = []
    for cid in range(1, n_cc):
        bx, by, bw_c, bh_c, area = [int(v) for v in stats[cid]]
        if area < 4:
            continue
        # Ignore full-window container border walls or clipped capsule border arcs touching >=2 window edges
        if (bw_c >= int(0.88 * ww) and bh_c <= 5) or (bh_c >= int(0.88 * wh) and bw_c <= 5):
            continue
        if asset_kind == 'icon':
            edge_touches = int(bx == 0) + int(by == 0) + int(bx + bw_c >= ww) + int(by + bh_c >= wh)
            if edge_touches >= 2:
                continue
            if bw_c > max(sw * 2.2, 120.0) or bh_c > max(sh * 2.2, 120.0):
                continue
        cb = [float(bx), float(by), float(bw_c), float(bh_c)]
        boxes.append(cb)
        selected.append(_inter_area_box(cb, seed_rel) > 0.0)

    if not any(selected):
        return sb

    bridge_x = 28.0 if asset_kind == 'logo' else 12.0
    bridge_y = 10.0 if asset_kind == 'logo' else 10.0
    changed = True
    while changed:
        changed = False
        ux0 = min(b[0] for b, s in zip(boxes, selected) if s)
        uy0 = min(b[1] for b, s in zip(boxes, selected) if s)
        ux1 = max(b[0] + b[2] for b, s in zip(boxes, selected) if s)
        uy1 = max(b[1] + b[3] for b, s in zip(boxes, selected) if s)
        for idx, cb in enumerate(boxes):
            if selected[idx]:
                continue
            cx0, cy0, cw_c, ch_c = cb
            cx1, cy1 = cx0 + cw_c, cy0 + ch_c
            gx = max(0.0, max(ux0, cx0) - min(ux1, cx1))
            gy = max(0.0, max(uy0, cy0) - min(uy1, cy1))
            if gx <= bridge_x and gy <= bridge_y:
                if asset_kind == 'icon' and ((max(ux1, cx1) - min(ux0, cx0)) > max(sw * 2.2, 110.0) or (max(uy1, cy1) - min(uy0, cy0)) > max(sh * 2.2, 110.0)):
                    continue
                selected[idx] = True
                changed = True

    pad_m = 4.0 if asset_kind == 'logo' else 3.0
    fx0 = min(sx0, wx0 + min(b[0] for b, s in zip(boxes, selected) if s) - pad_m)
    fy0 = min(sy0, wy0 + min(b[1] for b, s in zip(boxes, selected) if s) - pad_m)
    fx1 = max(sx1, wx0 + max(b[0] + b[2] for b, s in zip(boxes, selected) if s) + pad_m)
    fy1 = max(sy1, wy0 + max(b[1] + b[3] for b, s in zip(boxes, selected) if s) + pad_m)
    if left_limit_x is not None:
        fx0 = max(fx0, left_limit_x)
    if top_limit_y is not None:
        fy0 = max(fy0, top_limit_y)
    if bottom_limit_y is not None:
        fy1 = min(fy1, bottom_limit_y)
    if right_limit_x is not None:
        fx1 = min(fx1, right_limit_x)
    return _clip_box([fx0, fy0, fx1 - fx0, fy1 - fy0], w_img, h_img)


def _rasterize_shape_layer_onto(
    canvas_rgb: np.ndarray,
    win_xywh: tuple[int, int, int, int],
    shape: NativeShapeSpec,
    style: dict | None,
) -> np.ndarray:
    """Analytically render one `NativeShapeSpec` (solid or linear gradient + stroke) onto `canvas_rgb`."""
    wx0, wy0, ww, wh = win_xywh
    if ww <= 0 or wh <= 0:
        return canvas_rgb
    st = style or {}
    fill_hex = str(st.get('fill') or shape.fill_color or 'FFFFFF').upper()
    has_fill = shape.fill_mode != 'none' and fill_hex != 'NONE'
    line_spec = st.get('line') or (
        {'color': shape.stroke_color, 'width_pt': shape.stroke_width_pt}
        if shape.stroke_color and shape.stroke_width_pt > 0
        else None
    )
    if not has_fill and not line_spec:
        return canvas_rgb

    ss = 2
    mask_im = Image.new('L', (ww * ss, wh * ss), 0)
    dr = ImageDraw.Draw(mask_im)
    sx0 = (float(shape.bbox[0]) - wx0) * ss
    sy0 = (float(shape.bbox[1]) - wy0) * ss
    sx1 = (float(shape.bbox[0]) + float(shape.bbox[2]) - wx0) * ss - 1
    sy1 = (float(shape.bbox[1]) + float(shape.bbox[3]) - wy0) * ss - 1
    if sx1 <= sx0 or sy1 <= sy0:
        return canvas_rgb

    geom = str(shape.geometry or 'roundRect')
    if geom == 'ellipse':
        dr.ellipse([sx0, sy0, sx1, sy1], fill=255)
    elif geom == 'parallelogram':
        adj = float(st.get('adj_px') or shape.adj_px or min(shape.bbox[2] * 0.2, shape.bbox[3] * 0.35)) * ss
        pts = [(sx0 + adj, sy0), (sx1, sy0), (sx1 - adj, sy1), (sx0, sy1)]
        dr.polygon(pts, fill=255)
    elif geom == 'homePlate':
        adj = float(st.get('adj_px') or shape.adj_px or min(shape.bbox[2] * 0.22, shape.bbox[3] * 0.5)) * ss
        ym = 0.5 * (sy0 + sy1)
        pts = [(sx0, sy0), (max(sx0 + 2, sx1 - adj), sy0), (sx1, ym), (max(sx0 + 2, sx1 - adj), sy1), (sx0, sy1)]
        dr.polygon(pts, fill=255)
    elif 'round' in geom.lower():
        cr = st.get('corner_radius_px')
        if cr is None:
            cr = shape.corner_radius_px
        if cr is None:
            cr = min(shape.bbox[2], shape.bbox[3]) * (0.5 if shape.role in ('header_pill', 'banner', 'dropdown_box') else 0.16)
        rad = max(0.0, min((sx1 - sx0) * 0.5, (sy1 - sy0) * 0.5, float(cr) * ss))
        dr.rounded_rectangle([sx0, sy0, sx1, sy1], radius=rad, fill=255)
    else:
        dr.rectangle([sx0, sy0, sx1, sy1], fill=255)

    shape_alpha = cv2.resize(np.asarray(mask_im, dtype=np.float32) / 255.0, (ww, wh), interpolation=cv2.INTER_AREA)
    out = canvas_rgb.astype(np.float32).copy()

    if has_fill:
        grad = st.get('fill_gradient')
        gy, gx = np.mgrid[0:wh, 0:ww]
        ux = np.clip(((gx + wx0) - float(shape.bbox[0])) / max(1.0, float(shape.bbox[2])), 0.0, 1.0)
        uy = np.clip(((gy + wy0) - float(shape.bbox[1])) / max(1.0, float(shape.bbox[3])), 0.0, 1.0)
        if isinstance(grad, dict) and len(grad.get('stops') or []) >= 2:
            stops = grad['stops']
            ang = math.radians(float(grad.get('angle_deg', 90.0)))
            t_proj = np.clip((ux - 0.5) * math.cos(ang) + (uy - 0.5) * math.sin(ang) + 0.5, 0.0, 1.0)
            c0 = np.array(hex_to_rgb(str(stops[0].get('color', fill_hex))), dtype=np.float32)
            c1 = np.array(hex_to_rgb(str(stops[-1].get('color', fill_hex))), dtype=np.float32)
            o0 = float(stops[0].get('opacity', st.get('fill_opacity', shape.fill_opacity)))
            o1 = float(stops[-1].get('opacity', st.get('fill_opacity', shape.fill_opacity)))
            fill_rgb = c0[None, None, :] * (1.0 - t_proj[..., None]) + c1[None, None, :] * t_proj[..., None]
            op_map = (o0 * (1.0 - t_proj) + o1 * t_proj) * shape_alpha
        else:
            c_solid = np.array(hex_to_rgb(fill_hex), dtype=np.float32)
            fill_rgb = np.broadcast_to(c_solid, (wh, ww, 3))
            op_val = float(st.get('fill_opacity', shape.fill_opacity if shape.fill_opacity is not None else 1.0))
            op_map = op_val * shape_alpha
        out = fill_rgb * op_map[..., None] + out * (1.0 - op_map[..., None])

    if isinstance(line_spec, dict) and line_spec.get('color') and float(line_spec.get('width_pt', 0.0)) > 0.0:
        lw_px = max(1, int(round(float(line_spec['width_pt']) * (96.0 / 72.0) * ss)))
        stroke_im = Image.new('L', (ww * ss, wh * ss), 0)
        sdr = ImageDraw.Draw(stroke_im)
        if geom == 'ellipse':
            sdr.ellipse([sx0, sy0, sx1, sy1], outline=255, width=lw_px)
        elif 'round' in geom.lower():
            cr = st.get('corner_radius_px') or shape.corner_radius_px or min(shape.bbox[2], shape.bbox[3]) * 0.16
            rad = max(0.0, min((sx1 - sx0) * 0.5, (sy1 - sy0) * 0.5, float(cr) * ss))
            sdr.rounded_rectangle([sx0, sy0, sx1, sy1], radius=rad, outline=255, width=lw_px)
        else:
            sdr.rectangle([sx0, sy0, sx1, sy1], outline=255, width=lw_px)
        st_alpha = cv2.resize(np.asarray(stroke_im, dtype=np.float32) / 255.0, (ww, wh), interpolation=cv2.INTER_AREA)
        lc_rgb = np.array(hex_to_rgb(str(line_spec['color'])), dtype=np.float32)
        out = lc_rgb[None, None, :] * st_alpha[..., None] + out * (1.0 - st_alpha[..., None])

    return np.clip(out, 0.0, 255.0)


def _render_actual_parent_backing(
    win_xywh: tuple[int, int, int, int],
    source_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    shape_styles: dict[str, dict],
    *,
    bg_clean_rgb: np.ndarray | None = None,
    exclude_shape_ids: set[str] | None = None,
    include_photos: bool = True,
) -> np.ndarray:
    """Synthesize the actual composited parent surface `B_actual` over `win_xywh`."""
    wx0, wy0, ww, wh = win_xywh
    h_img, w_img = source_rgb.shape[:2]
    excl = exclude_shape_ids or set()

    if bg_clean_rgb is not None and bg_clean_rgb.shape == (h_img, w_img, 3):
        canvas = bg_clean_rgb[wy0:wy0 + wh, wx0:wx0 + ww].astype(np.float32).copy()
    else:
        c0 = np.array(hex_to_rgb(blueprint.background.primary_color), dtype=np.float32)
        if blueprint.background.mode == 'linear_gradient' and blueprint.background.secondary_color:
            c1 = np.array(hex_to_rgb(blueprint.background.secondary_color), dtype=np.float32)
            gy, gx = np.mgrid[0:wh, 0:ww]
            ang = math.radians(float(blueprint.background.gradient_angle_deg))
            ux = ((gx + wx0) / max(1.0, float(w_img))) - 0.5
            uy = ((gy + wy0) / max(1.0, float(h_img))) - 0.5
            t = np.clip(ux * math.cos(ang) + uy * math.sin(ang) + 0.5, 0.0, 1.0)
            canvas = c0[None, None, :] * (1.0 - t[..., None]) + c1[None, None, :] * t[..., None]
        else:
            canvas = np.broadcast_to(c0, (wh, ww, 3)).copy()

    w_box = [float(wx0), float(wy0), float(ww), float(wh)]
    enclosing_shapes = [
        s for s in blueprint.shapes
        if s.id not in excl and _inter_area_box(s.bbox, w_box) > 0.0
    ]
    # Back-to-front: larger outer cards first, smaller nested pills/pads on top
    enclosing_shapes.sort(key=lambda s: (0 if s.role == 'outer_group_frame' else 1, -(s.bbox[2] * s.bbox[3])))

    win_area = float(max(1, ww * wh))
    photo_assets = (
        [
            a for a in blueprint.visual_assets
            if a.asset_kind == 'photo'
            and _inter_area_box(a.bbox, w_box) > 0.0
            and (float(a.bbox[2]) * float(a.bbox[3])) > 2.0 * win_area
        ]
        if include_photos else []
    )

    # Render outer cards, then photos, then inner subcards/pills
    for s in enclosing_shapes:
        if (s.bbox[2] * s.bbox[3]) >= 18000.0 or s.role in ('outer_group_frame', 'card'):
            canvas = _rasterize_shape_layer_onto(canvas, win_xywh, s, shape_styles.get(s.id))

    for pa in photo_assets:
        ix0 = max(wx0, int(round(pa.bbox[0])))
        iy0 = max(wy0, int(round(pa.bbox[1])))
        ix1 = min(wx0 + ww, int(round(pa.bbox[0] + pa.bbox[2])))
        iy1 = min(wy0 + wh, int(round(pa.bbox[1] + pa.bbox[3])))
        if ix1 > ix0 and iy1 > iy0:
            canvas[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = source_rgb[iy0:iy1, ix0:ix1].astype(np.float32)

    for s in enclosing_shapes:
        if not ((s.bbox[2] * s.bbox[3]) >= 18000.0 or s.role in ('outer_group_frame', 'card')):
            canvas = _rasterize_shape_layer_onto(canvas, win_xywh, s, shape_styles.get(s.id))

    return np.clip(canvas, 0.0, 255.0)


def evaluate_widget_reconstruction(
    cand_rgba_or_rgb: np.ndarray | None,
    cand_bbox: Sequence[float] | None,
    eval_bbox: Sequence[float],
    source_rgb: np.ndarray,
    backing_rgb: np.ndarray,
    *,
    text_ink_mask: np.ndarray | None = None,
    raw_cut_edge_px: int = 0,
    is_vector_icon: bool = False,
) -> dict:
    """Quantitative Stage 4 widget reconstruction gate against actual composited parent surface `B_actual`.

    Pass criteria:
    - `fg_recon_mae <= 11.0` (`<= 5.5` for `vector_icon`)
    - `de2000_p90 <= 10.5` & `de2000_p95 <= 16.0`
    - `coverage_recall >= 0.92`
    - `raw_cut_edge_px == 0`
    - max unexplained residual 8-CC has `area < 20` or `min_side < 4`
    """
    h_img, w_img = source_rgb.shape[:2]
    ex0 = max(0, int(round(float(eval_bbox[0]))))
    ey0 = max(0, int(round(float(eval_bbox[1]))))
    ex1 = min(w_img, int(round(float(eval_bbox[0]) + float(eval_bbox[2]))))
    ey1 = min(h_img, int(round(float(eval_bbox[1]) + float(eval_bbox[3]))))
    ew, eh = ex1 - ex0, ey1 - ey0
    if ew < 4 or eh < 4 or backing_rgb.shape[:2] != (eh, ew):
        return {
            'passed': False,
            'empty_source': True,
            'fg_recon_mae': 999.0,
            'de2000_p90': 999.0,
            'de2000_p95': 999.0,
            'coverage_recall': 0.0,
            'raw_cut_edge_px': int(raw_cut_edge_px),
            'max_residual_cc_area': 999,
            'max_residual_cc_min_side': 999,
        }

    src_crop = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
    bck_crop = backing_rgb.astype(np.float32)
    r_cand = bck_crop.copy()

    if cand_rgba_or_rgb is not None and cand_bbox is not None and cand_rgba_or_rgb.size > 0:
        cx0, cy0, cw_c, ch_c = [int(round(float(v))) for v in cand_bbox[:4]]
        if cw_c > 0 and ch_c > 0:
            c_arr = cand_rgba_or_rgb
            if c_arr.shape[:2] != (ch_c, cw_c):
                c_arr = cv2.resize(c_arr, (cw_c, ch_c), interpolation=cv2.INTER_LINEAR)
            ix0, iy0 = max(ex0, cx0), max(ey0, cy0)
            ix1, iy1 = min(ex1, cx0 + cw_c), min(ey1, cy0 + ch_c)
            if ix1 > ix0 and iy1 > iy0:
                sub_c = c_arr[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0].astype(np.float32)
                dst_slice = r_cand[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0]
                if sub_c.ndim == 3 and sub_c.shape[2] == 4:
                    a = sub_c[..., 3:4] / 255.0
                    r_cand[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0] = sub_c[..., :3] * a + dst_slice * (1.0 - a)
                elif sub_c.ndim == 3 and sub_c.shape[2] == 3:
                    r_cand[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0] = sub_c

    valid = np.ones((eh, ew), dtype=bool)
    if text_ink_mask is not None and text_ink_mask.shape == (h_img, w_img):
        valid &= (~text_ink_mask[ey0:ey1, ex0:ex1])
    if not valid.any():
        valid = np.ones((eh, ew), dtype=bool)

    src_lab = rgb_to_lab(src_crop)
    bck_lab = rgb_to_lab(bck_crop)
    cand_lab = rgb_to_lab(r_cand)

    de_sb = delta_e_cie2000(src_lab, bck_lab)
    l2_sb = np.linalg.norm(src_crop - bck_crop, axis=2)
    omega_fg = valid & ((de_sb >= 6.0) | (l2_sb >= 18.0))
    fg_px_count = int(omega_fg.sum())
    if fg_px_count < 16:
        # Synthetic blank-canvas region with no raster foreground graphic to recover
        return {
            'passed': True,
            'empty_source': True,
            'fg_recon_mae': 0.0,
            'de2000_p90': 0.0,
            'de2000_p95': 0.0,
            'coverage_recall': 1.0,
            'raw_cut_edge_px': int(raw_cut_edge_px),
            'max_residual_cc_area': 0,
            'max_residual_cc_min_side': 0,
        }

    de_rs = delta_e_cie2000(cand_lab, src_lab)
    l2_rs = np.linalg.norm(r_cand - src_crop, axis=2)

    fg_recon_mae = float(np.abs(r_cand[omega_fg] - src_crop[omega_fg]).mean())
    de2000_p90 = float(np.percentile(de_rs[valid], 90))
    de2000_p95 = float(np.percentile(de_rs[valid], 95))
    coverage_recall = float(((l2_rs[omega_fg] <= 24.0) | (de_rs[omega_fg] <= 10.0)).mean())

    res_mask = valid & (l2_rs > 26.0) & (de_rs > 10.0)
    max_cc_area = 0
    max_cc_min_side = 0
    has_bad_cc = False
    if res_mask.any():
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(res_mask.astype(np.uint8), 8)
        for cid in range(1, n_cc):
            cw_r = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch_r = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area_r = int(stats[cid, cv2.CC_STAT_AREA])
            ms_r = min(cw_r, ch_r)
            if area_r > max_cc_area:
                max_cc_area = area_r
                max_cc_min_side = ms_r
            if area_r >= 20 and ms_r >= 4:
                has_bad_cc = True

    mae_limit = 5.5 if is_vector_icon else 11.0
    passed = (
        fg_recon_mae <= mae_limit
        and de2000_p90 <= 10.5
        and de2000_p95 <= 16.0
        and coverage_recall >= 0.92
        and int(raw_cut_edge_px) == 0
        and (not has_bad_cc)
    )
    return {
        'passed': bool(passed),
        'empty_source': False,
        'fg_recon_mae': round(fg_recon_mae, 2),
        'de2000_p90': round(de2000_p90, 2),
        'de2000_p95': round(de2000_p95, 2),
        'coverage_recall': round(coverage_recall, 4),
        'raw_cut_edge_px': int(raw_cut_edge_px),
        'max_residual_cc_area': int(max_cc_area),
        'max_residual_cc_min_side': int(max_cc_min_side),
    }


def extract_solid_core_widget_png(
    source_rgb: np.ndarray,
    widget_bbox: Sequence[float],
    blueprint: NativeSlideBlueprint,
    shape_styles: dict[str, dict],
    *,
    bg_clean_rgb: np.ndarray | None = None,
    exclude_shape_ids: set[str] | None = None,
    text_excl: np.ndarray | None = None,
    container_inner_mask: np.ndarray | None = None,
    bounds_clip_box: Sequence[float] | None = None,
    is_circle_badge: bool = False,
    badge_corner_radius: float | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], dict] | None:
    """Solid-Core Transparent PNG `<p:pic>` Fallback:
    - Flood-fills exterior background strictly from the outer crop border ring,
    - Closes interior enclosed holes (preserving white-disc + blue-core icons and 3D sphere glyphs),
    - Locks `erode(3x3)` interior core to `alpha = 255` + raw un-unmixed `source_rgb`,
    - Unmixes ONLY the 2-3px AA outer boundary ring,
    - Enforces `zero_alpha_fraction < 0.88`, `opaque_core_fraction >= 0.35`, and ZERO text punch holes."""
    h_img, w_img = source_rgb.shape[:2]
    bx, by, bw, bh = [float(v) for v in widget_bbox[:4]]

    # Circular badges clip strictly to a crisp 4x supersampled circle of `widget_bbox` so adjacent
    # row cards never bleed into the PNG (`raw_cut_edge_px == 0` guaranteed!)
    if badge_corner_radius is not None:
        # A bright rim separates the saturated tile from both its photograph and its label.
        # Follow a closed source component; its convex hull includes the white glyph and skewed corners.
        pad = max(8, round(0.32 * min(bw, bh)))
        left, top = max(0, math.floor(bx) - pad), max(0, math.floor(by) - pad)
        patch = source_rgb[top : min(h_img, math.ceil(by + bh) + pad), left : min(w_img, math.ceil(bx + bw) + pad)]
        saturation = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[..., 1]
        for threshold in (48, 70, 90, 110):
            _, labels, stats, _ = cv2.connectedComponentsWithStats((saturation > threshold).astype('uint8'))
            for index, (x, y, width, height, count) in enumerate(stats[1:], 1):
                if (
                    min(x, y) <= 0
                    or x + width >= patch.shape[1]
                    or y + height >= patch.shape[0]
                    or not (0.70 * bw <= width <= 1.35 * bw and 0.70 * bh <= height <= 1.35 * bh)
                    or abs(left + x + width / 2 - bx - bw / 2) > 0.22 * bw
                    or abs(top + y + height / 2 - by - bh / 2) > 0.25 * bh
                    or count < 0.40 * width * height
                ):
                    continue
                component = (labels == index).astype('uint8')
                hull = cv2.convexHull(cv2.findNonZero(component))
                filled = np.zeros_like(component)
                cv2.fillConvexPoly(filled, hull, 255)
                rim = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                alpha = cv2.GaussianBlur(rim, (3, 3), 0.65)
                rgba, final_box = _pad_transparent(
                    np.dstack([patch, alpha]),
                    (left, top, patch.shape[1], patch.shape[0]),
                    (w_img, h_img),
                    pad_px=2,
                    text_excl=text_excl,
                )
                if np.mean(rgba[..., 3] >= 200) >= 0.35:
                    return (
                        rgba,
                        final_box,
                        {'raw_cut_edge_px': 0, 'opaque_core_fraction': float((rgba[..., 3] >= 200).mean())},
                    )
    if is_circle_badge or badge_corner_radius is not None:
        cx0 = max(0, int(math.floor(bx)))
        cy0 = max(0, int(math.floor(by)))
        cx1 = min(w_img, int(math.ceil(bx + bw)))
        cy1 = min(h_img, int(math.ceil(by + bh)))
        cbw, cbh = max(8, cx1 - cx0), max(8, cy1 - cy0)
        c_sub = source_rgb[cy0:cy0 + cbh, cx0:cx0 + cbw].copy()
        ss = 4
        canv = Image.new('L', (cbw * ss, cbh * ss), 0)
        dr = ImageDraw.Draw(canv)
        # Inset by 1 subpixel so outer border after padding is guaranteed zero-cut
        if badge_corner_radius is None:
            dr.ellipse([2, 2, cbw * ss - 3, cbh * ss - 3], fill=255)
        else:
            dr.rounded_rectangle(
                [2, 2, cbw * ss - 3, cbh * ss - 3], radius=max(0, round(badge_corner_radius * ss)), fill=255
            )
        alpha_c = np.array(canv.resize((cbw, cbh), Image.Resampling.LANCZOS), dtype=np.uint8)
        gy_c, gx_c = np.mgrid[0:cbh, 0:cbw]
        rad_s = min(cbw, cbh) * 0.43
        alpha_c[np.hypot(gx_c - (cbw - 1) * 0.5, gy_c - (cbh - 1) * 0.5) <= rad_s] = 255
        raw_rgba_c = np.dstack([c_sub, alpha_c])
        padded_rgba, final_box = _pad_transparent(
            raw_rgba_c, (cx0, cy0, cbw, cbh), (w_img, h_img), pad_px=2, text_excl=text_excl
        )
        zf = float((padded_rgba[..., 3] < 8).mean())
        if zf >= 0.88:
            return None
        oc = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, int((padded_rgba[..., 3] > 0).sum())))
        return padded_rgba, final_box, {'zero_alpha_fraction': round(zf, 4), 'opaque_core_fraction': round(oc, 4), 'raw_cut_edge_px': 0}

    pad_ext = 14
    wx0 = max(0, int(math.floor(bx)) - pad_ext)
    wy0 = max(0, int(math.floor(by)) - pad_ext)
    wx1 = min(w_img, int(math.ceil(bx + bw)) + pad_ext)
    wy1 = min(h_img, int(math.ceil(by + bh)) + pad_ext)
    if bounds_clip_box is not None and len(bounds_clip_box) == 4:
        wx0 = max(wx0, max(0, int(math.floor(float(bounds_clip_box[0])))))
        wy0 = max(wy0, max(0, int(math.floor(float(bounds_clip_box[1])))))
        wx1 = min(wx1, min(w_img, int(math.ceil(float(bounds_clip_box[0]) + float(bounds_clip_box[2])))))
        wy1 = min(wy1, min(h_img, int(math.ceil(float(bounds_clip_box[1]) + float(bounds_clip_box[3])))))
    ww, wh = wx1 - wx0, wy1 - wy0
    if ww < 8 or wh < 8:
        return None

    crop_rgb = source_rgb[wy0:wy1, wx0:wx1].copy()
    backing = _render_actual_parent_backing(
        (wx0, wy0, ww, wh),
        source_rgb,
        blueprint,
        shape_styles,
        bg_clean_rgb=bg_clean_rgb,
        exclude_shape_ids=exclude_shape_ids,
    )
    bdr_pts = np.concatenate([
        crop_rgb[0, :].reshape(-1, 3),
        crop_rgb[-1, :].reshape(-1, 3),
        crop_rgb[:, 0].reshape(-1, 3),
        crop_rgb[:, -1].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bdr_bck = np.concatenate([
        backing[0, :].reshape(-1, 3),
        backing[-1, :].reshape(-1, 3),
        backing[:, 0].reshape(-1, 3),
        backing[:, -1].reshape(-1, 3),
    ], axis=0)
    if float(np.median(np.linalg.norm(bdr_pts - bdr_bck, axis=1))) > 12.0:
        backing = _fit_bg_plane(crop_rgb, rim_px=2)

    crop_lab = rgb_to_lab(crop_rgb)
    bck_lab = rgb_to_lab(backing)
    de = delta_e_cie2000(crop_lab, bck_lab)
    dist = np.linalg.norm(crop_rgb.astype(np.float32) - backing, axis=2)

    c_in_sub: np.ndarray | None = None
    if container_inner_mask is not None and container_inner_mask.shape == (h_img, w_img):
        c_in_sub = container_inner_mask[wy0:wy1, wx0:wx1]
        de = np.where(c_in_sub, de, 0.0)
        dist = np.where(c_in_sub, dist, 0.0)

    if text_excl is not None and text_excl.shape == (h_img, w_img):
        t_sub = text_excl[wy0:wy1, wx0:wx1]
        seed_in = np.zeros((wh, ww), dtype=bool)
        sx0_r = max(0, int(round(bx)) - wx0)
        sy0_r = max(0, int(round(by)) - wy0)
        sx1_r = min(ww, int(round(bx + bw)) - wx0)
        sy1_r = min(wh, int(round(by + bh)) - wy0)
        seed_in[sy0_r:sy1_r, sx0_r:sx1_r] = True
        ext_txt = t_sub & (~seed_in)
        de = np.where(ext_txt, 0.0, de)
        dist = np.where(ext_txt, 0.0, dist)

    fg_m = (de >= 5.5) | (dist >= 15.0)
    if int(fg_m.sum()) < 16:
        return None

    closed = cv2.morphologyEx(fg_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    inv = (~closed).astype(np.uint8)
    ff_mask = np.zeros((wh + 2, ww + 2), dtype=np.uint8)
    for x_b in range(ww):
        if inv[0, x_b] == 1:
            cv2.floodFill(inv, ff_mask, (x_b, 0), 2)
        if inv[wh - 1, x_b] == 1:
            cv2.floodFill(inv, ff_mask, (x_b, wh - 1), 2)
    for y_b in range(wh):
        if inv[y_b, 0] == 1:
            cv2.floodFill(inv, ff_mask, (0, y_b), 2)
        if inv[y_b, ww - 1] == 1:
            cv2.floodFill(inv, ff_mask, (ww - 1, y_b), 2)
    sil_filled = inv != 2
    if c_in_sub is not None:
        sil_filled &= c_in_sub

    seed_cx = (bx + 0.5 * bw) - wx0
    seed_cy = (by + 0.5 * bh) - wy0
    sil_kept = _select_seed_components(sil_filled, (seed_cx, seed_cy), max_gap=18.0, min_area=8)
    if not sil_kept.any():
        return None

    inv_k = (~sil_kept).astype(np.uint8)
    pad_k = np.pad(inv_k, 1, constant_values=1)
    cv2.floodFill(pad_k, None, (0, 0), 2)
    sil_solid = pad_k[1:-1, 1:-1] != 2
    if c_in_sub is not None:
        sil_solid &= c_in_sub

    core = cv2.erode(sil_solid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if int(core.sum()) < max(8, int(0.25 * int(sil_solid.sum()))):
        core = sil_solid & ((de >= 11.0) | (dist >= 28.0) | core)

    aa_outer = cv2.dilate(sil_solid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if c_in_sub is not None:
        aa_outer &= c_in_sub
    aa_ring = aa_outer & (~core)

    core_de = np.where(core, np.maximum(de, 12.0), 0.0).astype(np.float32)
    ref_de = np.maximum(cv2.dilate(core_de, np.ones((7, 7), np.uint8)), 12.0)

    alpha = np.zeros((wh, ww), dtype=np.float32)
    alpha[core] = 1.0
    if aa_ring.any():
        a_r = np.clip((de - 2.5) / np.maximum(6.0, ref_de * 0.75 - 2.5), 0.0, 1.0)
        a_r = np.where(sil_solid, np.maximum(a_r, 0.72), a_r)
        alpha[aa_ring] = np.where(a_r[aa_ring] >= 0.06, a_r[aa_ring], 0.0)

    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    raw_cut = _count_raw_cut_edge_px(np.dstack([crop_rgb, alpha_u8]), alpha_thr=24)

    # Boundary-only 2-3px AA unmixing; `core` stays 100% raw `source_rgb` with `alpha = 255`
    rgb_out = crop_rgb.copy()
    unmix_m = (alpha_u8 >= 16) & (alpha_u8 <= 245) & (~core)
    if unmix_m.any():
        px_f = crop_rgb.astype(np.float32)
        a_safe = np.maximum(alpha[unmix_m], 0.20)[:, None]
        unmixed = (px_f[unmix_m] - (1.0 - alpha[unmix_m])[:, None] * backing[unmix_m]) / a_safe
        rgb_out[unmix_m] = np.clip(np.rint(unmixed), 0, 255).astype(np.uint8)

    raw_rgba = np.dstack([rgb_out, alpha_u8])
    padded_rgba, final_box = _pad_transparent(
        raw_rgba, (wx0, wy0, ww, wh), (w_img, h_img), pad_px=2, text_excl=text_excl
    )

    zero_frac = float((padded_rgba[..., 3] < 8).mean())
    pos_cnt = int((padded_rgba[..., 3] > 0).sum())
    opaque_frac = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, pos_cnt))

    if zero_frac >= 0.88:
        padded_rgba, final_box = _pad_transparent(
            raw_rgba, (wx0, wy0, ww, wh), (w_img, h_img), pad_px=1, text_excl=text_excl
        )
        zero_frac = float((padded_rgba[..., 3] < 8).mean())
        pos_cnt = int((padded_rgba[..., 3] > 0).sum())
        opaque_frac = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, pos_cnt))

    if opaque_frac < 0.35 and pos_cnt > 0:
        a_p = padded_rgba[..., 3].copy()
        a_p[a_p >= 115] = 255
        padded_rgba = np.dstack([padded_rgba[..., :3], a_p])
        opaque_frac = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, int((padded_rgba[..., 3] > 0).sum())))

    if zero_frac >= 0.935 or opaque_frac < 0.35:
        return None

    return padded_rgba, final_box, {
        'zero_alpha_fraction': round(zero_frac, 4),
        'opaque_core_fraction': round(opaque_frac, 4),
        'raw_cut_edge_px': int(raw_cut),
    }


def _is_dark_or_vivid_surface(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    shape: NativeShapeSpec,
    style: dict | None,
    text_excl: np.ndarray,
    icon_bbox: Sequence[float],
) -> bool:
    """Polarity-agnostic check for dark or vivid saturated container surfaces (where foreground icons
    are light/white or multi-polar white-disc composites)."""
    # Large cards can contain photos or several surface colors. Measure the
    # backdrop just outside this icon, within the parent, before using its style.
    ix, iy, iw, ih = icon_bbox
    sx, sy, sw, sh = shape.bbox
    if sw * sh > 4 * iw * ih:
        pad = max(3, min(10, round(min(iw, ih) * 0.20)))
        left = max(0, math.ceil(sx), math.floor(ix) - pad)
        top = max(0, math.ceil(sy), math.floor(iy) - pad)
        right = min(source_lab.shape[1], math.floor(sx + sw), math.ceil(ix + iw) + pad)
        bottom = min(source_lab.shape[0], math.floor(sy + sh), math.ceil(iy + ih) + pad)
        if right > left and bottom > top:
            ring = ~text_excl[top:bottom, left:right].copy()
            ring[max(0, math.floor(iy) - top):max(0, math.ceil(iy + ih) - top),
                 max(0, math.floor(ix) - left):max(0, math.ceil(ix + iw) - left)] = False
            neighbors = source_lab[top:bottom, left:right][ring]
            if len(neighbors) >= 12:
                lightness, a, b = np.median(neighbors, axis=0)
                return lightness < 60 or (math.hypot(a, b) >= 30 and lightness < 72)
    st = style or {}
    grad = st.get('fill_gradient')
    if isinstance(grad, dict) and len(grad.get('stops') or []) >= 2:
        c0 = np.array(hex_to_rgb(str(grad['stops'][0].get('color', 'FFFFFF'))), dtype=np.float32)
        c1 = np.array(hex_to_rgb(str(grad['stops'][-1].get('color', 'FFFFFF'))), dtype=np.float32)
        mid_rgb = 0.5 * (c0 + c1)
        lab_m = rgb_to_lab(mid_rgb)
        c_m = float(math.hypot(float(lab_m[1]), float(lab_m[2])))
        if float(lab_m[0]) < 62.0 or (c_m >= 32.0 and float(lab_m[0]) < 74.0):
            return True
    elif st.get('fill') and str(st.get('fill')).upper() != 'NONE':
        c_s = np.array(hex_to_rgb(str(st['fill'])), dtype=np.float32)
        lab_s = rgb_to_lab(c_s)
        c_m = float(math.hypot(float(lab_s[1]), float(lab_s[2])))
        if float(lab_s[0]) < 62.0 or (c_m >= 32.0 and float(lab_s[0]) < 74.0):
            return True

    h_img, w_img = source_rgb.shape[:2]
    x0 = max(0, int(round(shape.bbox[0])))
    y0 = max(0, int(round(shape.bbox[1])))
    x1 = min(w_img, int(round(shape.bbox[0] + shape.bbox[2])))
    y1 = min(h_img, int(round(shape.bbox[1] + shape.bbox[3])))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return False
    sub_lab = source_lab[y0:y1, x0:x1]
    non_txt = ~text_excl[y0:y1, x0:x1]
    pts = sub_lab[non_txt] if int(non_txt.sum()) >= 12 else sub_lab.reshape(-1, 3)
    med_l = np.median(pts, axis=0)
    chroma = float(math.hypot(float(med_l[1]), float(med_l[2])))
    return float(med_l[0]) < 60.0 or (chroma >= 30.0 and float(med_l[0]) < 72.0)


def _has_composite_disc_core(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    slot_bounds: tuple[int, int, int, int],
    parent_lab_med: np.ndarray,
    text_excl: np.ndarray,
    inner_mask: np.ndarray | None = None,
) -> bool:
    """Detect multi-polar composite sub-widgets (e.g. solid white circular disc enclosing a colored
    inner icon over a dark/blue pill) while keeping hollow white outline icons (`P09` museum, `P05`
    hexagon) transparent in the center."""
    ex0, ey0, ex1, ey1 = slot_bounds
    if ex1 - ex0 < 14 or ey1 - ey0 < 14:
        return False
    sub_lab = source_lab[ey0:ey1, ex0:ex1]
    t_sub = text_excl[ey0:ey1, ex0:ex1]
    valid_in = inner_mask if (inner_mask is not None and inner_mask.shape == sub_lab.shape[:2]) else np.ones(sub_lab.shape[:2], dtype=bool)
    disc_m = valid_in & (~t_sub) & (sub_lab[..., 0] >= max(78.0, float(parent_lab_med[0]) + 18.0)) & (delta_e_cie2000(sub_lab, parent_lab_med) >= 14.0)
    white_area = int(disc_m.sum())
    if white_area < 48:
        return False
    closed_d = cv2.morphologyEx(disc_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    inv = (~closed_d).astype(np.uint8)
    pad_i = np.pad(inv, 1, constant_values=1)
    cv2.floodFill(pad_i, None, (0, 0), 2)
    enclosed_hole = (pad_i[1:-1, 1:-1] == 1) & (~t_sub)
    hole_area = int(enclosed_hole.sum())
    if hole_area < 14:
        return False
    disc_med = np.median(sub_lab[disc_m], axis=0)
    hole_pts = sub_lab[enclosed_hole]
    hole_de = delta_e_cie2000(hole_pts, disc_med)
    if int((hole_de >= 16.0).sum()) < 12:
        return False

    # Case 1: Enclosed core is a distinct 3rd color different from parent pill background
    hole_med = np.median(hole_pts, axis=0)
    if float(delta_e_cie2000(hole_med, parent_lab_med)) >= 8.5:
        return True

    # Case 2: Solid white circular/rounded disc pad enclosing a parent-colored stencil icon (`P07` 11 pills),
    # vs a thin 2-3px hollow white outline (`P09` museum icon, `P05` hexagon) where 3x3 erosion strips the stroke
    eroded_white = int((cv2.erode(disc_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).sum())
    sil_u8 = (closed_d | enclosed_hole).astype(np.uint8)
    cnts, _ = cv2.findContours(sil_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 0.0
    if cnts:
        main_cnt = max(cnts, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(main_cnt)))
        if hull_area > 1.0:
            solidity = float(cv2.contourArea(main_cnt)) / hull_area
    return (
        white_area >= int(1.30 * hole_area)
        and eroded_white >= max(40, int(0.35 * white_area))
        and solidity >= 0.82
    )


def _extract_sphere_white_icon(
    source_rgb: np.ndarray,
    parent: NativeShapeSpec,
    w_img: int,
    h_img: int,
) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
    """Image-driven white icon extraction inside 3D colored sphere using radial-quadratic bg subtraction."""
    px, py, pw, ph = [float(v) for v in parent.bbox]
    pad = 14
    sx0 = max(0, int(math.floor(px)) - pad)
    sy0 = max(0, int(math.floor(py)) - pad)
    sx1 = min(w_img, int(math.ceil(px + pw)) + pad)
    sy1 = min(h_img, int(math.ceil(py + ph)) + pad)
    if sx1 <= sx0 + 16 or sy1 <= sy0 + 16:
        return None

    sub = source_rgb[sy0:sy1, sx0:sx1].astype(np.float32)
    sh, sw = sub.shape[:2]
    sat = sub.max(axis=2) - sub.min(axis=2)
    lum = sub.mean(axis=2)
    sph_m = (sat >= 68.0) & (lum <= 204.0)
    if int(sph_m.sum()) < 120:
        sph_m = (sat >= 52.0) & (lum <= 206.0)
    if int(sph_m.sum()) < 120:
        return None

    closed = cv2.morphologyEx(sph_m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    ff = (~closed).astype(np.uint8)
    ff_mask = np.zeros((sh + 2, sw + 2), np.uint8)
    for corner in ((0, 0), (sw - 1, 0), (0, sh - 1), (sw - 1, sh - 1)):
        if ff[corner[1], corner[0]] == 1:
            cv2.floodFill(ff, ff_mask, corner, 2)
    sph_filled = closed | (ff == 1)

    nlab, labs, stats, _ = cv2.connectedComponentsWithStats(sph_filled.astype(np.uint8), 8)
    target_cx = (px + pw * 0.5) - sx0
    target_cy = (py + ph * 0.5) - sy0
    best_k = None
    best_score = -1e9
    for k in range(1, nlab):
        xc, yc, wc, hc, ac = [int(v) for v in stats[k]]
        if ac < 200:
            continue
        dc = math.hypot((xc + wc * 0.5) - target_cx, (yc + hc * 0.5) - target_cy)
        score = float(ac) - dc * 40.0
        if score > best_score:
            best_score = score
            best_k = k
    if best_k is None:
        return None

    xc, yc, wc, hc, _ = [int(v) for v in stats[best_k]]
    bx_c, by_c = xc + wc * 0.5, yc + hc * 0.5
    rad_b = min(wc, hc) * 0.5
    gy0, gx0 = np.mgrid[0:sh, 0:sw]
    inner_geo = np.hypot(gx0.astype(np.float32) - bx_c, gy0.astype(np.float32) - by_c) <= max(10.0, rad_b - 4.0)
    inner_comp = cv2.erode((labs == best_k).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    inner = inner_geo if wc >= 24 and hc >= 24 and 0.72 <= (wc / max(1.0, hc)) <= 1.38 else inner_comp
    if int(inner.sum()) < 80:
        return None

    ys_in, xs_in = np.nonzero(inner)
    ccx = float(xs_in.mean())
    ccy = float(ys_in.mean())
    rad = max(12.0, math.sqrt(float(len(xs_in)) / math.pi))
    iy_min, iy_max = int(ys_in.min()), int(ys_in.max())

    min_c = sub.min(axis=2)
    chr_c = sub.max(axis=2) - min_c
    bg_m = inner & (~((min_c >= 175.0) & (chr_c <= 65.0)))
    if int(bg_m.sum()) < 40:
        bg_m = inner
    by_m, bx_m = np.nonzero(bg_m)
    nx = (bx_m.astype(np.float32) - ccx) / rad
    ny = (by_m.astype(np.float32) - ccy) / rad
    A = np.column_stack([np.ones_like(nx), nx, ny, nx * nx + ny * ny])
    coefs, *_ = np.linalg.lstsq(A, sub[by_m, bx_m], rcond=None)

    gy, gx = np.mgrid[0:sh, 0:sw]
    gnx = (gx.astype(np.float32) - ccx) / rad
    gny = (gy.astype(np.float32) - ccy) / rad
    bg_fit = np.clip(
        coefs[0] + gnx[..., None] * coefs[1] + gny[..., None] * coefs[2] + (gnx * gnx + gny * gny)[..., None] * coefs[3],
        0.0,
        255.0,
    )

    min_lift = min_c - bg_fit.min(axis=2)
    strong = inner & (min_lift >= 50.0) & (min_c >= 205.0)
    weak = inner & (min_lift >= 22.0) & (min_c >= 158.0)
    if not strong.any():
        return None

    nw_lab, w_labs, w_stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), 8)
    fg_cand = np.zeros_like(weak)
    in_h = max(1, iy_max - iy_min)
    for k in range(1, nw_lab):
        xc_k, yc_k, wc_k, hc_k, ac_k = [int(v) for v in w_stats[k]]
        if ac_k < 4:
            continue
        comp_m = (w_labs == k)
        if int((comp_m & strong).sum()) < 1:
            continue
        if (yc_k - iy_min) < 0.14 * in_h and hc_k <= 12 and float(min_lift[comp_m].max()) < 85.0:
            continue
        fg_cand |= comp_m
    if not fg_cand.any():
        return None

    kept = _select_seed_components(fg_cand, (ccx, ccy), max_gap=20.0, min_area=4)
    if not kept.any():
        return None

    dil = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha = np.clip((min_lift - 14.0) / 56.0, 0.0, 1.0)
    alpha[~dil] = 0.0
    alpha[alpha < 0.06] = 0.0
    if int((alpha >= 0.25).sum()) < 16:
        return None
    rgb_w = np.full((sh, sw, 3), 255, dtype=np.uint8)
    raw_rgba = np.dstack([rgb_w, np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)])
    inner_rim_cut = cv2.dilate((~inner).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24, extra_cut_mask=None)
    if int((kept & inner_rim_cut).sum()) >= 6:
        raw_cut += int((kept & inner_rim_cut).sum())
    padded_rgba, final_box = _pad_transparent(raw_rgba, (sx0, sy0, sw, sh), (w_img, h_img))
    return padded_rgba, final_box, raw_cut


def _is_vivid_or_dark_stroke(line_spec: dict | None, shape: NativeShapeSpec | None = None) -> bool:
    """Return True only when a container stroke is genuinely vivid (`sat >= 60`) or dark (`lum <= 185`),
    ignoring faint pastel hairlines like `#CDE0F5`."""
    col = None
    w_pt = 0.0
    if isinstance(line_spec, dict) and line_spec.get('color') not in (None, 'FFFFFF', 'none'):
        col = str(line_spec['color'])
        w_pt = float(line_spec.get('width_pt', 0.0) or 0.0)
    elif shape is not None and shape.stroke_color not in (None, 'FFFFFF', 'none'):
        col = str(shape.stroke_color)
        w_pt = float(shape.stroke_width_pt or 0.0)
    if not col or w_pt < 1.2:
        return False
    try:
        r_c, g_c, b_c = hex_to_rgb(col)
    except Exception:
        return False
    sat = max(r_c, g_c, b_c) - min(r_c, g_c, b_c)
    lum = (r_c + g_c + b_c) / 3.0
    return sat >= 60 or lum <= 185.0


def _container_inner_mask(
    shape: NativeShapeSpec,
    ex0: int,
    ey0: int,
    w: int,
    h: int,
    inset_px: int = 3,
    corner_radius_px: float | None = None,
) -> np.ndarray:
    """Boolean mask inside `shape.bbox` inset by `inset_px` in local `(ex0, ey0, w, h)` pixels."""
    if w <= 0 or h <= 0:
        return np.zeros((max(0, h), max(0, w)), dtype=bool)
    mask_img = Image.new('L', (w, h), 0)
    dr = ImageDraw.Draw(mask_img)
    x0 = shape.bbox[0] - float(ex0) + float(inset_px)
    y0 = shape.bbox[1] - float(ey0) + float(inset_px)
    x1 = shape.bbox[0] + shape.bbox[2] - float(ex0) - float(inset_px)
    y1 = shape.bbox[1] + shape.bbox[3] - float(ey0) - float(inset_px)
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return np.zeros((h, w), dtype=bool)
    if shape.geometry == 'ellipse':
        dr.ellipse([x0, y0, x1, y1], fill=255)
    elif 'round' in (shape.geometry or '').lower():
        if corner_radius_px is not None:
            cr = float(corner_radius_px)
        elif shape.corner_radius_px is not None:
            cr = float(shape.corner_radius_px)
        elif shape.role in ('header_pill', 'banner', 'dropdown_box'):
            cr = min(shape.bbox[2], shape.bbox[3]) * 0.5
        else:
            cr = min(shape.bbox[2], shape.bbox[3]) * 0.18
        rad = max(2.0, min((x1 - x0) * 0.5, (y1 - y0) * 0.5, max(2.0, cr - float(inset_px))))
        dr.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=255)
    else:
        dr.rectangle([x0, y0, x1, y1], fill=255)
    return np.array(mask_img, dtype=np.uint8) >= 128


def _extract_light_disc_icon(
    source_rgb: np.ndarray, source_lab: np.ndarray, bbox: Sequence[float], text_excl: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
    """Keep a low-contrast filled disc enclosing a strongly contrasting icon."""
    x, y, w, h = bbox
    if min(w, h) < 12 or max(w, h) > 120:
        return None
    cx, cy = x + w / 2, y + h / 2
    radius = int(math.ceil(max(w, h) * 1.05))
    height, width = source_rgb.shape[:2]
    x0, y0 = max(0, int(cx) - radius), max(0, int(cy) - radius)
    x1, y1 = min(width, int(cx) + radius + 1), min(height, int(cy) + radius + 1)
    crop = source_rgb[y0:y1, x0:x1]
    labs = source_lab[y0:y1, x0:x1]
    valid = ~text_excl[y0:y1, x0:x1]
    yy, xx = np.indices(crop.shape[:2])
    distance = np.hypot(xx + x0 - cx, yy + y0 - cy)
    exterior = (distance >= 0.90 * radius) & (distance <= radius) & valid
    if exterior.sum() < 24:
        return None
    backing = np.median(labs[exterior], axis=0)
    contrast = delta_e_cie2000(labs, backing)
    if np.median(contrast[exterior]) > 3.0:
        return None
    contours, _ = cv2.findContours(((contrast >= 4.0) & valid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (cx - x0, cy - y0), False) < 0:
            continue
        dx, dy, dw, dh = cv2.boundingRect(contour)
        if not (0.86 <= dw / dh <= 1.16 and min(dw, dh) >= max(18.0, 0.90 * max(w, h))):
            continue
        if dx == 0 or dy == 0 or dx + dw >= crop.shape[1] or dy + dh >= crop.shape[0]:
            continue
        radial = np.hypot((xx - dx - (dw - 1) / 2) / (dw / 2), (yy - dy - (dh - 1) / 2) / (dh / 2))
        measured = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.drawContours(measured, [contour], -1, 1, cv2.FILLED)
        round_area = radial <= 1.0
        if np.count_nonzero(round_area & (measured > 0)) < 0.93 * np.count_nonzero(round_area | (measured > 0)):
            continue
        outside_disc = (radial >= 1.06) & (radial <= 1.18) & valid
        if not outside_disc.any() or np.median(contrast[outside_disc]) >= 3.0:
            continue
        annulus = (radial >= 0.70) & (radial <= 0.90)
        rim_contrast = float(np.median(contrast[annulus]))
        if not 4.0 <= rim_contrast <= 22.0 or np.mean(contrast[annulus] >= 4.0) < 0.82:
            continue
        disc_color = np.median(labs[annulus], axis=0)
        if np.count_nonzero((radial < 0.72) & (delta_e_cie2000(labs, disc_color) >= 18.0)) < 20:
            continue
        # Preserve the original interior, including white holes in the glyph.
        # Unmix only antialiased perimeter pixels against the exterior sample.
        interior = cv2.erode(measured, np.ones((3, 3), np.uint8)) > 0
        edge = cv2.dilate(measured, np.ones((3, 3), np.uint8)) > 0
        alpha = np.where(interior, 1.0, np.where(edge, np.clip(contrast / rim_contrast, 0, 1), 0.0))
        alpha[alpha < 0.10] = 0.0
        bg_rgb = np.median(crop[exterior], axis=0)
        rgb = np.clip((crop - (1 - alpha[..., None]) * bg_rgb) / np.maximum(alpha[..., None], 0.1), 0, 255)
        rgba = np.dstack([np.rint(rgb).astype(np.uint8), np.rint(alpha * 255).astype(np.uint8)])
        padded, box = _pad_transparent(rgba, (x0, y0, x1 - x0, y1 - y0), (width, height), text_excl=text_excl)
        return padded, box, 0
    return None


def _extract_icon_zero_clip(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    va: VisualAssetSpec,
    blueprint: NativeSlideBlueprint,
    parent_of: dict[str, str],
    shape_by_id: dict[str, NativeShapeSpec],
    shape_styles: dict[str, dict],
    text_excl: np.ndarray,
    photo_boxes: list[list[float]],
    discovered_dividers: list[tuple[list[float], str | None]],
    *,
    bg_clean_rgb: np.ndarray | None = None,
    extra_cc_pad: int = 0,
    sibling_limits: dict | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
    """Zero-clip icon extractor returning `(padded_rgba, final_bbox, pre_pad_raw_cut_edge_px)`."""
    h_img, w_img = source_rgb.shape[:2]
    bx, by, bw, bh = [float(v) for v in va.bbox]
    cx, cy = bx + bw * 0.5, by + bh * 0.5

    def confirmed_local_bounds(origin_x: int, origin_y: int) -> tuple[float, float, float, float] | None:
        if not (va.anchor_id or va.merge_anchor_ids):
            return None
        return (bx - origin_x - 2, by - origin_y - 2, bx + bw - origin_x + 2, by + bh - origin_y + 2)

    enclosing = [
        s for s in blueprint.shapes
        if s.bbox[0] - 8.0 <= cx <= s.bbox[0] + s.bbox[2] + 8.0
        and s.bbox[1] - 8.0 <= cy <= s.bbox[1] + s.bbox[3] + 8.0
    ]
    enclosing.sort(key=lambda s: s.bbox[2] * s.bbox[3])
    pid = parent_of.get(va.id) or (enclosing[0].id if enclosing else None)
    parent = shape_by_id.get(pid) if pid else (enclosing[0] if enclosing else None)
    if (
        enclosing
        and parent is not None
        and enclosing[0].id != parent.id
        and enclosing[0].role in ('circle_badge', 'subcard', 'header_pill', 'banner', 'section_tag')
        and (enclosing[0].bbox[2] * enclosing[0].bbox[3]) < 0.55 * (parent.bbox[2] * parent.bbox[3])
    ):
        parent = enclosing[0]

    is_dark_parent = False
    if parent is not None:
        is_dark_parent = _is_dark_or_vivid_surface(source_rgb, source_lab, parent, shape_styles.get(parent.id), text_excl, va.bbox)

    # Branch A: White icon inside saturated dark/blue circle_badge sphere (fall through to C/D if None!)
    if parent is not None and parent.role == 'circle_badge' and parent.geometry == 'ellipse' and is_dark_parent and parent.bbox[2] < 200.0:
        res_sph = _extract_sphere_white_icon(source_rgb, parent, w_img, h_img)
        if res_sph is not None and not _is_displaced_icon_scrap(res_sph[1], va.bbox):
            rgba, box, raw_cut = res_sph
            rgba, box = _pad_transparent(rgba, box, (w_img, h_img), text_excl=text_excl)
            return rgba, box, raw_cut

    # Branch B: Neutral white icon sitting over or right on the rim of a scenic photo tile
    va_box = [bx, by, bw, bh]
    matched_pb = (
        next(
            (
                pb for pb in photo_boxes
                if (
                    (pb[0] - 12.0 <= cx <= pb[0] + pb[2] + 12.0 and pb[1] - 12.0 <= cy <= pb[1] + pb[3] + 12.0)
                    or _inter_area_box(va_box, pb) >= 0.12 * max(1.0, bw * bh)
                )
            ),
            None,
        )
        if (
            parent is None
            or parent.role == 'outer_group_frame'
            or (
                parent.role == 'card'
                and (parent.bbox[2] * parent.bbox[3]) > max(40000.0, 1.5 * sum(p[2] * p[3] for p in photo_boxes[:1]))
            )
        )
        else None
    )
    if matched_pb is not None:
        px0_b, py0_b, pw_b, ph_b = matched_pb
        ex0 = max(0, int(math.floor(px0_b)) + 3, int(math.floor(bx)) - 22 - extra_cc_pad)
        ey0 = max(0, int(math.floor(py0_b)) + 3, int(math.floor(by)) - 22 - extra_cc_pad)
        ex1 = min(w_img, int(math.ceil(px0_b + pw_b)) - 3, int(math.ceil(bx + bw)) + 24 + extra_cc_pad)
        ey1 = min(h_img, int(math.ceil(py0_b + ph_b)) - 3, int(math.ceil(by + bh)) + 24 + extra_cc_pad)
        if ex1 > ex0 + 6 and ey1 > ey0 + 6:
            sub = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
            t_sub = text_excl[ey0:ey1, ex0:ex1].copy()
            sh_b, sw_b = sub.shape[:2]
            if ex0 <= int(px0_b) + 12 and ey0 <= int(py0_b) + 12:
                yy_c, xx_c = np.ogrid[:sh_b, :sw_b]
                t_sub |= ((yy_c + xx_c) < 6)
            max_c = sub.max(axis=2)
            min_c = sub.min(axis=2)
            core = (min_c >= 200.0) & ((max_c - min_c) <= 42.0) & (~t_sub)
            kept = _select_seed_components(core, (cx - ex0, cy - ey0), max_gap=18.0, min_area=12)
            if int(kept.sum()) >= 12:
                ys_k, xs_k = np.nonzero(kept)
                kw = int(xs_k.max() - xs_k.min()) + 1
                kh = int(ys_k.max() - ys_k.min()) + 1
                ar = kw / float(max(1, kh))
                if 0.42 <= ar <= 2.3 and max(kw, kh) <= 68:
                    dil = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    alpha = np.clip((min_c - 165.0) / 75.0, 0.0, 1.0)
                    alpha[~dil] = 0.0
                    rgb_w = np.full((ey1 - ey0, ex1 - ex0, 3), 255, dtype=np.uint8)
                    raw_rgba = np.dstack([rgb_w, np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)])
                    raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24)
                    padded, fbox = _pad_transparent(
                        raw_rgba, (ex0, ey0, ex1 - ex0, ey1 - ey0), (w_img, h_img), text_excl=text_excl
                    )
                    return padded, fbox, raw_cut

    # Branch C: Icon inside dark/blue banner / header_pill / oval / subcard
    if parent is not None and is_dark_parent:
        pb = parent.bbox
        ex0 = max(0, int(pb[0]) + 1, int(math.floor(bx)) - 38 - extra_cc_pad)
        ey0 = max(0, int(pb[1]) + 1, int(math.floor(by)) - 30 - extra_cc_pad)
        ex1 = min(w_img, int(pb[0] + pb[2]) - 1, int(math.ceil(bx + bw)) + 52 + extra_cc_pad)
        ey1 = min(h_img, int(pb[1] + pb[3]) - 1, int(math.ceil(by + bh)) + 30 + extra_cc_pad)
        sib_texts = [
            t for t in blueprint.text_blocks
            if parent_of.get(t.id) == parent.id and t.bbox[0] >= bx + bw * 0.70
        ]
        if sib_texts:
            ex1 = min(ex1, int(min(t.bbox[0] for t in sib_texts)) - 3)
        if ex1 > ex0 + 8 and ey1 > ey0 + 8:
            sub_lab = source_lab[ey0:ey1, ex0:ex1]
            t_sub = text_excl[ey0:ey1, ex0:ex1]
            parent_inner = _container_inner_mask(
                parent, ex0, ey0, ex1 - ex0, ey1 - ey0, inset_px=2,
                corner_radius_px=shape_styles.get(parent.id, {}).get('corner_radius_px'),
            )
            inner_c = parent_inner if parent_inner.any() else np.ones((ey1 - ey0, ex1 - ex0), dtype=bool)
            in_non_txt = inner_c & (~t_sub)
            sub = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
            sh_c, sw_c = sub.shape[:2]
            non_white_bg = in_non_txt & (~((sub.min(axis=2) >= 175.0) & ((sub.max(axis=2) - sub.min(axis=2)) <= 55.0)))
            if int(non_white_bg.sum()) >= 16:
                p78_L = float(np.percentile(sub_lab[non_white_bg][:, 0], 78))
                bg_fit_m = non_white_bg & (sub_lab[..., 0] <= max(66.0, p78_L))
                if int(bg_fit_m.sum()) < 12:
                    bg_fit_m = non_white_bg
                by_c, bx_c = np.nonzero(bg_fit_m)
                ny_c = (by_c.astype(np.float32) / max(1, sh_c)) - 0.5
                nx_c = (bx_c.astype(np.float32) / max(1, sw_c)) - 0.5
                A_c = np.column_stack([np.ones_like(nx_c), nx_c, ny_c])
                coefs_c, *_ = np.linalg.lstsq(A_c, sub[by_c, bx_c], rcond=None)
                gy_c, gx_c = np.mgrid[0:sh_c, 0:sw_c]
                gyn_c = (gy_c.astype(np.float32) / max(1, sh_c)) - 0.5
                gxn_c = (gx_c.astype(np.float32) / max(1, sw_c)) - 0.5
                bg_plane_c = np.clip(coefs_c[0] + gxn_c[..., None] * coefs_c[1] + gyn_c[..., None] * coefs_c[2], 0.0, 255.0)
                bg_lab_c = rgb_to_lab(bg_plane_c)
                parent_med_lab = np.median(bg_lab_c[bg_fit_m], axis=0)
            else:
                p_pts = sub_lab[in_non_txt] if int(in_non_txt.sum()) >= 12 else sub_lab.reshape(-1, 3)
                dark_q = p_pts[p_pts[:, 0] <= np.percentile(p_pts[:, 0], 45)]
                parent_med_lab = np.median(dark_q if len(dark_q) >= 6 else p_pts, axis=0)
                bg_lab_c = np.broadcast_to(parent_med_lab, (sh_c, sw_c, 3)).copy()

            de_from_parent = delta_e_cie2000(sub_lab, bg_lab_c)
            L_lift_c = sub_lab[..., 0] - bg_lab_c[..., 0]
            white_fg = inner_c & (~t_sub) & (L_lift_c >= 16.0) & (de_from_parent >= 14.0) & (sub_lab[..., 0] >= 68.0)

            # Detect closed enclosing contours so enclosed strokes (like 'I' inside P05 '[AI]' hexagon)
            # are NEVER stripped out as standalone `discovered_dividers`!
            contours_c, hier_c = cv2.findContours(white_fg.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            enclosing_rects: list[tuple[int, int, int, int]] = []
            if hier_c is not None:
                for idx_cnt, cnt in enumerate(contours_c):
                    if int(hier_c[0][idx_cnt][2]) != -1:  # has child hole/interior
                        rx_c, ry_c, rw_c, rh_c = cv2.boundingRect(cnt)
                        if rw_c >= 14 and rh_c >= 14:
                            enclosing_rects.append((rx_c, ry_c, rw_c, rh_c))

            nlab, labs, stats, _ = cv2.connectedComponentsWithStats(white_fg.astype(np.uint8), 8)
            all_cc_boxes: list[tuple[int, int, int, int, int, int]] = []
            for k in range(1, nlab):
                xk, yk, wk, hk, ak = [int(stats[k, j]) for j in range(5)]
                if ak < 8:
                    continue
                # Reject exterior slide sky / container rim slabs leaking at the window edges (`P05 sh_top_oval`),
                # while NEVER discarding compact enclosed discs inside header_pill/subcard (`P07` 42px disc in 47px pill)!
                edge_cnt_k = int(xk <= 1) + int(yk <= 1) + int(xk + wk >= sw_c - 1) + int(yk + hk >= sh_c - 1)
                is_compact_disc = (0.65 <= (wk / max(1.0, float(hk))) <= 1.45) and wk <= int(0.68 * sw_c) and hk <= int(0.94 * sh_c)
                is_sky_slab = (
                    (edge_cnt_k >= 2 and not is_compact_disc)
                    or ((yk <= 1 or yk + hk >= sh_c - 1) and wk >= int(0.72 * sw_c))
                    or ((xk <= 1 or xk + wk >= sw_c - 1) and hk >= int(0.72 * sh_c))
                )
                if is_sky_slab:
                    continue
                all_cc_boxes.append((k, xk, yk, wk, hk, ak))
            # Primary icon horizontal span near seed `(cx - ex0, cy - ey0)`
            icon_seed_x1 = (bx + bw) - ex0
            for _, xk, yk, wk, hk, ak in all_cc_boxes:
                if wk > 6 and abs((xk + 0.5 * wk) - (cx - ex0)) <= max(28.0, bw * 0.85):
                    icon_seed_x1 = max(icon_seed_x1, float(xk + wk))

            clean_fg = np.zeros_like(white_fg)
            for k, xc, yc, wc, hc, _ in all_cc_boxes:
                if wc <= 6 and hc >= 24:
                    # Ban `discovered_dividers` inside any enclosing contour or inside the icon's own x-span!
                    inside_enclosing = any(
                        rx_e - 1 <= xc and xc + wc <= rx_e + rw_e + 1 and ry_e - 1 <= yc and yc + hc <= ry_e + rh_e + 1
                        for rx_e, ry_e, rw_e, rh_e in enclosing_rects
                    ) or any(
                        ok != k and o_w > wc + 6 and ox - 1 <= xc and xc + wc <= ox + o_w + 1 and oy - 2 <= yc and yc + hc <= oy + o_h + 2
                        for ok, ox, oy, o_w, o_h, _ in all_cc_boxes
                    )
                    near_icon_glyph = (xc < icon_seed_x1 + 5.0)
                    if not inside_enclosing and not near_icon_glyph:
                        discovered_dividers.append(([float(ex0 + xc + wc * 0.5), float(ey0 + yc), 1.5, float(hc)], parent.id))
                        continue
                clean_fg |= (labs == k)

            kept = _select_seed_components(clean_fg, (cx - ex0, cy - ey0), max_gap=12.0, min_area=8,
                                           confirmed_box=confirmed_local_bounds(ex0, ey0))
            if kept.any():
                # Check whether `kept` is a solid white disc pad enclosing a colored inner glyph (`P07` 11 pills / `va_comp_ic`),
                # vs a 2-4px hollow white outline icon (`P05 [AI]`, `P08 v_icon_target`, `P09 va_icon_header_2`)!
                closed_k = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
                inv_k = (~closed_k).astype(np.uint8)
                pad_k = np.pad(inv_k, 1, constant_values=1)
                cv2.floodFill(pad_k, None, (0, 0), 2)
                encl_hole = (pad_k[1:-1, 1:-1] == 1) & (~t_sub)
                hole_area = int(encl_hole.sum())
                white_area = int(kept.sum())
                is_comp_disc = False
                if hole_area >= 14 and white_area >= 48:
                    disc_sil = closed_k | encl_hole
                    ys_d, xs_d = np.nonzero(disc_sil)
                    dw_d = int(xs_d.max() - xs_d.min()) + 1
                    dh_d = int(ys_d.max() - ys_d.min()) + 1
                    eroded_7 = int((cv2.erode(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).sum())
                    outer_ring_d = disc_sil & (~(cv2.erode(disc_sil.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
                    ring_white_frac = float((outer_ring_d & kept).sum()) / float(max(1, int(outer_ring_d.sum())))
                    cnts_d, _ = cv2.findContours(disc_sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    solidity_d = 0.0
                    if cnts_d:
                        mc_d = max(cnts_d, key=cv2.contourArea)
                        ha_d = float(cv2.contourArea(cv2.convexHull(mc_d)))
                        if ha_d > 1.0:
                            solidity_d = float(cv2.contourArea(mc_d)) / ha_d
                    disc_med_l = np.median(sub_lab[kept], axis=0)
                    hole_contrast_px = int((delta_e_cie2000(sub_lab[encl_hole], disc_med_l) >= 16.0).sum())
                    if (
                        hole_contrast_px >= 12
                        and 0.72 <= (dw_d / float(max(1, dh_d))) <= 1.38
                        and solidity_d >= 0.86
                        and ring_white_frac >= 0.82
                        and eroded_7 >= max(24, int(0.16 * white_area))
                    ):
                        is_comp_disc = True

                if is_comp_disc:
                    # Solid-core composite disc RGBA bounded strictly to `disc_sil` (zero parent banner bleed!)
                    disc_sil = closed_k | encl_hole
                    core_d = cv2.erode(disc_sil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    dil_d = cv2.dilate(disc_sil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    aa_d = dil_d & (~core_d) & inner_c & (~t_sub)
                    bg_L = float(parent_med_lab[0])
                    alpha_d = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.float32)
                    alpha_d[core_d] = 1.0
                    if aa_d.any():
                        a_ring = np.clip((sub_lab[..., 0] - (bg_L + 6.0)) / max(16.0, 92.0 - (bg_L + 6.0)), 0.0, 1.0)
                        a_ring = np.where(disc_sil, np.maximum(a_ring, 0.75), a_ring)
                        alpha_d[aa_d] = np.where(a_ring[aa_d] >= 0.06, a_ring[aa_d], 0.0)
                    bg_mask_d = inner_c & (~dil_d) & (~t_sub)
                    bg_rgb_med = np.median(sub[bg_mask_d], axis=0) if int(bg_mask_d.sum()) >= 8 else np.median(sub.reshape(-1, 3), axis=0)
                    rgb_d = np.clip(np.rint(sub), 0, 255).astype(np.uint8)
                    unmix_d = (alpha_d >= 0.06) & (alpha_d <= 0.96) & (~core_d)
                    if unmix_d.any():
                        a_s = np.maximum(alpha_d[unmix_d], 0.20)[:, None]
                        unm = (sub[unmix_d] - (1.0 - alpha_d[unmix_d])[:, None] * bg_rgb_med[None, :]) / a_s
                        rgb_d[unmix_d] = np.clip(np.rint(unm), 0, 255).astype(np.uint8)
                    raw_rgba = np.dstack([rgb_d, np.clip(np.rint(alpha_d * 255.0), 0, 255).astype(np.uint8)])
                    raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24)
                    padded, fbox = _pad_transparent(
                        raw_rgba, (ex0, ey0, ex1 - ex0, ey1 - ey0), (w_img, h_img), pad_px=2, text_excl=text_excl
                    )
                    return padded, fbox, raw_cut

                dil = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                bg_L_map = bg_lab_c[..., 0]
                alpha = np.clip((sub_lab[..., 0] - (bg_L_map + 8.0)) / np.maximum(18.0, 92.0 - (bg_L_map + 8.0)), 0.0, 1.0)
                alpha[~dil] = 0.0
                alpha[alpha < 0.06] = 0.0
                # Preserve actual light/tinted RGB if non-white, or pure white for crisp white glyphs
                fg_rgb_med = np.median(sub[kept], axis=0)
                if float(fg_rgb_med.min()) >= 215.0 and float(fg_rgb_med.max() - fg_rgb_med.min()) <= 28.0:
                    rgb_c = np.full((ey1 - ey0, ex1 - ex0, 3), 255, dtype=np.uint8)
                else:
                    rgb_c = np.clip(np.rint(sub), 0, 255).astype(np.uint8)
                    alpha[kept] = 1.0
                raw_rgba = np.dstack([rgb_c, np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)])
                raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24)
                padded, fbox = _pad_transparent(
                    raw_rgba, (ex0, ey0, ex1 - ex0, ey1 - ey0), (w_img, h_img), text_excl=text_excl
                )
                return padded, fbox, raw_cut

    # Branch D: Colored/dark/light icon on card, subcard, dropdown_box, or pad
    if parent is None or parent.geometry != 'ellipse':
        disc = _extract_light_disc_icon(source_rgb, source_lab, va_box, text_excl)
        if disc is not None:
            return disc
    card_parent = next((s for s in enclosing if s.bbox[2] * s.bbox[3] >= 9000.0 and s.role != 'outer_group_frame'), parent)
    last_branch_d_cut = False

    def _run_branch_d(extra_pad: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
        nonlocal last_branch_d_cut
        last_branch_d_cut = False
        ex0 = max(0, int(math.floor(bx)) - 38 - extra_pad)
        ey0 = max(0, int(math.floor(by)) - 38 - extra_pad)
        ex1 = min(w_img, int(math.ceil(bx + bw)) + 44 + extra_pad)
        ey1 = min(h_img, int(math.ceil(by + bh)) + 44 + extra_pad)
        sib_left_limit: int | None = None
        has_vivid_rim = False
        has_real_card_border = False

        if card_parent is not None:
            cpb = card_parent.bbox
            sib_titles = [
                t for t in blueprint.text_blocks
                if (parent_of.get(t.id) == card_parent.id or (parent is not None and parent_of.get(t.id) == parent.id))
                and t.bbox[0] >= bx + bw * 0.85
            ]
            if sib_titles:
                st = min(sib_titles, key=lambda t: abs((t.bbox[1] + t.bbox[3] * 0.5) - cy))
                sib_left_limit = int(st.bbox[0]) - 4
                ey0 = min(ey0, max(int(cpb[1]) + 2, int(st.bbox[1]) - 18))
                ey1 = max(ey1, min(int(cpb[1] + cpb[3]) - 2, int(st.bbox[1] + st.bbox[3]) + 18))
                ex1 = min(sib_left_limit, max(ex1, sib_left_limit))

            cpb_cx = cpb[0] + cpb[2] * 0.5
            cpb_cy = cpb[1] + cpb[3] * 0.5
            in_photo_overlay = (
                card_parent.role != 'outer_group_frame'
                and any(
                    pb[0] <= cpb_cx <= pb[0] + pb[2]
                    and pb[1] <= cpb_cy <= pb[1] + pb[3]
                    and (cpb[2] * cpb[3]) < (pb[2] * pb[3])
                    for pb in photo_boxes
                )
            )
            cp_line = shape_styles.get(card_parent.id, {}).get('line') or {}
            has_stroked_line = _is_vivid_or_dark_stroke(cp_line, card_parent)
            has_real_card_border = has_stroked_line or measure_boundary_de2000(source_lab, cpb, text_excl) >= 7.5

            if cpb[3] <= 80.0:
                has_vivid_rim = bool(
                    in_photo_overlay
                    or card_parent.role in ('header_pill', 'banner', 'dropdown_box')
                    or has_stroked_line
                )
                if not has_vivid_rim:
                    cx0 = max(0, int(math.floor(cpb[0])))
                    cy0 = max(0, int(math.floor(cpb[1])))
                    cx1 = min(w_img, int(math.ceil(cpb[0] + cpb[2])))
                    cy1 = min(h_img, int(math.ceil(cpb[1] + cpb[3])))
                    rx0 = min(cx1 - 4, max(cx0, int(math.ceil(bx + bw)) + 6))
                    if cy1 > cy0 + 8 and cx1 > rx0 + 4:
                        rim_strips = [
                            source_rgb[cy0:min(cy1, cy0 + 4), rx0:cx1],
                            source_rgb[max(cy0, cy1 - 4):cy1, rx0:cx1],
                        ]
                        rim_px = np.concatenate([s.reshape(-1, 3) for s in rim_strips if s.size > 0], axis=0).astype(np.float32)
                        if len(rim_px) > 0:
                            ring_sat = float(np.percentile(rim_px.max(axis=1) - rim_px.min(axis=1), 85))
                            ring_lum = float(np.percentile(rim_px.mean(axis=1), 15))
                            has_vivid_rim = (ring_sat >= 65.0 and ring_lum <= 205.0)
                if has_vivid_rim or in_photo_overlay:
                    ex0 = max(ex0, int(cpb[0]) + (3 if extra_pad == 0 else 2))
                else:
                    ex0 = max(0, int(cpb[0]) - 16 - extra_pad, int(math.floor(bx)) - 28 - extra_pad)
                ey0 = max(0, int(cpb[1]) + 2, int(math.floor(by)) - 22 - extra_pad)
                ey1 = min(ey1, int(cpb[1] + cpb[3]) - 2 + min(2, extra_pad))
                if card_parent.role == 'dropdown_box' and cx >= cpb[0] + cpb[2] * 0.65:
                    ex0 = max(ex0, int(math.floor(bx)) - 8)
                    ey0 = max(ey0, int(cpb[1]) + 4)
                    ey1 = min(ey1, int(cpb[1] + cpb[3]) - 4)
            else:
                # Allow extra_pad > 0 to reach leftward past synthetic split-card walls (fixes P04 `icon_right_2` dot clip!)
                if extra_pad == 0 or has_real_card_border:
                    ex0 = max(ex0, int(cpb[0]) + 3 - min(3, extra_pad))
                else:
                    ex0 = max(0, int(cpb[0]) - extra_pad, ex0)
                ey0 = max(ey0, int(cpb[1]) + 5 - min(5, extra_pad))
                ey1 = min(ey1, int(cpb[1] + cpb[3]) - 5 + min(5, extra_pad))
            ex1 = min(ex1, int(cpb[0] + cpb[2]) - 5 + min(5, extra_pad))
            if sib_left_limit is not None:
                ex1 = min(ex1, sib_left_limit)
            if card_parent.role == 'dropdown_box' and cx >= cpb[0] + cpb[2] * 0.65:
                ex1 = min(ex1, int(math.ceil(bx + bw)) + 8, int(cpb[0] + cpb[2]) - 14)

        if ex1 <= ex0 + 4 or ey1 <= ey0 + 4:
            ex0, ey0 = max(0, int(round(bx))), max(0, int(round(by)))
            ex1, ey1 = min(w_img, int(round(bx + bw))), min(h_img, int(round(by + bh)))
        if sibling_limits:
            ex0 = max(ex0, math.ceil(sibling_limits.get('left_limit_x', ex0)))
            ey0 = max(ey0, math.ceil(sibling_limits.get('top_limit_y', ey0)))
            ex1 = min(ex1, math.floor(sibling_limits.get('right_limit_x', ex1)))
            ey1 = min(ey1, math.floor(sibling_limits.get('bottom_limit_y', ey1)))
        if ex1 <= ex0 + 2 or ey1 <= ey0 + 2:
            return None

        sub = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
        sub_lab = source_lab[ey0:ey1, ex0:ex1]
        t_sub = text_excl[ey0:ey1, ex0:ex1].copy()
        inner_d: np.ndarray | None = None

        # Keep `inner_d` capsule-arc mask active even when `extra_pad > 0` for dropdowns/pills/vivid-rim containers (fixes P08!)
        if card_parent is not None and card_parent.role != 'outer_group_frame':
            cpb = card_parent.bbox
            use_inner_d = (
                has_vivid_rim
                or card_parent.role in ('dropdown_box', 'header_pill', 'banner')
                or (cpb[3] > 80.0 and (extra_pad == 0 or has_real_card_border))
            )
            if use_inner_d:
                cr_cp = shape_styles.get(card_parent.id, {}).get('corner_radius_px')
                if card_parent.bbox[3] <= 64.0 and (has_vivid_rim or card_parent.role in ('dropdown_box', 'header_pill', 'banner')):
                    cr_cp = max(float(cr_cp or 0.0), card_parent.bbox[3] * 0.5)
                inner_d = _container_inner_mask(
                    card_parent, ex0, ey0, ex1 - ex0, ey1 - ey0, inset_px=3,
                    corner_radius_px=cr_cp,
                )
                if inner_d.any():
                    t_sub |= (~inner_d)

        for pb in photo_boxes:
            if (
                card_parent is not None
                and card_parent.role != 'outer_group_frame'
                and (
                    (card_parent.bbox[2] * card_parent.bbox[3]) < (pb[2] * pb[3])
                    or _inter_area_box(va_box, pb) >= 0.15 * max(1.0, bw * bh)
                )
            ):
                continue
            px0_m = max(ex0, int(math.floor(pb[0])))
            py0_m = max(ey0, int(math.floor(pb[1])))
            px1_m = min(ex1, int(math.ceil(pb[0] + pb[2])))
            py1_m = min(ey1, int(math.ceil(pb[1] + pb[3])))
            if px1_m > px0_m and py1_m > py0_m:
                t_sub[py0_m - ey0:py1_m - ey0, px0_m - ex0:px1_m - ex0] = True

        enclosing_ids = {s.id for s in enclosing}
        for sh in blueprint.shapes:
            is_badge_sib = (
                sh.role in ('header_pill', 'banner', 'section_tag', 'circle_badge')
                and sh.id not in enclosing_ids
                and (parent is None or sh.id != parent.id)
            )
            is_card_sib = sh.role in ('card', 'subcard') and sh.id not in enclosing_ids and (card_parent is None or sh.id != card_parent.id)
            if not (is_badge_sib or is_card_sib):
                continue
            pad_sh = 6 if is_badge_sib else 2
            sx0 = max(ex0, int(math.floor(sh.bbox[0])) - pad_sh)
            sy0 = max(ey0, int(math.floor(sh.bbox[1])) - pad_sh)
            sx1 = min(ex1, int(math.ceil(sh.bbox[0] + sh.bbox[2])) + pad_sh)
            sy1 = min(ey1, int(math.ceil(sh.bbox[1] + sh.bbox[3])) + pad_sh)
            if sx1 > sx0 and sy1 > sy0:
                t_sub[sy0 - ey0:sy1 - ey0, sx0 - ex0:sx1 - ex0] = True

        # Only apply `pad_inner` when `extra_pad == 0` AND `parent` actually has a distinct stroked border
        # AND does not sever high-contrast icon ink (prevents P02 pale-pad crescent clip & P04 `icon_right_2` clip!)
        if (
            extra_pad == 0
            and parent is not None
            and parent.role in ('subcard', 'circle_badge')
            and max(parent.bbox[2], parent.bbox[3]) <= 142.0
            and not any(parent_of.get(t.id) == parent.id for t in blueprint.text_blocks)
            and bx >= parent.bbox[0] - 2.0
            and (bx + bw) <= (parent.bbox[0] + parent.bbox[2] + 2.0)
        ):
            p_line = shape_styles.get(parent.id, {}).get('line') or {}
            p_has_stroke = (p_line.get('color') not in (None, 'FFFFFF', 'none') and float(p_line.get('width_pt', 0.0)) >= 1.0)
            if p_has_stroke:
                pad_inner = _container_inner_mask(
                    parent, ex0, ey0, ex1 - ex0, ey1 - ey0, inset_px=4,
                    corner_radius_px=shape_styles.get(parent.id, {}).get('corner_radius_px'),
                )
                if int((pad_inner & (~t_sub)).sum()) >= 24:
                    t_sub |= (~pad_inner)

        valid_px = sub[~t_sub]
        valid_lab = sub_lab[~t_sub]
        if len(valid_px) < 16:
            valid_px = sub.reshape(-1, 3)
            valid_lab = sub_lab.reshape(-1, 3)

        # Polarity-agnostic background mode (works on both light cards and dark `#01264E` cyber panels!)
        q_rgb = (valid_px.astype(np.int32) // 8) * 8 + 4
        u_vals, u_cnts = np.unique(q_rgb, axis=0, return_counts=True)
        mode_rgb = u_vals[u_cnts.argmax()].astype(np.float32)
        inliers_bg = np.linalg.norm(valid_px - mode_rgb, axis=1) <= 20.0
        bg_med = np.median(valid_px[inliers_bg], axis=0) if int(inliers_bg.sum()) >= 8 else np.median(valid_px, axis=0)
        bg_med_lab = rgb_to_lab(bg_med)

        dist = np.linalg.norm(sub - bg_med, axis=2)
        de_bg = delta_e_cie2000(sub_lab, bg_med_lab)
        sat_lift = np.abs((sub.max(axis=2) - sub.min(axis=2)) - float(bg_med.max() - bg_med.min()))
        resp = np.maximum(np.maximum(dist, sat_lift * 1.15), de_bg * 2.2)

        max_r = float(resp[~t_sub].max()) if (~t_sub).any() else float(resp.max())
        thr_hi = max(30.0, min(115.0, max_r * 0.42))
        thr_lo = max(22.0, thr_hi * 0.54)
        strong = (resp >= thr_hi) & (~t_sub)
        weak = (resp >= thr_lo) & (~t_sub)
        if not strong.any():
            return None

        min_strong_px = 2 if max(bw, bh) < 24.0 else 4
        n_w, w_labs, w_stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), 8)
        sub_h, sub_w = weak.shape
        cand_fg = np.zeros_like(weak)
        for k in range(1, n_w):
            xc, yc, wc, hc, ac = [int(v) for v in w_stats[k]]
            if ac < 6:
                continue
            comp = (w_labs == k)
            if int((comp & strong).sum()) < min_strong_px:
                continue
            touches_rim = (xc == 0 or yc == 0 or (xc + wc) >= sub_w or (yc + hc) >= sub_h)
            if touches_rim and ((wc >= 0.58 * sub_w and hc <= 6) or (hc >= 0.58 * sub_h and wc <= 6)):
                continue
            if extra_pad > 0 and touches_rim and hc >= 0.58 * sub_h and (float(ac) / float(max(1, wc * hc))) < 0.28:
                continue
            cand_fg |= comp
        if not cand_fg.any():
            return None

        seed_lx, seed_ly = cx - ex0, cy - ey0
        ys_s, xs_s = np.nonzero(strong & cand_fg)
        if len(xs_s):
            mx_s, my_s = float(np.median(xs_s)), float(np.median(ys_s))
            if math.hypot(mx_s - seed_lx, my_s - seed_ly) <= 46.0:
                seed_lx, seed_ly = mx_s, my_s
        kept = _select_seed_components(cand_fg, (seed_lx, seed_ly), max_gap=18.0, min_area=5,
                                       confirmed_box=confirmed_local_bounds(ex0, ey0))
        if not kept.any():
            return None

        cut_ring_mask: np.ndarray | None = None
        if inner_d is not None and inner_d.any():
            cut_ring_mask = cv2.dilate((~inner_d).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if extra_pad == 0 and (int((kept & cut_ring_mask).sum()) >= 4 or (ex0 > 0 and kept[:, :2].any())):
                last_branch_d_cut = True
        elif extra_pad == 0 and (kept[0, :].any() or kept[-1, :].any() or kept[:, 0].any() or kept[:, -1].any()):
            last_branch_d_cut = True

        ys, xs = np.nonzero(kept)
        kx0 = max(0, int(xs.min()) - 4)
        ky0 = max(0, int(ys.min()) - 4)
        kx1 = min(ex1 - ex0, int(xs.max()) + 5)
        ky1 = min(ey1 - ey0, int(ys.max()) + 5)
        crop_fg = source_rgb[ey0 + ky0:ey0 + ky1, ex0 + kx0:ex0 + kx1].astype(np.float32)
        r_crop = resp[ky0:ky1, kx0:kx1]
        kept_crop = kept[ky0:ky1, kx0:kx1]
        core_k = cv2.erode(kept_crop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        a_resp = np.clip((r_crop - thr_lo * 0.72) / max(14.0, thr_hi - thr_lo * 0.72), 0.0, 1.0)
        dil_k = cv2.dilate(kept_crop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        a_resp[~dil_k] = 0.0
        a_resp[a_resp < 0.06] = 0.0
        a_resp[core_k] = 1.0

        # Boundary-only AA unmixing; solid core retains exact source RGB
        a_safe = np.maximum(a_resp, 0.16)[..., None]
        unmixed = (crop_fg - (1.0 - a_resp[..., None]) * bg_med) / a_safe
        rgb_out = np.where(
            core_k[..., None],
            crop_fg,
            np.where(a_resp[..., None] > 0.02, np.clip(np.rint(unmixed), 0, 255), crop_fg),
        ).astype(np.uint8)
        raw_rgba = np.dstack([rgb_out, np.clip(np.rint(a_resp * 255.0), 0, 255).astype(np.uint8)])

        # Measure raw_cut_edge_px on the full branch window BEFORE _pad_transparent!
        full_raw_a = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.uint8)
        full_raw_a[ky0:ky1, kx0:kx1] = raw_rgba[..., 3]
        raw_full_rgba = np.dstack([source_rgb[ey0:ey1, ex0:ex1], full_raw_a])
        raw_cut = _count_raw_cut_edge_px(raw_full_rgba, alpha_thr=24)

        padded_rgba, final_box = _pad_transparent(
            raw_rgba, (ex0 + kx0, ey0 + ky0, kx1 - kx0, ky1 - ky0), (w_img, h_img), text_excl=text_excl
        )
        if _is_displaced_icon_scrap(final_box, va_box):
            return None
        return padded_rgba, final_box, raw_cut

    res0 = _run_branch_d(extra_pad=extra_cc_pad)
    if res0 is None:
        return None
    was_cut0 = last_branch_d_cut
    q0 = measure_icon_cutout_quality(res0[0], res0[1], source_rgb)
    if was_cut0 or res0[2] > 0 or q0['border_clipped'] or q0['recon_mae'] > 24.0:
        res1 = _run_branch_d(extra_pad=max(16, extra_cc_pad + 16))
        if res1 is not None:
            q1 = measure_icon_cutout_quality(res1[0], res1[1], source_rgb)
            if (
                (res1[2] == 0 and not q1['border_clipped'] and (was_cut0 or res0[2] > 0 or q0['border_clipped']))
                or (res1[2] <= res0[2] and not q1['border_clipped'] and q1['recon_mae'] < q0['recon_mae'])
            ):
                return res1
    return res0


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
                    tw = max(20.0, psx + psw - 8.0 - tx)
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


def _is_text_in_asset_cavity(text, asset):
    box = (text.get('source_text_bbox') or text['bbox']) if isinstance(text, dict) else text
    x, y, w, h = asset['bbox'] if isinstance(asset, dict) else asset
    return (x + .18*w <= box[0] + .5*box[2] <= x + .82*w
            and y + .18*h <= box[1] + .5*box[3] <= y + .82*h)


def _annular_cutout(source_rgb, bbox, text_boxes):
    """Retain ring and interior emblems; remove only known text and cavity background."""
    x, y, w, h = map(round, bbox)
    if min(w, h) < 130 or not 0.70 <= w / h <= 1.42:
        return None
    inside = [
        b for b in text_boxes
        if len(b) == 4 and b[2] <= .88*w and b[3] <= .55*h
        and _is_text_in_asset_cavity(b, bbox)
    ]
    if not inside:
        return None
    crop = source_rgb[y:y+h, x:x+w].copy()
    if crop.shape[:2] != (h, w):
        return None
    border = np.concatenate((crop[0], crop[-1], crop[:, 0], crop[:, -1]))
    background = np.median(border, axis=0)
    distance = delta_e_cie2000(rgb_to_lab(crop), rgb_to_lab(np.broadcast_to(background, crop.shape)))
    yy, xx = np.mgrid[:h, :w]
    radius = np.hypot((xx-w/2)/(w/2), (yy-h/2)/(h/2))
    annulus = (radius >= .70) & (radius <= .98)
    cavity = radius < .66
    # Reject solid badges and photographs: a ring needs both substantial colored rim
    # and an interior dominated by the same background seen outside it.
    if np.mean(distance[annulus] >= 9.5) < .28 or np.mean(distance[cavity] < 9.5) < .55:
        return None
    rgba = np.dstack((crop, np.where(distance < 9.5, 0, 255).astype(np.uint8)))
    for tx, ty, tw, th in inside:
        left, top = max(0, int(tx-x)), max(0, int(ty-y))
        right, bottom = min(w, int(np.ceil(tx+tw-x))), min(h, int(np.ceil(ty+th-y)))
        # Only non-background ink within known editable text bounds is erased.
        ink = distance[top:bottom, left:right] >= 9.5
        rgba[top:bottom, left:right][ink] = 0
    return rgba


def extract_visual_assets(
    source_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    parent_of: dict[str, str],
    shape_styles: dict[str, dict],
    ocr_lines: list[dict],
    out_dir: str | Path,
    *,
    lama_client=None,
    use_matting: bool = True,
    measured: dict | None = None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    assets_subdir: str = '',
    asset_patches: Sequence[AssetPatch | dict] | None = None,
    layer_dir=None,
    text_free_surface=None,
    icon_vector_pool=None,
) -> tuple[list[dict], dict]:
    """Read-only Stage 4 asset extraction with quantitative pixel reconstruction error gate
    and solid-core transparent PNG `<p:pic>` fallback.

    Strictly immutable: NEVER mutates `blueprint`, `parent_of`, `shape_styles`, `ocr_lines`,
    or `measured['blueprint']` in place. Returns the `AssetBundle` in `meta['asset_bundle']`.
    """
    h_img, w_img = source_rgb.shape[:2]
    source_lab = rgb_to_lab(source_rgb)
    out_root = Path(out_dir)
    if assets_subdir:
        sub_p = Path(assets_subdir)
        save_dir = out_root / sub_p
        rel_prefix = sub_p.as_posix().strip('/') + '/'
    else:
        save_dir = out_root
        rel_prefix = ''
    save_dir.mkdir(parents=True, exist_ok=True)

    # Pull optional read-only Stage 0/2 context from `measured` if not explicitly passed
    if anchor_pack is None and isinstance(measured, dict) and isinstance(measured.get('anchor_pack'), CVAnchorPack):
        anchor_pack = measured['anchor_pack']
    if masks is None and isinstance(measured, dict) and isinstance(measured.get('masks'), dict):
        masks = measured['masks']
    source_bboxes: dict[str, list[float]] = {}
    shape_recon_suspect: set[str] = set()
    host_of: dict[str, str] = {}
    if isinstance(measured, dict):
        for k, v in (measured.get('source_bboxes') or {}).items():
            if isinstance(v, (list, tuple)) and len(v) == 4:
                source_bboxes[str(k)] = [float(x) for x in v]
        raw_susp = measured.get('shape_recon_suspect')
        if isinstance(raw_susp, dict):
            shape_recon_suspect = {str(k) for k, v in raw_susp.items() if v}
        elif isinstance(raw_susp, (set, list, tuple)):
            shape_recon_suspect = {str(x) for x in raw_susp}
        if isinstance(measured.get('host_of'), dict):
            host_of = {str(k): str(v) for k, v in measured['host_of'].items() if v is not None}

    # Deep-copy working structures to guarantee 100% caller immutability
    work_bp = blueprint.model_copy(deep=True)
    work_parent_of = dict(parent_of or {})
    work_styles = {str(k): dict(v) for k, v in (shape_styles or {}).items()}

    anchor_by_id = {a.id: a for a in (anchor_pack.anchors if anchor_pack is not None else [])}

    # Normalize AssetPatch entries
    patch_by_id: dict[str, AssetPatch] = {}
    for raw_p in (asset_patches or ()):
        ap = raw_p if isinstance(raw_p, AssetPatch) else AssetPatch.model_validate(raw_p)
        patch_by_id[ap.id] = ap
        if ap.id.startswith('svec-'):
            patch_by_id.setdefault(ap.id[5:], ap)
        if ap.anchor_id:
            patch_by_id.setdefault(f'anchor:{ap.anchor_id}', ap)

    # Load clean background plate if already rendered in out_root (or pass1/)
    bg_clean_rgb: np.ndarray | None = None
    for cand_bg in (out_root / 'bg-clean.png', out_root / 'pass1' / 'bg-clean.png', save_dir.parent / 'bg-clean.png'):
        if cand_bg.is_file():
            try:
                with Image.open(cand_bg) as im_bg:
                    arr_bg = np.asarray(im_bg.convert('RGB'))
                if arr_bg.shape == (h_img, w_img, 3):
                    bg_clean_rgb = arr_bg
                    break
            except Exception:
                pass

    # Obtain decoupled CleanedOCRLine + stroke masks (never using raw glued ocr_lines!)
    merged_masks: dict[str, np.ndarray] = dict(masks) if isinstance(masks, dict) else {}
    if anchor_pack is not None and anchor_pack.ocr_lines:
        cleaned_ocr: list[CleanedOCRLine] = list(anchor_pack.ocr_lines)
        if not any(k.startswith('ink:') for k in merged_masks) and ocr_lines:
            _, _, local_inks = clean_ocr_lines(source_rgb, ocr_lines)
            merged_masks.update(local_inks)
    elif ocr_lines:
        cleaned_ocr, _, local_inks = clean_ocr_lines(source_rgb, ocr_lines)
        merged_masks.update(local_inks)
    else:
        cleaned_ocr = []

    native_ocr_ids = {oid for t in work_bp.text_blocks if not t.intrinsic for oid in t.ocr_ids}
    icon_seeds = {v.id: list(v.bbox) for v in work_bp.visual_assets if v.asset_kind == 'icon'}
    # OCR printed inside an extracted icon belongs to its pixels unless claimed by editable text.
    icon_print = {
        ln.id for ln in cleaned_ocr if ln.id not in native_ocr_ids
        and any(_inter_area_box(ln.clean_bbox, box) >= 0.8 * ln.clean_bbox[2] * ln.clean_bbox[3]
                for box in icon_seeds.values())
    }
    regular_text_boxes = [
        ln.clean_bbox
        for ln in cleaned_ocr
        if ln.id not in icon_print and not ln.suspect_icon_ocr and not ln.intrinsic_hint and len(ln.text.strip()) > 1
    ]
    regular_text_boxes += [
        t.bbox
        for t in work_bp.text_blocks
        if not t.intrinsic
        and t.role != 'badge_symbol'
        and not t.ocr_ids
        and len((t.explicit_text or '').strip()) > 1
    ]
    # Trim pale inter-photo border bands on `work_bp` ONLY, unify photo grids, and clamp inside parent cards
    card_shapes = [s for s in work_bp.shapes if s.role == 'card']
    photo_slots = _homologous_row_slots(work_bp, 'photo', 0.12)
    icon_slots = _homologous_row_slots(work_bp, 'icon', 0.20)
    original_photos = [v.model_copy(deep=True) for v in work_bp.visual_assets if v.asset_kind == 'photo']
    for va in work_bp.visual_assets:
        if va.asset_kind == 'photo' and va.photo_clip not in ('parallelogram_right', 'parallelogram_left'):
            px0 = max(0, int(round(va.bbox[0])))
            py0 = max(0, int(round(va.bbox[1])))
            px1 = min(w_img, int(round(va.bbox[0] + va.bbox[2])))
            py1 = min(h_img, int(round(va.bbox[1] + va.bbox[3])))
            if px1 > px0 + 40 and py1 > py0 + 40:
                _, dx0, dy0, nw, nh = _trim_photo_border_bands(source_rgb[py0:py1, px0:px1])
                peers = [
                    v
                    for v in original_photos
                    if v.id != va.id
                    and abs(v.bbox[1] - py0) <= 0.12 * va.bbox[3]
                    and abs(v.bbox[2] - va.bbox[2]) <= 0.12 * va.bbox[2]
                    and abs(v.bbox[3] - va.bbox[3]) <= 0.12 * va.bbox[3]
                ]
                slot = photo_slots.get(va.id)
                if slot and (dx0 > 16 or slot[3] - nh > 16) and abs(slot[2] - va.bbox[2]) <= 0.12 * slot[2]:
                    va.bbox = list(slot)
                    continue
                if len(peers) >= 2 and (dx0 > 16 or va.bbox[3] - nh > 16):
                    continue
                va.bbox = [float(px0 + dx0), float(py0 + dy0), float(nw), float(nh)]
    _unify_photo_grid_bboxes(work_bp)
    for va in work_bp.visual_assets:
        if va.asset_kind == 'photo':
            v_area = max(1.0, va.bbox[2] * va.bbox[3])
            for cs in card_shapes:
                c_area = cs.bbox[2] * cs.bbox[3]
                if c_area > v_area * 1.08 and _inter_area_box(va.bbox, cs.bbox) >= 0.78 * v_area:
                    cx0 = max(va.bbox[0], cs.bbox[0])
                    cy0 = max(va.bbox[1], cs.bbox[1])
                    cx1 = min(va.bbox[0] + va.bbox[2], cs.bbox[0] + cs.bbox[2])
                    cy1 = min(va.bbox[1] + va.bbox[3], cs.bbox[1] + cs.bbox[3])
                    if cx1 - cx0 >= 40.0 and cy1 - cy0 >= 40.0:
                        va.bbox = [round(cx0, 1), round(cy0, 1), round(cx1 - cx0, 1), round(cy1 - cy0, 1)]
                    break

    _discover_photo_white_icons_readonly(source_rgb, work_bp, work_parent_of)
    shape_by_id = {s.id: s for s in work_bp.shapes}
    photo_boxes = [a.bbox for a in work_bp.visual_assets if a.asset_kind == 'photo']
    # Photo analysis can discover additional icon seeds after OCR ownership is resolved.
    icon_seeds.update({a.id: list(a.bbox) for a in work_bp.visual_assets if a.asset_kind == 'icon'})
    icon_boxes = list(icon_seeds.values())

    text_excl = _build_decoupled_text_excl(source_rgb, source_lab, work_bp,
                                          [ln for ln in cleaned_ocr if ln.id not in icon_print], merged_masks, icon_boxes)

    extracted_assets: list[dict] = []
    vector_shapes: list[Shape] = []
    shells = set((measured or {}).get('preserved_shell_shape_ids', ()))
    # A kept shell describes logical ownership, not a geometric clipping wall.
    icon_blueprint = work_bp.model_copy(update={'shapes': [s for s in work_bp.shapes if s.id not in shells]})
    icon_shapes = {s.id: s for s in icon_blueprint.shapes}
    suppressed_shape_ids: list[str] = []
    suppressed_text_ids: list[str] = []
    raw_discovered_dividers: list[tuple[list[float], str | None]] = []
    quality_by_id: dict[str, dict] = {}

    matting_mod = None
    if use_matting:
        try:
            from .. import matting as _m
            if _m.available():
                matting_mod = _m
        except Exception:
            matting_mod = None

    def _resolve_asset_patch(va: VisualAssetSpec) -> AssetPatch | None:
        if va.id in patch_by_id:
            return patch_by_id[va.id]
        if va.anchor_id and f'anchor:{va.anchor_id}' in patch_by_id:
            return patch_by_id[f'anchor:{va.anchor_id}']
        return None

    def _resolve_seed_bbox(obj_id: str, layout_box: Sequence[float], anchor_id: str | None = None, merge_ids: Sequence[str] = ()) -> list[float]:
        sb = [float(v) for v in layout_box[:4]]
        if obj_id in source_bboxes:
            sb = _union_box(sb, source_bboxes[obj_id])
        if anchor_id and anchor_id in anchor_by_id:
            sb = _union_box(sb, anchor_by_id[anchor_id].source_bbox)
        for mid in (merge_ids or ()):
            if mid in anchor_by_id:
                sb = _union_box(sb, anchor_by_id[mid].source_bbox)
        return sb

    icon_text_owners = {}
    initial_suppressed_text_ids = set(suppressed_text_ids)

    def _suppress_icon_duplicate_texts(icon_box: Sequence[float], asset_id: str) -> None:
        for tb in work_bp.text_blocks:
            t_txt = str(tb.explicit_text or '').strip()
            if not t_txt and tb.ocr_ids:
                t_txt = ''.join(ln.text for ln in cleaned_ocr if ln.id in tb.ocr_ids).strip()
            has_suspect_ocr = any(ln.id in (tb.ocr_ids or ()) and ln.suspect_icon_ocr for ln in cleaned_ocr)
            is_badge_or_glyph = tb.role == 'badge_symbol' or has_suspect_ocr or (len(t_txt) == 1 and not ('\u4e00' <= t_txt <= '\u9fff'))
            if (
                is_badge_or_glyph
                and len(t_txt) <= 2
                and not _is_multi_cjk_word(t_txt)
                and _inter_area_box(tb.bbox, icon_box) >= 0.45 * max(1.0, tb.bbox[2] * tb.bbox[3])
            ):
                icon_text_owners.setdefault(tb.id, set()).add(asset_id)
                if tb.id not in suppressed_text_ids:
                    suppressed_text_ids.append(tb.id)

    def _has_regular_child_text(sh_id: str, sh_box: Sequence[float], *, has_icon_asset: bool = False) -> bool:
        for tb in work_bp.text_blocks:
            if tb.id in suppressed_text_ids or getattr(tb, 'intrinsic', False):
                continue
            is_child = (work_parent_of.get(tb.id) == sh_id) or (
                _inter_area_box(tb.bbox, sh_box) >= 0.65 * max(1.0, tb.bbox[2] * tb.bbox[3])
            )
            if not is_child:
                continue
            t_txt = str(tb.explicit_text or '').strip()
            if not t_txt and tb.ocr_ids:
                t_txt = ''.join(ln.text for ln in cleaned_ocr if ln.id in tb.ocr_ids).strip()
            if has_icon_asset and tb.role == 'badge_symbol' and len(t_txt) <= 2 and not _is_multi_cjk_word(t_txt):
                continue
            return True
        return False

    extracted_icon_boxes: list[list[float]] = []
    handled_shape_widgets: set[str] = set()
    hero_fg_mask = np.zeros((h_img, w_img), dtype=bool)
    ordered_vas = (
        [v for v in work_bp.visual_assets if v.asset_kind == 'hero_cutout']
        + [v for v in work_bp.visual_assets if v.asset_kind not in ('hero_cutout', 'photo')]
        + [v for v in work_bp.visual_assets if v.asset_kind == 'photo']
    )

    logo_boxes = [v.bbox for v in work_bp.visual_assets if v.asset_kind in ('logo', 'embedded_ui')]
    measured_texts = {t['id']: t for t in (measured or {}).get('text_nodes', [])}
    clean_surface_active = text_free_surface is not None

    def surface_covers(box):
        if not clean_surface_active:
            return False
        x, y, w, h = box
        region = text_free_surface.settled_mask[max(0, math.floor(y)):min(h_img, math.ceil(y+h)), max(0, math.floor(x)):min(w_img, math.ceil(x+w))]
        return bool(region.size and region.mean() >= .90)

    vector_ocr = [line for line in ocr_lines if not (line.get('bbox') and surface_covers(line['bbox']))]
    editable_boxes = [list(measured_texts.get(t.id, {}).get('source_text_bbox') or t.bbox)
                      for t in work_bp.text_blocks if not t.intrinsic and t.role != 'badge_symbol'
                      and not (clean_surface_active and t.id in text_free_surface.settled_ids)]
    editable_boxes += [list(line['bbox']) for line in vector_ocr
                       if line.get('bbox') and not line.get('intrinsic_hint')
                       and not any(_inter_area_box(line['bbox'], box) > 0 for box in logo_boxes)]
    candidates = []
    ring_results = {}
    for visual in work_bp.visual_assets:
        if visual.id in patch_by_id:
            continue
        box = [round(n) for n in _clip_box(visual.bbox, w_img, h_img)]
        x, y, w, h = box
        if visual.asset_kind not in ('icon', 'hero_cutout') or min(w, h) < 14:
            continue
        ring = _annular_cutout(source_rgb, box, editable_boxes)
        if ring is not None:
            ring_results[visual.id] = (ring, box)
            continue
        crop = source_rgb[y:y+h, x:x+w]
        residual = np.abs(crop.astype(float) - cv2.GaussianBlur(crop, (5, 5), 0).astype(float)).mean(axis=2)
        natural_texture = float(np.mean(residual > 12)) > .22
        eligible = (visual.asset_kind == 'icon' and max(w, h) <= 360) or (visual.asset_kind == 'hero_cutout' and max(w, h) <= 320 and not natural_texture)
        if eligible:
            candidates.append(dict(id=visual.id, bbox=box, kind='icon' if visual.asset_kind == 'icon' else 'illustration',
                                   erase_text_bboxes=[b for b in editable_boxes if _inter_area_box(b, box) > 0]))
    for shape in work_bp.shapes:
        if (shape.id in shells or shape.id in shape_recon_suspect) and shape.role in ('header_pill', 'arrow_tag', 'section_tag', 'circle_badge') and max(shape.bbox[2:]) <= 520:
            box = [round(n) for n in _clip_box(shape.bbox, w_img, h_img)]
            candidates.append(dict(id='shell_' + shape.id, bbox=box, kind='badge',
                                   erase_text_bboxes=[b for b in editable_boxes if _inter_area_box(b, box) > 0]))
    try:
        vec_results = svg_vectorizer.try_vectorize_assets(source_rgb, candidates, vector_ocr, save_dir / 'vectorized', cache_dir=out_root / 'cache', clean_rgb=text_free_surface.plate_rgb if clean_surface_active else None, icon_pool=icon_vector_pool, settled_mask=text_free_surface.settled_mask if clean_surface_active else None)
    except Exception:
        # Optional inference must never interrupt the established bitmap path.
        vec_results = {}

    def emit_recovered(aid, kind, result, hollow=False, parent_id=None):
        rgba, box = (result if hollow else (result['rgba'], result['bbox']))
        destination = save_dir / f'{aid}.png'
        Image.fromarray(rgba).save(destination)
        if not hollow:
            shutil.copy2(result['svg_path'], destination.with_suffix('.svg'))
        else:
            destination.with_suffix('.svg').unlink(missing_ok=True)
        asset = dict(id=aid, asset_kind=kind, bbox=list(box), raw_bbox=list(box),
                     path=f'{rel_prefix}{destination.name}', sha256=digest(destination),
                     purpose='module', raw_cut_edge_px=0)
        if parent_id:
            asset['parent_id'] = parent_id
        if hollow:
            asset['is_hollow_ring'] = True
        else:
            asset['is_svg_vector'] = True
        extracted_assets.append(asset)
        quality_by_id[aid] = {'mode': 'hollow_ring' if hollow else 'unlimited_svg'}
        return box, rgba

    def finalize_icon_boxes():
        duplicates = duplicate_badge_icons(extracted_assets, work_bp)
        extracted_assets[:] = [a for a in extracted_assets if a['id'] not in duplicates]
        actual = {a['id']: a for a in extracted_assets if a.get('asset_kind') == 'icon'}
        for icon in work_bp.visual_assets:
            if icon.id in actual:
                icon.bbox = list(actual[icon.id]['bbox'])
        for aid, slot in _homologous_row_slots(work_bp, 'icon', 0.20).items():
            asset = actual.get(aid)
            if (
                not asset
                or asset.get('is_composite_widget')
                or asset.get('is_svg_vector')
                or asset.get('is_hollow_ring')
                or max(asset['bbox'][k] / slot[k] for k in (2, 3)) <= 1.45
            ):
                continue
            x, y, w, h = map(round, asset['bbox'])
            sx, sy, sw, sh = map(round, slot)
            left, top = max(x, sx), max(y, sy)
            right, bottom = min(x + w, sx + sw), min(y + h, sy + sh)
            if min(right - left, bottom - top) < 14:
                continue
            path = out_root / asset['path']
            with Image.open(path) as im:
                trimmed = np.array(im.convert('RGBA').crop((left - x, top - y, right - x, bottom - y)))
            if (
                np.count_nonzero(trimmed[..., 3] >= 128) < 0.35 * np.count_nonzero(trimmed[..., 3] > 0)
                or not trimmed[..., 3].any()
            ):
                continue
            rgba, box = _pad_transparent(trimmed, (left, top, right - left, bottom - top), (w_img, h_img), pad_px=2)
            Image.fromarray(rgba).save(path)
            asset.update(bbox=list(box), raw_bbox=list(box), sha256=digest(path))
        for icon in work_bp.visual_assets:
            if icon.id in actual:
                icon.bbox = list(actual[icon.id]['bbox'])
                source_bboxes[icon.id] = list(icon.bbox)
        return [list(a['bbox']) for a in actual.values()] + [
            list(s.bbox) for s in vector_shapes if s.id.startswith('svec-')
        ]

    icons_finalized = False
    for va in ordered_vas:
        if va.asset_kind == 'photo' and not icons_finalized:
            extracted_icon_boxes = finalize_icon_boxes()
            icons_finalized = True
        ap = _resolve_asset_patch(va)
        re_mode = (ap.re_extract_mode or 'auto') if ap is not None else 'auto'
        if re_mode == 'drop':
            continue

        if va.id in ring_results or va.id in vec_results:
            hollow = va.id in ring_results
            box, rgba = emit_recovered(va.id, va.asset_kind, ring_results[va.id] if hollow else vec_results[va.id], hollow)
            if va.asset_kind == 'icon':
                extracted_icon_boxes.append(list(box))
            else:
                rx, ry, rw, rh = map(int, box)
                hero_fg_mask[ry:ry+rh, rx:rx+rw] |= rgba[..., 3] >= 96
            continue

        base_box = list(ap.bbox) if (ap is not None and ap.bbox is not None) else _resolve_seed_bbox(
            va.id, va.bbox, getattr(va, 'anchor_id', None), getattr(va, 'merge_anchor_ids', ()),
        )
        peer_slot = icon_slots.get(va.id)
        if peer_slot and ap is None and (base_box[2] > 1.45 * peer_slot[2] or base_box[3] > 1.45 * peer_slot[3]):
            base_box = list(peer_slot)
            source_bboxes[va.id] = list(base_box)
        if va.asset_kind == 'logo' and anchor_pack is not None and anchor_pack.theme.master_logo_bbox:
            if base_box[1] <= 0.18 * h_img and matching_logo_bounds(base_box, anchor_pack.theme.master_logo_bbox):
                base_box = _union_box(base_box, anchor_pack.theme.master_logo_bbox)

        if va.asset_kind == 'logo':
            exp_box = _expand_asset_bbox_outward_cc(
                source_rgb, source_lab, base_box,
                asset_kind='logo',
                text_excl=None,
                pad_px_override=(ap.pad_px if ap is not None else None),
            )
            va.bbox = exp_box
        elif va.asset_kind == 'icon':
            # Respect right-side sibling text limit and parent container inner mask so outward CC expansion never swallows walls/text
            seed = icon_seeds[va.id]
            sibling_limits, sibling_boxes = _sibling_icon_bounds(seed, (b for key, b in icon_seeds.items() if key != va.id))
            limits = dict(sibling_limits)
            for key, value in _icon_clearance(base_box, regular_text_boxes).items():
                choose = max if key in ('left_limit_x', 'top_limit_y') else min
                limits[key] = choose(limits.get(key, value), value)
            b_cx = base_box[0] + base_box[2] * 0.5
            b_cy = base_box[1] + base_box[3] * 0.5
            pid_va = work_parent_of.get(va.id)
            p_va_sh = icon_shapes.get(pid_va) if pid_va else None
            encl_va = [
                s
                for s in icon_blueprint.shapes
                if s.role != 'outer_group_frame'
                and s.bbox[0] - 6.0 <= b_cx <= s.bbox[0] + s.bbox[2] + 6.0
                and s.bbox[1] - 6.0 <= b_cy <= s.bbox[1] + s.bbox[3] + 6.0
            ]
            encl_va.sort(key=lambda s: s.bbox[2] * s.bbox[3])
            if p_va_sh is None:
                p_va_sh = encl_va[0] if encl_va else None
            elif (
                encl_va
                and encl_va[0].id != p_va_sh.id
                and encl_va[0].role in ('circle_badge', 'subcard', 'header_pill', 'banner', 'section_tag')
                and (encl_va[0].bbox[2] * encl_va[0].bbox[3]) < 0.55 * (p_va_sh.bbox[2] * p_va_sh.bbox[3])
            ):
                p_va_sh = encl_va[0]

            is_dd_right = va.id.startswith('va_dd_') or (
                p_va_sh is not None
                and p_va_sh.role == 'dropdown_box'
                and b_cx >= p_va_sh.bbox[0] + p_va_sh.bbox[2] * 0.65
            )
            if is_dd_right and ap is None:
                va.bbox = _clip_box(base_box, w_img, h_img)
            else:
                sib_r_lim: float | None = None
                cont_rim_excl: np.ndarray | None = None
                if pid_va or p_va_sh is not None:
                    r_sibs = [
                        ln.clean_bbox[0] - 2.0
                        for ln in cleaned_ocr
                        if not ln.suspect_icon_ocr and ln.id not in icon_print
                        and ln.clean_bbox[0] >= base_box[0] + base_box[2] * 0.65
                        and abs((ln.clean_bbox[1] + ln.clean_bbox[3] * 0.5) - b_cy) <= max(28.0, base_box[3])
                    ]
                    if r_sibs:
                        sib_r_lim = min(r_sibs)
                if p_va_sh is not None and p_va_sh.role != 'outer_group_frame':
                    p_ln = work_styles.get(p_va_sh.id, {}).get('line') or {}
                    has_p_border = (
                        p_va_sh.geometry == 'ellipse'
                        or p_va_sh.role in ('dropdown_box', 'header_pill', 'banner', 'circle_badge')
                        or _is_vivid_or_dark_stroke(p_ln, p_va_sh)
                    )
                    if has_p_border:
                        cr_p = work_styles.get(p_va_sh.id, {}).get('corner_radius_px')
                        if p_va_sh.bbox[3] <= 64.0:
                            cr_p = max(float(cr_p or 0.0), min(p_va_sh.bbox[2], p_va_sh.bbox[3]) * 0.5)
                        elif cr_p is None and p_va_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                            cr_p = min(p_va_sh.bbox[2], p_va_sh.bbox[3]) * 0.5
                        cont_rim_excl = ~_container_inner_mask(p_va_sh, 0, 0, w_img, h_img, inset_px=4, corner_radius_px=cr_p)
                pad_ovr = ap.pad_px if ap is not None else (24.0 if re_mode in ('padded_cc', 'reextract_padded') else None)
                if sib_r_lim is not None:
                    limits['right_limit_x'] = min(limits.get('right_limit_x', sib_r_lim), sib_r_lim)
                exp_box = _expand_asset_bbox_outward_cc(
                    source_rgb,
                    source_lab,
                    base_box,
                    asset_kind='icon',
                    text_excl=text_excl,
                    container_excl=cont_rim_excl,
                    pad_px_override=pad_ovr,
                    **limits,
                )
                if (
                    peer_slot
                    and ap is None
                    and (exp_box[2] > 1.45 * peer_slot[2] or exp_box[3] > 1.45 * peer_slot[3])
                ):
                    exp_box = list(peer_slot)
                va.bbox = exp_box
        elif ap is not None and ap.bbox is not None:
            va.bbox = _clip_box(base_box, w_img, h_img)

        x0 = max(0, int(round(va.bbox[0])))
        y0 = max(0, int(round(va.bbox[1])))
        x1 = min(w_img, int(round(va.bbox[0] + va.bbox[2])))
        y1 = min(h_img, int(round(va.bbox[1] + va.bbox[3])))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        bw, bh = x1 - x0, y1 - y0
        crop = source_rgb[y0:y1, x0:x1].copy()
        png_path = save_dir / f'{va.id}.png'
        rel_asset_path = f'{rel_prefix}{png_path.name}'
        # A previous accepted SVG must not accompany a newly rejected bitmap.
        png_path.with_suffix('.svg').unlink(missing_ok=True)

        if va.asset_kind == 'embedded_ui':
            rgba = _extract_embedded_ui(crop)
            Image.fromarray(rgba).save(png_path)
            extracted_assets.append({
                'id': va.id,
                'asset_kind': 'embedded_ui',
                'bbox': [float(x0), float(y0), float(bw), float(bh)],
                'path': rel_asset_path,
                'sha256': digest(png_path),
                'purpose': 'module',
                'raw_cut_edge_px': 0,
                'description': 'Whole embedded software/phone UI mockup',
            })

        elif va.asset_kind == 'photo':
            merged_erase_ids = list(dict.fromkeys([*(va.overlay_erase_ids or []), *((ap.overlay_erase_ids if ap else []) or [])]))
            merged_keep_boxes = [*(va.intrinsic_keep_bboxes or []), *((ap.intrinsic_keep_bboxes if ap else []) or [])]
            has_hosted_ui = any(
                s.role in ('subcard', 'header_pill', 'banner', 'section_tag')
                and _inter_area_box(s.bbox, [x0, y0, bw, bh]) >= 0.75 * max(1.0, s.bbox[2] * s.bbox[3])
                and (s.bbox[2] * s.bbox[3]) < 0.45 * float(bw * bh)
                for s in work_bp.shapes
            )
            should_clean_photo = bool(va.clean_overlay_text or merged_erase_ids or has_hosted_ui or re_mode == 'clean_photo')
            photo_bp = work_bp
            photo_ocr = cleaned_ocr
            if should_clean_photo and text_free_surface is not None and (text_free_surface.settled_ids or bool(text_free_surface.settled_mask.any())):
                allowed_scrub_regions = np.zeros((bh, bw), bool)
                scrub_boxes = {}
                for text in work_bp.text_blocks:
                    if text.id in text_free_surface.settled_ids and not text.intrinsic:
                        box = _union_box(text.bbox, source_bboxes.get(text.id))
                        for line in cleaned_ocr:
                            if line.id in text.ocr_ids:
                                for field in ('bbox', 'raw_bbox', 'clean_bbox'):
                                    box = _union_box(box, getattr(line, field, None))
                        scrub_boxes[text.id] = box
                        tx, ty, tw, th = box
                        pad = max(8, round(.24 * th))
                        allowed_scrub_regions[max(0, math.floor(ty)-pad-y0):max(0, math.ceil(ty+th)+pad-y0), max(0, math.floor(tx)-pad-x0):max(0, math.ceil(tx+tw)+pad-x0)] = True
                for logo in work_bp.visual_assets:
                    if logo.asset_kind == 'logo' and logo.id in text_free_surface.settled_ids and logo.id in merged_erase_ids:
                        box = expand_logo_bbox_cc(source_rgb, logo.bbox)
                        scrub_boxes[logo.id] = box
                        tx, ty, tw, th = box
                        allowed_scrub_regions[max(0, math.floor(ty)-10-y0):max(0, math.ceil(ty+th)+10-y0), max(0, math.floor(tx)-10-x0):max(0, math.ceil(tx+tw)+10-x0)] = True
                applied_settled = text_free_surface.settled_mask[y0:y1, x0:x1] & allowed_scrub_regions
                for kx, ky, kw, kh in merged_keep_boxes:
                    applied_settled[max(0, math.floor(ky)-y0):max(0, math.ceil(ky+kh)-y0), max(0, math.floor(kx)-x0):max(0, math.ceil(kx+kw)-x0)] = False
                crop[applied_settled] = text_free_surface.plate_rgb[y0:y1, x0:x1][applied_settled]

                def applied_covers(box):
                    tx, ty, tw, th = box
                    region = applied_settled[max(0, math.floor(ty)-y0):max(0, math.ceil(ty+th)-y0), max(0, math.floor(tx)-x0):max(0, math.ceil(tx+tw)-x0)]
                    return bool(region.size and region.mean() >= .90)

                removed_ids = {ident for ident, box in scrub_boxes.items() if applied_covers(box)}
                photo_bp = work_bp.model_copy(deep=True)
                photo_bp.text_blocks = [t for t in photo_bp.text_blocks if t.id not in removed_ids]
                merged_erase_ids = [ident for ident in merged_erase_ids if ident not in removed_ids]
                photo_ocr = [line for line in cleaned_ocr if not applied_covers(line.clean_bbox)]
                should_clean_photo = bool(merged_erase_ids or has_hosted_ui
                    or any(_inter_area_box(box, [x0, y0, bw, bh]) >= .35 * max(1.0, box[2] * box[3]) and box[2] * box[3] < .48 * bw * bh for box in extracted_icon_boxes)
                    or any((getattr(shape, 'host_id', None) == va.id or host_of.get(shape.id) == va.id or shape.role in ('subcard', 'header_pill', 'banner', 'section_tag', 'circle_badge', 'dropdown_box')) and shape.bbox[2] * shape.bbox[3] < .48 * bw * bh and _inter_area_box(shape.bbox, [x0, y0, bw, bh]) >= .25 * max(1.0, shape.bbox[2] * shape.bbox[3]) for shape in photo_bp.shapes)
                    or any(not item.intrinsic and _inter_area_box(item.bbox, [x0, y0, bw, bh]) > 0 for item in photo_bp.text_blocks)
                    or any(not line.intrinsic_hint and _inter_area_box(line.clean_bbox, [x0, y0, bw, bh]) > 0 for line in photo_ocr))
            if should_clean_photo:
                crop = _clean_photo_overlays(
                    crop,
                    [x0, y0, bw, bh],
                    photo_bp,
                    photo_id=va.id,
                    overlay_erase_ids=merged_erase_ids,
                    intrinsic_keep_bboxes=merged_keep_boxes,
                    cleaned_ocr_lines=photo_ocr,
                    source_bboxes=source_bboxes,
                    host_of=host_of,
                    extra_icon_boxes=extracted_icon_boxes,
                    lama_client=lama_client,
                    clean_blueprint_icons=False,
                    clean_all_overlays=bool(va.clean_overlay_text or re_mode == 'clean_photo' or has_hosted_ui),
                )
            if va.photo_clip in ('parallelogram_right', 'parallelogram_left'):
                slant = _measure_parallelogram_slant(crop, right_slant=(va.photo_clip == 'parallelogram_right'))
                alpha = _parallelogram_alpha(bw, bh, slant, right_slant=(va.photo_clip == 'parallelogram_right'))
                Image.fromarray(np.dstack([crop, alpha])).save(png_path)
                extracted_assets.append({
                    'id': va.id,
                    'asset_kind': 'photo',
                    'bbox': [float(x0), float(y0), float(bw), float(bh)],
                    'path': rel_asset_path,
                    'sha256': digest(png_path),
                    'purpose': 'module',
                    'raw_cut_edge_px': 0,
                    'description': 'Slanted scenic photo with clean edges',
                })
            else:
                Image.fromarray(crop).save(png_path)
                clip = va.photo_clip if va.photo_clip in ('rect', 'roundRect', 'ellipse') else 'roundRect'
                rad = va.corner_radius_px
                if clip == 'roundRect' and rad is None:
                    rad = round(min(18.0, min(bw, bh) * 0.12), 1)
                extracted_assets.append({
                    'id': va.id,
                    'asset_kind': 'photo',
                    'bbox': [float(x0), float(y0), float(bw), float(bh)],
                    'path': rel_asset_path,
                    'sha256': digest(png_path),
                    'purpose': 'module',
                    'clip_geometry': clip,
                    **({'corner_radius_px': rad} if rad is not None else {}),
                    'raw_cut_edge_px': 0,
                    'description': 'Clean framed photo asset',
                })

        elif va.asset_kind == 'hero_cutout':
            hero_alpha: np.ndarray
            from .layerd_surface import extract_verified_layerd_rgba
            layerd_hero = None
            if re_mode in (None, '', 'auto'):
                layerd_hero = extract_verified_layerd_rgba(
                    source_rgb, [x0, y0, bw, bh],
                    stack=text_free_surface.stack if text_free_surface else None,
                    layer_dir=layer_dir, backing_rgb=bg_clean_rgb,
                    text_excl_mask=text_excl, asset_kind='hero_cutout',
                )
            if layerd_hero is not None:
                hero_alpha = _filter_hero_primary_subject(layerd_hero[0][..., 3])
            elif matting_mod is not None:
                alpha = matting_mod.predict_alpha(crop)
                if alpha.shape != (bh, bw):
                    alpha = cv2.resize(alpha, (bw, bh), interpolation=cv2.INTER_LINEAR)
                alpha_f = alpha.astype(np.float32)
                if float(alpha_f.max()) <= 1.5:
                    alpha_f = alpha_f * 255.0
                alpha_u8 = np.clip(np.rint(alpha_f), 0, 255).astype(np.uint8)
                alpha_u8 = _filter_hero_primary_subject(alpha_u8)
                if float((alpha_u8 >= 32).mean()) >= 0.02:
                    hero_alpha = alpha_u8
                else:
                    rgba_h, _ = _unmix_fg_planar(crop, tight_crop=False)
                    hero_alpha = _filter_hero_primary_subject(rgba_h[..., 3])
            else:
                rgba_h, _ = _unmix_fg_planar(crop, tight_crop=False)
                hero_alpha = _filter_hero_primary_subject(rgba_h[..., 3])

            panel_mask = np.zeros((bh, bw), dtype=bool)
            for p_sh in work_bp.shapes:
                p_st = work_styles.get(p_sh.id, {})
                is_panel_role = p_sh.role in ('card', 'subcard', 'banner', 'header_pill') and getattr(p_sh, 'fill_mode', 'solid') != 'none'
                is_solid_outer = (
                    p_sh.role == 'outer_group_frame'
                    and p_st.get('fill', 'none') != 'none'
                    and float(p_st.get('fill_opacity', 1.0)) >= 0.45
                    and p_sh.bbox[3] <= bh * 0.48
                )
                if (
                    (is_panel_role or is_solid_outer)
                    and p_sh.bbox[1] >= y0 + bh * 0.48
                    and p_sh.bbox[2] >= bw * 0.30
                ):
                    px0_p = p_sh.bbox[0] - float(x0) - 5.0
                    py0_p = p_sh.bbox[1] - float(y0) - 5.0
                    px1_p = p_sh.bbox[0] - float(x0) + p_sh.bbox[2] + 5.0
                    py1_p = p_sh.bbox[1] - float(y0) + p_sh.bbox[3] + 5.0
                    if px1_p > 0.0 and py1_p > 0.0 and px0_p < bw and py0_p < bh:
                        pm_img = Image.new('L', (bw, bh), 0)
                        pdr = ImageDraw.Draw(pm_img)
                        if p_sh.geometry == 'ellipse':
                            pdr.ellipse([px0_p, py0_p, px1_p, py1_p], fill=255)
                        elif 'round' in (p_sh.geometry or '').lower():
                            prad = max(2.0, min(p_sh.bbox[2], p_sh.bbox[3]) * 0.14)
                            pdr.rounded_rectangle([px0_p, py0_p, px1_p, py1_p], radius=prad, fill=255)
                        else:
                            pdr.rectangle([px0_p, py0_p, px1_p, py1_p], fill=255)
                        panel_mask |= (np.array(pm_img, dtype=np.uint8) >= 128)
            if panel_mask.any():
                hero_alpha = np.where(panel_mask, 0, hero_alpha).astype(np.uint8)

            vis_y = np.nonzero(hero_alpha >= 12)[0]
            if len(vis_y) > 0:
                new_bh = max(4, min(bh, int(vis_y.max()) + 3))
                if new_bh < bh:
                    crop = crop[:new_bh, :]
                    hero_alpha = hero_alpha[:new_bh, :]
                    bh = new_bh
                    y1 = y0 + bh
            hero_fg_mask[y0:y1, x0:x1] |= (hero_alpha >= 96)
            hero_rgba, hero_box = _ensure_min_rgba_canvas(
                np.dstack([crop, hero_alpha]), (x0, y0, bw, bh), (w_img, h_img), min_side=14,
            )
            Image.fromarray(hero_rgba).save(png_path)
            extracted_assets.append({
                'id': va.id,
                'asset_kind': 'hero_cutout',
                'bbox': [float(value) for value in hero_box],
                'path': rel_asset_path,
                'sha256': digest(png_path),
                'purpose': 'module',
                'raw_cut_edge_px': 0,
                'description': 'Standalone subject illustration cutout',
            })

        elif va.asset_kind == 'logo':
            close_logo_holes = re_mode in ('solid_core_png', 'solid_composite_png') or bool(va.is_composite_widget)
            raw_logo_rgba, logo_raw_cut = _unmix_fg_solid_core(crop, close_enclosed_holes=close_logo_holes)
            if (raw_logo_rgba[..., 3] >= 16).any():
                padded_logo, (lx, ly, lw, lh) = _pad_transparent(raw_logo_rgba, (x0, y0, bw, bh), (w_img, h_img), pad_px=2)
            else:
                padded_logo = np.dstack([crop, np.full((bh, bw), 255, dtype=np.uint8)])
                lx, ly, lw, lh = x0, y0, bw, bh
            if (
                work_bp.background.mode == 'scenery_cleanplate'
                and not close_logo_holes
                and np.mean(raw_logo_rgba[..., 3] >= 12) > 0.60
            ):
                scenic = _scenic_logo_ink(source_rgb, (x0, y0, bw, bh))
                if scenic is not None:
                    padded_logo, (lx, ly, lw, lh) = scenic
            padded_logo, (lx, ly, lw, lh) = _ensure_min_rgba_canvas(padded_logo, (lx, ly, lw, lh), (w_img, h_img), min_side=14)
            cand_logo_bb = [float(lx), float(ly), float(lw), float(lh)]
            # Deduplicate adjacent brand logo specs that merged onto the same expanded bbox (`IoU >= 0.75`, e.g. P10 `a_logo_cm` + `a_logo_5g`)
            dup_logo_idx = next(
                (
                    idx_a for idx_a, prev_a in enumerate(extracted_assets)
                    if prev_a.get('asset_kind') == 'logo' and _iou_box(cand_logo_bb, prev_a['bbox']) >= 0.75
                ),
                None,
            )
            if dup_logo_idx is not None:
                prev_logo = extracted_assets[dup_logo_idx]
                prev_area = float(prev_logo['bbox'][2]) * float(prev_logo['bbox'][3])
                if float(lw * lh) > prev_area * 1.03:
                    Image.fromarray(padded_logo).save(png_path)
                    quality_by_id[va.id] = {'raw_cut_edge_px': int(logo_raw_cut)}
                    extracted_assets[dup_logo_idx] = {
                        'id': va.id,
                        'asset_kind': 'logo',
                        'bbox': cand_logo_bb,
                        'path': rel_asset_path,
                        'sha256': digest(png_path),
                        'purpose': 'module',
                        'raw_cut_edge_px': int(logo_raw_cut),
                        'description': 'Solid-core transparent brand logo',
                    }
                continue
            Image.fromarray(padded_logo).save(png_path)
            quality_by_id[va.id] = {'raw_cut_edge_px': int(logo_raw_cut)}
            extracted_assets.append({
                'id': va.id,
                'asset_kind': 'logo',
                'bbox': cand_logo_bb,
                'path': rel_asset_path,
                'sha256': digest(png_path),
                'purpose': 'module',
                'raw_cut_edge_px': int(logo_raw_cut),
                'description': 'Solid-core transparent brand logo',
            })

        else:  # icon & composite small widgets
            ic_cx = va.bbox[0] + va.bbox[2] * 0.5
            ic_cy = va.bbox[1] + va.bbox[3] * 0.5
            pid = work_parent_of.get(va.id)
            p_sh = icon_shapes.get(pid) if pid else None
            encl = [
                s
                for s in icon_blueprint.shapes
                if s.bbox[0] - 8.0 <= ic_cx <= s.bbox[0] + s.bbox[2] + 8.0
                and s.bbox[1] - 8.0 <= ic_cy <= s.bbox[1] + s.bbox[3] + 8.0
            ]
            encl.sort(key=lambda s: s.bbox[2] * s.bbox[3])
            if p_sh is None:
                p_sh = encl[0] if encl else None
            elif (
                encl
                and encl[0].id != p_sh.id
                and encl[0].role in ('circle_badge', 'subcard', 'header_pill', 'banner', 'section_tag')
                and (encl[0].bbox[2] * encl[0].bbox[3]) < 0.55 * (p_sh.bbox[2] * p_sh.bbox[3])
            ):
                p_sh = encl[0]

            # A layout snap can move a pad away from its glyph. Ground the
            # declared parent in its source pixels before falling back to containment.
            declared_pad = icon_shapes.get(va.parent_id)
            if declared_pad and declared_pad.role == 'subcard' and max(declared_pad.bbox[2:]) <= 140:
                pad_source = source_bboxes.get(declared_pad.id, declared_pad.bbox)
                if _inter_area_box(base_box, pad_source) >= 0.55 * base_box[2] * base_box[3]:
                    p_sh = declared_pad

            is_dd_chevron = va.id.startswith('va_dd_') or (
                p_sh is not None
                and p_sh.role == 'dropdown_box'
                and ic_cx >= p_sh.bbox[0] + p_sh.bbox[2] * 0.65
            )
            in_scenic_photo = (
                (p_sh is None or p_sh.role == 'outer_group_frame' or p_sh.role == 'card')
                and any(
                    _inter_area_box(va.bbox, pb) > 0.0
                    and (p_sh is None or p_sh.role == 'outer_group_frame' or (p_sh.bbox[2] * p_sh.bbox[3]) > 1.5 * (pb[2] * pb[3]))
                    for pb in photo_boxes
                )
            )
            is_standalone_childless_widget = (
                not is_dd_chevron
                and not in_scenic_photo
                and p_sh is not None
                and (
                    p_sh.role in ('circle_badge', 'arrow_tag')
                    or (
                        p_sh.role == 'subcard'
                        and max(p_sh.bbox[2], p_sh.bbox[3]) <= 142.0
                        and 0.68 <= (p_sh.bbox[2] / max(1.0, p_sh.bbox[3])) <= 1.45
                    )
                )
                and max(p_sh.bbox[2], p_sh.bbox[3]) <= 160.0
                and not _has_regular_child_text(p_sh.id, p_sh.bbox, has_icon_asset=True)
            )
            # Always attempt `_extract_icon_zero_clip` FIRST unless Stage 5 explicitly forced `solid_core_png` / `solid_composite_png`
            composite_pad = False
            pad_source = source_bboxes.get(p_sh.id, p_sh.bbox) if p_sh else None
            if (
                p_sh
                and p_sh.role == 'subcard'
                and max(p_sh.bbox[2:]) <= 140
                and (
                    va.parent_id == p_sh.id
                    or _inter_area_box(base_box, p_sh.bbox) >= 0.55 * base_box[2] * base_box[3]
                )
                and not _has_regular_child_text(p_sh.id, pad_source, has_icon_asset=True)
            ):
                composite_pad = any(_inter_area_box(pad_source, photo) > 0 for photo in photo_boxes)
                if not composite_pad and work_bp.background.mode == 'scenery_cleanplate':
                    bx, by, bw, bh = map(round, pad_source)
                    tile = source_rgb[by : by + bh, bx : bx + bw]
                    predicted = _render_actual_parent_backing((bx, by, bw, bh), source_rgb, work_bp, work_styles)
                    clear = ~text_excl[by : by + bh, bx : bx + bw].copy()
                    ix, iy, iw, ih = map(round, base_box)
                    clear[max(0, iy - by) : max(0, iy + ih - by), max(0, ix - bx) : max(0, ix + iw - bx)] = False
                    composite_pad = clear.any() and np.abs(tile.astype(float) - predicted)[clear].mean() > 2.2
            explicit_solid_patch = composite_pad or re_mode in ('solid_core_png', 'solid_composite_png')
            prefer_solid_hint = explicit_solid_patch or bool(va.is_composite_widget)

            ic_excl = text_excl.copy()
            iy_c = max(0, min(h_img - 1, int(round(ic_cy))))
            ix_c = max(0, min(w_img - 1, int(round(ic_cx))))
            if not hero_fg_mask[iy_c, ix_c]:
                ic_excl = ic_excl | hero_fg_mask
            for sx, sy, sw, sh in sibling_boxes:
                ic_excl[max(0, math.floor(sy)-2):math.ceil(sy+sh)+2,
                        max(0, math.floor(sx)-2):math.ceil(sx+sw)+2] = True
            for edge, limit in limits.items():
                v = round(limit)
                if edge == 'top_limit_y':
                    ic_excl[: max(0, v)] = True
                elif edge == 'bottom_limit_y':
                    ic_excl[max(0, v) :] = True
                elif edge == 'left_limit_x':
                    ic_excl[:, : max(0, v)] = True
                else:
                    ic_excl[:, max(0, v) :] = True
            if peer_slot and ap is None:
                px, py, pw, ph = peer_slot
                if any(base_box[k] > 1.2 * peer_slot[k] for k in (2, 3)) or np.allclose(base_box, peer_slot):
                    ic_excl[: max(0, round(py) - 2)] = True
                    ic_excl[max(0, round(py + ph) + 2) :] = True
                    ic_excl[:, : max(0, round(px) - 2)] = True
                    ic_excl[:, max(0, round(px + pw) + 2) :] = True

            extra_pad_arg = int(round(ap.pad_px)) if (ap is not None and ap.pad_px is not None) else (
                16 if re_mode in ('padded_cc', 'reextract_padded') else 0
            )
            res_ic = None
            if re_mode in (None, '', 'auto') and not explicit_solid_patch:
                from .layerd_surface import extract_verified_layerd_rgba
                b_icon = _render_actual_parent_backing((x0, y0, bw, bh), source_rgb, work_bp, work_styles, bg_clean_rgb=bg_clean_rgb)
                layerd_icon = extract_verified_layerd_rgba(
                    source_rgb, [x0, y0, bw, bh],
                    stack=text_free_surface.stack if text_free_surface else None,
                    layer_dir=layer_dir,
                    backing_rgb=np.clip(np.rint(b_icon), 0, 255).astype('uint8'),
                    text_excl_mask=ic_excl,
                )
                if layerd_icon is not None:
                    rgba_layer, box_layer = _pad_transparent(layerd_icon[0], (x0, y0, bw, bh), (w_img, h_img), pad_px=2)
                    res_ic = (rgba_layer, box_layer, 0)
            if res_ic is None and not explicit_solid_patch:
                res_ic = _extract_icon_zero_clip(
                    source_rgb,
                    source_lab,
                    va,
                    icon_blueprint,
                    work_parent_of,
                    icon_shapes,
                    work_styles,
                    ic_excl,
                    photo_boxes,
                    raw_discovered_dividers,
                    bg_clean_rgb=bg_clean_rgb,
                    extra_cc_pad=extra_pad_arg,
                    sibling_limits=sibling_limits,
                )
                if res_ic is not None:
                    if float((res_ic[0][..., 3] >= 32).mean()) < 0.03 or _is_displaced_icon_scrap(res_ic[1], base_box):
                        res_ic = None

            # Quantitative Reconstruction Error Gate (`evaluate_widget_reconstruction`)
            need_solid_fallback = explicit_solid_patch or (res_ic is None and not is_dd_chevron and not in_scenic_photo)
            gate_report: dict = {}

            if res_ic is not None and not explicit_solid_patch and not is_dd_chevron and not in_scenic_photo:
                rgba_cand, (fx_c, fy_c, fw_c, fh_c), raw_cut_c = res_ic
                if is_standalone_childless_widget and p_sh is not None and p_sh.role == 'circle_badge':
                    # Evaluate strictly inside central 0.78*R core of `p_sh` (excluding outer white ring & adjacent row-card overlap!)
                    p_src_b = _resolve_seed_bbox(p_sh.id, p_sh.bbox, getattr(p_sh, 'anchor_id', None), getattr(p_sh, 'merge_anchor_ids', ()))
                    ex0_g, ey0_g = max(0, int(round(p_src_b[0]))), max(0, int(round(p_src_b[1])))
                    ex1_g, ey1_g = min(w_img, int(round(p_src_b[0] + p_src_b[2]))), min(h_img, int(round(p_src_b[1] + p_src_b[3])))
                    ew_g, eh_g = max(4, ex1_g - ex0_g), max(4, ey1_g - ey0_g)
                    gy_s, gx_s = np.mgrid[ey0_g:ey0_g + eh_g, ex0_g:ex0_g + ew_g]
                    scx_p = p_sh.bbox[0] + p_sh.bbox[2] * 0.5
                    scy_p = p_sh.bbox[1] + p_sh.bbox[3] * 0.5
                    srad_p = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5 * 0.76
                    outside_core = np.hypot(gx_s - scx_p, gy_s - scy_p) > max(6.0, srad_p)
                    eval_excl_sph = ic_excl.copy()
                    eval_excl_sph[ey0_g:ey0_g + eh_g, ex0_g:ex0_g + ew_g] |= outside_core

                    b_outer = _render_actual_parent_backing(
                        (ex0_g, ey0_g, ew_g, eh_g), source_rgb, work_bp, work_styles,
                        bg_clean_rgb=bg_clean_rgb, exclude_shape_ids={p_sh.id},
                    )
                    comp_with_badge = _rasterize_shape_layer_onto(b_outer, (ex0_g, ey0_g, ew_g, eh_g), p_sh, work_styles.get(p_sh.id))
                    ix0_g, iy0_g = max(ex0_g, fx_c), max(ey0_g, fy_c)
                    ix1_g, iy1_g = min(ex0_g + ew_g, fx_c + fw_c), min(ey0_g + eh_g, fy_c + fh_c)
                    if ix1_g > ix0_g and iy1_g > iy0_g:
                        sub_ic = rgba_cand[iy0_g - fy_c:iy1_g - fy_c, ix0_g - fx_c:ix1_g - fx_c].astype(np.float32)
                        a_ic = sub_ic[..., 3:4] / 255.0
                        sl = comp_with_badge[iy0_g - ey0_g:iy1_g - ey0_g, ix0_g - ex0_g:ix1_g - ex0_g]
                        comp_with_badge[iy0_g - ey0_g:iy1_g - ey0_g, ix0_g - ex0_g:ix1_g - ex0_g] = sub_ic[..., :3] * a_ic + sl * (1.0 - a_ic)
                    gate_report = evaluate_widget_reconstruction(
                        comp_with_badge,
                        [ex0_g, ey0_g, ew_g, eh_g],
                        [ex0_g, ey0_g, ew_g, eh_g],
                        source_rgb,
                        b_outer,
                        text_ink_mask=eval_excl_sph,
                        raw_cut_edge_px=raw_cut_c,
                    )
                    # Keep native sphere + crisp white icon when `raw_cut_c == 0`, unless sphere interior color is severely inverted/mismatched (`P03` white `FCFDFF` spheres)
                    if not gate_report['passed'] and not gate_report.get('empty_source'):
                        if raw_cut_c > 0 or gate_report['fg_recon_mae'] > 28.0 or gate_report['de2000_p90'] > 22.0:
                            need_solid_fallback = True
                else:
                    eval_excl = ic_excl
                    if p_sh is not None and p_sh.role != 'outer_group_frame':
                        cr_g = work_styles.get(p_sh.id, {}).get('corner_radius_px')
                        if cr_g is None and p_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                            cr_g = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5
                        p_in_g = _container_inner_mask(p_sh, 0, 0, w_img, h_img, inset_px=1, corner_radius_px=cr_g)
                        if p_in_g.any():
                            eval_excl = ic_excl | (~p_in_g)
                    eval_b = _union_box(va.bbox, [fx_c, fy_c, fw_c, fh_c])
                    ex0_g, ey0_g = max(0, int(round(eval_b[0]))), max(0, int(round(eval_b[1])))
                    ex1_g, ey1_g = min(w_img, int(round(eval_b[0] + eval_b[2]))), min(h_img, int(round(eval_b[1] + eval_b[3])))
                    ew_g, eh_g = max(4, ex1_g - ex0_g), max(4, ey1_g - ey0_g)
                    b_parent = _render_actual_parent_backing(
                        (ex0_g, ey0_g, ew_g, eh_g), source_rgb, work_bp, work_styles,
                        bg_clean_rgb=bg_clean_rgb,
                    )
                    gate_report = evaluate_widget_reconstruction(
                        rgba_cand,
                        [fx_c, fy_c, fw_c, fh_c],
                        [ex0_g, ey0_g, ew_g, eh_g],
                        source_rgb,
                        b_parent,
                        text_ink_mask=eval_excl,
                        raw_cut_edge_px=raw_cut_c,
                    )
                    if not gate_report.get('passed', True) and not gate_report.get('empty_source') and (
                        prefer_solid_hint or raw_cut_c > 0 or gate_report.get('fg_recon_mae', 0.0) > 20.0
                    ):
                        need_solid_fallback = True

            if need_solid_fallback and not is_dd_chevron:
                # 1. Whole childless badge fallback (`P03` spheres / `cb_bad` fallback)
                if composite_pad or (
                    is_standalone_childless_widget
                    and p_sh is not None
                    and (p_sh.role == 'circle_badge' or p_sh.id in shape_recon_suspect or explicit_solid_patch)
                ):
                    p_src_b = _resolve_seed_bbox(p_sh.id, p_sh.bbox, getattr(p_sh, 'anchor_id', None), getattr(p_sh, 'merge_anchor_ids', ()))
                    if composite_pad:
                        p_src_b = list(source_bboxes.get(p_sh.id, p_sh.bbox))
                    sc_fb = extract_solid_core_widget_png(
                        source_rgb,
                        p_src_b,
                        work_bp,
                        work_styles,
                        bg_clean_rgb=bg_clean_rgb,
                        exclude_shape_ids={p_sh.id},
                        text_excl=text_excl if composite_pad else ic_excl,
                        bounds_clip_box=p_src_b if composite_pad else None,
                        badge_corner_radius=(
                            work_styles.get(p_sh.id, {}).get('corner_radius_px', 0) if composite_pad else None
                        ),
                        is_circle_badge=(p_sh.role == 'circle_badge'),
                    )
                    if sc_fb is not None:
                        rgba_fb, (fx, fy, fw, fh), sc_meta = sc_fb
                        rgba_fb, (fx, fy, fw, fh) = _ensure_min_rgba_canvas(rgba_fb, (fx, fy, fw, fh), (w_img, h_img), min_side=14)
                        Image.fromarray(rgba_fb).save(png_path)
                        if p_sh.id not in suppressed_shape_ids:
                            suppressed_shape_ids.append(p_sh.id)
                        handled_shape_widgets.add(p_sh.id)
                        _suppress_icon_duplicate_texts([float(fx), float(fy), float(fw), float(fh)], va.id)
                        extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
                        quality_by_id[va.id] = {**gate_report, **sc_meta, 'mode': 'solid_badge_fallback'}
                        extracted_assets.append(
                            {
                                'id': va.id,
                                'asset_kind': 'icon',
                                'bbox': [float(fx), float(fy), float(fw), float(fh)],
                                'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                                'path': rel_asset_path,
                                'sha256': digest(png_path),
                                'purpose': 'module',
                                'raw_cut_edge_px': int(sc_meta.get('raw_cut_edge_px', 0)),
                                'is_composite_widget': True,
                                'description': (
                                    'Composite badge with glyph'
                                    if composite_pad
                                    else 'Solid circle_badge fallback icon'
                                ),
                            }
                        )
                        continue

                # 2. Composite icon sub-widget fallback inside text-bearing pill/card (keeps pill & text 100% native, masking parent walls!)
                clip_bounds = p_sh.bbox if (p_sh is not None and p_sh.role in ('header_pill', 'banner', 'subcard', 'dropdown_box')) else None
                cont_in_sub: np.ndarray | None = None
                if p_sh is not None and p_sh.role != 'outer_group_frame':
                    cr_s = work_styles.get(p_sh.id, {}).get('corner_radius_px')
                    if cr_s is None and p_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                        cr_s = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5
                    cont_in_sub = _container_inner_mask(p_sh, 0, 0, w_img, h_img, inset_px=1, corner_radius_px=cr_s)
                if clip_bounds is not None and p_sh is not None:
                    r_txts = [
                        t.bbox[0] - 2.0 for t in work_bp.text_blocks
                        if work_parent_of.get(t.id) == p_sh.id and t.bbox[0] >= va.bbox[0] + va.bbox[2] * 0.70
                    ]
                    if r_txts:
                        clip_bounds = [clip_bounds[0], clip_bounds[1], max(12.0, min(r_txts) - clip_bounds[0]), clip_bounds[3]]
                if sibling_limits:
                    sx, sy, sw, sh = clip_bounds or [0, 0, w_img, h_img]
                    left = max(sx, sibling_limits.get('left_limit_x', 0))
                    top = max(sy, sibling_limits.get('top_limit_y', 0))
                    right = min(sx + sw, sibling_limits.get('right_limit_x', w_img))
                    bottom = min(sy + sh, sibling_limits.get('bottom_limit_y', h_img))
                    clip_bounds = [left, top, right - left, bottom - top]
                sc_sub = extract_solid_core_widget_png(
                    source_rgb,
                    va.bbox,
                    work_bp,
                    work_styles,
                    bg_clean_rgb=bg_clean_rgb,
                    text_excl=ic_excl,
                    container_inner_mask=cont_in_sub,
                    bounds_clip_box=clip_bounds,
                )
                if sc_sub is not None and int(sc_sub[2].get('raw_cut_edge_px', 0)) <= 4:
                    sc_rgba, (sx_f, sy_f, sw_f, sh_f), sc_meta = sc_sub
                    sc_rgba, (sx_f, sy_f, sw_f, sh_f) = _ensure_min_rgba_canvas(sc_rgba, (sx_f, sy_f, sw_f, sh_f), (w_img, h_img), min_side=14)
                    accept_sc = ((res_ic is None) or explicit_solid_patch or prefer_solid_hint or int(sc_meta.get('raw_cut_edge_px', 0)) < (raw_cut_c if res_ic else 999)) and not _is_displaced_icon_scrap((sx_f, sy_f, sw_f, sh_f), base_box)
                    if accept_sc:
                        Image.fromarray(sc_rgba).save(png_path)
                        _suppress_icon_duplicate_texts([float(sx_f), float(sy_f), float(sw_f), float(sh_f)], va.id)
                        extracted_icon_boxes.append([float(sx_f), float(sy_f), float(sw_f), float(sh_f)])
                        quality_by_id[va.id] = {**gate_report, **sc_meta, 'mode': 'solid_core_subwidget'}
                        extracted_assets.append({
                            'id': va.id,
                            'asset_kind': 'icon',
                            'bbox': [float(sx_f), float(sy_f), float(sw_f), float(sh_f)],
                            'raw_bbox': [float(sx_f), float(sy_f), float(sw_f), float(sh_f)],
                            'path': rel_asset_path,
                            'sha256': digest(png_path),
                            'purpose': 'module',
                            'raw_cut_edge_px': int(sc_meta.get('raw_cut_edge_px', 0)),
                            'description': 'Solid-core composite widget icon',
                        })
                        continue

                # 3. Circular textured thumbnail / photo-icon fallback inside card (`P08 a_p1i..p4i`)
                if res_ic is None and bw >= 28 and bh >= 28 and 0.65 <= (bw / max(1.0, float(bh))) <= 1.55:
                    thumb_std = float(crop.astype(np.float32).std())
                    if thumb_std >= 16.0:
                        sc_thumb = extract_solid_core_widget_png(
                            source_rgb,
                            va.bbox,
                            work_bp,
                            work_styles,
                            bg_clean_rgb=bg_clean_rgb,
                            text_excl=ic_excl,
                            is_circle_badge=(abs(bw - bh) <= 0.25 * max(bw, bh)),
                        )
                        if sc_thumb is not None:
                            t_rgba, (tx_f, ty_f, tw_f, th_f), t_meta = sc_thumb
                            t_rgba, (tx_f, ty_f, tw_f, th_f) = _ensure_min_rgba_canvas(t_rgba, (tx_f, ty_f, tw_f, th_f), (w_img, h_img), min_side=14)
                            Image.fromarray(t_rgba).save(png_path)
                            extracted_icon_boxes.append([float(tx_f), float(ty_f), float(tw_f), float(th_f)])
                            quality_by_id[va.id] = {**gate_report, **t_meta, 'mode': 'solid_thumb_fallback'}
                            extracted_assets.append({
                                'id': va.id,
                                'asset_kind': 'icon',
                                'bbox': [float(tx_f), float(ty_f), float(tw_f), float(th_f)],
                                'raw_bbox': [float(tx_f), float(ty_f), float(tw_f), float(th_f)],
                                'path': rel_asset_path,
                                'sha256': digest(png_path),
                                'purpose': 'module',
                                'raw_cut_edge_px': int(t_meta.get('raw_cut_edge_px', 0)),
                                'description': 'Solid circular thumbnail icon',
                            })
                            continue

            if res_ic is None:
                if va.id.startswith('va_dd_'):
                    scale = 4
                    cw_d, ch_d = 16, 12
                    hi = Image.new('RGBA', (cw_d * scale, ch_d * scale), (0, 0, 0, 0))
                    ddr = ImageDraw.Draw(hi)
                    pts = [(3 * scale, 3 * scale), (8 * scale, 8 * scale), (13 * scale, 3 * scale)]
                    ddr.line(pts, fill=(31, 41, 55, 255), width=2 * scale, joint='curve')
                    lo = hi.resize((cw_d, ch_d), Image.Resampling.LANCZOS)
                    sub_b = (int(round(va.bbox[0])), int(round(va.bbox[1])), cw_d, ch_d)
                    rgba_dd, (fx_d, fy_d, fw_d, fh_d) = _pad_transparent(np.array(lo, dtype=np.uint8), sub_b, (w_img, h_img), pad_px=2)
                    rgba_dd, (fx_d, fy_d, fw_d, fh_d) = _ensure_min_rgba_canvas(rgba_dd, (fx_d, fy_d, fw_d, fh_d), (w_img, h_img), min_side=14)
                    Image.fromarray(rgba_dd).save(png_path)
                    extracted_icon_boxes.append([float(fx_d), float(fy_d), float(fw_d), float(fh_d)])
                    extracted_assets.append({
                        'id': va.id,
                        'asset_kind': 'icon',
                        'bbox': [float(fx_d), float(fy_d), float(fw_d), float(fh_d)],
                        'raw_bbox': [float(fx_d), float(fy_d), float(fw_d), float(fh_d)],
                        'path': rel_asset_path,
                        'sha256': digest(png_path),
                        'purpose': 'module',
                        'raw_cut_edge_px': 0,
                        'description': 'Crisp synthesized dropdown chevron icon',
                    })
                continue

            rgba, (fx, fy, fw, fh), raw_cut_ic = res_ic
            rgba, (fx, fy, fw, fh) = _ensure_min_rgba_canvas(rgba, (fx, fy, fw, fh), (w_img, h_img), min_side=14)
            if float((rgba[..., 3] < 8).mean()) >= 0.935:
                continue
            _suppress_icon_duplicate_texts([float(fx), float(fy), float(fw), float(fh)], va.id)

            # Optional monochrome custom vectorization (`svec-*`) with strict contrast & `fg_recon_mae <= 5.5` gate
            allow_vec = re_mode not in ('disable_vectorize', 'solid_core_png', 'solid_composite_png')
            fg_frac = float((rgba[..., 3] >= 64).mean())
            if allow_vec and min(fw, fh) >= 24 and max(fw, fh) <= 135 and fg_frac >= 0.30 and raw_cut_ic == 0:
                b_vec = _render_actual_parent_backing(
                    (fx, fy, fw, fh), source_rgb, work_bp, work_styles, bg_clean_rgb=bg_clean_rgb,
                )
                bg_tile = np.clip(np.rint(b_vec), 0, 255).astype(np.uint8)
                vec = try_vectorize_monochrome_icon(
                    rgba,
                    source_rgb[fy:fy + fh, fx:fx + fw],
                    bg_tile,
                    [float(fx), float(fy), float(fw), float(fh)],
                    shape_id=f'svec-{va.id}',
                    z=1,
                )
                if vec is not None:
                    vector_shapes.append(vec)
                    extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
                    quality_by_id[va.id] = {**gate_report, 'mode': 'vector_icon', 'raw_cut_edge_px': 0}
                    extracted_assets.append({
                        'id': va.id,
                        'asset_kind': 'vector_icon',
                        'bbox': [float(fx), float(fy), float(fw), float(fh)],
                        'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                        'raw_cut_edge_px': 0,
                        'shape': vec,
                    })
                    continue

            Image.fromarray(rgba).save(png_path)
            extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
            quality_by_id[va.id] = {**gate_report, 'mode': 'rgba_icon', 'raw_cut_edge_px': int(raw_cut_ic)}
            extracted_assets.append({
                'id': va.id,
                'asset_kind': 'icon',
                'bbox': [float(fx), float(fy), float(fw), float(fh)],
                'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                'path': rel_asset_path,
                'sha256': digest(png_path),
                'purpose': 'module',
                'raw_cut_edge_px': int(raw_cut_ic),
                'description': 'Color-unmixed transparent icon',
            })

    # Evaluate standalone childless `<=160px` suspect shapes / patched shapes that lacked a VisualAssetSpec child
    shapes_with_assets: set[str] = set()
    for a in work_bp.visual_assets:
        p_aid = work_parent_of.get(a.id)
        if p_aid:
            shapes_with_assets.add(p_aid)
        acx, acy = a.bbox[0] + a.bbox[2] * 0.5, a.bbox[1] + a.bbox[3] * 0.5
        for s_chk in work_bp.shapes:
            if s_chk.bbox[0] - 6.0 <= acx <= s_chk.bbox[0] + s_chk.bbox[2] + 6.0 and s_chk.bbox[1] - 6.0 <= acy <= s_chk.bbox[1] + s_chk.bbox[3] + 6.0:
                shapes_with_assets.add(s_chk.id)

    for sh in work_bp.shapes:
        if sh.id in shells or sh.id in handled_shape_widgets or sh.id in suppressed_shape_ids:
            continue
        sh_patch = patch_by_id.get(sh.id)
        if sh_patch is not None and sh_patch.re_extract_mode == 'drop':
            suppressed_shape_ids.append(sh.id)
            continue
        is_patched_solid = sh_patch is not None and sh_patch.re_extract_mode in ('solid_core_png', 'solid_composite_png')
        if not is_patched_solid:
            if sh.id in shapes_with_assets:
                continue
            if sh.role not in ('circle_badge', 'subcard', 'arrow_tag') or max(sh.bbox[2], sh.bbox[3]) > 160.0:
                continue
            if sh.role == 'subcard' and not (0.68 <= (sh.bbox[2] / max(1.0, sh.bbox[3])) <= 1.45):
                continue
            if _has_regular_child_text(sh.id, sh.bbox):
                continue
            if sh.id not in shape_recon_suspect and sh.role != 'circle_badge':
                continue

        sh_seed = list(sh_patch.bbox) if (sh_patch is not None and sh_patch.bbox is not None) else _resolve_seed_bbox(
            sh.id, sh.bbox, getattr(sh, 'anchor_id', None), getattr(sh, 'merge_anchor_ids', ()),
        )
        sx0_s, sy0_s = max(0, int(round(sh_seed[0]))), max(0, int(round(sh_seed[1])))
        sx1_s, sy1_s = min(w_img, int(round(sh_seed[0] + sh_seed[2]))), min(h_img, int(round(sh_seed[1] + sh_seed[3])))
        sw_s, sh_s = sx1_s - sx0_s, sy1_s - sy0_s
        if sw_s < 12 or sh_s < 12:
            continue

        if not is_patched_solid and sh.id not in shape_recon_suspect:
            gy_sh, gx_sh = np.mgrid[sy0_s:sy0_s + sh_s, sx0_s:sx0_s + sw_s]
            scx_s = sh.bbox[0] + sh.bbox[2] * 0.5
            scy_s = sh.bbox[1] + sh.bbox[3] * 0.5
            srad_s = min(sh.bbox[2], sh.bbox[3]) * 0.5 * 0.74
            eval_excl_s = text_excl.copy()
            eval_excl_s[sy0_s:sy0_s + sh_s, sx0_s:sx0_s + sw_s] |= (np.hypot(gx_sh - scx_s, gy_sh - scy_s) > max(5.0, srad_s))
            b_out_s = _render_actual_parent_backing(
                (sx0_s, sy0_s, sw_s, sh_s), source_rgb, work_bp, work_styles,
                bg_clean_rgb=bg_clean_rgb, exclude_shape_ids={sh.id},
            )
            r_sh_s = _rasterize_shape_layer_onto(b_out_s, (sx0_s, sy0_s, sw_s, sh_s), sh, work_styles.get(sh.id))
            g_sh = evaluate_widget_reconstruction(
                r_sh_s, [sx0_s, sy0_s, sw_s, sh_s], [sx0_s, sy0_s, sw_s, sh_s],
                source_rgb, b_out_s, text_ink_mask=eval_excl_s,
            )
            if g_sh['passed'] or g_sh.get('empty_source') or (g_sh['fg_recon_mae'] <= 18.0 and g_sh['de2000_p90'] <= 14.0):
                continue

        sc_sh = extract_solid_core_widget_png(
            source_rgb,
            sh_seed,
            work_bp,
            work_styles,
            bg_clean_rgb=bg_clean_rgb,
            exclude_shape_ids={sh.id},
            text_excl=text_excl,
            is_circle_badge=(sh.role == 'circle_badge'),
        )
        if sc_sh is not None:
            rgba_s, (fx_s, fy_s, fw_s, fh_s), sc_m = sc_sh
            aid_s = f'va_solid_{sh.id}'
            png_s = save_dir / f'{aid_s}.png'
            Image.fromarray(rgba_s).save(png_s)
            suppressed_shape_ids.append(sh.id)
            _suppress_icon_duplicate_texts([float(fx_s), float(fy_s), float(fw_s), float(fh_s)], aid_s)
            quality_by_id[aid_s] = {**sc_m, 'mode': 'standalone_shape_solid_fallback', 'replaced_shape_id': sh.id}
            extracted_assets.append({
                'id': aid_s,
                'asset_kind': 'icon',
                'bbox': [float(fx_s), float(fy_s), float(fw_s), float(fh_s)],
                'raw_bbox': [float(fx_s), float(fy_s), float(fw_s), float(fh_s)],
                'parent_id': work_parent_of.get(sh.id),
                'path': f'{rel_prefix}{png_s.name}',
                'sha256': digest(png_s),
                'purpose': 'module',
                'raw_cut_edge_px': int(sc_m.get('raw_cut_edge_px', 0)),
                'description': f'Solid-core fallback widget for {sh.id}',
            })

    # Build deduplicated `NativeShapeSpec` objects for `AssetBundle.discovered_dividers`
    divider_specs: list[NativeShapeSpec] = []
    if raw_discovered_dividers:
        existing_ids = {s.id for s in work_bp.shapes}
        existing_divs = [s for s in work_bp.shapes if s.role == 'divider_line']
        for dbox, d_pid in raw_discovered_dividers:
            if any(abs(ed.bbox[0] - dbox[0]) <= 24.0 and abs(ed.bbox[1] - dbox[1]) <= 24.0 for ed in [*existing_divs, *divider_specs]):
                continue
            did = f'sh_div_{len(existing_ids) + len(divider_specs) + 1}'
            while did in existing_ids:
                did += '_d'
            existing_ids.add(did)
            divider_specs.append(NativeShapeSpec(
                id=did,
                role='divider_line',
                geometry='line',
                bbox=[round(float(v), 2) for v in dbox[:4]],
                parent_id=d_pid,
                fill_mode='none',
                stroke_color='FFFFFF',
                stroke_width_pt=1.5,
            ))

    # CC extraction can grow an initially correct seed into a neighbouring panel.
    # Compare the actual alpha extents against the other instances before publishing.
    if not icons_finalized:
        finalize_icon_boxes()
    initial_shells = set(shells)
    for shape in work_bp.shapes:
        aid = 'shell_' + shape.id
        if aid in vec_results:
            emit_recovered(aid, 'icon', vec_results[aid], parent_id=work_parent_of.get(shape.id))
            suppressed_shape_ids.append(shape.id)
            shells.discard(shape.id)
    safe_assets = []
    for asset in extracted_assets:
        if not asset.get('path'):
            safe_assets.append(asset)
            continue
        file = out_root / asset['path']
        if file.suffix.lower() != '.png':
            safe_assets.append(asset)
            continue
        with Image.open(file) as image:
            rgba = np.array(image.convert('RGBA'))
        alpha = rgba[..., 3]
        if np.mean(alpha < 8) >= .94 or not np.any(alpha == 255):
            ys, xs = np.where(alpha >= 8)
            if not xs.size:
                file.unlink(missing_ok=True)
                file.with_suffix('.svg').unlink(missing_ok=True)
                asset.pop('svg_path', None)
                continue
            left, top, right, bottom = xs.min(), ys.min(), xs.max()+1, ys.max()+1
            if min(right-left, bottom-top) < 14:
                file.unlink(missing_ok=True)
                file.with_suffix('.svg').unlink(missing_ok=True)
                asset.pop('svg_path', None)
                continue
            crop = rgba[top:bottom, left:right].copy()
            if np.mean(crop[..., 3] < 8) >= .94 or not np.any(crop[..., 3] == 255):
                x, y, w, h = map(round, asset['bbox'])
                local = source_rgb[max(0, y-2):min(h_img, y+h+2), max(0, x-2):min(w_img, x+w+2)]
                if not local.size:
                    file.unlink(missing_ok=True)
                    file.with_suffix('.svg').unlink(missing_ok=True)
                    asset.pop('svg_path', None)
                    continue
                backdrop = np.median(np.concatenate((local[0], local[-1], local[:, 0], local[:, -1])), axis=0)
                opacity = crop[..., 3:4].astype(np.float32) / 255
                crop[..., :3] = np.rint(crop[..., :3]*opacity + backdrop*(1-opacity)).astype(np.uint8)
                crop[..., 3] = 255
                asset['description'] = 'Solid-core PNG on local clean backing'
                quality_by_id[asset['id']] = {'mode': 'solid_core_png'}
            x, y, w, h = asset['bbox']
            asset['bbox'] = [x+left*w/rgba.shape[1], y+top*h/rgba.shape[0], (right-left)*w/rgba.shape[1], (bottom-top)*h/rgba.shape[0]]
            Image.fromarray(crop).save(file)
            asset['is_svg_vector'] = False
            file.with_suffix('.svg').unlink(missing_ok=True)
            asset.pop('svg_path', None)
            asset['sha256'] = digest(file)
        safe_assets.append(asset)
    dropped_ids = {a['id'] for a in extracted_assets} - {a['id'] for a in safe_assets}
    suppressed_shape_ids = [sid for sid in suppressed_shape_ids if 'shell_' + sid not in dropped_ids and 'va_solid_' + sid not in dropped_ids]
    shells.update(sid for sid in initial_shells if 'shell_' + sid in dropped_ids)
    suppressed_text_ids = [tid for tid in suppressed_text_ids if tid in initial_suppressed_text_ids or not icon_text_owners.get(tid) or not icon_text_owners[tid].issubset(dropped_ids)]
    extracted_assets = safe_assets
    for asset in extracted_assets:
        if asset.get('is_hollow_ring'):
            for text in (measured or {}).get('text_nodes', []):
                if _is_text_in_asset_cavity(text, asset) and text['id'] in suppressed_text_ids:
                    suppressed_text_ids.remove(text['id'])
    if isinstance(measured, dict):
        measured['suppressed_text_ids'] = list(suppressed_text_ids)
    bundle = AssetBundle(
        assets=extracted_assets,
        preserved_shell_shape_ids=sorted(shells),
        suppressed_shape_ids=list(dict.fromkeys(suppressed_shape_ids)),
        suppressed_text_ids=list(dict.fromkeys(suppressed_text_ids)),
        discovered_dividers=divider_specs,
    )

    if isinstance(measured, dict):
        measured['_asset_bundle'] = bundle
    meta = {
        'asset_bundle': bundle,
        'vector_shapes': vector_shapes,
        'quality_by_id': quality_by_id,
        'preserved_shell_shape_ids': sorted(shells),
        'suppressed_shape_ids': list(bundle.suppressed_shape_ids),
        'suppressed_text_ids': list(bundle.suppressed_text_ids),
        'discovered_dividers': list(bundle.discovered_dividers),
    }
    return extracted_assets, meta
