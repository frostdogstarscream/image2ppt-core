"""Foreground alpha recovery, padding, and cut-edge quality measurements."""
from __future__ import annotations
from ..core.geometry import iou
from PIL import Image
from PIL import ImageDraw
from collections.abc import Sequence
from ..core.geometry import inter_area as _inter_area_box
import cv2
from ..cv_anchors import delta_e_cie2000
import math
import numpy as np
from ..cv_anchors import rgb_to_lab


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
    return iou(a, b, dimension_floor=0.0, union_floor=1e-6)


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
