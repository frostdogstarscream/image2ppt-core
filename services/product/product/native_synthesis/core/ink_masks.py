"""core / ink_masks implementation."""
from __future__ import annotations
from ..contracts import CVAnchorPack, NativeSlideBlueprint
from ..core.geometry import inter_area as _inter_area
from .color_lab import delta_e_cie2000, rgb_to_lab
from collections.abc import Sequence
import cv2
import math
import numpy as np


def build_pixel_fg_ink_mask(
    src_rgb: np.ndarray,
    bp: NativeSlideBlueprint,
    ocr_lines: list[dict],
    *,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    src_lab: np.ndarray | None = None,
    max_ink_ratio: float = .72,
    include_icons: bool = True,
    exclusion_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build pixel-level foreground glyph/icon stroke mask (NEVER full rectangular text bboxes!)."""
    h, w = src_rgb.shape[:2]
    lab = src_lab if src_lab is not None else rgb_to_lab(src_rgb)
    fg_ink = np.zeros((h, w), dtype=bool)

    if masks:
        if 'fg_ink_union' in masks and masks['fg_ink_union'].shape == (h, w):
            fg_ink |= masks['fg_ink_union']
        if anchor_pack is not None:
            for cln in anchor_pack.ocr_lines:
                if cln.intrinsic_hint or cln.suspect_icon_ocr:
                    continue
                for mkey in (cln.ink_mask_ref, f'ink:{cln.id}', cln.id):
                    if mkey and mkey in masks and masks[mkey].shape == (h, w):
                        fg_ink |= masks[mkey]
                        break

    # Supplement stroke pixels inside text blocks & OCR lines not already covered by Stage-0 masks
    cand_boxes: list[list[float]] = []
    for tb in bp.text_blocks:
        if not getattr(tb, 'intrinsic', False):
            cand_boxes.append(list(tb.bbox))
    for ln in (ocr_lines or []):
        bb = ln.get('clean_bbox') or ln.get('bbox')
        if bb and len(bb) == 4:
            cand_boxes.append([float(v) for v in bb])

    for bb in cand_boxes:
        x0 = max(0, int(round(bb[0])))
        y0 = max(0, int(round(bb[1])))
        x1 = min(w, int(round(bb[0] + bb[2])))
        y1 = min(h, int(round(bb[1] + bb[3])))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        if fg_ink[y0:y1, x0:x1].mean() >= 0.04:
            continue
        sub = lab[y0:y1, x0:x1]
        bdr = np.concatenate([sub[0, :], sub[-1, :], sub[:, 0], sub[:, -1]], axis=0)
        bg_med = np.median(bdr, axis=0)
        strokes = delta_e_cie2000(sub, bg_med) >= 10.5
        # Only mask genuine sparse glyph strokes (< 72% of box), never solid container fills
        if 0.01 <= float(strokes.mean()) <= max_ink_ratio:
            fg_ink[y0:y1, x0:x1] |= cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    # Add pixel-level foreground strokes inside icon slots (never solid rectangles)
    for va in bp.visual_assets:
        if not include_icons or va.asset_kind != 'icon':
            continue
        ix0 = max(0, int(round(va.bbox[0])))
        iy0 = max(0, int(round(va.bbox[1])))
        ix1 = min(w, int(round(va.bbox[0] + va.bbox[2])))
        iy1 = min(h, int(round(va.bbox[1] + va.bbox[3])))
        if ix1 - ix0 < 4 or iy1 - iy0 < 4:
            continue
        sub = lab[iy0:iy1, ix0:ix1]
        bdr = np.concatenate([sub[0, :], sub[-1, :], sub[:, 0], sub[:, -1]], axis=0)
        bg_med = np.median(bdr, axis=0)
        ic_strokes = delta_e_cie2000(sub, bg_med) >= 9.5
        if float(ic_strokes.mean()) <= 0.78:
            fg_ink[iy0:iy1, ix0:ix1] |= cv2.dilate(ic_strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    if exclusion_mask is not None:
        fg_ink &= ~exclusion_mask.astype(bool)
    return fg_ink

def build_shape_surface_excl_mask(
    sh: object,
    sample_bbox: list[float],
    base_fg_ink: np.ndarray,
    bp: NativeSlideBlueprint,
) -> np.ndarray:
    """Build per-shape surface exclusion mask (`base_fg_ink` OR smaller enclosed `photo`/`embedded_ui`/
    `hero_cutout`/`icon`/`logo` and child `shape` bboxes with `area < 0.75 * sh_area`)."""
    h, w = base_fg_ink.shape[:2]
    excl = base_fg_ink.copy()
    sh_id = getattr(sh, 'id', '')
    sh_area = max(1.0, float(sample_bbox[2]) * float(sample_bbox[3]))

    def _mask_box(bb: list[float], pad: int = 3) -> None:
        x0 = max(0, int(math.floor(float(bb[0]))) - pad)
        y0 = max(0, int(math.floor(float(bb[1]))) - pad)
        x1 = min(w, int(math.ceil(float(bb[0]) + float(bb[2]))) + pad)
        y1 = min(h, int(math.ceil(float(bb[1]) + float(bb[3]))) + pad)
        if x1 > x0 and y1 > y0:
            excl[y0:y1, x0:x1] = True

    for va in bp.visual_assets:
        va_area = float(va.bbox[2]) * float(va.bbox[3])
        if va_area < 0.75 * sh_area and _inter_area(va.bbox, sample_bbox) > 0.0:
            _mask_box(va.bbox, pad=3)

    for s2 in bp.shapes:
        if s2.id == sh_id:
            continue
        s2_area = float(s2.bbox[2]) * float(s2.bbox[3])
        if s2_area < 0.75 * sh_area and _inter_area(s2.bbox, sample_bbox) >= 0.40 * max(1.0, s2_area):
            _mask_box(s2.bbox, pad=3)

    return excl

def sample_clean_surface_rgb_lab(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    bbox: list[float],
    fg_ink_mask: np.ndarray,
    *,
    is_ellipse: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample clean interior surface `(median_rgb, median_lab, clean_px_count)` excluding `fg_ink_mask`."""
    h, w = src_rgb.shape[:2]
    x0 = max(0, int(round(float(bbox[0]))))
    y0 = max(0, int(round(float(bbox[1]))))
    x1 = min(w, int(round(float(bbox[0]) + float(bbox[2]))))
    y1 = min(h, int(round(float(bbox[1]) + float(bbox[3]))))
    if x1 <= x0 or y1 <= y0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32), rgb_to_lab([255.0, 255.0, 255.0]), 0

    sub_rgb = src_rgb[y0:y1, x0:x1]
    sub_lab = src_lab[y0:y1, x0:x1]
    sub_ink = fg_ink_mask[y0:y1, x0:x1]
    sh, sw = sub_rgb.shape[:2]

    if is_ellipse and sh >= 8 and sw >= 8:
        gy, gx = np.mgrid[0:sh, 0:sw]
        cx, cy = (sw - 1) * 0.5, (sh - 1) * 0.5
        rx, ry = max(1.5, sw * 0.45), max(1.5, sh * 0.45)
        geom_m = (((gx - cx) / rx) ** 2 + ((gy - cy) / ry) ** 2) <= 1.0
    elif sh >= 10 and sw >= 10:
        geom_m = np.zeros((sh, sw), dtype=bool)
        inset_x = min(3, max(1, sw // 8))
        inset_y = min(3, max(1, sh // 8))
        geom_m[inset_y:sh - inset_y, inset_x:sw - inset_x] = True
    else:
        geom_m = np.ones((sh, sw), dtype=bool)

    clean_m = geom_m & (~sub_ink)
    cnt = int(clean_m.sum())
    if cnt >= 6:
        med_rgb = np.median(sub_rgb[clean_m].astype(np.float32), axis=0)
        med_lab = np.median(sub_lab[clean_m], axis=0)
        return med_rgb, med_lab, cnt
    pts_rgb = sub_rgb[geom_m].astype(np.float32) if geom_m.any() else sub_rgb.reshape(-1, 3).astype(np.float32)
    med_rgb = np.median(pts_rgb, axis=0)
    return med_rgb, rgb_to_lab(med_rgb), int(len(pts_rgb))


def _mask_bbox(mask: np.ndarray, box: Sequence[float], pad: int = 0) -> None:
    h, w = mask.shape[:2]
    x0 = max(0, int(math.floor(float(box[0]))) - pad)
    y0 = max(0, int(math.floor(float(box[1]))) - pad)
    x1 = min(w, int(math.ceil(float(box[0]) + float(box[2]))) + pad)
    y1 = min(h, int(math.ceil(float(box[1]) + float(box[3]))) + pad)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
