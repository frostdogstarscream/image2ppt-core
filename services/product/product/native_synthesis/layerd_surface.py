"""Verified LayerD surfaces and deck-scoped vector reuse; never mutate inputs."""
from dataclasses import dataclass
from pathlib import Path
import json
import threading
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from .clean_canvas import _mask_bbox, _union_box
from .cv_anchors import expand_logo_bbox_cc


@dataclass
class LayerDStack:
    layers: list[tuple[int, np.ndarray]]
    prefixes: list[tuple[int, np.ndarray]]


def load_layerd_stack(layer_dir, src_rgb):
    if layer_dir is None:
        return None
    try:
        root = Path(layer_dir)
        rows = sorted(json.loads((root / 'manifest.json').read_text('utf-8'))['layers'], key=lambda r: int(r['z']))
        if not rows:
            return None
        canvas = Image.new('RGBA', (src_rgb.shape[1], src_rgb.shape[0]))
        layers, prefixes = [], []
        for index, row in enumerate(rows):
            with Image.open(root / row['file']) as image:
                if image.size != canvas.size or int(row['z']) < 0:
                    return None
                rgba = image.convert('RGBA')
                layers.append((int(row['z']), np.array(rgba)))
                canvas = Image.alpha_composite(canvas, rgba)
            if index < len(rows) - 1:
                prefixes.append((index + 1, np.array(canvas)))
        if np.abs(np.array(canvas)[..., :3].astype(float) - src_rgb).mean() > 4:
            return None
        return LayerDStack(layers, prefixes[::-1])
    except (OSError, ValueError, KeyError, TypeError):
        return None


@dataclass
class TextFreeSurface:
    plate_rgb: np.ndarray
    settled_mask: np.ndarray
    settled_ids: set[str]
    prefixes: list[tuple[int, np.ndarray]]
    stack: LayerDStack | None


def build_text_free_plate(src_rgb, blueprint, ocr_lines, layer_dir, *, anchor_pack=None, masks=None, layerd_stack=None):
    stack = layerd_stack if layerd_stack is not None else load_layerd_stack(layer_dir, src_rgb)
    result = TextFreeSurface(src_rgb.copy(), np.zeros(src_rgb.shape[:2], bool), set(), stack.prefixes if stack else [], stack)
    if stack is None:
        return result
    protect = np.zeros(src_rgb.shape[:2], bool)
    seeds = protect.copy()
    candidates = []
    evidence = [*(ocr_lines or []), *(anchor_pack.ocr_lines if anchor_pack is not None else [])]
    lines = {str(line.get('id')): line for line in (item if isinstance(item, dict) else item.model_dump() for item in evidence)}
    for text in blueprint.text_blocks:
        if text.intrinsic:
            _mask_bbox(protect, text.bbox, pad=2)
            continue
        box = list(text.bbox)
        for ident in text.ocr_ids or []:
            line = lines.get(str(ident), {})
            for field in ('bbox', 'raw_bbox', 'clean_bbox'):
                box = _union_box(box, line.get(field))
        candidates.append((text.id, box, max(8, round(.24 * box[3]))))
        _mask_bbox(seeds, box)
    for asset in blueprint.visual_assets:
        if asset.asset_kind == 'embedded_ui':
            _mask_bbox(protect, asset.bbox, pad=2)
        for box in asset.intrinsic_keep_bboxes or []:
            _mask_bbox(protect, box, pad=2)
        if asset.asset_kind == 'icon':
            core = np.zeros_like(protect)
            _mask_bbox(core, asset.bbox)
            if anchor_pack is not None:
                for anchor in anchor_pack.anchors:
                    if anchor.id == asset.anchor_id or anchor.id in asset.merge_anchor_ids:
                        _mask_bbox(core, anchor.bbox)
            protect |= core & ~seeds
        if asset.asset_kind == 'logo':
            x, y, w, h = asset.bbox
            if any(ui.asset_kind == 'embedded_ui' and ui.bbox[0] <= x and ui.bbox[1] <= y and ui.bbox[0]+ui.bbox[2] >= x+w and ui.bbox[1]+ui.bbox[3] >= y+h for ui in blueprint.visual_assets):
                continue
            box = expand_logo_bbox_cc(src_rgb, asset.bbox)
            candidates.append((asset.id, box, 10))
            _mask_bbox(seeds, box)
    gray = cv2.cvtColor(src_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    hf = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
    carriers = {'card', 'subcard', 'header_pill', 'banner', 'section_tag', 'arrow_tag', 'circle_badge', 'dropdown_box'}
    for ident, box, pad in candidates:
        candidate = np.zeros_like(protect)
        _mask_bbox(candidate, box, pad=pad)
        interior = np.ones_like(protect)
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        enclosing = [s for s in blueprint.shapes if s.role in carriers and s.bbox[0] <= cx <= s.bbox[0] + s.bbox[2] and s.bbox[1] <= cy <= s.bbox[1] + s.bbox[3]]
        if enclosing:
            x, y, w, h = min(enclosing, key=lambda s: s.bbox[2] * s.bbox[3]).bbox
            inset = 1 if min(w, h) > 8 else 0
            interior[:] = False
            _mask_bbox(interior, [x + inset, y + inset, w - 2 * inset, h - 2 * inset])
        candidate &= interior & ~protect
        ring = cv2.dilate(candidate.astype('uint8'), np.ones((17, 17), np.uint8)).astype(bool) & ~(candidate | seeds | protect) & interior
        if not candidate.any() or ring.sum() < 20:
            continue
        background = np.median(src_rgb[ring], axis=0)
        contrast = np.linalg.norm(src_rgb.astype(float) - background, axis=2) >= 18
        for _, rgba in stack.prefixes:
            pref = rgba[..., :3].astype(np.float32)
            diff = np.abs(pref[ring] - src_rgb[ring])
            if not (rgba[candidate, 3] >= 245).all() or diff.mean() > 4.5 or np.percentile(diff, 95) > 12:
                continue
            ink = np.linalg.norm(pref - background, axis=2) >= 18
            count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype('uint8'), 8)
            crossing = np.unique(labels[ring & ink])
            continuous = ink & np.isin(labels, crossing[crossing != 0])
            continuous = cv2.dilate(continuous.astype('uint8'), np.ones((9, 9), np.uint8)).astype(bool)
            old_ink = candidate & contrast & (hf > 10) & ~continuous
            pref_gray = cv2.cvtColor(pref, cv2.COLOR_RGB2GRAY)
            pref_hf = np.abs(pref_gray - cv2.GaussianBlur(pref_gray, (0, 0), 1.6))
            if old_ink.any() and ((pref_hf[old_ink] > 6.5) | (np.linalg.norm(pref[old_ink] - src_rgb[old_ink], axis=1) < 10)).mean() > .025:
                continue
            if any(stats[k, cv2.CC_STAT_AREA] >= 12 and (candidate & (labels == k)).any() and not (ring & (labels == k)).any() for k in range(1, count)):
                continue
            offset = np.clip(np.median(src_rgb[ring].astype(float) - pref[ring], axis=0), -6, 6)
            weight = cv2.GaussianBlur(candidate.astype(np.float32), (7, 7), 1)
            ink_dil = cv2.dilate(contrast.astype('uint8'), np.ones((3, 3), np.uint8)).astype(bool)
            weight[candidate & ink_dil] = 1
            weight[~candidate] = 0
            result.plate_rgb = np.clip(result.plate_rgb * (1 - weight[..., None]) + (pref + offset) * weight[..., None], 0, 255).astype('uint8')
            result.settled_mask |= candidate
            result.settled_ids.add(ident)
            break
    return result


def extract_verified_layerd_rgba(src_rgb, target_bbox, *, stack=None, layer_dir=None, backing_rgb=None, text_excl_mask=None, asset_kind='icon'):
    stack = stack if stack is not None else load_layerd_stack(layer_dir, src_rgb)
    x, y, w, h = target_bbox
    x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x1, y1 = min(src_rgb.shape[1], int(np.ceil(x + w))), min(src_rgb.shape[0], int(np.ceil(y + h)))
    w, h = x1 - x0, y1 - y0
    if stack is None or min(w, h) < 10:
        return None
    source = src_rgb[y0:y1, x0:x1]
    excluded = np.zeros((h, w), bool) if text_excl_mask is None or asset_kind == 'logo' else text_excl_mask[y0:y1, x0:x1].astype(bool)
    canvas = Image.new('RGBA', (w, h))
    for z, layer in stack.layers:
        if z < 1:
            continue
        crop = layer[y0:y1, x0:x1].copy()
        crop[excluded] = 0
        alpha = crop[..., 3]
        perimeter = np.concatenate((alpha[0], alpha[-1], alpha[1:-1, 0], alpha[1:-1, -1]))
        if (perimeter >= 180).mean() > .35 or not (alpha[h//4: h-h//4, w//4:w-w//4] >= 24).any():
            continue
        canvas = Image.alpha_composite(canvas, Image.fromarray(crop))
    rgba = np.array(canvas)
    if backing_rgb is not None:
        background = backing_rgb[y0:y1, x0:x1].astype(float)
    else:
        yy, xx = np.mgrid[:h, :w]
        border = (xx == 0) | (yy == 0) | (xx == w-1) | (yy == h-1)
        design = np.stack((np.ones_like(xx), xx, yy), axis=-1)
        coefficients = np.linalg.lstsq(design[border], source[border], rcond=None)[0]
        background = np.clip(design @ coefficients, 0, 255)
    count, labels = cv2.connectedComponents((rgba[..., 3] < 255).astype('uint8'), 8)
    border_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    solid = ~np.isin(labels, border_ids) & (labels > 0) & (np.linalg.norm(source.astype(float) - background, axis=2) >= 14) & ~excluded
    rgba[solid, :3], rgba[solid, 3] = source[solid], 255
    alpha = rgba[..., 3] / 255.
    if (alpha == 0).mean() >= .94 or (rgba[..., 3] >= 200).mean() < .025 or not (~excluded).any():
        return None
    error = np.abs(rgba[..., :3] * alpha[..., None] + background * (1-alpha[..., None]) - source)[~excluded]
    mae = float(error.mean())
    if mae > 9.5 or np.percentile(error, 95) > 26:
        return None
    return rgba, list(map(float, (x0, y0, w, h))), {'mode': 'layerd_rgba', 'recomp_mae': round(mae, 3)}


class DeckIconVectorPool:
    """A run-owned cache; every hit is checked against target pixels."""
    def __init__(self):
        self._lock = threading.Lock()
        self._entries = {}

    @staticmethod
    def _key(crop, w, h, kind):
        signature = np.asarray(Image.fromarray(crop).resize((16, 16), Image.Resampling.LANCZOS)) // 16
        return signature.tobytes(), round(w / 4), round(h / 4), kind

    def store(self, crop, svg, w, h, kind):
        with self._lock:
            self._entries[self._key(crop, w, h, kind)] = (crop.copy(), svg, w, h)

    def lookup(self, crop, w, h, kind):
        from .svg_vectorizer import rasterize_svg, _strip_border_bg_rgba
        with self._lock:
            entry = self._entries.get(self._key(crop, w, h, kind))
        if entry is None:
            return None
        exemplar, svg, _, _ = entry
        resized = np.asarray(Image.fromarray(exemplar).resize((w, h), Image.Resampling.LANCZOS))
        diff = np.abs(crop.astype(float) - resized)
        if diff.mean() > 5 or np.percentile(diff, 95) > 18:
            return None
        try:
            root = ET.fromstring(svg)
            root.set('width', str(w))
            root.set('height', str(h))
            svg = ET.tostring(root, encoding='unicode')
            rgba = _strip_border_bg_rgba(rasterize_svg(svg, w, h), crop)
            alpha = rgba[..., 3]
            mask = alpha >= 180
            if (alpha == 0).mean() >= .94 or (alpha >= 200).mean() < .03 or not mask.any():
                return None
            if np.abs(rgba[..., :3].astype(float) - crop)[mask].mean() > 24:
                return None
            return svg
        except (ValueError, ET.ParseError, RuntimeError, OSError):
            return None
