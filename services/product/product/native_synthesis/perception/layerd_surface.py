"""Verified LayerD surfaces and deck-scoped vector reuse; never mutate inputs."""
from dataclasses import dataclass
from pathlib import Path
import json
import hashlib
import threading
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from ..clean_canvas import _mask_bbox, _union_box
from ..cv_anchors import expand_logo_bbox_cc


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
                if image.size != canvas.size:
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
    prefixes: list[tuple[int, np.ndarray]] | None
    stack: LayerDStack | None


def build_text_free_plate(src_rgb, blueprint, ocr_lines, layer_dir, *, anchor_pack=None, masks=None, layerd_stack=None):
    stack = layerd_stack if layerd_stack is not None else load_layerd_stack(layer_dir, src_rgb)
    result = TextFreeSurface(src_rgb.copy(), np.zeros(src_rgb.shape[:2], bool), set(), stack.prefixes if stack else None, stack)
    if stack is None:
        return result
    protect = np.zeros(src_rgb.shape[:2], bool)
    seeds = protect.copy()
    candidates = []
    evidence = [*(ocr_lines or []), *(anchor_pack.ocr_lines if anchor_pack is not None else [])]
    lines = {str(line.get('id')): line for line in (item if isinstance(item, dict) else item.model_dump() for item in evidence)}
    anchors = {anchor.id: anchor.source_bbox for anchor in anchor_pack.anchors} if anchor_pack else {}

    def grounded_box(item):
        boxes = [anchors[ident] for ident in [item.anchor_id, *item.merge_anchor_ids] if ident in anchors]
        box = list(boxes[0] if boxes else item.bbox)
        for extra in boxes[1:]:
            box = _union_box(box, extra)
        return box

    icon_boxes = [grounded_box(asset) for asset in blueprint.visual_assets if asset.asset_kind == 'icon']
    for text in blueprint.text_blocks:
        if text.intrinsic:
            _mask_bbox(protect, text.bbox, pad=2)
            continue
        box = list(text.bbox)
        for ident in text.ocr_ids or []:
            line = lines.get(str(ident), {})
            raw = line.get('raw_bbox') or line.get('bbox')
            overlaps_icon = raw and any(raw[0] < ix + iw and raw[0] + raw[2] > ix and raw[1] < iy + ih and raw[1] + raw[3] > iy for ix, iy, iw, ih in icon_boxes)
            fields = ('clean_bbox',) if line.get('clean_bbox') and (overlaps_icon or line.get('suspect_icon_ocr')) else ('bbox', 'raw_bbox', 'clean_bbox')
            if fields == ('clean_bbox',) and any(box[0] < ix + iw and box[0] + box[2] > ix and box[1] < iy + ih and box[1] + box[3] > iy for ix, iy, iw, ih in icon_boxes):
                box = list(line['clean_bbox'])
            for field in fields:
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
                        _mask_bbox(core, anchor.source_bbox)
            protect |= core
        if asset.asset_kind == 'hero_cutout':
            _mask_bbox(protect, asset.bbox, pad=2)
        if asset.asset_kind == 'logo':
            x, y, w, h = asset.bbox
            if any(ui.asset_kind == 'embedded_ui' and ui.bbox[0] <= x and ui.bbox[1] <= y and ui.bbox[0]+ui.bbox[2] >= x+w and ui.bbox[1]+ui.bbox[3] >= y+h for ui in blueprint.visual_assets):
                continue
            box = expand_logo_bbox_cc(src_rgb, asset.bbox)
            candidates.append((asset.id, box, 10))
            _mask_bbox(seeds, box)
    seeds &= ~protect
    gray = cv2.cvtColor(src_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    hf = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
    carriers = {'card', 'subcard', 'header_pill', 'banner', 'section_tag', 'arrow_tag', 'circle_badge', 'dropdown_box'}
    for ident, box, pad in candidates:
        candidate = np.zeros_like(protect)
        _mask_bbox(candidate, box, pad=pad)
        interior = np.ones_like(protect)
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        enclosing = []
        local_protect = protect.copy()
        for shape in blueprint.shapes:
            bounds = grounded_box(shape)
            sx, sy, sw, sh = bounds
            contains_center = sx <= cx <= sx + sw and sy <= cy <= sy + sh
            if shape.role in carriers and contains_center:
                enclosing.append(bounds)
            elif not contains_center:
                _mask_bbox(local_protect, bounds)
        if enclosing:
            x, y, w, h = min(enclosing, key=lambda bounds: bounds[2] * bounds[3])
            inset = 1 if min(w, h) > 8 else 0
            interior[:] = False
            _mask_bbox(interior, [x + inset, y + inset, w - 2 * inset, h - 2 * inset])
        candidate &= interior & ~local_protect
        ring = cv2.dilate(candidate.astype('uint8'), np.ones((17, 17), np.uint8)).astype(bool) & ~(candidate | seeds | local_protect) & interior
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
            unchanged = (np.linalg.norm(pref - src_rgb, axis=2) < 10) & contrast
            line_count, line_labels, line_stats, _ = cv2.connectedComponentsWithStats(unchanged.astype('uint8'), 8)
            crossing = np.unique(line_labels[ring & unchanged])
            thin = [label for label in crossing if label and min(line_stats[label, cv2.CC_STAT_WIDTH], line_stats[label, cv2.CC_STAT_HEIGHT]) <= 8]
            continuous = unchanged & np.isin(line_labels, thin)
            continuous = cv2.dilate(continuous.astype('uint8'), np.ones((9, 9), np.uint8)).astype(bool)
            old_ink = candidate & contrast & (hf > 10) & ~continuous
            raw_ink = candidate & contrast & (hf > 10)
            seed = np.zeros_like(protect)
            _mask_bbox(seed, box)
            seed &= candidate
            if (raw_ink.sum() >= 6 or contrast[seed].sum() >= 6) and (old_ink.sum() < 6 or (np.linalg.norm(pref[old_ink] - src_rgb[old_ink], axis=1) >= 10).mean() < .85 or np.max(np.abs(pref[candidate] - src_rgb[candidate])) < 10):
                continue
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
            weight[continuous] = 0
            result.plate_rgb = np.clip(result.plate_rgb * (1 - weight[..., None]) + (pref + offset) * weight[..., None], 0, 255).astype('uint8')
            result.settled_mask |= candidate & ~continuous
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
        background = (backing_rgb if backing_rgb.shape == source.shape else backing_rgb[y0:y1, x0:x1]).astype(float)
    else:
        yy, xx = np.mgrid[:h, :w]
        border = (xx == 0) | (yy == 0) | (xx == w-1) | (yy == h-1)
        design = np.stack((np.ones_like(xx), xx, yy), axis=-1)
        coefficients = np.linalg.lstsq(design[border], source[border], rcond=None)[0]
        background = np.clip(design @ coefficients, 0, 255)
    count, labels = cv2.connectedComponents((rgba[..., 3] < 255).astype('uint8'), 8)
    border_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    solid = np.zeros((h, w), bool)
    for label in range(1, count):
        component = labels == label
        if label not in border_ids and (np.linalg.norm(source[component].astype(float) - background[component], axis=1) >= 18).mean() >= .70:
            solid |= component & ~excluded
    rgba[solid, :3], rgba[solid, 3] = source[solid], 255
    alpha = rgba[..., 3] / 255.
    if any((edge >= 24).any() for edge in (rgba[0,:,3], rgba[-1,:,3], rgba[:,0,3], rgba[:,-1,3])):
        return None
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
        self._rejected: set[tuple] = set()

    def is_rejected(self, crop, w, h, kind) -> bool:
        key = (hashlib.sha256(crop.tobytes()).digest(), tuple(crop.shape), str(crop.dtype), w, h, kind)
        with self._lock:
            return key in self._rejected

    def mark_rejected(self, crop, w, h, kind) -> None:
        key = (hashlib.sha256(crop.tobytes()).digest(), tuple(crop.shape), str(crop.dtype), w, h, kind)
        with self._lock:
            self._rejected.add(key)

    def __deepcopy__(self, memo):
        return self

    @staticmethod
    def _key(crop, w, h, kind):
        signature = np.asarray(Image.fromarray(crop).resize((16, 16), Image.Resampling.LANCZOS)) // 16
        return signature.tobytes(), round(w / 4), round(h / 4), kind

    def store(self, crop, svg, w, h, kind):
        with self._lock:
            self._entries[self._key(crop, w, h, kind)] = (crop.copy(), svg, w, h)

    def lookup(self, crop, w, h, kind, src_crop=None, erase_text_bboxes=(), settled_crop=None):
        from ..svg_vectorizer import rasterize_svg, _strip_border_bg_rgba
        with self._lock:
            entry = self._entries.get(self._key(crop, w, h, kind))
        if entry is None:
            return None
        exemplar, svg, orig_w, orig_h = entry
        resized = np.asarray(Image.fromarray(exemplar).resize((w, h), Image.Resampling.LANCZOS))
        diff = np.abs(crop.astype(float) - resized)
        if diff.mean() > 5 or np.percentile(diff, 95) > 18:
            return None
        try:
            root = ET.fromstring(svg)
            if 'viewBox' not in root.attrib:
                root.set('viewBox', f'0 0 {orig_w} {orig_h}')
            root.set('width', str(w))
            root.set('height', str(h))
            svg = ET.tostring(root, encoding='unicode')
            rgba = _strip_border_bg_rgba(rasterize_svg(svg, w, h), crop)
            alpha = rgba[..., 3]
            mask = alpha >= 180
            for box in erase_text_bboxes:
                excluded = np.zeros_like(mask)
                _mask_bbox(excluded, box)
                mask &= ~excluded
            if (alpha == 0).mean() >= .94 or (alpha >= 200).mean() < .03 or not mask.any():
                return None
            if np.abs(rgba[..., :3].astype(float) - crop)[mask].mean() > 24:
                return None
            unsettled_mask = mask & ~settled_crop.astype(bool) if settled_crop is not None else mask
            if unsettled_mask.any() and np.abs(rgba[..., :3].astype(float) - (src_crop if src_crop is not None else crop))[unsettled_mask].mean() > 24:
                return None
            return svg
        except (ValueError, ET.ParseError, RuntimeError, OSError):
            return None
