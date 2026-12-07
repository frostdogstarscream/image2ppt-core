"""Run-owned verified vector cache."""
import threading
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from ..canvas.footprint import _mask_bbox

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
