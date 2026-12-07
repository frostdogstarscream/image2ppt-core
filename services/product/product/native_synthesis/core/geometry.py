"""core / geometry implementation."""
from __future__ import annotations
from ..contracts import NativeShapeSpec
from collections.abc import Sequence
import math
import numpy as np


def inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)

def iou(
    a: Sequence[float], b: Sequence[float], *,
    dimension_floor: float | None = None, union_floor: float = 1.0,
) -> float:
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    if dimension_floor is None:
        ua = max(1.0, float(a[2]) * float(a[3])) + max(1.0, float(b[2]) * float(b[3])) - inter
    else:
        # Cutouts retain their historical subpixel and nonnegative-extent policy.
        ua = max(dimension_floor, float(a[2])) * max(dimension_floor, float(a[3])) + max(dimension_floor, float(b[2])) * max(dimension_floor, float(b[3])) - inter
    return inter / max(union_floor, ua)

def center_in(inner: Sequence[float], outer: Sequence[float]) -> bool:
    cx = float(inner[0]) + float(inner[2]) * 0.5
    cy = float(inner[1]) + float(inner[3]) * 0.5
    return float(outer[0]) <= cx <= float(outer[0]) + float(outer[2]) and float(outer[1]) <= cy <= float(outer[1]) + float(outer[3])

def clip_box(box: Sequence[float], w: int, h: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w - 1)), float(box[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(box[1])))
    x1 = min(float(w), max(x0 + 1.0, float(box[0]) + float(box[2])))
    y1 = min(float(h), max(y0 + 1.0, float(box[1]) + float(box[3])))
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]

def box_mask(box: Sequence[float], h: int, w: int, pad: int = 0) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    x0 = max(0, int(math.floor(float(box[0]))) - pad)
    y0 = max(0, int(math.floor(float(box[1]))) - pad)
    x1 = min(w, int(math.ceil(float(box[0]) + float(box[2]))) + pad)
    y1 = min(h, int(math.ceil(float(box[1]) + float(box[3]))) + pad)
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m

def ioa(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    min_a = max(1.0, min(float(a[2]) * float(a[3]), float(b[2]) * float(b[3])))
    return inter / min_a

def clip_xywh(box: Sequence[float], w: int, h: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w - 1)), float(box[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(box[1])))
    x1 = min(float(w), max(x0 + 1.0, float(box[0]) + float(box[2])))
    y1 = min(float(h), max(y0 + 1.0, float(box[1]) + float(box[3])))
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]

def union_box(a: Sequence[float], b: Sequence[float] | None) -> list[float]:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    if b is None or len(b) != 4:
        return [ax0, ay0, aw, ah]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    x0 = min(ax0, bx0)
    y0 = min(ay0, by0)
    x1 = max(ax0 + aw, bx0 + bw)
    y1 = max(ay0 + ah, by0 + bh)
    return [x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)]

def union_boxes(boxes: list[list[float]], w: int, h: int) -> list[float]:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return _clip_box([x0, y0, x1 - x0, y1 - y0], w, h)

def clamp_canvas_bbox(bbox: list[float] | tuple[float, ...], canvas_w: int, canvas_h: int) -> list[float]:
    w = max(1.0, float(canvas_w))
    h = max(1.0, float(canvas_h))
    x0 = max(0.0, min(w - 1.0, float(bbox[0])))
    y0 = max(0.0, min(h - 1.0, float(bbox[1])))
    bw = max(1.0, min(w - x0, float(bbox[2])))
    bh = max(1.0, min(h - y0, float(bbox[3])))
    return [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)]

def square_canvas_bbox(bbox: list[float] | tuple[float, ...], canvas_w: int, canvas_h: int) -> list[float]:
    w = max(1.0, float(canvas_w))
    h = max(1.0, float(canvas_h))
    x0, y0, bw, bh = [float(v) for v in bbox[:4]]
    d = max(1.0, min(w, h, round(0.5 * (bw + bh), 2)))
    cx = x0 + 0.5 * bw
    cy = y0 + 0.5 * bh
    nx = max(0.0, min(w - d, cx - 0.5 * d))
    ny = max(0.0, min(h - d, cy - 0.5 * d))
    return [round(nx, 2), round(ny, 2), round(d, 2), round(d, 2)]

def container_usable_chord_x(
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

def clip_box_preserve_size(box: list[float], w: int, h: int) -> list[float]:
    if len(box) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    x0 = max(0.0, min(float(max(0, w - 1)), float(box[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(box[1])))
    bw = max(1.0, float(box[2]))
    bh = max(1.0, float(box[3]))
    x1 = min(float(w), x0 + bw)
    y1 = min(float(h), y0 + bh)
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]

def clip_box_preserve_extent(b: Sequence[float], w: int, h: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w - 1)), float(b[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(b[1])))
    bw = max(1.0, float(b[2]))
    bh = max(1.0, float(b[3]))
    x1 = min(float(w), x0 + bw)
    y1 = min(float(h), y0 + bh)
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]

_clip_box = clip_box_preserve_size
_inter_area = inter_area


def clip_bbox_to_canvas(box, width, height):
    """Pure intersection; an entirely off-canvas box has zero extent."""
    x, y, w, h = map(float, box)
    left, top = max(0., min(width, x)), max(0., min(height, y))
    right, bottom = max(0., min(width, x + w)), max(0., min(height, y + h))
    return [left, top, max(0., right - left), max(0., bottom - top)]


def clamp_bbox_preserve_size(box, width, height):
    """Shift into bounds; only oversize boxes shrink to the canvas extent."""
    x, y, w, h = map(float, box)
    w, h = min(width, max(0., w)), min(height, max(0., h))
    return [max(0., min(width - w, x)), max(0., min(height - h, y)), w, h]
