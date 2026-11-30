"""Recover an omitted fullwidth line-end mark from a matching glyph on that line."""

from __future__ import annotations

import unicodedata
from typing import NamedTuple

import cv2
import numpy as np


class _Glyph(NamedTuple):
    left: int
    top: int
    width: int
    height: int
    mask: np.ndarray
    color: np.ndarray


def recover_trailing_punctuation(source_rgb, text, bbox, other_boxes=()):
    """Return the recovered character and its right edge, or None when ambiguous.

    A fullwidth line supplies its own character advance, baseline, foreground,
    and labeled punctuation examples. The raw OCR text is never used to infer
    where a comma would be grammatically appropriate.
    """
    marks = "，、。"
    if (
        len(text) < 5
        or not any(ch in marks for ch in text)
        or not text[-1].isalpha()
        or any(unicodedata.east_asian_width(ch) not in ("W", "F") for ch in text)
    ):
        return None
    x, y, width, height = (round(v) for v in bbox)
    if height < 14 or width < 5 * height or x < 0 or y < 0:
        return None
    advance = width / len(text)
    if not 0.65 * height <= advance <= 1.35 * height:
        return None
    page_h, page_w = source_rgb.shape[:2]
    right = min(page_w, x + width + round(0.52 * advance))
    bottom = min(page_h, y + height + 2)
    if right - x < width or bottom - y < height:
        return None
    # Another label on the same baseline may own a nearby separator.
    for nx, ny, nw, nh in other_boxes:
        if (
            nx < right + 0.35 * advance
            and nx + nw > x + width - 0.25 * advance
            and min(ny + nh, y + height) - max(ny, y) > 0.45 * min(nh, height)
        ):
            return None
    crop = source_rgb[y:bottom, x:right].astype(np.float32)
    bg = np.median(crop.reshape(-1, 3), axis=0)
    delta = np.max(np.abs(crop - bg), axis=2)
    strong = float(np.percentile(delta, 91))
    if strong < 48:
        return None
    ink = delta >= max(30, strong * 0.55)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    columns = ink.any(axis=0)
    gap = max(2, round(0.08 * advance))
    small = []
    for label, (left, top, w, h, area) in enumerate(stats[1:], 1):
        if not (
            2 <= w <= 0.38 * height
            and 3 <= h <= 0.42 * height
            and area >= 5
            and top >= 0.50 * height
            and top + h >= 0.67 * height
        ):
            continue
        if left < gap or left + w + gap > columns.size:
            continue
        if columns[left - gap : left].any() or columns[left + w : left + w + gap].any():
            continue
        glyph = labels[top : top + h, left : left + w] == label
        # Reject isolated radicals whose other strokes occupy the same columns.
        if np.any(ink[:top, left : left + w]) or np.any(ink[top + h :, left : left + w]):
            continue
        color = np.median(crop[top : top + h, left : left + w][glyph], axis=0)
        small.append(_Glyph(left, top, w, h, glyph.astype(np.float32), color))
    terminal = [
        p
        for p in small
        if width - 0.32 * advance <= p.left <= width + 0.36 * advance
        and not columns[p.left + p.width :].any()
    ]
    if len(terminal) != 1:
        return None
    end = terminal[0]
    matches = set()
    for index, char in enumerate(text):
        if char not in marks:
            continue
        expected = index * advance
        references = [p for p in small if abs(p.left - expected) < 0.38 * advance]
        if len(references) != 1:
            continue
        ref = references[0]
        baseline_tolerance = max(1, 0.065 * height)
        if (
            abs(end.top - ref.top) > baseline_tolerance
            or abs(end.top + end.height - ref.top - ref.height) > baseline_tolerance
        ):
            continue
        if (
            min(end.width, ref.width) / max(end.width, ref.width) < 0.74
            or min(end.height, ref.height) / max(end.height, ref.height) < 0.78
            or np.max(np.abs(end.color - ref.color)) > 28
        ):
            continue
        # Antialiasing can add one edge pixel to the component bounding box.
        # Compare at native scale instead of stretching a four-pixel comma.
        pad = 2 + max(abs(end.width - ref.width), abs(end.height - ref.height))
        padded = np.pad(end.mask, int(pad))
        intersection = round(float(cv2.matchTemplate(padded, ref.mask, cv2.TM_CCORR).max()))
        similarity = intersection / (int(end.mask.sum() + ref.mask.sum()) - intersection)
        if similarity >= 0.81:
            matches.add(char)
    if len(matches) != 1:
        return None
    return next(iter(matches)), min(page_w, x + int(end.left + end.width) + 1)
