"""Exclusive ownership states for clean-canvas recovery."""
from enum import IntEnum
import numpy as np


class CanvasState(IntEnum):
    KEEP_BACKGROUND = 0
    PROTECT_ASSET = 1
    ERASE_OPAQUE_COVERED = 2
    ERASE_EXPOSED = 3


KEEP_BACKGROUND = CanvasState.KEEP_BACKGROUND
PROTECT_ASSET = CanvasState.PROTECT_ASSET
ERASE_OPAQUE_COVERED = CanvasState.ERASE_OPAQUE_COVERED
ERASE_EXPOSED = CanvasState.ERASE_EXPOSED


def partition_canvas(erase_mask, protect_mask, opaque_mask):
    """Protection wins over erasure; covered and exposed holes never overlap."""
    erase, protect, opaque = (np.asarray(mask, dtype=bool) for mask in
                              (erase_mask, protect_mask, opaque_mask))
    if not erase.shape == protect.shape == opaque.shape:
        raise ValueError('Canvas masks must have identical shapes')
    result = np.full(erase.shape, CanvasState.KEEP_BACKGROUND, dtype=np.uint8)
    result[erase & ~opaque] = CanvasState.ERASE_EXPOSED
    result[erase & opaque] = CanvasState.ERASE_OPAQUE_COVERED
    result[protect] = CanvasState.PROTECT_ASSET
    return result
