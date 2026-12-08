"""LayerD-lower-first, Big-LaMa-optional background candidate generation.

No source-plate write occurs in this module. Caller must explicitly construct
an authorized region mask from resolved source ownership, and must validate
trial PPTX/Office edits and visual quality before committing any candidate.

This is a standalone r12 adapter to be wired into the r11 candidate engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class BackgroundCandidate:
    method: str
    image: np.ndarray = field(repr=False)
    write_mask: np.ndarray = field(repr=False)
    source_sha256: str
    mask_sha256: str
    diagnostics: dict
    status: str = "PRECHECK_PASS"  # Not an Office or release approval.


class RecoveryBlocked(ValueError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(detail)


def _sha(array: np.ndarray) -> str:
    # Include dtype and shape to bind the exact array interpretation.
    return sha256((str(array.dtype) + ":" + repr(array.shape)).encode() + array.tobytes()).hexdigest()
