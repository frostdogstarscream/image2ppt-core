"""Backward-compatible entry point for focused asset extraction stages."""
from .assets import *  # noqa: F403 -- includes historical underscore helpers
from .assets import __all__
from collections.abc import Sequence
import math
import shutil
from pathlib import Path
from statistics import median
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ..contracts import Shape
from ..materialize import digest
from ..recovery.vector_icons import try_vectorize_monochrome_icon
from .contracts import (
    AssetBundle, AssetPatch, CVAnchorPack, CleanedOCRLine,
    NativeShapeSpec, NativeSlideBlueprint, VisualAssetSpec,
)
from .cv_anchors import (
    clean_ocr_lines, delta_e_cie2000, expand_logo_bbox_cc, matching_logo_bounds,
    hex_to_rgb, measure_boundary_de2000, rgb_to_lab,
)
try:
    from . import svg_vectorizer
except ImportError:
    svg_vectorizer = None

import sys as _sys
from types import ModuleType as _ModuleType


class _AssetCutoutFacade(_ModuleType):
    """Forward legacy patches to the stages that resolve those helpers."""

    def __setattr__(self, name, value):
        for module_name, module in tuple(_sys.modules.items()):
            if (not name.startswith('__')
                    and module_name.startswith(__package__ + '.assets.')
                    and isinstance(module, _ModuleType) and name in vars(module)):
                setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _AssetCutoutFacade
