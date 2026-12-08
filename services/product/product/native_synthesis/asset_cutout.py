"""Backward-compatible entry point for focused asset extraction stages."""
from . import assets as _assets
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
from ..adapters.vector_icons import try_vectorize_monochrome_icon
from .contracts import (
    AssetBundle, AssetPatch, CVAnchorPack, CleanedOCRLine, NativeShapeSpec,
    NativeSlideBlueprint, VisualAssetSpec,
)
from .cv_anchors import (
    clean_ocr_lines, delta_e_cie2000, expand_logo_bbox_cc, matching_logo_bounds, hex_to_rgb,
    measure_boundary_de2000, rgb_to_lab,
)
try:
    import product.native_synthesis.svg_vectorizer as svg_vectorizer
except ImportError:
    svg_vectorizer = None

from .assets import (
    alpha_unmix as _alpha_unmix, extraction_context as _extraction_context,
    extraction_delivery as _extraction_delivery,
    extraction_preparation as _extraction_preparation, extractor as _extractor,
    extractor_helpers as _extractor_helpers, icon_cutout as _icon_cutout,
    icon_vector_pool as _icon_vector_pool, media_extraction as _media_extraction,
    photo_clean as _photo_clean, post_alignment as _post_alignment,
    sphere_disc_icons as _sphere_disc_icons, text_fence as _text_fence,
    widget_backing as _widget_backing, widget_fallback as _widget_fallback,
    widget_selector as _widget_selector, widget_solid_core as _widget_solid_core,
)
from ..facade import install_facade as _install_facade
__all__ = _assets.__all__
globals().update({name: getattr(_assets, name) for name in __all__})
_modules = (
    _assets, _alpha_unmix, _extraction_context, _extraction_delivery, _extraction_preparation, _extractor,
    _extractor_helpers, _icon_cutout, _icon_vector_pool, _media_extraction, _photo_clean,
    _post_alignment, _sphere_disc_icons, _text_fence, _widget_backing,
    _widget_fallback, _widget_selector, _widget_solid_core,
)
_consumers = ('orchestration.stage_adapters', 'review.hybrid_merge')
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
