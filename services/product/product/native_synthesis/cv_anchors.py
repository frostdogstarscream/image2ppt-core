"""Backward-compatible imports for cv_anchors."""

from .core.color_lab import rgb_to_hex
from .core.color_lab import hex_to_rgb
from .core.color_lab import rgb_to_lab
from .core.color_lab import lab_to_rgb
from .core.color_lab import lab_chroma
from .core.color_lab import delta_e_cie2000
from .core.color_lab import delta_e_rgb
from .core.geometry import inter_area as _inter_area
from .core.geometry import iou as _iou
from .core.geometry import center_in as _center_in
from .core.geometry import clip_box as _clip_box
from .core.geometry import box_mask as _box_mask
from .perception.canvas_field import _estimate_canvas_field_lab
from .perception.canvas_field import matching_logo_bounds
from .perception.canvas_field import expand_logo_bbox_cc
from .perception.canvas_field import measure_boundary_de2000
from .perception.canvas_field import measure_slant_adj_px
from .perception.theme_master import _fit_channel_affine
from .perception.theme_master import _apply_affine
from .perception.theme_master import _geometric_median_stack
from .perception.theme_master import _measure_slide_theme
from .perception.theme_master import _quick_interior_fg_mask
from .perception.theme_master import extract_deck_master_and_theme
from .core.units import _estimate_char_em
from .perception.ocr_hygiene import _line_local_bg_lab
from .perception.ocr_hygiene import _col_runs_from_mask
from .perception.ocr_hygiene import _deoverlap_ocr_rows_lab
from .perception.ocr_hygiene import _is_enclosed_by_graphic_contour
from .perception.ocr_hygiene import _detect_intrinsic_hint
from .perception.ocr_hygiene import _is_ascii_alnum
from .perception.ocr_hygiene import clean_ocr_lines
from .perception.cv_discovery import dark_banner_surface_bbox
from .perception.cv_discovery import _surface_polarity_hint
from .perception.cv_discovery import _detect_corner_geometry
from .perception.cv_discovery import _discover_layerd_candidates
from .perception.cv_discovery import _discover_polarity_agnostic_cv_candidates
from .perception.cv_discovery import _assign_containment_and_grids
from .perception.cv_discovery import _resolve_deck_page_entry
from .perception.cv_discovery import build_cv_anchor_pack

from .perception import (
    anchor_records as _anchor_records, badge_prefix as _badge_prefix,
    canvas_field as _canvas_field, cv_discovery as _cv_discovery,
    icon_vector_pool as _icon_vector_pool, layerd_surface as _layerd_surface,
    ocr_hygiene as _ocr_hygiene, ridge_outline as _ridge_outline, svg_pixels as _svg_pixels,
    theme_master as _theme_master,
)

from .core import units as _units, geometry as _geometry, color_lab as _color_lab
from ..facade import install_facade as _install_facade
_modules = (
    _anchor_records, _badge_prefix, _canvas_field, _cv_discovery, _icon_vector_pool,
    _layerd_surface, _ocr_hygiene, _ridge_outline, _svg_pixels, _theme_master, _units, _geometry,
    _color_lab,
)
_consumers = ('orchestration.page_runner', 'orchestration.deck_runner')
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
