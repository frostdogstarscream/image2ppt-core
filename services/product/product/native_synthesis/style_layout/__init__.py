"""Focused style and layout passes, with the historical helper exports."""
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import delta_e_rgb
from ..core.color_lab import lab_chroma
from ..core.color_lab import lab_to_rgb
from ..core.color_lab import rgb_to_hex
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import measure_boundary_de2000
from ..perception.canvas_field import measure_slant_adj_px
from ..perception.cv_discovery import build_cv_anchor_pack
from ..perception.cv_discovery import dark_banner_surface_bbox
from ..perception.ocr_hygiene import clean_ocr_lines
from ..planning.sanitize_rules import _ground_compact_children
from ..planning.sanitize_rules import has_visible_ellipse_surface
from .containment_dag import _display_backing_evidence
from .typography_primitives import (
    _has_horizontal_text_sibling,
    _text_row_center_bounds,
    _is_numbered_list_item,
    _group_ocr_lines_into_rows,
    PX_PER_PT,
    _hex,
    _estimate_em,
    _fit_size_pt,
    _strip_bullet_prefix,
    _pick_fonts,
    _is_locked,
    _enforce_square_bbox,
    _header_label_alignment,
    _detect_section_tag_slant,
    _measure_card_corner_radius,
    _build_fg_ink_mask,
    _augment_shape_local_excl,
    _anchor_text_to_ocr,
)
from .decorations import (
    _measure_container_tone,
    _render_analytic_style_patch,
    _OFFICE_SHADOW_KERNEL,
    _edge_strips,
    _ridge_outline,
    _card_decoration,
    measure_decoration,
    _measure_icon_pad_contrast,
)
from .surface_sampling import (
    _sample_shape_style,
    _is_horz_alpha_fade,
    _unify_grid_styles,
    _sample_photo_overlay_pill,
    _measure_icon_pad_width,
)
from .containment_dag import (
    _resolve_shape_children,
    _resolve_unified_host_dag,
    _cluster_grid_siblings,
    crossing_frames,
    _ground_source_boxes,
)
from .grid_alignment import (
    _snap_box_to_sobel,
    _snap_vivid_sphere_if_present,
    _align_isomorphic_shapes,
    _anchor_shapes_to_child_ocr,
    _normalize_multicolumn_table_layout,
    _align_stacked_cards,
    _align_marks,
)
from .badge_composites import (
    _complete_photo_overlay_pills,
    _convert_dropdown_chevrons_to_icons,
    _snap_bloated_badges,
    _complete_row_icon_pads,
    _normalize_icon_pads,
    _center_oval_pedestals,
    _is_row_bar_homeplate,
    _lock_row_card_composites,
    _snap_connector_arrows,
)
from .typography_fit import (
    _eval_shape_rgba_at_point,
    _composite_ancestor_bg_rgb,
    _collect_accent_bars,
    _collect_sibling_obstacles_for_text,
    _calibrate_text_block,
)
from .scenery_and_runs import (
    _preserved_scenery_shells,
    _detect_line_multicolor_runs,
    _detect_multicolor_runs,
)
from .text_grid import (
    _font_peer_groups,
    _set_text_size,
    _lock_measured_font_sizes,
    _unify_text_siblings,
    _right_obstacle_limit_x,
    _align_text_grid,
)
from .text_deoverlap import (
    _deoverlap_sibling_texts,
    _enforce_ellipse_chord_bounds,
    _strip_glued_cjk_icon_prefixes,
    _fit_nonwrapping_single_line_texts,
    _guard_display_backings,
    _lock_sibling_kpis,
    _sync_text_styles_dict,
    _deduplicate_source_substrings,
    _guard_section_columns,
    _finalize_layout,
)
from .solver import (
    solve_style_and_layout,
    refine_and_measure,
)
from ..core.geometry import inter_area as _inter
from ..core.color_lab import rgb_to_hex as _rgb_to_hex
from ..core.color_lab import parse_hex as _parse_hex
from ..core.color_lab import rel_lum as _rel_lum
from ..core.color_lab import contrast_ratio as _contrast_ratio
from ..core.color_lab import surface_chroma_cstar as _surface_chroma_cstar
from ..core.color_lab import hls_shift as _hls_shift
from ..core.color_lab import blend_hex as _blend_hex
from ..core.color_lab import adjust_ink_for_contrast_lab as _adjust_ink_for_contrast_lab
from ..core.geometry import clip_box_preserve_extent as _clip_box
from ..core.geometry import center_in as _center_in
from ..core.geometry import container_usable_chord_x as _container_usable_chord_x
from collections.abc import Sequence
import colorsys
import copy
import hashlib
import math
import re
from statistics import median
import cv2
import numpy as np
from ..contracts import CVAnchor
from ..contracts import CVAnchorPack
from ..contracts import CleanedOCRLine
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import TextBlockSpec
from ..contracts import ThemePaletteSpec
from ..contracts import VisualAssetSpec
from .font_metrics import resolve_font_path, _load_metrics_font, measure_text_width_px, estimate_wrapped_lines

from .grid_typography import (
    _fit_grouped_text_sizes,
)
from .shape_grounding import (
    _ground_shape_anchors, _align_tier_frames, _recover_step_headers,
)
from .solver import (
    _prepare_solver_ocr, _measure_solved_shapes, _measure_text_and_bullets,
)
from .surface_sampling import (
    _measure_shape_sampling_region, _shape_sampling_masks, _sample_bar_or_arrow, _fit_container_fill_and_stroke,
)
from .text_grid import (
    _align_titles_and_cards, _align_control_labels, _align_sibling_grid_members,
)
from .text_placement import (
    _place_calibrated_text_box,
)
from .typography_fit import (
    _resolve_text_lines, _sample_text_ink_color, _fit_display_text_size, _apply_paragraph_layout,
)

__all__ = [name for name in globals() if not name.startswith("__")]
