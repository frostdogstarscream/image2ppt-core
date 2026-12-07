"""Focused visual asset extraction stages and historical helper exports."""
from .text_fence import claimed_text_fence_mask, icon_fence, fence_rgba, fence_extracted_icons
from .alpha_unmix import (
    _is_multi_cjk_word,
    _rounded_rect_alpha,
    _measure_parallelogram_slant,
    _parallelogram_alpha,
    _fit_bg_plane,
    _count_raw_cut_edge_px,
    _pad_transparent,
    _ensure_min_rgba_canvas,
    _iou_box,
    _is_displaced_icon_scrap,
    measure_icon_cutout_quality,
    _unmix_fg_solid_core,
    _scenic_logo_ink,
    _unmix_fg_planar,
)
from .widget_solid_core import (
    duplicate_badge_icons,
    _sibling_icon_bounds,
    _icon_clearance,
    _expand_asset_bbox_outward_cc,
    _rasterize_shape_layer_onto,
    _render_actual_parent_backing,
    evaluate_widget_reconstruction,
    extract_solid_core_widget_png,
)
from .sphere_disc_icons import (
    _is_dark_or_vivid_surface,
    _extract_sphere_white_icon,
    _is_vivid_or_dark_stroke,
    _container_inner_mask,
    _extract_light_disc_icon,
)
from .icon_cutout import (
    _extract_icon_zero_clip,
    _is_text_in_asset_cavity,
    _annular_cutout,
)
from .photo_clean import (
    _extract_embedded_ui,
    _clean_photo_overlays,
    _select_seed_components,
    _filter_hero_primary_subject,
    _trim_photo_border_bands,
    _homologous_row_slots,
    _unify_photo_grid_bboxes,
    _discover_photo_white_icons_readonly,
)
from .post_alignment import (
    lock_post_asset_alignment,
    _build_decoupled_text_excl,
)
from .extractor import (
    extract_visual_assets,
)
from .extractor_helpers import (
    _extract_asset_pixels,
)
from ..core.geometry import inter_area as _inter_area_box, union_box as _union_box, clip_box as _clip_box
from .widget_selector import select_widget_mode
__all__ = ['select_widget_mode', 'claimed_text_fence_mask', 'icon_fence', 'fence_rgba', 'fence_extracted_icons', '_clean_hero_overlay_pills', '_is_multi_cjk_word', '_rounded_rect_alpha', '_measure_parallelogram_slant', '_parallelogram_alpha', '_fit_bg_plane', '_count_raw_cut_edge_px', '_pad_transparent', '_ensure_min_rgba_canvas', '_iou_box', '_is_displaced_icon_scrap', 'measure_icon_cutout_quality', '_unmix_fg_solid_core', '_scenic_logo_ink', '_unmix_fg_planar', 'duplicate_badge_icons', '_sibling_icon_bounds', '_icon_clearance', '_expand_asset_bbox_outward_cc', '_rasterize_shape_layer_onto', '_render_actual_parent_backing', 'evaluate_widget_reconstruction', 'extract_solid_core_widget_png', '_is_dark_or_vivid_surface', '_extract_sphere_white_icon', '_is_vivid_or_dark_stroke', '_container_inner_mask', '_extract_light_disc_icon', '_extract_icon_zero_clip', '_is_text_in_asset_cavity', '_annular_cutout', '_extract_embedded_ui', '_clean_photo_overlays', '_select_seed_components', '_filter_hero_primary_subject', '_trim_photo_border_bands', '_homologous_row_slots', '_unify_photo_grid_bboxes', '_discover_photo_white_icons_readonly', 'lock_post_asset_alignment', '_build_decoupled_text_excl', 'extract_visual_assets', '_extract_asset_pixels', '_inter_area_box', '_union_box', '_clip_box']

from .photo_clean import _clean_hero_overlay_pills
