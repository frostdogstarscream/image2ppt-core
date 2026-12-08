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

from .photo_clean import _clean_hero_overlay_pills

from .extraction_delivery import (
    _recover_standalone_widgets, _finalize_extraction_bundle,
)
from .extraction_preparation import (
    _prepare_asset_sources, _prepare_text_exclusions, _build_asset_ownership_rules,
)
from .extractor import (
    _discover_candidate_vectors, _build_icon_finalizer, _extract_ordered_candidates,
)
from .extractor_helpers import (
    _extract_widget_pixels, _resolve_icon_host, _emit_icon_pixels,
)
from .icon_cutout import (
    _extract_photo_backed_icon, _extract_dark_parent_icon, _constrain_icon_search_to_card,
    _mask_icon_search_obstacles, _resolve_cutout_parent, _match_photo_icon_region,
)
from .media_extraction import (
    _extract_embedded_pixels, _extract_photo_pixels, _extract_hero_pixels, _extract_logo_pixels,
)
from .post_alignment import (
    _align_asset_host_shapes,
)
from .widget_fallback import (
    _measure_icon_reconstruction, _emit_solid_widget_fallback,
)

__all__ = [name for name in globals() if not name.startswith("__")]
