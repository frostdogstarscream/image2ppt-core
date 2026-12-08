"""Focused visual asset extraction stages and historical helper exports."""
from ...facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.text_fence': ('claimed_text_fence_mask', 'icon_fence', 'fence_rgba', 'fence_extracted_icons'),
    '.alpha_unmix': (
        '_is_multi_cjk_word', '_rounded_rect_alpha', '_measure_parallelogram_slant',
        '_parallelogram_alpha', '_fit_bg_plane', '_count_raw_cut_edge_px', '_pad_transparent',
        '_ensure_min_rgba_canvas', '_iou_box', '_is_displaced_icon_scrap', 'measure_icon_cutout_quality',
        '_unmix_fg_solid_core', '_scenic_logo_ink', '_unmix_fg_planar',
    ),
    '.widget_solid_core': (
        'duplicate_badge_icons', '_sibling_icon_bounds', '_icon_clearance',
        '_expand_asset_bbox_outward_cc', '_rasterize_shape_layer_onto', '_render_actual_parent_backing',
        'evaluate_widget_reconstruction', 'extract_solid_core_widget_png',
    ),
    '.sphere_disc_icons': (
        '_is_dark_or_vivid_surface', '_extract_sphere_white_icon', '_is_vivid_or_dark_stroke',
        '_container_inner_mask', '_extract_light_disc_icon',
    ),
    '.icon_cutout': (
        '_extract_icon_zero_clip', '_is_text_in_asset_cavity', '_annular_cutout',
        '_extract_photo_backed_icon', '_extract_dark_parent_icon', '_constrain_icon_search_to_card',
        '_mask_icon_search_obstacles', '_resolve_cutout_parent', '_match_photo_icon_region',
    ),
    '.photo_clean': (
        '_extract_embedded_ui', '_clean_photo_overlays', '_select_seed_components',
        '_filter_hero_primary_subject', '_trim_photo_border_bands', '_homologous_row_slots',
        '_unify_photo_grid_bboxes', '_discover_photo_white_icons_readonly', '_clean_hero_overlay_pills',
    ),
    '.post_alignment': (
        'lock_post_asset_alignment', '_build_decoupled_text_excl', '_align_asset_host_shapes',
    ),
    '.extractor': (
        'extract_visual_assets', '_discover_candidate_vectors', '_build_icon_finalizer',
        '_extract_ordered_candidates',
    ),
    '.extractor_helpers': (
        '_extract_asset_pixels', '_extract_widget_pixels', '_resolve_icon_host', '_emit_icon_pixels',
    ),
    '.widget_selector': ('select_widget_mode',),
    '.extraction_delivery': ('_recover_standalone_widgets', '_finalize_extraction_bundle'),
    '.extraction_preparation': (
        '_prepare_asset_sources', '_prepare_text_exclusions', '_build_asset_ownership_rules',
    ),
    '.media_extraction': (
        '_extract_embedded_pixels', '_extract_photo_pixels', '_extract_hero_pixels',
        '_extract_logo_pixels',
    ),
    '.widget_fallback': ('_measure_icon_reconstruction', '_emit_solid_widget_fallback'),
}, aliases={
    '_inter_area_box': ('..core.geometry', 'inter_area'),
    '_union_box': ('..core.geometry', 'union_box'),
    '_clip_box': ('..core.geometry', 'clip_box'),
}, modules={
    'text_fence': '.text_fence',
    'alpha_unmix': '.alpha_unmix',
    'widget_backing': '.widget_backing',
    'photo_clean': '.photo_clean',
    'widget_solid_core': '.widget_solid_core',
    'sphere_disc_icons': '.sphere_disc_icons',
    'icon_cutout': '.icon_cutout',
    'post_alignment': '.post_alignment',
    'extraction_preparation': '.extraction_preparation',
    'widget_selector': '.widget_selector',
    'extraction_delivery': '.extraction_delivery',
    'extraction_context': '.extraction_context',
    'widget_fallback': '.widget_fallback',
    'media_extraction': '.media_extraction',
    'extractor_helpers': '.extractor_helpers',
    'extractor': '.extractor',
})
