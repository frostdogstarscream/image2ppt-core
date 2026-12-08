"""Public perception building blocks."""
from ...facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.canvas_field': (
        'matching_logo_bounds', 'expand_logo_bbox_cc', 'measure_boundary_de2000', 'measure_slant_adj_px',
    ),
    '.cv_discovery': ('dark_banner_surface_bbox', 'build_cv_anchor_pack'),
    '.ocr_hygiene': ('clean_ocr_lines',),
    '.theme_master': ('extract_deck_master_and_theme',),
    '.layerd_surface': (
        'DeckIconVectorPool', 'LayerDStack', 'TextFreeSurface', 'build_text_free_plate',
        'extract_verified_layerd_rgba', 'load_layerd_stack',
    ),
}, modules={
    'canvas_field': '.canvas_field',
    'badge_prefix': '.badge_prefix',
    'ocr_hygiene': '.ocr_hygiene',
    'anchor_records': '.anchor_records',
    'theme_master': '.theme_master',
    'cv_discovery': '.cv_discovery',
    'svg_pixels': '.svg_pixels',
    'icon_vector_pool': '.icon_vector_pool',
    'layerd_surface': '.layerd_surface',
    'ridge_outline': '.ridge_outline',
})
