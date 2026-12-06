"""Public perception building blocks."""
from .canvas_field import matching_logo_bounds, expand_logo_bbox_cc, measure_boundary_de2000, measure_slant_adj_px
from .cv_discovery import dark_banner_surface_bbox, build_cv_anchor_pack
from .ocr_hygiene import clean_ocr_lines
from .theme_master import extract_deck_master_and_theme


def __getattr__(name):
    # LayerD uses clean-canvas routines which also consume perception helpers.
    if name in {'LayerDStack', 'TextFreeSurface', 'DeckIconVectorPool',
                'load_layerd_stack', 'build_text_free_plate', 'extract_verified_layerd_rgba'}:
        from . import layerd_surface
        return getattr(layerd_surface, name)
    raise AttributeError(name)
