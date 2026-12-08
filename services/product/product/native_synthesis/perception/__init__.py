"""Public perception building blocks."""
from .canvas_field import matching_logo_bounds, expand_logo_bbox_cc, measure_boundary_de2000, measure_slant_adj_px
from .cv_discovery import dark_banner_surface_bbox, build_cv_anchor_pack
from .ocr_hygiene import clean_ocr_lines
from .theme_master import extract_deck_master_and_theme


from .layerd_surface import (
    DeckIconVectorPool, LayerDStack, TextFreeSurface, build_text_free_plate,
    extract_verified_layerd_rgba, load_layerd_stack,
)
