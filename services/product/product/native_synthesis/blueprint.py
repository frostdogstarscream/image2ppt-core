"""Backward-compatible imports for blueprint."""

from .core.geometry import union_boxes as _union_boxes
from .core.geometry import clip_box_preserve_size as _clip_box
from .core.geometry import inter_area as _inter_area
from .core.geometry import iou as _iou
from .core.geometry import center_in as _center_in
from .planning.sanitize_rules import _release_sibling_anchor_collisions
from .planning.sanitize_rules import _correct_domain_ocr
from .planning.guide_render import _draw_labeled_box
from .planning.guide_render import render_guide_image
from .planning.guide_render import _compact_ocr_context
from .planning.guide_render import _compact_anchor_pack_context
from .planning.guide_render import _load_static_master_mask
from .planning.sanitize_rules import _is_valid_ocr_typo_fix
from .planning.sanitize_rules import has_visible_ellipse_surface
from .planning.sanitize_rules import _is_clean_overlay_card_surface
from .planning.sanitize_rules import _trim_text_bbox_against_obstacles
from .planning.sanitize_rules import _ground_compact_children
from .planning.sanitize_rules import rejects_anchor_geometry
from .planning.blueprint_sanitize import sanitize_blueprint
from .planning.sanitize_rules import _is_ocr_covered_by_clean_texts
from .planning.blueprint_vlm import _unwrap_blueprint_payload
from .planning.blueprint_vlm import _is_empty_blueprint
from .planning.blueprint_vlm import _build_deterministic_fallback_blueprint
from .planning.blueprint_vlm import extract_blueprint
from .planning.sanitize_rules import _rescue_visual_surfaces
from .planning.guide_render import BLUEPRINT_SYSTEM_PROMPT
from ..vlm_provider import vision_actor

from .planning import (
    blueprint_sanitize as _blueprint_sanitize, blueprint_vlm as _blueprint_vlm,
    column_split as _column_split, container_envelope as _container_envelope,
    deck_harmonizer as _deck_harmonizer, guide_render as _guide_render,
    sanitize_rules as _sanitize_rules, sanitize_text as _sanitize_text,
)
from ..facade import install_facade as _install_facade
_modules = (
    _blueprint_sanitize, _blueprint_vlm, _column_split, _container_envelope, _deck_harmonizer,
    _guide_render, _sanitize_rules, _sanitize_text,
)
_install_facade(__name__, _modules)
