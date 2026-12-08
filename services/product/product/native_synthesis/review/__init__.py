"""Focused review implementation modules."""

from .patch_geometry import (
    _box_edge_strength, _matches_cv_anchor, _apply_shape_corrections, _apply_text_corrections,
)

__all__ = [
    'patch_geometry', '_box_edge_strength', '_matches_cv_anchor', '_apply_shape_corrections',
    '_apply_text_corrections',
]
