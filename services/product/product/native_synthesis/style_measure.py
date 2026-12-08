"""Backward-compatible facade for the focused style/layout implementation."""

import product.native_synthesis.style_layout as _layout
from .style_layout import *  # noqa: F403 -- includes historical underscore helpers
from .style_layout import __all__

from .style_layout import (
    badge_composites as _badge_composites, containment_dag as _containment_dag,
    decorations as _decorations, display_backings as _display_backings,
    font_metrics as _font_metrics, grid_alignment as _grid_alignment,
    grid_typography as _grid_typography, photo_pills as _photo_pills,
    scenery_and_runs as _scenery_and_runs, shape_grounding as _shape_grounding,
    solver as _solver, surface_sampling as _surface_sampling,
    table_alignment as _table_alignment, text_deoverlap as _text_deoverlap,
    text_grid as _text_grid, text_placement as _text_placement,
    typography_fit as _typography_fit, typography_primitives as _typography_primitives,
)
from ..facade import install_facade as _install_facade
_modules = (
    _layout,
    _badge_composites, _containment_dag, _decorations, _display_backings, _font_metrics,
    _grid_alignment, _grid_typography, _photo_pills, _scenery_and_runs, _shape_grounding, _solver,
    _surface_sampling, _table_alignment, _text_deoverlap, _text_grid, _text_placement,
    _typography_fit, _typography_primitives,
)
_consumers = ('review.patch_apply', 'orchestration.stage_adapters', 'orchestration.bg_refresh', 'calibration.office_loop')
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
