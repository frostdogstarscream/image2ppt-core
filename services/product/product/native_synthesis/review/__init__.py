"""Focused review implementation modules."""
from ...facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.patch_geometry': (
        '_box_edge_strength', '_matches_cv_anchor', '_apply_shape_corrections',
        '_apply_text_corrections',
    ),
}, modules={
    'patch_geometry': '.patch_geometry',
})
