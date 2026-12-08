"""Pure-native slide reconstruction pipeline (`native_synthesis`)."""
from ..facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.contracts': (
        'BackgroundSpec', 'NativeShapeSpec', 'NativeSlideBlueprint', 'RefinementPatch', 'ShapePatch',
        'TextBlockSpec', 'TextPatch', 'VisualAssetSpec',
    ),
    '.pipeline': ('reconstruct_deck_native', 'reconstruct_page_native', 'unpack_slide_zip'),
})
