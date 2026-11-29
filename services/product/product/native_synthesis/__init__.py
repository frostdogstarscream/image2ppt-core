"""Pure-native slide reconstruction pipeline (`native_synthesis`)."""
from .contracts import (
    BackgroundSpec,
    NativeShapeSpec,
    NativeSlideBlueprint,
    RefinementPatch,
    ShapePatch,
    TextBlockSpec,
    TextPatch,
    VisualAssetSpec,
)
from .pipeline import reconstruct_deck_native, reconstruct_page_native, unpack_slide_zip

__all__ = [
    'BackgroundSpec',
    'NativeShapeSpec',
    'NativeSlideBlueprint',
    'RefinementPatch',
    'ShapePatch',
    'TextBlockSpec',
    'TextPatch',
    'VisualAssetSpec',
    'reconstruct_deck_native',
    'reconstruct_page_native',
    'unpack_slide_zip',
]
