"""Typed per-asset inputs and explicit output accumulators. Shared buffers are read-only by contract."""
from dataclasses import dataclass, fields
from typing import Any, Callable
from pathlib import Path
from types import ModuleType
import numpy as np
from ..contracts import AssetPatch, CleanedOCRLine, NativeShapeSpec, NativeSlideBlueprint, VisualAssetSpec
from ..core.lineage import EntityLineage


@dataclass(frozen=True)
class AssetExtractionContext:
    """Legacy flat constructor retained for callers passing the original keywords."""
    crop: np.ndarray | None
    bw: int
    bh: int
    y1: int
    _has_regular_child_text: Callable
    _resolve_seed_bbox: Callable
    _suppress_icon_duplicate_texts: Callable
    ap: AssetPatch | None
    base_box: list[float]
    bg_clean_rgb: np.ndarray | None
    cleaned_ocr: list[CleanedOCRLine]
    # Explicit mutable outputs; shared source buffers above remain read-only.
    extracted_assets: list[dict]
    extracted_icon_boxes: list[list[float]]
    h_img: int
    handled_shape_widgets: set[str]
    hero_fg_mask: np.ndarray | None
    host_of: dict | None
    icon_blueprint: NativeSlideBlueprint
    icon_shapes: dict[str, NativeShapeSpec]
    lama_client: Callable | None
    layer_dir: str | Path | None
    limits: dict | None
    matting_mod: ModuleType | None
    peer_slot: list[float] | None
    photo_boxes: list[list[float]]
    png_path: Path
    quality_by_id: dict | None
    raw_discovered_dividers: list
    re_mode: str
    rel_asset_path: str
    shape_recon_suspect: set[str]
    sibling_boxes: list[list[float]] | None
    sibling_limits: dict | None
    source_bboxes: dict | None
    source_lab: np.ndarray | None
    source_rgb: np.ndarray | None
    suppressed_shape_ids: list
    text_excl: np.ndarray | None
    text_free_surface: Any
    va: VisualAssetSpec
    vector_shapes: list
    w_img: int
    work_bp: NativeSlideBlueprint
    work_parent_of: dict | None
    work_styles: dict | None
    x0: int
    x1: int
    y0: int
    shape_suppression_owner: dict | None = None
    lineage: EntityLineage | None = None


@dataclass(frozen=True)
class SlideExtractionInputs:
    _has_regular_child_text: Callable
    _resolve_seed_bbox: Callable
    _suppress_icon_duplicate_texts: Callable
    bg_clean_rgb: np.ndarray | None
    cleaned_ocr: list[CleanedOCRLine]
    h_img: int
    host_of: dict | None
    icon_blueprint: NativeSlideBlueprint
    icon_shapes: dict[str, NativeShapeSpec]
    lama_client: Callable | None
    layer_dir: str | Path | None
    matting_mod: ModuleType | None
    photo_boxes: list[list[float]]
    shape_recon_suspect: set[str]
    source_bboxes: dict | None
    source_lab: np.ndarray | None
    source_rgb: np.ndarray | None
    text_excl: np.ndarray | None
    text_free_surface: Any
    w_img: int
    work_bp: NativeSlideBlueprint
    work_parent_of: dict | None
    work_styles: dict | None


@dataclass(frozen=True)
class AssetTarget:
    va: VisualAssetSpec
    ap: AssetPatch | None
    base_box: list[float]
    re_mode: str
    limits: dict | None
    peer_slot: list[float] | None
    sibling_boxes: list[list[float]] | None
    sibling_limits: dict | None
    crop: np.ndarray | None
    x0: int
    x1: int
    y0: int
    y1: int
    bw: int
    bh: int
    png_path: Path
    rel_asset_path: str


@dataclass(frozen=True)
class ExtractionOutputs:
    extracted_assets: list[dict]
    extracted_icon_boxes: list[list[float]]
    handled_shape_widgets: set[str]
    hero_fg_mask: np.ndarray | None
    quality_by_id: dict | None
    raw_discovered_dividers: list
    shape_suppression_owner: dict | None
    suppressed_shape_ids: list
    vector_shapes: list
    lineage: EntityLineage | None


@dataclass(frozen=True)
class PixelExtraction:
    slide: SlideExtractionInputs
    target: AssetTarget
    outputs: ExtractionOutputs

    @classmethod
    def from_legacy(cls, context):
        def group(record_type):
            return record_type(**{field.name: getattr(context, field.name) for field in fields(record_type)})
        return cls(group(SlideExtractionInputs), group(AssetTarget), group(ExtractionOutputs))

    def legacy_keywords(self):
        return {**vars(self.slide), **vars(self.target), **vars(self.outputs)}
