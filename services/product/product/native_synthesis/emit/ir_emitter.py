"""Build a SlideIR 0.1 document and stage its self-contained resources."""
from __future__ import annotations

import copy
from functools import partial
from pathlib import Path
import numpy as np
from ...materialize import digest, write
from ..contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint
from ..core.geometry import (
    center_in as _center_in, clamp_canvas_bbox as _clamp_canvas_bbox,
    inter_area as _inter_area, square_canvas_bbox as _square_canvas_bbox,
)
from ..core.suppression import _is_text_in_asset_cavity
from . import group_order as _helpers_group_order
from .data_graphics import promote_data_graphics
from .group_order import _resolve_staged_source_name, _stage_source
from .ir_normalize import normalize_ir_inputs, normalize_presentation_fonts
from .ir_nodes import serialize_ir_nodes
from .resource_staging import stage_card_resources, stage_ir_resources


def build_slide_ir_document(
    source_path: str | Path,
    source_sha256: str,
    image_size: tuple[int, int],
    target_size: tuple[int, int],
    measured: dict,
    bg_result: dict,
    extracted_assets: list[dict] | None = None,
    ocr_lines: list[dict] | None = None,
    out_dir: str | Path = '.',
    asset_bundle: AssetBundle | dict | None = None,
    layout_data: dict | None = None,
    *,
    source_image_name: str | None = None,
    source_image=None,
    promote_graphics=None,
) -> dict:
    """Build the document without writing resources or changing measured inputs."""
    name = source_image_name or _resolve_staged_source_name(source_path, source_sha256, out_dir)
    return _build_document(
        source_path, source_sha256, image_size, target_size, measured, bg_result, extracted_assets,
        ocr_lines, asset_bundle, layout_data, name, source_image, promote_graphics,
    )


def _build_document(source_path, source_sha256, image_size, target_size, measured, bg_result,
                    extracted_assets, ocr_lines, asset_bundle, layout_data, source_image_name,
                    source_image, promote_graphics, *, stage_cards_at=None):
    cw, ch = int(image_size[0]), int(image_size[1])
    normalized = normalize_ir_inputs(measured, asset_bundle, extracted_assets, cw, ch)
    measured = normalized['measured']
    bp = normalized['bp']
    shape_by_id = normalized['shape_by_id']
    if stage_cards_at is None:
        serialized = serialize_ir_nodes(normalized, bg_result, cw, ch)
    else:
        serialized = serialize_ir_nodes(normalized, bg_result, stage_cards_at, cw, ch)
    ir_nodes, ir_evidence, ir_assets, verified_groups = serialized
    bg_color = str(bg_result.get('color') or 'FFFFFF').lstrip('#').upper()
    ir = {
        'schema_version': '0.1',
        'source_image': source_image_name,
        'source_sha256': source_sha256,
        'canvas': {
            'source_px': [cw, ch],
            'target_px': [int(target_size[0]), int(target_size[1])],
        },
        'background': {
            'color': bg_color,
            **({'asset_id': bg_result['asset_id']} if bg_result.get('asset_id') else {}),
        },
        'review_status': 'source_checked',
        'review_notes': [f'{Path(source_path).name} native_synthesis reconstruction'],
        'nodes': ir_nodes,
        'evidence': ir_evidence,
        'assets': ir_assets,
        'groups': verified_groups,
        'unresolved_evidence_ids': [],
    }
    for sid,record in measured.get('decorations', {}).items():
        if record.get('diagnostic') and sid in shape_by_id:
            ir['review_notes'].append(f"{sid}: {record['diagnostic']}")
        if record.get('card_rgba') is not None and any(n['id']==sid and n['type']=='image' for n in ir_nodes):
            ir['review_notes'].append(f"{sid}: raster card with integral glow; native text retained")
    promote = promote_graphics or promote_data_graphics
    source = source_path if source_image is None else source_image
    promote(ir, bp, layout_data, ocr_lines, source)
    for node in ir['nodes']:
        calibrated = measured.get('_calibrated_tables', {}).get(node['id'])
        if node.get('type') != 'table' or calibrated is None:
            continue
        if (node.get('rows'), len(node.get('column_tracks', ())), len(node.get('row_heights', ()))) == (
            calibrated.get('rows'), len(calibrated.get('column_tracks', ())), len(calibrated.get('row_heights', ()))
        ):
            for field in ('bbox', 'column_tracks', 'row_heights', 'cell_styles'):
                if field in calibrated:
                    node[field] = copy.deepcopy(calibrated[field])
    return normalize_presentation_fonts([ir])[0]


def synthesize_slide_ir(
    source_path: str | Path,
    source_sha256: str,
    image_size: tuple[int, int],
    target_size: tuple[int, int],
    measured: dict,
    bg_result: dict,
    extracted_assets: list[dict] | None = None,
    ocr_lines: list[dict] | None = None,
    out_dir: str | Path = '.',
    asset_bundle: AssetBundle | dict | None = None,
    layout_data: dict | None = None,
    promotion_report: list[dict] | None = None,
    output_ir_path: str | Path | None = None,
) -> tuple[dict, Path]:
    """Stage source and asset bytes, then write the corresponding SlideIR document."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    staged = _stage_source(Path(source_path), source_sha256, out_root)
    promotions = []
    promote = None
    if promotion_report is not None:
        promote = partial(promote_data_graphics, promotion_report=promotions)
    ir = _build_document(
        source_path, source_sha256, image_size, target_size, measured, bg_result, extracted_assets,
        ocr_lines, asset_bundle, layout_data, staged.name, staged, promote, stage_cards_at=out_root,
    )
    ir_path = Path(output_ir_path) if output_ir_path is not None else out_root / 'slideir.json'
    stage_ir_resources(ir, out_root, ir_path)
    write(ir_path, ir)
    if promotion_report is not None:
        promotion_report.extend(promotions)
    return ir, ir_path


__all__ = [
    'build_slide_ir_document', 'synthesize_slide_ir', 'normalize_ir_inputs',
    'normalize_presentation_fonts', 'serialize_ir_nodes', 'stage_ir_resources',
    'annotations', 'copy', 'np', 'Path', 'digest', 'write', 'AssetBundle', 'NativeShapeSpec',
    'NativeSlideBlueprint', '_helpers_group_order', '_clamp_canvas_bbox', '_square_canvas_bbox',
    '_inter_area', '_center_in', '_is_text_in_asset_cavity', '_build_document',
]
