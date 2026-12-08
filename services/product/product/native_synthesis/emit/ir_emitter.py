"""Stage 6 SlideIR 0.1 DAG-topological emitter synchronized with `scripts/ir.mjs` & `scripts/pptx_xml.py`."""
from __future__ import annotations
from .ir_normalize import normalize_ir_inputs, normalize_presentation_fonts
from .ir_nodes import serialize_ir_nodes
from .resource_staging import stage_ir_resources
from . import group_order as _helpers_group_order
from ..core.geometry import clamp_canvas_bbox as _clamp_canvas_bbox
from ..core.geometry import square_canvas_bbox as _square_canvas_bbox
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import center_in as _center_in
import copy
import numpy as np
from pathlib import Path
from ...materialize import digest, write
from ..contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint
from ..asset_cutout import _is_text_in_asset_cavity
from .. import synthesizer as _legacy_ns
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
    """Emit SlideIR from the shape/photo DAG without mutating measured state or assets."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    staged_source = _helpers_group_order._stage_source(Path(source_path), source_sha256, out_root)
    cw, ch = int(image_size[0]), int(image_size[1])
    normalized = normalize_ir_inputs(measured, asset_bundle, extracted_assets, cw, ch)
    measured = normalized['measured']
    bp = normalized['bp']
    shape_by_id = normalized['shape_by_id']
    ir_nodes, ir_evidence, ir_assets, verified_groups = serialize_ir_nodes(normalized, bg_result, out_root, cw, ch)
    bg_color = str(bg_result.get('color') or 'FFFFFF').lstrip('#').upper()
    ir = {
        'schema_version': '0.1',
        'source_image': staged_source.name,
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
    from ..data_graphics import promote_data_graphics
    promote_data_graphics(ir, bp, layout_data, ocr_lines, staged_source, promotion_report)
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
    ir = normalize_presentation_fonts([ir])[0]
    ir_path = Path(output_ir_path) if output_ir_path is not None else out_root / 'slideir.json'
    stage_ir_resources(ir, out_root, ir_path)
    write(ir_path, ir)
    return ir, ir_path
__all__ = [name for name in globals() if not name.startswith("__") and name != "_legacy_ns"]
