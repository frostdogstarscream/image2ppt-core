"""core / state implementation."""
from __future__ import annotations
from ..contracts import AssetBundle, CVAnchorPack, NativeShapeSpec, NativeSlideBlueprint
import copy
import numpy as np


def _clone_asset_record(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if k == 'shape' and hasattr(v, 'model_copy'):
            out[k] = v.model_copy(deep=True)
        elif isinstance(v, (dict, list, set)):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out

def clone_measured_state(measured: dict) -> dict:
    """Deep-clone mutable solver fields without duplicating large read-only Stage-0 boolean masks."""
    out: dict = {}
    for k, v in measured.items():
        if k in ('masks', 'ink_masks') and isinstance(v, dict):
            out[k] = dict(v)
        elif k == 'blueprint' and isinstance(v, NativeSlideBlueprint):
            out[k] = v.model_copy(deep=True)
        elif k == 'anchor_pack' and isinstance(v, CVAnchorPack):
            out[k] = v.model_copy(deep=True)
        elif k == '_asset_bundle' and isinstance(v, AssetBundle):
            out[k] = AssetBundle(
                assets=[_clone_asset_record(a) for a in v.assets],
                preserved_shell_shape_ids=list(v.preserved_shell_shape_ids),
                suppressed_shape_ids=list(v.suppressed_shape_ids),
                suppressed_text_ids=list(v.suppressed_text_ids),
                discovered_dividers=[d.model_copy(deep=True) for d in v.discovered_dividers],
            )
        elif k == 'extracted_assets' and isinstance(v, list):
            out[k] = [_clone_asset_record(a) if isinstance(a, dict) else copy.deepcopy(a) for a in v]
        elif hasattr(v, 'model_copy'):
            out[k] = v.model_copy(deep=True)
        elif isinstance(v, np.ndarray):
            out[k] = v
        else:
            out[k] = copy.deepcopy(v)
    locks = measured.get('_locked_fields') or measured.get('locked_fields')
    if locks is not None:
        out['_locked_fields'] = copy.deepcopy(locks)
        out['locked_fields'] = out['_locked_fields']
    return out

def normalize_asset_bundle(
    asset_bundle: AssetBundle | dict | list[dict] | None,
    measured: dict | None = None,
) -> AssetBundle:
    """Coerce `AssetBundle | dict | list[dict] | None` into a canonical `AssetBundle`."""
    cand = asset_bundle
    if cand is None and isinstance(measured, dict):
        cand = measured.get('_asset_bundle') or measured.get('extracted_assets')
    if isinstance(cand, AssetBundle):
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in cand.assets],
            preserved_shell_shape_ids=list(cand.preserved_shell_shape_ids),
            suppressed_shape_ids=list(cand.suppressed_shape_ids),
            suppressed_text_ids=list(cand.suppressed_text_ids),
            discovered_dividers=[
                (d.model_copy(deep=True) if isinstance(d, NativeShapeSpec) else NativeShapeSpec.model_validate(d))
                for d in cand.discovered_dividers
            ],
        )
    measured_shells = (measured or {}).get('preserved_shell_shape_ids', ())
    if isinstance(cand, dict):
        divs = []
        for d in cand.get('discovered_dividers', []) or []:
            if isinstance(d, NativeShapeSpec):
                divs.append(d.model_copy(deep=True))
            elif isinstance(d, dict):
                divs.append(NativeShapeSpec.model_validate(d))
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in (cand.get('assets') or [])],
            preserved_shell_shape_ids=list(cand.get('preserved_shell_shape_ids', measured_shells)),
            suppressed_shape_ids=[
                str(x) for x in (cand.get('suppressed_shape_ids') or cand.get('solid_fallbacks') or [])
            ],
            suppressed_text_ids=[
                str(x) for x in (cand.get('suppressed_text_ids') or cand.get('suppressed_tids') or [])
            ],
            discovered_dividers=divs,
        )
    if isinstance(cand, list):
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in cand if isinstance(a, dict)],
            preserved_shell_shape_ids=list(measured_shells),
        )
    return AssetBundle(preserved_shell_shape_ids=list(measured_shells))


from dataclasses import dataclass
from pathlib import Path

@dataclass
class PageSynthesisContext:
    """Inputs and directories shared by page synthesis stages."""
    source_rgb: np.ndarray
    source_sha256: str
    image_size: tuple[int, int]
    config: object
    work_dir: Path
    cache_dir: Path | None
