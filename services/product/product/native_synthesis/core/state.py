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
        out['locked_fields'] = out['_locked_fields'] = copy.deepcopy(locks)
    return SlideState(out)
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

from enum import Enum
from .lineage import EntityLineage
class FieldLock(str, Enum):
    BBOX = 'bbox'
    SIZE_PT = 'size_pt'
    COLOR = 'color'
    ALIGN = 'align'
    BOLD = 'bold'
    FILL = 'fill'
    GEOMETRY = 'geometry'
    TEXT = 'text'

def normalize_lock_field(name: str) -> str:
    return 'size_pt' if name == 'font_size' else str(name.value if isinstance(name, FieldLock) else name)

class SlideState(dict):
    """Dictionary-compatible state with a single canonical lock registry."""
    def __init__(self, *args, **kwargs):
        super().__init__()
        values = dict(*args, **kwargs)
        locks = {}
        for key in ('locked_fields', '_locked_fields'):
            for identity, fields in (values.pop(key, None) or {}).items():
                locks.setdefault(identity, set()).update(fields)
        self.update(values)
        self['locked_fields'] = locks
        self.setdefault('lineage', EntityLineage())
    def __setitem__(self, key, value):
        if key in ('locked_fields', '_locked_fields'):
            value = {identity: {normalize_lock_field(f) for f in fields} for identity, fields in value.items()}
            super().__setitem__('locked_fields', value)
            super().__setitem__('_locked_fields', value)
        else:
            super().__setitem__(key, value)
    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value
    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]
    def __delitem__(self, key):
        if key in ('locked_fields', '_locked_fields'):
            self['locked_fields'] = {}
        else:
            super().__delitem__(key)
    def pop(self, key, *default):
        if key in self:
            value = self[key]
            del self[key]
            return value
        if default:
            return default[0]
        raise KeyError(key)
    def popitem(self):
        for key in reversed(self):
            if key not in ('locked_fields', '_locked_fields', 'lineage'):
                return key, self.pop(key)
        raise KeyError('SlideState has no removable fields')
    def clear(self):
        super().clear()
        self['locked_fields'] = {}
        self['lineage'] = EntityLineage()
    def __ior__(self, other):
        self.update(other)
        return self
    blueprint: NativeSlideBlueprint
    parent_of: dict[str, str]
    host_of: dict[str, str]
    shape_styles: dict[str, dict]
    text_nodes: list[dict]
    locked_fields: dict[str, set[str]]
    suppressed_shape_ids: list[str]
    suppressed_text_ids: list[str]
    lineage: EntityLineage
    blueprint = property(lambda self: self.get('blueprint'))
    parent_of = property(lambda self: self.setdefault('parent_of', {}))
    host_of = property(lambda self: self.setdefault('host_of', {}))
    shape_styles = property(lambda self: self.setdefault('shape_styles', {}))
    text_nodes = property(lambda self: self.setdefault('text_nodes', []))
    locked_fields = property(lambda self: self['locked_fields'])
    suppressed_shape_ids = property(lambda self: self.setdefault('suppressed_shape_ids', []))
    suppressed_text_ids = property(lambda self: self.setdefault('suppressed_text_ids', []))
    lineage = property(lambda self: self['lineage'])

PageSynthesisContext = SlideState
