"""Deterministic structural delivery telemetry, separate from visual acceptance."""
from itertools import combinations

from ...contracts import intersection
from ..emit.data_graphics import text_ownership
from ..calibration.text_calibration import _observed_rows


def _layout_pages(layout):
    """Normalize receipts and page maps without comparing coordinates across pages."""
    if not isinstance(layout, dict):
        raise ValueError('Office text layout must be an object map or page map')
    if 'objects' in layout:
        return _layout_pages(layout['objects'])
    if layout and all(str(key).isdigit() and isinstance(value, dict) and 'lines' not in value
                      for key, value in layout.items()):
        return [page for value in layout.values() for page in _layout_pages(value)]
    boxes = {}
    for name, record in layout.items():
        if isinstance(record, dict) and 'lines' not in record:
            raise ValueError(f'Unsupported Office text record: {name}')
        try:
            boxes[str(name)] = _observed_rows(record)
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f'Invalid Office text record: {name}') from error
    return [boxes]


def evaluate_delivery_hard_gate(measured=None, ir=None, bp_receipt=None, office_text_lines=None, *, pages=None):
    """Evaluate one page, or aggregate page-result dictionaries without hiding fallback status."""
    if pages is not None:
        results = []
        for index, page in enumerate(pages, 1):
            layout = office_text_lines if office_text_lines is not None else page.get('office_text_lines')
            if isinstance(layout, dict) and layout and all(str(key).isdigit() for key in layout):
                layout = layout.get(index, layout.get(str(index)))
            results.append(dict(page=index, **evaluate_delivery_hard_gate(
                page.get('measured', {}), page.get('ir', {}), page.get('blueprint_receipt', {}), layout)))
        if not results:
            return dict(status='FAIL', empty_deck=True, page_count=0, failed_pages=[], pages=[])
        return dict(status='PASS' if all(p['status'] == 'PASS' for p in results) else 'FAIL',
                    page_count=len(results), failed_pages=[p['page'] for p in results if p['status'] != 'PASS'],
                    pages=results)
    measured, ir, receipt = measured or {}, ir or {}, bp_receipt or {}
    active, _, invalid = text_ownership(measured, ir)
    blueprint = measured.get('blueprint')
    icons = {a.id for a in getattr(blueprint, 'visual_assets', ()) if a.asset_kind == 'icon'}
    swallowed = []
    for node in ir.get('nodes', ()):
        if node['type'] != 'image' or not (node.get('role') == 'icon' or node['id'] in icons or 'icon' in node['id'].lower()):
            continue
        for tid, text in active.items():
            box = text.get('source_text_bbox', text['bbox'])
            if box[2] * box[3] > 0 and intersection(node['bbox'], box) / (box[2] * box[3]) >= 0.35:
                swallowed.append((node['id'], tid))
    layouts = _layout_pages(office_text_lines) if office_text_lines else [{tid: [n['bbox']] for tid, n in active.items()}]
    overlaps = sorted({(a, b) for boxes in layouts for a, b in combinations(sorted(boxes), 2)
                       if any(intersection(first, second) > 0 for first in boxes[a] for second in boxes[b])})
    ready = receipt.get('status') == 'READY'
    return dict(status='PASS' if ready and not swallowed and not overlaps and not invalid else 'FAIL',
                blueprint_ready=ready, blueprint_status=receipt.get('status'), blueprint_error=receipt.get('error'),
                icon_text_swallow_ids=sorted(swallowed), rendered_text_overlap_pairs=overlaps,
                invalid_text_owner_ids=sorted(invalid))
