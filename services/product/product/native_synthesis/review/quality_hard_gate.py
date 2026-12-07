"""Deterministic structural delivery telemetry, separate from visual acceptance."""
from itertools import combinations

from ...contracts import intersection
from ..emit.data_graphics import text_ownership


def evaluate_delivery_hard_gate(measured=None, ir=None, bp_receipt=None, office_text_lines=None, *, pages=None):
    """Evaluate one page, or aggregate page-result dictionaries without hiding fallback status."""
    if pages is not None:
        results = [dict(page=index, **evaluate_delivery_hard_gate(
            page.get('measured', {}), page.get('ir', {}), page.get('blueprint_receipt', {}),
            page.get('office_text_lines'))) for index, page in enumerate(pages, 1)]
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
    boxes = office_text_lines if office_text_lines else {tid: [n['bbox']] for tid, n in active.items()}
    overlaps = [(a, b) for a, b in combinations(sorted(boxes), 2)
                if any(intersection(first, second) > 0 for first in boxes[a] for second in boxes[b])]
    ready = receipt.get('status') == 'READY'
    return dict(status='PASS' if ready and not swallowed and not overlaps and not invalid else 'FAIL',
                blueprint_ready=ready, blueprint_status=receipt.get('status'), blueprint_error=receipt.get('error'),
                icon_text_swallow_ids=sorted(swallowed), rendered_text_overlap_pairs=overlaps,
                invalid_text_owner_ids=sorted(invalid))
