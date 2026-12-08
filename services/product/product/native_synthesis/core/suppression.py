"""Pure ownership resolution shared by emission, review and stage boundaries."""
from .state import normalize_asset_bundle


def resolve_effective_suppressed_text_ids(measured, assets_bundle, ir_doc=None) -> set[str]:
    """Visible emitted text and text inside hollow cavities remain reviewable."""

    bundle = normalize_asset_bundle(assets_bundle, measured)
    suppressed = set(bundle.suppressed_text_ids)
    for asset in bundle.assets:
        if asset.get('is_hollow_ring'):
            for text in measured.get('text_nodes', []):
                if _is_text_in_asset_cavity(text, asset):
                    suppressed.discard(text['id'])
    if ir_doc is not None:
        suppressed.difference_update(node['id'] for node in ir_doc.get('nodes', [])
                                     if node.get('type') == 'text' and node.get('id'))
    return suppressed


def _is_text_in_asset_cavity(text, asset):
    box = (text.get('source_text_bbox') or text['bbox']) if isinstance(text, dict) else text
    x, y, w, h = asset['bbox'] if isinstance(asset, dict) else asset
    return (x + .18*w <= box[0] + .5*box[2] <= x + .82*w
            and y + .18*h <= box[1] + .5*box[3] <= y + .82*h)
