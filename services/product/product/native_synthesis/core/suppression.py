"""Pure ownership resolution shared by emission, review and stage boundaries."""
from .state import normalize_asset_bundle


def resolve_effective_suppressed_text_ids(measured, assets_bundle, ir_doc=None) -> set[str]:
    """Visible emitted text and text inside hollow cavities remain reviewable."""
    from ..assets.icon_cutout import _is_text_in_asset_cavity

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
