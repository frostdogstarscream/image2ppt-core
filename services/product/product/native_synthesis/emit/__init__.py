"""Focused emit implementation modules."""
from ...facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.ir_emitter': ('build_slide_ir_document', 'synthesize_slide_ir'),
    '.resource_staging': ('stage_ir_resources', 'encode_card_resource', 'stage_card_resources'),
}, modules={
    'data_graphics': '.data_graphics',
    'group_order': '.group_order',
    'resource_staging': '.resource_staging',
    'ir_normalize': '.ir_normalize',
    'ir_nodes': '.ir_nodes',
    'ir_emitter': '.ir_emitter',
    'compiler_bridge': '.compiler_bridge',
})
