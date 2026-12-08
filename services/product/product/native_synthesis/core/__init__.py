"""Public core building blocks."""
from ...facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.color_lab': (
        'rgb_to_hex', 'hex_to_rgb', 'rgb_to_lab', 'lab_to_rgb', 'lab_chroma', 'delta_e_cie2000',
        'delta_e_rgb', 'parse_hex', 'rel_lum', 'contrast_ratio', 'surface_chroma_cstar', 'hls_shift',
        'blend_hex', 'adjust_ink_for_contrast_lab', 'contrast_ratio_rgb',
    ),
    '.geometry': (
        'inter_area', 'iou', 'center_in', 'clip_box', 'box_mask', 'ioa', 'clip_xywh', 'union_box',
        'union_boxes', 'clamp_canvas_bbox', 'square_canvas_bbox', 'container_usable_chord_x',
        'clip_box_preserve_size', 'clip_box_preserve_extent',
    ),
    '.state': ('clone_measured_state', 'normalize_asset_bundle', 'PageSynthesisContext'),
    '.ink_masks': (
        'build_pixel_fg_ink_mask', 'build_shape_surface_excl_mask', 'sample_clean_surface_rgb_lab',
    ),
}, modules={
    'color_lab': '.color_lab',
    'geometry': '.geometry',
    'lineage': '.lineage',
    'state': '.state',
    'ink_masks': '.ink_masks',
    'planar_fit': '.planar_fit',
    'units': '.units',
    'suppression': '.suppression',
})
