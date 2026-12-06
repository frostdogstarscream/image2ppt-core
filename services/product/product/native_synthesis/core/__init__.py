"""Public core building blocks."""
from .color_lab import rgb_to_hex, hex_to_rgb, rgb_to_lab, lab_to_rgb, lab_chroma, delta_e_cie2000, delta_e_rgb, parse_hex, rel_lum, contrast_ratio, surface_chroma_cstar, hls_shift, blend_hex, adjust_ink_for_contrast_lab, contrast_ratio_rgb
from .geometry import inter_area, iou, center_in, clip_box, box_mask, ioa, clip_xywh, union_box, union_boxes, clamp_canvas_bbox, square_canvas_bbox, container_usable_chord_x, clip_box_preserve_size, clip_box_preserve_extent
from .state import clone_measured_state, normalize_asset_bundle, PageSynthesisContext
from .ink_masks import build_pixel_fg_ink_mask, build_shape_surface_excl_mask, sample_clean_surface_rgb_lab
