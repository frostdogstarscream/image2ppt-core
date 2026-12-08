"""Per-asset pixel recovery; append accepted records to the supplied outputs."""
from __future__ import annotations
from .widget_fallback import (
    _emit_solid_widget_fallback, _measure_icon_reconstruction,
)
from .media_extraction import (
    _extract_photo_pixels, _extract_hero_pixels, _extract_logo_pixels, _extract_embedded_pixels,
)
from ..perception.canvas_field import expand_logo_bbox_cc
from ..perception.layerd_surface import extract_verified_layerd_rgba
from .widget_selector import WidgetMode, select_widget_mode
from .extraction_context import AssetExtractionContext, PixelExtraction
from PIL import Image
from PIL import ImageDraw
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import cv2
from ...materialize import digest
import math
import numpy as np
from ...adapters.vector_icons import try_vectorize_monochrome_icon
from .photo_clean import _clean_photo_overlays
from .sphere_disc_icons import _container_inner_mask
from .alpha_unmix import _ensure_min_rgba_canvas
from .photo_clean import _extract_embedded_ui
from .icon_cutout import _extract_icon_zero_clip
from .photo_clean import _filter_hero_primary_subject
from .alpha_unmix import _iou_box
from .alpha_unmix import _is_displaced_icon_scrap
from .alpha_unmix import _measure_parallelogram_slant
from .alpha_unmix import _pad_transparent
from .alpha_unmix import _parallelogram_alpha
from .widget_solid_core import _rasterize_shape_layer_onto
from .widget_solid_core import _render_actual_parent_backing
from .alpha_unmix import _scenic_logo_ink
from .alpha_unmix import _unmix_fg_planar
from .alpha_unmix import _unmix_fg_solid_core
from .widget_solid_core import evaluate_widget_reconstruction
from .widget_solid_core import extract_solid_core_widget_png

def _extract_asset_pixels(context: PixelExtraction | AssetExtractionContext | None = None, **kwargs):
    """Accept a typed context, retaining the historical keyword-only API."""
    if context is None:
        context = AssetExtractionContext(**kwargs)
    elif kwargs:
        raise TypeError('Use a context or legacy keywords, not both')
    if isinstance(context, AssetExtractionContext):
        context = PixelExtraction.from_legacy(context)
    kind = context.target.va.asset_kind
    if kind == 'embedded_ui':
        _extract_embedded_pixels(context)
    elif kind == 'photo':
        _extract_photo_pixels(context)
    elif kind == 'hero_cutout':
        _extract_hero_pixels(context)
    elif kind == 'logo':
        _extract_logo_pixels(context)
    else:
        _extract_widget_pixels(context)


def _extract_widget_pixels(context):
    crop = context.target.crop
    bw = context.target.bw
    bh = context.target.bh
    shape_suppression_owner = context.outputs.shape_suppression_owner
    if shape_suppression_owner is None:
        shape_suppression_owner = {}
    ic_cx, ic_cy, p_sh, is_dd_chevron, in_scenic_photo, is_standalone_childless_widget, composite_pad, bw, bh, explicit_solid_patch, prefer_solid_hint = _resolve_icon_host(
        context, bw, bh,
    )

    ic_excl = context.slide.text_excl.copy()
    iy_c = max(0, min(context.slide.h_img - 1, int(round(ic_cy))))
    ix_c = max(0, min(context.slide.w_img - 1, int(round(ic_cx))))
    if not context.outputs.hero_fg_mask[iy_c, ix_c]:
        ic_excl = ic_excl | context.outputs.hero_fg_mask
    for sx, sy, sw, sh in context.target.sibling_boxes:
        ic_excl[max(0, math.floor(sy)-2):math.ceil(sy+sh)+2,
                max(0, math.floor(sx)-2):math.ceil(sx+sw)+2] = True
    for edge, limit in context.target.limits.items():
        v = round(limit)
        if edge == 'top_limit_y':
            ic_excl[: max(0, v)] = True
        elif edge == 'bottom_limit_y':
            ic_excl[max(0, v) :] = True
        elif edge == 'left_limit_x':
            ic_excl[:, : max(0, v)] = True
        else:
            ic_excl[:, max(0, v) :] = True
    if context.target.peer_slot and context.target.ap is None:
        px, py, pw, ph = context.target.peer_slot
        if any(context.target.base_box[k] > 1.2 * context.target.peer_slot[k] for k in (2, 3)) or np.allclose(context.target.base_box, context.target.peer_slot):
            ic_excl[: max(0, round(py) - 2)] = True
            ic_excl[max(0, round(py + ph) + 2) :] = True
            ic_excl[:, : max(0, round(px) - 2)] = True
            ic_excl[:, max(0, round(px + pw) + 2) :] = True

    extra_pad_arg = int(round(context.target.ap.pad_px)) if (context.target.ap is not None and context.target.ap.pad_px is not None) else (
        16 if context.target.re_mode in ('padded_cc', 'reextract_padded') else 0
    )
    res_ic = None
    if context.target.re_mode in (None, '', 'auto') and not explicit_solid_patch:
        b_icon = _render_actual_parent_backing((context.target.x0, context.target.y0, bw, bh), context.slide.source_rgb, context.slide.work_bp, context.slide.work_styles, bg_clean_rgb=context.slide.bg_clean_rgb)
        layerd_icon = extract_verified_layerd_rgba(
            context.slide.source_rgb, [context.target.x0, context.target.y0, bw, bh],
            stack=context.slide.text_free_surface.stack if context.slide.text_free_surface else None,
            layer_dir=context.slide.layer_dir,
            backing_rgb=np.clip(np.rint(b_icon), 0, 255).astype('uint8'),
            text_excl_mask=ic_excl,
        )
        if layerd_icon is not None:
            rgba_layer, box_layer = _pad_transparent(layerd_icon[0], (context.target.x0, context.target.y0, bw, bh), (context.slide.w_img, context.slide.h_img), pad_px=2)
            res_ic = (rgba_layer, box_layer, 0)
    if res_ic is None and not explicit_solid_patch:
        res_ic = _extract_icon_zero_clip(
            context.slide.source_rgb,
            context.slide.source_lab,
            context.target.va,
            context.slide.icon_blueprint,
            context.slide.work_parent_of,
            context.slide.icon_shapes,
            context.slide.work_styles,
            ic_excl,
            context.slide.photo_boxes,
            context.outputs.raw_discovered_dividers,
            bg_clean_rgb=context.slide.bg_clean_rgb,
            extra_cc_pad=extra_pad_arg,
            sibling_limits=context.target.sibling_limits,
        )
        if res_ic is not None:
            if float((res_ic[0][..., 3] >= 32).mean()) < 0.03 or _is_displaced_icon_scrap(res_ic[1], context.target.base_box):
                res_ic = None

    # Quantitative Reconstruction Error Gate (`evaluate_widget_reconstruction`)
    need_solid_fallback = explicit_solid_patch or (res_ic is None and not is_dd_chevron and not in_scenic_photo)
    gate_report: dict = {}

    gate_report, need_solid_fallback = _measure_icon_reconstruction(
        res_ic, explicit_solid_patch, is_dd_chevron, in_scenic_photo, is_standalone_childless_widget,
        p_sh, context, ic_excl, gate_report, need_solid_fallback, prefer_solid_hint,
    )
    if _emit_solid_widget_fallback(
        need_solid_fallback, is_dd_chevron, composite_pad, is_standalone_childless_widget, p_sh,
        context, explicit_solid_patch, ic_excl, shape_suppression_owner, gate_report, res_ic,
        prefer_solid_hint, bw, bh, crop,
    ):
        return
    return _emit_icon_pixels(res_ic, context, gate_report)


def _resolve_icon_host(context, bw, bh):
    ic_cx = context.target.va.bbox[0] + context.target.va.bbox[2] * 0.5
    ic_cy = context.target.va.bbox[1] + context.target.va.bbox[3] * 0.5
    pid = context.slide.work_parent_of.get(context.target.va.id)
    p_sh = context.slide.icon_shapes.get(pid) if pid else None
    encl = [
        s
        for s in context.slide.icon_blueprint.shapes
        if s.bbox[0] - 8.0 <= ic_cx <= s.bbox[0] + s.bbox[2] + 8.0
        and s.bbox[1] - 8.0 <= ic_cy <= s.bbox[1] + s.bbox[3] + 8.0
    ]
    encl.sort(key=lambda s: s.bbox[2] * s.bbox[3])
    if p_sh is None:
        p_sh = encl[0] if encl else None
    elif (
        encl
        and encl[0].id != p_sh.id
        and encl[0].role in ('circle_badge', 'subcard', 'header_pill', 'banner', 'section_tag')
        and (encl[0].bbox[2] * encl[0].bbox[3]) < 0.55 * (p_sh.bbox[2] * p_sh.bbox[3])
    ):
        p_sh = encl[0]

    # A layout snap can move a pad away from its glyph. Ground the
    # declared parent in its source pixels before falling back to containment.
    declared_pad = context.slide.icon_shapes.get(context.target.va.parent_id)
    if declared_pad and declared_pad.role == 'subcard' and max(declared_pad.bbox[2:]) <= 140:
        pad_source = context.slide.source_bboxes.get(declared_pad.id, declared_pad.bbox)
        if _inter_area_box(context.target.base_box, pad_source) >= 0.55 * context.target.base_box[2] * context.target.base_box[3]:
            p_sh = declared_pad

    is_dd_chevron = context.target.va.id.startswith('va_dd_') or (
        p_sh is not None
        and p_sh.role == 'dropdown_box'
        and ic_cx >= p_sh.bbox[0] + p_sh.bbox[2] * 0.65
    )
    in_scenic_photo = (
        (p_sh is None or p_sh.role == 'outer_group_frame' or p_sh.role == 'card')
        and any(
            _inter_area_box(context.target.va.bbox, pb) > 0.0
            and (p_sh is None or p_sh.role == 'outer_group_frame' or (p_sh.bbox[2] * p_sh.bbox[3]) > 1.5 * (pb[2] * pb[3]))
            for pb in context.slide.photo_boxes
        )
    )
    is_standalone_childless_widget = (
        not is_dd_chevron
        and not in_scenic_photo
        and p_sh is not None
        and select_widget_mode(p_sh, (context.slide.w_img, context.slide.h_img),
                               has_text=context.slide._has_regular_child_text(p_sh.id, p_sh.bbox, has_icon_asset=True),
                               reconstruction_suspect=True) == WidgetMode.SOLID_COMPOSITE_PNG
    )
    # Always attempt `_extract_icon_zero_clip` FIRST unless Stage 5 explicitly forced `solid_core_png` / `solid_composite_png`
    composite_pad = False
    pad_source = context.slide.source_bboxes.get(p_sh.id, p_sh.bbox) if p_sh else None
    if (
        p_sh
        and p_sh.role == 'subcard'
        and max(p_sh.bbox[2:]) <= 140
        and (
            context.target.va.parent_id == p_sh.id
            or _inter_area_box(context.target.base_box, p_sh.bbox) >= 0.55 * context.target.base_box[2] * context.target.base_box[3]
        )
        and not context.slide._has_regular_child_text(p_sh.id, pad_source, has_icon_asset=True)
    ):
        composite_pad = any(_inter_area_box(pad_source, photo) > 0 for photo in context.slide.photo_boxes)
        if not composite_pad and context.slide.work_bp.background.mode == 'scenery_cleanplate':
            bx, by, bw, bh = map(round, pad_source)
            tile = context.slide.source_rgb[by : by + bh, bx : bx + bw]
            predicted = _render_actual_parent_backing((bx, by, bw, bh), context.slide.source_rgb, context.slide.work_bp, context.slide.work_styles)
            clear = ~context.slide.text_excl[by : by + bh, bx : bx + bw].copy()
            ix, iy, iw, ih = map(round, context.target.base_box)
            clear[max(0, iy - by) : max(0, iy + ih - by), max(0, ix - bx) : max(0, ix + iw - bx)] = False
            composite_pad = clear.any() and np.abs(tile.astype(float) - predicted)[clear].mean() > 2.2
    explicit_solid_patch = composite_pad or context.target.re_mode in ('solid_core_png', 'solid_composite_png')
    prefer_solid_hint = explicit_solid_patch or bool(context.target.va.is_composite_widget)
    return ic_cx, ic_cy, p_sh, is_dd_chevron, in_scenic_photo, is_standalone_childless_widget, composite_pad, bw, bh, explicit_solid_patch, prefer_solid_hint


def _emit_icon_pixels(res_ic, context, gate_report):
    if res_ic is None:
        if context.target.va.id.startswith('va_dd_'):
            scale = 4
            cw_d, ch_d = 16, 12
            hi = Image.new('RGBA', (cw_d * scale, ch_d * scale), (0, 0, 0, 0))
            ddr = ImageDraw.Draw(hi)
            pts = [(3 * scale, 3 * scale), (8 * scale, 8 * scale), (13 * scale, 3 * scale)]
            ddr.line(pts, fill=(31, 41, 55, 255), width=2 * scale, joint='curve')
            lo = hi.resize((cw_d, ch_d), Image.Resampling.LANCZOS)
            sub_b = (int(round(context.target.va.bbox[0])), int(round(context.target.va.bbox[1])), cw_d, ch_d)
            rgba_dd, (fx_d, fy_d, fw_d, fh_d) = _pad_transparent(np.array(lo, dtype=np.uint8), sub_b, (context.slide.w_img, context.slide.h_img), pad_px=2)
            rgba_dd, (fx_d, fy_d, fw_d, fh_d) = _ensure_min_rgba_canvas(rgba_dd, (fx_d, fy_d, fw_d, fh_d), (context.slide.w_img, context.slide.h_img), min_side=14)
            Image.fromarray(rgba_dd).save(context.target.png_path)
            context.outputs.extracted_icon_boxes.append([float(fx_d), float(fy_d), float(fw_d), float(fh_d)])
            context.outputs.extracted_assets.append({
                'id': context.target.va.id,
                'asset_kind': 'icon',
                'bbox': [float(fx_d), float(fy_d), float(fw_d), float(fh_d)],
                'raw_bbox': [float(fx_d), float(fy_d), float(fw_d), float(fh_d)],
                'path': context.target.rel_asset_path,
                'sha256': digest(context.target.png_path),
                'purpose': 'module',
                'raw_cut_edge_px': 0,
                'description': 'Crisp synthesized dropdown chevron icon',
            })
        return

    rgba, (fx, fy, fw, fh), raw_cut_ic = res_ic
    rgba, (fx, fy, fw, fh) = _ensure_min_rgba_canvas(rgba, (fx, fy, fw, fh), (context.slide.w_img, context.slide.h_img), min_side=14)
    if float((rgba[..., 3] < 8).mean()) >= 0.935:
        return
    context.slide._suppress_icon_duplicate_texts([float(fx), float(fy), float(fw), float(fh)], context.target.va.id)

    # Optional monochrome custom vectorization (`svec-*`) with strict contrast & `fg_recon_mae <= 5.5` gate
    allow_vec = context.target.re_mode not in ('disable_vectorize', 'solid_core_png', 'solid_composite_png')
    fg_frac = float((rgba[..., 3] >= 64).mean())
    if allow_vec and min(fw, fh) >= 24 and max(fw, fh) <= 135 and fg_frac >= 0.30 and raw_cut_ic == 0:
        b_vec = _render_actual_parent_backing(
            (fx, fy, fw, fh), context.slide.source_rgb, context.slide.work_bp, context.slide.work_styles, bg_clean_rgb=context.slide.bg_clean_rgb,
        )
        bg_tile = np.clip(np.rint(b_vec), 0, 255).astype(np.uint8)
        vec = try_vectorize_monochrome_icon(
            rgba,
            context.slide.source_rgb[fy:fy + fh, fx:fx + fw],
            bg_tile,
            [float(fx), float(fy), float(fw), float(fh)],
            shape_id=f'svec-{context.target.va.id}',
            z=1,
        )
        if vec is not None:
            context.outputs.vector_shapes.append(vec)
            if context.outputs.lineage is not None:
                context.outputs.lineage.record(context.target.va.id, vec.id, 'vector_custom')
            context.outputs.extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
            context.outputs.quality_by_id[context.target.va.id] = {**gate_report, 'mode': 'vector_icon', 'raw_cut_edge_px': 0}
            context.outputs.extracted_assets.append({
                'id': context.target.va.id,
                'asset_kind': 'vector_icon',
                'bbox': [float(fx), float(fy), float(fw), float(fh)],
                'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                'raw_cut_edge_px': 0,
                'shape': vec,
            })
            return

    Image.fromarray(rgba).save(context.target.png_path)
    context.outputs.extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
    context.outputs.quality_by_id[context.target.va.id] = {**gate_report, 'mode': 'rgba_icon', 'raw_cut_edge_px': int(raw_cut_ic)}
    context.outputs.extracted_assets.append({
        'id': context.target.va.id,
        'asset_kind': 'icon',
        'bbox': [float(fx), float(fy), float(fw), float(fh)],
        'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
        'path': context.target.rel_asset_path,
        'sha256': digest(context.target.png_path),
        'purpose': 'module',
        'raw_cut_edge_px': int(raw_cut_ic),
        'description': 'Color-unmixed transparent icon',
    })
