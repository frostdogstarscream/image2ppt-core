"""Per-asset pixel recovery; append accepted records to the supplied outputs."""
from __future__ import annotations
from .widget_selector import WidgetMode, select_widget_mode
from .extraction_context import AssetExtractionContext
from PIL import Image
from PIL import ImageDraw
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import cv2
from ...materialize import digest
from ..cv_anchors import expand_logo_bbox_cc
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

def _extract_asset_pixels(context: AssetExtractionContext | None = None, **kwargs):
    """Accept a typed context, retaining the historical keyword-only API."""
    if context is None:
        context = AssetExtractionContext(**kwargs)
    elif kwargs:
        raise TypeError('Use a context or legacy keywords, not both')
    crop = context.crop
    bw = context.bw
    bh = context.bh
    y1 = context.y1
    shape_suppression_owner = context.shape_suppression_owner
    shape_suppression_owner = {} if shape_suppression_owner is None else shape_suppression_owner
    if context.va.asset_kind == 'embedded_ui':
        rgba = _extract_embedded_ui(crop)
        Image.fromarray(rgba).save(context.png_path)
        context.extracted_assets.append({
            'id': context.va.id,
            'asset_kind': 'embedded_ui',
            'bbox': [float(context.x0), float(context.y0), float(bw), float(bh)],
            'path': context.rel_asset_path,
            'sha256': digest(context.png_path),
            'purpose': 'module',
            'raw_cut_edge_px': 0,
            'description': 'Whole embedded software/phone UI mockup',
        })

    elif context.va.asset_kind == 'photo':
        merged_erase_ids = list(dict.fromkeys([*(context.va.overlay_erase_ids or []), *((context.ap.overlay_erase_ids if context.ap else []) or [])]))
        merged_keep_boxes = [*(context.va.intrinsic_keep_bboxes or []), *((context.ap.intrinsic_keep_bboxes if context.ap else []) or [])]
        has_hosted_ui = any(
            s.role in ('subcard', 'header_pill', 'banner', 'section_tag')
            and _inter_area_box(s.bbox, [context.x0, context.y0, bw, bh]) >= 0.75 * max(1.0, s.bbox[2] * s.bbox[3])
            and (s.bbox[2] * s.bbox[3]) < 0.45 * float(bw * bh)
            for s in context.work_bp.shapes
        )
        should_clean_photo = bool(context.va.clean_overlay_text or merged_erase_ids or has_hosted_ui or context.re_mode == 'clean_photo')
        photo_bp = context.work_bp
        photo_ocr = context.cleaned_ocr
        if should_clean_photo and context.text_free_surface is not None and (context.text_free_surface.settled_ids or bool(context.text_free_surface.settled_mask.any())):
            allowed_scrub_regions = np.zeros((bh, bw), bool)
            scrub_boxes = {}
            for text in context.work_bp.text_blocks:
                if text.id in context.text_free_surface.settled_ids and not text.intrinsic:
                    box = _union_box(text.bbox, context.source_bboxes.get(text.id))
                    for line in context.cleaned_ocr:
                        if line.id in text.ocr_ids:
                            for field in ('bbox', 'raw_bbox', 'clean_bbox'):
                                box = _union_box(box, getattr(line, field, None))
                    scrub_boxes[text.id] = box
                    tx, ty, tw, th = box
                    pad = max(8, round(.24 * th))
                    allowed_scrub_regions[max(0, math.floor(ty)-pad-context.y0):max(0, math.ceil(ty+th)+pad-context.y0), max(0, math.floor(tx)-pad-context.x0):max(0, math.ceil(tx+tw)+pad-context.x0)] = True
            for logo in context.work_bp.visual_assets:
                if logo.asset_kind == 'logo' and logo.id in context.text_free_surface.settled_ids and logo.id in merged_erase_ids:
                    box = expand_logo_bbox_cc(context.source_rgb, logo.bbox)
                    scrub_boxes[logo.id] = box
                    tx, ty, tw, th = box
                    allowed_scrub_regions[max(0, math.floor(ty)-10-context.y0):max(0, math.ceil(ty+th)+10-context.y0), max(0, math.floor(tx)-10-context.x0):max(0, math.ceil(tx+tw)+10-context.x0)] = True
            applied_settled = context.text_free_surface.settled_mask[context.y0:y1, context.x0:context.x1] & allowed_scrub_regions
            for kx, ky, kw, kh in merged_keep_boxes:
                applied_settled[max(0, math.floor(ky)-context.y0):max(0, math.ceil(ky+kh)-context.y0), max(0, math.floor(kx)-context.x0):max(0, math.ceil(kx+kw)-context.x0)] = False
            crop[applied_settled] = context.text_free_surface.plate_rgb[context.y0:y1, context.x0:context.x1][applied_settled]

            def applied_covers(box):
                tx, ty, tw, th = box
                region = applied_settled[max(0, math.floor(ty)-context.y0):max(0, math.ceil(ty+th)-context.y0), max(0, math.floor(tx)-context.x0):max(0, math.ceil(tx+tw)-context.x0)]
                return bool(region.size and region.mean() >= .90)

            removed_ids = {ident for ident, box in scrub_boxes.items() if applied_covers(box)}
            photo_bp = context.work_bp.model_copy(deep=True)
            photo_bp.text_blocks = [t for t in photo_bp.text_blocks if t.id not in removed_ids]
            merged_erase_ids = [ident for ident in merged_erase_ids if ident not in removed_ids]
            photo_ocr = [line for line in context.cleaned_ocr if not applied_covers(line.clean_bbox)]
            should_clean_photo = bool(merged_erase_ids or has_hosted_ui
                or any(_inter_area_box(box, [context.x0, context.y0, bw, bh]) >= .35 * max(1.0, box[2] * box[3]) and box[2] * box[3] < .48 * bw * bh for box in context.extracted_icon_boxes)
                or any((getattr(shape, 'host_id', None) == context.va.id or context.host_of.get(shape.id) == context.va.id or shape.role in ('subcard', 'header_pill', 'banner', 'section_tag', 'circle_badge', 'dropdown_box')) and shape.bbox[2] * shape.bbox[3] < .48 * bw * bh and _inter_area_box(shape.bbox, [context.x0, context.y0, bw, bh]) >= .25 * max(1.0, shape.bbox[2] * shape.bbox[3]) for shape in photo_bp.shapes)
                or any(not item.intrinsic and _inter_area_box(item.bbox, [context.x0, context.y0, bw, bh]) > 0 for item in photo_bp.text_blocks)
                or any(not line.intrinsic_hint and _inter_area_box(line.clean_bbox, [context.x0, context.y0, bw, bh]) > 0 for line in photo_ocr))
        if should_clean_photo:
            crop = _clean_photo_overlays(
                crop,
                [context.x0, context.y0, bw, bh],
                photo_bp,
                photo_id=context.va.id,
                overlay_erase_ids=merged_erase_ids,
                intrinsic_keep_bboxes=merged_keep_boxes,
                cleaned_ocr_lines=photo_ocr,
                source_bboxes=context.source_bboxes,
                host_of=context.host_of,
                extra_icon_boxes=context.extracted_icon_boxes,
                lama_client=context.lama_client,
                clean_blueprint_icons=False,
                clean_all_overlays=bool(context.va.clean_overlay_text or context.re_mode == 'clean_photo' or has_hosted_ui),
            )
        if context.va.photo_clip in ('parallelogram_right', 'parallelogram_left'):
            slant = _measure_parallelogram_slant(crop, right_slant=(context.va.photo_clip == 'parallelogram_right'))
            alpha = _parallelogram_alpha(bw, bh, slant, right_slant=(context.va.photo_clip == 'parallelogram_right'))
            Image.fromarray(np.dstack([crop, alpha])).save(context.png_path)
            context.extracted_assets.append({
                'id': context.va.id,
                'asset_kind': 'photo',
                'bbox': [float(context.x0), float(context.y0), float(bw), float(bh)],
                'path': context.rel_asset_path,
                'sha256': digest(context.png_path),
                'purpose': 'module',
                'raw_cut_edge_px': 0,
                'description': 'Slanted scenic photo with clean edges',
            })
        else:
            Image.fromarray(crop).save(context.png_path)
            clip = context.va.photo_clip if context.va.photo_clip in ('rect', 'roundRect', 'ellipse') else 'roundRect'
            rad = context.va.corner_radius_px
            if clip == 'roundRect' and rad is None:
                rad = round(min(18.0, min(bw, bh) * 0.12), 1)
            context.extracted_assets.append({
                'id': context.va.id,
                'asset_kind': 'photo',
                'bbox': [float(context.x0), float(context.y0), float(bw), float(bh)],
                'path': context.rel_asset_path,
                'sha256': digest(context.png_path),
                'purpose': 'module',
                'clip_geometry': clip,
                **({'corner_radius_px': rad} if rad is not None else {}),
                'raw_cut_edge_px': 0,
                'description': 'Clean framed photo asset',
            })

    elif context.va.asset_kind == 'hero_cutout':
        hero_alpha: np.ndarray
        from ..layerd_surface import extract_verified_layerd_rgba
        layerd_hero = None
        if context.re_mode in (None, '', 'auto'):
            layerd_hero = extract_verified_layerd_rgba(
                context.source_rgb, [context.x0, context.y0, bw, bh],
                stack=context.text_free_surface.stack if context.text_free_surface else None,
                layer_dir=context.layer_dir, backing_rgb=context.bg_clean_rgb,
                text_excl_mask=context.text_excl, asset_kind='hero_cutout',
            )
        if layerd_hero is not None:
            hero_alpha = _filter_hero_primary_subject(layerd_hero[0][..., 3])
        elif context.matting_mod is not None:
            alpha = context.matting_mod.predict_alpha(crop)
            if alpha.shape != (bh, bw):
                alpha = cv2.resize(alpha, (bw, bh), interpolation=cv2.INTER_LINEAR)
            alpha_f = alpha.astype(np.float32)
            if float(alpha_f.max()) <= 1.5:
                alpha_f = alpha_f * 255.0
            alpha_u8 = np.clip(np.rint(alpha_f), 0, 255).astype(np.uint8)
            alpha_u8 = _filter_hero_primary_subject(alpha_u8)
            if float((alpha_u8 >= 32).mean()) >= 0.02:
                hero_alpha = alpha_u8
            else:
                rgba_h, _ = _unmix_fg_planar(crop, tight_crop=False)
                hero_alpha = _filter_hero_primary_subject(rgba_h[..., 3])
        else:
            rgba_h, _ = _unmix_fg_planar(crop, tight_crop=False)
            hero_alpha = _filter_hero_primary_subject(rgba_h[..., 3])

        from .photo_clean import _clean_hero_overlay_pills
        crop = _clean_hero_overlay_pills(crop, hero_alpha, [context.x0, context.y0, bw, bh], context.icon_blueprint, context.suppressed_shape_ids, lama_client=context.lama_client)
        panel_mask = np.zeros((bh, bw), dtype=bool)
        for p_sh in context.work_bp.shapes:
            p_st = context.work_styles.get(p_sh.id, {})
            is_panel_role = p_sh.role in ('card', 'subcard', 'banner', 'header_pill') and getattr(p_sh, 'fill_mode', 'solid') != 'none'
            is_solid_outer = (
                p_sh.role == 'outer_group_frame'
                and p_st.get('fill', 'none') != 'none'
                and float(p_st.get('fill_opacity', 1.0)) >= 0.45
                and p_sh.bbox[3] <= bh * 0.48
            )
            if (
                (is_panel_role or is_solid_outer)
                and p_sh.bbox[1] >= context.y0 + bh * 0.48
                and p_sh.bbox[2] >= bw * 0.30
            ):
                px0_p = p_sh.bbox[0] - float(context.x0) - 5.0
                py0_p = p_sh.bbox[1] - float(context.y0) - 5.0
                px1_p = p_sh.bbox[0] - float(context.x0) + p_sh.bbox[2] + 5.0
                py1_p = p_sh.bbox[1] - float(context.y0) + p_sh.bbox[3] + 5.0
                if px1_p > 0.0 and py1_p > 0.0 and px0_p < bw and py0_p < bh:
                    pm_img = Image.new('L', (bw, bh), 0)
                    pdr = ImageDraw.Draw(pm_img)
                    if p_sh.geometry == 'ellipse':
                        pdr.ellipse([px0_p, py0_p, px1_p, py1_p], fill=255)
                    elif 'round' in (p_sh.geometry or '').lower():
                        prad = max(2.0, min(p_sh.bbox[2], p_sh.bbox[3]) * 0.14)
                        pdr.rounded_rectangle([px0_p, py0_p, px1_p, py1_p], radius=prad, fill=255)
                    else:
                        pdr.rectangle([px0_p, py0_p, px1_p, py1_p], fill=255)
                    panel_mask |= (np.array(pm_img, dtype=np.uint8) >= 128)
        if panel_mask.any():
            hero_alpha = np.where(panel_mask, 0, hero_alpha).astype(np.uint8)

        vis_y = np.nonzero(hero_alpha >= 12)[0]
        if len(vis_y) > 0:
            new_bh = max(4, min(bh, int(vis_y.max()) + 3))
            if new_bh < bh:
                crop = crop[:new_bh, :]
                hero_alpha = hero_alpha[:new_bh, :]
                bh = new_bh
                y1 = context.y0 + bh
        context.hero_fg_mask[context.y0:y1, context.x0:context.x1] |= (hero_alpha >= 96)
        hero_rgba, hero_box = _ensure_min_rgba_canvas(
            np.dstack([crop, hero_alpha]), (context.x0, context.y0, bw, bh), (context.w_img, context.h_img), min_side=14,
        )
        Image.fromarray(hero_rgba).save(context.png_path)
        context.extracted_assets.append({
            'id': context.va.id,
            'asset_kind': 'hero_cutout',
            'bbox': [float(value) for value in hero_box],
            'path': context.rel_asset_path,
            'sha256': digest(context.png_path),
            'purpose': 'module',
            'raw_cut_edge_px': 0,
            'description': 'Standalone subject illustration cutout',
        })

    elif context.va.asset_kind == 'logo':
        close_logo_holes = context.re_mode in ('solid_core_png', 'solid_composite_png') or bool(context.va.is_composite_widget)
        raw_logo_rgba, logo_raw_cut = _unmix_fg_solid_core(crop, close_enclosed_holes=close_logo_holes)
        if (raw_logo_rgba[..., 3] >= 16).any():
            padded_logo, (lx, ly, lw, lh) = _pad_transparent(raw_logo_rgba, (context.x0, context.y0, bw, bh), (context.w_img, context.h_img), pad_px=2)
        else:
            padded_logo = np.dstack([crop, np.full((bh, bw), 255, dtype=np.uint8)])
            lx, ly, lw, lh = context.x0, context.y0, bw, bh
        if (
            context.work_bp.background.mode == 'scenery_cleanplate'
            and not close_logo_holes
            and np.mean(raw_logo_rgba[..., 3] >= 12) > 0.60
        ):
            scenic = _scenic_logo_ink(context.source_rgb, (context.x0, context.y0, bw, bh))
            if scenic is not None:
                padded_logo, (lx, ly, lw, lh) = scenic
        padded_logo, (lx, ly, lw, lh) = _ensure_min_rgba_canvas(padded_logo, (lx, ly, lw, lh), (context.w_img, context.h_img), min_side=14)
        cand_logo_bb = [float(lx), float(ly), float(lw), float(lh)]
        # Deduplicate adjacent brand logo specs that merged onto the same expanded bbox (`IoU >= 0.75`, e.g. P10 `a_logo_cm` + `a_logo_5g`)
        dup_logo_idx = next(
            (
                idx_a for idx_a, prev_a in enumerate(context.extracted_assets)
                if prev_a.get('asset_kind') == 'logo' and _iou_box(cand_logo_bb, prev_a['bbox']) >= 0.75
            ),
            None,
        )
        if dup_logo_idx is not None:
            prev_logo = context.extracted_assets[dup_logo_idx]
            prev_area = float(prev_logo['bbox'][2]) * float(prev_logo['bbox'][3])
            if float(lw * lh) > prev_area * 1.03:
                Image.fromarray(padded_logo).save(context.png_path)
                context.quality_by_id[context.va.id] = {'raw_cut_edge_px': int(logo_raw_cut)}
                context.extracted_assets[dup_logo_idx] = {
                    'id': context.va.id,
                    'asset_kind': 'logo',
                    'bbox': cand_logo_bb,
                    'path': context.rel_asset_path,
                    'sha256': digest(context.png_path),
                    'purpose': 'module',
                    'raw_cut_edge_px': int(logo_raw_cut),
                    'description': 'Solid-core transparent brand logo',
                }
            return
        Image.fromarray(padded_logo).save(context.png_path)
        context.quality_by_id[context.va.id] = {'raw_cut_edge_px': int(logo_raw_cut)}
        context.extracted_assets.append({
            'id': context.va.id,
            'asset_kind': 'logo',
            'bbox': cand_logo_bb,
            'path': context.rel_asset_path,
            'sha256': digest(context.png_path),
            'purpose': 'module',
            'raw_cut_edge_px': int(logo_raw_cut),
            'description': 'Solid-core transparent brand logo',
        })

    else:  # icon & composite small widgets
        ic_cx = context.va.bbox[0] + context.va.bbox[2] * 0.5
        ic_cy = context.va.bbox[1] + context.va.bbox[3] * 0.5
        pid = context.work_parent_of.get(context.va.id)
        p_sh = context.icon_shapes.get(pid) if pid else None
        encl = [
            s
            for s in context.icon_blueprint.shapes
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
        declared_pad = context.icon_shapes.get(context.va.parent_id)
        if declared_pad and declared_pad.role == 'subcard' and max(declared_pad.bbox[2:]) <= 140:
            pad_source = context.source_bboxes.get(declared_pad.id, declared_pad.bbox)
            if _inter_area_box(context.base_box, pad_source) >= 0.55 * context.base_box[2] * context.base_box[3]:
                p_sh = declared_pad

        is_dd_chevron = context.va.id.startswith('va_dd_') or (
            p_sh is not None
            and p_sh.role == 'dropdown_box'
            and ic_cx >= p_sh.bbox[0] + p_sh.bbox[2] * 0.65
        )
        in_scenic_photo = (
            (p_sh is None or p_sh.role == 'outer_group_frame' or p_sh.role == 'card')
            and any(
                _inter_area_box(context.va.bbox, pb) > 0.0
                and (p_sh is None or p_sh.role == 'outer_group_frame' or (p_sh.bbox[2] * p_sh.bbox[3]) > 1.5 * (pb[2] * pb[3]))
                for pb in context.photo_boxes
            )
        )
        is_standalone_childless_widget = (
            not is_dd_chevron
            and not in_scenic_photo
            and p_sh is not None
            and select_widget_mode(p_sh, (context.w_img, context.h_img),
                                   has_text=context._has_regular_child_text(p_sh.id, p_sh.bbox, has_icon_asset=True),
                                   reconstruction_suspect=True) == WidgetMode.SOLID_COMPOSITE_PNG
        )
        # Always attempt `_extract_icon_zero_clip` FIRST unless Stage 5 explicitly forced `solid_core_png` / `solid_composite_png`
        composite_pad = False
        pad_source = context.source_bboxes.get(p_sh.id, p_sh.bbox) if p_sh else None
        if (
            p_sh
            and p_sh.role == 'subcard'
            and max(p_sh.bbox[2:]) <= 140
            and (
                context.va.parent_id == p_sh.id
                or _inter_area_box(context.base_box, p_sh.bbox) >= 0.55 * context.base_box[2] * context.base_box[3]
            )
            and not context._has_regular_child_text(p_sh.id, pad_source, has_icon_asset=True)
        ):
            composite_pad = any(_inter_area_box(pad_source, photo) > 0 for photo in context.photo_boxes)
            if not composite_pad and context.work_bp.background.mode == 'scenery_cleanplate':
                bx, by, bw, bh = map(round, pad_source)
                tile = context.source_rgb[by : by + bh, bx : bx + bw]
                predicted = _render_actual_parent_backing((bx, by, bw, bh), context.source_rgb, context.work_bp, context.work_styles)
                clear = ~context.text_excl[by : by + bh, bx : bx + bw].copy()
                ix, iy, iw, ih = map(round, context.base_box)
                clear[max(0, iy - by) : max(0, iy + ih - by), max(0, ix - bx) : max(0, ix + iw - bx)] = False
                composite_pad = clear.any() and np.abs(tile.astype(float) - predicted)[clear].mean() > 2.2
        explicit_solid_patch = composite_pad or context.re_mode in ('solid_core_png', 'solid_composite_png')
        prefer_solid_hint = explicit_solid_patch or bool(context.va.is_composite_widget)

        ic_excl = context.text_excl.copy()
        iy_c = max(0, min(context.h_img - 1, int(round(ic_cy))))
        ix_c = max(0, min(context.w_img - 1, int(round(ic_cx))))
        if not context.hero_fg_mask[iy_c, ix_c]:
            ic_excl = ic_excl | context.hero_fg_mask
        for sx, sy, sw, sh in context.sibling_boxes:
            ic_excl[max(0, math.floor(sy)-2):math.ceil(sy+sh)+2,
                    max(0, math.floor(sx)-2):math.ceil(sx+sw)+2] = True
        for edge, limit in context.limits.items():
            v = round(limit)
            if edge == 'top_limit_y':
                ic_excl[: max(0, v)] = True
            elif edge == 'bottom_limit_y':
                ic_excl[max(0, v) :] = True
            elif edge == 'left_limit_x':
                ic_excl[:, : max(0, v)] = True
            else:
                ic_excl[:, max(0, v) :] = True
        if context.peer_slot and context.ap is None:
            px, py, pw, ph = context.peer_slot
            if any(context.base_box[k] > 1.2 * context.peer_slot[k] for k in (2, 3)) or np.allclose(context.base_box, context.peer_slot):
                ic_excl[: max(0, round(py) - 2)] = True
                ic_excl[max(0, round(py + ph) + 2) :] = True
                ic_excl[:, : max(0, round(px) - 2)] = True
                ic_excl[:, max(0, round(px + pw) + 2) :] = True

        extra_pad_arg = int(round(context.ap.pad_px)) if (context.ap is not None and context.ap.pad_px is not None) else (
            16 if context.re_mode in ('padded_cc', 'reextract_padded') else 0
        )
        res_ic = None
        if context.re_mode in (None, '', 'auto') and not explicit_solid_patch:
            from ..layerd_surface import extract_verified_layerd_rgba
            b_icon = _render_actual_parent_backing((context.x0, context.y0, bw, bh), context.source_rgb, context.work_bp, context.work_styles, bg_clean_rgb=context.bg_clean_rgb)
            layerd_icon = extract_verified_layerd_rgba(
                context.source_rgb, [context.x0, context.y0, bw, bh],
                stack=context.text_free_surface.stack if context.text_free_surface else None,
                layer_dir=context.layer_dir,
                backing_rgb=np.clip(np.rint(b_icon), 0, 255).astype('uint8'),
                text_excl_mask=ic_excl,
            )
            if layerd_icon is not None:
                rgba_layer, box_layer = _pad_transparent(layerd_icon[0], (context.x0, context.y0, bw, bh), (context.w_img, context.h_img), pad_px=2)
                res_ic = (rgba_layer, box_layer, 0)
        if res_ic is None and not explicit_solid_patch:
            res_ic = _extract_icon_zero_clip(
                context.source_rgb,
                context.source_lab,
                context.va,
                context.icon_blueprint,
                context.work_parent_of,
                context.icon_shapes,
                context.work_styles,
                ic_excl,
                context.photo_boxes,
                context.raw_discovered_dividers,
                bg_clean_rgb=context.bg_clean_rgb,
                extra_cc_pad=extra_pad_arg,
                sibling_limits=context.sibling_limits,
            )
            if res_ic is not None:
                if float((res_ic[0][..., 3] >= 32).mean()) < 0.03 or _is_displaced_icon_scrap(res_ic[1], context.base_box):
                    res_ic = None

        # Quantitative Reconstruction Error Gate (`evaluate_widget_reconstruction`)
        need_solid_fallback = explicit_solid_patch or (res_ic is None and not is_dd_chevron and not in_scenic_photo)
        gate_report: dict = {}

        if res_ic is not None and not explicit_solid_patch and not is_dd_chevron and not in_scenic_photo:
            rgba_cand, (fx_c, fy_c, fw_c, fh_c), raw_cut_c = res_ic
            if is_standalone_childless_widget and p_sh is not None and p_sh.role == 'circle_badge':
                # Evaluate strictly inside central 0.78*R core of `p_sh` (excluding outer white ring & adjacent row-card overlap!)
                p_src_b = context._resolve_seed_bbox(p_sh.id, p_sh.bbox, getattr(p_sh, 'anchor_id', None), getattr(p_sh, 'merge_anchor_ids', ()))
                ex0_g, ey0_g = max(0, int(round(p_src_b[0]))), max(0, int(round(p_src_b[1])))
                ex1_g, ey1_g = min(context.w_img, int(round(p_src_b[0] + p_src_b[2]))), min(context.h_img, int(round(p_src_b[1] + p_src_b[3])))
                ew_g, eh_g = max(4, ex1_g - ex0_g), max(4, ey1_g - ey0_g)
                gy_s, gx_s = np.mgrid[ey0_g:ey0_g + eh_g, ex0_g:ex0_g + ew_g]
                scx_p = p_sh.bbox[0] + p_sh.bbox[2] * 0.5
                scy_p = p_sh.bbox[1] + p_sh.bbox[3] * 0.5
                srad_p = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5 * 0.76
                outside_core = np.hypot(gx_s - scx_p, gy_s - scy_p) > max(6.0, srad_p)
                eval_excl_sph = ic_excl.copy()
                eval_excl_sph[ey0_g:ey0_g + eh_g, ex0_g:ex0_g + ew_g] |= outside_core

                b_outer = _render_actual_parent_backing(
                    (ex0_g, ey0_g, ew_g, eh_g), context.source_rgb, context.work_bp, context.work_styles,
                    bg_clean_rgb=context.bg_clean_rgb, exclude_shape_ids={p_sh.id},
                )
                comp_with_badge = _rasterize_shape_layer_onto(b_outer, (ex0_g, ey0_g, ew_g, eh_g), p_sh, context.work_styles.get(p_sh.id))
                ix0_g, iy0_g = max(ex0_g, fx_c), max(ey0_g, fy_c)
                ix1_g, iy1_g = min(ex0_g + ew_g, fx_c + fw_c), min(ey0_g + eh_g, fy_c + fh_c)
                if ix1_g > ix0_g and iy1_g > iy0_g:
                    sub_ic = rgba_cand[iy0_g - fy_c:iy1_g - fy_c, ix0_g - fx_c:ix1_g - fx_c].astype(np.float32)
                    a_ic = sub_ic[..., 3:4] / 255.0
                    sl = comp_with_badge[iy0_g - ey0_g:iy1_g - ey0_g, ix0_g - ex0_g:ix1_g - ex0_g]
                    comp_with_badge[iy0_g - ey0_g:iy1_g - ey0_g, ix0_g - ex0_g:ix1_g - ex0_g] = sub_ic[..., :3] * a_ic + sl * (1.0 - a_ic)
                gate_report = evaluate_widget_reconstruction(
                    comp_with_badge,
                    [ex0_g, ey0_g, ew_g, eh_g],
                    [ex0_g, ey0_g, ew_g, eh_g],
                    context.source_rgb,
                    b_outer,
                    text_ink_mask=eval_excl_sph,
                    raw_cut_edge_px=raw_cut_c,
                )
                # Keep native sphere + crisp white icon when `raw_cut_c == 0`, unless sphere interior color is severely inverted/mismatched (`P03` white `FCFDFF` spheres)
                if not gate_report['passed'] and not gate_report.get('empty_source'):
                    if raw_cut_c > 0 or gate_report['fg_recon_mae'] > 28.0 or gate_report['de2000_p90'] > 22.0:
                        need_solid_fallback = True
            else:
                eval_excl = ic_excl
                if p_sh is not None and p_sh.role != 'outer_group_frame':
                    cr_g = context.work_styles.get(p_sh.id, {}).get('corner_radius_px')
                    if cr_g is None and p_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                        cr_g = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5
                    p_in_g = _container_inner_mask(p_sh, 0, 0, context.w_img, context.h_img, inset_px=1, corner_radius_px=cr_g)
                    if p_in_g.any():
                        eval_excl = ic_excl | (~p_in_g)
                eval_b = _union_box(context.va.bbox, [fx_c, fy_c, fw_c, fh_c])
                ex0_g, ey0_g = max(0, int(round(eval_b[0]))), max(0, int(round(eval_b[1])))
                ex1_g, ey1_g = min(context.w_img, int(round(eval_b[0] + eval_b[2]))), min(context.h_img, int(round(eval_b[1] + eval_b[3])))
                ew_g, eh_g = max(4, ex1_g - ex0_g), max(4, ey1_g - ey0_g)
                b_parent = _render_actual_parent_backing(
                    (ex0_g, ey0_g, ew_g, eh_g), context.source_rgb, context.work_bp, context.work_styles,
                    bg_clean_rgb=context.bg_clean_rgb,
                )
                gate_report = evaluate_widget_reconstruction(
                    rgba_cand,
                    [fx_c, fy_c, fw_c, fh_c],
                    [ex0_g, ey0_g, ew_g, eh_g],
                    context.source_rgb,
                    b_parent,
                    text_ink_mask=eval_excl,
                    raw_cut_edge_px=raw_cut_c,
                )
                if not gate_report.get('passed', True) and not gate_report.get('empty_source') and (
                    prefer_solid_hint or raw_cut_c > 0 or gate_report.get('fg_recon_mae', 0.0) > 20.0
                ):
                    need_solid_fallback = True

        if need_solid_fallback and not is_dd_chevron:
            # 1. Whole childless badge fallback (`P03` spheres / `cb_bad` fallback)
            if composite_pad or (
                is_standalone_childless_widget
                and p_sh is not None
                and (p_sh.role == 'circle_badge' or p_sh.id in context.shape_recon_suspect or explicit_solid_patch)
            ):
                p_src_b = context._resolve_seed_bbox(p_sh.id, p_sh.bbox, getattr(p_sh, 'anchor_id', None), getattr(p_sh, 'merge_anchor_ids', ()))
                if composite_pad:
                    p_src_b = list(context.source_bboxes.get(p_sh.id, p_sh.bbox))
                sc_fb = extract_solid_core_widget_png(
                    context.source_rgb,
                    p_src_b,
                    context.work_bp,
                    context.work_styles,
                    bg_clean_rgb=context.bg_clean_rgb,
                    exclude_shape_ids={p_sh.id},
                    text_excl=context.text_excl if composite_pad else ic_excl,
                    bounds_clip_box=p_src_b if composite_pad else None,
                    badge_corner_radius=(
                        context.work_styles.get(p_sh.id, {}).get('corner_radius_px', 0) if composite_pad else None
                    ),
                    is_circle_badge=(p_sh.role == 'circle_badge'),
                )
                if sc_fb is not None:
                    rgba_fb, (fx, fy, fw, fh), sc_meta = sc_fb
                    rgba_fb, (fx, fy, fw, fh) = _ensure_min_rgba_canvas(rgba_fb, (fx, fy, fw, fh), (context.w_img, context.h_img), min_side=14)
                    Image.fromarray(rgba_fb).save(context.png_path)
                    if p_sh.id not in context.suppressed_shape_ids:
                        context.suppressed_shape_ids.append(p_sh.id)
                    shape_suppression_owner[p_sh.id] = context.va.id
                    if context.lineage is not None:
                        context.lineage.record(p_sh.id, context.va.id, 'solid_png')
                    context.handled_shape_widgets.add(p_sh.id)
                    context._suppress_icon_duplicate_texts([float(fx), float(fy), float(fw), float(fh)], context.va.id)
                    context.extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
                    context.quality_by_id[context.va.id] = {**gate_report, **sc_meta, 'mode': 'solid_badge_fallback'}
                    context.extracted_assets.append(
                        {
                            'id': context.va.id,
                            'asset_kind': 'icon',
                            'bbox': [float(fx), float(fy), float(fw), float(fh)],
                            'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                            'path': context.rel_asset_path,
                            'sha256': digest(context.png_path),
                            'purpose': 'module',
                            'raw_cut_edge_px': int(sc_meta.get('raw_cut_edge_px', 0)),
                            'is_composite_widget': True,
                            'description': (
                                'Composite badge with glyph'
                                if composite_pad
                                else 'Solid circle_badge fallback icon'
                            ),
                        }
                    )
                    return

            # 2. Composite icon sub-widget fallback inside text-bearing pill/card (keeps pill & text 100% native, masking parent walls!)
            clip_bounds = p_sh.bbox if (p_sh is not None and p_sh.role in ('header_pill', 'banner', 'subcard', 'dropdown_box')) else None
            cont_in_sub: np.ndarray | None = None
            if p_sh is not None and p_sh.role != 'outer_group_frame':
                cr_s = context.work_styles.get(p_sh.id, {}).get('corner_radius_px')
                if cr_s is None and p_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                    cr_s = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5
                cont_in_sub = _container_inner_mask(p_sh, 0, 0, context.w_img, context.h_img, inset_px=1, corner_radius_px=cr_s)
            if clip_bounds is not None and p_sh is not None:
                r_txts = [
                    t.bbox[0] - 2.0 for t in context.work_bp.text_blocks
                    if context.work_parent_of.get(t.id) == p_sh.id and t.bbox[0] >= context.va.bbox[0] + context.va.bbox[2] * 0.70
                ]
                if r_txts:
                    clip_bounds = [clip_bounds[0], clip_bounds[1], max(12.0, min(r_txts) - clip_bounds[0]), clip_bounds[3]]
            if context.sibling_limits:
                sx, sy, sw, sh = clip_bounds or [0, 0, context.w_img, context.h_img]
                left = max(sx, context.sibling_limits.get('left_limit_x', 0))
                top = max(sy, context.sibling_limits.get('top_limit_y', 0))
                right = min(sx + sw, context.sibling_limits.get('right_limit_x', context.w_img))
                bottom = min(sy + sh, context.sibling_limits.get('bottom_limit_y', context.h_img))
                clip_bounds = [left, top, right - left, bottom - top]
            sc_sub = extract_solid_core_widget_png(
                context.source_rgb,
                context.va.bbox,
                context.work_bp,
                context.work_styles,
                bg_clean_rgb=context.bg_clean_rgb,
                text_excl=ic_excl,
                container_inner_mask=cont_in_sub,
                bounds_clip_box=clip_bounds,
            )
            if sc_sub is not None and int(sc_sub[2].get('raw_cut_edge_px', 0)) <= 4:
                sc_rgba, (sx_f, sy_f, sw_f, sh_f), sc_meta = sc_sub
                sc_rgba, (sx_f, sy_f, sw_f, sh_f) = _ensure_min_rgba_canvas(sc_rgba, (sx_f, sy_f, sw_f, sh_f), (context.w_img, context.h_img), min_side=14)
                accept_sc = ((res_ic is None) or explicit_solid_patch or prefer_solid_hint or int(sc_meta.get('raw_cut_edge_px', 0)) < (raw_cut_c if res_ic else 999)) and not _is_displaced_icon_scrap((sx_f, sy_f, sw_f, sh_f), context.base_box)
                if accept_sc:
                    Image.fromarray(sc_rgba).save(context.png_path)
                    context._suppress_icon_duplicate_texts([float(sx_f), float(sy_f), float(sw_f), float(sh_f)], context.va.id)
                    context.extracted_icon_boxes.append([float(sx_f), float(sy_f), float(sw_f), float(sh_f)])
                    context.quality_by_id[context.va.id] = {**gate_report, **sc_meta, 'mode': 'solid_core_subwidget'}
                    context.extracted_assets.append({
                        'id': context.va.id,
                        'asset_kind': 'icon',
                        'bbox': [float(sx_f), float(sy_f), float(sw_f), float(sh_f)],
                        'raw_bbox': [float(sx_f), float(sy_f), float(sw_f), float(sh_f)],
                        'path': context.rel_asset_path,
                        'sha256': digest(context.png_path),
                        'purpose': 'module',
                        'raw_cut_edge_px': int(sc_meta.get('raw_cut_edge_px', 0)),
                        'description': 'Solid-core composite widget icon',
                    })
                    return

            # 3. Circular textured thumbnail / photo-icon fallback inside card (`P08 a_p1i..p4i`)
            if res_ic is None and bw >= 28 and bh >= 28 and 0.65 <= (bw / max(1.0, float(bh))) <= 1.55:
                thumb_std = float(crop.astype(np.float32).std())
                if thumb_std >= 16.0:
                    sc_thumb = extract_solid_core_widget_png(
                        context.source_rgb,
                        context.va.bbox,
                        context.work_bp,
                        context.work_styles,
                        bg_clean_rgb=context.bg_clean_rgb,
                        text_excl=ic_excl,
                        is_circle_badge=(abs(bw - bh) <= 0.25 * max(bw, bh)),
                    )
                    if sc_thumb is not None:
                        t_rgba, (tx_f, ty_f, tw_f, th_f), t_meta = sc_thumb
                        t_rgba, (tx_f, ty_f, tw_f, th_f) = _ensure_min_rgba_canvas(t_rgba, (tx_f, ty_f, tw_f, th_f), (context.w_img, context.h_img), min_side=14)
                        Image.fromarray(t_rgba).save(context.png_path)
                        context.extracted_icon_boxes.append([float(tx_f), float(ty_f), float(tw_f), float(th_f)])
                        context.quality_by_id[context.va.id] = {**gate_report, **t_meta, 'mode': 'solid_thumb_fallback'}
                        context.extracted_assets.append({
                            'id': context.va.id,
                            'asset_kind': 'icon',
                            'bbox': [float(tx_f), float(ty_f), float(tw_f), float(th_f)],
                            'raw_bbox': [float(tx_f), float(ty_f), float(tw_f), float(th_f)],
                            'path': context.rel_asset_path,
                            'sha256': digest(context.png_path),
                            'purpose': 'module',
                            'raw_cut_edge_px': int(t_meta.get('raw_cut_edge_px', 0)),
                            'description': 'Solid circular thumbnail icon',
                        })
                        return

        if res_ic is None:
            if context.va.id.startswith('va_dd_'):
                scale = 4
                cw_d, ch_d = 16, 12
                hi = Image.new('RGBA', (cw_d * scale, ch_d * scale), (0, 0, 0, 0))
                ddr = ImageDraw.Draw(hi)
                pts = [(3 * scale, 3 * scale), (8 * scale, 8 * scale), (13 * scale, 3 * scale)]
                ddr.line(pts, fill=(31, 41, 55, 255), width=2 * scale, joint='curve')
                lo = hi.resize((cw_d, ch_d), Image.Resampling.LANCZOS)
                sub_b = (int(round(context.va.bbox[0])), int(round(context.va.bbox[1])), cw_d, ch_d)
                rgba_dd, (fx_d, fy_d, fw_d, fh_d) = _pad_transparent(np.array(lo, dtype=np.uint8), sub_b, (context.w_img, context.h_img), pad_px=2)
                rgba_dd, (fx_d, fy_d, fw_d, fh_d) = _ensure_min_rgba_canvas(rgba_dd, (fx_d, fy_d, fw_d, fh_d), (context.w_img, context.h_img), min_side=14)
                Image.fromarray(rgba_dd).save(context.png_path)
                context.extracted_icon_boxes.append([float(fx_d), float(fy_d), float(fw_d), float(fh_d)])
                context.extracted_assets.append({
                    'id': context.va.id,
                    'asset_kind': 'icon',
                    'bbox': [float(fx_d), float(fy_d), float(fw_d), float(fh_d)],
                    'raw_bbox': [float(fx_d), float(fy_d), float(fw_d), float(fh_d)],
                    'path': context.rel_asset_path,
                    'sha256': digest(context.png_path),
                    'purpose': 'module',
                    'raw_cut_edge_px': 0,
                    'description': 'Crisp synthesized dropdown chevron icon',
                })
            return

        rgba, (fx, fy, fw, fh), raw_cut_ic = res_ic
        rgba, (fx, fy, fw, fh) = _ensure_min_rgba_canvas(rgba, (fx, fy, fw, fh), (context.w_img, context.h_img), min_side=14)
        if float((rgba[..., 3] < 8).mean()) >= 0.935:
            return
        context._suppress_icon_duplicate_texts([float(fx), float(fy), float(fw), float(fh)], context.va.id)

        # Optional monochrome custom vectorization (`svec-*`) with strict contrast & `fg_recon_mae <= 5.5` gate
        allow_vec = context.re_mode not in ('disable_vectorize', 'solid_core_png', 'solid_composite_png')
        fg_frac = float((rgba[..., 3] >= 64).mean())
        if allow_vec and min(fw, fh) >= 24 and max(fw, fh) <= 135 and fg_frac >= 0.30 and raw_cut_ic == 0:
            b_vec = _render_actual_parent_backing(
                (fx, fy, fw, fh), context.source_rgb, context.work_bp, context.work_styles, bg_clean_rgb=context.bg_clean_rgb,
            )
            bg_tile = np.clip(np.rint(b_vec), 0, 255).astype(np.uint8)
            vec = try_vectorize_monochrome_icon(
                rgba,
                context.source_rgb[fy:fy + fh, fx:fx + fw],
                bg_tile,
                [float(fx), float(fy), float(fw), float(fh)],
                shape_id=f'svec-{context.va.id}',
                z=1,
            )
            if vec is not None:
                context.vector_shapes.append(vec)
                if context.lineage is not None:
                    context.lineage.record(context.va.id, vec.id, 'vector_custom')
                context.extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
                context.quality_by_id[context.va.id] = {**gate_report, 'mode': 'vector_icon', 'raw_cut_edge_px': 0}
                context.extracted_assets.append({
                    'id': context.va.id,
                    'asset_kind': 'vector_icon',
                    'bbox': [float(fx), float(fy), float(fw), float(fh)],
                    'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                    'raw_cut_edge_px': 0,
                    'shape': vec,
                })
                return

        Image.fromarray(rgba).save(context.png_path)
        context.extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
        context.quality_by_id[context.va.id] = {**gate_report, 'mode': 'rgba_icon', 'raw_cut_edge_px': int(raw_cut_ic)}
        context.extracted_assets.append({
            'id': context.va.id,
            'asset_kind': 'icon',
            'bbox': [float(fx), float(fy), float(fw), float(fh)],
            'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
            'path': context.rel_asset_path,
            'sha256': digest(context.png_path),
            'purpose': 'module',
            'raw_cut_edge_px': int(raw_cut_ic),
            'description': 'Color-unmixed transparent icon',
        })
