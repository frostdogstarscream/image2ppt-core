"""Recover photo, foreground, logo and embedded UI pixels."""
from __future__ import annotations
from ..perception.canvas_field import expand_logo_bbox_cc
from ..perception.layerd_surface import extract_verified_layerd_rgba
from PIL import Image
from PIL import ImageDraw
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import cv2
from ...materialize import digest
import math
import numpy as np
from .photo_clean import _clean_photo_overlays
from .alpha_unmix import _ensure_min_rgba_canvas
from .photo_clean import _extract_embedded_ui
from .photo_clean import _filter_hero_primary_subject
from .alpha_unmix import _iou_box
from .alpha_unmix import _measure_parallelogram_slant
from .alpha_unmix import _pad_transparent
from .alpha_unmix import _parallelogram_alpha
from .alpha_unmix import _scenic_logo_ink
from .alpha_unmix import _unmix_fg_planar
from .alpha_unmix import _unmix_fg_solid_core


def _extract_embedded_pixels(context):
    crop = context.target.crop
    bw = context.target.bw
    bh = context.target.bh
    rgba = _extract_embedded_ui(crop)
    Image.fromarray(rgba).save(context.target.png_path)
    context.outputs.extracted_assets.append({
        'id': context.target.va.id,
        'asset_kind': 'embedded_ui',
        'bbox': [float(context.target.x0), float(context.target.y0), float(bw), float(bh)],
        'path': context.target.rel_asset_path,
        'sha256': digest(context.target.png_path),
        'purpose': 'module',
        'raw_cut_edge_px': 0,
        'description': 'Whole embedded software/phone UI mockup',
    })


def _extract_photo_pixels(context):
    crop = context.target.crop
    bw = context.target.bw
    bh = context.target.bh
    y1 = context.target.y1
    merged_erase_ids = list(dict.fromkeys([*(context.target.va.overlay_erase_ids or []), *((context.target.ap.overlay_erase_ids if context.target.ap else []) or [])]))
    merged_keep_boxes = [*(context.target.va.intrinsic_keep_bboxes or []), *((context.target.ap.intrinsic_keep_bboxes if context.target.ap else []) or [])]
    has_hosted_ui = any(
        s.role in ('subcard', 'header_pill', 'banner', 'section_tag')
        and _inter_area_box(s.bbox, [context.target.x0, context.target.y0, bw, bh]) >= 0.75 * max(1.0, s.bbox[2] * s.bbox[3])
        and (s.bbox[2] * s.bbox[3]) < 0.45 * float(bw * bh)
        for s in context.slide.work_bp.shapes
    )
    should_clean_photo = bool(context.target.va.clean_overlay_text or merged_erase_ids or has_hosted_ui or context.target.re_mode == 'clean_photo')
    photo_bp = context.slide.work_bp
    photo_ocr = context.slide.cleaned_ocr
    if should_clean_photo and context.slide.text_free_surface is not None and (context.slide.text_free_surface.settled_ids or bool(context.slide.text_free_surface.settled_mask.any())):
        allowed_scrub_regions = np.zeros((bh, bw), bool)
        scrub_boxes = {}
        for text in context.slide.work_bp.text_blocks:
            if text.id in context.slide.text_free_surface.settled_ids and not text.intrinsic:
                box = _union_box(text.bbox, context.slide.source_bboxes.get(text.id))
                for line in context.slide.cleaned_ocr:
                    if line.id in text.ocr_ids:
                        for field in ('bbox', 'raw_bbox', 'clean_bbox'):
                            box = _union_box(box, getattr(line, field, None))
                scrub_boxes[text.id] = box
                tx, ty, tw, th = box
                pad = max(8, round(.24 * th))
                allowed_scrub_regions[max(0, math.floor(ty)-pad-context.target.y0):max(0, math.ceil(ty+th)+pad-context.target.y0), max(0, math.floor(tx)-pad-context.target.x0):max(0, math.ceil(tx+tw)+pad-context.target.x0)] = True
        for logo in context.slide.work_bp.visual_assets:
            if logo.asset_kind == 'logo' and logo.id in context.slide.text_free_surface.settled_ids and logo.id in merged_erase_ids:
                box = expand_logo_bbox_cc(context.slide.source_rgb, logo.bbox)
                scrub_boxes[logo.id] = box
                tx, ty, tw, th = box
                allowed_scrub_regions[max(0, math.floor(ty)-10-context.target.y0):max(0, math.ceil(ty+th)+10-context.target.y0), max(0, math.floor(tx)-10-context.target.x0):max(0, math.ceil(tx+tw)+10-context.target.x0)] = True
        applied_settled = context.slide.text_free_surface.settled_mask[context.target.y0:y1, context.target.x0:context.target.x1] & allowed_scrub_regions
        for kx, ky, kw, kh in merged_keep_boxes:
            applied_settled[max(0, math.floor(ky)-context.target.y0):max(0, math.ceil(ky+kh)-context.target.y0), max(0, math.floor(kx)-context.target.x0):max(0, math.ceil(kx+kw)-context.target.x0)] = False
        crop[applied_settled] = context.slide.text_free_surface.plate_rgb[context.target.y0:y1, context.target.x0:context.target.x1][applied_settled]

        def applied_covers(box):
            tx, ty, tw, th = box
            region = applied_settled[max(0, math.floor(ty)-context.target.y0):max(0, math.ceil(ty+th)-context.target.y0), max(0, math.floor(tx)-context.target.x0):max(0, math.ceil(tx+tw)-context.target.x0)]
            return bool(region.size and region.mean() >= .90)

        removed_ids = {ident for ident, box in scrub_boxes.items() if applied_covers(box)}
        photo_bp = context.slide.work_bp.model_copy(deep=True)
        photo_bp.text_blocks = [t for t in photo_bp.text_blocks if t.id not in removed_ids]
        merged_erase_ids = [ident for ident in merged_erase_ids if ident not in removed_ids]
        photo_ocr = [line for line in context.slide.cleaned_ocr if not applied_covers(line.clean_bbox)]
        should_clean_photo = bool(merged_erase_ids or has_hosted_ui
            or any(_inter_area_box(box, [context.target.x0, context.target.y0, bw, bh]) >= .35 * max(1.0, box[2] * box[3]) and box[2] * box[3] < .48 * bw * bh for box in context.outputs.extracted_icon_boxes)
            or any((getattr(shape, 'host_id', None) == context.target.va.id or context.slide.host_of.get(shape.id) == context.target.va.id or shape.role in ('subcard', 'header_pill', 'banner', 'section_tag', 'circle_badge', 'dropdown_box')) and shape.bbox[2] * shape.bbox[3] < .48 * bw * bh and _inter_area_box(shape.bbox, [context.target.x0, context.target.y0, bw, bh]) >= .25 * max(1.0, shape.bbox[2] * shape.bbox[3]) for shape in photo_bp.shapes)
            or any(not item.intrinsic and _inter_area_box(item.bbox, [context.target.x0, context.target.y0, bw, bh]) > 0 for item in photo_bp.text_blocks)
            or any(not line.intrinsic_hint and _inter_area_box(line.clean_bbox, [context.target.x0, context.target.y0, bw, bh]) > 0 for line in photo_ocr))
    if should_clean_photo:
        crop = _clean_photo_overlays(
            crop,
            [context.target.x0, context.target.y0, bw, bh],
            photo_bp,
            photo_id=context.target.va.id,
            overlay_erase_ids=merged_erase_ids,
            intrinsic_keep_bboxes=merged_keep_boxes,
            cleaned_ocr_lines=photo_ocr,
            source_bboxes=context.slide.source_bboxes,
            host_of=context.slide.host_of,
            extra_icon_boxes=context.outputs.extracted_icon_boxes,
            lama_client=context.slide.lama_client,
            clean_blueprint_icons=False,
            clean_all_overlays=bool(context.target.va.clean_overlay_text or context.target.re_mode == 'clean_photo' or has_hosted_ui),
        )
    if context.target.va.photo_clip in ('parallelogram_right', 'parallelogram_left'):
        slant = _measure_parallelogram_slant(crop, right_slant=(context.target.va.photo_clip == 'parallelogram_right'))
        alpha = _parallelogram_alpha(bw, bh, slant, right_slant=(context.target.va.photo_clip == 'parallelogram_right'))
        Image.fromarray(np.dstack([crop, alpha])).save(context.target.png_path)
        context.outputs.extracted_assets.append({
            'id': context.target.va.id,
            'asset_kind': 'photo',
            'bbox': [float(context.target.x0), float(context.target.y0), float(bw), float(bh)],
            'path': context.target.rel_asset_path,
            'sha256': digest(context.target.png_path),
            'purpose': 'module',
            'raw_cut_edge_px': 0,
            'description': 'Slanted scenic photo with clean edges',
        })
    else:
        Image.fromarray(crop).save(context.target.png_path)
        clip = context.target.va.photo_clip if context.target.va.photo_clip in ('rect', 'roundRect', 'ellipse') else 'roundRect'
        rad = context.target.va.corner_radius_px
        if clip == 'roundRect' and rad is None:
            rad = round(min(18.0, min(bw, bh) * 0.12), 1)
        context.outputs.extracted_assets.append({
            'id': context.target.va.id,
            'asset_kind': 'photo',
            'bbox': [float(context.target.x0), float(context.target.y0), float(bw), float(bh)],
            'path': context.target.rel_asset_path,
            'sha256': digest(context.target.png_path),
            'purpose': 'module',
            'clip_geometry': clip,
            **({'corner_radius_px': rad} if rad is not None else {}),
            'raw_cut_edge_px': 0,
            'description': 'Clean framed photo asset',
        })


def _extract_hero_pixels(context):
    crop = context.target.crop
    bw = context.target.bw
    bh = context.target.bh
    y1 = context.target.y1
    hero_alpha: np.ndarray
    layerd_hero = None
    if context.target.re_mode in (None, '', 'auto'):
        layerd_hero = extract_verified_layerd_rgba(
            context.slide.source_rgb, [context.target.x0, context.target.y0, bw, bh],
            stack=context.slide.text_free_surface.stack if context.slide.text_free_surface else None,
            layer_dir=context.slide.layer_dir, backing_rgb=context.slide.bg_clean_rgb,
            text_excl_mask=context.slide.text_excl, asset_kind='hero_cutout',
        )
    if layerd_hero is not None:
        hero_alpha = _filter_hero_primary_subject(layerd_hero[0][..., 3])
    elif context.slide.matting_mod is not None:
        alpha = context.slide.matting_mod.predict_alpha(crop)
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
    crop = _clean_hero_overlay_pills(crop, hero_alpha, [context.target.x0, context.target.y0, bw, bh], context.slide.icon_blueprint, context.outputs.suppressed_shape_ids, lama_client=context.slide.lama_client)
    panel_mask = np.zeros((bh, bw), dtype=bool)
    for p_sh in context.slide.work_bp.shapes:
        p_st = context.slide.work_styles.get(p_sh.id, {})
        is_panel_role = p_sh.role in ('card', 'subcard', 'banner', 'header_pill') and getattr(p_sh, 'fill_mode', 'solid') != 'none'
        is_solid_outer = (
            p_sh.role == 'outer_group_frame'
            and p_st.get('fill', 'none') != 'none'
            and float(p_st.get('fill_opacity', 1.0)) >= 0.45
            and p_sh.bbox[3] <= bh * 0.48
        )
        if (
            (is_panel_role or is_solid_outer)
            and p_sh.bbox[1] >= context.target.y0 + bh * 0.48
            and p_sh.bbox[2] >= bw * 0.30
        ):
            px0_p = p_sh.bbox[0] - float(context.target.x0) - 5.0
            py0_p = p_sh.bbox[1] - float(context.target.y0) - 5.0
            px1_p = p_sh.bbox[0] - float(context.target.x0) + p_sh.bbox[2] + 5.0
            py1_p = p_sh.bbox[1] - float(context.target.y0) + p_sh.bbox[3] + 5.0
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
            y1 = context.target.y0 + bh
    context.outputs.hero_fg_mask[context.target.y0:y1, context.target.x0:context.target.x1] |= (hero_alpha >= 96)
    hero_rgba, hero_box = _ensure_min_rgba_canvas(
        np.dstack([crop, hero_alpha]), (context.target.x0, context.target.y0, bw, bh), (context.slide.w_img, context.slide.h_img), min_side=14,
    )
    Image.fromarray(hero_rgba).save(context.target.png_path)
    context.outputs.extracted_assets.append({
        'id': context.target.va.id,
        'asset_kind': 'hero_cutout',
        'bbox': [float(value) for value in hero_box],
        'path': context.target.rel_asset_path,
        'sha256': digest(context.target.png_path),
        'purpose': 'module',
        'raw_cut_edge_px': 0,
        'description': 'Standalone subject illustration cutout',
    })


def _extract_logo_pixels(context):
    crop = context.target.crop
    bw = context.target.bw
    bh = context.target.bh
    close_logo_holes = context.target.re_mode in ('solid_core_png', 'solid_composite_png') or bool(context.target.va.is_composite_widget)
    raw_logo_rgba, logo_raw_cut = _unmix_fg_solid_core(crop, close_enclosed_holes=close_logo_holes)
    if (raw_logo_rgba[..., 3] >= 16).any():
        padded_logo, (lx, ly, lw, lh) = _pad_transparent(raw_logo_rgba, (context.target.x0, context.target.y0, bw, bh), (context.slide.w_img, context.slide.h_img), pad_px=2)
    else:
        padded_logo = np.dstack([crop, np.full((bh, bw), 255, dtype=np.uint8)])
        lx, ly, lw, lh = context.target.x0, context.target.y0, bw, bh
    if (
        context.slide.work_bp.background.mode == 'scenery_cleanplate'
        and not close_logo_holes
        and np.mean(raw_logo_rgba[..., 3] >= 12) > 0.60
    ):
        scenic = _scenic_logo_ink(context.slide.source_rgb, (context.target.x0, context.target.y0, bw, bh))
        if scenic is not None:
            padded_logo, (lx, ly, lw, lh) = scenic
    padded_logo, (lx, ly, lw, lh) = _ensure_min_rgba_canvas(padded_logo, (lx, ly, lw, lh), (context.slide.w_img, context.slide.h_img), min_side=14)
    cand_logo_bb = [float(lx), float(ly), float(lw), float(lh)]
    # Deduplicate adjacent brand logo specs that merged onto the same expanded bbox (`IoU >= 0.75`, e.g. P10 `a_logo_cm` + `a_logo_5g`)
    dup_logo_idx = next(
        (
            idx_a for idx_a, prev_a in enumerate(context.outputs.extracted_assets)
            if prev_a.get('asset_kind') == 'logo' and _iou_box(cand_logo_bb, prev_a['bbox']) >= 0.75
        ),
        None,
    )
    if dup_logo_idx is not None:
        prev_logo = context.outputs.extracted_assets[dup_logo_idx]
        prev_area = float(prev_logo['bbox'][2]) * float(prev_logo['bbox'][3])
        if float(lw * lh) > prev_area * 1.03:
            Image.fromarray(padded_logo).save(context.target.png_path)
            context.outputs.quality_by_id[context.target.va.id] = {'raw_cut_edge_px': int(logo_raw_cut)}
            context.outputs.extracted_assets[dup_logo_idx] = {
                'id': context.target.va.id,
                'asset_kind': 'logo',
                'bbox': cand_logo_bb,
                'path': context.target.rel_asset_path,
                'sha256': digest(context.target.png_path),
                'purpose': 'module',
                'raw_cut_edge_px': int(logo_raw_cut),
                'description': 'Solid-core transparent brand logo',
            }
        return
    Image.fromarray(padded_logo).save(context.target.png_path)
    context.outputs.quality_by_id[context.target.va.id] = {'raw_cut_edge_px': int(logo_raw_cut)}
    context.outputs.extracted_assets.append({
        'id': context.target.va.id,
        'asset_kind': 'logo',
        'bbox': cand_logo_bb,
        'path': context.target.rel_asset_path,
        'sha256': digest(context.target.png_path),
        'purpose': 'module',
        'raw_cut_edge_px': int(logo_raw_cut),
        'description': 'Solid-core transparent brand logo',
    })
