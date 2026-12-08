"""Measure icon reconstruction and handle solid widget fallbacks."""
from __future__ import annotations
from PIL import Image
from ..core.geometry import union_box as _union_box
from ...materialize import digest
import numpy as np
from .sphere_disc_icons import _container_inner_mask
from .alpha_unmix import _ensure_min_rgba_canvas
from .alpha_unmix import _is_displaced_icon_scrap
from .widget_solid_core import _rasterize_shape_layer_onto
from .widget_solid_core import _render_actual_parent_backing
from .widget_solid_core import evaluate_widget_reconstruction
from .widget_solid_core import extract_solid_core_widget_png


def _measure_icon_reconstruction(
    res_ic, explicit_solid_patch, is_dd_chevron, in_scenic_photo, is_standalone_childless_widget,
    p_sh, context, ic_excl, gate_report, need_solid_fallback, prefer_solid_hint,
):
    if res_ic is not None and not explicit_solid_patch and not is_dd_chevron and not in_scenic_photo:
        rgba_cand, (fx_c, fy_c, fw_c, fh_c), raw_cut_c = res_ic
        if is_standalone_childless_widget and p_sh is not None and p_sh.role == 'circle_badge':
            # Evaluate strictly inside central 0.78*R core of `p_sh` (excluding outer white ring & adjacent row-card overlap!)
            p_src_b = context.slide._resolve_seed_bbox(p_sh.id, p_sh.bbox, getattr(p_sh, 'anchor_id', None), getattr(p_sh, 'merge_anchor_ids', ()))
            ex0_g, ey0_g = max(0, int(round(p_src_b[0]))), max(0, int(round(p_src_b[1])))
            ex1_g, ey1_g = min(context.slide.w_img, int(round(p_src_b[0] + p_src_b[2]))), min(context.slide.h_img, int(round(p_src_b[1] + p_src_b[3])))
            ew_g, eh_g = max(4, ex1_g - ex0_g), max(4, ey1_g - ey0_g)
            gy_s, gx_s = np.mgrid[ey0_g:ey0_g + eh_g, ex0_g:ex0_g + ew_g]
            scx_p = p_sh.bbox[0] + p_sh.bbox[2] * 0.5
            scy_p = p_sh.bbox[1] + p_sh.bbox[3] * 0.5
            srad_p = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5 * 0.76
            outside_core = np.hypot(gx_s - scx_p, gy_s - scy_p) > max(6.0, srad_p)
            eval_excl_sph = ic_excl.copy()
            eval_excl_sph[ey0_g:ey0_g + eh_g, ex0_g:ex0_g + ew_g] |= outside_core

            b_outer = _render_actual_parent_backing(
                (ex0_g, ey0_g, ew_g, eh_g), context.slide.source_rgb, context.slide.work_bp, context.slide.work_styles,
                bg_clean_rgb=context.slide.bg_clean_rgb, exclude_shape_ids={p_sh.id},
            )
            comp_with_badge = _rasterize_shape_layer_onto(b_outer, (ex0_g, ey0_g, ew_g, eh_g), p_sh, context.slide.work_styles.get(p_sh.id))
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
                context.slide.source_rgb,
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
                cr_g = context.slide.work_styles.get(p_sh.id, {}).get('corner_radius_px')
                if cr_g is None and p_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                    cr_g = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5
                p_in_g = _container_inner_mask(p_sh, 0, 0, context.slide.w_img, context.slide.h_img, inset_px=1, corner_radius_px=cr_g)
                if p_in_g.any():
                    eval_excl = ic_excl | (~p_in_g)
            eval_b = _union_box(context.target.va.bbox, [fx_c, fy_c, fw_c, fh_c])
            ex0_g, ey0_g = max(0, int(round(eval_b[0]))), max(0, int(round(eval_b[1])))
            ex1_g, ey1_g = min(context.slide.w_img, int(round(eval_b[0] + eval_b[2]))), min(context.slide.h_img, int(round(eval_b[1] + eval_b[3])))
            ew_g, eh_g = max(4, ex1_g - ex0_g), max(4, ey1_g - ey0_g)
            b_parent = _render_actual_parent_backing(
                (ex0_g, ey0_g, ew_g, eh_g), context.slide.source_rgb, context.slide.work_bp, context.slide.work_styles,
                bg_clean_rgb=context.slide.bg_clean_rgb,
            )
            gate_report = evaluate_widget_reconstruction(
                rgba_cand,
                [fx_c, fy_c, fw_c, fh_c],
                [ex0_g, ey0_g, ew_g, eh_g],
                context.slide.source_rgb,
                b_parent,
                text_ink_mask=eval_excl,
                raw_cut_edge_px=raw_cut_c,
            )
            if not gate_report.get('passed', True) and not gate_report.get('empty_source') and (
                prefer_solid_hint or raw_cut_c > 0 or gate_report.get('fg_recon_mae', 0.0) > 20.0
            ):
                need_solid_fallback = True
    return gate_report, need_solid_fallback


def _emit_solid_widget_fallback(
    need_solid_fallback, is_dd_chevron, composite_pad, is_standalone_childless_widget, p_sh,
    context, explicit_solid_patch, ic_excl, shape_suppression_owner, gate_report, res_ic,
    prefer_solid_hint, bw, bh, crop,
):
    if need_solid_fallback and not is_dd_chevron:
        # 1. Whole childless badge fallback (`P03` spheres / `cb_bad` fallback)
        if composite_pad or (
            is_standalone_childless_widget
            and p_sh is not None
            and (p_sh.role == 'circle_badge' or p_sh.id in context.slide.shape_recon_suspect or explicit_solid_patch)
        ):
            p_src_b = context.slide._resolve_seed_bbox(p_sh.id, p_sh.bbox, getattr(p_sh, 'anchor_id', None), getattr(p_sh, 'merge_anchor_ids', ()))
            if composite_pad:
                p_src_b = list(context.slide.source_bboxes.get(p_sh.id, p_sh.bbox))
            sc_fb = extract_solid_core_widget_png(
                context.slide.source_rgb,
                p_src_b,
                context.slide.work_bp,
                context.slide.work_styles,
                bg_clean_rgb=context.slide.bg_clean_rgb,
                exclude_shape_ids={p_sh.id},
                text_excl=context.slide.text_excl if composite_pad else ic_excl,
                bounds_clip_box=p_src_b if composite_pad else None,
                badge_corner_radius=(
                    context.slide.work_styles.get(p_sh.id, {}).get('corner_radius_px', 0) if composite_pad else None
                ),
                is_circle_badge=(p_sh.role == 'circle_badge'),
            )
            if sc_fb is not None:
                rgba_fb, (fx, fy, fw, fh), sc_meta = sc_fb
                rgba_fb, (fx, fy, fw, fh) = _ensure_min_rgba_canvas(rgba_fb, (fx, fy, fw, fh), (context.slide.w_img, context.slide.h_img), min_side=14)
                Image.fromarray(rgba_fb).save(context.target.png_path)
                if p_sh.id not in context.outputs.suppressed_shape_ids:
                    context.outputs.suppressed_shape_ids.append(p_sh.id)
                shape_suppression_owner[p_sh.id] = context.target.va.id
                if context.outputs.lineage is not None:
                    context.outputs.lineage.record(p_sh.id, context.target.va.id, 'solid_png')
                context.outputs.handled_shape_widgets.add(p_sh.id)
                context.slide._suppress_icon_duplicate_texts([float(fx), float(fy), float(fw), float(fh)], context.target.va.id)
                context.outputs.extracted_icon_boxes.append([float(fx), float(fy), float(fw), float(fh)])
                context.outputs.quality_by_id[context.target.va.id] = {**gate_report, **sc_meta, 'mode': 'solid_badge_fallback'}
                context.outputs.extracted_assets.append(
                    {
                        'id': context.target.va.id,
                        'asset_kind': 'icon',
                        'bbox': [float(fx), float(fy), float(fw), float(fh)],
                        'raw_bbox': [float(fx), float(fy), float(fw), float(fh)],
                        'path': context.target.rel_asset_path,
                        'sha256': digest(context.target.png_path),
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
                return True
        # 2. Composite icon sub-widget fallback inside text-bearing pill/card (keeps pill & text 100% native, masking parent walls!)
        clip_bounds = p_sh.bbox if (p_sh is not None and p_sh.role in ('header_pill', 'banner', 'subcard', 'dropdown_box')) else None
        cont_in_sub: np.ndarray | None = None
        if p_sh is not None and p_sh.role != 'outer_group_frame':
            cr_s = context.slide.work_styles.get(p_sh.id, {}).get('corner_radius_px')
            if cr_s is None and p_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                cr_s = min(p_sh.bbox[2], p_sh.bbox[3]) * 0.5
            cont_in_sub = _container_inner_mask(p_sh, 0, 0, context.slide.w_img, context.slide.h_img, inset_px=1, corner_radius_px=cr_s)
        if clip_bounds is not None and p_sh is not None:
            r_txts = [
                t.bbox[0] - 2.0 for t in context.slide.work_bp.text_blocks
                if context.slide.work_parent_of.get(t.id) == p_sh.id and t.bbox[0] >= context.target.va.bbox[0] + context.target.va.bbox[2] * 0.70
            ]
            if r_txts:
                clip_bounds = [clip_bounds[0], clip_bounds[1], max(12.0, min(r_txts) - clip_bounds[0]), clip_bounds[3]]
        if context.target.sibling_limits:
            sx, sy, sw, sh = clip_bounds or [0, 0, context.slide.w_img, context.slide.h_img]
            left = max(sx, context.target.sibling_limits.get('left_limit_x', 0))
            top = max(sy, context.target.sibling_limits.get('top_limit_y', 0))
            right = min(sx + sw, context.target.sibling_limits.get('right_limit_x', context.slide.w_img))
            bottom = min(sy + sh, context.target.sibling_limits.get('bottom_limit_y', context.slide.h_img))
            clip_bounds = [left, top, right - left, bottom - top]
        sc_sub = extract_solid_core_widget_png(
            context.slide.source_rgb,
            context.target.va.bbox,
            context.slide.work_bp,
            context.slide.work_styles,
            bg_clean_rgb=context.slide.bg_clean_rgb,
            text_excl=ic_excl,
            container_inner_mask=cont_in_sub,
            bounds_clip_box=clip_bounds,
        )
        if sc_sub is not None and int(sc_sub[2].get('raw_cut_edge_px', 0)) <= 4:
            sc_rgba, (sx_f, sy_f, sw_f, sh_f), sc_meta = sc_sub
            sc_rgba, (sx_f, sy_f, sw_f, sh_f) = _ensure_min_rgba_canvas(sc_rgba, (sx_f, sy_f, sw_f, sh_f), (context.slide.w_img, context.slide.h_img), min_side=14)
            accept_sc = ((res_ic is None) or explicit_solid_patch or prefer_solid_hint or int(sc_meta.get('raw_cut_edge_px', 0)) < (res_ic[2] if res_ic else 999)) and not _is_displaced_icon_scrap((sx_f, sy_f, sw_f, sh_f), context.target.base_box)
            if accept_sc:
                Image.fromarray(sc_rgba).save(context.target.png_path)
                context.slide._suppress_icon_duplicate_texts([float(sx_f), float(sy_f), float(sw_f), float(sh_f)], context.target.va.id)
                context.outputs.extracted_icon_boxes.append([float(sx_f), float(sy_f), float(sw_f), float(sh_f)])
                context.outputs.quality_by_id[context.target.va.id] = {**gate_report, **sc_meta, 'mode': 'solid_core_subwidget'}
                context.outputs.extracted_assets.append({
                    'id': context.target.va.id,
                    'asset_kind': 'icon',
                    'bbox': [float(sx_f), float(sy_f), float(sw_f), float(sh_f)],
                    'raw_bbox': [float(sx_f), float(sy_f), float(sw_f), float(sh_f)],
                    'path': context.target.rel_asset_path,
                    'sha256': digest(context.target.png_path),
                    'purpose': 'module',
                    'raw_cut_edge_px': int(sc_meta.get('raw_cut_edge_px', 0)),
                    'description': 'Solid-core composite widget icon',
                })
                return True
        # 3. Circular textured thumbnail / photo-icon fallback inside card (`P08 a_p1i..p4i`)
        if res_ic is None and bw >= 28 and bh >= 28 and 0.65 <= (bw / max(1.0, float(bh))) <= 1.55:
            thumb_std = float(crop.astype(np.float32).std())
            if thumb_std >= 16.0:
                sc_thumb = extract_solid_core_widget_png(
                    context.slide.source_rgb,
                    context.target.va.bbox,
                    context.slide.work_bp,
                    context.slide.work_styles,
                    bg_clean_rgb=context.slide.bg_clean_rgb,
                    text_excl=ic_excl,
                    is_circle_badge=(abs(bw - bh) <= 0.25 * max(bw, bh)),
                )
                if sc_thumb is not None:
                    t_rgba, (tx_f, ty_f, tw_f, th_f), t_meta = sc_thumb
                    t_rgba, (tx_f, ty_f, tw_f, th_f) = _ensure_min_rgba_canvas(t_rgba, (tx_f, ty_f, tw_f, th_f), (context.slide.w_img, context.slide.h_img), min_side=14)
                    Image.fromarray(t_rgba).save(context.target.png_path)
                    context.outputs.extracted_icon_boxes.append([float(tx_f), float(ty_f), float(tw_f), float(th_f)])
                    context.outputs.quality_by_id[context.target.va.id] = {**gate_report, **t_meta, 'mode': 'solid_thumb_fallback'}
                    context.outputs.extracted_assets.append({
                        'id': context.target.va.id,
                        'asset_kind': 'icon',
                        'bbox': [float(tx_f), float(ty_f), float(tw_f), float(th_f)],
                        'raw_bbox': [float(tx_f), float(ty_f), float(tw_f), float(th_f)],
                        'path': context.target.rel_asset_path,
                        'sha256': digest(context.target.png_path),
                        'purpose': 'module',
                        'raw_cut_edge_px': int(t_meta.get('raw_cut_edge_px', 0)),
                        'description': 'Solid circular thumbnail icon',
                    })
                    return True
    return False
