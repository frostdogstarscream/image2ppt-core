"""Evaluate standalone widgets and release ownership for discarded assets."""
from __future__ import annotations
from ..contracts import AssetBundle
from .widget_selector import WidgetMode, select_widget_mode
from PIL import Image
from ..contracts import NativeShapeSpec
from ...materialize import digest
import numpy as np
from .icon_cutout import _is_text_in_asset_cavity
from .widget_solid_core import _rasterize_shape_layer_onto
from .widget_solid_core import _render_actual_parent_backing
from .widget_solid_core import evaluate_widget_reconstruction
from .widget_solid_core import extract_solid_core_widget_png


def _recover_standalone_widgets(slide, outputs, shells, patch_by_id, save_dir, rel_prefix):
    # Evaluate standalone childless `<=160px` suspect shapes / patched shapes that lacked a VisualAssetSpec child
    shapes_with_assets: set[str] = set()
    for a in slide.work_bp.visual_assets:
        p_aid = slide.work_parent_of.get(a.id)
        if p_aid:
            shapes_with_assets.add(p_aid)
        acx, acy = a.bbox[0] + a.bbox[2] * 0.5, a.bbox[1] + a.bbox[3] * 0.5
        for s_chk in slide.work_bp.shapes:
            if s_chk.bbox[0] - 6.0 <= acx <= s_chk.bbox[0] + s_chk.bbox[2] + 6.0 and s_chk.bbox[1] - 6.0 <= acy <= s_chk.bbox[1] + s_chk.bbox[3] + 6.0:
                shapes_with_assets.add(s_chk.id)
    for sh in slide.work_bp.shapes:
        if sh.id in shells or sh.id in outputs.handled_shape_widgets or sh.id in outputs.suppressed_shape_ids:
            continue
        sh_patch = patch_by_id.get(sh.id)
        if sh_patch is not None and sh_patch.re_extract_mode == 'drop':
            outputs.suppressed_shape_ids.append(sh.id)
            continue
        is_patched_solid = sh_patch is not None and sh_patch.re_extract_mode in ('solid_core_png', 'solid_composite_png')
        mode = select_widget_mode(sh, (slide.w_img, slide.h_img),
                                  has_icon=sh.id in shapes_with_assets,
                                  has_text=slide._has_regular_child_text(sh.id, sh.bbox),
                                  reconstruction_suspect=sh.id in slide.shape_recon_suspect,
                                  force_composite=is_patched_solid)
        if mode != WidgetMode.SOLID_COMPOSITE_PNG:
            continue
        sh_seed = list(sh_patch.bbox) if (sh_patch is not None and sh_patch.bbox is not None) else slide._resolve_seed_bbox(
            sh.id, sh.bbox, getattr(sh, 'anchor_id', None), getattr(sh, 'merge_anchor_ids', ()),
        )
        sx0_s, sy0_s = max(0, int(round(sh_seed[0]))), max(0, int(round(sh_seed[1])))
        sx1_s, sy1_s = min(slide.w_img, int(round(sh_seed[0] + sh_seed[2]))), min(slide.h_img, int(round(sh_seed[1] + sh_seed[3])))
        sw_s, sh_s = sx1_s - sx0_s, sy1_s - sy0_s
        if sw_s < 12 or sh_s < 12:
            continue
        if not is_patched_solid and sh.id not in slide.shape_recon_suspect:
            gy_sh, gx_sh = np.mgrid[sy0_s:sy0_s + sh_s, sx0_s:sx0_s + sw_s]
            scx_s = sh.bbox[0] + sh.bbox[2] * 0.5
            scy_s = sh.bbox[1] + sh.bbox[3] * 0.5
            srad_s = min(sh.bbox[2], sh.bbox[3]) * 0.5 * 0.74
            eval_excl_s = slide.text_excl.copy()
            eval_excl_s[sy0_s:sy0_s + sh_s, sx0_s:sx0_s + sw_s] |= (np.hypot(gx_sh - scx_s, gy_sh - scy_s) > max(5.0, srad_s))
            b_out_s = _render_actual_parent_backing(
                (sx0_s, sy0_s, sw_s, sh_s), slide.source_rgb, slide.work_bp, slide.work_styles,
                bg_clean_rgb=slide.bg_clean_rgb, exclude_shape_ids={sh.id},
            )
            r_sh_s = _rasterize_shape_layer_onto(b_out_s, (sx0_s, sy0_s, sw_s, sh_s), sh, slide.work_styles.get(sh.id))
            g_sh = evaluate_widget_reconstruction(
                r_sh_s, [sx0_s, sy0_s, sw_s, sh_s], [sx0_s, sy0_s, sw_s, sh_s],
                slide.source_rgb, b_out_s, text_ink_mask=eval_excl_s,
            )
            if g_sh['passed'] or g_sh.get('empty_source') or (g_sh['fg_recon_mae'] <= 18.0 and g_sh['de2000_p90'] <= 14.0):
                continue
        sc_sh = extract_solid_core_widget_png(
            slide.source_rgb,
            sh_seed,
            slide.work_bp,
            slide.work_styles,
            bg_clean_rgb=slide.bg_clean_rgb,
            exclude_shape_ids={sh.id},
            text_excl=slide.text_excl,
            is_circle_badge=(sh.role == 'circle_badge'),
        )
        if sc_sh is not None:
            rgba_s, (fx_s, fy_s, fw_s, fh_s), sc_m = sc_sh
            aid_s = f'va_solid_{sh.id}'
            png_s = save_dir / f'{aid_s}.png'
            Image.fromarray(rgba_s).save(png_s)
            outputs.suppressed_shape_ids.append(sh.id)
            outputs.shape_suppression_owner[sh.id] = aid_s
            outputs.lineage.record(sh.id, aid_s, 'solid_png')
            slide._suppress_icon_duplicate_texts([float(fx_s), float(fy_s), float(fw_s), float(fh_s)], aid_s)
            outputs.quality_by_id[aid_s] = {**sc_m, 'mode': 'standalone_shape_solid_fallback', 'replaced_shape_id': sh.id}
            outputs.extracted_assets.append({
                'id': aid_s,
                'asset_kind': 'icon',
                'bbox': [float(fx_s), float(fy_s), float(fw_s), float(fh_s)],
                'raw_bbox': [float(fx_s), float(fy_s), float(fw_s), float(fh_s)],
                'parent_id': slide.work_parent_of.get(sh.id),
                'path': f'{rel_prefix}{png_s.name}',
                'sha256': digest(png_s),
                'purpose': 'module',
                'raw_cut_edge_px': int(sc_m.get('raw_cut_edge_px', 0)),
                'description': f'Solid-core fallback widget for {sh.id}',
            })
    # Build deduplicated `NativeShapeSpec` objects for `AssetBundle.discovered_dividers`
    divider_specs: list[NativeShapeSpec] = []
    if outputs.raw_discovered_dividers:
        existing_ids = {s.id for s in slide.work_bp.shapes}
        existing_divs = [s for s in slide.work_bp.shapes if s.role == 'divider_line']
        for dbox, d_pid in outputs.raw_discovered_dividers:
            if any(abs(ed.bbox[0] - dbox[0]) <= 24.0 and abs(ed.bbox[1] - dbox[1]) <= 24.0 for ed in [*existing_divs, *divider_specs]):
                continue
            did = f'sh_div_{len(existing_ids) + len(divider_specs) + 1}'
            while did in existing_ids:
                did += '_d'
            existing_ids.add(did)
            divider_specs.append(NativeShapeSpec(
                id=did,
                role='divider_line',
                geometry='line',
                bbox=[round(float(v), 2) for v in dbox[:4]],
                parent_id=d_pid,
                fill_mode='none',
                stroke_color='FFFFFF',
                stroke_width_pt=1.5,
            ))
    return divider_specs


def _finalize_extraction_bundle(
    slide, outputs, icons_finalized, finalize_icon_boxes, shells, vec_results, emit_recovered,
    out_root, suppressed_text_ids, initial_suppressed_text_ids, icon_text_owners, measured,
    divider_specs,
):
    extracted_assets = outputs.extracted_assets
    suppressed_shape_ids = outputs.suppressed_shape_ids
    # CC extraction can grow an initially correct seed into a neighbouring panel.
    # Compare the actual alpha extents against the other instances before publishing.
    if not icons_finalized:
        finalize_icon_boxes()
    initial_shells = set(shells)
    for shape in slide.work_bp.shapes:
        aid = 'shell_' + shape.id
        if aid in vec_results:
            emit_recovered(aid, 'icon', vec_results[aid], parent_id=slide.work_parent_of.get(shape.id))
            suppressed_shape_ids.append(shape.id)
            outputs.shape_suppression_owner[shape.id] = aid
            outputs.lineage.record(shape.id, aid, 'preserved_shell')
            shells.discard(shape.id)
    for source, representation in outputs.shape_suppression_owner.items():
        if representation not in outputs.lineage.sources:
            outputs.lineage.record(source, representation, 'solid_png')
    safe_assets = []
    for asset in extracted_assets:
        if not asset.get('path'):
            safe_assets.append(asset)
            continue
        file = out_root / asset['path']
        if file.suffix.lower() != '.png':
            safe_assets.append(asset)
            continue
        with Image.open(file) as image:
            rgba = np.array(image.convert('RGBA'))
        alpha = rgba[..., 3]
        if np.mean(alpha < 8) >= .94 or not np.any(alpha == 255):
            ys, xs = np.where(alpha >= 8)
            if not xs.size:
                file.unlink(missing_ok=True)
                file.with_suffix('.svg').unlink(missing_ok=True)
                asset.pop('svg_path', None)
                continue
            left, top, right, bottom = xs.min(), ys.min(), xs.max()+1, ys.max()+1
            if min(right-left, bottom-top) < 14:
                file.unlink(missing_ok=True)
                file.with_suffix('.svg').unlink(missing_ok=True)
                asset.pop('svg_path', None)
                continue
            crop = rgba[top:bottom, left:right].copy()
            if np.mean(crop[..., 3] < 8) >= .94 or not np.any(crop[..., 3] == 255):
                x, y, w, h = map(round, asset['bbox'])
                local = slide.source_rgb[max(0, y-2):min(slide.h_img, y+h+2), max(0, x-2):min(slide.w_img, x+w+2)]
                if not local.size:
                    file.unlink(missing_ok=True)
                    file.with_suffix('.svg').unlink(missing_ok=True)
                    asset.pop('svg_path', None)
                    continue
                backdrop = np.median(np.concatenate((local[0], local[-1], local[:, 0], local[:, -1])), axis=0)
                opacity = crop[..., 3:4].astype(np.float32) / 255
                crop[..., :3] = np.rint(crop[..., :3]*opacity + backdrop*(1-opacity)).astype(np.uint8)
                crop[..., 3] = 255
                asset['description'] = 'Solid-core PNG on local clean backing'
                outputs.quality_by_id[asset['id']] = {'mode': 'solid_core_png'}
            x, y, w, h = asset['bbox']
            asset['bbox'] = [x+left*w/rgba.shape[1], y+top*h/rgba.shape[0], (right-left)*w/rgba.shape[1], (bottom-top)*h/rgba.shape[0]]
            Image.fromarray(crop).save(file)
            asset['is_svg_vector'] = False
            file.with_suffix('.svg').unlink(missing_ok=True)
            asset.pop('svg_path', None)
            asset['sha256'] = digest(file)
        safe_assets.append(asset)
    dropped_ids = {a['id'] for a in extracted_assets} - {a['id'] for a in safe_assets}
    released = outputs.lineage.released_sources(dropped_ids, [a['id'] for a in safe_assets])
    suppressed_shape_ids = [sid for sid in suppressed_shape_ids if sid not in released]
    shells.update(initial_shells & released)
    suppressed_text_ids = [tid for tid in suppressed_text_ids if tid in initial_suppressed_text_ids or not icon_text_owners.get(tid) or not icon_text_owners[tid].issubset(dropped_ids)]
    extracted_assets = safe_assets
    for asset in extracted_assets:
        if asset.get('is_hollow_ring'):
            for text in (measured or {}).get('text_nodes', []):
                if _is_text_in_asset_cavity(text, asset) and text['id'] in suppressed_text_ids:
                    suppressed_text_ids.remove(text['id'])
    if isinstance(measured, dict):
        measured['suppressed_text_ids'] = list(suppressed_text_ids)
    bundle = AssetBundle(
        assets=extracted_assets,
        preserved_shell_shape_ids=sorted(shells),
        suppressed_shape_ids=list(dict.fromkeys(suppressed_shape_ids)),
        suppressed_text_ids=list(dict.fromkeys(suppressed_text_ids)),
        discovered_dividers=divider_specs,
    )
    if isinstance(measured, dict):
        measured['_asset_bundle'] = bundle
    meta = {
        'asset_bundle': bundle,
        'vector_shapes': outputs.vector_shapes,
        'quality_by_id': outputs.quality_by_id,
        'preserved_shell_shape_ids': sorted(shells),
        'suppressed_shape_ids': list(bundle.suppressed_shape_ids),
        'suppressed_text_ids': list(bundle.suppressed_text_ids),
        'discovered_dividers': list(bundle.discovered_dividers),
    }
    return extracted_assets, meta
