"""Native reconstruction: deck runner."""
from __future__ import annotations

import copy
import inspect
import subprocess
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image


from .. import pipeline as _pipe_ns
from .stage_adapters import _compatible_stage, _override_signature


def _render_deck_with_provenance(
    pptx_path: str | Path,
    ir_paths: list[str | Path],
    out_dir: str | Path,
    fallback_previews: list[Path] = (),
) -> tuple[list[Path], str]:
    """Render deck once and return `(render_paths, render_backend)` (`'office_com'` vs `'preview_fallback'`)."""
    out_root = Path(out_dir)
    renders = _pipe_ns.render_pptx_slides_once(pptx_path, ir_paths, out_root, fallback_previews=fallback_previews)
    report_file = out_root / 'report.json'
    if report_file.is_file():
        try:
            rep = json.loads(report_file.read_text('utf-8'))
            if rep.get('status') == 'PASS_APP_AUTOMATED':
                return renders, 'office_com'
        except Exception:
            pass
    # Also check if rendered sha256 differs from fallback preview (e.g. custom test stub)
    if renders and fallback_previews and len(renders) == len(fallback_previews):
        if all(r.is_file() and f.is_file() and _pipe_ns.digest(r) == _pipe_ns.digest(f) for r, f in zip(renders, fallback_previews)):
            return renders, 'preview_fallback'
    return renders, 'preview_fallback'


def _office_text_layouts(renders, backend, pptx_path, pages, *, require_png=False):
    """Read actual line rectangles only for the rendered deck, page and coordinate system."""
    layouts = {}
    if backend != 'office_com':
        return layouts
    file_hash = _pipe_ns.digest(Path(pptx_path))
    for index, (render, page) in enumerate(zip(renders, pages), 1):
        boxes = _pipe_ns.read_office_text_layout(render, index, page['image_size'], file_hash, require_png=require_png)
        if boxes is not None:
            layouts[index] = boxes
    return layouts


def reconstruct_deck_native(
    image_paths: list[str | Path],
    output_dir: str | Path,
    *,
    config: _pipe_ns.Image2PPTConfig | dict | str | Path | None = None,
    donor_pool_paths: tuple[str | Path, ...] = (),
    canonical_16_9: tuple[int, int] | None = _pipe_ns._UNSET,
    run_vlm_review: bool = _pipe_ns._UNSET,
    use_matting: bool = _pipe_ns._UNSET,
    fit_spacing: bool = _pipe_ns._UNSET,
    max_office_renders: int | None = None,
    job=None,
) -> dict:
    """Reconstruct a multi-slide deck end-to-end with upfront master clustering and Stage 5 closed-loop rollback."""
    cfg = config if isinstance(config, _pipe_ns.Image2PPTConfig) else (_pipe_ns.load_config(config) if config is not None else _pipe_ns.current_config())
    if canonical_16_9 is _pipe_ns._UNSET:
        canonical_16_9 = cfg.synthesis.canonical_canvas
    if run_vlm_review is _pipe_ns._UNSET:
        run_vlm_review = cfg.synthesis.run_vlm_review
    if use_matting is _pipe_ns._UNSET:
        use_matting = cfg.synthesis.use_matting
    if fit_spacing is _pipe_ns._UNSET:
        fit_spacing = cfg.synthesis.fit_spacing
    with _pipe_ns.config_scope(cfg):
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        norm_in_dir = out_root / 'canonical_inputs'
        norm_donor_dir = out_root / 'canonical_donors'

        norm_sources = [_pipe_ns._normalize_canvas(Path(p), norm_in_dir, canonical_16_9) for p in image_paths]
        norm_donors = tuple(_pipe_ns._normalize_canvas(Path(p), norm_donor_dir, canonical_16_9) for p in donor_pool_paths)
        all_donors = tuple(dict.fromkeys([*norm_sources, *norm_donors]))

        # Stage 0 Deck Pre-Pass: pre-collect OCR per page + extract cross-slide MasterCleanPlate & ThemePaletteSpec!
        manifest_p = _pipe_ns._default_ocr_manifest()
        pre_ocr_by_src: dict[Path, dict] = {}
        ocr_per_donor: list[dict] = []
        for p_all in all_donors:
            if p_all in norm_sources:
                idx_s = norm_sources.index(p_all) + 1
                p_wdir = out_root / f'page-{idx_s:02d}'
                p_snap = _pipe_ns.snapshot(p_all, p_wdir / 'snapshot')
                p_cache = p_wdir / 'cache'
                p_cache.mkdir(parents=True, exist_ok=True)
                if manifest_p:
                    od = _pipe_ns.local_ocr(p_snap, p_cache, manifest_p)
                    pre_ocr_by_src[p_all] = od
                    ocr_per_donor.append(od)
                else:
                    ocr_per_donor.append({'lines': []})
            else:
                ocr_per_donor.append({'lines': []})

        deck_master = _pipe_ns.extract_deck_master_and_theme(
            all_donors,
            cache_dir=out_root / 'deck_master',
            ocr_per_page=ocr_per_donor,
        )

        prepared = []
        harmonizer_report = dict(clusters=0, harmonized_shapes=0, harmonized_logos=0)
        signature = _override_signature(_pipe_ns.reconstruct_page_native)
        supports_pre = signature is None or 'pre_blueprint' in signature.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
        if norm_sources and supports_pre:
            def prepare(idx, source):
                return _pipe_ns._prepare_page_perception(source, out_root / f'page-{idx:02d}',
                    ocr_data=pre_ocr_by_src.get(source), deck_master=deck_master)

            def plan(prep):
                return _pipe_ns.extract_blueprint(prep['page_src_path'], prep['ocr_data'], prep['layout_data'], prep['cache_dir'],
                    anchor_pack=prep['anchor_pack'], masks=prep['masks'], layer_dir=prep['layer_dir'],
                    deck_master=deck_master, job=job)

            prepared = _pipe_ns.run_pipelined_perception_and_blueprints(norm_sources,
                prepare_page_perception_fn=prepare, extract_blueprint_fn=plan)
            harmonized, harmonizer_report = _pipe_ns.harmonize_deck_blueprints([row[1] for row in prepared],
                image_sizes=[row[0]['image_size'] for row in prepared],
                anchor_packs=[row[0]['anchor_pack'] for row in prepared], deck_master=deck_master)

        icon_vector_pool = _pipe_ns.DeckIconVectorPool()
        page_results: list[dict] = []
        for idx, src in enumerate(norm_sources, 1):
            siblings = tuple(d for d in all_donors if d != src)
            pre_args = {'ocr_data': pre_ocr_by_src.get(src)}
            if prepared:
                prep, _, receipt = prepared[idx-1]
                aliases = {}
                for key, mask in prep['masks'].items():
                    if isinstance(mask, tuple) and len(mask) == 6:
                        identity = id(mask)
                        if identity not in aliases:
                            shape, y0, y1, x0, x1, cropped = mask
                            restored = np.zeros(shape, dtype=bool)
                            restored[y0:y1, x0:x1] = cropped
                            aliases[identity] = restored
                        prep['masks'][key] = aliases[identity]
                pre_args = {key: prep[key] for key in ('ocr_data', 'fonts_data', 'layer_dir', 'layout_data', 'lama_client', 'anchor_pack', 'masks')}
                pre_args.update(pre_blueprint=harmonized[idx-1], pre_blueprint_receipt=receipt)
            res = _pipe_ns.reconstruct_page_native(
                src,
                out_root / f'page-{idx:02d}',
                donor_paths=siblings,
                icon_vector_pool=icon_vector_pool,
                **pre_args,
                deck_master=deck_master,
                job=job,
                use_matting=use_matting,
            )
            if res.get('text_free_surface') is not None:
                res['text_free_surface'].stack = None
            page_results.append(res)
            if prepared:
                prepared[idx-1] = None
                del prep, pre_args, aliases

        pass1_ir_paths = [r['ir_path'] for r in page_results]
        draft_comp = _pipe_ns.compile_slide_irs(pass1_ir_paths, out_root / 'draft_compile')
        draft_renders, draft_render_backend = _pipe_ns._render_deck_with_provenance(
            draft_comp['pptx'],
            pass1_ir_paths,
            out_root / 'draft_render',
            fallback_previews=draft_comp['previews'],
        )
        draft_lines = _pipe_ns._office_text_layouts(draft_renders, draft_render_backend, draft_comp['pptx'], page_results)

        total_budget = cfg.synthesis.max_office_renders if max_office_renders is None else max_office_renders
        if not isinstance(total_budget, int) or total_budget < 0:
            raise ValueError('max_office_renders must be a nonnegative integer')
        pre_ledger = {'candidate_renders': 0, 'final_verify_renders': 0}
        pre_cal_ran = False
        pre_calibrated = {}
        from ...scorecard import fidelity
        pre_step5_scores = {}
        if draft_render_backend == 'office_com':
            for idx, (page, picture) in enumerate(zip(page_results, draft_renders), 1):
                with Image.open(picture) as image:
                    pre_step5_scores[idx] = fidelity(page['source_rgb'], np.asarray(image.convert('RGB')))
        if draft_render_backend == 'office_com' and total_budget >= 1:
            try:
                calibrated_package = _pipe_ns._calibrate_office_text(
                    page_results, draft_comp, draft_renders, draft_render_backend, out_root / 'pre_stage5_cal',
                    report=pre_ledger, fit_spacing=fit_spacing, max_office_renders=None, max_rounds=1,
                    render_budget=min(1, total_budget),
                )
                pre_cal_ran = True
                pre_calibrated = pre_ledger.get('office_calibrated_text', calibrated_package[3])
                changed_pages = set(pre_calibrated) | set(pre_ledger.get('office_calibrated_spacing', {}))
                if changed_pages:
                    draft_comp, draft_renders, draft_render_backend = calibrated_package[:3]
                    draft_lines = _pipe_ns._office_text_layouts(draft_renders, draft_render_backend, draft_comp['pptx'], page_results)
                    for idx in changed_pages:
                        _pipe_ns._sync_calibrated_ir_to_measured(page_results[idx-1])
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                pre_ledger['pre_stage5_calibration_error'] = str(error)

        # Stage 5 Closed-Loop: Phase 5A Regional Gate -> Phase 5B Auto-Repair + 1:1 Crop-VLM -> `pass2_cand/` Staging
        review_records: list[dict] = []
        candidates_by_page: dict[int, dict] = {}

        if len(draft_renders) == len(page_results):
            for idx, (res, rnd_p) in enumerate(zip(page_results, draft_renders), 1):
                pass1_rnd_rgb = np.asarray(Image.open(rnd_p).convert('RGB'))
                res['pass1_state']['office_text_lines'] = draft_lines.get(idx, {})
                gate = _pipe_ns.evaluate_regional_gate(
                    res['source_rgb'],
                    pass1_rnd_rgb,
                    res['measured'],
                    res['asset_bundle'],
                    res['anchor_pack'],
                    res['ir'],
                    pptx_path=draft_comp['pptx'],
                    slide=idx,
                    work_dir=res['work_dir'],
                    office_text_lines=draft_lines.get(idx),
                )
                page_rev: dict = {
                    'page': idx,
                    'gate_verdict': gate['verdict'],
                    'pass1_global_mae': gate['global_mae'],
                    'failing_region_count': len(gate['failing_regions']),
                    'gate_checks': gate['checks'],
                    'vlm_called': False,
                }
                if gate['verdict'] == 'PASS':
                    if res.get('text_free_surface') is not None:
                        res['text_free_surface'].prefixes = None
                    review_records.append(page_rev)
                    continue

                # Phase 5B Step 1: Deterministic auto-repairs (0 VLM calls)
                det_patch, det_meta = _compatible_stage(_pipe_ns.run_deterministic_auto_repairs)(
                    res['source_rgb'],
                    res['pass1_state'],
                    gate['failing_regions'],
                    res['anchor_pack'],
                    office_render=pass1_rnd_rgb if draft_render_backend == 'office_com' else None,
                )
                page_rev['auto_repairs'] = det_meta.get('repairs', [])
                page_rev['promotion_field_reviews'] = det_meta.get('promotion_field_reviews', [])
                rem_regions = det_meta.get('remaining_regions', [])

                # Phase 5B Step 2: 1-round 1:1 Crop-VLM on remaining failing clusters (only if `run_vlm_review=True`)
                vlm_patch = None
                if run_vlm_review and rem_regions:
                    vlm_patch, vlm_rec = _pipe_ns.request_crop_refinement_patches(
                        res['source_rgb'],
                        pass1_rnd_rgb,
                        res['pass1_state'],
                        rem_regions,
                        res['anchor_pack'],
                        res['work_dir'] / 'cache',
                        job=job,
                    )
                    page_rev['vlm_called'] = vlm_rec.get('status') in ('READY', 'FAILED')
                    page_rev['crop_review'] = {
                        k: v for k, v in vlm_rec.items() if k != 'patch'
                    }

                combined_patch = _pipe_ns.merge_crop_patches(det_patch, vlm_patch)
                ocr_lines_p = res['ocr_data'].get('lines', [])
                cand_measured, changed = _pipe_ns.apply_refinement_patch(
                    res['source_rgb'],
                    res['measured'],
                    combined_patch,
                    ocr_lines_p,
                    res['fonts_data'],
                    anchor_pack=res['anchor_pack'],
                    masks=res['masks'],
                    ir=res['ir'],
                    surface_rgb=res['text_free_surface'].plate_rgb,
                    surface_settled_mask=res['text_free_surface'].settled_mask,
                )
                if not changed and not (combined_patch.asset_patches or combined_patch.added_assets):
                    page_rev['staged_pass2'] = False
                    review_records.append(page_rev)
                    continue

                # Stage candidate cleanly in `pass2_cand/` without touching `pass1/`!
                wdir = res['work_dir']
                pass2_dir = wdir / 'pass2_cand'
                pass2_dir.mkdir(parents=True, exist_ok=True)

                cand_assets, cand_bundle = _pipe_ns._run_stage4_extract_assets(
                    res['source_rgb'],
                    cand_measured,
                    ocr_lines_p,
                    wdir,
                    assets_subdir='pass2_cand/assets',
                    layer_dir=res['layer_dir'],
                    text_free_surface=res['text_free_surface'],
                    icon_vector_pool=icon_vector_pool,
                    lama_client=res['lama_client'],
                    use_matting=use_matting,
                    anchor_pack=res['anchor_pack'],
                    masks=res['masks'],
                    asset_patches=combined_patch.asset_patches or cand_measured.get('asset_patches'),
                )
                cand_measured['_asset_bundle'] = cand_bundle

                cand_bg, bg_delta_info = _pipe_ns.refresh_clean_background_incremental(
                    res['source_rgb'],
                    res['pass1_state']['measured'],
                    res['pass1_state']['asset_bundle'],
                    res['pass1_state']['bg_result'],
                    cand_measured,
                    cand_bundle,
                    ocr_lines_p,
                    wdir,
                    donor_paths=res['donor_paths'],
                    layer_dir=res['layer_dir'],
                    layerd_prefixes=res['text_free_surface'].prefixes,
                    lama_client=res['lama_client'],
                    anchor_pack=res['anchor_pack'],
                    masks=res['masks'],
                )
                page_rev['bg_incremental_refresh'] = bg_delta_info

                cand_ir, cand_ir_path = _pipe_ns._run_stage6_synthesize_ir(
                    source_path=res['source_path'],
                    source_sha256=res['source_sha256'],
                    image_size=res['image_size'],
                    measured=cand_measured,
                    layout_data=res.get('layout_data'),
                    bg_result=cand_bg,
                    asset_bundle=cand_bundle,
                    ocr_lines=ocr_lines_p,
                    out_dir=wdir,
                    ir_filename='slideir-pass2-cand.json',
                )
                shutil.copy2(cand_ir_path, pass2_dir / 'slideir.json')
                page_rev['staged_pass2'] = True

                candidates_by_page[idx] = {
                    'pass1_render_rgb': pass1_rnd_rgb,
                    'patch': combined_patch,
                    'cand_ir_path': cand_ir_path,
                    'pass2_state': {
                        'measured': cand_measured,
                        'asset_bundle': cand_bundle,
                        'extracted_assets': cand_assets,
                        'bg_result': cand_bg,
                        'ir': cand_ir,
                        'ir_path': cand_ir_path,
                        'patch': combined_patch,
                        'work_dir': wdir,
                    },
                    'review_entry': page_rev,
                }
                review_records.append(page_rev)

        # Phase 5C: Render `pass2_cand` & Run Disjoint `PatchGroup` Verification + Atomic Per-Group Rollback
        revised_any = False
        hybrid_recompile_needed = False
        final_render_backend = draft_render_backend

        if candidates_by_page:
            cand_deck_irs = [
                candidates_by_page[i]['cand_ir_path'] if i in candidates_by_page else page_results[i - 1]['ir_path']
                for i in range(1, len(page_results) + 1)
            ]
            cand_comp = _pipe_ns.compile_slide_irs(cand_deck_irs, out_root / 'pass2_cand_compile')
            cand_renders, cand_render_backend = _pipe_ns._render_deck_with_provenance(
                cand_comp['pptx'],
                cand_deck_irs,
                out_root / 'pass2_cand_render',
                fallback_previews=cand_comp['previews'],
            )
            cand_lines = _pipe_ns._office_text_layouts(cand_renders, cand_render_backend, cand_comp['pptx'], page_results)

            for idx, cand_info in candidates_by_page.items():
                res = page_results[idx - 1]
                wdir = res['work_dir']
                p2_rnd_rgb = np.asarray(Image.open(cand_renders[idx - 1]).convert('RGB'))
                cand_info['pass2_state']['office_text_lines'] = cand_lines.get(idx, {})

                ver = _pipe_ns.verify_and_merge_patch_groups(
                    res['source_rgb'],
                    cand_info['pass1_render_rgb'],
                    p2_rnd_rgb,
                    res['pass1_state'],
                    cand_info['pass2_state'],
                    cand_info['patch'],
                    pass2_pptx_path=cand_comp['pptx'],
                    pass1_pptx_path=draft_comp['pptx'],
                    slide=idx,
                )
                cand_info['review_entry']['patch_groups'] = [
                    {
                        'group_id': g['group_id'],
                        'object_ids': g['object_ids'],
                        'window': list(g['window']),
                        'mae_before': g['mae_before'],
                        'mae_after': g['mae_after'],
                        'accepted': g['accepted'],
                        'reject_reasons': g['reject_reasons'],
                    }
                    for g in ver['patch_groups']
                ]
                cand_info['kept_groups'] = ver['accepted_groups']
                review_patch = cand_info['patch']
                res['_review_modified_ids'] = {
                    item.id for item in [*review_patch.asset_patches, *review_patch.added_assets,
                                         *review_patch.shape_patches, *review_patch.text_patches]
                } | set(review_patch.dropped_ids)
                res['_verified_candidate_state'] = cand_info['pass2_state']
                cand_info['review_entry']['accepted_group_count'] = len(ver['accepted_groups'])
                cand_info['review_entry']['rejected_group_count'] = len(ver['rejected_groups'])

                if ver['all_accepted'] and ver['any_accepted']:
                    # Promote full pass2_cand cleanly
                    p2s = cand_info['pass2_state']
                    shutil.copy2(p2s['ir_path'], wdir / 'slideir.json')
                    res['measured'] = p2s['measured']
                    res['asset_bundle'] = p2s['asset_bundle']
                    res['extracted_assets'] = p2s['extracted_assets']
                    res['bg_result'] = p2s['bg_result']
                    res['ir'] = p2s['ir']
                    res['ir_path'] = wdir / 'slideir.json'
                    revised_any = True
                elif not ver['any_accepted']:
                    # 100% atomic rollback to immutable `pass1/`!
                    shutil.copy2(wdir / 'pass1' / 'slideir.json', wdir / 'slideir.json')
                    if any(i in candidates_by_page and i != idx for i in range(1, len(page_results) + 1)):
                        hybrid_recompile_needed = True
                else:
                    _pipe_ns._stage_verified_subset(res, ver['merged_state'], 0)
                    cand_info['hybrid'] = True
                    revised_any = True
                    hybrid_recompile_needed = True

            if not revised_any:
                final_comp = draft_comp
                final_renders = draft_renders
                final_render_backend = draft_render_backend
            elif not hybrid_recompile_needed:
                final_comp = cand_comp
                final_renders = cand_renders
                final_render_backend = cand_render_backend
            else:
                iteration = 0
                while True:
                    final_ir_paths = [r['ir_path'] for r in page_results]
                    label = 'final' if iteration == 0 else f'final_verified_{iteration}'
                    final_comp = _pipe_ns.compile_slide_irs(final_ir_paths, out_root / f'{label}_compile')
                    final_renders, final_render_backend = _pipe_ns._render_deck_with_provenance(
                        final_comp['pptx'], final_ir_paths, out_root / f'{label}_render',
                        fallback_previews=final_comp['previews'],
                    )
                    if len(final_renders) != len(page_results):
                        raise RuntimeError('Missing page render for merged native repair')
                    final_lines = _pipe_ns._office_text_layouts(final_renders, final_render_backend, final_comp['pptx'], page_results)
                    reduced = False
                    for idx, info in candidates_by_page.items():
                        if not info.get('hybrid') or not info['kept_groups']:
                            continue
                        page = page_results[idx - 1]
                        page['office_text_lines'] = final_lines.get(idx, {})
                        with Image.open(final_renders[idx - 1]) as rendered:
                            pixels = np.asarray(rendered.convert('RGB'))
                        verification = _pipe_ns.verify_and_merge_patch_groups(
                            page['source_rgb'], info['pass1_render_rgb'], pixels,
                            page['pass1_state'], page, info['kept_groups'],
                            pass2_pptx_path=final_comp['pptx'], slide=idx,
                            pass1_pptx_path=draft_comp['pptx'],
                        )
                        if not verification['any_rejected']:
                            continue
                        reduced = True
                        info['kept_groups'] = verification['accepted_groups']
                        review = info['review_entry']
                        pruned = {g['group_id']:g['reject_reasons'] for g in verification['rejected_groups']}
                        review.setdefault('merged_render_rejections', {}).update(pruned)
                        for group in review['patch_groups']:
                            if group['group_id'] in pruned:
                                group.update(accepted=False, reject_reasons=pruned[group['group_id']])
                        review['accepted_group_count'] = len(info['kept_groups'])
                        review['rejected_group_count'] = len(review['patch_groups']) - len(info['kept_groups'])
                        if info['kept_groups']:
                            _pipe_ns._stage_verified_subset(page, verification['merged_state'], iteration + 1)
                        else:
                            _pipe_ns._restore_first_pass(page)
                    if not reduced:
                        break
                    revised_any = any(info['kept_groups'] for info in candidates_by_page.values())
                    if not revised_any:
                        final_comp, final_renders, final_render_backend = draft_comp, draft_renders, draft_render_backend
                        break
                    # Every iteration removes at least one group, so retries terminate.
                    iteration += 1

            # Final Full-Slide Non-Degradation Guarantee: strictly forbid global MAE regression on REVISE pages!
            if revised_any and len(final_renders) == len(page_results):
                reverted_pages: list[int] = []
                for idx, cand_info in candidates_by_page.items():
                    res = page_results[idx - 1]
                    wdir = res['work_dir']
                    src_f32 = res['source_rgb'].astype(np.float32)
                    p1_f32 = cand_info['pass1_render_rgb'].astype(np.float32)
                    p1_p_mae = float(np.abs(src_f32 - p1_f32).mean())

                    fin_rgb = np.asarray(Image.open(final_renders[idx - 1]).convert('RGB'))
                    if fin_rgb.shape[:2] != res['source_rgb'].shape[:2]:
                        fin_rgb = cv2.resize(
                            fin_rgb,
                            (res['source_rgb'].shape[1], res['source_rgb'].shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                    final_p_mae = float(np.abs(src_f32 - fin_rgb.astype(np.float32)).mean())
                    cand_info['review_entry']['pass1_full_mae'] = round(p1_p_mae, 3)
                    cand_info['review_entry']['final_full_mae'] = round(final_p_mae, 3)

                    p1_picto = int(
                        ((cand_info['review_entry'].get('gate_checks') or {}).get('hallucinated_pictograph_count', 0))
                    )
                    if (
                        final_p_mae > p1_p_mae + 0.05
                        and p1_picto == 0
                        and cand_info['review_entry'].get('accepted_group_count', 0) > 0
                    ):
                        _pipe_ns._restore_first_pass(res)
                        cand_info['review_entry']['reverted_to_pass1_non_degradation'] = True
                        cand_info['review_entry']['final_full_mae'] = round(p1_p_mae, 3)
                        reverted_pages.append(idx)

                if reverted_pages:
                    revised_any = any(
                        c['review_entry'].get('accepted_group_count', 0) > 0
                        and not c['review_entry'].get('reverted_to_pass1_non_degradation', False)
                        for c in candidates_by_page.values()
                    )
                    if not revised_any:
                        final_comp = draft_comp
                        final_renders = draft_renders
                        final_render_backend = draft_render_backend
                    else:
                        nondeg_ir_paths = [r['ir_path'] for r in page_results]
                        final_comp = _pipe_ns.compile_slide_irs(nondeg_ir_paths, out_root / 'final_compile_nondeg')
                        final_renders, final_render_backend = _pipe_ns._render_deck_with_provenance(
                            final_comp['pptx'],
                            nondeg_ir_paths,
                            out_root / 'final_render_nondeg',
                            fallback_previews=final_comp['previews'],
                        )
        else:
            final_comp = draft_comp
            final_renders = draft_renders
            final_render_backend = draft_render_backend

        for page in page_results:
            page['masks'] = {}
            surface = page.get('text_free_surface')
            if surface is not None:
                surface.stack = None
                surface.prefixes = None

        calibrated = {}
        spacing_changes = {}
        calibration_error = None
        ledger = {'candidate_renders': 0, 'final_verify_renders': 0}
        if final_render_backend != 'office_com' and max_office_renders is not None:
            raise _pipe_ns.CalibrationVerificationError('A hard render budget requires a verified Office baseline')
        revised_page_idxs = {idx for idx, page in enumerate(page_results, 1)
                             if page['ir'] != page['pass1_state']['ir']}
        rem_budget = max(0, total_budget - pre_ledger.get('candidate_renders', 0) - pre_ledger.get('final_verify_renders', 0))
        unfinished_cal_pages = set(pre_ledger.get('unapplied_pages', ())) | set(pre_ledger.get('pending_pages', ()))
        post_eligible_pages = (revised_page_idxs | unfinished_cal_pages) if pre_cal_ran else None
        if final_render_backend == 'office_com' and ((bool(post_eligible_pages) and rem_budget > 0) or max_office_renders is not None or not pre_cal_ran):
            try:
                final_comp, final_renders, final_render_backend, calibrated = _pipe_ns._calibrate_office_text(
                    page_results,
                    final_comp,
                    final_renders,
                    final_render_backend,
                    out_root,
                    report=ledger,
                    fit_spacing=fit_spacing,
                    max_office_renders=max_office_renders,
                    render_budget=rem_budget,
                    baseline_scores={idx: score for idx, score in pre_step5_scores.items() if idx not in revised_page_idxs},
                    max_rounds=None if not pre_cal_ran else min(2, rem_budget),
                    eligible_pages=post_eligible_pages,
                )
                calibrated = ledger.get('office_calibrated_text', calibrated)
                spacing_changes = ledger.get('office_calibrated_spacing', {})
            except _pipe_ns.CalibrationVerificationError:
                raise
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                # Keep the already verified composition if the optional candidate
                # cannot be compiled or opened by the local Office installation.
                if max_office_renders is not None:
                    raise
                calibration_error = str(error)
        elif pre_cal_ran:
            for key in ('office_calibration_rounds', 'unapplied_pages', 'pending_pages', 'office_pages_outside_absolute_fidelity_limits'):
                if key in pre_ledger:
                    ledger[key] = copy.deepcopy(pre_ledger[key])
        for key in ('candidate_renders', 'final_verify_renders'):
            ledger[key] = ledger.get(key, 0) + pre_ledger.get(key, 0)
        for idx, ids in pre_calibrated.items():
            calibrated[idx] = sorted(set(ids) | set(calibrated.get(idx, [])))
        for idx, ids in pre_ledger.get('office_calibrated_spacing', {}).items():
            spacing_changes[idx] = sorted(set(ids) | set(spacing_changes.get(idx, [])))
        for changes in (calibrated, spacing_changes):
            for idx in list(changes):
                surviving = {node['id'] for node in page_results[idx-1]['ir']['nodes']}
                changes[idx] = sorted(set(changes[idx]) & surviving)
                if not changes[idx]:
                    del changes[idx]
        ledger['pre_stage5_calibration'] = pre_ledger
        for idx in calibrated.keys() | spacing_changes.keys():
            page = page_results[idx-1]
            page['ir_path'] = page['work_dir'] / 'slideir.json'
            _pipe_ns.write(page['ir_path'], page['ir'])
        final_pptx = out_root / 'result.pptx'
        shutil.copy2(final_comp['pptx'], final_pptx)
        from ..review.quality_hard_gate import evaluate_delivery_hard_gate
        delivery_lines = _pipe_ns._office_text_layouts(final_renders, final_render_backend, final_comp['pptx'], page_results)
        for index, page in enumerate(page_results, 1):
            page['office_text_lines'] = delivery_lines.get(index, {})
        summary = {
            'hard_gate_summary': evaluate_delivery_hard_gate(pages=page_results),
            'deck_harmonizer': harmonizer_report,
            'pptx': str(final_pptx),
            'pptx_sha256': _pipe_ns.digest(final_pptx),
            'revised': revised_any or bool(calibrated) or bool(spacing_changes),
            **ledger,
            'office_calibrated_text': calibrated,
            'office_calibrated_spacing': spacing_changes,
            **({'office_calibration_error': calibration_error} if calibration_error else {}),
            'render_backend': final_render_backend,
            'draft_render_backend': draft_render_backend,
            'final_render_backend': final_render_backend,
            'theme_polarity': (
                deck_master['theme'].theme_polarity if isinstance(deck_master.get('theme'), object) else 'light'
            ),
            'renders': [str(p) for p in final_renders],
            'pages': [
                {
                    'page': i,
                    'source': str(r['source_path']),
                    'ir': str(r['ir_path']),
                    'bg_clean': (
                        str(r['work_dir'] / r['bg_result']['asset_path']) if r['bg_result'].get('asset_path') else None
                    ),
                    'node_counts': {
                        'shapes': sum(1 for n in r['ir']['nodes'] if n['type'] == 'shape'),
                        'texts': sum(1 for n in r['ir']['nodes'] if n['type'] == 'text'),
                        'images': sum(1 for n in r['ir']['nodes'] if n['type'] == 'image'),
                        'groups': len(r['ir']['groups']),
                        'charts': sum(n['type'] == 'chart' for n in r['ir']['nodes']),
                        'tables': sum(n['type'] == 'table' for n in r['ir']['nodes']),
                    },
                }
                for i, r in enumerate(page_results, 1)
            ],
            'reviews': review_records,
        }
        _pipe_ns.write(out_root / 'summary.json', summary)
        return summary
