"""Native reconstruction: deck runner."""
from __future__ import annotations
from .deck_completion import (
    _finish_native_deck,
)
from ...config.loader import config_scope
from ...config.loader import current_config
from ...config.loader import load_config
from ...config.schema import Image2PPTConfig
from ...materialize import digest
from ...materialize import write
from ...perception_io import local_ocr
from ...perception_io import snapshot
from ..calibration.office_loop import CalibrationVerificationError
from ..calibration.office_loop import _calibrate_office_text
from ..calibration.office_loop import _sync_calibrated_ir_to_measured
from ..emit.compiler_bridge import compile_slide_irs
from ..perception.icon_vector_pool import DeckIconVectorPool
from ..perception.theme_master import extract_deck_master_and_theme
from ..planning.blueprint_vlm import extract_blueprint
from ..planning.deck_harmonizer import harmonize_deck_blueprints
from ..planning.deck_harmonizer import run_pipelined_perception_and_blueprints
from ..review.auto_repairs import merge_crop_patches
from ..review.auto_repairs import run_deterministic_auto_repairs
from ..review.crop_vlm import request_crop_refinement_patches
from ..review.hybrid_merge import verify_and_merge_patch_groups
from ..review.patch_apply import apply_refinement_patch
from ..review.regional_evaluator import evaluate_regional_gate
from .bg_refresh import _restore_first_pass
from .bg_refresh import _stage_verified_subset
from .bg_refresh import refresh_clean_background_incremental
from .defaults import _UNSET
from .page_runner import _prepare_page_perception
from .page_runner import reconstruct_page_native
from .render_evidence import _office_text_layouts
from .render_evidence import _render_deck_with_provenance
from .stage_adapters import _default_ocr_manifest
from .stage_adapters import _normalize_canvas
from .stage_adapters import _run_stage4_extract_assets
from .stage_adapters import _run_stage6_synthesize_ir

import copy
import inspect
import subprocess
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image


from ...office_host import verified_render_backend
from .stage_adapters import _compatible_stage, _override_signature
from .render_budget import nondegradation_tolerance


from .render_evidence import _render_deck_with_provenance, _office_text_layouts


def reconstruct_deck_native(
    image_paths: list[str | Path],
    output_dir: str | Path,
    *,
    config: Image2PPTConfig | dict | str | Path | None = None,
    donor_pool_paths: tuple[str | Path, ...] = (),
    canonical_16_9: tuple[int, int] | None = _UNSET,
    run_vlm_review: bool = _UNSET,
    use_matting: bool = _UNSET,
    fit_spacing: bool = _UNSET,
    max_office_renders: int | None = None,
    job=None,
) -> dict:
    """Reconstruct a multi-slide deck end-to-end with upfront master clustering and Stage 5 closed-loop rollback."""
    cfg = config if isinstance(config, Image2PPTConfig) else (load_config(config) if config is not None else current_config())
    if canonical_16_9 is _UNSET:
        canonical_16_9 = cfg.synthesis.canonical_canvas
    if run_vlm_review is _UNSET:
        run_vlm_review = cfg.synthesis.run_vlm_review
    if use_matting is _UNSET:
        use_matting = cfg.synthesis.use_matting
    if fit_spacing is _UNSET:
        fit_spacing = cfg.synthesis.fit_spacing
    total_deck_renders = 0
    def render(*args, **kwargs):
        nonlocal total_deck_renders
        total_deck_renders += 1
        return _render_deck_with_provenance(*args, **kwargs)

    with config_scope(cfg):
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        norm_in_dir = out_root / 'canonical_inputs'
        norm_donor_dir = out_root / 'canonical_donors'

        norm_sources = [_normalize_canvas(Path(p), norm_in_dir, canonical_16_9) for p in image_paths]
        norm_donors = tuple(_normalize_canvas(Path(p), norm_donor_dir, canonical_16_9) for p in donor_pool_paths)
        all_donors = tuple(dict.fromkeys([*norm_sources, *norm_donors]))

        # Stage 0 Deck Pre-Pass: pre-collect OCR per page + extract cross-slide MasterCleanPlate & ThemePaletteSpec!
        manifest_p = _default_ocr_manifest()
        pre_ocr_by_src: dict[Path, dict] = {}
        ocr_per_donor: list[dict] = []
        deck_master, harmonizer_report, icon_vector_pool, page_results = _prepare_native_pages(
            all_donors, norm_sources, out_root, manifest_p, pre_ocr_by_src, ocr_per_donor, job, use_matting,
        )

        pass1_ir_paths = [r['ir_path'] for r in page_results]
        draft_comp = compile_slide_irs(pass1_ir_paths, out_root / 'draft_compile')
        draft_renders, draft_render_backend = render(
            draft_comp['pptx'],
            pass1_ir_paths,
            out_root / 'draft_render',
            fallback_previews=draft_comp['previews'],
        )
        draft_lines = _office_text_layouts(draft_renders, draft_render_backend, draft_comp['pptx'], page_results)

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
                calibrated_package = _calibrate_office_text(
                    page_results, draft_comp, draft_renders, draft_render_backend, out_root / 'pre_stage5_cal',
                    report=pre_ledger, fit_spacing=fit_spacing, max_office_renders=None, max_rounds=1,
                    render_budget=min(1, total_budget),
                )
                pre_cal_ran = True
                pre_calibrated = pre_ledger.get('office_calibrated_text', calibrated_package[3])
                changed_pages = set(pre_calibrated) | set(pre_ledger.get('office_calibrated_spacing', {}))
                if changed_pages:
                    draft_comp, draft_renders, draft_render_backend = calibrated_package[:3]
                    draft_lines = _office_text_layouts(draft_renders, draft_render_backend, draft_comp['pptx'], page_results)
                    for idx in changed_pages:
                        _sync_calibrated_ir_to_measured(page_results[idx-1])
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                pre_ledger['pre_stage5_calibration_error'] = str(error)

        # Stage 5 Closed-Loop: Phase 5A Regional Gate -> Phase 5B Auto-Repair + 1:1 Crop-VLM -> `pass2_cand/` Staging
        review_records: list[dict] = []
        candidates_by_page: dict[int, dict] = {}

        _review_draft_pages(
            draft_renders, page_results, draft_lines, draft_comp, run_vlm_review, review_records,
            draft_render_backend, job, icon_vector_pool, use_matting, candidates_by_page,
        )

        # Phase 5C: Render `pass2_cand` & Run Disjoint `PatchGroup` Verification + Atomic Per-Group Rollback
        revised_any = False
        hybrid_recompile_needed = False
        final_render_backend = draft_render_backend

        revised_any, final_comp, final_renders, final_render_backend = _verify_deck_candidates(
            candidates_by_page, page_results, out_root, render, draft_comp, revised_any,
            hybrid_recompile_needed, draft_renders, draft_render_backend,
        )

        return _finish_native_deck(
            page_results, final_render_backend, max_office_renders, total_budget, pre_ledger, pre_cal_ran,
            final_comp, final_renders, out_root, fit_spacing, pre_step5_scores, pre_calibrated,
            total_deck_renders, harmonizer_report, revised_any, draft_render_backend, deck_master,
            review_records,
        )


def _prepare_native_pages(
    all_donors, norm_sources, out_root, manifest_p, pre_ocr_by_src, ocr_per_donor, job, use_matting,
):
    for p_all in all_donors:
        if p_all in norm_sources:
            idx_s = norm_sources.index(p_all) + 1
            p_wdir = out_root / f'page-{idx_s:02d}'
            p_snap = snapshot(p_all, p_wdir / 'snapshot')
            p_cache = p_wdir / 'cache'
            p_cache.mkdir(parents=True, exist_ok=True)
            if manifest_p:
                od = local_ocr(p_snap, p_cache, manifest_p)
                pre_ocr_by_src[p_all] = od
                ocr_per_donor.append(od)
            else:
                ocr_per_donor.append({'lines': []})
        else:
            ocr_per_donor.append({'lines': []})

    deck_master = extract_deck_master_and_theme(
        all_donors,
        cache_dir=out_root / 'deck_master',
        ocr_per_page=ocr_per_donor,
    )

    prepared = []
    harmonizer_report = dict(clusters=0, harmonized_shapes=0, harmonized_logos=0)
    signature = _override_signature(reconstruct_page_native)
    supports_pre = signature is None or 'pre_blueprint' in signature.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    if norm_sources and supports_pre:
        def prepare(idx, source):
            return _prepare_page_perception(source, out_root / f'page-{idx:02d}',
                ocr_data=pre_ocr_by_src.get(source), deck_master=deck_master)

        def plan(prep):
            return extract_blueprint(prep['page_src_path'], prep['ocr_data'], prep['layout_data'], prep['cache_dir'],
                anchor_pack=prep['anchor_pack'], masks=prep['masks'], layer_dir=prep['layer_dir'],
                deck_master=deck_master, job=job)

        prepared = run_pipelined_perception_and_blueprints(norm_sources,
            prepare_page_perception_fn=prepare, extract_blueprint_fn=plan)
        harmonized, harmonizer_report = harmonize_deck_blueprints([row[1] for row in prepared],
            image_sizes=[row[0]['image_size'] for row in prepared],
            anchor_packs=[row[0]['anchor_pack'] for row in prepared], deck_master=deck_master)

    icon_vector_pool = DeckIconVectorPool()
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
        res = reconstruct_page_native(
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
    return deck_master, harmonizer_report, icon_vector_pool, page_results


def _review_draft_pages(
    draft_renders, page_results, draft_lines, draft_comp, run_vlm_review, review_records,
    draft_render_backend, job, icon_vector_pool, use_matting, candidates_by_page,
):
    if len(draft_renders) == len(page_results):
        for idx, (res, rnd_p) in enumerate(zip(page_results, draft_renders), 1):
            pass1_rnd_rgb = np.asarray(Image.open(rnd_p).convert('RGB'))
            res['pass1_state']['office_text_lines'] = draft_lines.get(idx, {})
            gate = evaluate_regional_gate(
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
                'vlm_verdict': 'SKIPPED',
                'crop_review': {'status': 'SKIPPED_NO_REGIONS' if run_vlm_review else 'SKIPPED_DISABLED'},
            }
            if gate['verdict'] == 'PASS':
                if res.get('text_free_surface') is not None:
                    res['text_free_surface'].prefixes = None
                review_records.append(page_rev)
                continue

            # Phase 5B Step 1: Deterministic auto-repairs (0 VLM calls)
            det_patch, det_meta = _compatible_stage(run_deterministic_auto_repairs)(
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
                vlm_patch, vlm_rec = request_crop_refinement_patches(
                    res['source_rgb'],
                    pass1_rnd_rgb,
                    res['pass1_state'],
                    rem_regions,
                    res['anchor_pack'],
                    res['work_dir'] / 'cache',
                    job=job,
                )
                page_rev['vlm_verdict'] = vlm_patch.verdict
                page_rev['vlm_called'] = vlm_rec.get('vlm_called', vlm_rec.get('status') in ('READY', 'FAILED'))
                page_rev['crop_review'] = {
                    k: v for k, v in vlm_rec.items() if k != 'patch'
                }

            combined_patch = merge_crop_patches(det_patch, vlm_patch)
            ocr_lines_p = res['ocr_data'].get('lines', [])
            cand_measured, changed = apply_refinement_patch(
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

            cand_assets, cand_bundle = _run_stage4_extract_assets(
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

            cand_bg, bg_delta_info = refresh_clean_background_incremental(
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

            cand_ir, cand_ir_path = _run_stage6_synthesize_ir(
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


def _verify_deck_candidates(
    candidates_by_page, page_results, out_root, render, draft_comp, revised_any,
    hybrid_recompile_needed, draft_renders, draft_render_backend,
):
    if candidates_by_page:
        cand_deck_irs = [
            candidates_by_page[i]['cand_ir_path'] if i in candidates_by_page else page_results[i - 1]['ir_path']
            for i in range(1, len(page_results) + 1)
        ]
        cand_comp = compile_slide_irs(cand_deck_irs, out_root / 'pass2_cand_compile')
        cand_renders, cand_render_backend = render(
            cand_comp['pptx'],
            cand_deck_irs,
            out_root / 'pass2_cand_render',
            fallback_previews=cand_comp['previews'],
        )
        cand_lines = _office_text_layouts(cand_renders, cand_render_backend, cand_comp['pptx'], page_results)

        for idx, cand_info in candidates_by_page.items():
            res = page_results[idx - 1]
            wdir = res['work_dir']
            p2_rnd_rgb = np.asarray(Image.open(cand_renders[idx - 1]).convert('RGB'))
            cand_info['pass2_state']['office_text_lines'] = cand_lines.get(idx, {})

            ver = verify_and_merge_patch_groups(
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
                _stage_verified_subset(res, ver['merged_state'], 0)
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
            from .render_budget import verify_hybrid_deck
            final_comp, final_renders, final_render_backend, revised_any = verify_hybrid_deck(
                None, page_results, candidates_by_page, out_root,
                draft_comp, draft_renders, draft_render_backend, render)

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
                    final_p_mae > p1_p_mae + nondegradation_tolerance(cand_info.get('kept_groups', []))
                    and p1_picto == 0
                    and cand_info['review_entry'].get('accepted_group_count', 0) > 0
                ):
                    _restore_first_pass(res)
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
                    final_comp = compile_slide_irs(nondeg_ir_paths, out_root / 'final_compile_nondeg')
                    final_renders, final_render_backend = render(
                        final_comp['pptx'],
                        nondeg_ir_paths,
                        out_root / 'final_render_nondeg',
                        fallback_previews=final_comp['previews'],
                    )
    else:
        final_comp = draft_comp
        final_renders = draft_renders
        final_render_backend = draft_render_backend
    return revised_any, final_comp, final_renders, final_render_backend
