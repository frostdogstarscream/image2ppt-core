"""Bounded verification of a deck assembled from independently accepted repairs."""
from ..emit.compiler_bridge import compile_slide_irs
from ..review.hybrid_merge import verify_and_merge_patch_groups
from .bg_refresh import _restore_first_pass, _stage_verified_subset
from .render_evidence import _office_text_layouts
from types import SimpleNamespace
import numpy as np
from PIL import Image


def verify_hybrid_deck(hooks, page_results, candidates_by_page, out_root,
                       draft_comp, draft_renders, draft_render_backend, render):
    if hooks is None:
        hooks = SimpleNamespace(compile_slide_irs=compile_slide_irs, _office_text_layouts=_office_text_layouts,
                                verify_and_merge_patch_groups=verify_and_merge_patch_groups,
                                _restore_first_pass=_restore_first_pass, _stage_verified_subset=_stage_verified_subset)
    revised_any = any(info['kept_groups'] for info in candidates_by_page.values())
    for iteration in range(2):
        final_ir_paths = [r['ir_path'] for r in page_results]
        label = 'final' if iteration == 0 else f'final_verified_{iteration}'
        final_comp = hooks.compile_slide_irs(final_ir_paths, out_root / f'{label}_compile')
        final_renders, final_render_backend = render(
            final_comp['pptx'], final_ir_paths, out_root / f'{label}_render',
            fallback_previews=final_comp['previews'],
        )
        if len(final_renders) != len(page_results):
            raise RuntimeError('Missing page render for merged native repair')
        final_lines = hooks._office_text_layouts(final_renders, final_render_backend, final_comp['pptx'], page_results)
        reduced = False
        for idx, info in candidates_by_page.items():
            if not info.get('hybrid') or not info['kept_groups']:
                continue
            page = page_results[idx - 1]
            page['office_text_lines'] = final_lines.get(idx, {})
            with Image.open(final_renders[idx - 1]) as rendered:
                pixels = np.asarray(rendered.convert('RGB'))
            verification = hooks.verify_and_merge_patch_groups(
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
            if iteration == 1:
                info['kept_groups'] = []
                review['accepted_group_count'] = 0
                review['rejected_group_count'] = len(review['patch_groups'])
                review['reverted_to_verified_pass1'] = True
                hooks._restore_first_pass(page)
                final_renders[idx - 1] = draft_renders[idx - 1]
            elif info['kept_groups']:
                hooks._stage_verified_subset(page, verification['merged_state'], iteration + 1)
            else:
                hooks._restore_first_pass(page)
        if not reduced:
            break
        revised_any = any(info['kept_groups'] for info in candidates_by_page.values())
        if not revised_any:
            final_comp, final_renders, final_render_backend = draft_comp, draft_renders, draft_render_backend
            break

        if iteration == 1:
            winner_paths = [page['ir_path'] for page in page_results]
            final_comp = hooks.compile_slide_irs(winner_paths, out_root / 'final_winners_compile')
            if final_render_backend == 'office_com':
                # Calibration receipts must bind every page to this exact final package.
                final_renders, final_render_backend = render(
                    final_comp['pptx'], winner_paths, out_root / 'final_winners_render',
                    fallback_previews=final_comp['previews'],
                )
                if len(final_renders) != len(winner_paths):
                    raise RuntimeError(f'Incomplete final_winners_render: expected {len(winner_paths)} slides, got {len(final_renders)}')
    return final_comp, final_renders, final_render_backend, revised_any


def nondegradation_tolerance(groups):
    """Only verified structural repairs earn the small font-AA noise allowance."""
    improved = any(
        group.get('overlap_after', 0) < group.get('overlap_before', 0)
        or group.get('exploded_view_violations', 0) < group.get('exploded_view_before', 0)
        for group in groups)
    return 0.35 if improved else 0.05
