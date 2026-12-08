"""Complete Office calibration and produce the native deck receipt."""
from __future__ import annotations
from ...materialize import digest
from ...materialize import write
from ..calibration.office_loop import CalibrationVerificationError
from ..calibration.office_loop import _calibrate_office_text
from .render_evidence import _office_text_layouts
import copy
import subprocess
import shutil


def _finish_native_deck(
    page_results, final_render_backend, max_office_renders, total_budget, pre_ledger, pre_cal_ran,
    final_comp, final_renders, out_root, fit_spacing, pre_step5_scores, pre_calibrated,
    total_deck_renders, harmonizer_report, revised_any, draft_render_backend, deck_master,
    review_records,
):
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
        raise CalibrationVerificationError('A hard render budget requires a verified Office baseline')
    revised_page_idxs = {idx for idx, page in enumerate(page_results, 1)
                         if page['ir'] != page['pass1_state']['ir']}
    rem_budget = max(0, total_budget - pre_ledger.get('candidate_renders', 0) - pre_ledger.get('final_verify_renders', 0))
    unfinished_cal_pages = set(pre_ledger.get('unapplied_pages', ())) | set(pre_ledger.get('pending_pages', ()))
    post_eligible_pages = (revised_page_idxs | unfinished_cal_pages) if pre_cal_ran else None
    if final_render_backend == 'office_com' and ((bool(post_eligible_pages) and rem_budget > 0) or max_office_renders is not None or not pre_cal_ran):
        try:
            final_comp, final_renders, final_render_backend, calibrated = _calibrate_office_text(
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
        except CalibrationVerificationError:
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
        write(page['ir_path'], page['ir'])
    final_pptx = out_root / 'result.pptx'
    shutil.copy2(final_comp['pptx'], final_pptx)
    from ..review.quality_hard_gate import evaluate_delivery_hard_gate
    delivery_lines = _office_text_layouts(final_renders, final_render_backend, final_comp['pptx'], page_results)
    for index, page in enumerate(page_results, 1):
        page['office_text_lines'] = delivery_lines.get(index, {})
    summary = {
        'total_deck_renders': total_deck_renders + ledger.get('candidate_renders', 0) + ledger.get('final_verify_renders', 0),
        'hard_gate_summary': evaluate_delivery_hard_gate(pages=page_results),
        'deck_harmonizer': harmonizer_report,
        'pptx': str(final_pptx),
        'pptx_sha256': digest(final_pptx),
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
    write(out_root / 'summary.json', summary)
    return summary
