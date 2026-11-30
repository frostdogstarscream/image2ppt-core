"""Independent stateless delivery audit & form-aware scorecard gate (W6 + W7).

Evaluates the compiled PPTX and actual PowerPoint render independently of the
executing OpenCode Agent session:
  1) Runs `PageScorecard/1` directly on OOXML + Office render + OCR inventory;
  2) Computes form-aware proper-representation fraction (treating framed photos
     and brand logos delivered as movable image modules as proper PPT form, distinct
     from unrecovered cards/texts) and `PageStructureInventory/1` recall;
  3) Runs a stateless VLM visual audit (isolated session ID, zero confirmation bias)
     capable of catching missing text/objects, ghosting, and uneditable titles.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
import uuid

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ..contracts import intersection
from ..materialize import digest, write
from ..parallel_store import Store, key
from .. import scorecard
from ..tolerance_config import load_tolerance_config


class AuditDefect(BaseModel):
    model_config = ConfigDict(extra='ignore')
    severity: Literal['critical', 'minor']
    category: Literal[
        'missing_content', 'duplicate_ghosting', 'text_corruption',
        'uneditable_title_or_card', 'font_or_shade_deviation', 'other',
    ]
    description: str = Field(min_length=1, max_length=1000)
    bbox: list[float] | None = None


class VLMIndependentAuditReply(BaseModel):
    model_config = ConfigDict(extra='ignore')
    passed: bool
    defects: list[AuditDefect] = Field(default_factory=list, max_length=50)
    summary: str = Field(default='', max_length=2000)


def _policy_digest(tolerance: dict) -> str:
    return key({'tolerance': tolerance, 'audit': digest(__file__), 'scorecard': digest(scorecard.__file__)})


def audit_is_current(report: dict | None, composition: dict) -> bool:
    """A previous pass is reusable only for the same deck, scoring rules and limits."""
    return bool(report and report.get('composition_sha256') == key(composition)
                and report.get('policy_sha256') == _policy_digest(load_tolerance_config()))


def compute_inventory_and_form_metrics(
    sc: dict,
    inventory: dict | None,
    *,
    ui_boxes: list[list[float]] | None = None,
) -> dict:
    """Measure production inventory coverage separately from frozen reference recall."""
    elements = [e for e in (inventory or {}).get('elements', []) if e.get('category') != 'background_scenery']
    objects = list(sc.get('objects', []))
    objects.extend({**cell, 'class': 'text'} for obj in sc.get('objects', []) for cell in obj.get('cells', []))
    kinds = {
        'title': ('text',), 'section_header': ('text',), 'body_text': ('text',),
        'card_shape': ('shape',), 'ribbon_shape': ('shape',), 'badge_shape': ('shape',),
        'divider': ('shape',), 'chart': ('chart',), 'table': ('table',),
        'photo': ('asset', 'opaque_picture'), 'logo': ('asset', 'opaque_picture'),
        'icon': ('asset', 'shape'), 'embedded_ui': ('opaque_picture', 'asset'),
    }
    pairs = []
    detected = set()
    delivered_ui = [
        obj for obj in objects
        if obj.get('class') in ('opaque_picture', 'asset') and len(obj.get('bbox', [])) == 4
        and any(intersection(obj['bbox'], ub) >= 0.60 * max(1.0, float(ub[2]) * float(ub[3])) for ub in (ui_boxes or ()))
    ]
    for i, el in enumerate(elements):
        for j, obj in enumerate(objects):
            if obj.get('class') in ('plate', 'background', 'duplicate_picture'):
                continue
            eb, ob = el['bbox'], obj['bbox']
            overlap = intersection(eb, ob)
            union = eb[2]*eb[3] + ob[2]*ob[3] - overlap
            if union <= 0 or overlap / union < 0.5:
                continue
            detected.add(i)
            if obj.get('class') not in kinds.get(el.get('category'), ()):
                continue
            if obj['class'] == 'text':
                expected = ''.join((el.get('text') or el.get('label') or '').split())
                if not expected or expected != ''.join(obj.get('text', '').split()):
                    continue
            pairs.append((overlap / union, i, j))
    assigned, used = {}, set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in assigned and j not in used:
            assigned[i] = objects[j]['name']
            used.add(j)
    # Elements enclosed inside a delivered embedded_ui picture module are legitimately represented by that module.
    for i, el in enumerate(elements):
        if i in assigned or el.get('category') == 'title':
            continue
        eb = el.get('bbox') or []
        if len(eb) != 4:
            continue
        ea = max(1.0, float(eb[2]) * float(eb[3]))
        host_ui = next(
            (u for u in delivered_ui if intersection(eb, u['bbox']) >= 0.70 * ea),
            None,
        )
        if host_ui is not None:
            detected.add(i)
            assigned[i] = host_ui['name']
    rows = [{**el, 'detected': i in detected, 'correct_form': i in assigned,
             'office_object': assigned.get(i), 'specified_edit': 'UNKNOWN'} for i, el in enumerate(elements)]
    titles = [r for r in rows if r['category'] == 'title']
    fraction = len(assigned)/len(rows) if rows else None
    return {'inventory_available': bool(rows), 'total_items': len(rows) if rows else None,
            'matched_items': len(assigned) if rows else None, 'inventory_coverage': fraction,
            'recall': None, 'proper_form_object_fraction': fraction,
            'main_title_editable': all(r['correct_form'] for r in titles) if titles else None,
            'objects': rows, 'missing_items': [r for r in rows if not r['correct_form']][:25]}


def _stateless_vlm_audit(
    state,
    source_path: Path,
    render_path: Path,
    owner_preview_path: Path,
    sc_summary: dict,
    *, deck_path: Path, edit_panels: list[Path],
) -> dict:
    """Call VLM in a fresh stateless session (separate from Agent conversation) to audit visual fidelity."""
    from ..recovery.adaptive_policy import AdaptiveBudget
    from .provider import resolve_review_config, review_actor
    from . import review_control

    request = json.loads((state.job / 'request.json').read_text('utf8'))
    page_count = max(1, len(request.get('sources') or [1]))
    budget = AdaptiveBudget(Store(state.job / 'state'), request.get('adaptive_budget'), page_count=page_count)
    review_model = None

    try:
        review_provider, _, _, review_model = resolve_review_config(state.job)
        audit_key = key({
            'schema': 'StatelessVisualAudit/2', 'provider': review_provider, 'model': review_model,
            'policy': key(load_tolerance_config()),
            'review_code': digest(__file__), 'controls': digest(review_control.__file__),
            'scorecard': key(sc_summary), 'deck': digest(deck_path),
            'edit_panels': [digest(p) for p in edit_panels],
            'source_sha256': digest(source_path),
            'render_sha256': digest(render_path),
            'owner_sha256': digest(owner_preview_path),
        })
        cache_dir = state.job / 'cache/independent-audit'
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f'{audit_key}.json'
        if cache_file.is_file():
            return {**json.loads(cache_file.read_text('utf8')), 'status': 'CACHED'}

        system_prompt = (
            'You are an independent PowerPoint reconstruction QA auditor (separate from the builder agent). '
            'The first three images are: (1) original source slide, (2) actual PowerPoint rendered slide, '
            'and (3) pixel-ownership map (red=unrecovered source-plate, blue=native shape, dark=native text, '
            'green=transparent asset, yellow=movable picture crop), plus objective scorecard metrics. '
            'Additional panels show actual Office edits. Check original positions for old text and neighbors for damage. '
            'Check strictly for CRITICAL defects (`severity="critical"`): '
            'missing/deleted text or graphics in image (2) vs (1), corrupted/wrong text wording, or severe '
            'double-rendered ghosting. Subtle font-weight, shadow omission, or minor gradient shade differences '
            'are `severity="minor"` (`font_or_shade_deviation`) and MUST NOT fail the audit (`passed=true`). '
            'Set `passed=false` ONLY when a `severity="critical"` defect exists.'
        )
        _, _, reviewer = review_actor(state.job, f'independent-audit-{uuid.uuid4().hex}')
        control = review_control.verify_reviewer(reviewer, cache_dir / 'controls', budget)
        if not control['passed']:
            return {'status': 'CONTROL_UNVERIFIED', 'passed': False, 'control': control,
                    'provider': review_provider, 'model': review_model,
                    'critical_defects': [], 'minor_deviations': []}
        reserved_audit = False
        for attempt in (0, 1):
            if budget.reserve('model_calls', {'tool': 'audit_delivery', 'key': audit_key, 'attempt': attempt}):
                reserved_audit = True
                break
        if not reserved_audit:
            raise RuntimeError('previous independent audit response unknown')
        raw = reviewer.ask(system_prompt, {'scorecard': sc_summary},
                           [source_path, render_path, owner_preview_path, *edit_panels], VLMIndependentAuditReply)
        parsed = VLMIndependentAuditReply.model_validate(raw)
        critical = [d.model_dump() for d in parsed.defects if d.severity == 'critical']
        minor = [d.model_dump() for d in parsed.defects if d.severity != 'critical']
        verdict = {
            'status': 'READY', 'provider': review_provider, 'model': review_model,
            'reported_model': reviewer.reported_model, 'usage': reviewer.last_usage,
            'session': reviewer.session, 'receipt': audit_key, 'control': control,
            'passed': len(critical) == 0 and bool(parsed.passed),
            'critical_defects': critical,
            'minor_deviations': minor,
            'summary': parsed.summary,
        }
        write(cache_file, verdict)
        return verdict
    except Exception as exc:
        # Keep only a normalized provider status, never the arbitrary response body.
        import re
        status = re.fullmatch(r'opencode_http_(\d{3})', str(exc))
        return {
            'model': review_model, 'provider_http_status': int(status.group(1)) if status else None,
            'status': f'UNAVAILABLE:{type(exc).__name__}',
            'passed': False,
            'critical_defects': [],
            'minor_deviations': [],
            'summary': f'Independent audit unavailable ({type(exc).__name__}).',
        }


def run_delivery_audit(
    service,
    state,
    current: dict,
    directory: Path,
    *,
    use_vlm: bool = True,
) -> dict:
    """Compute per-page `PageScorecard/1`, inventory recall, tolerance gates, and stateless VLM audit."""
    tol = load_tolerance_config()
    fid_tol = tol.get('fidelity', {})
    sc_tol = tol.get('scorecard_gate', {})
    ev_tol = tol.get('exploded_view_gate', {})

    composition = service.composition(current)
    pptx_path = Path(composition['artifacts']['pptx'])
    office = composition.get('office') or {}
    office_dir = Path(office['office_directory']) if office.get('office_directory') else None

    directory.mkdir(parents=True, exist_ok=True)
    page_audits: list[dict] = []
    all_critical: list[dict] = []
    all_warnings: list[str] = []

    from .provider import has_independent_vlm_reviewer
    has_rev = has_independent_vlm_reviewer(state.job)
    effective_vlm = bool(use_vlm) and has_rev

    for idx, page_row in enumerate(current['pages'], 1):
        src_path = Path(service.source(state, idx))
        if digest(src_path) != page_row['snapshot']['source_sha256']:
            src_path = Path(page_row['snapshot']['path'])
        render_path = (office_dir / f'page-{idx:02d}-before.png') if office_dir else None
        if render_path is not None and not render_path.is_file():
            render_path = None

        ocr_data = None
        ocr_file = current.get('ocr', {}).get(str(idx))
        if ocr_file and Path(ocr_file).is_file():
            ocr_data = json.loads(Path(ocr_file).read_text('utf8'))

        inv_data = None
        inv_file = current.get('page_structure', {}).get(str(idx))
        if inv_file and Path(inv_file).is_file():
            inv_data = json.loads(Path(inv_file).read_text('utf8'))

        ui_boxes = [
            list(el['bbox']) for el in (inv_data or {}).get('elements', [])
            if el.get('category') == 'embedded_ui' and len(el.get('bbox', [])) == 4
        ]
        ui_boxes.extend(
            list(ub) for ub in (current.get('scene_relations', {}).get(str(idx), {}) or {}).get('embedded_ui_frames', [])
            if isinstance(ub, list) and len(ub) == 4
        )
        source_context = {}
        if page_row.get('ir'):
            context_file = Path(page_row['ir']).parent / 'native-source-context.json'
            if context_file.is_file():
                raw_context = json.loads(context_file.read_text('utf8'))
                if raw_context.get('source_sha256') == page_row['snapshot']['source_sha256']:
                    source_context = raw_context
                    if not ui_boxes:
                        ui_boxes.extend(source_context.get('embedded_ui', []))
            ui_f = Path(page_row['ir']).parent / 'embedded-ui-frames.json'
            if not source_context and ui_f.is_file():
                try:
                    for ub in json.loads(ui_f.read_text('utf8')):
                        if isinstance(ub, list) and len(ub) == 4:
                            ui_boxes.append(ub)
                except Exception:
                    pass

        scenery_boxes: list[list[float]] = [
            list(el['bbox']) for el in (inv_data or {}).get('elements', [])
            if el.get('category') == 'background_scenery' and el.get('source') == 'vlm'
            and len(el.get('bbox', [])) == 4
        ]
        page_role = (inv_data or {}).get('page_role')
        if not scenery_boxes:
            scenery_boxes = list(source_context.get('scenery', []))
        if not scenery_boxes and page_role in ('cover', 'section'):
            scenery_boxes = [
                list(el['bbox']) for el in (inv_data or {}).get('elements', [])
                if el.get('category') == 'background_scenery' and len(el.get('bbox', [])) == 4
            ]
        with Image.open(src_path) as sim:
            w_s, h_s = sim.size
            src_std = float(np.array(sim.convert('RGB'), dtype=np.float32).std()) if page_role in ('cover', 'section') else 0.0
        slide_area = float(max(1, w_s * h_s))
        vlm_struct_boxes = [
            list(el['bbox']) for el in (inv_data or {}).get('elements', [])
            if el.get('source') == 'vlm' and el.get('category') in ('card_shape', 'table', 'chart')
            and len(el.get('bbox', [])) == 4
            and (float(el['bbox'][2]) * float(el['bbox'][3])) < 0.65 * slide_area
        ]
        if page_role in ('cover', 'section') and src_std >= 18.0:
            ocr_line_count = len([ln for ln in (ocr_data or {}).get('lines', []) if len(ln.get('bbox', [])) == 4])
            if ocr_line_count <= 10 and len(vlm_struct_boxes) <= 2:
                scenery_area = sum(max(0.0, float(b[2])) * max(0.0, float(b[3])) for b in scenery_boxes)
                if scenery_area < 0.50 * slide_area:
                    scenery_boxes.append([0.0, 0.0, float(w_s), float(h_s)])
        protect_boxes: list[list[float]] | None = None
        if scenery_boxes:
            protect_boxes = [
                list(ln['bbox']) for ln in (ocr_data or {}).get('lines', []) if len(ln.get('bbox', [])) == 4
            ]
            protect_boxes.extend(vlm_struct_boxes)

        sc = scorecard.score_page(
            src_path, pptx_path, render_path=render_path, ocr=ocr_data, slide=idx, ui_boxes=ui_boxes,
            scenery_mask_boxes=scenery_boxes or None, protect_boxes=protect_boxes,
        )
        owner_png = directory / f'owner-preview-{idx:02d}.png'
        scorecard.save_owner_preview(src_path, pptx_path, owner_png, slide=idx)
        inv_metrics = compute_inventory_and_form_metrics(sc, inv_data, ui_boxes=ui_boxes)
        sc['inventory'] = inv_metrics
        sc_file = directory / f'scorecard-{idx:02d}.json'
        scorecard.write_json(sc_file, sc)

        # Evaluate soft vs hard fidelity & plate thresholds
        fid = sc.get('fidelity') or {}
        plate_frac = float(sc.get('raster_plate_content_fraction', 1.0))
        de_p95 = float(fid.get('delta_e2000_p95', 0.0))
        ssim_val = float(fid.get('ssim', 1.0))

        if fid:
            hard_min_ssim = float(fid_tol.get('hard_min_ssim', 0.72))
            hard_max_delta = float(fid_tol.get('hard_max_delta_e2000_p95', 26.0))
            if ssim_val < hard_min_ssim or de_p95 > hard_max_delta:
                all_critical.append({
                    'page': idx,
                    'category': 'severe_visual_divergence',
                    'description': (f'SSIM {ssim_val:.4f} (minimum {hard_min_ssim}); '
                                    f'dE00_p95 {de_p95:.2f} (maximum {hard_max_delta})'),
                })
            elif de_p95 > float(fid_tol.get('max_delta_e2000_p95', 10.0)) or ssim_val < float(fid_tol.get('min_ssim', 0.85)):
                all_warnings.append(
                    f'page {idx}: soft fidelity deviation (SSIM={ssim_val:.4f}, dE00_p95={de_p95:.2f}) recorded under native-first tolerance'
                )

        if plate_frac > float(sc_tol.get('warn_raster_plate_content_fraction', 0.35)):
            all_warnings.append(
                f'page {idx}: {plate_frac:.1%} structured content still in source-plate (target <= {sc_tol.get("target_raster_plate_content_fraction", 0.15):.0%})'
            )

        # Hard 2.5D exploded-view & recall integrity gates
        ev_info = sc.get('exploded_view') or {}
        for issue in ('text_on_text_overlap', 'severe_card_overflow', 'duplicate_backing'):
            if ev_info.get(issue + '_count', 0):
                all_critical.append(
                    {
                        'page': idx,
                        'category': issue,
                        'description': f"{ev_info[issue + '_count']} exploded-view violations",
                    }
                )
        hidden_text = sorted(set(ev_info.get('fully_covered_text_names', [])) |
                             set(ev_info.get('render_hidden_text_names', [])))
        if hidden_text:
            all_critical.append({
                'page': idx,
                'category': 'occluded_text',
                'description': f'Native text hidden by later slide objects: {hidden_text[:6]}',
            })
        if int(ev_info.get('text_punch_hole_count', 0)) > int(ev_tol.get('max_text_punch_hole_objects', 0)):
            all_critical.append({
                'page': idx,
                'category': 'text_punch_hole',
                'description': f"Container PNG(s) punched alpha=0 text holes: {ev_info.get('text_punch_hole_names', [])[:6]}",
            })
        if int(ev_info.get('ghost_png_count', 0)) > 0:
            all_critical.append({
                'page': idx,
                'category': 'ghost_png',
                'description': f"Ghost >=94% transparent PNG(s) detected: {ev_info.get('ghost_png_names', [])[:6]}",
            })
        if int(ev_info.get('nogrp_lock_count', 0)) > int(ev_tol.get('max_nogrp_locks', 0)):
            all_critical.append({
                'page': idx,
                'category': 'nogrp_lock',
                'description': f"OOXML noGrp='1' locks present ({ev_info.get('nogrp_lock_count')})",
            })
        text_sc = sc.get('text') or {}
        non_logo_cnt = int(text_sc.get('non_logo_ocr_lines') or 0)
        if non_logo_cnt > 0:
            eff_recall = text_sc['non_logo_matched_lines'] / non_logo_cnt
            min_recall = float(ev_tol.get('min_non_logo_line_recall', 0.95))
            if eff_recall < min_recall:
                all_critical.append({
                    'page': idx,
                    'category': 'low_non_logo_text_recall',
                    'description': f'Non-logo OCR recall outside embedded UI fell to {eff_recall:.2%} (< {min_recall:.0%})',
                })
        max_plate_hard = float(sc_tol.get('max_succeeded_raster_plate_content_fraction', 0.35))
        if non_logo_cnt > 4 and plate_frac > max_plate_hard:
            all_critical.append({
                'page': idx,
                'category': 'excessive_raster_plate',
                'description': f'Structured plate content {plate_frac:.1%} exceeds hard limit {max_plate_hard:.0%}',
            })

        compact_sc = {
            'page': idx,
            'object_counts': sc.get('object_counts'),
            'native_editable_content_fraction': sc.get('native_editable_content_fraction'),
            'movable_raster_content_fraction': sc.get('movable_raster_content_fraction'),
            'raster_plate_content_fraction': sc.get('raster_plate_content_fraction'),
            'fidelity': fid,
            'non_logo_line_recall': (sc.get('text') or {}).get('non_logo_line_recall'),
            'unmatched_ocr': [
                u for u in (sc.get('text') or {}).get('unmatched', []) if not u.get('is_logo')
            ][:10],
            'main_title_editable': inv_metrics.get('main_title_editable'),
            'missing_inventory_items': inv_metrics.get('missing_items', [])[:10],
        }

        edit_panels = [state.evidence(r['id'])[0] for r in composition.get('required_evidence', [])
                       if r['role'] == 'edit_panel' and Path(state.evidence(r['id'])[0]).parent.name == f'panels-{idx:02d}']
        vlm_verdict = (
            _stateless_vlm_audit(state, src_path, render_path, owner_png, compact_sc, deck_path=pptx_path, edit_panels=edit_panels)
            if (effective_vlm and render_path is not None) else {
                'status': 'SKIPPED', 'passed': False, 'critical_defects': [], 'minor_deviations': [], 'summary': '',
            }
        )
        for cd in vlm_verdict.get('critical_defects', []):
            all_critical.append({'page': idx, **cd})

        owner_ev = state.register(owner_png, 'owner_preview')
        sc_ev = state.register(sc_file, 'scorecard')
        page_audits.append({
            'page': idx,
            'scorecard_file': str(sc_file),
            'owner_preview_file': str(owner_png),
            'scorecard_evidence_id': sc_ev['id'],
            'owner_preview_evidence_id': owner_ev['id'],
            'summary': compact_sc,
            'inventory': inv_metrics,
            'vlm_audit': vlm_verdict,
        })

    deterministic_passed = bool(page_audits) and not all_critical
    vlm_verified = bool(effective_vlm) and all(
        p['vlm_audit'].get('status') in ('READY', 'CACHED') for p in page_audits
    )
    if vlm_verified:
        vlm_unverified_reason = None
    elif not use_vlm:
        vlm_unverified_reason = 'vlm_disabled'
    elif not has_rev:
        vlm_unverified_reason = 'no_vision_model'
    else:
        statuses = [p['vlm_audit'].get('status') for p in page_audits if p['vlm_audit'].get('status') not in ('READY', 'CACHED')]
        vlm_unverified_reason = statuses[0] if statuses else 'vlm_unavailable'
    audit_passed = deterministic_passed and (all(p['vlm_audit']['passed'] for p in page_audits) if effective_vlm else True)
    report = {
        'schema': 'IndependentDeliveryAudit/1',
        'tolerance_profile': tol.get('profile'),
        'composition_sha256': key(composition),
        'policy_sha256': _policy_digest(tol),
        'deterministic_passed': deterministic_passed,
        'vlm_verified': vlm_verified,
        'vlm_unverified_reason': vlm_unverified_reason,
        'passed': audit_passed,
        'critical_defects': all_critical,
        'warnings': all_warnings,
        'pages': page_audits,
    }
    write(directory / 'independent-audit.json', report)
    current['independent_audit'] = report
    return report
