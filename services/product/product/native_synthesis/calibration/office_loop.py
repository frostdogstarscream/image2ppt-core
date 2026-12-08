"""Office calibration proposals, render verification and state synchronization."""
from __future__ import annotations
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import ioa as _ioa
from ..core.state import clone_measured_state
from ..emit.compiler_bridge import compile_slide_irs
from ..orchestration.render_evidence import _office_text_layouts
from ..orchestration.render_evidence import _render_deck_with_provenance
from ..review.gate_checks import _native_layout_conflicts
from ..review.gate_checks import _office_card_overflows
from ..review.gate_checks import _office_text_regressions
from ..review.regional_evaluator import evaluate_regional_gate
from ..style_layout.text_deoverlap import _sync_text_styles_dict
from ..style_layout.text_grid import _font_peer_groups
from .table_calibration import propose_table_calibration
from .text_calibration import center_locked_text_ids, propose_text_calibration
from .text_calibration import lock_office_peer_sizes
from .text_spacing import propose_text_spacing
import subprocess
import copy
import math
from pathlib import Path
import numpy as np
from PIL import Image
from .overflow_recovery import collision_progress
from ..core.state import SlideState
from ...materialize import write

def _verify_calibrated_text(page, original, candidate, changes, before_lines, after_lines):
    """Keep only changes whose actual Office ink improves without newly wrapping or colliding."""
    original_nodes = {n['id']: n for n in page['ir']['nodes'] if n['type'] == 'text'}
    proposed_nodes = {**original_nodes, **changes}
    expected_rows = {key: len(lines) for key, lines in before_lines.items()}
    intended_rows = {key: max(1, len([line for line in node.get('text', '').splitlines() if line.strip()])) for key, node in original_nodes.items()}
    unwrapped = {key for key in intended_rows if intended_rows[key] <= len(after_lines.get(key, [])) < len(before_lines.get(key, []))}
    expected_rows.update({key: intended_rows[key] for key in unwrapped})
    regressions = _office_text_regressions(original_nodes, proposed_nodes, before_lines, after_lines, expected_rows)
    old_spill = _office_card_overflows(page['measured'], before_lines, page.get('anchor_pack'))
    new_spill = _office_card_overflows(page['measured'], after_lines, page.get('anchor_pack'))
    source = page['source_rgb']
    before_error = np.abs(original.astype(np.int16) - source)
    after_error = np.abs(candidate.astype(np.int16) - source)
    previous_layout = _native_layout_conflicts(page['measured'], page['ir'], before_lines)
    next_ir = {**page['ir'], 'nodes': list(proposed_nodes.values())}
    actual_layout = _native_layout_conflicts(page['measured'], next_ir, after_lines)
    rejected = (
        set(actual_layout['severe_card_overflow_names']) - set(previous_layout['severe_card_overflow_names'])
    ) & changes.keys()
    prev_stateless = _native_layout_conflicts(page['measured'], page['ir'], None)
    next_stateless = _native_layout_conflicts(page['measured'], next_ir, None)
    rejected.update((set(next_stateless['severe_card_overflow_names'])
                     - set(prev_stateless['severe_card_overflow_names'])) & changes.keys())
    for pair in actual_layout['text_on_text_overlap_pairs']:
        if pair not in previous_layout['text_on_text_overlap_pairs']:
            rejected.update(changes.keys() & set(pair))

    def local_error(errors, boxes):
        x = max(0, math.floor(min(b[0] for b in boxes)) - 3)
        y = max(0, math.floor(min(b[1] for b in boxes)) - 3)
        right = min(source.shape[1], math.ceil(max(b[0] + b[2] for b in boxes)) + 3)
        bottom = min(source.shape[0], math.ceil(max(b[1] + b[3] for b in boxes)) + 3)
        return errors[y:bottom, x:right].sum()

    measured = page['measured']
    roles = {s.id: s.role for s in getattr(measured.get('blueprint'), 'shapes', ())}
    parents = measured.get('parent_of', {})
    carriers = {
        'card',
        'subcard',
        'header_pill',
        'banner',
        'section_tag',
        'arrow_tag',
        'dropdown_box',
        'outer_group_frame',
    }
    assets = {a['id']: a for a in page['ir'].get('assets', [])}
    nodes = {n['id']: n for n in page['ir']['nodes']}
    image_support = {}

    def coverage(line, box):
        return _inter_area(line, box) / max(1.0, line[2] * line[3])

    def touches_obstacle(node, old, new):
        for obj in nodes.values():
            if obj['type'] not in ('image', 'shape') or obj['id'] == node['id']:
                continue
            box = obj['bbox']
            if not any(_inter_area(line, box) for line in new):
                continue
            role = roles.get(obj['id'], obj.get('role'))
            geom = obj.get('geometry')
            lower = obj.get('z', 0) < node.get('z', 0)
            plain = obj['type'] == 'shape' and geom not in ('custom', 'line') and not obj['id'].startswith('svec-')
            inferred = not role and node.get('transparent_cells') and min(box[2:]) >= 24
            if lower and plain and (role in carriers or inferred):
                host_ids = {parents.get(node['id'])}
                if node.get('transparent_cells'):
                    consumed = set(node.get('evidence_ids', []))
                    for text in measured.get('text_nodes', []):
                        tid = text['id']
                        source_box = text.get('source_text_bbox', text.get('bbox'))
                        if (
                            f'ev-{tid}' in consumed
                            and source_box
                            and any(coverage(line, source_box) >= 0.5 for line in old)
                        ):
                            host_ids.add(parents.get(tid))
                reference = [node['source_text_bbox']] if node.get('source_text_bbox') else old
                if (
                    obj['id'] in host_ids
                    or min(coverage(line, box) for line in reference) >= 0.75
                    and min(coverage(line, box) for line in new) >= min(coverage(line, box) for line in old)
                ):
                    continue
            x, y, w, h = box
            x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
            x1, y1 = min(source.shape[1], math.ceil(x + w)), min(source.shape[0], math.ceil(y + h))
            if x1 <= x0 or y1 <= y0:
                continue

            def occupied(lines):
                mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                for lx, ly, lw, lh in lines:
                    left, top = max(x0, x, lx), max(y0, y, ly)
                    right, bottom = min(x1, x + w, lx + lw), min(y1, y + h, ly + lh)
                    if right <= left or bottom <= top:
                        continue
                    ix, iy = math.floor(left), math.floor(top)
                    cols, rows = np.arange(ix, math.ceil(right)), np.arange(iy, math.ceil(bottom))
                    widths = np.minimum(cols + 1, right) - np.maximum(cols, left)
                    heights = np.minimum(rows + 1, bottom) - np.maximum(rows, top)
                    view = mask[iy - y0 : math.ceil(bottom) - y0, ix - x0 : math.ceil(right) - x0]
                    np.maximum(view, heights[:, None] * widths, out=view)
                return mask

            added = np.maximum(0, occupied(new) - occupied(old))
            if obj['type'] == 'image' and page.get('work_dir') and obj.get('asset_id') in assets:
                if obj['id'] not in image_support:
                    path = Path(page['work_dir']) / assets[obj['asset_id']]['path']
                    if path.is_file():
                        with Image.open(path) as image:
                            alpha = (
                                image.convert('RGBA')
                                .getchannel('A')
                                .resize((math.ceil(x + w) - math.floor(x), math.ceil(y + h) - math.floor(y)))
                            )
                            image_support[obj['id']] = (
                                np.asarray(alpha)[
                                    y0 - math.floor(y) : y1 - math.floor(y),
                                    x0 - math.floor(x) : x1 - math.floor(x),
                                ]
                                > 32
                            )
                if obj['id'] in image_support:
                    added *= image_support[obj['id']]
            pixels = added > 0
            if not pixels.any():
                continue
            depth_x, depth_y = added.sum(axis=1).max(), added.sum(axis=0).max()
            if min(w, h) <= 3 or geom == 'line' or role == 'divider_line':
                vertical = h > w
                cross = depth_x if vertical else depth_y
                axis = 0 if vertical else 1
                center = box[axis] + box[axis + 2] / 2

                def crosses(lines):
                    return any(line[axis] < center < line[axis] + line[axis + 2] for line in lines)

                if (cross >= 1 or crosses(new) and not crosses(old)) and np.count_nonzero(
                    pixels.any(axis=1 if vertical else 0)
                ) >= 4:
                    return True
            elif min(depth_x, depth_y) > 1 and added.sum() > 4:
                return True
            if after_error[y0:y1, x0:x1][pixels].mean() > before_error[y0:y1, x0:x1][pixels].mean() + 1:
                return True
        return False

    collision_improvements = set()
    for key, node in changes.items():
        if node['type'] == 'table':
            cells = [f'{key}[{ri},{ci}]' for ri, row in enumerate(node['rows'], 1)
                     for ci, text in enumerate(row, 1) if text]
            for cell in cells:
                old, new = before_lines.get(cell), after_lines.get(cell)
                if (not old or not new or len(old) != len(new)
                        or touches_obstacle(node, old, new)
                        or local_error(after_error, old + new) > local_error(before_error, old + new)):
                    rejected.add(key)
                    break
            table_boxes = [nodes[key]['bbox'], node['bbox']]
            if local_error(after_error, table_boxes) >= local_error(before_error, table_boxes):
                rejected.add(key)
            continue
        if (key in regressions or not after_lines.get(key) or (key not in unwrapped and len(after_lines[key]) != len(before_lines[key]))
                or new_spill.get(key, 0) > old_spill.get(key, 0) + 1):
            rejected.add(key)
            continue
        if touches_obstacle(node, before_lines[key], after_lines[key]):
            rejected.add(key)
            continue
        for peer, lines in after_lines.items():
            if peer == key or peer not in before_lines:
                continue
            overlap = max((_ioa(a, b) for a in after_lines[key] for b in lines), default=0)
            if overlap >= .20:
                previous = max((_ioa(a, b) for a in before_lines[key] for b in before_lines[peer]), default=0)
                if overlap > previous + .10:
                    rejected.add(key)
                    break
        safe, less_collision, peer_boxes = collision_progress(key, before_lines, after_lines)
        if safe and less_collision:
            collision_improvements.add(key)
        boxes = [node['source_text_bbox'], *before_lines[key], *after_lines[key], *peer_boxes]
        if not safe or (not less_collision and key not in unwrapped and local_error(after_error, boxes) >= local_error(before_error, boxes)):
            rejected.add(key)
    if not rejected and not unwrapped and not collision_improvements and after_error.sum() > before_error.sum():
        return set(changes)
    return rejected


class CalibrationVerificationError(RuntimeError):
    """No complete Office-rendered package satisfies the delivery constraints."""


def _calibrate_office_text(
    pages, compiled, renders, backend, directory, *, fit_spacing=False, max_office_renders=None, report=None,
    max_rounds=None, eligible_pages=None, baseline_scores: dict[int, dict] | None = None,
    render_budget: int | None = None,
):
    from ...scorecard import fidelity
    from ...tolerance_config import load_tolerance_config

    ledger = report if report is not None else {}
    ledger.update(candidate_renders=0, final_verify_renders=0, office_calibrated_spacing={})
    budget = (3 if max_office_renders is None else max_office_renders) if render_budget is None else render_budget
    if not isinstance(budget, int) or budget < 0:
        raise ValueError('max_office_renders must be a nonnegative integer')
    thresholds = load_tolerance_config()['fidelity']
    indexes = range(1, len(pages) + 1)

    def read_package(package, pictures, method):
        layouts = _office_text_layouts(pictures, method, package['pptx'], pages, require_png=True)
        if len(pictures) != len(pages) or layouts.keys() != set(indexes):
            raise CalibrationVerificationError('Incomplete or mismatched whole-deck Office receipts')
        frames = {}
        for idx, page, picture in zip(indexes, pages, pictures):
            with Image.open(picture) as im:
                image = np.asarray(im.convert('RGB'))
            if image.shape != page['source_rgb'].shape:
                raise CalibrationVerificationError(f'Page {idx} uses a different raster scale')
            frames[idx] = (image, layouts[idx], fidelity(page['source_rgb'], image))
        return frames

    def within_hard_limits(score):
        return (score['ssim'] >= thresholds['hard_min_ssim']
                and score['delta_e2000_p95'] <= thresholds['hard_max_delta_e2000_p95'])

    def improves(score, before):
        ssim_floor = before['ssim'] - 0.0005
        de_ceiling = before['delta_e2000_p95']
        if within_hard_limits(before):
            ssim_floor = max(ssim_floor, thresholds['hard_min_ssim'])
            de_ceiling = min(de_ceiling + 0.15, thresholds['hard_max_delta_e2000_p95'])
        return (score['mae_rgb'] < before['mae_rgb']
                and score['ssim'] >= ssim_floor and score['delta_e2000_p95'] <= de_ceiling)

    def render(states, phase):
        label = f"office_{phase}_{ledger[phase+'_renders'] + 1}"
        paths = [s['path'] for s in states.values()]
        package = compile_slide_irs(paths, directory / (label + '_compile'))
        ledger[phase + '_renders'] += 1
        pictures, method = _render_deck_with_provenance(
            package['pptx'], paths, directory / (label + '_render'), package['previews']
        )
        return (package, pictures, method), read_package(package, pictures, method)

    initial = (compiled, renders, backend)
    frames = read_package(*initial)
    best = {
        i: dict(ir=page['ir'], path=page['ir_path'], frame=frames[i], font=set(), spacing=set())
        for i, page in zip(indexes, pages)
    }
    verified = []

    def remember(package, states):
        for idx, state in states.items():
            score = state['frame'][2]
            baseline = (baseline_scores or {}).get(idx, frames[idx][2])
            if not (within_hard_limits(score) or improves(score, baseline)
                    or max_office_renders is None and state['path'] == pages[idx - 1]['ir_path']):
                return False
            page = pages[idx - 1]
            if max_office_renders is not None and 'blueprint' in page.get('measured', {}):
                image, lines, _ = state['frame']
                gate = evaluate_regional_gate(
                    page['source_rgb'],
                    image,
                    page['measured'],
                    page.get('asset_bundle'),
                    page.get('anchor_pack'),
                    state['ir'],
                    pptx_path=package[0]['pptx'],
                    slide=idx,
                    work_dir=page.get('work_dir'),
                    office_text_lines=lines,
                )
                # High visual-error regions are soft review signals; ownership and editing defects are hard.
                if any(
                    set(region.triggers) - {'high_object_visual_error', 'high_tile_visual_error'}
                    for region in gate['failing_regions']
                ):
                    return False
                if any(count for key, count in gate['checks']['exploded_view'].items() if key.endswith('_count')):
                    return False
        verified.append((sum(s['frame'][2]['mae_rgb'] for s in states.values()), package, dict(states)))
        return True

    ledger['office_calibration_rounds'] = []
    remember(initial, best)
    fallback, second_spacing, proposals, peer_groups = {}, {}, {}, {}
    _propose_page_calibrations(
        indexes, pages, eligible_pages, proposals, fallback, second_spacing, peer_groups, best, frames,
        fit_spacing,
    )

    last = None
    pending = {}
    for round_no in range(1, min(2, budget, max_rounds if max_rounds is not None else 2) + 1):
        if not any(proposals.values()):
            if round_no == 1 or last or not any(s['font'] or s['spacing'] for s in best.values()):
                break
        states = dict(best)
        for i, updates in proposals.items():
            if not updates:
                continue
            prior = best[i]
            ir = {
                **prior['ir'],
                'nodes': [updates[n['id']][0] if n['id'] in updates else n for n in prior['ir']['nodes']],
            }
            path = pages[i - 1]['work_dir'] / f'joint-fit-{round_no}.json'
            write(path, ir)
            states[i] = {
                **prior,
                'ir': ir,
                'path': path,
                'font': prior['font'] | {k for k, v in updates.items() if v[1] == 'font'},
                'spacing': prior['spacing'] | {k for k, v in updates.items() if v[1] == 'spacing'},
            }
        try:
            package, actual = render(states, 'candidate')
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            ledger['office_calibration_error'] = str(error)
            last = None
            break
        round_report = {}
        ledger['office_calibration_rounds'].append(round_report)
        pending = {}
        rejected_pages = set()
        for i, page in zip(indexes, pages):
            updates = proposals.get(i, {})
            previous, previous_lines, previous_score = best[i]['frame']
            image, lines, score = actual[i]
            round_report[i] = {'proposed': sorted(updates), 'before': previous_score, 'after': score}
            if not updates:
                # Repackaging a frozen page must preserve the verified line layout and raster.
                if lines != previous_lines or not np.array_equal(image, previous):
                    rejected_pages.add(i)
                continue
            replacements = {k: v[0] for k, v in updates.items()}
            rejected = _verify_calibrated_text(
                {**page, 'ir': best[i]['ir']}, previous, image, replacements, previous_lines, lines
            )
            if not improves(score, previous_score) and not rejected:
                rejected = set(updates)
            previous_nodes = {node['id']: node for node in best[i]['ir']['nodes']}
            for group in peer_groups[i]:
                resized = {
                    key
                    for key in group
                    if key in replacements and replacements[key].get('font') != previous_nodes[key].get('font')
                }
                if resized & rejected:
                    rejected.update(resized)
            round_report[i]['rejected'] = sorted(rejected)
            if rejected:
                rejected_pages.add(i)
                if round_no == 1:
                    retry = {k: v for k, v in updates.items() if k not in rejected}
                    retry.update(
                        {
                            k: (fallback[i][k], 'font')
                            for k in rejected
                            if updates[k][1] == 'spacing' and k in fallback[i]
                        }
                    )
                    pending[i] = retry
                continue
            best[i] = {**states[i], 'frame': actual[i]}
            if round_no == 1 and second_spacing[i] and fit_spacing:
                follow = propose_text_spacing(page['source_rgb'], image, states[i]['ir'], lines)
                pending[i] = {k: (n, 'spacing') for k, n in follow.items() if k in second_spacing[i]}
        if not rejected_pages:
            last = (package, dict(best)) if remember(package, best) else None
        else:
            last = None
        proposals = pending

    if (
        last is None
        and any(s['font'] or s['spacing'] for s in best.values())
        and budget > ledger['candidate_renders']
    ):
        # If every survivor already belongs to an intact verified package, reuse its exact bytes.
        intact = next(
            (
                (pkg, state)
                for _, pkg, state in verified
                if all(state[i]['path'] == best[i]['path'] for i in indexes)
            ),
            None,
        )
        if intact:
            last = intact
        elif ledger['candidate_renders'] == 2:
            try:
                package, actual = render(best, 'final_verify')
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                ledger['office_calibration_error'] = str(error)
            else:
                if all(
                    np.array_equal(actual[i][0], best[i]['frame'][0]) and actual[i][1] == best[i]['frame'][1]
                    for i in indexes
                ):
                    last = (package, best) if remember(package, best) else None
    if last:
        chosen, states = last
    elif verified:
        _, chosen, states = min(verified, key=lambda entry: entry[0])
    elif max_office_renders is not None:
        raise CalibrationVerificationError('No fully verified whole deck fits the Office render budget')
    else:
        ledger['office_calibration_error'] = 'No candidate satisfied all page fidelity gates'
        return *initial, {}
    ledger['unapplied_pages'] = [i for i in indexes if states[i]['path'] != best[i]['path']]
    ledger['pending_pages'] = sorted(i for i, updates in pending.items() if updates)
    ledger['office_pages_outside_absolute_fidelity_limits'] = [
        i for i in indexes if not within_hard_limits(states[i]['frame'][2])
    ]
    font_changes = {}
    for i, page in zip(indexes, pages):
        state = states[i]
        page.update(ir=state['ir'], ir_path=state['path'])
        if state['font']:
            font_changes[i] = sorted(state['font'])
        if state['spacing']:
            ledger['office_calibrated_spacing'][i] = sorted(state['spacing'])
    ledger['office_calibrated_text'] = font_changes
    return *chosen, (ledger['office_calibrated_spacing'] if fit_spacing else font_changes)


def _sync_calibrated_ir_to_measured(page: dict) -> None:
    original_measured = page['measured']
    measured = page['measured'] = SlideState(original_measured)
    previous = {node['id']: node for node in page['pass1_state']['ir']['nodes']}
    text_nodes = {node['id']: node for node in measured.get('text_nodes', [])}
    for node in page['ir']['nodes']:
        if node.get('type') == 'table' and node != previous.get(node['id']):
            measured.setdefault('_calibrated_tables', {})[node['id']] = copy.deepcopy(node)
        if node.get('type') != 'text' or node['id'] not in text_nodes or node == previous.get(node['id']):
            continue
        target = text_nodes[node['id']]
        target['bbox'] = copy.deepcopy(node['bbox'])
        if 'font' in node:
            target.setdefault('font', {}).update(copy.deepcopy(node['font']))
        for field in ('paragraphs', 'runs', 'character_spacing_pt', 'line_spacing_pt'):
            if field in node:
                target[field] = copy.deepcopy(node[field])
        measured.setdefault('_locked_fields', {}).setdefault(node['id'], set()).update({'bbox', 'size_pt'})
    measured['text_styles'] = _sync_text_styles_dict(measured.get('text_nodes', []))
    original_measured.update(measured)
    page['pass1_state']['ir'] = copy.deepcopy(page['ir'])
    page['pass1_state']['measured'] = clone_measured_state(measured)
    page['ir_path'] = page['work_dir'] / 'slideir.json'
    write(page['ir_path'], page['ir'])
    write(page['work_dir'] / 'pass1' / 'slideir.json', page['ir'])


def _propose_page_calibrations(
    indexes, pages, eligible_pages, proposals, fallback, second_spacing, peer_groups, best, frames,
    fit_spacing,
):
    for i, page in zip(indexes, pages):
        if eligible_pages is not None and i not in eligible_pages:
            proposals[i] = {}
            fallback[i], second_spacing[i], peer_groups[i] = {}, set(), []
            continue
        ir = best[i]['ir']
        image, layout, _ = frames[i]
        args = page['source_rgb'], image, ir, layout
        font = propose_text_calibration(*args)
        tables = propose_table_calibration(*args, fit_spacing=fit_spacing)
        spacing = propose_text_spacing(*args) if fit_spacing else {}
        original = {n['id']: n for n in ir['nodes']}
        for key in center_locked_text_ids(page.get('measured', {})):
            spacing.pop(key, None)
            if key in font:
                font[key]['bbox'] = list(original[key]['bbox'])
                if font[key] == original[key]:
                    del font[key]
        severe = {
            key for key, n in font.items() if max(abs(n['bbox'][j] - original[key]['bbox'][j]) for j in (0, 1)) > 8
        }
        measured = page.get('measured', {})
        peers = measured.get('font_peer_groups')
        if peers is None and measured.get('blueprint'):
            peers = _font_peer_groups(measured['blueprint'], measured.get('parent_of', {}), ir['nodes'])
        peers = peer_groups[i] = peers or []
        lock_office_peer_sizes(font, ir, peers, measured.get('_locked_fields') or {})
        for group in peers:
            for key in group:
                spacing.pop(key, None)
        fallback[i] = font
        second_spacing[i] = severe
        proposals[i] = {k: (n, 'font') for k, n in {**font, **tables}.items()}
        proposals[i].update({k: (n, 'spacing') for k, n in spacing.items() if k not in severe})
