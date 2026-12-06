"""Fit an editable line's height and character advance independently from its actual Office rendering."""

from copy import deepcopy

import numpy as np

from ..text_calibration import _observed_rows, _source_line_boxes


def propose_text_spacing(source, rendered, ir, office_lines):
    if source.shape != rendered.shape or source.ndim != 3 or source.shape[2] != 3 or not office_lines:
        return {}
    canvas = ir.get('canvas', {})
    height, width = source.shape[:2]
    if list(canvas.get('source_px', [])) != [width, height]:
        return {}
    target_width, _ = canvas.get('target_px', (width, height))
    point_scale = 0.75 * target_width / width
    evidence = {e['id']: e.get('text') for e in ir.get('evidence', []) if e.get('kind') == 'text'}
    proposals = {}
    for node in ir.get('nodes', []):
        text = node.get('text', '')
        if (
            node['type'] != 'text'
            or len(text.strip()) < 4
            or '\n' in text
            or node.get('runs')
            or node.get('paragraphs')
            or node.get('wrap')
            or node.get('align', 'left') != 'left'
            or not node.get('source_text_bbox')
            or node.get('text_override_reason')
        ):
            continue
        owned = [evidence[k] for k in node.get('evidence_ids', []) if k in evidence]
        rows = _observed_rows(office_lines.get(node['id']))
        if owned != [text] or len(rows) != 1:
            continue
        x, y, w, h = node['source_text_bbox']
        if w < 30 or h < 10 or h > 100:
            continue
        crop_x, crop_y = max(0, round(x - 9)), max(0, round(y - 8))
        crop = [crop_x, crop_y, min(width, round(x + w + 15)) - crop_x, min(height, round(y + h + 10)) - crop_y]
        color = np.asarray(list(bytes.fromhex(node['color'])), dtype=float)
        wanted = _source_line_boxes(source, crop, color, 1)
        actual = _source_line_boxes(rendered, crop, color, 1)
        if not wanted or not actual:
            continue
        want_x, want_y, want_w, want_h = wanted[0]
        actual_x, actual_y, actual_w, actual_h = actual[0]
        line_x, line_y, line_w, line_h = rows[0]
        if (
            min(want_h, actual_h) < 9
            or abs(line_x - actual_x) > 0.5 * actual_h
            or not 0.75 <= line_w / actual_w <= 1.30
            or abs(line_y + line_h / 2 - actual_y - actual_h / 2) > actual_h
        ):
            continue
        scale = want_h / actual_h
        dx, dy = want_x - actual_x, round(want_y + want_h / 2 - actual_y - actual_h / 2)
        if not 0.86 <= scale <= 1.14 or max(abs(dx), abs(dy)) > min(8, 0.28 * actual_h):
            continue
        # Font size controls glyph height. The residual width divided among character advances
        # sets the native spacing; this keeps the whole string editable in a single shape.
        advance = (want_w - actual_w * scale) * point_scale / (len(text) - 1)
        if abs(advance) < 0.18 or abs(advance) > 4.5:
            continue
        fx, fy, fw, fh = node['bbox']
        if fx + dx < 0 or fy + dy < 0 or fx + dx + fw > width + 0.5 or fy + dy + fh > height + 0.5:
            continue
        update = deepcopy(node)
        update['bbox'] = [round(fx + dx, 2), round(fy + dy, 2), fw, fh]
        update['font']['size_pt'] = round(node['font']['size_pt'] * scale, 2)
        measured_spacing = node.get('character_spacing_pt', 0) + max(-3.0, min(3.0, advance))
        update['character_spacing_pt'] = round(max(-10, min(20, measured_spacing)), 2)
        proposals[node['id']] = update
    return proposals
