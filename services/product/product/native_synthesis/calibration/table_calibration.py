"""Use the first Office rendering to register native table text against its original, evidence-backed source pixels."""

from copy import deepcopy
import math

import numpy as np


def _ink_boxes(rgb, bounds, bands, foreground):
    x0, x1 = bounds
    top, bottom = bands[0], bands[-1]
    crop = rgb[top:bottom, x0:x1].astype(np.float32)
    if crop.size == 0:
        return None
    background = np.median(crop.reshape(-1, 3), axis=0)
    direction = foreground - background
    distance = np.linalg.norm(direction)
    # A low-contrast or textured cell cannot provide stable glyph boundaries.
    if distance < 65 or np.percentile(abs(crop - background).max(2), 55) > 35:
        return None
    projection = ((crop - background) @ direction) / (distance * distance)
    error = np.max(abs(crop - background - projection[:, :, None] * direction), axis=2)
    mask = (projection > 0.48) & (error < max(40, distance * 0.33))
    boxes = []
    for upper, lower in zip(bands, bands[1:]):
        band = mask[upper - top : lower - top].copy()
        # Remove isolated antialiasing specks. Reject solid rules or unrelated fragments at a band edge.
        band &= (band.sum(0) >= 2)[None, :] & (band.sum(1) >= 2)[:, None]
        ys, xs = np.where(band)
        if len(xs) < 12 or not len(ys) or (xs.max() - xs.min() < 3) or (ys.max() - ys.min() < 3):
            return None
        if ys.min() == 0 or ys.max() == len(band) - 1:
            return None
        boxes.append([x0 + xs.min(), upper + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1])
    return np.asarray(boxes, dtype=float)


def _fit_cell(source, rendered, entry, lines, style, cell, scale, *, fit_spacing):
    text = str(entry['text']).splitlines()
    if len(lines) != len(text) or not text or any(len(s.strip()) < 2 for s in text):
        return None
    if not all(len(b) == 4 and all(math.isfinite(float(v)) for v in b) and b[2] > 0 and b[3] > 0 for b in lines):
        return None
    if not style.get('color') or style.get('align', 'left') != 'left':
        return None
    try:
        color = np.frombuffer(bytes.fromhex(style['color']), dtype=np.uint8).astype(float)
    except ValueError:
        return None
    if color.shape != (3,):
        return None
    x, y, w, h = entry['bbox']
    left, top, right, bottom = cell
    if not (left - 5 <= x + w / 2 <= right + 5 and top <= y + h / 2 <= bottom):
        return None
    # Legacy cell-relative coordinates and records for a different placement cannot register this cell.
    if any(not (left <= line[0] + line[2] / 2 <= right and top <= line[1] + line[3] / 2 <= bottom) for line in lines):
        return None
    crop_left = max(0, int(max(left - 12, min(x, min(b[0] for b in lines)) - 9)))
    crop_right = min(source.shape[1], math.ceil(min(right + 5, max(x + w, max(b[0] + b[2] for b in lines)) + 10)))
    centers = np.asarray([b[1] + b[3] / 2 for b in lines])
    if any(a >= b for a, b in zip(centers, centers[1:])):
        return None
    # Office line rectangles use typographic ascent, while source evidence covers visible ink.
    # Use the observed Office pitch and register the entire sequence to the source evidence.
    centers += (y + h / 2) - (centers[0] + centers[-1]) / 2
    upper = max(0, round(max(top, min(y, lines[0][1]) - 8)))
    lower = min(source.shape[0], round(min(bottom, max(y + h, lines[-1][1] + lines[-1][3]) + 8)))
    bands = [upper, *[round((a + b) / 2) for a, b in zip(centers, centers[1:])], lower]
    if crop_right - crop_left < 5 or any(b - a < 6 for a, b in zip(bands, bands[1:])):
        return None
    desired = _ink_boxes(source, (crop_left, crop_right), bands, color)
    seen = _ink_boxes(rendered, (crop_left, crop_right), bands, color)
    if desired is None or seen is None:
        return None
    ratios = desired[:, 2:] / seen[:, 2:]
    if np.any(ratios < 0.72) or np.any(ratios > 1.32):
        return None
    desired_y = desired[:, 1] + desired[:, 3] / 2
    seen_y = seen[:, 1] + seen[:, 3] / 2
    shifts = desired[:, :2] - seen[:, :2]
    max_shift = max(5, 0.40 * np.median(seen[:, 3]))
    if np.max(abs(shifts)) > max_shift:
        return None
    # Font height is already measured. Estimate extra character advance by fitting full line widths in least squares.
    gaps = np.asarray([max(1, len(s.strip()) - 1) for s in text], dtype=float)
    width_gaps = desired[:, 2] - seen[:, 2]
    extra = float(width_gaps @ gaps / (gaps @ gaps))
    if not fit_spacing:
        extra = 0.0
    if abs(extra) > min(6.0, 0.23 * np.median(seen[:, 3])):
        return None
    pitch = float(np.median(np.diff(desired_y) - np.diff(seen_y))) if len(text) > 1 else 0.0
    dx = float(np.median(shifts[:, 0]))
    dy = float(desired_y[0] - seen_y[0])
    if extra > 0:
        # The glyphs may fit while the final punctuation's advance does not. Reserve space for
        # the whole shaped line, including its last character, from Office's own line width.
        right_inset = style['insets'][1] / scale[0]
        spare = [
            (right - right_inset - 2 - dx - (line[0] + line[2])) / len(content)
            for line, content in zip(lines, text)
        ]
        extra = float(min(extra, max(0, min(spare))))
    if max(abs(dx), abs(dy), abs(pitch), abs(extra) * max(gaps)) < 0.8:
        return None
    return dx * scale[0], dy * scale[1], pitch * scale[1] * 0.75, extra * scale[0] * 0.75


def propose_table_calibration(source_rgb, office_rgb, ir, office_lines, *, fit_spacing=False):
    """Return detached replacements only for confirmed Office cells with corresponding original text evidence."""
    source = np.asarray(source_rgb)
    rendered = np.asarray(office_rgb)
    canvas = ir.get('canvas', {})
    if not office_lines or source.ndim != 3 or source.shape[2] != 3 or source.shape != rendered.shape:
        return {}
    width, height = canvas.get('source_px', (0, 0))
    if (width, height) != (source.shape[1], source.shape[0]):
        return {}
    tx, ty = canvas.get('target_px', (width, height))
    scale = (tx / width, ty / height)
    evidence = {e['id']: e for e in ir.get('evidence', []) if e.get('kind') == 'text'}
    result = {}
    for node in (
        n for n in ir['nodes'] if n['type'] == 'table' and n.get('transparent_cells') and not n.get('merges')
    ):
        # For overlay tables the source-validated row artwork remains separate. Moving a solid table boundary could
        # change its visible borders, so the calibration supports explicit transparent tables with fractional tracks.
        tracks = node.get('column_tracks') or []
        heights = node.get('row_heights') or []
        styles = {(s['row'], s['column']): s for s in node.get('cell_styles', [])}
        if not tracks or not all(t['mode'] == 'fr' for t in tracks) or len(heights) != len(node['rows']):
            continue
        if len(styles) != len(heights) * len(tracks) or any('insets' not in s for s in styles.values()):
            continue
        x, y, w, h = node['bbox']
        col_edges = x + np.r_[0, np.cumsum([t['value'] for t in tracks])] * w / sum(t['value'] for t in tracks)
        row_edges = y + np.r_[0, np.cumsum(heights)] / scale[1]
        entries = [evidence[k] for k in node.get('evidence_ids', []) if k in evidence]
        changes = {}
        for (r, c), style in styles.items():
            name = f"{node['id']}[{r+1},{c+1}]"
            actual = office_lines.get(name)
            if not actual:
                continue
            text = ''.join(str(node['rows'][r][c]).split())
            cell = col_edges[c], row_edges[r], col_edges[c + 1], row_edges[r + 1]
            compatible = [
                e
                for e in entries
                if ''.join(e['text'].split()) == text
                and cell[0] - 5 <= e['bbox'][0] + e['bbox'][2] / 2 <= cell[2] + 5
                and cell[1] <= e['bbox'][1] + e['bbox'][3] / 2 <= cell[3]
            ]
            if len(compatible) != 1:
                fragments = sorted([e for e in entries
                                    if cell[0] <= e['bbox'][0] and e['bbox'][0] + e['bbox'][2] <= cell[2]
                                    and cell[1] <= e['bbox'][1] and e['bbox'][1] + e['bbox'][3] <= cell[3]],
                                   key=lambda e: (e['bbox'][1], e['bbox'][0]))
                if (len(fragments) != 2 or ''.join(''.join(e['text'].split()) for e in fragments) != text
                        or fragments[0]['bbox'][1] + fragments[0]['bbox'][3] > fragments[1]['bbox'][1]):
                    continue
                left = min(e['bbox'][0] for e in fragments)
                top = fragments[0]['bbox'][1]
                right = max(e['bbox'][0] + e['bbox'][2] for e in fragments)
                bottom = fragments[1]['bbox'][1] + fragments[1]['bbox'][3]
                compatible = [dict(text='\n'.join(e['text'] for e in fragments),
                                   bbox=[left, top, right-left, bottom-top])]
            fit = _fit_cell(source, rendered, compatible[0], actual, style, cell, scale, fit_spacing=fit_spacing)
            if fit is not None:
                dx, dy, pitch, tracking = fit
                if dx or dy or fit_spacing and (pitch or tracking):
                    changes[r, c] = (dx, dy, pitch if fit_spacing else 0, tracking if fit_spacing else 0)
        if not changes:
            continue
        new = deepcopy(node)
        # Negative cell margins are invalid. Adjust the column origin and compensate unaffected cells exactly.
        shifts = [
            min(0, min(styles[r, c]['insets'][0] + changes.get((r, c), (0, 0, 0, 0))[0] for r in range(len(heights))))
            / scale[0]
            for c in range(len(tracks))
        ]
        shifts.append(0)
        new_edges = col_edges + np.asarray(shifts)
        if new_edges[0] < 0 or min(np.diff(new_edges)) <= 1:
            continue
        if any(shifts):
            new['bbox'][0] = float(new_edges[0])
            new['bbox'][2] = float(new_edges[-1] - new_edges[0])
            for track, span in zip(new['column_tracks'], np.diff(new_edges)):
                track['value'] = float(span)
        for style in new['cell_styles']:
            r, c = style['row'], style['column']
            dx, dy, pitch, tracking = changes.get((r, c), (0, 0, 0, 0))
            style['insets'][0] = round(max(0, style['insets'][0] + dx - shifts[c] * scale[0]), 2)
            style['insets'][2] = round(max(0, style['insets'][2] + dy), 2)
            if pitch and style.get('line_spacing_pt'):
                style['line_spacing_pt'] = round(max(1, style['line_spacing_pt'] + pitch), 2)
            if tracking:
                style['character_spacing_pt'] = round(
                    max(-10, min(20, style.get('character_spacing_pt', 0) + tracking)), 2
                )
        result[node['id']] = new
    return result
