"""Conservative proposals for excess Office wrapping and rendered collisions."""
from copy import deepcopy
import math
from ..core.units import snap_half_pt
from ..core.geometry import inter_area


class OverflowRecovery(dict):
    """In-memory proposal tag; JSON serialization contains only SlideIR fields."""


def _reduced_font_size(old_size, requested):
    """Respect the finalizer's half-point grid without enlarging small glyphs."""
    if old_size <= 5.5:
        return old_size
    ceiling = old_size - .5 if old_size >= 6 else 5.5
    return snap_half_pt(math.floor(min(ceiling, requested) * 2) / 2, ceiling=ceiling)


def collision_progress(key, before, after):
    old_total = new_total = 0.0
    boxes = []
    for peer in before.keys() & after.keys():
        if peer == key:
            continue
        old = sum(inter_area(a, b) for a in before.get(key, []) for b in before[peer])
        new = sum(inter_area(a, b) for a in after.get(key, []) for b in after[peer])
        if new >= 4 and new > old:
            return False, False, boxes
        old_total += old
        new_total += new
        if old >= 4 or new >= 4:
            boxes.extend(before[peer] + after[peer])
    return True, old_total >= 4 and new_total < old_total, boxes


def recover_overflow(node, rows, layouts, nodes, canvas, observed_rows):
    expected = max(1, len([line for line in node['text'].splitlines() if line.strip()]))
    frame = node['bbox']
    x, y, width, height = frame
    bottom = max(row[1] + row[3] for row in rows)
    right = max(row[0] + row[2] for row in rows)
    top = min(row[1] for row in rows)
    hosts = [other['bbox'] for other in nodes if other.get('type') == 'shape'
             and other['bbox'][0] <= x and other['bbox'][1] <= y
             and other['bbox'][0] + other['bbox'][2] >= x + width - 3
             and other['bbox'][1] + other['bbox'][3] >= y + height - 3]
    host = min(hosts, key=lambda box: box[2] * box[3]) if hosts else [0, 0, canvas[1], canvas[0]]
    safe_bottom, max_right = host[1] + host[3], host[0] + host[2]
    collision = False
    for peer in nodes:
        if peer['id'] == node['id']:
            continue
        box = peer.get('source_text_bbox') or peer.get('bbox')
        if not box:
            continue
        if box[0] >= x + width and min(y + height, box[1] + box[3]) > max(y, box[1]):
            max_right = min(max_right, box[0] - 6)
        if peer.get('type') != 'text':
            continue
        peer_rows = observed_rows(layouts.get(peer['id']))
        if any(inter_area(a, b) >= 4 for a in rows for b in peer_rows):
            collision = True
            if peer_rows and min(b[1] for b in peer_rows) > top:
                safe_bottom = min(safe_bottom, min(b[1] for b in peer_rows) - 2)
    extra_wrap = len(rows) > expected
    vertical = bottom > safe_bottom + 3
    if not (extra_wrap or collision or vertical or right > max_right + 3):
        return None
    size = float(node['font']['size_pt'])
    ratio = max(.72, min(.92, expected / len(rows) * .96)) if extra_wrap else .94
    if vertical:
        ratio = min(ratio, max(.74, min(.94, (safe_bottom - top) / max(1, bottom - top) * .96)))
    new_size = _reduced_font_size(size, size * ratio)
    if new_size >= size:
        return None
    update = OverflowRecovery(deepcopy(node))
    update['font']['size_pt'] = new_size
    if extra_wrap and node.get('align', 'left') == 'left':
        update['bbox'][2] = max(width, min(max_right - x, width * 1.22))
    for target in [update, *update.get('paragraphs', [])]:
        for run in target.get('runs', []):
            font = run.get('font', {})
            if 'size_pt' in font:
                old_run_size = float(font['size_pt'])
                font['size_pt'] = _reduced_font_size(old_run_size, old_run_size * new_size / size)
        if target is not update:
            paragraph_font = target.setdefault('font', {})
            old_paragraph_size = float(paragraph_font.get('size_pt', size))
            paragraph_font['size_pt'] = _reduced_font_size(old_paragraph_size, old_paragraph_size * new_size / size)
        if target.get('line_spacing_pt'):
            target['line_spacing_pt'] = round(max(new_size * 1.12, target['line_spacing_pt'] * new_size / size), 1)
        if vertical and target is not update:
            target['space_after_pt'] = min(target.get('space_after_pt', 0), round(new_size * .2, 1))
    return update
