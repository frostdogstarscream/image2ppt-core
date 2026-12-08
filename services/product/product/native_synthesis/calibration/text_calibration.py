"""Propose small editable type adjustments from the original and actual Office glyphs."""

from __future__ import annotations
from ..style_layout.text_grid import _set_text_size

from copy import deepcopy

import cv2
import numpy as np
from ..core.units import canvas_scale
from .overflow_recovery import OverflowRecovery, recover_overflow


def center_locked_text_ids(measured):
    """A lone centered label shares its native host's geometric alignment."""
    blueprint = measured.get('blueprint')
    if blueprint is None:
        return set()
    parents = {**measured.get('host_of', {}), **measured.get('parent_of', {})}
    children = {}
    for obj in [*blueprint.shapes, *blueprint.visual_assets, *blueprint.text_blocks]:
        parent = parents.get(obj.id) or getattr(obj, 'parent_id', None)
        children.setdefault(parent, []).append(obj.id)
    hosts = {children[s.id][0] for s in blueprint.shapes
             if s.role in ('circle_badge', 'section_tag', 'header_pill', 'arrow_tag')
             and len(children.get(s.id, [])) == 1}
    return {node['id'] for node in measured.get('text_nodes', [])
            if node['id'] in hosts and node.get('align') == 'center'
            and node.get('vertical_anchor') == 'middle'}


def _observed_rows(record):
    rows = record.get('lines', []) if isinstance(record, dict) else record or []
    boxes = []
    for row in rows:
        if isinstance(row, dict):
            if not all(k in row for k in ('left', 'top', 'right', 'bottom')):
                return []
            x, y = row['left'], row['top']
            box = [x, y, row['right'] - x, row['bottom'] - y]
        else:
            box = row
        if len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0:
            return []
        boxes.append(box)
    return boxes


def _match_line(source, render, box, ink_color, frame, anchor, allow_scale):
    x, y, width, height = map(round, box)
    canvas_h, canvas_w = source.shape[:2]
    pixel_scale = canvas_scale(canvas_w, canvas_h)
    pad = max(1, round(22 * pixel_scale))
    if min(width, height) < 7 * pixel_scale or width < 24 * pixel_scale or height > 100 * pixel_scale:
        return None
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(canvas_w, x + width + pad), min(canvas_h, y + height + pad)
    if x < left or y < top or x + width > right or y + height > bottom:
        return None
    gray = cv2.cvtColor(source[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    contrast = np.median(gray) - ink_color @ np.array([0.299, 0.587, 0.114])
    if abs(contrast) < 50:
        return None
    operation = cv2.MORPH_BLACKHAT if contrast > 0 else cv2.MORPH_TOPHAT
    kernel_size = max(3, int(round(13 * pixel_scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tx, ty = x - left, y - top
    template = cv2.morphologyEx(gray, operation, kernel)[ty : ty + height, tx : tx + width]
    strokes = np.count_nonzero(template > 35)
    if strokes < max(1, round(55 * pixel_scale ** 2)) or strokes > 0.72 * template.size:
        return None
    drawn = cv2.cvtColor(render[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    drawn = cv2.morphologyEx(drawn, operation, kernel)
    min_radius = max(1, round(4 * pixel_scale))
    radius = min(max(1, round(18 * pixel_scale)), max(min_radius, round(height * 0.55)),
                 tx, ty, right - x - width, bottom - y - height)
    if radius < max(1, round(3 * pixel_scale)):
        return None
    cx = frame[0] + anchor[0] * frame[2] - left
    cy = frame[1] + anchor[1] * frame[3] - top
    best_scale_fit = None
    motion = None
    for scale in (1.0, 0.94, 1.06, 0.88, 1.12, 0.82, 1.18) if allow_scale else (1.0,):
        aligned = (
            drawn
            if scale == 1
            else cv2.warpAffine(
                drawn, cv2.getRotationMatrix2D((cx, cy), 0, scale), (drawn.shape[1], drawn.shape[0])
            )
        )
        r = radius if scale == 1 else min(radius, max(1, round(8 * pixel_scale)))
        window = aligned[ty - r : ty + height + r, tx - r : tx + width + r]
        scores = cv2.matchTemplate(window, template, cv2.TM_CCORR_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if scale == 1:
            baseline = float(scores[r, r])
            translation = score
            if score >= 0.64 and score >= baseline + 0.055 and (dx != r or dy != r):
                motion = (1.0, r - dx, r - dy)
        elif score >= 0.61 and score >= translation + 0.065:
            if best_scale_fit is None or score > best_scale_fit[0]:
                best_scale_fit = (score, scale, r - dx, r - dy)
    return best_scale_fit[1:] if best_scale_fit is not None else motion


def _source_line_boxes(source, box, color, expected):
    """Separate actual source rows without assuming the same spacing as Office."""
    x, y, w, h = map(round, box)
    if min(x, y) < 0 or min(w, h) < 1 or x + w > source.shape[1] or y + h > source.shape[0]:
        return []
    crop = source[y : y + h, x : x + w].astype(np.float32)
    bg = np.median(crop.reshape(-1, 3), axis=0)
    direction = color - bg
    norm = float(np.linalg.norm(direction))
    if norm < 50:
        return []
    alpha = ((crop - bg) * direction).sum(axis=2) / (norm * norm)
    residual = np.linalg.norm(crop - (bg + alpha[:, :, None] * direction), axis=2)
    ink = (alpha >= 0.43) & (residual < norm * 0.55)
    scale = canvas_scale(source.shape[1], source.shape[0])
    occupied = (ink.sum(axis=1) >= max(1, round(2 * scale), int(w * 0.008))).astype(np.uint8)
    kernel = np.ones((max(1, round(3 * scale) | 1), 1), np.uint8)
    occupied = cv2.morphologyEx(occupied[:, None], cv2.MORPH_CLOSE, kernel)[:, 0]
    bands = np.flatnonzero(np.diff(np.r_[False, occupied > 0, False])).reshape(-1, 2)
    boxes = []
    for start, stop in bands:
        if stop - start < max(2, round(6 * scale)):
            continue
        columns = np.flatnonzero(ink[start:stop].any(axis=0))
        if len(columns):
            boxes.append(
                [
                    x + int(columns[0]),
                    y + int(start),
                    int(columns[-1] - columns[0] + 1),
                    int(stop - start),
                ]
            )
    return boxes if len(boxes) == expected else []


def _paragraph_translation(source, rendered, boxes, office_rows, color):
    """Move a paragraph only when all row masks and actual pixels agree on the move."""
    shifts = []
    centers = []
    canvas_h, canvas_w = source.shape[:2]
    scale = canvas_scale(canvas_w, canvas_h)
    for reference, line in zip(boxes, office_rows, strict=True):
        visible = _source_line_boxes(rendered, line, color, 1)
        if not visible:
            return None
        x, y, width, height = reference
        rx, ry, rw, rh = visible[0]
        if not (0.88 <= rw / width <= 1.12 and 0.76 <= rh / height <= 1.30):
            return None
        shifts.append((x - rx, y - ry))
        centers.append(x - rx + (width - rw) / 2)
    if np.max(np.ptp(shifts, axis=0)) > 4 * scale:
        return None
    left_dx, dy = map(int, np.rint(np.median(shifts, axis=0)))
    center_dx = round(float(np.median(centers)))
    if not 2 * scale <= max(abs(left_dx), abs(dy)) <= 14 * scale:
        return None
    step = max(1, round(scale))
    candidates = []
    for dx in sorted({left_dx, center_dx - step, center_dx, center_dx + step}):
        if abs(dx) > 14 * scale:
            continue
        ratios = []
        for x, y, width, height in boxes:
            if (min(x - dx, y - dy) < 0 or x - dx + width > canvas_w or y - dy + height > canvas_h):
                break
            crop = source[y:y + height, x:x + width].astype(np.int16)
            before = np.abs(crop - rendered[y:y + height, x:x + width]).sum()
            after = np.abs(crop - rendered[y - dy:y - dy + height, x - dx:x - dx + width]).sum()
            if before == 0 or after >= before:
                break
            ratios.append(after / before)
        if len(ratios) == len(boxes) and np.mean(ratios) < 0.95:
            candidates.append((np.mean(ratios), dx))
    if candidates:
        return (1.0, min(candidates)[1], dy)
    return None


def lock_office_peer_sizes(updates, ir, groups, locks):
    """Accept a shared reduction only when single-line Office observations agree."""

    nodes = {n['id']: n for n in ir['nodes'] if n.get('type') == 'text'}
    recoveries = {key for key, node in updates.items() if isinstance(node, OverflowRecovery)}
    for ids in groups:
        peers = [nodes[k] for k in ids if k in nodes]
        if len(peers) < 2:
            continue
        singles = [n for n in peers if len(n.get('text', '').splitlines()) == 1]
        votes = [
            updates[n['id']]['font']['size_pt']
            for n in singles
            if n['id'] in updates and updates[n['id']]['font']['size_pt'] < n['font']['size_pt']
        ]
        agreed = (
            votes
            and len(votes) == len(singles)
            and max(votes) - min(votes) <= 0.75
            and not any('size_pt' in locks.get(n['id'], ()) for n in peers)
        )
        for n in peers:
            key = n['id']
            if key in recoveries:
                continue
            if key not in updates and not agreed:
                continue
            candidate = updates.setdefault(key, deepcopy(n))
            size = round(float(np.median(votes)), 1) if agreed else n['font']['size_pt']
            _set_text_size(candidate, size)
            if candidate == n:
                del updates[key]


def propose_text_calibration(source_rgb, office_rgb, ir, office_lines):
    """Return independent native-node copies for subsequent real-render verification.

    The input line records may be raw Office dictionaries or normalized xywh
    tuples. Only position changes for paragraphs or rich text. A single run may
    also change font size when its strokes match the source materially better.
    """
    if (
        source_rgb.shape != office_rgb.shape
        or source_rgb.ndim != 3
        or source_rgb.shape[2] != 3
        or not office_lines
    ):
        return {}
    layouts = office_lines.get('objects', office_lines)
    pixel_scale = canvas_scale(source_rgb.shape[1], source_rgb.shape[0])
    proposed = {}
    for node in ir.get('nodes', []):
        if node.get('type') != 'text' or not node.get('text') or not node.get('source_text_bbox'):
            continue
        rows = _observed_rows(layouts.get(node['id']))
        if not rows:
            continue
        recovery = recover_overflow(node, rows, layouts, ir.get('nodes', []), source_rgb.shape, _observed_rows)
        if recovery is not None:
            proposed[node['id']] = recovery
            continue
        if len(rows) != len(node['text'].splitlines()):
            continue
        try:
            color = np.array(list(bytes.fromhex(node['color'])), dtype=float)
            frame = node['bbox']
            font_size = float(node['font']['size_pt'])
        except (ValueError, TypeError, KeyError):
            continue
        if color.shape != (3,) or not (font_size > 0 and len(frame) == 4):
            continue
        source_box = node['source_text_bbox']
        align = {'left': 0.0, 'center': 0.5, 'right': 1.0}.get(node.get('align'), 0.0)
        vertical = {'top': 0.0, 'middle': 0.5, 'bottom': 1.0}.get(node.get('vertical_anchor'), 0.0)
        boxes = (
            [source_box]
            if len(rows) == 1
            else _source_line_boxes(source_rgb, source_box, color, len(rows))
        )
        if not boxes:
            continue
        scale_allowed = len(rows) == 1 and not node.get('runs') and not node.get('paragraphs')
        fits = [
            _match_line(source_rgb, office_rgb, b, color, frame, (align, vertical), scale_allowed)
            for b in boxes
        ]
        reliable = all(fit is not None for fit in fits)
        if reliable and len(fits) > 1:
            reliable = np.max(np.ptp(np.asarray(fits)[:, 1:], axis=0)) <= 4 * pixel_scale
        if reliable:
            scale, dx, dy = np.median(fits, axis=0)
        elif len(rows) >= 2:
            shift = _paragraph_translation(source_rgb, office_rgb, boxes, rows, color)
            if shift is None:
                continue
            scale, dx, dy = shift
        else:
            continue
        # Preserve centered edit slots bounded by source ornaments even when
        # the existing title takes up only part of that space.
        if (
            len(rows) == 1
            and align == 0.5
            and frame[2] > 1.21 * source_box[2]
            and abs(frame[0] + frame[2] / 2 - source_box[0] - source_box[2] / 2) < 3 * pixel_scale
        ):
            dx = 0.0
        if scale > 1 and rows[0][2] * scale > frame[2] - 2 * pixel_scale:
            continue
        x, y = round(frame[0] + float(dx), 2), round(frame[1] + float(dy), 2)
        if scale == 1 and (x, y) == (frame[0], frame[1]):
            continue
        fx, fy, fw, fh = frame
        def overlap(box):
            hx, hy, hw, hh = box
            return max(0, min(fx + fw, hx + hw) - max(fx, hx)) * max(0, min(fy + fh, hy + hh) - max(fy, hy))
        shapes = {n['id']: n for n in ir.get('nodes', []) if n.get('type') == 'shape'}
        host_box = None
        for group in ir.get('groups', []):
            members = group.get('member_ids', [])
            if node['id'] not in members:
                continue
            host = next((shapes[key] for key in members if key in shapes), None)
            if host and min(host['bbox'][2:]) >= 20 * pixel_scale and overlap(host['bbox']) >= .5 * fw * fh:
                host_box = host['bbox']
                break
        if host_box is None:
            carriers = []
            for host in shapes.values():
                hx, hy, hw, hh = host['bbox']
                if (host.get('z', 0) < node.get('z', 0) and min(hw, hh) >= 24 * pixel_scale
                        and hw * hh > 1.2 * fw * fh and overlap(host['bbox']) >= .75 * fw * fh
                        and max(hx - fx, hy - fy, fx + fw - hx - hw, fy + fh - hy - hh) <= 4 * pixel_scale):
                    carriers.append(host['bbox'])
            if carriers:
                host_box = min(carriers, key=lambda box: box[2] * box[3])
        new_w, new_h = fw, fh
        if host_box is not None:
            hx, hy, hw, hh = host_box
            if (y != fy or scale != 1) and (y < hy or y + fh > hy + hh):
                if vertical == .5:
                    cy = y + .5 * fh
                    span_h = (max(r[1] + r[3] for r in rows) - min(r[1] for r in rows)) * float(scale)
                    min_h = min(fh, max(16 * pixel_scale, span_h + 4 * pixel_scale))
                    sym_h = 2 * min(cy - hy, hy + hh - cy)
                    if sym_h >= min_h:
                        new_h = round(min(fh, sym_h), 2)
                        y = round(cy - .5 * new_h, 2)
                elif vertical == 0 and y >= hy:
                    span_h = (max(r[1] + r[3] for r in rows) - fy) * float(scale)
                    min_h = min(fh, max(16 * pixel_scale, span_h + 4 * pixel_scale))
                    if hy + hh - y >= min_h:
                        new_h = round(min(fh, hy + hh - y), 2)
            if align == .5 and (x != fx or scale != 1) and (x < hx or x + fw > hx + hw):
                cx = x + .5 * fw
                span_w = (max(r[0] + r[2] for r in rows) - min(r[0] for r in rows)) * float(scale)
                min_w = min(fw, max(16 * pixel_scale, span_w + 4 * pixel_scale))
                sym_w = 2 * min(cx - hx, hx + hw - cx)
                if sym_w >= min_w:
                    new_w = round(min(fw, sym_w), 2)
                    x = round(cx - .5 * new_w, 2)
        if (
            x < 0
            or y < 0
            or x + new_w > source_rgb.shape[1] + 0.5 * pixel_scale
            or y + new_h > source_rgb.shape[0] + 0.5 * pixel_scale
        ):
            continue
        if scale == 1 and [x, y, new_w, new_h] == list(frame):
            continue
        update = deepcopy(node)
        update['bbox'] = [x, y, new_w, new_h]
        if scale != 1:
            update['font']['size_pt'] = round(font_size * float(scale), 1)
        proposed[node['id']] = update
    return proposed
