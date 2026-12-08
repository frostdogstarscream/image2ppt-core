"""Recover disjoint column tracks from OCR geometry, without interpreting content."""
from statistics import median
import re
from ..core.geometry import union_boxes


def split_columns(blocks, ocr, width, height):
    result = []
    scale = min(width, height) / 1080
    # Adjacent rows can corroborate a gap in the narrow uncertainty band.
    column_starts = []
    for candidate in blocks:
        ordered = sorted([ocr[i] for i in candidate.ocr_ids if i in ocr], key=lambda v: v.clean_bbox[0])
        for left, right in zip(ordered, ordered[1:]):
            a, b = left.clean_bbox, right.clean_bbox
            em = median([a[3], b[3]])
            if abs(a[1] - b[1]) <= .65 * em and b[0] - a[0] - a[2] > max(1.75 * em, 28 * scale):
                column_starts.append((b[0], b[1], candidate.id))
    for block in blocks:
        lines = [ocr[i] for i in block.ocr_ids if i in ocr and not ocr[i].suspect_icon_ocr]
        if len(lines) < 2 or block.intrinsic:
            result.append(block)
            continue
        em = median(line.clean_bbox[3] for line in lines)
        rows = []
        for line in sorted(lines, key=lambda v: v.clean_bbox[1] + v.clean_bbox[3] / 2):
            cy = line.clean_bbox[1] + line.clean_bbox[3] / 2
            row = next((r for r in rows if abs(cy - median(v.clean_bbox[1] + v.clean_bbox[3] / 2 for v in r)) <= .65 * em), None)
            if row is None:
                rows.append([line])
            else:
                row.append(line)
        def segments(row, threshold):
            groups = []
            for line in sorted(row, key=lambda v: v.clean_bbox[0]):
                gap = 0
                if groups:
                    right_edge = max(v.clean_bbox[0] + v.clean_bbox[2] for v in groups[-1])
                    gap = line.clean_bbox[0] - right_edge
                corroborated = gap > max(1.65 * em, 26 * scale) and any(
                    ident != block.id and abs(x - line.clean_bbox[0]) <= .65 * em
                    and abs(y - line.clean_bbox[1]) <= 12 * em for x, y, ident in column_starts)
                if not groups or gap > threshold or corroborated:
                    groups.append([])
                groups[-1].append(line)
            return groups
        parts = [segments(row, max(1.75 * em, 28 * scale)) for row in rows]
        count = len(parts[0])
        aligned = count >= 2 and all(len(row) == count for row in parts)
        if aligned:
            tracks = [[line for row in parts for line in row[col]] for col in range(count)]
            bounds = [union_boxes([v.clean_bbox for v in track], width, height) for track in tracks]
            aligned = all(a[0] + a[2] < b[0] for a, b in zip(bounds, bounds[1:]))
        if not aligned:
            parts = [segments(row, max(2.2 * em, 36 * scale)) for row in rows]
            if not any(len(row) >= 2 for row in parts):
                result.append(block)
                continue
            tracks = [part for row in parts for part in row]
        for index, track in enumerate(tracks, 1):
            child = block.model_copy(deep=True)
            child.id = f'{block.id}__c{index}'
            child.ocr_ids = [line.id for line in track]
            text_rows = []
            for row in rows:
                words = [v.text for v in sorted(row, key=lambda v: v.clean_bbox[0]) if v in track]
                if words:
                    text_rows.append(' '.join(words))
            child.explicit_text = '\n'.join(text_rows)
            child.ocr_correction = None
            child.bbox = union_boxes([v.clean_bbox for v in track], width, height)
            child.grid_group = block.grid_group or f'colsplit:{block.id}'
            result.append(child)
    return result


def restore_column_slots(nodes, bp, locks=None):
    """Grid equalization must not recenter independent OCR cells on the whole card."""
    specs = {t.id: t for t in bp.text_blocks if re.search(r'__c[0-9]+$', t.id) and t.ocr_ids}
    for node in nodes:
        spec = specs.get(node['id'])
        if spec is None or 'bbox' in (locks or {}).get(node['id'], ()):
            continue
        node['bbox'] = list(spec.bbox)
        node['align'] = spec.align
        for paragraph in node.get('paragraphs', []):
            paragraph['align'] = spec.align


def column_layout_locks(nodes, bp, locks):
    local = {key: set(fields) for key, fields in (locks or {}).items()}
    restore_column_slots(nodes, bp, local)
    for text in bp.text_blocks:
        if re.search(r'__c[0-9]+$', text.id) and text.ocr_ids:
            local.setdefault(text.id, set()).add('bbox')
    return local
