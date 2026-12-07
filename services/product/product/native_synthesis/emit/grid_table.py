"""Conservative text-only grid recognition; all rejected candidates remain untouched."""
from math import floor
from statistics import median

from ...contracts import intersection


def _inside(box, frame):
    x, y, w, h = box
    a, b, c, d = frame
    return x >= a - 1 and y >= b - 1 and x + w <= a + c + 1 and y + h <= b + d + 1


def _grid_table(frame, nodes, roles, scale, *, explicit_table=False, shapes=()):
    texts = [n for n in nodes if n['type'] == 'text' and intersection(n['bbox'], frame) > 0]
    if len(texts) < 9 or any(not _inside(n['bbox'], frame) for n in texts):
        return None
    widgets = {'dropdown_box', 'circle_badge', 'arrow_tag', 'homePlate', 'checkbox', 'checkbox_box'}
    for node in nodes:
        if intersection(node['bbox'], frame) <= 0:
            continue
        if (node['type'] in ('image', 'chart', 'table') or roles.get(node['id']) in widgets
                or node.get('geometry') in widgets or 'checkbox' in node['id'].lower()):
            return None
    # Top edges are stable even when prose cells have more lines than index cells.
    bands = []
    for node in sorted(texts, key=lambda n: n['bbox'][1]):
        top = node['bbox'][1]
        if not bands or abs(top - median(n['bbox'][1] for n in bands[-1])) > max(3, min(node['bbox'][3], 20) * 0.4):
            bands.append([])
        bands[-1].append(node)
    headers = sorted(bands[0], key=lambda n: n['bbox'][0])
    columns = len(headers)
    if columns < 3 or any('\n' in n['text'] for n in headers):
        return None
    if any(n['font']['ea'] != headers[0]['font']['ea'] for n in texts):
        return None
    if any(a['bbox'][0] + a['bbox'][2] >= b['bbox'][0] for a, b in zip(headers, headers[1:])):
        return None
    x, y, w, h = frame
    # Prefer measured vertical dividers; otherwise use the gaps between headers.
    dividers = sorted(n['bbox'][0] + n['bbox'][2] / 2 for n in nodes
                      if roles.get(n['id']) == 'divider_line' and _inside(n['bbox'], frame)
                      and n['bbox'][3] > 3 * n['bbox'][2])
    edges = [x]
    for left, right in zip(headers, headers[1:]):
        low, high = left['bbox'][0] + left['bbox'][2], right['bbox'][0]
        options = [v for v in dividers if low <= v <= high]
        edges.append(median(options) if options else (low + high) / 2)
    edges.append(x + w)
    # A sparse band is a continuation only if it lies within a taller peer cell.
    rows = []
    for band in bands:
        if rows and len(band) < columns * 0.75 and min(n['bbox'][1] for n in band) < max(n['bbox'][1] + n['bbox'][3] for n in rows[-1]):
            rows[-1].extend(band)
        else:
            rows.append(band)
    horizontal = sorted({n['bbox'][1] + n['bbox'][3] / 2 for n in nodes
                         if roles.get(n['id']) == 'divider_line' and _inside(n['bbox'], frame)
                         and n['bbox'][2] >= 0.8 * w and n['bbox'][3] < 0.05 * n['bbox'][2]
                         and y + 2 < n['bbox'][1] < y + h - 2})
    ruled_edges = [y, *horizontal, y+h]
    if len(horizontal) >= 2:
        rows = [[n for n in texts if a <= n['bbox'][1] and n['bbox'][1]+n['bbox'][3] <= b]
                for a, b in zip(ruled_edges, ruled_edges[1:])]
        if any(not row for row in rows) or sum(map(len, rows)) != len(texts):
            return None
    if len(rows) < 3:
        return None
    # Column ownership comes from both header and body rows. External titles
    # must not hide the independent cards beneath them, even with a table label.
    column_cards = []
    for shape in shapes:
        if (shape.role not in ('card', 'subcard', 'header_pill', 'banner', 'section_tag')
                or not _inside(shape.bbox, frame) or shape.bbox[2] >= 0.75 * w):
            continue
        left, _, width, _ = shape.bbox
        contained = [(r, n) for r, row in enumerate(rows) for n in row if _inside(n['bbox'], shape.bbox)]
        column_hits = {c for _, node in contained for c in range(columns)
                       if node['bbox'][0] >= edges[c] - 1
                       and node['bbox'][0] + node['bbox'][2] <= edges[c + 1] + 1}
        covered_rows = {r for r, _ in contained}
        if len(column_hits) == 1 and covered_rows:
            column_cards.append((left, left + width, next(iter(column_hits)), covered_rows))
    for index, (left, right, column, covered) in enumerate(column_cards):
        for other_left, other_right, other_column, other_rows in column_cards[index + 1:]:
            separated = right <= other_left or other_right <= left
            tall_columns = len(covered - {0}) >= 2 and len(other_rows - {0}) >= 2
            if separated and column != other_column and (covered & other_rows or tall_columns):
                return None
    if not explicit_table:
        header_band = any(shape.role in ('subcard', 'header_pill')
                          and shape.bbox[2] >= 0.75 * w and shape.bbox[3] <= 0.35 * h
                          and all(_inside(header['bbox'], shape.bbox) for header in headers)
                          and not any(_inside(n['bbox'], shape.bbox) for n in rows[1])
                          for shape in shapes)
        vertical_rules = [n for n in nodes if roles.get(n['id']) == 'divider_line'
                          and _inside(n['bbox'], frame) and n['bbox'][3] >= 0.75 * h
                          and n['bbox'][2] < 0.05 * n['bbox'][3]]
        if not (len(horizontal) >= 2 or len(vertical_rules) >= columns - 1
                or header_band and len(rows) >= 4):
            return None
    if any(max(n['bbox'][1] + n['bbox'][3] for n in a) > min(n['bbox'][1] for n in b)
           for a, b in zip(rows, rows[1:])):
        return None
    yedges = [y] + [(max(n['bbox'][1] + n['bbox'][3] for n in a) + min(n['bbox'][1] for n in b)) / 2
                    for a, b in zip(rows, rows[1:])] + [y + h]
    if len(horizontal) >= 2:
        yedges = ruled_edges
    if any(a >= b for a, b in zip(yedges, yedges[1:])):
        return None
    cells = [[[] for _ in headers] for _ in rows]
    for r, row in enumerate(rows):
        for node in row:
            hits = [c for c in range(columns) if node['bbox'][0] >= edges[c] - 1
                    and node['bbox'][0] + node['bbox'][2] <= edges[c + 1] + 1]
            if len(hits) != 1:
                return None
            cells[r][hits[0]].append(node)
    if sum(bool(cell) for row in cells for cell in row) < 0.75 * len(rows) * columns:
        return None
    styles, values, consumed = [], [], []
    for r, row in enumerate(cells):
        values.append([])
        for c, fragments in enumerate(row):
            fragments.sort(key=lambda n: (n['bbox'][1], n['bbox'][0]))
            if len(fragments) > 2 or any(a['bbox'][1] + a['bbox'][3] > b['bbox'][1] + 1 for a, b in zip(fragments, fragments[1:])):
                return None
            if len(fragments) == 2:
                first, second = fragments
                if (first.get('color', '000000').upper() != second.get('color', '000000').upper()
                        or bool(first.get('bold')) != bool(second.get('bold'))
                        or first.get('align', 'left') != second.get('align', 'left')
                        or first['font']['latin'] != second['font']['latin']
                        or abs(first['font']['size_pt'] - second['font']['size_pt']) > 1
                        or first.get('line_spacing_pt') != second.get('line_spacing_pt')):
                    return None
            text = '\n'.join(n['text'] for n in fragments)
            values[-1].append(text)
            consumed.extend(fragments)
            sample = fragments[0] if fragments else headers[c]
            left = max(0, sample['bbox'][0] - edges[c]) if fragments else 0
            top = max(0, sample['bbox'][1] - yedges[r]) if fragments else 0
            width = (edges[c + 1] - edges[c] - left - 2) * scale[0] * 0.75
            height = (yedges[r + 1] - yedges[r] - top) * scale[1] * 0.75
            lines = text.splitlines() or ['']
            units = max(sum(1 if ord(ch) > 255 else 0.62 for ch in line) for line in lines)
            size = min(sample['font']['size_pt'], width / max(1, units), height / (1.2 * len(lines)))
            size = floor(size * 2) / 2
            if size < 5.5:
                return None
            align = sample.get('align', 'left')
            if align == 'center':
                left = 0
            style = dict(row=r, column=c, font_size_pt=size, color=sample.get('color', '000000'),
                         bold=bool(sample.get('bold')), align=align,
                         insets=[left * scale[0], 0, top * scale[1], 0])
            if sample.get('line_spacing_pt') and 0 < sample['line_spacing_pt'] <= 800:
                style['line_spacing_pt'] = min(sample['line_spacing_pt'], height / len(lines))
            styles.append(style)
    # Keep clean backing rectangles and original rules: transparent cells preserve them exactly.
    return dict(type='table', bbox=list(frame), rows=values,
                font={**headers[0]['font'], 'size_pt': min(s['font_size_pt'] for s in styles)},
                cell_styles=styles, column_tracks=[dict(mode='fr', value=b-a) for a, b in zip(edges, edges[1:])],
                row_heights=[(b-a)*scale[1] for a, b in zip(yedges, yedges[1:])],
                transparent_cells=True, header_row=True, banded_rows=False), consumed


def _discover_grid_tables(ir, blueprint, layout, scale):
    """Return candidate replacements without mutating source nodes or evidence."""
    roles = {s.id: s.role for s in blueprint.shapes}
    frames = [(r['bbox'], True) for r in layout.get('regions', ())
              if r.get('label') == 'table' and r.get('score', 0) >= 0.45 and len(r.get('bbox', ())) == 4]
    frames.extend((s.bbox, False) for s in blueprint.shapes if s.role in ('card', 'subcard'))
    for shape in blueprint.shapes:
        if shape.role in ('subcard', 'header_pill'):
            x, y, w, h = shape.bbox
            below = [n['bbox'] for n in ir['nodes'] if n['type'] == 'text'
                     and n['bbox'][0] >= x and n['bbox'][0] + n['bbox'][2] <= x+w and n['bbox'][1] >= y]
            if below:
                frames.append(([x, y, w, max(b[1]+b[3] for b in below)-y+2], False))
    return [candidate for frame, explicit in frames
            if (candidate := _grid_table(frame, ir['nodes'], roles, scale,
                                         explicit_table=explicit, shapes=blueprint.shapes))]
