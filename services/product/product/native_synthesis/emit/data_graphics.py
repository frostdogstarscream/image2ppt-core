"""Promote data-bearing shapes and labels to native Office objects when their ownership is unambiguous."""

from ..core.geometry import center_in as _center_in

from collections import defaultdict
from functools import lru_cache
from statistics import median
import json
import math
import re
import unicodedata
import numpy as np
from PIL import Image
from ...contracts import intersection


@lru_cache(maxsize=1)
def _compiler_data_types():
    from ...office_host import ROOT, compiler_runtime, run_process_tree

    source = (ROOT / 'scripts/capabilities.mjs').read_text('utf-8')
    source = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    block = re.search(r'export\s+const\s+COMPILER\s*=\s*Object\.freeze\(\{([^}]+)\}\)', source)
    if block:
        flags = dict(re.findall(r'\b(native_tables|native_charts)\s*:\s*(true|false)\s*(?=,|$)', block[1]))
        if len(flags) == 2:
            return frozenset(['text', 'shape', 'image'] +
                             [kind for flag, kind in [('native_tables', 'table'), ('native_charts', 'chart')]
                              if flags[flag] == 'true'])
    _, node = compiler_runtime()
    response = run_process_tree(
        [
            str(node),
            '--input-type=module',
            '-e',
            "import {IR_NODE_TYPES} from './scripts/capabilities.mjs'; console.log(JSON.stringify(IR_NODE_TYPES))",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return frozenset(json.loads(response.stdout))


def _extent(boxes):
    x = min(b[0] for b in boxes)
    y = min(b[1] for b in boxes)
    return [x, y, max(b[0] + b[2] for b in boxes) - x, max(b[1] + b[3] for b in boxes) - y]


def _number(text):
    value = unicodedata.normalize('NFKC', text).strip()
    if not re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?', value):
        return None
    percent = value.endswith('%')
    return float(value.rstrip('%').replace(',', '')) / (100 if percent else 1), percent


def format_chart_number(value, code):
    """Supported Excel display formats for horizontal charts, shared with the delivery audit."""
    if not math.isfinite(value):
        return None
    if code in ('General', '', None):
        return format(value, '.15g')
    match = re.fullmatch(r'(0|#,##0)(?:\.(0+))?(%)?', code)
    if not match or (not match.group(3) and code not in ('0', '0.00', '#,##0', '#,##0.00')):
        return None
    grouped, decimals, percent = match.groups()
    return format(
        value, (',' if grouped.startswith('#') else '') + f'.{len(decimals or "")}' + ('%' if percent else 'f')
    )


def _common_format(matched):
    texts = [unicodedata.normalize('NFKC', row[2]['text']).strip() for row in matched]
    digits = max((len(t.rstrip('%').partition('.')[2]) for t in texts), default=0)
    code = ('#,##0' if any(',' in t for t in texts) else '0') + ('.' + '0' * digits if digits else '')
    for candidate in (code + ('%' if matched[0][4] else ''), 'General'):
        if len(candidate) <= 64 and all(
            format_chart_number(row[3], candidate) == text for row, text in zip(matched, texts)
        ):
            return candidate
    return None


@lru_cache(maxsize=256)
def _office_label_extents(font, size, bold, values, code):
    """Estimate complete outEnd extents offline in points, independent of raster scale."""
    # This 12-point Arial profile was measured directly on PowerPoint 16.0.
    # Tabular digits have equal advances; keep the offline profile deliberately narrow.
    texts = [format_chart_number(v, code) for v in values]
    if any(text is None for text in texts):
        return None
    if font.casefold() == 'arial' and size == 12 and not bold and all(re.fullmatch(r'\d{1,2}%', t) for t in texts):
        return tuple(22.34496 if len(t) == 2 else 29.02 for t in texts), 6.67504
    from PIL import ImageFont
    try:
        face = ImageFont.truetype(font + ('bd.ttf' if bold else '.ttf'), 120)
        widths = [face.getlength(text) * size / 120 for text in texts]
        advance = max(face.getlength(d) for d in '0123456789') * size / 120
    except OSError:
        # Conservative tabular advances when the named face is unavailable.
        advance = size * (0.62 if bold else 0.57)
        widths = [sum(advance if c.isdigit() else size * (0.9 if c == '%' else 0.35)
                      for c in text) for text in texts]
    return tuple(width + size * 0.5 for width in widths), advance


def normalized_label(text):
    return ''.join(unicodedata.normalize('NFKC', str(text)).split()).replace('\u2212', '-')


def text_ownership(measured, ir, compiled_objects=None):
    """Resolve active text and consumed source IDs to a concrete, content-checked Office field."""
    original = {n['id']: n for n in measured.get('text_nodes', ())}
    if ir is None:
        return original, {}, set()
    nodes = ir.get('nodes', ())
    active = {n['id']: n for n in nodes if n.get('type') == 'text'}
    whitelist = {'ev-' + tid: tid for tid in original}
    if 'evidence' in ir:
        valid = {e['id'] for e in ir['evidence'] if e.get('kind') == 'text'}
        whitelist = {key: tid for key, tid in whitelist.items() if key in valid}
    compiled = (
        None
        if compiled_objects is None
        else {
            field['name']: field['text']
            for obj in compiled_objects
            for field in [*obj.get('chart_labels', ()), *obj.get('cells', ())]
        }
    )
    owners = {}
    invalid = {tid for tid in original.keys() & active.keys()
               if original[tid].get('text') and not str(active[tid].get('text', '')).strip()}
    for node in nodes:
        if node['type'] not in ('chart', 'table'):
            continue
        refs = [whitelist[e] for e in node.get('evidence_ids', ()) if e in whitelist]
        fields = []
        if node['type'] == 'table':
            fields = [
                (f'{r},{c}', text)
                for r, row in enumerate(node.get('rows', ()), 1)
                for c, text in enumerate(row, 1) if normalized_label(text)
            ]
        elif len(node.get('series', ())) == 1 and node.get('show_data_labels'):
            for r, (category, value) in enumerate(zip(node.get('categories', ()), node['series'][0]['values']), 1):
                fields.extend(
                    [
                        (f'{r},category', category),
                        (f'{r},value', format_chart_number(value, node.get('value_format'))),
                    ]
                )
        if node['type'] == 'chart' and any(
            not math.isfinite(v) or v <= 0 for series in node.get('series', ()) for v in series.get('values', ())
        ):
            invalid.update(refs)
        cursor = 0
        for slot, display in fields:
            expected = normalized_label(display)
            consumed = []
            joined = ''
            while cursor < len(refs) and len(joined) < len(expected):
                tid = refs[cursor]
                cursor += 1
                consumed.append(tid)
                joined += normalized_label(original[tid].get('text', ''))
                if node['type'] == 'chart':
                    break
            field_name = f"{node['id']}[{slot}]"
            bad = (not expected or joined != expected or not consumed
                   or compiled is not None and normalized_label(compiled.get(field_name, '')) != expected)
            if not consumed:
                invalid.update(refs)
            for tid in consumed:
                if bad or tid in owners or tid in active:
                    invalid.add(tid)
                owners[tid] = node['id']
        invalid.update(refs[cursor:])
    invalid.update(original.keys() - active.keys() - owners.keys())
    return active, owners, invalid


@lru_cache(maxsize=64)
def _original_chart_fits(chart_json, source_size, target_size):
    """Conservative offline check of label extents in the original chart frame."""
    chart = json.loads(chart_json)
    layout = chart['bar_layout']
    metrics = _office_label_extents(chart['font']['ea'], layout['label_size_pt'],
                                    layout['label_bold'], tuple(chart['series'][0]['values']),
                                    chart['value_format'])
    if not metrics:
        return False
    unit = 72 / 96 * target_size[0] / source_size[0]
    width = chart['bbox'][2]
    return all(width * (layout['plot'][0] + layout['plot'][2] * value / layout['maximum'])
               + extent / unit <= width
               for value, extent in zip(chart['series'][0]['values'], metrics[0]))


def _bar_gradients(source_path, bars):
    if source_path is None:
        return None
    if isinstance(source_path, np.ndarray):
        rgb = source_path
    else:
        with Image.open(source_path) as source:
            rgb = np.asarray(source.convert('RGB'))
    gradients = []
    for bar in bars:
        x, y, width, height = map(round, bar['bbox'])
        patch = rgb[y : y + height, x : x + width]
        if patch.shape[:2] != (height, width) or min(width, height) < 8:
            gradients.append(None)
            continue

        def sample(ax, ay, bx, by):
            tile = patch[
                int(ay * height) : max(int(ay * height) + 1, int(by * height)),
                int(ax * width) : max(int(ax * width) + 1, int(bx * width)),
            ]
            return np.median(tile.reshape(-1, 3), axis=0)

        pairs = [
            (0, sample(0.04, 0.3, 0.14, 0.7), sample(0.86, 0.3, 0.96, 0.7)),
            (90, sample(0.4, 0.10, 0.6, 0.28), sample(0.4, 0.72, 0.6, 0.90)),
        ]
        angle, first, last = max(pairs, key=lambda p: np.max(np.abs(p[1] - p[2])))
        if np.max(np.abs(first - last)) < 12:
            gradients.append(None)
        else:
            gradients.append(
                {'angle_deg': angle, 'colors': [''.join(f'{round(v):02X}' for v in point) for point in (first, last)]}
            )
    return gradients if any(gradients) else None


def _horizontal_chart(region, nodes, shapes, ocr, source_path, canvas, scale):
    bounds = region['bbox']
    contained = [n for n in nodes if _center_in(n['bbox'], bounds)]
    bars = [
        n
        for n in contained
        if n['id'] in shapes
        and shapes[n['id']].role == 'accent_bar'
        and n.get('geometry') in ('rect', 'roundRect')
        and n['bbox'][2] >= 2 * n['bbox'][3]
    ]
    labels = [n for n in contained if n['type'] == 'text']
    if len(bars) < 3 or len(labels) != 2 * len(bars):
        return None
    bars.sort(key=lambda n: n['bbox'][1])
    thickness = median(n['bbox'][3] for n in bars)
    if max(n['bbox'][0] for n in bars) - min(n['bbox'][0] for n in bars) > max(3, thickness / 2):
        return None
    matched = []
    for bar in bars:
        x, y, w, h = bar['bbox']
        row = [n for n in labels if abs(n['bbox'][1] + n['bbox'][3] / 2 - y - h / 2) < max(h * 0.7, 3)]
        categories = [n for n in row if n['bbox'][0] + n['bbox'][2] <= x + 0.2 * h and not _number(n['text'])]
        values = [n for n in row if n['bbox'][0] >= x + w - 0.2 * h and _number(n['text'])]
        if len(categories) != 1 or len(values) != 1:
            return None
        category, number = categories[0], values[0]
        value, percent = _number(number['text'])
        if value <= 0 or not math.isfinite(value):
            return None
        if ocr and not any(
            _number(line.get('text', '')) == (value, percent) and _center_in(line['bbox'], number['bbox'])
            for line in ocr
            if len(line.get('bbox', [])) == 4
        ):
            return None
        matched.append((bar, category, number, value, percent))
    if len({n['id'] for r in matched for n in r[:3]}) != 3 * len(bars) or len({r[4] for r in matched}) != 1:
        return None
    # Verify an encoding by length. Discard rows of unrelated decorative dashes and adjacent numbers.
    slopes = [r[0]['bbox'][2] / r[3] for r in matched]
    if max(slopes) > 1.4 * min(slopes) or len({r[3] for r in matched}) < 2:
        return None
    source_nodes = [n for row in matched for n in row[:3]]
    bbox = _extent([n['bbox'] for n in source_nodes])
    source_x, source_y, source_w, source_h = bbox
    x, y, w, h = bbox
    # PowerPoint reserves some of the frame for padding before measuring category labels. Without that space it
    # replaces the tail of full Chinese category names with an ellipsis, even when the label's own bbox fits.
    margin = min(x, 0.60 * max(r[1]['bbox'][2] for r in matched))
    x -= margin
    w += margin
    cats = [r[1]['text'] for r in matched]
    fractions = [r[3] for r in matched]
    colors = [r[0].get('fill') for r in matched]
    if not all(isinstance(color, str) and re.fullmatch('[0-9a-fA-F]{6}', color) for color in colors):
        return None
    first, last = bars[0]['bbox'], bars[-1]['bbox']
    step = (last[1] + last[3] / 2 - first[1] - first[3] / 2) / (len(bars) - 1)
    if step <= 0 or any(
        abs((bar['bbox'][1] + bar['bbox'][3] / 2) - (first[1] + first[3] / 2 + i * step)) > max(3, 0.2 * step)
        for i, bar in enumerate(bars)
    ):
        return None
    # A category occupies a full band. Include the half-band above and below the first and last centers.
    y0 = min(y, first[1] + first[3] / 2 - step / 2)
    if y0 < 0:
        return None
    bottom = max(y + h, last[1] + last[3] / 2 + step / 2)
    bbox = [x, y0, w, bottom - y0]
    bx = median(b['bbox'][0] for b in bars)
    code = _common_format(matched)
    if code is None:
        return None
    label = matched[0][2]
    font = matched[0][1]['font']['ea']
    size = label['font']['size_pt']
    bold = bool(label.get('bold'))
    metrics = _office_label_extents(font, size, bold, tuple(fractions), code)
    if metrics is None:
        return None
    points_to_source = 96 / (72 * scale[0])
    distances, advance = metrics
    plot_width, maximum = max(b['bbox'][2] for b in bars), max(fractions)
    right = x + w
    minimum = max(
        0,
        math.ceil(
            max(bx + v / maximum * plot_width + dist * points_to_source for v, dist in zip(fractions, distances))
            + max(6, round(size * points_to_source / 4))
            - right
        ),
    )
    source_ids = {n['id'] for n in source_nodes}
    limit = canvas[0]
    for other in nodes:
        if other['id'] in source_ids:
            continue
        ox, oy, ow, oh = other['bbox']
        if oy >= bottom or oy + oh <= y0 or ox < right - 4:
            continue
        # Full lower container surfaces can legitimately underlie the chart.
        if (
            other['z'] < min(n['z'] for n in source_nodes)
            and ox <= source_x + 4
            and oy <= source_y + 4
            and ox + ow >= source_x + source_w - 4
            and oy + oh >= source_y + source_h - 4
        ):
            continue
        limit = min(limit, ox - 4)
    cap = math.floor(limit - right)
    if cap < 0:
        return None
    if cap >= minimum:
        w += min(cap, minimum + math.ceil(advance * points_to_source))
    bbox[2] = w
    ph = step * len(bars)
    style = {
        'plot': [
            round((bx - x) / w, 5),
            round((first[1] + first[3] / 2 - step / 2 - y0) / bbox[3], 5),
            round(max(b['bbox'][2] for b in bars) / w, 5),
            round(ph / bbox[3], 5),
        ],
        'maximum': max(fractions),
        'gap_width': max(0, min(500, round(100 * (step / thickness - 1)))),
        'point_colors': colors,
        'label_color': matched[0][2]['color'],
        'category_color': matched[0][1]['color'],
        'label_size_pt': matched[0][2]['font']['size_pt'],
        'label_bold': bool(matched[0][2].get('bold')),
    }
    gradients = _bar_gradients(source_path, bars)
    if gradients:
        style['point_gradients'] = gradients
    chart = {
        'type': 'chart',
        'bbox': bbox,
        'chart_type': 'bar',
        'categories': cats,
        'series': [{'name': '数据', 'values': fractions, 'color': colors[0]}],
        'font': dict(matched[0][1]['font']),
        'bar_direction': 'bar',
        'bar_grouping': 'clustered',
        'has_legend': False,
        'show_data_labels': True,
        'bar_layout': style,
    }
    chart['value_format'] = code
    if cap < minimum and not _original_chart_fits(
        json.dumps(chart, sort_keys=True), tuple(canvas), tuple(round(v * s) for v, s in zip(canvas, scale))
    ):
        return None
    return chart, source_nodes


def _row_table(rows, nodes, children, roles, scale):
    if len(rows) < 3:
        return None
    rows.sort(key=lambda r: r.bbox[1])
    cells = []
    for r in rows:
        members = children[r.id]
        lines = [nodes[mid] for mid in members if mid in nodes and nodes[mid]['type'] == 'text']
        separators = [
            nodes[mid]['bbox']
            for mid in members
            if mid in nodes and roles.get(mid) == 'divider_line' and nodes[mid]['bbox'][3] > 3 * nodes[mid]['bbox'][2]
        ]
        if len(lines) != 2 or len(separators) != 1:
            return None
        name, desc = sorted(lines, key=lambda n: n['bbox'][0])
        sx = separators[0][0] + separators[0][2] / 2
        if [roles.get(n['id']) for n in [name, desc]] != ['card_title', 'body'] or not (
            name['bbox'][0] + name['bbox'][2] <= sx + 3
            and desc['bbox'][0] >= sx - 3
            and all(_center_in(n['bbox'], r.bbox) for n in lines)
        ):
            return None
        cells.append([name, desc])
    tolerance = max(8, 0.045 * median(r.bbox[2] for r in rows))
    if any(max(xs) - min(xs) > tolerance for xs in ([pair[c]['bbox'][0] for pair in cells] for c in (0, 1))):
        return None
    if any(a.bbox[1] + 0.85 * a.bbox[3] > b.bbox[1] for a, b in zip(rows, rows[1:])):
        return None
    left, split = [min(pair[c]['bbox'][0] for pair in cells) for c in (0, 1)]
    right = max(max(n['bbox'][0] + n['bbox'][2] for n in pair) for pair in cells)
    y_edges = [min(rows[0].bbox[1], *(n['bbox'][1] for n in cells[0]))]
    for index in range(1, len(rows)):
        y_edges.append(min(rows[index].bbox[1], *(n['bbox'][1] for n in cells[index])))
    y_edges.append(max(rows[-1].bbox[1] + rows[-1].bbox[3], *(n['bbox'][1] + n['bbox'][3] for n in cells[-1])))
    styles = []
    for r, pair in enumerate(cells):
        for c, n in enumerate(pair):
            x, y, _, _ = n['bbox']
            styles.append(
                {
                    'row': r,
                    'column': c,
                    'font_size_pt': n['font']['size_pt'],
                    'color': n['color'],
                    'bold': n.get('bold', False),
                    'align': n.get('align', 'left'),
                    'insets': [
                        round(max(0, x - [left, split][c]) * scale[0], 2),
                        0,
                        round(max(0, y - y_edges[r]) * scale[1], 2),
                        0,
                    ],
                    **({'line_spacing_pt': n['line_spacing_pt']} if n.get('line_spacing_pt') else {}),
                }
            )
    table = {
        'type': 'table',
        'bbox': [left, y_edges[0], right - left, y_edges[-1] - y_edges[0]],
        'rows': [[n['text'] for n in pair] for pair in cells],
        'font': dict(cells[0][1]['font']),
        'cell_styles': styles,
        'column_tracks': [{'mode': 'fr', 'value': w} for w in [split - left, right - split]],
        'row_heights': [(b - a) * scale[1] for a, b in zip(y_edges, y_edges[1:])],
        'transparent_cells': True,
        'header_row': False,
        'banded_rows': False,
    }
    return table, [n for pair in cells for n in pair]


def promote_data_graphics(
    ir, blueprint, layout_data=None, ocr_lines=None, source_path=None, promotion_report=None
):
    """Replace only verified component sets. Decorative objects keep their evidence, positions and relative order."""
    nodes = {n['id']: n for n in ir['nodes']}
    shapes = {s.id: s for s in blueprint.shapes}
    roles = {s.id: s.role for s in [*blueprint.shapes, *blueprint.text_blocks]}
    children = defaultdict(list)
    row_sets = defaultdict(list)
    for s in [*blueprint.shapes, *blueprint.text_blocks]:
        children[s.parent_id].append(s.id)
    for s in blueprint.shapes:
        if s.parent_id and s.role == 'subcard' and s.id in nodes:
            row_sets[s.parent_id].append(s)
    scale = [t / s for t, s in zip(ir['canvas']['target_px'], ir['canvas']['source_px'])]
    candidates = [_row_table(rows, nodes, children, roles, scale) for rows in row_sets.values()]
    layout = layout_data or {}
    if layout.get('source_sha256') and layout['source_sha256'] != ir.get('source_sha256'):
        layout = {}
    from .grid_table import _discover_grid_tables
    candidates.extend(_discover_grid_tables(ir, blueprint, layout, scale))
    for region in layout.get('regions', []):
        if region.get('label') == 'chart' and region.get('score', 0) >= 0.55 and len(region.get('bbox', [])) == 4:
            candidates.append(
                _horizontal_chart(
                    region, ir['nodes'], shapes, ocr_lines or [], source_path, ir['canvas']['source_px'], scale
                )
            )
    if not any(candidates):
        return
    supported = _compiler_data_types()
    candidates = [entry for entry in candidates if entry and entry[0]['type'] in supported]
    if not candidates:
        return
    group_ends = {nid: n['z'] for nid, n in nodes.items()}
    for group in ir['groups']:
        group_ends[group['id']] = max(group_ends[key] for key in group['member_ids'])
    # Keep an entire surrounding subtree in its original z slot; native tables and charts are top-level Office objects.
    for group in reversed(ir['groups']):
        for mid in group['member_ids']:
            group_ends[mid] = group_ends[group['id']]
    consumed = set()
    insertions = defaultdict(list)
    occupied = set(group_ends)
    for entry in candidates:
        graphic, original = entry
        ids = {n['id'] for n in original}
        x, y, w, h = graphic['bbox']
        if (
            ids & consumed
            or x < 0
            or y < 0
            or x + w > ir['canvas']['source_px'][0] + 0.01
            or y + h > ir['canvas']['source_px'][1] + 0.01
        ):
            continue
        end = max(group_ends[nid] for nid in ids)
        # Moving separately authored cells/bars into a top-level graphic must not bring their ink in front of an
        # intervening overlay. Keep the original editable components when the source z-order cannot be represented.
        if any(
            n['z'] < other['z'] <= end and other['id'] not in ids and intersection(n['bbox'], other['bbox']) > 0
            for n in original
            for other in nodes.values()
        ):
            continue
        base = graphic['type'] + '-' + original[0]['id'][:60]
        name = base
        sequence = 1
        while name in occupied:
            sequence += 1
            name = f'{base}-{sequence}'
        occupied.add(name)
        graphic.update(id=name, evidence_ids=[eid for n in original for eid in n['evidence_ids']])
        if promotion_report is not None:
            promotion_report.append(dict(id=name, type=graphic['type'], consumed_ids=sorted(ids)))
        consumed.update(ids)
        insertions[end].append(graphic)
    if not consumed:
        return
    ordered = []
    for node in sorted(ir['nodes'], key=lambda n: n['z']):
        if node['id'] not in consumed:
            ordered.append(node)
        ordered.extend(insertions.get(node['z'], ()))
    for index, node in enumerate(ordered, 1):
        node['z'] = index
    ir['nodes'] = ordered
    # Drop empty groups and inline their one surviving member into the enclosing group.
    replacements = {nid: [] for nid in consumed}
    groups = []
    for group in ir['groups']:
        members = [kept for mid in group['member_ids'] for kept in replacements.get(mid, [mid])]
        if len(members) >= 2:
            groups.append({'id': group['id'], 'member_ids': members})
        else:
            replacements[group['id']] = members
    ir['groups'] = groups
