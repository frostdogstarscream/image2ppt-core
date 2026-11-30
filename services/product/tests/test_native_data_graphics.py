from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.contracts import NativeSlideBlueprint
from product.native_synthesis.data_graphics import promote_data_graphics


def make_slide():
    return {'canvas': {'target_px': [560, 400], 'source_px': [560, 400]}, 'nodes': [], 'groups': []}


def label(name, text, bounds, z):
    return {
        'id': name,
        'text': text,
        'bbox': bounds,
        'z': z,
        'type': 'text',
        'evidence_ids': ['ev-' + name],
        'color': '123456',
        'font': {'latin': 'Arial', 'ea': 'Arial', 'size_pt': 12},
    }


def test_chart_promotes_only_evidenced_percent_values_and_retains_outer_objects(monkeypatch):
    ir = make_slide()
    shape_specs = []
    texts = []
    for i, (category, value, color) in enumerate(
        [('North', 30, 'C67351'), ('South', 20, '217990'), ('West', 10, '378F9D')]
    ):
        y = 80 + i * 40
        name = f'b{i}'
        bounds = [170, y, value * 5, 20]
        shape_specs.append({'id': name, 'role': 'accent_bar', 'bbox': bounds, 'geometry': 'rect'})
        ir['nodes'].append(
            {
                'id': name,
                'type': 'shape',
                'bbox': bounds,
                'geometry': 'rect',
                'z': i * 3 + 1,
                'fill': color,
                'evidence_ids': ['ev-' + name],
            }
        )
        for node in [
            label(f'k{i}', category, [92, y, 55, 20], i * 3 + 2),
            label(f'v{i}', f'{value}%', [178 + value * 5, y, 55, 20], i * 3 + 3),
        ]:
            ir['nodes'].append(node)
            texts.append({'id': node['id'], 'bbox': node['bbox'], 'text': node['text']})
    ir['nodes'].append(label('footer', 'Reference', [90, 300, 300, 40], 10))
    ir['groups'] = [{'id': 'chart-components', 'member_ids': [n['id'] for n in ir['nodes'][:-1]]}]
    bp = NativeSlideBlueprint.model_validate({'shapes': shape_specs})
    layout = {'regions': [{'label': 'chart', 'score': 0.91, 'bbox': [70, 60, 350, 145]}]}
    ambiguous = deepcopy(ir)
    promote_data_graphics(ambiguous, bp, layout, texts[1:])
    # The missing category OCR does not invalidate correctly recognized values.
    assert ambiguous['nodes'][0]['type'] == 'chart'
    missing_value = deepcopy(ir)
    promote_data_graphics(missing_value, bp, layout, texts[2:])
    assert missing_value == ir
    unclassified = deepcopy(ir)
    promote_data_graphics(unclassified, bp, {'regions': []}, texts)
    assert unclassified == ir
    wrong_source = deepcopy(ir)
    wrong_source['source_sha256'] = 'current'
    promote_data_graphics(wrong_source, bp, {**layout, 'source_sha256': 'different'}, texts)
    assert wrong_source['nodes'] == ir['nodes']
    overlaid = deepcopy(ir)
    for n in overlaid['nodes']:
        n['z'] *= 2
    overlaid['nodes'].append(
        {'id': 'annotation', 'type': 'shape', 'bbox': [170, 80, 40, 20], 'z': 3, 'evidence_ids': ['ev-callout']}
    )
    before_overlay = deepcopy(overlaid)
    promote_data_graphics(overlaid, bp, layout, texts)
    assert overlaid == before_overlay
    with monkeypatch.context() as stub:
        stub.setattr('product.native_synthesis.data_graphics._compiler_data_types', lambda: {'table'})
        unavailable = deepcopy(ir)
        promote_data_graphics(unavailable, bp, layout, texts)
        assert unavailable == ir
    hosted = deepcopy(ir)
    hosted['nodes'][0]['bbox'][2] = 175
    hosted['nodes'][2].update(text='35%', bbox=[353, 80, 55, 20])
    hosted['nodes'].append(dict(id='s_chart_card', type='shape', geometry='rect', bbox=[92, 78, 320, 111],
                                z=0, fill='FFFFFF', evidence_ids=['ev-s_chart_card']))
    promote_data_graphics(hosted, bp, layout, [dict(n) for n in hosted['nodes'] if n['type']=='text'])
    charts = [node for node in hosted['nodes'] if node['type'] == 'chart']
    assert len(charts) == 1 and charts[0]['series'][0]['values'][0] == 0.35
    original_texts = deepcopy(texts)
    report = []
    promote_data_graphics(ir, bp, layout, texts, promotion_report=report)
    assert texts == original_texts
    assert len(report) == 1 and len(report[0]["consumed_ids"]) == 9
    chart, footer = ir['nodes']
    assert chart['type'] == 'chart' and chart['categories'] == ['North', 'South', 'West']
    assert chart['series'][0]['values'] == [0.3, 0.2, 0.1] and chart['value_format'] == '0%'
    assert chart['bar_layout']['point_colors'] == ['C67351', '217990', '378F9D']
    assert len(chart['evidence_ids']) == 9 and ir['groups'] == [] and footer['id'] == 'footer'


def test_table_requires_repeated_cell_ownership_and_keeps_icons_and_dividers():
    ir = make_slide()
    shapes = [{'id': 'host', 'bbox': [0, 0, 540, 390], 'role': 'card'}]
    labels = []
    for i in range(3):
        y = 25 + i * 90
        row = f'row{i}'
        core = [
            {'id': row, 'role': 'subcard', 'bbox': [10, y, 510, 80], 'parent_id': 'host'},
            {'id': f'sep{i}', 'role': 'divider_line', 'bbox': [180, y + 10, 2, 60], 'parent_id': row},
        ]
        shapes.extend(core)
        for s in core:
            ir['nodes'].append(
                {
                    'id': s['id'],
                    'type': 'shape',
                    'bbox': s['bbox'],
                    'z': len(ir['nodes']) + 1,
                    'evidence_ids': ['ev-' + s['id']],
                }
            )
        icon_id = f'icon{i}'
        ir['nodes'].append(
            {
                'id': icon_id,
                'type': 'image',
                'bbox': [15, y + 10, 30, 30],
                'z': len(ir['nodes']) + 1,
                'evidence_ids': ['ev-' + icon_id],
            }
        )
        for name, role, text, bounds in [
            (f'k{i}', 'card_title', f'Name {i}', [50, y + 8, 110, 35]),
            (f'd{i}', 'body', f'Details {i}', [205, y + 12, 290, 50]),
        ]:
            ir['nodes'].append(label(name, text, bounds, len(ir['nodes']) + 1))
            labels.append({'id': name, 'role': role, 'bbox': bounds, 'parent_id': row})
        ir['groups'].append({'id': 'g-' + row, 'member_ids': [node['id'] for node in ir['nodes'][-5:]]})
    bp = NativeSlideBlueprint.model_validate({'shapes': shapes, 'text_blocks': labels})
    ambiguous = bp.model_copy(deep=True)
    ambiguous.shapes = [s for s in ambiguous.shapes if s.id != 'sep0']
    original = deepcopy(ir)
    promote_data_graphics(ir, ambiguous)
    assert ir == original
    promote_data_graphics(ir, bp)
    (table,) = [n for n in ir['nodes'] if n['type'] == 'table']
    assert table['rows'] == [[f'Name {i}', f'Details {i}'] for i in range(3)]
    assert table['transparent_cells'] and len(table['evidence_ids']) == 6
    assert sum(table['row_heights']) == table['bbox'][3]
    assert len([n for n in ir['nodes'] if n['type'] == 'shape']) == 6
    assert len([n for n in ir['nodes'] if n['type'] == 'image']) == 3
    assert all(len(g['member_ids']) == 3 for g in ir['groups'])


def test_chart_format_and_padding_follow_rendered_tips(monkeypatch):
    from product.native_synthesis import data_graphics as graphics
    from types import SimpleNamespace

    values = ['1,250.00', '1,000.00', '500.00']
    nodes = []
    shapes = {}
    for row, (display, width) in enumerate(zip(values, [150, 140, 60])):
        y = 40 + 40 * row
        bar = dict(
            id=f'b{row}', type='shape', geometry='rect', bbox=[100, y, width, 12], fill='226699', z=3 * row + 1
        )
        nodes.extend(
            [
                bar,
                label(f'k{row}', 'ABC'[row], [20, y, 50, 16], 3 * row + 2),
                label(f'v{row}', display, [100 + width + 3, y, 30, 16], 3 * row + 3),
            ]
        )
        shapes[bar['id']] = SimpleNamespace(role='accent_bar')
    monkeypatch.setattr(graphics, '_office_label_extents', lambda *args: ((52, 100, 42), 9))
    region = {'bbox': [0, 0, 350, 180]}

    def chart():
        return graphics._horizontal_chart(region, nodes, shapes, [], None, [500, 250], [1, 1])

    graphic, _ = chart()
    assert graphic['value_format'] == '#,##0.00'
    x, y, w, h = graphic['bbox']
    px, _, pw, _ = graphic['bar_layout']['plot']
    assert abs(x + w * px - 100) < 0.01 and abs(w * pw - 150) < 0.01
    # Row two's actual tip is 220 (not the observed 240).
    assert x + w == 360 + 12
    # An obstacle between rows still owns the full extension height.
    nodes.append(dict(id='neighbor', type='image', bbox=[365, 70, 40, 8], z=90))
    assert sum(chart()[0]['bbox'][::2]) == 361
    nodes[-1]['bbox'][0] = 305
    monkeypatch.setattr(graphics, '_original_chart_fits', lambda *args: False)
    assert chart() is None
    monkeypatch.setattr(graphics, '_original_chart_fits', lambda *args: True)
    assert sum(chart()[0]['bbox'][::2]) == 283
    nodes.pop()
    nodes[5]['text'] = '1,000.0'
    assert chart() is None
    nodes[5]['text'] = '-1,000.00'
    assert chart() is None
