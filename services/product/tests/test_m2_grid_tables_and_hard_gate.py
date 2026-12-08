"""M2: real native table compilation and deterministic delivery invariants."""
from copy import deepcopy
from pathlib import Path
import builtins
import json
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.contracts import NativeSlideBlueprint
from product.native_synthesis.data_graphics import promote_data_graphics, text_ownership
from product.native_synthesis.compiler_bridge import compile_slide_irs
from product.native_synthesis.table_calibration import propose_table_calibration
from product.native_synthesis.calibration.office_loop import _verify_calibrated_text
from product.native_synthesis.review.quality_hard_gate import evaluate_delivery_hard_gate
from product.materialize import digest


def enterprise_table(empty=False, fragments=False):
    headers = ['序号', '危险源描述', '可能导致的后果', '风险等级', '控制措施（AI建议）', '法规/制度依据', '审批建议']
    widths = [50, 180, 170, 80, 270, 180, 100]
    edges = [40]
    for width in widths:
        edges.append(edges[-1] + width)
    nodes = [dict(id='s_table_frame', type='shape', geometry='rect', bbox=[35, 75, 1040, 550],
                  fill='FFFFFF', z=1, evidence_ids=['ev-frame']),
             dict(id='s_table_thead', type='shape', geometry='rect', bbox=[40, 80, 1030, 60],
                  fill='DDEEFF', z=2, evidence_ids=['ev-head'])]
    for r in range(9):
        values = headers if r == 0 else [str(r), '设备检修作业\n存在机械危险', '可能导致人员受伤\n及设备停机', '较高',
                                        '1. 停机并隔离\n2. 复核防护\n3. 确认后作业', 'GB 5083\n安全管理制度', '建议审批\n落实措施']
        for c, value in enumerate(values):
            if empty and (r, c) == (3, 2):
                continue
            parts = value.split('\n') if fragments and (r, c) == (2, 1) else [value]
            for part, text in enumerate(parts):
                name = f't{r}_{c}_{part}'
                box = [edges[c] + 5, 90 + r * 60 + part * 15, widths[c] - 10,
                       12 * len(text.splitlines())]
                nodes.append(dict(id=name, type='text', text=text, bbox=box, source_text_bbox=box,
                                  z=len(nodes)+1, evidence_ids=['ev-'+name], color='123456', bold=r == 0,
                                  align='center' if c in (0, 3) else 'left',
                                  font=dict(latin='Microsoft YaHei', ea='Microsoft YaHei', size_pt=8)))
    evidence = [dict(id=e, kind='text' if n['type']=='text' else 'shape', bbox=n['bbox'],
                     description='Source table evidence', **({'text': n['text']} if n['type']=='text' else {}))
                for n in nodes for e in n['evidence_ids']]
    ir = dict(schema_version='0.1', canvas=dict(source_px=[1280,720], target_px=[1280,720]),
              background=dict(color='FFFFFF'), review_status='source_checked', review_notes=['Synthetic M2 regression'],
              nodes=nodes, groups=[], assets=[], evidence=evidence, unresolved_evidence_ids=[])
    bp = NativeSlideBlueprint.model_validate({'shapes': [
        dict(id='s_table_frame', role='card', bbox=[35,75,1040,550]),
        dict(id='s_table_thead', role='subcard', bbox=[40,80,1030,60], parent_id='s_table_frame')]})
    measured = dict(text_nodes=deepcopy(nodes[2:]), blueprint=bp)
    layout = dict(regions=[dict(label='table', score=0.95, bbox=[40,80,1030,540])])
    return ir, bp, measured, layout


def test_dense_enterprise_table_real_compiler(tmp_path):
    ir, bp, measured, layout = enterprise_table()
    promote_data_graphics(ir, bp, layout)
    table, = [n for n in ir['nodes'] if n['type']=='table']
    assert len(table['rows']) == 9 and all(len(row)==7 for row in table['rows'])
    assert len(table['evidence_ids']) == 63
    assert {n['id'] for n in ir['nodes'] if n['type']=='shape'} == {'s_table_frame', 's_table_thead'}
    assert not text_ownership(measured, ir)[2]
    assert all(s['font_size_pt'] >= 5.5 and s['font_size_pt']*2 % 1 == 0 for s in table['cell_styles'])
    source = tmp_path / 'source.png'
    Image.new('RGB', (1280,720), 'white').save(source)
    ir.update(source_image=source.name, source_sha256=digest(source))
    path = tmp_path / 'slide.json'
    path.write_text(json.dumps(ir, ensure_ascii=False), encoding='utf-8')
    result = compile_slide_irs([path], tmp_path / 'compiled')
    with zipfile.ZipFile(result['pptx']) as archive:
        xml = ET.fromstring(archive.read('ppt/slides/slide1.xml'))
    ns = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
    tables = xml.findall('.//a:tbl', ns)
    assert len(tables) == 1
    rows = tables[0].findall('a:tr', ns)
    assert len(rows) == 9 and all(len(row.findall('a:tc', ns)) == 7 for row in rows)


@pytest.mark.parametrize('kind', ['image', 'checkbox'])
def test_impure_grid_is_unchanged(kind):
    ir, bp, _, layout = enterprise_table()
    ir['nodes'].append(dict(id='icon' if kind=='image' else 'checkbox', type='image' if kind=='image' else 'shape',
                            geometry='rect', bbox=[100,160,10,10], z=100, evidence_ids=[]))
    original = deepcopy(ir)
    promote_data_graphics(ir, bp, layout)
    assert ir == original


def test_empty_and_fragment_cells_have_compiled_ownership_and_calibration():
    ir, bp, measured, layout = enterprise_table(empty=True, fragments=True)
    promote_data_graphics(ir, bp, layout)
    table, = [n for n in ir['nodes'] if n['type']=='table']
    assert table['rows'][3][2] == ''
    assert table['rows'][2][1] == '设备检修作业\n存在机械危险'
    fields = [dict(name=f"{table['id']}[{r+1},{c+1}]", text=text)
              for r, row in enumerate(table['rows']) for c, text in enumerate(row)]
    assert not text_ownership(measured, ir, [dict(cells=fields)])[2]
    pixels = np.full((720,1280,3), 255, dtype=np.uint8)
    assert propose_table_calibration(pixels, pixels, ir, {}) == {}
    lines = {f"{table['id']}[{r+1},{c+1}]": [[50+c*100,90+r*60,20,10]]
             for r,row in enumerate(table['rows']) for c,text in enumerate(row) if text}
    page = dict(ir=ir, measured=measured, source_rgb=pixels)
    assert table['id'] in _verify_calibrated_text(page, pixels, pixels, {table['id']:table}, lines, lines)
    worse = pixels.copy()
    worse[85:600, 45:1060] = 230
    assert not _verify_calibrated_text(page, worse, pixels, {table['id']:table}, lines, lines)


def test_promotion_never_imports_com_or_launches_subprocess(monkeypatch):
    from product.native_synthesis import data_graphics
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name.split('.')[0] not in ('win32com', 'pythoncom')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    monkeypatch.setattr('product.office_host.run_process_tree', lambda *a, **k: pytest.fail('Emission launched subprocess'))
    data_graphics._compiler_data_types.cache_clear()
    ir, bp, _, layout = enterprise_table()
    promote_data_graphics(ir, bp, layout)
    assert data_graphics._office_label_extents('Arial', 11, True, (1.2, 1234), '0.00')
    from test_native_data_graphics import (test_table_requires_repeated_cell_ownership_and_keeps_icons_and_dividers,
                                         test_chart_promotes_only_evidenced_percent_values_and_retains_outer_objects)
    test_table_requires_repeated_cell_ownership_and_keeps_icons_and_dividers()
    test_chart_promotes_only_evidenced_percent_values_and_retains_outer_objects(monkeypatch)


def test_container_discovery_and_boundary_guards():
    ir, bp, measured, _ = enterprise_table()
    promote_data_graphics(ir, bp)
    assert len([n for n in ir['nodes'] if n['type']=='table']) == 1
    assert not text_ownership(measured, ir)[2]
    ir, bp, _, layout = enterprise_table()
    ir['nodes'][9]['bbox'][2] += 60
    original = deepcopy(ir)
    promote_data_graphics(ir, bp, layout)
    assert ir == original


def test_delivery_gate_root_causes_and_aggregation():
    ir, bp, measured, layout = enterprise_table()
    receipt = dict(status='READY')
    assert evaluate_delivery_hard_gate(measured, ir, receipt)['status'] == 'PASS'
    fallback = evaluate_delivery_hard_gate(measured, ir, dict(status='FALLBACK_DETERMINISTIC', error='timeout'))
    assert fallback['status']=='FAIL' and fallback['blueprint_error']=='timeout'
    first = ir['nodes'][2]
    measured['blueprint'] = NativeSlideBlueprint.model_validate({'visual_assets': [
        dict(id='picture', asset_kind='icon', bbox=first['bbox'])]})
    ir['nodes'].append(dict(id='picture', type='image', bbox=first['bbox'], z=99))
    assert evaluate_delivery_hard_gate(measured, ir, receipt)['icon_text_swallow_ids'] == [('picture', first['id'])]
    ir['nodes'].pop()
    ir['nodes'].append(dict(id='icon-bad', type='image', bbox=first['bbox'], z=100))
    result = evaluate_delivery_hard_gate(measured, ir, receipt, {'a':[[0,0,10,10]], 'b':[[5,0,10,10]]})
    assert result['icon_text_swallow_ids'] == [('icon-bad', first['id'])]
    assert result['rendered_text_overlap_pairs'] == [('a','b')]
    ir['nodes'].remove(first)
    assert evaluate_delivery_hard_gate(measured, ir, receipt)['invalid_text_owner_ids'] == [first['id']]
    assert evaluate_delivery_hard_gate(pages=[dict(measured=measured, ir=ir, blueprint_receipt=receipt)])['failed_pages']==[1]


@pytest.mark.parametrize('columns', [3, 4])
@pytest.mark.parametrize('explicit_table', [False, True])
@pytest.mark.parametrize('card_mode', ['full', 'body', 'cell', 'overlap', 'outside', 'wide'])
def test_independent_feature_cards_keep_text_and_groups(columns, explicit_table, card_mode):
    ir, _, _, _ = enterprise_table()
    ir['nodes'] = [dict(id='host', type='shape', geometry='rect', bbox=[30,70,1200,400],
                        fill='FFFFFF', z=1, evidence_ids=[])]
    shapes = [dict(id='host', role='card', bbox=[30,70,1200,400])]
    for c in range(columns):
        name = f'card{c}'
        # Body mode is the reviewer's exact external-title counterexample.
        if card_mode == 'overlap':
            box = [50+c*280,150,310,270] if c < 2 else None
        elif card_mode == 'outside':
            box = [50+c*280,150,260,340]
        elif card_mode == 'wide':
            box = [50+c*200,150,560,270]
        else:
            top, height = {'full': (80, 340), 'body': (150, 270), 'cell': (160, 50)}[card_mode]
            box = [50+c*280,top,260,height]
        members = []
        if box is not None:
            shapes.append(dict(id=name, role='subcard', bbox=box, parent_id='host'))
            ir['nodes'].append(dict(id=name, type='shape', geometry='roundRect', bbox=box,
                                    fill='DDEEFF', z=len(ir['nodes'])+1, evidence_ids=[]))
            members.append(name)
        for r, text in enumerate(['Feature', 'Benefit', 'Footer']):
            tid = f'f{c}_{r}'
            ir['nodes'].append(dict(id=tid, type='text', text=text, bbox=[70+c*280,100+r*70,180,30],
                                    font=dict(ea='Arial', latin='Arial', size_pt=16), align='center',
                                    z=len(ir['nodes'])+1, evidence_ids=['ev-'+tid]))
            members.append(tid)
        ir['groups'].append(dict(id='group'+name, member_ids=members))
    bp = NativeSlideBlueprint.model_validate(dict(shapes=shapes))
    layout = dict(regions=[dict(label='table', score=0.9, bbox=[30,70,1200,400])]) if explicit_table else None
    original = deepcopy(ir)
    promote_data_graphics(ir, bp, layout)
    assert ir == original


@pytest.mark.parametrize('row_count,column_count', [(9, 7), (6, 10)])
@pytest.mark.parametrize('explicit_table', [False, True])
def test_full_width_header_and_row_bands_are_not_column_cards(row_count, column_count, explicit_table):
    ir, _, _, _ = enterprise_table()
    frame = [40,80,1200,row_count*60]
    shapes = [dict(id='frame', role='card', bbox=frame)]
    ir['nodes'] = [dict(id='frame', type='shape', geometry='rect', bbox=frame,
                        fill='FFFFFF', z=1, evidence_ids=[])]
    for r in range(row_count):
        box = [40,80+r*60,1200,60]
        name = f'band{r}'
        shapes.append(dict(id=name, role='header_pill' if r==0 else 'subcard', bbox=box, parent_id='frame'))
        ir['nodes'].append(dict(id=name, type='shape', geometry='rect', bbox=box,
                                fill='DDEEFF', z=len(ir['nodes'])+1, evidence_ids=[]))
        for c in range(column_count):
            name = f't{r}_{c}'
            ir['nodes'].append(dict(id=name, type='text', text=f'Column {c}' if r==0 else f'{r}-{c}\nvalue',
                                    bbox=[45+c*1200/column_count,90+r*60,1200/column_count-10,28],
                                    font=dict(ea='Arial', latin='Arial', size_pt=9), color='123456',
                                    z=len(ir['nodes'])+1, evidence_ids=['ev-'+name]))
    ir.pop('evidence')
    bp = NativeSlideBlueprint.model_validate(dict(shapes=shapes))
    measured = dict(text_nodes=deepcopy([n for n in ir['nodes'] if n['type']=='text']))
    layout = dict(regions=[dict(label='table', score=0.95, bbox=frame)]) if explicit_table else None
    promote_data_graphics(ir, bp, layout)
    table, = [n for n in ir['nodes'] if n['type']=='table']
    assert len(table['rows']) == row_count and all(len(row)==column_count for row in table['rows'])
    assert not text_ownership(measured, ir)[2]
    assert len([n for n in ir['nodes'] if n['type']=='shape']) == row_count+1


@pytest.mark.parametrize('box,accepted', [
    ([50,125,100,10], False),       # One container, no text center: substantial interior overlap.
    ([20,125,25,10], True),         # 20% overlap, no text center: unrelated edge decoration.
    ([19,125,30,10], False),        # Exact 30% overlap threshold.
    ([40,125,824,10], True),        # Exact 80% of the 1030px table width.
    ([40,125,823,10], False),       # Partial-width surface just below the threshold.
    ([50,-1000,20,1100], False),    # Hosts a text center despite less than 30% area overlap.
    ([0,0,1280,720], True),         # Ancestral outer frame.
])
def test_single_container_obeys_full_width_invariant(box, accepted):
    from types import SimpleNamespace
    from product.native_synthesis.emit.grid_table import _grid_table
    ir, bp, _, layout = enterprise_table()
    shapes = [*bp.shapes, SimpleNamespace(role='subcard', bbox=box)]
    candidate = _grid_table(layout['regions'][0]['bbox'], ir['nodes'], {}, [1,1],
                            explicit_table=True, shapes=shapes)
    assert (candidate is not None) == accepted


def test_unconfirmed_grid_requires_header_band_or_rules():
    ir, bp, _, layout = enterprise_table()
    bp.shapes = bp.shapes[:1]
    original = deepcopy(ir)
    promote_data_graphics(ir, bp)
    assert ir == original
    promote_data_graphics(ir, bp, layout)
    assert any(n['type']=='table' for n in ir['nodes'])
    ir, bp, _, _ = enterprise_table()
    bp.shapes = bp.shapes[:1]
    for index, y in enumerate(range(140, 620, 60)):
        name = f'rule{index}'
        box = [40,y,1030,1]
        bp.shapes.append(type(bp.shapes[0]).model_validate(dict(id=name, role='divider_line', bbox=box)))
        ir['nodes'].append(dict(id=name, type='shape', geometry='rect', bbox=box, z=0, evidence_ids=[]))
    promote_data_graphics(ir, bp)
    assert any(n['type']=='table' for n in ir['nodes'])


@pytest.mark.parametrize('change', [dict(color='FF0000'), dict(bold=True), dict(align='center'),
                                    dict(size=9.5), dict(line_spacing_pt=12), dict(latin='Arial')])
def test_distinct_fragment_style_is_never_flattened(change):
    ir, bp, _, layout = enterprise_table(fragments=True)
    second = next(n for n in ir['nodes'] if n['id']=='t2_1_1')
    if 'size' in change:
        second['font']['size_pt'] = change['size']
    elif 'latin' in change:
        second['font']['latin'] = change['latin']
    else:
        second.update(change)
    original = deepcopy(ir)
    promote_data_graphics(ir, bp, layout)
    assert ir == original


def test_fragment_size_within_one_point_can_merge():
    ir, bp, measured, layout = enterprise_table(fragments=True)
    next(n for n in ir['nodes'] if n['id']=='t2_1_1')['font']['size_pt'] = 9
    promote_data_graphics(ir, bp, layout)
    assert any(n['type']=='table' for n in ir['nodes'])
    assert not text_ownership(measured, ir)[2]


@pytest.mark.parametrize('wrapper', ['records', 'objects', 'page', 'two_pages'])
def test_office_receipt_layouts_detect_overlap_without_cross_page_pairs(wrapper):
    records = {'a': dict(lines=[dict(left=0, top=0, right=10, bottom=10)]),
               'b': dict(lines=[dict(left=5, top=0, right=15, bottom=10)])}
    layouts = {'records':records, 'objects':dict(objects=records), 'page':{1:dict(objects=records)},
               'two_pages':{1:dict(objects=records), 2:dict(objects={'c':[[0,0,10,10]]})}}
    result = evaluate_delivery_hard_gate({}, {'nodes':[]}, dict(status='READY'), layouts[wrapper])
    assert result['status']=='FAIL'
    assert result['rendered_text_overlap_pairs'] == [('a','b')]
    pages = [dict(measured={}, ir={'nodes':[]}, blueprint_receipt=dict(status='READY')) for _ in range(2)]
    result = evaluate_delivery_hard_gate(pages=pages, office_text_lines=layouts['two_pages'])
    assert result['failed_pages'] == [1]
    for page in pages:
        page['office_text_lines'] = layouts['two_pages']
    assert evaluate_delivery_hard_gate(pages=pages)['failed_pages'] == [1]
