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
    bp = NativeSlideBlueprint.model_validate({'shapes': [dict(id='s_table_frame', role='card', bbox=[35,75,1040,550])]})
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
    monkeypatch.setattr(data_graphics.subprocess, 'run', lambda *a, **k: pytest.fail('Emission launched subprocess'))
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
