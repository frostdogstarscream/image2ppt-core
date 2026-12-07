import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.contracts import NativeSlideBlueprint, CVAnchorPack
from product.native_synthesis.style_measure import solve_style_and_layout
from product.native_synthesis.style_layout.typography_primitives import _fit_size_pt, _group_ocr_lines_into_rows, _is_numbered_list_item
from product.native_synthesis.style_layout.text_deoverlap import _fit_nonwrapping_single_line_texts, _enforce_ellipse_chord_bounds


def test_headers_and_lone_label():
    bp = NativeSlideBlueprint(shapes=[dict(id='s_table_thead', role='subcard', bbox=[663,126,592,26])])
    nodes = [dict(id=f't_th{i}', text='Header', bbox=[675+i*80,130,56,11], source_text_bbox=[675+i*80,130,56,11], align='center', wrap=False, font=dict(size_pt=7)) for i in range(7)]
    parents = {n['id']: 's_table_thead' for n in nodes}
    measured = dict(blueprint=bp, text_nodes=nodes, parent_of=parents)
    _fit_nonwrapping_single_line_texts(measured, (1280,720))
    _enforce_ellipse_chord_bounds(nodes,bp,parents,(1280,720))
    for i,n in enumerate(nodes):
        assert abs(n['bbox'][0]+n['bbox'][2]/2-(703+i*80)) < .01
        assert n['font']['size_pt'] <= 7
    assert all(a['bbox'][0]+a['bbox'][2] <= b['bbox'][0] for a,b in zip(nodes,nodes[1:]))
    measured['text_nodes'] = nodes[:1]
    _fit_nonwrapping_single_line_texts(measured,(1280,720))
    assert abs(nodes[0]['bbox'][0]+nodes[0]['bbox'][2]/2-959) < .01


def test_ocr_rows():
    title = '\u7279\u6b8a\u4f5c\u4e1a\u98ce\u9669\u5206\u6790'
    prefix = 'AI\u5e94\u75284\uff1a'
    label = '\u4f5c\u4e1a\u65f6\u95f4\uff1a'
    texts, boxes = _group_ocr_lines_into_rows([
        dict(text=title,bbox=[165,15,150,18]),dict(text=prefix,bbox=[37,16,125,18]),
        dict(text='2024-05-20 09:00 ~ 15:00',bbox=[500,271,190,11]),dict(text=label,bbox=[440,272,50,11])])
    assert texts == [prefix+title,label+'   2024-05-20 09:00 ~ 15:00']
    assert len(boxes) == 2


def test_small_size():
    assert 5.5 <= _fit_size_pt(['\u5371\u5371\u5371\u5371\u5371\u5371'],[[0,0,56,11]],True,'body') < 8.5


@pytest.mark.parametrize('text,bullet', [('1. Check oxygen\n2. Ventilate',False),('\u2022 Identify risks\n\u2022 Ventilate',True),('Identify risks\nVentilate',True)])
def test_bullet_output(text,bullet):
    bp=NativeSlideBlueprint(text_blocks=[dict(id='t',bbox=[20,20,240,70],explicit_text=text,is_bullet_list=True,role='bullet_list')])
    result=solve_style_and_layout(np.full((150,300,3),255,np.uint8),CVAnchorPack(image_size=(300,150)),bp,[],{})
    paragraphs=result['text_nodes'][0].get('paragraphs',[])
    assert any('bullet' in p for p in paragraphs) == bullet


@pytest.mark.parametrize('text',['1. item','2\u3001item','3) item','(1) item','\uff081\uff09item','\u2460item'])
def test_numbered_prefix(text):
    assert _is_numbered_list_item(text)
