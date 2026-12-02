from product.native_synthesis.blueprint import _correct_domain_ocr
import hashlib
import zipfile
import numpy as np
import cv2
from PIL import Image
from product.native_synthesis import style_measure as sm
from product.native_synthesis.contracts import NativeSlideBlueprint
from product.native_synthesis.cv_anchors import rgb_to_lab
from product.native_synthesis.synthesizer import synthesize_slide_ir
from product.native_synthesis.compiler_bridge import compile_slide_irs


def node(ident, text, box, size):
    return dict(id=ident, text=text, bbox=box, font=dict(latin='Arial', ea='Arial', size_pt=size), color='003580', bold=False, align='left')


def test_phantom_and_real_card():
    source = np.full((240, 420, 3), 230, np.uint8)
    source[..., 0] = (150 + 70*np.sin(np.arange(420)/45)).astype(np.uint8)
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='card', role='card', bbox=[30, 30, 360, 180])])
    measured = dict(blueprint=plan, text_nodes=[node('title', 'Title', [70, 65, 220, 75], 40)])
    sm._guard_display_backings(measured, source)
    assert measured['suppressed_shape_ids'] == ['card']
    plan.shapes = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[30, 30, 360, 180])]).shapes
    measured['suppressed_shape_ids'] = []
    source[30:210, 30:390] = 245
    cv2.rectangle(source, (30, 30), (389, 209), (20, 40, 80), 4)
    sm._guard_display_backings(measured, source)
    assert len(plan.shapes) == 1


def test_partial_hero_card_removed():
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='card', role='card', bbox=[30, 150, 300, 120])], visual_assets=[dict(id='hero', asset_kind='hero_cutout', bbox=[30, 20, 300, 250])])
    measured = dict(blueprint=plan, text_nodes=[])
    sm._guard_display_backings(measured, np.full((300, 400, 3), 220, np.uint8))
    assert measured['suppressed_shape_ids'] == ['card']


def test_kpi_lock():
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[0, 0, 300, 200]), dict(id='b', role='card', bbox=[320, 0, 300, 200])])
    measured = dict(blueprint=plan, text_nodes=[node('a1', '3000+', [20, 20, 70, 60], 15), node('b1', '82%', [340, 20, 160, 60], 48)])
    sm._lock_sibling_kpis(measured, (640, 240))
    assert measured['text_nodes'][0]['font']['size_pt'] >= .92*31.5
    assert measured['text_nodes'][0]['bbox'][2] > 70


def test_color_runs_compile(tmp_path):
    source = np.full((120, 240, 3), 255, np.uint8)
    for index, color in enumerate([(0, 53, 128), (242, 101, 0)]):
        source[20:50, 20+index*40:48+index*40] = color
    crop = source[15:55, 15:95]
    runs = sm._detect_line_multicolor_runs(crop, rgb_to_lab(crop), rgb_to_lab([255, 255, 255]), 'AB', '003580', False)
    assert runs and len(runs) == 2
    text = node('label', 'AB', [15, 15, 80, 40], 24)
    text['paragraph_runs'] = runs
    plan = NativeSlideBlueprint(text_blocks=[dict(id='label', explicit_text='AB', bbox=text['bbox'])])
    measured = dict(blueprint=plan, text_nodes=[text], shape_styles={}, parent_of={}, host_of={})
    path = tmp_path/'source.png'
    Image.fromarray(source).save(path)
    ir, ir_path = synthesize_slide_ir(path, hashlib.sha256(path.read_bytes()).hexdigest(), (240, 120), (240, 120), measured, {'color': 'FFFFFF'}, out_dir=tmp_path/'ir')
    result = next(n for n in ir['nodes'] if n['id'] == 'label')
    assert 'runs' not in result and len(result['paragraphs'][0]['runs']) == 2
    compiled = compile_slide_irs([ir_path], tmp_path/'compiled')
    with zipfile.ZipFile(tmp_path/'compiled'/'result.pptx') as archive:
        xml = archive.read('ppt/slides/slide1.xml').decode()
        assert '003580' in xml and 'F26500' in xml


def test_domain_ocr_correction():
    assert _correct_domain_ocr("2026年5—9月累计A1质检") == "2026年5—9月累计AI质检"
    assert _correct_domain_ocr("全量A1") == "全量AI"
    assert _correct_domain_ocr("XA1质检 A123 A1") == "XA1质检 A123 A1"
