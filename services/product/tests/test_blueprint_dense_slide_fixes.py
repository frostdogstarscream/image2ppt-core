from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import pytest
from product.native_synthesis.contracts import CVAnchor, CVAnchorPack, CleanedOCRLine
from product.native_synthesis.perception.ocr_hygiene import is_text_stroke_ghost_anchor
from product.native_synthesis.core.color_lab import rgb_to_lab
from product.native_synthesis.planning.guide_render import _compact_anchor_pack_context
from product.native_synthesis.planning.blueprint_vlm import _ask_blueprint, extract_blueprint, _build_deterministic_fallback_blueprint
from product.native_synthesis.perception.cv_discovery import build_cv_anchor_pack


def line():
    return CleanedOCRLine(id='l1', text='Example', raw_bbox=[20,20,80,16], clean_bbox=[20,20,80,16])


def test_physical_ghost_filter():
    rgb = np.full((100,150,3),255,dtype=np.uint8)
    ink = np.zeros((100,150),bool)
    ink[24:32,25:95:3] = True
    rgb[ink] = 0
    args = ([20,20,80,16], ink, [line()], 'pill_or_banner', 'edge_wall_cc')
    assert is_text_stroke_ghost_anchor(rgb_to_lab(rgb), *args)
    rgb[20:36,20:100] = [0,77,214]
    rgb[ink] = 255
    assert not is_text_stroke_ghost_anchor(rgb_to_lab(rgb), *args)
    assert not is_text_stroke_ghost_anchor(rgb_to_lab(rgb), args[0], ink, [], 'accent_bar', 'edge_wall_cc')


def test_compact_defaults():
    pack = CVAnchorPack(image_size=(150,100), anchors=[CVAnchor(id='c1',source_bbox=[1,2,30,30])], ocr_lines=[line()])
    ctx = _compact_anchor_pack_context(pack)
    assert 'parent_anchor_id' not in ctx['cv_anchors'][0]
    assert 'suspect_icon_ocr' not in ctx['ocr_lines'][0]
    pack.ocr_lines[0].suspect_icon_ocr = True
    pack.anchors[0].cv_grid_group = 'g1'
    ctx = _compact_anchor_pack_context(pack)
    assert ctx['ocr_lines'][0]['suspect_icon_ocr'] is True
    assert ctx['cv_anchors'][0]['cv_grid_group'] == 'g1'


def test_fallback_filters():
    anchors = [
        CVAnchor(id='c1',source_bbox=[20,20,80,16]),
        CVAnchor(id='c2',source_bbox=[20,40,80,10]),
        CVAnchor(id='c3',source_bbox=[20,50,80,30]),
        CVAnchor(id='c4',source_bbox=[20,20,80,16],boundary_de2000=20),
        CVAnchor(id='c5',source_bbox=[20,80,80,2],category_hint='divider_line'),
        CVAnchor(id='v1',source_bbox=[110,20,20,20],category_hint='logo'),
    ]
    bp = _build_deterministic_fallback_blueprint(CVAnchorPack(image_size=(150,100),anchors=anchors,ocr_lines=[line()]),150,100)
    assert {s.anchor_id for s in bp.shapes} == {'c3','c4','c5'}
    assert len(bp.visual_assets) == len(bp.text_blocks) == 1
    assert all(a.anchor_id.startswith('v') for a in bp.visual_assets)
    assert all(a.anchor_id.startswith('c') for a in bp.shapes)


def test_legacy_actor():
    class Actor:
        def ask(self, prompt, context, images, contract):
            return 'ok'
    assert _ask_blueprint(Actor(), '', {}, []) == 'ok'


def test_retry_and_receipt(tmp_path, monkeypatch):
    from product.native_synthesis import blueprint
    prompts = []
    class Actor:
        model = reported_model = 'test'
        last_usage = {}
        def ask(self, prompt, context, images, contract, *, max_tokens=None):
            assert max_tokens == 32768
            prompts.append(prompt)
            raise RuntimeError('Model response incomplete')
    monkeypatch.setattr(blueprint, 'vision_actor', lambda job: Actor())
    path = tmp_path/'source.png'
    Image.new('RGB',(150,100),'white').save(path)
    pack = CVAnchorPack(image_size=(150,100),ocr_lines=[line()])
    _, receipt = extract_blueprint(path, {'lines':[{'id':'l1','text':'Example','bbox':[20,20,80,16]}]}, {}, tmp_path, anchor_pack=pack)
    assert len(prompts) == 2
    assert 'omit ALL null/default/empty fields' in prompts[1]
    assert receipt['status'] == 'FALLBACK_DETERMINISTIC'
    assert 'Model response incomplete' in receipt['error']


def test_doclayout_text_labels(tmp_path):
    regions = [{'label': label,'bbox':[10+i*50,20,40,30]} for i,label in enumerate(
        ['text','paragraph_title','doc_title','header','footer','table','figure','logo'])]
    pack, _ = build_cv_anchor_pack(np.full((150,450,3),255,dtype=np.uint8), {}, cache_dir=tmp_path,
                                  source_sha256='test',layout_data={'regions':regions})
    anchors = [a for a in pack.anchors if a.source_kind == 'doclayout']
    assert len(anchors) == 3
    for anchor in anchors:
        assert anchor.id.startswith('c' if anchor.category_hint == 'chart_or_table' else 'v')
    assert sorted(a.id for a in anchors if a.id.startswith('v')) == ['v001', 'v002']
    assert {a.category_hint for a in anchors} == {'chart_or_table','icon','logo'}


def test_provider_token_body():
    from product.runtime.provider import OpenAICompatReviewer
    from product.native_synthesis.contracts import NativeSlideBlueprint
    actor = object.__new__(OpenAICompatReviewer)
    actor.model = 'test'
    actor.thinking_mode = None
    assert actor._build_body('json', {}, [], NativeSlideBlueprint)['max_tokens'] == 16000
    assert actor._build_body('json', {}, [], NativeSlideBlueprint, max_tokens=32768)['max_tokens'] == 32768


@pytest.mark.parametrize('border', [(184,196,212), (51,51,51)])
def test_bordered_white_dropdown_is_preserved(border):
    rgb = np.full((60,140,3),255,dtype=np.uint8)
    rgb[20:40,20:120] = border
    rgb[22:38,22:118] = 255
    ink = np.zeros(rgb.shape[:2],bool)
    ink[25:35,30:110:3] = True
    rgb[ink] = 0
    ocr = CleanedOCRLine(id='l1',text='Dropdown',raw_bbox=[28,24,84,12],clean_bbox=[28,24,84,12])
    assert not is_text_stroke_ghost_anchor(rgb_to_lab(rgb), [20,20,100,20], ink, [ocr],
                                          'container', 'edge_wall_cc', boundary_de2000=39.94)


@pytest.mark.parametrize('color,dense,height,expected', [
    ((238,243,251), False, 20, False),
    ((0,77,214), True, 20, False),
    ((255,255,255), False, 13, True),
])
def test_pale_and_dense_pills_vs_plain_strokes(color, dense, height, expected):
    rgb = np.full((60,140,3),255,dtype=np.uint8)
    rgb[20:20+height,20:120] = color
    ink = np.zeros(rgb.shape[:2],bool)
    ink[23:20+height-3,25:115:3] = True
    rgb[ink] = 255 if dense else 0
    if dense:
        ink[20:20+height,20:120] = True
        assert ink[20:20+height,20:120].mean() > 0.90
    ocr = CleanedOCRLine(id='l1',text='Label',raw_bbox=[22,22,96,height-4],clean_bbox=[22,22,96,height-4])
    assert is_text_stroke_ghost_anchor(rgb_to_lab(rgb), [20,20,100,height], ink, [ocr],
                                      'pill_or_banner', 'edge_wall_cc') is expected
