"""Regressions for state preservation, OCR content and rendered text ownership."""
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.core.state import clone_measured_state
from product.native_synthesis.style_layout.typography_primitives import _is_locked
from product.native_synthesis.planning.sanitize_rules import _is_valid_ocr_typo_fix
from product.native_synthesis.contracts import NativeSlideBlueprint
from product.native_synthesis.assets.text_fence import claimed_text_fence_mask, icon_fence, fence_rgba
from product.native_synthesis.calibration.text_calibration import propose_text_calibration


def test_clone_preserves_canonical_locks_and_clones_each_record_once():
    state = {'_locked_fields': {'a': {'size_pt'}}, 'locked_fields': {'b': {'bbox'}}, 'extracted_assets': [[1], [2]]}
    cloned = clone_measured_state(state)
    assert cloned['extracted_assets'] == [[1], [2]]
    assert cloned['_locked_fields'] == {'a': {'size_pt'}}
    assert cloned['locked_fields'] is cloned['_locked_fields']
    cloned['extracted_assets'][0].append(3)
    assert state['extracted_assets'] == [[1], [2]]


@pytest.mark.parametrize('field,locked', [('size_pt', 'font_size'), ('font_size', 'size_pt')])
def test_font_lock_aliases(field, locked):
    assert _is_locked({'a': {locked}}, 'a', field)


def test_refinement_keeps_office_locks():
    from product.native_synthesis.one_shot_review import apply_refinement_patch
    from product.native_synthesis.contracts import CropRefinementPatch
    measured = dict(blueprint=NativeSlideBlueprint(), text_nodes=[], shape_styles={}, parent_of={}, _locked_fields={'t': {'size_pt'}})
    updated, _ = apply_refinement_patch(np.full((80, 120, 3), 255, np.uint8), measured, CropRefinementPatch(verdict='PASS'), [], {})
    assert updated['_locked_fields'] == {'t': {'size_pt'}}


def test_fallback_disk_cache_retries_vision(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from product.native_synthesis import blueprint
    from product.native_synthesis.planning import blueprint_vlm
    from product.native_synthesis.contracts import CVAnchorPack, CVAnchor
    source = tmp_path / 'source.png'
    Image.new('RGB', (100, 100), 'white').save(source)
    actor = SimpleNamespace(model='test', reported_model='test', last_usage={})
    monkeypatch.setattr(blueprint, 'vision_actor', lambda job: actor)
    calls = []
    def fail(*args):
        calls.append(True)
        raise RuntimeError('transient')
    monkeypatch.setattr(blueprint_vlm, '_ask_blueprint', fail)
    pack = CVAnchorPack(image_size=(100, 100), anchors=[CVAnchor(id='a', source_bbox=[10, 10, 30, 30], category_hint='container')])
    for _ in range(2):
        _, receipt = blueprint_vlm.extract_blueprint(source, {}, None, tmp_path / 'cache', anchor_pack=pack)
        assert receipt['status'] == 'FALLBACK_DETERMINISTIC'
    assert len(calls) == 4


def test_contrasting_inner_subcard_survives_sanitization():
    from product.native_synthesis.blueprint import sanitize_blueprint
    bp = NativeSlideBlueprint(shapes=[dict(id='banner', role='banner', bbox=[0, 0, 200, 100], fill_color='102030'),
        dict(id='inner', role='subcard', parent_id='banner', bbox=[5, 5, 190, 90], fill_color='FFFFFF')])
    result = sanitize_blueprint(bp, [], (220, 120))
    assert 'inner' in {shape.id for shape in result.shapes}


@pytest.mark.parametrize('raw,new', [('15%', '5%'), ('100万', '00万'), ('2021', '202'), ('Q1', 'Q'), ('105%', '05%'), ('100%', '00%')])
def test_numeric_content_is_never_sanitized_away(raw, new):
    assert not _is_valid_ocr_typo_fix(raw, new)


@pytest.mark.parametrize('text', ['100%', '100万', '105%', '1024', '10.5%'])
def test_ocr_hygiene_preserves_digit_prefix(text):
    from PIL import Image, ImageDraw, ImageFont
    from product.native_synthesis.perception.ocr_hygiene import clean_ocr_lines
    image = Image.new('RGB', (300, 100), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 24)
    draw.text((20, 20), text, font=font, fill=(20, 60, 120))
    left, top, right, bottom = draw.textbbox((20, 20), text, font=font)
    lines, _, _ = clean_ocr_lines(np.asarray(image), [dict(id='t', text=text, score=.99, bbox=[left, top, right-left, bottom-top])])
    assert lines[0].text == text


def test_review_failure_is_visible_in_notes_and_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from product.native_synthesis.review import patch_request
    from product.native_synthesis import one_shot_review
    source = tmp_path / 'source.png'
    source.write_bytes(b'fixture')
    def fail(*args):
        raise RuntimeError('review unavailable')
    monkeypatch.setattr(patch_request, 'has_vision_model', lambda *a, **k: True)
    monkeypatch.setattr(one_shot_review, 'vision_actor', lambda job: SimpleNamespace(ask=fail))
    patch, receipt = patch_request.request_one_shot_patch(source, source,
        dict(blueprint=NativeSlideBlueprint(), text_nodes=[], shape_styles={}), tmp_path / 'cache')
    assert receipt['status'] == 'FAILED' and 'review unavailable' in receipt['error']
    assert patch.notes[0].startswith('crop_review_error:')


@pytest.mark.parametrize('word', ['小程序', '品牌战略', '图谱构建', '目标管理', '日常巡检', '回溯分析'])
def test_photo_icon_overlap_does_not_eat_chinese_word(word):
    from product.native_synthesis.style_layout.text_deoverlap import _strip_glued_cjk_icon_prefixes
    node = dict(id='t', text=word, bbox=[10, 10, 100, 20], font={'size_pt': 12})
    _strip_glued_cjk_icon_prefixes([node], [dict(asset_kind='icon', bbox=[10, 10, 25, 20])], photo_boxes=[[0, 0, 200, 200]])
    assert node['text'] == word


def test_720p_body_is_not_intrinsic():
    from product.native_synthesis.perception.ocr_hygiene import _detect_intrinsic_hint
    lab = np.full((720, 1280, 3), 80., dtype=np.float32)
    lab[95:98, 95:205, 0] = 60
    assert not _detect_intrinsic_hint(lab, [100, 100, 100, 14], '日常巡检')


def test_dropped_child_asset_releases_suppressed_parent(tmp_path, monkeypatch):
    from PIL import Image
    from product.native_synthesis.assets import extractor
    from product.native_synthesis import svg_vectorizer
    monkeypatch.setattr(svg_vectorizer, 'try_vectorize_assets', lambda *a, **k: {})
    def fallback(**kwargs):
        owner = kwargs['va'].id
        kwargs['suppressed_shape_ids'].append('badge')
        kwargs['shape_suppression_owner']['badge'] = owner
        rgba = np.zeros((20, 20, 4), np.uint8)
        rgba[5:7, 5:7] = [0, 50, 180, 255]
        Image.fromarray(rgba).save(kwargs['png_path'])
        kwargs['extracted_assets'].append(dict(id=owner, asset_kind='icon', bbox=[20, 20, 20, 20], path=kwargs['rel_asset_path']))
    monkeypatch.setattr(extractor, '_extract_asset_pixels', fallback)
    plan = NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', bbox=[15, 15, 30, 30])],
        visual_assets=[dict(id='child', asset_kind='icon', parent_id='badge', bbox=[20, 20, 20, 20])])
    _, meta = extractor.extract_visual_assets(np.full((100, 100, 3), 255, np.uint8), plan, {}, {}, [], tmp_path, use_matting=False)
    assert 'badge' not in meta['suppressed_shape_ids']


def test_multiline_height_uses_points_to_pixels():
    from product.native_synthesis.style_layout.text_deoverlap import _deoverlap_sibling_texts
    upper = dict(id='a', text='one\ntwo', bbox=[10, 10, 100, 90], font={'size_pt': 18}, line_spacing_pt=26)
    lower = dict(id='b', text='next', bbox=[10, 60, 100, 20], font={'size_pt': 12})
    _deoverlap_sibling_texts([upper, lower], (300, 300))
    assert upper['bbox'][3] >= 26 * (96 / 72) * 2 + 3


def test_claimed_text_fence_removes_same_color_text_from_icon():
    bp = NativeSlideBlueprint(text_blocks=[dict(id='t', text='进入受限空间', bbox=[146, 141, 110, 20])])
    mask = np.zeros((220, 300), bool)
    mask[143:158, 148:250:3] = True
    fence = claimed_text_fence_mask(220, 300, bp, {}, None, {'t': mask}, [])
    fence = icon_fence(fence, [115, 141, 23, 18])
    from product.native_synthesis.assets.widget_solid_core import _expand_asset_bbox_outward_cc
    from product.native_synthesis.cv_anchors import rgb_to_lab
    source = np.full((220, 300, 3), 255, np.uint8)
    source[141:159, 115:138] = [0, 80, 200]
    source[mask] = [0, 80, 200]
    expanded = _expand_asset_bbox_outward_cc(source, rgb_to_lab(source), [115, 141, 23, 18], asset_kind='icon', text_excl=fence)
    assert expanded[0] + expanded[2] < 146
    rgba = np.zeros((23, 145, 4), np.uint8)
    rgba[2:20, 4:27] = [0, 80, 200, 255]
    rgba[..., 3][mask[139:162, 111:256]] = 255
    result, box = fence_rgba(rgba, [111, 139, 145, 23], fence)
    assert box == [115, 141, 23, 18]
    assert np.all(result[..., 3] == 255)


def test_multiline_wrap_recovery_updates_paragraphs_and_verifies(monkeypatch):
    from product.native_synthesis.calibration import office_loop
    image = np.full((200, 300, 3), 255, np.uint8)
    node = dict(id='t', type='text', text='1.作业前检测\n2.持续通风\n3.配备呼吸器',
                bbox=[10, 10, 150, 60], source_text_bbox=[10, 10, 150, 60],
                font={'size_pt': 18}, paragraphs=[{'font': {'size_pt': 18}, 'line_spacing_pt': 24}], color='000000')
    before = {'t': [[10, 10 + i * 15, 140, 14] for i in range(5)]}
    after = {'t': [[10, 10 + i * 18, 140, 14] for i in range(3)]}
    lower = {**deepcopy(node), 'id': 'lower', 'text': '下一行', 'bbox': [10, 75, 150, 20], 'source_text_bbox': [10, 75, 150, 20]}
    before['lower'] = after['lower'] = [[10, 75, 140, 14]]
    ir = {'nodes': [node, lower]}
    proposals = propose_text_calibration(image, image, ir, before)
    changes = {'t': proposals['t']}
    assert changes['t']['font']['size_pt'] < 18
    assert changes['t']['paragraphs'][0]['font']['size_pt'] == changes['t']['font']['size_pt']
    monkeypatch.setattr(office_loop, '_office_card_overflows', lambda *args: {})
    monkeypatch.setattr(office_loop, '_native_layout_conflicts', lambda *args: {'severe_card_overflow_names': [], 'text_on_text_overlap_pairs': []})
    assert not office_loop._verify_calibrated_text({'ir': ir, 'measured': {}, 'source_rgb': image}, image, image, changes, before, after)
