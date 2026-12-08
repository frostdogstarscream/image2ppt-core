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
        from product.model_gateway import PreSendTransportError
        raise PreSendTransportError('transient')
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
        from product.model_gateway import PreSendTransportError
        raise PreSendTransportError('review unavailable')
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


@pytest.mark.parametrize('box', [[-30, 10, 20, 20], [10, -30, 20, 20], [120, 10, 20, 20]])
@pytest.mark.parametrize('with_mask', [False, True])
def test_off_canvas_fence_does_not_touch_canvas(box, with_mask):
    bp = NativeSlideBlueprint(text_blocks=[dict(id='t', bbox=box)])
    masks = {'t': np.ones((100, 100), bool)} if with_mask else {}
    assert not claimed_text_fence_mask(100, 100, bp, {}, None, masks, []).any()
    original = np.ones((100, 100), bool)
    assert np.array_equal(icon_fence(original, box), original)


def test_partial_negative_fence_and_rgba_clip_without_shifting():
    bp = NativeSlideBlueprint(text_blocks=[dict(id='t', bbox=[-10, 10, 20, 20])])
    fence = claimed_text_fence_mask(100, 100, bp, {}, None, {}, [])
    assert fence[:, :10].any() and not fence[:, 10:].any()
    assert fence[11, 0]
    rgba = np.full((20, 20, 4), 255, np.uint8)
    result, box = fence_rgba(rgba, [-10, 10, 20, 20], np.ones((100, 100), bool))
    assert box == [-10, 10, 10, 20] and result.shape == (20, 10, 4)
    with pytest.raises(ValueError, match='dimensions'):
        fence_rgba(rgba, [0, 0, 10, 10], fence)


@pytest.mark.parametrize('multiline_peer', [False, True])
def test_office_loop_keeps_recovery_and_nested_run_sizes(tmp_path, monkeypatch, multiline_peer):
    import json
    from PIL import Image
    from product.native_synthesis import pipeline
    from product.materialize import digest
    node = dict(id='t', type='text', text='a\nb\nc', bbox=[10, 10, 150, 60],
                source_text_bbox=[10, 10, 150, 60], font={'size_pt': 18}, color='000000',
                runs=[{'text': 'a', 'font': {'size_pt': 12, 'bold': True}}],
                paragraphs=[{'text': 'a', 'font': {'size_pt': 18}, 'runs': [{'text': 'a', 'font': {'size_pt': 18, 'color': '123456'}}]}])
    peer = dict(id='p', type='text', text='x\ny' if multiline_peer else 'x', bbox=[180, 10, 80, 60],
                source_text_bbox=[180, 10, 80, 60], font={'size_pt': 18}, color='000000')
    ir = {'nodes': [node, peer]}
    path = tmp_path / 'base.json'
    path.write_text(json.dumps(ir))
    source = np.full((140, 300, 3), 255, np.uint8)
    pages = [dict(ir=ir, ir_path=path, source_rgb=source, image_size=(300, 140), work_dir=tmp_path,
                  measured={'font_peer_groups': [['t', 'p']]})]
    def compile_(paths, directory):
        directory.mkdir()
        pptx = directory / 'test.pptx'
        pptx.write_text(paths[0].read_text())
        return {'pptx': pptx, 'previews': []}
    def render_(pptx, paths, directory, *args):
        directory.mkdir()
        current = json.loads(paths[0].read_text())['nodes'][0]
        reduced = current['font']['size_pt'] < 18
        if reduced:
            size = current['font']['size_pt']
            assert current['runs'][0]['font'] == {'size_pt': np.floor(12 * size / 18 * 2) / 2, 'bold': True}
            assert current['paragraphs'][0]['runs'][0]['font'] == {'size_pt': size, 'color': '123456'}
            import importlib.util
            import xml.etree.ElementTree as ET
            spec = importlib.util.spec_from_file_location('m1_pptx_xml', Path(__file__).resolve().parents[3] / 'scripts/pptx_xml.py')
            xml = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(xml)
            compiled_node = deepcopy(current)
            for para in compiled_node['paragraphs']:
                para['color'] = current['color']
                for span in [para, *para.get('runs', [])]:
                    span['font'].update(latin='Arial', ea='Arial')
            shape = ET.Element(xml.q('p:sp'))
            ET.SubElement(shape, xml.q('p:txBody'))
            xml._replace_paragraphs(shape, compiled_node, {'canvas': {'source_px': [300, 140], 'target_px': [300, 140]}})
            assert [int(run.get('sz')) for run in shape.findall('.//a:rPr', xml.NS)] == [round(size * 100)]
        picture = directory / 'page-01-before.png'
        Image.new('RGB', (300, 140), (254 if reduced else 250,) * 3).save(picture)
        rows = [dict(left=10, top=10+i*15, right=150, bottom=24+i*15) for i in range(3 if reduced else 5)]
        objects = {'t': {'lines': rows}, 'p': {'lines': [dict(left=180, top=10+i*15, right=240, bottom=24+i*15) for i in range(2 if multiline_peer else 1)]}}
        (directory / 'page-01-text.json').write_text(json.dumps(dict(pptx_sha256=digest(pptx), png_sha256=digest(picture), slide=1, source_px=[300, 140], objects=objects)))
        return [picture], 'office_com'
    monkeypatch.setattr(pipeline, 'compile_slide_irs', compile_)
    monkeypatch.setattr(pipeline, '_render_deck_with_provenance', render_)
    monkeypatch.setattr('product.native_synthesis.table_calibration.propose_table_calibration', lambda *a, **k: {})
    monkeypatch.setattr('product.scorecard.fidelity', lambda src, img: dict(mae_rgb=float(255-img.mean()), ssim=.99, delta_e2000_p95=1))
    package = compile_([path], tmp_path / 'baseline')
    images, backend = render_(package['pptx'], [path], tmp_path / 'baseline_render')
    pipeline._calibrate_office_text(pages, package, images, backend, tmp_path, max_office_renders=1)
    assert pages[0]['ir']['nodes'][0]['font']['size_pt'] < 18
    assert pages[0]['ir']['nodes'][1]['font']['size_pt'] == 18


@pytest.mark.parametrize('format_kind', ['plain', 'paragraphs', 'runs'])
@pytest.mark.parametrize('scenario', ['wrap', 'collision', 'wrap_collision'])
def test_recovery_candidates_pass_real_slideir_validator(format_kind, scenario):
    import json
    import subprocess
    from product.native_synthesis.calibration.text_calibration import lock_office_peer_sizes
    font = dict(latin='Arial', ea='Arial', size_pt=18)
    text = 'one two three' if format_kind == 'runs' else 'one\ntwo\nthree'
    node = dict(id='t', type='text', text=text, font=deepcopy(font), color='000000', bold=False,
                bbox=[10, 10, 150, 60], source_text_bbox=[10, 10, 150, 60], z=1, evidence_ids=['e1'])
    if format_kind == 'paragraphs':
        node['paragraphs'] = [dict(text=line, font=deepcopy(font), color='000000', bold=False,
            line_spacing_pt=24, space_after_pt=12,
            runs=[dict(text=line, font=deepcopy(font), color='123456', bold=True)]) for line in text.splitlines()]
    elif format_kind == 'runs':
        node['runs'] = [dict(text=text, color='123456', bold=True)]
    peer = dict(id='peer', type='text', text='lower', font=deepcopy(font), color='000000', z=2,
                bbox=[10, 75, 150, 20], source_text_bbox=[10, 75, 150, 20], evidence_ids=['e2'])
    ir = dict(schema_version='0.1', canvas=dict(source_px=[300, 200], target_px=[300, 200]),
        background=dict(color='FFFFFF'), review_status='needs_review', review_notes=[], assets=[], groups=[],
        unresolved_evidence_ids=[], nodes=[node, peer], evidence=[dict(id='e1', kind='text', bbox=node['bbox'], text=text),
        dict(id='e2', kind='text', bbox=peer['bbox'], text='lower')])
    def validate(candidate):
        result = subprocess.run(['node', '--input-type=module', '-e',
            "import fs from 'node:fs'; import {validateIR} from './scripts/ir.mjs'; validateIR(JSON.parse(fs.readFileSync(0,'utf8'))); console.log('VALID');"],
            input=json.dumps(candidate), text=True, capture_output=True, cwd=Path(__file__).resolve().parents[3], timeout=30)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == 'VALID'
    validate(ir)
    expected = len(text.splitlines())
    count = expected + 2 if 'wrap' in scenario else expected
    rows = [[10, (70 if count == 1 else 10 + i * 60 / (count-1)) if 'collision' in scenario else 10 + i*10, 140, 14] for i in range(count)]
    image = np.full((200, 300, 3), 255, np.uint8)
    proposals = propose_text_calibration(image, image, ir, {'t': rows, 'peer': [[10, 75, 140, 14]]})
    assert proposals['t']['font']['size_pt'] < 18
    candidate = {**ir, 'nodes': [proposals.get(n['id'], n) for n in ir['nodes']]}
    validate(candidate)  # Even before normalization, proposal dictionaries contain only protocol keys.
    lock_office_peer_sizes(proposals, ir, [['t', 'peer']], {})
    validate(candidate)
    assert 'space_after_pt' not in proposals['t']
    if format_kind == 'paragraphs' and 'collision' in scenario:
        assert all(p['space_after_pt'] < 12 for p in proposals['t']['paragraphs'])


@pytest.mark.parametrize('old,requested,expected', [(18, 16.92, 16.5), (12, 8.67, 8.5), (24, 17.33, 17), (6, 5.9, 5.5), (5.5, 4, 5.5), (6.2, 6.1, 5.5)])
def test_recovery_font_grid_is_monotonic(old, requested, expected):
    from product.native_synthesis.calibration.overflow_recovery import _reduced_font_size
    assert _reduced_font_size(old, requested) == expected
    assert expected * 2 == int(expected * 2)
    assert old < 6 or old - expected >= .5


def test_recovered_candidates_compile_to_real_pptx(tmp_path):
    import json
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET
    from PIL import Image
    from product.materialize import digest
    from product.native_synthesis.emit.compiler_bridge import compile_slide_irs
    from product.native_synthesis.calibration.text_calibration import lock_office_peer_sizes
    source = tmp_path / 'source.png'
    Image.new('RGB', (300, 200), 'white').save(source)
    paths, expected_sizes = [], []
    for kind in ('plain', 'paragraphs', 'runs'):
        font = dict(latin='Arial', ea='Arial', size_pt=18)
        text = 'one two three' if kind == 'runs' else 'one\ntwo\nthree'
        node = dict(id='t', type='text', text=text, font=deepcopy(font), color='000000', bold=False,
                    bbox=[10, 10, 150, 60], source_text_bbox=[10, 10, 150, 60], z=1, evidence_ids=['e1'])
        if kind == 'paragraphs':
            node['paragraphs'] = [dict(text=line, font=deepcopy(font), color='000000', bold=False,
                line_spacing_pt=24, space_after_pt=12,
                runs=[dict(text=line, font={**font, 'size_pt': size}, color='123456', bold=True)])
                for line, size in zip(text.splitlines(), (18, 12, 24))]
        elif kind == 'runs':
            node['runs'] = [dict(text=text, color='123456', bold=True)]
        peer = dict(id='p', type='text', text='lower', font=deepcopy(font), color='000000', z=2,
                    bbox=[10, 75, 150, 20], source_text_bbox=[10, 75, 150, 20], evidence_ids=['e2'])
        ir = dict(schema_version='0.1', canvas=dict(source_px=[300, 200], target_px=[300, 200]),
            background=dict(color='FFFFFF'), review_status='source_checked', review_notes=['Synthetic compiler regression'],
            source_image='source.png', source_sha256=digest(source), assets=[], groups=[], nodes=[node, peer],
            evidence=[dict(id='e1', kind='text', bbox=node['bbox'], text=text), dict(id='e2', kind='text', bbox=peer['bbox'], text='lower')])
        image = np.asarray(Image.open(source).convert('RGB'))
        proposals = propose_text_calibration(image, image, ir, {'t': [[10, 10+i*15, 140, 14] for i in range(5)], 'p': [[10, 75, 140, 14]]})
        lock_office_peer_sizes(proposals, ir, [['t', 'p']], {})
        ir['nodes'] = [proposals.get(n['id'], n) for n in ir['nodes']]
        assert ir['nodes'][0]['font']['size_pt'] < 18
        if kind == 'paragraphs':
            expected_sizes = [round(p['runs'][0]['font']['size_pt'] * 100) for p in ir['nodes'][0]['paragraphs']]
            assert expected_sizes == [1250, 800, 1650]
        path = tmp_path / f'{kind}.json'
        path.write_text(json.dumps(ir), encoding='utf-8')
        paths.append(path)
    result = compile_slide_irs(paths, tmp_path / 'compiled', max_attempts=1)
    assert result['pptx'].name == 'result.pptx' and result['pptx'].stat().st_size > 0
    assert len(result['previews']) == 3 and all(path.is_file() for path in result['previews'])
    ns = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
    with ZipFile(result['pptx']) as archive:
        assert archive.testzip() is None
        rich_slide = ET.fromstring(archive.read('ppt/slides/slide2.xml'))
        emitted = [int(run.get('sz')) for run in rich_slide.findall('.//a:rPr', ns) if run.get('sz')]
        assert all(size in emitted for size in expected_sizes)
        for index in range(1, 4):
            slide = ET.fromstring(archive.read(f'ppt/slides/slide{index}.xml'))
            assert all(int(element.get('sz')) % 50 == 0 for element in slide.iter() if element.get('sz'))
