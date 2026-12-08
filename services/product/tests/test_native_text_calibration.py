from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.text_calibration import propose_text_calibration
from product.native_synthesis.text_spacing import propose_text_spacing


def test_zero_motion_and_ornament_guard_never_propose_frame_trim(monkeypatch):
    from product.native_synthesis import text_calibration
    source = np.full((150, 320, 3), 255, np.uint8)
    node = dict(id='caption', type='text', text='Caption', bbox=[19, 29, 272, 76],
        source_text_bbox=[105, 50, 100, 28], align='center', vertical_anchor='middle',
        color='000000', font={'size_pt': 20})
    ir = dict(nodes=[dict(id='host', type='shape', bbox=[20, 30, 270, 74]), node],
        groups=[dict(id='group', member_ids=['host', 'caption'])])
    for dx in (0, 3):
        monkeypatch.setattr(text_calibration, '_match_line', lambda *a: (1, dx, 0))
        assert propose_text_calibration(source, source, ir, {'caption': [[105, 50, 100, 28]]}) == {}


def test_b03_parent_bottom_after_sibling_push():
    from product.native_synthesis.style_measure import _deoverlap_sibling_texts
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from product.native_synthesis.regional_gate import _native_layout_conflicts
    plan = NativeSlideBlueprint(shapes=[dict(id='host', role='subcard', bbox=[297, 832, 1565, 74])],
        text_blocks=[dict(id='caption', parent_id='host', bbox=[698, 855, 624, 28])])
    upper = dict(id='upper', text='Upper', bbox=[303, 803, 1553, 43.52], font={'size_pt': 28})
    caption = dict(id='caption', type='text', text='Caption', bbox=[303, 833, 1553, 72],
        source_text_bbox=[698, 855, 624, 28], vertical_anchor='middle', font={'size_pt': 20})
    nodes = [upper, caption]
    _deoverlap_sibling_texts(nodes, (1920, 1080), bp=plan, parent_of={'caption': 'host'}, locked_fields={'upper': {'bbox'}})
    assert caption['bbox'][1] == 849.52 and sum(caption['bbox'][1::2]) <= 905
    measured = dict(blueprint=plan, text_nodes=[caption], parent_of={'caption': 'host'})
    assert not _native_layout_conflicts(measured, {'nodes': [caption]}, None)['severe_card_overflow_names']
    external = deepcopy(caption)
    external['bbox'] = [303, 920, 1553, 72]
    upper['bbox'] = [303, 890, 1553, 43.52]
    _deoverlap_sibling_texts([upper, external], (1920, 1080), bp=plan, parent_of={'caption': 'host'}, locked_fields={'upper': {'bbox'}})
    assert external['bbox'][1] > 920 and external['bbox'][3] == 72


def test_middle_calibration_trims_frame_and_stateless_guard(monkeypatch):
    from product.native_synthesis import text_calibration, pipeline
    from product.native_synthesis.contracts import NativeSlideBlueprint
    node = dict(id='caption', type='text', text='Caption', bbox=[30, 31, 250, 72],
        source_text_bbox=[90, 50, 100, 28], vertical_anchor='middle', color='000000', font={'size_pt': 20})
    host = dict(id='host', type='shape', bbox=[20, 30, 270, 74])
    ir = dict(nodes=[host, node], groups=[dict(id='group', member_ids=['host', 'caption'])])
    source = np.full((150, 320, 3), 255, np.uint8)
    monkeypatch.setattr(text_calibration, '_match_line', lambda *a: (1, 0, 16))
    lines = {'caption': [[90, 66, 100, 28]]}
    updated = propose_text_calibration(source, source, ir, lines)['caption']
    assert updated['bbox'][1] + updated['bbox'][3] <= 104
    assert abs(updated['bbox'][1] + updated['bbox'][3] / 2 - 83) <= .01
    plan = NativeSlideBlueprint(shapes=[dict(id='host', role='subcard', bbox=host['bbox'])],
        text_blocks=[dict(id='caption', parent_id='host', bbox=node['source_text_bbox'])])
    measured = dict(blueprint=plan, text_nodes=[node], parent_of={'caption': 'host'})
    bad = {**node, 'bbox': [30, 47, 250, 72]}
    page = dict(ir=ir, measured=measured, source_rgb=source)
    rejected = pipeline._verify_calibrated_text(page, np.zeros_like(source), source, {'caption': bad}, lines, lines)
    assert 'caption' in rejected


def test_calibration_checks_png_alpha_when_text_moves_into_an_image(tmp_path):
    from product.native_synthesis import pipeline
    from product.native_synthesis.contracts import NativeSlideBlueprint

    source = np.full((60, 80, 3), 255, dtype=np.uint8)
    caption = dict(id='caption', type='text', text='Caption', bbox=[10, 10, 20, 10],
                   source_text_bbox=[10, 10, 25, 10], font={'size_pt': 10})
    image = dict(id='photo', type='image', asset_id='photo-asset', bbox=[30, 10, 20, 10])
    page = dict(
        ir=dict(nodes=[caption, image], assets=[dict(id='photo-asset', path='photo.png')]),
        measured=dict(blueprint=NativeSlideBlueprint(), text_nodes=[caption], parent_of={}),
        source_rgb=source, work_dir=tmp_path,
    )
    moved = {**caption, 'bbox': [15, 10, 20, 10]}
    before = {'caption': [[10, 10, 20, 10]]}
    after = {'caption': [[15, 10, 20, 10]]}
    for alpha, expected in ((0, set()), (255, {'caption'})):
        Image.new('RGBA', (20, 10), (40, 60, 80, alpha)).save(tmp_path / 'photo.png')
        rejected = pipeline._verify_calibrated_text(
            page, np.zeros_like(source), source, {'caption': moved}, before, after,
        )
        assert rejected == expected


def test_single_line_height_and_advance_are_fitted_separately_only_for_owned_real_text():
    text = 'LABEL'
    original = np.full((90, 145, 3), 255, np.uint8)
    current = original.copy()
    for i in range(len(text)):
        original[25:37, 24+i*12:30+i*12] = 32
        current[24:37, 24+i*11:30+i*11] = 32
    node = {'id': 'label', 'type': 'text', 'text': text, 'bbox': [20,15,95,36], 'source_text_bbox': [23,23,58,17],
            'color':'202020','font':{'size_pt':12},'evidence_ids':['abc']}
    ir = {'canvas':{'source_px':[145,90]}, 'evidence':[{'id':'abc','kind':'text','text':text}], 'nodes':[node]}
    rows = {'label': [[24,20,52,21]]}
    updated = propose_text_spacing(original,current,ir,rows)['label']
    assert updated['character_spacing_pt'] > 0 and updated['font']['size_pt'] < node['font']['size_pt']
    assert updated['text'] == text and 'character_spacing_pt' not in node
    assert propose_text_spacing(original,current,ir,{}) == {}
    ir['evidence'][0]['text'] = 'someone else'
    assert propose_text_spacing(original,current,ir,rows) == {}


def picture(rows, size=28):
    canvas = Image.new('RGB', (1920, 1080), 'white')
    draw = ImageDraw.Draw(canvas)
    face = ImageFont.load_default(size=size)
    for x, y, text in rows:
        draw.text((x, y), text, font=face, fill='black', anchor='lt')
    return np.asarray(canvas)


def test_registration_moves_real_ink_without_touching_source_ir_or_text_edit_width():
    text = 'Native text ABC'
    original = picture([(62, 43, text)])
    current = picture([(67, 48, text)])
    node = {
        'type': 'text',
        'id': 'title',
        'text': text,
        'source_text_bbox': [60, 40, 220, 32],
        'font': {'ea': 'test', 'size_pt': 21.0},
        'color': '000000',
        'bbox': [55, 32, 240, 52],
        'vertical_anchor': 'top',
        'align': 'left',
    }
    ir = {'nodes': [node]}
    saved = deepcopy(ir)
    lines = {'objects': {'title': {'lines': [{'left': 66, 'top': 44, 'right': 270, 'bottom': 75}]}}}
    updates = propose_text_calibration(original, current, ir, lines)
    out = updates['title']
    assert out['text'] == text and out['font'] == node['font']
    assert out['bbox'] == [50, 27, 240, 52]
    assert ir == saved and out is not node
    assert propose_text_calibration(original, original, ir, lines) == {}


def test_multiple_rows_move_together_and_preserve_paragraphs_and_font_size():
    labels = ['Sample report', 'Another label']
    source = picture([(64, 38, labels[0]), (64, 104, labels[1])])
    current = picture([(70, 42, labels[0]), (70, 108, labels[1])])
    node = {
        'type': 'text',
        'id': 'body',
        'text': '\n'.join(labels),
        'source_text_bbox': [58, 33, 205, 102],
        'font': {'size_pt': 21},
        'color': '000000',
        'bbox': [60, 30, 240, 112],
        'paragraphs': [{'text': t, 'font': {'size_pt': 21}, 'line_spacing_pt': 48} for t in labels],
    }
    ir = {'nodes': [node]}
    rowboxes = {'body': [(69, 39, 185, 32), (69, 105, 195, 32)]}
    out = propose_text_calibration(source, current, ir, rowboxes)['body']
    assert out['bbox'] == [54, 26, 240, 112]
    assert out['paragraphs'] == node['paragraphs'] and out['font'] == node['font']
    assert not propose_text_calibration(source, current, ir, {'body': rowboxes['body'][:1]})


def test_single_line_can_shrink_on_observed_glyph_evidence_without_losing_editable_space():
    text = 'Available capacity'
    source = picture([(51, 51, text)], size=28)
    current = picture([(51, 51, text)], size=34)
    node = {
        'type': 'text',
        'id': 'caption',
        'text': text,
        'source_text_bbox': [49, 49, 250, 33],
        'font': {'size_pt': 25.5, 'ea': 'Known'},
        'bbox': [51, 51, 320, 52],
        'color': '000000',
        'align': 'left',
        'vertical_anchor': 'top',
    }
    row = {'caption': [(51, 51, 300, 44)]}
    proposal = propose_text_calibration(source, current, {'nodes': [node]}, row)['caption']
    assert 0.80 < proposal['font']['size_pt'] / node['font']['size_pt'] < 0.95
    assert proposal['font']['ea'] == 'Known' and proposal['bbox'][2:] == [320, 52]
    assert not propose_text_calibration(np.full_like(source, 255), current, {'nodes': [node]}, row)


def test_paragraph_position_evidence_requires_agreement_from_every_visible_row(monkeypatch):
    from product.native_synthesis import text_calibration

    labels = ['Available capacity', 'Monthly total', 'Revenue forecast']
    positions = [32, 78, 124]
    source = picture([(60, y, text) for y, text in zip(positions, labels)])
    rendered = picture([(62, y + 9, text) for y, text in zip(positions, labels)])
    node = {'type': 'text', 'text': '\n'.join(labels), 'id': 'body', 'font': {'size_pt': 21},
            'bbox': [60, 25, 280, 145], 'source_text_bbox': [56, 26, 275, 130], 'color': '000000'}
    rows = {'body': [[58, y + 5, 270, 32] for y in positions]}
    monkeypatch.setattr(text_calibration, '_match_line', lambda *args: None)
    proposal = propose_text_calibration(source, rendered, {'nodes': [node]}, rows)['body']
    assert proposal['bbox'] == [58, 16, 280, 145]
    inconsistent = picture([(62, y + (1 if i == 2 else 9), text)
                            for i, (y, text) in enumerate(zip(positions, labels))])
    assert not propose_text_calibration(source, inconsistent, {'nodes': [node]}, rows)


def test_whole_deck_calibration_keeps_page_versions_and_exact_receipts(tmp_path, monkeypatch):
    import json
    import pytest
    from PIL import Image
    from product.native_synthesis import pipeline
    from product.materialize import digest

    # Page A needs font then spacing. B and C prefer spacing with a font fallback.
    def run(case, budget=None):
        root = tmp_path / case
        root.mkdir()
        pages = []

        def write_ir(i, node):
            directory = root / str(i)
            directory.mkdir()
            ir = {'nodes': [node]}
            path = directory / 'base.json'
            path.write_text(json.dumps(ir))
            pages.append(
                dict(
                    work_dir=directory,
                    source_rgb=np.full((32, 50, 3), i, np.uint8),
                    image_size=(50, 32),
                    ir=ir,
                    ir_path=path,
                    measured={},
                )
            )

        for i, key in enumerate(('A', 'B', 'C')):
            write_ir(i, dict(id=key, type='text', text=key, bbox=[0, 0, 15, 10], version='base'))

        if case == 'center':
            from product.native_synthesis.contracts import NativeSlideBlueprint
            node = pages[0]['ir']['nodes'][0]
            pages[0]['measured'] = dict(
                blueprint=NativeSlideBlueprint(shapes=[dict(id='host', role='circle_badge', bbox=[0,0,15,10])],
                    text_blocks=[dict(id='A', parent_id='host', bbox=node['bbox'])]),
                text_nodes=[{**node, 'align':'center', 'vertical_anchor':'middle'}], font_peer_groups=[])

        def compile_(paths, directory):
            directory.mkdir()
            package = directory / 'result.pptx'
            package.write_text(json.dumps([json.loads(p.read_text()) for p in paths]) + directory.name)
            return {'pptx': package, 'previews': []}

        def render_(pptx, paths, directory, *args):
            directory.mkdir()
            pictures = []
            assert len(paths) == 3
            for i, path in enumerate(paths, 1):
                node = json.loads(path.read_text())['nodes'][0]
                value = {'base': 70, 'font': 40, 'spacing': 20}[node['version']]
                pic = directory / f'page-{i:02d}-before.png'
                Image.new('RGB', (50, 32), (value,) * 3).save(pic)
                receipt = {
                    'pptx_sha256': digest(pptx),
                    'png_sha256': digest(pic),
                    'slide': i,
                    'source_px': [50, 32],
                    'objects': {node['id']: {'lines': [dict(left=value / 10, top=2, right=20, bottom=8)]}},
                }
                (directory / f'page-{i:02d}-text.json').write_text(json.dumps(receipt))
                pictures.append(pic)
            return pictures, 'office_com'

        def font(src, image, ir, lines):
            n = ir['nodes'][0]
            if case == 'zero':
                return {}
            return {n['id']: {**n, 'version': 'font', 'bbox': [10 if n['id'] == 'A' else 0, 0, 15, 10]}}

        def spacing(src, image, ir, lines):
            n = ir['nodes'][0]
            k = n['id']
            assert case != 'default', 'default calibration must never call the spacing fitter'
            if case in ('zero', 'one', 'aa', 'ssim', 'de95', 'over_worse'):
                return {}
            if k == 'A' and n['version'] == 'font':
                assert lines[k][0][0] == 4
            return {k: {**n, 'version': 'spacing'}}

        def verify(page, original, candidate, changes, old, new):
            k = next(iter(changes))
            v = changes[k]['version']
            if case == 'lock' and k == 'B':
                return set()
            if case != 'one' and (
                k in ('B', 'C') and v == 'spacing' or k == 'C' and case in ('mixed', 'budget', 'bad')
            ):
                return {k}
            return set()

        paths = [p['ir_path'] for p in pages]
        baseline = compile_(paths, root / 'baseline')
        pics, backend = render_(baseline['pptx'], paths, root / 'original')
        monkeypatch.setattr(pipeline, 'compile_slide_irs', compile_)
        monkeypatch.setattr(pipeline, '_render_deck_with_provenance', render_)
        monkeypatch.setattr(pipeline, '_verify_calibrated_text', verify)
        monkeypatch.setattr('product.native_synthesis.text_calibration.propose_text_calibration', font)
        def tables(*args, fit_spacing):
            assert fit_spacing is (case != 'default')
            return {}

        monkeypatch.setattr('product.native_synthesis.table_calibration.propose_table_calibration', tables)
        monkeypatch.setattr('product.native_synthesis.text_spacing.propose_text_spacing', spacing)
        monkeypatch.setattr(
            'product.scorecard.fidelity',
            lambda src, img: {
                'mae_rgb': float(img.mean()),
                'ssim': (0.60 if case == 'bad' and img.mean() == 70
                         else 0.9894 if case == 'ssim' and img.mean() < 70
                         else 0.9896 if case == 'aa' and img.mean() < 70 else 0.99),
                'delta_e2000_p95': (32 if case in ('over', 'over_worse') and src.mean() == 0 and img.mean() == 70
                                    else 32.1 if case == 'over_worse' and src.mean() == 0
                                    else 29 if case == 'over' and src.mean() == 0
                                    else 1.16 if case == 'de95' and img.mean() < 70
                                    else 1.14 if case == 'aa' and img.mean() < 70 else 1),
            },
        )
        ledger = {}
        package, rendered, method, changed = pipeline._calibrate_office_text(
            pages, baseline, pics, backend, root, report=ledger, max_office_renders=budget,
            **({} if case == 'default' else {'fit_spacing': True})
        )
        assert len(pipeline._office_text_layouts(rendered, method, package['pptx'], pages, require_png=True)) == 3
        if case == 'lock':
            assert ledger['office_calibration_rounds'][1][2]['proposed'] == []
            def receipt(round_no):
                directory = root / f'office_candidate_{round_no}_render'
                return ((directory / 'page-02-before.png').read_bytes(),
                        json.loads((directory / 'page-02-text.json').read_text())['objects'])
            assert receipt(1) == receipt(2)
        if case == 'center':
            assert pages[0]['ir']['nodes'][0]['bbox'] == [0, 0, 15, 10]
        versions = [p['ir']['nodes'][0]['version'] for p in pages]
        return ledger['candidate_renders'], ledger['final_verify_renders'], versions

    assert run('center') == (2, 0, ['font', 'font', 'font'])
    assert run('zero') == (0, 0, ['base'] * 3)
    assert run('one') == (1, 0, ['font'] * 3)
    assert run('aa') == (1, 0, ['font'] * 3)
    assert run('ssim') == (1, 0, ['base'] * 3)
    assert run('de95') == (1, 0, ['base'] * 3)
    assert run('default') == (1, 0, ['font'] * 3)
    assert run('two') == (2, 0, ['spacing', 'font', 'font'])
    assert run('lock') == (2, 0, ['spacing', 'spacing', 'font'])
    assert run('over_worse') == (2, 0, ['base', 'font', 'font'])
    assert run('over') == (2, 0, ['spacing', 'font', 'font'])
    assert run('mixed') == (2, 1, ['spacing', 'font', 'base'])
    assert run('budget', 2) == (2, 0, ['base'] * 3)
    with pytest.raises(pipeline.CalibrationVerificationError):
        run('bad', 2)
