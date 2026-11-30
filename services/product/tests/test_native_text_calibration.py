from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.text_calibration import propose_text_calibration
from product.native_synthesis.text_spacing import propose_text_spacing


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
    canvas = Image.new('RGB', (560, 200), 'white')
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
