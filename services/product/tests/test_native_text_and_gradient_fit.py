import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from product.native_synthesis.contracts import (
    CVAnchorPack,
    CleanedOCRLine,
    NativeShapeSpec,
    NativeSlideBlueprint,
    TextBlockSpec,
)
from product.native_synthesis.regional_gate import _office_card_overflows
from product.native_synthesis.style_measure import solve_style_and_layout


def test_native_bullets_keep_ocr_pitch_when_sibling_font_sizes_are_unified():
    image = np.full((360, 570, 3), 245, dtype=np.uint8)
    blocks, cards, lines = [], [], []
    for column, x in enumerate((10, 296)):
        card = NativeShapeSpec(id=f'card{column}', role='card', geometry='rect', bbox=[x, 10, 260, 310])
        cards.append(card)
        oids = []
        for i, text in enumerate(('Sample one', 'Sample two', 'Sample three', 'Sample four')):
            oid, y = f'{column}-{i}', 65 + i * 37
            oids.append(oid)
            lines.append({'id': oid, 'text': text, 'bbox': [x + 25, y, 155, 29], 'score': 0.99})
            image[y + 3 : y + 21, x + 25 : x + 118] = 38
        blocks.append(
            TextBlockSpec(
                id=f'list{column}',
                bbox=[x + 25, 65, 161, 152],
                role='bullet_list',
                parent_id=card.id,
                grid_group='lists',
                ocr_ids=oids,
                is_bullet_list=True,
            )
        )
    pack = CVAnchorPack(image_size=(570, 360))
    result = solve_style_and_layout(
        image, pack, NativeSlideBlueprint(shapes=cards, text_blocks=blocks), lines, {}
    )
    for node in result['text_nodes']:
        for paragraph in node['paragraphs']:
            assert abs((paragraph['line_spacing_pt'] + paragraph['space_after_pt']) * 4 / 3 - 37) <= 1


def test_card_guard_detects_a_five_line_overrun_and_preserves_a_source_crossing():
    card = NativeShapeSpec(id='card', role='card', bbox=[10, 10, 230, 180])
    lines = [
        CleanedOCRLine(
            id=f'l{i}',
            text=f'Row {i}',
            raw_bbox=[30, 40 + i * 30, 70, 16],
            clean_bbox=[30, 40 + i * 30, 70, 16],
        )
        for i in range(5)
    ]
    block = TextBlockSpec(
        id='body',
        role='bullet_list',
        bbox=[30, 40, 150, 136],
        parent_id='card',
        ocr_ids=[x.id for x in lines],
    )
    measured = {'blueprint': NativeSlideBlueprint(shapes=[card], text_blocks=[block])}
    pack = CVAnchorPack(image_size=(300, 260), ocr_lines=lines)
    display = {'body': [(30, 40 + i * 40, 70, 18) for i in range(5)]}
    assert _office_card_overflows(measured, display, pack) == {'body': 28.0}
    assert (
        _office_card_overflows(measured, {'body': [(30, 40 + i * 30, 70, 18) for i in range(5)]}, pack)
        == {}
    )
    pack.ocr_lines[-1].clean_bbox = [30, 200, 70, 18]
    assert _office_card_overflows(measured, display, pack) == {}


def test_source_supported_horizontal_gradient_is_preserved_for_bars_and_subtle_headers():
    for role, stops in [
        ('accent_bar', ((220, 145, 22), (251, 210, 91))),
        ('header_pill', ((75, 120, 204), (62, 106, 195))),
    ]:
        image = np.full((140, 440, 3), 251, dtype=np.uint8)
        image[48:83, 35:405] = np.linspace(stops[0], stops[1], 370)[None].round().astype(np.uint8)
        shape = NativeShapeSpec(
            id='bar',
            role=role,
            geometry='rect',
            bbox=[35, 48, 370, 35],
            fill_mode='linear_gradient',
            fill_color='4B78CC',
            fill_color_end='3E6AC3',
            gradient_angle_deg=0,
        )
        output = solve_style_and_layout(
            image, CVAnchorPack(image_size=(440, 140)), NativeSlideBlueprint(shapes=[shape]), [], {}
        )
        grad = output['shape_styles']['bar']['fill_gradient']
        assert grad['angle_deg'] == 0
        for value, expected in zip(grad['stops'], stops):
            rgb = np.array(list(bytes.fromhex(value['color'])))
            assert np.max(np.abs(rgb - expected)) < 12


def test_centered_caption_claims_only_gap_between_flanking_shapes():
    image = np.full((260, 640, 3), 250, dtype=np.uint8)
    shapes = []
    for k, x in enumerate((155, 479)):
        shapes.append(
            NativeShapeSpec(id=f'dot{k}', role='accent_bar', geometry='rect', bbox=[x, 120, 8, 8])
        )
        image[120:128, x : x + 8] = 60
    block = TextBlockSpec(
        id='caption',
        role='subtitle',
        align='center',
        bbox=[200, 108, 240, 32],
        explicit_text='Sample caption',
    )
    result = solve_style_and_layout(
        image,
        CVAnchorPack(image_size=(640, 260)),
        NativeSlideBlueprint(shapes=shapes, text_blocks=[block]),
        [],
        {},
    )
    x, _, w, _ = result['text_nodes'][0]['bbox']
    left, right = (shape.bbox for shape in result['blueprint'].shapes)
    center = (left[0] + left[2] + right[0]) / 2
    assert w > 265 and abs(x + w / 2 - center) < 0.1
    assert result['text_nodes'][0]['vertical_anchor'] == 'middle'
    assert x >= 163 and x + w <= 479


def test_compact_label_keeps_the_observed_line_pitch_and_explicit_normal_weight():
    image = np.full((180, 340, 3), 245, dtype=np.uint8)
    lines = [
        {'id': 'heading', 'text': 'First', 'bbox': [52, 31, 100, 42], 'score': 0.99},
        {'id': 'detail', 'text': 'Second', 'bbox': [52, 74, 120, 42], 'score': 0.99},
    ]
    box = TextBlockSpec(
        id='tag', role='section_tag', ocr_ids=['heading', 'detail'], bbox=[52, 31, 122, 86], bold=False
    )
    result = solve_style_and_layout(
        image, CVAnchorPack(image_size=(340, 180)), NativeSlideBlueprint(text_blocks=[box]), lines, {}
    )
    native = result['text_nodes'][0]
    assert native['bold'] is False
    assert abs(native['line_spacing_pt'] * 4 / 3 - 43) <= 1.5


def test_display_title_can_exceed_72_points_when_the_source_ink_and_face_agree(monkeypatch):
    from product import parallel_font_match

    monkeypatch.setattr(
        parallel_font_match, 'face', lambda path, index, size: ImageFont.load_default(size=size)
    )
    canvas = Image.new('RGB', (1600, 480), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=144)
    text = 'EXAMPLE YEAR'
    draw.text((55, 75), text, font=font, fill='black', anchor='lt')
    a, b, c, d = draw.textbbox((55, 75), text, font=font, anchor='lt')
    box = [a - 4, b - 6, c - a + 8, d - b + 12]
    lines = [{'id': 'row', 'text': text, 'bbox': box, 'score': 1.0}]
    block = TextBlockSpec(
        id='title', role='main_title', bbox=box, ocr_ids=['row'], bold=True, color_hint='000000'
    )
    faces = {'fonts': [{'family': 'Test Face', 'cjk': True, 'bold': True, 'file': 'test-face'}]}
    result = solve_style_and_layout(
        np.asarray(canvas),
        CVAnchorPack(image_size=canvas.size),
        NativeSlideBlueprint(text_blocks=[block]),
        lines,
        faces,
    )
    assert abs(result['text_nodes'][0]['font']['size_pt'] - 108.0) < 4.0
