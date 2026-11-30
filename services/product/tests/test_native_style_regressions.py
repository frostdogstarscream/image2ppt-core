"""Small source-backed style/layout regression cases without external models."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from product.native_synthesis.blueprint import _is_clean_overlay_card_surface
from product.native_synthesis.asset_cutout import _extract_icon_zero_clip
from product.native_synthesis.contracts import AssetPatch, CropRefinementPatch, CVAnchorPack, NativeShapeSpec, NativeSlideBlueprint, TextBlockSpec, TextPatch, VisualAssetSpec
from product.native_synthesis.one_shot_review import apply_refinement_patch
from product.native_synthesis.style_measure import _estimate_em, solve_style_and_layout
from product.native_synthesis.cv_anchors import delta_e_rgb, hex_to_rgb, rgb_to_lab


def test_same_column_bars_keep_individual_color_and_length():
    source = np.full((180, 320, 3), 255, dtype=np.uint8)
    widths = [196, 146, 94, 88]
    colors = [(235, 174, 40), (33, 122, 204), (30, 130, 211), (26, 140, 218)]
    bars = []
    for index, (width, color) in enumerate(zip(widths, colors)):
        y = 16 + index * 33
        source[y:y + 12, 36:36 + width] = color
        bars.append(NativeShapeSpec(id=f'bar-{index}', role='accent_bar', geometry='rect',
                                    grid_group='series', bbox=[36, y, width, 12]))
    result = solve_style_and_layout(source, CVAnchorPack(image_size=(320, 180)),
                                    NativeSlideBlueprint(shapes=bars), [], {})
    for shape, width, color in zip(result['blueprint'].shapes, widths, colors):
        assert shape.bbox[2] == width
        assert delta_e_rgb(hex_to_rgb(result['shape_styles'][shape.id]['fill']), color) < 3


def test_header_band_can_end_at_a_photo_without_exposed_card_background():
    source = np.full((380, 560, 3), 245, dtype=np.uint8)
    source[50:315, 60:360] = (246, 250, 251)
    source[50:106, 60:360] = (7, 167, 188)
    source[67:83, 168:205] = 255
    source[106:221, 60:360] = (25, 30, 44)
    blueprint = NativeSlideBlueprint(
        shapes=[
            NativeShapeSpec(id='card', role='card', geometry='rect', bbox=[32, 50, 328, 265]),
            NativeShapeSpec(id='band', role='header_pill', geometry='rect', parent_id='card', bbox=[156, 61, 88, 35]),
        ],
        visual_assets=[VisualAssetSpec(id='photo', asset_kind='photo', parent_id='card', bbox=[60, 106, 300, 115])],
        text_blocks=[TextBlockSpec(id='title', explicit_text='Topic', role='card_title', parent_id='band',
                                   bbox=[168, 67, 37, 16])],
    )
    result = solve_style_and_layout(source, CVAnchorPack(image_size=(560, 380)), blueprint, [], {})
    shapes = {s.id: s for s in result['blueprint'].shapes}
    for shape in (shapes['band'], shapes['card']):
        assert shape.bbox[0] == 60
        assert abs(shape.bbox[2] - 300) <= 1
    assert abs(shapes['band'].bbox[3] - 56) <= 2
    assert min(hex_to_rgb(result['text_nodes'][0]['color'])) >= 235


def test_sparse_connected_trace_is_not_a_blank_card_without_detector_metadata():
    source = np.full((140, 340, 3), 255, dtype=np.uint8)
    bbox = [20, 20, 300, 100]
    assert _is_clean_overlay_card_surface(rgb_to_lab(source), bbox, None)
    for x in range(35, 290):
        y = 60 + abs(x % 80 - 40) // 2
        source[y:y + 2, x] = (20, 92, 205)
    assert not _is_clean_overlay_card_surface(rgb_to_lab(source), bbox, None)


def test_full_width_cjk_punctuation_keeps_full_advance_for_line_fit():
    assert _estimate_em('甲，乙。丙、丁！') == 8.0
    assert _estimate_em('A,B') < _estimate_em('甲，乙')


def test_lone_header_label_keeps_observed_edge_or_center_alignment():
    source = np.full((200, 540, 3), 255, dtype=np.uint8)
    bands, labels = [], []
    for y, x, name in [(20, 54, 'left'), (100, 235, 'center')]:
        source[y:y + 50, 28:512] = (12, 100, 190)
        source[y + 15:y + 35, x:x + 70] = 255
        bands.append(NativeShapeSpec(id=f'band-{name}', role='header_pill', geometry='rect', bbox=[28, y, 484, 50]))
        labels.append(TextBlockSpec(id=name, parent_id=f'band-{name}', explicit_text='Widget', align='left',
                                    role='card_title', bbox=[x, y + 15, 70, 20]))
    result = solve_style_and_layout(source, CVAnchorPack(image_size=(540, 200)),
                                    NativeSlideBlueprint(shapes=bands, text_blocks=labels), [], {})
    measured = {t['id']: t for t in result['text_nodes']}
    assert measured['left']['align'] == 'left'
    assert measured['left']['bbox'][0] == 54
    assert measured['center']['align'] == 'center'
    center = measured['center']['bbox']
    assert abs(center[0] + center[2] / 2 - 270) <= 1


def test_matching_card_fills_preserve_each_observed_outline_and_shadow():
    source = np.full((160, 570, 3), 255, dtype=np.uint8)
    cards = []
    for index, name in enumerate(('plain', 'observed', 'declared')):
        x = 20 + index * 185
        source[36:120, x:x + 155] = (241, 244, 248)
        if name != 'plain':
            source[36:38, x:x + 155] = source[118:120, x:x + 155] = (94, 111, 133)
            source[36:120, x:x + 2] = source[36:120, x + 153:x + 155] = (94, 111, 133)
        cards.append(NativeShapeSpec(id=name, role='card', geometry='rect', grid_group='cards', bbox=[x, 36, 155, 84],
                                     has_shadow=name == 'declared', stroke_width_pt=1.25 if name == 'declared' else 0,
                                     stroke_color='5E6F85' if name == 'declared' else None))
    result = solve_style_and_layout(source, CVAnchorPack(image_size=(570, 160)), NativeSlideBlueprint(shapes=cards), [], {})
    styles = result['shape_styles']
    assert 'line' not in styles['plain'] and 'shadow' not in styles['plain']
    assert 'fill_gradient' not in styles['plain']
    assert styles['observed']['line']['color'] == '5E6F85' and 'shadow' not in styles['observed']
    assert styles['declared']['line'] == {'color': '5E6F85', 'width_pt': 1.25} and styles['declared']['shadow']


def test_icon_preserves_a_pale_disc_but_leaves_a_plain_glyph_transparent():
    yy, xx = np.indices((118, 180))
    radius = np.hypot(xx - 70, yy - 56)
    ink = (abs(xx - 70) < 5) & (abs(yy - 56) < 14)
    icon = VisualAssetSpec(id='icon', asset_kind='icon', bbox=[54, 40, 32, 32])
    blueprint = NativeSlideBlueprint(visual_assets=[icon])
    for has_disc in (True, False):
        source = np.full((118, 180, 3), (249, 252, 254), dtype=np.uint8)
        if has_disc:
            source[radius <= 25] = (217, 238, 254)
        source[ink] = (10, 99, 203)
        rgba, (x, y, w, h), _ = _extract_icon_zero_clip(
            source, rgb_to_lab(source), icon, blueprint, {}, {}, {}, np.zeros(source.shape[:2], bool), [], [],
        )
        alpha = np.zeros(source.shape[:2], dtype=np.uint8)
        alpha[y:y + h, x:x + w] = rgba[..., 3]
        assert np.all(alpha[ink] == 255)
        assert np.all(alpha[radius > 26] == 0)
        ring = (radius >= 18) & (radius <= 22)
        if has_disc:
            assert np.all(alpha[ring] == 255)
            assert np.array_equal(rgba[..., :3][ring[y:y + h, x:x + w]], source[ring])
        else:
            assert np.all(alpha[ring] == 0)


def test_repair_candidate_retains_solved_text_outside_the_patch():
    source = np.full((260, 600, 3), 255, dtype=np.uint8)
    lines = [
        {'id': 'line1', 'bbox': [22, 24, 470, 26], 'text': '整理档案、合同、台账及其他资料，核对各项记录。'},
        {'id': 'line2', 'bbox': [22, 59, 242, 25], 'text': '检查记录，整理结果。'},
    ]
    blueprint = NativeSlideBlueprint(
        text_blocks=[TextBlockSpec(id='intro', role='body', bbox=[22, 24, 470, 60], ocr_ids=['line1', 'line2']),
                     TextBlockSpec(id='caption', role='body', bbox=[265, 175, 115, 24], explicit_text='Caption')],
        visual_assets=[VisualAssetSpec(id='icon', asset_kind='icon', bbox=[440, 175, 32, 32])],
    )
    pack = CVAnchorPack(image_size=(600, 260))
    original = solve_style_and_layout(source, pack, blueprint, lines, {})
    intro = next(n for n in original['text_nodes'] if n['id'] == 'intro')
    assert intro['bbox'] != blueprint.text_blocks[0].bbox
    patch = CropRefinementPatch(verdict='REVISE', asset_patches=[AssetPatch(id='icon', re_extract_mode='padded_cc')],
                                text_patches=[TextPatch(id='caption', size_pt=15.0)])
    candidate, changed = apply_refinement_patch(source, original, patch, lines, {}, anchor_pack=pack)
    assert changed
    nodes = {n['id']: n for n in candidate['text_nodes']}
    assert nodes['intro'] == intro
    assert candidate['text_styles']['intro']['bbox'] == intro['bbox']
    assert nodes['caption']['font']['size_pt'] == 15.0
