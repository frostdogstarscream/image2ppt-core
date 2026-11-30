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


def test_faint_border_height_cutoff_and_two_adjacent_edges():
    from product.native_synthesis.style_measure import _sample_shape_style

    for height in (17, 18, 20, 21):
        rgb = np.full((140, 220, 3), 250, np.uint8)
        x, y, w = 36, 48, 144
        rgb[y : y + height, x : x + w] = 248
        rgb[y, x : x + w] = rgb[y : y + height, x + w - 1] = (236, 238, 241)  # AA #E5E7EB
        rgb[y : y + height, x : x + 4] = (53, 98, 174)
        rgb[y + height : y + height + 3, x : x + w] = 244
        shape = NativeShapeSpec(id='row', role='card', geometry='rect', bbox=[x, y, w, height])
        excluded = np.zeros(rgb.shape[:2], bool)
        excluded[y : y + height, x : x + 4] = True  # Registered left accent.
        style, _ = _sample_shape_style(rgb, shape, excluded)
        assert ('line' in style) == (height >= 18)


def test_locked_card_reuses_only_source_supported_decorations():
    from product.native_synthesis.style_measure import _sample_shape_style, measure_decoration

    rgb = np.full((210, 280, 3), 255, np.uint8)
    rgb[76:132, 72:208] = [228, 231, 235]
    rgb[77:131, 73:207] = 248
    for offset, shade in enumerate((242, 245, 248, 252, 254)):
        rgb[132 + offset, 74:206] = shade
    shape = NativeShapeSpec(id='row', role='card', geometry='rect', bbox=[72, 76, 136, 56], fill_color='EEEEEE')
    bp = NativeSlideBlueprint(shapes=[shape])
    ink = np.zeros(rgb.shape[:2], bool)
    style, _ = _sample_shape_style(rgb, shape, ink, locked_fields={'row': {'fill_color'}})
    first = measure_decoration(rgb, shape, bp, ink, style)
    assert style['fill'] == 'EEEEEE' and style['line'] and style['shadow']
    copy_style = {'fill': style['fill']}
    cached = measure_decoration(rgb, shape, bp, ink, copy_style, first)
    assert all(copy_style[k] == style[k] for k in ('line', 'shadow'))
    assert cached['digest'] == first['digest'] and cached['local_bool_mask'].size < ink.size

    pack = CVAnchorPack(image_size=(rgb.shape[1], rgb.shape[0]))
    original = solve_style_and_layout(rgb, pack, bp, [], {})
    patch = CropRefinementPatch(verdict='REVISE', shape_patches=[dict(id='row', fill_color='F8F8F8')])
    updated, changed = apply_refinement_patch(rgb, original, patch, [], {}, anchor_pack=pack)
    assert changed
    for field in ('line', 'shadow'):
        assert updated['shape_styles']['row'][field] == original['shape_styles']['row'][field]
        assert updated['decorations']['row'][field] == updated['shape_styles']['row'][field]


def test_glow_card_uses_one_solid_core_asset_or_native_gap(tmp_path):
    from PIL import Image
    from product.materialize import digest
    from product.native_synthesis.synthesizer import synthesize_slide_ir
    from product.native_synthesis.style_measure import _card_decoration

    source = np.full((230, 320, 3), 255, np.uint8)
    x, y, w, h = 85, 75, 150, 80
    for offset in range(8, 0, -1):
        source[y - offset : y + h + offset, x - offset : x + w + offset] = [255, 120 + offset * 12, 250]
    source[y : y + h, x : x + w] = 238
    source[y + 25 : y + 35, x + 15 : x + 50] = 0
    shape = NativeShapeSpec(id='card', role='card', geometry='rect', bbox=[x, y, w, h])
    style = {'fill': 'EEEEEE', 'fill_opacity': 1}
    ink = np.zeros(source.shape[:2], bool)
    record = _card_decoration(source, shape, ink, style)
    card = record['card_rgba']
    ox, oy, _, _ = record['card_bbox']
    assert np.all(card[y - oy : y + h - oy, x - ox : x + w - ox] == [238, 238, 238, 255])
    path = tmp_path / 'input.png'
    Image.fromarray(source).save(path)
    measured = {
        'blueprint': NativeSlideBlueprint(shapes=[shape]),
        'shape_styles': {'card': style},
        'text_nodes': [
            dict(
                id='label',
                bbox=[100, 100, 65, 18],
                text='Native',
                font=dict(latin='Arial', ea='Arial', size_pt=12),
                color='000000',
                source_text_bbox=[100, 100, 55, 14],
            )
        ],
        'parent_of': {'label': 'card'},
        'decorations': {'card': record},
    }

    def emit():
        return synthesize_slide_ir(
            path, digest(path), (320, 230), (320, 230), measured, {'color': 'FFFFFF'}, out_dir=tmp_path / 'out'
        )[0]

    ir = emit()
    assert [(n['id'], n['type']) for n in ir['nodes']] == [('card', 'image'), ('label', 'text')]
    assert ir['groups'][0]['member_ids'] == ['card', 'label']
    for alpha in (5, 40, 51):
        measured['decorations']['card'] = {**record, 'card_rgba': np.full((16, 100, 4), alpha, np.uint8)}
        assert not emit()['assets']
    # Overlapping foreign artwork makes extraction unsafe.
    ink[74, 100:110] = True
    unsafe = _card_decoration(source, shape, ink, style)
    assert 'card_rgba' not in unsafe and unsafe['diagnostic'] == 'unfitted_shadow_gap'


def test_one_pixel_inset_card_with_close_neighbor_and_flat_control():
    from product.native_synthesis.style_measure import measure_decoration
    source = np.full((180, 270, 3), 249, np.uint8)
    shape = NativeShapeSpec(id='card', role='card', geometry='rect', bbox=[42, 52, 112, 65])
    peer = NativeShapeSpec(id='peer', role='card', geometry='rect', bbox=[176, 52, 80, 65])
    bp = NativeSlideBlueprint(shapes=[shape, peer])
    ink = np.zeros(source.shape[:2], bool)
    assert 'diagnostic' not in measure_decoration(source, shape, bp, ink, {})
    for d, shade in reversed(list(enumerate([8, 7, 5, 3, 2, 1], 1))):
        source[51-d:118+d, 41-d:155+d] = [249-shade*2, 249-shade, 249]
    source[51:118,41:155] = 255
    source[52:117,176:256] = 255
    style = {}
    decoration = measure_decoration(source, shape, bp, ink, style)
    assert decoration['fitted_shadow'] and decoration['local_bool_mask'].any()
    assert style['shadow']['opacity'] > 0


def test_merged_paragraph_height_and_parent_cap():
    from product.native_synthesis.style_measure import _fit_size_pt, PX_PER_PT

    text = "row one\nrow two\nrow three\nrow four\nrow five"
    size = _fit_size_pt([text], [[4, 5, 220, 140]], True, 'body', 110)
    assert 10 <= size < 20 and 5 * size * PX_PER_PT * 1.2 <= 110
    assert _fit_size_pt(['Display'], [[0, 0, 220, 72]], True, 'main_title', 35) > 36


def test_single_and_multiline_card_peers_remain_uniform_after_office_fitting():
    from copy import deepcopy
    from product.native_synthesis.style_measure import _lock_measured_font_sizes
    from product.native_synthesis.text_calibration import lock_office_peer_sizes

    nodes, cards, blocks = [], [], []
    for i, content in enumerate(('one', 'two', 'three\nfour')):
        box = [i * 100, 10, 90, 72]
        cards.append(dict(id=f'c{i}', role='card', bbox=box, grid_group='cards'))
        blocks.append(dict(id=f't{i}', role='subtitle', parent_id=f'c{i}', bbox=box))
        nodes.append(dict(id=f't{i}', type='text', text=content, bbox=box, font={'size_pt': [16, 16, 20][i]}))
    bp = NativeSlideBlueprint(shapes=cards, text_blocks=blocks)
    m = {'text_nodes': nodes}
    _lock_measured_font_sizes(m, bp, {}, {})
    assert [n['font']['size_pt'] for n in nodes] == [16] * 3
    ir = {'nodes': nodes}
    updates = {n['id']: dict(deepcopy(n), font={'size_pt': 14}) for n in nodes[:2]}
    lock_office_peer_sizes(updates, ir, m['font_peer_groups'], {})
    assert [n['font']['size_pt'] for n in updates.values()] == [14] * 3
    assert not any('character_spacing_pt' in n for n in updates.values())
    partial = {'t0': dict(deepcopy(nodes[0]), font={'size_pt': 13})}
    lock_office_peer_sizes(partial, ir, m['font_peer_groups'], {})
    assert partial == {}


def test_stacked_cards_and_timeline_use_column_centers():
    from product.native_synthesis.style_measure import _align_stacked_cards, _align_marks

    cards = [
        dict(id=f'c{i}', role='subcard', bbox=[x, i * 45, w, 36])
        for i, (x, w) in enumerate(((40, 90), (40, 90), (22, 104)))
    ]
    dots = [dict(id=f'd{i}', role='circle_badge', geometry='ellipse', bbox=[200, i * 44, 12, 12]) for i in range(3)]
    bp = NativeSlideBlueprint(
        shapes=[*cards, *dots, dict(id='dash', role='divider_line', geometry='line', bbox=[192, 0, 2, 120])]
    )
    _align_stacked_cards(bp, {})
    _align_marks(bp, np.zeros((150, 250, 3)), {}, {}, {})
    assert all((s.bbox[0], s.bbox[2]) == (40, 90) for s in bp.shapes[:3])
    assert bp.shapes[-1].bbox[0] + 1 == 206


def test_small_hollow_chevron_uses_visible_ink():
    from product.native_synthesis.style_measure import _sample_shape_style

    rgb = np.full((70, 90, 3), (209, 236, 252), np.uint8)
    for dy in range(18):
        x = 28 + min(dy, 17 - dy)
        rgb[22 + dy, x : x + 3] = (20, 84, 162)
    shape = NativeShapeSpec(id='mark', role='accent_bar', geometry='chevron', bbox=[22, 18, 26, 27])
    style, _ = _sample_shape_style(rgb, shape, np.zeros(rgb.shape[:2], bool))
    assert style['fill'] == '1454A2'


def test_paired_slashes_recover_full_light_stroke():
    from product.native_synthesis.style_measure import _align_marks

    rgb = np.full((60, 90, 3), 255, np.uint8)
    for y in range(20, 40):
        x = 20 + (39 - y) // 4
        rgb[y, x : x + 5] = (10, 60, 170)
        rgb[y, x + 12 : x + 17] = (120, 180, 230)
    bp = NativeSlideBlueprint(
        shapes=[
            dict(id='a', role='accent_bar', geometry='parallelogram', bbox=[20, 20, 10, 20]),
            dict(id='b', role='accent_bar', geometry='parallelogram', bbox=[32, 28, 8, 12]),
        ]
    )
    source = {}
    _align_marks(bp, rgb_to_lab(rgb), source, {}, {})
    assert source['b'] == bp.shapes[1].bbox == [32, 20, 9, 20]


def test_frame_is_painted_behind_opaque_crossing_header(tmp_path):
    from product.native_synthesis.synthesizer import synthesize_slide_ir
    from product.native_synthesis.style_measure import measure_decoration
    from PIL import Image

    rgb = np.full((128, 220, 3), 245, np.uint8)
    rgb[26:28, 32:202] = (68, 85, 102)
    rgb[12:42, 20:125] = (30, 60, 150)
    frame = NativeShapeSpec(id='frame', role='outer_group_frame', bbox=[32, 26, 170, 95])
    head = NativeShapeSpec(id='label', role='header_pill', bbox=[20, 12, 105, 30])
    bp = NativeSlideBlueprint(shapes=[head, frame])
    style = {'fill': 'none', 'line': {'color': '445566', 'width_pt': 1}}
    record = measure_decoration(rgb, frame, bp, np.zeros(rgb.shape[:2], bool), style)
    assert record['line']['color'] == '445566' and record['local_bool_mask'].any()
    bp.shapes[0].fill_opacity = 0.5
    record = measure_decoration(rgb, frame, bp, np.zeros(rgb.shape[:2], bool), style, previous=record)
    assert not record.get('line')
    source = tmp_path / 'source.png'
    Image.fromarray(rgb).save(source)
    measured = {
        'blueprint': bp,
        'parent_of': {},
        'text_nodes': [],
        'shape_styles': {
            'frame': {'fill': 'none', 'line': {'color': '445566', 'width_pt': 1}},
            'label': {'fill': '123456', 'fill_opacity': 0.4},
        },
    }
    from hashlib import sha256

    ir, _ = synthesize_slide_ir(
        source_path=source,
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        image_size=(220, 128),
        target_size=(220, 128),
        measured=measured,
        bg_result={'mode': 'solid', 'color': 'FFFFFF'},
        extracted_assets=[],
        out_dir=tmp_path,
    )
    nodes = {n['id']: n for n in ir['nodes']}
    assert nodes['label']['z'] > nodes['frame']['z'] and nodes['label']['fill_opacity'] == 1

def test_auto_rows_share_type_scale_but_large_panel_keeps_type_hierarchy():
    from product.native_synthesis.style_measure import _lock_measured_font_sizes, _unify_text_siblings
    from product.native_synthesis.text_calibration import lock_office_peer_sizes
    cards, blocks, nodes = [], [], []
    for i, size in enumerate((16, 16, 20, 20)):
        box = [(i % 2)*110, (i // 2)*80, 100, 70]
        cards.append(dict(id=f'c{i}', role='card', bbox=box))
        blocks.append(dict(id=f't{i}', role='body', parent_id=f'c{i}', bbox=box))
        nodes.append(dict(id=f't{i}', type='text', text='row' if i < 3 else 'two\nrows', bbox=box, font={'size_pt':size}))
    bp = NativeSlideBlueprint(shapes=cards, text_blocks=blocks)
    m = {'text_nodes':nodes}
    _lock_measured_font_sizes(m, bp, {}, {})
    assert [n['font']['size_pt'] for n in nodes] == [18]*4
    updates = {n['id']:dict(n, font={'size_pt':16}) for n in nodes[:3]}
    lock_office_peer_sizes(updates, {'nodes':nodes}, m['font_peer_groups'], {})
    assert [n['font']['size_pt'] for n in updates.values()] == [16]*4
    for group in (None, 'panel'):
        for block in bp.text_blocks:
            block.parent_id, block.grid_group = 'c0', group
        for n, size in zip(nodes, (36, 14, 14, 14)):
            n['font']['size_pt'] = size
        _unify_text_siblings(nodes, bp.text_blocks)
        _lock_measured_font_sizes(m, bp, {}, {})
        assert [n['font']['size_pt'] for n in nodes] == [36,14,14,14] and not m['font_peer_groups']


def test_compact_multiline_labels_share_symmetric_container_height():
    from product.native_synthesis.text_calibration import center_locked_text_ids

    for role, align, pad in [('section_tag', 'center', 2), ('card', 'center', 4),
                             ('subcard', 'left', 6), ('circle_badge', 'center', 2)]:
        image = np.full((240,320,3), 250, np.uint8)
        image[60:160,80:240] = (17,94,163)
        host = NativeShapeSpec(id='host', role=role, bbox=[80,60,160,100], geometry='rect')
        label = TextBlockSpec(id='label', role='body', parent_id='host', align=align,
                              explicit_text='Main\nOffice', bbox=[127,72,66,34])
        measured = solve_style_and_layout(image, CVAnchorPack(image_size=(320,240)),
                                          NativeSlideBlueprint(shapes=[host], text_blocks=[label]), [], {})
        node = measured['text_nodes'][0]
        x,y,w,h = measured['blueprint'].shapes[0].bbox
        assert node['vertical_anchor'] == 'middle' and node['wrap']
        assert node['bbox'][1::2] == [y+pad, h-2*pad]
        if align == 'center':
            assert abs(node['bbox'][0]+node['bbox'][2]/2-(x+w/2)) < .01
        assert ('label' in center_locked_text_ids(measured)) == (role in ('section_tag', 'circle_badge'))


def test_unparented_single_title_snaps_to_page_axis():
    image = np.full((150, 400, 3), 240, np.uint8)
    label = TextBlockSpec(id='title', role='main_title', align='center',
                          explicit_text='Title', bbox=[157,42,110,32])
    measured = solve_style_and_layout(image, CVAnchorPack(image_size=(400,150)),
                                      NativeSlideBlueprint(text_blocks=[label]), [], {})
    x, _, width, _ = measured['text_nodes'][0]['bbox']
    assert abs(x + width/2 - 200) < .01


def test_office_crop_ink_alignment_respects_sole_label_host(monkeypatch):
    from product.native_synthesis import crop_review
    from product.native_synthesis.contracts import FailingRegion

    image = np.full((100,200,3), 232, np.uint8)
    blueprint = NativeSlideBlueprint(shapes=[dict(id='tag', role='section_tag', bbox=[20,20,80,40])],
                                     text_blocks=[dict(id='number', parent_id='tag', bbox=[48,30,24,20])])
    node = dict(id='number', bbox=[22,22,76,36], source_text_bbox=[48,30,24,20],
                text='02', align='center', vertical_anchor='middle', color='222222')
    state = dict(measured=dict(blueprint=blueprint, text_nodes=[node]), office_text_lines={'number': [[48,30,24,20]]})
    region = FailingRegion(region_id='inspect', bbox=node['bbox'], triggers=['regional_mae'])
    monkeypatch.setattr(crop_review, '_text_ink_offset', lambda *args: (4,2))
    def patches():
        patch, _ = crop_review.run_deterministic_auto_repairs(image, state, [region], None, office_render=image)
        return patch.text_patches
    assert patches() == []
    blueprint.visual_assets.append(VisualAssetSpec(id='icon', asset_kind='icon', parent_id='tag', bbox=[24,29,12,12]))
    assert patches()[0].bbox == [26,24,76,36]
