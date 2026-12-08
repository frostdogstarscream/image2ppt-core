"""Pixel fixtures for scenery shells, native text ownership, and extracted icons."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis import asset_cutout, clean_canvas, style_measure
from product.native_synthesis.blueprint import sanitize_blueprint
from product.native_synthesis.contracts import CVAnchorPack, NativeSlideBlueprint, VisualAssetSpec
from product.native_synthesis.cv_anchors import rgb_to_lab


def test_invisible_wrappers_remap_children_but_visible_outline_survives():
    img = np.full((200, 400, 3), 235, np.uint8)
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate'),
        shapes=[
            dict(id='outer', role='card', bbox=[20, 20, 360, 160]),
            dict(id='slot', role='subcard', bbox=[40, 60, 240, 60], parent_id='outer', fill_mode='none'),
            dict(
                id='rim',
                role='outer_group_frame',
                bbox=[15, 15, 370, 170],
                fill_mode='none',
                stroke_color='112233',
            ),
        ],
        text_blocks=[dict(id='title', parent_id='slot', bbox=[62, 38, 88, 18], explicit_text='Title')],
    )
    sanitized = sanitize_blueprint(plan, [], (400, 200), src_rgb=img)
    assert {s.id for s in sanitized.shapes} == {'outer', 'rim'}
    assert sanitized.text_blocks[0].parent_id == 'outer' and sanitized.text_blocks[0].bbox[1] == 38
    style, _ = style_measure._sample_shape_style(img, sanitized.shapes[1], np.zeros((200, 400), bool))
    assert style['fill'] == 'none' and style['line']['color'] == '112233'


def test_shell_gate_uses_pixels_scenery_and_plate_budget():
    shape = dict(id='sheet', role='banner', geometry='rect', bbox=[25, 30, 180, 70], fill_mode='semi_transparent')
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 0, 240, 120]]),
        shapes=[shape],
        text_blocks=[dict(id='label', parent_id='sheet', bbox=[80, 60, 72, 22], explicit_text='label')],
    )
    img = np.full((120, 240, 3), 224, np.uint8)
    img[30:100, 25:205, 0] = np.rint(160 + 60 * np.sin(np.arange(180) / 20))

    def selected(style):
        return style_measure._preserved_scenery_shells(
            img, rgb_to_lab(img), plan, {'label': 'sheet'}, {'sheet': style}, {}, None
        )

    assert selected(dict(fill='EEEEEE')) == ['sheet']
    plan.background.mode = 'solid'
    assert selected(dict(fill='EEEEEE')) == []
    plan.background.mode = 'scenery_cleanplate'
    img[30:100, 25:205] = 246
    assert selected(dict(fill='F6F6F6')) == []
    img[30:100, 25:205] = np.linspace([201, 210, 215], [250, 250, 253], 180)
    assert (
        selected(dict(fill_gradient=dict(angle_deg=0, stops=[dict(color='C9D2D7'), dict(color='FAFAFD')]))) == []
    )
    plan.background.scenery_keep_bboxes = []
    img[:] = np.random.default_rng(1).integers(0, 255, img.shape, dtype=np.uint8)
    assert selected(dict(fill='EEEEEE')) == []


def test_preserved_shell_is_cleaned_only_at_glyphs(tmp_path):
    img = np.full((140, 260, 3), 206, np.uint8)
    img[30:110, 40:220] = (209, 223, 240)
    cv2.rectangle(img, (40, 30), (219, 109), (250, 253, 255), 2)
    expected = img.copy()
    img[58:78, 114:120] = (22, 38, 59)
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='surface', role='card', bbox=[40, 30, 180, 80])],
        text_blocks=[dict(id='label', parent_id='surface', bbox=[110, 55, 16, 26], explicit_text='I')],
    )
    clean_canvas.build_clean_background(img, plan, {}, [], tmp_path, preserved_shell_shape_ids={'surface'})
    clean = np.array(Image.open(tmp_path / 'bg-clean.png'))
    assert np.abs(clean.astype(int) - expected).max() <= 4
    assert np.array_equal(clean[29:34], expected[29:34])


def test_surface_contrast_blocks_pale_runs_and_preserves_real_accent():
    for accent, visible in [([226, 238, 248], False), ([34, 114, 243], True)]:
        surface = [235, 241, 254]
        img = np.full((28, 120, 3), surface, np.uint8)
        for i in range(8):
            img[6:23, i * 15 + 3 : i * 15 + 12] = accent if i in (3, 4) else [11, 35, 75]
        runs = style_measure._detect_line_multicolor_runs(
            img, rgb_to_lab(img), rgb_to_lab(surface), 'ABCXXDEF', '0B234B', False, surface_rgb=surface
        )
        assert bool(runs) == visible
        if visible:
            assert {r['color'] for r in runs} == {'2272F3', '0B234B'}


def test_icon_limits_and_final_alpha_exclusion():
    img = np.full((130, 160, 3), 245, np.uint8)
    img[38:85, 50:95] = 80
    box = [46, 32, 56, 62]
    limits = asset_cutout._icon_clearance(box, [[42, 80, 70, 20], [40, 17, 85, 20]])
    assert limits == {'top_limit_y': 39, 'bottom_limit_y': 78}
    cropped = asset_cutout._expand_asset_bbox_outward_cc(img, rgb_to_lab(img), box, asset_kind='icon', **limits)
    assert cropped[1] >= 39 and cropped[1] + cropped[3] <= 78
    excl = np.zeros(img.shape[:2], bool)
    excl[78:, 40:110] = True
    rgba = np.full((64, 65, 4), 255, np.uint8)
    result, (x, y, w, h) = asset_cutout._pad_transparent(rgba, (42, 30, 65, 64), (160, 130), text_excl=excl)
    assert not np.any(result[..., 3][excl[y : y + h, x : x + w]])
    assert y + h <= 82


def test_graphical_list_keeps_three_icons_and_clears_card_backing(tmp_path):
    img = np.full((200, 360, 3), 247, np.uint8)
    img[20:180, 20:340] = [226, 231, 236]
    icons = []
    lines = []
    for i, y in enumerate((45, 85, 125)):
        cv2.circle(img, (55, y + 12), 13, (24, 110, 158), -1)
        icons.append(dict(id=f'icon{i}', asset_kind='icon', bbox=[40, y - 2, 30, 30], parent_id='card'))
        lines.append(dict(id=f'l{i}', text='Item', bbox=[76, y, 52, 20], score=1))
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='card', role='card', geometry='rect', bbox=[20, 20, 320, 160])],
        visual_assets=icons,
        text_blocks=[
            dict(
                id='list',
                role='bullet_list',
                ocr_ids=[r['id'] for r in lines],
                parent_id='card',
                bbox=[76, 45, 52, 100],
                is_bullet_list=True,
            )
        ],
    )
    m = style_measure.solve_style_and_layout(img, CVAnchorPack(image_size=(360, 200)), plan, lines, {})
    assert len(m['blueprint'].visual_assets) == 3
    assert all('bullet' not in p for p in m['text_nodes'][0].get('paragraphs', []))
    clean_canvas.build_clean_background(
        img, plan, {'card': {'fill': 'E2E7EC'}}, lines, tmp_path, confirmed_asset_ids=set()
    )
    clean = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert np.min(clean[45:61, 48:59]) > 230


def test_photo_and_icon_consensus_slots_are_parent_relative():
    boxes = [[20, 20, 140, 150], [180, 20, 140, 150], [340, 20, 140, 150]]
    shapes = [dict(id=f'c{i}', role='card', bbox=b) for i, b in enumerate(boxes)]
    visuals = []
    for i, b in enumerate(boxes):
        visuals.extend(
            [
                dict(
                    id=f'p{i}',
                    asset_kind='photo',
                    parent_id=f'c{i}',
                    bbox=[b[0] + 4, 25, 132, 78 if i < 2 else 56],
                ),
                dict(
                    id=f'i{i}',
                    asset_kind='icon',
                    parent_id=f'c{i}',
                    bbox=[b[0] + 10, 85 if i < 2 else 78, 30 if i < 2 else 52, 30 if i < 2 else 51],
                ),
            ]
        )
    plan = NativeSlideBlueprint(shapes=shapes, visual_assets=visuals)
    assert asset_cutout._homologous_row_slots(plan, 'photo', 0.12)['p2'] == [344, 25, 132, 78]
    assert asset_cutout._homologous_row_slots(plan, 'icon', 0.2)['i2'] == [350, 85, 30, 30]


def test_centered_pill_label_fits_actual_container():
    plan = NativeSlideBlueprint(
        shapes=[dict(id='pill', role='header_pill', geometry='rect', bbox=[20, 20, 150, 40])]
    )
    label = dict(
        id='label',
        text='Enterprise services',
        align='center',
        wrap=False,
        bbox=[8, 24, 174, 32],
        font=dict(size_pt=24),
    )
    measured = dict(blueprint=plan, parent_of={'label': 'pill'}, text_nodes=[label])
    style_measure._fit_nonwrapping_single_line_texts(measured, (200, 80))
    assert label['bbox'][0] + label['bbox'][2] / 2 == 95
    estimate = style_measure.PX_PER_PT * label['font']['size_pt'] * style_measure._estimate_em(label['text'])
    scale = 80 / 1080
    left, right = style_measure._container_usable_chord_x(plan.shapes[0], 24, 56, pad_x=6 * scale)
    assert estimate + 8 * scale <= label['bbox'][2] <= round(right - left, 2)


def test_suppressed_surface_groups_editable_children_without_emitting_shape(tmp_path):
    import hashlib
    from product.native_synthesis.contracts import AssetBundle
    from product.native_synthesis.synthesizer import synthesize_slide_ir

    img = np.full((140, 260, 3), 220, np.uint8)
    source = tmp_path / 'source.png'
    Image.fromarray(img).save(source)
    lines = [dict(id=f'row{i}', text=value, bbox=[60, y, 80, 20], score=1)
             for i, (y, value) in enumerate([(40, 'First'), (76, 'Second')])]
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[
        dict(id='surface', role='card', bbox=[40, 30, 180, 80])], text_blocks=[
        dict(id=row['id'], parent_id='surface', bbox=row['bbox'], ocr_ids=[row['id']]) for row in lines])
    measured = style_measure.solve_style_and_layout(img, CVAnchorPack(image_size=(260, 140)), plan, lines, {})
    bundle = AssetBundle(preserved_shell_shape_ids=['surface'])
    ir, _ = synthesize_slide_ir(source, hashlib.sha256(source.read_bytes()).hexdigest(), (260, 140),
                                (260, 140), measured, {'mode': 'solid', 'color': 'DCDCDC'},
                                asset_bundle=bundle, ocr_lines=lines, out_dir=tmp_path)
    assert {node['id'] for node in ir['nodes'] if node['type'] == 'text'} == {'row0', 'row1'}
    assert all(node['id'] != 'surface' for node in ir['nodes'])
    assert any(set(group['member_ids']) == {'row0', 'row1'} for group in ir['groups'])


def test_three_adjacent_icon_rows_keep_their_own_source_components(tmp_path):
    image = np.full((190, 220, 3), 240, np.uint8)
    specs = []
    for i, y in enumerate([25, 70, 115]):
        cv2.circle(image, (55, y + 14), 14, (20, 90, 165), -1)
        cv2.line(image, (49, y + 13), (54, y + 18), (255, 255, 255), 2)
        specs.append(dict(id=f'item{i}', asset_kind='icon', bbox=[40, y, 30, 30], parent_id='panel'))
    bp = NativeSlideBlueprint(shapes=[dict(id='panel', role='card', bbox=[10, 10, 200, 170])], visual_assets=specs)
    assets, meta = asset_cutout.extract_visual_assets(
        image,
        bp,
        {a.id: 'panel' for a in bp.visual_assets},
        {'panel': {'fill': 'F0F0F0'}},
        [],
        tmp_path,
        use_matting=False,
    )
    rows = {a['id']: a['bbox'] for a in assets}
    rows.update({v.id.removeprefix('svec-'): v.bbox for v in meta['vector_shapes']})
    assert set(rows) == {'item0', 'item1', 'item2'}
    for i, y in enumerate([25, 70, 115]):
        x, top, w, h = rows[f'item{i}']
        assert abs(top + h / 2 - (y + 14)) <= 3
        assert y - 7 <= top < top + h <= y + 37


def test_contiguous_cjk_and_strokes_crossing_scenery_keep_boundary(tmp_path):
    node = dict(id='caption', text='基于大模型', bbox=[50, 35, 100, 24], font={'size_pt': 18})
    for x in [0, 49]:
        style_measure._strip_glued_cjk_icon_prefixes([node], [dict(asset_kind='icon', bbox=[x, 35, 22, 24])])
        assert node['text'] == '基于大模型'
    image = np.full((100, 200, 3), 225, np.uint8)
    image[44:47, 36:67] = 40
    box = [50, 35, 90, 23]
    bp = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 0, 200, 100]]),
        text_blocks=[dict(id='caption', bbox=box, ocr_ids=['line'])],
    )
    clean_canvas.build_clean_background(image, bp, {}, [dict(id='line', text='一键', bbox=box)], tmp_path)
    clean = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert np.abs(clean[44:47, 36:67].astype(int) - 225).max() <= 3


def test_photo_overlay_cleanup_respects_final_geometry_even_with_bloated_source_boxes():
    image = np.random.default_rng(42).integers(0, 255, (100, 200, 3), np.uint8)
    final = [40, 60, 30, 20]
    bp = NativeSlideBlueprint(
        shapes=[dict(id='pill', role='header_pill', bbox=[70, 62, 70, 18])],
        visual_assets=[dict(id='badge', asset_kind='icon', bbox=final)],
    )
    cleaned = asset_cutout._clean_photo_overlays(
        image,
        [0, 0, 200, 100],
        bp,
        overlay_erase_ids=['pill', 'badge'],
        source_bboxes={'pill': [10, 4, 150, 80], 'badge': [12, 8, 90, 84]},
        extra_icon_boxes=[final],
        lama_client=lambda source, mask: np.zeros_like(source),
    )
    allowed = np.zeros(image.shape[:2], bool)
    allowed[58:82, 38:72] = True
    allowed[60:82, 68:142] = True
    assert np.array_equal(cleaned[~allowed], image[~allowed])
    assert not cleaned[60:80, 40:70].any()


def test_extracted_alpha_erases_intrinsic_badge_next_to_glass_without_touching_rim(tmp_path):
    height, width = 120, 240
    image = np.full((height, width, 3), (196, 215, 233), np.uint8)
    image[18:20] = 250
    expected = image.copy()
    rgba = np.zeros((40, 56, 4), np.uint8)
    rgba[5:34, 4:29] = [20, 120, 80, 255]
    rgba[14:26, 29:53] = [230, 40, 70, 255]
    x, y = 28, 40
    crop = image[y : y + 40, x : x + 56]
    visible = rgba[..., 3] > 0
    crop[visible] = rgba[..., :3][visible]
    Image.fromarray(rgba).save(tmp_path / 'symbol.png')
    bp = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 0, width, height]]),
        shapes=[dict(id='glass', role='card', bbox=[88, 30, 135, 65])],
        visual_assets=[dict(id='symbol', asset_kind='icon', bbox=[32, 44, 33, 29])],
        text_blocks=[dict(id='print', explicit_text='ABC', intrinsic=True, bbox=[58, 54, 22, 12])],
    )
    clean_canvas.build_clean_background(
        image,
        bp,
        {},
        [],
        tmp_path,
        preserved_shell_shape_ids={'glass'},
        confirmed_asset_ids={'symbol'},
        extracted_assets=[dict(id='symbol', path='symbol.png', bbox=[x, y, 56, 40])],
    )
    clean = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert np.abs(clean.astype(int) - expected).max() <= 4
    assert np.array_equal(clean[18:20], expected[18:20])


def test_icon_clearance_uses_dominant_axis_and_real_overlap():
    icon = [50, 50, 60, 40]
    for label_left in [98, 110, 123]:
        limits = asset_cutout._icon_clearance(icon, [[label_left, 36, 70, 27]])
        assert 'top_limit_y' not in limits and 'bottom_limit_y' not in limits
    assert asset_cutout._icon_clearance(icon, [[52, 20, 64, 31]]) == {'top_limit_y': 53}
    assert asset_cutout._icon_clearance(icon, [[52, 86, 64, 22]]) == {'bottom_limit_y': 84}


def test_compact_photo_badge_recenters_outside_seed_and_preserves_white_glyph(tmp_path):
    image = np.full((180, 280, 3), 187, np.uint8)
    cv2.rectangle(image, (50, 80), (129, 139), (33, 111, 211), -1)
    cv2.rectangle(image, (76, 96), (100, 119), (255, 255, 255), -1)
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate'),
        shapes=[
            dict(id='tile', role='subcard', bbox=[50, 80, 80, 60], geometry='roundRect', stroke_color='FFFFFF')
        ],
        visual_assets=[
            dict(id='photo', asset_kind='photo', bbox=[20, 20, 240, 120]),
            dict(id='glyph', asset_kind='icon', parent_id='tile', bbox=[60, 12, 30, 20], anchor_id='stray'),
        ],
    )
    bp = sanitize_blueprint(plan, [], (280, 180), src_rgb=image)
    glyph = next(a for a in bp.visual_assets if a.id == 'glyph')
    assert glyph.anchor_id is None and 80 <= glyph.bbox[1] <= 120
    assets, meta = asset_cutout.extract_visual_assets(
        image, bp, {'glyph': 'tile'}, {'tile': {'fill': '216FD3'}}, [], tmp_path, use_matting=False
    )
    badge = next(a for a in assets if a['id'] == 'glyph')
    assert badge['is_composite_widget'] and 'tile' in meta['asset_bundle'].suppressed_shape_ids
    assert badge['bbox'][2] >= 78 and badge['bbox'][3] >= 58
    rgba = np.asarray(Image.open(tmp_path / badge['path']).convert('RGBA'))
    assert np.all(rgba[100 - int(badge['bbox'][1]), 80 - int(badge['bbox'][0])] == 255)
    clone = {**badge, 'id': 'replacement', 'is_composite_widget': False}
    assert asset_cutout.duplicate_badge_icons([clone, badge], bp) == {'replacement'}


def test_invisible_card_and_tight_translucent_text_slot_on_scenery():
    image = np.full((150, 260, 3), 240, np.uint8)
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 0, 260, 150]]),
        shapes=[
            dict(id='empty', role='card', bbox=[25, 80, 190, 45], fill_mode='none'),
            dict(id='slot', role='card', bbox=[25, 25, 185, 40], fill_mode='semi_transparent'),
        ],
        text_blocks=[dict(id='title', parent_id='slot', bbox=[26, 26, 180, 38], explicit_text='Message')],
    )
    plan = sanitize_blueprint(plan, [], (260, 150), src_rgb=image)
    assert 'empty' not in {s.id for s in plan.shapes}
    assert style_measure._preserved_scenery_shells(
        image, rgb_to_lab(image), plan, {'title': 'slot'}, {'slot': {'fill': 'F0F0F0'}}, {}, None
    ) == ['slot']


def test_padded_logo_keeps_wave_pixels_outside_its_alpha(tmp_path):
    yy, xx = np.mgrid[:160, :240]
    source = np.stack([180 + (yy + xx // 6) % 38, 194 + yy % 42, 220 + yy % 22], axis=-1).astype(np.uint8)
    rgba = np.zeros((65, 120, 4), np.uint8)
    rgba[20:40, 32:60] = (15, 66, 190, 255)
    source[60:80, 72:100] = rgba[20:40, 32:60, :3]
    Image.fromarray(rgba).save(tmp_path / 'logo.png')
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate'),
        visual_assets=[dict(id='logo', asset_kind='logo', bbox=[40, 40, 120, 65])],
    )
    for box in [[40, 40, 120, 65], [40, 40, 0, 65]]:
        clean_canvas.build_clean_background(
            source,
            plan,
            {},
            [],
            tmp_path,
            confirmed_asset_ids={'logo'},
            extracted_assets=[dict(id='logo', path='logo.png', bbox=box)],
        )
        cleaned = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
        if box[2]:
            assert np.min(cleaned[62:78, 74:98, 0]) > 140
            mask = np.ones(source.shape[:2], bool)
            mask[57:83, 69:103] = False
            assert np.array_equal(source[mask], cleaned[mask])


def test_scenic_logo_ink_separates_light_waves_from_dark_glyphs():
    image = np.full((100, 210, 3), 244, np.uint8)
    cv2.line(image, (0, 66), (209, 84), (170, 223, 241), 5)
    cv2.ellipse(image, (90, 42), (17, 12), 0, 0, 360, (16, 73, 148), 5)
    rgba, (x, y, w, h) = asset_cutout._scenic_logo_ink(image, (10, 10, 180, 85))
    assert y + h < 66 and x < 78 and x + w > 104
    assert rgba[42 - y, 73 - x, 3] == 255


def test_touching_native_panels_require_glass_or_hero_evidence():
    source = np.full((160, 430, 3), (224, 235, 249), np.uint8)
    shapes, labels = [], []
    for i, (role, mode) in enumerate(
        (('card', 'solid'), ('card', 'linear_gradient'), ('banner', 'solid'), ('section_tag', 'linear_gradient'))
    ):
        x = 12 + 100 * i
        source[90:140, x : x + 100] = (246, 250, 255)
        shapes.append(dict(id=f's{i}', role=role, bbox=[x, 90, 100, 50], fill_mode=mode))
        labels.append(dict(id=f't{i}', parent_id=f's{i}', bbox=[x + 12, 106, 55, 15], explicit_text='Label'))
    # Severe radial mismatch on both banners cannot justify preserving a native tag by itself.
    yy, xx = np.indices((50, 100))
    source[90:140, 212:312, 0] = source[90:140, 312:412, 0] = 110 + 90 * np.cos((xx**2 + yy**2) ** 0.5 / 20)
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 0, 430, 160]]),
        shapes=shapes,
        text_blocks=labels,
    )
    styles = {s.id: dict(fill='FFFFFF') for s in plan.shapes}

    def selected():
        return set(style_measure._preserved_scenery_shells(source, rgb_to_lab(source), plan, {}, styles, {}, None))

    assert selected() == set()
    plan.shapes[3].fill_mode = 'semi_transparent'
    plan.visual_assets.append(VisualAssetSpec(id='figure', asset_kind='hero_cutout', bbox=[212, 16, 100, 100]))
    assert selected() == {'s2', 's3'}
