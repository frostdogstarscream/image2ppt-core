"""Source-bounded reconstruction of faint artwork, UI screenshots and section frames."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.asset_cutout import _extract_icon_zero_clip, _select_seed_components, _trim_photo_border_bands
from product.native_synthesis.blueprint import has_visible_ellipse_surface, sanitize_blueprint
from product.native_synthesis.clean_canvas import _band_smooth_fill_large_holes, _compute_scenic_text_halo_mask, build_clean_background
from product.native_synthesis.contracts import CropRefinementPatch, CVAnchorPack, FailingRegion, NativeSlideBlueprint
from product.native_synthesis.crop_review import run_deterministic_auto_repairs
from product.native_synthesis.cv_anchors import dark_banner_surface_bbox, rgb_to_lab
from product.native_synthesis.one_shot_review import apply_refinement_patch
from product.native_synthesis.style_measure import solve_style_and_layout


def test_screenshot_anchor_does_not_take_another_cards_text():
    original = [170, 35, 275, 250]
    plan = NativeSlideBlueprint(
        shapes=[dict(id='sidebar', role='card', bbox=[5, 35, 150, 250])],
        visual_assets=[dict(id='screen', asset_kind='embedded_ui', bbox=original, anchor_id='screen-region')],
        text_blocks=[dict(id='editable', parent_id='sidebar', ocr_ids=['left'], bbox=[30, 75, 85, 20])],
    )
    pack = CVAnchorPack(image_size=(500, 320), anchors=[dict(id='screen-region', source_bbox=[5, 35, 440, 250])])
    lines = [dict(id='left', text='Funding', bbox=[30, 75, 85, 20]), dict(id='inside', text='Funding', bbox=[200, 75, 85, 20])]
    result = sanitize_blueprint(plan, lines, pack.image_size, anchor_pack=pack)
    assert result.visual_assets[0].bbox == original
    assert result.visual_assets[0].anchor_id is None
    assert [o.ocr_ids for o in result.text_blocks] == [['left']]


def test_container_bounds_stay_on_their_own_row_and_visible_header_surface():
    plan = NativeSlideBlueprint(shapes=[
        dict(id='row1', role='outer_group_frame', bbox=[20, 20, 380, 60], grid_group='rows', anchor_id='cross-row'),
        dict(id='row2', role='outer_group_frame', bbox=[20, 93, 380, 60], grid_group='rows'),
        dict(id='header', role='header_pill', bbox=[25, 180, 260, 44], anchor_id='header-ink'),
        dict(id='good', role='section_tag', bbox=[31, 251, 190, 38], anchor_id='true-edge'),
    ])
    pack = CVAnchorPack(image_size=(420, 300), anchors=[
        dict(id='cross-row', source_bbox=[20, 20, 380, 133]),
        dict(id='header-ink', source_bbox=[55, 187, 195, 28]),
        dict(id='true-edge', source_bbox=[35, 254, 182, 32]),
    ])
    rgb = np.full((300, 420, 3), 250, dtype=np.uint8)
    rgb[180:224, 25:285] = [35, 87, 172]
    rgb[254:286, 35:217] = [75, 107, 141]
    result = sanitize_blueprint(plan, [], pack.image_size, src_rgb=rgb, anchor_pack=pack)
    shapes = {shape.id: shape for shape in result.shapes}
    assert shapes['row1'].bbox == [20, 20, 380, 60] and shapes['row1'].anchor_id is None
    assert shapes['header'].bbox == [25, 180, 260, 44] and shapes['header'].anchor_id is None
    assert shapes['good'].bbox == [35, 254, 182, 32] and shapes['good'].anchor_id == 'true-edge'


def test_dark_header_uses_two_source_edges_but_leaves_neighboring_cards_and_sloping_edges_alone():
    source = np.full((160, 440, 3), 246, np.uint8)
    box = [30, 40, 365, 65]
    source[43:98, 30:395] = [15, 44, 78]
    for x in range(50, 202, 12):
        source[57:80, x:x+5] = 247
    plan = NativeSlideBlueprint(shapes=[
        dict(id='header', role='banner', geometry='round2SameRect', bbox=box, anchor_id='dark-edge'),
        dict(id='neighbor', role='card', geometry='rect', bbox=[30, 111, 365, 32]),
    ])
    pack = CVAnchorPack(image_size=(440,160), anchors=[dict(id='dark-edge', source_bbox=box,
                        category_hint='pill_or_banner', surface_polarity='dark', geometry_hint='roundRect')])
    measured = solve_style_and_layout(source, pack, plan, [], {})
    header = next(s for s in measured['blueprint'].shapes if s.id=='header')
    assert header.bbox == measured['source_bboxes']['header'] == [30, 43, 365, 55]
    assert header.geometry == 'round2SameRect'

    attached = source.copy()
    attached[98:131, 130:395] = [22, 54, 85]
    assert dark_banner_surface_bbox(rgb_to_lab(attached), box) == box
    slanted = source.copy()
    for x in range(30, 395):
        slanted[88 + (x-30)//35:106, x] = 246
    assert dark_banner_surface_bbox(rgb_to_lab(slanted), box) == box
    assert dark_banner_surface_bbox(rgb_to_lab(source), [30, 43, 365, 55]) == [30, 43, 365, 55]


def test_weak_ellipse_is_preserved_but_gradient_without_a_disc_is_rejected():
    canvas = np.full((180, 240, 3), [242, 247, 253], dtype=np.uint8)
    box = [50, 30, 110, 110]
    cv2.circle(canvas, (105, 85), 55, (231, 238, 249), -1)
    cv2.circle(canvas, (105, 85), 17, (41, 102, 181), 3)
    assert has_visible_ellipse_surface(rgb_to_lab(canvas), box)
    plan = NativeSlideBlueprint(shapes=[dict(id='pad', role='circle_badge', geometry='ellipse', bbox=box)])
    assert [s.id for s in sanitize_blueprint(plan, [], (240, 180), src_rgb=canvas).shapes] == ['pad']
    gradient = np.repeat(np.linspace(185, 241, 240, dtype=np.uint8)[None, :, None], 180, axis=0)
    gradient = np.repeat(gradient, 3, axis=2)
    assert not has_visible_ellipse_surface(rgb_to_lab(gradient), box)


def test_high_confidence_ocr_is_preserved_in_all_blueprint_correction_fields():
    plan = NativeSlideBlueprint(
        text_blocks=[
            dict(id='body', ocr_ids=['one'], bbox=[10, 10, 80, 18], explicit_text='专属资源', ocr_correction='专属资源'),
            dict(id='uncertain', ocr_ids=['two'], bbox=[10, 60, 120, 18]),
        ],
        ocr_corrections=[dict(ocr_id='one', corrected_text='专属资源'), dict(ocr_id='two', corrected_text='Road map')],
    )
    lines = [dict(id='one', text='专用系源', bbox=[10, 10, 80, 18], score=.999),
             dict(id='two', text='Rood map', bbox=[10, 60, 120, 18], score=.81)]
    result = sanitize_blueprint(plan, lines, (320, 180))
    assert [(c.ocr_id, c.corrected_text) for c in result.ocr_corrections] == [('two', 'Road map')]
    assert result.text_blocks[0].explicit_text == '专用系源'
    assert result.text_blocks[0].ocr_correction is None
    assert plan.text_blocks[0].explicit_text == '专属资源'


def test_pale_artwork_is_not_severed_by_a_mostly_empty_row():
    canvas = np.full((99, 451, 3), 254, np.uint8)
    cv2.line(canvas, (5, 85), (444, 85), (205, 225, 248), 2)
    cv2.rectangle(canvas, (148, 21), (187, 84), (191, 222, 247), 2)
    cv2.line(canvas, (187, 33), (285, 78), (205, 225, 248), 2)
    _, x, y, w, h = _trim_photo_border_bands(canvas)
    assert (x, y, w, h) == (0, 0, 451, 99)


def test_detached_rays_inside_anchor_are_kept_without_picking_up_neighboring_marks():
    mask = np.zeros((100, 120), bool)
    mask[36:75, 34:64] = True
    mask[21:29, 47:51] = True
    mask[15:21, 73:77] = True
    result = _select_seed_components(mask, (49, 58), max_gap=14, confirmed_box=(24, 16, 67, 82))
    assert result[21:29, 47:51].all()
    assert not result[15:21, 73:77].any()


def test_white_icon_on_dark_header_keeps_verified_rays_and_excludes_nearby_marks():
    rgb = np.full((150, 320, 3), 252, np.uint8)
    rgb[22:130, 12:308] = [65, 105, 187]
    cv2.ellipse(rgb, (83, 92), (22, 22), 0, 180, 360, (255, 255, 255), 4)
    cv2.rectangle(rgb, (59, 95), (107, 102), (255, 255, 255), -1)
    cv2.line(rgb, (83, 52), (83, 61), (255, 255, 255), 3)
    cv2.line(rgb, (73, 41), (73, 47), (255, 255, 255), 3)
    plan = NativeSlideBlueprint(
        shapes=[dict(id='header', role='header_pill', geometry='rect', bbox=[12, 22, 296, 108])],
        visual_assets=[dict(id='icon', asset_kind='icon', parent_id='header', bbox=[47, 50, 72, 67],
                            merge_anchor_ids=['dome', 'ray'])],
    )
    def alpha_for(icon):
        rgba, (x, y, w, h), _ = _extract_icon_zero_clip(
            rgb, rgb_to_lab(rgb), icon, plan, {'icon': 'header'}, {'header': plan.shapes[0]},
            {'header': {'fill': '4169BB'}}, np.zeros(rgb.shape[:2], bool), [], [],
        )
        alpha = np.zeros(rgb.shape[:2], np.uint8)
        alpha[y:y+h, x:x+w] = rgba[..., 3]
        return alpha

    verified = alpha_for(plan.visual_assets[0])
    assert (verified[52:62, 83] > 200).all()
    assert not verified[40:47, 72:75].any()
    unverified = alpha_for(plan.visual_assets[0].model_copy(update={'merge_anchor_ids': []}))
    assert not unverified[52:62, 83].any()


def test_unrelated_repairs_preserve_measured_gradient_and_solid_resample_requires_pixel_evidence():
    rgb = np.full((160, 460, 3), 249, np.uint8)
    blue, cyan = (4, 72, 158), (45, 185, 245)
    rgb[28:88, 20:390] = np.linspace(blue, cyan, 370)[None].round().astype(np.uint8)
    plan = NativeSlideBlueprint(shapes=[
        dict(id='header', role='header_pill', geometry='rect', bbox=[20, 28, 370, 60],
             fill_color='09549F', fill_mode='linear_gradient', gradient_angle_deg=0),
        dict(id='other', role='accent_bar', bbox=[30, 120, 160, 8], fill_color='DDDDDD'),
    ])
    pack = CVAnchorPack(image_size=(460, 160))
    solved = solve_style_and_layout(rgb, pack, plan, [], {})
    active = solved['shape_styles']['header']['fill_gradient']
    assert active['stops'][0]['color'] != active['stops'][-1]['color']
    unrelated = CropRefinementPatch(verdict='REVISE', shape_patches=[dict(id='other', fill_color='F9F9F9')])
    updated, _ = apply_refinement_patch(rgb, solved, unrelated, [], {}, anchor_pack=pack)
    assert updated['shape_styles']['header']['fill_gradient'] == active

    failure = FailingRegion(region_id='r', bbox=plan.shapes[0].bbox, object_ids=['header'],
                            triggers=['high_object_visual_error'], mae=30)
    patch, _ = run_deterministic_auto_repairs(rgb, solved, [failure], pack)
    assert not any(p.id == 'header' and p.fill_color for p in patch.shape_patches)
    flat = rgb.copy()
    flat[28:88, 20:390] = [45, 185, 245]
    patch, _ = run_deterministic_auto_repairs(flat, solved, [failure], pack)
    assert any(p.id == 'header' and p.fill_color == '2DB9F5' for p in patch.shape_patches)


def test_large_scenic_text_keeps_the_horizon_outside_its_strokes():
    img = np.full((220, 440, 3), [223, 238, 254], np.uint8)
    img[141:] = [203, 229, 250]
    cv2.rectangle(img, (115, 68), (138, 128), [13, 43, 96], -1)
    mask = _compute_scenic_text_halo_mask(img, rgb_to_lab(img), [95, 45, 210, 91], 91)
    assert mask[75:127, 119:133].all()
    assert not mask[141:147, 113:141].any()


def test_flat_band_infill_does_not_flatten_visible_local_color_step_at_hole():
    back = np.full((240, 560, 3), [218, 236, 252], np.uint8)
    back[119:124] = [192, 222, 245]
    mask = np.zeros(back.shape[:2], bool)
    mask[78:173, 100:448] = True
    input_rgb = back.copy()
    input_rgb[mask] = 32
    filled, remaining = _band_smooth_fill_large_holes(input_rgb, mask, mask)
    assert remaining[121, 104]
    assert np.array_equal(filled[121, 98], back[121, 98])
    uniform = np.full_like(back, [218, 236, 252])
    covered = uniform.copy()
    covered[mask] = 32
    restored, remaining = _band_smooth_fill_large_holes(covered, mask, mask)
    assert not remaining.any() and np.array_equal(restored, uniform)


def test_declared_scenery_survives_object_growth_and_model_dilation(tmp_path):
    image = np.full((220, 430, 3), 250, np.uint8)
    for start in range(0, 30, 7):
        cv2.line(image, (0, 157+start), (260, 125+start), (208, 228, 247), 3)
    image[78:133, 24:385] = [56, 109, 172]
    plan = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 115, 320, 84]]),
        shapes=[dict(id='banner', bbox=[24, 78, 361, 55], role='banner')],
    )
    def fill(rgb, mask):
        output = rgb.copy()
        output[mask] = 250
        return output
    result = build_clean_background(image, plan, {}, [], tmp_path, lama_client=fill,
                                    masks={'static_master_mask': np.zeros(image.shape[:2], bool)})
    clean = np.array(Image.open(tmp_path / result['asset_path']).convert('RGB'))
    assert np.array_equal(clean[143:196, :300], image[143:196, :300])
    assert np.linalg.norm(clean[125, 150].astype(float) - image[125, 150]) > 30


def test_clean_plate_owns_aa_but_preserves_nearby_icons_and_close_cards(tmp_path):
    for gap in (8, 10, 14, 20):
        src = np.full((128, 256, 3), 255, np.uint8)
        for x in range(28, 128):
            fill = np.array([25, x, 180])
            src[38:68, x] = fill
            for delta, opacity in enumerate((0.55, 0.22), 1):
                src[38 - delta, x] = src[67 + delta, x] = np.rint(fill * opacity + 255 * (1 - opacity))
        src[74:94, 28:128] = [22, 66, 160]
        ix = 128 + gap
        src[42:68, ix : ix + 26] = [221, 0, 40]
        bbox = [ix, 42, 26, 26]
        # Alternate between an unregistered residual and an unextracted asset,
        # including a late erase request which overlaps the declared icon.
        declared = gap in (10, 20)
        extra = np.zeros(src.shape[:2], bool)
        if declared:
            extra[42:68, ix : ix + 26] = True
        bp = NativeSlideBlueprint(
            background={'mode': 'scenery_cleanplate', 'primary_color': 'FFFFFF'},
            shapes=[
                dict(id='pill', role='header_pill', bbox=[28, 38, 100, 30]),
                dict(id='card', role='card', bbox=[28, 72, 100, 22]),
            ],
            visual_assets=[dict(id='red', asset_kind='icon', bbox=bbox)] if declared else [],
        )
        result = build_clean_background(
            src,
            bp,
            {},
            [],
            tmp_path,
            confirmed_asset_ids=set(),
            extra_erase_mask=extra,
            master_plate=np.full_like(src, 255),
        )
        clean = np.asarray(Image.open(tmp_path / result['asset_path']))
        assert np.array_equal(clean[42:68, ix : ix + 26], src[42:68, ix : ix + 26])
        assert clean[36:94, 30:126].min() == 255


def test_rounded_gradient_edge_ramp_tracks_curved_normals(tmp_path):
    rgb = np.full((135, 240, 3), 255, np.uint8)
    y, x = np.indices(rgb.shape[:2])
    distance = np.hypot(np.maximum(abs(x + 0.5 - 108) - 48, 0), y + 0.5 - 62) - 16
    opacity = np.clip(1 - distance / 2.0, 0, 1)
    fill = np.stack([x * 0.45 + 22, x * 0.15 + 100, np.full_like(x, 162)], axis=2)
    rgb[:] = np.rint(255 + (fill - 255) * opacity[:, :, None])
    rgb[48:74, 180:206] = [230, 25, 65]
    bp = NativeSlideBlueprint(
        background={'mode': 'scenery_cleanplate', 'primary_color': 'FFFFFF'},
        shapes=[
            dict(id='pill', role='header_pill', geometry='roundRect', bbox=[44, 46, 128, 32], corner_radius_px=16)
        ],
    )
    result = build_clean_background(
        rgb, bp, {'pill': {'corner_radius_px': 16}}, [], tmp_path, master_plate=np.full_like(rgb, 255)
    )
    clean = np.asarray(Image.open(tmp_path / result['asset_path']))
    assert np.array_equal(clean[48:74, 180:206], rgb[48:74, 180:206])
    assert np.max(np.abs(clean[opacity > 0.05].astype(int) - 255)) == 0


def test_connected_overhang_is_cleaned_without_claiming_nearby_icon(tmp_path):
    source = np.full((112, 212, 3), 255, np.uint8)
    source[35:76, 26:143] = [25, 90, 190]
    source[32:58, 151:177] = [220, 20, 35]
    shape = dict(id='tag', role='section_tag', geometry='homePlate', bbox=[32, 39, 104, 31])
    bp = NativeSlideBlueprint(background={'mode': 'scenery_cleanplate'}, shapes=[shape])
    result = build_clean_background(source, bp, {}, [], tmp_path, master_plate=np.full_like(source, 255))
    clean = np.asarray(Image.open(tmp_path / result['asset_path']))
    assert clean[35:76, 26:143].min() == 255
    assert np.array_equal(clean[32:58, 151:177], source[32:58, 151:177])


def test_native_shadow_with_empty_record_still_cleans_observed_tail(tmp_path):
    source = np.full((124, 186, 3), 255, np.uint8)
    source[35:80, 35:145] = 226
    for index, shade in enumerate((236, 239, 243, 247, 250)):
        source[80 + index, 35:145] = shade
    bp = NativeSlideBlueprint(background={'mode': 'scenery_cleanplate'}, shapes=[
        dict(id='card', role='card', bbox=[35, 35, 110, 45], geometry='rect', has_shadow=True)])
    empty = {'roi_bbox': (35, 35, 0, 0), 'local_bool_mask': np.empty((0, 0), bool)}
    result = build_clean_background(source, bp, {'card': {'shadow': {'blur_px': 8}}}, [], tmp_path,
                                    decorations={'card': empty}, master_plate=np.full_like(source, 255))
    clean = np.array(Image.open(tmp_path / result['asset_path']))
    assert clean[80:84, 40:140].min() == 255


def test_parallel_stroke_beyond_white_slit_is_owned_only_by_outlined_frame(tmp_path):
    source = np.full((120, 240, 3), 255, np.uint8)
    source[74:76, 30:190] = [40, 115, 190]
    source[70:96, 198:224] = [40, 115, 190]
    bp = NativeSlideBlueprint(background={'mode': 'scenery_cleanplate'}, shapes=[
        dict(id='frame', role='outer_group_frame', bbox=[30, 24, 160, 48], stroke_color='2873BE')])
    result = build_clean_background(source, bp, {}, [], tmp_path, master_plate=np.full_like(source, 255))
    clean = np.array(Image.open(tmp_path / result['asset_path']))
    assert clean[74:76, 30:190].min() == 255
    assert np.array_equal(clean[70:96, 198:224], source[70:96, 198:224])


def test_highlight_cannot_bleed_into_scenic_text_band():
    from product.native_synthesis.clean_canvas import _fill_highlight_text_bands

    image = np.full((70, 180, 3), (40, 110, 180), np.uint8)
    image[10:22] = 255
    holes = np.zeros(image.shape[:2], bool)
    holes[27:35, 38:144] = True
    image[holes] = 255
    _fill_highlight_text_bands(image, holes, holes.copy(), [[32, 24, 120, 15]])
    assert not holes.any()
    assert (image[27:35, 38:144] == [40, 110, 180]).all() and image[10:22].min() == 255


def test_visually_similar_ocr_fix_at_point_98_preserves_numbers():
    from product.native_synthesis.blueprint import _is_valid_ocr_typo_fix

    raw, correct = '\u4e13\u5c5e\u7cfb\u6e90', '\u4e13\u5c5e\u8d44\u6e90'
    assert _is_valid_ocr_typo_fix(raw, correct, score=0.98)
    assert _is_valid_ocr_typo_fix(raw, correct, score=1.0)
    assert not _is_valid_ocr_typo_fix(raw[2:], correct[2:], score=1.0)
    assert not _is_valid_ocr_typo_fix('Read', 'Road', score=1.0)
    assert not _is_valid_ocr_typo_fix(raw+'1', correct+'2', score=1.0)
    assert not _is_valid_ocr_typo_fix(raw + '12', correct + '13', score=0.98)


def test_layerd_cannot_restore_foreground_even_with_matching_upper_alpha(tmp_path):
    import json
    from product.native_synthesis.clean_canvas import _try_layerd_base_fill

    source = np.full((150, 230, 3), 253, np.uint8)
    source[35:115, 20:122] = [22, 30, 48]
    source[35:53, 143:210] = [24, 172, 128]
    cv2.circle(source, (164, 80), 14, (12, 140, 97), -1)
    bp = NativeSlideBlueprint(
        background={'mode': 'scenery_cleanplate'},
        visual_assets=[
            dict(id='view', asset_kind='embedded_ui', bbox=[20, 35, 102, 80]),
            dict(id='icon', asset_kind='icon', bbox=[150, 66, 29, 29]),
        ],
        shapes=[dict(id='header', role='header_pill', bbox=[143, 35, 67, 18])],
    )
    mask = (source != 253).any(axis=2)
    Image.fromarray(source).convert('RGBA').save(tmp_path / 'base.png')
    Image.fromarray(np.dstack((source, mask.astype(np.uint8) * 255))).save(tmp_path / 'upper.png')
    (tmp_path / 'manifest.json').write_text(
        json.dumps({'layers': [{'file': 'base.png', 'z': 0}, {'file': 'upper.png', 'z': 1}]})
    )
    _, remaining = _try_layerd_base_fill(source, mask, tmp_path)
    assert np.array_equal(remaining, mask)
    result = build_clean_background(source, bp, {}, [], tmp_path, layer_dir=tmp_path)
    cleaned = np.asarray(Image.open(tmp_path / result['asset_path'])).astype(float)
    for roi in [cleaned[35:115, 20:122], cleaned[35:53, 143:210], cleaned[66:95, 150:179]]:
        assert np.abs(roi - 253).mean() <= 5
    Image.fromarray(np.full_like(source, 253)).convert('RGBA').save(tmp_path / 'base.png')
    _, remaining = _try_layerd_base_fill(source, mask, tmp_path)
    assert not remaining.any()


def test_extracted_cutout_expansion_cleans_detached_component(tmp_path):
    from product.native_synthesis.contracts import AssetBundle
    from product.native_synthesis.pipeline import _run_stage3_clean_canvas, _compute_foreground_footprint

    source = np.full((90, 180, 3), 255, np.uint8)
    source[30:52, 28:50] = (25, 110, 200)
    source[32:48, 92:106] = (25, 110, 200)
    original = [28, 30, 22, 22]
    bp = NativeSlideBlueprint(
        background={'mode': 'scenery_cleanplate'},
        visual_assets=[dict(id='mark', asset_kind='icon', bbox=original)],
    )
    measured = {'blueprint': bp, 'shape_styles': {}, 'source_bboxes': {'mark': original}}
    bundle = AssetBundle(assets=[{'id': 'svec-mark', 'bbox': [28, 30, 78, 22]}])
    result = _run_stage3_clean_canvas(
        source, measured, [], tmp_path, rel_out_path='clean.png', asset_bundle=bundle
    )
    assert _compute_foreground_footprint(source, measured, bundle)[32:48, 92:106].all()
    assert np.asarray(Image.open(tmp_path / result['asset_path']))[32:48, 92:106].min() >= 250
    assert measured['source_bboxes'] == {'mark': [28, 30, 22, 22]}


def test_quick_mask_keeps_interior_panel_but_not_edge_spanning_wash(monkeypatch):
    from product.native_synthesis import cv_anchors

    rgb = np.full((100, 200, 3), 255, np.uint8)
    monkeypatch.setattr(
        cv_anchors,
        '_estimate_canvas_field_lab',
        lambda image, lab, excluded_mask: (
            None,
            np.broadcast_to(rgb_to_lab(np.array([255, 255, 255])), lab.shape),
            None,
            np.zeros(image.shape[:2], bool),
            None,
        ),
    )
    rgb[6:94, 9:191] = 40
    assert cv_anchors._quick_interior_fg_mask(rgb, rgb_to_lab(rgb), [])[50, 100]
    rgb[:] = 255
    rgb[:80] = 40
    assert not cv_anchors._quick_interior_fg_mask(rgb, rgb_to_lab(rgb), [])[50, 100]


def test_scenic_caption_repair_preserves_gradient_and_real_highlight(tmp_path, monkeypatch):
    from product.native_synthesis import clean_canvas

    ramp = np.rint(np.linspace(185, 225, 240)).astype(np.uint8)
    sky = np.tile(np.stack([ramp, ramp+10, ramp+23], axis=1), (128, 1, 1))
    sky[58:62] = (237, 242, 252)
    source = sky.copy()
    source[42:84, 80:88] = (14, 36, 77)
    source[44:50, 74:91] = (14, 36, 77)  # serif extends six pixels left
    source[42:84, 108:116] = (14, 36, 77)
    source[45:54, 119:125] = (20, 40, 80)  # adjacent, independently owned logo
    expected = sky.copy()
    expected[45:54, 119:125] = source[45:54, 119:125]
    blueprint = NativeSlideBlueprint(
        background=dict(mode='scenery_cleanplate'),
        visual_assets=[dict(id='mark', asset_kind='logo', bbox=[119,45,6,9])],
        text_blocks=[dict(id='caption', bbox=[80,42,36,42], explicit_text='IH')],
    )
    calls = []
    def bad_fill(rgb, mask):
        calls.append(mask.copy())
        rgb[mask] = (53, 63, 83)
        rgb[64:70][mask[64:70]] = 255
        return rgb

    for name in ('_smooth_fill_components', '_band_smooth_fill_large_holes'):
        monkeypatch.setattr(clean_canvas, name, lambda image, remaining, erased: (image, remaining))
    result = build_clean_background(source, blueprint, {}, [], tmp_path, lama_client=bad_fill,
                                    confirmed_asset_ids=set())
    clean = np.array(Image.open(tmp_path/result['asset_path']).convert('RGB'))
    assert calls and calls[0][46,74]
    assert np.array_equal(clean[45:54,119:125], expected[45:54,119:125])
    assert np.abs(clean.astype(float)-expected).max() <= 6


def test_text_strokes_reject_pattern_only_visible_inside_master_holes():
    from product.native_synthesis.clean_canvas import _try_donor_fill

    source = np.full((72, 120, 3), 208, np.uint8)
    mask = np.zeros(source.shape[:2], bool)
    mask[24:49, 40:52] = True
    master = source.copy()
    master[24:49:2, 40:52] = 145
    source[mask] = 50
    for kwargs in (dict(master_plate=master), {}):
        _, rem = _try_donor_fill(source, mask, [master, master], scenic_text_mask=mask, **kwargs)
        assert np.array_equal(rem, mask)
    _, rem = _try_donor_fill(source, mask, [], master_plate=np.full_like(source, 208), scenic_text_mask=mask)
    assert not rem.any()


def test_textured_postpass_repairs_original_ink_and_respects_protected_pixels():
    from product.native_synthesis.clean_canvas import _repair_under_text_residuals

    rows, cols = np.indices((96, 140))
    texture = np.where((cols//4 + rows//4) % 2, 135, 196).astype(np.uint8)
    source = np.repeat(texture[...,None], 3, axis=2)
    source[44:51, 62:68] = 17
    work = source.copy()
    hole = np.zeros(texture.shape, bool)
    hole[46:51,62:68] = True
    protected = np.zeros_like(hole)
    protected[44:46,62:64] = True
    supplied = []
    def repaint(patch, mask):
        supplied.append(mask.sum())
        patch[mask] = 162
        return patch
    _repair_under_text_residuals(work, rgb_to_lab(source), [([60,42,12,12], rgb_to_lab([17,17,17]), hole[42:54,60:72])],
                                 hole, protected, hole, repaint)
    assert supplied and (work[46:51,62:68] == 162).all()
    assert np.array_equal(source[protected], work[protected])
    assert np.array_equal(source[:36], work[:36])


def test_single_cjk_proofread_survives_measurement_without_mutating_ocr():
    from product.native_synthesis.contracts import CVAnchorPack
    from product.native_synthesis.style_measure import solve_style_and_layout

    raw, corrected = '\u4e13\u5c5e\u7cfb\u6e90', '\u4e13\u5c5e\u8d44\u6e90'
    lines = [dict(id='ink', text=raw, bbox=[30,30,90,18], score=1.0)]
    plan = NativeSlideBlueprint(text_blocks=[dict(id='body', ocr_ids=['ink'], bbox=lines[0]['bbox'])],
                                ocr_corrections=[dict(ocr_id='ink', corrected_text=corrected)])
    blueprint = sanitize_blueprint(plan, lines, (180,100))
    measured = solve_style_and_layout(np.full((100,180,3), 240, np.uint8),
                                      CVAnchorPack(image_size=(180,100)), blueprint, lines, {})
    assert measured['text_nodes'][0]['text'] == corrected
    assert lines[0]['text'] == raw
