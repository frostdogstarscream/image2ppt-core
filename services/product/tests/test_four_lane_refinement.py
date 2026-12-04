from product.native_synthesis.blueprint import _correct_domain_ocr
import hashlib
import zipfile
import numpy as np
import cv2
from PIL import Image
from product.native_synthesis import style_measure as sm
from product.native_synthesis.contracts import NativeSlideBlueprint
from product.native_synthesis.cv_anchors import rgb_to_lab
from product.native_synthesis.synthesizer import synthesize_slide_ir
from product.native_synthesis.compiler_bridge import compile_slide_irs
import pytest
from product.native_synthesis.contracts import CVAnchorPack, CVAnchor, FailingRegion, CropRefinementPatch, ShapePatch


def test_deoverlap_normalizes_left_right_and_keeps_original_floor():
    left = node('left', 'ABCDEFGHABCDEFGH', [10, 22, 108, 28], 20)
    left['wrap'] = False
    left['paragraphs'] = [{'font': {'size_pt': 20}, 'runs': [{'font': {'size_pt': 20}}]}]
    right = node('right', 'End', [122, 20, 65, 28], 20)
    for _ in range(4):
        sm._deoverlap_sibling_texts([left, right], (200, 100))
    assert right['bbox'][0] == 131
    assert left['font']['size_pt'] == pytest.approx(15.6)
    assert left['paragraphs'][0]['font']['size_pt'] == left['font']['size_pt']
    assert left['paragraphs'][0]['runs'][0]['font']['size_pt'] == left['font']['size_pt']


def test_multiline_width_and_left_parent_limit():
    left = node('left', 'ABCD\nABCD', [10, 22, 108, 28], 20)
    left['wrap'] = False
    right = node('right', 'End', [122, 20, 65, 28], 20)
    sm._deoverlap_sibling_texts([left, right], (200, 100))
    assert left['font']['size_pt'] == 20
    left['text'] = 'ABCDEFGH'
    bp = NativeSlideBlueprint(shapes=[dict(id='parent', role='card', bbox=[0, 0, 120, 100])])
    sm._deoverlap_sibling_texts([left, right], (220, 100), bp=bp, parent_of={'left': 'parent'})
    assert left['bbox'][0] + left['bbox'][2] <= 116


@pytest.mark.parametrize('stacked', [False, True])
@pytest.mark.parametrize('declared', [False, True])
def test_outer_frame_does_not_claim_neighbors_header(stacked, declared):
    frames = ([30, 80, 600, 150], [30, 240, 600, 150]) if stacked else ([20, 120, 360, 300], [400, 120, 360, 300])
    child = [180, 228, 300, 32] if stacked else [330, 140, 120, 40]
    bp = NativeSlideBlueprint(shapes=[
        dict(id='first', role='outer_group_frame', bbox=frames[0]),
        dict(id='second', role='outer_group_frame', bbox=frames[1]),
        dict(id='header', role='header_pill' if stacked else 'banner', parent_id='second' if declared else None, bbox=child),
    ])
    source = np.full((500, 800, 3), 245, np.uint8)
    result = sm.solve_style_and_layout(source, CVAnchorPack(image_size=(800, 500)), bp, [], {})
    first, second = [next(s for s in result['blueprint'].shapes if s.id == ident) for ident in ('first', 'second')]
    axis = 1 if stacked else 0
    assert first.bbox[axis] + first.bbox[axis + 2] <= second.bbox[axis]


def test_frame_consensus_is_independent_of_mutation_order():
    source = np.full((450, 800, 3), 245, np.uint8)
    bp = NativeSlideBlueprint(shapes=[
        dict(id='a', role='outer_group_frame', bbox=[30, 20, 720, 160]),
        dict(id='b', role='outer_group_frame', bbox=[40, 230, 670, 160]),
    ])
    result = sm.solve_style_and_layout(source, CVAnchorPack(image_size=(800, 450)), bp, [], {})
    boxes = [s.bbox for s in result['blueprint'].shapes]
    assert boxes[0][0] == boxes[1][0] == 35
    assert boxes[0][0] + boxes[0][2] == boxes[1][0] + boxes[1][2] == 730


@pytest.mark.parametrize('locked', [False, True])
def test_nonwrapping_near_neighbor_respects_font_lock(locked):
    a = node('left', 'ABCDEFGH', [10, 20, 108, 28], 20)
    a['wrap'] = False
    b = node('right', 'End', [122, 20, 65, 28], 20)
    sm._deoverlap_sibling_texts([a, b], (200, 100), locked_fields={'left': {'size_pt'}} if locked else {})
    assert b['bbox'][0] <= 131
    assert a['font']['size_pt'] == 20 if locked else a['font']['size_pt'] < 20


@pytest.mark.parametrize('locked', [False, True])
def test_isolated_measured_shadow_is_removed_unless_locked(locked):
    bp = NativeSlideBlueprint(shapes=[dict(id=f'c{i}', role='card', grid_group='row', bbox=[20+i*100, 20, 80, 60]) for i in range(3)])
    styles = {s.id: {'fill': 'EEEEEE'} for s in bp.shapes}
    styles['c1']['shadow'] = {'color': '002FDE', 'opacity': .98}
    sm._unify_grid_styles(bp.shapes, styles, locked_fields={'c1': {'shadow'}} if locked else {})
    assert ('shadow' in styles['c1']) == locked


@pytest.mark.parametrize('role,geometry,box,protected', [
    ('connector_arrow', 'rightArrow', [20, 20, 50, 25], True),
    ('accent_bar', 'rect', [20, 20, 100, 8], True),
    ('arrow_tag', 'leftArrow', [20, 20, 50, 25], True),
    ('arrow_tag', 'downArrow', [20, 20, 25, 50], True),
    ('arrow_tag', 'homePlate', [20, 20, 50, 25], True),
    ('card', 'rect', [20, 20, 100, 60], False),
])
def test_plain_fill_resample_preserves_thin_foreground(role, geometry, box, protected):
    from product.native_synthesis.crop_review import run_deterministic_auto_repairs
    bp = NativeSlideBlueprint(shapes=[dict(id='shape', role=role, geometry=geometry, bbox=box, fill_color='7091DC')])
    source = np.full((120, 180, 3), 245, np.uint8)
    region = FailingRegion(region_id='r', bbox=box, triggers=['high_object_visual_error'], object_ids=['shape'])
    patch, _ = run_deterministic_auto_repairs(source, dict(blueprint=bp, shape_styles={'shape': {'fill': '7091DC'}}), [region], None)
    fills = [p.fill_color for p in patch.shape_patches if p.fill_color]
    assert not fills if protected else fills


@pytest.mark.parametrize('badge', [False, True])
def test_enclosed_corner_number_detaches_only_from_body(tmp_path, badge):
    source = tmp_path / 'source.png'
    Image.new('RGB', (400, 300), 'white').save(source)
    bp = NativeSlideBlueprint(shapes=[dict(id='host', role='circle_badge' if badge else 'card',
        geometry='ellipse' if badge else 'rect', bbox=[350, 270, 40, 30] if badge else [20, 150, 380, 150])])
    measured = dict(blueprint=bp, text_nodes=[node('page', '15', [360, 275, 20, 20], 12)],
                    parent_of={'page': 'host'}, host_of={'page': 'host'}, shape_styles={})
    ir, _ = synthesize_slide_ir(source, hashlib.sha256(source.read_bytes()).hexdigest(), (400, 300), (400, 300), measured, {'color': 'FFFFFF'}, out_dir=tmp_path)
    grouped = any('page' in g['member_ids'] for g in ir.get('groups', []))
    assert grouped == badge


def test_layerd_flat_hole_does_not_copy_residual_icon(tmp_path):
    import json
    from product.native_synthesis.clean_canvas import _try_layerd_base_fill
    source = np.full((100, 100, 3), 240, np.uint8)
    source[30:70, 30:70] = 20
    base = np.full((100, 100, 4), 240, np.uint8)
    base[..., 3] = 255
    base[45:55, 45:55, :3] = (232, 224, 240)
    Image.fromarray(base).save(tmp_path / 'base.png')
    (tmp_path / 'manifest.json').write_text(json.dumps({'layers': [{'z': 0, 'file': 'base.png'}]}))
    mask = np.zeros((100, 100), bool)
    mask[30:70, 30:70] = True
    from product.native_synthesis.clean_canvas import _consistent_donor_interior
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~mask
    assert _consistent_donor_interior(base[..., :3], mask, ring, (30, 30, 40, 40))
    _, remaining = _try_layerd_base_fill(source, mask, tmp_path)
    assert remaining[45:55, 45:55].all()


@pytest.mark.parametrize('has_line', [False, True])
def test_removed_shadow_discards_only_shadow_erasure_support(monkeypatch, has_line):
    original = sm.measure_decoration
    def measure(rgb, shape, blueprint, ink, style, previous=None, locks=None):
        record = original(rgb, shape, blueprint, ink, style, previous, locks)
        if shape.id == 'middle':
            style['shadow'] = {'color': '002FDE', 'opacity': .98}
            record['shadow'] = dict(style['shadow'])
            record['fitted_shadow'] = True
            record['local_bool_mask'] = np.ones((10, 10), bool)
            record['roi_bbox'] = (0, 0, 10, 10)
            if has_line:
                style['line'] = {'color': '444444', 'width_pt': 1}
                record['line'] = dict(style['line'])
        return record
    monkeypatch.setattr(sm, 'measure_decoration', measure)
    bp = NativeSlideBlueprint(shapes=[dict(id=name, role='card', grid_group='row', bbox=[20+index*180, 30, 150, 80])
        for index, name in enumerate(('first', 'middle', 'last'))])
    result = sm.solve_style_and_layout(np.full((150, 570, 3), 245, np.uint8), CVAnchorPack(image_size=(570, 150)), bp, [], {})
    assert not result['shape_styles']['middle'].get('shadow')
    record = result['decorations']['middle']
    assert bool(record['local_bool_mask'].any()) == has_line
    if not has_line:
        assert record['roi_bbox'] == (0, 0, 0, 0)


@pytest.mark.parametrize('added', [False, True])
@pytest.mark.parametrize('anchor_has_content', [False, True])
def test_divider_guard_checks_resolved_anchor(added, anchor_has_content):
    from product.native_synthesis.one_shot_review import apply_refinement_patch
    content_box, empty_box = [30, 35, 100, 30], [140, 75, 100, 30]
    anchor_box = content_box if anchor_has_content else empty_box
    proposed_box = empty_box if anchor_has_content else content_box
    bp = NativeSlideBlueprint(shapes=[dict(id='divider', role='divider_line', geometry='line', fill_mode='none', bbox=[20, 30, 220, 2])],
        text_blocks=[dict(id='text', explicit_text='Label', bbox=[40, 40, 60, 20])])
    pack = CVAnchorPack(image_size=(260, 130), anchors=[CVAnchor(id='anchor', source_bbox=anchor_box)])
    fields = dict(anchor_id='anchor', bbox=proposed_box, geometry='roundRect', fill_color='7091DC')
    patch = CropRefinementPatch(verdict='REVISE',
        added_shapes=[dict(id='accent', parent_id='divider', role='accent_bar', **fields)] if added else [],
        shape_patches=[] if added else [ShapePatch(id='divider', **fields)])
    result, _ = apply_refinement_patch(np.full((130, 260, 3), 245, np.uint8),
        dict(blueprint=bp, text_nodes=[], shape_styles={}, parent_of={}), patch, [], {}, anchor_pack=pack)
    if added:
        assert any(s.id == 'accent' for s in result['blueprint'].shapes) == anchor_has_content
    else:
        assert (result['blueprint'].shapes[0].geometry == 'roundRect') == anchor_has_content


@pytest.mark.parametrize('none_value', ['none', 'NONE'])
def test_divider_none_fill_is_case_insensitive(none_value):
    from product.native_synthesis.one_shot_review import apply_refinement_patch
    bp = NativeSlideBlueprint(shapes=[dict(id='divider', role='divider_line', geometry='line', fill_mode='none', bbox=[20, 30, 200, 2])])
    patch = CropRefinementPatch(verdict='REVISE', shape_patches=[ShapePatch(id='divider', fill_color=none_value)])
    result, _ = apply_refinement_patch(np.full((100, 260, 3), 245, np.uint8),
        dict(blueprint=bp, text_nodes=[], shape_styles={}, parent_of={}), patch, [], {})
    assert not any('empty_divider_fill' in item for item in result.get('rejected_patch_items', []))


@pytest.mark.parametrize('truncated', [False, True])
def test_anchor_preserves_child_edges_even_when_center_fits(truncated):
    source = np.full((220, 600, 3), 245, np.uint8)
    bp = NativeSlideBlueprint(shapes=[
        dict(id='outer', role='card', bbox=[20, 20, 560, 180], anchor_id='anchor'),
        dict(id='child', role='subcard', parent_id='outer', bbox=[380, 50, 180, 100]),
    ])
    anchor = CVAnchor(id='anchor', source_bbox=[20, 20, 470 if truncated else 560, 180])
    from product.native_synthesis.blueprint import sanitize_blueprint
    pack = CVAnchorPack(image_size=(600, 220), anchors=[anchor])
    bp = sanitize_blueprint(bp, [], (600, 220), anchor_pack=pack)
    result = sm.solve_style_and_layout(source, pack, bp, [], {})
    outer = next(s for s in result['blueprint'].shapes if s.id == 'outer')
    assert (outer.anchor_id is None) == truncated
    assert outer.bbox[0] + outer.bbox[2] >= 560


@pytest.mark.parametrize('merged', [False, True])
def test_circle_anchor_rejects_vertical_double_circle(merged):
    source = np.full((200, 200, 3), 245, np.uint8)
    bp = NativeSlideBlueprint(shapes=[
        dict(id='first', role='circle_badge', geometry='ellipse', bbox=[30, 30, 50, 50], anchor_id='anchor'),
        dict(id='second', role='circle_badge', geometry='ellipse', bbox=[30, 85, 50, 50]),
    ])
    anchor = CVAnchor(id='anchor', source_bbox=[30, 30, 50, 105 if merged else 50])
    from product.native_synthesis.blueprint import sanitize_blueprint
    pack = CVAnchorPack(image_size=(200, 200), anchors=[anchor])
    bp = sanitize_blueprint(bp, [], (200, 200), anchor_pack=pack)
    result = sm.solve_style_and_layout(source, pack, bp, [], {})
    first = next(s for s in result['blueprint'].shapes if s.id == 'first')
    assert (first.anchor_id is None) == merged
    assert first.bbox[2] <= 51 and first.bbox[3] <= 51


@pytest.mark.parametrize('locked', [False, True])
def test_stacked_outer_frames_rescue_truncated_right_edge(locked):
    source = np.full((600, 800, 3), 245, np.uint8)
    bp = NativeSlideBlueprint(shapes=[dict(id=f'frame{i}', role='outer_group_frame',
        bbox=[30, 20 + i*190, 610 if i == 1 else 720, 160]) for i in range(3)])
    result = sm.solve_style_and_layout(source, CVAnchorPack(image_size=(800, 600)), bp, [], {},
        locked_fields={'frame1': {'bbox'}} if locked else {})
    frame = next(s for s in result['blueprint'].shapes if s.id == 'frame1')
    assert frame.bbox[2] == (610 if locked else 720)


def test_childless_divider_cannot_become_filled_card():
    from product.native_synthesis.one_shot_review import apply_refinement_patch
    bp = NativeSlideBlueprint(shapes=[dict(id='divider', role='divider_line', geometry='line', fill_mode='none', bbox=[20, 30, 200, 2])])
    measured = dict(blueprint=bp, text_nodes=[], shape_styles={}, parent_of={})
    patch = CropRefinementPatch(verdict='REVISE', shape_patches=[ShapePatch(id='divider', geometry='roundRect', fill_color='7091DC')])
    result, changed = apply_refinement_patch(np.full((100, 260, 3), 245, np.uint8), measured, patch, [], {})
    assert result['blueprint'].shapes[0].geometry == 'line'


@pytest.mark.parametrize('tinted', [False, True])
def test_shadow_fit_never_amplifies_bright_channel_noise(tinted):
    rgb = np.full((210, 280, 3), (245, 248, 252), np.uint8)
    rgb[76:132, 72:208] = (228, 231, 235)
    rgb[77:131, 73:207] = 248
    for offset, strength in enumerate((.5, .35, .2, .1, .04)):
        delta = np.array((-24, -18, 3) if tinted else (-24, -24, -24)) * strength
        rgb[132 + offset, 74:206] = np.array((245, 248, 252)) + delta
    bp = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[72, 76, 136, 56])])
    style = {'fill': 'F8F8F8'}
    sm.measure_decoration(rgb, bp.shapes[0], bp, np.zeros(rgb.shape[:2], bool), style)
    shadow = style.get('shadow')
    assert (shadow is None) == tinted
    if not tinted:
        assert shadow['opacity'] <= .65
        color = np.array(list(bytes.fromhex(shadow['color'])), dtype=np.uint8)
        assert float(sm.lab_chroma(rgb_to_lab(color))) <= 35


def test_layerd_textured_boundary_retains_clean_texture(tmp_path):
    import json
    from product.native_synthesis.clean_canvas import _try_layerd_base_fill
    yy, xx = np.indices((100, 100))
    texture = np.repeat((160 + xx)[..., None], 3, axis=2).clip(0, 255).astype(np.uint8)
    source = texture.copy()
    source[30:70, 30:70] = 0
    Image.fromarray(texture).save(tmp_path / 'base.png')
    (tmp_path / 'manifest.json').write_text(json.dumps({'layers': [{'z': 0, 'file': 'base.png'}]}))
    mask = np.zeros((100, 100), bool)
    mask[30:70, 30:70] = True
    result, remaining = _try_layerd_base_fill(source, mask, tmp_path)
    assert not remaining.any()
    assert np.ptp(result[50, 35:65, 0]) >= 20


@pytest.mark.parametrize('locked', [False, True])
def test_outer_frame_encloses_declared_child_right_edge(locked):
    bp = NativeSlideBlueprint(shapes=[
        dict(id='outer', role='outer_group_frame', bbox=[20, 20, 500, 160]),
        dict(id='child', role='subcard', parent_id='outer', bbox=[400, 60, 160, 80]),
    ])
    source = np.full((220, 640, 3), 245, np.uint8)
    result = sm.solve_style_and_layout(source, CVAnchorPack(image_size=(640, 220)), bp, [], {},
        locked_fields={'outer': {'bbox'}} if locked else {})
    outer = next(s for s in result['blueprint'].shapes if s.id == 'outer')
    assert outer.bbox[0] + outer.bbox[2] == (520 if locked else 572)


@pytest.mark.parametrize('has_child', [False, True])
def test_divider_accent_child_requires_real_content(has_child):
    from product.native_synthesis.one_shot_review import apply_refinement_patch
    bp = NativeSlideBlueprint(shapes=[dict(id='divider', role='divider_line', geometry='line', fill_mode='none', bbox=[20, 30, 200, 2])],
        text_blocks=[dict(id='text', explicit_text='Label', bbox=[40, 40, 60, 20])] if has_child else [])
    measured = dict(blueprint=bp, text_nodes=[], shape_styles={}, parent_of={})
    patch = CropRefinementPatch(verdict='REVISE', added_shapes=[dict(id='accent', parent_id='divider', role='accent_bar', bbox=[30, 35, 100, 30])])
    result, _ = apply_refinement_patch(np.full((120, 260, 3), 245, np.uint8), measured, patch, [], {})
    assert any(s.id == 'accent' for s in result['blueprint'].shapes) == has_child


def node(ident, text, box, size):
    return dict(id=ident, text=text, bbox=box, font=dict(latin='Arial', ea='Arial', size_pt=size), color='003580', bold=False, align='left')


def test_body_paragraph_keeps_pale_card():
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='card', role='card', bbox=[30, 30, 360, 180])])
    measured = dict(blueprint=plan, text_nodes=[node('body', 'First\nSecond\nThird', [70, 65, 220, 75], 15)])
    source = np.full((240, 420, 3), 230, np.uint8)
    source[..., 0] = (150 + 70*np.sin(np.arange(420)/45)).astype(np.uint8)
    sm._guard_display_backings(measured, source)
    assert [s.id for s in plan.shapes] == ['card']
    assert 'card' not in measured.get('suppressed_shape_ids', [])


def test_wrapped_body_keeps_card():
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='card', role='card', bbox=[30, 30, 360, 180])])
    body = node('body', 'A single paragraph wraps across several lines', [70, 65, 220, 70], 15)
    body['wrap'] = True
    source = np.full((240, 420, 3), 230, np.uint8)
    source[..., 0] = (150 + 70*np.sin(np.arange(420)/45)).astype(np.uint8)
    sm._guard_display_backings(dict(blueprint=plan, text_nodes=[body]), source)
    assert [s.id for s in plan.shapes] == ['card']


def test_wide_header_own_icon_is_not_obstacle():
    for explicit_parent in (True, False):
        plan = NativeSlideBlueprint(shapes=[dict(id=f'row{i}', role='header_pill', bbox=[20, 20+i*80, 354 if i == 1 else 177, 45]) for i in range(4)], visual_assets=[dict(id='icon', asset_kind='icon', bbox=[300, 105, 30, 30], parent_id='row1' if explicit_parent else None)])
        measured = dict(parent_of={} if explicit_parent else {'icon': 'row1'})
        sm._guard_section_columns(plan, None, {}, measured=measured)
        assert plan.shapes[1].bbox[2] == 354


def test_shell_transition_coupling_and_restoration(monkeypatch):
    from product.native_synthesis.regional_gate import _merge_accepted_groups_into_state, build_disjoint_patch_groups
    from product.native_synthesis import asset_cutout
    plan = NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', bbox=[20, 20, 40, 40])])
    measured = dict(blueprint=plan, text_nodes=[], parent_of={}, host_of={}, shape_styles={})
    before = dict(measured=measured, asset_bundle=dict(assets=[], preserved_shell_shape_ids=['badge']))
    shell = dict(id='shell_badge', bbox=[20, 20, 40, 40], path='badge.png')
    after = dict(measured=measured, asset_bundle=dict(assets=[shell], suppressed_shape_ids=['badge']))
    groups = build_disjoint_patch_groups(before, after, (100, 100))
    assert any({'badge', 'shell_badge'} <= set(g['object_ids']) for g in groups)
    restored = _merge_accepted_groups_into_state(before, after, {'badge'}, [])['asset_bundle']
    assert restored.preserved_shell_shape_ids == ['badge']
    assert restored.suppressed_shape_ids == []
    monkeypatch.setattr(asset_cutout, 'duplicate_badge_icons', lambda *args, **kwargs: {'shell_badge'})
    restored = _merge_accepted_groups_into_state(before, after, {'badge', 'shell_badge'}, [])['asset_bundle']
    assert restored.preserved_shell_shape_ids == ['badge']
    assert restored.suppressed_shape_ids == []


def test_intentional_drop_and_composite_keep_shape_suppressed(monkeypatch):
    from product.native_synthesis.regional_gate import _merge_accepted_groups_into_state
    from product.native_synthesis import asset_cutout
    plan = NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', bbox=[20, 20, 40, 40])])
    measured = dict(blueprint=plan, text_nodes=[], parent_of={}, host_of={}, shape_styles={})
    shell = dict(id='shell_badge', bbox=[20, 20, 40, 40], path='badge.png')
    before = dict(measured=measured, asset_bundle=dict(assets=[shell], suppressed_shape_ids=['badge']))
    # re_extract_mode='drop' emits suppression with no replacement asset.
    dropped = dict(measured=measured, asset_bundle=dict(assets=[], suppressed_shape_ids=['badge']))
    result = _merge_accepted_groups_into_state(before, dropped, {'badge', 'shell_badge'}, [])
    assert result['asset_bundle'].suppressed_shape_ids == ['badge']
    composite = dict(id='widget', bbox=[10, 10, 80, 80], path='widget.png', is_composite_widget=True)
    after = dict(measured=measured, asset_bundle=dict(assets=[shell, composite], suppressed_shape_ids=['badge']))
    monkeypatch.setattr(asset_cutout, 'duplicate_badge_icons', lambda *args, **kwargs: {'shell_badge'})
    result = _merge_accepted_groups_into_state(before, after, {'badge', 'shell_badge', 'widget'}, [])
    assert result['asset_bundle'].suppressed_shape_ids == ['badge']
    assert [a['id'] for a in result['asset_bundle'].assets] == ['widget']


def test_source_substring_dedup_keeps_separate_labels():
    texts = [node('full', '资料查询丨数据分析丨督查督办', [20, 20, 300, 30], 15),
             node('part', '数据分析', [110, 20, 80, 30], 15),
             node('separate', '数据分析', [110, 80, 80, 30], 15),
             node('train', '培训内容：系统功能 操作流程', [20, 130, 300, 30], 15),
             node('label', '培训内容：', [20, 130, 90, 30], 15)]
    plan = NativeSlideBlueprint(text_blocks=[dict(id=n['id'], bbox=n['bbox'], explicit_text=n['text']) for n in texts])
    measured = dict(blueprint=plan, text_nodes=texts, parent_of={'part': 'card'}, host_of={'label': 'card'})
    sm._deduplicate_source_substrings(measured)
    assert [n['id'] for n in texts] == ['full', 'separate', 'train']
    assert {t.id for t in plan.text_blocks} == {'full', 'separate', 'train'}
    assert not measured['parent_of'] and not measured['host_of']


def test_section_column_width_and_fill():
    plan = NativeSlideBlueprint(shapes=[dict(id=f'row{i}', role='section_tag', bbox=[20, 20+i*80, 354 if i == 1 else 177, 45]) for i in range(4)] + [dict(id='neighbor', role='subcard', bbox=[220, 100, 180, 45])])
    source = np.full((400, 450, 3), 255, np.uint8)
    source[100:145, 20:197] = [20, 80, 160]
    styles = {}
    sm._guard_section_columns(plan, source, styles)
    assert plan.shapes[1].bbox[2] == 177
    assert 'row1' in styles
    assert plan.shapes[-1].bbox == [220, 100, 180, 45]


def test_generated_asset_group_and_corner_page(tmp_path):
    source = tmp_path / 'source.png'
    Image.new('RGB', (400, 300), 'white').save(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    plan = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[20, 20, 240, 160])])
    measured = dict(blueprint=plan, text_nodes=[node('inside', 'Body', [40, 50, 80, 30], 15), node('page', '15', [350, 260, 30, 30], 15)], parent_of={'inside': 'card', 'page': 'card'}, host_of={'inside': 'card', 'page': 'card'}, shape_styles={})
    asset = dict(id='va_solid_arrows', asset_kind='icon', bbox=[200, 120, 30, 30], parent_id='card', path='source.png', sha256=sha)
    ir, _ = synthesize_slide_ir(source, sha, (400, 300), (400, 300), measured, {'color': 'FFFFFF'}, extracted_assets=[asset], out_dir=tmp_path)
    group = next(g for g in ir['groups'] if g['id'] == 'grp-card')
    assert 'page' not in group['member_ids']
    assert 'inside' in group['member_ids'] and 'va_solid_arrows' in group['member_ids']


def test_generated_asset_erased_from_cleanplate(tmp_path):
    from product.native_synthesis.clean_canvas import build_clean_background
    source = np.full((140, 260, 3), 240, np.uint8)
    source[55:75, 110:140] = 20
    Image.new('RGBA', (30, 20), (20, 20, 20, 255)).save(tmp_path / 'arrows.png')
    asset = dict(id='va_solid_arrows', bbox=[110, 55, 30, 20], path='arrows.png')
    build_clean_background(source, NativeSlideBlueprint(background=dict(mode='scenery_cleanplate')), {}, [], tmp_path, extracted_assets=[asset], confirmed_asset_ids={'va_solid_arrows'})
    clean = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert clean[55:75, 110:140].min() > 220
    assert np.array_equal(clean[:20], source[:20])


def test_dropped_shell_restores_native_badge(monkeypatch):
    from product.native_synthesis.regional_gate import _merge_accepted_groups_into_state, build_disjoint_patch_groups
    from product.native_synthesis import asset_cutout
    plan = NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', geometry='ellipse', bbox=[20, 20, 40, 40])])
    measured = dict(blueprint=plan, text_nodes=[], parent_of={}, host_of={}, shape_styles={})
    before = dict(measured=measured, asset_bundle=dict(assets=[]))
    after = dict(measured=measured, asset_bundle=dict(assets=[dict(id='shell_badge', bbox=[20, 20, 40, 40], path='badge.png')], suppressed_shape_ids=['badge']))
    groups = build_disjoint_patch_groups(before, after, (100, 100))
    assert any({'badge', 'shell_badge'} <= set(g['object_ids']) for g in groups)
    rejected = _merge_accepted_groups_into_state(before, after, set(), [])
    assert rejected['asset_bundle'].suppressed_shape_ids == []
    monkeypatch.setattr(asset_cutout, 'duplicate_badge_icons', lambda *args, **kwargs: {'shell_badge'})
    result = _merge_accepted_groups_into_state(before, after, {'badge', 'shell_badge'}, [])
    assert result['asset_bundle'].suppressed_shape_ids == []
    assert result['asset_bundle'].assets == []


def test_phantom_and_real_card():
    source = np.full((240, 420, 3), 230, np.uint8)
    source[..., 0] = (150 + 70*np.sin(np.arange(420)/45)).astype(np.uint8)
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='card', role='card', bbox=[30, 30, 360, 180])])
    measured = dict(blueprint=plan, text_nodes=[node('title', 'Title', [70, 65, 220, 75], 40)])
    sm._guard_display_backings(measured, source)
    assert measured['suppressed_shape_ids'] == ['card']
    plan.shapes = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[30, 30, 360, 180])]).shapes
    measured['suppressed_shape_ids'] = []
    source[30:210, 30:390] = 245
    cv2.rectangle(source, (30, 30), (389, 209), (20, 40, 80), 4)
    sm._guard_display_backings(measured, source)
    assert len(plan.shapes) == 1


def test_partial_hero_card_removed():
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='card', role='card', bbox=[30, 150, 300, 120])], visual_assets=[dict(id='hero', asset_kind='hero_cutout', bbox=[30, 20, 300, 250])])
    measured = dict(blueprint=plan, text_nodes=[])
    sm._guard_display_backings(measured, np.full((300, 400, 3), 220, np.uint8))
    assert measured['suppressed_shape_ids'] == ['card']


def test_colored_banner_and_missing_backing():
    source = np.full((200, 400, 3), 240, np.uint8)
    source[60:120, 40:360] = [15, 75, 180]
    text = node('label', 'White label', [70, 75, 250, 30], 20)
    text['color'] = 'FFFFFF'
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
                                shapes=[dict(id='band', role='banner', bbox=[40, 60, 320, 60])])
    measured = dict(blueprint=plan, text_nodes=[text], parent_of={'label': 'band'})
    sm._guard_display_backings(measured, source)
    assert [s.id for s in plan.shapes] == ['band']
    plan.shapes = []
    measured['parent_of'] = {}
    sm._guard_display_backings(measured, source)
    assert plan.shapes[0].geometry == 'roundRect'
    assert plan.shapes[0].bbox == [40, 60, 320, 60]
    assert measured['parent_of']['label'] == measured['host_of']['label'] == 'sh_auto_banner_label'


def test_shared_auto_banner_has_no_occluded_text(tmp_path):
    from product.scorecard import inspect_pptx
    source = np.full((240, 500, 3), 240, np.uint8)
    source[60:130, 40:460] = [15, 75, 180]
    texts = [node('first', 'First', [60, 80, 140, 30], 20),
             node('second', 'Second', [250, 80, 140, 30], 20)]
    for text in texts:
        text['color'] = 'FFFFFF'
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'))
    measured = dict(blueprint=plan, text_nodes=texts, parent_of={}, host_of={}, shape_styles={})
    sm._guard_display_backings(measured, source)
    sm._guard_display_backings(measured, source)
    assert len(plan.shapes) == 1
    assert measured['parent_of']['first'] == measured['parent_of']['second']
    path = tmp_path/'source.png'
    Image.fromarray(source).save(path)
    _, ir_path = synthesize_slide_ir(path, hashlib.sha256(path.read_bytes()).hexdigest(),
                                     (500, 240), (500, 240), measured, {'color': 'FFFFFF'}, out_dir=tmp_path)
    result = compile_slide_irs([ir_path], tmp_path/'compiled')
    assert inspect_pptx(result['pptx'], (500, 240))['exploded_view']['occluded_text_count'] == 0


def test_auto_banner_respects_assets_and_existing_shells():
    source = np.full((200, 400, 3), 240, np.uint8)
    source[60:120, 40:360] = [15, 75, 180]
    for kind in ('photo', 'embedded_ui', 'hero_cutout', 'logo'):
        text = node('label', 'White', [70, 75, 250, 30], 20)
        text['color'] = 'FFFFFF'
        plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
            visual_assets=[dict(id='asset', asset_kind=kind, bbox=[40, 60, 320, 60])])
        measured = dict(blueprint=plan, text_nodes=[text], parent_of={}, host_of={'label': 'asset'})
        sm._guard_display_backings(measured, source)
        assert not plan.shapes
        assert measured['host_of']['label'] == 'asset'
    for fill_mode in ('solid', 'none'):
        plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
            shapes=[dict(id='shell', role='banner', fill_mode=fill_mode, bbox=[40, 60, 320, 60])])
        measured = dict(blueprint=plan, text_nodes=[text], parent_of={}, host_of={},
                        preserved_shell_shape_ids=['shell'] if fill_mode == 'none' else [])
        sm._guard_display_backings(measured, source)
        assert [s.id for s in plan.shapes] == ['shell']


def test_circle_badge_size_and_ellipse_center_are_preserved():
    plan = NativeSlideBlueprint(shapes=[dict(id='step', role='circle_badge', geometry='ellipse', bbox=[20, 20, 38, 38])])
    text = node('number', '01', [24, 28, 30, 20], 16)
    text['align'] = 'center'
    measured = dict(blueprint=plan, text_nodes=[text], parent_of={'number': 'step'})
    sm._enforce_ellipse_chord_bounds([text], plan, measured['parent_of'], (300, 300))
    sm._fit_nonwrapping_single_line_texts(measured, (300, 300))
    assert text['bbox'] == [24, 28, 30, 20] and text['font']['size_pt'] == 16
    plan.shapes[0].bbox = [20, 20, 160, 160]
    text.update(text='\u4e1a\u52a1\u00d7\u6280\u672f', bbox=[40, 75, 120, 30], bold=True)
    text['font']['size_pt'] = 26
    sm._enforce_ellipse_chord_bounds([text], plan, measured['parent_of'], (300, 300))
    sm._fit_nonwrapping_single_line_texts(measured, (300, 300))
    assert abs(text['bbox'][0] + text['bbox'][2]/2 - 100) < .01
    left, right = sm._container_usable_chord_x(plan.shapes[0], 75, 105, pad_x=6)
    assert text['bbox'][0] >= left and sum(text['bbox'][::2]) <= right + .01
    assert sm.PX_PER_PT * text['font']['size_pt'] * sm._estimate_em(text['text']) * 1.10 <= text['bbox'][2]


def test_auto_banner_rejects_sparse_scenery_and_asset_intersection():
    for scenario in ('sparse', 'large', 'asset_edge'):
        source = np.full((240, 500, 3), 240, np.uint8)
        if scenario == 'sparse':
            cv2.line(source, (20, 30), (210, 150), (15, 75, 180), 14)
            box = [103, 82, 14, 12]
        elif scenario == 'large':
            source[20:220, 20:480] = [15, 75, 180]
            box = [80, 80, 80, 20]
        else:
            source[60:120, 40:460] = [15, 75, 180]
            box = [80, 80, 80, 20]
        text = node('label', 'White', box, 16)
        text['color'] = 'FFFFFF'
        plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), visual_assets=(
            [dict(id='photo', asset_kind='photo', bbox=[400, 60, 70, 80])] if scenario == 'asset_edge' else []))
        measured = dict(blueprint=plan, text_nodes=[text], parent_of={}, host_of={})
        sm._guard_display_backings(measured, source)
        assert not plan.shapes


def test_narrow_bold_cjk_pill_and_ellipse():
    for geometry in ('roundRect', 'ellipse'):
        plan = NativeSlideBlueprint(shapes=[dict(id='pill', role='subcard', geometry=geometry, bbox=[0, 0, 150, 90])])
        text = node('label', '\u9879\u76ee\u65b0\u589e\u6295\u5165', [10, 30, 130, 30], 24)
        text['bold'] = True
        measured = dict(blueprint=plan, text_nodes=[text], parent_of={'label': 'pill'})
        sm._enforce_ellipse_chord_bounds([text], plan, measured['parent_of'], (200, 100))
        sm._fit_nonwrapping_single_line_texts(measured, (200, 100))
        required = sm.PX_PER_PT * text['font']['size_pt'] * sm._estimate_em(text['text']) * 1.10
        assert required <= text['bbox'][2]


def test_photo_overlay_pill_above_photo(tmp_path):
    source = tmp_path / 'source.png'
    Image.new('RGB', (400, 300), 'white').save(source)
    plan = NativeSlideBlueprint(shapes=[
        dict(id='frame', role='card', bbox=[20, 20, 360, 260]),
        dict(id='pill', role='header_pill', bbox=[50, 60, 120, 40], parent_id='frame')],
        visual_assets=[dict(id='photo', asset_kind='photo', bbox=[20, 20, 360, 260])])
    measured = dict(blueprint=plan, text_nodes=[node('label', 'Photo', [60, 65, 100, 30], 16)],
                    parent_of={'pill': 'frame', 'label': 'pill'}, host_of={'pill': 'frame', 'label': 'pill'}, shape_styles={})
    asset = dict(id='photo', asset_kind='photo', bbox=[20, 20, 360, 260], path='source.png', sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    ir, ir_path = synthesize_slide_ir(source, asset['sha256'], (400, 300), (400, 300), measured,
                                {'color': 'FFFFFF'}, extracted_assets=[asset], out_dir=tmp_path)
    nodes = {n['id']: n for n in ir['nodes']}
    assert nodes['label']['z'] > nodes['pill']['z'] > nodes['photo']['z']
    from product.scorecard import inspect_pptx
    result = compile_slide_irs([ir_path], tmp_path/'compiled')
    assert inspect_pptx(result['pptx'], (400, 300))['exploded_view']['occluded_text_count'] == 0


def test_glass_sibling_propagation():
    source = np.full((180, 600, 3), 230, np.uint8)
    shapes, texts, parents = [], [], {}
    for i, amplitude in enumerate((80, 80, 40)):
        x = 20 + i * 190
        source[30:130, x:x+160, 0] = (170 + amplitude * np.sin(np.arange(160) / 6)).astype(np.uint8)
        shapes.append(dict(id=f'card{i}', role='card', bbox=[x, 30, 160, 100]))
        texts.append(dict(id=f't{i}', explicit_text='Label', bbox=[x+30, 60, 80, 20], parent_id=f'card{i}'))
        parents[f't{i}'] = f'card{i}'
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate', scenery_keep_bboxes=[[0, 0, 600, 180]]), shapes=shapes, text_blocks=texts)
    shells = sm._preserved_scenery_shells(source, rgb_to_lab(source), plan, parents,
                                         {s.id: {'fill': 'EEEEEE'} for s in plan.shapes}, {}, None)
    assert set(shells) == {'card0', 'card1', 'card2'}


def test_staging_svg_pair_and_stale_cleanup(tmp_path, monkeypatch):
    from product.native_synthesis import pipeline
    source = tmp_path / 'icon.png'
    Image.new('RGB', (20, 20), 'red').save(source)
    sidecar = source.with_suffix('.svg')
    sidecar.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    def extract(*args, **kwargs):
        return [dict(id='icon', path='icon.png', bbox=[0, 0, 20, 20], asset_kind='icon')], {}
    monkeypatch.setattr(pipeline._asset_cutout_mod, 'extract_visual_assets', extract)
    measured = dict(blueprint=NativeSlideBlueprint(), parent_of={}, shape_styles={}, text_nodes=[])
    pipeline._run_stage4_extract_assets(np.zeros((30, 30, 3), np.uint8), measured, [], tmp_path, assets_subdir='pass2')
    assert (tmp_path/'pass2/icon.svg').read_bytes() == sidecar.read_bytes()
    sidecar.unlink()
    pipeline._run_stage4_extract_assets(np.zeros((30, 30, 3), np.uint8), measured, [], tmp_path, assets_subdir='pass2')
    assert not (tmp_path/'pass2/icon.svg').exists()


@pytest.mark.parametrize('candidate_kind', ['base', 'new', 'updated', 'unverified'])
def test_hybrid_prefers_unchanged_verified_vector(tmp_path, monkeypatch, candidate_kind):
    import copy
    import pytest
    from product.native_synthesis import pipeline
    from product.native_synthesis.contracts import AssetBundle
    path = tmp_path/'vector.png'
    Image.new('RGB', (20, 20), 'blue').save(path)
    path.with_suffix('.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    asset = dict(id='icon', path='vector.png', bbox=[0, 0, 20, 20], is_svg_vector=True,
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    plan = NativeSlideBlueprint(visual_assets=[dict(id='icon', asset_kind='icon', bbox=[0, 0, 20, 20])])
    measured = dict(blueprint=plan)
    base = dict(measured=measured, asset_bundle=AssetBundle(assets=[asset]), bg_result={})
    class StopBeforeRendering(Exception):
        pass
    def stop(*args, **kwargs):
        raise StopBeforeRendering()
    monkeypatch.setattr(pipeline, 'refresh_clean_background_incremental', stop)
    page = dict(pass1_state=base, work_dir=tmp_path, ocr_data={}, source_rgb=np.zeros((30, 30, 3)),
                donor_paths=[], layer_dir=None, lama_client=None, anchor_pack=None, masks=None)
    if candidate_kind != 'base':
        candidate = copy.deepcopy(base)
        page['_verified_candidate_state'] = candidate
        base['asset_bundle'] = AssetBundle(assets=[])
        if candidate_kind == 'new':
            base['measured'] = dict(blueprint=NativeSlideBlueprint())
        else:
            base['measured'] = copy.deepcopy(measured)
            base['measured']['blueprint'].visual_assets[0].bbox = [1, 1, 18, 18]
        if candidate_kind == 'unverified':
            candidate['measured']['blueprint'].visual_assets[0].bbox = [2, 2, 16, 16]
    for modified in (False, True):
        raster = dict(asset, path='raster.png', is_svg_vector=False)
        state = dict(measured=copy.deepcopy(measured), asset_bundle=AssetBundle(assets=[raster]))
        page['_review_modified_ids'] = {'icon'} if modified else set()
        with pytest.raises(StopBeforeRendering):
            pipeline._stage_verified_subset(page, state, 1)
        assert state['asset_bundle'].assets[0]['is_svg_vector'] is (not modified and candidate_kind != 'unverified')


def test_kpi_lock():
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[0, 0, 300, 200]), dict(id='b', role='card', bbox=[320, 0, 300, 200])])
    measured = dict(blueprint=plan, text_nodes=[node('a1', '3000+', [20, 20, 70, 60], 15), node('b1', '82%', [340, 20, 160, 60], 48)])
    sm._lock_sibling_kpis(measured, (640, 240))
    assert measured['text_nodes'][0]['font']['size_pt'] >= .92*31.5
    assert measured['text_nodes'][0]['bbox'][2] > 70


def test_color_runs_compile(tmp_path):
    source = np.full((120, 240, 3), 255, np.uint8)
    for index, color in enumerate([(0, 53, 128), (242, 101, 0)]):
        source[20:50, 20+index*40:48+index*40] = color
    crop = source[15:55, 15:95]
    runs = sm._detect_line_multicolor_runs(crop, rgb_to_lab(crop), rgb_to_lab([255, 255, 255]), 'AB', '003580', False)
    assert runs and len(runs) == 2
    text = node('label', 'AB', [15, 15, 80, 40], 24)
    text['paragraph_runs'] = runs
    plan = NativeSlideBlueprint(text_blocks=[dict(id='label', explicit_text='AB', bbox=text['bbox'])])
    measured = dict(blueprint=plan, text_nodes=[text], shape_styles={}, parent_of={}, host_of={})
    path = tmp_path/'source.png'
    Image.fromarray(source).save(path)
    ir, ir_path = synthesize_slide_ir(path, hashlib.sha256(path.read_bytes()).hexdigest(), (240, 120), (240, 120), measured, {'color': 'FFFFFF'}, out_dir=tmp_path/'ir')
    result = next(n for n in ir['nodes'] if n['id'] == 'label')
    assert 'runs' not in result and len(result['paragraphs'][0]['runs']) == 2
    compiled = compile_slide_irs([ir_path], tmp_path/'compiled')
    with zipfile.ZipFile(tmp_path/'compiled'/'result.pptx') as archive:
        xml = archive.read('ppt/slides/slide1.xml').decode()
        assert '003580' in xml and 'F26500' in xml


def test_domain_ocr_correction():
    assert _correct_domain_ocr("2026年5—9月累计A1质检") == "2026年5—9月累计AI质检"
    assert _correct_domain_ocr("全量A1") == "全量AI"
    assert _correct_domain_ocr("XA1质检 A123 A1") == "XA1质检 A123 A1"


@pytest.mark.parametrize('locked', [False, True])
def test_kpi_font_lock_and_paragraph_sync(locked):
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[0, 0, 300, 200]), dict(id='b', role='card', bbox=[320, 0, 300, 200])])
    small = node('a1', '3000+', [20, 20, 70, 60], 15)
    small['paragraphs'] = [{'font': {'size_pt': 15}, 'runs': [{'text': '3000+', 'font': {'size_pt': 15}}]}]
    measured = dict(blueprint=plan, text_nodes=[small, node('b1', '82%', [340, 20, 160, 60], 48)], _locked_fields={'a1': {'font_size'}} if locked else {})
    sm._lock_sibling_kpis(measured, (640, 240))
    assert (small['font']['size_pt'] == 15) if locked else (small['font']['size_pt'] > 15)
    assert small['paragraphs'][0]['font']['size_pt'] == small['font']['size_pt']
    assert small['paragraphs'][0]['runs'][0]['font']['size_pt'] == small['font']['size_pt']
