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


def test_incomplete_final_winners_render_fails_at_render_boundary(tmp_path):
    from types import SimpleNamespace
    from product.native_synthesis.orchestration.render_budget import verify_hybrid_deck

    picture = tmp_path / 'page.png'
    Image.new('RGB', (8, 8)).save(picture)
    pixels = np.zeros((8, 8, 3), np.uint8)
    pages = [dict(ir_path=tmp_path / f'{i}.json', source_rgb=pixels, pass1_state={}) for i in range(3)]
    groups = [dict(group_id=str(i), reject_reasons=[]) for i in range(2)]
    candidates = {
        1: dict(hybrid=True, kept_groups=groups, pass1_render_rgb=pixels, review_entry={'patch_groups': groups}),
        2: dict(kept_groups=[{'group_id': 'retained'}]),
    }

    def verify(source, first, merged, state, page, remaining, **kwargs):
        return dict(any_rejected=True, rejected_groups=remaining[:1], accepted_groups=remaining[1:], merged_state={})

    def render(pptx, paths, directory, *, fallback_previews):
        if directory.name == 'final_winners_render':
            return fallback_previews[:-1], 'office_com'
        return fallback_previews, 'office_com'

    draft = {'pptx': tmp_path / 'draft.pptx', 'previews': [picture] * len(pages)}
    hooks = SimpleNamespace(
        compile_slide_irs=lambda paths, directory: {'pptx': directory / 'deck.pptx', 'previews': [picture] * len(paths)},
        _office_text_layouts=lambda *args: {}, verify_and_merge_patch_groups=verify,
        _stage_verified_subset=lambda *args: None, _restore_first_pass=lambda page: None,
    )
    with pytest.raises(RuntimeError, match='^Incomplete final_winners_render: expected 3 slides, got 2$'):
        verify_hybrid_deck(hooks, pages, candidates, tmp_path, draft, draft['previews'], 'office_com', render)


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
    top = np.zeros((100, 100, 4), np.uint8)
    top[30:70, 30:70, 3] = 255
    Image.fromarray(top).save(tmp_path / 'top.png')
    (tmp_path / 'manifest.json').write_text(json.dumps({'layers': [{'z': 0, 'file': 'base.png'}, {'z': 1, 'file': 'top.png'}]}))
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
    scale = 300 / 1080
    left, right = sm._container_usable_chord_x(plan.shapes[0], 75, 105, pad_x=6 * scale, scale=scale)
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
    import inspect
    from product.native_synthesis import blueprint
    assert '\u7075\u7280' not in inspect.getsource(blueprint)
    for source in ('A1', 'A123', 'XA1', '\u7075\u7280\u00b7A1', '\u5168\u91cfA1'):
        assert _correct_domain_ocr(source) == source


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


def test_cavity_uses_source_and_wide_core():
    from product.native_synthesis.asset_cutout import _is_text_in_asset_cavity
    assert _is_text_in_asset_cavity({'bbox': [300, 300, 10, 10], 'source_text_bbox': [20, 40, 10, 10]}, [0, 0, 100, 100])
    assert not _is_text_in_asset_cavity([2, 40, 10, 10], [0, 0, 100, 100])


def test_cavity_lift_preserves_nested_group_spans():
    from product.native_synthesis.synthesizer import _order_visible_text
    nodes = [dict(id='text', type='text', bbox=[20, 40, 10, 10], z=1),
             dict(id='peer', type='text', bbox=[300, 40, 10, 10], z=2),
             dict(id='ring', type='image', bbox=[0, 0, 100, 100], z=3),
             dict(id='other', type='text', bbox=[400, 40, 10, 10], z=4)]
    groups = [dict(id='labels', member_ids=['text', 'peer']), dict(id='ring_group', member_ids=['ring', 'other'])]
    _order_visible_text(nodes, groups, [dict(id='ring', bbox=[0, 0, 100, 100], is_hollow_ring=True)])
    order = [n['id'] for n in nodes]
    assert order.index('text') > order.index('ring')
    for group in groups:
        indices = sorted(order.index(i) for i in group['member_ids'])
        assert indices[-1] - indices[0] == len(indices)-1


def test_childless_backing_moves_below_text():
    from product.native_synthesis.synthesizer import _order_visible_text
    nodes = [dict(id='label', type='text', bbox=[526, 961, 868, 34], z=1),
             dict(id='sh_c017', type='shape', bbox=[1051, 942, 793, 68], fill='F0F6FD', z=2)]
    _order_visible_text(nodes, [], [])
    assert [n['id'] for n in nodes] == ['sh_c017', 'label']


def test_wrong_neighbor_parent_rebound():
    plan = NativeSlideBlueprint(shapes=[dict(id='card_a', role='card', bbox=[76, 372, 381, 310]),
        dict(id='card_b', role='card', bbox=[412, 372, 314, 310]),
        dict(id='pill_b', role='header_pill', bbox=[435, 395.5, 265, 42.5], parent_id='card_a')])
    parents = sm._resolve_shape_children(plan.shapes, [], [])
    assert parents['pill_b'] == 'card_b'
    assert plan.shapes[-1].parent_id == 'card_b'


def test_duplicate_sibling_anchor_released():
    from product.native_synthesis.blueprint import _release_sibling_anchor_collisions
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[10, 10, 100, 60], anchor_id='c1'),
        dict(id='b', role='card', bbox=[10, 80, 100, 60], anchor_id='c1')])
    _release_sibling_anchor_collisions(plan.shapes)
    assert plan.shapes[0].anchor_id == 'c1'
    assert plan.shapes[1].anchor_id is None
    assert plan.shapes[1].bbox == [10, 80, 100, 60]


def test_missing_asset_never_erases_unknown_pixels(tmp_path):
    from product.native_synthesis.clean_canvas import build_clean_background
    source = np.full((100, 140, 3), 240, np.uint8)
    source[25:60, 30:90] = [20, 60, 140]
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'))
    result = build_clean_background(source, plan, {}, [], tmp_path,
        extracted_assets=[dict(id='missing', bbox=[20, 20, 90, 50], path='missing.png')])
    output = np.array(Image.open(tmp_path / result['asset_path']).convert('RGB'))
    assert np.array_equal(output, source)


def test_sparse_chapter_text_donors_rejected():
    from product.native_synthesis.clean_canvas import _try_donor_fill
    source = np.full((160, 240, 3), 245, np.uint8)
    mask = np.zeros((160, 240), bool)
    mask[30:130, 30:210] = True
    first = source.copy(); second = source.copy()
    first[65:75, 55:120] = 15
    second[90:100, 130:195] = 15
    out, remaining = _try_donor_fill(source, mask, [first, second])
    assert np.array_equal(out, source)
    assert remaining[mask].all()


def test_logo_hole_cannot_receive_any_donor():
    from product.native_synthesis.clean_canvas import _try_donor_fill
    source = np.full((100, 160, 3), 245, np.uint8)
    mask = np.zeros((100, 160), bool); mask[10:30, 110:145] = True
    out, remaining = _try_donor_fill(source, mask, [source.copy()], master_plate=source,
        master_valid_mask=np.ones(mask.shape, bool), forbidden_donor_mask=mask)
    assert remaining[mask].all()
    assert np.array_equal(out, source)


def test_shifted_text_erasure_unions_source():
    from product.native_synthesis.pipeline import _extracted_source_boxes
    boxes = _extracted_source_boxes(dict(text_nodes=[dict(id='t', bbox=[45, 20, 60, 20], source_text_bbox=[30, 20, 60, 20])]), None)
    assert boxes['t'] == [30, 20, 75, 20]


@pytest.mark.parametrize('number', ['1', '11', '21', '123'])
def test_footer_number_has_powerpoint_width(number):
    plan = NativeSlideBlueprint(text_blocks=[dict(id='page', explicit_text=number, bbox=[180, 180, 10, 20])])
    measured = dict(blueprint=plan, text_nodes=[node('page', number, [180, 180, 10, 20], 12)], shape_styles={}, parent_of={}, host_of={})
    result = sm._finalize_layout(measured, (200, 200))
    page = result['text_nodes'][0]
    assert page['bbox'][2] >= 2.2 * page['font']['size_pt'] * 96/72
    assert page['wrap'] is False


def test_master_foregrounds_at_both_edges_are_not_valid(tmp_path):
    from product.native_synthesis.cv_anchors import extract_deck_master_and_theme
    paths, ocr = [], []
    for index in range(3):
        array = np.full((300, 500, 3), 245, np.uint8)
        array[8:25, 30:220] = 30
        array[275:300, :] = 45
        array[35:40, 10:40] = [20, 80, 180]
        array[10:28, 420:480] = [20, 80, 180]
        path = tmp_path / f'page{index}.png'; Image.fromarray(array).save(path); paths.append(path)
        ocr.append([dict(id='header', text='Header', bbox=[30, 8, 190, 17]), dict(id='footer', text='Summary', bbox=[30, 280, 70, 10])])
    result = extract_deck_master_and_theme(paths, ocr_per_page=ocr)
    page = result['per_page'][0]
    valid = page['master_valid_mask']
    assert not valid[10:23, 35:215].any()
    assert not valid[278:290, 35:395].any()
    assert page['master_plate'][15, 80].mean() > 220
    assert page['master_plate'][282, 80].mean() > 220
    assert page['master_logo_bbox'] is not None
    assert not valid[5:35, 415:485].any()
    assert not page['static_master_mask'][5:35, 415:485].any()
    assert page['master_plate'][18, 450].min() > 220
    assert not valid[35:40, 10:40].any()
    assert not valid[278:300, :].any()


def test_top_left_section_title_not_classified_as_master_logo_while_left_emblem_scrubbed(tmp_path):
    from product.native_synthesis.cv_anchors import extract_deck_master_and_theme
    for emblem in (False, True):
        paths, ocr = [], []
        title_box = [70, 12, 140, 16] if emblem else [30, 12, 130, 16]
        for index in range(3):
            pixels = np.full((300, 500, 3), 245, np.uint8)
            x, y, w, h = title_box
            pixels[y:y+h, x:x+w] = 30
            if emblem:
                pixels[10:28, 12:30] = [20, 80, 180]
            path = tmp_path/f'header-{emblem}-{index}.png'
            Image.fromarray(pixels).save(path)
            paths.append(path)
            ocr.append([dict(id='title', text='Header Title' if emblem else '02 功能模块实现', bbox=title_box)])
        page = extract_deck_master_and_theme(paths, ocr_per_page=ocr)['per_page'][0]
        if not emblem:
            assert page['master_logo_bbox'] is None
        else:
            assert not page['master_valid_mask'][15, 14]
            assert not page['static_master_mask'][15, 14]
            x, y, w, h = page['master_logo_bbox']
            assert x+w < title_box[0]


def test_curved_bottom_scenic_wave_with_corner_page_number_preserved_in_master(tmp_path):
    from product.native_synthesis.cv_anchors import extract_deck_master_and_theme
    yy, xx = np.mgrid[:300, :500]
    for rectangular in (False, True):
        paths, ocr = [], []
        for index in range(3):
            pixels = np.full((300, 500, 3), 245, np.uint8)
            mask = yy >= 264 if rectangular else yy > 245 + 18*np.sin(xx/45)
            pixels[mask] = [130, 110, 210]
            pixels[275:289, 465:483] = 20 + index*30
            path = tmp_path/f'wave-{rectangular}-{index}.png'
            Image.fromarray(pixels).save(path)
            paths.append(path)
            ocr.append([dict(id='page', text=str(index+1), bbox=[465, 275, 18, 14])])
        page = extract_deck_master_and_theme(paths, ocr_per_page=ocr)['per_page'][0]
        if rectangular:
            assert not page['master_valid_mask'][280, 100]
        else:
            assert page['master_valid_mask'][270, 100]
            assert np.max(np.abs(page['master_plate'][270, 100].astype(float)-[130, 110, 210])) < 10


def test_left_title_accent_bar_and_rejected_header_graphic_safe(tmp_path):
    from product.native_synthesis.cv_anchors import extract_deck_master_and_theme
    for wide_bar in (False, True):
        paths, ocr = [], []
        graphic = [15, 12, 120, 20] if wide_bar else [18, 12, 6, 24]
        title = [150, 14, 50, 16] if wide_bar else [34, 14, 176, 20]
        for index in range(3):
            pixels = np.full((300, 500, 3), 245, np.uint8)
            x, y, w, h = graphic
            pixels[y:y+h, x:x+w] = [20, 80, 180]
            x, y, w, h = title
            pixels[y:y+h, x:x+w] = 30 + index*40
            # A second tiny graphic is below the initial 120-pixel component gate.
            pixels[35:39, 110:116] = [20, 80, 180]
            path = tmp_path/f'accent-{wide_bar}-{index}.png'
            Image.fromarray(pixels).save(path)
            paths.append(path)
            ocr.append([dict(id='title', text='Header Text' if wide_bar else f'{index+1}、章节标题', bbox=title)])
        page = extract_deck_master_and_theme(paths, ocr_per_page=ocr)['per_page'][0]
        assert page['master_logo_bbox'] is None
        check_x = 60 if wide_bar else 20
        assert not page['master_valid_mask'][20, check_x]
        assert not page['static_master_mask'][20, check_x]
        assert not page['master_valid_mask'][37, 112]
        assert not page['static_master_mask'][37, 112]


def test_extracted_logo_erased_despite_master_and_sibling(tmp_path):
    from product.native_synthesis.clean_canvas import build_clean_background
    source = np.full((180, 300, 3), 245, np.uint8)
    source[10:35, 220:280] = [20, 80, 180]
    Image.fromarray(source).save(tmp_path/'donor.png')
    Image.fromarray(source[10:35, 220:280]).save(tmp_path/'logo.png')
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), visual_assets=[dict(id='logo', asset_kind='logo', bbox=[220, 10, 60, 25])])
    result = build_clean_background(source, plan, {}, [], tmp_path,
        master_plate=source.copy(), donor_paths=(tmp_path/'donor.png',),
        masks={'static_master_mask': np.ones((180, 300), bool), 'master_valid_mask': np.ones((180, 300), bool)},
        extracted_assets=[dict(id='logo', path='logo.png', bbox=[220, 10, 60, 25])], confirmed_asset_ids={'logo'})
    out = np.array(Image.open(tmp_path/result['asset_path']))
    assert out[10:35, 220:280].min() >= 235


def test_final_vector_png_ghost_gate(tmp_path, monkeypatch):
    from product.native_synthesis import asset_cutout, svg_vectorizer
    svg = tmp_path/'stub.svg'; svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    rgba = np.zeros((30, 30, 4), np.uint8); rgba[14:16, 14:16] = 255
    monkeypatch.setattr(svg_vectorizer, 'try_vectorize_assets', lambda *args, **kwargs: {'icon': dict(rgba=rgba, bbox=[20, 20, 30, 30], svg_path=svg)})
    plan = NativeSlideBlueprint(visual_assets=[dict(id='icon', asset_kind='icon', bbox=[20, 20, 30, 30])])
    assets, _ = asset_cutout.extract_visual_assets(np.full((100, 100, 3), 245, np.uint8), plan, {}, {}, [], tmp_path, use_matting=False)
    assert not any(a['id'] == 'icon' for a in assets)
    for asset in assets:
        if asset.get('path', '').endswith('.png'):
            alpha = np.array(Image.open(tmp_path/asset['path']).convert('RGBA'))[..., 3]
            assert (alpha < 8).mean() < .94 and (alpha == 255).any()


@pytest.mark.parametrize('bullet_only', [False, True])
def test_synthesis_strips_double_bullets_preserves_runs(tmp_path, bullet_only):
    source = tmp_path/'source.png'; Image.new('RGB', (400, 300), 'white').save(source)
    text = '\u25aa \u2022 First\nSecond'
    label = node('label', text, [20, 30, 300, 100], 16)
    label['paragraphs'] = [dict(text='\u25aa \u2022 First', bullet={'char': '\u2022'}, runs=[dict(text='\u25aa \u2022 ', bold=False), dict(text='First', bold=True)]), dict(text='Second')]
    if bullet_only:
        label['paragraphs'].append(dict(text='\u2022 ', bullet={'char': '\u2022'}))
        label['text'] += '\n\u2022 '
    measured = dict(blueprint=NativeSlideBlueprint(), text_nodes=[label], shape_styles={}, parent_of={}, host_of={})
    ir, _ = synthesize_slide_ir(source, hashlib.sha256(source.read_bytes()).hexdigest(), (400, 300), (400, 300), measured, {'color': 'FFFFFF'}, extracted_assets=[], out_dir=tmp_path)
    result = next(n for n in ir['nodes'] if n['id']=='label')
    assert result['paragraphs'][0]['text'] == 'First'
    assert result['paragraphs'][0]['bullet']['char'] == '\u2022'
    assert result['paragraphs'][0]['runs'][-1]['bold']
    assert 'bullet' not in result['paragraphs'][1]
    from product.native_synthesis.compiler_bridge import compile_slide_irs
    import json
    ir_path = tmp_path/'bullet-ir.json'
    ir_path.write_text(json.dumps(ir), encoding='utf-8')
    compile_slide_irs([ir_path], tmp_path/'compiled')


def test_interior_icon_preserves_master_donor_wave(tmp_path):
    from product.native_synthesis.clean_canvas import build_clean_background
    yy, xx = np.mgrid[:180, :300]
    base = np.full((180, 300, 3), 245, np.uint8)
    base[yy > 80 + 20*np.sin(xx/40)] = [190, 210, 230]
    source = base.copy()
    source[60:100, 120:160] = [200, 20, 30]
    Image.fromarray(base).save(tmp_path/'donor.png')
    Image.fromarray(source[60:100, 120:160]).save(tmp_path/'icon.png')
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), visual_assets=[dict(id='icon', asset_kind='icon', bbox=[120, 60, 40, 40])])
    result = build_clean_background(source, plan, {}, [], tmp_path,
        master_plate=base, donor_paths=(tmp_path/'donor.png',),
        masks={'static_master_mask': np.ones((180, 300), bool), 'master_valid_mask': np.ones((180, 300), bool)},
        extracted_assets=[dict(id='icon', asset_kind='icon', path='icon.png', bbox=[120, 60, 40, 40])], confirmed_asset_ids={'icon'})
    out = np.array(Image.open(tmp_path/result['asset_path']))
    assert np.abs(out[60:100,120:160].astype(float)-base[60:100,120:160]).mean() < 2


def test_display_guard_reentry_preserves_asset_text():
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), visual_assets=[dict(id='photo', asset_kind='photo', bbox=[20, 20, 160, 100])])
    measured = dict(blueprint=plan, text_nodes=[node('text', 'Caption', [30, 40, 100, 30], 18)], parent_of={}, host_of={}, shape_styles={})
    source = np.full((160, 240, 3), 40, np.uint8)
    sm._guard_display_backings(measured, source)
    first = plan.model_dump()
    sm._guard_display_backings(measured, source)
    assert plan.model_dump() == first
    assert measured['text_nodes'][0]['text'] == 'Caption'


def test_generated_solid_asset_retains_parent_on_merge():
    import copy
    from product.native_synthesis.regional_gate import _merge_accepted_groups_into_state
    plan = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[0, 0, 120, 100])])
    before = dict(measured=dict(blueprint=plan, text_nodes=[], parent_of={}, host_of={}, shape_styles={}), asset_bundle=dict(assets=[]))
    after = copy.deepcopy(before)
    after['asset_bundle']['assets'] = [dict(id='va_solid_icon', bbox=[20, 20, 30, 30], path='icon.png')]
    after['measured']['parent_of']['va_solid_icon'] = 'card'
    after['measured']['host_of']['va_solid_icon'] = 'card'
    result = _merge_accepted_groups_into_state(before, after, {'va_solid_icon'}, [])
    assert result['measured']['parent_of']['va_solid_icon'] == 'card'
    assert result['measured']['host_of']['va_solid_icon'] == 'card'


@pytest.mark.parametrize('explicit', [False, True, 'mismatch'])
def test_chart_claim_source_changes_only_for_explicit_revision(monkeypatch, explicit):
    import copy
    from product.native_synthesis import regional_gate as gate
    from product.native_synthesis.contracts import TextPatch
    from product.native_synthesis.data_graphics import text_ownership as real_ownership
    source = np.full((100, 200, 3), 245, np.uint8)
    plan = NativeSlideBlueprint(text_blocks=[dict(id='cat', explicit_text='North', bbox=[10, 20, 80, 20])])
    chart = dict(type='chart', id='bars', bbox=[0, 0, 200, 100], categories=['North'], series=[{'values': [1]}], show_data_labels=True, value_format='General', evidence_ids=['ev-cat', 'ev-val'])
    first = dict(measured=dict(blueprint=plan, text_nodes=[node('cat', 'North', [10, 20, 80, 20], 14), node('val', '1', [100, 20, 20, 20], 14)], parent_of={}, host_of={}, shape_styles={}), asset_bundle=dict(assets=[]), ir={'nodes': [chart]})
    second = copy.deepcopy(first)
    second['measured']['text_nodes'][0]['text'] = 'South'
    second['ir']['nodes'][0]['categories'] = ['South']
    if explicit:
        second['patch'] = CropRefinementPatch(text_patches=[TextPatch(id='cat', text='West' if explicit == 'mismatch' else 'South')])
    calls = []
    class Captured(Exception):
        pass
    def capture(measured, ir, *args):
        result = real_ownership(measured, ir, *args)
        calls.append(result)
        if len(calls) == 2:
            assert ('cat' not in result[2]) is (explicit is True)
            raise Captured()
        return result
    monkeypatch.setattr(gate, 'text_ownership', capture)
    with pytest.raises(Captured):
        gate.verify_and_merge_patch_groups(source, source, source, first, second)


def test_cavity_unsuppression_preserves_both_input_bundles(tmp_path):
    from copy import deepcopy
    from product.native_synthesis.contracts import AssetBundle
    source = tmp_path/'source.png'; Image.new('RGB', (300, 200), 'white').save(source)
    ring = tmp_path/'ring.png'; Image.new('RGBA', (100, 100), (0, 0, 0, 0)).save(ring)
    asset = dict(id='ring', asset_kind='icon', bbox=[0, 0, 100, 100], path='ring.png', sha256=hashlib.sha256(ring.read_bytes()).hexdigest(), is_hollow_ring=True)
    bundle = AssetBundle(assets=[asset], suppressed_text_ids=['label'])
    other = bundle.model_copy(deep=True)
    measured = dict(blueprint=NativeSlideBlueprint(), text_nodes=[node('label', 'Inside', [20, 40, 10, 10], 12)], shape_styles={}, parent_of={}, host_of={}, _asset_bundle=other)
    before = deepcopy(measured)
    ir, _ = synthesize_slide_ir(source, hashlib.sha256(source.read_bytes()).hexdigest(), (300, 200), (300, 200), measured, {'color': 'FFFFFF'}, asset_bundle=bundle, out_dir=tmp_path)
    assert any(n['id']=='label' for n in ir['nodes'])
    assert bundle.suppressed_text_ids == other.suppressed_text_ids == ['label']
    assert 'suppressed_text_ids' not in measured
    assert measured == before
    from product.native_synthesis.core.suppression import resolve_effective_suppressed_text_ids
    from product.native_synthesis.review.gate_checks import compute_sibling_overlaps
    assert resolve_effective_suppressed_text_ids(measured, bundle, ir) == set()
    peer = dict(measured['text_nodes'][0], id='peer')
    review_state = dict(measured, text_nodes=[*measured['text_nodes'], peer])
    review_ir = dict(ir, nodes=[*ir['nodes'], dict(next(n for n in ir['nodes'] if n['id']=='label'), id='peer')])
    assert any(hit['kind'] == 'sibling_text_overlap' for hit in compute_sibling_overlaps(review_state, bundle, ir=review_ir))


def test_duplicate_childless_shapes_do_not_occlude_text(tmp_path):
    source = tmp_path/'source.png'; Image.new('RGB', (400, 300), 'white').save(source)
    plan = NativeSlideBlueprint(shapes=[dict(id=name, role='card', bbox=[20, 30, 300, 60], fill_color='F8FAF9') for name in ('persona', 'kb', 'model')])
    label = node('label', 'Knowledge', [30, 40, 160, 30], 16)
    measured = dict(blueprint=plan, text_nodes=[label], shape_styles={name: {'fill': 'F8FAF9'} for name in ('persona', 'kb', 'model')}, parent_of={}, host_of={})
    ir, path = synthesize_slide_ir(source, hashlib.sha256(source.read_bytes()).hexdigest(), (400, 300), (400, 300), measured, {'color': 'FFFFFF'}, extracted_assets=[], out_dir=tmp_path)
    shapes = [n for n in ir['nodes'] if n['type']=='shape']
    assert len(shapes) == 1
    assert shapes[0]['z'] < next(n['z'] for n in ir['nodes'] if n['id']=='label')
    from product.scorecard import inspect_pptx
    result = compile_slide_irs([path], tmp_path/'compiled')
    assert inspect_pptx(result['pptx'], (400, 300))['exploded_view']['occluded_text_count'] == 0


def test_plain_wrapped_prose_preserves_bold_without_bullets(tmp_path):
    source = tmp_path/'source.png'; Image.new('RGB', (400, 300), 'white').save(source)
    label = node('label', 'Lead: content\ncontinued prose', [20, 30, 300, 100], 16)
    label['paragraphs'] = [dict(text='Lead: content', runs=[dict(text='Lead:', bold=True), dict(text=' content', bold=False)]), dict(text='continued prose')]
    measured = dict(blueprint=NativeSlideBlueprint(), text_nodes=[label], shape_styles={}, parent_of={}, host_of={})
    ir, _ = synthesize_slide_ir(source, hashlib.sha256(source.read_bytes()).hexdigest(), (400, 300), (400, 300), measured, {'color': 'FFFFFF'}, extracted_assets=[], out_dir=tmp_path)
    result = next(n for n in ir['nodes'] if n['id']=='label')
    assert all('bullet' not in p for p in result['paragraphs'])
    assert result['paragraphs'][0]['runs'][0]['bold']


def test_kpi_enlargement_respects_adjacent_unit():
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[0, 0, 300, 200]), dict(id='b', role='card', bbox=[320, 0, 300, 200])])
    number = node('number', '3000+', [20, 20, 70, 60], 15)
    unit = node('unit', 'items', [94, 30, 50, 30], 15)
    measured = dict(blueprint=plan, text_nodes=[number, unit, node('reference', '82%', [340, 20, 160, 60], 48)])
    sm._lock_sibling_kpis(measured, (640, 240))
    assert number['bbox'][0] + number['bbox'][2] <= unit['bbox'][0]


def test_asset_module_import_does_not_require_svg_dependencies(monkeypatch):
    import builtins
    import importlib
    from product.native_synthesis import asset_cutout
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if 'svg_vectorizer' in name or name in ('fitz', 'pymupdf') or any(isinstance(arg, tuple) and 'svg_vectorizer' in arg for arg in args):
            raise ImportError('Optional vector dependency unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    importlib.reload(asset_cutout)
    assert callable(asset_cutout.extract_visual_assets)
    monkeypatch.setattr(builtins, '__import__', original)
    importlib.reload(asset_cutout)


def test_conflicting_group_backings_detach_without_occlusion():
    from product.native_synthesis.synthesizer import _order_visible_text
    nodes = [dict(id='a', type='shape', bbox=[0, 0, 100, 100], fill='FFFFFF', z=1),
             dict(id='ta', type='text', bbox=[20, 20, 30, 20], z=2),
             dict(id='b', type='shape', bbox=[0, 0, 100, 100], fill='FFFFFF', z=3),
             dict(id='tb', type='text', bbox=[20, 60, 30, 20], z=4)]
    groups = [dict(id='ga', member_ids=['a', 'ta']), dict(id='gb', member_ids=['b', 'tb'])]
    _order_visible_text(nodes, groups, [])
    ids = [n['id'] for n in nodes]
    assert max(ids.index('a'), ids.index('b')) < min(ids.index('ta'), ids.index('tb'))
    for group in groups:
        indices = sorted(ids.index(i) for i in group['member_ids'])
        assert indices[-1] - indices[0] + 1 == len(indices)


def test_missing_file_uses_only_precomputed_support(tmp_path):
    from product.native_synthesis.clean_canvas import build_clean_background
    source = np.full((100, 160, 3), 245, np.uint8)
    source[30:45, 40:55] = 20
    source[65:75, 95:110] = 80
    support = np.zeros((70, 110), np.uint8); support[10:25, 20:35] = 1
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'))
    result = build_clean_background(source, plan, {}, [], tmp_path,
        extracted_assets=[dict(id='missing', bbox=[20, 20, 110, 70], path='missing.png', cutout_mask=support)])
    out = np.array(Image.open(tmp_path/result['asset_path']))
    assert out[30:45, 40:55].min() > 230
    assert np.array_equal(out[65:75, 95:110], source[65:75, 95:110])


@pytest.mark.parametrize('sparse', [False, True])
def test_ghost_png_recovers_valid_large_icon(tmp_path, monkeypatch, sparse):
    from product.native_synthesis import asset_cutout, svg_vectorizer
    svg = tmp_path/'stub.svg'; svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    rgba = np.zeros((100, 100, 4), np.uint8)
    if sparse:
        rgba[20:22, 20:22] = (20, 80, 180, 255)
        rgba[78:80, 78:80] = (20, 80, 180, 255)
    else:
        rgba[40:60, 40:60] = (20, 80, 180, 255)
    monkeypatch.setattr(svg_vectorizer, 'try_vectorize_assets', lambda *args, **kwargs: {'icon': dict(rgba=rgba, bbox=[20, 20, 100, 100], svg_path=svg)})
    plan = NativeSlideBlueprint(visual_assets=[dict(id='icon', asset_kind='icon', bbox=[20, 20, 100, 100])])
    assets, meta = asset_cutout.extract_visual_assets(np.full((180, 180, 3), 245, np.uint8), plan, {}, {}, [], tmp_path, use_matting=False)
    icon = next(a for a in assets if a['id']=='icon')
    alpha = np.array(Image.open(tmp_path/icon['path']).convert('RGBA'))[..., 3]
    assert min(alpha.shape) >= 14
    assert (alpha < 8).mean() < .94 and (alpha == 255).any()
    assert icon['bbox'][2] < 100
    assert not (tmp_path/icon['path']).with_suffix('.svg').exists()
    if sparse:
        assert (alpha == 255).all()


@pytest.mark.parametrize('text', ['', '  ', '11', 'Index'])
def test_kpi_guard_leaves_short_indices_and_nonvalues_alone(text):
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[0, 0, 300, 200]), dict(id='b', role='card', bbox=[320, 0, 300, 200])])
    label = node('index', text, [20, 20, 70, 60], 15)
    measured = dict(blueprint=plan, text_nodes=[label, node('value', '82%', [340, 20, 160, 60], 48)])
    sm._lock_sibling_kpis(measured, (640, 240))
    assert label['font']['size_pt'] == 15


def test_v20_overflow_clamps_and_syncs_font():
    plan = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[1173, 722, 310, 188])])
    text = node('action', '\u8f6c\u4ea4\u4eba\u5de5\uff0c\u8bb0\u5f55\u672a\u547d\u4e2d', [1193, 801, 372.2, 37], 25.2)
    text['wrap'] = False
    text['paragraphs'] = [{'font': {'size_pt': 25.2}}]
    measured = dict(blueprint=plan, text_nodes=[text], shape_styles={}, parent_of={}, host_of={})
    sm._finalize_layout(measured, (1920, 1080))
    assert text['bbox'][0] + text['bbox'][2] <= 1483
    assert text['font']['size_pt'] < 25.2
    assert text['paragraphs'][0]['font']['size_pt'] == text['font']['size_pt']


def test_v20_prefix_composite_with_crossing_line(tmp_path):
    import json
    from product.native_synthesis.clean_canvas import _load_layerd_prefix_composites, _pre_scrub_text_and_logos_with_layerd
    matte = np.full((120, 180, 4), 140, np.uint8)
    matte[..., 3] = 255
    clean = np.full_like(matte, 255)
    cv2.line(clean, (0, 10), (179, 110), (30, 120, 220, 255), 2)
    top = np.zeros_like(matte)
    cv2.putText(top, 'TEST', (45, 65), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0, 255), 2)
    source = np.asarray(Image.alpha_composite(Image.fromarray(clean), Image.fromarray(top)))[..., :3]
    for i, array in enumerate([matte, clean, top]):
        Image.fromarray(array).save(tmp_path / f'{i}.png')
    (tmp_path / 'manifest.json').write_text(json.dumps({'layers': [dict(z=i, file=f'{i}.png') for i in range(3)]}))
    prefixes = _load_layerd_prefix_composites(tmp_path, source)
    assert prefixes[0][0] == 2
    blank = np.zeros(source.shape[:2], bool)
    result, settled, ids = _pre_scrub_text_and_logos_with_layerd(source, prefixes, [('title', [43, 48, 52, 20], 10)], blank, blank)
    assert ids == {'title'}
    assert np.abs(result.astype(float) - clean[..., :3]).mean() < 1.5


def test_v20_spanning_banner_keeps_width():
    plan = NativeSlideBlueprint(shapes=[dict(id='a', role='card', bbox=[20, 20, 160, 140]), dict(id='b', role='card', bbox=[200, 20, 160, 140])])
    text = node('banner', 'Shared heading across columns', [40, 40, 300, 30], 18)
    measured = dict(blueprint=plan, text_nodes=[text], shape_styles={}, parent_of={}, host_of={})
    sm._finalize_layout(measured, (400, 200))
    assert text['bbox'][2] >= 300


@pytest.mark.parametrize('storage', ['alpha_mask', 'cutout_mask', 'png'])
def test_v20_adjacent_icon_corner_does_not_protect_title(tmp_path, storage):
    from product.native_synthesis.clean_canvas import build_clean_background
    source = np.full((150, 240, 3), 254, np.uint8)
    alpha = np.zeros((40, 40), np.uint8)
    cv2.circle(alpha, (20, 20), 12, 255, -1)
    source[50:90, 40:80][alpha > 0] = [20, 90, 180]
    source[50:58, 78:80] = 0
    source[50:58, 84:105] = 0
    asset = dict(id='icon', bbox=[40, 50, 40, 40])
    if storage == 'png':
        rgba = np.dstack([source[50:90, 40:80], alpha])
        Image.fromarray(rgba).save(tmp_path / 'icon.png')
        asset['path'] = 'icon.png'
    else:
        asset[storage] = alpha if storage == 'alpha_mask' else alpha > 0
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='shell', role='card', bbox=[20, 30, 200, 100])], visual_assets=[dict(id='icon', asset_kind='icon', bbox=[40, 50, 40, 40])], text_blocks=[dict(id='title', explicit_text='Title', bbox=[78, 50, 28, 8])])
    build_clean_background(source, plan, {}, [], tmp_path, preserved_shell_shape_ids={'shell'}, extracted_assets=[asset], confirmed_asset_ids={'icon'})
    result = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert result[50:58, 78].min() > 240


def test_v20_jpeg_logo_ring_is_not_sampled_inward(tmp_path):
    from product.native_synthesis.clean_canvas import build_clean_background
    source = np.full((140, 220, 3), 254, np.uint8)
    source[46:84, 76:124] = [215, 232, 246]
    source[50:80, 80:120] = [20, 100, 190]
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), visual_assets=[dict(id='logo', asset_kind='logo', bbox=[80, 50, 40, 30])])
    build_clean_background(source, plan, {}, [], tmp_path, confirmed_asset_ids={'logo'})
    result = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert result[46:84, 76:124].min() >= 248


@pytest.mark.parametrize('prefix', ['shell_', 'va_solid_', 'svec-'])
def test_v20_suppressed_backing_never_settled(tmp_path, monkeypatch, prefix):
    from product.native_synthesis import clean_canvas as cc
    source = np.full((120, 180, 3), 254, np.uint8)
    source[35:85, 40:140] = [80, 130, 190]
    plan = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'), shapes=[dict(id='badge', role='header_pill', bbox=[40, 35, 100, 50])], text_blocks=[dict(id='title', explicit_text='Title', bbox=[45, 45, 60, 20])])
    observed = []
    original = cc._pre_scrub_text_and_logos_with_layerd
    def inspect(*args):
        observed.append(args[-1].copy())
        return original(*args)
    monkeypatch.setattr(cc, '_pre_scrub_text_and_logos_with_layerd', inspect)
    cc.build_clean_background(source, plan, {}, [], tmp_path, suppressed_shape_ids={'badge'}, confirmed_asset_ids={prefix + 'badge'}, extracted_assets=[dict(id=prefix + 'badge', bbox=[40, 35, 100, 50], alpha_mask=np.full((50, 100), 255, np.uint8))])
    assert observed[0][35:85, 40:140].all()
    result = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert result[45:75, 50:130].min() > 240


@pytest.mark.parametrize('role', ['card', 'header_pill'])
def test_v20_centered_owned_label_keeps_symmetry(role, monkeypatch):
    # Isolate the final overflow guard from the earlier grid-placement pass.
    monkeypatch.setattr(sm, '_align_text_grid', lambda *args, **kwargs: None)
    shapes = [dict(id='card', role='card', bbox=[79, 60, 160, 100])]
    if role == 'header_pill':
        shapes.append(dict(id='pill', role='header_pill', bbox=[150, 70, 160, 40]))
    parent = 'card' if role == 'card' else 'pill'
    # Exercise symmetric overflow correction; ordinary compact labels are
    # covered by test_compact_multiline_labels_share_symmetric_container_height.
    box = [77, 80, 164, 30] if role == 'card' else [152, 75, 156, 30]
    text = node('label', 'Label', box, 18)
    text['align'] = 'center'
    measured = dict(blueprint=NativeSlideBlueprint(shapes=shapes, text_blocks=[dict(id='label', explicit_text='Label', parent_id=parent, bbox=box, align='center')]), text_nodes=[text], shape_styles={}, parent_of={'label': parent}, host_of={'label': parent})
    sm._finalize_layout(measured, (400, 240))
    expected_center = 159 if role == 'card' else 230
    assert abs(text['bbox'][0] + text['bbox'][2] / 2 - expected_center) < .01
    assert '_cross_card_spanning' not in text


def test_v20_side_by_side_center_aligned_captions_keep_distinct_positions():
    boxes = [[198, 990, 151, 28], [882, 990, 149, 28]]
    identifiers = ['t_cap_src', 't_cap_dbg']
    blocks = [dict(id=ident, explicit_text='Caption', parent_id='s_card_left', bbox=box, align='center') for ident, box in zip(identifiers, boxes)]
    plan = NativeSlideBlueprint(shapes=[dict(id='s_card_left', role='card', bbox=[78, 280, 1058, 760])], text_blocks=blocks)
    texts = [node(ident, 'Caption', list(box), 18) for ident, box in zip(identifiers, boxes)]
    for text in texts:
        text['align'] = 'center'
    parents = {ident: 's_card_left' for ident in identifiers}
    measured = dict(blueprint=plan, text_nodes=texts, shape_styles={}, parent_of=parents, host_of=parents.copy())
    sm._finalize_layout(measured, (1920, 1080))
    assert texts[0]['bbox'][0] == pytest.approx(198)
    assert texts[1]['bbox'][0] == pytest.approx(882)
    assert texts[0]['bbox'][0] + texts[0]['bbox'][2] < texts[1]['bbox'][0]
