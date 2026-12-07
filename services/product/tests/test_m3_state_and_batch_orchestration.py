"""M3 state identity, explicit lineage, bounded verification and worker batching."""
from collections.abc import MutableMapping
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.core.state import SlideState, FieldLock, normalize_lock_field, clone_measured_state
from product.native_synthesis.core.lineage import EntityLineage
from product.native_synthesis.core.units import pt_to_px, px_to_pt, scale_1080, snap_half_pt
from product.native_worker.runner import Runner, _normalize_source_canvas
from product.native_worker.config import Config
from product.native_synthesis.orchestration.render_budget import verify_hybrid_deck
from test_native_worker_phase2 import spec, backend, fixture_ir


def test_units_and_state_identity():
    assert pt_to_px(72) == 96
    assert px_to_pt(96) == 72
    assert scale_1080(12, 960, 540) == 6
    assert snap_half_pt(10.26) == 10.5
    assert snap_half_pt(1) == 5.5
    assert snap_half_pt(100) == 72
    assert normalize_lock_field(FieldLock.SIZE_PT) == 'size_pt'
    state = SlideState(locked_fields={'a': {'font_size'}}, _locked_fields={'a': {'bbox'}})
    assert isinstance(state, (dict, MutableMapping))
    assert state['locked_fields'] is state['_locked_fields']
    assert state.locked_fields == {'a': {'bbox', 'size_pt'}}
    assert {**state}['locked_fields'] is state.locked_fields
    state['_locked_fields'] = {'b': {'font_size'}}
    assert state.locked_fields == {'b': {'size_pt'}}
    clone = clone_measured_state(state)
    assert clone.locked_fields is clone['_locked_fields']
    assert clone.locked_fields is not state.locked_fields
    assert clone.lineage is not state.lineage


def test_explicit_lineage_overrides_prefixes_and_clones():
    state = SlideState()
    for representation, kind in [('va_solid_x', 'solid_png'), ('svec-x', 'vector_custom'),
                                  ('shell_x', 'preserved_shell'), ('child_badge', 'solid_png')]:
        state.lineage.record('source', representation, kind)
        assert state.lineage.source_for(representation) == 'source'
    assert state.lineage.reprs_for('source') == {'va_solid_x', 'svec-x', 'shell_x', 'child_badge'}
    assert state.lineage.source_for('va_solid_legacy') == 'legacy'
    clone = clone_measured_state(state)
    clone.lineage.record('other', 'child_badge', 'solid_png')
    assert state.lineage.source_for('child_badge') == 'source'
    assert 'child_badge' not in clone.lineage.reprs_for('source')


@pytest.mark.parametrize('size', [(1280, 720), (1920, 1080), (1200, 1200)])
def test_normalization_preserves_pixels_or_geometry(tmp_path, size):
    pixels = np.full((size[1], size[0], 3), 230, dtype=np.uint8)
    pixels[size[1]//4:3*size[1]//4, size[0]//4:3*size[0]//4] = [20, 30, 40]
    source, target = tmp_path/'source.png', tmp_path/'normalized.png'
    Image.fromarray(pixels).save(source)
    _normalize_source_canvas(source, target, 1280, 720)
    result = np.asarray(Image.open(target))
    if size == (1280, 720):
        assert np.array_equal(pixels, result)
    elif size == (1920, 1080):
        assert np.array_equal(result, np.asarray(Image.fromarray(pixels).resize((1280,720), Image.Resampling.LANCZOS)))
    else:
        assert np.all(result[:, :280] == 230)
        ys, xs = np.where(result[..., 0] < 100)
        assert abs((xs.max()-xs.min()) - (ys.max()-ys.min())) <= 1


@pytest.mark.parametrize('poison', [False, True])
def test_production_batches_pages_and_isolates_failure(tmp_path, monkeypatch, poison):
    from product.native_synthesis import pipeline
    job = spec(count=3)
    client, calls, uploads, _ = backend(tmp_path, job)
    batches, singles = [], []
    def batch(paths, directory, **kwargs):
        batches.append(paths)
        if poison:
            raise ValueError('poison page')
        return {'pages': [{'ir': str(fixture_ir(directory/f'page-{i}'))} for i in range(3)]}
    def single(source, directory, **kwargs):
        singles.append(source)
        if source.parent.name == 'page-02':
            raise ValueError('poison page')
        return {'ir_path': fixture_ir(directory/'fresh')}
    monkeypatch.setattr(pipeline, 'reconstruct_deck_native', batch)
    monkeypatch.setattr(pipeline, 'reconstruct_page_native', single)
    runner = Runner(Config(token='test-worker-secret', work_root=tmp_path/'jobs', render_backend='preview'), client)
    result = runner.run(job)
    assert len(batches) == 1 and len(batches[0]) == 3
    assert len(singles) == (3 if poison else 0)
    assert sum(page['finalIncluded'] for page in result['pages']) == (2 if poison else 3)
    for page in job['pages']:
        if poison and page['originalPage'] == 2:
            continue
        assert any(url.endswith(page['uploadBundleUrl']) for url in uploads)
        assert any(url.endswith(page['uploadPreviewUrl']) for url in uploads)
    assert any(url.endswith(job['uploadOutputUrl']) for url in uploads)
    assert sum(url.endswith('/progress') for url in calls) == 3


def test_four_groups_have_two_hybrid_verification_renders(tmp_path):
    picture = tmp_path/'render.png'
    Image.new('RGB', (8,8), 'white').save(picture)
    groups = [{'group_id': str(i), 'object_ids': [str(i)], 'reject_reasons': []} for i in range(4)]
    page = dict(ir_path=tmp_path/'current.json', source_rgb=np.zeros((8,8,3), dtype=np.uint8), pass1_state={})
    info = dict(hybrid=True, kept_groups=groups, pass1_render_rgb=page['source_rgb'],
                review_entry={'patch_groups': [dict(g) for g in groups]})
    compilations, renders = [], []
    def compile(paths, directory):
        compilations.append(directory)
        return {'pptx': directory/'result.pptx', 'previews': [picture]}
    def render(*args, **kwargs):
        renders.append(args)
        return [picture], 'preview_fallback'
    def verify(*args, **kwargs):
        remaining = args[5]
        return dict(any_rejected=True, accepted_groups=remaining[1:], rejected_groups=remaining[:1], merged_state={})
    pipe = SimpleNamespace(compile_slide_irs=compile, _office_text_layouts=lambda *a: {},
                           verify_and_merge_patch_groups=verify, _stage_verified_subset=lambda *a: None,
                           _restore_first_pass=lambda page: page.update(restored=True))
    verify_hybrid_deck(pipe, [page], {1: info}, tmp_path, {'pptx': picture}, [picture], 'preview_fallback', render)
    assert len(renders) == 2 and len(compilations) == 2
    assert page['restored']


def test_custom_ir_path_does_not_touch_main(tmp_path):
    from product.native_synthesis.emit.ir_emitter import synthesize_slide_ir
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from product.materialize import digest
    source = tmp_path/'source.png'
    Image.new('RGB', (160,90), 'white').save(source)
    main = tmp_path/'slideir.json'
    main.write_bytes(b'original')
    state = SlideState(blueprint=NativeSlideBlueprint(), text_nodes=[], shape_styles={}, parent_of={}, host_of={})
    _, path = synthesize_slide_ir(source, digest(source), (160,90), (160,90), state,
                                 {'color': 'FFFFFF'}, out_dir=tmp_path,
                                 output_ir_path=tmp_path/'candidate.json')
    assert path == tmp_path/'candidate.json'
    assert path.is_file() and main.read_bytes() == b'original'

@pytest.mark.parametrize('rejected', [False, True])
def test_render_telemetry_includes_precalibration(tmp_path, monkeypatch, rejected):
    import json
    from test_deck_harmonizer import test_deck_calibrates_before_gate_and_preserves_rollback
    test_deck_calibrates_before_gate_and_preserves_rollback(monkeypatch, tmp_path, rejected, False)
    summary = json.loads((tmp_path/'out/summary.json').read_text('utf-8'))
    # Draft + pre-calibration + optional candidate render, even when candidate is rejected.
    assert summary['total_deck_renders'] == 2 + int(rejected)


def test_only_structural_progress_relaxes_antialiasing_tolerance():
    from product.native_synthesis.orchestration.render_budget import nondegradation_tolerance
    assert nondegradation_tolerance([]) == .05
    assert nondegradation_tolerance([{'overlap_before': 2, 'overlap_after': 2}]) == .05
    assert nondegradation_tolerance([{'overlap_before': 2, 'overlap_after': 1}]) == .35
    assert nondegradation_tolerance([{'exploded_view_before': 1, 'exploded_view_violations': 0}]) == .35

@pytest.mark.parametrize('representation,kind', [('va_solid_unrelated', 'solid_png'),
    ('svec-unrelated', 'vector_custom'), ('shell_unrelated', 'preserved_shell'), ('child_badge', 'solid_png')])
def test_explicit_lineage_couples_and_restores_parent(monkeypatch, representation, kind):
    from product.native_synthesis.regional_gate import _merge_accepted_groups_into_state, build_disjoint_patch_groups
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from product.native_synthesis import asset_cutout
    plan = NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', bbox=[20,20,40,40])])
    measured = SlideState(blueprint=plan, text_nodes=[], parent_of={}, host_of={}, shape_styles={})
    measured.lineage.record('badge', representation, kind)
    before = dict(measured=measured, asset_bundle=dict(assets=[], preserved_shell_shape_ids=['badge']))
    after = dict(measured=measured, asset_bundle=dict(assets=[dict(id=representation, bbox=[20,20,40,40], path='badge.png')],
                                                  suppressed_shape_ids=['badge']))
    groups = build_disjoint_patch_groups(before, after, (100,100))
    assert any({'badge', representation} <= set(group['object_ids']) for group in groups)
    monkeypatch.setattr(asset_cutout, 'duplicate_badge_icons', lambda *a, **k: {representation})
    merged = _merge_accepted_groups_into_state(before, after, {'badge', representation}, [])
    assert merged['asset_bundle'].suppressed_shape_ids == []
    assert merged['asset_bundle'].preserved_shell_shape_ids == ['badge']
