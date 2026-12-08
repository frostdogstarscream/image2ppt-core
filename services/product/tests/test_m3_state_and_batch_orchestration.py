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


@pytest.mark.parametrize('page_count', [2, 3])
@pytest.mark.parametrize('backend_name', ['office_com', 'preview_fallback'])
def test_mixed_hybrid_winners_keep_whole_deck_office_receipts(tmp_path, page_count, backend_name):
    """Synthetic renderer receipts exercise the real package reader and calibration entry."""
    import copy
    import json
    from product.materialize import digest, write
    from product.native_synthesis import pipeline

    pages, candidates = [], {}
    for index in range(1, page_count + 1):
        directory = tmp_path / f'page-{index}'
        baseline_ir = {'nodes': [], 'revision': 'pass1'}
        baseline_path = directory / 'pass1.json'
        write(baseline_path, baseline_ir)
        pages.append(dict(work_dir=directory, image_size=(32, 24), ir=copy.deepcopy(baseline_ir),
                          ir_path=baseline_path, source_rgb=np.full((24, 32, 3), 255, np.uint8),
                          measured={}, pass1_state={'ir': baseline_ir, 'ir_path': baseline_path}))

    compilations, render_calls, pictures_by_stage = [], [], {}

    def compile_deck(paths, directory):
        directory.mkdir()
        pptx = directory / 'result.pptx'
        # Distinct package bytes require new receipts even when a page's pixels are unchanged.
        pptx.write_text(json.dumps([json.loads(path.read_text()) for path in paths]) + directory.name)
        compilations.append(directory.name)
        return {'pptx': pptx, 'previews': []}

    def render_deck(pptx, paths, directory, *, fallback_previews):
        directory.mkdir()
        pictures = []
        for index in range(1, len(paths) + 1):
            picture = directory / f'page-{index:02d}-before.png'
            Image.new('RGB', (32, 24), 'white').save(picture)
            write(directory / f'page-{index:02d}-text.json', {
                'pptx_sha256': digest(pptx), 'png_sha256': digest(picture),
                'slide': index, 'source_px': [32, 24], 'objects': {},
            })
            pictures.append(picture)
        write(directory / 'report.json', {'pptx_sha256': digest(pptx)})
        render_calls.append(directory.name)
        pictures_by_stage[directory.name] = pictures
        return pictures, backend_name

    draft = compile_deck([page['ir_path'] for page in pages], tmp_path / 'draft_compile')
    draft_renders, _ = render_deck(draft['pptx'], [page['ir_path'] for page in pages],
                                   tmp_path / 'draft_render', fallback_previews=[])
    for index in (1, 2):
        page = pages[index - 1]
        page['ir'] = {'nodes': [], 'revision': 'hybrid'}
        page['ir_path'] = page['work_dir'] / 'hybrid.json'
        write(page['ir_path'], page['ir'])
        groups = [{'group_id': f'{index}-{part}', 'reject_reasons': []} for part in range(2)]
        candidates[index] = dict(hybrid=True, kept_groups=groups, pass1_render_rgb=page['source_rgb'],
                                 review_entry={'patch_groups': copy.deepcopy(groups)})

    def verify(*args, slide, **kwargs):
        remaining = args[5]
        if slide == 1:
            return {'any_rejected': False}
        return dict(any_rejected=True, accepted_groups=remaining[1:], rejected_groups=remaining[:1],
                    merged_state={'ir': {'nodes': [], 'revision': 'verified_subset'}})

    def stage_subset(page, state, iteration):
        page['ir'] = state['ir']
        write(page['ir_path'], page['ir'])

    def restore(page):
        page.update(ir=copy.deepcopy(page['pass1_state']['ir']), ir_path=page['pass1_state']['ir_path'])

    pipe = SimpleNamespace(compile_slide_irs=compile_deck, _office_text_layouts=pipeline._office_text_layouts,
                           verify_and_merge_patch_groups=verify, _stage_verified_subset=stage_subset,
                           _restore_first_pass=restore)
    package, pictures, backend, revised = verify_hybrid_deck(
        pipe, pages, candidates, tmp_path, draft, draft_renders, backend_name, render_deck)
    assert revised and candidates[1]['kept_groups'] and not candidates[2]['kept_groups']
    assert pages[0]['ir']['revision'] == 'hybrid' and pages[1]['ir']['revision'] == 'pass1'
    assert candidates[2]['review_entry']['reverted_to_verified_pass1']
    assert compilations == ['draft_compile', 'final_compile', 'final_verified_1_compile', 'final_winners_compile']
    if backend_name == 'office_com':
        # Do not mock read_package or receipt validation: stale mixed receipts must fail here.
        calibrated, rendered, method, changes = pipeline._calibrate_office_text(
            pages, package, pictures, backend, tmp_path / 'calibration', render_budget=0, eligible_pages=set())
        assert calibrated is package and rendered is pictures and method == 'office_com' and changes == {}
        assert set(pipeline._office_text_layouts(pictures, backend, package['pptx'], pages, require_png=True)) == set(range(1, page_count + 1))
        assert render_calls == ['draft_render', 'final_render', 'final_verified_1_render', 'final_winners_render']
        assert all(picture.parent.name == 'final_winners_render' for picture in pictures)
        report = json.loads((pictures[0].parent / 'report.json').read_text())
        assert report['pptx_sha256'] == digest(package['pptx'])
        stale = list(pictures_by_stage['final_verified_1_render'])
        stale[1] = draft_renders[1]
        with pytest.raises(pipeline.CalibrationVerificationError, match='Incomplete or mismatched whole-deck Office receipts'):
            pipeline._calibrate_office_text(pages, package, stale, backend, tmp_path / 'stale',
                                            render_budget=0, eligible_pages=set())
    else:
        assert backend == 'preview_fallback'
        assert render_calls == ['draft_render', 'final_render', 'final_verified_1_render']
        assert pictures[1] == draft_renders[1]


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

@pytest.mark.parametrize('depth', [2, 3])
def test_transitive_lineage_grouping_and_rollback(monkeypatch, depth):
    from product.native_synthesis.regional_gate import _merge_accepted_groups_into_state, build_disjoint_patch_groups
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from product.native_synthesis import asset_cutout
    chain = ['badge', 'child'] + (['intermediate'] if depth == 3 else []) + ['svec-child']
    measured = SlideState(blueprint=NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', bbox=[20,20,40,40])]),
                         text_nodes=[], parent_of={}, host_of={}, shape_styles={})
    for parent, child in zip(chain, chain[1:]):
        measured.lineage.record(parent, child, 'solid_png')
    assert measured.lineage.source_for(chain[-1]) == 'badge'
    assert list(measured.lineage.reprs_for('badge')) == chain[1:]
    before = dict(measured=measured, asset_bundle=dict(assets=[], preserved_shell_shape_ids=['badge']))
    after = dict(measured=measured, asset_bundle=dict(assets=[dict(id=chain[-1], bbox=[20,20,40,40], path='badge.png')],
                                                  suppressed_shape_ids=chain[:-1]))
    groups = build_disjoint_patch_groups(before, after, (100,100))
    assert any({'badge', chain[-1]} <= set(group['object_ids']) for group in groups)
    monkeypatch.setattr(asset_cutout, 'duplicate_badge_icons', lambda *a, **k: {chain[-1]})
    merged = _merge_accepted_groups_into_state(before, after, set(chain), [])
    assert merged['asset_bundle'].suppressed_shape_ids == []
    assert merged['asset_bundle'].preserved_shell_shape_ids == ['badge']


def test_lineage_cycles_and_surviving_siblings():
    lineage = EntityLineage()
    lineage.record('badge', 'badge', 'solid_png')
    assert lineage.sources == {}
    lineage.record('badge', 'child', 'solid_png')
    lineage.record('child', 'tip', 'vector_custom')
    lineage.record('badge', 'sibling', 'solid_png')
    assert lineage.released_sources(['tip'], ['sibling']) == set()
    assert lineage.released_sources(['tip'], []) == {'badge', 'child'}
    lineage.record('tip', 'badge', 'solid_png')
    assert {lineage.source_for(key) for key in ('badge', 'child', 'tip')} == {'badge'}
    assert list(lineage.reprs_for('badge')) == ['child', 'tip', 'sibling']
    assert len(lineage.ancestors_for('tip')) == 2


@pytest.mark.parametrize('depth', [2, 3])
def test_extraction_releases_entire_lost_chain(tmp_path, monkeypatch, depth):
    from product.native_synthesis.assets import extractor
    from product.native_synthesis import svg_vectorizer
    from product.native_synthesis.contracts import NativeSlideBlueprint
    monkeypatch.setattr(svg_vectorizer, 'try_vectorize_assets', lambda *a, **k: {})
    chain = ['badge', 'child'] + (['intermediate'] if depth == 3 else []) + ['svec-child']
    measured = SlideState(preserved_shell_shape_ids=['badge'])
    for parent, child in zip(chain, chain[1:]):
        measured.lineage.record(parent, child, 'solid_png')
    def fallback(**kwargs):
        kwargs['suppressed_shape_ids'].extend(chain[:-1])
        kwargs['shape_suppression_owner']['badge'] = chain[-1]
        Image.new('RGBA', (20,20), (0,0,0,0)).save(kwargs['png_path'])
        kwargs['extracted_assets'].append(dict(id=chain[-1], asset_kind='icon', bbox=[20,20,20,20], path=kwargs['rel_asset_path']))
    monkeypatch.setattr(extractor, '_extract_asset_pixels', fallback)
    plan = NativeSlideBlueprint(shapes=[dict(id='badge', role='circle_badge', bbox=[15,15,30,30])],
                               visual_assets=[dict(id=chain[-1], asset_kind='icon', parent_id='badge', bbox=[20,20,20,20])])
    _, meta = extractor.extract_visual_assets(np.full((100,100,3), 255, np.uint8), plan, {}, {}, [], tmp_path,
                                              use_matting=False, measured=measured)
    assert meta['suppressed_shape_ids'] == []
    assert meta['preserved_shell_shape_ids'] == ['badge']


@pytest.mark.parametrize('external', [False, True])
def test_nested_ir_resources_compile_without_touching_main(tmp_path, external):
    from product.native_synthesis.emit.ir_emitter import synthesize_slide_ir
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from product.native_synthesis.compiler_bridge import compile_slide_irs
    from product.materialize import digest
    root = tmp_path/'work'
    (root/'assets').mkdir(parents=True)
    source = root/'source.png'
    Image.new('RGB', (160,90), 'white').save(source)
    icon = root/'assets/icon.png'
    Image.new('RGB', (20,20), 'red').save(icon)
    plan = NativeSlideBlueprint(shapes=[dict(id='card',role='card',bbox=[5,5,80,70])],
                               visual_assets=[dict(id='icon',asset_kind='icon',parent_id='card',bbox=[10,10,20,20])])
    rgba = np.full((70,80,4), 255, dtype=np.uint8)
    measured = SlideState(blueprint=plan, text_nodes=[], shape_styles={}, parent_of={'icon':'card'}, host_of={},
                         decorations={'card': {'card_rgba': rgba, 'card_bbox': [5,5,80,70]}})
    main = root/'slideir.json'
    main.write_bytes(b'untouched')
    destination = (tmp_path/'other' if external else root)/'nested/sub/candidate.json'
    ir, path = synthesize_slide_ir(source, digest(source), (160,90), (160,90), measured,
        dict(color='FFFFFF',asset_id='bg',asset_path='source.png',sha256=digest(source)),
        extracted_assets=[dict(id='icon',asset_kind='icon',bbox=[10,10,20,20],parent_id='card',path='assets/icon.png',sha256=digest(icon))],
        out_dir=root, output_ir_path=destination)
    assert len(ir['assets']) >= 3
    for relative in [ir['source_image'], *[asset['path'] for asset in ir['assets']]]:
        assert (path.parent/relative).is_file()
        assert (path.parent/relative).resolve().is_relative_to(path.parent.resolve())
    compiled = compile_slide_irs([path], tmp_path/'compiled')
    assert Path(compiled['pptx']).is_file()
    assert main.read_bytes() == b'untouched'
