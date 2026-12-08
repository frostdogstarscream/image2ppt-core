"""Offline regressions for review evidence, paid dispatch, rendering and pixel scale."""
import ast
from functools import wraps
from hashlib import sha256
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
from PIL import Image
import pytest

from product import model_gateway, office_host
from product.model_protocol import PipelineError
from product.config import redact
from product.native_worker import key_pool_adapter
from product.vlm_provider import OpenAICompatReviewer
from product.native_synthesis import blueprint, crop_review, one_shot_review, pipeline
from product.native_synthesis.calibration import text_calibration
from product.native_synthesis.contracts import CVAnchor, CVAnchorPack, CropRefinementPatch, FailingRegion, NativeSlideBlueprint
from product.native_synthesis.emit import compiler_bridge, data_graphics
from product.native_synthesis.orchestration import deck_runner
from product.native_synthesis.planning import blueprint_vlm
from product.native_synthesis.review import crop_vlm, patch_request, regional_evaluator
from product.native_synthesis.review.auto_repairs import merge_crop_patches
from product.native_synthesis.review.quality_hard_gate import evaluate_delivery_hard_gate
from product.native_synthesis.style_layout import text_deoverlap
from product.vlm_reservation import VlmReplayBlocked, cached_vlm_request, vlm_reservation_scope


@pytest.fixture(params=['whole', 'crop'])
def review(request, monkeypatch, tmp_path):
    pixels = np.full((72, 128, 3), 220, np.uint8)
    source = tmp_path / 'source.png'
    Image.fromarray(pixels).save(source)
    measured = dict(blueprint=NativeSlideBlueprint(), shape_styles={}, text_nodes=[])
    region = FailingRegion(region_id='r', bbox=[2, 3, 40, 20])
    actor = SimpleNamespace(model='fixture', reported_model=None, last_usage=None, ask=Mock())
    enabled = Mock(return_value=True)
    if request.param == 'whole':
        monkeypatch.setattr(one_shot_review, 'vision_actor', lambda job: actor)
        monkeypatch.setattr(patch_request, 'has_vision_model', enabled)
        def run():
            return patch_request.request_one_shot_patch(source, source, measured, tmp_path)
    else:
        monkeypatch.setattr(crop_review, 'vision_actor', lambda job: actor)
        monkeypatch.setattr(crop_vlm, 'has_vision_model', enabled)
        def run():
            return crop_vlm.request_crop_refinement_patches(pixels, pixels, measured, [region], None, tmp_path)
    return run, actor.ask, enabled


@pytest.mark.parametrize('payload', [[], {}, {'notes': ['seen']}, {'patch': [{}]}])
def test_unverified_review_is_retryable_and_never_cached_as_pass(review, payload, tmp_path):
    run, ask, _ = review
    ask.side_effect = [payload, {'dropped_ids': ['s']}]
    patch, receipt = run()
    assert patch.verdict == 'UNAVAILABLE' and receipt['status'] == 'FAILED'
    assert 'Empty or unverified VLM review payload' in receipt['error']
    assert json.loads(next(tmp_path.glob('*.json')).read_text())['status'] == 'FAILED'
    assert run()[0].verdict == 'REVISE'
    patch, cached = run()
    assert patch.dropped_ids == ['s'] and cached['status'] == 'READY' and not cached['vlm_called']
    assert ask.call_count == 2


def test_skipped_review_does_not_claim_pass(review):
    run, ask, enabled = review
    enabled.return_value = False
    patch, receipt = run()
    assert (patch.verdict, receipt['status']) == ('SKIPPED', 'SKIPPED_NO_VISION_MODEL')
    ask.assert_not_called()
    patch, receipt = crop_vlm.request_crop_refinement_patches(None, None, {}, [], None, '.')
    assert (patch.verdict, receipt['status']) == ('SKIPPED', 'SKIPPED_NO_REGIONS')


def test_review_unknown_outcome_blocks_replay(review):
    run, ask, _ = review
    ask.side_effect = model_gateway.AmbiguousTransportError('read timed out')
    for called in (True, False):
        patch, receipt = run()
        assert (patch.verdict, receipt['status'], receipt['vlm_called']) == ('UNAVAILABLE', 'UNKNOWN_IN_FLIGHT', called)
    assert ask.call_count == 1


@pytest.mark.parametrize('verdict', ['SKIPPED', 'UNAVAILABLE'])
def test_no_unverified_edits_reach_pass_one(verdict):
    unverified = CropRefinementPatch(verdict=verdict, dropped_ids=['keep'])
    merged = merge_crop_patches(CropRefinementPatch(), unverified)
    assert merged.verdict == verdict and not merged.dropped_ids
    original = {'blueprint': NativeSlideBlueprint(), 'text_nodes': [{'id': 'keep'}]}
    result, changed = one_shot_review.apply_refinement_patch(None, original, unverified, [], {})
    assert not changed and result['text_nodes'] == original['text_nodes']
    deterministic = CropRefinementPatch(dropped_ids=['fix'])
    assert merge_crop_patches(deterministic, unverified).dropped_ids == ['fix']


@pytest.mark.parametrize('status,verdict', [('SKIPPED_NO_VISION_MODEL', 'SKIPPED'),
                                           ('FAILED', 'UNAVAILABLE'), ('UNKNOWN_IN_FLIGHT', 'UNAVAILABLE')])
def test_deck_preserves_first_package_and_reports_review(tmp_path, monkeypatch, status, verdict):
    from test_deck_harmonizer import _audit_deck
    source, _ = _audit_deck(monkeypatch, tmp_path, [['label']])
    fixture_page = pipeline.reconstruct_page_native

    @wraps(fixture_page)
    def reconstruct(*args, **kwargs):
        page = fixture_page(*args, **kwargs)
        page.update(ocr_data={}, fonts_data={}, text_free_surface=SimpleNamespace(
            plate_rgb=page['source_rgb'], settled_mask=None, stack=None, prefixes=None))
        return page

    monkeypatch.setattr(pipeline, 'reconstruct_page_native', reconstruct)
    region = FailingRegion(region_id='r', bbox=[0, 0, 20, 20])
    monkeypatch.setattr(pipeline, 'evaluate_regional_gate', lambda *a, **kw: {
        'verdict': 'REVISE', 'global_mae': 10, 'failing_regions': [region], 'checks': {}})
    monkeypatch.setattr(pipeline, 'run_deterministic_auto_repairs', lambda *a, **kw: (
        CropRefinementPatch(), {'remaining_regions': [region]}))
    monkeypatch.setattr(pipeline, 'request_crop_refinement_patches', lambda *a, **kw: (
        CropRefinementPatch(verdict=verdict), {'status': status, 'vlm_called': status == 'FAILED'}))
    out = tmp_path / 'deck'
    summary = pipeline.reconstruct_deck_native([source], out, run_vlm_review=True, max_office_renders=0)
    assert Path(summary['pptx']).read_bytes() == (out / 'draft_compile/fake.pptx').read_bytes()
    review_record, = summary['reviews']
    assert not review_record['staged_pass2']
    assert (review_record['vlm_verdict'], review_record['crop_review']['status']) == (verdict, status)


def test_invalid_ooxml_and_empty_deck_fail_closed(tmp_path, monkeypatch):
    package = tmp_path / 'audit.pptx'
    package.touch()
    pixels = np.full((80, 120, 3), 255, np.uint8)
    monkeypatch.setattr(regional_evaluator, 'inspect_pptx', lambda *a, **kw: {
        'objects': [], 'exploded_view': {'ghost_png_count': 'invalid'}})
    gate = regional_evaluator.evaluate_regional_gate(pixels, pixels, {'blueprint': NativeSlideBlueprint()},
                                                    None, None, {}, pptx_path=package)
    assert gate['verdict'] == 'REVISE' and gate['checks']['inspect_pptx_error']
    assert any('inspect_pptx_audit_error' in r.triggers for r in gate['failing_regions'])
    empty = evaluate_delivery_hard_gate(pages=[])
    assert empty['status'] == 'FAIL' and empty['page_count'] == 0 and empty['empty_deck']


@pytest.mark.parametrize('error', [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
                                   httpx.UnsupportedProtocol, httpx.InvalidURL, httpx.ReadTimeout,
                                   httpx.ReadError, httpx.WriteTimeout, httpx.WriteError,
                                   httpx.RemoteProtocolError, httpx.DecodingError, httpx.TransportError])
def test_gateway_outcome_and_exception_chain(error):
    def fail(request):
        raise error('Bearer fixture-secret at https://private.invalid/path?q=private')
    cls = (model_gateway.PreSendTransportError if error in (httpx.ConnectError, httpx.ConnectTimeout,
           httpx.PoolTimeout, httpx.UnsupportedProtocol, httpx.InvalidURL) else model_gateway.AmbiguousTransportError)
    with httpx.Client(transport=httpx.MockTransport(fail)) as client, pytest.raises(cls) as caught:
        model_gateway.gateway.request('https://example.invalid', json={}, headers={'Authorization': 'Bearer fixture-secret'}, client=client)
    assert caught.value.outcome_unknown is (cls is model_gateway.AmbiguousTransportError)
    assert caught.value.__context__ is caught.value.__cause__ is None and 'fixture-secret' not in str(caught.value)
    assert 'private' not in str(caught.value)


def test_invalid_url_is_pre_send():
    client = Mock()
    with pytest.raises(model_gateway.PreSendTransportError) as caught:
        model_gateway.gateway.request('https://invalid:bad-port', json={}, headers={}, client=client)
    client.post.assert_not_called()
    assert caught.value.__context__ is caught.value.__cause__ is None


@pytest.mark.parametrize('kind', ['pool', 'reviewer'])
@pytest.mark.parametrize('first', [httpx.ReadTimeout, httpx.ConnectError, 429, 503, 401, 402, 403])
def test_two_keys_only_rotate_for_known_outcomes(kind, first, monkeypatch):
    auth = []
    def transport(request):
        auth.append(request.headers['Authorization'])
        if len(auth) == 1:
            if isinstance(first, int):
                return httpx.Response(first)
            raise first('fixture failure')
        return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}}]})
    base = 'https://example.invalid'
    keys = ['first-secret', 'second-secret']
    client_type = httpx.Client
    def check_status(response):
        response.raise_for_status()
    with client_type(transport=httpx.MockTransport(transport), event_hooks={'response': [check_status]}) as client:
        if kind == 'pool':
            pool = key_pool_adapter.KeyPool(dict(modelConfig=dict(visionBaseUrl=base, visionModel='test'),
                visionKeys=[dict(keyId=i, fingerprint=str(i), apiKey=k) for i, k in enumerate(keys)]), client)
            call = lambda: pool.post('vision', {})
        else:
            monkeypatch.setattr(httpx, 'Client', lambda **kw: client_type(transport=httpx.MockTransport(transport)))
            actor = OpenAICompatReviewer(provider='fixture', base_url=base, api_keys=keys, model='test', session='fixture')
            call = lambda: actor._post({})
        if first is httpx.ReadTimeout:
            with pytest.raises(model_gateway.AmbiguousTransportError):
                call()
            assert auth == ['Bearer first-secret']
        else:
            assert call() and auth == ['Bearer first-secret', 'Bearer second-secret']


def test_blueprint_read_timeout_persists_unknown_without_repair_prompt(tmp_path, monkeypatch):
    image = tmp_path / 'slide.png'
    Image.new('RGB', (128, 80), 'white').save(image)
    pack = CVAnchorPack(image_size=(128, 80), anchors=[CVAnchor(id='c1', category_hint='container', source_bbox=[10, 10, 80, 40])])
    sends = []
    def timeout(request):
        sends.append(request)
        raise httpx.ReadTimeout('fixture')
    client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: client(transport=httpx.MockTransport(timeout)))
    actor = OpenAICompatReviewer(provider='fixture', base_url='https://example.invalid', api_keys=['1st', '2nd'], model='test', session='fixture')
    monkeypatch.setattr(blueprint, 'vision_actor', lambda job: actor)
    for error in (model_gateway.AmbiguousTransportError, VlmReplayBlocked):
        with pytest.raises(error):
            blueprint_vlm.extract_blueprint(image, {}, None, tmp_path, anchor_pack=pack)
        assert len(sends) == 1
        assert json.loads(next((tmp_path / 'vlm-reservations').glob('*.json')).read_text())['status'] == 'UNKNOWN'
        assert json.loads(next(tmp_path.glob('blueprint-*.json')).read_text())['status'] == 'UNKNOWN_IN_FLIGHT'


def test_process_exit_after_reservation_survives_cache_version_change(tmp_path):
    code = """import os, sys
from pathlib import Path
from product.vlm_reservation import cached_vlm_request
with cached_vlm_request(Path(sys.argv[1]), 'same-request') as dispatch:
    dispatch(os._exit, 23)
"""
    product_dir = Path(office_host.__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'v1.json')], cwd=product_dir, timeout=30)
    assert child.returncode == 23
    marker = tmp_path / 'vlm-reservations/same-request.json'
    assert json.loads(marker.read_text())['status'] == 'RESERVED'
    with cached_vlm_request(tmp_path / 'v2.json', 'same-request') as dispatch, pytest.raises(VlmReplayBlocked):
        dispatch(pytest.fail, 'replayed a previous dispatch')
    assert json.loads(marker.read_text())['status'] == 'UNKNOWN'


def test_concurrent_processes_share_verified_review(tmp_path):
    image = tmp_path / 'slide.png'
    Image.new('RGB', (128, 80), 'white').save(image)
    code = """import sys, time
from pathlib import Path
from types import SimpleNamespace
from product.native_synthesis import one_shot_review
from product.native_synthesis.contracts import NativeSlideBlueprint
from product.native_synthesis.review import patch_request
directory = Path(sys.argv[1])
def ask(*args):
    with (directory / 'sends').open('ab') as record:
        record.write(b'x')
    time.sleep(.2)
    return {'verdict': 'PASS'}
patch_request.has_vision_model = lambda *a, **kw: True
one_shot_review.vision_actor = lambda job: SimpleNamespace(ask=ask, model='fixture', reported_model=None, last_usage=None)
measured = dict(blueprint=NativeSlideBlueprint(), shape_styles={}, text_nodes=[])
image = directory / 'slide.png'
patch, receipt = patch_request.request_one_shot_patch(image, image, measured, directory)
assert patch.verdict == 'PASS' and receipt['status'] == 'READY'
"""
    command = [sys.executable, '-c', code, str(tmp_path)]
    product_dir = Path(office_host.__file__).resolve().parents[1]
    with subprocess.Popen(command, cwd=product_dir) as first, subprocess.Popen(command, cwd=product_dir) as second:
        assert first.wait(timeout=30) == second.wait(timeout=30) == 0
    assert (tmp_path / 'sends').read_bytes() == b'x'


def test_libreoffice_provenance_and_context_ownership(tmp_path, monkeypatch):
    import fitz
    assert key_pool_adapter.render_preference is office_host.render_preference
    assert key_pool_adapter.active_pool is redact.active_pool
    sources = [Path(office_host.__file__), *Path(redact.__file__).parent.rglob('*.py')]
    for source in sources:
        assert 'native_worker' not in {part for n in ast.walk(ast.parse(source.read_text('utf8')))
            if isinstance(n, ast.ImportFrom) for part in (n.module or '').split('.')}
    pptx = tmp_path / 'deck.pptx'
    pptx.write_bytes(b'locally mocked package')
    out = tmp_path / 'render'
    def convert(command, **kwargs):
        target = Path(command[command.index('--outdir') + 1])
        with fitz.open() as pdf:
            pdf.new_page(width=72, height=48)
            pdf.save(target / 'deck.pdf')
    monkeypatch.setattr(office_host, 'run_process_tree', convert)
    monkeypatch.setattr(office_host.shutil, 'which', lambda name: 'mock-soffice')
    token = office_host.render_preference.set('libreoffice')
    try:
        paths, backend = deck_runner._render_deck_with_provenance(pptx, ['slideir'], out)
    finally:
        office_host.render_preference.reset(token)
    assert backend == 'libreoffice' and len(paths) == 1 and paths[0].is_file()
    receipt = json.loads((out / 'render-receipt.json').read_text())
    assert receipt == dict(backend=backend, status='PASS_LIBREOFFICE', slide_count=1, pptx_sha256=office_host.digest(pptx))


def test_node_compose_and_capability_fallback_share_host(tmp_path, monkeypatch):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    (scripts / 'capabilities.mjs').write_text('export const IR_NODE_TYPES = ["text"];')
    run = Mock(return_value=subprocess.CompletedProcess([], 0, '["text"]', ''))
    monkeypatch.setattr(office_host, 'ROOT', tmp_path)
    monkeypatch.setattr(office_host, 'compiler_runtime', lambda: (tmp_path, 'fixture-node'))
    monkeypatch.setattr(office_host, 'run_process_tree', run)
    compiler_bridge._run_compose_once(['fixture-node', 'compose'], tmp_path, 13)
    assert run.call_args.kwargs['timeout'] == 13
    assert data_graphics._compiler_data_types.__wrapped__() == {'text'}
    assert run.call_count == 2 and run.call_args.kwargs['capture_output']


def test_capability_fallback_captures_real_local_node(tmp_path, monkeypatch):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    (scripts / 'capabilities.mjs').write_text('export const IR_NODE_TYPES = ["text", "table"];')
    _, node = office_host.compiler_runtime()
    monkeypatch.setattr(office_host, 'ROOT', tmp_path)
    monkeypatch.setattr(office_host, 'compiler_runtime', lambda: (tmp_path, node))
    assert data_graphics._compiler_data_types.__wrapped__() == {'text', 'table'}


@pytest.mark.parametrize('scale', [.5, 1., 2.])
def test_scaled_text_fit_and_morphology(scale, monkeypatch):
    def scaled(box):
        return [round(v * scale) for v in box]
    bp = NativeSlideBlueprint(shapes=[dict(id='box', role='dropdown_box', geometry='rect', bbox=scaled([0, 0, 200, 80]))])
    node = dict(id='t', text='Long dropdown caption', bbox=scaled([20, 20, 200, 20]), font={'size_pt': 24 * scale})
    measured = dict(blueprint=bp, parent_of={'t': 'box'}, text_nodes=[node],
                    extracted_assets=[dict(id='icon', asset_kind='icon', bbox=scaled([160, 36, 20, 20]))])
    size = scaled([1920, 1080])
    text_deoverlap._fit_nonwrapping_single_line_texts(measured, size)
    assert np.array(node['bbox']) / scale == pytest.approx([16, 20, 140, 20])
    pixels = np.full((size[1], size[0], 3), 255, np.uint8)
    kernel = Mock(wraps=text_calibration.cv2.getStructuringElement)
    gray = Mock(wraps=text_calibration.cv2.cvtColor)
    monkeypatch.setattr(text_calibration.cv2, 'getStructuringElement', kernel)
    monkeypatch.setattr(text_calibration.cv2, 'cvtColor', gray)
    box = scaled([60, 80, 80, 20])
    text_calibration._match_line(pixels, pixels, box, np.zeros(3), box, (0, 0), False)
    edge = max(3, round(13 * scale) | 1)
    assert kernel.call_args.args[1] == (edge, edge)
    assert gray.call_args.args[0].shape[:2] == (box[3] + 2 * round(22 * scale), box[2] + 2 * round(22 * scale))
    tree = ast.parse(Path(text_deoverlap.__file__).read_text('utf8'))
    assert not any(isinstance(n, ast.Tuple) and any(isinstance(e, ast.Constant)
        and isinstance(e.value, str) and len(e.value) == 1 and '\u4e00' <= e.value <= '\u9fff' for e in n.elts)
        for n in ast.walk(tree))


def test_runner_batch_timeout_and_page_fallback_share_job_reservations(tmp_path, monkeypatch):
    from test_native_worker_phase2 import Config, Runner, spec
    job = spec(count=2)
    job.update(visionKeys=[dict(keyId=1, fingerprint='fixture', apiKey='fixture-auth')], modelConfig=dict(
        visionBaseUrl='https://model.invalid/v1', visionModel='fixture', vlmConcurrency=1, runVlmReview=True))
    sources = {}
    for page, color in zip(job['pages'], ('red', 'blue')):
        buffer = io.BytesIO()
        Image.new('RGB', (160, 90), color).save(buffer, format='PNG')
        sources[page['sourceUrl']] = buffer.getvalue()

    def backend(request):
        if request.method == 'GET':
            return httpx.Response(200, content=next(data for path, data in sources.items() if request.url.path.endswith(path)))
        return httpx.Response(200, json={})

    preparations = []
    def prepare(source, directory, **kwargs):
        preparations.append(directory.relative_to(tmp_path).as_posix())
        return dict(page_src_path=source, cache_dir=directory / 'cache', ocr_data={}, layout_data=None,
                    anchor_pack=CVAnchorPack(image_size=(160, 90)), masks={}, layer_dir=None)

    bodies = []
    def model(request):
        bodies.append(sha256(request.content).hexdigest())
        raise httpx.ReadTimeout('test read timeout')

    client_type = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: client_type(transport=httpx.MockTransport(model)))
    monkeypatch.setattr(pipeline, '_default_ocr_manifest', lambda: None)
    monkeypatch.setattr(pipeline, '_prepare_page_perception', prepare)
    with client_type(transport=httpx.MockTransport(backend)) as backend_client:
        runner = Runner(Config(token='fixture', work_root=tmp_path, render_backend='preview'), backend_client)
        result = runner.run(job)
    assert preparations == [f"{job['jobKey']}/{path}/page-01" for path in
                            ('batch_synthesis', 'page-01/synthesis', 'page-02/synthesis')]
    assert len(bodies) == len(set(bodies)) == 2
    assert [p['attemptStatus'] for p in result['pages']] == ['FAILED', 'FAILED']
    assert 'previous vlm dispatch' in result['pages'][0]['failureReason'].lower()
    assert 'test read timeout' in result['pages'][1]['failureReason']
    store = tmp_path / job['jobKey'] / 'vlm-reservations'
    assert [json.loads(p.read_text())['status'] for p in store.glob('*.json')] == ['UNKNOWN', 'UNKNOWN']


def test_scoped_job_honors_and_adopts_an_older_page_reservation(tmp_path):
    local = tmp_path / 'batch/vlm-reservations'
    local.mkdir(parents=True)
    (local / 'same.json').write_text('interrupted write')
    actor = Mock()
    with vlm_reservation_scope(tmp_path / 'job'):
        for receipt in ('batch/old.json', 'page/new.json'):
            with cached_vlm_request(tmp_path / receipt, 'same') as send, pytest.raises(VlmReplayBlocked):
                send(actor)
    actor.assert_not_called()
    assert json.loads((tmp_path / 'job/same.json').read_text())['status'] == 'UNKNOWN'


@pytest.fixture
def regional_audit(tmp_path, monkeypatch):
    from test_scorecard import build_pptx
    package = tmp_path / 'valid.pptx'
    build_pptx(package, (120, 80), [], {})
    pixels = np.full((80, 120, 3), 255, np.uint8)
    inspected = regional_evaluator.inspect_pptx(package, (120, 80), index_by_z=True)
    def evaluate():
        return regional_evaluator.evaluate_regional_gate(pixels, pixels, {'blueprint': NativeSlideBlueprint()},
                                                        None, None, {}, pptx_path=package)
    assert evaluate()['verdict'] == 'PASS'
    inspector = Mock(return_value=inspected)
    monkeypatch.setattr(regional_evaluator, 'inspect_pptx', inspector)
    return inspector, evaluate


def assert_audit_error(gate):
    assert gate['verdict'] == 'REVISE' and gate['checks']['inspect_pptx_error']
    assert any('inspect_pptx_audit_error' in region.triggers for region in gate['failing_regions'])


@pytest.mark.parametrize('malformed', [None, [], {}, {'objects': []}, {'objects': {}, 'exploded_view': None},
                                       {'exploded_view': {}}, {'objects': {}, 'exploded_view': []}, OSError()])
def test_regional_gate_rejects_missing_or_unreadable_audit(regional_audit, malformed):
    inspector, evaluate = regional_audit
    if isinstance(malformed, Exception):
        inspector.side_effect = malformed
    else:
        inspector.return_value = malformed
    assert_audit_error(evaluate())


@pytest.mark.parametrize('field', ['duplicate_backing', 'ghost_png', 'text_punch_hole', 'occluded_text',
                                    'washed_out_asset', 'nogrp_lock'])
@pytest.mark.parametrize('bad', ['missing', None, False, -1, 0.5, '0'])
def test_regional_audit_requires_real_nonnegative_counts(regional_audit, field, bad):
    inspector, evaluate = regional_audit
    view = inspector.return_value['exploded_view']
    if bad == 'missing':
        del view[field + '_count']
    else:
        view[field + '_count'] = bad
    assert_audit_error(evaluate())


@pytest.mark.parametrize('field', ['duplicate_backing', 'ghost_png', 'text_punch_hole', 'occluded_text'])
@pytest.mark.parametrize('bad', ['missing', None, 'shape', [2], ['unexpected']])
def test_regional_audit_requires_consistent_string_name_lists(regional_audit, field, bad):
    inspector, evaluate = regional_audit
    view = inspector.return_value['exploded_view']
    if bad == 'missing':
        del view[field + '_names']
    else:
        view[field + '_names'] = bad
    assert_audit_error(evaluate())


@pytest.mark.parametrize('defect', ['duplicate_backing', 'ghost_png', 'text_punch_hole', 'occluded_text',
                                     'washed_out_asset', 'nogrp_lock'])
def test_positive_audit_count_without_names_emits_region(regional_audit, defect):
    inspector, evaluate = regional_audit
    inspector.return_value['exploded_view'][defect + '_count'] = 1
    gate = evaluate()
    trigger = defect if defect == 'duplicate_backing' else 'exploded_view_' + defect
    assert gate['verdict'] == 'REVISE' and any(trigger in r.triggers for r in gate['failing_regions'])


def test_renderer_never_reads_old_pdf_when_conversion_produces_nothing(tmp_path, monkeypatch):
    import fitz
    pptx = tmp_path / 'deck.pptx'
    pptx.write_bytes(b'new deck')
    out = tmp_path / 'render'
    out.mkdir()
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(out / 'deck.pdf')
    command = Mock()
    monkeypatch.setattr(office_host.shutil, 'which', lambda _: 'fixture')
    with pytest.raises(RuntimeError, match='libreoffice rendering failed') as failure:
        office_host.render_pptx_slides_once(pptx, ['slide'], out, backend_resolver=lambda _: 'libreoffice',
                                           command_runner=command)
    assert 'expected PDF' in str(failure.value.__cause__)
    args = command.call_args.args[0]
    assert Path(args[args.index('--outdir') + 1]) != out
    assert {p.name for p in out.iterdir()} == {'office-error.json'}
    assert not list(tmp_path.glob('.render-stage-*'))


def test_preview_receipt_and_locked_stale_output(tmp_path, monkeypatch):
    package = tmp_path / 'deck.pptx'
    package.write_bytes(b'fixture deck')
    preview = tmp_path / 'preview.png'
    Image.new('RGB', (64, 32), 'green').save(preview)
    out = tmp_path / 'render'
    out.mkdir()
    stale = out / 'report.json'
    stale.write_text(json.dumps({'status': 'PASS_APP_AUTOMATED', 'pptx_sha256': 'old'}))
    def render():
        return office_host.render_pptx_slides_once(package, ['slide'], out, [preview], backend_resolver=lambda _: 'preview')
    if os.name == 'nt':
        with stale.open('rb'), pytest.raises(RuntimeError, match='replace render output'):
            render()
        assert not (out / 'render-receipt.json').exists()
        assert not list(tmp_path.glob('.render-stage-*'))
    paths = render()
    assert paths[0].read_bytes() == preview.read_bytes() and not stale.exists()
    assert json.loads((out / 'render-receipt.json').read_text()) == dict(
        backend='preview_fallback', status='PREVIEW_FALLBACK', pptx_sha256=office_host.digest(package), slide_count=1)
    assert not list(tmp_path.glob('.render-stage-*'))


@pytest.mark.parametrize('native', ['office_com', 'libreoffice'])
@pytest.mark.parametrize('digest,render_count', [('correct', 1), ('stale', 1), (None, 1), ('correct', 2)])
def test_native_provenance_requires_current_file_and_count(tmp_path, monkeypatch, native, digest, render_count):
    pptx = tmp_path / 'deck.pptx'
    pptx.write_bytes(b'current')
    report = dict(status='PASS_APP_AUTOMATED') if native == 'office_com' else dict(
        status='PASS_LIBREOFFICE', backend='libreoffice', slide_count=render_count)
    if digest is not None:
        report['pptx_sha256'] = office_host.digest(pptx) if digest == 'correct' else digest
    name = 'report.json' if native == 'office_com' else 'render-receipt.json'
    (tmp_path / name).write_text(json.dumps(report))
    monkeypatch.setattr(pipeline, 'render_pptx_slides_once', Mock(return_value=['page.png'] * render_count))
    _, backend = deck_runner._render_deck_with_provenance(pptx, ['slide'], tmp_path)
    assert backend == (native if digest == 'correct' and render_count == 1 else 'preview_fallback')


@pytest.mark.parametrize('error', [httpx.ConnectError, httpx.ReadTimeout])
@pytest.mark.parametrize('route', ['request', 'post', 'pool', 'reviewer'])
def test_bare_query_credentials_are_redacted_on_all_routes(monkeypatch, caplog, error, route):
    base = 'https://fixture.invalid/v1?token=secret%2Fone&route=opaque%2Btwo'
    bare = 'secret/one opaque+two'
    def fail(request):
        logging.getLogger('httpcore.transport').warning('query values %s', bare)
        raise error(bare)

    real_client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: real_client(transport=httpx.MockTransport(fail)))
    with real_client(transport=httpx.MockTransport(fail)) as client:
        headers = {'Authorization': 'Bearer separate-auth'}
        pool = key_pool_adapter.KeyPool(dict(modelConfig={'visionModel': 'fixture'},
            visionKeys=[dict(baseUrl=base, keyId=1, fingerprint='test', apiKey='separate-auth')]), client)
        actor = OpenAICompatReviewer(provider='fixture', base_url=base, api_keys=['separate-auth'], model='v', session='test')
        with pytest.raises((PipelineError, model_gateway.AmbiguousTransportError, model_gateway.PreSendTransportError)) as caught:
            if route == 'pool':
                pool.post('vision', {})
            elif route == 'reviewer':
                actor._post({})
            elif route == 'post':
                model_gateway.gateway.post(client, base, json={}, headers=headers)
            else:
                model_gateway.gateway.request(base, json={}, headers=headers, client=client)
    diagnostic = str(caught.value) + getattr(caught.value, 'transport_detail', '') + caplog.text + str(pool.peek())
    assert 'secret/one' not in diagnostic and 'opaque+two' not in diagnostic and '***' in diagnostic
    assert pool.redact(bare) == actor._redact(bare) == '*** ***'


def test_gateway_redacts_classified_error_during_client_creation(monkeypatch):
    token = 'fixture-query-value'
    def create_client(**options):
        raise model_gateway.PreSendTransportError(token) from OSError(token)
    monkeypatch.setattr(httpx, 'Client', create_client)
    with pytest.raises(model_gateway.PreSendTransportError) as caught:
        model_gateway.gateway.request('https://fixture.invalid/?route=' + token, headers={}, json={})
    assert str(caught.value) == '***' and caught.value.__cause__ is caught.value.__context__ is None


def test_actor_status_error_keeps_received_status_without_raw_http_objects(tmp_path, monkeypatch):
    token = 'synthetic-request-token'
    monkeypatch.setenv('CUSTOM_VLM_API_KEY', token)
    def fail():
        request = httpx.Request('POST', 'https://fixture.invalid', headers={'Authorization': token})
        response = httpx.Response(503, request=request, text=token)
        raise httpx.HTTPStatusError(token, request=request, response=response) from OSError(token)
    with cached_vlm_request(tmp_path / 'receipt.json', 'status') as dispatch, pytest.raises(httpx.HTTPStatusError) as caught:
        dispatch(fail)
    error = caught.value
    assert error.response.status_code == 503 and not error.response.content and 'Authorization' not in error.request.headers
    assert error.__cause__ is error.__context__ is None and token not in str(error)
    assert not list((tmp_path / 'vlm-reservations').glob('*.json'))


@pytest.mark.parametrize('kind', [VlmReplayBlocked, model_gateway.PreSendTransportError,
                                  model_gateway.AmbiguousTransportError, ValueError, PipelineError])
def test_blueprint_actor_chains_are_removed_and_outcome_is_preserved(tmp_path, monkeypatch, kind):
    secret = 'synthetic-actor-credential'
    monkeypatch.setenv('CUSTOM_VLM_API_KEY', secret)
    def fail(*args):
        try:
            raise OSError(secret)
        except OSError as cause:
            raise kind('Actor error ' + secret) from cause

    actor = SimpleNamespace(model='fixture', ask=fail)
    monkeypatch.setattr(blueprint, 'vision_actor', lambda job: actor)
    image = tmp_path / 'src.png'
    Image.new('RGB', (80, 50), 'white').save(image)
    with pytest.raises(kind) as caught:
        blueprint_vlm.extract_blueprint(image, {}, {}, tmp_path, anchor_pack=CVAnchorPack(image_size=(80, 50)))
    error = caught.value
    assert error.__context__ is error.__cause__ is None
    assert secret not in ''.join(traceback.format_exception(error))
    assert secret not in next(tmp_path.glob('blueprint-*.json')).read_text()
    assert bool(list((tmp_path / 'vlm-reservations').glob('*.json'))) == bool(getattr(error, 'outcome_unknown', False))


def test_one_shot_cache_binds_model_and_disabling_skips_ready_review(tmp_path, monkeypatch):
    image = tmp_path / 'image.png'
    Image.new('RGB', (100, 80), 'white').save(image)
    measured = dict(blueprint=NativeSlideBlueprint(), shape_styles={}, text_nodes=[])
    enabled = Mock(return_value=True)
    actor = SimpleNamespace(model='A', reported_model=None, last_usage=None, ask=Mock(side_effect=[
        {'verdict': 'PASS'}, {'verdict': 'REVISE', 'dropped_ids': ['s']}]))
    monkeypatch.setattr(patch_request, 'has_vision_model', enabled)
    monkeypatch.setattr(one_shot_review, 'vision_actor', lambda job: actor)
    def run():
        return patch_request.request_one_shot_patch(image, image, measured, tmp_path)
    assert run()[0].verdict == 'PASS'
    actor.model = 'B'
    assert run()[0].dropped_ids == ['s']
    assert run()[1]['vlm_called'] is False
    enabled.return_value = False
    patch, receipt = run()
    assert (patch.verdict, receipt['status']) == ('SKIPPED', 'SKIPPED_NO_VISION_MODEL')
    assert actor.ask.call_count == 2


def test_one_shot_review_folds_all_nested_mutations():
    patch = patch_request._unwrap_refinement_patch([
        {'verdict': 'PASS', 'notes': ['first']}, {}, [],
        {'patch': [{'shape_patches': [{'id': 'host', 'fill_color': 'FFFFFF'}],
                    'added_shapes': [{'id': 'shape2', 'bbox': [1, 2, 3, 4]}]}]},
        {'text_patches': [{'id': 't', 'text': 'replacement'}], 'added_texts': [{'id': 't2', 'bbox': [1, 2, 3, 4]}]},
        {'verdict': 'PASS', 'dropped_ids': ['obsolete'], 'notes': ['last']}])
    assert patch.verdict == 'REVISE' and patch.notes == ['first', 'last'] and patch.dropped_ids == ['obsolete']
    assert [p.id for p in (*patch.shape_patches, *patch.added_shapes, *patch.text_patches, *patch.added_texts)] == [
        'host', 'shape2', 't', 't2']
    assert patch_request._unwrap_refinement_patch([{'verdict': 'PASS'}, {'verdict': 'REVISE'}]).verdict == 'REVISE'


@pytest.mark.parametrize('route', ['pool', 'reviewer'])
@pytest.mark.parametrize('bad', [[], {}, {'choices': []}, {'choices': [None]}, {'choices': [{}]}, b'{'])
def test_malformed_http_200_allows_next_dispatch(tmp_path, monkeypatch, route, bad):
    good = {'choices': [{'message': {'content': '{}'}}]}
    responses = iter([httpx.Response(200, content=bad) if isinstance(bad, bytes) else httpx.Response(200, json=bad),
                      httpx.Response(200, json=good)])
    transport = Mock(side_effect=lambda request: next(responses))
    real_client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: real_client(transport=httpx.MockTransport(transport)))
    with real_client(transport=httpx.MockTransport(transport)) as client:
        base = 'https://fixture.invalid/v1'
        pool = key_pool_adapter.KeyPool(dict(modelConfig=dict(visionBaseUrl=base, visionModel='fixture'),
            visionKeys=[dict(apiKey='fixture-key', keyId=1, fingerprint='fixture')]), client)
        actor = OpenAICompatReviewer(provider='fixture', base_url=base, api_keys=['fixture-key'], model='fixture', session='x')
        send = actor._post if route == 'reviewer' else pool.actor('vision')._post
        receipt = tmp_path / 'review.json'
        with cached_vlm_request(receipt, 'request') as dispatch, pytest.raises((ValueError, PipelineError), match='HTTP 200 response structure') as caught:
            dispatch(send, {})
        assert getattr(caught.value, 'outcome_unknown', False) is False
        assert not list((tmp_path / 'vlm-reservations').glob('*.json'))
        with cached_vlm_request(receipt, 'request') as dispatch:
            assert dispatch(send, {})['data'] == good
        assert transport.call_count == 2


@pytest.mark.skipif(os.name != 'nt', reason='Win32 process ownership')
def test_windows_job_kills_detached_pipe_holder_after_parent_exits(tmp_path):
    import psutil
    _, node = office_host.compiler_runtime()
    pid_file = tmp_path / 'grandchild.pid'
    marker = tmp_path / 'escaped'
    grandchild = "setTimeout(() => require('fs').writeFileSync(process.argv[1], 'escaped'), 3500)"
    parent = """const {spawn} = require('child_process');
const child = spawn(process.execPath, ['-e', process.argv[1], process.argv[3]], {detached:true, stdio:'inherit'});
require('fs').writeFileSync(process.argv[2], String(child.pid)); child.unref(); process.exit(0);
"""
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            office_host.run_process_tree([str(node), '-e', parent, grandchild, str(pid_file), str(marker)],
                                        capture_output=True, timeout=1.2)
        assert time.monotonic() - started < 2.7
        pid = int(pid_file.read_text())
        try:
            psutil.Process(pid).wait(timeout=.6)
        except psutil.NoSuchProcess:
            pass
        assert not marker.exists()
    finally:
        if pid_file.exists():
            try:
                psutil.Process(int(pid_file.read_text())).kill()
            except psutil.NoSuchProcess:
                pass


def test_100px_circular_badge_is_scale_invariant():
    normalized = []
    for scale in (.5, 1., 2.):
        def scaled(box):
            return [v * scale for v in box]
        badge = dict(id='badge', role='circle_badge', geometry='ellipse', bbox=scaled([100, 100, 100, 100]))
        text = dict(id='label', text='Badge label', bbox=scaled([90, 135, 120, 30]),
                    align='center', font={'size_pt': 18 * scale})
        measured = dict(blueprint=NativeSlideBlueprint(shapes=[badge]), parent_of={'label': 'badge'}, text_nodes=[text])
        text_deoverlap._fit_nonwrapping_single_line_texts(measured, scaled([1920, 1080]))
        assert text['bbox'][2] <= 100 * scale
        normalized.append(np.array([*text['bbox'], text['font']['size_pt']]) / scale)
    np.testing.assert_allclose(normalized, [normalized[1]] * 3, atol=.16)


@pytest.mark.parametrize('scale,expected', [(.5, -6), (1., -12), (2., -24)])
def test_actual_stroke_offsets_calibrate_across_resolutions(scale, expected):
    source = np.full((round(1080 * scale), round(1920 * scale), 3), 255, np.uint8)
    render = source.copy()
    for offset, height in ((0, 24), (12, 16), (28, 10)):
        x, y = round((110 + offset) * scale), round(102 * scale)
        bottom, width = y + round(height * scale), round(4 * scale)
        source[y:bottom, x:x + width] = 0
        render[y:bottom, x - expected:x - expected + width] = 0
    box = [round(v * scale) for v in (100, 100, 80, 32)]
    assert text_calibration._match_line(source, render, box, np.zeros(3), box, (0, 0), False) == (1., expected, 0)
