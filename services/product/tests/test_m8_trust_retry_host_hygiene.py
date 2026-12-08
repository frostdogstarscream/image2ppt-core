"""Offline regressions for review evidence, paid dispatch, rendering and pixel scale."""
import ast
import asyncio
from contextlib import contextmanager, nullcontext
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
from zipfile import ZipFile
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import quote

import httpx
import numpy as np
from PIL import Image, PngImagePlugin
import pytest
from test_scorecard import build_pptx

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


def _review_runner(kind, monkeypatch, tmp_path, factory, enabled):
    pixels = np.full((72, 128, 3), 220, np.uint8)
    source = tmp_path / 'source.png'
    Image.fromarray(pixels).save(source)
    measured = dict(blueprint=NativeSlideBlueprint(), shape_styles={}, text_nodes=[])
    region = FailingRegion(region_id='r', bbox=[2, 3, 40, 20])
    if kind == 'whole':
        monkeypatch.setattr(one_shot_review, 'vision_actor', factory)
        monkeypatch.setattr(patch_request, 'has_vision_model', enabled)
        def run():
            return patch_request.request_one_shot_patch(source, source, measured, tmp_path)
    else:
        monkeypatch.setattr(crop_review, 'vision_actor', factory)
        monkeypatch.setattr(crop_vlm, 'has_vision_model', enabled)
        def run():
            return crop_vlm.request_crop_refinement_patches(pixels, pixels, measured, [region], None, tmp_path)
    return run


@pytest.fixture(params=['whole', 'crop'])
def review(request, monkeypatch, tmp_path):
    actor = SimpleNamespace(model='fixture', reported_model=None, last_usage=None, ask=Mock())
    enabled = Mock(return_value=True)
    return _review_runner(request.param, monkeypatch, tmp_path, lambda job: actor, enabled), actor.ask, enabled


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
    build_pptx(pptx, (160, 90), [], {})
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
    assert receipt == dict(backend=backend, status='PASS_LIBREOFFICE', slide_count=1, pptx_sha256=office_host.digest(pptx),
                           page_sha256s=[office_host.digest(paths[0])])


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


@contextmanager
def _two_page_transport(tmp_path, monkeypatch, *, legacy_crash=False, terminal_failure=False):
    from test_native_worker_phase2 import Config, spec
    from product.native_worker import runner as runner_module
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
            if legacy_crash and request.url.path.endswith(job['pages'][1]['sourceUrl']):
                return httpx.Response(503)
            return httpx.Response(200, content=next(data for path, data in sources.items() if request.url.path.endswith(path)))
        if terminal_failure and request.url.path.endswith(('/complete', '/fail')):
            return httpx.Response(503)
        return httpx.Response(200, json={'code': 200})

    preparations = []
    def prepare(source, directory, **kwargs):
        preparations.append(directory.relative_to(tmp_path).as_posix())
        return dict(page_src_path=source, cache_dir=directory / 'cache', ocr_data={}, layout_data=None,
                    anchor_pack=CVAnchorPack(image_size=(160, 90)), masks={}, layer_dir=None)

    bodies = []
    def model(request):
        bodies.append(sha256(request.content).hexdigest())
        if legacy_crash:
            (tmp_path / 'first-send').write_text(bodies[-1])
            os._exit(73)
        raise httpx.ReadTimeout('test read timeout')

    if legacy_crash:
        # R1 had only a page-local reservation. The second missing source forces per-page mode.
        monkeypatch.setattr(runner_module, 'vlm_reservation_scope', lambda *a, **kw: nullcontext())
    client_type = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: client_type(transport=httpx.MockTransport(model)))
    monkeypatch.setattr(pipeline, '_default_ocr_manifest', lambda: None)
    monkeypatch.setattr(pipeline, '_prepare_page_perception', prepare)
    with client_type(transport=httpx.MockTransport(backend)) as backend_client:
        config = Config(mode='push', token='fixture', work_root=tmp_path, render_backend='preview')
        yield job, config, backend_client, preparations, bodies


def _run_two_page_job(tmp_path, monkeypatch, *, legacy_crash=False):
    from test_native_worker_phase2 import Runner
    with _two_page_transport(tmp_path, monkeypatch, legacy_crash=legacy_crash) as transport:
        job, config, backend_client, preparations, bodies = transport
        result = Runner(config, backend_client).run(job)
    return job, preparations, bodies, result


def test_terminal_cleanup_and_new_leases_preserve_unknown_and_allow_independent_page(tmp_path, monkeypatch):
    from test_native_worker_phase2 import NativeWorker, Runner
    with _two_page_transport(tmp_path, monkeypatch, terminal_failure=True) as transport:
        job, config, client, _, bodies = transport
        scratch = tmp_path / job['jobKey']
        ledger = tmp_path / '.vlm-reservations' / job['jobKey']
        independent = job['pages'].pop()
        job['maxAttempts'] = 1
        old = scratch / 'page-07/cache'
        (old / 'vlm-reservations').mkdir(parents=True)
        (old / 'vlm-reservations/interrupted.json').write_text('{"status":"RESERVED"}')
        (old / 'legacy-review.json').write_text('{"status":"UNKNOWN_IN_FLIGHT"}')
        (old / 'pre-upgrade.json').write_text('{"status":"UNKNOWN","request_hash":"old-request"}')
        for attempt, expected_sends in enumerate((1, 1, 2)):
            worker = NativeWorker(config, Runner(config, client))
            job['leaseId'] = f'lease-{attempt}'
            if attempt == 2:
                job['pages'].append(independent)
            assert worker.submit(job)['state'] == 'QUEUED'
            worker.tick()
            terminal = worker.snapshot(job['jobKey'])
            assert terminal['state'] == 'FAILED' and terminal['failureReportPending']
            assert not scratch.exists()
            assert len(bodies) == len(set(bodies)) == expected_sends
            records = {p.stem for p in ledger.glob('*.json') if json.loads(p.read_text())['status'] == 'UNKNOWN'}
            assert {'interrupted', 'old-request'} <= records and len(records) == expected_sends + 2
            assert (ledger / 'legacy/legacy-review.json').is_file()
            worker.close()
        with vlm_reservation_scope(ledger, legacy_root=scratch):
            for name, key in [('legacy-review.json', 'new'), ('unrelated-name.json', 'old-request')]:
                with cached_vlm_request(scratch / name, key) as dispatch, pytest.raises(VlmReplayBlocked):
                    dispatch(pytest.fail)


def test_runner_batch_timeout_and_page_fallback_share_job_reservations(tmp_path, monkeypatch):
    job, preparations, bodies, result = _run_two_page_job(tmp_path, monkeypatch)
    assert preparations == [f"{job['jobKey']}/{path}/page-01" for path in
                            ('batch_synthesis', 'page-01/synthesis', 'page-02/synthesis')]
    assert len(bodies) == len(set(bodies)) == 2
    assert [p['attemptStatus'] for p in result['pages']] == ['FAILED', 'FAILED']
    assert 'previous vlm dispatch' in result['pages'][0]['failureReason'].lower()
    assert 'test read timeout' in result['pages'][1]['failureReason']
    store = tmp_path / '.vlm-reservations' / job['jobKey']
    assert [json.loads(p.read_text())['status'] for p in store.glob('*.json')] == ['UNKNOWN', 'UNKNOWN']


def test_legacy_per_page_crash_before_first_batch_resume(tmp_path, monkeypatch):
    command = """import sys, pytest
from pathlib import Path
from test_m8_trust_retry_host_hygiene import _run_two_page_job
_run_two_page_job(Path(sys.argv[1]), pytest.MonkeyPatch(), legacy_crash=True)
"""
    tests = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=str(tests.parent) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    child = subprocess.run([sys.executable, '-c', command, str(tmp_path)], cwd=tests, env=env, timeout=60)
    assert child.returncode == 73
    marker, = tmp_path.rglob('vlm-reservations/*.json')
    assert marker.parent.parent.relative_to(tmp_path).parts[1:] == ('page-01', 'synthesis', 'page-01', 'cache')
    assert json.loads(marker.read_text()) == {'status': 'RESERVED'}
    first_body = (tmp_path / 'first-send').read_text()
    job, preparations, bodies, result = _run_two_page_job(tmp_path, monkeypatch)
    assert preparations[0].startswith(job['jobKey'] + '/batch_synthesis/')
    assert len(bodies) == 1 and first_body not in bodies
    assert 'previous vlm dispatch' in result['pages'][0]['failureReason'].lower()
    assert 'test read timeout' in result['pages'][1]['failureReason']
    assert json.loads((tmp_path / '.vlm-reservations' / job['jobKey'] / marker.name).read_text()) == {'status': 'UNKNOWN'}


@pytest.mark.parametrize('status', ['UNKNOWN', 'UNKNOWN_IN_FLIGHT', 'RESERVED'])
@pytest.mark.parametrize('explicit_hash', [True, False])
def test_legacy_page_receipt_without_reservation_blocks_first_batch_dispatch(tmp_path, status, explicit_hash):
    legacy = tmp_path / 'page-01/synthesis/page-01/cache/blueprint-old.json'
    legacy.parent.mkdir(parents=True)
    record = {'status': status}
    if explicit_hash:
        record['request_hash'] = 'same'
    legacy.write_text(json.dumps({'status': 'READY'}))
    scope = tmp_path / 'vlm-reservations'
    actor = Mock()
    with vlm_reservation_scope(scope):
        with cached_vlm_request(tmp_path / 'batch_synthesis/cache/independent.json', 'independent') as dispatch:
            assert dispatch(lambda: 'sent') == 'sent'
        legacy.write_text(json.dumps(record))
        name = 'new-format.json' if explicit_hash else legacy.name
        with cached_vlm_request(tmp_path / 'batch_synthesis/cache' / name, 'same') as dispatch:
            with pytest.raises(VlmReplayBlocked):
                dispatch(actor)
    actor.assert_not_called()
    assert json.loads((scope / 'same.json').read_text()) == {'status': 'UNKNOWN'}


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
    build_pptx(pptx, (160, 90), [], {})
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
    build_pptx(package, (160, 90), [], {})
    preview = tmp_path / 'preview.png'
    Image.new('RGB', (64, 32), 'green').save(preview)
    out = tmp_path / 'render'
    out.mkdir()
    stale = out / 'report.json'
    old_png = out / 'page-01-before.png'
    old_png.write_bytes(b'prior render')
    stale.write_text(json.dumps({'status': 'PASS_APP_AUTOMATED', 'pptx_sha256': 'old'}))
    def render():
        return office_host.render_pptx_slides_once(package, ['slide'], out, [preview], backend_resolver=lambda _: 'preview')
    if os.name == 'nt':
        with stale.open('rb'), pytest.raises(RuntimeError, match='replace render output'):
            render()
        assert old_png.read_bytes() == b'prior render'
        assert json.loads(stale.read_text())['pptx_sha256'] == 'old'
        assert not (out / 'render-receipt.json').exists()
        assert not list(tmp_path.glob('.render-stage-*'))
    paths = render()
    assert paths[0].read_bytes() == preview.read_bytes() and not stale.exists()
    assert json.loads((out / 'render-receipt.json').read_text()) == dict(
        backend='preview_fallback', status='PREVIEW_FALLBACK', pptx_sha256=office_host.digest(package), slide_count=1,
        page_sha256s=[office_host.digest(preview)])
    assert not list(tmp_path.glob('.render-stage-*'))


@pytest.mark.parametrize('native', ['office_com', 'libreoffice'])
@pytest.mark.parametrize('digest,render_count', [('correct', 1), ('stale', 1), (None, 1), ('correct', 2)])
def test_native_provenance_requires_current_file_and_count(tmp_path, monkeypatch, native, digest, render_count):
    pptx = tmp_path / 'deck.pptx'
    build_pptx(pptx, (160, 90), [], {})
    report = dict(status='PASS_APP_AUTOMATED') if native == 'office_com' else dict(
        status='PASS_LIBREOFFICE', backend='libreoffice')
    report['slide_count'] = render_count
    if digest is not None:
        report['pptx_sha256'] = office_host.digest(pptx) if digest == 'correct' else digest
    name = 'report.json' if native == 'office_com' else 'render-receipt.json'
    (tmp_path / name).write_text(json.dumps(report))
    png = tmp_path / 'page-01-before.png'
    Image.new('RGB', (16, 9)).save(png)
    monkeypatch.setattr(pipeline, 'render_pptx_slides_once', Mock(return_value=[png] * render_count))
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


@pytest.fixture(scope='module')
def two_slide_pptx(tmp_path_factory):
    from test_native_worker_phase2 import fixture_ir
    root = tmp_path_factory.mktemp('two-slide-package')
    irs = [fixture_ir(root / name) for name in ('first', 'second')]
    compiled = compiler_bridge.compile_slide_irs(irs, root / 'deck')['pptx']
    path = root / 'renamed.pptx'
    with ZipFile(compiled) as source, ZipFile(path, 'w') as target:
        for name in source.namelist():
            data = source.read(name)
            if name in ('ppt/_rels/presentation.xml.rels', '[Content_Types].xml'):
                data = data.replace(b'slides/slide2.xml', b'slides/appendix.xml')
            target.writestr(name.replace('/slide2.xml', '/appendix.xml'), data)
    return path


def test_package_slide_count_follows_references_and_ignores_orphan_parts(tmp_path, two_slide_pptx):
    path = tmp_path / 'numbered.pptx'
    with ZipFile(two_slide_pptx) as source, ZipFile(path, 'w') as archive:
        for name in source.namelist():
            data = source.read(name)
            if name == 'ppt/_rels/presentation.xml.rels':
                data = data.replace(b'slides/slide1.xml', b'slides/./slide01.xml')
            archive.writestr(name.replace('/slide1.xml', '/slide01.xml'), data)
        for number in (88, 99):
            archive.writestr(f'ppt/slides/slide{number}.xml', source.read('ppt/slides/appendix.xml'))
    assert office_host.pptx_slide_count(path) == 2


@pytest.mark.parametrize('part', ['ppt/presentation.xml', 'ppt/_rels/presentation.xml.rels', 'ppt/slides/appendix.xml'])
@pytest.mark.parametrize('replacement', [None, b'<broken', b'<wrong/>'])
def test_slide_count_rejects_missing_or_invalid_parts(tmp_path, two_slide_pptx, part, replacement):
    path = tmp_path / 'invalid.pptx'
    with ZipFile(two_slide_pptx) as source, ZipFile(path, 'w') as target:
        for name in source.namelist():
            if name != part:
                target.writestr(name, source.read(name))
            elif replacement is not None:
                target.writestr(name, replacement)
    with pytest.raises(ValueError):
        office_host.pptx_slide_count(path)


@pytest.mark.parametrize('backend', ['office_com', 'libreoffice'])
def test_incomplete_native_export_rejected_by_writer_and_reader(tmp_path, monkeypatch, two_slide_pptx, backend):
    out = tmp_path / 'render'
    convert = Mock()
    with pytest.raises(RuntimeError) as caught:
        office_host.render_pptx_slides_once(two_slide_pptx, ['one'], out, backend_resolver=lambda _: backend,
                                           command_runner=convert)
    assert 'slide count' in str(caught.value.__cause__)
    convert.assert_not_called()
    assert {p.name for p in out.iterdir()} == {'office-error.json'}
    png = out / 'page-01-before.png'
    Image.new('RGB', (16, 9)).save(png)
    monkeypatch.setattr(pipeline, 'render_pptx_slides_once', lambda *a, **kw: [png])
    report = dict(pptx_sha256=office_host.digest(two_slide_pptx), slide_count=1, status='PASS_APP_AUTOMATED')
    filename = 'report.json'
    if backend == 'libreoffice':
        report.update(status='PASS_LIBREOFFICE', backend=backend)
        filename = 'render-receipt.json'
    (out / filename).write_text(json.dumps(report))
    assert deck_runner._render_deck_with_provenance(two_slide_pptx, ['one'], out)[1] == 'preview_fallback'


@pytest.mark.parametrize('backend', ['office_com', 'libreoffice'])
@pytest.mark.parametrize('count', ['missing', True, False, 1.0, 0, 2])
def test_native_receipt_requires_real_integer_page_count(tmp_path, monkeypatch, backend, count):
    pptx = tmp_path / 'deck.pptx'
    build_pptx(pptx, (160, 90), [], {})
    receipt = dict(status='PASS_APP_AUTOMATED', pptx_sha256=office_host.digest(pptx))
    name = 'report.json'
    if backend == 'libreoffice':
        name = 'render-receipt.json'
        receipt.update(backend=backend, status='PASS_LIBREOFFICE')
    if count != 'missing':
        receipt['slide_count'] = count
    (tmp_path / name).write_text(json.dumps(receipt))
    png = tmp_path / 'page-01-before.png'
    Image.new('RGB', (16, 9)).save(png)
    monkeypatch.setattr(pipeline, 'render_pptx_slides_once', lambda *a, **kw: [png])
    assert deck_runner._render_deck_with_provenance(pptx, ['one'], tmp_path)[1] == 'preview_fallback'


@pytest.mark.parametrize('backend', ['office_com', 'libreoffice'])
def test_native_export_uses_staged_bytes_when_original_is_replaced(tmp_path, monkeypatch, backend):
    import fitz
    pptx = tmp_path / 'deck.pptx'
    ir = tmp_path / 'slideir.json'
    ir.write_text(json.dumps(dict(nodes=[], assets=[])))
    build_pptx(pptx, (160, 90), [], {})
    original = office_host.digest(pptx)
    out = tmp_path / 'render'

    def replace_caller_file(staged):
        staged = Path(staged)
        assert staged.name == pptx.name and staged != pptx and staged.parent.name.startswith('.render-stage-')
        assert office_host.digest(staged) == original
        build_pptx(pptx, (320, 180), [], {})
        assert office_host.digest(staged) == original != office_host.digest(pptx)

    if backend == 'office_com':
        app = Mock(Version='fixture')
        deck = app.Presentations.Open.return_value
        deck.PageSetup = SimpleNamespace(SlideWidth=120, SlideHeight=67.5)
        deck.Slides.Count = 1
        def export(path, _, width, height):
            replace_caller_file(app.Presentations.Open.call_args.args[0])
            Image.new('RGB', (width, height), 'red').save(path)
        deck.Slides.return_value = SimpleNamespace(Shapes=[], Export=export)
        client = SimpleNamespace(Dispatch=lambda _: app)
        monkeypatch.setitem(sys.modules, 'win32com', SimpleNamespace(client=client))
        monkeypatch.setitem(sys.modules, 'win32com.client', client)
        monkeypatch.setitem(sys.modules, 'pywintypes', SimpleNamespace(com_error=RuntimeError))
        monkeypatch.setitem(sys.modules, 'pythoncom', SimpleNamespace(CoInitialize=lambda: None, CoUninitialize=lambda: None))
        filename = 'report.json'
    else:
        def convert(command, **kwargs):
            replace_caller_file(command[-1])
            with fitz.open() as pdf:
                pdf.new_page(width=160, height=90)
                pdf.save(Path(command[command.index('--outdir') + 1]) / 'deck.pdf')
        monkeypatch.setattr(office_host.shutil, 'which', lambda _: 'fixture')
        monkeypatch.setattr(office_host, 'run_process_tree', convert)
        filename = 'render-receipt.json'
    token = office_host.render_preference.set(backend)
    try:
        paths, source = deck_runner._render_deck_with_provenance(pptx, [ir], out)
    finally:
        office_host.render_preference.reset(token)
    assert paths[0].is_file() and source == 'preview_fallback'
    report = json.loads((out / filename).read_text())
    assert report['pptx_sha256'] == original and type(report['slide_count']) is int and report['slide_count'] == 1
    assert report['page_sha256s'] == [office_host.digest(paths[0])]


def test_failed_directory_install_restores_complete_previous_output(tmp_path, monkeypatch):
    out, stage = tmp_path / 'render', tmp_path / 'stage'
    out.mkdir()
    stage.mkdir()
    old = {'page-01.png': b'previous page', 'report.json': b'previous report'}
    for name, content in old.items():
        (out / name).write_bytes(content)
    rename = Path.rename
    def fail_install(path, destination):
        if path == stage:
            assert not out.exists()
            raise PermissionError('test installation failure')
        return rename(path, destination)
    monkeypatch.setattr(Path, 'rename', fail_install)
    with pytest.raises(RuntimeError, match='replace render output'):
        office_host._publish_render(stage, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == old
    assert not list(tmp_path.glob('.render-prev-*'))


@pytest.mark.parametrize('scale,expected', [(.5, -2), (1., -4), (2., -8)])
def test_two_small_glyph_rows_move_together_at_every_scale(scale, expected):
    def scaled(values):
        return [round(value * scale) for value in values]
    h, w = scaled((1080, 1920))
    source = np.full((h, w, 3), 255, np.uint8)
    render = source.copy()
    rows = []
    for top in (100, 122):
        for offset, glyph_height in ((0, 10), (12, 6), (30, 8), (42, 10)):
            x, y, width, height = scaled((100 + offset, top, 4, glyph_height))
            source[y:y + height, x:x + width] = 0
            render[y:y + height, x - expected:x - expected + width] = 0
        rows.append(scaled([100, top - 2, 60, 14]))
    frame = scaled([96, 96, 72, 44])
    node = dict(id='paragraph', type='text', text='First\nSecond', font={'size_pt': 8 * scale},
                color='000000', source_text_bbox=frame, bbox=frame)
    proposed = text_calibration.propose_text_calibration(source, render, {'nodes': [node]}, {'paragraph': rows})
    assert proposed['paragraph']['bbox'] == [frame[0] + expected, *frame[1:]]
    assert proposed['paragraph']['font'] == node['font']


@pytest.mark.parametrize('route', ['request', 'post', 'pool', 'reviewer'])
@pytest.mark.parametrize('error', [httpx.ConnectError, httpx.ReadTimeout])
def test_multi_encoded_userinfo_and_redirect_tokens_are_scrubbed_on_every_route(monkeypatch, caplog, route, error):
    user, password = 'first/user+name', 'first/pass+word'
    values = ['first/query+token', 'second/query+token', 'third/query+token']
    def encoded(value, passes):
        for _ in range(passes):
            value = quote(value, safe='')
        return value
    base = f'https://{encoded(user, 2)}:{encoded(password, 2)}@fixture.invalid/v1?opaque={encoded(values[0], 2)}'
    hops = [f'https://fixture.invalid/hop-{i}?opaque={encoded(values[i], i + 2)}' for i in (1, 2)]
    seen = []
    def fail(request):
        hop = len(seen)
        seen.append(request.url.path)
        was_seen = [user, password, *values[:hop + 1]]
        diagnostic = ' '.join(encoded(value, depth) for value in was_seen for depth in (0, 1, 2))
        logging.getLogger('httpcore.transport').warning('fixture: %s', diagnostic)
        if hop < len(hops):
            logging.getLogger('httpcore.http11').debug(
                'receive_response_headers.complete return_value=%r', (b'HTTP/1.1', 307, [(b'Location', hops[hop].encode())]))
            return httpx.Response(307, headers={'Location': hops[hop]})
        raise error(diagnostic)
    real_client = httpx.Client
    before_send = Mock(side_effect=lambda request: logging.getLogger('httpcore.transport').warning(
        'route %s', values[len(seen)]))
    caplog.set_level(logging.DEBUG, 'httpcore.http11')
    def on_response(response):
        if response.status_code == 307:
            logging.getLogger('httpcore.transport').warning('redirect to %s', values[len(seen)])
    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(fail), follow_redirects=True,
                           event_hooks={'request': [before_send], 'response': [on_response]})
    monkeypatch.setattr(httpx, 'Client', client)
    with client() as transport:
        pool = key_pool_adapter.KeyPool(dict(modelConfig={'visionModel': 'fixture'},
            visionKeys=[dict(baseUrl=base, keyId=1, fingerprint='fixture', apiKey='separate-auth')]), transport)
        actor = OpenAICompatReviewer(provider='fixture', base_url=base, api_keys=['separate-auth'], model='m', session='test')
        with pytest.raises((PipelineError, httpx.TransportError)) as caught:
            if route == 'request':
                model_gateway.gateway.request(base, client=transport, json={}, headers={})
            elif route == 'post':
                model_gateway.gateway.post(transport, base, json={}, headers={})
            elif route == 'pool':
                pool.post('vision', {})
            else:
                actor._post({})
        assert transport.event_hooks == {'request': [before_send], 'response': [on_response]}
    assert len(seen) == before_send.call_count == 3
    diagnostics = [str(caught.value), getattr(caught.value, 'transport_detail', ''), caplog.text]
    if route == 'pool':
        diagnostics.append(pool.peek()[0]['lastError'])
    for diagnostic in diagnostics:
        for secret in (user, password, *values):
            assert all(encoded(secret, depth) not in diagnostic for depth in range(5))
    assert '***' in caplog.text


def test_gateway_extracts_unvisited_request_and_response_history_from_error():
    tokens = ['request/bare', 'response/bare', 'history/bare']
    requests = [httpx.Request('GET', 'https://fixture.invalid/?opaque=' + quote(quote(t, safe=''), safe=''))
                for t in tokens]
    def fail(_):
        err = RuntimeError(' '.join(tokens))
        err.request = requests[0]
        err.response = httpx.Response(503, request=requests[1], history=[httpx.Response(307, request=requests[2])])
        raise err
    with httpx.Client(transport=httpx.MockTransport(fail)) as client, pytest.raises(model_gateway.AmbiguousTransportError) as caught:
        model_gateway.gateway.post(client, 'https://fixture.invalid', json={}, headers={})
    assert str(caught.value) == '*** *** ***'
    assert caught.value.__cause__ is caught.value.__context__ is None


def test_simultaneous_redirects_on_one_client_keep_secrets_local_and_restore_hooks():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    ready = Barrier(2)
    markers = {'one': 'first/private', 'two': 'second/private'}
    def handle(request):
        label = request.url.path.split('/')[1]
        if not request.url.query:
            ready.wait(timeout=10)
            return httpx.Response(307, headers={'Location': f'/{label}?key=' + quote(markers[label], safe='')})
        ready.wait(timeout=10)
        secrets = model_gateway._active_secrets.get()
        assert markers[label] in secrets
        assert all(secret not in secrets for other, secret in markers.items() if other != label)
        raise httpx.ReadTimeout(markers[label])
    with httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
        def send(label):
            with pytest.raises(model_gateway.AmbiguousTransportError) as caught:
                model_gateway.gateway.post(client, 'https://fixture.invalid/' + label, headers={}, json={})
            assert str(caught.value) == '***' and not model_gateway._active_secrets.get()
        with ThreadPoolExecutor(max_workers=2) as threads:
            list(threads.map(send, markers))
        assert client.event_hooks == {'request': [], 'response': []}


@pytest.mark.parametrize('kind', ['blueprint', 'whole', 'crop'])
@pytest.mark.parametrize('explicit', [False, True])
def test_cancelled_actor_propagates_cleanly_and_cannot_be_replayed(tmp_path, monkeypatch, kind, explicit):
    secret = 'fixture-cancel-credential'
    monkeypatch.setenv('CUSTOM_VLM_API_KEY', secret)
    def cancel(*args):
        try:
            raise ValueError(secret)
        except ValueError as original:
            if explicit:
                raise asyncio.CancelledError('cancelled ' + secret) from original
            raise asyncio.CancelledError('cancelled ' + secret)
    actor = SimpleNamespace(model='fixture', ask=Mock(side_effect=cancel))
    if kind == 'blueprint':
        monkeypatch.setattr(blueprint, 'vision_actor', lambda job: actor)
        image = tmp_path / 'source.png'
        Image.new('RGB', (80, 50)).save(image)
        def run():
            return blueprint_vlm.extract_blueprint(image, {}, {}, tmp_path, anchor_pack=CVAnchorPack(image_size=(80, 50)))
    else:
        run = _review_runner(kind, monkeypatch, tmp_path, lambda job: actor, Mock(return_value=True))
    with pytest.raises(asyncio.CancelledError) as caught:
        run()
    error = caught.value
    assert error.__cause__ is error.__context__ is None and error.__suppress_context__
    assert secret not in ''.join(traceback.format_exception(error)) and secret not in str(error.args)
    marker, = (tmp_path / 'vlm-reservations').glob('*.json')
    assert json.loads(marker.read_text()) == {'status': 'UNKNOWN'}
    if kind == 'blueprint':
        with pytest.raises(VlmReplayBlocked):
            run()
    else:
        assert run()[1]['status'] == 'UNKNOWN_IN_FLIGHT'
    actor.ask.assert_called_once()
    assert all(secret not in p.read_text('utf8') for p in tmp_path.rglob('*.json'))


@pytest.mark.parametrize('kind', ['whole', 'crop'])
@pytest.mark.parametrize('change', ['provider', 'base_url', 'key_endpoint'])
def test_review_cache_separates_providers_and_endpoints_with_same_model_alias(tmp_path, monkeypatch, kind, change):
    def make_pool(binding):
        provider = binding if change == 'provider' else 'same'
        host = binding if change == 'base_url' else 'same'
        entry = dict(apiKey='fixture', keyId=1, fingerprint='test')
        if change == 'key_endpoint':
            entry['baseUrl'] = f'https://{binding}.invalid/v1'
        pool = key_pool_adapter.KeyPool(dict(modelConfig=dict(
            visionProvider=provider, visionBaseUrl=f'https://{host}.invalid/v1', visionModel='primary'), visionKeys=[entry]))
        actor = pool.actor('vision')
        actor.reported_model = 'resolved-' + binding
        actor.ask = Mock(return_value={'verdict': 'PASS'} if binding == 'a' else {'dropped_ids': ['shape']})
        return actor
    first, second = make_pool('a'), make_pool('b')
    actor = first
    run = _review_runner(kind, monkeypatch, tmp_path, lambda job: actor, Mock(return_value=True))
    assert run()[0].verdict == 'PASS'
    actor = second
    patch, report = run()
    assert (patch.verdict, report['model']) == ('REVISE', 'resolved-b')
    assert run()[1]['vlm_called'] is False
    actor = first
    patch, report = run()
    assert (patch.verdict, report['model'], report['vlm_called']) == ('PASS', 'resolved-a', False)
    first.ask.assert_called_once()
    second.ask.assert_called_once()


@pytest.mark.parametrize('kind', ['whole', 'crop'])
def test_uncertain_review_reservation_survives_provider_change(tmp_path, monkeypatch, kind):
    actor = SimpleNamespace(provider='a', base_url='https://a.invalid', model='primary',
                            ask=Mock(side_effect=httpx.ReadTimeout('fixture timeout')))
    run = _review_runner(kind, monkeypatch, tmp_path, lambda job: actor, Mock(return_value=True))
    source, first = run()
    assert source.verdict == 'UNAVAILABLE' and first['status'] == 'UNKNOWN_IN_FLIGHT'
    original_key = first['request_hash']
    assert (tmp_path / 'vlm-reservations' / (original_key + '.json')).is_file()
    actor.provider, actor.base_url = 'b', 'https://b.invalid'
    source, later = run()
    assert source.verdict == 'UNAVAILABLE' and later['request_hash'] == original_key and not later['vlm_called']
    actor.ask.assert_called_once()


def test_unreconstructable_cancellation_falls_back_to_sanitized_cancelled_error(tmp_path):
    class NeedsKeyword(BaseException):
        def __init__(self, *, message):
            super().__init__(message)
    def cancel():
        raise NeedsKeyword(message='fixture-only-marker') from ValueError('fixture-only-marker')
    with cached_vlm_request(tmp_path / 'receipt.json', 'cancel') as dispatch, pytest.raises(asyncio.CancelledError) as caught:
        dispatch(cancel)
    assert not caught.value.args and caught.value.__cause__ is caught.value.__context__ is None
    assert json.loads((tmp_path / 'vlm-reservations/cancel.json').read_text()) == {'status': 'UNKNOWN'}


@pytest.mark.parametrize('tamper', ['source', 'missing_receipt', 'wrong_hash', 'wrong_count', 'missing_page_hashes'])
def test_runner_uploads_only_snapshot_verified_against_native_render(tmp_path, monkeypatch, tamper):
    import fitz
    from product.native_worker import runner as worker_runner
    from test_native_worker_phase2 import Config, Runner, backend, fixture_ir, spec
    job = spec(count=1)
    client, _, uploads, _ = backend(tmp_path, job)
    config = Config(token='test-worker-secret', work_root=tmp_path / 'jobs', render_backend='libreoffice')
    receipt_hashes = []

    def render(pptx, irs, out, previews):
        def convert(command, **kwargs):
            staged = Path(command[-1])
            receipt_hashes.append(office_host.digest(staged))
            build_pptx(pptx, (320, 180), [], {})
            assert office_host.digest(pptx) != receipt_hashes[0]
            with fitz.open() as pdf:
                pdf.new_page(width=160, height=90)
                pdf.save(Path(command[command.index('--outdir') + 1]) / (staged.stem + '.pdf'))
        paths = office_host.render_pptx_slides_once(pptx, irs, out, previews,
                    backend_resolver=lambda _: 'libreoffice', command_runner=convert)
        receipt = out / 'render-receipt.json'
        report = json.loads(receipt.read_text())
        assert report['pptx_sha256'] == receipt_hashes[0]
        if tamper == 'missing_receipt':
            receipt.unlink()
        elif tamper == 'wrong_hash':
            receipt.write_text(json.dumps(dict(report, pptx_sha256=office_host.digest(pptx))))
        elif tamper == 'wrong_count':
            receipt.write_text(json.dumps(dict(report, slide_count=True)))
        elif tamper == 'missing_page_hashes':
            del report['page_sha256s']
            receipt.write_text(json.dumps(report))
        return paths

    which = office_host.shutil.which
    monkeypatch.setattr(office_host.shutil, 'which', lambda name, *a, **kw:
                        'fixture-converter' if name == 'soffice' else which(name, *a, **kw))
    monkeypatch.setattr(worker_runner, 'render_pptx_slides_once', render)
    with client:
        runner = Runner(config, client, lambda source, directory, _: fixture_ir(directory / 'fresh'))
        if tamper != 'source':
            with pytest.raises(RuntimeError, match='Native render receipt'):
                runner.run(job)
            assert not uploads
            return
        result = runner.run(job)
    assert result['outputUploaded'] and result['renderBackend'] == 'libreoffice'
    output, = [data for url, data in uploads.items() if url.endswith(job['uploadOutputUrl'])]
    preview, = [data for url, data in uploads.items() if url.endswith(job['pages'][0]['uploadPreviewUrl'])]
    assert sha256(output).hexdigest() == receipt_hashes[0]
    assert preview == (config.work_root / job['jobKey'] / 'render/page-01-before.png').read_bytes()


@pytest.mark.parametrize('depth', [6, 12, 80])
@pytest.mark.parametrize('route', ['request', 'post', 'pool', 'reviewer'])
@pytest.mark.parametrize('error', [httpx.ReadTimeout, httpx.ConnectError])
def test_deep_url_encoding_scrubs_all_public_diagnostics(monkeypatch, caplog, depth, route, error):
    marker = 'inert/token+marker'
    variants = [marker]
    for _ in range(depth):
        variants.append(quote(variants[-1], safe=''))
    base = 'https://fixture.invalid/v1?opaque=' + variants[-1]
    def fail(request):
        diagnostic = ' '.join(variants)
        logging.getLogger('httpcore.transport').warning('test transport %s', diagnostic, stack_info=True)
        raise error(diagnostic)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kw: real_client(transport=httpx.MockTransport(fail)))
    with httpx.Client() as client, pytest.raises((httpx.TransportError, PipelineError)) as caught:
        if route == 'reviewer':
            actor = OpenAICompatReviewer(provider='fixture', base_url=base, api_keys=['sample-auth'],
                                          model='primary', session='test')
            actor._post({})
        elif route == 'pool':
            pool = key_pool_adapter.KeyPool(dict(modelConfig=dict(visionBaseUrl=base, visionModel='primary'),
                visionKeys=[dict(apiKey='sample-auth', keyId=1, fingerprint='fixture')]), client=client)
            pool.post('vision', {})
        elif route == 'post':
            model_gateway.gateway.post(client, base, json={}, headers={})
        else:
            model_gateway.gateway.request(base, client=client, json={}, headers={})
    diagnostics = [str(caught.value)]
    if route == 'reviewer' and error is httpx.ConnectError:
        diagnostics.append(caught.value.transport_detail)
    if route == 'pool':
        diagnostics.append(pool.peek()[0]['lastError'])
    records = [r for r in caplog.records if r.name == 'httpcore.transport']
    assert records
    diagnostics.extend(r.getMessage() for r in records)
    assert all(token not in text for token in variants for text in [*diagnostics, caplog.text])
    if depth == 80:
        assert set(diagnostics) == {model_gateway.EXCESSIVE_URL_DIAGNOSTIC}
        assert all(r.exc_text is None and r.stack_info is None for r in records)


@pytest.mark.parametrize('kind', ['whole', 'crop'])
@pytest.mark.parametrize('first_unknown', [False, True])
def test_review_key_priority_controls_cached_result_and_preserves_replay_barrier(tmp_path, monkeypatch, kind, first_unknown):
    from product.vlm_provider import review_cache_binding
    calls = []
    def respond(request):
        calls.append(request.url.host)
        if first_unknown:
            raise httpx.ReadTimeout('fixture')
        reply = {'verdict': 'PASS'} if request.url.host == 'a.invalid' else {'dropped_ids': ['shape']}
        return httpx.Response(200, json=dict(model=request.url.host, choices=[
            dict(message=dict(content=json.dumps(reply)), finish_reason='stop')]))
    def actor_for(order, client, default_base='https://a.invalid/v1'):
        entries = [dict(keyId=i, fingerprint='fixture', apiKey=f'fixture-key-{i}',
                        baseUrl='https://b.invalid/v1' if host == 'b' else '') for i, host in enumerate(order)]
        return key_pool_adapter.KeyPool(dict(modelConfig=dict(reviewModel='primary', reviewProvider='shared',
            reviewBaseUrl=default_base), reviewKeys=entries), client).actor('review')
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        first, second, duplicate = [actor_for(order, client) for order in ('ab', 'ba', 'aab')]
        assert review_cache_binding(first) != review_cache_binding(second)
        assert review_cache_binding(first) != review_cache_binding(duplicate)
        assert review_cache_binding(actor_for('ab', client, '')) != review_cache_binding(actor_for('ba', client, ''))
        current = first
        run = _review_runner(kind, monkeypatch, tmp_path, lambda job: current, lambda *a, **kw: True)
        initial, initial_record = run()
        current = second
        next_patch, record = run()
        if first_unknown:
            assert initial.verdict == next_patch.verdict == 'UNAVAILABLE'
            assert record['request_hash'] == initial_record['request_hash'] and not record['vlm_called']
            assert calls == ['a.invalid']
        else:
            assert initial.verdict == 'PASS' and next_patch.verdict == 'REVISE'
            assert run()[1]['vlm_called'] is False
            current = first
            assert run()[0].verdict == 'PASS' and calls == ['a.invalid', 'b.invalid']


def test_new_host_lock_serializes_eight_concurrent_processes(tmp_path):
    code = """import sys, time
from pathlib import Path
from resource_lease import lease
root = Path(sys.argv[1])
(root / ('ready-' + sys.argv[2])).touch()
limit = time.monotonic() + 20
while not (root / 'start').exists():
    assert time.monotonic() < limit
    time.sleep(.005)
for _ in range(5):
    with lease('slot', root=root, capacity=1, timeout=20):
        with (root / 'exclusive').open('x') as f:
            time.sleep(.01)
            with (root / 'entries').open('a') as log:
                print(sys.argv[2], file=log)
        (root / 'exclusive').unlink()
"""
    services = Path(office_host.__file__).resolve().parents[2]
    children = [subprocess.Popen([sys.executable, '-c', code, str(tmp_path), str(i)], cwd=services)
                for i in range(8)]
    try:
        deadline = time.monotonic() + 20
        while len(list(tmp_path.glob('ready-*'))) != len(children):
            assert time.monotonic() < deadline and all(child.poll() is None for child in children)
            time.sleep(.01)
        assert not (tmp_path / 'slot-0.lock').exists()
        (tmp_path / 'start').touch()
        assert [child.wait(timeout=30) for child in children] == [0] * 8
        assert sorted((tmp_path / 'entries').read_text().splitlines()) == sorted([str(i) for i in range(8)] * 5)
        assert (tmp_path / 'slot-0.lock').stat().st_size == 0
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()


@pytest.mark.parametrize('kind', ['readonly', 'directory'])
def test_permanent_lock_open_error_is_immediate(tmp_path, kind):
    from product.resource_lease import lease
    path = tmp_path / 'slot-0.lock'
    if kind == 'readonly':
        path.touch()
        path.chmod(0o444)
        if os.name != 'nt' and os.access(path, os.W_OK):
            pytest.skip('This account can write read-only files')
    else:
        path.mkdir()
    try:
        start = time.perf_counter()
        with pytest.raises((PermissionError, IsADirectoryError)):
            with lease('slot', root=tmp_path, capacity=1, timeout=.3):
                pytest.fail('Invalid lock path was acquired')
        assert time.perf_counter() - start < .05
    finally:
        if kind == 'readonly':
            path.chmod(0o600)


@pytest.fixture
def native_delivery(tmp_path, monkeypatch, two_slide_pptx):
    """Two real PPTX packages, local PDF conversion, and an in-memory upload backend."""
    import fitz
    from product.native_worker import runner as worker
    from test_native_worker_phase2 import Config, Runner, backend, fixture_ir, spec
    job = spec(count=2)
    client, calls, uploads, _ = backend(tmp_path, job)
    config = Config(token='test-worker-secret', backend_url='http://backend.invalid',
                    work_root=tmp_path / 'jobs', render_backend='libreoffice')
    root = config.work_root / job['jobKey']
    other = tmp_path / 'other.pptx'
    with ZipFile(two_slide_pptx) as source, ZipFile(other, 'w') as target:
        for name in source.namelist():
            data = source.read(name)
            if name.startswith('ppt/media/') and name.endswith('.png'):
                with Image.open(io.BytesIO(data)) as original, io.BytesIO() as buffer:
                    Image.new('RGB', original.size, 'blue').save(buffer, 'PNG')
                    data = buffer.getvalue()
            target.writestr(name, data)

    def convert(command, **kwargs):
        staged = Path(command[-1])
        with fitz.open() as pdf:
            for i in range(office_host.pptx_slide_count(staged)):
                page = pdf.new_page(width=220, height=60)
                page.insert_text((8, 30), f'{office_host.digest(staged)[:16]} page {i + 1}')
            pdf.save(Path(command[command.index('--outdir') + 1]) / (staged.stem + '.pdf'))

    def render(pptx, irs, out, previews=()):
        return office_host.render_pptx_slides_once(pptx, irs, out, previews,
                    backend_resolver=lambda _: 'libreoffice', command_runner=convert)

    monkeypatch.setattr(office_host.shutil, 'which', lambda _: 'fixture-converter')
    monkeypatch.setattr(worker, 'compile_slide_irs', lambda irs, out: dict(pptx=two_slide_pptx, previews=[]))
    observed = []
    def render_a(pptx, irs, out, previews):
        paths = render(pptx, irs, out)
        observed.append([path.read_bytes() for path in paths])
        return paths
    monkeypatch.setattr(worker, 'render_pptx_slides_once', render_a)
    with client:
        yield SimpleNamespace(job=job, root=root, client=client, calls=calls, uploads=uploads,
            runner=Runner(config, client, lambda source, directory, _: fixture_ir(directory / 'fresh')),
            pptx=two_slide_pptx, other=other, render=render, render_a=render_a, observed=observed)


def test_swapped_page_before_verification_aborts_all_puts(native_delivery, monkeypatch):
    from product.native_worker import runner as worker
    case = native_delivery
    def swap_second(pptx, irs, out, previews):
        paths = case.render_a(pptx, irs, out, previews)
        other = case.render(case.other, irs, out.parent / 'other-render')
        assert other[1].read_bytes() != case.observed[0][1]
        paths[1].write_bytes(other[1].read_bytes())
        monkeypatch.setattr(pipeline, 'render_pptx_slides_once', lambda *a, **kw: paths)
        assert deck_runner._render_deck_with_provenance(pptx, irs, out)[1] == 'preview_fallback'
        return paths
    monkeypatch.setattr(worker, 'render_pptx_slides_once', swap_second)
    with pytest.raises(RuntimeError, match='Native render receipt'):
        case.runner.run(case.job)
    assert case.uploads == {} and not any(url.endswith('/complete') for url in case.calls)
    assert not (case.root / 'delivery-attestation.json').exists()


def test_publishing_another_render_after_first_preview_put_keeps_the_entire_snapshot(native_delivery):
    case = native_delivery
    other_pages = []
    def publish_other(response):
        if response.request.method == 'PUT' and response.request.url.path == case.job['pages'][0]['uploadPreviewUrl']:
            paths = case.render(case.other, [1, 2], case.root / 'render')
            other_pages.extend(path.read_bytes() for path in paths)
    case.client.event_hooks['response'].append(publish_other)
    result = case.runner.run(case.job)
    assert len(other_pages) == 2 and all(a != b for a, b in zip(case.observed[0], other_pages))
    assert [case.uploads[p['uploadPreviewUrl']] for p in case.job['pages']] == case.observed[0]
    assert case.uploads[case.job['uploadOutputUrl']] == (case.root / 'delivered.pptx').read_bytes() == case.pptx.read_bytes()
    assert [(case.root / 'delivered-previews' / f'page-{i:02d}.png').read_bytes() for i in (1, 2)] == case.observed[0]
    assert json.loads((case.root / 'delivery-attestation.json').read_text()) == dict(
        specDigest=result['specDigest'], renderBackend='libreoffice', pptxSha256=office_host.digest(case.pptx),
        outputUploaded=True, includedOriginalPages=[1, 2],
        pagesDigest=sha256(json.dumps(result['pages'], sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        pageSha256s=[sha256(blob).hexdigest() for blob in case.observed[0]])


@pytest.mark.parametrize('damage', ['legacy', 'malformed_result', 'bad_spec', 'bad_backend', 'delivered_pptx',
                                    'delivered_page_2', 'missing_page_2', 'render_pptx', 'render_page_2', 'short_attestation',
                                    'bad_original_pages', 'changed_bundle_status', 'bad_output_uploaded'])
def test_invalid_delivery_reuploads_then_verified_retry_only_completes(native_delivery, damage):
    case = native_delivery
    job, root = case.job, case.root
    case.runner.run(job)
    attestation = root / 'delivery-attestation.json'
    receipt = root / 'render/render-receipt.json'
    evidence = json.loads(receipt.read_text())
    proof = json.loads(attestation.read_text())
    if damage == 'legacy':
        # Legacy result claims success after uploading B, while its native receipt identifies A.
        case.uploads[job['uploadOutputUrl']] = case.other.read_bytes()
        assert sha256(case.uploads[job['uploadOutputUrl']]).hexdigest() != evidence['pptx_sha256']
        del evidence['page_sha256s']
        receipt.write_text(json.dumps(evidence))
        attestation.unlink()
        (root / 'delivered.pptx').unlink()
        for path in (root / 'delivered-previews').iterdir():
            path.unlink()
    elif damage == 'malformed_result':
        (root / 'result.json').write_text('{')
    elif damage == 'changed_bundle_status':
        result_path = root / 'result.json'
        result = json.loads(result_path.read_text())
        result['pages'][0]['bundleUploaded'] = False
        result_path.write_text(json.dumps(result))
    elif damage in ('bad_spec', 'bad_backend', 'short_attestation', 'bad_original_pages', 'bad_output_uploaded'):
        proof.update({'bad_spec': {'specDigest': 'other'}, 'bad_backend': {'renderBackend': 'preview'},
                      'bad_original_pages': {'includedOriginalPages': [2, 1]}, 'bad_output_uploaded': {'outputUploaded': False},
                      'short_attestation': {'pageSha256s': proof['pageSha256s'][:1]}}[damage])
        attestation.write_text(json.dumps(proof))
    elif damage == 'delivered_pptx':
        (root / 'delivered.pptx').write_bytes(case.other.read_bytes())
    elif damage == 'delivered_page_2':
        (root / 'delivered-previews/page-02.png').write_bytes(case.observed[0][0])
    elif damage == 'missing_page_2':
        (root / 'delivered-previews/page-02.png').unlink()
    else:
        if damage == 'render_pptx':
            evidence['pptx_sha256'] = office_host.digest(case.other)
        else:
            evidence['page_sha256s'].reverse()
        receipt.write_text(json.dumps(evidence))
    job['leaseId'] = 'after-upgrade'
    case.calls.clear()
    case.uploads.clear()
    case.runner.reconstruct = Mock(side_effect=AssertionError('A valid page checkpoint must be reused'))
    def check_completion(request):
        if request.url.path.endswith('/complete'):
            assert len(case.observed) == 2
            assert case.uploads[job['uploadOutputUrl']] == case.pptx.read_bytes()
            assert [case.uploads[p['uploadPreviewUrl']] for p in job['pages']] == case.observed[1]
            assert json.loads(request.content)['leaseId'] == job['leaseId']
    case.client.event_hooks['request'].append(check_completion)
    result = case.runner.run(job)
    assert result['outputUploaded'] and all(p['previewUploaded'] for p in result['pages'])
    assert case.calls[-1].endswith('/complete') and sum(url.endswith('/complete') for url in case.calls) == 1
    case.runner.reconstruct.assert_not_called()
    case.calls.clear()
    job['leaseId'] = 'retry-after-ack-loss'
    assert case.runner.run(job) == dict(result, leaseId=job['leaseId'])
    assert case.calls == [f"/ppt/internal/worker/jobs/{job['jobKey']}/complete"]


@pytest.fixture
def preview_delivery(tmp_path):
    from test_native_worker_phase2 import Config, Runner, backend, fixture_ir, spec
    job = spec(count=2)
    client, calls, uploads, _ = backend(tmp_path, job)
    config = Config(token='test-worker-secret', backend_url='http://backend.invalid',
                    work_root=tmp_path / 'jobs', render_backend='preview')

    def reconstruct(source, directory, job):
        ir = fixture_ir(directory / 'fresh')
        if directory.name == 'page-02':
            slide = json.loads(ir.read_text())
            slide['nodes'][0]['bbox'][0] = 75
            ir.write_text(json.dumps(slide))
        return ir

    with client:
        yield SimpleNamespace(job=job, root=config.work_root / job['jobKey'], client=client, calls=calls,
                              uploads=uploads, runner=Runner(config, client, reconstruct))


@pytest.mark.parametrize('damage', ['corrupt_png', 'swapped_png', 'pptx_digest', 'stub_truncated_png', 'stub_slide_count'])
def test_preview_compiler_handoff_aborts_before_any_put_or_complete(preview_delivery, monkeypatch, damage):
    from product.native_worker import runner as worker
    case = preview_delivery
    def tamper(irs, out):
        compiled = compiler_bridge.compile_slide_irs(irs, out)
        first, second = compiled['previews']
        assert first.read_bytes() != second.read_bytes()
        assert compiled['preview_sha256s'] == [office_host.digest(first), office_host.digest(second)]
        assert compiled['pptx_sha256'] == office_host.digest(compiled['pptx'])
        if damage.startswith('stub_'):
            del compiled['preview_sha256s'], compiled['pptx_sha256']
        if damage == 'corrupt_png':
            # Preserve PNG structure and valid checksums. Only full pixel decoding fails.
            original = second.read_bytes()
            with second.open('wb') as stream:
                stream.write(original[:original.index(b'IDAT') - 4])
                PngImagePlugin.putchunk(stream, b'IDAT', b'invalid compressed pixels')
                PngImagePlugin.putchunk(stream, b'IEND')
            with Image.open(second) as image:
                image.verify()
        elif damage == 'stub_truncated_png':
            second.write_bytes(second.read_bytes()[:-3])
        elif damage == 'swapped_png':
            second.write_bytes(first.read_bytes())
        elif damage == 'pptx_digest':
            with ZipFile(compiled['pptx'], 'a') as archive:
                archive.comment = b'different readable package'
        else:
            build_pptx(compiled['pptx'], (160, 90), [], {})
        return compiled
    requests = []
    case.client.event_hooks['request'].append(lambda req: requests.append((req.method, req.url.path)))
    monkeypatch.setattr(worker, 'compile_slide_irs', tamper)
    with pytest.raises((RuntimeError, ValueError), match='preview PNG|Compiler digests|slide count'):
        case.runner.run(case.job)
    assert requests and all(method != 'PUT' and not path.endswith('/complete') for method, path in requests)
    assert not case.uploads and not (case.root / 'result.json').exists()


@pytest.mark.parametrize('archived_lease', ['R3-original', 'R5-original'])
def test_partial_checkpoint_reuploads_original_page_one_after_mismatched_result(preview_delivery, archived_lease):
    case = preview_delivery
    job = case.job
    first, second = job['pages']
    completes = []
    def receive(request):
        if request.method == 'PUT' and request.url.path == second['uploadBundleUrl']:
            raise httpx.WriteError('bundle unavailable on page 2')
        if request.url.path.endswith('/complete'):
            completes.append(json.loads(request.content))
    case.client.event_hooks['request'].append(receive)
    delivered = case.runner.run(job)
    original_preview = case.uploads[first['uploadPreviewUrl']]
    # R3 and R5 serialized the same page rows for this opposite partial delivery.
    stale = dict(delivered, leaseId=archived_lease, pages=[
        dict(originalPage=1, regenerated=True, attemptStatus='FAILED', finalIncluded=False, outputPage=None,
             failureReason='bundle unavailable on page 1', previewUploaded=False, bundleUploaded=False),
        dict(originalPage=2, regenerated=True, attemptStatus='SUCCESS', finalIncluded=True, outputPage=1,
             failureReason=None, previewUploaded=True, bundleUploaded=True),
    ])
    (case.root / 'result.json').write_text(json.dumps(stale))
    case.calls.clear()
    case.uploads.clear()
    completes.clear()
    job['leaseId'] = 'recovery'
    recovered = case.runner.run(job)
    assert completes == [recovered]
    assert [(p['originalPage'], p['outputPage']) for p in recovered['pages'] if p['finalIncluded']] == [(1, 1)]
    assert set(case.uploads) == {first['uploadBundleUrl'], first['uploadPreviewUrl'], job['uploadOutputUrl']}
    assert case.uploads[first['uploadPreviewUrl']] == original_preview
    assert office_host.pptx_slide_count(io.BytesIO(case.uploads[job['uploadOutputUrl']])) == 1
    # The matching historical result can reuse this attested delivery on a new lease.
    (case.root / 'result.json').write_text(json.dumps(delivered))
    case.calls.clear()
    case.uploads.clear()
    completes.clear()
    job['leaseId'] = 'ack-only'
    assert case.runner.run(job) == dict(delivered, leaseId='ack-only')
    assert case.calls == [f"/ppt/internal/worker/jobs/{job['jobKey']}/complete"]
    assert completes == [dict(delivered, leaseId='ack-only')] and not case.uploads


def test_empty_delivery_needs_attestation_to_replay(preview_delivery):
    case = preview_delivery
    reconstruct = case.runner.reconstruct
    case.runner.reconstruct = Mock(side_effect=RuntimeError('temporary reconstruction failure'))
    result = case.runner.run(case.job)
    attestation = case.root / 'delivery-attestation.json'
    proof = json.loads(attestation.read_text())
    assert result['outputUploaded'] is proof['outputUploaded'] is False and proof['includedOriginalPages'] == []
    assert proof['pagesDigest'] == sha256(json.dumps(result['pages'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    case.calls.clear()
    case.runner.reconstruct = reconstruct
    assert case.runner.run(case.job) == result
    assert case.calls == [f"/ppt/internal/worker/jobs/{case.job['jobKey']}/complete"] and not case.uploads
    attestation.unlink()
    assert case.runner.run(case.job)['outputUploaded']
    assert len(case.uploads) == 5


@pytest.mark.parametrize('damage', ['unreadable_preview', 'wrong_slide_count'])
def test_preview_replay_checks_artifacts_even_when_their_digests_match(preview_delivery, damage):
    case = preview_delivery
    case.runner.run(case.job)
    attestation = case.root / 'delivery-attestation.json'
    proof = json.loads(attestation.read_text())
    if damage == 'unreadable_preview':
        second = case.root / 'delivered-previews/page-02.png'
        second.write_bytes(second.read_bytes()[:-3])
        proof['pageSha256s'][1] = office_host.digest(second)
    else:
        pptx = case.root / 'delivered.pptx'
        build_pptx(pptx, (160, 90), [], {})
        proof['pptxSha256'] = office_host.digest(pptx)
    attestation.write_text(json.dumps(proof))
    case.uploads.clear()
    case.calls.clear()
    result = case.runner.run(case.job)
    assert result['outputUploaded'] and len(case.uploads) == 5
    assert case.calls[-1].endswith('/complete') and sum(url.endswith('/complete') for url in case.calls) == 1
