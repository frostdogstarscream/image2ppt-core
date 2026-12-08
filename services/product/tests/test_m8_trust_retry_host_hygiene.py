"""Offline regressions for review evidence, paid dispatch, rendering and pixel scale."""
import ast
from functools import wraps
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
from PIL import Image
import pytest

from product import model_gateway, office_host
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
from product.vlm_reservation import VlmReplayBlocked, cached_vlm_request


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
    def convert(*args, **kwargs):
        with fitz.open() as pdf:
            pdf.new_page(width=72, height=48)
            pdf.save(out / 'deck.pdf')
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
