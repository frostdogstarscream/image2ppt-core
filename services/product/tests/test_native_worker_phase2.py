import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import httpx
import pytest
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_worker.bundle import pack_page_bundle, unpack_page_bundle
from product.native_worker.config import Config
from product.native_worker.key_pool_adapter import KeyPool
from product.native_worker.runner import Runner, atomic_json
from product.native_worker.service import NativeWorker, create_app
from product.native_synthesis.compiler_bridge import compile_slide_irs


def fixture_ir(directory):
    directory.mkdir(parents=True, exist_ok=True)
    assets = []
    for name, color in [('photo', 'red'), ('plate', 'white')]:
        path = directory / (name + '.png')
        Image.new('RGB', (160, 90), color).save(path)
        assets.append(dict(id=name, path=path.name, purpose='cleaned_background' if name == 'plate' else 'module',
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), contains_evidence_ids=[]))
    ir = dict(schema_version='0.1', canvas=dict(source_px=[160, 90], target_px=[160, 90]),
        source_image='photo.png', source_sha256=assets[0]['sha256'],
        background=dict(color='FFFFFF', asset_id='plate'), review_status='source_checked',
        review_notes=[], nodes=[dict(id='photo', type='image', asset_id='photo', bbox=[10, 10, 30, 30], z=1, evidence_ids=['visual'])],
        evidence=[dict(id='visual', kind='image', bbox=[10, 10, 30, 30])], assets=assets, groups=[], unresolved_evidence_ids=[])
    path = directory / 'slideir.json'
    atomic_json(path, ir)
    return path


def slide_count(path):
    with zipfile.ZipFile(path) as archive:
        return sum(bool(re.fullmatch(r'ppt/slides/slide\d+.xml', name)) for name in archive.namelist())


def test_svg_sidecar_bundle_roundtrip(tmp_path):
    original = fixture_ir(tmp_path / 'original')
    vector = original.parent / 'photo.svg'
    vector.write_text('<svg xmlns="http://www.w3.org/2000/svg"><circle r="8"/></svg>')
    bundle = tmp_path / 'bundle.zip'
    pack_page_bundle(original.parent, original, bundle)
    restored = unpack_page_bundle(bundle, tmp_path / 'restored')
    asset = json.loads(restored.read_text())['assets'][0]
    assert (restored.parent / asset['path']).with_suffix('.svg').read_bytes() == vector.read_bytes()


def test_bundle_roundtrip_and_zip_slip(tmp_path):
    original = fixture_ir(tmp_path / 'old')
    bundle = tmp_path / 'bundle.zip'
    pack_page_bundle(original.parent, original, bundle)
    restored = unpack_page_bundle(bundle, tmp_path / 'new')
    assert all((restored.parent / asset['path']).is_file() for asset in json.loads(restored.read_text())['assets'])
    compiled = compile_slide_irs([restored], tmp_path / 'compiled')
    assert slide_count(compiled['pptx']) == 1
    with zipfile.ZipFile(tmp_path / 'evil.zip', 'w') as archive:
        archive.writestr('../evil', 'x')
    with pytest.raises(ValueError, match='Unsafe'):
        unpack_page_bundle(tmp_path / 'evil.zip', tmp_path / 'unsafe')


def spec(version=1, count=2):
    key = f'100-v{version}'
    prefix = '/ppt/internal/worker/jobs/' + key
    return dict(jobKey=key, taskId=100, versionNo=version, canvasWidth=160, canvasHeight=90,
        modelConfig={}, visionKeys=[], reviewKeys=[], uploadOutputUrl=prefix + '/files/output',
        pages=[dict(originalPage=n, regenerate=version == 1 or n == 2, hasPreviousBundle=version > 1,
            sourceUrl=prefix + f'/files/source/{n}', previousBundleUrl=prefix + f'/files/bundle/{n}',
            uploadBundleUrl=prefix + f'/files/bundle/{n}', uploadPreviewUrl=prefix + f'/files/preview/{n}')
            for n in range(1, count + 1)])


def backend(tmp_path, job):
    original = fixture_ir(tmp_path / 'previous')
    pack_page_bundle(original.parent, original, tmp_path / 'previous.zip')
    source = (original.parent / 'photo.png').read_bytes()
    calls = []
    uploads = {}

    def handle(request):
        assert request.headers['Authorization'] == 'Bearer test-worker-secret'
        assert request.headers['X-Worker-Id'] == Config().worker_id
        calls.append(request.url.path)
        if request.method == 'GET':
            return httpx.Response(200, content=(tmp_path / 'previous.zip').read_bytes() if '/bundle/' in request.url.path else source)
        if request.method == 'PUT':
            uploads[request.url.path] = request.content
        data = {'job': job} if request.url.path.endswith('/claim') else {'ok': True}
        return httpx.Response(200, json={'code': 200, 'data': data})
    return httpx.Client(transport=httpx.MockTransport(handle)), calls, uploads, source


@pytest.mark.parametrize('failure', [False, True])
def test_selected_regeneration_and_fallback(tmp_path, failure):
    job = spec(2)
    client, calls, uploads, _ = backend(tmp_path, job)
    reconstructed = []

    def reconstruct(source, directory, job):
        reconstructed.append(directory.name)
        if failure:
            raise RuntimeError('test reconstruction failed')
        return fixture_ir(directory / 'fresh')

    runner = Runner(Config(token='test-worker-secret', work_root=tmp_path / 'jobs', render_backend='preview'), client, reconstruct)
    result = runner.run(job)
    assert reconstructed == ['page-02']
    assert [page['attemptStatus'] for page in result['pages']] == ['REUSED', 'FAILED' if failure else 'SUCCESS']
    assert all(page['finalIncluded'] for page in result['pages'])
    assert slide_count(next((tmp_path / 'jobs/100-v2').glob('deck-*/result.pptx'))) == 2


def test_checkpoint_resume(tmp_path):
    job = spec(1, 3)
    client, _, _, source = backend(tmp_path, job)
    root = tmp_path / 'jobs'
    page = root / '100-v1/page-01'
    ir = fixture_ir(page)
    pack_page_bundle(page, ir, page / 'bundle.zip')
    atomic_json(page / 'checkpoint-done.json', {'source_sha256': hashlib.sha256(source).hexdigest()})
    reconstructed = []

    def reconstruct(source, directory, job):
        reconstructed.append(directory.name)
        return fixture_ir(directory / 'fresh')

    Runner(Config(token='test-worker-secret', work_root=root, render_backend='preview'), client, reconstruct).run(job)
    assert reconstructed == ['page-02', 'page-03']
    assert slide_count(next((root / '100-v1').glob('deck-*/result.pptx'))) == 3


def test_key_failover_redaction(tmp_path, caplog):
    keys = [dict(keyId=n, fingerprint=str(n), apiKey=f'secret-key-{n}') for n in (1, 2, 3)]
    statuses = iter([429, 401, 200])

    def handle(request):
        status = next(statuses)
        return httpx.Response(status, json={'usage': {'total_tokens': 321}, 'choices': [{'message': {'content': '{}'}}]})

    pool = KeyPool(dict(visionKeys=keys, modelConfig=dict(visionBaseUrl='https://model.test/v1', visionModel='test')),
                   httpx.Client(transport=httpx.MockTransport(handle)))
    assert pool.post('vision', {})['usage']['total_tokens'] == 321
    metrics = pool.drain()
    assert [(item['calls'], item['successes'], item['failures'], item['rateLimited'], item['authFailed'], item['tokens'])
            for item in metrics] == [(1, 0, 1, 1, 0, 0), (1, 0, 1, 0, 1, 0), (1, 1, 0, 0, 0, 321)]
    assert pool.drain() == []
    assert all(key['apiKey'] not in json.dumps(metrics) + caplog.text for key in keys)


def test_pull_push_shared_runner(tmp_path):
    job = spec()
    client, calls, _, _ = backend(tmp_path, job)
    config = Config(token='test-worker-secret', work_root=tmp_path / 'jobs', render_backend='preview')
    runner = Runner(config, client, lambda source, directory, job: fixture_ir(directory / 'fresh'))
    worker = NativeWorker(config, runner)
    worker.backend('heartbeat', worker.health())
    worker.tick()
    worker.tick()
    assert worker.snapshot(job['jobKey'])['state'] == 'COMPLETE'
    assert any(path.endswith('/complete') for path in calls)
    api = TestClient(create_app(worker))
    assert api.get('/internal/v1/health').status_code == 401
    headers = {'Authorization': 'Bearer test-worker-secret'}
    assert api.post('/internal/v1/jobs', json=job, headers=headers).json()['state'] == 'COMPLETE'
    assert api.get('/internal/v1/jobs/' + job['jobKey'], headers=headers).json()['outputUploaded']
    pushed = spec(2)
    pushed['visionKeys'] = [dict(keyId=1, fingerprint='abc', apiKey='queue-secret-must-stay-encrypted')]
    assert api.post('/internal/v1/jobs', json=pushed, headers=headers).json()['state'] == 'QUEUED'
    assert b'queue-secret-must-stay-encrypted' not in worker.database.read_bytes()
    worker.tick()
    assert worker.snapshot(pushed['jobKey'])['state'] == 'COMPLETE'
    assert api.post('/internal/v1/jobs', json=pushed, headers=headers).json()['state'] == 'COMPLETE'


def test_libreoffice_config(monkeypatch):
    monkeypatch.delenv('IMAGE2PPT_WORKER_CONFIG', raising=False)
    monkeypatch.setenv('IMAGE2PPT_WORKER_TOKEN', 'test-worker-secret')
    monkeypatch.setenv('IMAGE2PPT_RENDER_BACKEND', 'libreoffice')
    assert Config.from_env().render_backend == 'libreoffice'


def test_empty_review_keys_skip_both_review_paths(tmp_path, monkeypatch):
    import numpy as np
    from product.runtime.provider import has_vision_model
    from product.native_synthesis import crop_review, one_shot_review
    from product.native_synthesis.contracts import NativeSlideBlueprint, FailingRegion

    job = spec()
    job['modelConfig']['runVlmReview'] = True
    job['visionKeys'] = [dict(keyId=1, fingerprint='abc', apiKey='vision-only-key')]
    measured = dict(blueprint=NativeSlideBlueprint(), shape_styles={}, text_nodes=[])
    source = tmp_path / 'source.png'
    Image.new('RGB', (400, 300), 'white').save(source)
    pixels = np.asarray(Image.open(source))

    def forbidden_actor(*args, **kwargs):
        raise AssertionError('Empty review pool must not construct an actor')

    monkeypatch.setattr(crop_review, 'vision_actor', forbidden_actor)
    monkeypatch.setattr(one_shot_review, 'vision_actor', forbidden_actor)
    with KeyPool(job).scope():
        assert has_vision_model()
        assert not has_vision_model(role='review')
        patch, receipt = one_shot_review.request_one_shot_patch(source, source, measured, tmp_path / 'one-shot')
        assert patch.verdict == 'PASS'
        assert receipt['status'] == 'SKIPPED_NO_VISION_MODEL'
        patch, receipt = crop_review.request_crop_refinement_patches(
            pixels, pixels, measured,
            [FailingRegion(region_id='region-1', bbox=[10, 10, 50, 50])], None, tmp_path / 'crop')
        assert patch.verdict == 'PASS'
        assert receipt['status'] == 'SKIPPED_NO_VISION_MODEL'
    assert measured['text_nodes'] == []
