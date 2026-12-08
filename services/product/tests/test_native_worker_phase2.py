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


def test_lease_handoff_refreshes_source_and_uploads(tmp_path):
    job = spec(count=1)
    client, calls, uploads, _ = backend(tmp_path, job)
    runner = Runner(Config(token='test-worker-secret', work_root=tmp_path/'jobs', render_backend='preview'),
                    client, lambda source, directory, spec: fixture_ir(directory/'fresh'))
    first = runner.run(job)
    job['leaseId'] = 'replacement'
    job['pages'][0]['sourceUrl'] += '-refreshed'
    job['uploadOutputUrl'] += '-refreshed'
    second = runner.run(job)
    assert first['specDigest'] != second['specDigest']
    assert any(url.endswith(job['pages'][0]['sourceUrl']) for url in calls)
    assert any(url.endswith(job['uploadOutputUrl']) for url in uploads)


def test_expired_lease_keeps_checkpoint_without_attempt(tmp_path):
    job = spec(count=1)
    job.update(leaseId='expired', leaseExpiresAt=1)
    client, calls, _, _ = backend(tmp_path, job)
    config = Config(token='test-worker-secret', work_root=tmp_path/'jobs', mode='push', render_backend='preview')
    worker = NativeWorker(config, Runner(config, client))
    worker.submit(job)
    checkpoint = config.work_root/job['jobKey']/'checkpoint'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text('retain')
    worker.tick()
    with worker.connect() as connection:
        assert connection.execute('SELECT attempt_count FROM jobs').fetchone()[0] == 0
    assert checkpoint.exists()
    assert not calls


def test_disabled_svg_sidecar_not_bundled_or_compiled(tmp_path):
    path = fixture_ir(tmp_path/'original')
    (path.parent/'photo.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>')
    ir = json.loads(path.read_text())
    ir['assets'][0]['is_svg_vector'] = False
    atomic_json(path, ir)
    bundle = tmp_path/'bundle.zip'
    pack_page_bundle(path.parent, path, bundle)
    with zipfile.ZipFile(bundle) as archive:
        assert not any(name.endswith('.svg') for name in archive.namelist())
    compiled = compile_slide_irs([path], tmp_path/'compiled')
    with zipfile.ZipFile(compiled['pptx']) as archive:
        assert not any(name.endswith('.svg') for name in archive.namelist())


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


@pytest.mark.parametrize('version,expected_pages', [(1, [1]), (2, [1, 2])])
def test_failed_bundle_upload_recompiles_remaining_or_restored_pages(tmp_path, monkeypatch, version, expected_pages):
    from product.native_worker import runner as worker
    job = spec(version)
    client, calls, uploads, _ = backend(tmp_path, job)
    config = Config(token='test-worker-secret', backend_url='http://backend.invalid',
                    work_root=tmp_path / 'jobs', render_backend='preview')
    def fail_second_bundle(request):
        if request.method == 'PUT' and request.url.path == job['pages'][1]['uploadBundleUrl']:
            raise httpx.WriteError('bundle upload failed')
    client.event_hooks['request'].append(fail_second_bundle)
    compiled = []
    def compile_pages(irs, out):
        compiled.append(list(irs))
        return compile_slide_irs(irs, out)
    monkeypatch.setattr(worker, 'compile_slide_irs', compile_pages)
    runner = Runner(config, client, lambda source, directory, _: fixture_ir(directory / 'fresh'))
    with client:
        result = runner.run(job)
        assert len(compiled) == 2 and len(compiled[0]) == 2 and len(compiled[1]) == len(expected_pages)
        if version == 2:
            assert compiled[1][-1].parent.name == 'reused'
        assert [(p['originalPage'], p['outputPage']) for p in result['pages'] if p['finalIncluded']] == list(
            zip(expected_pages, range(1, len(expected_pages) + 1)))
        failed = result['pages'][1]
        assert failed['attemptStatus'] == 'FAILED' and not failed['bundleUploaded']
        assert slide_count(io.BytesIO(uploads[job['uploadOutputUrl']])) == len(expected_pages)
        calls.clear()
        assert runner.run(job) == result
        assert calls == [f"/ppt/internal/worker/jobs/{job['jobKey']}/complete"]


def test_checkpoint_resume(tmp_path):
    job = spec(1, 3)
    client, _, _, source = backend(tmp_path, job)
    root = tmp_path / 'jobs'
    page = root / '100-v1/page-01'
    ir = fixture_ir(page)
    pack_page_bundle(page, ir, page / 'bundle.zip')
    execution_spec = dict(job, configuredRenderBackend='preview')
    spec_digest = hashlib.sha256(json.dumps(execution_spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    atomic_json(page / 'checkpoint-done.json', {'source_sha256': hashlib.sha256(source).hexdigest(), 'specDigest': spec_digest})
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
    from product.vlm_provider import has_vision_model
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
        assert patch.verdict == 'SKIPPED'
        assert receipt['status'] == 'SKIPPED_NO_VISION_MODEL'
        patch, receipt = crop_review.request_crop_refinement_patches(
            pixels, pixels, measured,
            [FailingRegion(region_id='region-1', bbox=[10, 10, 50, 50])], None, tmp_path / 'crop')
        assert patch.verdict == 'SKIPPED'
        assert receipt['status'] == 'SKIPPED_NO_VISION_MODEL'
    assert measured['text_nodes'] == []


def test_queue_refresh_fencing_poison_cleanup(tmp_path, monkeypatch):
    import threading
    from product.native_worker import service
    clock = [100.0]
    monkeypatch.setattr(service.time, 'time', lambda: clock[0])
    config = Config(token='secret', work_root=tmp_path, mode='push')
    entered, release = threading.Event(), threading.Event()
    class FailingRunner:
        def run(self, job):
            root = tmp_path / job['jobKey']; root.mkdir(exist_ok=True)
            (root / 'temporary').write_text('data')
            entered.set()
            release.wait(3)
            raise ValueError('poison')
    worker = NativeWorker(config, FailingRunner())
    reports = []
    monkeypatch.setattr(worker, 'backend', lambda suffix, body: reports.append((suffix,body)) or {})
    job = dict(spec(), leaseId='old', leaseExpiresAt=150, maxAttempts=2)
    worker.submit(job)
    thread = threading.Thread(target=worker.tick); thread.start()
    assert entered.wait(2)
    replacement = dict(job, leaseId='new', leaseExpiresAt=500)
    worker.submit(replacement)
    assert worker.lease_valid(job['jobKey'],'old')
    clock[0] = 151
    worker.submit(replacement)
    assert not worker.lease_valid(job['jobKey'],'old')
    release.set(); thread.join(5)
    assert worker.snapshot(job['jobKey'])['state'] == 'QUEUED'
    worker.tick()
    assert worker.snapshot(job['jobKey'])['state'] == 'QUEUED'
    worker.tick()  # Backoff prevents an immediate retry.
    assert worker.snapshot(job['jobKey'])['state'] == 'QUEUED'
    clock[0] += 10
    worker.tick()
    assert worker.snapshot(job['jobKey'])['state'] == 'FAILED'
    assert reports[-1][0].endswith('/fail') and reports[-1][1]['leaseId'] == 'new'
    assert not (tmp_path / job['jobKey']).exists()
    worker.submit(replacement)
    assert worker.snapshot(job['jobKey'])['state'] == 'FAILED'


def test_refresh_queued_spec_and_no_head_blocking(tmp_path,monkeypatch):
    config = Config(token='secret',work_root=tmp_path,mode='push')
    seen = []
    class FakeRunner:
        def run(self, job):
            seen.append(job)
            if job['taskId'] == 100:
                raise ValueError('poison')
            return {'outputUploaded':True}
    worker = NativeWorker(config,FakeRunner())
    job = dict(spec(),leaseId='a')
    worker.submit(job)
    refreshed = dict(job,pages=[dict(job['pages'][0],sourceUrl='/fresh')])
    worker.submit(refreshed)
    worker.tick()
    assert seen[0]['pages'][0]['sourceUrl'] == '/fresh'
    next_job = dict(spec(),taskId=101,jobKey='101-v1',leaseId='b')
    worker.submit(next_job); worker.tick()
    assert worker.snapshot('101-v1')['state'] == 'COMPLETE'
    assert worker.snapshot('100-v1')['state'] == 'QUEUED'


def test_runner_origin_atomic_and_thread_clients(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from product.native_worker.runner import atomic_bytes
    runner = Runner(Config(token='secret',backend_url='https://trusted.test/api',work_root=tmp_path))
    runner.base = 'https://trusted.test/api'
    for url in ('http://trusted.test/file','https://evil.test/file','//evil.test/file'):
        with pytest.raises(ValueError):
            runner.request('GET',url)
    with pytest.raises(ValueError):
        runner.run(dict(spec(),backendBaseUrl='https://evil.test'))
    def write(index):
        atomic_json(tmp_path / 'same.json', {'index':index,'data':'x'*10000})
        atomic_bytes(tmp_path / 'source-image',bytes([index])*10000)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write,range(32)))
    assert len(json.loads((tmp_path / 'same.json').read_text())['data']) == 10000
    assert len(set((tmp_path / 'source-image').read_bytes())) == 1
    import threading
    clients = []
    def get_client():
        clients.append(runner.client)
    threads = [threading.Thread(target=get_client) for _ in range(2)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert clients[0] is not clients[1]
    assert all(client._trust_env is False for client in clients)
    for client in clients: client.close()


def test_failed_reuse_reports_failure(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda request:httpx.Response(404)))
    runner = Runner(Config(token='secret',work_root=tmp_path),client)
    with pytest.raises(RuntimeError,match='reused page'):
        runner.run(spec(2))
    assert not (tmp_path / '100-v2/result.json').exists()


def test_callbacks_fenced_and_metrics_drained_after_send(tmp_path,monkeypatch):
    job = dict(spec(1,1),leaseId='lease-123')
    client, _, _, _ = backend(tmp_path,job)
    runner = Runner(Config(token='test-worker-secret',work_root=tmp_path/'jobs',render_backend='preview'),client,
                    lambda source,directory,job:fixture_ir(directory/'fresh'))
    calls = []
    original = runner.request
    def request(method,url,**kwargs):
        if url.endswith(('/progress','/complete')):
            assert kwargs['json']['leaseId'] == 'lease-123'
            calls.append('send')
        return original(method,url,**kwargs)
    monkeypatch.setattr(runner,'request',request)
    original_drain = KeyPool.drain
    def drain(pool):
        calls.append('drain'); return original_drain(pool)
    monkeypatch.setattr(KeyPool,'drain',drain)
    runner.run(job)
    assert calls == ['send','drain','send','drain']
    runner.lease_valid = lambda key,lease:False
    with pytest.raises(RuntimeError,match='lease'):
        original('POST','/complete',json={})


def test_libreoffice_export_and_backend_resolution(tmp_path,monkeypatch):
    from product.native_synthesis import compiler_bridge as bridge
    from product.native_worker.key_pool_adapter import render_preference
    import fitz
    monkeypatch.setattr(bridge.shutil,'which',lambda name:'/usr/bin/soffice' if name=='soffice' else None)
    assert bridge.resolve_render_backend('libreoffice') == 'libreoffice'
    assert bridge.resolve_render_backend('preview') == 'preview'
    from test_scorecard import build_pptx
    build_pptx(tmp_path / 'deck.pptx', (160, 90), [], {})
    commands = []
    def run(command,**kwargs):
        commands.append(command)
        output = Path(command[command.index('--outdir')+1])
        with fitz.open() as document:
            document.new_page(width=160,height=90)
            document.save(output/'deck.pdf')
    monkeypatch.setattr('product.office_host.run_process_tree', run)
    token = render_preference.set('libreoffice')
    try:
        paths = bridge.render_pptx_slides_once(tmp_path/'deck.pptx',[tmp_path/'ir.json'],tmp_path/'render')
    finally:
        render_preference.reset(token)
    assert len(paths)==1 and Image.open(paths[0]).size == (320,180)
    assert '--headless' in commands[0] and '--convert-to' in commands[0]
    # Replace only the module's os binding, so pathlib retains the real platform.
    from types import SimpleNamespace
    monkeypatch.setattr(bridge,'os',SimpleNamespace(name='posix'))
    assert bridge.resolve_render_backend() == 'libreoffice'
    monkeypatch.setattr(bridge.shutil,'which',lambda name:None)
    assert bridge.resolve_render_backend() == 'preview'
    monkeypatch.setattr(bridge,'os',SimpleNamespace(name='nt'))
    assert bridge.resolve_render_backend() == 'office_com'


def test_keypool_backoff_content_finish_and_reviewer(monkeypatch):
    from product.native_worker import key_pool_adapter
    from product.vlm_provider import has_independent_vlm_reviewer
    sleeps = []
    monkeypatch.setattr(key_pool_adapter.time,'sleep',sleeps.append)
    statuses = iter([429,503,200])
    def handle(request):
        return httpx.Response(next(statuses),json={'choices':[{'finish_reason':'stop','message':{'content':['hello',{'text':' world'}]}}]})
    job = dict(reviewKeys=[dict(keyId=1,fingerprint='1',apiKey='secret')],modelConfig=dict(
        reviewBaseUrl='https://model.test/v1',reviewModel='review',visionModel='vision'))
    pool = KeyPool(job,httpx.Client(transport=httpx.MockTransport(handle)))
    with pool.scope(): assert has_independent_vlm_reviewer()
    assert pool.actor('review')._post({})['content'] == 'hello world'
    assert sleeps == [0.5,1.0]
    pool.client = httpx.Client(transport=httpx.MockTransport(lambda request:httpx.Response(200,json={
        'choices':[{'finish_reason':'length','message':{'content':'partial'}}]})))
    with pytest.raises(RuntimeError,match='incomplete'):
        pool.actor('review')._post({})
    with KeyPool({}).scope(): assert not has_independent_vlm_reviewer()


def test_provider_backoff_ssl_and_mixed_content(monkeypatch):
    from product import vlm_provider as provider
    sleeps, options = [], []
    monkeypatch.setattr(provider.time,'sleep',sleeps.append)
    statuses = iter([429,503,200])
    real = httpx.Client
    def handle(request):
        return httpx.Response(next(statuses),json={'choices':[{'finish_reason':'stop','message':{'content':['a',{'text':'b'}]}}]})
    def client(**kwargs):
        options.append(kwargs)
        return real(transport=httpx.MockTransport(handle),**kwargs)
    monkeypatch.setattr(provider.httpx,'Client',client)
    actor = provider.OpenAICompatReviewer(provider='moma',base_url='https://model.test',api_keys=['secret'],model='m',session='test')
    assert actor._post({})['content'] == 'ab'
    assert sleeps == [15,30]
    assert all(option['verify'].verify_mode != 0 and option['trust_env'] is False for option in options)


def test_failure_callback_retry_is_durable(tmp_path,monkeypatch):
    class FailingRunner:
        def run(self,job): raise ValueError('fail')
    worker = NativeWorker(Config(token='secret',work_root=tmp_path,mode='push'),FailingRunner())
    job = dict(spec(),leaseId='lease',maxAttempts=1)
    worker.submit(job)
    def unavailable(*args): raise httpx.ConnectError('offline')
    monkeypatch.setattr(worker,'backend',unavailable)
    worker.tick()
    assert worker.snapshot(job['jobKey'])['failureReportPending']
    reports = []
    monkeypatch.setattr(worker,'backend',lambda suffix,body:reports.append(body))
    worker.tick()
    assert reports[0]['leaseId'] == 'lease'
    assert 'failureReportPending' not in worker.snapshot(job['jobKey'])


def test_explicit_renderer_failure_is_not_preview_success(tmp_path,monkeypatch):
    from product.native_synthesis import compiler_bridge as bridge
    from product.native_worker.key_pool_adapter import render_preference
    monkeypatch.setattr(bridge.shutil,'which',lambda name:None)
    token = render_preference.set('libreoffice')
    try:
        with pytest.raises(RuntimeError,match='libreoffice rendering failed'):
            bridge.render_pptx_slides_once(tmp_path/'deck.pptx',[],tmp_path/'render')
    finally:
        render_preference.reset(token)
    assert (tmp_path/'render/office-error.json').is_file()


def test_runner_routes_libreoffice(tmp_path,monkeypatch):
    from product.native_worker import runner as module
    from product.native_worker.key_pool_adapter import render_preference
    job = dict(spec(1,1),leaseId='lease')
    client, _, _, _ = backend(tmp_path,job)
    renders = []
    def render(pptx,irs,directory,previews):
        renders.append(render_preference.get())
        directory.mkdir()
        paths = []
        for index, preview in enumerate(previews, 1):
            path = directory / f'page-{index:02d}-before.png'
            path.write_bytes(Path(preview).read_bytes())
            paths.append(path)
        atomic_json(directory / 'render-receipt.json', dict(status='PASS_LIBREOFFICE', backend='libreoffice',
                    pptx_sha256=hashlib.sha256(Path(pptx).read_bytes()).hexdigest(), slide_count=len(paths),
                    page_sha256s=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]))
        return paths
    monkeypatch.setattr(module,'render_pptx_slides_once',render)
    runner = Runner(Config(token='test-worker-secret',work_root=tmp_path/'jobs',render_backend='libreoffice'),client,
                    lambda source,directory,job:fixture_ir(directory/'fresh'))
    result = runner.run(job)
    assert renders == ['libreoffice']
    assert result['renderBackend'] == 'libreoffice'
