"""Configuration boundaries: precedence, isolation, secrets and worker handoff."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import pytest

from product.config import (Image2PPTConfig, config_scope, current_config, load_config,
    redact_secrets, resolve_role_spec, secret_fingerprint, validate_provider_base_url)
from product.config import loader
from product.runtime.provider import format_vlm_error, vision_actor, inspect_agent_spec


@pytest.fixture
def clean_config(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, 'ROOT', tmp_path)
    return load_config(env={}, load_local_file=False)


def test_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, 'ROOT', tmp_path)
    (tmp_path / 'configs').mkdir()
    def write(name, model):
        (tmp_path / name).write_text(json.dumps({'providers': {'moma': {'default_model': model}}}))
    write('configs/default.json', 'default')
    write('configs/local.json', 'local')
    assert load_config(env={}, load_local_file=False).providers['moma'].default_model == 'default'
    assert load_config(env={}).providers['moma'].default_model == 'local'
    (tmp_path / '.env').write_text('MOMA_MODEL=dotenv\n')
    assert load_config(env={}).providers['moma'].default_model == 'dotenv'
    assert load_config(env={'MOMA_MODEL': 'environment'}).providers['moma'].default_model == 'environment'
    override = {'providers': {'moma': {'default_model': 'override'}}}
    assert load_config(override, env={'MOMA_MODEL': 'env'}).providers['moma'].default_model == 'override'
    write('override.json', 'file')
    assert load_config(tmp_path / 'override.json', env={}).providers['moma'].default_model == 'file'


def test_redaction(clean_config, monkeypatch):
    from pydantic import SecretStr
    cfg = clean_config
    secret = 'test-private-credential-12345'
    cfg.providers['openai'].api_keys = [SecretStr(secret)]
    assert secret not in repr(cfg) and secret not in str(cfg)
    with config_scope(cfg):
        result = cfg.redacted_dict()
        assert result['providers']['openai']['api_keys'] == {'count': 1, 'fingerprints': [secret_fingerprint(secret)]}
        assert redact_secrets(secret + 'extra', [secret + 'extra']) == '[REDACTED]'
        assert secret not in format_vlm_error(RuntimeError(secret))
        assert secret not in format_vlm_error(RuntimeError('x' * 190 + secret))
    monkeypatch.setenv('GEMINI_API_KEY', secret)
    assert redact_secrets(secret) == '[REDACTED]'


@pytest.mark.parametrize('url', ['http://example.com/v1', 'https://169.254.169.254/v1',
    'https://[fd00:ec2::254]/v1', 'https://metadata.google.internal/v1',
    'https://user:pass@host/v1', 'https:///v1', 'https://host/v1?q=1', 'https://host/v1#fragment'])
def test_endpoint_rejected(url):
    with pytest.raises(ValueError):
        validate_provider_base_url(url)


def test_endpoint_allow_http():
    assert validate_provider_base_url(' https://host/v1/ ') == 'https://host/v1'
    assert validate_provider_base_url('http://localhost/v1', allow_http=True) == 'http://localhost/v1'
    for url in ('http://169.254.169.254', 'http://user:pass@host'):
        with pytest.raises(ValueError):
            validate_provider_base_url(url, allow_http=True)


def test_concurrent_roles(clean_config):
    from threading import Barrier
    cfg = load_config({'providers': {'openai': {'api_keys': ['openai-test-key']},
        'gemini_openai': {'api_keys': ['gemini-test-key']}}, 'models': {
        'blueprint': {'provider': 'openai'}, 'crop_review': {'provider': 'gemini_openai'}}}, env={})
    before = dict(os.environ)
    barrier = Barrier(2)
    def resolve(role):
        with config_scope(cfg):
            barrier.wait(timeout=5)
            actor = vision_actor(role=role)
            assert current_config() is cfg
            return actor.provider, actor.model
    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(resolve, role) for role in ('blueprint', 'crop_review')]
        assert [future.result() for future in futures] == [('openai', 'gpt-4.1'), ('gemini_openai', 'gemini-2.5-pro')]
    assert dict(os.environ) == before
    assert loader.active_config.get() is None


def test_worker_overlay_and_forwarding(clean_config, monkeypatch, tmp_path):
    from product.native_worker.runner import Runner
    from product.native_worker.config import Config
    from product.native_synthesis import pipeline
    spec = {'modelConfig': {'visionProvider': 'openai', 'visionModel': 'gpt-4.1',
        'visionBaseUrl': 'https://vision.example/v1', 'reviewProvider': 'gemini_openai',
        'reviewModel': 'gemini-2.5-pro', 'thinkingEnabled': False, 'visionTimeoutSec': 42,
        'runVlmReview': True, 'useMatting': False, 'fitSpacing': True, 'vlmConcurrency': 5,
        'maxOfficeRenders': 2, 'maxSvgCandidates': 6, 'maxSvgSingleRetries': 1,
        'svgSingleMaxTokens': 900, 'layerdUrl': 'http://localhost:1',
        'unlimitedSvgUrl': 'http://localhost:2', 'bigLamaUrl': 'http://localhost:3',
        'doclayoutUrl': 'http://localhost:4'}, 'visionKeys': [{'apiKey': 'vision-key'}],
        'reviewKeys': [{'apiKey': 'review-key'}]}
    cfg = Image2PPTConfig.from_worker_spec(spec, base=clean_config)
    assert resolve_role_spec(cfg, 'blueprint')[2:5] == (['vision-key'], 'gpt-4.1', 'none')
    assert resolve_role_spec(cfg, 'review')[2] == ['review-key']
    assert cfg.synthesis.fit_spacing and cfg.synthesis.max_office_renders == 2
    assert cfg.services.big_lama.url == 'http://localhost:3'
    captured = []
    def deck(*args, **kwargs):
        captured.append(kwargs['config'])
        return {'pages': [{'ir': str(tmp_path / 'slideir.json')}]}
    monkeypatch.setattr(pipeline, 'reconstruct_deck_native', deck)
    runner = Runner(Config(token='test', work_root=tmp_path, render_backend='preview'))
    runner._reconstruct(tmp_path / 'source.png', tmp_path, spec)
    assert captured[0].synthesis.svg_single_max_tokens == 900
    spec['modelConfig']['runVlmReview'] = False
    def page(*args, **kwargs):
        captured.append(kwargs['config'])
        return {'ir_path': str(tmp_path / 'slideir.json')}
    monkeypatch.setattr(pipeline, 'reconstruct_page_native', page)
    runner._reconstruct(tmp_path / 'source.png', tmp_path, spec)
    assert not captured[-1].synthesis.run_vlm_review


def test_disabled_services(clean_config, tmp_path, monkeypatch):
    from product.native_synthesis import pipeline, svg_vectorizer
    cfg = clean_config
    cfg.services.unlimited_svg.enabled = False
    cfg.services.big_lama.enabled = False
    monkeypatch.setattr(pipeline, '_probe_lama_endpoint', lambda *a: pytest.fail('Disabled service contacted'))
    with config_scope(cfg):
        assert pipeline._default_lama_client(tmp_path) is None
        assert svg_vectorizer.try_vectorize_assets(None, [], [], tmp_path) == {}


def test_scope_restores_after_failure(clean_config):
    with pytest.raises(RuntimeError), config_scope(clean_config):
        raise RuntimeError('test')
    assert loader.active_config.get() is None


def test_new_provider_environment(clean_config, monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', 'openai')
    monkeypatch.setenv('OPENAI_API_KEY', 'new-provider-key')
    assert inspect_agent_spec()[:3] == ('openai', 'https://api.openai.com/v1', ['new-provider-key'])


def test_pipeline_scope_and_configured_budgets(clean_config, tmp_path, monkeypatch):
    from product.native_synthesis import pipeline, svg_vectorizer
    cfg = clean_config
    cfg.services.ocr.manifest_path = str(tmp_path / 'ocr.json')
    Path(cfg.services.ocr.manifest_path).write_text('{}')
    def perception(*args, **kwargs):
        assert current_config().services.ocr.manifest_path == cfg.services.ocr.manifest_path
        assert pipeline._default_ocr_manifest() == cfg.services.ocr.manifest_path
        assert svg_vectorizer._max_svg_single_retries() == 3
        assert svg_vectorizer._single_svg_max_tokens() == 1536
        raise RuntimeError('stop before synthesis')
    monkeypatch.setattr(pipeline, '_prepare_page_perception', perception)
    with pytest.raises(RuntimeError, match='stop before synthesis'):
        pipeline.reconstruct_page_native(tmp_path / 'source.png', tmp_path, config=cfg)
    assert loader.active_config.get() is None


def test_file_provider_routing(clean_config, tmp_path):
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/local.json').write_text(json.dumps({'providers': {
        'openai': {'api_keys': ['file-key']}}, 'models': {'agent': {'provider': 'openai'}}}))
    assert inspect_agent_spec()[:3] == ('openai', 'https://api.openai.com/v1', ['file-key'])


def test_pool_precedes_config_and_redacts(clean_config):
    from product.native_worker.key_pool_adapter import KeyPool
    pool = KeyPool({'modelConfig': {'visionModel': 'pool-model', 'visionBaseUrl': 'https://pool.example/v1'},
                    'visionKeys': [{'apiKey': 'pool-secret', 'keyId': 1, 'fingerprint': 'test'}]})
    with config_scope(clean_config), pool.scope():
        assert vision_actor(role='blueprint').model == 'pool-model'
        assert redact_secrets('pool-secret') == '[REDACTED]'


def test_cli_doctor_redacts(clean_config, monkeypatch, capsys):
    from product.native_synthesis import cli
    import httpx
    monkeypatch.setenv('OPENAI_API_KEY', 'cli-private-secret')
    class Client:
        def __init__(self, **kwargs):
            assert kwargs['timeout'] == 1.5 and not kwargs['follow_redirects']
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, url):
            return httpx.Response(200)
    monkeypatch.setattr(cli.httpx, 'Client', Client)
    monkeypatch.setattr(cli, 'resolve_render_backend', lambda mode: 'preview')
    before = dict(os.environ)
    assert cli.main(['doctor', '--provider', 'openai', '--json']) == 0
    output = capsys.readouterr().out
    report = json.loads(output)
    assert 'cli-private-secret' not in output
    assert report['config']['providers']['openai']['api_keys']['fingerprints'] == [secret_fingerprint('cli-private-secret')]
    assert report['services']['layerd']['reachable'] is True
    assert dict(os.environ) == before


def test_cli_build_expansion_audit_and_overrides(clean_config, monkeypatch, tmp_path, capsys):
    from product.native_synthesis import cli
    from product import scorecard
    from PIL import Image
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    for name in ('b.jpg', 'a.png'):
        Image.new('RGB', (16, 9), 'white').save(inputs / name)
    (inputs / 'ignore.txt').write_text('ignore')
    output = tmp_path / 'output'
    observed = []
    def build(paths, directory, *, config):
        assert [path.name for path in paths] == ['a.png', 'b.jpg']
        assert config.models.blueprint.provider == 'custom'
        assert config.models.agent.model == 'test-model'
        assert not config.synthesis.use_matting and not config.synthesis.run_vlm_review
        assert config.synthesis.max_svg_candidates == 2 and config.models.vlm_concurrency == 1
        assert config.synthesis.max_office_renders == 1
        (directory / 'result.pptx').write_bytes(b'mock')
        return {'pptx': str(directory / 'result.pptx'), 'renders': [str(path) for path in paths],
                'note': 'build-private-secret'}
    def score(source, pptx, **kwargs):
        observed.append(kwargs['slide'])
        return {'status': 'PASS'}
    monkeypatch.setattr(cli, 'reconstruct_deck_native', build)
    monkeypatch.setattr(scorecard, 'score_page', score)
    before = dict(os.environ)
    assert cli.main(['build', '--input', str(inputs), '--output', str(output),
        '--provider', 'custom', '--base-url', 'https://gateway.example.com/v1',
        '--model', 'test-model', '--api-key', 'build-private-secret', '--no-vlm-review',
        '--no-matting', '--max-svg', '2', '--vlm-concurrency', '1', '--max-office-renders', '1', '--json']) == 0
    assert observed == [1, 2]
    assert 'build-private-secret' not in capsys.readouterr().out
    audit = (output / 'audit_summary.json').read_text(encoding='utf-8')
    assert 'build-private-secret' not in audit
    assert secret_fingerprint('build-private-secret') in audit
    assert dict(os.environ) == before


@pytest.mark.parametrize('provider', ['openai', 'custom'])
def test_web_runtime_configuration_is_private(clean_config, monkeypatch, tmp_path, provider):
    import io
    from fastapi.testclient import TestClient
    from PIL import Image
    from product import app as app_module
    monkeypatch.setattr(app_module, 'ROOT', tmp_path)
    root = tmp_path / 'jobs'
    app = app_module.create_app(root, 't' * 32, run_worker=False)
    headers = {'Authorization': 'Bearer ' + 't' * 32}
    before = dict(os.environ)
    with TestClient(app) as client:
        result = client.post('/api/provider-key', headers=headers, json={'provider': provider,
            'base_url': 'https://gateway.example.com/v1', 'model': 'gpt-4.1',
            'keys': ['web-private-secret-one', 'web-private-secret-two']})
        assert result.status_code == 200 and 'web-private-secret' not in result.text
        health = client.get('/api/health', headers=headers)
        assert health.json()['model_ready'] is True
        assert health.json()['agent_inference_provider'] == provider
        assert 'web-private-secret' not in health.text
        child_env = app.state.runtime_store.to_subprocess_env()
        prefix = 'OPENAI' if provider == 'openai' else 'CUSTOM_VLM'
        assert child_env[prefix + '_API_KEY'] == 'web-private-secret-one'
        assert child_env[prefix + '_API_KEYS'] == 'web-private-secret-one\nweb-private-secret-two'
        assert child_env[prefix + '_BASE_URL'] == 'https://gateway.example.com/v1'
        for url in ('http://169.254.169.254/latest', 'http://plain.example.com/v1',
                    'https://user:pass@host/v1', 'https://metadata.google.internal/v1'):
            response = client.post('/api/provider-key', headers=headers, json={
                'provider': provider, 'key': 'other-private-secret', 'base_url': url})
            assert response.status_code == 422
            assert response.json()['detail'] == '无效或不安全的 Base URL'
        image = io.BytesIO()
        Image.new('RGB', (16, 9), 'white').save(image, format='PNG')
        for route in ('/api/jobs', '/api/v1/jobs'):
            response = client.post(route, headers=headers,
                files=[('files', ('slide.png', image.getvalue(), 'image/png'))])
            assert response.status_code == 202
            request = json.loads((root / response.json()['id'] / 'request.json').read_text(encoding='utf-8'))
            assert request['agent_inference_provider'] == provider
            assert request['agent_model'] == 'gpt-4.1'
            assert request['agent_base_url'] == 'https://gateway.example.com/v1'
    assert dict(os.environ) == before
    assert all('web-private-secret' not in path.read_text(encoding='utf-8') for path in root.rglob('*.json'))


def test_web_stores_are_isolated(clean_config, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from product import app as app_module
    monkeypatch.setattr(app_module, 'ROOT', tmp_path)
    first = app_module.create_app(tmp_path / 'one', 't' * 32, run_worker=False)
    second = app_module.create_app(tmp_path / 'two', 't' * 32, run_worker=False)
    with TestClient(first) as client:
        response = client.post('/api/provider-key', headers={'Authorization': 'Bearer ' + 't' * 32},
            json={'provider': 'openai', 'keys': 'first-private-key,second-private-key\nthird-private-key',
                  'review_provider': 'gemini_openai', 'review_model': 'gemini-2.5-pro', 'review_key': 'review-private-key'})
        assert response.status_code == 200
    assert len(first.state.runtime_store.config().providers['openai'].api_keys) == 3
    assert 'first-private-key' not in second.state.runtime_store.config().all_raw_secrets()
    assert first.state.runtime_store.to_subprocess_env()['GEMINI_API_KEY'] == 'review-private-key'


def test_queue_passes_credentials_only_to_child(clean_config, monkeypatch, tmp_path):
    from product import app as app_module
    monkeypatch.setattr(app_module, 'ROOT', tmp_path)
    app = app_module.create_app(tmp_path / 'jobs', 't' * 32, run_worker=False)
    store = app.state.runtime_store
    store.configure('openai', ['queue-private-secret'], 'https://gateway.example.com/v1', 'gpt-4.1')
    queue = app.state.queue
    identifier = 'a' * 32
    job = queue.root / identifier
    job.mkdir()
    (job / 'request.json').write_text(json.dumps({'sources': ['01.png'],
        'agent_inference_provider': 'openai', 'agent_base_url': 'https://job.example.com/v1',
        'agent_model': 'job-model'}))
    with queue.connect() as db:
        db.execute('INSERT INTO jobs VALUES(?,?,?)', (identifier, 'QUEUED', 0))
    class StopAfterOne:
        calls = 0
        def wait(self, seconds):
            self.calls += 1
            return self.calls > 1
    class Process:
        def poll(self): return 0
    queue.stop_event = StopAfterOne()
    captured = []
    def popen(command, **kwargs):
        captured.append(kwargs['env'])
        return Process()
    monkeypatch.setattr(app_module.subprocess, 'Popen', popen)
    before = dict(os.environ)
    queue.loop()
    assert len(captured) == 1
    assert captured[0]['OPENAI_API_KEY'] == 'queue-private-secret'
    assert captured[0]['OPENAI_BASE_URL'] == 'https://job.example.com/v1'
    assert captured[0]['IMAGE2PPT_AGENT_MODEL'] == 'job-model'
    assert dict(os.environ) == before
