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


@pytest.mark.parametrize('provider,prefix', [('openai', 'OPENAI'), ('dashscope', 'DASHSCOPE'),
    ('openrouter', 'OPENROUTER'), ('gemini_openai', 'GEMINI'), ('custom', 'CUSTOM_VLM')])
def test_audit_p0_provider_credentials_and_workspace(clean_config, monkeypatch, tmp_path, provider, prefix):
    from product.runtime import provider as runtime, runner
    from types import SimpleNamespace
    monkeypatch.setenv('MOMA_API_KEYS', 'moma-secret-one,moma-secret-two')
    monkeypatch.setenv(prefix + '_API_KEY', 'selected-provider-secret')
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', provider)
    monkeypatch.delenv('IMAGE2PPT_AGENT_API_KEY', raising=False)
    job = tmp_path / 'job'
    job.mkdir()
    (job / 'request.json').write_text(json.dumps({'agent_inference_provider': provider,
        'agent_model': 'model-test', 'agent_base_url': 'https://selected.example/v1'}))
    before = dict(os.environ)
    actor = runtime.planning_actor(job)
    assert actor.keys == ['selected-provider-secret']
    assert actor.base_url == 'https://selected.example/v1' and actor.model == 'model-test'
    assert dict(os.environ) == before
    monkeypatch.setattr(runtime, 'configure_model', lambda job: (provider,
        SimpleNamespace(base_url=actor.base_url, model=actor.model)))
    workspace = runner.prepare_workspace(job)
    config = json.loads((workspace / 'opencode.json').read_text(encoding='utf-8'))
    profile = config['providers'][runtime.provider_id(provider)]
    assert profile['env'] == [prefix + '_API_KEY', 'IMAGE2PPT_AGENT_API_KEY']
    assert 'MOMA_API_KEY' not in profile['env']
    assert profile['body'] == ({'enable_thinking': False} if provider == 'dashscope' else {})
    assert runtime.provider_id(provider) == 'image2ppt-' + provider.replace('_', '-')


def test_audit_p0_header_and_escaped_secret_redaction(clean_config, monkeypatch):
    from pydantic import SecretStr
    from product.runtime.provider import all_secret_env_values
    secret = 'header-secret-"quoted"-\\path'
    cfg = clean_config
    cfg.providers['openai'].headers = {'Authorization': secret}
    cfg.providers['openai'].api_keys = [SecretStr('key-secret-"quoted"-\\path')]
    monkeypatch.setenv('VISION_LLM_API_KEY', 'vision-private-secret')
    monkeypatch.setenv('OPENCODE_SERVER_PASSWORD', 'daemon-private-secret')
    monkeypatch.setenv('OPENAI_API_KEYS', 'pool-private-one;pool-private-two')
    with config_scope(cfg):
        assert cfg.redacted_dict()['providers']['openai']['headers'] == {'Authorization': secret_fingerprint(secret)}
        for value in [*cfg.all_raw_secrets(), 'vision-private-secret', 'daemon-private-secret', 'pool-private-two']:
            encoded = json.dumps({'message': value})
            assert json.dumps(value)[1:-1] not in redact_secrets(encoded)
            error = RuntimeError('x' * 195 + value)
            error.transport_detail = 'y' * 195 + value
            formatted = format_vlm_error(error)
            assert value[:5] not in formatted
        assert secret in all_secret_env_values()


@pytest.mark.parametrize('provider,prefix', [('moma', 'MOMA'), ('deepseek', 'DEEPSEEK'),
    ('opencode_go', 'OPENCODE_GO'), ('openai', 'OPENAI'), ('dashscope', 'DASHSCOPE'),
    ('openrouter', 'OPENROUTER'), ('gemini_openai', 'GEMINI'), ('custom', 'CUSTOM_VLM')])
def test_audit_p0_subprocess_pool_preserved(clean_config, provider, prefix):
    cfg = load_config(env={prefix + '_API_KEY': 'key-one', prefix + '_API_KEYS': 'key-two;key-three\nkey-one',
        'IMAGE2PPT_AGENT_PROVIDER': provider, 'IMAGE2PPT_AGENT_API_KEY': 'key-one'})
    assert cfg.providers[provider].raw_keys() == ['key-one', 'key-two', 'key-three']


@pytest.mark.parametrize('backend', ['preview_fallback', 'libreoffice'])
def test_audit_p0_soft_budget_allows_preview_config(monkeypatch, tmp_path, backend):
    from test_deck_harmonizer import _audit_deck
    from product.native_synthesis import pipeline
    source, _ = _audit_deck(monkeypatch, tmp_path, [['text']])
    render = pipeline._render_deck_with_provenance
    monkeypatch.setattr(pipeline, '_render_deck_with_provenance',
        lambda *args, **kwargs: (render(*args, **kwargs)[0], backend))
    result = pipeline.reconstruct_deck_native([source], tmp_path / 'out', canonical_16_9=None,
        config={'synthesis': {'run_vlm_review': False, 'max_office_renders': 2}})
    assert Path(result['pptx']).is_file() and result['final_render_backend'] == backend


@pytest.mark.parametrize('url', ['https://[::ffff:169.254.169.254]/v1', 'https://[fd00:0ec2::254]',
    'https://2852039166', 'https://0xa9fea9fe', 'https://0251.0376.0251.0376',
    'https://169.254.170.2', 'https://100.100.100.200', 'https://[fe80::1]',
    'https://0.0.0.0', 'https://224.0.0.1', 'https://host:99999', 'https://host:bad',
    'https://ho\nst/v1', 'https://host/\tpath'])
def test_audit_p1_url_bypasses_rejected(url):
    for allow_http in (False, True):
        with pytest.raises(ValueError):
            validate_provider_base_url(url, allow_http=allow_http)


def test_audit_p1_private_endpoints_require_opt_in(clean_config, monkeypatch):
    for url in ('https://127.0.0.1', 'https://10.0.0.1', 'https://[::ffff:127.0.0.1]'):
        with pytest.raises(ValueError):
            validate_provider_base_url(url)
        assert validate_provider_base_url(url, allow_http=True) == url
    from product import pipeline
    monkeypatch.setenv('PLANNER_API_KEY', 'local-private-key')
    monkeypatch.setenv('PLANNER_BASE_URL', 'http://127.0.0.1:8080/v1')
    clean_config.services.allow_http_custom_base_url = True
    with config_scope(clean_config):
        assert pipeline.settings().base_url == 'http://127.0.0.1:8080/v1'


def test_audit_p1_nullable_worker_preserves_defaults(clean_config, monkeypatch, tmp_path):
    from product.native_worker.runner import Runner
    from product.native_worker.config import Config
    from product.native_synthesis import pipeline
    clean_config.synthesis.use_matting = False
    clean_config.synthesis.run_vlm_review = False
    nullable = {key: None for key in ('visionProvider', 'visionBaseUrl', 'visionModel', 'reviewProvider',
        'reviewBaseUrl', 'reviewModel', 'visionTimeoutSec', 'thinkingEnabled', 'runVlmReview', 'useMatting',
        'fitSpacing', 'maxOfficeRenders', 'maxSvgCandidates', 'vlmConcurrency', 'layerdUrl')}
    spec = {'modelConfig': nullable, 'visionKeys': None, 'reviewKeys': None}
    cfg = Image2PPTConfig.from_worker_spec(spec, base=clean_config)
    assert cfg.models.review is None and not cfg.synthesis.use_matting
    monkeypatch.setattr(Image2PPTConfig, 'from_worker_spec', classmethod(lambda cls, spec: cfg))
    calls = []
    monkeypatch.setattr(pipeline, 'reconstruct_page_native', lambda *a, **kw:
        calls.append(kw) or {'ir_path': tmp_path / 'slide.json'})
    Runner(Config(token='test', work_root=tmp_path, render_backend='preview'))._reconstruct(tmp_path / 's.png', tmp_path, spec)
    assert calls[0]['use_matting'] is False


def test_audit_p1_config_object_and_services(clean_config, monkeypatch, tmp_path):
    from product import layout_evidence, object_stage, matting, tolerance_config
    from product.native_synthesis import pipeline
    cfg = clean_config
    cfg.services.pp_doclayout.url = 'http://layout.example:1234'
    cfg.services.pp_doclayout.enabled = False
    cfg.services.layerd.enabled = False
    cfg.services.rmbg_matting.model_dir = 'configured-model'
    cfg.services.rmbg_matting.python_bin = 'configured-python'
    cfg.services.rmbg_matting.pythonpath = 'configured-path'
    cfg.services.rmbg_matting.enabled = False
    tolerance = tmp_path / 'tolerance.json'
    tolerance.write_text(json.dumps({'profile': 'audit-custom'}))
    cfg.synthesis.fidelity_tolerance_path = str(tolerance)
    monkeypatch.setenv('IMAGE2PPT_MATTING_MODEL', 'ambient-model')
    monkeypatch.setenv('IMAGE2PPT_CONFIG', str(tmp_path / 'missing.json'))
    monkeypatch.setattr(pipeline, 'load_config', lambda *a: pytest.fail('Config object was reloaded'))
    def perception(*args, **kwargs):
        assert current_config() is cfg
        assert layout_evidence._config()['url'] == 'http://layout.example:1234'
        assert not layout_evidence.available()
        assert not matting.available()
        assert matting._config()['model'] == 'configured-model'
        assert matting._config()['python'] == 'configured-python'
        assert matting._config()['python_path'] == 'configured-path'
        assert tolerance_config.load_tolerance_config()['profile'] == 'audit-custom'
        with pytest.raises(RuntimeError, match='layerd_disabled'):
            object_stage.obtain_layers(tmp_path / 'source.png', tmp_path / 'layers')
        raise RuntimeError('verified services')
    monkeypatch.setattr(pipeline, '_prepare_page_perception', perception)
    with pytest.raises(RuntimeError, match='verified services'):
        pipeline.reconstruct_page_native(tmp_path / 'source.png', tmp_path, config=cfg)


def test_audit_p1_web_blank_reset_and_external_daemon(clean_config, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from product import app as app_module
    monkeypatch.setattr(app_module, 'ROOT', tmp_path)
    for key in ('OPENAI_API_KEY', 'OPENAI_API_KEYS', 'IMAGE2PPT_AGENT_API_KEY'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('IMAGE2PPT_OPENCODE_URL', 'http://localhost:4096')
    app = app_module.create_app(tmp_path / 'jobs', 't' * 32, run_worker=False)
    headers = {'Authorization': 'Bearer ' + 't' * 32}
    with TestClient(app) as client:
        assert client.post('/api/provider-key', headers=headers, json={'provider': 'openai',
            'key': 'web-private-key', 'base_url': 'https://old.example/v1', 'model': 'old-model'}).status_code == 200
        assert client.get('/api/health', headers=headers).json()['opencode_runtime_configured'] is False
        assert client.post('/api/provider-key', headers=headers, json={'provider': 'openai',
            'key': 'web-private-key', 'base_url': '', 'model': ''}).status_code == 200
        cfg = app.state.runtime_store.config()
        assert cfg.providers['openai'].base_url == 'https://api.openai.com/v1'
        assert cfg.providers['openai'].default_model == 'gpt-4.1'
        monkeypatch.setenv('OPENAI_API_KEY', 'daemon-private-key')
        assert client.get('/api/health', headers=headers).json()['opencode_runtime_configured'] is True


@pytest.mark.parametrize('independent', [False, True])
def test_audit_p1_pipeline_without_go_key(clean_config, monkeypatch, tmp_path, independent):
    from product import parallel_pipeline, parallel_config, parallel_provider, fonts
    from product.runtime import provider
    from product.recovery import product_pipeline
    monkeypatch.delenv('OPENCODE_GO_API_KEY', raising=False)
    monkeypatch.setenv('IMAGE2PPT_PARALLEL_CACHE', str(tmp_path / 'cache'))
    monkeypatch.setattr(parallel_config, 'configure', lambda: None)
    monkeypatch.setattr(provider, 'has_independent_vlm_reviewer', lambda job: independent)
    chosen = []
    monkeypatch.setattr(provider, 'review_actor', lambda *a: chosen.append('independent') or ('openai', 'review-model', object()))
    monkeypatch.setattr(product_pipeline, 'UnavailableReviewer', lambda: chosen.append('unavailable') or object())
    monkeypatch.setattr(parallel_provider, 'Reviewer', lambda *a: pytest.fail('Go reviewer constructed without key'))
    def stop(*args):
        raise RuntimeError('reviewer selected')
    monkeypatch.setattr(fonts, 'font_manifest', stop)
    job = tmp_path / 'job'
    job.mkdir()
    (job / 'request.json').write_text(json.dumps({'sources': [], 'agent_inference_provider': 'openai'}))
    with pytest.raises(RuntimeError, match='reviewer selected'):
        parallel_pipeline.run(job, provider=object())
    assert chosen == ['independent' if independent else 'unavailable']


def test_audit_service_urls_reach_transports(clean_config, monkeypatch, tmp_path):
    from product import object_stage, layout_evidence
    cfg = clean_config
    cfg.services.layerd.url = 'http://layerd.example:1234'
    cfg.services.pp_doclayout.url = 'http://layout.example:2345'
    monkeypatch.setenv('LAYERD_TOKEN_FILE', str(tmp_path / 'token'))
    def run(args, **kwargs):
        assert args[args.index('--url') + 1] == cfg.services.layerd.url
        raise RuntimeError('transport checked')
    monkeypatch.setattr(object_stage.subprocess, 'run', run)
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'status': 'checked'}
    def post(url, **kwargs):
        assert url == cfg.services.pp_doclayout.url + '/detect'
        return Response()
    monkeypatch.setattr(layout_evidence.httpx, 'post', post)
    with config_scope(cfg):
        with pytest.raises(RuntimeError, match='transport checked'):
            object_stage.obtain_layers(tmp_path / 'source.png', tmp_path / 'layers')
        assert layout_evidence._detect_http({'path': 'source.png'}, layout_evidence._config()) == {'status': 'checked'}


def test_audit_short_header_secret_does_not_corrupt_config(clean_config):
    clean_config.providers['openai'].headers = {'X-Token': '1'}
    report = clean_config.redacted_dict()
    assert report['providers']['openai']['headers']['X-Token'] == secret_fingerprint('1')
    assert report['synthesis']['max_svg_single_retries'] == 3


def test_audit_request_provider_does_not_inherit_other_model(clean_config, monkeypatch, tmp_path):
    from product.runtime.provider import planning_actor
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', 'moma')
    monkeypatch.setenv('IMAGE2PPT_AGENT_MODEL', 'moma-model')
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-private-key')
    (tmp_path / 'request.json').write_text(json.dumps({'agent_inference_provider': 'openai'}))
    actor = planning_actor(tmp_path)
    assert actor.model == 'gpt-4.1' and actor.keys == ['openai-private-key']


@pytest.mark.parametrize('provider,model,expected', [
    ('moma', 'qwen/qwen3.8-max', 'qwen/qwen3.8-max'),
    ('deepseek', 'deepseek-v4.1-flash', 'deepseek-flash'),
    ('opencode_go', 'hunyuan4-flash-free', 'hy4-flash-free')])
def test_round2_web_request_preserves_legacy_actor(clean_config, monkeypatch, tmp_path, provider, model, expected):
    from product.runtime import provider as runtime
    from product.parallel_provider import Planner
    # Legacy configure_model writes PLANNER variables; keep those writes local
    # to this test as well as restoring the ordinary monkeypatched values.
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    for name in ('MOMA_API_KEY', 'MOMA_API_KEYS', 'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2', 'IMAGE2PPT_AGENT_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', provider)
    monkeypatch.setenv('PLANNER_BASE_URL', 'https://moma.cmecloud.cn/v1')
    monkeypatch.setenv('PLANNER_API_KEY', 'legacy-key')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'deepseek-key')
    monkeypatch.setenv('OPENCODE_GO_API_KEY', 'go-key')
    base = 'https://moma.cmecloud.cn/v1' if provider == 'moma' else 'https://override.example/v1'
    request = {'agent_inference_provider': provider, 'agent_model': model, 'agent_base_url': base}
    (tmp_path / 'request.json').write_text(json.dumps(request))
    assert runtime._configured_spec('agent', tmp_path) is None
    assert runtime.inspect_agent_spec(tmp_path)[1::2] == (base, expected)
    actor = runtime.planning_actor(tmp_path)
    assert actor.model == expected
    if provider == 'moma':
        assert isinstance(actor, Planner) and actor.cfg.api_key == 'legacy-key'
        assert actor.cfg.base_url == base
    else:
        assert actor.base_url == base
        if provider == 'opencode_go':
            assert type(actor).__name__ == 'GoAgentPlanner'
    request['agent_base_url'] = 'https://169.254.169.254/v1'
    (tmp_path / 'request.json').write_text(json.dumps(request))
    with pytest.raises(ValueError):
        runtime.inspect_agent_spec(tmp_path)


@pytest.mark.parametrize('provider,body', [('deepseek', {'thinking': {'type': 'enabled'}}),
    ('opencode_go', {'thinking': {'type': 'enabled'}}), ('moma', {'enable_thinking': True}), ('openai', {})])
def test_round2_thinking_flag_respects_protocol(clean_config, monkeypatch, tmp_path, provider, body):
    from types import SimpleNamespace
    from product.runtime import provider as runtime, runner
    (tmp_path / 'request.json').write_text(json.dumps({'agent_thinking': True}))
    monkeypatch.setattr(runtime, 'configure_model', lambda job: (provider,
        SimpleNamespace(base_url='https://provider.example/v1', model='test-model')))
    workspace = runner.prepare_workspace(tmp_path)
    configured = json.loads((workspace / 'opencode.json').read_text(encoding='utf-8'))
    assert configured['providers'][runtime.provider_id(provider)]['body'] == body


@pytest.mark.parametrize('provider,prefix', [('openai', 'OPENAI'), ('gemini_openai', 'GEMINI'), ('custom', 'CUSTOM_VLM')])
def test_round2_parallel_pipeline_uses_configured_actor(clean_config, monkeypatch, tmp_path, provider, prefix):
    from product import parallel_pipeline, parallel_config, parallel_provider
    from product.runtime import provider as runtime
    monkeypatch.setenv(prefix + '_API_KEYS', 'new-key-one,new-key-two')
    monkeypatch.setenv(prefix + '_BASE_URL', 'https://provider.example/v1')
    monkeypatch.delenv('IMAGE2PPT_AGENT_API_KEY', raising=False)
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', provider)
    monkeypatch.setenv('IMAGE2PPT_PARALLEL_CACHE', str(tmp_path / 'cache'))
    monkeypatch.setattr(parallel_config, 'configure', lambda: None)
    monkeypatch.setattr(parallel_provider, 'Planner', lambda *a: pytest.fail('Legacy planner selected'))
    original = runtime.planning_actor
    def inspect(job):
        actor = original(job)
        assert actor.provider == provider and actor.thinking_mode == 'none'
        assert actor.keys == ['new-key-one', 'new-key-two']
        raise RuntimeError('correct actor selected')
    monkeypatch.setattr(runtime, 'planning_actor', inspect)
    job = tmp_path / 'job'
    job.mkdir()
    (job / 'request.json').write_text(json.dumps({'sources': [], 'agent_inference_provider': provider}))
    with pytest.raises(RuntimeError, match='correct actor selected'):
        parallel_pipeline.run(job)


def test_round2_worker_review_default_and_overrides(clean_config, monkeypatch, tmp_path):
    monkeypatch.delenv('IMAGE2PPT_RUN_VLM_REVIEW', raising=False)
    monkeypatch.delenv('IMAGE2PPT_CONFIG', raising=False)
    monkeypatch.delenv('IMAGE2PPT_ENV_FILE', raising=False)
    spec = {'modelConfig': {}, 'visionKeys': [{'apiKey': 'k'}], 'reviewKeys': []}
    assert load_config(env={}).synthesis.run_vlm_review is True
    assert Image2PPTConfig.from_worker_spec(spec).synthesis.run_vlm_review is False
    assert Image2PPTConfig.from_worker_spec(spec, base=clean_config).synthesis.run_vlm_review is True
    (tmp_path / 'configs').mkdir()
    local = tmp_path / 'configs/local.json'
    local.write_text(json.dumps({'synthesis': {'run_vlm_review': True}}))
    assert Image2PPTConfig.from_worker_spec(spec).synthesis.run_vlm_review is True
    for value, expected in [('true', True), ('false', False), ('1', True), ('0', False)]:
        monkeypatch.setenv('IMAGE2PPT_RUN_VLM_REVIEW', value)
        assert Image2PPTConfig.from_worker_spec(spec).synthesis.run_vlm_review is expected
    local.unlink()
    monkeypatch.setenv('IMAGE2PPT_RUN_VLM_REVIEW', 'true')
    assert Image2PPTConfig.from_worker_spec(spec).synthesis.run_vlm_review is True
    spec['modelConfig']['runVlmReview'] = False
    assert Image2PPTConfig.from_worker_spec(spec).synthesis.run_vlm_review is False
    monkeypatch.setenv('IMAGE2PPT_RUN_VLM_REVIEW', 'false')
    spec['modelConfig']['runVlmReview'] = True
    assert Image2PPTConfig.from_worker_spec(spec).synthesis.run_vlm_review is True


def test_round2_legacy_services_overlay_order(clean_config, tmp_path):
    (tmp_path / '.runtime').mkdir()
    (tmp_path / 'configs').mkdir()
    legacy = {'layerd': {'url': 'http://legacy:1'}, 'layout': {'url': 'http://legacy:2', 'python': 'legacy-python'},
        'lama': {'url': 'http://legacy:3'}, 'unlimited_svg': {'url': 'http://legacy:4'},
        'sam': {'url': 'http://legacy:5'}, 'ocr_manifest': 'legacy-ocr.json',
        'matting': {'model': 'legacy-model', 'python': 'matting-python', 'python_path': 'matting-path'}}
    (tmp_path / '.runtime/parallel-services.json').write_text(json.dumps(legacy))
    cfg = load_config(env={})
    for service, port in [('layerd', 1), ('pp_doclayout', 2), ('big_lama', 3), ('unlimited_svg', 4), ('sam', 5)]:
        assert getattr(cfg.services, service).url == f'http://legacy:{port}'
    assert cfg.services.ocr.manifest_path == 'legacy-ocr.json'
    assert cfg.services.rmbg_matting.model_dir == 'legacy-model'
    assert cfg.services.rmbg_matting.python_bin == 'matting-python'
    assert cfg.services.rmbg_matting.pythonpath == 'matting-path'
    assert load_config(env={}, load_local_file=False).services.layerd.url == 'http://127.0.0.1:18847'
    (tmp_path / 'configs/local.json').write_text(json.dumps({'services': {'layerd': {'url': 'http://local:1'}}}))
    assert load_config(env={}).services.layerd.url == 'http://local:1'
    assert load_config(env={'LAYERD_URL': 'http://env:1'}).services.layerd.url == 'http://env:1'
    assert load_config({'services': {'layerd': {'url': 'http://override:1'}}},
        env={'LAYERD_URL': 'http://env:1'}).services.layerd.url == 'http://override:1'


@pytest.mark.parametrize('scoped', [False, True])
def test_round2_cli_only_layout_avoids_default_http(clean_config, monkeypatch, tmp_path, scoped):
    import sys
    from contextlib import nullcontext
    from product import layout_evidence
    monkeypatch.setattr(layout_evidence, 'ROOT', tmp_path)
    worker = tmp_path / 'worker.py'
    worker.write_text('# fixture')
    monkeypatch.setattr(layout_evidence, 'WORKER', worker)
    monkeypatch.delenv('IMAGE2PPT_LAYOUT_URL', raising=False)
    monkeypatch.delenv('IMAGE2PPT_LAYOUT_PYTHON', raising=False)
    (tmp_path / '.runtime').mkdir()
    (tmp_path / '.runtime/parallel-services.json').write_text(json.dumps({'layout': {'python': sys.executable}}))
    calls = []
    monkeypatch.setattr(layout_evidence, '_detect_http', lambda *a: pytest.fail('Default HTTP URL used'))
    monkeypatch.setattr(layout_evidence, '_http_healthy', lambda *a: pytest.fail('Default HTTP URL probed'))
    monkeypatch.setattr(layout_evidence, '_detect_cli', lambda snap, *a:
        calls.append('cli') or {'source_sha256': snap['source_sha256']})
    context = config_scope(load_config(env={})) if scoped else nullcontext()
    with context:
        assert layout_evidence.available()
        assert layout_evidence._config()['python'] == sys.executable
        assert layout_evidence.detect({'path': 'source.png', 'source_sha256': 'source-hash'}, tmp_path / 'cache')
    assert calls == ['cli']
    clean_config.services.pp_doclayout.url = 'http://explicit-layout:1234'
    monkeypatch.setattr(layout_evidence, '_detect_http', lambda snap, cfg:
        calls.append(cfg['url']) or {'source_sha256': snap['source_sha256']})
    with config_scope(clean_config):
        layout_evidence.detect({'path': 'source.png', 'source_sha256': 'other-hash'}, tmp_path / 'other-cache')
    assert calls[-1] == 'http://explicit-layout:1234'
