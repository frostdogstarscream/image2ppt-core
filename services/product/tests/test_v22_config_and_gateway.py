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
