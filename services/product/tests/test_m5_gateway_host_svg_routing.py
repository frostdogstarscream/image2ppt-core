"""M5 shared infrastructure and isolation regressions; all inference is mocked."""
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from unittest.mock import Mock
from urllib.parse import quote, quote_plus
from uuid import uuid4
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import httpx
import pytest
from PIL import Image

from product.model_gateway import ModelGateway
from product.native_worker.key_pool_adapter import KeyPool
from product.vlm_provider import vision_actor, OpenAICompatReviewer, configure_model
from product import office_host, svg_ooxml

ROOT = Path(__file__).parents[1] / 'product'


def test_parallel_credentials_usage_and_environment():
    before = dict(os.environ)
    barrier = Barrier(2)
    def request(index):
        secret = f'fixture-credential-{index}'
        def handle(request):
            barrier.wait(timeout=10)
            assert request.headers['Authorization'] == 'Bearer ' + secret
            return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}],
                                            'usage': {'total_tokens': 17}})
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            pool = KeyPool({'modelConfig': {'visionModel': 'fixture', 'visionBaseUrl': 'https://fixture.test/v1'},
                            'visionKeys': [{'apiKey': secret, 'keyId': index, 'fingerprint': 'fixture'}]}, client)
            with pool.scope():
                assert vision_actor()._post({})['content'] == '{}'
            assert pool.drain()[0]['tokens'] == 17
    with ThreadPoolExecutor(2) as executor:
        list(executor.map(request, (1, 2)))
    assert dict(os.environ) == before


@pytest.mark.parametrize('kind', ['gateway', 'pool', 'provider'])
def test_errors_never_echo_authorization(kind, monkeypatch):
    secret = 'fixture-credential-private'
    def fail(request):
        raise httpx.ConnectError('Bearer ' + secret)
    real_client = httpx.Client
    client = real_client(transport=httpx.MockTransport(fail))
    with client:
        with pytest.raises((RuntimeError, httpx.HTTPError)) as caught:
            if kind == 'gateway':
                ModelGateway().post(client, 'https://fixture.test', json={}, headers={'Authorization': 'Bearer ' + secret})
            elif kind == 'pool':
                pool = KeyPool({'modelConfig': {'visionModel': 'fixture', 'visionBaseUrl': 'https://fixture.test'},
                                'visionKeys': [{'apiKey': secret, 'keyId': 1, 'fingerprint': 'fixture'}]}, client)
                pool.post('vision', {})
            else:
                monkeypatch.setattr(httpx, 'Client', lambda **kw: real_client(transport=httpx.MockTransport(fail)))
                OpenAICompatReviewer(provider='fixture', base_url='https://fixture.test', api_keys=[secret],
                                     model='fixture', session='fixture')._post({})
        assert secret not in str(caught.value)
        assert secret not in getattr(caught.value, 'transport_detail', '')


def test_gateway_usage():
    gateway = ModelGateway()
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={'usage': {'total_tokens': 9}}))) as client:
        gateway.post(client, 'https://fixture.test', json={}, headers={})
    assert (gateway.calls, gateway.tokens) == (1, 9)


@pytest.mark.parametrize('mode', ['IMAGE2PPT_NODE_EXE', 'NODE_EXE', 'bundle', 'PATH'])
def test_node_discovery(tmp_path, monkeypatch, mode):
    for key in ('IMAGE2PPT_NODE_EXE', 'NODE_EXE', 'VISION_NODE', 'IMAGE2PPT_NODE'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(office_host, 'ROOT', tmp_path)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    executable = tmp_path / ('.runtime/bundle/node.exe' if mode == 'bundle' else 'node.exe')
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_bytes(b'fixture')
    monkeypatch.setattr(office_host.shutil, 'which', lambda name: str(executable) if mode == 'PATH' else None)
    if mode not in ('bundle', 'PATH'):
        monkeypatch.setenv(mode, str(executable))
    assert office_host.OfficeHost.compiler_runtime()[1] == executable.resolve()


@pytest.mark.parametrize('platform', ['nt', 'posix'])
def test_process_tree_cleanup(platform, monkeypatch):
    process = Mock(pid=123)
    process.poll.return_value = None
    run, killpg = Mock(), Mock()
    monkeypatch.setattr(office_host.subprocess, 'run', run)
    office_host._terminate_process_tree(process, platform=platform, killpg=killpg)
    if platform == 'nt':
        assert run.call_args.args[0] == ['taskkill', '/F', '/PID', '123', '/T']
    else:
        killpg.assert_called_once()
    process.kill.assert_called_once()
    process.wait.assert_called_once_with(timeout=15)


def svg_fixture(tmp_path):
    from product.experiment_svg import A, P, REL, OFF, CT
    deck, ir = tmp_path / 'deck.pptx', tmp_path / 'slideir.json'
    (tmp_path / 'asset.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    ir.write_text(json.dumps({'assets': [{'id': 'asset', 'path': 'asset.png'}],
                              'nodes': [{'id': 'graphic', 'type': 'image', 'asset_id': 'asset'}]}))
    with ZipFile(deck, 'w') as archive:
        archive.writestr('[Content_Types].xml', f'<Types xmlns="{CT}"/>')
        archive.writestr('ppt/presentation.xml', f'<p:presentation xmlns:p="{P}" xmlns:r="{OFF}">'
                         '<p:sldIdLst><p:sldId id="256" r:id="s1"/></p:sldIdLst></p:presentation>')
        archive.writestr('ppt/_rels/presentation.xml.rels', f'<Relationships xmlns="{REL}">'
                         f'<Relationship Id="s1" Type="{OFF}/slide" Target="slides/slide1.xml"/></Relationships>')
        archive.writestr('ppt/slides/slide1.xml', f'<p:sld xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{OFF}"><p:pic><p:cNvPr name="graphic"/><a:blip r:embed="rId1"/></p:pic></p:sld>')
        archive.writestr('ppt/slides/_rels/slide1.xml.rels', f'<Relationships xmlns="{REL}"><Relationship Id="rId1" Target="../media/fallback.png"/></Relationships>')
    return deck, ir


def test_svg_authority_idempotence_and_atomic_failure(tmp_path, monkeypatch):
    from product.native_synthesis.emit.compiler_bridge import attach_svg_blips_to_pptx
    from product.experiment_svg import attach_svg_blips_to_pptx as historical
    assert historical is attach_svg_blips_to_pptx is svg_ooxml.attach_svg_blips_to_pptx
    deck, ir = svg_fixture(tmp_path)
    original = deck.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(svg_ooxml.os, 'replace', Mock(side_effect=OSError('fixture failure')))
        with pytest.raises(OSError):
            historical(deck, [ir])
    assert deck.read_bytes() == original and not list(tmp_path.glob('*.tmp'))
    assert historical(deck, [ir]) == 1
    first = deck.read_bytes()
    assert historical(deck, [ir]) == 0
    assert deck.read_bytes() == first
    with ZipFile(deck) as archive:
        slide = ET.fromstring(archive.read('ppt/slides/slide1.xml'))
        assert sum(node.tag.endswith('svgBlip') for node in slide.iter()) == 1
        links = ET.fromstring(archive.read('ppt/slides/_rels/slide1.xml.rels'))
        assert len({link.get('Id') for link in links}) == len(links)
        types = ET.fromstring(archive.read('[Content_Types].xml'))
        assert sum(node.get('Extension') == 'svg' for node in types) == 1


def test_app_import_is_lazy():
    code = "import sys; import product.app; assert 'product.parallel_pipeline' not in sys.modules; assert 'product.pipeline' not in sys.modules; assert not any(n.startswith('product.object_') for n in sys.modules)"
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_dispatch_and_default_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from product import app, job_dispatch
    from product.native_synthesis import pipeline
    monkeypatch.setattr(app, 'ROOT', tmp_path)
    application = app.create_app(tmp_path / 'jobs', 't' * 32, run_worker=False)
    payload = io.BytesIO()
    Image.new('RGB', (16, 9)).save(payload, format='PNG')
    with TestClient(application) as client:
        for engine in ('opencode', 'native_synthesis'):
            response = client.post('/api/v1/jobs', params={'orchestrator': engine},
                headers={'Authorization': 'Bearer ' + 't' * 32}, files=[('files', ('page.png', payload.getvalue(), 'image/png'))])
            assert response.status_code == 202, response.text
            job = tmp_path / 'jobs' / response.json()['id']
            assert json.loads((job / 'request.json').read_text())['orchestrator'] == 'native_synthesis'
            if engine == 'native_synthesis':
                calls = []
                monkeypatch.setattr(pipeline, 'reconstruct_deck_native', lambda sources, output: calls.append(sources) or {})
                assert job_dispatch.run(job)['status'] == 'REVIEW_REQUIRED'
                assert len(calls) == 1


def test_active_module_boundaries():
    for package in ('native_synthesis', 'native_worker'):
        for path in (ROOT / package).rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    assert ast.unparse(node.func) not in ('sys.path.insert', 'sys.path.append', 'os.environ.update', 'os.environ.setdefault')
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                    assert ast.unparse(node.value) != 'os.environ'
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ''
                    assert not module.startswith(('product.object_', 'product.pipeline'))
                    if package == 'native_synthesis' and node.level == 3:
                        assert module != 'pipeline' and not module.startswith('object_')
    for path in ROOT.rglob('*.py'):
        assert 'F:/code/' not in path.read_text(encoding='utf-8-sig')


def test_native_import_has_no_legacy_dependencies():
    code = "import sys; import product.native_synthesis; import product.native_worker.runner; assert 'product.pipeline' not in sys.modules; assert not any(n.startswith('product.object_') for n in sys.modules)"
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_configure_model_does_not_mutate_environment(monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', 'moma')
    monkeypatch.setenv('MOMA_API_KEY', 'fixture-config-credential')
    before = dict(os.environ)
    provider, config = configure_model()
    assert provider == 'moma' and config.api_key == 'fixture-config-credential'
    assert dict(os.environ) == before


@pytest.mark.parametrize('provider', ['deepseek', 'opencode_go', 'openai', 'custom'])
def test_missing_provider_key_cannot_inherit_planner_credentials(provider, monkeypatch):
    from product import vlm_provider as runtime
    monkeypatch.setenv('PLANNER_API_KEY', 'fixture-unrelated-planner-credential')
    monkeypatch.setattr(runtime, 'inspect_agent_spec', lambda job: (provider, 'https://fixture.test', [], 'fixture'))
    before = dict(os.environ)
    with pytest.raises(RuntimeError):
        runtime.configure_model()
    assert dict(os.environ) == before


@pytest.mark.parametrize('kind', ['gateway', 'pool', 'provider'])
def test_invalid_url_redacts_scoped_key(kind, monkeypatch):
    from product import model_gateway
    secret = 'fixture-invalid-port-secret'
    base = 'https://fixture.test:' + secret
    client = httpx.Client(transport=httpx.MockTransport(lambda request: pytest.fail('Invalid URL dispatched')))
    with client, pytest.raises((RuntimeError, httpx.HTTPError)) as caught:
        if kind == 'gateway':
            model_gateway.gateway.request(base, json={}, headers={'Authorization': 'Bearer ' + secret}, client=client)
        elif kind == 'pool':
            KeyPool({'modelConfig': {'visionModel': 'x', 'visionBaseUrl': base}, 'visionKeys': [
                {'apiKey': secret, 'keyId': 1, 'fingerprint': 'fixture'}]}, client).post('vision', {})
        else:
            OpenAICompatReviewer(provider='fixture', base_url=base, api_keys=[secret], model='x', session='x')._post({})
    import traceback
    assert secret not in ''.join(traceback.format_exception(caught.value))


def test_http_logging_redacts_userinfo_query_and_scoped_secrets():
    import logging
    from product import model_gateway
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    loggers = [logging.getLogger(name) for name in ('httpx', 'httpcore', 'httpcore.connection')]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
    observed = []
    def handle(request):
        observed.append(str(request.url))
        for logger in loggers:
            logger.info('transport %s', 'fixture-scoped-secret https://u:fixture-password@host?api_key=fixture-query&token=fixture-token')
        return httpx.Response(401)
    try:
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            model_gateway.gateway.request('https://u:fixture-password@fixture.test/v1?access_token=fixture-access',
                json={}, headers={'Authorization': 'Bearer fixture-scoped-secret'}, client=client)
        model_gateway.install_log_filters()
        model_gateway.install_log_filters()
        for logger in loggers:
            assert sum(isinstance(f, model_gateway.TransportLogFilter) for f in logger.filters) == 1
        output = stream.getvalue()
        assert '***' in output
        for secret in ('fixture-password', 'fixture-query', 'fixture-token', 'fixture-scoped-secret', 'fixture-access'):
            assert secret not in output
        assert '@' not in observed[0]
    finally:
        for logger, level in zip(loggers, levels):
            logger.removeHandler(handler)
            logger.setLevel(level)


def test_client_construction_value_error_is_redacted(monkeypatch):
    from product import model_gateway
    monkeypatch.setattr(httpx, 'Client', Mock(side_effect=ValueError('Bearer fixture-constructor-secret')))
    with pytest.raises(httpx.TransportError) as caught:
        model_gateway.gateway.request('https://fixture.test', json={}, headers={'Authorization': 'Bearer fixture-constructor-secret'})
    assert 'fixture-constructor-secret' not in str(caught.value)
    assert caught.value.__context__ is None and caught.value.__cause__ is None


@pytest.mark.parametrize('namespace', ['httpx', 'httpcore'])
def test_dynamic_transport_logger_and_encoded_secrets(namespace, caplog, monkeypatch):
    from product import model_gateway
    previous_factory = logging.getLogRecordFactory()
    calls = []
    def prior_factory(*args, **kwargs):
        record = previous_factory(*args, **kwargs)
        record.prior_factory_marker = True
        calls.append(record.name)
        return record
    monkeypatch.setattr(logging, '_logRecordFactory', prior_factory)
    secret = 'fixture/encoded+ secret'
    variants = (secret, quote(secret, safe=''), quote(secret, safe='/'), quote_plus(secret))
    logger_name = namespace + '.late_' + uuid4().hex
    def handle(request):
        logger = logging.getLogger(logger_name)
        logger.warning('transport %s', ' '.join(variants))
        try:
            raise ValueError(' '.join(variants))
        except ValueError:
            logger.exception('https://fixture.test?api%5Fkey=unscoped%2Fquery&visible=keep')
        return httpx.Response(401)
    with caplog.at_level(logging.INFO), httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model_gateway.gateway.request('https://fixture.test/v1?api%5Fkey=' + quote(secret, safe=''),
            json={}, headers={'Authorization': 'Bearer ' + secret}, client=client)
    factory = logging.getLogRecordFactory()
    model_gateway.install_log_filters()
    model_gateway.install_log_filters()
    assert logging.getLogRecordFactory() is factory
    records = [record for record in caplog.records if record.name == logger_name]
    assert len(records) == 2 and logger_name in calls
    assert all(record.prior_factory_marker and record.args == () and record.exc_info is None for record in records)
    assert all(value not in caplog.text for value in (*variants, 'unscoped%2Fquery'))
    assert 'visible=keep' in caplog.text
    assert model_gateway._active_secrets.get() == ()


@pytest.mark.parametrize('key', ['key', 'api_key', 'apikey', 'token', 'access_token', 'secret', 'password', 'auth', 'api-key'])
def test_percent_encoded_query_keys_are_redacted(key):
    from product.model_gateway import redact_transport
    encoded_key = ''.join('%' + format(ord(char), '02X') for char in key.upper())
    assert redact_transport('https://fixture.test?' + encoded_key + '=unscoped%2Fsecret&visible=keep') == (
        'https://fixture.test?' + encoded_key + '=***&visible=keep')


@pytest.mark.parametrize('secret', ['probe/path+ space', '密钥/Ab+ 空格'])
@pytest.mark.parametrize('passes', [1, 2, 3])
@pytest.mark.parametrize('escape_case', ['lower', 'mixed'])
def test_multilevel_percent_secrets_in_transport_records(secret, passes, escape_case, caplog):
    from product.model_gateway import credential_scope
    encoded = secret
    for _ in range(passes):
        encoded = quote(encoded, safe='')
    escapes = iter(range(len(encoded)))
    encoded = re.sub(r'%(?:25){0,2}[0-9A-Fa-f]{2}',
                     lambda match: match[0].lower() if escape_case == 'lower' or next(escapes) % 2 else match[0].upper(), encoded)
    with caplog.at_level(logging.INFO), credential_scope({'Authorization': 'Bearer ' + secret}):
        for namespace in ('httpx', 'httpcore'):
            logger = logging.getLogger(namespace + '.late_' + uuid4().hex)
            logger.info('encoded credential %s', encoded)
            try:
                raise ValueError('encoded credential ' + encoded)
            except ValueError:
                logger.exception('transport failed')
        logging.getLogger('application.keep_credentials').info('unchanged=%s', encoded)
    transport = [record for record in caplog.records if record.name.startswith(('httpx.', 'httpcore.'))]
    assert len(transport) == 4
    for record in transport:
        output = logging.Formatter().format(record)
        assert encoded not in output and secret not in output and '***' in output
        assert record.args == () and record.exc_info is None
    application = next(record for record in caplog.records if record.name == 'application.keep_credentials')
    assert application.msg == 'unchanged=%s' and application.args == (encoded,)


@pytest.mark.parametrize('passes', [1, 2, 3])
def test_multilevel_secret_in_gateway_exception(passes):
    secret = 'probe/path+ space'
    encoded = secret
    for _ in range(passes):
        encoded = quote(encoded, safe='')
    encoded = encoded.lower()
    def handle(request):
        raise httpx.ConnectError('credential=' + encoded)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client, pytest.raises(httpx.TransportError) as caught:
        ModelGateway().request('https://fixture.test', json={}, headers={'Authorization': 'Bearer ' + secret}, client=client)
    assert str(caught.value) == 'credential=***'
    assert caught.value.__context__ is None and caught.value.__cause__ is None


@pytest.mark.parametrize('passes', [1, 2, 3])
def test_multilevel_query_names_and_secret_values(passes):
    from product.model_gateway import _decode_multi, credential_scope, redact_transport
    key = 'API%5FKEY'
    for _ in range(passes - 1):
        key = quote(key, safe='')
    assert redact_transport('https://fixture.test?' + key + '=unscoped&visible=keep') == (
        'https://fixture.test?' + key + '=***&visible=keep')
    secret = 'probe/value space'
    value = 'prefix-' + secret + '-suffix'
    for _ in range(passes):
        value = quote(value, safe='')
    with credential_scope({'Authorization': 'Bearer ' + secret}):
        assert redact_transport('https://fixture.test?credential=' + value + '&visible=keep') == (
            'https://fixture.test?credential=***&visible=keep')
    assert _decode_multi('API%2525255FKEY') == 'API%5FKEY'
    assert _decode_multi('API%255FKEY', 1) == 'API%5FKEY'


@pytest.mark.parametrize('secret', ['x', 'a+', '密钥'])
@pytest.mark.parametrize('passes', [1, 2, 3])
@pytest.mark.parametrize('escape_case', ['upper', 'lower', 'mixed'])
def test_short_encoded_secrets_have_no_length_exemption(secret, passes, escape_case):
    from product.model_gateway import credential_scope, redact_transport
    encoded = ''.join(f'%{byte:02X}' for byte in secret.encode('utf-8'))
    for _ in range(passes - 1):
        encoded = quote(encoded, safe='')
    if escape_case == 'lower':
        encoded = encoded.lower()
    elif escape_case == 'mixed':
        encoded = re.sub(r'%[0-9A-Fa-f]{2}',
                         lambda match: match[0].lower() if match.start() % 2 else match[0].upper(), encoded)
    with credential_scope({}, (secret,)):
        assert redact_transport(encoded) == '***'
        assert redact_transport('?credential=' + encoded) == '?credential=***'


@pytest.mark.parametrize('secret', ['x', 'a+', '密钥'])
def test_short_secret_in_decoded_query_scrubs_entire_value(secret):
    from product.model_gateway import credential_scope, redact_transport
    value = 'before-' + secret + '-after'
    for _ in range(3):
        value = quote(value, safe='')
    with credential_scope({}, (secret,)):
        assert redact_transport('?credential=' + value) == '?credential=***'


def test_short_basic_password_is_redacted_in_logs_and_exceptions(caplog):
    def handle(request):
        logging.getLogger('httpcore.late_' + uuid4().hex).warning('password=%s', '%61%2b')
        raise httpx.ConnectError('password=%61%2b')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client, pytest.raises(httpx.TransportError) as caught:
        ModelGateway().request('https://user:a%2B@fixture.test/v1', json={}, headers={}, client=client)
    assert 'password=***' in caplog.text and '%61%2b' not in caplog.text
    assert str(caught.value) == 'password=***'
    assert caught.value.__context__ is None and caught.value.__cause__ is None


@pytest.mark.parametrize('delimiter', ['?', '&'])
def test_delimiter_heavy_query_redaction_is_linear(delimiter):
    from time import perf_counter
    from product.model_gateway import credential_scope, redact_transport
    value = delimiter * 100000
    with credential_scope({'Authorization': 'Bearer fixture-timing-key'}):
        started = perf_counter()
        result = redact_transport(value)
        elapsed = perf_counter() - started
    assert result == value
    assert elapsed < .25, f'Redacting {delimiter!r} delimiters took {elapsed:.4f}s'


@pytest.mark.parametrize('kind', ['gateway', 'pool', 'provider', 'go'])
@pytest.mark.parametrize('error_type', [httpx.InvalidURL, httpx.ConnectError, ValueError])
def test_transport_errors_have_no_retained_exception_chain(kind, error_type, monkeypatch):
    from product import model_gateway, go_provider
    secret = 'fixture/raw+chain secret'
    encoded = quote(secret, safe='')
    def handle(request):
        raise error_type('raw ' + secret + ' encoded ' + encoded)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: real_client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(go_provider, '_profile', Mock(get=lambda: {
        'api_key': secret, 'model': 'fixture', 'base_url': 'https://opencode.ai/inference/go/openai/v1'}))
    with real_client(transport=httpx.MockTransport(handle)) as client, pytest.raises((RuntimeError, httpx.TransportError)) as caught:
        if kind == 'gateway':
            model_gateway.gateway.request('https://fixture.test', json={}, headers={'Authorization': 'Bearer ' + secret}, client=client)
        elif kind == 'pool':
            KeyPool({'modelConfig': {'visionModel': 'fixture', 'visionBaseUrl': 'https://fixture.test'},
                     'visionKeys': [{'apiKey': secret, 'keyId': 1, 'fingerprint': 'fixture'}]}, client).post('vision', {})
        elif kind == 'provider':
            OpenAICompatReviewer(provider='fixture', base_url='https://fixture.test', api_keys=[secret],
                                 model='fixture', session='fixture')._post({})
        else:
            contract = Mock(model_json_schema=lambda: {})
            go_provider.GoProvider('fixture').ask('', {}, [], contract)
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    detail = str(caught.value) + getattr(caught.value, 'transport_detail', '')
    assert secret not in detail and encoded not in detail


@pytest.mark.parametrize('explicit,client_auth', [('', ''), ('Bearer explicit-key', ''), ('Basic caller-token', ''), ('', 'Bearer client-key')])
def test_url_basic_auth_and_explicit_header_precedence(explicit, client_auth):
    token = base64.b64encode(b'user@name:pass/word:123').decode('ascii')
    observed = []
    def handle(request):
        observed.append(request)
        return httpx.Response(200, json={})
    with httpx.Client(transport=httpx.MockTransport(handle), headers={'Authorization': client_auth}) as client:
        headers = {'aUtHoRiZaTiOn': explicit} if explicit or not client_auth else {}
        ModelGateway().request('https://user%40name:pass%2Fword%3A123@fixture.test/v1///?visible=keep',
                               json={}, headers=headers, client=client)
    assert observed[0].headers['Authorization'] == (explicit or client_auth or 'Basic ' + token)
    assert str(observed[0].url) == 'https://fixture.test/v1/chat/completions?visible=keep'


@pytest.mark.parametrize('explicit', ['', 'Bearer explicit-key'])
def test_basic_password_and_token_are_redacted(explicit, caplog):
    token = base64.b64encode(b'user@name:pass/word:123').decode('ascii')
    secrets = ('pass/word:123', 'pass%2Fword%3A123', token)
    def handle(request):
        logging.getLogger('httpcore.late_' + uuid4().hex).warning('credentials %s', ' '.join(secrets))
        raise httpx.ConnectError('credentials ' + ' '.join(secrets))
    with httpx.Client(transport=httpx.MockTransport(handle)) as client, pytest.raises(httpx.TransportError) as caught:
        ModelGateway().request('https://user%40name:pass%2Fword%3A123@fixture.test/v1',
            json={}, headers={'Authorization': explicit}, client=client)
    assert all(secret not in caplog.text + str(caught.value) for secret in secrets)
    assert caught.value.__context__ is None and caught.value.__cause__ is None


def test_bridge_renderer_uses_current_resolver(tmp_path, monkeypatch):
    from product.native_synthesis.emit import compiler_bridge
    resolver = Mock(return_value='preview')
    monkeypatch.setattr(compiler_bridge, 'resolve_render_backend', resolver)
    package, ir = svg_fixture(tmp_path)
    preview = tmp_path / 'preview.png'
    Image.new('RGB', (16, 9)).save(preview)
    assert len(compiler_bridge.render_pptx_slides_once(package, [ir], tmp_path / 'render', [preview])) == 1
    resolver.assert_called_once()


def test_bridge_renderer_delegates_to_current_host_resolver(tmp_path, monkeypatch):
    from product.native_synthesis.emit import compiler_bridge
    resolver = Mock(return_value='preview')
    monkeypatch.setattr(office_host, 'resolve_render_backend', resolver)
    package, ir = svg_fixture(tmp_path)
    preview = tmp_path / 'preview.png'
    Image.new('RGB', (16, 9)).save(preview)
    assert len(compiler_bridge.render_pptx_slides_once(package, [ir], tmp_path / 'render', [preview])) == 1
    resolver.assert_called_once_with('auto', platform=os.name)
    resolver.reset_mock()
    assert compiler_bridge.resolve_render_backend('auto', platform='posix') == 'preview'
    resolver.assert_called_once_with('auto', platform='posix')


@pytest.mark.parametrize('with_ir', [True, False])
def test_svg_noop_validates_existing_media_without_writing(tmp_path, monkeypatch, with_ir):
    deck, ir = svg_fixture(tmp_path)
    assert svg_ooxml.attach_svg_blips_to_pptx(deck, [ir]) == 1
    valid_bytes = deck.read_bytes()
    modified = deck.stat().st_mtime_ns
    replace = Mock(side_effect=AssertionError('No-op must not replace the package'))
    monkeypatch.setattr(svg_ooxml.os, 'replace', replace)
    assert svg_ooxml.attach_svg_blips_to_pptx(deck, [ir] if with_ir else []) == 0
    assert deck.read_bytes() == valid_bytes and deck.stat().st_mtime_ns == modified
    with ZipFile(deck) as archive:
        entries = {name: archive.read(name) for name in archive.namelist() if not name.endswith('.svg')}
    with ZipFile(deck, 'w') as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    damaged_bytes = deck.read_bytes()
    with pytest.raises(ValueError, match='Missing SVG relationship target'):
        svg_ooxml.attach_svg_blips_to_pptx(deck, [ir] if with_ir else [])
    assert deck.read_bytes() == damaged_bytes
    replace.assert_not_called()


@pytest.mark.parametrize('with_ir', [True, False])
@pytest.mark.parametrize('damage', ['missing-relationship', 'missing-rels', 'missing-embed',
                                  'empty-embed', 'external', 'non-svg', 'wrong-type', 'outside-media'])
def test_svg_noop_resolves_every_embed_before_writing(tmp_path, monkeypatch, with_ir, damage):
    deck, ir = svg_fixture(tmp_path)
    assert svg_ooxml.attach_svg_blips_to_pptx(deck, [ir]) == 1
    with ZipFile(deck) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    rel_name = 'ppt/slides/_rels/slide1.xml.rels'
    relationships = ET.fromstring(entries[rel_name])
    relationship = next(link for link in relationships if link.get('Target', '').endswith('.svg'))
    if damage == 'missing-relationship':
        relationships.remove(relationship)
    elif damage == 'external':
        relationship.set('TargetMode', 'External')
    elif damage == 'non-svg':
        relationship.set('Target', '../media/other.png')
        entries['ppt/media/other.png'] = b'fixture'
    elif damage == 'wrong-type':
        relationship.set('Type', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink')
    elif damage == 'outside-media':
        relationship.set('Target', '../other.svg')
        entries['ppt/other.svg'] = b'<svg/>'
    entries[rel_name] = ET.tostring(relationships)
    if damage == 'missing-rels':
        entries.pop(rel_name)
    if damage in ('missing-embed', 'empty-embed'):
        slide = ET.fromstring(entries['ppt/slides/slide1.xml'])
        reference = next(node for node in slide.iter() if node.tag.endswith('}svgBlip'))
        embed = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed'
        reference.attrib.pop(embed)
        if damage == 'empty-embed':
            reference.set(embed, '')
        entries['ppt/slides/slide1.xml'] = ET.tostring(slide)
    with ZipFile(deck, 'w') as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    original, modified = deck.read_bytes(), deck.stat().st_mtime_ns
    replace = Mock(side_effect=AssertionError('Damaged package must not be replaced'))
    monkeypatch.setattr(svg_ooxml.os, 'replace', replace)
    with pytest.raises(ValueError, match='^Missing SVG relationship target$'):
        svg_ooxml.attach_svg_blips_to_pptx(deck, [ir] if with_ir else [])
    assert deck.read_bytes() == original and deck.stat().st_mtime_ns == modified
    replace.assert_not_called()


def test_svg_external_relationship_with_svg_id_is_preserved(tmp_path):
    deck, ir = svg_fixture(tmp_path)
    rel_name = 'ppt/slides/_rels/slide1.xml.rels'
    with ZipFile(deck) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    links = ET.fromstring(entries[rel_name])
    ET.SubElement(links, '{http://schemas.openxmlformats.org/package/2006/relationships}Relationship', {
        'Id': 'rIdSvg5', 'Type': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',
        'TargetMode': 'External', 'Target': 'https://fixture.test'})
    entries[rel_name] = ET.tostring(links)
    with ZipFile(deck, 'w') as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    assert svg_ooxml.attach_svg_blips_to_pptx(deck, [ir]) == 1
    assert svg_ooxml.attach_svg_blips_to_pptx(deck, [ir]) == 0
    with ZipFile(deck) as archive:
        links = ET.fromstring(archive.read(rel_name))
        link = next(link for link in links if link.get('Id') == 'rIdSvg5')
        assert link.get('TargetMode') == 'External' and link.get('Target') == 'https://fixture.test'


@pytest.mark.parametrize('route', ['compile', 'libreoffice'])
def test_host_timeout_removes_real_grandchild(tmp_path, monkeypatch, route):
    import psutil
    import time
    child = tmp_path / 'child.py'
    pidfile = tmp_path / 'grandchild.txt'
    child.write_text("import subprocess,sys,time\nfrom pathlib import Path\np=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)'])\nPath(sys.argv[1]).write_text(str(p.pid))\ntime.sleep(120)\n")
    real_popen = subprocess.Popen
    def popen(command, **options):
        if command[0] == 'taskkill':
            return real_popen(command, **options)
        process = real_popen([sys.executable, str(child), str(pidfile)], **options)
        wait = process.wait
        process.wait = lambda timeout=None: wait(timeout=min(timeout or 2, 2))
        return process
    monkeypatch.setattr(office_host.subprocess, 'Popen', popen)
    monkeypatch.setattr(office_host, 'compiler_runtime', lambda: (tmp_path, Path(sys.executable)))
    monkeypatch.setattr(office_host, '_release_compile_headroom', lambda: None)
    try:
        with pytest.raises(RuntimeError, match='compiler_timeout|libreoffice rendering failed'):
            if route == 'compile':
                office_host.compile_pages([], tmp_path / 'compile', [])
            else:
                monkeypatch.setattr(office_host.shutil, 'which', lambda name: sys.executable)
                package, ir = svg_fixture(tmp_path)
                office_host.render_pptx_slides_once(package, [ir], tmp_path / 'render',
                                                  backend_resolver=lambda _: 'libreoffice')
        assert pidfile.is_file(), 'The real grandchild must have started'
        pid = int(pidfile.read_text())
        deadline = time.monotonic() + 3
        try:
            grandchild = psutil.Process(pid)
            while grandchild.status() != psutil.STATUS_ZOMBIE:
                assert time.monotonic() < deadline, 'Grandchild survived process-tree termination'
                time.sleep(.05)
        except psutil.NoSuchProcess:
            pass  # The process may finish between PID lookup and the status query.
    finally:
        if pidfile.is_file():
            pid = int(pidfile.read_text())
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
