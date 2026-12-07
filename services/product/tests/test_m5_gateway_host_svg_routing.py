"""M5 shared infrastructure and isolation regressions; all inference is mocked."""
import ast
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from unittest.mock import Mock
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import httpx
import pytest
from PIL import Image

from product.model_gateway import ModelGateway
from product.native_worker.key_pool_adapter import KeyPool
from product.runtime.provider import vision_actor, OpenAICompatReviewer, configure_model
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
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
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
            assert json.loads((job / 'request.json').read_text())['orchestrator'] == engine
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
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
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
    from product.runtime import provider as runtime
    monkeypatch.setenv('PLANNER_API_KEY', 'fixture-unrelated-planner-credential')
    monkeypatch.setattr(runtime, 'inspect_agent_spec', lambda job: (provider, 'https://fixture.test', [], 'fixture'))
    before = dict(os.environ)
    with pytest.raises(RuntimeError):
        runtime.configure_model()
    assert dict(os.environ) == before
