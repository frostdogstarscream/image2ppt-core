"""Permanent architecture gates for the unified native engine."""
import ast
import io
import json
from pathlib import Path
import runpy
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]


def retired(module):
    return (module == 'reconstruction' or module.startswith('image2ppt_planner') or
            module.startswith(('product.runtime', 'product.recovery', 'product.parallel_', 'product.object_')) or
            module == 'product.pipeline')


def test_retired_sources_absent():
    for name in ('src/image2ppt', 'ppt-rebuild', 'services/planner',
                 'services/product/product/recovery', 'services/product/product/runtime',
                 'services/product/product/pipeline.py'):
        assert not (ROOT / name).exists(), name
    for pattern in ('object_*.py', 'parallel_*.py'):
        assert not list((ROOT / 'services/product/product').glob(pattern))


def test_every_product_and_script_import_is_current():
    failures = []
    for folder in ('services/product', 'scripts'):
        for path in (ROOT / folder).rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
            package = '.'.join(path.parent.relative_to(ROOT / 'services/product').parts) if folder == 'services/product' else ''
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ''
                    if node.level:
                        parent = package.split('.')
                        module = '.'.join(parent[:len(parent) - node.level + 1] + ([module] if module else []))
                    modules = [module] + [module + '.' + alias.name for alias in node.names]
                failures.extend(f'{path.relative_to(ROOT)}:{node.lineno}: {module}' for module in modules if retired(module))
    assert not failures, '\n'.join(failures)


def test_sync_manifest_has_no_missing_files():
    manifest = runpy.run_path(str(ROOT / 'scripts/sync_to_4090.py'))
    assert not [name for name in manifest['SYNC_FILES'] if not (ROOT / name).is_file()]


def test_no_dynamic_loads_from_retired_source_directories():
    for folder in ('services/product/product', 'scripts'):
        for path in (ROOT / folder).rglob('*.py'):
            source = path.read_text(encoding='utf-8-sig')
            for retired_path in ('ppt-rebuild', 'services/planner', 'src/image2ppt'):
                assert retired_path not in source, (path, retired_path)


def test_local_ocr_uses_internal_adapter_and_verified_cache(tmp_path, monkeypatch):
    from product import perception_io
    from product.adapters import ocr_engine
    from product.materialize import digest
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    models = {}
    for name in ('det.onnx', 'cls.onnx', 'rec.onnx'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        models[name] = {'path': str(path), 'sha256': digest(path)}
    manifest = tmp_path / 'models.json'
    manifest.write_text(json.dumps({'models': models}))
    source = tmp_path / 'source.png'
    Image.new('RGB', (40, 20)).save(source)
    calls = []
    monkeypatch.setattr(ocr_engine, 'detect', lambda path: calls.append(path) or [])
    snapshot = perception_io.snapshot(source, tmp_path / 'snapshot')
    first = perception_io.local_ocr(snapshot, tmp_path / 'cache', manifest)
    assert perception_io.local_ocr(snapshot, tmp_path / 'cache', manifest) == first
    assert len(calls) == 1 and first['source_sha256'] == digest(source)


@pytest.mark.parametrize('failure', [False, True])
def test_lama_internal_transport_preserves_durable_reservations(tmp_path, monkeypatch, failure):
    import numpy as np
    from product.adapters.lama_adapter import LamaClient
    from product.adapters.background_adapter import RecoveryBlocked
    from product.adapters import inpaint_transport
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    calls = []

    def request(source, mask, url, timeout):
        calls.append(url)
        if failure:
            raise TimeoutError('fixture')
        return source

    monkeypatch.setattr(inpaint_transport, 'remote_inpaint', request)
    client = LamaClient('http://localhost/inpaint', 'fixture-model', tmp_path / 'cache')
    source = np.full((12, 16, 3), 240, dtype=np.uint8)
    mask = np.ones((12, 16), dtype=bool)
    for _ in range(2):
        if failure:
            with pytest.raises(RecoveryBlocked):
                client(source, mask)
        else:
            assert np.array_equal(client(source, mask), source)
            assert client.receipt['model_binding'] == 'fixture-model'
    assert len(calls) == 1


@pytest.mark.parametrize('engine', [None, 'native_synthesis', 'opencode'])
def test_api_default_and_alias_dispatch_only_native(tmp_path, monkeypatch, engine):
    from product import app, job_dispatch
    from product.native_synthesis import pipeline
    monkeypatch.setattr(app, 'ROOT', tmp_path)
    application = app.create_app(tmp_path / 'jobs', 't' * 32, run_worker=False)
    data = io.BytesIO()
    Image.new('RGB', (32, 18)).save(data, format='PNG')
    with TestClient(application) as client:
        response = client.post('/api/v1/jobs', params={} if engine is None else {'orchestrator': engine},
            headers={'Authorization': 'Bearer ' + 't' * 32},
            files=[('files', ('page.png', data.getvalue(), 'image/png'))])
    assert response.status_code == 202, response.text
    job = tmp_path / 'jobs' / response.json()['id']
    request = json.loads((job / 'request.json').read_text(encoding='utf-8'))
    assert request['orchestrator'] == 'native_synthesis'
    calls = []
    monkeypatch.setattr(pipeline, 'reconstruct_deck_native', lambda sources, output: calls.append(sources) or {})
    assert job_dispatch.run(job)['status'] == 'REVIEW_REQUIRED'
    assert len(calls) == 1
    assert not [name for name in sys.modules if retired(name)]
