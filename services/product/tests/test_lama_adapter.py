"""Input adapters only. Mock transport does not establish service acceptance."""
import json
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.adapters.lama_adapter import LamaClient
from product.adapters import inpaint_transport as text_mask
from product.adapters.background_adapter import RecoveryBlocked, _sha
from product.artifact_store import key
from product.materialize import digest, write
from product.repo_paths import ROOT


def inputs():
    source = np.full((20, 30, 3), 230, np.uint8)
    mask = np.zeros((20, 30), bool)
    mask[5:15, 10:20] = True
    return source, mask


@pytest.mark.parametrize('url', ['ssh://host/inpaint', 'http://user:password@localhost/inpaint',
                                 'http://localhost/inpaint?token=secret'])
def test_lama_rejects_unsupported_transport_or_embedded_credentials(tmp_path, url):
    with pytest.raises(ValueError):
        LamaClient(url, 'test-model', tmp_path)

def test_lama_reservation_before_transport_and_bound_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    source, mask = inputs()
    original_mask = mask.copy()
    calls = []
    def transport(image, selected, url, timeout):
        receipt = json.loads(next(tmp_path.glob('*/request.json')).read_text('utf8'))
        assert receipt['status'] == 'RESERVED'
        barrier = next((tmp_path / 'leases' / 'lama-content').glob('*.json'))
        assert Path(json.loads(barrier.read_text('utf8'))['receipt_file']).is_file()
        calls.append(url)
        image[selected] = 200
        selected[:] = False
        return image
    monkeypatch.setattr(text_mask, 'remote_inpaint', transport)
    client = LamaClient('http://127.0.0.1:18848/inpaint', 'test-model', tmp_path)
    first = client(source, mask)
    assert np.array_equal(first, client(source, mask))
    assert len(calls) == 1
    assert np.all(source == 230)
    assert np.array_equal(mask, original_mask)
    response = next(tmp_path.glob('*/response.png'))
    Image.fromarray(source).save(response)
    with pytest.raises(RecoveryBlocked) as error:
        client(source, mask)
    assert error.value.code == 'INPAINT_CACHE_MISMATCH'
    assert len(calls) == 1


@pytest.mark.parametrize('invalid', [False, True])
def test_unknown_lama_response_never_resubmitted(tmp_path, monkeypatch, invalid):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    source, mask = inputs()
    calls = []
    def transport(*args, **kwargs):
        calls.append(1)
        if invalid:
            return np.zeros((1, 1, 3), np.uint8)
        raise TimeoutError('simulated response loss')
    monkeypatch.setattr(text_mask, 'remote_inpaint', transport)
    client = LamaClient('http://127.0.0.1:18848/inpaint', 'test-model', tmp_path)
    for _ in range(2):
        with pytest.raises(RecoveryBlocked) as error:
            client(source, mask)
        assert error.value.code == 'INPAINT_RESPONSE_UNKNOWN'
    assert len(calls) == 1
    assert json.loads(next(tmp_path.glob('*/request.json')).read_text('utf8'))['status'] == 'UNKNOWN'


@pytest.mark.parametrize('status', ['UNKNOWN', 'RESERVED', 'COMPLETED'])
@pytest.mark.parametrize('record_format', ['archived_hashes', 'flat_url'])
def test_prior_reservations_survive_adapter_relocation(tmp_path, monkeypatch, status, record_format):
    resource_root = tmp_path / 'leases'
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(resource_root))
    source, mask = inputs()
    url = 'http://127.0.0.1:18848/inpaint'
    identity = {'version': 'r12-big-lama/1', 'source_pixels_sha256': _sha(source),
                'mask_sha256': _sha(mask), 'endpoint_sha256': key(url), 'model_binding': 'test-model'}
    for field, path in [('adapter_sha256', 'services/product/product/recovery/lama_adapter.py'),
                        ('transport_sha256', 'ppt-rebuild/src/text_mask.py')]:
        identity[field] = hashlib.sha256(subprocess.check_output(
            ['git', 'show', 'archive/pre-m7-legacy:' + path], cwd=ROOT)).hexdigest()
    request_id = key(identity)
    receipt_path = resource_root / 'prior-cache' / request_id / 'request.json'
    receipt = {'identity': identity, 'request_id': request_id, 'status': status, 'automatic_retry': False}
    if record_format == 'flat_url':
        receipt.pop('identity')
        receipt.update(source_sha256=_sha(source), mask_sha256=_sha(mask), url=url, model_binding='test-model')
    receipt_path.parent.mkdir(parents=True)
    if status == 'COMPLETED':
        artifact = receipt_path.parent / 'response.png'
        Image.fromarray(source).save(artifact)
        receipt['response_sha256'] = digest(artifact)
    write(receipt_path, receipt)
    original_receipt = receipt_path.read_bytes()
    calls = []
    monkeypatch.setattr(text_mask, 'remote_inpaint', lambda *args, **kwargs: calls.append(1) or source)
    client = LamaClient(url, 'test-model', tmp_path / 'new-cache')
    if status == 'COMPLETED':
        assert np.array_equal(client(source, mask), source)
        assert client.receipt['request_id'] == request_id
    else:
        with pytest.raises(RecoveryBlocked) as error:
            client(source, mask)
        assert error.value.code == 'INPAINT_RESPONSE_UNKNOWN'
    assert calls == []
    assert receipt_path.read_bytes() == original_receipt


def test_content_index_blocks_across_cache_roots(tmp_path, monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    source, mask = inputs()
    calls = []
    def transport(*args, **kwargs):
        calls.append(1)
        raise TimeoutError('response lost')
    monkeypatch.setattr(text_mask, 'remote_inpaint', transport)
    for cache in ['first-cache', 'different-cache']:
        with pytest.raises(RecoveryBlocked):
            LamaClient('http://localhost/inpaint', 'same-model', tmp_path / cache)(source, mask)
    assert len(calls) == 1
