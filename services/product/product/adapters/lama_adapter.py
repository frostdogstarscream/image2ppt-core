"""Existing multipart Big LaMa service with durable, non-retrying reservations."""
import json
import math
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from ..materialize import digest, write
from ..artifact_store import key
from ..resource_lease import lease
from .background_adapter import RecoveryBlocked, _sha


def _content_identity(record):
    """Read both archived hashed identities and content-only reservation records."""
    endpoint = record.get('endpoint_sha256')
    if not endpoint:
        url = record.get('endpoint') or record.get('url')
        endpoint = key(url) if url else None
    return {'source_sha256': record.get('source_pixels_sha256') or record.get('source_sha256'),
            'mask_sha256': record.get('mask_sha256'), 'endpoint_sha256': endpoint,
            'model_binding': record.get('model_binding')}


class LamaClient:
    def __init__(self, url, model_binding, cache, timeout=300, *, on_dispatch=None):
        endpoint = urlsplit(url)
        if (endpoint.scheme not in ('http', 'https') or not endpoint.hostname
                or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
            raise ValueError('Big LaMa requires an HTTP(S) URL without credentials or query')
        if not model_binding or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Big LaMa model binding and positive timeout are required')
        self.url = url
        self.model_binding = model_binding
        self.cache = Path(cache)
        self.timeout = timeout
        self.receipt = None
        self.on_dispatch = on_dispatch

    def __call__(self, source, mask):
        self.receipt = None
        if not isinstance(source, np.ndarray) or source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
            raise RecoveryBlocked('INVALID_SOURCE', 'Big LaMa requires uint8 RGB')
        if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != source.shape[:2] or not mask.any():
            raise RecoveryBlocked('INVALID_MASK', 'Big LaMa requires nonempty source-sized mask')
        from .inpaint_transport import remote_inpaint
        identity = {
            'version': 'r12-big-lama/1', 'adapter_sha256': digest(__file__),
            'transport_sha256': digest(Path(__file__).with_name('inpaint_transport.py')),
            'source_pixels_sha256': _sha(source), 'mask_sha256': _sha(mask),
            'endpoint_sha256': key(self.url), 'model_binding': self.model_binding,
        }
        content = _content_identity(identity)
        content_id = key(content)
        request_id = key(identity)
        directory = self.cache / request_id
        resource_root = Path(os.environ.get('IMAGE2PPT_RESOURCE_ROOT') or
                             Path(tempfile.gettempdir()) / 'image2ppt-resource-locks')
        barrier = resource_root / 'lama-content' / (content_id + '.json')
        self.cache.mkdir(parents=True, exist_ok=True)
        with lease('lama-content-' + content_id, timeout=self.timeout):
            if directory.exists() and not (directory / 'request.json').is_file():
                raise RecoveryBlocked('INPAINT_RESPONSE_UNKNOWN', 'Existing reservation receipt is missing')
            candidates = set(self.cache.rglob('request.json')) | set(resource_root.rglob('request.json'))
            if barrier.exists():
                index = json.loads(barrier.read_text(encoding='utf-8'))
                candidates.add(Path(index['receipt_file']))
            completed = []
            for receipt_path in sorted(candidates):
                if not receipt_path.is_file():
                    raise RecoveryBlocked('INPAINT_RESPONSE_UNKNOWN', 'Indexed reservation is missing')
                previous = json.loads(receipt_path.read_text(encoding='utf-8'))
                recorded_identity = {**previous, **previous.get('identity', {})}
                if _content_identity(recorded_identity) != content:
                    continue
                # Uncertainty dominates successful records, including implementation-hash migrations.
                if previous.get('status') != 'COMPLETED':
                    write(barrier, {'content': content, 'receipt_file': str(receipt_path.resolve())})
                    raise RecoveryBlocked('INPAINT_RESPONSE_UNKNOWN', 'Matching prior reservation cannot be replayed')
                artifact = receipt_path.parent / 'response.png'
                if not artifact.is_file() or digest(artifact) != previous.get('response_sha256'):
                    raise RecoveryBlocked('INPAINT_CACHE_MISMATCH', 'Cached response binding changed')
                completed.append((receipt_path, previous))
            if completed:
                receipt_file, receipt = completed[0]
                directory = receipt_file.parent
                request_id = receipt.get('request_id', directory.name)
                write(barrier, {'content': content, 'receipt_file': str(receipt_file.resolve())})
            else:
                directory.mkdir(exist_ok=True)
                receipt_file = directory / 'request.json'
                receipt = {'identity': identity, 'content_identity': content,
                           'request_id': request_id, 'status': 'RESERVED',
                           'automatic_retry': False, 'quality': 'UNKNOWN'}
                write(receipt_file, receipt)
                write(barrier, {'content': content, 'receipt_file': str(receipt_file.resolve())})
                try:
                    if self.on_dispatch:
                        self.on_dispatch(request_id)
                    response = remote_inpaint(source.copy(), mask.copy(), self.url, timeout=self.timeout)
                    if response.dtype != np.uint8 or response.shape != source.shape:
                        raise ValueError('Invalid Big LaMa response dimensions')
                    Image.fromarray(response).save(directory / 'response.png')
                    receipt.update(status='COMPLETED', response_sha256=digest(directory / 'response.png'))
                    write(receipt_file, receipt)
                except Exception as error:
                    receipt.update(status='UNKNOWN', error_type=type(error).__name__)
                    write(receipt_file, receipt)
                    raise RecoveryBlocked('INPAINT_RESPONSE_UNKNOWN', 'Big LaMa response unavailable or invalid') from None
            response = np.array(Image.open(directory / 'response.png').convert('RGB'))
            if response.shape != source.shape:
                raise RecoveryBlocked('INPAINT_CACHE_MISMATCH', 'Cached response dimensions changed')
            self.receipt = {'request_id': request_id, 'receipt_file': str(receipt_file.resolve()),
                            'receipt_sha256': digest(receipt_file), 'model_binding': self.model_binding}
            return response
