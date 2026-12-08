"""Synthetic contract/failure checks. Real Agent and Office acceptance is separate."""
import asyncio
import json
from pathlib import Path
import sys
from uuid import uuid4

import pytest
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.materialize import write, digest
from product.office_queue import pack, unpack, OfficeQueue


def call(service, identifier, name, **arguments):
    return service.call(name, identifier, idempotency_key=uuid4().hex, **arguments)


def test_packet_hashes_paths_and_office_queue(tmp_path, monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path/'leases'))
    source = tmp_path/'source'
    source.mkdir()
    (source/'file.txt').write_text('evidence')
    pack(source, tmp_path/'packet.zip')
    unpack((tmp_path/'packet.zip').read_bytes(), tmp_path/'restored')
    assert digest(source/'file.txt') == digest(tmp_path/'restored/file.txt')
    import io, zipfile
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('packet-manifest.json', json.dumps({'../escape': 'x'}))
        archive.writestr('../escape', 'x')
    with pytest.raises(ValueError, match='unsafe'):
        unpack(data.getvalue(), tmp_path/'unsafe')
    root = tmp_path/'jobs'
    directory = root/uuid4().hex/'runtime/operations/op/check'
    directory.mkdir(parents=True)
    write(directory/'worker-state.json', {'status': 'QUEUED'})
    queue = OfficeQueue(root)
    ticket = queue.claim()
    assert queue.claim() is None
    assert queue.directory(**ticket) == directory
    with pytest.raises(ValueError):
        queue.directory(ticket['ticket'], 'wrong')


def test_parallel_job_claims_are_unique(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from product.app import Queue
    queue=Queue(tmp_path/'jobs')
    with queue.connect() as db:
        db.executemany('INSERT INTO jobs VALUES(?,?,?)',[('a'*32,'QUEUED',1),('b'*32,'QUEUED',2)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims=list(pool.map(lambda _:queue.take(),range(2)))
    assert set(claims)=={'a'*32,'b'*32}
    assert queue.take() is None


def test_cancelled_job_does_not_dispatch_queued_office_work(tmp_path,monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT',str(tmp_path/'leases'))
    root=tmp_path/'jobs'
    for identifier in ('a'*32,'b'*32):
        write(root/identifier/'runtime/o/check/worker-state.json',{'status':'QUEUED'})
    write(root/('a'*32)/'cancel.requested',{'requested':True})
    ticket=OfficeQueue(root).claim()
    assert ticket['ticket'].startswith('b'*32+'/')
    first=json.loads((root/('a'*32)/'runtime/o/check/worker-state.json').read_text('utf8'))
    assert first['status']=='CANCELLED'
