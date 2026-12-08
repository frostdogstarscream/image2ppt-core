"""Focused unit & compiler integration tests for the OpenCode native-first mainline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from product import fonts, scorecard
from product.materialize import digest, write
from product.tolerance_config import load_tolerance_config


def test_tolerance_config_keeps_hard_gates_immutable(tmp_path):
    bad_override = tmp_path / 'override.json'
    write(bad_override, {
        'profile': 'custom',
        'hard_gates': {'forbid_duplicate_text': False, 'forbid_unknown_erasure': False},
        'fidelity': {'min_ssim': 0.82},
    })
    cfg = load_tolerance_config(bad_override)
    assert cfg['profile'] == 'custom'
    assert cfg['fidelity']['min_ssim'] == 0.82
    assert cfg['hard_gates']['forbid_duplicate_text'] is True
    assert cfg['hard_gates']['forbid_unknown_erasure'] is True
    assert cfg['hard_gates']['forbid_residual_ink_ghost'] is True


def test_queue_loop_reads_utf8_goal_and_survives_worker_errors(tmp_path, monkeypatch):
    import threading
    import time
    from product import app as app_mod

    q = app_mod.Queue(tmp_path / 'jobs')
    j1 = q.root / ('a' * 32)
    j1.mkdir(parents=True)
    # Contains Chinese + em-dash + emoji that fails GBK decode if read without encoding='utf-8'.
    (j1 / 'request.json').write_text(
        json.dumps({
            'orchestrator': 'opencode',
            'runtime_seconds': 60,
            'sources': ['01.png'],
            'goal': '将原图恢复为尽可能全原生可编辑的 PPTX — 测试 UTF-8 🚀',
        }, ensure_ascii=False),
        encoding='utf-8',
    )
    (j1 / 'result.json').write_text(json.dumps({'status': 'SUCCEEDED'}), encoding='utf-8')

    j2 = q.root / ('b' * 32)
    j2.mkdir(parents=True)
    (j2 / 'request.json').write_text('{bad json', encoding='utf-8')

    with q.connect() as db:
        db.execute('INSERT INTO jobs VALUES (?,?,?)', (j1.name, 'QUEUED', 1.0))
        db.execute('INSERT INTO jobs VALUES (?,?,?)', (j2.name, 'QUEUED', 2.0))

    class _FakeProc:
        pid = 99999
        def poll(self):
            return 0
        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(app_mod.subprocess, 'Popen', lambda *a, **kw: _FakeProc())
    t = threading.Thread(target=q.loop, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            s1 = q.status(j1.name)['status']
            s2 = q.status(j2.name)['status']
            if s1 == 'SUCCEEDED' and s2 == 'FAILED':
                break
            time.sleep(0.05)
        assert q.status(j1.name)['status'] == 'SUCCEEDED'
        assert q.status(j2.name)['status'] == 'FAILED'
        assert t.is_alive()
    finally:
        q.stop_event.set()
        t.join(timeout=3.0)


def test_verify_pictures_cache_fastpath_and_mutation_detection(tmp_path):
    import zipfile, pytest
    from product.office_metrics import verify_pictures

    rgba = np.zeros((6, 8, 4), np.uint8)
    rgba[1:5, 2:7] = [25, 120, 210, 200]
    asset = tmp_path / 'icon.png'
    Image.fromarray(rgba).save(asset)
    ir = tmp_path / 'ir.json'
    write(ir, {'assets': [{'id': 'icon', 'path': 'icon.png', 'sha256': digest(asset)}],
               'nodes': [{'id': 'logo', 'type': 'image', 'asset_id': 'icon'}]})
    pptx = tmp_path / 'fixture.pptx'
    xml = ('<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
           'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
           'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
           '<p:pic><p:nvPicPr><p:cNvPr name="logo"/></p:nvPicPr>'
           '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill></p:pic></p:sld>')
    with zipfile.ZipFile(pptx, 'w') as z:
        z.writestr('ppt/slides/slide1.xml', xml)
        z.writestr('ppt/slides/_rels/slide1.xml.rels', '<Relationships><Relationship Id="rId1" Target="../media/icon.png"/></Relationships>')
        z.write(asset, 'ppt/media/icon.png')

    pic_cache = {}
    verify_pictures(pptx, [ir], cache=pic_cache)
    assert (1, 'logo') in pic_cache['verified_media_sha']
    verify_pictures(pptx, [ir], cache=pic_cache)
    verify_pictures(pptx, [ir], deleted=(1, 'logo'), cache=pic_cache)

    mutated = tmp_path / 'mutated.pptx'
    rgba2 = rgba.copy()
    rgba2[2, 3, 0] = 200
    bad_asset = tmp_path / 'bad.png'
    Image.fromarray(rgba2).save(bad_asset)
    with zipfile.ZipFile(mutated, 'w') as z:
        z.writestr('ppt/slides/slide1.xml', xml)
        z.writestr('ppt/slides/_rels/slide1.xml.rels', '<Relationships><Relationship Id="rId1" Target="../media/icon.png"/></Relationships>')
        z.write(bad_asset, 'ppt/media/icon.png')
    with pytest.raises(ValueError):
        verify_pictures(mutated, [ir], cache=pic_cache)


def test_office_queue_cancels_queued_tickets_for_completed_jobs(tmp_path, monkeypatch):
    from product.office_queue import OfficeQueue

    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    root = tmp_path / 'jobs'
    for identifier in ('a' * 32, 'b' * 32):
        write(root / identifier / 'runtime/o/check/worker-state.json', {'status': 'QUEUED'})
    write(root / ('a' * 32) / 'result.json', {'status': 'REVIEW_REQUIRED'})
    ticket = OfficeQueue(root).claim()
    assert ticket['ticket'].startswith('b' * 32 + '/')
    first = json.loads((root / ('a' * 32) / 'runtime/o/check/worker-state.json').read_text('utf-8'))
    assert first['status'] == 'CANCELLED'


def test_moma_dual_key_failover_and_cross_provider_review(tmp_path, monkeypatch):
    import httpx
    import pytest
    from pydantic import BaseModel
    from product.vlm_provider import (
        DEEPSEEK_BASE_URL, MOMA_BASE_URL, OpenAICompatReviewer, resolve_review_config,
    )

    class _Reply(BaseModel):
        ok: bool

    seen_auth: list[str] = []

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def post(self, url, *, json=None, headers=None):
            seen_auth.append(headers['Authorization'])
            req = httpx.Request('POST', url)
            if headers['Authorization'].endswith('key-one'):
                return httpx.Response(429, request=req, text='rate limit')
            return httpx.Response(
                200,
                request=req,
                json={
                    'model': 'qwen/qwen3.8-max',
                    'usage': {'total_tokens': 12},
                    'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok": true}'}}],
                },
            )

    monkeypatch.setattr(httpx, 'Client', _FakeClient)
    rev = OpenAICompatReviewer(
        provider='moma',
        base_url=MOMA_BASE_URL,
        api_keys=['key-one', 'key-two'],
        model='qwen/qwen3.8-max',
        session='sess-1',
    )
    out = rev.ask('sys', {'k': 1}, [], _Reply)
    assert out == {'ok': True}
    assert seen_auth == ['Bearer key-one', 'Bearer key-two']
    assert rev.reported_model == 'qwen/qwen3.8-max'

    for name in ('PLANNER_API_KEY', 'PLANNER_BASE_URL', 'PLANNER_MODEL', 'OPENCODE_GO_API_KEY',
                 'IMAGE2PPT_REVIEW_PROVIDER', 'IMAGE2PPT_REVIEW_MODEL', 'IMAGE2PPT_AGENT_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'sk-ds-test')
    monkeypatch.setenv('MOMA_API_KEY', 'mm-test-1')
    monkeypatch.setenv('MOMA_API_KEYS', 'mm-test-1,mm-test-2')
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', 'deepseek')
    monkeypatch.setenv('IMAGE2PPT_AGENT_MODEL', 'deepseek-v4.1-flash')

    job_ds = tmp_path / ('f' * 32)
    write(job_ds / 'request.json', {'sources': ['01.png'], 'agent_inference_provider': 'deepseek', 'agent_model': 'deepseek-v4.1-flash'})
    r_prov, r_url, r_keys, r_model = resolve_review_config(job_ds)
    assert (r_prov, r_url, r_keys, r_model) == ('moma', MOMA_BASE_URL, ['mm-test-1', 'mm-test-2'], 'qwen/qwen3.8-max')

    job_mm = tmp_path / ('1' * 32)
    write(job_mm / 'request.json', {'sources': ['01.png'], 'agent_inference_provider': 'moma', 'agent_model': 'qwen/qwen3.8-max'})
    r2_prov, r2_url, r2_keys, r2_model = resolve_review_config(job_mm)
    assert (r2_prov, r2_url, r2_keys, r2_model) == ('deepseek', DEEPSEEK_BASE_URL, ['sk-ds-test'], 'deepseek-flash')

    monkeypatch.setenv('IMAGE2PPT_REVIEW_PROVIDER', 'deepseek')
    monkeypatch.setenv('IMAGE2PPT_REVIEW_MODEL', 'deepseek-flash')
    with pytest.raises(ValueError, match='differ'):
        resolve_review_config(job_ds)


def test_disjoint_batch_partition_and_verify_pictures_set(tmp_path):
    from zipfile import ZipFile
    from product.office_metrics import _partition_disjoint_batches, _px_window, verify_pictures

    w0 = _px_window([(10, 10, 40, 20)], 1.0, 1.0, 400, 300, pad_px=16)
    w1 = _px_window([(200, 10, 40, 20)], 1.0, 1.0, 400, 300, pad_px=16)
    w2 = _px_window([(42, 12, 30, 20)], 1.0, 1.0, 400, 300, pad_px=16)  # overlaps w0 with pad=16
    batches = _partition_disjoint_batches(['a', 'b', 'c'], {'a': w0, 'b': w1, 'c': w2}, max_batch_size=8)
    assert batches == [['a', 'b'], ['c']]

    # verify_pictures accepts a set of deleted (page, nid) pairs alongside cache
    a_png = tmp_path / 'a1.png'
    Image.new('RGBA', (16, 16), (10, 20, 30, 255)).save(a_png)
    b_png = tmp_path / 'a2.png'
    Image.new('RGBA', (16, 16), (40, 50, 60, 255)).save(b_png)
    ir_path = tmp_path / 'slideir.json'
    write(ir_path, {
        'schema_version': '0.1',
        'assets': [
            {'id': 'a-1', 'path': 'a1.png', 'sha256': digest(a_png)},
            {'id': 'a-2', 'path': 'a2.png', 'sha256': digest(b_png)},
        ],
        'nodes': [
            {'id': 'a-1', 'type': 'image', 'asset_id': 'a-1'},
            {'id': 'a-2', 'type': 'image', 'asset_id': 'a-2'},
        ],
    })
    pptx = tmp_path / 'deck.pptx'
    with ZipFile(pptx, 'w') as zf:
        zf.writestr('ppt/slides/slide1.xml', (
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:cSld><p:spTree>'
            '<p:pic><p:nvPicPr><p:cNvPr id="2" name="a-1"/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill></p:pic>'
            '<p:pic><p:nvPicPr><p:cNvPr id="3" name="a-2"/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId2"/></p:blipFill></p:pic>'
            '</p:spTree></p:cSld></p:sld>'
        ))
        zf.writestr('ppt/slides/_rels/slide1.xml.rels', (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="../media/img1.png"/>'
            '<Relationship Id="rId2" Target="../media/img2.png"/>'
            '</Relationships>'
        ))
        zf.write(a_png, 'ppt/media/img1.png')
        zf.write(b_png, 'ppt/media/img2.png')
    cache = {}
    verify_pictures(pptx, [ir_path], cache=cache)
    del_pptx = tmp_path / 'del.pptx'
    with ZipFile(del_pptx, 'w') as zf:
        zf.writestr('ppt/slides/slide1.xml', (
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:cSld><p:spTree/></p:cSld></p:sld>'
        ))
        zf.writestr('ppt/slides/_rels/slide1.xml.rels', (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>'
        ))
    verify_pictures(del_pptx, [ir_path], {(1, 'a-1'), (1, 'a-2')}, cache=cache)
