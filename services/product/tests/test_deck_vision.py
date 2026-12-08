from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
import ssl

import certifi
import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw
import pytest

PRODUCT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PRODUCT_ROOT.parents[1]
if str(PRODUCT_ROOT) not in sys.path:
    sys.path.insert(0, str(PRODUCT_ROOT))

from product import scorecard
from product.contracts import Shape, Style, Text
from product.materialize import digest, write
from product.vlm_provider import VisionUnavailable, vision_actor


def _make_blank_png(path: Path, color: tuple[int, int, int], size=(320, 180)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, color).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_vision_actor_routing(tmp_path: Path, monkeypatch):
    for var in (
        'IMAGE2PPT_VISION_PROVIDER', 'IMAGE2PPT_VISION_MODEL',
        'MOMA_API_KEY', 'MOMA_API_KEYS', 'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2',
        'PLANNER_API_KEY', 'PLANNER_BASE_URL', 'OPENCODE_GO_API_KEY', 'IMAGE2PPT_AGENT_API_KEY',
    ):
        monkeypatch.delenv(var, raising=False)

    job = tmp_path / 'job'
    job.mkdir()
    write(job / 'request.json', {
        'sources': ['01.png'],
        'agent_inference_provider': 'deepseek',
        'agent_model': 'deepseek-flash',
    })
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'sk-ds-test-secret')

    with pytest.raises(VisionUnavailable, match='no_vision_model'):
        vision_actor(job)

    monkeypatch.setenv('MOMA_API_KEY', 'sk-moma-test-secret')
    actor = vision_actor(job)
    assert actor.provider == 'moma'


def test_embedded_ui_verification_rejects_flat_region():
    w, h = 800, 600
    src = np.full((h, w, 3), 245, dtype=np.uint8)
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
    ed = float(((gx[100:400, 100:500] > 6.0) | (gy[100:400, 100:500] > 6.0)).mean())
    assert ed < 0.08


def test_scorecard_scenery_exclusion_and_backward_compat(tmp_path: Path):
    w, h = 400, 300
    src = np.full((h, w, 3), 240, dtype=np.uint8)
    rng = np.random.default_rng(7)
    src[:, :220] = rng.integers(20, 220, size=(h, 220, 3), dtype=np.uint8)
    im = Image.fromarray(src)
    draw = ImageDraw.Draw(im)
    draw.rectangle([260, 40, 380, 90], fill=(30, 80, 160))
    src_p = tmp_path / 'src.png'
    im.save(src_p)
    plate_p = tmp_path / 'plate.png'
    im.save(plate_p)

    pptx_p = tmp_path / 'deck.pptx'
    with zipfile.ZipFile(pptx_p, 'w') as z:
        z.writestr('ppt/presentation.xml', (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
            f'<p:sldSz cx="{w*9525}" cy="{h*9525}"/>'
            '</p:presentation>'
        ))
        z.writestr('ppt/_rels/presentation.xml.rels', (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>'
            '</Relationships>'
        ))
        z.writestr('ppt/slides/slide1.xml', (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '<p:pic><p:nvPicPr><p:cNvPr id="2" name="source-plate"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w*9525}" cy="{h*9525}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            '</p:pic>'
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="s-001"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{260*9525}" y="{40*9525}"/><a:ext cx="{120*9525}" cy="{50*9525}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="1E50A0"/></a:solidFill></p:spPr>'
            '</p:sp></p:spTree></p:cSld></p:sld>'
        ))
        z.writestr('ppt/slides/_rels/slide1.xml.rels', (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image1.png"/>'
            '</Relationships>'
        ))
        z.writestr('ppt/media/image1.png', plate_p.read_bytes())

    sc_raw1 = scorecard.score_page(src_p, pptx_p)
    sc_raw2 = scorecard.score_page(src_p, pptx_p, scenery_mask_boxes=None, protect_boxes=None)
    assert sc_raw1 == sc_raw2
    assert 'raster_plate_content_fraction_raw' not in sc_raw1

    sc_adj = scorecard.score_page(
        src_p, pptx_p,
        scenery_mask_boxes=[[0, 0, 220, 300]],
        protect_boxes=[[20, 20, 120, 80]],
    )
    assert sc_adj['raster_plate_content_fraction_raw'] == sc_raw1['raster_plate_content_fraction']
    assert 0.0 < sc_adj['scenery_excluded_content_fraction'] < 1.0
    assert sc_adj['raster_plate_content_fraction'] < sc_adj['raster_plate_content_fraction_raw']


def _make_concurrent_overview_env(tmp_path: Path, monkeypatch):
    deck_dir = tmp_path / 'deck'
    s1 = _make_blank_png(deck_dir / '01.png', (10, 20, 30))
    s2 = _make_blank_png(deck_dir / '02.png', (40, 50, 60))
    job_dir = tmp_path / 'job'
    (job_dir / 'state').mkdir(parents=True)
    write(job_dir / 'request.json', {
        'sources': ['01.png', '02.png'],
        'agent_inference_provider': 'deepseek',
        'agent_model': 'deepseek-flash',
    })
    monkeypatch.setenv('MOMA_API_KEY', 'sk-moma-test-secret')
    monkeypatch.setenv('IMAGE2PPT_VISION_MODEL', 'qwen/qwen3.8-max')

    class _DummyState:
        def __init__(self, j):
            self.job = j

    deck = {
        'deck_key': 'k_concurrent',
        'deck_dir': str(deck_dir),
        'pages': [
            {'deck_page': 1, 'sha256': s1, 'file': '01.png', 'path': str(deck_dir / '01.png')},
            {'deck_page': 2, 'sha256': s2, 'file': '02.png', 'path': str(deck_dir / '02.png')},
        ],
    }
    return _DummyState(job_dir), deck, deck_dir


def test_openai_compat_reviewer_uses_verified_ssl_context(tmp_path: Path, monkeypatch):
    from product.vlm_provider import MOMA_BASE_URL, OpenAICompatReviewer, _build_ssl_context

    monkeypatch.setenv('SSL_CERT_FILE', certifi.where())
    loaded_ca_paths: list[str | None] = []
    orig_create_default = ssl.create_default_context

    def _spy_default_context(*args, **kwargs):
        ctx = orig_create_default(*args, **kwargs)
        orig_load = ctx.load_verify_locations

        def _spy_load(cafile=None, capath=None, cadata=None):
            loaded_ca_paths.append(cafile)
            return orig_load(cafile=cafile, capath=capath, cadata=cadata)

        monkeypatch.setattr(ctx, 'load_verify_locations', _spy_load)
        return ctx

    monkeypatch.setattr(ssl, 'create_default_context', _spy_default_context)

    rev = OpenAICompatReviewer(
        provider='moma',
        base_url=MOMA_BASE_URL,
        api_keys=['k-test-ssl'],
        model='qwen/qwen3.8-max',
        session='ssl-test',
    )
    assert rev._ssl_context.verify_mode == ssl.CERT_REQUIRED
    assert rev._ssl_context.check_hostname is True
    assert certifi.where() in loaded_ca_paths

    captured_verify = []

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            captured_verify.append(kwargs.get('verify'))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, json=None, headers=None):
            req = httpx.Request('POST', url)
            return httpx.Response(
                200,
                request=req,
                json={
                    'model': 'qwen/qwen3.8-max',
                    'usage': {'total_tokens': 5},
                    'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok": true}'}}],
                },
            )

    monkeypatch.setattr(httpx, 'Client', _FakeClient)
    res = rev._post({'model': 'qwen/qwen3.8-max', 'messages': []})
    assert res['content'] == '{"ok": true}'
    assert captured_verify == [rev._ssl_context]
    assert isinstance(_build_ssl_context(), ssl.SSLContext)


def test_openai_compat_reviewer_429_backoff_and_401_no_sleep(monkeypatch):
    import product.vlm_provider as provider_mod
    from product.model_protocol import PipelineError
    from product.vlm_provider import MOMA_BASE_URL, OpenAICompatReviewer

    sleeps: list[float] = []
    monkeypatch.setattr(provider_mod.time, 'sleep', lambda s: sleeps.append(float(s)))

    # 1. All keys return 429 on first pass -> sleeps 15.0 -> succeeds on second pass
    calls = {'n': 0}

    class _Client429Then200:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, json=None, headers=None):
            calls['n'] += 1
            req = httpx.Request('POST', url)
            if calls['n'] <= 2:
                return httpx.Response(429, request=req, json={'error': 'tpm_limit'})
            return httpx.Response(
                200,
                request=req,
                json={
                    'model': 'qwen/qwen3.8-max',
                    'usage': {'total_tokens': 10},
                    'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok": true}'}}],
                },
            )

    monkeypatch.setattr(httpx, 'Client', _Client429Then200)
    rev = OpenAICompatReviewer(
        provider='moma',
        base_url=MOMA_BASE_URL,
        api_keys=['k-1', 'k-2'],
        model='qwen/qwen3.8-max',
        session='s-429',
    )
    res = rev._post({'model': 'qwen/qwen3.8-max', 'messages': []})
    assert res['content'] == '{"ok": true}'
    assert sleeps == [15.0]
    assert calls['n'] == 3

    # 2. HTTP 401 across keys -> raises immediately without sleeping
    sleeps.clear()
    calls['n'] = 0

    class _Client401:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, json=None, headers=None):
            calls['n'] += 1
            return httpx.Response(401, request=httpx.Request('POST', url), json={'error': 'unauthorized'})

    monkeypatch.setattr(httpx, 'Client', _Client401)
    import pytest
    with pytest.raises(PipelineError, match='moma_http_401'):
        rev._post({'model': 'qwen/qwen3.8-max', 'messages': []})
    assert sleeps == []
    assert calls['n'] == 2
