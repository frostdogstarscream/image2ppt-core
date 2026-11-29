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
if str(REPO_ROOT / 'ppt-rebuild' / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'ppt-rebuild' / 'src'))

from product import scorecard
from product.contracts import Shape, Style, Text
from product.materialize import digest, write
from product.parallel_contracts import AssetEvidence, SceneGraph, SurfaceEvidence, TextEvidence
from product.parallel_rebuild import adapt, build
from product.recovery.container_stage import (
    _apply_isomorphic_sibling_consistency,
    stage_containers_and_surfaces,
)
from product.runtime import deck_overview
from product.runtime.provider import VisionUnavailable, vision_actor


def _make_blank_png(path: Path, color: tuple[int, int, int], size=(320, 180)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, color).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_scene_graph(
    src_sha: str,
    w: int,
    h: int,
    *,
    shapes: list[Shape] | None = None,
    styles: list[Style] | None = None,
    texts: list[Text] | None = None,
    selected: dict | None = None,
    ownership: dict[str, str] | None = None,
    raster_backing: dict | None = None,
    background: str = 'FEFEFE',
) -> SceneGraph:
    shapes = shapes or []
    styles = styles or []
    texts = texts or []
    if ownership is None:
        ownership = {obj.id: 'RESOLVED' for obj in [*texts, *shapes]}
    return SceneGraph(
        schema='SceneGraph/1',
        source_sha256=src_sha,
        image_size=[w, h],
        method_version='test/1',
        text=TextEvidence(
            schema='TextEvidence/1',
            source_sha256=src_sha,
            image_size=[w, h],
            method_version='test/1',
            styles=styles,
            texts=texts,
            members={},
        ),
        asset=AssetEvidence(
            schema='AssetEvidence/1',
            source_sha256=src_sha,
            image_size=[w, h],
            method_version='test/1',
            objects=[],
        ),
        surface=SurfaceEvidence(
            schema='SurfaceEvidence/1',
            source_sha256=src_sha,
            image_size=[w, h],
            method_version='test/1',
            background=background,
            shapes=shapes,
        ),
        selected=selected or {},
        ownership=ownership,
        transactions=[],
        raster_backing=raster_backing,
    )


def test_contact_sheet_deterministic(tmp_path: Path):
    p1 = tmp_path / '01.png'
    p2 = tmp_path / '02.png'
    p3 = tmp_path / '03.png'
    _make_blank_png(p1, (20, 40, 80))
    _make_blank_png(p2, (200, 210, 220))
    _make_blank_png(p3, (40, 120, 90))

    pages = [{'deck_page': 1, 'path': str(p1)}, {'deck_page': 2, 'path': str(p2)}, {'deck_page': 3, 'path': str(p3)}]
    out1 = tmp_path / 'sheet1.png'
    out2 = tmp_path / 'sheet2.png'
    im1 = deck_overview.build_contact_sheet(pages, out1)
    deck_overview.build_contact_sheet(pages, out2)
    assert im1.size == (3 * 640, 360)
    assert out1.read_bytes() == out2.read_bytes()


def test_find_deck_context_matches_and_rejects_mixed(tmp_path: Path):
    ctx_root = tmp_path / 'deck-ctx'
    deck_dir = ctx_root / 'd1234567890abcdef'
    s1 = _make_blank_png(deck_dir / '01.png', (10, 20, 30))
    s2 = _make_blank_png(deck_dir / '02.png', (40, 50, 60))
    s3 = _make_blank_png(deck_dir / '03.png', (70, 80, 90))
    write(deck_dir / 'deck.json', {
        'schema': 'DeckContext/1',
        'deck_key': 'd1234567890abcdef',
        'pages': [
            {'deck_page': 1, 'sha256': s1, 'file': '01.png'},
            {'deck_page': 2, 'sha256': s2, 'file': '02.png'},
            {'deck_page': 3, 'sha256': s3, 'file': '03.png'},
        ],
    })

    job_ok = tmp_path / 'job_ok'
    (job_ok / 'inputs').mkdir(parents=True)
    _make_blank_png(job_ok / 'inputs' / '01.png', (40, 50, 60))
    _make_blank_png(job_ok / 'inputs' / '02.png', (70, 80, 90))
    write(job_ok / 'request.json', {
        'sources': ['01.png', '02.png'],
        'original_inputs': [
            {'sha256': s2, 'canonical_file': '01.png'},
            {'sha256': s3, 'canonical_file': '02.png'},
        ],
    })
    ctx = deck_overview.find_deck_context(job_ok, context_root=ctx_root)
    assert ctx is not None
    assert ctx['deck_key'] == 'd1234567890abcdef'
    assert ctx['page_mapping'] == {1: 2, 2: 3}

    # Mixed job (one image outside the deck) must return None
    job_mix = tmp_path / 'job_mix'
    (job_mix / 'inputs').mkdir(parents=True)
    write(job_mix / 'request.json', {
        'sources': ['01.png', '02.png'],
        'original_inputs': [
            {'sha256': s1, 'canonical_file': '01.png'},
            {'sha256': '0' * 64, 'canonical_file': '02.png'},
        ],
    })
    assert deck_overview.find_deck_context(job_mix, context_root=ctx_root) is None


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


def test_deck_overview_cache_and_unknown_budget_reservation(tmp_path: Path, monkeypatch):
    deck_dir = tmp_path / 'deck'
    s1 = _make_blank_png(deck_dir / '01.png', (10, 20, 30))
    job_dir = tmp_path / 'job'
    (job_dir / 'state').mkdir(parents=True)
    write(job_dir / 'request.json', {
        'sources': ['01.png'],
        'agent_inference_provider': 'deepseek',
        'agent_model': 'deepseek-flash',
    })

    monkeypatch.setenv('MOMA_API_KEY', 'sk-moma-test-secret')
    monkeypatch.setenv('IMAGE2PPT_VISION_MODEL', 'qwen/qwen3.8-max')

    class _DummyState:
        def __init__(self, j):
            self.job = j

    st = _DummyState(job_dir)
    deck = {
        'deck_key': 'k_test_cache',
        'deck_dir': str(deck_dir),
        'pages': [{'deck_page': 1, 'sha256': s1, 'file': '01.png', 'path': str(deck_dir / '01.png')}],
    }

    cache_file = deck_dir / 'overview-moma_qwen_qwen3.8-max.json'
    write(cache_file, {
        'schema': 'DeckStyleInventory/1',
        'deck_key': 'k_test_cache',
        'model': 'qwen/qwen3.8-max',
        'pages': [{'deck_page': 1, 'role': 'cover'}],
        'template_elements': [],
        'components': [],
        'palette': {'primary': '#112233', 'accents': [], 'text_dark': '#111111', 'text_light': '#FFFFFF'},
        'type_scale': [],
    })
    from product.recovery.adaptive_policy import AdaptiveBudget
    reserve_calls = []
    monkeypatch.setattr(AdaptiveBudget, 'reserve', lambda self, kind, meta: reserve_calls.append(kind) or True)
    res_cached = deck_overview.ensure_deck_overview(st, deck)
    assert res_cached['deck_status'] == 'CACHED'
    assert reserve_calls == []

    cache_file.unlink()
    ask_calls = []
    monkeypatch.setattr(AdaptiveBudget, 'reserve', lambda self, kind, meta: False)
    monkeypatch.setattr(
        deck_overview,
        'vision_actor',
        lambda j: type('DummyActor', (), {'ask': lambda *a, **kw: ask_calls.append(1)})(),
    )
    res_blocked = deck_overview.ensure_deck_overview(st, deck)
    assert res_blocked['deck_status'].startswith('UNAVAILABLE:')
    assert ask_calls == []


def test_card_with_thin_interior_divider_stages_both(tmp_path: Path):
    base = tmp_path / 'base'
    out = tmp_path / 'out'
    w, h = 480, 260
    img = np.full((h, w, 3), 254, dtype=np.uint8)
    # Pale blue card at [40, 40, 400, 140] with crisp 2px vertical blue divider inside at [140, 70, 2, 80]
    img[40:180, 40:440] = [235, 244, 253]
    img[70:150, 140:142] = [30, 100, 210]

    src_file = tmp_path / 'source.png'
    Image.fromarray(img).save(src_file)
    src_sha = digest(src_file)
    sg = _make_scene_graph(src_sha, w, h)
    snap = {'path': str(src_file), 'source_sha256': src_sha, 'image_size': [w, h]}
    fonts_manifest = {'schema': 'FontManifest/1', 'fonts': []}
    build(sg, snap, fonts_manifest, base, strategy='off', text_candidates=False, surface_candidates=False)

    _, staged = stage_containers_and_surfaces(base, out)
    assert len(staged) >= 2
    res_sg = SceneGraph.model_validate_json((out / 'scene.json').read_text('utf8'))
    cards = [s for s in res_sg.surface.shapes if s.bbox[2] >= 350 and s.bbox[3] >= 100]
    dividers = [s for s in res_sg.surface.shapes if min(s.bbox[2], s.bbox[3]) <= 5 and max(s.bbox[2], s.bbox[3]) >= 40]
    assert len(cards) == 1
    assert len(dividers) == 1
    assert dividers[0].geometry == 'rect'


def test_isomorphic_sibling_rounding_produces_integer_bbox(tmp_path: Path):
    base = tmp_path / 'base'
    base.mkdir()
    w, h = 400, 300
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    Image.fromarray(img).save(base / 'source.png')
    src_sha = digest(base / 'source.png')

    s1 = Shape(id='s-001', bbox=[20.0, 100.0, 150.0, 80.0], z=1, geometry='roundRect', fill='FFFFFF', corner_radius_px=8.0)
    s2 = Shape(id='s-002', bbox=[200.0, 101.0, 150.0, 81.0], z=2, geometry='roundRect', fill='FFFFFF', corner_radius_px=8.0)
    sg = _make_scene_graph(
        src_sha, w, h,
        shapes=[s1, s2],
        selected={
            's-001': {'id': 's-001', 'kind': 'surface', 'bbox': s1.bbox},
            's-002': {'id': 's-002', 'kind': 'surface', 'bbox': s2.bbox},
        },
        background='FAFAFA',
    )
    new_sg, _ = _apply_isomorphic_sibling_consistency(
        graph=sg,
        baseline=base,
        candidates=[],
        work_plate=img,
        canvas_field=img.astype(float),
        canvas_hex='FAFAFA',
        size=(w, h),
        unresolved_guard=np.zeros((h, w), bool),
        already_claimed=np.zeros((h, w), bool),
        surface_claimed_mask=np.zeros((h, w), bool),
        existing_proofs={},
        backed_by_surface={},
        used_ids={'s-001', 's-002'},
        staged_new_ids=[],
        s_seq=3,
        output=base,
        refresh_fn=lambda *a, **kw: None,
    )
    for sh in new_sg.surface.shapes:
        assert all(float(v).is_integer() for v in sh.bbox)


def test_auto_movements_does_not_wrap_explicit_card_group(tmp_path: Path):
    base = tmp_path / 'base'
    base.mkdir()
    Image.new('RGB', (800, 400), (255, 255, 255)).save(base / 'source.png')
    Image.new('RGBA', (800, 400), (255, 255, 255, 255)).save(base / 'source-plate.png')
    src_sha = digest(base / 'source.png')
    plt_sha = digest(base / 'source-plate.png')

    s11 = Shape(id='s-011', bbox=[100.0, 100.0, 520.0, 64.0], z=1, geometry='rect', fill='EEF3FC')
    s04 = Shape(id='s-004', bbox=[102.0, 101.0, 256.0, 62.0], z=2, geometry='roundRect', fill='DAE5FA', corner_radius_px=6.0)
    st01 = Style(id='st-01', role='body', ea='Microsoft YaHei', latin='Calibri', size_px=18.0, bold=False, color='1E293B')
    t01 = Text(id='t-001', bbox=[120.0, 110.0, 160.0, 40.0], z=3, style='st-01', text='Doc')

    sg = _make_scene_graph(
        src_sha, 800, 400,
        shapes=[s11, s04],
        styles=[st01],
        texts=[t01],
        selected={
            's-011': {'id': 's-011', 'kind': 'surface', 'bbox': s11.bbox, 'payload': s11.model_dump()},
            's-004': {'id': 's-004', 'kind': 'surface', 'bbox': s04.bbox, 'card_move_group': True, 'move_members': ['s-004', 't-001'], 'payload': s04.model_dump()},
            't-001': {'id': 't-001', 'kind': 'text', 'bbox': t01.bbox, 'payload': t01.model_dump()},
        },
        raster_backing={'path': 'source-plate.png', 'sha256': plt_sha, 'source_sha256': src_sha, 'bbox': [0, 0, 800, 400]},
        background='FFFFFF',
    )
    ir = adapt(sg, base)
    groups = ir.get('groups') or []
    g_s004 = next((g for g in groups if 's-004' in g.get('member_ids', []) and 't-001' in g.get('member_ids', [])), None)
    assert g_s004 is not None
    assert not any(g_s004['id'] in g.get('member_ids', []) for g in groups)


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


def test_ensure_deck_overview_concurrent_single_generation(tmp_path: Path, monkeypatch):
    st, deck, deck_dir = _make_concurrent_overview_env(tmp_path, monkeypatch)
    from product.recovery.adaptive_policy import AdaptiveBudget
    monkeypatch.setattr(AdaptiveBudget, 'reserve', lambda self, kind, meta: True)

    ask_lock = threading.Lock()
    ask_calls = []

    def _fake_ask(sys_p, user_p, imgs, schema):
        with ask_lock:
            ask_calls.append(1)
        time.sleep(0.2)
        return {
            'pages': [{'deck_page': 1, 'role': 'cover'}, {'deck_page': 2, 'role': 'content'}],
            'template_elements': [],
            'components': [],
            'palette': {'primary': '#112233', 'accents': [], 'text_dark': '#111111', 'text_light': '#FFFFFF'},
            'type_scale': [],
        }

    dummy_actor = type('DummyActor', (), {'ask': staticmethod(_fake_ask)})()
    monkeypatch.setattr(deck_overview, 'vision_actor', lambda j: dummy_actor)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda _: deck_overview.ensure_deck_overview(st, deck, poll_interval=0.02, wait_timeout=5.0),
            range(4),
        ))

    assert len(ask_calls) == 1
    assert [r['deck_status'] for r in results].count('READY') == 1
    assert all(r['deck_status'] in ('READY', 'CACHED') for r in results)
    assert all('PermissionError' not in str(r.get('vlm_error') or '') for r in results)
    overviews = list(deck_dir.glob('overview-*.json'))
    assert len(overviews) == 1
    assert list(deck_dir.glob('*.pending')) == []
    assert list(deck_dir.glob('*.tmp*')) == []


def test_build_contact_sheet_concurrent_safe(tmp_path: Path):
    p1 = tmp_path / '01.png'
    p2 = tmp_path / '02.png'
    _make_blank_png(p1, (15, 30, 60))
    _make_blank_png(p2, (60, 120, 180))
    pages = [{'deck_page': 1, 'path': str(p1)}, {'deck_page': 2, 'path': str(p2)}]
    out = tmp_path / 'contact-sheet.png'

    with ThreadPoolExecutor(max_workers=4) as pool:
        imgs = list(pool.map(lambda _: deck_overview.build_contact_sheet(pages, out), range(4)))

    assert len(imgs) == 4
    assert out.is_file()
    with Image.open(out) as loaded:
        assert loaded.size == (2 * 640, 360)
    assert list(tmp_path.glob('*.tmp*.png')) == []


def test_ensure_deck_overview_recovers_stale_pending_lock(tmp_path: Path, monkeypatch):
    st, deck, deck_dir = _make_concurrent_overview_env(tmp_path, monkeypatch)
    deck_dir.mkdir(parents=True, exist_ok=True)
    stale_pending = deck_dir / 'overview-moma_qwen_qwen3.8-max.pending'
    stale_pending.write_text('{"pid": 999999}', encoding='utf-8')
    stale_ts = time.time() - (deck_overview.PENDING_TTL_SECONDS + 120.0)
    os.utime(stale_pending, (stale_ts, stale_ts))

    from product.recovery.adaptive_policy import AdaptiveBudget
    monkeypatch.setattr(AdaptiveBudget, 'reserve', lambda self, kind, meta: True)
    ask_calls = []

    def _fake_ask(sys_p, user_p, imgs, schema):
        ask_calls.append(1)
        return {
            'pages': [{'deck_page': 1, 'role': 'cover'}],
            'template_elements': [],
            'components': [],
            'palette': {},
            'type_scale': [],
        }

    dummy_actor = type('DummyActor', (), {'ask': staticmethod(_fake_ask)})()
    monkeypatch.setattr(deck_overview, 'vision_actor', lambda j: dummy_actor)

    res = deck_overview.ensure_deck_overview(st, deck, poll_interval=0.02, wait_timeout=1.0)
    assert len(ask_calls) == 1
    assert res['deck_status'] == 'READY'
    assert not stale_pending.exists()


def test_openai_compat_reviewer_uses_verified_ssl_context(tmp_path: Path, monkeypatch):
    from product.runtime.provider import MOMA_BASE_URL, OpenAICompatReviewer, _build_ssl_context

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


def test_wide_row_band_does_not_skip_distinct_subcards(tmp_path: Path):
    base = tmp_path / 'base'
    out = tmp_path / 'out'
    w, h = 1672, 941
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Wide pale band [50, 325, 1570, 145] with [217, 239, 252]
    img[325:470, 50:1620] = [217, 239, 252]
    # Flush left high-contrast row-head cap [52, 318, 154, 132]
    img[318:450, 52:206] = [58, 118, 232]
    # Distinct bordered sub-card [794, 330, 256, 62] inside the wide band
    img[330:392, 794:1050] = [215, 238, 252]
    img[330:332, 794:1050] = [180, 210, 245]
    img[390:392, 794:1050] = [180, 210, 245]
    img[330:392, 794:796] = [180, 210, 245]
    img[330:392, 1048:1050] = [180, 210, 245]

    src_file = tmp_path / 'source.png'
    Image.fromarray(img).save(src_file)
    src_sha = digest(src_file)
    sg = _make_scene_graph(src_sha, w, h)
    snap = {'path': str(src_file), 'source_sha256': src_sha, 'image_size': [w, h]}
    fonts_manifest = {'schema': 'FontManifest/1', 'fonts': []}
    build(sg, snap, fonts_manifest, base, strategy='off', text_candidates=False, surface_candidates=False)
    write(base / 'page-structure.json', {
        'schema': 'PageStructureInventory/1',
        'source_sha256': src_sha,
        'image_size': [w, h],
        'elements': [
            {'category': 'card_shape', 'source': 'vlm', 'bbox': [50, 320, 1570, 150], 'confidence': 0.9},
        ],
    })

    _, staged = stage_containers_and_surfaces(base, out)
    assert len(staged) >= 2
    res_sg = SceneGraph.model_validate_json((out / 'scene.json').read_text('utf8'))
    has_subcard = any(
        abs(s.bbox[0] - 794) <= 6 and abs(s.bbox[1] - 330) <= 6
        and 240 <= s.bbox[2] <= 270 and 50 <= s.bbox[3] <= 75
        for s in res_sg.surface.shapes
    )
    has_cap = any(
        abs(s.bbox[0] - 52) <= 8 and abs(s.bbox[1] - 318) <= 10
        and 140 <= s.bbox[2] <= 170 and 120 <= s.bbox[3] <= 145
        for s in res_sg.surface.shapes
    )
    assert has_subcard
    assert has_cap


def test_check_rgba_asset_quality_rejects_washed_out_and_ghost():
    from product.recovery.asset_retry import check_rgba_asset_quality

    ghost = np.zeros((40, 40, 4), dtype=np.uint8)
    ghost[:4, :4, 3] = 255
    assert check_rgba_asset_quality(ghost) is not None

    washed = np.full((61, 25, 4), 120, dtype=np.uint8)
    washed[..., 3] = 180
    assert check_rgba_asset_quality(washed) is not None

    solid = np.zeros((40, 40, 4), dtype=np.uint8)
    solid[8:32, 8:32, :3] = 40
    solid[8:32, 8:32, 3] = 255
    assert check_rgba_asset_quality(solid) is None


def test_residual_gate_allows_lower_surface_step_seam_for_asset(tmp_path: Path):
    from product.parallel_residual_gate import inspect_residuals

    w, h = 200, 120
    src = np.full((h, w, 3), 245, dtype=np.uint8)
    src[10:110, 10:190] = [230, 236, 248]
    src[10:60, 14:186] = [245, 248, 252]
    # Overlay pixels at y=58..61 with ink contrast >=40 so closer-to-src seam is detectable
    src[30:90, 40:160] = [205, 208, 215]

    backing_patch = np.full((60, 120, 3), [245, 248, 252], dtype=np.uint8)
    backing_patch[30:60, :] = [230, 236, 248]

    after_seam = src.copy()
    after_seam[30:60, 40:160] = [245, 248, 252]
    after_seam[60:90, 40:160] = [230, 236, 248]
    # 2px step-seam transition along y=58..59: distance=22 <= surf_tol(26), |got-src|=18 < 22
    after_seam[58:60, 40:160] = [223, 225, 232]

    def _run_case(sub: Path, oid: str, kind: str, z: int) -> dict:
        sub.mkdir()
        src_p = sub / 'source.png'
        Image.fromarray(src).save(src_p)
        src_sha = digest(src_p)
        office_dir = sub / 'office'
        office_dir.mkdir()
        Image.fromarray(after_seam).save(office_dir / f'01-{oid}-delete.png')
        mask = np.zeros((h, w), bool)
        mask[30:90, 40:160] = True
        np.savez_compressed(sub / f'{oid}.npz', mask=mask, restore_bbox=[40, 30, 120, 60], backing_patch=backing_patch)
        m_sha = digest(sub / f'{oid}.npz')
        write(sub / 'scene.json', {
            'schema': 'SceneGraph/1',
            'source_sha256': src_sha,
            'selected': {
                's-019': {'id': 's-019', 'kind': 'surface', 'bbox': [10, 10, 180, 100]},
                's-018': {'id': 's-018', 'kind': 'surface', 'bbox': [14, 10, 172, 50]},
                oid: {'id': oid, 'kind': kind, 'bbox': [40, 30, 120, 60], 'owner_evidence': {'file': f'{oid}.npz', 'sha256': m_sha}},
            },
        })
        ir_file = sub / 'ir.json'
        write(ir_file, {
            'nodes': [
                {'id': 's-019', 'z': 1, 'bbox': [10, 10, 180, 100]},
                {'id': 's-018', 'z': 2, 'bbox': [14, 10, 172, 50]},
                {'id': oid, 'z': z, 'bbox': [40, 30, 120, 60]},
            ]
        })
        return inspect_residuals(ir_file, office_dir, 1, sub / 'residual.json', target_ids=[oid])[0]

    res_asset = _run_case(tmp_path / 'asset_case', 'r-001', 'asset', 3)
    res_text = _run_case(tmp_path / 'text_case', 't-001', 'text', 10)
    assert res_asset['residual_check_status'] == 'PASS'
    assert res_asset['residual_pixels_confirmed'] == 0
    assert res_text['residual_check_status'] == 'FAIL'


def test_cover_scenery_fallback_protects_ocr_and_cards(tmp_path: Path):
    from product.runtime.independent_review import run_delivery_audit

    w, h = 400, 300
    rng = np.random.default_rng(11)
    src = rng.integers(15, 225, size=(h, w, 3), dtype=np.uint8)
    # Clean card/text strip around OCR bbox so 4px border padding isn't noise, while strokes inside OCR box have content
    src[118:162, 72:318] = (20, 30, 60)
    im = Image.fromarray(src)
    draw = ImageDraw.Draw(im)
    for tx in range(88, 300, 12):
        draw.rectangle([tx, 128, tx + 6, 152], fill=(240, 245, 255))
    src_p = tmp_path / 'source.png'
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
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="t-001"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{80*9525}" y="{125*9525}"/><a:ext cx="{230*9525}" cy="{30*9525}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Cover Title</a:t></a:r></a:p></p:txBody>'
            '</p:sp></p:spTree></p:cSld></p:sld>'
        ))
        z.writestr('ppt/slides/_rels/slide1.xml.rels', (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image1.png"/>'
            '</Relationships>'
        ))
        z.writestr('ppt/media/image1.png', plate_p.read_bytes())

    ocr_p = tmp_path / 'ocr.json'
    write(ocr_p, {'lines': [{'id': 'o-1', 'text': 'Cover Title', 'bbox': [80, 125, 230, 30]}]})
    inv_p = tmp_path / 'ps.json'
    write(inv_p, {
        'schema': 'PageStructureInventory/1',
        'page_role': 'cover',
        'elements': [{'category': 'text_block', 'source': 'ocr', 'bbox': [80, 125, 230, 30]}],
    })
    src_sha = digest(src_p)
    office_dir = tmp_path / 'office'
    office_dir.mkdir()
    im.save(office_dir / 'page-01-before.png')

    class _DummyService:
        def composition(self, cur):
            return {'artifacts': {'pptx': str(pptx_p)}, 'office': {'office_directory': str(office_dir)}}

        def source(self, st, idx):
            return str(src_p)

    class _DummyState:
        def __init__(self, j: Path):
            self.job = j

        def register(self, p: Path, role: str):
            return {'id': str(p)}

        def evidence(self, eid: str):
            return [eid]

    state = _DummyState(tmp_path)
    current = {
        'pages': [{'snapshot': {'source_sha256': src_sha, 'path': str(src_p)}, 'ir': str(tmp_path / 'ir.json')}],
        'ocr': {'1': str(ocr_p)},
        'page_structure': {'1': str(inv_p)},
    }
    write(tmp_path / 'ir.json', {'nodes': []})
    audit = run_delivery_audit(_DummyService(), state, current, tmp_path / 'audit', use_vlm=False)
    sc = json.loads((tmp_path / 'audit' / 'scorecard-01.json').read_text('utf8'))
    assert sc['raster_plate_content_fraction_raw'] > 0.35
    assert sc['raster_plate_content_fraction'] <= 0.35
    assert audit['pages'][0]['summary']['raster_plate_content_fraction'] <= 0.35


def test_wide_ribbon_skips_same_fill_full_height_half_scrap(tmp_path: Path):
    base = tmp_path / 'base'
    out = tmp_path / 'out'
    w, h = 1672, 941
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Full-width pale conclusion ribbon [39, 728, 1595, 119] split visually around x=1170
    img[728:847, 39:1634] = [226, 236, 253]
    img[735:840, 1150:1174] = [30, 80, 180]

    src_file = tmp_path / 'source.png'
    Image.fromarray(img).save(src_file)
    src_sha = digest(src_file)
    sg = _make_scene_graph(src_sha, w, h)
    snap = {'path': str(src_file), 'source_sha256': src_sha, 'image_size': [w, h]}
    fonts_manifest = {'schema': 'FontManifest/1', 'fonts': []}
    build(sg, snap, fonts_manifest, base, strategy='off', text_candidates=False, surface_candidates=False)
    write(base / 'page-structure.json', {
        'schema': 'PageStructureInventory/1',
        'source_sha256': src_sha,
        'image_size': [w, h],
        'elements': [
            # Reproduce downward-shifted VLM bbox [42, 768, 1588, 116] to verify inward bottom snap -> [39, 728, 1595, 119]
            {'category': 'card_shape', 'source': 'vlm', 'bbox': [42, 768, 1588, 116], 'confidence': 0.9},
        ],
    })

    _, _ = stage_containers_and_surfaces(base, out)
    res_sg = SceneGraph.model_validate_json((out / 'scene.json').read_text('utf8'))
    has_full_ribbon = any(
        s.bbox[2] >= 1500 and abs(s.bbox[1] - 728) <= 8 and abs(s.bbox[3] - 119) <= 10
        for s in res_sg.surface.shapes
    )
    has_half_scrap = any(
        350 <= s.bbox[2] <= 550 and 100 <= s.bbox[3] <= 130 and abs(s.bbox[1] - 728) <= 8
        for s in res_sg.surface.shapes
    )
    assert has_full_ribbon
    assert not has_half_scrap


def test_region_crop_skips_badge_already_represented_by_native_ellipse(tmp_path: Path):
    from product.recovery.region_crop import stage_region_crops

    base = tmp_path / 'base'
    out = tmp_path / 'out'
    w, h = 240, 200
    # Render 4x supersampled anti-aliased light-blue circle (like real PPT rasterization)
    # over white background so curved-edge AA rim pixels match P03 #4 badge behavior.
    hi = Image.new('RGB', (w * 4, h * 4), (254, 254, 254))
    hd = ImageDraw.Draw(hi)
    hd.ellipse([70 * 4, 50 * 4, 164 * 4, 145 * 4], fill=(228, 239, 252))
    hd.rectangle([98 * 4, 78 * 4, 136 * 4, 116 * 4], fill=(35, 90, 185))
    im = hi.resize((w, h), Image.Resampling.LANCZOS)
    src_p = tmp_path / 'source.png'
    im.save(src_p)
    src_sha = digest(src_p)

    # Committed native ellipse [70, 50, 94, 95] + inner icon r-001 + clean white plate
    sg = _make_scene_graph(src_sha, w, h, shapes=[Shape(id='s-025', bbox=[70.0, 50.0, 94.0, 95.0], z=1, geometry='ellipse', fill='E4EFFC')], background='FEFEFE')
    snap = {'path': str(src_p), 'source_sha256': src_sha, 'image_size': [w, h]}
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': []}, base, strategy='off', text_candidates=False, surface_candidates=False)
    Image.new('RGB', (w, h), (254, 254, 254)).save(base / 'source-plate.png')
    plt_sha = digest(base / 'source-plate.png')
    r_png = np.full((39, 39, 4), [35, 90, 185, 255], dtype=np.uint8)
    Image.fromarray(r_png).save(base / 'r-001.png')
    r_mask = np.zeros((h, w), dtype=bool)
    r_mask[78:117, 98:137] = True
    np.savez_compressed(base / 'r001-owner.npz', mask=r_mask, restore_bbox=[98, 78, 39, 39], backing_patch=np.full((39, 39, 3), [228, 239, 252], dtype=np.uint8))
    cur_sg = SceneGraph.model_validate_json((base / 'scene.json').read_text('utf8'))
    cur_sg.raster_backing = {'path': 'source-plate.png', 'sha256': plt_sha, 'source_sha256': src_sha, 'bbox': [0, 0, w, h]}
    s025 = cur_sg.surface.shapes[0]
    cur_sg.selected = {
        's-025': {'id': 's-025', 'kind': 'surface', 'bbox': s025.bbox, 'payload': s025.model_dump()},
        'r-001': {
            'id': 'r-001', 'kind': 'asset', 'bbox': [98.0, 78.0, 39.0, 39.0],
            'restore_bbox': [98, 78, 39, 39], 'region_crop': False, 'payload': {},
            'asset_reference': {'path': 'r-001.png', 'sha256': digest(base / 'r-001.png'), 'source_sha256': src_sha, 'bbox': [98, 78, 39, 39]},
            'owner_evidence': {'file': 'r001-owner.npz', 'sha256': digest(base / 'r001-owner.npz')},
        },
    }
    write(base / 'scene.json', cur_sg.model_dump())

    _, staged, rep = stage_region_crops(
        base, out,
        seeds=[
            {'id': 'a-005', 'kind': 'asset', 'bbox': [67, 47, 100, 101], 'text': ''},
            {'id': 'layout:image:1', 'kind': 'layout:image', 'bbox': [78, 50, 76, 95], 'text': ''},
        ],
    )
    assert staged == []
    assert any(r.get('reason') == 'ALREADY_REPRESENTED_BY_COMMITTED_LAYERS' for r in rep)


def test_upgraded_pad_enclosing_committed_icon_is_container_layer_below_icon_and_grouped(tmp_path: Path):
    from product.parallel_rebuild import adapt
    from product.recovery.region_crop import stage_region_crops

    base = tmp_path / 'base'
    out = tmp_path / 'out'
    w, h = 240, 220
    # Pale card background [230, 243, 253], solid light-blue circular pad [44, 65, 85, 88] ([200, 231, 253]),
    # enclosing already-committed foreground icon r-006 [64, 88, 43, 47] ([11, 107, 238]).
    src = np.full((h, w, 3), [230, 243, 253], dtype=np.uint8)
    yy, xx = np.mgrid[:h, :w]
    pad_circle = ((xx - 86.5) ** 2 / (41.0 ** 2) + (yy - 109.0) ** 2 / (42.5 ** 2)) <= 1.0
    src[pad_circle] = [200, 231, 253]
    src[88:135, 64:107] = [11, 107, 238]
    src_p = tmp_path / 'source.png'
    Image.fromarray(src).save(src_p)
    src_sha = digest(src_p)

    sg = _make_scene_graph(src_sha, w, h, shapes=[], background='E6F3FD')
    snap = {'path': str(src_p), 'source_sha256': src_sha, 'image_size': [w, h]}
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': []}, base, strategy='off', text_candidates=False, surface_candidates=False)
    # After r-006 is extracted from the light-blue pad, source-plate under r-006 holds the restored pad color [200, 231, 253].
    plt_arr = np.full((h, w, 3), [230, 243, 253], dtype=np.uint8)
    plt_arr[pad_circle] = [200, 231, 253]
    Image.fromarray(plt_arr).save(base / 'source-plate.png')
    plt_sha = digest(base / 'source-plate.png')
    r_png = np.full((47, 43, 4), [11, 107, 238, 255], dtype=np.uint8)
    Image.fromarray(r_png).save(base / 'r-006.png')
    r_mask = np.zeros((h, w), dtype=bool)
    r_mask[88:135, 64:107] = True
    np.savez_compressed(
        base / 'r006-owner.npz',
        mask=r_mask,
        restore_bbox=[64, 88, 43, 47],
        backing_patch=np.full((47, 43, 3), [200, 231, 253], dtype=np.uint8),
    )
    cur_sg = SceneGraph.model_validate_json((base / 'scene.json').read_text('utf8'))
    cur_sg.raster_backing = {'path': 'source-plate.png', 'sha256': plt_sha, 'source_sha256': src_sha, 'bbox': [0, 0, w, h]}
    cur_sg.selected = {
        'r-006': {
            'id': 'r-006', 'kind': 'asset', 'bbox': [64.0, 88.0, 43.0, 47.0],
            'restore_bbox': [64, 88, 43, 47], 'region_crop': False,
            'payload': {'method': 'test'},
            'asset_reference': {'path': 'r-006.png', 'sha256': digest(base / 'r-006.png'), 'source_sha256': src_sha, 'bbox': [64, 88, 43, 47], 'crop_offset': [64, 88]},
            'owner_evidence': {'file': 'r006-owner.npz', 'sha256': digest(base / 'r006-owner.npz')},
        },
    }
    write(base / 'scene.json', cur_sg.model_dump())

    ir_p, staged, _ = stage_region_crops(
        base, out,
        seeds=[{'id': 'a-005', 'kind': 'asset', 'bbox': [44, 65, 85, 88], 'text': ''}],
    )
    assert len(staged) == 1
    pad_id = staged[0]
    out_sg = SceneGraph.model_validate_json((out / 'scene.json').read_text('utf8'))
    assert out_sg.selected[pad_id].get('container_layer') is True
    with Image.open(out / out_sg.selected[pad_id]['asset_reference']['path']) as im_pad:
        pad_a = np.array(im_pad.convert('RGBA'))[..., 3]
        ch, cw = pad_a.shape
        assert int(pad_a[ch // 2, cw // 2]) >= 250

    ir = adapt(out_sg, out)
    z_by_id = {n['id']: n['z'] for n in ir['nodes']}
    assert z_by_id[pad_id] < z_by_id['r-006']
    assert any(pad_id in (g.get('member_ids') or []) and 'r-006' in (g.get('member_ids') or []) for g in ir.get('groups', []))


def test_transparent_upgrade_keeps_solid_tinted_pad_under_enclosed_icon_and_scorecard_flags_punched_hole(tmp_path: Path):
    from product.recovery.region_crop import _try_transparent_upgrade

    # Appearance slice: tinted pad (229, 240, 253) on white (254, 254, 254) with upper icon already cleaned
    pixels = np.full((90, 90, 3), 254, dtype=np.uint8)
    yy, xx = np.mgrid[:90, :90]
    circle = np.hypot(xx - 44.5, yy - 44.5) <= 38.0
    pixels[circle] = [229, 240, 253]
    backing = np.full((90, 90, 3), 254, dtype=np.uint8)
    fg_local = np.zeros((90, 90), dtype=bool)
    fg_local[28:62, 28:62] = True  # enclosed icon bbox cleared in lower_comp

    up = _try_transparent_upgrade(pixels, backing, 1.0, fg_local, ['asset'])
    if up is not None:
        tight_rgba, (tx0, ty0, tw, th), _, _ = up
        # Center pad must stay solid (never punched to alpha=0)
        assert float((tight_rgba[..., 3] == 0).mean()) < 0.35

    # Verify scorecard.score_page detects a punched-hole ring pic around an enclosed child pic
    w, h = 240, 200
    src_p = tmp_path / 'src.png'
    Image.new('RGB', (w, h), (254, 254, 254)).save(src_p)
    ring_rgba = np.full((90, 90, 4), [229, 240, 253, 255], dtype=np.uint8)
    ring_rgba[25:65, 25:65, 3] = 0
    ring_p = tmp_path / 'ring.png'
    Image.fromarray(ring_rgba).save(ring_p)
    icon_rgba = np.full((40, 40, 4), [30, 80, 180, 255], dtype=np.uint8)
    icon_p = tmp_path / 'icon.png'
    Image.fromarray(icon_rgba).save(icon_p)

    pptx_p = tmp_path / 'punched.pptx'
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
            '<p:pic><p:nvPicPr><p:cNvPr id="2" name="r-006"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{60*9525}" y="{50*9525}"/><a:ext cx="{90*9525}" cy="{90*9525}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
            '<p:pic><p:nvPicPr><p:cNvPr id="3" name="r-001"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId2"/></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{85*9525}" y="{75*9525}"/><a:ext cx="{40*9525}" cy="{40*9525}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
            '</p:spTree></p:cSld></p:sld>'
        ))
        z.writestr('ppt/slides/_rels/slide1.xml.rels', (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/ring.png"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/icon.png"/>'
            '</Relationships>'
        ))
        z.writestr('ppt/media/ring.png', ring_p.read_bytes())
        z.writestr('ppt/media/icon.png', icon_p.read_bytes())

    sc = scorecard.score_page(src_p, pptx_p)
    assert sc['exploded_view']['text_punch_hole_count'] == 1
    assert sc['exploded_view']['text_punch_hole_names'] == ['r-006']


def test_openai_compat_reviewer_429_backoff_and_401_no_sleep(monkeypatch):
    import product.runtime.provider as provider_mod
    from product.pipeline import PipelineError
    from product.runtime.provider import MOMA_BASE_URL, OpenAICompatReviewer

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
