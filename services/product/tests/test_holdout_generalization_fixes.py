import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import httpx

from product import pipeline
from product.contracts import intersection
from product.materialize import digest
from product.parallel_text_candidates import peer_protection
from product.recovery.container_stage import attach_card_groups
from product.recovery.region_crop import _submask_any
from product.runtime.batch_backbone import _split_pill_divider_ocr_lines, _detect_embedded_ui_frames
from product.runtime.runner import OpenCodeClient


def test_compose_objects_handles_connector_shapes_without_batch_mismatch(tmp_path):
    """P0-1: `*Connector*` (`<p:cxnSp>`) bypasses batch merge mismatch cleanly via compose_objects.mjs."""
    w, h = 480, 270
    src_path = tmp_path / 'source.png'
    plate_path = tmp_path / 'source-plate.png'
    Image.new('RGB', (w, h), (254, 254, 254)).save(src_path)
    Image.new('RGBA', (w, h), (254, 254, 254, 255)).save(plate_path)
    ir = {
        'schema_version': '0.1',
        'source_image': 'source.png',
        'source_sha256': digest(src_path),
        'canvas': {'source_px': [w, h], 'target_px': [w, h]},
        'background': {'color': 'FEFEFE'},
        'review_status': 'needs_review',
        'review_notes': [],
        'evidence': [
            {'id': 'ev-plate', 'kind': 'shape', 'bbox': [0, 0, w, h]},
            {'id': 'ev-conn', 'kind': 'shape', 'bbox': [60, 120, 140, 20]},
        ],
        'assets': [
            {'id': 'a-plate', 'path': 'source-plate.png', 'purpose': 'module', 'sha256': digest(plate_path), 'contains_evidence_ids': []},
        ],
        'unresolved_evidence_ids': [],
        'nodes': [
            {'id': 'source-plate', 'type': 'image', 'bbox': [0, 0, w, h], 'z': 0, 'asset_id': 'a-plate', 'evidence_ids': ['ev-plate']},
            {'id': 's-001', 'type': 'shape', 'geometry': 'straightConnector1', 'bbox': [60, 120, 140, 4], 'z': 1,
             'fill': 'none', 'line': {'color': '2563EB', 'width_pt': 2.0, 'tail_end': 'triangle'}, 'evidence_ids': ['ev-conn']},
        ],
        'groups': [],
    }
    ir_file = tmp_path / 'slideir.json'
    manifest = tmp_path / 'manifest.json'
    out_dir = tmp_path / 'composed'
    ir_file.write_text(json.dumps(ir), encoding='utf-8')
    manifest.write_text(json.dumps([str(ir_file)]), encoding='utf-8')
    entry = Path(__file__).resolve().parents[1] / 'compose_objects.mjs'
    proc = subprocess.run(['node', str(entry), str(manifest), str(out_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout[proc.stdout.find('{'):])
    assert payload['slide_count'] == 1
    assert 'pptx' in payload
    pptx = Path(payload['pptx'])
    with ZipFile(pptx) as package:
        slide = ET.fromstring(package.read('ppt/slides/slide1.xml'))
        assert any(node.get('name') == 's-001' for node in slide.findall('.//{*}cxnSp/{*}nvCxnSpPr/{*}cNvPr'))
    quality = json.loads(Path(payload['quality']).read_text('utf-8'))
    receipt = (pipeline.ROOT / quality['validation_receipt']).resolve()
    assert json.loads(receipt.read_text('utf-8'))['finalSha256'] == digest(pptx)
    assert not receipt.is_relative_to(pptx.parent)
    if not out_dir.is_relative_to(pipeline.ROOT):
        assert receipt.is_relative_to(out_dir)


def test_runner_nudge_uses_opencode_prompt_endpoint(tmp_path):
    """P0-2: `_run` session nudge posts to `/prompt` (not GET-only `/message`)."""
    from product.materialize import write
    from product.runtime import runner
    from product.runtime.state import RuntimeState

    job = tmp_path / 'job'
    (job / 'inputs').mkdir(parents=True)
    img = job / 'inputs/01.png'
    Image.new('RGB', (64, 64), 'white').save(img)
    (job / 'request.json').write_text(json.dumps({
        'sources': ['01.png'],
        'host_stage0': True,
        'runtime_seconds': 300,
    }), encoding='utf-8')
    st = RuntimeState(job)
    write(st.root / 'state.json', {'version': 0, 'pages': [], 'candidates': {}, 'status': 'RUNNING'})
    ws = job / 'agent'
    ws.mkdir()

    calls = []

    class _FakeClient:
        def verify(self):
            return {'version': runner.PINNED_VERSION}

        def request(self, method, route, **kw):
            calls.append((method, route, kw))
            if route == '/api/mcp':
                return {'data': [{'name': 'image2ppt', 'status': {'status': 'connected'}}]}
            if route.endswith('/prompt') and 'paused' in (kw.get('json') or {}).get('text', ''):
                write(st.root / 'state.json', {'version': 1, 'pages': [], 'candidates': {}, 'status': 'SUCCEEDED'})
                (job / 'runtime/agent-result.json').write_text(json.dumps({'status': 'SUCCEEDED'}), encoding='utf-8')
                return {}
            return {}

    import unittest.mock as mock
    with mock.patch.object(runner, 'prepare_workspace', return_value=ws):
        res = runner._run(job, client=_FakeClient())
    assert res['status'] == 'SUCCEEDED'
    post_routes = [r for m, r, _ in calls if m == 'POST']
    assert all('/message' not in r for r in post_routes)
    nudge_posts = [(r, k['json']) for m, r, k in calls if m == 'POST' and r.endswith('/prompt') and 'paused' in k['json']['text']]
    assert len(nudge_posts) == 1
    assert 'compose_delivery -> audit_delivery -> finalize_job' in nudge_posts[0][1]['text']
    assert nudge_posts[0][1]['files'] == []


def test_pill_divider_ocr_split_preserves_marked_fields():
    """P1-1: `_split_pill_divider_ocr_lines` splits multi-segment pill bars separated by thin divider strokes."""
    arr = np.full((60, 320, 3), 240, dtype=np.uint8)
    # 3 dark ink glyph blocks separated by wide gaps and thin lighter vertical bars
    arr[18:42, 20:70] = 25
    arr[16:44, 95:97] = 150
    arr[18:42, 122:175] = 25
    arr[16:44, 200:202] = 150
    arr[18:42, 226:285] = 25
    ocr = {
        'lines': [
            {'id': 'l1', 'text': '应用展示丨身份认证丨待办汇聚', 'bbox': [16.0, 14.0, 275.0, 32.0], 'score': 0.96},
        ]
    }
    changed = _split_pill_divider_ocr_lines(arr, ocr)
    assert changed is True
    assert [r['text'] for r in ocr['lines']] == ['应用展示', '身份认证', '待办汇聚']
    assert [r['id'] for r in ocr['lines']] == ['l1__s1', 'l1__s2', 'l1__s3']
    # Verify tight sub-boxes avoid overlap with divider columns
    assert ocr['lines'][0]['bbox'][0] + ocr['lines'][0]['bbox'][2] <= 80
    assert ocr['lines'][1]['bbox'][0] >= 115


def test_active_resolved_peer_uses_tight_mask_instead_of_padded_rect(tmp_path):
    """P1-1: `peer_protection` exempts active RESOLVED peers from coarse pad=1 OCR blocking."""
    source = np.full((80, 140, 3), 245, dtype=np.uint8)
    source[15:30, 20:70] = 20
    source[34:49, 22:72] = 20
    (tmp_path / 'runtime-ocr-protection.json').write_text(json.dumps({
        'source_sha256': 'src',
        'lines': [
            {'id': 'l1', 'bbox': [18, 13, 54, 19], 'text': '燃气'},
            {'id': 'l2', 'bbox': [20, 32, 54, 19], 'text': '风险排查'},
        ],
    }), encoding='utf-8')
    graph = SimpleNamespace(
        source_sha256='src',
        text=SimpleNamespace(
            texts=[
                SimpleNamespace(id='t1', bbox=[18, 13, 54, 19]),
                SimpleNamespace(id='t2', bbox=[20, 32, 54, 19]),
            ],
            members={'t1': ['l1'], 't2': ['l2']},
        ),
        asset=SimpleNamespace(objects=[]),
        surface=SimpleNamespace(shapes=[]),
        ownership={'t1': 'RESOLVED', 't2': 'RESOLVED'},
        relations=[],
    )
    prot = peer_protection(graph.text.texts[0], graph, source, np.zeros((80, 140), bool), baseline_directory=tmp_path)
    # White gap pixel just outside l2's tight ink inside l2's padded rect (y=31, x=21) is NOT falsely blocked!
    assert prot[31, 21] == False
    # Actual ink of l2 (y=36, x=25) IS still protected!
    assert prot[36, 25] == True


def test_attach_card_groups_skips_multi_card_wrappers_and_groups_leaf_cards():
    """P2-2: `attach_card_groups` groups leaf cards (including 2-zone header+card) and leaves section wrappers ungrouped."""
    selected = {
        's-wrapper': {'kind': 'surface', 'bbox': [20, 150, 760, 240], 'payload': {'geometry': 'roundRect'}},
        's-card1': {'kind': 'surface', 'bbox': [30, 170, 340, 180], 'payload': {'geometry': 'roundRect'}},
        's-hdr1': {'kind': 'surface', 'bbox': [30, 170, 340, 48], 'payload': {'geometry': 'roundRect'}},
        'a-001': {'kind': 'asset', 'bbox': [45, 230, 40, 40]},
        't-001': {'kind': 'text', 'bbox': [95, 180, 180, 28]},
        's-card2': {'kind': 'surface', 'bbox': [400, 170, 340, 180], 'payload': {'geometry': 'roundRect'}},
        't-002': {'kind': 'text', 'bbox': [420, 190, 150, 28]},
    }
    attach_card_groups(selected, (1672, 941))
    assert 'move_members' not in selected['s-wrapper']
    assert 'move_members' not in selected['s-hdr1']
    assert set(selected['s-card1']['move_members']) == {'s-card1', 's-hdr1', 'a-001', 't-001'}
    assert set(selected['s-card2']['move_members']) == {'s-card2', 't-002'}


def test_compile_pages_retries_transient_vulkan_and_node_realloc(tmp_path, monkeypatch):
    """Compiler helper retries Vulkan AllocImageMemory and Node Realloc OOM up to 2 retries without sleeping in tests."""
    import pytest
    monkeypatch.setattr(pipeline, 'compiler_runtime', lambda: (tmp_path, 'node'))
    monkeypatch.setattr(pipeline, '_COMPILE_RETRY_PAUSE_S', 0.0)
    monkeypatch.setattr(pipeline, '_compiled_artifacts', lambda *args: {'pptx': 'synthetic.pptx', 'preview': 'synthetic-preview'})
    monkeypatch.setattr(pipeline, 'verify_package', lambda *args: None)

    calls = []
    errors = [
        'Failed vulkan call. Error: -2, skgpu::VulkanMemory::AllocImageMemory\n[Error: Could not encode as png]',
        "validator: 'first-party-import',\n  exitCode: 134,\n  stderr: 'Assertion failed: !(n > 0) || (ret != nullptr)'",
    ]

    def invoke(command, **kwargs):
        idx = len(calls)
        calls.append(command)
        if idx < len(errors):
            kwargs['stderr'].write(errors[idx])
            return SimpleNamespace(returncode=1)
        kwargs['stdout'].write('{}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline.subprocess, 'run', invoke)
    output = tmp_path / 'compile-transient'
    assert pipeline.compile_pages([], output, [])['pptx'] == 'synthetic.pptx'
    assert len(calls) == 3
    assert json.loads((output / 'compile-retry-0.json').read_text('utf8'))['reason'] == 'vulkan_image_memory'
    assert json.loads((output / 'compile-retry-1.json').read_text('utf8'))['reason'] == 'node_realloc_oom'
    assert (output / 'compiler-attempt-0.stderr').exists()
    assert (output / 'compiler-attempt-1.stderr').exists()

    bad_calls = []

    def invoke_bad(command, **kwargs):
        bad_calls.append(command)
        kwargs['stderr'].write('fatal schema mismatch in input IR')
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(pipeline.subprocess, 'run', invoke_bad)
    bad_out = tmp_path / 'compile-nontransient'
    with pytest.raises(pipeline.PipelineError, match='fixed_compiler_failed'):
        pipeline.compile_pages([], bad_out, [])
    assert len(bad_calls) == 1
    assert not (bad_out / 'compile-retry-0.json').exists()


def test_submask_any_matches_full_canvas_slice():
    """Tight foreground sub-mask intersection helper matches full-canvas numpy mask slicing identically."""
    full = np.zeros((40, 60), dtype=bool)
    full[10:15, 20:30] = True
    entry = (20, 10, 10, 5, full[10:15, 20:30].copy())
    for box in ([0, 0, 20, 10], [30, 15, 10, 10], [18, 8, 2, 4], [25, 12, 8, 8], [22, 11, 2, 2]):
        x, y, w, h = box
        assert _submask_any(entry, box) is bool(full[y:y + h, x:x + w].any())


def test_office_bridge_unpack_streams_from_path_and_bytes(tmp_path):
    """Streaming Office packet unpack supports both Path inputs and in-memory bytes."""
    from product.runtime.office_bridge import pack, unpack

    src = tmp_path / 'src'
    (src / 'sub').mkdir(parents=True)
    (src / 'a.txt').write_text('alpha', 'utf8')
    (src / 'sub' / 'b.bin').write_bytes(b'\x00\x01\x02\x03' * 512)
    zpath = tmp_path / 'packet.zip'
    pack(src, zpath)

    out_path = tmp_path / 'out_from_path'
    unpack(zpath, out_path)
    out_bytes = tmp_path / 'out_from_bytes'
    unpack(zpath.read_bytes(), out_bytes)

    assert (out_path / 'a.txt').read_text('utf8') == 'alpha'
    assert (out_path / 'sub' / 'b.bin').read_bytes() == (src / 'sub' / 'b.bin').read_bytes()
    assert (out_bytes / 'a.txt').read_text('utf8') == 'alpha'
    assert (out_bytes / 'sub' / 'b.bin').read_bytes() == (src / 'sub' / 'b.bin').read_bytes()


def test_glyph_evidence_multi_color_and_border_exclusion():
    """multi_color captures dual-color foreground text while keeping 1px box borders out."""
    from product.parallel_fusion import glyph_evidence

    w, h = 160, 44
    src = np.full((h, w, 3), 250, dtype=np.uint8)
    # 1px top/bottom card border spanning full box width (must NOT trigger secondary ink capture)
    src[1, 2:w - 2] = [180, 195, 220]
    src[h - 2, 2:w - 2] = [180, 195, 220]
    # Primary dark slate left strokes + secondary vivid blue right strokes
    src[14:30, 18:22] = [30, 40, 55]
    src[14:30, 30:36] = [30, 40, 55]
    src[14:30, 72:78] = [20, 95, 215]
    src[14:30, 90:96] = [20, 95, 215]
    backing = np.full((h, w, 3), 250, dtype=np.uint8)

    certain_single, _ = glyph_evidence(src, [0, 0, w, h], '1E2837', backing, multi_color=False)
    certain_multi, _ = glyph_evidence(src, [0, 0, w, h], '1E2837', backing, multi_color=True)

    assert certain_single[20, 20] and not certain_single[20, 75]
    assert certain_multi[20, 20] and certain_multi[20, 75]
    assert not certain_multi[1, 40] and not certain_multi[h - 2, 40]


def test_voronoi_peer_protection_preserves_own_core_and_blocks_peer():
    """Tight 2-line neighbors use Voronoi midpoint rather than blocking each other's core ink."""
    from product.parallel_contracts import SceneGraph
    from product.peer_evidence import protection

    w, h = 140, 80
    src = np.full((h, w, 3), 250, dtype=np.uint8)
    # Two adjacent lines 3px apart vertically
    src[18:30, 20:90] = [20, 30, 45]
    src[33:45, 20:90] = [20, 30, 45]
    graph = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': '0' * 64,
        'image_size': [w, h],
        'transform': [1, 0, 0, 1, 0, 0],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1',
            'source_sha256': '0' * 64,
            'image_size': [w, h],
            'method_version': 'test',
            'styles': [{'id': 's1', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 14.0, 'bold': False, 'color': '141E2D'}],
            'texts': [
                {'id': 't1', 'text': 'Line One', 'bbox': [19, 17, 72, 14], 'style': 's1', 'z': 1},
                {'id': 't2', 'text': 'Line Two', 'bbox': [19, 32, 72, 14], 'style': 's1', 'z': 2},
            ],
            'members': {'t1': ['l1'], 't2': ['l2']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': '0' * 64, 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': '0' * 64, 'image_size': [w, h], 'method_version': 'test', 'background': 'FAFAFA', 'shapes': []},
        'ownership': {'t1': 'RESOLVED', 't2': 'RESOLVED'},
        'relations': [],
    })
    t1 = next(t for t in graph.text.texts if t.id == 't1')
    protected, context = protection(t1, graph, src, np.zeros((h, w), bool), purpose='both')
    # t1 core ink must remain unprotected so t1 can erase cleanly, while t2 core ink stays protected
    assert not protected[20:28, 30:80].any()
    assert protected[35:43, 30:80].all()
    assert context[35:43, 30:80].all()


def test_resolve_text_mask_evidence_edge_bullet_and_border_symmetry(tmp_path):
    """Edge centered bullet dot & thin top border are excluded deterministically in resolve_text_mask_evidence."""
    from product.parallel_contracts import SceneGraph
    from product.recovery.region_candidates import resolve_text_mask_evidence, adaptive_candidates
    from product.materialize import digest

    w, h = 180, 70
    src = np.full((h, w, 3), 248, dtype=np.uint8)
    # Text strokes inside bbox [34, 22, 110, 26]
    src[26:42, 42:46] = [24, 34, 48]
    src[26:42, 60:66] = [24, 34, 48]
    src[26:42, 85:92] = [24, 34, 48]
    # Left centered bullet dot just outside bbox in left 3px padding (x=31..34, y=32..36)
    src[32:36, 31:34] = [30, 100, 210]
    # Thin 1px border in top padding row (y=20, x=28..140)
    src[20, 28:140] = [190, 200, 215]

    src_path = tmp_path / 'src.png'
    Image.fromarray(src).save(src_path)
    sha = digest(src_path)
    graph = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': sha,
        'image_size': [w, h],
        'transform': [1, 0, 0, 1, 0, 0],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1',
            'source_sha256': sha,
            'image_size': [w, h],
            'method_version': 'test',
            'styles': [{'id': 's1', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 16.0, 'bold': False, 'color': '182230'}],
            'texts': [{'id': 't1', 'text': '公文审核', 'bbox': [34, 22, 110, 26], 'style': 's1', 'z': 1}],
            'members': {'t1': ['l1']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': sha, 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': sha, 'image_size': [w, h], 'method_version': 'test', 'background': 'F8F8F8', 'shapes': []},
        'ownership': {'t1': 'RESOLVED'},
        'relations': [],
    })
    rows = list(adaptive_candidates(graph, 't1', src_path, None, tmp_path / 'trials'))
    assert any(r['status'] == 'PRECHECK_PASS' for r in rows)

    box = [31, 19, 116, 32]
    ref = np.full((h, w, 3), 248, dtype=np.uint8)
    backing = np.full((32, 116, 3), 248, dtype=np.uint8)
    orig, eff_prot, comp = resolve_text_mask_evidence(
        src, box, '182230', 16.0, backing, np.zeros((h, w), bool), ref,
    )
    assert eff_prot[33, 32] and eff_prot[20, 60]
    assert orig[30, 44] and not orig[33, 32]
    assert comp.report['unassigned_contrast_pixels'] == 0


def test_parallel_candidate_stage_trims_minor_overlap_but_blocks_major_conflict(tmp_path):
    """Minor <=25% text-vs-text overlap trims cleanly; >25% overlap raises owner conflict."""
    from pathlib import Path
    import pytest
    from product.materialize import digest, write
    from product.parallel_candidate_contracts import PreflightResult, ReconstructionCandidate
    from product.parallel_candidate_stage import stage
    from product.parallel_contracts import SceneGraph
    from product.parallel_rebuild import array_sha
    from product.parallel_store import key

    w, h = 100, 60
    base_dir = tmp_path / 'base'
    base_dir.mkdir()
    src = np.full((h, w, 3), 250, dtype=np.uint8)
    Image.fromarray(src).save(base_dir / 'source.png')
    Image.fromarray(np.full((h, w, 4), 250, dtype=np.uint8)).save(base_dir / 'source-plate.png')
    src_sha = digest(base_dir / 'source.png')
    plate_sha = digest(base_dir / 'source-plate.png')

    m1 = np.zeros((h, w), dtype=bool)
    m1[10:20, 10:50] = True  # 400 px
    patch1 = np.full((10, 40, 3), 250, dtype=np.uint8)
    np.savez_compressed(base_dir / 't1-owner.npz', mask=m1, restore_bbox=[10, 10, 40, 10], backing_patch=patch1)
    np.savez_compressed(base_dir / 'editable-mask.npz', mask=m1)
    np.savez_compressed(base_dir / 'ownership.npz', ownership=m1.astype('uint8'), uncertain_text=np.zeros((h, w), bool))
    write(base_dir / 'ownership.json', {'map_sha256': digest(base_dir / 'ownership.npz')})
    rec1 = {
        'id': 't1', 'kind': 'text', 'bbox': [10, 10, 40, 10], 'state': 'STAGED',
        'source_sha256': src_sha, 'mask_sha256': array_sha(m1.astype('uint8')),
        'owner_evidence': {'file': 't1-owner.npz', 'sha256': digest(base_dir / 't1-owner.npz')},
    }
    write(base_dir / 'transactions.json', [rec1])
    write(base_dir / 'region-transactions.json', {})
    graph = SceneGraph.model_validate({
        'schema': 'SceneGraph/1', 'source_sha256': src_sha, 'image_size': [w, h], 'transform': [1, 0, 0, 1, 0, 0],
        'method_version': 'test',
        'raster_backing': {'path': 'source-plate.png', 'sha256': plate_sha, 'source_sha256': src_sha, 'bbox': [0, 0, w, h]},
        'text': {
            'schema': 'TextEvidence/1', 'source_sha256': src_sha, 'image_size': [w, h], 'method_version': 'test',
            'styles': [{'id': 's1', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 12.0, 'bold': False, 'color': '101010'}],
            'texts': [
                {'id': 't1', 'text': 'First', 'bbox': [10, 10, 40, 10], 'style': 's1', 'z': 1},
                {'id': 't2', 'text': 'Second', 'bbox': [10, 19, 40, 11], 'style': 's1', 'z': 2},
            ],
            'members': {'t1': ['l1'], 't2': ['l2']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': src_sha, 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': src_sha, 'image_size': [w, h], 'method_version': 'test', 'background': 'FAFAFA', 'shapes': []},
        'ownership': {'t1': 'RESOLVED', 't2': 'RESOLVED'},
        'relations': [],
        'selected': {'t1': rec1},
    })
    write(base_dir / 'scene.json', graph.model_dump())

    checks = {
        'source_binding': 'PASS', 'content_verification': 'PASS', 'owner_coverage': 'PASS',
        'protected_peer_integrity': 'PASS', 'background_proof': 'PASS', 'region_atomicity': 'PASS',
    }

    def _make_cand(name: str, y0: int, y1: int) -> Path:
        cdir = tmp_path / name
        cdir.mkdir()
        m = np.zeros((h, w), dtype=bool)
        m[y0:y1, 10:50] = True
        patch = np.full((y1 - y0, 40, 3), 250, dtype=np.uint8)
        np.savez_compressed(cdir / 'pixels.npz', mask=m, restore_bbox=[10, y0, 40, y1 - y0], bbox=[10, y0, 40, y1 - y0], patch=patch)
        write(cdir / 'payload.json', {'id': 't2', 'kind': 'text', 'payload': {'text': 'Second', 'bbox': [10, y1 - 11, 40, 11], 'style': 's1'}})
        cid = 'c-' + key([name, y0, y1])
        refs = {'pixels.npz': digest(cdir / 'pixels.npz'), 'payload.json': digest(cdir / 'payload.json')}
        cand = ReconstructionCandidate(
            candidate_id=cid, source_sha256=src_sha, scene_sha256=key(graph.model_dump()),
            region_id='r-t2', object_ids=['t2'], representation='NATIVE_TEXT', strategy='test',
            provenance={'version': 'test'}, status='PRECHECK_PASS', hard_gate='PASS', references=refs,
        )
        pref = PreflightResult(
            candidate_id=cid, status='PASS', checks=checks, unknown_pixels=0,
        )
        write(cdir / 'candidate.json', cand.model_dump(by_alias=True))
        write(cdir / 'preflight.json', pref.model_dump(by_alias=True))
        return cdir

    minor_cand = _make_cand('minor', 19, 30)  # overlap row 19 only (40/440 = 9.1%)
    stage(minor_cand, graph, base_dir, tmp_path / 'out_minor')
    staged_scene = json.loads((tmp_path / 'out_minor' / 'scene.json').read_text('utf8'))
    assert staged_scene['selected']['t2']['trimmed_owner_overlap_pixels'] == 40

    major_cand = _make_cand('major', 14, 30)  # overlap rows 14..19 (240/640 = 37.5% > 25%)
    with pytest.raises(ValueError, match='candidate conflicts with stable owner'):
        stage(major_cand, graph, base_dir, tmp_path / 'out_major')


def test_grouped_card_text_overflow_clamped_to_card_bbox(tmp_path):
    """Grouped card text widened slightly past card edge by edit_headroom clamps so group bbox equals card bbox."""
    from product.contracts import Shape
    from product.parallel_contracts import SceneGraph
    from product.parallel_rebuild import adapt
    from product.materialize import digest

    w, h = 500, 300
    src_path = tmp_path / 'source.png'
    Image.new('RGB', (w, h), (254, 254, 254)).save(src_path)
    src_sha = digest(src_path)
    plate_path = tmp_path / 'source-plate.png'
    Image.new('RGBA', (w, h), (254, 254, 254, 255)).save(plate_path)
    p_sha = digest(plate_path)
    card_box = [50.0, 100.0, 380.0, 140.0]
    shp = Shape(id='s-001', bbox=card_box, z=1, geometry='roundRect', fill='FEFEFE', line_color='DCE4F0', line_width_pt=0.75, corner_radius_px=8.0)
    graph = SceneGraph.model_validate({
        'schema': 'SceneGraph/1', 'source_sha256': src_sha, 'image_size': [w, h], 'transform': [1, 0, 0, 1, 0, 0],
        'method_version': 'test',
        'raster_backing': {'path': 'source-plate.png', 'sha256': p_sha, 'source_sha256': src_sha, 'bbox': [0, 0, w, h]},
        'text': {
            'schema': 'TextEvidence/1', 'source_sha256': src_sha, 'image_size': [w, h], 'method_version': 'test',
            'styles': [{'id': 'st1', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 20.0, 'bold': False, 'color': '222222'}],
            'texts': [{'id': 't-001', 'text': '支持信息整理与问题分析', 'bbox': [180.0, 170.0, 260.0, 34.0], 'style': 'st1', 'z': 2}],
            'members': {'t-001': ['l1']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': src_sha, 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': src_sha, 'image_size': [w, h], 'method_version': 'test', 'background': 'FEFEFE', 'shapes': [shp.model_dump()]},
        'ownership': {'t-001': 'RESOLVED', 's-001': 'RESOLVED'},
        'relations': [],
        'selected': {
            's-001': {'id': 's-001', 'kind': 'surface', 'bbox': card_box, 'card_move_group': True, 'move_members': ['s-001', 't-001']},
            't-001': {'id': 't-001', 'kind': 'text', 'bbox': [180.0, 170.0, 260.0, 34.0], 'restore_bbox': [178.0, 168.0, 240.0, 34.0]},
        },
    })
    ir = adapt(graph, tmp_path)
    tnode = next(n for n in ir['nodes'] if n['id'] == 't-001')
    assert tnode['bbox'][0] + tnode['bbox'][2] <= card_box[0] + card_box[2] + 1e-6


def test_multistop_gradient_tinted_borderless_and_two_zone_card():
    """Verify 4-stop 1D gradient, tinted parent contrast floor, bullet ellipse, and 2-zone card split."""
    from product.recovery.native_shapes import try_fit_native_shape_v2, try_fit_two_zone_vertical_card
    from product.recovery.container_stage import attach_card_groups

    # 1. Tinted parent rejects fill_vs_parent=4 borderless rect
    w, h = 200, 80
    plate_tint = np.full((h, w, 3), [226, 236, 253], dtype=np.uint8)
    par_tint = np.full((h, w, 3), [226, 236, 253], dtype=np.float64)
    plate_tint[8:-8, 12:-12] = [230, 238, 253]
    assert try_fit_native_shape_v2(plate_tint, [12, 8, 176, 64], par_tint[8:-8, 12:-12], [], np.zeros((64, 176), bool)) is None

    # 2. 4-stop non-affine horizontal gradient banner
    bw, bh = 300, 60
    par_grad = np.full((bh, bw, 3), [252, 253, 254], dtype=np.float64)
    xs = np.linspace(0.0, 1.0, bw)
    # Non-affine 4-stop gradient: affine residual exceeds tol_p95, triggering 4-stop 1D gradient
    r_ch = np.interp(xs, [0.0, 1 / 3, 2 / 3, 1.0], [0.0, 10.0, 65.0, 15.0])
    g_ch = np.interp(xs, [0.0, 1 / 3, 2 / 3, 1.0], [140.0, 210.0, 130.0, 195.0])
    b_ch = np.interp(xs, [0.0, 1 / 3, 2 / 3, 1.0], [230.0, 120.0, 215.0, 160.0])
    plate_grad = np.broadcast_to(np.stack([r_ch, g_ch, b_ch], axis=-1)[None, :, :], (bh, bw, 3)).astype(np.uint8).copy()
    fit_g = try_fit_native_shape_v2(plate_grad, [0, 0, bw, bh], par_grad, [], np.zeros((bh, bw), bool))
    assert fit_g is not None and fit_g['fill_gradient'] is not None
    assert len(fit_g['fill_gradient'].stops) == 4 and fit_g['fill_gradient'].angle_deg == 0.0

    # 3. 10x10 circular bullet fits as ellipse
    bul = np.full((10, 10, 3), 252, dtype=np.uint8)
    yy, xx = np.mgrid[:10, :10]
    bul[((xx - 4.5) ** 2 + (yy - 4.5) ** 2) <= 18.0] = [25, 105, 220]
    fit_b = try_fit_native_shape_v2(bul, [0, 0, 10, 10], np.full((10, 10, 3), 252, np.float64), [], np.zeros((10, 10), bool), cand_kind='bullet')
    assert fit_b is not None and fit_b['geometry'] == 'ellipse'

    # 4. 2-zone vertical card splits top blue header + white bottom body and stays one card group
    cw, ch = 260, 160
    card_img = np.full((ch + 20, cw + 20, 3), 250, dtype=np.uint8)
    card_img[10:64, 10:10 + cw] = [226, 237, 253]
    card_img[64:10 + ch, 10:10 + cw] = [253, 254, 255]
    card_img[10, 10:10 + cw] = [195, 212, 238]
    card_img[10 + ch - 1, 10:10 + cw] = [195, 212, 238]
    card_img[10:10 + ch, 10] = [195, 212, 238]
    card_img[10:10 + ch, 10 + cw - 1] = [195, 212, 238]
    tz = try_fit_two_zone_vertical_card(
        card_img, [10, 10, cw, ch], np.full((ch, cw, 3), 250, np.float64), np.zeros((ch, cw), bool)
    )
    assert tz is not None and len(tz) == 2
    assert tz[0]['bbox_offset_local'][3] == ch and tz[1]['bbox_offset_local'][3] < ch
    sel = {
        's-out': {'kind': 'surface', 'bbox': [10, 10, cw, ch], 'payload': {'geometry': tz[0]['geometry']}},
        's-hdr': {'kind': 'surface', 'bbox': [10, 10, cw, tz[1]['bbox_offset_local'][3]], 'payload': {'geometry': tz[1]['geometry']}},
        't-title': {'kind': 'text', 'bbox': [24, 20, 120, 24]},
    }
    attach_card_groups(sel, (1672, 941))
    assert sel['s-out'].get('card_move_group') is True
    assert set(sel['s-out']['move_members']) == {'s-out', 's-hdr', 't-title'}


def test_ruled_table_detector_wrapped_prose_left_markers_and_photo_seeds():
    """Verify ruled table detection, >26px wrapped prose merge, 78px left marker split, and plate photo seeding."""
    from product.recovery.marked_tables import detect_candidate_tables
    from product.runtime.batch_backbone import _merge_structural_ocr_items
    from product.recovery.region_crop import _discover_plate_photo_seeds
    from product.parallel_contracts import SceneGraph

    # 1. Ruled 3x3 table detection
    th, tw = 220, 420
    tbl = np.full((th, tw, 3), 255, dtype=np.uint8)
    for y in (20, 60, 100, 140, 180):
        tbl[y:y + 2, 20:380] = 180
    for x in (20, 140, 260, 380):
        tbl[20:182, x:x + 2] = 180
    ocr_rows = [
        {'id': f'l{r}_{c}', 'text': f'Cell{r}{c}', 'bbox': [x + 12, y + 10, 80, 20], 'score': 0.98}
        for r, y in enumerate((20, 60, 100, 140))
        for c, x in enumerate((20, 140, 260))
    ]
    cands = detect_candidate_tables(tbl, ocr_rows)
    assert len(cands) == 1 and cands[0]['route'] == 'table'

    # 2. Wrapped 28px prose merges, while list items with icons 65px left stay split
    w, h = 900, 300
    src = np.full((h, w, 3), 252, dtype=np.uint8)
    # 2-line prose at x=400, 28px size
    src[40:74, 400:780] = [30, 40, 50]
    src[78:112, 400:640] = [30, 40, 50]
    # 2 list items at x=120 with circle icons 65px to their left (x=55..75)
    src[152:174, 52:74] = [10, 160, 175]
    src[152:174, 120:260] = [30, 40, 50]
    src[186:208, 52:74] = [10, 160, 175]
    src[186:208, 120:260] = [30, 40, 50]

    items = [
        {'id': 'p1', 'ocr_line_id': 'o1', 'text': '辅助生成监测日报、异常摘要和检查', 'bbox': [400.0, 40.0, 380.0, 34.0], 'color_hex': '1E2832', 'est_size_px': 28.0, 'role': 'subtitle', 'bold': False},
        {'id': 'p2', 'ocr_line_id': 'o2', 'text': '记录，减少人工汇总。', 'bbox': [400.0, 78.0, 240.0, 34.0], 'color_hex': '1E2832', 'est_size_px': 28.0, 'role': 'subtitle', 'bold': False},
        {'id': 'i1', 'ocr_line_id': 'o3', 'text': '合同履约异常', 'bbox': [120.0, 152.0, 140.0, 22.0], 'color_hex': '1E2832', 'est_size_px': 20.0, 'role': 'body', 'bold': False},
        {'id': 'i2', 'ocr_line_id': 'o4', 'text': '资产处置问题', 'bbox': [120.0, 186.0, 140.0, 22.0], 'color_hex': '1E2832', 'est_size_px': 20.0, 'role': 'body', 'bold': False},
    ]
    merged, _ = _merge_structural_ocr_items(src, items, [])
    texts = [m['text'] for m in merged]
    assert '辅助生成监测日报、异常摘要和检查\n记录，减少人工汇总。' in texts
    assert '合同履约异常' in texts and '资产处置问题' in texts

    # 3. Unclaimed plate photo seed discovery ignores flat patches and finds rich photo
    pw, ph = 800, 450
    plate = np.full((ph, pw, 3), 252, dtype=np.uint8)
    plate[60:120, 40:260] = [18, 160, 185]  # flat header bar (must be ignored)
    yy, xx = np.mgrid[:120, :220]
    photo = np.stack([
        ((xx * 7 + yy * 3) % 256).astype(np.uint8),
        ((xx * 11 + yy * 5 + 80) % 256).astype(np.uint8),
        ((xx * 3 + yy * 13 + 160) % 256).astype(np.uint8),
    ], axis=-1)
    plate[150:270, 40:260] = photo
    graph = SceneGraph.model_validate({
        'schema': 'SceneGraph/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'transform': [1, 0, 0, 1, 0, 0],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'method_version': 'test', 'styles': [], 'texts': [], 'members': {}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'method_version': 'test', 'background': 'FCFCFC', 'shapes': []},
        'ownership': {}, 'relations': [], 'selected': {},
    })
    pseeds = _discover_plate_photo_seeds(plate, graph, [], [])
    assert len(pseeds) == 1
    assert pseeds[0]['kind'] == 'layout:image' and 38 <= pseeds[0]['bbox'][0] <= 44 and 148 <= pseeds[0]['bbox'][1] <= 154


def test_strip_edge_bullet_ocr_artifacts_and_dual_color_spans():
    """OCR artifact stripper removes unmatched leading bullets & trailing pipes while preserving valid paired parens."""
    from product.runtime.batch_backbone import _strip_edge_bullet_ocr_artifacts, _attach_dual_color_spans

    w, h = 360, 120
    src = np.full((h, w, 3), 252, dtype=np.uint8)
    # Row 1: bullet at x=12..17 + gap + text at x=24..140, y=14..36
    src[22:28, 12:17] = [20, 90, 210]
    src[16:34, 24:136] = [30, 35, 45]
    # Row 2: text + gap + trailing pipe at x=168..170, y=50..72
    src[52:70, 20:155] = [30, 35, 45]
    src[50:72, 168:170] = [120, 130, 140]
    # Row 3: dual-color heading at y=84..108: blue [20, 95, 215] then dark [25, 35, 48]
    src[86:106, 20:108] = [20, 95, 215]
    src[86:106, 114:280] = [25, 35, 48]

    ocr = {
        'lines': [
            {'id': 'l1', 'text': '）合同审查', 'bbox': [10, 14, 130, 24]},
            {'id': 'l2', 'text': '口径统一|', 'bbox': [18, 49, 155, 24]},
            {'id': 'l3', 'text': '（1）正常文本', 'bbox': [18, 14, 130, 24]},
        ]
    }
    assert _strip_edge_bullet_ocr_artifacts(src, ocr) is True
    assert ocr['lines'][0]['text'] == '合同审查'
    assert ocr['lines'][0]['bbox'][0] >= 22
    assert ocr['lines'][1]['text'] == '口径统一'
    assert ocr['lines'][1]['bbox'][0] + ocr['lines'][1]['bbox'][2] <= 160
    assert ocr['lines'][2]['text'] == '（1）正常文本'

    styles = [{'id': 's-01', 'role': 'subtitle', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 22.0, 'bold': True, 'color': '192330'}]
    style_lookup = {'s-01': styles[0]}
    items = [{'id': 't-1', 'text': '引领力：赋能政务工作', 'bbox': [18.0, 84.0, 266.0, 26.0], 'style': 's-01'}]
    _attach_dual_color_spans(src, items, styles, style_lookup, 'Arial', 'Arial')
    assert len(items[0].get('spans', [])) == 2
    assert items[0]['spans'][0]['text'] == '引领力：'
    assert items[0]['spans'][1]['text'] == '赋能政务工作'
    assert items[0]['spans'][0]['style'] != items[0]['spans'][1]['style']


def test_r3b_dual_color_aa_fringe_and_leading_bar_and_left_marker_column_guard():
    """Verify AA-fringe dual-color headings, leading colored vertical bar strip, and neighbor-column left-marker guard."""
    from product.runtime.batch_backbone import (
        _attach_dual_color_spans,
        _merge_structural_ocr_items,
        _strip_edge_bullet_ocr_artifacts,
    )

    w, h = 640, 260
    src = np.full((h, w, 3), 252, dtype=np.uint8)
    # 1. Dual-color title with anti-aliased fringe ([150,180,235] around dark/blue cores) at y=20..60
    src[26:52, 40:140] = [145, 175, 232]
    src[30:48, 44:136] = [20, 88, 200]
    src[26:52, 146:340] = [165, 165, 172]
    src[30:48, 150:336] = [32, 34, 42]
    styles = [{'id': 's-01', 'role': 'title', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 32.0, 'bold': True, 'color': '20222A'}]
    style_lookup = {'s-01': styles[0]}
    items = [{'id': 't-01', 'text': '引领力：在重点任务中担当作为', 'bbox': [36.0, 22.0, 308.0, 36.0], 'style': 's-01'}]
    _attach_dual_color_spans(src, items, styles, style_lookup, 'Arial', 'Arial')
    assert len(items[0].get('spans', [])) == 2
    assert items[0]['spans'][0]['text'] == '引领力：'
    assert items[0]['spans'][1]['text'] == '在重点任务中担当作为'

    # 2. Leading colored vertical bar misread as '1平台应用成效', while real '12个' stays intact
    src[80:114, 30:35] = [35, 100, 215]  # narrow blue vertical bar
    src[84:110, 42:180] = [30, 36, 52]   # dark title glyphs
    src[130:156, 30:110] = [30, 36, 52]  # real number text '12个'
    ocr = {
        'lines': [
            {'id': 'l1', 'text': '1平台应用成效', 'bbox': [28, 78, 156, 38]},
            {'id': 'l2', 'text': '12个', 'bbox': [28, 128, 84, 30]},
        ]
    }
    assert _strip_edge_bullet_ocr_artifacts(src, ocr) is True
    assert ocr['lines'][0]['text'] == '平台应用成效'
    assert ocr['lines'][0]['bbox'][0] >= 40
    assert ocr['lines'][1]['text'] == '12个'

    # 3. Adjacent column text + divider within 78px left must not block wrapped prose merge
    src[180:204, 150:220] = [30, 75, 180]
    src[208:232, 150:220] = [30, 75, 180]
    src[176:236, 252:254] = [190, 200, 220]  # vertical card divider
    src[180:202, 290:590] = [20, 22, 28]
    src[208:230, 290:470] = [20, 22, 28]
    prose_items = [
        {'id': 'l1', 'ocr_line_id': 'o1', 'text': '监管\n材料整理', 'bbox': [150.0, 180.0, 70.0, 52.0], 'color_hex': '1E4BB4', 'est_size_px': 21.0, 'role': 'subtitle', 'bold': True},
        {'id': 'p1', 'ocr_line_id': 'o2', 'text': '辅助生成监测日报、异常摘要和检查', 'bbox': [290.0, 180.0, 300.0, 22.0], 'color_hex': '14161C', 'est_size_px': 24.0, 'role': 'subtitle', 'bold': False},
        {'id': 'p2', 'ocr_line_id': 'o3', 'text': '记录，减少人工汇总。', 'bbox': [290.0, 208.0, 180.0, 22.0], 'color_hex': '14161C', 'est_size_px': 24.0, 'role': 'subtitle', 'bold': False},
    ]
    merged, _ = _merge_structural_ocr_items(src, prose_items, [])
    assert any(m['text'] == '辅助生成监测日报、异常摘要和检查\n记录，减少人工汇总。' for m in merged)


def test_r3b_outer_rim_peer_subtraction_and_thin_border_limit():
    """Stacked peer overlap strictly in outer 3px rim is subtracted and 300px thin card border is classified."""
    from product.recovery.region_candidates import resolve_text_mask_evidence

    w, h = 220, 120
    src = np.full((h, w, 3), 245, dtype=np.uint8)
    # Main text inside [40, 40, 100, 30], padded box = [37, 37, 106, 36]
    src[48:64, 52:128] = [20, 25, 35]
    # Thin bottom border spanning full 106px width x 3px (318px > 220px) inside padded box
    src[70:73, 37:143] = [160, 205, 248]
    # Peer glyph pixel peeking ONLY into row y=38 (outer 3px top rim, above y=40)
    src[38:39, 70:76] = [20, 25, 35]

    protected = np.zeros((h, w), dtype=bool)
    protected[37:39, 68:78] = True
    backing = np.full((36, 106, 3), 245, dtype=np.uint8)
    ref = np.full((h, w, 3), 245, dtype=np.float32)

    orig, ep, comp = resolve_text_mask_evidence(
        src, [37, 37, 106, 36], '141923', 18.0, backing, protected, ref
    )
    assert not (orig & protected).any()
    assert orig[52, 60]
    assert ep[71, 80]


def test_r3b_pill_not_homeplate_inset_two_zone_gradient_and_flush_photo_island():
    """Verify pill rejection as homePlate, inset 2-zone card, 4-stop gradient header, pale-blue white card, and texture photo."""
    from product.recovery.native_shapes import (
        _detect_preset_geometry,
        try_fit_native_shape_v2,
        try_fit_two_zone_vertical_card,
    )
    from product.recovery.region_crop import _discover_plate_photo_seeds
    from product.parallel_contracts import SceneGraph

    # 1. Rounded pill bar must NOT trigger homePlate
    ph, pw = 64, 320
    crop = np.full((ph, pw, 3), 227, dtype=np.float64)
    crop[:, :, 0], crop[:, :, 1], crop[:, :, 2] = 227.0, 236.0, 252.0
    par = np.full((ph, pw, 3), 254.0, dtype=np.float64)
    yy, xx = np.mgrid[:ph, :pw]
    r = 16.0
    for cy_c, cx_c, cond in [
        (r, r, (yy < r) & (xx < r)),
        (r, pw - 1 - r, (yy < r) & (xx > pw - 1 - r)),
        (ph - 1 - r, r, (yy > ph - 1 - r) & (xx < r)),
        (ph - 1 - r, pw - 1 - r, (yy > ph - 1 - r) & (xx > pw - 1 - r)),
    ]:
        out = cond & (((xx - cx_c) ** 2 + (yy - cy_c) ** 2) > r ** 2)
        crop[out] = par[out]
    assert _detect_preset_geometry(crop, par, np.zeros((ph, pw), dtype=bool)) is None

    # 2. P06-style inset white body inside solid light-blue outer roundRect
    ch, cw = 180, 320
    card_img = np.full((ch + 20, cw + 20, 3), 253, dtype=np.uint8)
    card_img[10:10 + ch, 10:10 + cw] = [221, 232, 252]
    # Trim 4 outer pixels around rounded corners
    card_img[10:15, 10:15] = 253
    card_img[10:15, 10 + cw - 5:10 + cw] = 253
    card_img[10 + ch - 5:10 + ch, 10:15] = 253
    card_img[10 + ch - 5:10 + ch, 10 + cw - 5:10 + cw] = 253
    # Inset lower body [pad=8, split_y=64..ch-8]
    card_img[10 + 64:10 + ch - 8, 18:10 + cw - 8] = [247, 249, 254]
    par_card = np.full((ch, cw, 3), 253, dtype=np.float64)
    pairs = try_fit_two_zone_vertical_card(card_img, [10, 10, cw, ch], par_card, np.zeros((ch, cw), dtype=bool))
    assert pairs is not None and len(pairs) == 2
    assert pairs[0]['bbox_offset_local'] == [0.0, 0.0, float(cw), float(ch)]
    assert pairs[1]['bbox_offset_local'][0] >= 6.0 and pairs[1]['bbox_offset_local'][1] >= 60.0

    # 3. 4-stop horizontal teal gradient header + white card on pale-blue canvas [241, 248, 254]
    gw, gh = 340, 60
    grad_plate = np.full((80, 380, 3), 253, dtype=np.uint8)
    xs = np.linspace(0.0, 1.0, gw)
    grad_plate[10:10 + gh, 20:20 + gw, 0] = np.clip(4 + 58 * (xs ** 1.3), 0, 255).astype(np.uint8)
    grad_plate[10:10 + gh, 20:20 + gw, 1] = np.clip(162 + 44 * xs, 0, 255).astype(np.uint8)
    grad_plate[10:10 + gh, 20:20 + gw, 2] = 172
    gfit = try_fit_native_shape_v2(grad_plate, [20, 10, gw, gh], np.full((gh, gw, 3), 253.0), [], np.zeros((gh, gw), dtype=bool))
    assert gfit is not None and gfit['fill_gradient'] is not None

    pale_plate = np.full((200, 260, 3), [241, 248, 254], dtype=np.uint8)
    pale_plate[20:180, 20:240] = [249, 251, 254]
    wfit = try_fit_native_shape_v2(
        pale_plate, [20, 20, 220, 160], np.broadcast_to(np.array([241.0, 248.0, 254.0]), (160, 220, 3)).copy(), [], np.zeros((160, 220), dtype=bool)
    )
    assert wfit is not None

    # 4. Flush framed photo attached to 1px card border must separate via texture-island pass
    pw, ph = 800, 500
    p_plate = np.full((ph, pw, 3), 252, dtype=np.uint8)
    # Outer 1px card border surrounding photo box
    p_plate[38:214, 24:254] = [200, 212, 232]
    p_plate[39:213, 25:253] = 252
    pyy, pxx = np.mgrid[:150, :220]
    p_photo = np.stack([
        ((pxx * 13 + pyy * 5) % 256).astype(np.uint8),
        ((pxx * 7 + pyy * 17 + 40) % 256).astype(np.uint8),
        ((pxx * 19 + pyy * 11 + 90) % 256).astype(np.uint8),
    ], axis=-1)
    p_plate[40:190, 25:245] = p_photo
    g_p = SceneGraph.model_validate({
        'schema': 'SceneGraph/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'transform': [1, 0, 0, 1, 0, 0],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'method_version': 'test', 'styles': [], 'texts': [], 'members': {}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': '0' * 64, 'image_size': [pw, ph], 'method_version': 'test', 'background': 'FCFCFC', 'shapes': []},
        'ownership': {}, 'relations': [], 'selected': {},
    })
    seeds = _discover_plate_photo_seeds(p_plate, g_p, [], [])
    assert any(
        22 <= s['bbox'][0] <= 30 and 38 <= s['bbox'][1] <= 46 and s['bbox'][2] >= 200 and 135 <= s['bbox'][3] <= 165
        for s in seeds
    )
