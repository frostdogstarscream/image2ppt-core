"""Regression tests for the 2.5D layered architecture, native OOXML extensions, and exploded-view gates."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from product import fonts, scorecard
from product.contracts import Shape, Style, Text
from product.parallel_contracts import AssetEvidence, SceneGraph, SurfaceEvidence, TextEvidence
from product.materialize import digest, write
from product.parallel_branches import snapshot
from product.parallel_rebuild import adapt, build
from product.runtime.compiler import compile_local
from product.runtime.service import RuntimeService
from product.parallel_pipeline import effective_texts

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'ppt-rebuild/src'))
from reconstruction import extract_rgba  # noqa: E402


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'PNG')
    return buf.getvalue()


def _build_pptx(path: Path, size: tuple[int, int], shapes: list[str], media: dict[str, bytes]) -> None:
    P = (
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    )
    EMU = 9525
    w, h = size
    rels = ''.join(f'<Relationship Id="{rid}" Type="image" Target="../media/{rid}.png"/>' for rid in media)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(
            'ppt/presentation.xml',
            f'<p:presentation {P}><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
            f'<p:sldSz cx="{w * EMU}" cy="{h * EMU}"/></p:presentation>',
        )
        z.writestr(
            'ppt/_rels/presentation.xml.rels',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="slide" Target="/ppt/slides/slide1.xml"/></Relationships>',
        )
        z.writestr(
            'ppt/slides/slide1.xml',
            f'<p:sld {P}><p:cSld><p:spTree><p:nvGrpSpPr/><p:grpSpPr/>{"".join(shapes)}</p:spTree></p:cSld></p:sld>',
        )
        z.writestr(
            'ppt/slides/_rels/slide1.xml.rels',
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        )
        for rid, data in media.items():
            z.writestr(f'ppt/media/{rid}.png', data)


def test_extract_rgba_solid_core_opaque_and_aa_ring_recomposes():
    bg = np.full((64, 80, 3), 255, dtype=np.uint8)
    src = bg.copy()
    mask = np.zeros((64, 80), dtype=bool)
    mask[12:52, 16:64] = True
    src[12:52, 16:64] = [238, 245, 252]  # 1px AA ring
    src[13:51, 17:63] = [220, 235, 250]  # solid pastel core

    rgba = extract_rgba(src, bg, mask)
    core_alpha = rgba[14:50, 18:62, 3]
    assert float((core_alpha == 255).mean()) == 1.0
    aa_alpha = rgba[12, 18:62, 3]
    assert (aa_alpha > 0).all() and (aa_alpha < 255).any()

    a = rgba[..., 3:4].astype(np.float64) / 255.0
    comp = a * rgba[..., :3].astype(np.float64) + (1.0 - a) * bg.astype(np.float64)
    mae = float(np.abs(comp - src.astype(np.float64)).mean())
    assert mae <= 1.0


def _make_job(tmp_path, monkeypatch, rgb_arr: np.ndarray):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    monkeypatch.setattr('product.layout_evidence.available', lambda: False)
    root = tmp_path / 'jobs'
    jid = 'a' * 32
    jdir = root / jid
    (jdir / 'inputs').mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_arr).save(jdir / 'inputs/01.png')
    write(jdir / 'request.json', {
        'sources': ['01.png'], 'orchestrator': 'opencode',
        'visual_review_backend': 'opencode', 'goal': 'editable 25d test',
    })
    return RuntimeService(root), jid, jdir


def test_container_25d_no_text_punch_hole_and_ghost_ban(tmp_path, monkeypatch):
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    monkeypatch.setattr(fonts, 'font_manifest', lambda texts: {'fonts': [rec]})

    w, h = 520, 240
    img = Image.new('RGBA', (w, h), (254, 254, 254, 255))
    draw = ImageDraw.Draw(img)
    # Chamfered banner with dashed internal divider so it stays a-c* container PNG
    draw.polygon([(30, 30), (470, 30), (490, 50), (490, 130), (50, 130), (30, 110)],
                 fill=(230, 240, 252, 255), outline=(25, 100, 200, 255))
    for yy in range(44, 118, 10):
        draw.line([(160, yy), (160, yy + 5)], fill=(35, 105, 205, 255), width=2)
    font = ImageFont.truetype(rec['file'], 18, index=rec['index'])
    draw.text((200, 68), 'Banner Intact Text', font=font, fill=(20, 50, 120, 255))
    tb = draw.textbbox((200, 68), 'Banner Intact Text', font=font)

    service, jid, jdir = _make_job(tmp_path, monkeypatch, np.array(img.convert('RGB')))
    ocr_data = {'lines': [{
        'id': 'o1', 'text': 'Banner Intact Text', 'score': 0.99,
        'bbox': [float(tb[0]), float(tb[1]), float(tb[2] - tb[0]), float(tb[3] - tb[1])],
    }]}
    monkeypatch.setattr(service, 'run_ocr', lambda st, c, d, *, page: (
        write(d / 'ocr.json', ocr_data),
        c.setdefault('ocr', {}).update({str(page): str(d / 'ocr.json')}),
        {'result': ocr_data})[2])

    prep = service.call('prepare_page_evidence', jid, idempotency_key='prep-25d-0001', page=1, run_layers=False)
    assert prep['status'] == 'PREPARED'
    batch = service.call(
        'batch_reconstruct_page', jid, idempotency_key='batch-25d-0001',
        page=1, include_assets=True, include_containers=True, use_inpaint=False, verify_office=False,
    )
    assert batch['status'] == 'STAGED_LOCAL'
    cand_ir = Path(service.state(jid).read()['candidates'][batch['candidate_id']]['ir'])
    ir_json = json.loads(cand_ir.read_text('utf8'))
    cont_imgs = [n for n in ir_json['nodes'] if n['type'] == 'image' and n['id'].startswith('a-c')]
    assert cont_imgs, 'expected chamfered banner with dashed divider to stage as a-c*'
    asset_path = cand_ir.parent / next(a['path'] for a in ir_json['assets'] if a['id'] == cont_imgs[0]['asset_id'])
    alpha = np.array(Image.open(asset_path).convert('RGBA'))[..., 3]
    cx, cy, cw, ch = [round(v) for v in cont_imgs[0]['bbox']]
    tx0 = max(0, round(tb[0] - cx)); ty0 = max(0, round(tb[1] - cy))
    tx1 = min(cw, round(tb[2] - cx)); ty1 = min(ch, round(tb[3] - cy))
    assert float((alpha[ty0:ty1, tx0:tx1] >= 200).mean()) >= 0.90, 'committed text must not punch alpha=0 hole in container PNG'

    # Ghost PNG pre-export sanitizer drops >=98% empty a-c* PNG
    ghost_png = cand_ir.parent / 'a-c99.png'
    g_arr = np.zeros((30, 30, 4), dtype=np.uint8)
    g_arr[0, 0] = [10, 20, 30, 255]
    Image.fromarray(g_arr).save(ghost_png)
    sg = SceneGraph.model_validate_json((cand_ir.parent / 'scene.json').read_text('utf8'))
    from product.object_contracts import ClosedObject
    sg.asset.objects.append(ClosedObject(
        id='a-c99', kind='decoration', bbox=[10, 10, 30, 30], layers=['l.png'], components=['whole'],
        parts=[{'name': 'whole', 'bbox': [10, 10, 30, 30], 'layers': ['l.png']}], exclusions=[], replaces=[],
        required_owners=[], text_policy='exclude_independent_text', intrinsic_text='', description='ghost', prompt_en='ghost',
    ))
    sg.ownership['a-c99'] = 'RESOLVED'
    sg.selected['a-c99'] = {
        'id': 'a-c99', 'kind': 'asset', 'container_layer': True, 'bbox': [10, 10, 30, 30],
        'payload': {'method': 'ghost'}, 'asset_reference': {'path': 'a-c99.png', 'sha256': digest(ghost_png), 'source_sha256': sg.source_sha256, 'bbox': [10, 10, 30, 30]},
    }
    san_ir = adapt(sg, cand_ir.parent)
    assert not any(n['id'] == 'a-c99' for n in san_ir['nodes'])


def test_global_voronoi_residual_clean_plate_recovers_blocked_texts(tmp_path, monkeypatch):
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    monkeypatch.setattr(fonts, 'font_manifest', lambda texts: {'fonts': [rec]})

    w, h = 480, 260
    img = Image.new('RGB', (w, h), (242, 247, 253))
    draw = ImageDraw.Draw(img)
    # Tight textured strip behind two closely spaced headings so local Pass-1 repair blocks without inpaint, triggering Voronoi pass
    for xx in range(40, 340, 3):
        draw.rectangle((xx, 40, min(xx + 1, 339), 150), fill=(215, 228, 246))
    font = ImageFont.truetype(rec['file'], 18, index=rec['index'])
    draw.text((55, 52), 'First Heading', font=font, fill=(20, 45, 110))
    draw.text((55, 108), 'Second Heading', font=font, fill=(20, 45, 110))
    b1 = draw.textbbox((55, 52), 'First Heading', font=font)
    b2 = draw.textbbox((55, 108), 'Second Heading', font=font)

    service, jid, jdir = _make_job(tmp_path, monkeypatch, np.array(img))
    ocr_data = {'lines': [
        {'id': 'o1', 'text': 'First Heading', 'score': 0.99, 'bbox': [float(b1[0]), float(b1[1]), float(b1[2] - b1[0]), float(b1[3] - b1[1])]},
        {'id': 'o2', 'text': 'Second Heading', 'score': 0.99, 'bbox': [float(b2[0]), float(b2[1]), float(b2[2] - b2[0]), float(b2[3] - b2[1])]},
    ]}
    monkeypatch.setattr(service, 'run_ocr', lambda st, c, d, *, page: (
        write(d / 'ocr.json', ocr_data),
        c.setdefault('ocr', {}).update({str(page): str(d / 'ocr.json')}),
        {'result': ocr_data})[2])

    # Force Pass 1 adaptive_candidates to fail once so global Voronoi clean-plate fallback executes with OpenCV TELEA
    monkeypatch.setattr(
        'product.recovery.region_candidates.adaptive_candidates',
        lambda *a, **k: (row for row in [{'candidate': 'none', 'status': 'BLOCKED', 'method': 'forced'}]),
    )
    service.call('prepare_page_evidence', jid, idempotency_key='prep-vor-0001', page=1, run_layers=False)
    batch = service.call(
        'batch_reconstruct_page', jid, idempotency_key='batch-vor-0001',
        page=1, include_assets=False, include_containers=False, use_inpaint=True, verify_office=False,
    )
    assert batch['status'] == 'STAGED_LOCAL'
    assert batch['failed_count'] == 0
    assert set(batch['staged_object_ids']) >= {'t-001', 't-002'}
    cand_dir = Path(service.state(jid).read()['candidates'][batch['candidate_id']]['ir']).parent
    sg = SceneGraph.model_validate_json((cand_dir / 'scene.json').read_text('utf8'))
    assert sg.selected['t-001']['owner_evidence']['method'] == 'global-voronoi-clean-plate/1'
    assert sg.selected['t-002']['owner_evidence']['method'] == 'global-voronoi-clean-plate/1'
    with np.load(cand_dir / 't-001-owner.npz', allow_pickle=False) as d1, \
         np.load(cand_dir / 't-002-owner.npz', allow_pickle=False) as d2:
        assert not (d1['mask'].astype(bool) & d2['mask'].astype(bool)).any(), 'Voronoi owner masks must be disjoint'


def test_native_homeplate_bullets_nested_groups_and_unlocked_ooxml(tmp_path):
    w, h = 640, 400
    src_path = tmp_path / 'src.png'
    Image.new('RGB', (w, h), (244, 248, 253)).save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    font_data = {'schema': 'FontManifest/1', 'fonts': [rec]}
    snap = snapshot(src_path, tmp_path / 'snap')

    s_card = Shape(id='s-card', bbox=[40.0, 30.0, 360.0, 210.0], z=1, geometry='roundRect',
                   fill='FFFFFF', line_color='C8D6E8', line_width_pt=1.0, corner_radius_px=8.0)
    s_sub = Shape(id='s-sub', bbox=[56.0, 44.0, 200.0, 42.0], z=2, geometry='homePlate',
                  fill='1E64C8', line_color='1E64C8', line_width_pt=0.0, adj_px=20.0)
    t_sub = Text(id='t-sub', bbox=[68.0, 52.0, 150.0, 24.0], z=3, style='st', text='Section Banner', align='left')
    t_bul = Text(id='t-bul', bbox=[64.0, 110.0, 260.0, 60.0], z=4, style='st',
                 text='Point one\nPoint two', align='left', bullet_char='●', bullet_color='1D6FF2')

    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h],
            'method_version': 'test',
            'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 16.0, 'bold': False, 'color': '182642'}],
            'texts': [t_sub.model_dump(), t_bul.model_dump()],
            'members': {'t-sub': ['o1'], 't-bul': ['o2']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {
            'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h],
            'method_version': 'test', 'background': 'F4F8FD',
            'shapes': [s_card.model_dump(), s_sub.model_dump()],
        },
        'ownership': {'s-card': 'RESOLVED', 's-sub': 'RESOLVED', 't-sub': 'RESOLVED', 't-bul': 'RESOLVED'},
        'relations': [],
    })
    base_ir, _ = build(sg, snap, font_data, tmp_path / 'base', strategy='off', text_candidates=False, surface_candidates=False)
    sg2 = SceneGraph.model_validate_json((base_ir.parent / 'scene.json').read_text('utf8'))
    for obj, kind, pay in [
        ('s-card', 'surface', s_card.model_dump()),
        ('s-sub', 'surface', s_sub.model_dump()),
        ('t-sub', 'text', t_sub.model_dump()),
        ('t-bul', 'text', t_bul.model_dump()),
    ]:
        sg2.selected[obj] = {'id': obj, 'kind': kind, 'bbox': pay['bbox'], 'payload': pay}
    ir_file = base_ir.parent / 'slideir.json'
    ir_data = adapt(sg2, base_ir.parent)
    write(ir_file, ir_data)

    # Inner sub-card group (s-sub + t-sub) nested inside outer card group (s-card + inner_gid + t-bul)
    assert len(ir_data['groups']) == 2
    assert any(ir_data['groups'][0]['id'] in g['member_ids'] for g in ir_data['groups'][1:])

    compiled = compile_local([ir_file], tmp_path / 'compiled', [effective_texts(sg2, ir_file)])
    with zipfile.ZipFile(compiled['pptx']) as zf:
        s1_xml = zf.read('ppt/slides/slide1.xml').decode('utf8')
    assert 'prst="homePlate"' in s1_xml
    assert '<a:gd name="adj"' in s1_xml
    assert '<a:buChar char="●"' in s1_xml
    assert 'noGrp="1"' not in s1_xml
    assert s1_xml.count('<p:grpSp>') == 2

    sc = scorecard.score_page(src_path, compiled['pptx'])
    assert sc['exploded_view']['nogrp_lock_count'] == 0


def test_scorecard_exploded_view_gates_detect_defects_and_pass_clean(tmp_path):
    src = np.full((120, 240, 3), 245, dtype=np.uint8)
    src[20:40, 20:100] = 20
    src_path = tmp_path / 'src.png'
    Image.fromarray(src).save(src_path)
    plate = np.dstack([src, np.full((120, 240), 255, np.uint8)])

    # 1) Ghost >=94% transparent PNG (30x30 with only 4 visible pixels)
    ghost = np.zeros((30, 30, 4), dtype=np.uint8)
    ghost[0:2, 0:2] = [20, 90, 200, 255]
    # 2) Washed-out solid PNG (40x40 with 100% alpha=40, opaque_core_fraction == 0)
    washed = np.full((40, 40, 4), [30, 110, 220, 40], dtype=np.uint8)
    # 3) Text-punched container a-c03 (120x60 opaque interior, but alpha=0 inside t-001 [20:40, 20:80])
    punched = np.full((60, 120, 4), [220, 236, 252, 255], dtype=np.uint8)
    punched[10:30, 10:70] = [0, 0, 0, 0]

    defect_pptx = tmp_path / 'defect.pptx'
    EMU = 9525
    shapes_bad = [
        f'<p:pic><p:nvPicPr><p:cNvPr id="1" name="source-plate"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rP"/></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{240 * EMU}" cy="{120 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="2" name="a-c01"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rG"/></p:blipFill><p:spPr><a:xfrm><a:off x="{190 * EMU}" y="{10 * EMU}"/><a:ext cx="{30 * EMU}" cy="{30 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="3" name="a-c02"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rW"/></p:blipFill><p:spPr><a:xfrm><a:off x="{140 * EMU}" y="{60 * EMU}"/><a:ext cx="{40 * EMU}" cy="{40 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="4" name="a-c03"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rH"/></p:blipFill><p:spPr><a:xfrm><a:off x="{10 * EMU}" y="{10 * EMU}"/><a:ext cx="{120 * EMU}" cy="{60 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:sp><p:nvSpPr><p:cNvPr id="5" name="t-001"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{20 * EMU}" y="{20 * EMU}"/><a:ext cx="{60 * EMU}" cy="{20 * EMU}"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>Test</a:t></a:r></a:p></p:txBody></p:sp>',
    ]
    _build_pptx(defect_pptx, (240, 120), shapes_bad, {
        'rP': _png_bytes(plate), 'rG': _png_bytes(ghost), 'rW': _png_bytes(washed), 'rH': _png_bytes(punched),
    })
    sc_bad = scorecard.score_page(src_path, defect_pptx)
    ev_bad = sc_bad['exploded_view']
    assert ev_bad['nogrp_lock_count'] == 1
    assert ev_bad['ghost_png_count'] == 1 and 'a-c01' in ev_bad['ghost_png_names']
    assert ev_bad['washed_out_asset_count'] == 1 and 'a-c02' in ev_bad['washed_out_asset_names']
    assert ev_bad['text_punch_hole_count'] == 1 and 'a-c03' in ev_bad['text_punch_hole_names']

    # Clean 2.5D deck -> zero exploded-view defects
    solid_cont = np.full((60, 120, 4), [220, 236, 252, 255], dtype=np.uint8)
    clean_pptx = tmp_path / 'clean.pptx'
    shapes_ok = [
        f'<p:pic><p:nvPicPr><p:cNvPr id="1" name="source-plate"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rP"/></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{240 * EMU}" cy="{120 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="4" name="a-c03"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rH"/></p:blipFill><p:spPr><a:xfrm><a:off x="{10 * EMU}" y="{10 * EMU}"/><a:ext cx="{120 * EMU}" cy="{60 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:sp><p:nvSpPr><p:cNvPr id="5" name="t-001"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{20 * EMU}" y="{20 * EMU}"/><a:ext cx="{60 * EMU}" cy="{20 * EMU}"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>Test</a:t></a:r></a:p></p:txBody></p:sp>',
    ]
    _build_pptx(clean_pptx, (240, 120), shapes_ok, {'rP': _png_bytes(plate), 'rH': _png_bytes(solid_cont)})
    sc_ok = scorecard.score_page(src_path, clean_pptx)
    assert sc_ok['exploded_view'] == {
        'nogrp_lock_count': 0,
        'ghost_png_count': 0, 'ghost_png_names': [],
        'washed_out_asset_count': 0, 'washed_out_asset_names': [],
        'text_punch_hole_count': 0, 'text_punch_hole_names': [],
        'occluded_text_count': 0, 'occluded_text_names': [],
        'duplicate_backing_count': 0, 'duplicate_backing_names': [],
        'severe_card_overflow_count': 0, 'severe_card_overflow_names': [],
        'text_on_text_overlap_count': 0, 'text_on_text_overlap_pairs': [],
    }


def test_container_trim_keeps_crop_cur_in_sync_for_guard_and_compact_islands(tmp_path):
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 420, 280
    img = Image.new('RGB', (w, h), (235, 243, 252))
    draw = ImageDraw.Draw(img)
    # 1) Main card [40, 30, 240, 120] with border & a compact 24x24 icon at [60, 50, 24, 24]
    draw.rounded_rectangle([40, 30, 279, 149], radius=8, fill=(255, 255, 255), outline=(140, 175, 220), width=2)
    draw.ellipse([60, 50, 83, 73], fill=(40, 110, 220))
    # 2) High-contrast ribbon [40, 184, 200, 32]
    draw.rectangle([40, 184, 239, 215], fill=(25, 95, 210))

    src_path = tmp_path / 'src.png'
    img.save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    font_data = {'schema': 'FontManifest/1', 'fonts': [rec]}
    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'styles': [], 'texts': [], 'members': {}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'EBF3FC', 'shapes': []},
        'ownership': {},
        'relations': [],
    })
    base_ir, _ = build(sg, snap, font_data, tmp_path / 'base', strategy='off', text_candidates=False, surface_candidates=False)
    # Inject padded card, inner scrap, and padded ribbon into page-structure.json to trigger lines 1194, 1215, 1244, 1409
    write(base_ir.parent / 'page-structure.json', {
        'schema': 'PageStructureInventory/1',
        'elements': [
            {'id': 'inv-1', 'category': 'card_shape', 'bbox': [34, 24, 252, 132]},
            {'id': 'inv-2', 'category': 'badge_shape', 'bbox': [56, 46, 40, 32]},
            {'id': 'inv-3', 'category': 'ribbon_shape', 'bbox': [40, 178, 200, 44]},
        ],
    })
    ir_out, new_ids = stage_containers_and_surfaces(base_ir.parent, tmp_path / 'cont_out')
    assert new_ids, f'Expected containers/ribbons to stage without shape error, got {new_ids}'
    ir_json = json.loads(ir_out.read_text('utf8'))
    shapes = [n for n in ir_json['nodes'] if n.get('type') == 'shape']
    assert len(shapes) >= 2


def test_centered_header_keeps_tight_ocr_bbox_and_symmetric_slideir_padding(tmp_path, monkeypatch):
    from product.runtime.primitives import text_geometry_conflicts

    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    monkeypatch.setattr(fonts, 'font_manifest', lambda texts: {'fonts': [rec]})

    w, h = 520, 260
    img = Image.new('RGB', (w, h), (242, 247, 253))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 90, 360, 200], fill=(255, 255, 255), outline=(200, 215, 235), width=1)
    font_big = ImageFont.truetype(rec['file'], 36, index=rec['index'])
    font_sm = ImageFont.truetype(rec['file'], 16, index=rec['index'])
    tw_big = draw.textbbox((0, 0), 'Slide Subtitle Text', font=font_big)
    x_big = (w - (tw_big[2] - tw_big[0])) // 2
    draw.text((x_big, 22), 'Slide Subtitle Text', font=font_big, fill=(20, 40, 90))
    b_big = draw.textbbox((x_big, 22), 'Slide Subtitle Text', font=font_big)

    tw_sm = draw.textbbox((0, 0), 'Card Head', font=font_sm)
    x_sm = 80 + (280 - (tw_sm[2] - tw_sm[0])) // 2
    draw.text((x_sm, 108), 'Card Head', font=font_sm, fill=(25, 60, 120))
    b_sm = draw.textbbox((x_sm, 108), 'Card Head', font=font_sm)
    sib_x = b_sm[2] + 5

    service, jid, jdir = _make_job(tmp_path, monkeypatch, np.array(img))
    ocr_data = {'lines': [
        {'id': 'o1', 'text': 'Slide Subtitle Text', 'score': 0.99, 'bbox': [float(b_big[0]), float(b_big[1]), float(b_big[2] - b_big[0]), float(b_big[3] - b_big[1])]},
        {'id': 'o2', 'text': 'Card Head', 'score': 0.99, 'bbox': [float(b_sm[0]), float(b_sm[1]), float(b_sm[2] - b_sm[0]), float(b_sm[3] - b_sm[1])]},
    ]}
    monkeypatch.setattr(service, 'run_ocr', lambda st, c, d, *, page: (
        write(d / 'ocr.json', ocr_data),
        c.setdefault('ocr', {}).update({str(page): str(d / 'ocr.json')}),
        {'result': ocr_data})[2])
    monkeypatch.setattr(
        'product.runtime.page_structure.build_deterministic_inventory',
        lambda *a, **k: [{'id': 'inv-1', 'category': 'card_shape', 'bbox': [80.0, 90.0, 280.0, 110.0], 'parent_id': None}],
    )
    service.call('prepare_page_evidence', jid, idempotency_key='prep-ctr-0001', page=1, run_layers=False)
    state_cur = service.state(jid).read()
    row = state_cur['pages'][0]
    sg = SceneGraph.model_validate_json(Path(row['scene']).read_text('utf8'))
    assert text_geometry_conflicts(sg.text, ocr_data) == set()
    for tid in ('t-001', 't-002'):
        assert sg.ownership[tid] == 'RESOLVED'
    t1 = next(t for t in sg.text.texts if t.id == 't-001')
    t2 = next(t for t in sg.text.texts if t.id == 't-002')
    assert t1.align == 'center' and t2.align == 'center'
    assert t1.bbox == ocr_data['lines'][0]['bbox']
    assert t2.bbox == ocr_data['lines'][1]['bbox']

    # Inject a right-side peer asset at sib_x to test SlideIR sibling clamp
    sib_box = [int(sib_x), 108, 20, 20]
    from product.object_contracts import ClosedObject
    sg.asset.objects.append(ClosedObject(
        id='a-sib', kind='icon', bbox=sib_box, layers=['layer-00.png'], components=['whole'],
        parts=[{'name': 'whole', 'bbox': sib_box, 'layers': ['layer-00.png']}],
        exclusions=[], replaces=[], required_owners=[], text_policy='exclude_independent_text',
        intrinsic_text='', description='sib', prompt_en='sib',
    ))
    sg.selected['t-001'] = {'id': 't-001', 'kind': 'text', 'bbox': t1.bbox, 'payload': t1.model_dump()}
    sg.selected['t-002'] = {'id': 't-002', 'kind': 'text', 'bbox': t2.bbox, 'payload': t2.model_dump()}
    ir_data = adapt(sg, Path(row['ir']).parent)
    n1 = next(n for n in ir_data['nodes'] if n['id'] == 't-001')
    n2 = next(n for n in ir_data['nodes'] if n['id'] == 't-002')
    assert n1['bbox'][2] > t1.bbox[2]
    assert abs((n1['bbox'][0] + 0.5 * n1['bbox'][2]) - (t1.bbox[0] + 0.5 * t1.bbox[2])) < 0.05
    assert (n2['bbox'][0] + n2['bbox'][2]) <= sib_box[0] + 0.01


def test_voronoi_frame_minimum_and_repeat_overflow_escalation(tmp_path, monkeypatch):
    from product.parallel_candidate_stage import stage as parallel_stage_candidate, compatible_text
    from product.runtime.batch_backbone import restage_batch_candidate_subset

    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    monkeypatch.setattr(fonts, 'font_manifest', lambda texts: {'fonts': [rec]})

    w, h = 480, 260
    img = Image.new('RGB', (w, h), (242, 247, 253))
    draw = ImageDraw.Draw(img)
    for xx in range(40, 340, 3):
        draw.rectangle((xx, 40, min(xx + 1, 339), 150), fill=(215, 228, 246))
    font = ImageFont.truetype(rec['file'], 18, index=rec['index'])
    draw.text((55, 52), '编', font=font, fill=(20, 45, 110))
    draw.text((55, 108), 'Second Heading', font=font, fill=(20, 45, 110))
    b1 = draw.textbbox((55, 52), '编', font=font)
    b2 = draw.textbbox((55, 108), 'Second Heading', font=font)

    service, jid, jdir = _make_job(tmp_path, monkeypatch, np.array(img))
    ocr_data = {'lines': [
        {'id': 'o1', 'text': '编', 'score': 0.99, 'bbox': [float(b1[0]), float(b1[1]), float(b1[2] - b1[0]), float(b1[3] - b1[1])]},
        {'id': 'o2', 'text': 'Second Heading', 'score': 0.99, 'bbox': [float(b2[0]), float(b2[1]), float(b2[2] - b2[0]), float(b2[3] - b2[1])]},
    ]}
    monkeypatch.setattr(service, 'run_ocr', lambda st, c, d, *, page: (
        write(d / 'ocr.json', ocr_data),
        c.setdefault('ocr', {}).update({str(page): str(d / 'ocr.json')}),
        {'result': ocr_data})[2])
    monkeypatch.setattr(
        'product.recovery.region_candidates.adaptive_candidates',
        lambda *a, **k: (row for row in [{'candidate': 'none', 'status': 'BLOCKED', 'method': 'forced'}]),
    )
    service.call('prepare_page_evidence', jid, idempotency_key='prep-vfm-0001', page=1, run_layers=False)
    batch = service.call(
        'batch_reconstruct_page', jid, idempotency_key='batch-vfm-0001',
        page=1, include_assets=False, include_containers=False, use_inpaint=True, verify_office=False,
    )
    cur_state = service.state(jid).read()
    cand = cur_state['candidates'][batch['candidate_id']]
    row = cur_state['pages'][0]
    initial_graph = SceneGraph.model_validate_json(Path(row['scene']).read_text('utf8'))
    tr0 = cand['batch_spec']['trials'][0]
    assert tr0['stage_mode'] == 'parallel_candidate'
    widened_ir = parallel_stage_candidate(
        Path(tr0['trial_dir']), initial_graph, Path(row['ir']).parent, tmp_path / 'vfm_step0',
        frame_minimum={'size': [42.0, 26.0], 'method': 'test'},
    )
    sg_w = SceneGraph.model_validate_json((widened_ir.parent / 'scene.json').read_text('utf8'))
    assert compatible_text(initial_graph, sg_w) is True
    ir_w = json.loads(widened_ir.read_text('utf8'))
    n_w = next(n for n in ir_w['nodes'] if n['id'] == tr0['object_id'])
    assert n_w['bbox'][2] >= 42.0 and n_w['bbox'][3] >= 26.0

    # Simulate repeat overflow on t-001 after auto_frame_overrides already attempted -> must escalate to bad_ids drop
    cand['isolation_attempts'] = 1
    cand['auto_frame_overrides'] = {'t-001': [42, 26]}
    fake_res = {
        'residuals': [[
            {'id': 't-001', 'residual_check_status': 'PASS'},
            {'id': 't-002', 'residual_check_status': 'PASS'},
        ]],
        'replacements': {'records': [{
            'id': 't-001', 'action': 'replace-short',
            'content_matches': True, 'siblings_unchanged': True, 'frame_unchanged': True,
            'outside_pixels': 0,
            'layout': {'overflow': True, 'unexpected_wrap': False, 'frame': [41.25, 39.0, 31.5, 19.5], 'text_bounds': [41.25, 39.0, 34.0, 21.0]},
        }]},
        'office': {},
    }
    ok = restage_batch_candidate_subset(service, service.state(jid), cur_state, tmp_path / 'iso_out', cand, fake_res)
    assert ok is True
    assert 't-001' in cand['isolated_bad_ids']
    assert 't-001' in cand['isolated_skip_ids']
    assert 't-002' in cand['object_ids'] and 't-001' not in cand['object_ids']


def test_residual_gate_ignores_sibling_voronoi_bleed_outside_own_core(tmp_path):
    from product.parallel_residual_gate import inspect_residuals

    w, h = 200, 120
    plate = np.full((h, w, 3), 245, dtype=np.uint8)
    src = plate.copy()
    src[44:58, 44:94] = 20  # t-001 ink inside own_core
    src[44:58, 105:145] = 20  # t-002 ink
    Image.fromarray(src).save(tmp_path / 'source.png')
    Image.fromarray(plate).save(tmp_path / 'source-plate.png')

    m1 = np.zeros((h, w), dtype=bool)
    m1[36:68, 36:110] = True  # Voronoi owner mask extends past x=100 into t-002=[104, 40, 50, 24]
    m2 = np.zeros((h, w), dtype=bool)
    m2[40:64, 112:154] = True  # t-002 owner mask starts at 112 (x=104..111 inside m1!)
    bp1 = plate[36:68, 36:110].copy()
    bp2 = plate[40:64, 112:154].copy()
    np.savez_compressed(tmp_path / 't-001-owner.npz', mask=m1, restore_bbox=[36, 36, 74, 32], backing_patch=bp1)
    np.savez_compressed(tmp_path / 't-002-owner.npz', mask=m2, restore_bbox=[112, 40, 42, 24], backing_patch=bp2)

    rec1 = {
        'id': 't-001', 'kind': 'text', 'bbox': [40.0, 40.0, 60.0, 24.0],
        'owner_evidence': {'file': 't-001-owner.npz', 'sha256': digest(tmp_path / 't-001-owner.npz')},
    }
    rec2 = {
        'id': 't-002', 'kind': 'text', 'bbox': [104.0, 40.0, 50.0, 24.0],
        'owner_evidence': {'file': 't-002-owner.npz', 'sha256': digest(tmp_path / 't-002-owner.npz')},
    }
    scene_obj = {'source_sha256': digest(tmp_path / 'source.png'), 'raster_backing': {'path': 'source-plate.png', 'sha256': digest(tmp_path / 'source-plate.png')}, 'selected': {'t-001': rec1, 't-002': rec2}}
    write(tmp_path / 'scene.json', scene_obj)
    ir_obj = {'nodes': [{'id': 't-001', 'z': 1, 'bbox': [40.0, 40.0, 60.0, 24.0]}, {'id': 't-002', 'z': 2, 'bbox': [104.0, 40.0, 50.0, 24.0]}]}
    ir_file = tmp_path / 'slideir.json'
    write(ir_file, ir_obj)

    off_dir = tmp_path / 'office'
    off_dir.mkdir(parents=True)
    # 1) t-001 deleted cleanly inside own_core, but t-002 glyph bleed sits at x=104..108 inside m1
    del_clean = plate.copy()
    del_clean[44:56, 105:108] = 30
    Image.fromarray(del_clean).save(off_dir / '01-t-001-delete.png')
    Image.fromarray(plate).save(off_dir / '01-t-002-delete.png')
    res1 = inspect_residuals(ir_file, off_dir, 1, tmp_path / 'res1.json', target_ids=['t-001'])
    assert res1[0]['residual_check_status'] == 'PASS'

    # 2) Residual ink INSIDE own_core [44:58, 44:94] must still FAIL
    del_bad = del_clean.copy()
    del_bad[46:54, 48:64] = 25
    Image.fromarray(del_bad).save(off_dir / '01-t-001-delete.png')
    res2 = inspect_residuals(ir_file, off_dir, 1, tmp_path / 'res2.json', target_ids=['t-001'])
    assert res2[0]['residual_check_status'] == 'FAIL'
    assert res2[0]['residual_pixels_confirmed'] > 0


def test_isomorphic_sibling_rescue_keeps_refreshed_owner_proof_sha_in_sync(tmp_path):
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 500, 220
    img = Image.new('RGB', (w, h), (242, 247, 253))
    draw = ImageDraw.Draw(img)
    # 2 clean sibling blue cards [30..150] and [175..295], plus 3rd sibling [320..440] with lower sub-band
    # so direct shape fit skips the 3rd card and _apply_isomorphic_sibling_consistency rescues it.
    for cx0 in (30, 175, 320):
        draw.rounded_rectangle([cx0, 50, cx0 + 119, 139], radius=8, fill=(30, 100, 200), outline=(30, 100, 200))
    draw.rectangle([324, 106, 435, 136], fill=(16, 60, 145))

    src_path = tmp_path / 'src.png'
    img.save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    font_data = {'schema': 'FontManifest/1', 'fonts': [rec]}
    snap = snapshot(src_path, tmp_path / 'snap')

    t_box = [336.0, 68.0, 72.0, 24.0]
    t_obj = Text(id='t-001', bbox=t_box, z=1, style='st', text='Sibling Text', align='left')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h],
            'method_version': 'test',
            'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 16.0, 'bold': False, 'color': 'FFFFFF'}],
            'texts': [t_obj.model_dump()],
            'members': {'t-001': ['o1']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'F2F7FD', 'shapes': []},
        'ownership': {'t-001': 'RESOLVED'},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    base_ir, _ = build(sg, snap, font_data, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))

    # Stage t-001 inside card 3 with slightly offset backing color so refresh_fn rewrites t-001-owner.npz
    m_t = np.zeros((h, w), dtype=bool)
    m_t[68:92, 336:408] = True
    bp_t = np.full((24, 72, 3), [38, 108, 208], dtype=np.uint8)
    np.savez_compressed(base_dir / 't-001-owner.npz', mask=m_t, restore_bbox=[336, 68, 72, 24], backing_patch=bp_t)
    sg_b.selected['t-001'] = {
        'id': 't-001', 'kind': 'text', 'bbox': t_box, 'restore_bbox': [336, 68, 72, 24],
        'payload': t_obj.model_dump(), 'state': 'STAGED', 'quality': 'REVIEW_REQUIRED',
        'human_acceptance': False, 'source_sha256': sg_b.source_sha256, 'original_owner': 'source-plate',
        'owner_evidence': {'file': 't-001-owner.npz', 'sha256': digest(base_dir / 't-001-owner.npz'), 'method': 'test'},
    }
    write(base_dir / 'scene.json', sg_b.model_dump())
    write(base_dir / 'page-structure.json', {
        'schema': 'PageStructureInventory/1',
        'elements': [
            {'id': 'inv-1', 'category': 'card_shape', 'bbox': [30, 50, 120, 90]},
            {'id': 'inv-2', 'category': 'card_shape', 'bbox': [175, 50, 120, 90]},
            {'id': 'inv-3', 'category': 'card_shape', 'bbox': [320, 50, 120, 90]},
        ],
    })

    cont_out = tmp_path / 'cont_out'
    _, staged_ids = stage_containers_and_surfaces(base_dir, cont_out)
    assert len(staged_ids) >= 3
    sg_out = SceneGraph.model_validate_json((cont_out / 'scene.json').read_text('utf8'))
    assert any(rec.get('method') == 'container-surface-v2-sibling-template/1' for rec in sg_out.selected.values())
    for oid, rec in sg_out.selected.items():
        ref = rec.get('owner_evidence')
        if isinstance(ref, dict) and ref.get('file'):
            assert digest(cont_out / ref['file']) == ref['sha256'], f'Stale owner proof sha for {oid}'


def test_residual_gate_filters_tiny_aa_specks_and_verifies_occluded_assets(tmp_path):
    from product.parallel_residual_gate import inspect_residuals

    w, h = 220, 120
    plate = np.full((h, w, 3), 245, dtype=np.uint8)
    src = plate.copy()
    src[40:64, 40:110] = 28  # text ink
    Image.fromarray(src).save(tmp_path / 'source.png')
    Image.fromarray(plate).save(tmp_path / 'source-plate.png')

    m_t = np.zeros((h, w), dtype=bool)
    m_t[36:68, 36:116] = True
    bp_t = plate[36:68, 36:116].copy()
    np.savez_compressed(tmp_path / 't-001-owner.npz', mask=m_t, restore_bbox=[36, 36, 80, 32], backing_patch=bp_t)

    m_a = np.zeros((h, w), dtype=bool)
    m_a[70:84, 30:170] = True  # wholly inside s-001!
    np.savez_compressed(tmp_path / 'a-c01-owner.npz', mask=m_a, restore_bbox=[30, 70, 140, 14], backing_patch=plate[70:84, 30:170].copy())

    m_s = np.zeros((h, w), dtype=bool)
    m_s[20:100, 20:190] = True
    m_s &= (~m_t) & (~m_a)
    np.savez_compressed(tmp_path / 's-001-owner.npz', mask=m_s, restore_bbox=[20, 20, 170, 80], backing_patch=plate[20:100, 20:190].copy())

    scene_obj = {
        'source_sha256': digest(tmp_path / 'source.png'),
        'raster_backing': {'path': 'source-plate.png', 'sha256': digest(tmp_path / 'source-plate.png')},
        'selected': {
            't-001': {'id': 't-001', 'kind': 'text', 'bbox': [40.0, 40.0, 70.0, 24.0], 'owner_evidence': {'file': 't-001-owner.npz', 'sha256': digest(tmp_path / 't-001-owner.npz')}},
            's-001': {'id': 's-001', 'kind': 'surface', 'bbox': [20.0, 20.0, 170.0, 80.0], 'owner_evidence': {'file': 's-001-owner.npz', 'sha256': digest(tmp_path / 's-001-owner.npz')}},
            'a-c01': {'id': 'a-c01', 'kind': 'asset', 'bbox': [30.0, 70.0, 140.0, 14.0], 'owner_evidence': {'file': 'a-c01-owner.npz', 'sha256': digest(tmp_path / 'a-c01-owner.npz')}},
        },
    }
    write(tmp_path / 'scene.json', scene_obj)
    ir_file = tmp_path / 'slideir.json'
    write(ir_file, {'nodes': [{'id': 's-001', 'z': 1, 'bbox': [20.0, 20.0, 170.0, 80.0]}, {'id': 'a-c01', 'z': 2, 'bbox': [30.0, 70.0, 140.0, 14.0]}, {'id': 't-001', 'z': 3, 'bbox': [40.0, 40.0, 70.0, 24.0]}]})

    off = tmp_path / 'office'
    off.mkdir()
    del_speck = plate.copy()
    del_speck[50:51, 50:52] = 40  # tiny 2px subpixel speck only
    Image.fromarray(del_speck).save(off / '01-t-001-delete.png')
    Image.fromarray(plate).save(off / '01-a-c01-delete.png')
    res_ok = inspect_residuals(ir_file, off, 1, tmp_path / 'res_ok.json', target_ids=['t-001', 'a-c01'])
    by_id = {r['id']: r for r in res_ok}
    assert by_id['t-001']['residual_check_status'] == 'PASS'
    assert by_id['a-c01']['residual_check_status'] == 'PASS'

    del_real = plate.copy()
    del_real[45:51, 50:56] = 35  # 6x6 real residual ink
    Image.fromarray(del_real).save(off / '01-t-001-delete.png')
    res_fail = inspect_residuals(ir_file, off, 1, tmp_path / 'res_fail.json', target_ids=['t-001'])
    assert res_fail[0]['residual_check_status'] == 'FAIL'

    # Full-bbox rectangular asset (>= 2500px): outer-2px perimeter scaling AA passes while interior fails
    sub_dir = tmp_path / 'perim'
    sub_dir.mkdir()
    pw, ph = 120, 80
    p_bg = np.full((ph, pw, 3), 245, dtype=np.uint8)
    p_src = p_bg.copy()
    p_src[10:70, 10:110] = 40  # 100x60 = 6000px asset
    Image.fromarray(p_src).save(sub_dir / 'source.png')
    Image.fromarray(p_bg).save(sub_dir / 'source-plate.png')
    m_big = np.zeros((ph, pw), dtype=bool)
    m_big[10:70, 10:110] = True
    np.savez_compressed(sub_dir / 'r-001-owner.npz', mask=m_big, restore_bbox=[10, 10, 100, 60], backing_patch=p_bg[10:70, 10:110].copy())
    write(sub_dir / 'scene.json', {
        'source_sha256': digest(sub_dir / 'source.png'),
        'raster_backing': {'path': 'source-plate.png', 'sha256': digest(sub_dir / 'source-plate.png')},
        'selected': {'r-001': {'id': 'r-001', 'kind': 'asset', 'bbox': [10.0, 10.0, 100.0, 60.0], 'owner_evidence': {'file': 'r-001-owner.npz', 'sha256': digest(sub_dir / 'r-001-owner.npz')}}},
    })
    ir_big = sub_dir / 'slideir.json'
    write(ir_big, {'nodes': [{'id': 'r-001', 'z': 1, 'bbox': [10.0, 10.0, 100.0, 60.0]}]})
    p_perim = p_bg.copy()
    p_perim[10, 15:23] = 90  # 8px strictly on outer 2px top perimeter
    Image.fromarray(p_perim).save(sub_dir / '01-r-001-delete.png')
    assert inspect_residuals(ir_big, sub_dir, 1, sub_dir / 'res_p.json', target_ids=['r-001'])[0]['residual_check_status'] == 'PASS'
    p_inner = p_bg.copy()
    p_inner[30:34, 40:44] = 90  # 4x4 inside core -> must FAIL
    Image.fromarray(p_inner).save(sub_dir / '01-r-001-delete.png')
    assert inspect_residuals(ir_big, sub_dir, 1, sub_dir / 'res_i.json', target_ids=['r-001'])[0]['residual_check_status'] == 'FAIL'


def test_fade_to_white_gradient_header_and_dual_zone_group(tmp_path):
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 480, 260
    arr = np.full((h, w, 3), 246, dtype=np.uint8)
    # White card [40..440, 40..220] with thin border + fade-to-white horizontal gradient header [40..440, 40..90]
    arr[40:220, 40:440] = 255
    arr[40, 40:440] = 215
    arr[219, 40:440] = 215
    arr[40:220, 40] = 215
    arr[40:220, 439] = 215
    for cx in range(41, 439):
        t = (cx - 41) / 397.0
        col = np.array([int(round(205 + t * 50)), int(round(226 + t * 29)), 255], dtype=np.uint8)
        arr[41:90, cx] = col

    src_path = tmp_path / 'src.png'
    Image.fromarray(arr).save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    font_data = {'schema': 'FontManifest/1', 'fonts': [rec]}
    snap = snapshot(src_path, tmp_path / 'snap')

    t_box = [60.0, 52.0, 120.0, 24.0]
    t_obj = Text(id='t-001', bbox=t_box, z=1, style='st', text='Header Title', align='left')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
            'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 16.0, 'bold': False, 'color': '1D3B6C'}],
            'texts': [t_obj.model_dump()], 'members': {'t-001': ['o1']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'F6F6F6', 'shapes': []},
        'ownership': {'t-001': 'RESOLVED'},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, font_data, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    m_t = np.zeros((h, w), dtype=bool)
    m_t[52:76, 60:180] = True
    bp_t = arr[52:76, 60:180].copy()
    np.savez_compressed(base_dir / 't-001-owner.npz', mask=m_t, restore_bbox=[60, 52, 120, 24], backing_patch=bp_t)
    sg_b.selected['t-001'] = {
        'id': 't-001', 'kind': 'text', 'bbox': t_box, 'restore_bbox': [60, 52, 120, 24],
        'payload': t_obj.model_dump(), 'state': 'STAGED', 'quality': 'REVIEW_REQUIRED',
        'human_acceptance': False, 'source_sha256': sg_b.source_sha256, 'original_owner': 'source-plate',
        'owner_evidence': {'file': 't-001-owner.npz', 'sha256': digest(base_dir / 't-001-owner.npz'), 'method': 'test'},
    }
    write(base_dir / 'scene.json', sg_b.model_dump())

    cont_out = tmp_path / 'cont_out'
    slideir_p, staged_ids = stage_containers_and_surfaces(base_dir, cont_out)
    assert len(staged_ids) >= 2
    ir_out = json.loads(slideir_p.read_text('utf8'))
    shapes_out = [n for n in ir_out['nodes'] if n.get('type') == 'shape']
    assert any(s.get('fill_gradient') for s in shapes_out), 'Expected fade-to-white gradient header shape'
    assert ir_out.get('groups'), 'Expected dual-zone card wrapped in <p:grpSp>'


def test_bullet_dot_column_folds_into_native_buchar(tmp_path):
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 420, 220
    img = Image.new('RGB', (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ys = [40, 80, 120]
    for y0 in ys:
        draw.ellipse([50, y0 + 7, 58, y0 + 15], fill=(32, 108, 210))
    src_path = tmp_path / 'src.png'
    img.save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    font_data = {'schema': 'FontManifest/1', 'fonts': [rec]}
    snap = snapshot(src_path, tmp_path / 'snap')

    texts = []
    members = {}
    ownership = {}
    for idx, y0 in enumerate(ys, 1):
        tid = f't-{idx:03d}'
        texts.append(Text(id=tid, bbox=[72.0, float(y0), 160.0, 22.0], z=idx, style='st', text=f'Bullet item {idx}', align='left').model_dump())
        members[tid] = [f'o{idx}']
        ownership[tid] = 'RESOLVED'

    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
                 'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 15.0, 'bold': False, 'color': '222222'}],
                 'texts': texts, 'members': members},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'FFFFFF', 'shapes': []},
        'ownership': ownership, 'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, font_data, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    for idx, y0 in enumerate(ys, 1):
        tid = f't-{idx:03d}'
        m_t = np.zeros((h, w), dtype=bool)
        m_t[y0:y0 + 22, 72:232] = True
        np.savez_compressed(base_dir / f'{tid}-owner.npz', mask=m_t, restore_bbox=[72, y0, 160, 22], backing_patch=np.full((22, 160, 3), 255, dtype=np.uint8))
        sg_b.selected[tid] = {
            'id': tid, 'kind': 'text', 'bbox': [72.0, float(y0), 160.0, 22.0], 'restore_bbox': [72, y0, 160, 22],
            'payload': texts[idx - 1], 'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
            'source_sha256': sg_b.source_sha256, 'original_owner': 'source-plate',
            'owner_evidence': {'file': f'{tid}-owner.npz', 'sha256': digest(base_dir / f'{tid}-owner.npz'), 'method': 'test'},
        }
    write(base_dir / 'scene.json', sg_b.model_dump())

    cont_out = tmp_path / 'cont_out'
    slideir_p, _ = stage_containers_and_surfaces(base_dir, cont_out)
    ir_out = json.loads(slideir_p.read_text('utf8'))
    t_nodes = [n for n in ir_out['nodes'] if n.get('type') == 'text']
    assert all(n['paragraphs'][0].get('bullet', {}).get('char') == '•' for n in t_nodes)
    assert all(n['paragraphs'][0].get('left_indent_px', 0) >= 6.0 for n in t_nodes)


def test_flat_horizontal_rule_table_detection():
    from product.recovery.marked_tables import detect_candidate_tables

    w, h = 640, 320
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    row_ys = [40, 90, 140, 190, 240]
    for ry in row_ys:
        arr[ry, 60:580] = 190
    ocr_lines = []
    for r_i in range(4):
        yc = row_ys[r_i] + 12
        for c_i, xc in enumerate((80, 250, 430)):
            ocr_lines.append({'id': f'l-{r_i}-{c_i}', 'text': f'Cell{r_i}{c_i}', 'score': 0.99, 'bbox': [xc, yc, 90, 22]})
    found = detect_candidate_tables(arr, ocr_lines)
    assert len(found) == 1
    assert found[0]['route'] == 'table'


def test_centered_title_symmetric_padding_in_adapt(tmp_path):
    from product.parallel_rebuild import adapt

    w, h = 1000, 400
    img = Image.new('RGB', (w, h), (235, 244, 255))
    src_path = tmp_path / 'src.png'
    img.save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
                 'styles': [{'id': 'st', 'role': 'title', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 40.0, 'bold': True, 'color': '102030'}],
                 'texts': [Text(id='t-001', bbox=[350.0, 140.0, 300.0, 50.0], z=1, style='st', text='Centered Title', align='center').model_dump()],
                 'members': {'t-001': ['o1']}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'EBF4FF', 'shapes': []},
        'ownership': {'t-001': 'RESOLVED'}, 'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': [rec]}, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    sg_b.selected['t-001'] = {'id': 't-001', 'kind': 'text', 'bbox': [350.0, 140.0, 300.0, 50.0]}
    ir = adapt(sg_b, base_dir)
    tnode = next(n for n in ir['nodes'] if n['id'] == 't-001')
    assert tnode['bbox'][0] <= 310.0 and tnode['bbox'][2] >= 380.0


def test_scorecard_and_audit_exempt_embedded_ui_and_no_vlm_deadlock():
    from product.scorecard import text_metrics
    from product.runtime.independent_review import compute_inventory_and_form_metrics

    objs = [
        {'name': 'r-001', 'class': 'opaque_picture', 'bbox': [370.0, 220.0, 920.0, 650.0]},
        {'name': 't-001', 'class': 'text', 'bbox': [100.0, 80.0, 200.0, 40.0], 'text': 'Page Header'},
    ]
    ocr_lines = [
        {'text': 'Page Header', 'score': 0.99, 'bbox': [100.0, 80.0, 200.0, 40.0]},
        {'text': 'Inner UI Text', 'score': 0.99, 'bbox': [410.0, 260.0, 160.0, 28.0]},
    ]
    tm = text_metrics(objs, ocr_lines, image_size=(1672, 941), ui_boxes=[[370.0, 220.0, 920.0, 650.0]])
    assert tm['non_logo_ocr_lines'] == 1
    assert tm['non_logo_line_recall'] == 1.0
    assert tm['unmatched'] == []

    inv = {
        'elements': [
            {'id': 'e1', 'category': 'title', 'bbox': [100.0, 80.0, 200.0, 40.0], 'label': 'Page Header'},
            {'id': 'e2', 'category': 'section_header', 'bbox': [410.0, 260.0, 160.0, 28.0], 'label': 'Inner UI Text'},
        ]
    }
    im = compute_inventory_and_form_metrics({'objects': objs}, inv, ui_boxes=[[370.0, 220.0, 920.0, 650.0]])
    assert im['missing_items'] == []
    assert im['inventory_coverage'] == 1.0


def test_edge_bullet_strip_compensates_ocr_score():
    from product.runtime.batch_backbone import _strip_edge_bullet_ocr_artifacts

    src = np.full((80, 260, 3), 255, dtype=np.uint8)
    # Paint a separate colored glyph/bar run on the left + two CJK text runs past a gap
    src[26:46, 20:28] = (20, 90, 210)
    src[24:48, 36:90] = (15, 25, 40)
    ocr = {
        'lines': [
            {'id': 'l-1', 'text': '●建设监管', 'score': 0.72, 'bbox': [18, 22, 120, 28]},
        ]
    }
    changed = _strip_edge_bullet_ocr_artifacts(src, ocr)
    assert changed is True
    assert ocr['lines'][0]['text'] == '建设监管'
    assert ocr['lines'][0]['score'] >= 0.88


def test_complete_source_halo_solid_core_invariant():
    from product.object_contracts import ClosedObject
    from product.recovery.asset_retry import complete_source_halo

    w, h = 120, 120
    source = np.full((h, w, 3), 255, dtype=np.uint8)
    source[30:70, 30:70] = np.array([75, 145, 235], dtype=np.uint8)
    seed_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Simulate extract_rgba semi-transparent solid core (no alpha >= 250) that recomposes to source RGB
    seed_rgba[30:70, 30:70, :3] = np.array([0, 95, 226], dtype=np.uint8)
    seed_rgba[30:70, 30:70, 3] = 178

    obj = ClosedObject(
        id='a-001',
        kind='icon',
        bbox=[30, 30, 40, 40],
        layers=['layer-00.png'],
        components=['whole'],
        parts=[{'name': 'whole', 'bbox': [30, 30, 40, 40], 'layers': ['layer-00.png']}],
        exclusions=[],
        replaces=[],
        required_owners=[],
        text_policy='exclude_independent_text',
        intrinsic_text='',
        description='solid icon',
        prompt_en='solid icon',
    )
    surface = SurfaceEvidence(
        schema='SurfaceEvidence/1',
        source_sha256='0' * 64,
        image_size=[w, h],
        method_version='test',
        background='FFFFFF',
        shapes=[],
    )
    protected = np.zeros((h, w), dtype=bool)
    completed, _ = complete_source_halo(obj, seed_rgba, source, protected, surface)
    assert int((completed[30:70, 30:70, 3] >= 250).sum()) >= 1400
    assert float(np.abs(completed[32:68, 32:68, :3].astype(float) - source[32:68, 32:68].astype(float)).max()) <= 3.0


def test_multiline_direct_plate_bullet_folding(tmp_path):
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 1000, 560
    arr = np.full((h, w, 3), 245, dtype=np.uint8)
    # Three vertically aligned direct-plate circular dots left of a 3-line left-aligned text box
    for cy in (136, 172, 208):
        yy, xx = np.ogrid[:h, :w]
        dot = ((xx - 92) ** 2 + (yy - cy) ** 2) <= 16
        arr[dot] = np.array([32, 112, 224], dtype=np.uint8)
    src_path = tmp_path / 'src.png'
    Image.fromarray(arr).save(src_path)

    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    font_data = {'schema': 'FontManifest/1', 'fonts': [rec]}
    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1',
            'source_sha256': snap['source_sha256'],
            'image_size': [w, h],
            'method_version': 'test',
            'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 20.0, 'bold': False, 'color': '222222'}],
            'texts': [
                Text(id='t-001', bbox=[116.0, 120.0, 420.0, 108.0], z=10, style='st', text='第一条要点说明\n第二条要点说明\n第三条要点说明', align='left').model_dump(),
            ],
            'members': {'t-001': ['o1']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'F5F5F5', 'shapes': []},
        'ownership': {'t-001': 'RESOLVED'},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, font_data, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    m_t = np.zeros((h, w), dtype=bool)
    m_t[120:228, 116:536] = True
    np.savez_compressed(base_dir / 't-001-owner.npz', mask=m_t, restore_bbox=[116, 120, 420, 108], backing_patch=np.full((108, 420, 3), 245, dtype=np.uint8))
    sg_b.selected['t-001'] = {
        'id': 't-001', 'kind': 'text', 'bbox': [116.0, 120.0, 420.0, 108.0], 'restore_bbox': [116, 120, 420, 108],
        'payload': sg.text.texts[0].model_dump(), 'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
        'source_sha256': sg_b.source_sha256, 'original_owner': 'source-plate',
        'owner_evidence': {'file': 't-001-owner.npz', 'sha256': digest(base_dir / 't-001-owner.npz'), 'method': 'test'},
    }
    write(base_dir / 'scene.json', sg_b.model_dump())

    cont_out = tmp_path / 'cont_out'
    slideir_p, _ = stage_containers_and_surfaces(base_dir, cont_out)
    ir_out = json.loads(slideir_p.read_text('utf8'))
    tnode = next(n for n in ir_out['nodes'] if n.get('id') == 't-001')
    assert len(tnode['paragraphs']) == 3
    assert all(p.get('bullet', {}).get('char') == '•' for p in tnode['paragraphs'])
    assert all(p.get('left_indent_px', 0) >= 6.0 for p in tnode['paragraphs'])
    out_plate = np.array(Image.open(cont_out / 'source-plate.png').convert('RGB'))
    # Direct plate dots should be erased cleanly onto source-plate.png
    assert float(np.abs(out_plate[130:215, 86:98].astype(float) - 245.0).max()) <= 3.0


def test_tiny_sliver_png_banned_in_region_crop(tmp_path):
    from product.recovery.region_crop import plan_region_crops

    w, h = 400, 300
    plate = np.full((h, w, 3), 255, dtype=np.uint8)
    plate[60:180, 100:104] = np.array([25, 115, 220], dtype=np.uint8)
    src_path = tmp_path / 'src.png'
    Image.fromarray(plate).save(src_path)
    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'styles': [], 'texts': [], 'members': {}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'FFFFFF', 'shapes': []},
        'ownership': {},
        'relations': [],
    })
    crops, report = plan_region_crops(sg, plate, seeds=[{'id': 'sliv-1', 'kind': 'asset', 'bbox': [100.0, 60.0, 4.0, 120.0]}])
    assert crops == []
    assert any(r.get('reason') == 'TINY_SLIVER_BANNED' for r in report)


def test_runtime_office_mode_json_and_audit_auto_signoff(tmp_path, monkeypatch):
    jobs_root = tmp_path / 'jobs'
    job_dir = jobs_root / 'job-001'
    job_dir.mkdir(parents=True)
    (jobs_root / 'office-mode.json').write_text(json.dumps({'office_mode': 'local'}), encoding='utf8')
    fake_state = SimpleNamespace(job=job_dir)
    assert RuntimeService.resolve_office_mode(fake_state) == 'local'

    monkeypatch.setattr('product.runtime.independent_review.run_delivery_audit', lambda *a, **kw: {'passed': True, 'warnings': []})
    comp_dir = tmp_path / 'comp'
    comp_dir.mkdir()
    comp = {'office': {'status': 'PASS'}, 'required_evidence': [{'id': 't-001'}]}
    current = {'composition': comp}
    res = RuntimeService(tmp_path).audit_delivery(fake_state, current, tmp_path / 'audit', use_vlm=False)
    assert res['passed'] is True
    assert res['office_status'] == 'PASS'
    assert current['visual_review']['status'] == 'PASS'
    assert current['visual_review']['auto_signed_from_audit'] is True
    assert (tmp_path / 'audit' / 'auto-visual-review.json').is_file()


def test_parallel_office_wps_font_size_quantization_tolerance():
    from product.parallel_office import _shape_sig_matches, _text_runs_match

    w_runs = (('减少重复录入，', '微软雅黑', '微软雅黑', 14.58, 0, 7300706),)
    g_runs_wps = (('减少重复录入，', '微软雅黑', '微软雅黑', 14.600000381469727, 0, 7300706),)
    g_runs_tamper = (('减少重复录入，', '微软雅黑', '微软雅黑', 15.0, 0, 7300706),)
    assert _text_runs_match(g_runs_wps, w_runs) is True
    assert _text_runs_match(g_runs_tamper, w_runs) is False

    w_sig = (100.0, 200.0, 180.0, 66.0, 0.0, '减少重复录入，', w_runs)
    g_sig_wps = (100.0, 200.0, 180.0, 66.0, 0.0, '减少重复录入，', g_runs_wps)
    g_sig_color = (100.0, 200.0, 180.0, 66.0, 0.0, '减少重复录入，', (('减少重复录入，', '微软雅黑', '微软雅黑', 14.6, 0, 255),))
    assert _shape_sig_matches(g_sig_wps, w_sig) is True
    assert _shape_sig_matches(g_sig_color, w_sig) is False

    # WPS serializes '\r' into its own standalone run after Save+Reopen
    w_split = (
        ('AI底座建设、\r', '', '微软雅黑', 16.4, 0, 5126445),
        ('场景推广。', '微软雅黑', '微软雅黑', 16.4, 0, 5126445),
    )
    g_split = (
        ('AI底座建设、', '', '微软雅黑', 16.4, 0, 5126445),
        ('\r', '微软雅黑', '微软雅黑', 16.4, 0, 5126445),
        ('场景推广。', '微软雅黑', '微软雅黑', 16.4, 0, 5126445),
    )
    assert _text_runs_match(g_split, w_split) is True


def test_skip_boxes_spatial_isolation_preserves_siblings(tmp_path):
    from product.contracts import intersection
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 760, 320
    img = Image.new('RGB', (w, h), (245, 248, 255))
    draw = ImageDraw.Draw(img)
    card1 = [60, 80, 240, 140]
    card2 = [380, 80, 240, 140]
    draw.rounded_rectangle([card1[0], card1[1], card1[0] + card1[2], card1[1] + card1[3]], radius=12, fill=(220, 234, 252))
    draw.rounded_rectangle([card2[0], card2[1], card2[0] + card2[2], card2[1] + card2[3]], radius=12, fill=(220, 234, 252))
    src_path = tmp_path / 'src.png'
    img.save(src_path)

    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'styles': [], 'texts': [], 'members': {}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'F5F8FF', 'shapes': []},
        'ownership': {},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': []}, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    cont_out = tmp_path / 'cont_out'
    slideir_p, _ = stage_containers_and_surfaces(base_dir, cont_out, skip_boxes=[[60.0, 80.0, 240.0, 140.0]])
    ir_out = json.loads(slideir_p.read_text('utf8'))
    shapes = [n for n in ir_out['nodes'] if n.get('type') == 'shape']
    assert not any(intersection(s['bbox'], [60.0, 80.0, 240.0, 140.0]) >= 0.25 * 240 * 140 for s in shapes)
    assert any(intersection(s['bbox'], [380.0, 80.0, 240.0, 140.0]) >= 0.85 * 240 * 140 for s in shapes)


def test_faint_border_bright_hollow_card_recovery(tmp_path):
    from product.contracts import intersection
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 500, 340
    img = Image.new('RGB', (w, h), (244, 247, 252))
    draw = ImageDraw.Draw(img)
    # Bright white card with faint border/shadow perimeter (5 RGB vs canvas <= 8.0, 15 RGB vs interior)
    draw.rectangle([100, 90, 340, 240], fill=(254, 254, 255), outline=(239, 242, 248), width=2)
    src_path = tmp_path / 'src.png'
    img.save(src_path)

    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'styles': [], 'texts': [], 'members': {}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'F4F7FC', 'shapes': []},
        'ownership': {},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': []}, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    cont_out = tmp_path / 'cont_out'
    slideir_p, _ = stage_containers_and_surfaces(base_dir, cont_out)
    ir_out = json.loads(slideir_p.read_text('utf8'))
    shapes = [n for n in ir_out['nodes'] if n.get('type') == 'shape']
    assert any(intersection(s['bbox'], [100.0, 90.0, 240.0, 150.0]) >= 0.85 * 240 * 150 for s in shapes)


def test_card_bounded_wrap_and_dense_pitch_in_adapt(tmp_path):
    w, h = 1000, 400
    img = Image.new('RGB', (w, h), (242, 246, 252))
    src_path = tmp_path / 'src.png'
    img.save(src_path)
    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {
            'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
            'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 18.0, 'bold': False, 'color': '102030'}],
            'texts': [
                Text(
                    id='t-001', bbox=[120.0, 100.0, 260.0, 90.0], z=5, style='st',
                    text='Line one content\nLine two content\nLine three content',
                    align='left', line_spacing_px=28.0,
                ).model_dump()
            ],
            'members': {'t-001': ['o1']},
        },
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {
            'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
            'background': 'F2F6FC',
            'shapes': [Shape(id='s-001', bbox=[100.0, 80.0, 320.0, 200.0], z=1, geometry='rect', fill='FFFFFF').model_dump()],
        },
        'ownership': {'t-001': 'RESOLVED', 's-001': 'RESOLVED'},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': [rec]}, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    sg_b.selected['s-001'] = {'id': 's-001', 'kind': 'surface', 'bbox': [100.0, 80.0, 320.0, 200.0], 'payload': sg.surface.shapes[0].model_dump()}
    sg_b.selected['t-001'] = {'id': 't-001', 'kind': 'text', 'bbox': [120.0, 100.0, 260.0, 90.0]}
    ir = adapt(sg_b, base_dir)
    tnode = next(n for n in ir['nodes'] if n['id'] == 't-001')
    assert tnode['wrap'] is True
    assert (tnode['bbox'][0] + tnode['bbox'][2]) <= 420.0
    assert tnode['paragraphs'][0]['line_spacing_pt'] == round(28.0 * 0.75 * 0.975, 2)


def test_edit_probe_zero_outside_bleed_tolerates_wps_boundtop_offset():
    from product.parallel_edit_probe import layout_result

    frame = (100.0, 215.25, 160.0, 54.75)
    # WPS BoundTop reports 2.05pt above Shape.Top and BoundHeight 1.25pt taller with 0 outside pixels
    bounds = (100.0, 213.20, 148.0, 56.00)
    strict = layout_result(frame, bounds, lines=1, original_lines=1)
    assert strict['overflow'] is True

    clean_render = layout_result(frame, bounds, lines=1, original_lines=1, zero_outside_bleed=True)
    assert clean_render['overflow'] is False
    assert clean_render['unexpected_wrap'] is False

    wrapped = layout_result(frame, bounds, lines=2, original_lines=1, zero_outside_bleed=True)
    assert wrapped['unexpected_wrap'] is True
    assert wrapped['overflow'] is True


def test_right_fade_gradient_header_and_bright_white_card_recovery(tmp_path):
    from product.contracts import intersection
    from product.parallel_residual_gate import inspect_residuals
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 640, 420
    arr = np.full((h, w, 3), np.array([243, 249, 254], dtype=np.uint8), dtype=np.uint8)
    # Subtle-shadow bright white card at [40, 40, 260, 260] on light sky canvas
    arr[38:304, 38:304] = np.array([236, 242, 249], dtype=np.uint8)
    arr[40:300, 40:300] = np.array([250, 252, 254], dtype=np.uint8)
    # Horizontal gradient header bar on right card [340, 60, 260, 52]
    for cx in range(340, 600):
        t = (cx - 340) / 259.0
        arr[60:112, cx] = np.array([int(round(2 + t * 75)), int(round(145 + t * 60)), 178], dtype=np.uint8)
    # Slight 1px anti-aliased top rim on gradient bar
    arr[60, 420:540] = np.array([155, 215, 225], dtype=np.uint8)

    src_path = tmp_path / 'src.png'
    Image.fromarray(arr).save(src_path)
    snap = snapshot(src_path, tmp_path / 'snap')
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1',
        'source_sha256': snap['source_sha256'],
        'image_size': [w, h],
        'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
                 'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 16.0, 'bold': False, 'color': '222222'}],
                 'texts': [
                     Text(id='t-001', bbox=[85.0, 180.0, 120.0, 24.0], z=5, style='st', text='Card Item', align='left').model_dump(),
                 ],
                 'members': {'t-001': ['o1']}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'F3F9FE', 'shapes': []},
        'ownership': {'t-001': 'RESOLVED'},
        'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': []}, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    m_t = np.zeros((h, w), dtype=bool)
    m_t[180:204, 85:205] = True
    # Slight 3px-level difference inside text backing patch on white card
    np.savez_compressed(base_dir / 't-001-owner.npz', mask=m_t, restore_bbox=[85, 180, 120, 24], backing_patch=np.full((24, 120, 3), [250, 252, 254], dtype=np.uint8))
    sg_b.selected['t-001'] = {
        'id': 't-001', 'kind': 'text', 'bbox': [85.0, 180.0, 120.0, 24.0], 'restore_bbox': [85, 180, 120, 24],
        'payload': sg.text.texts[0].model_dump(), 'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
        'source_sha256': sg_b.source_sha256, 'original_owner': 'source-plate',
        'owner_evidence': {'file': 't-001-owner.npz', 'sha256': digest(base_dir / 't-001-owner.npz'), 'method': 'test'},
    }
    write(base_dir / 'scene.json', sg_b.model_dump())

    cont_out = tmp_path / 'cont_out'
    slideir_p, _ = stage_containers_and_surfaces(base_dir, cont_out)
    ir_out = json.loads(slideir_p.read_text('utf8'))
    shapes = [n for n in ir_out['nodes'] if n.get('type') == 'shape']
    assert any(intersection(s['bbox'], [40.0, 40.0, 260.0, 260.0]) >= 0.80 * 260 * 260 for s in shapes)
    assert any(s.get('fill_gradient') and intersection(s['bbox'], [340.0, 60.0, 260.0, 52.0]) >= 0.80 * 260 * 52 for s in shapes)

    # Gradient surface backing smooth 20 RGB ramp delta must pass residual check
    g_mask = np.zeros((h, w), dtype=bool)
    g_mask[70:100, 380:520] = True
    np.savez_compressed(cont_out / 't-grad-owner.npz', mask=g_mask, restore_bbox=[380, 70, 140, 30], backing_patch=arr[70:100, 380:520].copy())
    g_scene = json.loads((cont_out / 'scene.json').read_text('utf8'))
    grad_sid = next(k for k, v in g_scene['selected'].items() if (v.get('payload') or {}).get('fill_gradient'))
    grad_pf = cont_out / g_scene['selected'][grad_sid]['owner_evidence']['file']
    with np.load(grad_pf, allow_pickle=False) as gpz:
        gp_m = gpz['mask'].astype(bool) & (~g_mask)
        np.savez_compressed(grad_pf, mask=gp_m, restore_bbox=gpz['restore_bbox'], backing_patch=gpz['backing_patch'])
    g_scene['selected'][grad_sid]['owner_evidence']['sha256'] = digest(grad_pf)
    src_mod = arr.copy()
    src_mod[78:92, 400:500] = np.array([255, 255, 255], dtype=np.uint8)
    Image.fromarray(src_mod).save(cont_out / 'source.png')
    g_scene['source_sha256'] = digest(cont_out / 'source.png')
    g_scene['selected']['t-grad'] = {
        'id': 't-grad', 'kind': 'text', 'bbox': [400.0, 78.0, 100.0, 14.0],
        'owner_evidence': {'file': 't-grad-owner.npz', 'sha256': digest(cont_out / 't-grad-owner.npz')},
    }
    write(cont_out / 'scene.json', g_scene)
    g_ir = json.loads(slideir_p.read_text('utf8'))
    g_ir['nodes'].append({'id': 't-grad', 'type': 'text', 'z': 99, 'bbox': [400.0, 78.0, 100.0, 14.0]})
    write(slideir_p, g_ir)
    office_d = tmp_path / 'office'
    office_d.mkdir()
    del_img = arr.copy()
    del_img[70:100, 380:520] = np.clip(arr[70:100, 380:520].astype(int) + 22, 0, 255).astype(np.uint8)
    Image.fromarray(del_img).save(office_d / '01-t-grad-delete.png')
    res = inspect_residuals(slideir_p, office_d, 1, tmp_path / 'res-grad.json', target_ids={'t-grad'})
    assert res[0]['residual_check_status'] == 'PASS'


def test_text_only_deepseek_creds_do_not_require_vlm_verified_or_trigger_audit_fail(tmp_path, monkeypatch):
    from product.runtime.provider import has_independent_vlm_reviewer

    for var in ('IMAGE2PPT_AGENT_PROVIDER', 'IMAGE2PPT_AGENT_API_KEY', 'IMAGE2PPT_REVIEW_PROVIDER',
                'MOMA_API_KEY', 'MOMA_API_KEYS', 'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2',
                'OPENCODE_GO_API_KEY', 'PLANNER_API_KEY', 'PLANNER_BASE_URL'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', 'deepseek')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'sk-ds-only')
    assert has_independent_vlm_reviewer(tmp_path) is False

    # With MoMA keys present alongside DeepSeek, multimodal reviewer is available
    monkeypatch.setenv('MOMA_API_KEY', 'moma-k1')
    assert has_independent_vlm_reviewer(tmp_path) is True


def test_host_baseline_started_uses_delete_only_while_keeping_unscoped_finalize_strict(tmp_path, monkeypatch):
    from product.runtime.service import RuntimeService
    from product.runtime.state import RuntimeState

    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT', str(tmp_path / 'leases'))
    jobs_root = tmp_path / 'jobs'
    job_dir = jobs_root / 'hbdelete01'
    (job_dir / 'inputs').mkdir(parents=True)
    src_p = job_dir / 'inputs/1.png'
    Image.new('RGB', (80, 60), (240, 244, 248)).save(src_p)
    snap = snapshot(src_p, job_dir / 'snap')
    write(job_dir / 'request.json', {'sources': ['1.png'], 'orchestrator': 'opencode'})
    fonts_p = job_dir / 'fonts.json'
    write(fonts_p, {'schema': 'FontManifest/1', 'fonts': []})
    base_scene = {
        'schema': 'SceneGraph/1', 'source_sha256': snap['source_sha256'], 'image_size': [80, 60],
        'transform': [1, 0, 0, 1, 0, 0], 'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [80, 60], 'method_version': 'test',
                 'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 12.0, 'bold': False, 'color': '000000'}],
                 'texts': [{'id': 't-001', 'text': 'hi', 'bbox': [10.0, 10.0, 20.0, 12.0], 'style': 'st', 'z': 1}],
                 'members': {'t-001': ['l1']}},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [80, 60], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [80, 60], 'method_version': 'test', 'background': 'F0F4F8', 'shapes': []},
        'ownership': {'t-001': 'RESOLVED'}, 'relations': [],
    }
    b1 = job_dir / 'b1'
    c1 = job_dir / 'c1'
    b1.mkdir(); c1.mkdir()
    write(b1 / 'scene.json', {**base_scene, 'selected': {}})
    write(b1 / 'slideir.json', {'nodes': []})
    proof = c1 / 't1.npz'
    np.savez_compressed(proof, mask=np.zeros((60, 80), bool), restore_bbox=[0, 0, 10, 10], backing_patch=np.zeros((10, 10, 3), np.uint8))
    write(c1 / 'scene.json', {**base_scene, 'selected': {'t-001': {'id': 't-001', 'kind': 'text', 'owner_evidence': {'file': 't1.npz', 'sha256': digest(proof)}}}})
    write(c1 / 'slideir.json', {'nodes': []})

    seen_actions = []
    monkeypatch.setattr('product.runtime.compiler.compile_local', lambda irs, out, texts: (out.mkdir(parents=True, exist_ok=True), (out / 'out.pptx').write_bytes(b'x'), {'pptx': str(out / 'out.pptx')})[2])
    def _fake_check(state, pptx, irs, directory, *, target_ids=None, actions=('delete', 'move-scale')):
        seen_actions.append(tuple(actions))
        return {'status': 'PASS', 'files': {}}
    monkeypatch.setattr(RuntimeService, 'office_check', staticmethod(_fake_check))

    write(job_dir / 'host-baseline/started.json', {'time': 1.0})
    svc = RuntimeService(jobs_root)
    cur = {
        'fonts': str(fonts_p),
        'pages': [{'scene': str(b1 / 'scene.json'), 'ir': str(b1 / 'slideir.json'), 'snapshot': snap}],
        'candidates': {'cand-1': {
            'id': 'cand-1', 'page': 1, 'object_id': 't-001', 'object_ids': ['t-001'], 'kind': 'batch',
            'status': 'STAGED_LOCAL', 'ir': str(c1 / 'slideir.json'),
            'parent_ir_sha256': digest(b1 / 'slideir.json'), 'parent_scene_sha256': digest(b1 / 'scene.json'),
            'code': svc.code_binding(), 'files': {},
        }},
    }
    svc.validate_candidate(RuntimeState(job_dir), cur, job_dir / 'val', candidate_id='cand-1')
    assert seen_actions == [('delete',)]


def test_stripped_bullet_boxes_from_ocr_protection_fold_with_softened_plate(tmp_path):
    from product.recovery.container_stage import stage_containers_and_surfaces

    w, h = 420, 220
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    ys = [40, 80, 120]
    stripped_boxes = []
    for y0 in ys:
        yy, xx = np.ogrid[:h, :w]
        dot = ((xx - 54) ** 2 + (yy - (y0 + 11)) ** 2) <= 16
        arr[dot] = np.array([32, 108, 210], dtype=np.uint8)
        stripped_boxes.append([49, y0 + 6, 11, 11])
    src_path = tmp_path / 'src.png'
    Image.fromarray(arr).save(src_path)

    manifest = fonts.font_manifest([])
    rec = next(r for r in manifest['fonts'] if r['family'] == 'Arial' and not r['bold'])
    snap = snapshot(src_path, tmp_path / 'snap')
    texts = []
    members = {}
    ownership = {}
    for idx, y0 in enumerate(ys, 1):
        tid = f't-{idx:03d}'
        texts.append(Text(id=tid, bbox=[72.0, float(y0), 160.0, 22.0], z=idx, style='st', text=f'Stripped item {idx}', align='left').model_dump())
        members[tid] = [f'o{idx}']
        ownership[tid] = 'RESOLVED'
    sg = SceneGraph.model_validate({
        'schema': 'SceneGraph/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
        'text': {'schema': 'TextEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test',
                 'styles': [{'id': 'st', 'role': 'body', 'ea': 'Arial', 'latin': 'Arial', 'size_px': 15.0, 'bold': False, 'color': '222222'}],
                 'texts': texts, 'members': members},
        'asset': {'schema': 'AssetEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'objects': []},
        'surface': {'schema': 'SurfaceEvidence/1', 'source_sha256': snap['source_sha256'], 'image_size': [w, h], 'method_version': 'test', 'background': 'FFFFFF', 'shapes': []},
        'ownership': ownership, 'relations': [],
    })
    base_dir = tmp_path / 'base'
    build(sg, snap, {'schema': 'FontManifest/1', 'fonts': [rec]}, base_dir, strategy='off', text_candidates=False, surface_candidates=False)
    sg_b = SceneGraph.model_validate_json((base_dir / 'scene.json').read_text('utf8'))
    # Simulate global Voronoi soften erasing bullet dots on source-plate.png before container_stage
    soft_plate = np.full((h, w, 4), 255, dtype=np.uint8)
    Image.fromarray(soft_plate).save(base_dir / 'source-plate.png')
    sg_b.raster_backing = {'path': 'source-plate.png', 'sha256': digest(base_dir / 'source-plate.png'), 'source_sha256': sg_b.source_sha256, 'bbox': [0, 0, w, h]}
    for idx, y0 in enumerate(ys, 1):
        tid = f't-{idx:03d}'
        m_t = np.zeros((h, w), dtype=bool)
        m_t[y0:y0 + 22, 48:232] = True
        np.savez_compressed(base_dir / f'{tid}-owner.npz', mask=m_t, restore_bbox=[48, y0, 184, 22], backing_patch=np.full((22, 184, 3), 255, dtype=np.uint8))
        sg_b.selected[tid] = {
            'id': tid, 'kind': 'text', 'bbox': [72.0, float(y0), 160.0, 22.0], 'restore_bbox': [48, y0, 184, 22],
            'payload': texts[idx - 1], 'state': 'STAGED', 'quality': 'REVIEW_REQUIRED', 'human_acceptance': False,
            'source_sha256': sg_b.source_sha256, 'original_owner': 'source-plate',
            'owner_evidence': {'file': f'{tid}-owner.npz', 'sha256': digest(base_dir / f'{tid}-owner.npz'), 'method': 'test'},
        }
    write(base_dir / 'scene.json', sg_b.model_dump())
    write(base_dir / 'runtime-ocr-protection.json', {'source_sha256': sg_b.source_sha256, 'lines': [], 'stripped_bullet_boxes': stripped_boxes})

    cont_out = tmp_path / 'cont_out'
    slideir_p, _ = stage_containers_and_surfaces(base_dir, cont_out)
    ir_out = json.loads(slideir_p.read_text('utf8'))
    t_nodes = [n for n in ir_out['nodes'] if n.get('type') == 'text']
    assert all(n['paragraphs'][0].get('bullet', {}).get('char') == '•' for n in t_nodes)
    assert all(n['paragraphs'][0].get('left_indent_px', 0) >= 6.0 for n in t_nodes)




