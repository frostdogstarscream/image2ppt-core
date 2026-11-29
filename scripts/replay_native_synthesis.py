#!/usr/bin/env python3
"""Offline local cache-replay verification for native_synthesis Stage 0–6.

Exercises the full immutable Stage 0–6 flow:
`build_cv_anchor_pack` -> `sanitize_blueprint` -> `solve_style_and_layout`
-> `build_clean_background` -> `extract_visual_assets`
-> `evaluate_regional_gate` / `run_deterministic_auto_repairs` / `apply_refinement_patch`
-> `synthesize_slide_ir` -> Node `assertAuthoring` (`scripts/ir.mjs`)
using pulled 4090 blueprints and OCR JSONs without making any VLM network calls.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCT_DIR = REPO_ROOT / 'services' / 'product'
if str(PRODUCT_DIR) not in sys.path:
    sys.path.insert(0, str(PRODUCT_DIR))

from product.materialize import digest  # noqa: E402
from product.native_synthesis.asset_cutout import extract_visual_assets, measure_icon_cutout_quality  # noqa: E402
from product.native_synthesis.blueprint import sanitize_blueprint  # noqa: E402
from product.native_synthesis.clean_canvas import build_clean_background  # noqa: E402
from product.native_synthesis.contracts import (  # noqa: E402
    AssetBundle,
    NativeSlideBlueprint,
    contains_pictograph,
)
from product.native_synthesis.crop_review import run_deterministic_auto_repairs  # noqa: E402
from product.native_synthesis.cv_anchors import build_cv_anchor_pack  # noqa: E402
from product.native_synthesis.one_shot_review import apply_refinement_patch  # noqa: E402
from product.native_synthesis.regional_gate import (  # noqa: E402
    composite_local_preview,
    evaluate_regional_gate,
)
from product.native_synthesis.style_measure import _rel_lum, solve_style_and_layout  # noqa: E402
from product.native_synthesis.synthesizer import synthesize_slide_ir  # noqa: E402


def _find_source_png(page_name: str) -> Path:
    v3_dir = REPO_ROOT / 'outputs' / 'wenlvju-native-synthesis-3p' / 'v3_artifacts' / page_name
    r9_dir = REPO_ROOT / 'outputs' / 'wenlvju-20261126-r9-10p' / 'inputs'
    mapping = {
        'page-01': ['P04_服务痛点.png', 'source.png'],
        'page-02': ['P05_总体架构.png', 'source.png'],
        'page-03': ['p08_1920x1080.png', 'p08.png', 'source.png'],
    }
    for base in (v3_dir, r9_dir):
        if not base.exists():
            continue
        for cand in mapping.get(page_name, []):
            p = base / cand
            if p.exists():
                return p
        for p in sorted(base.glob('*.png')):
            low = p.name.lower()
            if 'source' in low or (page_name.endswith('01') and 'p04' in low):
                return p
    raise FileNotFoundError(f'No source PNG found for {page_name}')


def replay_page(page_dir: Path, out_root: Path) -> tuple[dict, Path]:
    page_name = page_dir.name
    bp_files = sorted(page_dir.glob('blueprint-*.json'))
    ocr_files = sorted((page_dir / 'ocr').glob('*.json'))
    if not bp_files or not ocr_files:
        raise FileNotFoundError(f'Missing blueprint or OCR json in {page_dir}')

    raw_bp = json.loads(bp_files[0].read_text(encoding='utf-8'))
    bp = NativeSlideBlueprint.model_validate(raw_bp.get('blueprint') or raw_bp)
    assert len(bp.shapes) > 0 and len(bp.text_blocks) > 0, f'{page_name}: unwrapped blueprint is empty'

    ocr_raw = json.loads(ocr_files[0].read_text(encoding='utf-8'))
    ocr_lines = ocr_raw if isinstance(ocr_raw, list) else (ocr_raw.get('lines') or ocr_raw.get('ocr_lines') or [])

    src_path = _find_source_png(page_name)
    src_sha = digest(src_path)
    src_rgb = np.asarray(Image.open(src_path).convert('RGB'))
    h_img, w_img = src_rgb.shape[:2]

    fonts_manifest = {
        'fonts': [
            {'family': '微软雅黑', 'cjk': True},
            {'family': 'Microsoft YaHei', 'cjk': True},
        ],
    }

    page_out = out_root / page_name
    page_out.mkdir(parents=True, exist_ok=True)

    # Stage 0: Deterministic CV Anchor Pack & OCR decoupling
    anchor_pack, masks = build_cv_anchor_pack(src_rgb, ocr_lines, source_sha256=src_sha)
    assert anchor_pack.schema_version == 'CVAnchorPack/1'

    # Stage 1: Non-mutating Blueprint Sanitization
    bp_orig_dump = bp.model_dump()
    san_bp = sanitize_blueprint(
        bp,
        ocr_lines,
        (w_img, h_img),
        src_rgb=src_rgb,
        anchor_pack=anchor_pack,
        masks=masks,
    )
    assert bp.model_dump() == bp_orig_dump, f'{page_name}: sanitize_blueprint mutated caller blueprint'

    # Stage 2: Immutable Single-Pass Constraint Solver
    san_dump = san_bp.model_dump()
    measured = solve_style_and_layout(
        src_rgb,
        anchor_pack,
        san_bp,
        ocr_lines,
        fonts_manifest,
        masks=masks,
    )
    assert san_bp.model_dump() == san_dump, f'{page_name}: solve_style_and_layout mutated caller blueprint'

    # Stage 4: Read-Only Visual Asset Extraction BEFORE Stage 3 (pixel ownership invariance!)
    bp_before_stage4 = measured['blueprint'].model_copy(deep=True)
    assets, meta = extract_visual_assets(
        src_rgb,
        measured['blueprint'],
        measured['parent_of'],
        measured['shape_styles'],
        ocr_lines,
        page_out,
        use_matting=False,
        measured=measured,
        anchor_pack=anchor_pack,
        masks=masks,
    )
    assert measured['blueprint'].model_dump() == bp_before_stage4.model_dump(), (
        f'{page_name}: extract_visual_assets mutated measured["blueprint"] in place'
    )
    asset_bundle: AssetBundle = meta['asset_bundle']
    assert isinstance(asset_bundle, AssetBundle)

    confirmed_asset_ids = {
        aid for a in asset_bundle.assets for aid in (str(a.get('id') or ''), str(a.get('id') or '')[5:]) if aid
    }

    # Stage 3: Clean-Plate Background Synthesis (erases ONLY confirmed extracted assets!)
    bg_res = build_clean_background(
        src_rgb,
        measured['blueprint'],
        measured['shape_styles'],
        ocr_lines,
        page_out,
        anchor_pack=anchor_pack,
        masks=masks,
        source_bboxes=measured.get('source_bboxes'),
        confirmed_asset_ids=confirmed_asset_ids,
        suppressed_shape_ids=set(asset_bundle.suppressed_shape_ids),
    )

    # Stage 6 (Pass-1): Synthesize SlideIR 0.1 via Unified Containment DAG
    slide_ir, ir_path = synthesize_slide_ir(
        source_path=src_path,
        source_sha256=src_sha,
        image_size=(w_img, h_img),
        target_size=(w_img, h_img),
        measured=measured,
        bg_result=bg_res,
        extracted_assets=assets,
        asset_bundle=asset_bundle,
        ocr_lines=ocr_lines,
        out_dir=page_out,
    )

    # Stage 5: Regional Quality Gate + Deterministic Auto-Repair / Non-Mutating Patch Smoke Check
    bg_rgb = (
        np.asarray(Image.open(page_out / bg_res['asset_path']).convert('RGB'))
        if bg_res.get('asset_path') and (page_out / bg_res['asset_path']).is_file()
        else np.full_like(src_rgb, 245)
    )
    preview_rgb = composite_local_preview(bg_rgb, measured, asset_bundle, page_out, (0, 0, w_img, h_img))
    gate = evaluate_regional_gate(
        src_rgb,
        preview_rgb,
        measured,
        asset_bundle,
        anchor_pack,
        slide_ir,
        work_dir=page_out,
    )
    assert gate['verdict'] in ('PASS', 'REVISE')
    pass1_state = {
        'measured': measured,
        'asset_bundle': asset_bundle,
        'extracted_assets': assets,
        'bg_result': bg_res,
        'ir': slide_ir,
        'work_dir': page_out,
    }
    if gate['failing_regions']:
        det_patch, _ = run_deterministic_auto_repairs(src_rgb, pass1_state, gate['failing_regions'], anchor_pack)
        m_snap = measured['blueprint'].model_dump()
        _cand_m, _ = apply_refinement_patch(
            src_rgb,
            measured,
            det_patch,
            ocr_lines,
            fonts_manifest,
            anchor_pack=anchor_pack,
            masks=masks,
        )
        assert measured['blueprint'].model_dump() == m_snap, f'{page_name}: apply_refinement_patch mutated measured'

    # Zero pictographs anywhere in SlideIR text nodes
    for node in slide_ir['nodes']:
        if node['type'] == 'text':
            assert not contains_pictograph(node.get('text', '')), f"{page_name}: pictograph in {node['id']}"

    suppressed_shapes = set(asset_bundle.suppressed_shape_ids)
    suppressed_texts = set(asset_bundle.suppressed_text_ids)
    tns = {t['id']: t for t in measured['text_nodes'] if t['id'] not in suppressed_texts}
    tb_role = {tb.id: tb.role for tb in measured['blueprint'].text_blocks}
    shs = {s.id: s for s in measured['blueprint'].shapes if s.id not in suppressed_shapes}
    styles = measured['shape_styles']

    main_titles = [t for tid, t in tns.items() if tb_role.get(tid) == 'main_title']
    card_bodies = [
        (tid, t['font']['size_pt']) for tid, t in tns.items()
        if tb_role.get(tid) in ('body', 'bullet_list') and measured['parent_of'].get(tid) in shs
    ]
    arrows = [s for s in shs.values() if s.role == 'connector_arrow']
    arrow_lums = []
    for a in arrows:
        hx = str((styles.get(a.id) or {}).get('fill') or '')
        if len(hx) == 6:
            rgb = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
            arrow_lums.append(round(_rel_lum(rgb), 3))

    extracted_icons = [a for a in assets if a['asset_kind'] in ('icon', 'vector_icon')]
    clipped_icons: list[str] = []
    icon_maes: list[float] = []
    icon_sizes: dict[str, tuple[float, float]] = {}
    icon_boxes: dict[str, list[float]] = {}
    for a in extracted_icons:
        bb = [float(v) for v in a['bbox']]
        icon_sizes[a['id']] = (round(bb[2], 1), round(bb[3], 1))
        icon_boxes[a['id']] = [round(v, 1) for v in bb]
        if a['asset_kind'] == 'icon' and a.get('path'):
            rgba = np.array(Image.open(page_out / a['path']).convert('RGBA'))
            q = measure_icon_cutout_quality(rgba, a.get('raw_bbox') or bb, src_rgb)
            icon_maes.append(q['recon_mae'])
            if q['border_clipped']:
                clipped_icons.append(a['id'])

    from product.native_synthesis.compiler_bridge import compile_slide_irs  # noqa: E402
    from product.scorecard import score_page  # noqa: E402

    ui_boxes = [list(a.bbox) for a in measured['blueprint'].visual_assets if a.asset_kind == 'embedded_ui']
    eval_ocr = [
        {'id': l.id, 'text': l.text, 'bbox': list(l.clean_bbox), 'score': l.score}
        for l in anchor_pack.ocr_lines
        if not l.suspect_icon_ocr and not l.intrinsic_hint
    ]
    comp = compile_slide_irs([ir_path], page_out / 'compiled')
    sc = score_page(
        src_path,
        comp['pptx'],
        ocr={'lines': eval_ocr},
        ui_boxes=ui_boxes,
        slide=1,
    )
    ev = sc['exploded_view']
    assert ev['nogrp_lock_count'] == 0, f'{page_name}: noGrp lock in compiled PPTX'
    assert ev['ghost_png_count'] == 0, f"{page_name}: ghost PNGs {ev['ghost_png_names']}"
    assert ev['text_punch_hole_count'] == 0, f"{page_name}: punch holes {ev['text_punch_hole_names']}"
    assert ev.get('occluded_text_count', 0) == 0, f"{page_name}: occluded texts {ev.get('occluded_text_names')}"
    txt_m = sc.get('text') or {}
    if txt_m.get('short_text_exact_recall') is not None:
        assert txt_m['short_text_exact_recall'] == 1.0, (
            f"{page_name}: truncated short texts {txt_m.get('truncated_short_texts')}"
        )

    return {
        'page': page_name,
        'source': src_path.name,
        'anchor_count': len(anchor_pack.anchors),
        'gate_verdict': gate['verdict'],
        'short_text_exact_recall': txt_m.get('short_text_exact_recall'),
        'occluded_text_count': ev.get('occluded_text_count', 0),
        'main_title_pts': [t['font']['size_pt'] for t in main_titles],
        'main_title_texts': [t['text'] for t in main_titles],
        'body_min_pt': min((pt for _, pt in card_bodies), default=0.0),
        'min_text_pt': min((t['font']['size_pt'] for t in tns.values()), default=0.0),
        'max_text_pt': max((t['font']['size_pt'] for t in tns.values()), default=0.0),
        'arrows': len(arrows),
        'arrow_xs': [round(a.bbox[0] + a.bbox[2] * 0.5, 1) for a in arrows],
        'arrow_sizes': [(a.bbox[2], a.bbox[3]) for a in arrows],
        'arrow_lums': arrow_lums,
        'parallelogram_tags': [s.id for s in shs.values() if s.role == 'section_tag' and s.geometry == 'parallelogram'],
        'fade_pills': [
            sid for sid, st in styles.items()
            if (st.get('fill_gradient') or {}).get('angle_deg') == 0.0
            and any(float(sp.get('opacity', 1.0)) < 0.5 for sp in (st.get('fill_gradient') or {}).get('stops', []))
        ],
        'runs_nodes': [t['id'] for t in tns.values() if 'runs' in t],
        'override_reasons': {t['id']: t['text_override_reason'] for t in tns.values() if t.get('text_override_reason')},
        'extracted_icons': [a['id'] for a in extracted_icons],
        'clipped_icons': clipped_icons,
        'max_icon_recon_mae': round(max(icon_maes, default=0.0), 2),
        'icon_sizes': icon_sizes,
        'icon_boxes': icon_boxes,
        'node_count': len(slide_ir['nodes']),
        'group_count': len(slide_ir['groups']),
    }, ir_path


def main() -> int:
    replay_root = REPO_ROOT / 'outputs' / 'wenlvju-native-synthesis-3p' / 'replay'
    out_root = REPO_ROOT / 'outputs' / 'wenlvju-native-synthesis-3p' / 'replay_v7_out'
    ir_paths: list[Path] = []
    for page_name in ('page-01', 'page-02', 'page-03'):
        pdir = replay_root / page_name
        if not pdir.exists():
            raise FileNotFoundError(f'Missing replay dir: {pdir}')
        summary, ir_path = replay_page(pdir, out_root)
        ir_paths.append(ir_path)
        print(json.dumps(summary, ensure_ascii=False))
        assert summary['main_title_pts'] and max(summary['main_title_pts']) >= 36.0, (
            f"{page_name}: expected main_title >= 36pt, got {summary['main_title_pts']}"
        )
        assert not summary['clipped_icons'], f"{page_name}: border-clipped icons: {summary['clipped_icons']}"
        assert summary['max_icon_recon_mae'] <= 28.0, (
            f"{page_name}: high icon recon MAE {summary['max_icon_recon_mae']}"
        )
        if page_name == 'page-01':
            assert summary['body_min_pt'] >= 14.0, (
                f"{page_name}: card body min font {summary['body_min_pt']} < 14.0pt"
            )
            assert 's_header_phase' in summary['fade_pills'], (
                f"{page_name}: expected s_header_phase left fade in {summary['fade_pills']}"
            )
        if page_name == 'page-02':
            assert len(summary['extracted_icons']) >= 10, (
                f"P05 expected >= 10 line icons, got {len(summary['extracted_icons'])}"
            )
            res_icons = [
                (aid, summary['icon_sizes'][aid])
                for aid, bb in summary['icon_boxes'].items()
                if 820.0 <= bb[1] <= 875.0
            ]
            assert len(res_icons) >= 6, f"P05 expected 6 resource icons, got {res_icons}"
            for aid, (iw, ih) in res_icons:
                assert iw >= 28.0 and ih >= 24.0, f"P05 resource icon {aid} clipped/small: {(iw, ih)}"
        if page_name == 'page-03':
            assert summary['body_min_pt'] >= 14.5, (
                f"{page_name}: card body min font {summary['body_min_pt']} < 14.5pt"
            )
            assert summary['main_title_texts'] == ['AI旅行规划师：一句话定制专属徐州之旅'], (
                f"unexpected main title: {summary['main_title_texts']}"
            )
            for req_ic in ('v_icon_chuhan', 'v_icon_qinzi', 'v_icon_meishi', 'v_icon_citywalk'):
                assert req_ic in summary['extracted_icons'], f'missing photo icon {req_ic}: {summary["extracted_icons"]}'
            row_icons = [
                (aid, summary['icon_sizes'][aid])
                for aid, bb in summary['icon_boxes'].items()
                if bb[0] < 160.0 and 240.0 <= bb[1] <= 890.0
            ]
            assert len(row_icons) == 5, f"p08 expected 5 left badge icons, got {row_icons}"
            for aid, (iw, ih) in row_icons:
                assert 42.0 <= iw <= 72.0 and 38.0 <= ih <= 68.0, (
                    f"p08 sphere icon {aid} clipped or ring-leaked: {(iw, ih)}"
                )
        for lum in summary['arrow_lums']:
            assert lum <= 0.72, f'{page_name}: washed-out connector_arrow lum={lum} > 0.72'
        for aw, ah in summary['arrow_sizes']:
            assert aw >= 26.0 and ah >= 15.0, f'{page_name}: squashed arrow ({aw}, {ah})'
        if summary['arrow_xs'] and len(summary['arrow_xs']) >= 2:
            assert max(summary['arrow_xs']) - min(summary['arrow_xs']) <= 2.0, (
                f"{page_name}: arrows not aligned on same X column: {summary['arrow_xs']}"
            )

    # Validate every synthesized SlideIR against scripts/ir.mjs schema
    node_code = (
        "import { assertAuthoring } from './scripts/ir.mjs';"
        "for (const f of process.argv.slice(1)) { await assertAuthoring(f); }"
    )
    proc = subprocess.run(
        ['node', '--input-type=module', '-e', node_code, *[str(p) for p in ir_paths]],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'ir.mjs assertAuthoring failed:\n{proc.stdout}\n{proc.stderr}')
    print('IR_SCHEMA_OK')
    print('REPLAY_V7_STAGE0_TO_6_OK')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
