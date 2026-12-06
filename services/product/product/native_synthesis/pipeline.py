"""End-to-end Stage 0–6 orchestrator for pure-native slide reconstruction (`native_synthesis`)."""
from __future__ import annotations

import copy
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import cv2
import numpy as np
from PIL import Image

from .. import layout_evidence
from ..config import Image2PPTConfig, active_config, current_config, load_config, config_scope

_UNSET = object()

from ..fonts import font_manifest
from ..materialize import digest, write
from ..scorecard import read_office_text_layout
from ..parallel_branches import layer_evidence, local_ocr, snapshot
from ..parallel_config import ROOT
from ..recovery.lama_adapter import LamaClient
from . import asset_cutout as _asset_cutout_mod
from . import clean_canvas as _clean_canvas_mod
from .layerd_surface import build_text_free_plate, DeckIconVectorPool
from . import style_measure as _style_measure_mod
from . import synthesizer as _synthesizer_mod
from .blueprint import extract_blueprint
from .deck_harmonizer import run_pipelined_perception_and_blueprints, harmonize_deck_blueprints
from .compiler_bridge import compile_slide_irs, render_pptx_slides_once
from .contracts import AssetBundle, CVAnchorPack, NativeSlideBlueprint
from .crop_review import (
    merge_crop_patches,
    request_crop_refinement_patches,
    run_deterministic_auto_repairs,
)
from .cv_anchors import (
    build_cv_anchor_pack,
    delta_e_cie2000,
    extract_deck_master_and_theme,
    rgb_to_lab,
)
from .one_shot_review import apply_refinement_patch, request_one_shot_patch
from .source_context import source_scene_context
from .regional_gate import (
    _native_layout_conflicts,
    _office_card_overflows,
    _office_text_regressions,
    _ioa,
    _inter_area,
    clone_measured_state,
    evaluate_regional_gate,
    normalize_asset_bundle,
    verify_and_merge_patch_groups,
)


def _call_accepting_kwargs(fn, *args, **kwargs):
    """Dispatch `fn(*args, **filtered_kwargs)` safely across concurrent Milestone 2/3 signatures."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _normalize_canvas(
    src_path: Path,
    dest_dir: Path,
    canonical_16_9: tuple[int, int] | None,
) -> Path:
    # A filename is not a source identity. Keep its human-readable basename,
    # but isolate different image bytes before storing any normalized derivative.
    content_dir = dest_dir / digest(src_path)[:24]
    content_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        w, h = im.size
        target = canonical_16_9
        resize = target and (w, h) != target and abs((w / max(1, h)) - (target[0] / target[1])) <= 0.02
        filename = f'{src_path.stem}_{target[0]}x{target[1]}.png' if resize else f'{src_path.stem}.png'
        out_p = content_dir / filename
        if out_p.is_file():
            return out_p
        with tempfile.NamedTemporaryFile(dir=content_dir, suffix='.png', delete=False) as temp:
            tmp = Path(temp.name)
        try:
            if resize:
                im.convert('RGB').resize(target, Image.Resampling.LANCZOS).save(tmp)
            elif src_path.suffix.lower() == '.png':
                shutil.copyfile(src_path, tmp)
            else:
                im.convert('RGB').save(tmp)
            os.replace(tmp, out_p)
        finally:
            tmp.unlink(missing_ok=True)
    return out_p


def _probe_lama_endpoint(url: str) -> bool:
    """Probe `f'{scheme}://{netloc}/health'` (stripping `/inpaint`), falling back to TCP socket
    connectivity on `(hostname, port)` when `/health` returns 404."""
    import socket
    from urllib.parse import urlsplit
    import httpx

    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        return False
    base_health = f'{parts.scheme}://{parts.netloc}/health'
    try:
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            resp = client.get(base_health)
        if resp.status_code == 200:
            return True
        if resp.status_code != 404:
            return False
    except Exception:
        return False
    port = parts.port or (443 if parts.scheme == 'https' else 80)
    try:
        with socket.create_connection((parts.hostname, port), timeout=1.5):
            return True
    except OSError:
        return False


def _default_lama_client(cache_dir: Path) -> LamaClient | None:
    service = current_config().services.big_lama
    if not service.enabled:
        return None
    cfg_file = ROOT / '.runtime/parallel-services.json'
    if not cfg_file.is_file():
        return None
    lama_cfg = (json.loads(cfg_file.read_text('utf-8')).get('lama') or {})
    url = service.url
    if url and lama_cfg.get('model_binding'):
        try:
            if not _probe_lama_endpoint(url):
                return None
            return LamaClient(url, lama_cfg['model_binding'], cache_dir / 'lama', timeout=service.timeout_s)
        except Exception:
            return None
    return None


def _default_ocr_manifest() -> str | None:
    env_m = current_config().services.ocr.manifest_path
    if env_m and Path(env_m).is_file():
        return env_m
    cfg_file = ROOT / '.runtime/parallel-services.json'
    if cfg_file.is_file():
        om = json.loads(cfg_file.read_text('utf-8')).get('ocr_manifest')
        if om and Path(om).is_file():
            return om
    cand = ROOT / '.runtime/ocr-models.json'
    return str(cand) if cand.is_file() else None


def _run_stage2_solver(
    src_rgb: np.ndarray,
    anchor_pack: CVAnchorPack,
    blueprint: NativeSlideBlueprint,
    ocr_lines: list[dict],
    fonts_data: dict,
    *,
    masks: dict[str, np.ndarray] | None = None,
    surface_rgb=None,
    surface_settled_mask=None,
    previous_decorations: dict | None = None,
    locked_fields: dict[str, set[str]] | None = None,
) -> dict:
    bp_in = blueprint.model_copy(deep=True)
    solve_fn = getattr(_style_measure_mod, 'solve_style_and_layout', None)
    if callable(solve_fn):
        res = _call_accepting_kwargs(
            solve_fn,
            src_rgb,
            anchor_pack,
            bp_in,
            ocr_lines,
            fonts_data,
            masks=masks,
            surface_rgb=surface_rgb,
            surface_settled_mask=surface_settled_mask,
            ink_masks=masks,
            locked_fields=locked_fields,
            previous_decorations=previous_decorations,
        )
    else:
        res = _call_accepting_kwargs(
            _style_measure_mod.refine_and_measure,
            src_rgb,
            bp_in,
            ocr_lines,
            fonts_data,
            anchor_pack=anchor_pack,
            masks=masks,
            surface_rgb=surface_rgb,
            surface_settled_mask=surface_settled_mask,
            ink_masks=masks,
            locked_fields=locked_fields,
            previous_decorations=previous_decorations,
        )
    res.setdefault('anchor_pack', anchor_pack)
    if masks is not None:
        res.setdefault('masks', masks)
    if 'source_bboxes' not in res:
        sb_map: dict[str, list[float]] = {}
        for s in blueprint.shapes:
            sb_map[s.id] = list(s.bbox)
        for a in blueprint.visual_assets:
            sb_map[a.id] = list(a.bbox)
        for t in blueprint.text_blocks:
            sb_map[t.id] = list(t.bbox)
        res['source_bboxes'] = sb_map
    return res


def _extracted_source_boxes(measured, bundle):
    boxes = dict(measured.get('source_bboxes') or {})
    for text in measured.get('text_nodes', []):
        box = _clean_canvas_mod._union_box(text['bbox'], text.get('source_text_bbox'))
        boxes[text['id']] = _clean_canvas_mod._union_box(box, boxes.get(text['id']))
    for asset in bundle.assets if bundle else ():
        box = asset.get('bbox')
        if asset.get('id') and box and len(box) == 4:
            for key in {asset['id'], asset['id'].removeprefix('svec-')}:
                boxes[key] = _clean_canvas_mod._union_box(box, boxes.get(key))
    return boxes


def _run_stage3_clean_canvas(
    src_rgb: np.ndarray,
    measured: dict,
    ocr_lines: list[dict],
    wdir: Path,
    *,
    rel_out_path: str,
    donor_paths: tuple[str | Path, ...] = (),
    layer_dir: str | Path | None = None,
    layerd_prefixes=None,
    lama_client=None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    extra_erase_mask: np.ndarray | None = None,
    mirror_root_copy: bool = False,
    asset_bundle: AssetBundle | None = None,
) -> dict:
    fn = _clean_canvas_mod.build_clean_background
    sig = inspect.signature(fn)
    supports_out_filename = (
        'out_filename' in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    master_plate = (masks or {}).get('master_plate')
    target_dir = wdir if supports_out_filename else (wdir / Path(rel_out_path).parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_fname = rel_out_path if supports_out_filename else Path(rel_out_path).name

    source_boxes = _extracted_source_boxes(measured, asset_bundle)
    confirmed_asset_ids: set[str] | None = None
    suppressed_shape_ids: set[str] | None = None
    if asset_bundle is not None:
        confirmed_asset_ids = set()
        for a in (asset_bundle.assets or []):
            aid = str(a.get('id') or '')
            if aid:
                confirmed_asset_ids.add(aid)
                if aid.startswith('svec-'):
                    confirmed_asset_ids.add(aid[5:])
        suppressed_shape_ids = set(asset_bundle.suppressed_shape_ids or [])

    try:
        bg_res = _call_accepting_kwargs(
            fn,
            src_rgb,
            measured['blueprint'].model_copy(deep=True),
            copy.deepcopy(measured['shape_styles']),
            ocr_lines,
            target_dir,
            donor_paths=donor_paths,
            layer_dir=layer_dir,
            layerd_prefixes=layerd_prefixes,
            lama_client=lama_client,
            anchor_pack=anchor_pack,
            masks={**(masks or {}), **(measured.get('masks') or {})},
            ink_masks=measured.get('masks') or masks,
            master_plate=master_plate,
            source_bboxes=source_boxes,
            decorations=measured.get('decorations'),
            extra_erase_mask=extra_erase_mask,
            confirmed_asset_ids=confirmed_asset_ids,
            preserved_shell_shape_ids=set(
                asset_bundle.preserved_shell_shape_ids
                if asset_bundle is not None
                else measured.get('preserved_shell_shape_ids', ())
            ),
            extracted_assets=asset_bundle.assets if asset_bundle else (),
            suppressed_shape_ids=suppressed_shape_ids,
            out_filename=out_fname,
        )
    except Exception:
        if lama_client is None:
            raise
        bg_res = _call_accepting_kwargs(
            fn,
            src_rgb,
            measured['blueprint'].model_copy(deep=True),
            copy.deepcopy(measured['shape_styles']),
            ocr_lines,
            target_dir,
            donor_paths=donor_paths,
            layer_dir=layer_dir,
            layerd_prefixes=layerd_prefixes,
            lama_client=None,
            anchor_pack=anchor_pack,
            masks={**(masks or {}), **(measured.get('masks') or {})},
            ink_masks=measured.get('masks') or masks,
            master_plate=master_plate,
            source_bboxes=source_boxes,
            decorations=measured.get('decorations'),
            extra_erase_mask=extra_erase_mask,
            confirmed_asset_ids=confirmed_asset_ids,
            preserved_shell_shape_ids=set(
                asset_bundle.preserved_shell_shape_ids
                if asset_bundle is not None
                else measured.get('preserved_shell_shape_ids', ())
            ),
            extracted_assets=asset_bundle.assets if asset_bundle else (),
            suppressed_shape_ids=suppressed_shape_ids,
            out_filename=out_fname,
        )
    bg_out = copy.deepcopy(bg_res)
    if bg_out.get('asset_path'):
        actual_p = Path(target_dir) / str(bg_out['asset_path'])
        wanted_p = wdir / rel_out_path
        wanted_p.parent.mkdir(parents=True, exist_ok=True)
        if actual_p.is_file() and actual_p.resolve() != wanted_p.resolve():
            shutil.copy2(actual_p, wanted_p)
        if wanted_p.is_file():
            bg_out['asset_path'] = Path(rel_out_path).as_posix()
            bg_out['sha256'] = digest(wanted_p)
            if mirror_root_copy and rel_out_path != 'bg-clean.png':
                shutil.copy2(wanted_p, wdir / 'bg-clean.png')
    return bg_out


def _run_stage4_extract_assets(
    src_rgb: np.ndarray,
    measured: dict,
    ocr_lines: list[dict],
    wdir: Path,
    *,
    assets_subdir: str,
    lama_client=None,
    use_matting: bool = True,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    asset_patches=None,
    layer_dir=None,
    text_free_surface=None,
    icon_vector_pool=None,
) -> tuple[list[dict], AssetBundle]:
    """Run Stage 4 asset extraction without mutating caller `measured`, normalizing relative POSIX paths."""
    fn = _asset_cutout_mod.extract_visual_assets
    sig = inspect.signature(fn)
    supports_subdir = (
        'assets_subdir' in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    sandbox_measured = clone_measured_state(measured)
    target_out = wdir if supports_subdir else (wdir / assets_subdir)
    target_out.mkdir(parents=True, exist_ok=True)

    extracted_assets, second_ret = _call_accepting_kwargs(
        fn,
        src_rgb,
        sandbox_measured['blueprint'],
        sandbox_measured['parent_of'],
        sandbox_measured['shape_styles'],
        ocr_lines,
        target_out,
        lama_client=lama_client,
        use_matting=use_matting,
        measured=sandbox_measured,
        anchor_pack=anchor_pack,
        masks=masks,
        assets_subdir=assets_subdir,
        asset_patches=asset_patches,
        layer_dir=layer_dir,
        text_free_surface=text_free_surface,
        icon_vector_pool=icon_vector_pool,
    )

    subdir_posix = Path(assets_subdir).as_posix().strip('/')
    norm_assets: list[dict] = []
    for a in extracted_assets:
        a_copy = dict(a)
        rel_p = a_copy.get('path')
        if rel_p:
            rel_posix = Path(str(rel_p)).as_posix().lstrip('/')
            cand_wdir = wdir / rel_posix
            cand_sub = wdir / subdir_posix / Path(rel_posix).name
            if not cand_wdir.is_file() and cand_sub.is_file():
                rel_posix = f'{subdir_posix}/{Path(rel_posix).name}'
            elif cand_wdir.is_file() and subdir_posix and not rel_posix.startswith(subdir_posix + '/'):
                cand_sub.parent.mkdir(parents=True, exist_ok=True)
                if cand_wdir.resolve() != cand_sub.resolve():
                    shutil.copy2(cand_wdir, cand_sub)
                    if cand_wdir.with_suffix('.svg').is_file():
                        shutil.copy2(cand_wdir.with_suffix('.svg'), cand_sub.with_suffix('.svg'))
                    else:
                        cand_sub.with_suffix('.svg').unlink(missing_ok=True)
                rel_posix = f'{subdir_posix}/{Path(rel_posix).name}'
            a_copy['path'] = rel_posix
            if (wdir / rel_posix).is_file():
                a_copy['sha256'] = digest(wdir / rel_posix)
        norm_assets.append(a_copy)

    raw_bundle = None
    if isinstance(second_ret, dict) and 'asset_bundle' in second_ret:
        raw_bundle = second_ret['asset_bundle']
    elif isinstance(second_ret, AssetBundle):
        raw_bundle = second_ret
    elif '_asset_bundle' in sandbox_measured:
        raw_bundle = sandbox_measured['_asset_bundle']

    bundle = normalize_asset_bundle(raw_bundle, sandbox_measured)
    bundle.assets = norm_assets
    # If legacy `extract_visual_assets` discovered dividers in-place on `sandbox_measured['blueprint']`, capture them!
    if not bundle.discovered_dividers:
        orig_sids = {s.id for s in measured['blueprint'].shapes}
        extra_divs = [
            s.model_copy(deep=True)
            for s in sandbox_measured['blueprint'].shapes
            if s.id not in orig_sids and s.role == 'divider_line'
        ]
        if extra_divs:
            bundle.discovered_dividers = extra_divs
    return norm_assets, bundle


def _run_stage6_synthesize_ir(
    *,
    source_path: Path,
    source_sha256: str,
    image_size: tuple[int, int],
    measured: dict,
    bg_result: dict,
    asset_bundle: AssetBundle,
    ocr_lines: list[dict],
    out_dir: Path,
    ir_filename: str = 'slideir.json',
    layout_data: dict | None = None,
) -> tuple[dict, Path]:
    fn = _synthesizer_mod.synthesize_slide_ir
    m_for_ir = clone_measured_state(measured)
    m_for_ir['_asset_bundle'] = asset_bundle
    # If `synthesizer.py` doesn't accept `asset_bundle` yet, apply bundle filter on the temporary clone ONLY
    sig = inspect.signature(fn)
    has_bundle_param = (
        'asset_bundle' in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    if not has_bundle_param:
        sup_s = set(asset_bundle.suppressed_shape_ids)
        sup_t = set(asset_bundle.suppressed_text_ids)
        if sup_s:
            m_for_ir['blueprint'].shapes = [s for s in m_for_ir['blueprint'].shapes if s.id not in sup_s]
        if sup_t:
            m_for_ir['text_nodes'] = [t for t in m_for_ir['text_nodes'] if str(t['id']) not in sup_t]
        existing_sids = {s.id for s in m_for_ir['blueprint'].shapes}
        for div in asset_bundle.discovered_dividers:
            if div.id not in existing_sids:
                m_for_ir['blueprint'].shapes.append(div.model_copy(deep=True))
                m_for_ir['shape_styles'].setdefault(
                    div.id,
                    {'fill': 'none', 'line': {'color': (div.stroke_color or 'FFFFFF').upper(), 'width_pt': max(1.0, float(div.stroke_width_pt or 1.2))}},
                )
                if div.parent_id:
                    m_for_ir['parent_of'][div.id] = div.parent_id

    if ir_filename == 'slideir.json':
        ir, ir_path = _call_accepting_kwargs(
            fn,
            source_path=source_path,
            source_sha256=source_sha256,
            image_size=image_size,
            target_size=image_size,
            measured=m_for_ir,
            bg_result=bg_result,
            extracted_assets=asset_bundle.assets,
            asset_bundle=asset_bundle,
            ocr_lines=ocr_lines,
            layout_data=layout_data,
            out_dir=out_dir,
        )
        return ir, ir_path

    # Preserve existing `out_dir / 'slideir.json'` when synthesizing a candidate IR file in `out_dir`
    main_ir = out_dir / 'slideir.json'
    saved_bytes = main_ir.read_bytes() if main_ir.is_file() else None
    try:
        ir, tmp_ir_path = _call_accepting_kwargs(
            fn,
            source_path=source_path,
            source_sha256=source_sha256,
            image_size=image_size,
            target_size=image_size,
            measured=m_for_ir,
            bg_result=bg_result,
            extracted_assets=asset_bundle.assets,
            asset_bundle=asset_bundle,
            ocr_lines=ocr_lines,
            layout_data=layout_data,
            out_dir=out_dir,
        )
        cand_path = out_dir / ir_filename
        shutil.copy2(tmp_ir_path, cand_path)
    finally:
        if saved_bytes is not None:
            main_ir.write_bytes(saved_bytes)
    return ir, cand_path


def _compute_foreground_footprint(
    src_rgb: np.ndarray,
    measured: dict,
    asset_bundle: AssetBundle | None = None,
) -> np.ndarray:
    """Compute boolean foreground erase footprint mask `(H, W)` for `delta_erase` calculation."""
    h, w = src_rgb.shape[:2]
    fp = np.zeros((h, w), dtype=bool)
    bp: NativeSlideBlueprint = measured['blueprint']
    bundle = normalize_asset_bundle(asset_bundle, measured)
    sup_s = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
    sup_t = set(bundle.suppressed_text_ids)
    src_bbs = _extracted_source_boxes(measured, bundle)

    def _add(box: list[float], pad: int) -> None:
        x0 = max(0, int(math.floor(float(box[0]))) - pad)
        y0 = max(0, int(math.floor(float(box[1]))) - pad)
        x1 = min(w, int(math.ceil(float(box[0]) + float(box[2]))) + pad)
        y1 = min(h, int(math.ceil(float(box[1]) + float(box[3]))) + pad)
        if x1 > x0 and y1 > y0:
            fp[y0:y1, x0:x1] = True

    for sid, record in measured.get('decorations', {}).items():
        if sid in bundle.preserved_shell_shape_ids:
            continue
        if 'roi_bbox' in record:
            x,y,rw,rh = record['roi_bbox']
            fp[y:y+rh,x:x+rw] |= record['local_bool_mask']
    for s in bp.shapes:
        if s.id in sup_s:
            continue
        pad = 28 if s.role in ('section_tag', 'connector_arrow', 'outer_group_frame', 'banner') else 18
        _add(s.bbox, pad)
        if s.id in src_bbs:
            _add(src_bbs[s.id], pad)

    confirmed_a = set()
    for a_b in (bundle.assets or []):
        aid_b = str(a_b.get('id') or '')
        if aid_b:
            if a_b.get('bbox') and len(a_b['bbox']) == 4:
                _add(a_b['bbox'], 0)
            confirmed_a.add(aid_b)
            if aid_b.startswith('svec-'):
                confirmed_a.add(aid_b[5:])

    for a in bp.visual_assets:
        if a.id not in confirmed_a and f'svec-{a.id}' not in confirmed_a:
            continue
        pad = 22 if a.asset_kind == 'logo' else 14
        _add(a.bbox, pad)
        if a.id in src_bbs:
            _add(src_bbs[a.id], pad)

    for tb in bp.text_blocks:
        if tb.id in sup_t or getattr(tb, 'intrinsic', False):
            continue
        _add(tb.bbox, 8)
    return fp


def refresh_clean_background_incremental(
    src_rgb: np.ndarray,
    pass1_measured: dict,
    pass1_bundle: AssetBundle,
    pass1_bg_result: dict,
    cand_measured: dict,
    cand_bundle: AssetBundle,
    ocr_lines: list[dict],
    wdir: Path,
    *,
    donor_paths: tuple[str | Path, ...] = (),
    layer_dir: str | Path | None = None,
    layerd_prefixes=None,
    lama_client=None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    rel_out_path: str = 'pass2_cand/bg-clean.png',
) -> tuple[dict, dict]:
    """Incrementally refresh `pass2_cand/bg-clean.png` on `delta_erase` (`old_footprints ^ new_footprints`
    or exposed source remnants) without mutating `pass1/bg-clean.png`."""
    h, w = src_rgb.shape[:2]
    cand_bg_spec = cand_measured['blueprint'].background
    if cand_bg_spec.mode != 'scenery_cleanplate' and not cand_bg_spec.scenery_keep_bboxes:
        return {
            'mode': cand_bg_spec.mode,
            'color': cand_bg_spec.primary_color.upper(),
            'asset_id': None,
            'asset_path': None,
            'sha256': None,
        }, {'refreshed': False, 'delta_pixels': 0}

    old_fp = _compute_foreground_footprint(src_rgb, pass1_measured, pass1_bundle)
    new_fp = _compute_foreground_footprint(src_rgb, cand_measured, cand_bundle)
    newly_erased = new_fp & (~old_fp)
    uncovered = old_fp & (~new_fp)
    delta_mask = newly_erased | uncovered
    shell_changes = set(pass1_bundle.preserved_shell_shape_ids) ^ set(cand_bundle.preserved_shell_shape_ids)
    shell_region = np.zeros_like(delta_mask)
    for state in (pass1_measured, cand_measured):
        for shape in state['blueprint'].shapes:
            if shape.id in shell_changes:
                x, y, width, height = shape.bbox
                shell_region[
                    max(0, int(y)) : max(0, math.ceil(y + height)), max(0, int(x)) : max(0, math.ceil(x + width))
                ] = True
    delta_mask |= shell_region
    for sid in pass1_measured.get('decorations', {}).keys() | cand_measured.get('decorations', {}).keys():
        old = pass1_measured.get('decorations', {}).get(sid, {})
        new = cand_measured.get('decorations', {}).get(sid, {})
        if old.get('digest') != new.get('digest'):
            for record in (old, new):
                if 'roi_bbox' in record:
                    rx, ry, rw, rh = record['roi_bbox']
                    delta_mask[ry : ry + rh, rx : rx + rw] |= record['local_bool_mask']
    delta_px = int(delta_mask.sum())

    p1_rel = pass1_bg_result.get('asset_path')
    p1_file = (wdir / str(p1_rel)) if p1_rel else None

    if delta_px == 0 and p1_file is not None and p1_file.is_file():
        dst = wdir / rel_out_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p1_file, dst)
        return {
            **pass1_bg_result,
            'asset_path': rel_out_path,
            'sha256': digest(dst),
        }, {'refreshed': False, 'delta_pixels': 0}

    # Build extra erase mask covering newly erased regions + any exposed source foreground CCs near shrunk/moved items
    extra_erase = newly_erased.copy()
    if uncovered.any() and p1_file is not None and p1_file.is_file():
        p1_bg_rgb = np.asarray(Image.open(p1_file).convert('RGB'))
        de_rem = delta_e_cie2000(rgb_to_lab(src_rgb), rgb_to_lab(p1_bg_rgb))
        # Exposed source remnants around uncovered perimeter that still linger in pass1_bg_rgb
        dil_unc = cv2.dilate(uncovered.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        static_m = (masks or {}).get('static_master_mask')
        rem_guard = (~static_m) if (static_m is not None and static_m.shape == (h, w)) else np.ones((h, w), dtype=bool)
        # Re-inpaint newly erased + uncovered neighborhood cleanly
        extra_erase |= (dil_unc & (de_rem < 3.0) & rem_guard & new_fp)

    fresh_bg = _run_stage3_clean_canvas(
        src_rgb,
        cand_measured,
        ocr_lines,
        wdir,
        rel_out_path=rel_out_path,
        donor_paths=donor_paths,
        layer_dir=layer_dir,
        layerd_prefixes=layerd_prefixes,
        lama_client=lama_client,
        anchor_pack=anchor_pack,
        masks=masks,
        extra_erase_mask=extra_erase if extra_erase.any() else None,
        mirror_root_copy=False,
        asset_bundle=cand_bundle,
    )

    # Localize update strictly to dilated `delta_mask` CCs so unrelated slide regions remain bit-identical to Pass 1!
    cand_file = wdir / rel_out_path
    if p1_file is not None and p1_file.is_file() and cand_file.is_file() and delta_px > 0:
        p1_arr = np.asarray(Image.open(p1_file).convert('RGB'))
        c_arr = np.asarray(Image.open(cand_file).convert('RGB'))
        if p1_arr.shape == c_arr.shape:
            blend_region = cv2.dilate(delta_mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            # Where a phantom shape was dropped (`uncovered & ~new_fp`) over static master or clean background, restore source/master
            master_plate = (masks or {}).get('master_plate')
            master_valid = (masks or {}).get('master_valid_mask')
            out_arr = p1_arr.copy()
            out_arr[blend_region] = c_arr[blend_region]
            if master_plate is not None and master_plate.shape == (h, w, 3):
                restore_m = uncovered & (~new_fp) & ~shell_region
                if master_valid is not None and master_valid.shape == (h, w):
                    restore_m &= master_valid
                if restore_m.any():
                    out_arr[restore_m] = master_plate[restore_m]
            Image.fromarray(out_arr).save(cand_file)
            fresh_bg['sha256'] = digest(cand_file)

    return fresh_bg, {'refreshed': True, 'delta_pixels': delta_px}


def _stage_verified_subset(page: dict, state: dict, iteration: int) -> None:
    """Regenerate the backing and SlideIR for the objects actually being retained."""
    base = page['pass1_state']
    wdir = page['work_dir']
    ocr_lines = page['ocr_data'].get('lines', [])
    measured = state['measured']
    # Only reuse vectors whose source specification and extracted placement are unchanged.
    base_specs = {a.id: a.model_dump() for a in base['measured']['blueprint'].visual_assets}
    expected_specs = dict(base_specs)
    current_specs = {a.id: a.model_dump() for a in measured['blueprint'].visual_assets}
    base_assets = {a['id']: a for a in base['asset_bundle'].assets}
    patched_ids = set(page.get('_review_modified_ids', ()))
    candidate = page.get('_verified_candidate_state')
    if candidate:
        candidate_specs = {a.id: a.model_dump() for a in candidate['measured']['blueprint'].visual_assets}
        for asset in candidate['asset_bundle'].assets:
            if (asset.get('is_svg_vector') and asset['id'] not in patched_ids
                    and candidate_specs.get(asset['id']) == current_specs.get(asset['id'])):
                base_assets[asset['id']] = asset
                expected_specs[asset['id']] = candidate_specs.get(asset['id'])
    for index, asset in enumerate(state['asset_bundle'].assets):
        original = base_assets.get(asset['id'])
        if (asset['id'] in patched_ids or not original or asset.get('is_svg_vector') or not original.get('is_svg_vector')
                or expected_specs.get(asset['id']) != current_specs.get(asset['id'])
                or original.get('bbox') != asset.get('bbox')):
            continue
        path = wdir / original['path']
        if path.is_file() and path.with_suffix('.svg').is_file() and digest(path) == original.get('sha256'):
            state['asset_bundle'].assets[index] = copy.deepcopy(original)
    state['extracted_assets'] = copy.deepcopy(state['asset_bundle'].assets)
    refresh = set(measured.pop('_refresh_decorations', ()))
    surface = page.get('text_free_surface')
    valid_surface = surface is not None and isinstance(surface.plate_rgb, np.ndarray) and surface.plate_rgb.shape == page['source_rgb'].shape
    settled = surface.settled_mask.astype(bool) if valid_surface and isinstance(surface.settled_mask, np.ndarray) and surface.settled_mask.shape == page['source_rgb'].shape[:2] else np.zeros(page['source_rgb'].shape[:2], dtype=bool)
    if refresh:
        source = page['source_rgb']
        ink = _style_measure_mod._build_fg_ink_mask(
            source,
            rgb_to_lab(source),
            measured['blueprint'],
            page.get('anchor_pack'),
            page.get('masks'),
            page.get('masks'),
        )
        measured['masks'] = {**(measured.get('masks') or {}), 'fg_ink_mask': ink}
        if valid_surface:
            source = surface.plate_rgb
            ink = ink.astype(bool) & ~settled
        for shape in measured['blueprint'].shapes:
            if shape.id in refresh:
                measured['decorations'][shape.id] = _style_measure_mod.measure_decoration(
                    source, shape, measured['blueprint'], ink, measured['shape_styles'][shape.id]
                )
    # Individually accepted groups can combine two separately budgeted selections.
    bundle = state['asset_bundle']
    if bundle.preserved_shell_shape_ids:
        source = surface.plate_rgb if valid_surface else page['source_rgb']
        shell_ink = (measured.get('masks') or {}).get('fg_ink_mask')
        if shell_ink is not None:
            shell_ink = shell_ink.astype(bool) & ~settled
        bundle.preserved_shell_shape_ids = _style_measure_mod._preserved_scenery_shells(
            source, rgb_to_lab(source), measured['blueprint'], measured['parent_of'],
            measured['shape_styles'], measured.get('decorations', {}),
            shell_ink,
            eligible_ids=set(bundle.preserved_shell_shape_ids),
            content_source=page['source_rgb'],
        )
        measured['preserved_shell_shape_ids'] = list(bundle.preserved_shell_shape_ids)
    bg, _ = refresh_clean_background_incremental(
        page['source_rgb'], base['measured'], base['asset_bundle'], base['bg_result'],
        state['measured'], state['asset_bundle'], ocr_lines, wdir,
        donor_paths=page['donor_paths'], layer_dir=page['layer_dir'], lama_client=page['lama_client'],
        layerd_prefixes=page['text_free_surface'].prefixes if page.get('text_free_surface') else None,
        anchor_pack=page['anchor_pack'], masks=page['masks'],
        rel_out_path=f'pass2_hybrid/{iteration}/bg-clean.png',
    )
    ir, ir_path = _run_stage6_synthesize_ir(
        source_path=page['source_path'], source_sha256=page['source_sha256'], image_size=page['image_size'],
        measured=state['measured'], bg_result=bg, asset_bundle=state['asset_bundle'],
        ocr_lines=ocr_lines, out_dir=wdir, ir_filename='slideir.json', layout_data=page.get('layout_data'),
    )
    page.update(measured=state['measured'], asset_bundle=state['asset_bundle'],
                extracted_assets=state['extracted_assets'], bg_result=bg, ir=ir, ir_path=ir_path)


def _restore_first_pass(page: dict) -> None:
    base = page['pass1_state']
    path = page['work_dir'] / 'slideir.json'
    shutil.copy2(base['ir_path'], path)
    page.update(measured=clone_measured_state(base['measured']), asset_bundle=normalize_asset_bundle(base['asset_bundle']),
                extracted_assets=copy.deepcopy(base['extracted_assets']), bg_result=copy.deepcopy(base['bg_result']),
                ir=copy.deepcopy(base['ir']), ir_path=path)


def _render_deck_with_provenance(
    pptx_path: str | Path,
    ir_paths: list[str | Path],
    out_dir: str | Path,
    fallback_previews: list[Path] = (),
) -> tuple[list[Path], str]:
    """Render deck once and return `(render_paths, render_backend)` (`'office_com'` vs `'preview_fallback'`)."""
    out_root = Path(out_dir)
    renders = render_pptx_slides_once(pptx_path, ir_paths, out_root, fallback_previews=fallback_previews)
    report_file = out_root / 'report.json'
    if report_file.is_file():
        try:
            rep = json.loads(report_file.read_text('utf-8'))
            if rep.get('status') == 'PASS_APP_AUTOMATED':
                return renders, 'office_com'
        except Exception:
            pass
    # Also check if rendered sha256 differs from fallback preview (e.g. custom test stub)
    if renders and fallback_previews and len(renders) == len(fallback_previews):
        if all(r.is_file() and f.is_file() and digest(r) == digest(f) for r, f in zip(renders, fallback_previews)):
            return renders, 'preview_fallback'
    return renders, 'preview_fallback'


def _office_text_layouts(renders, backend, pptx_path, pages, *, require_png=False):
    """Read actual line rectangles only for the rendered deck, page and coordinate system."""
    layouts = {}
    if backend != 'office_com':
        return layouts
    file_hash = digest(Path(pptx_path))
    for index, (render, page) in enumerate(zip(renders, pages), 1):
        boxes = read_office_text_layout(render, index, page['image_size'], file_hash, require_png=require_png)
        if boxes is not None:
            layouts[index] = boxes
    return layouts


def _prepare_page_perception(source_path, work_dir, *, fonts_data=None, ocr_data=None,
                             layer_dir=None, layout_data=None, anchor_pack=None, masks=None,
                             lama_client=None, deck_master=None, deck_style=None, precomputed=False):
    src_p = Path(source_path).resolve()
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    pass1_dir = wdir / 'pass1'
    pass1_dir.mkdir(parents=True, exist_ok=True)

    snap = snapshot(src_p, wdir / 'snapshot')
    canonical_src = Path(snap['path'])
    src_name = src_p.name if src_p.suffix.lower() == '.png' else f'{src_p.stem}.png'
    page_src_path = wdir / src_name
    shutil.copy2(canonical_src, page_src_path)

    with Image.open(canonical_src) as im:
        src_rgb = np.asarray(im.convert('RGB'))
    h, w = src_rgb.shape[:2]

    cache_dir = wdir / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    if ocr_data is None:
        manifest_p = _default_ocr_manifest()
        if not manifest_p:
            raise RuntimeError('OCR manifest unavailable for native_synthesis')
        ocr_data = local_ocr(snap, cache_dir, manifest_p)

    ocr_lines = ocr_data.get('lines', [])
    if fonts_data is None:
        fonts_data = font_manifest([str(ln.get('text', '')) for ln in ocr_lines])

    if current_config().services.layerd.enabled and not precomputed and layer_dir is None and (ROOT / '.runtime/parallel-services.json').is_file():
        try:
            layer_dir, _ = layer_evidence(snap, cache_dir)
        except Exception:
            layer_dir = None

    if current_config().services.pp_doclayout.enabled and not precomputed and layout_data is None:
        try:
            if layout_evidence.available():
                layout_data = layout_evidence.detect(snap, cache_dir)
        except Exception:
            layout_data = None

    if not precomputed and lama_client is None:
        lama_client = _default_lama_client(cache_dir)

    if anchor_pack is None or masks is None:
        anchor_pack, masks = build_cv_anchor_pack(
            src_rgb,
            ocr_data,
            cache_dir=cache_dir,
            source_sha256=snap['source_sha256'],
            layer_dir=layer_dir,
            layout_data=layout_data,
            deck_master=deck_master or deck_style,
        )

    return dict(snap=snap, page_src_path=page_src_path, src_rgb=src_rgb, ocr_data=ocr_data,
                fonts_data=fonts_data, layer_dir=layer_dir, layout_data=layout_data,
                lama_client=lama_client, anchor_pack=anchor_pack, masks=masks, cache_dir=cache_dir)


def reconstruct_page_native(
    source_path: str | Path,
    work_dir: str | Path,
    *,
    config: Image2PPTConfig | dict | str | Path | None = None,
    donor_paths: tuple[str | Path, ...] = (),
    fonts_data: dict | None = None,
    ocr_data: dict | None = None,
    layer_dir: str | Path | None = None,
    layout_data: dict | None = None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    lama_client=None,
    deck_style: dict | None = None,
    deck_master: dict | None = None,
    job=None,
    use_matting: bool = _UNSET,
    icon_vector_pool=None,
    pre_blueprint: NativeSlideBlueprint | None = None,
    pre_blueprint_receipt: dict | None = None,
) -> dict:
    """Run Stages 0–4 & 6 on one slide image with immutable `pass1/` snapshots."""
    cfg = config if isinstance(config, Image2PPTConfig) else (load_config(config) if config is not None else current_config())
    if use_matting is _UNSET:
        use_matting = cfg.synthesis.use_matting
    with config_scope(cfg):
        prep = _prepare_page_perception(
            source_path, work_dir, fonts_data=fonts_data, ocr_data=ocr_data, layer_dir=layer_dir,
            layout_data=layout_data, anchor_pack=anchor_pack, masks=masks, lama_client=lama_client,
            deck_master=deck_master, deck_style=deck_style, precomputed=pre_blueprint is not None,
        )
        snap, page_src_path, src_rgb = prep['snap'], prep['page_src_path'], prep['src_rgb']
        ocr_data, fonts_data = prep['ocr_data'], prep['fonts_data']
        layer_dir, layout_data, lama_client = prep['layer_dir'], prep['layout_data'], prep['lama_client']
        anchor_pack, masks, cache_dir = prep['anchor_pack'], prep['masks'], prep['cache_dir']
        ocr_lines = ocr_data.get('lines', [])
        h, w = src_rgb.shape[:2]
        wdir = Path(work_dir).resolve()
        pass1_dir = wdir / 'pass1'

        if pre_blueprint is not None:
            blueprint, bp_receipt = pre_blueprint, pre_blueprint_receipt or {}
        else:
            blueprint, bp_receipt = extract_blueprint(
                page_src_path,
                ocr_data,
                layout_data,
                cache_dir,
                deck_style=deck_style,
                anchor_pack=anchor_pack,
                masks=masks,
                layer_dir=layer_dir,
                deck_master=deck_master,
                job=job,
            )

        text_free_surface = build_text_free_plate(src_rgb, blueprint, ocr_lines, layer_dir, anchor_pack=anchor_pack, masks=masks)
        measured = _run_stage2_solver(
            src_rgb,
            anchor_pack,
            blueprint,
            ocr_lines,
            fonts_data,
            surface_rgb=text_free_surface.plate_rgb,
            surface_settled_mask=text_free_surface.settled_mask,
            masks=masks,
        )
        # Source roles are captured before anchor fitting. An oversized output picture
        # must never define its own exemption from the editable-text audit.
        raw_plan = (bp_receipt or {}).get('blueprint')
        if raw_plan and bp_receipt.get('source_sha256') == snap['source_sha256']:
            context = source_scene_context(NativeSlideBlueprint.model_validate(raw_plan), snap['source_sha256'])
        elif not raw_plan:
            context = source_scene_context(blueprint, snap['source_sha256'])
        else:
            context = {'source_sha256': snap['source_sha256'], 'panel_ids': [], 'embedded_ui': [], 'scenery': []}
        write(wdir / 'native-source-context.json', context)
        measured['source_panel_ids'] = context['panel_ids']
        pass1_measured = clone_measured_state(measured)

        extracted_assets, asset_bundle = _run_stage4_extract_assets(
            src_rgb,
            pass1_measured,
            ocr_lines,
            wdir,
            assets_subdir='pass1/assets',
            layer_dir=layer_dir,
            text_free_surface=text_free_surface,
            icon_vector_pool=icon_vector_pool,
            lama_client=lama_client,
            use_matting=use_matting,
            anchor_pack=anchor_pack,
            masks=masks,
        )
        pass1_measured['_asset_bundle'] = asset_bundle

        bg_result = _run_stage3_clean_canvas(
            src_rgb,
            pass1_measured,
            ocr_lines,
            wdir,
            rel_out_path='pass1/bg-clean.png',
            layerd_prefixes=text_free_surface.prefixes,
            donor_paths=donor_paths,
            layer_dir=layer_dir,
            lama_client=lama_client,
            anchor_pack=anchor_pack,
            masks=masks,
            mirror_root_copy=True,
            asset_bundle=asset_bundle,
        )

        ir, ir_path = _run_stage6_synthesize_ir(
            source_path=page_src_path,
            source_sha256=snap['source_sha256'],
            image_size=(w, h),
            measured=pass1_measured,
            layout_data=layout_data,
            bg_result=bg_result,
            asset_bundle=asset_bundle,
            ocr_lines=ocr_lines,
            out_dir=wdir,
            ir_filename='slideir.json',
        )
        shutil.copy2(ir_path, pass1_dir / 'slideir.json')

        pass1_state = {
            'measured': clone_measured_state(pass1_measured),
            'asset_bundle': normalize_asset_bundle(asset_bundle),
            'extracted_assets': copy.deepcopy(extracted_assets),
            'bg_result': copy.deepcopy(bg_result),
            'ir': copy.deepcopy(ir),
            'ir_path': pass1_dir / 'slideir.json',
            'ocr_data': ocr_data,
            'work_dir': wdir,
        }
        return {
            'work_dir': wdir,
            'source_path': page_src_path,
            'source_rgb': src_rgb,
            'source_sha256': snap['source_sha256'],
            'image_size': (w, h),
            'ocr_data': ocr_data,
            'layout_data': layout_data,
            'layer_dir': layer_dir,
            'text_free_surface': text_free_surface,
            'anchor_pack': anchor_pack,
            'masks': masks,
            'deck_master': deck_master,
            'fonts_data': fonts_data,
            'blueprint': blueprint,
            'blueprint_receipt': bp_receipt,
            'measured': pass1_measured,
            'bg_result': bg_result,
            'extracted_assets': extracted_assets,
            'asset_bundle': asset_bundle,
            'ir': ir,
            'ir_path': ir_path,
            'lama_client': lama_client,
            'donor_paths': donor_paths,
            'pass1_state': pass1_state,
        }


_SLIDE_IMG_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}


def _decode_zip_name(info: zipfile.ZipInfo) -> str:
    """Decode non-UTF8 Windows GBK/CP437 entry filenames reliably."""
    name = info.filename
    if not (info.flag_bits & 0x800):
        try:
            name = name.encode('cp437').decode('gb18030')
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return name


def unpack_slide_zip(zip_path: str | Path, dest_dir: str | Path) -> list[Path]:
    """Unpack slide images from a .zip archive (handling Windows GBK names) sorted naturally."""
    zp = Path(zip_path).resolve()
    if not zp.is_file():
        raise FileNotFoundError(f'Missing zip archive: {zp}')
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    used_paths: set[Path] = set()
    with zipfile.ZipFile(zp, 'r') as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            decoded = _decode_zip_name(info)
            parts = [p for p in Path(decoded.replace('\\', '/')).parts if p not in ('', '.')]
            if not parts or '..' in parts or any(p == '__MACOSX' for p in parts) or parts[-1].startswith('._'):
                continue
            base = parts[-1]
            if Path(base).suffix.lower() not in _SLIDE_IMG_EXTS:
                continue
            dest = dest_root / base
            if dest in used_paths:
                stem, suf = Path(base).stem, Path(base).suffix
                idx = 2
                while (dest_root / f'{stem}_{idx}{suf}') in used_paths:
                    idx += 1
                dest = dest_root / f'{stem}_{idx}{suf}'
            used_paths.add(dest)
            with zf.open(info, 'r') as src_f:
                dest.write_bytes(src_f.read())
            extracted.append(dest)

    def _natural_key(p: Path) -> tuple[int, int, str]:
        m = re.search(r'(\d+)', p.stem)
        return (0, int(m.group(1)), p.name.lower()) if m else (1, 0, p.name.lower())

    return sorted(extracted, key=_natural_key)


def _verify_calibrated_text(page, original, candidate, changes, before_lines, after_lines):
    """Keep only changes whose actual Office ink improves without newly wrapping or colliding."""
    original_nodes = {n['id']: n for n in page['ir']['nodes'] if n['type'] == 'text'}
    proposed_nodes = {**original_nodes, **changes}
    expected_rows = {key: len(lines) for key, lines in before_lines.items()}
    regressions = _office_text_regressions(original_nodes, proposed_nodes, before_lines, after_lines, expected_rows)
    old_spill = _office_card_overflows(page['measured'], before_lines, page.get('anchor_pack'))
    new_spill = _office_card_overflows(page['measured'], after_lines, page.get('anchor_pack'))
    source = page['source_rgb']
    before_error = np.abs(original.astype(np.int16) - source)
    after_error = np.abs(candidate.astype(np.int16) - source)
    previous_layout = _native_layout_conflicts(page['measured'], page['ir'], before_lines)
    next_ir = {**page['ir'], 'nodes': list(proposed_nodes.values())}
    actual_layout = _native_layout_conflicts(page['measured'], next_ir, after_lines)
    rejected = (
        set(actual_layout['severe_card_overflow_names']) - set(previous_layout['severe_card_overflow_names'])
    ) & changes.keys()
    prev_stateless = _native_layout_conflicts(page['measured'], page['ir'], None)
    next_stateless = _native_layout_conflicts(page['measured'], next_ir, None)
    rejected.update((set(next_stateless['severe_card_overflow_names'])
                     - set(prev_stateless['severe_card_overflow_names'])) & changes.keys())
    for pair in actual_layout['text_on_text_overlap_pairs']:
        if pair not in previous_layout['text_on_text_overlap_pairs']:
            rejected.update(changes.keys() & set(pair))

    def local_error(errors, boxes):
        x = max(0, math.floor(min(b[0] for b in boxes)) - 3)
        y = max(0, math.floor(min(b[1] for b in boxes)) - 3)
        right = min(source.shape[1], math.ceil(max(b[0] + b[2] for b in boxes)) + 3)
        bottom = min(source.shape[0], math.ceil(max(b[1] + b[3] for b in boxes)) + 3)
        return errors[y:bottom, x:right].sum()

    measured = page['measured']
    roles = {s.id: s.role for s in getattr(measured.get('blueprint'), 'shapes', ())}
    parents = measured.get('parent_of', {})
    carriers = {
        'card',
        'subcard',
        'header_pill',
        'banner',
        'section_tag',
        'arrow_tag',
        'dropdown_box',
        'outer_group_frame',
    }
    assets = {a['id']: a for a in page['ir'].get('assets', [])}
    nodes = {n['id']: n for n in page['ir']['nodes']}
    image_support = {}

    def coverage(line, box):
        return _inter_area(line, box) / max(1.0, line[2] * line[3])

    def touches_obstacle(node, old, new):
        for obj in nodes.values():
            if obj['type'] not in ('image', 'shape') or obj['id'] == node['id']:
                continue
            box = obj['bbox']
            if not any(_inter_area(line, box) for line in new):
                continue
            role = roles.get(obj['id'], obj.get('role'))
            geom = obj.get('geometry')
            lower = obj.get('z', 0) < node.get('z', 0)
            plain = obj['type'] == 'shape' and geom not in ('custom', 'line') and not obj['id'].startswith('svec-')
            inferred = not role and node.get('transparent_cells') and min(box[2:]) >= 24
            if lower and plain and (role in carriers or inferred):
                host_ids = {parents.get(node['id'])}
                if node.get('transparent_cells'):
                    consumed = set(node.get('evidence_ids', []))
                    for text in measured.get('text_nodes', []):
                        tid = text['id']
                        source_box = text.get('source_text_bbox', text.get('bbox'))
                        if (
                            f'ev-{tid}' in consumed
                            and source_box
                            and any(coverage(line, source_box) >= 0.5 for line in old)
                        ):
                            host_ids.add(parents.get(tid))
                reference = [node['source_text_bbox']] if node.get('source_text_bbox') else old
                if (
                    obj['id'] in host_ids
                    or min(coverage(line, box) for line in reference) >= 0.75
                    and min(coverage(line, box) for line in new) >= min(coverage(line, box) for line in old)
                ):
                    continue
            x, y, w, h = box
            x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
            x1, y1 = min(source.shape[1], math.ceil(x + w)), min(source.shape[0], math.ceil(y + h))
            if x1 <= x0 or y1 <= y0:
                continue

            def occupied(lines):
                mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                for lx, ly, lw, lh in lines:
                    left, top = max(x0, x, lx), max(y0, y, ly)
                    right, bottom = min(x1, x + w, lx + lw), min(y1, y + h, ly + lh)
                    if right <= left or bottom <= top:
                        continue
                    ix, iy = math.floor(left), math.floor(top)
                    cols, rows = np.arange(ix, math.ceil(right)), np.arange(iy, math.ceil(bottom))
                    widths = np.minimum(cols + 1, right) - np.maximum(cols, left)
                    heights = np.minimum(rows + 1, bottom) - np.maximum(rows, top)
                    view = mask[iy - y0 : math.ceil(bottom) - y0, ix - x0 : math.ceil(right) - x0]
                    np.maximum(view, heights[:, None] * widths, out=view)
                return mask

            added = np.maximum(0, occupied(new) - occupied(old))
            if obj['type'] == 'image' and page.get('work_dir') and obj.get('asset_id') in assets:
                if obj['id'] not in image_support:
                    path = Path(page['work_dir']) / assets[obj['asset_id']]['path']
                    if path.is_file():
                        with Image.open(path) as image:
                            alpha = (
                                image.convert('RGBA')
                                .getchannel('A')
                                .resize((math.ceil(x + w) - math.floor(x), math.ceil(y + h) - math.floor(y)))
                            )
                            image_support[obj['id']] = (
                                np.asarray(alpha)[
                                    y0 - math.floor(y) : y1 - math.floor(y),
                                    x0 - math.floor(x) : x1 - math.floor(x),
                                ]
                                > 32
                            )
                if obj['id'] in image_support:
                    added *= image_support[obj['id']]
            pixels = added > 0
            if not pixels.any():
                continue
            depth_x, depth_y = added.sum(axis=1).max(), added.sum(axis=0).max()
            if min(w, h) <= 3 or geom == 'line' or role == 'divider_line':
                vertical = h > w
                cross = depth_x if vertical else depth_y
                axis = 0 if vertical else 1
                center = box[axis] + box[axis + 2] / 2

                def crosses(lines):
                    return any(line[axis] < center < line[axis] + line[axis + 2] for line in lines)

                if (cross >= 1 or crosses(new) and not crosses(old)) and np.count_nonzero(
                    pixels.any(axis=1 if vertical else 0)
                ) >= 4:
                    return True
            elif min(depth_x, depth_y) > 1 and added.sum() > 4:
                return True
            if after_error[y0:y1, x0:x1][pixels].mean() > before_error[y0:y1, x0:x1][pixels].mean() + 1:
                return True
        return False

    for key, node in changes.items():
        if node['type'] == 'table':
            cells = [f'{key}[{ri},{ci}]' for ri, row in enumerate(node['rows'], 1)
                     for ci, text in enumerate(row, 1) if text]
            for cell in cells:
                old, new = before_lines.get(cell), after_lines.get(cell)
                if (not old or not new or len(old) != len(new)
                        or touches_obstacle(node, old, new)
                        or local_error(after_error, old + new) > local_error(before_error, old + new)):
                    rejected.add(key)
                    break
            table_boxes = [nodes[key]['bbox'], node['bbox']]
            if local_error(after_error, table_boxes) >= local_error(before_error, table_boxes):
                rejected.add(key)
            continue
        if (key in regressions or not after_lines.get(key) or len(after_lines[key]) != len(before_lines[key])
                or new_spill.get(key, 0) > old_spill.get(key, 0) + 1):
            rejected.add(key)
            continue
        if touches_obstacle(node, before_lines[key], after_lines[key]):
            rejected.add(key)
            continue
        for peer, lines in after_lines.items():
            if peer == key or peer not in before_lines:
                continue
            overlap = max((_ioa(a, b) for a in after_lines[key] for b in lines), default=0)
            if overlap >= .20:
                previous = max((_ioa(a, b) for a in before_lines[key] for b in before_lines[peer]), default=0)
                if overlap > previous + .10:
                    rejected.add(key)
                    break
        boxes = [node['source_text_bbox'], *before_lines[key], *after_lines[key]]
        if local_error(after_error, boxes) >= local_error(before_error, boxes):
            rejected.add(key)
    if not rejected and after_error.sum() > before_error.sum():
        return set(changes)
    return rejected


class CalibrationVerificationError(RuntimeError):
    """No complete Office-rendered package satisfies the delivery constraints."""


def _calibrate_office_text(
    pages, compiled, renders, backend, directory, *, fit_spacing=False, max_office_renders=None, report=None,
    max_rounds=None, eligible_pages=None, baseline_scores: dict[int, dict] | None = None,
    render_budget: int | None = None,
):
    from .text_calibration import center_locked_text_ids, propose_text_calibration
    from .text_calibration import lock_office_peer_sizes
    from .table_calibration import propose_table_calibration
    from .text_spacing import propose_text_spacing
    from ..scorecard import fidelity
    from ..tolerance_config import load_tolerance_config

    ledger = report if report is not None else {}
    ledger.update(candidate_renders=0, final_verify_renders=0, office_calibrated_spacing={})
    budget = (3 if max_office_renders is None else max_office_renders) if render_budget is None else render_budget
    if not isinstance(budget, int) or budget < 0:
        raise ValueError('max_office_renders must be a nonnegative integer')
    thresholds = load_tolerance_config()['fidelity']
    indexes = range(1, len(pages) + 1)

    def read_package(package, pictures, method):
        layouts = _office_text_layouts(pictures, method, package['pptx'], pages, require_png=True)
        if len(pictures) != len(pages) or layouts.keys() != set(indexes):
            raise CalibrationVerificationError('Incomplete or mismatched whole-deck Office receipts')
        frames = {}
        for idx, page, picture in zip(indexes, pages, pictures):
            with Image.open(picture) as im:
                image = np.asarray(im.convert('RGB'))
            if image.shape != page['source_rgb'].shape:
                raise CalibrationVerificationError(f'Page {idx} uses a different raster scale')
            frames[idx] = (image, layouts[idx], fidelity(page['source_rgb'], image))
        return frames

    def within_hard_limits(score):
        return (score['ssim'] >= thresholds['hard_min_ssim']
                and score['delta_e2000_p95'] <= thresholds['hard_max_delta_e2000_p95'])

    def improves(score, before):
        ssim_floor = before['ssim'] - 0.0005
        de_ceiling = before['delta_e2000_p95']
        if within_hard_limits(before):
            ssim_floor = max(ssim_floor, thresholds['hard_min_ssim'])
            de_ceiling = min(de_ceiling + 0.15, thresholds['hard_max_delta_e2000_p95'])
        return (score['mae_rgb'] < before['mae_rgb']
                and score['ssim'] >= ssim_floor and score['delta_e2000_p95'] <= de_ceiling)

    def render(states, phase):
        ledger[phase + '_renders'] += 1
        label = f"office_{phase}_{ledger[phase+'_renders']}"
        paths = [s['path'] for s in states.values()]
        package = compile_slide_irs(paths, directory / (label + '_compile'))
        pictures, method = _render_deck_with_provenance(
            package['pptx'], paths, directory / (label + '_render'), package['previews']
        )
        return (package, pictures, method), read_package(package, pictures, method)

    initial = (compiled, renders, backend)
    frames = read_package(*initial)
    best = {
        i: dict(ir=page['ir'], path=page['ir_path'], frame=frames[i], font=set(), spacing=set())
        for i, page in zip(indexes, pages)
    }
    verified = []

    def remember(package, states):
        for idx, state in states.items():
            score = state['frame'][2]
            baseline = (baseline_scores or {}).get(idx, frames[idx][2])
            if not (within_hard_limits(score) or improves(score, baseline)
                    or max_office_renders is None and state['path'] == pages[idx - 1]['ir_path']):
                return False
            page = pages[idx - 1]
            if max_office_renders is not None and 'blueprint' in page.get('measured', {}):
                image, lines, _ = state['frame']
                gate = evaluate_regional_gate(
                    page['source_rgb'],
                    image,
                    page['measured'],
                    page.get('asset_bundle'),
                    page.get('anchor_pack'),
                    state['ir'],
                    pptx_path=package[0]['pptx'],
                    slide=idx,
                    work_dir=page.get('work_dir'),
                    office_text_lines=lines,
                )
                # High visual-error regions are soft review signals; ownership and editing defects are hard.
                if any(
                    set(region.triggers) - {'high_object_visual_error', 'high_tile_visual_error'}
                    for region in gate['failing_regions']
                ):
                    return False
                if any(count for key, count in gate['checks']['exploded_view'].items() if key.endswith('_count')):
                    return False
        verified.append((sum(s['frame'][2]['mae_rgb'] for s in states.values()), package, dict(states)))
        return True

    ledger['office_calibration_rounds'] = []
    remember(initial, best)
    fallback, second_spacing, proposals, peer_groups = {}, {}, {}, {}
    for i, page in zip(indexes, pages):
        if eligible_pages is not None and i not in eligible_pages:
            proposals[i] = {}
            fallback[i], second_spacing[i], peer_groups[i] = {}, set(), []
            continue
        ir = best[i]['ir']
        image, layout, _ = frames[i]
        args = page['source_rgb'], image, ir, layout
        font = propose_text_calibration(*args)
        tables = propose_table_calibration(*args, fit_spacing=fit_spacing)
        spacing = propose_text_spacing(*args) if fit_spacing else {}
        original = {n['id']: n for n in ir['nodes']}
        for key in center_locked_text_ids(page.get('measured', {})):
            spacing.pop(key, None)
            if key in font:
                font[key]['bbox'] = list(original[key]['bbox'])
                if font[key] == original[key]:
                    del font[key]
        severe = {
            key for key, n in font.items() if max(abs(n['bbox'][j] - original[key]['bbox'][j]) for j in (0, 1)) > 8
        }
        measured = page.get('measured', {})
        peers = measured.get('font_peer_groups')
        if peers is None and measured.get('blueprint'):
            peers = _style_measure_mod._font_peer_groups(measured['blueprint'], measured.get('parent_of', {}), ir['nodes'])
        peers = peer_groups[i] = peers or []
        lock_office_peer_sizes(font, ir, peers, measured.get('_locked_fields') or {})
        for group in peers:
            for key in group:
                spacing.pop(key, None)
        fallback[i] = font
        second_spacing[i] = severe
        proposals[i] = {k: (n, 'font') for k, n in {**font, **tables}.items()}
        proposals[i].update({k: (n, 'spacing') for k, n in spacing.items() if k not in severe})

    last = None
    pending = {}
    for round_no in range(1, min(2, budget, max_rounds if max_rounds is not None else 2) + 1):
        if not any(proposals.values()):
            if round_no == 1 or last or not any(s['font'] or s['spacing'] for s in best.values()):
                break
        states = dict(best)
        for i, updates in proposals.items():
            if not updates:
                continue
            prior = best[i]
            ir = {
                **prior['ir'],
                'nodes': [updates[n['id']][0] if n['id'] in updates else n for n in prior['ir']['nodes']],
            }
            path = pages[i - 1]['work_dir'] / f'joint-fit-{round_no}.json'
            write(path, ir)
            states[i] = {
                **prior,
                'ir': ir,
                'path': path,
                'font': prior['font'] | {k for k, v in updates.items() if v[1] == 'font'},
                'spacing': prior['spacing'] | {k for k, v in updates.items() if v[1] == 'spacing'},
            }
        try:
            package, actual = render(states, 'candidate')
        except (OSError, RuntimeError, ValueError) as error:
            ledger['office_calibration_error'] = str(error)
            last = None
            break
        round_report = {}
        ledger['office_calibration_rounds'].append(round_report)
        pending = {}
        rejected_pages = set()
        for i, page in zip(indexes, pages):
            updates = proposals.get(i, {})
            previous, previous_lines, previous_score = best[i]['frame']
            image, lines, score = actual[i]
            round_report[i] = {'proposed': sorted(updates), 'before': previous_score, 'after': score}
            if not updates:
                # Repackaging a frozen page must preserve the verified line layout and raster.
                if lines != previous_lines or not np.array_equal(image, previous):
                    rejected_pages.add(i)
                continue
            replacements = {k: v[0] for k, v in updates.items()}
            rejected = _verify_calibrated_text(
                {**page, 'ir': best[i]['ir']}, previous, image, replacements, previous_lines, lines
            )
            if not improves(score, previous_score) and not rejected:
                rejected = set(updates)
            previous_nodes = {node['id']: node for node in best[i]['ir']['nodes']}
            for group in peer_groups[i]:
                resized = {
                    key
                    for key in group
                    if key in replacements and replacements[key].get('font') != previous_nodes[key].get('font')
                }
                if resized & rejected:
                    rejected.update(resized)
            round_report[i]['rejected'] = sorted(rejected)
            if rejected:
                rejected_pages.add(i)
                if round_no == 1:
                    retry = {k: v for k, v in updates.items() if k not in rejected}
                    retry.update(
                        {
                            k: (fallback[i][k], 'font')
                            for k in rejected
                            if updates[k][1] == 'spacing' and k in fallback[i]
                        }
                    )
                    pending[i] = retry
                continue
            best[i] = {**states[i], 'frame': actual[i]}
            if round_no == 1 and second_spacing[i] and fit_spacing:
                follow = propose_text_spacing(page['source_rgb'], image, states[i]['ir'], lines)
                pending[i] = {k: (n, 'spacing') for k, n in follow.items() if k in second_spacing[i]}
        if not rejected_pages:
            last = (package, dict(best)) if remember(package, best) else None
        else:
            last = None
        proposals = pending

    if (
        last is None
        and any(s['font'] or s['spacing'] for s in best.values())
        and budget > ledger['candidate_renders']
    ):
        # If every survivor already belongs to an intact verified package, reuse its exact bytes.
        intact = next(
            (
                (pkg, state)
                for _, pkg, state in verified
                if all(state[i]['path'] == best[i]['path'] for i in indexes)
            ),
            None,
        )
        if intact:
            last = intact
        elif ledger['candidate_renders'] == 2:
            try:
                package, actual = render(best, 'final_verify')
            except (OSError, RuntimeError, ValueError) as error:
                ledger['office_calibration_error'] = str(error)
            else:
                if all(
                    np.array_equal(actual[i][0], best[i]['frame'][0]) and actual[i][1] == best[i]['frame'][1]
                    for i in indexes
                ):
                    last = (package, best) if remember(package, best) else None
    if last:
        chosen, states = last
    elif verified:
        _, chosen, states = min(verified, key=lambda entry: entry[0])
    elif max_office_renders is not None:
        raise CalibrationVerificationError('No fully verified whole deck fits the Office render budget')
    else:
        ledger['office_calibration_error'] = 'No candidate satisfied all page fidelity gates'
        return *initial, {}
    ledger['unapplied_pages'] = [i for i in indexes if states[i]['path'] != best[i]['path']]
    ledger['pending_pages'] = sorted(i for i, updates in pending.items() if updates)
    ledger['office_pages_outside_absolute_fidelity_limits'] = [
        i for i in indexes if not within_hard_limits(states[i]['frame'][2])
    ]
    font_changes = {}
    for i, page in zip(indexes, pages):
        state = states[i]
        page.update(ir=state['ir'], ir_path=state['path'])
        if state['font']:
            font_changes[i] = sorted(state['font'])
        if state['spacing']:
            ledger['office_calibrated_spacing'][i] = sorted(state['spacing'])
    ledger['office_calibrated_text'] = font_changes
    return *chosen, (ledger['office_calibrated_spacing'] if fit_spacing else font_changes)


def _sync_calibrated_ir_to_measured(page: dict) -> None:
    measured = page['measured']
    previous = {node['id']: node for node in page['pass1_state']['ir']['nodes']}
    text_nodes = {node['id']: node for node in measured.get('text_nodes', [])}
    for node in page['ir']['nodes']:
        if node.get('type') == 'table' and node != previous.get(node['id']):
            measured.setdefault('_calibrated_tables', {})[node['id']] = copy.deepcopy(node)
        if node.get('type') != 'text' or node['id'] not in text_nodes or node == previous.get(node['id']):
            continue
        target = text_nodes[node['id']]
        target['bbox'] = copy.deepcopy(node['bbox'])
        if 'font' in node:
            target.setdefault('font', {}).update(copy.deepcopy(node['font']))
        for field in ('paragraphs', 'runs', 'character_spacing_pt', 'line_spacing_pt'):
            if field in node:
                target[field] = copy.deepcopy(node[field])
        measured.setdefault('_locked_fields', {}).setdefault(node['id'], set()).update({'bbox', 'size_pt'})
    measured['text_styles'] = _style_measure_mod._sync_text_styles_dict(measured.get('text_nodes', []))
    page['pass1_state']['ir'] = copy.deepcopy(page['ir'])
    page['pass1_state']['measured'] = clone_measured_state(measured)
    page['ir_path'] = page['work_dir'] / 'slideir.json'
    write(page['ir_path'], page['ir'])
    write(page['work_dir'] / 'pass1' / 'slideir.json', page['ir'])


def reconstruct_deck_native(
    image_paths: list[str | Path],
    output_dir: str | Path,
    *,
    config: Image2PPTConfig | dict | str | Path | None = None,
    donor_pool_paths: tuple[str | Path, ...] = (),
    canonical_16_9: tuple[int, int] | None = _UNSET,
    run_vlm_review: bool = _UNSET,
    use_matting: bool = _UNSET,
    fit_spacing: bool = _UNSET,
    max_office_renders: int | None = None,
    job=None,
) -> dict:
    """Reconstruct a multi-slide deck end-to-end with upfront master clustering and Stage 5 closed-loop rollback."""
    cfg = config if isinstance(config, Image2PPTConfig) else (load_config(config) if config is not None else current_config())
    if canonical_16_9 is _UNSET:
        canonical_16_9 = cfg.synthesis.canonical_canvas
    if run_vlm_review is _UNSET:
        run_vlm_review = cfg.synthesis.run_vlm_review
    if use_matting is _UNSET:
        use_matting = cfg.synthesis.use_matting
    if fit_spacing is _UNSET:
        fit_spacing = cfg.synthesis.fit_spacing
    with config_scope(cfg):
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        norm_in_dir = out_root / 'canonical_inputs'
        norm_donor_dir = out_root / 'canonical_donors'

        norm_sources = [_normalize_canvas(Path(p), norm_in_dir, canonical_16_9) for p in image_paths]
        norm_donors = tuple(_normalize_canvas(Path(p), norm_donor_dir, canonical_16_9) for p in donor_pool_paths)
        all_donors = tuple(dict.fromkeys([*norm_sources, *norm_donors]))

        # Stage 0 Deck Pre-Pass: pre-collect OCR per page + extract cross-slide MasterCleanPlate & ThemePaletteSpec!
        manifest_p = _default_ocr_manifest()
        pre_ocr_by_src: dict[Path, dict] = {}
        ocr_per_donor: list[dict] = []
        for p_all in all_donors:
            if p_all in norm_sources:
                idx_s = norm_sources.index(p_all) + 1
                p_wdir = out_root / f'page-{idx_s:02d}'
                p_snap = snapshot(p_all, p_wdir / 'snapshot')
                p_cache = p_wdir / 'cache'
                p_cache.mkdir(parents=True, exist_ok=True)
                if manifest_p:
                    od = local_ocr(p_snap, p_cache, manifest_p)
                    pre_ocr_by_src[p_all] = od
                    ocr_per_donor.append(od)
                else:
                    ocr_per_donor.append({'lines': []})
            else:
                ocr_per_donor.append({'lines': []})

        deck_master = extract_deck_master_and_theme(
            all_donors,
            cache_dir=out_root / 'deck_master',
            ocr_per_page=ocr_per_donor,
        )

        prepared = []
        harmonizer_report = dict(clusters=0, harmonized_shapes=0, harmonized_logos=0)
        signature = inspect.signature(reconstruct_page_native)
        supports_pre = 'pre_blueprint' in signature.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
        if norm_sources and supports_pre:
            def prepare(idx, source):
                return _prepare_page_perception(source, out_root / f'page-{idx:02d}',
                    ocr_data=pre_ocr_by_src.get(source), deck_master=deck_master)

            def plan(prep):
                return extract_blueprint(prep['page_src_path'], prep['ocr_data'], prep['layout_data'], prep['cache_dir'],
                    anchor_pack=prep['anchor_pack'], masks=prep['masks'], layer_dir=prep['layer_dir'],
                    deck_master=deck_master, job=job)

            prepared = run_pipelined_perception_and_blueprints(norm_sources,
                prepare_page_perception_fn=prepare, extract_blueprint_fn=plan)
            harmonized, harmonizer_report = harmonize_deck_blueprints([row[1] for row in prepared],
                image_sizes=[row[0]['image_size'] for row in prepared],
                anchor_packs=[row[0]['anchor_pack'] for row in prepared], deck_master=deck_master)

        icon_vector_pool = DeckIconVectorPool()
        page_results: list[dict] = []
        for idx, src in enumerate(norm_sources, 1):
            siblings = tuple(d for d in all_donors if d != src)
            pre_args = {'ocr_data': pre_ocr_by_src.get(src)}
            if prepared:
                prep, _, receipt = prepared[idx-1]
                aliases = {}
                for key, mask in prep['masks'].items():
                    if isinstance(mask, tuple) and len(mask) == 6:
                        identity = id(mask)
                        if identity not in aliases:
                            shape, y0, y1, x0, x1, cropped = mask
                            restored = np.zeros(shape, dtype=bool)
                            restored[y0:y1, x0:x1] = cropped
                            aliases[identity] = restored
                        prep['masks'][key] = aliases[identity]
                pre_args = {key: prep[key] for key in ('ocr_data', 'fonts_data', 'layer_dir', 'layout_data', 'lama_client', 'anchor_pack', 'masks')}
                pre_args.update(pre_blueprint=harmonized[idx-1], pre_blueprint_receipt=receipt)
            res = reconstruct_page_native(
                src,
                out_root / f'page-{idx:02d}',
                donor_paths=siblings,
                icon_vector_pool=icon_vector_pool,
                **pre_args,
                deck_master=deck_master,
                job=job,
                use_matting=use_matting,
            )
            if res.get('text_free_surface') is not None:
                res['text_free_surface'].stack = None
            page_results.append(res)
            if prepared:
                prepared[idx-1] = None
                del prep, pre_args, aliases

        pass1_ir_paths = [r['ir_path'] for r in page_results]
        draft_comp = compile_slide_irs(pass1_ir_paths, out_root / 'draft_compile')
        draft_renders, draft_render_backend = _render_deck_with_provenance(
            draft_comp['pptx'],
            pass1_ir_paths,
            out_root / 'draft_render',
            fallback_previews=draft_comp['previews'],
        )
        draft_lines = _office_text_layouts(draft_renders, draft_render_backend, draft_comp['pptx'], page_results)

        total_budget = cfg.synthesis.max_office_renders if max_office_renders is None else max_office_renders
        if not isinstance(total_budget, int) or total_budget < 0:
            raise ValueError('max_office_renders must be a nonnegative integer')
        pre_ledger = {'candidate_renders': 0, 'final_verify_renders': 0}
        pre_cal_ran = False
        pre_calibrated = {}
        from ..scorecard import fidelity
        pre_step5_scores = {}
        if draft_render_backend == 'office_com':
            for idx, (page, picture) in enumerate(zip(page_results, draft_renders), 1):
                with Image.open(picture) as image:
                    pre_step5_scores[idx] = fidelity(page['source_rgb'], np.asarray(image.convert('RGB')))
        if draft_render_backend == 'office_com' and total_budget >= 1:
            try:
                calibrated_package = _calibrate_office_text(
                    page_results, draft_comp, draft_renders, draft_render_backend, out_root / 'pre_stage5_cal',
                    report=pre_ledger, fit_spacing=fit_spacing, max_office_renders=None, max_rounds=1,
                    render_budget=min(1, total_budget),
                )
                pre_cal_ran = True
                pre_calibrated = pre_ledger.get('office_calibrated_text', calibrated_package[3])
                changed_pages = set(pre_calibrated) | set(pre_ledger.get('office_calibrated_spacing', {}))
                if changed_pages:
                    draft_comp, draft_renders, draft_render_backend = calibrated_package[:3]
                    draft_lines = _office_text_layouts(draft_renders, draft_render_backend, draft_comp['pptx'], page_results)
                    for idx in changed_pages:
                        _sync_calibrated_ir_to_measured(page_results[idx-1])
            except (OSError, RuntimeError, ValueError) as error:
                pre_ledger['pre_stage5_calibration_error'] = str(error)

        # Stage 5 Closed-Loop: Phase 5A Regional Gate -> Phase 5B Auto-Repair + 1:1 Crop-VLM -> `pass2_cand/` Staging
        review_records: list[dict] = []
        candidates_by_page: dict[int, dict] = {}

        if len(draft_renders) == len(page_results):
            for idx, (res, rnd_p) in enumerate(zip(page_results, draft_renders), 1):
                pass1_rnd_rgb = np.asarray(Image.open(rnd_p).convert('RGB'))
                res['pass1_state']['office_text_lines'] = draft_lines.get(idx, {})
                gate = evaluate_regional_gate(
                    res['source_rgb'],
                    pass1_rnd_rgb,
                    res['measured'],
                    res['asset_bundle'],
                    res['anchor_pack'],
                    res['ir'],
                    pptx_path=draft_comp['pptx'],
                    slide=idx,
                    work_dir=res['work_dir'],
                    office_text_lines=draft_lines.get(idx),
                )
                page_rev: dict = {
                    'page': idx,
                    'gate_verdict': gate['verdict'],
                    'pass1_global_mae': gate['global_mae'],
                    'failing_region_count': len(gate['failing_regions']),
                    'gate_checks': gate['checks'],
                    'vlm_called': False,
                }
                if gate['verdict'] == 'PASS':
                    if res.get('text_free_surface') is not None:
                        res['text_free_surface'].prefixes = None
                    review_records.append(page_rev)
                    continue

                # Phase 5B Step 1: Deterministic auto-repairs (0 VLM calls)
                det_patch, det_meta = _call_accepting_kwargs(run_deterministic_auto_repairs,
                    res['source_rgb'],
                    res['pass1_state'],
                    gate['failing_regions'],
                    res['anchor_pack'],
                    office_render=pass1_rnd_rgb if draft_render_backend == 'office_com' else None,
                )
                page_rev['auto_repairs'] = det_meta.get('repairs', [])
                page_rev['promotion_field_reviews'] = det_meta.get('promotion_field_reviews', [])
                rem_regions = det_meta.get('remaining_regions', [])

                # Phase 5B Step 2: 1-round 1:1 Crop-VLM on remaining failing clusters (only if `run_vlm_review=True`)
                vlm_patch = None
                if run_vlm_review and rem_regions:
                    vlm_patch, vlm_rec = request_crop_refinement_patches(
                        res['source_rgb'],
                        pass1_rnd_rgb,
                        res['pass1_state'],
                        rem_regions,
                        res['anchor_pack'],
                        res['work_dir'] / 'cache',
                        job=job,
                    )
                    page_rev['vlm_called'] = vlm_rec.get('status') in ('READY', 'FAILED')
                    page_rev['crop_review'] = {
                        k: v for k, v in vlm_rec.items() if k != 'patch'
                    }

                combined_patch = merge_crop_patches(det_patch, vlm_patch)
                ocr_lines_p = res['ocr_data'].get('lines', [])
                cand_measured, changed = apply_refinement_patch(
                    res['source_rgb'],
                    res['measured'],
                    combined_patch,
                    ocr_lines_p,
                    res['fonts_data'],
                    anchor_pack=res['anchor_pack'],
                    masks=res['masks'],
                    ir=res['ir'],
                    surface_rgb=res['text_free_surface'].plate_rgb,
                    surface_settled_mask=res['text_free_surface'].settled_mask,
                )
                if not changed and not (combined_patch.asset_patches or combined_patch.added_assets):
                    page_rev['staged_pass2'] = False
                    review_records.append(page_rev)
                    continue

                # Stage candidate cleanly in `pass2_cand/` without touching `pass1/`!
                wdir = res['work_dir']
                pass2_dir = wdir / 'pass2_cand'
                pass2_dir.mkdir(parents=True, exist_ok=True)

                cand_assets, cand_bundle = _run_stage4_extract_assets(
                    res['source_rgb'],
                    cand_measured,
                    ocr_lines_p,
                    wdir,
                    assets_subdir='pass2_cand/assets',
                    layer_dir=res['layer_dir'],
                    text_free_surface=res['text_free_surface'],
                    icon_vector_pool=icon_vector_pool,
                    lama_client=res['lama_client'],
                    use_matting=use_matting,
                    anchor_pack=res['anchor_pack'],
                    masks=res['masks'],
                    asset_patches=combined_patch.asset_patches or cand_measured.get('asset_patches'),
                )
                cand_measured['_asset_bundle'] = cand_bundle

                cand_bg, bg_delta_info = refresh_clean_background_incremental(
                    res['source_rgb'],
                    res['pass1_state']['measured'],
                    res['pass1_state']['asset_bundle'],
                    res['pass1_state']['bg_result'],
                    cand_measured,
                    cand_bundle,
                    ocr_lines_p,
                    wdir,
                    donor_paths=res['donor_paths'],
                    layer_dir=res['layer_dir'],
                    layerd_prefixes=res['text_free_surface'].prefixes,
                    lama_client=res['lama_client'],
                    anchor_pack=res['anchor_pack'],
                    masks=res['masks'],
                )
                page_rev['bg_incremental_refresh'] = bg_delta_info

                cand_ir, cand_ir_path = _run_stage6_synthesize_ir(
                    source_path=res['source_path'],
                    source_sha256=res['source_sha256'],
                    image_size=res['image_size'],
                    measured=cand_measured,
                    layout_data=res.get('layout_data'),
                    bg_result=cand_bg,
                    asset_bundle=cand_bundle,
                    ocr_lines=ocr_lines_p,
                    out_dir=wdir,
                    ir_filename='slideir-pass2-cand.json',
                )
                shutil.copy2(cand_ir_path, pass2_dir / 'slideir.json')
                page_rev['staged_pass2'] = True

                candidates_by_page[idx] = {
                    'pass1_render_rgb': pass1_rnd_rgb,
                    'patch': combined_patch,
                    'cand_ir_path': cand_ir_path,
                    'pass2_state': {
                        'measured': cand_measured,
                        'asset_bundle': cand_bundle,
                        'extracted_assets': cand_assets,
                        'bg_result': cand_bg,
                        'ir': cand_ir,
                        'ir_path': cand_ir_path,
                        'patch': combined_patch,
                        'work_dir': wdir,
                    },
                    'review_entry': page_rev,
                }
                review_records.append(page_rev)

        # Phase 5C: Render `pass2_cand` & Run Disjoint `PatchGroup` Verification + Atomic Per-Group Rollback
        revised_any = False
        hybrid_recompile_needed = False
        final_render_backend = draft_render_backend

        if candidates_by_page:
            cand_deck_irs = [
                candidates_by_page[i]['cand_ir_path'] if i in candidates_by_page else page_results[i - 1]['ir_path']
                for i in range(1, len(page_results) + 1)
            ]
            cand_comp = compile_slide_irs(cand_deck_irs, out_root / 'pass2_cand_compile')
            cand_renders, cand_render_backend = _render_deck_with_provenance(
                cand_comp['pptx'],
                cand_deck_irs,
                out_root / 'pass2_cand_render',
                fallback_previews=cand_comp['previews'],
            )
            cand_lines = _office_text_layouts(cand_renders, cand_render_backend, cand_comp['pptx'], page_results)

            for idx, cand_info in candidates_by_page.items():
                res = page_results[idx - 1]
                wdir = res['work_dir']
                p2_rnd_rgb = np.asarray(Image.open(cand_renders[idx - 1]).convert('RGB'))
                cand_info['pass2_state']['office_text_lines'] = cand_lines.get(idx, {})

                ver = verify_and_merge_patch_groups(
                    res['source_rgb'],
                    cand_info['pass1_render_rgb'],
                    p2_rnd_rgb,
                    res['pass1_state'],
                    cand_info['pass2_state'],
                    cand_info['patch'],
                    pass2_pptx_path=cand_comp['pptx'],
                    pass1_pptx_path=draft_comp['pptx'],
                    slide=idx,
                )
                cand_info['review_entry']['patch_groups'] = [
                    {
                        'group_id': g['group_id'],
                        'object_ids': g['object_ids'],
                        'window': list(g['window']),
                        'mae_before': g['mae_before'],
                        'mae_after': g['mae_after'],
                        'accepted': g['accepted'],
                        'reject_reasons': g['reject_reasons'],
                    }
                    for g in ver['patch_groups']
                ]
                cand_info['kept_groups'] = ver['accepted_groups']
                review_patch = cand_info['patch']
                res['_review_modified_ids'] = {
                    item.id for item in [*review_patch.asset_patches, *review_patch.added_assets,
                                         *review_patch.shape_patches, *review_patch.text_patches]
                } | set(review_patch.dropped_ids)
                res['_verified_candidate_state'] = cand_info['pass2_state']
                cand_info['review_entry']['accepted_group_count'] = len(ver['accepted_groups'])
                cand_info['review_entry']['rejected_group_count'] = len(ver['rejected_groups'])

                if ver['all_accepted'] and ver['any_accepted']:
                    # Promote full pass2_cand cleanly
                    p2s = cand_info['pass2_state']
                    shutil.copy2(p2s['ir_path'], wdir / 'slideir.json')
                    res['measured'] = p2s['measured']
                    res['asset_bundle'] = p2s['asset_bundle']
                    res['extracted_assets'] = p2s['extracted_assets']
                    res['bg_result'] = p2s['bg_result']
                    res['ir'] = p2s['ir']
                    res['ir_path'] = wdir / 'slideir.json'
                    revised_any = True
                elif not ver['any_accepted']:
                    # 100% atomic rollback to immutable `pass1/`!
                    shutil.copy2(wdir / 'pass1' / 'slideir.json', wdir / 'slideir.json')
                    if any(i in candidates_by_page and i != idx for i in range(1, len(page_results) + 1)):
                        hybrid_recompile_needed = True
                else:
                    _stage_verified_subset(res, ver['merged_state'], 0)
                    cand_info['hybrid'] = True
                    revised_any = True
                    hybrid_recompile_needed = True

            if not revised_any:
                final_comp = draft_comp
                final_renders = draft_renders
                final_render_backend = draft_render_backend
            elif not hybrid_recompile_needed:
                final_comp = cand_comp
                final_renders = cand_renders
                final_render_backend = cand_render_backend
            else:
                iteration = 0
                while True:
                    final_ir_paths = [r['ir_path'] for r in page_results]
                    label = 'final' if iteration == 0 else f'final_verified_{iteration}'
                    final_comp = compile_slide_irs(final_ir_paths, out_root / f'{label}_compile')
                    final_renders, final_render_backend = _render_deck_with_provenance(
                        final_comp['pptx'], final_ir_paths, out_root / f'{label}_render',
                        fallback_previews=final_comp['previews'],
                    )
                    if len(final_renders) != len(page_results):
                        raise RuntimeError('Missing page render for merged native repair')
                    final_lines = _office_text_layouts(final_renders, final_render_backend, final_comp['pptx'], page_results)
                    reduced = False
                    for idx, info in candidates_by_page.items():
                        if not info.get('hybrid') or not info['kept_groups']:
                            continue
                        page = page_results[idx - 1]
                        page['office_text_lines'] = final_lines.get(idx, {})
                        with Image.open(final_renders[idx - 1]) as rendered:
                            pixels = np.asarray(rendered.convert('RGB'))
                        verification = verify_and_merge_patch_groups(
                            page['source_rgb'], info['pass1_render_rgb'], pixels,
                            page['pass1_state'], page, info['kept_groups'],
                            pass2_pptx_path=final_comp['pptx'], slide=idx,
                            pass1_pptx_path=draft_comp['pptx'],
                        )
                        if not verification['any_rejected']:
                            continue
                        reduced = True
                        info['kept_groups'] = verification['accepted_groups']
                        review = info['review_entry']
                        pruned = {g['group_id']:g['reject_reasons'] for g in verification['rejected_groups']}
                        review.setdefault('merged_render_rejections', {}).update(pruned)
                        for group in review['patch_groups']:
                            if group['group_id'] in pruned:
                                group.update(accepted=False, reject_reasons=pruned[group['group_id']])
                        review['accepted_group_count'] = len(info['kept_groups'])
                        review['rejected_group_count'] = len(review['patch_groups']) - len(info['kept_groups'])
                        if info['kept_groups']:
                            _stage_verified_subset(page, verification['merged_state'], iteration + 1)
                        else:
                            _restore_first_pass(page)
                    if not reduced:
                        break
                    revised_any = any(info['kept_groups'] for info in candidates_by_page.values())
                    if not revised_any:
                        final_comp, final_renders, final_render_backend = draft_comp, draft_renders, draft_render_backend
                        break
                    # Every iteration removes at least one group, so retries terminate.
                    iteration += 1

            # Final Full-Slide Non-Degradation Guarantee: strictly forbid global MAE regression on REVISE pages!
            if revised_any and len(final_renders) == len(page_results):
                reverted_pages: list[int] = []
                for idx, cand_info in candidates_by_page.items():
                    res = page_results[idx - 1]
                    wdir = res['work_dir']
                    src_f32 = res['source_rgb'].astype(np.float32)
                    p1_f32 = cand_info['pass1_render_rgb'].astype(np.float32)
                    p1_p_mae = float(np.abs(src_f32 - p1_f32).mean())

                    fin_rgb = np.asarray(Image.open(final_renders[idx - 1]).convert('RGB'))
                    if fin_rgb.shape[:2] != res['source_rgb'].shape[:2]:
                        fin_rgb = cv2.resize(
                            fin_rgb,
                            (res['source_rgb'].shape[1], res['source_rgb'].shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                    final_p_mae = float(np.abs(src_f32 - fin_rgb.astype(np.float32)).mean())
                    cand_info['review_entry']['pass1_full_mae'] = round(p1_p_mae, 3)
                    cand_info['review_entry']['final_full_mae'] = round(final_p_mae, 3)

                    p1_picto = int(
                        ((cand_info['review_entry'].get('gate_checks') or {}).get('hallucinated_pictograph_count', 0))
                    )
                    if (
                        final_p_mae > p1_p_mae + 0.05
                        and p1_picto == 0
                        and cand_info['review_entry'].get('accepted_group_count', 0) > 0
                    ):
                        _restore_first_pass(res)
                        cand_info['review_entry']['reverted_to_pass1_non_degradation'] = True
                        cand_info['review_entry']['final_full_mae'] = round(p1_p_mae, 3)
                        reverted_pages.append(idx)

                if reverted_pages:
                    revised_any = any(
                        c['review_entry'].get('accepted_group_count', 0) > 0
                        and not c['review_entry'].get('reverted_to_pass1_non_degradation', False)
                        for c in candidates_by_page.values()
                    )
                    if not revised_any:
                        final_comp = draft_comp
                        final_renders = draft_renders
                        final_render_backend = draft_render_backend
                    else:
                        nondeg_ir_paths = [r['ir_path'] for r in page_results]
                        final_comp = compile_slide_irs(nondeg_ir_paths, out_root / 'final_compile_nondeg')
                        final_renders, final_render_backend = _render_deck_with_provenance(
                            final_comp['pptx'],
                            nondeg_ir_paths,
                            out_root / 'final_render_nondeg',
                            fallback_previews=final_comp['previews'],
                        )
        else:
            final_comp = draft_comp
            final_renders = draft_renders
            final_render_backend = draft_render_backend

        for page in page_results:
            page['masks'] = {}
            surface = page.get('text_free_surface')
            if surface is not None:
                surface.stack = None
                surface.prefixes = None

        calibrated = {}
        spacing_changes = {}
        calibration_error = None
        ledger = {'candidate_renders': 0, 'final_verify_renders': 0}
        if final_render_backend != 'office_com' and max_office_renders is not None:
            raise CalibrationVerificationError('A hard render budget requires a verified Office baseline')
        revised_page_idxs = {idx for idx, page in enumerate(page_results, 1)
                             if page['ir'] != page['pass1_state']['ir']}
        rem_budget = max(0, total_budget - pre_ledger.get('candidate_renders', 0) - pre_ledger.get('final_verify_renders', 0))
        unfinished_cal_pages = set(pre_ledger.get('unapplied_pages', ())) | set(pre_ledger.get('pending_pages', ()))
        post_eligible_pages = (revised_page_idxs | unfinished_cal_pages) if pre_cal_ran else None
        if final_render_backend == 'office_com' and ((bool(post_eligible_pages) and rem_budget > 0) or max_office_renders is not None or not pre_cal_ran):
            try:
                final_comp, final_renders, final_render_backend, calibrated = _calibrate_office_text(
                    page_results,
                    final_comp,
                    final_renders,
                    final_render_backend,
                    out_root,
                    report=ledger,
                    fit_spacing=fit_spacing,
                    max_office_renders=max_office_renders,
                    render_budget=rem_budget,
                    baseline_scores={idx: score for idx, score in pre_step5_scores.items() if idx not in revised_page_idxs},
                    max_rounds=None if not pre_cal_ran else min(2, rem_budget),
                    eligible_pages=post_eligible_pages,
                )
                calibrated = ledger.get('office_calibrated_text', calibrated)
                spacing_changes = ledger.get('office_calibrated_spacing', {})
            except CalibrationVerificationError:
                raise
            except (OSError, RuntimeError, ValueError) as error:
                # Keep the already verified composition if the optional candidate
                # cannot be compiled or opened by the local Office installation.
                if max_office_renders is not None:
                    raise
                calibration_error = str(error)
        elif pre_cal_ran:
            for key in ('office_calibration_rounds', 'unapplied_pages', 'pending_pages', 'office_pages_outside_absolute_fidelity_limits'):
                if key in pre_ledger:
                    ledger[key] = copy.deepcopy(pre_ledger[key])
        for key in ('candidate_renders', 'final_verify_renders'):
            ledger[key] = ledger.get(key, 0) + pre_ledger.get(key, 0)
        for idx, ids in pre_calibrated.items():
            calibrated[idx] = sorted(set(ids) | set(calibrated.get(idx, [])))
        for idx, ids in pre_ledger.get('office_calibrated_spacing', {}).items():
            spacing_changes[idx] = sorted(set(ids) | set(spacing_changes.get(idx, [])))
        for changes in (calibrated, spacing_changes):
            for idx in list(changes):
                surviving = {node['id'] for node in page_results[idx-1]['ir']['nodes']}
                changes[idx] = sorted(set(changes[idx]) & surviving)
                if not changes[idx]:
                    del changes[idx]
        ledger['pre_stage5_calibration'] = pre_ledger
        for idx in calibrated.keys() | spacing_changes.keys():
            page = page_results[idx-1]
            page['ir_path'] = page['work_dir'] / 'slideir.json'
            write(page['ir_path'], page['ir'])
        final_pptx = out_root / 'result.pptx'
        shutil.copy2(final_comp['pptx'], final_pptx)
        summary = {
            'deck_harmonizer': harmonizer_report,
            'pptx': str(final_pptx),
            'pptx_sha256': digest(final_pptx),
            'revised': revised_any or bool(calibrated) or bool(spacing_changes),
            **ledger,
            'office_calibrated_text': calibrated,
            'office_calibrated_spacing': spacing_changes,
            **({'office_calibration_error': calibration_error} if calibration_error else {}),
            'render_backend': final_render_backend,
            'draft_render_backend': draft_render_backend,
            'final_render_backend': final_render_backend,
            'theme_polarity': (
                deck_master['theme'].theme_polarity if isinstance(deck_master.get('theme'), object) else 'light'
            ),
            'renders': [str(p) for p in final_renders],
            'pages': [
                {
                    'page': i,
                    'source': str(r['source_path']),
                    'ir': str(r['ir_path']),
                    'bg_clean': (
                        str(r['work_dir'] / r['bg_result']['asset_path']) if r['bg_result'].get('asset_path') else None
                    ),
                    'node_counts': {
                        'shapes': sum(1 for n in r['ir']['nodes'] if n['type'] == 'shape'),
                        'texts': sum(1 for n in r['ir']['nodes'] if n['type'] == 'text'),
                        'images': sum(1 for n in r['ir']['nodes'] if n['type'] == 'image'),
                        'groups': len(r['ir']['groups']),
                        'charts': sum(n['type'] == 'chart' for n in r['ir']['nodes']),
                        'tables': sum(n['type'] == 'table' for n in r['ir']['nodes']),
                    },
                }
                for i, r in enumerate(page_results, 1)
            ],
            'reviews': review_records,
        }
        write(out_root / 'summary.json', summary)
        return summary
