"""Native reconstruction: stage adapters."""
from __future__ import annotations

import copy
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import numpy as np
from PIL import Image


from .. import pipeline as _pipe_ns

def _override_signature(fn):
    """Native stage signatures are fixed; inspect only injected replacements."""
    if getattr(fn, '__module__', '').startswith('product.native_synthesis.'):
        return None
    return inspect.signature(fn)


def _compatible_stage(fn):
    """Adapt minimal injected stage doubles; native stages are called directly."""
    signature = _override_signature(fn)
    if signature is None:
        return fn
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return fn
    def invoke(*args, **kwargs):
        return fn(*args, **{key: value for key, value in kwargs.items() if key in signature.parameters})
    return invoke


def _normalize_canvas(
    src_path: Path,
    dest_dir: Path,
    canonical_16_9: tuple[int, int] | None,
) -> Path:
    # A filename is not a source identity. Keep its human-readable basename,
    # but isolate different image bytes before storing any normalized derivative.
    content_dir = dest_dir / _pipe_ns.digest(src_path)[:24]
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


def _default_lama_client(cache_dir: Path) -> _pipe_ns.LamaClient | None:
    service = _pipe_ns.current_config().services.big_lama
    if not service.enabled:
        return None
    cfg_file = _pipe_ns.ROOT / '.runtime/parallel-services.json'
    if not cfg_file.is_file():
        return None
    lama_cfg = (json.loads(cfg_file.read_text('utf-8')).get('lama') or {})
    url = service.url
    if url and lama_cfg.get('model_binding'):
        try:
            if not _pipe_ns._probe_lama_endpoint(url):
                return None
            return _pipe_ns.LamaClient(url, lama_cfg['model_binding'], cache_dir / 'lama', timeout=service.timeout_s)
        except Exception:
            return None
    return None


def _default_ocr_manifest() -> str | None:
    env_m = _pipe_ns.current_config().services.ocr.manifest_path
    if env_m and Path(env_m).is_file():
        return env_m
    cfg_file = _pipe_ns.ROOT / '.runtime/parallel-services.json'
    if cfg_file.is_file():
        om = json.loads(cfg_file.read_text('utf-8')).get('ocr_manifest')
        if om and Path(om).is_file():
            return om
    cand = _pipe_ns.ROOT / '.runtime/ocr-models.json'
    return str(cand) if cand.is_file() else None


def _run_stage2_solver(
    src_rgb: np.ndarray,
    anchor_pack: _pipe_ns.CVAnchorPack,
    blueprint: _pipe_ns.NativeSlideBlueprint,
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
    solve_fn = getattr(_pipe_ns._style_measure_mod, 'solve_style_and_layout', None)
    if callable(solve_fn):
        res = _compatible_stage(solve_fn)(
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
        res = _compatible_stage(_pipe_ns._style_measure_mod.refine_and_measure)(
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
        box = _pipe_ns._clean_canvas_mod._union_box(text['bbox'], text.get('source_text_bbox'))
        boxes[text['id']] = _pipe_ns._clean_canvas_mod._union_box(box, boxes.get(text['id']))
    for asset in bundle.assets if bundle else ():
        box = asset.get('bbox')
        if asset.get('id') and box and len(box) == 4:
            for key in {asset['id'], asset['id'].removeprefix('svec-')}:
                boxes[key] = _pipe_ns._clean_canvas_mod._union_box(box, boxes.get(key))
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
    anchor_pack: _pipe_ns.CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    extra_erase_mask: np.ndarray | None = None,
    mirror_root_copy: bool = False,
    asset_bundle: _pipe_ns.AssetBundle | None = None,
) -> dict:
    fn = _pipe_ns._clean_canvas_mod.build_clean_background
    sig = _override_signature(fn)
    supports_out_filename = (
        sig is None or 'out_filename' in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    master_plate = (masks or {}).get('master_plate')
    target_dir = wdir if supports_out_filename else (wdir / Path(rel_out_path).parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_fname = rel_out_path if supports_out_filename else Path(rel_out_path).name

    source_boxes = _pipe_ns._extracted_source_boxes(measured, asset_bundle)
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
        bg_res = _compatible_stage(fn)(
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
        bg_res = _compatible_stage(fn)(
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
            bg_out['sha256'] = _pipe_ns.digest(wanted_p)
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
    anchor_pack: _pipe_ns.CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    asset_patches=None,
    layer_dir=None,
    text_free_surface=None,
    icon_vector_pool=None,
) -> tuple[list[dict], _pipe_ns.AssetBundle]:
    """Run Stage 4 asset extraction without mutating caller `measured`, normalizing relative POSIX paths."""
    fn = _pipe_ns._asset_cutout_mod.extract_visual_assets
    sig = _override_signature(fn)
    supports_subdir = (
        sig is None or 'assets_subdir' in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    sandbox_measured = _pipe_ns.clone_measured_state(measured)
    target_out = wdir if supports_subdir else (wdir / assets_subdir)
    target_out.mkdir(parents=True, exist_ok=True)

    extracted_assets, second_ret = _compatible_stage(fn)(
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
                a_copy['sha256'] = _pipe_ns.digest(wdir / rel_posix)
        norm_assets.append(a_copy)

    raw_bundle = None
    if isinstance(second_ret, dict) and 'asset_bundle' in second_ret:
        raw_bundle = second_ret['asset_bundle']
    elif isinstance(second_ret, _pipe_ns.AssetBundle):
        raw_bundle = second_ret
    elif '_asset_bundle' in sandbox_measured:
        raw_bundle = sandbox_measured['_asset_bundle']

    bundle = _pipe_ns.normalize_asset_bundle(raw_bundle, sandbox_measured)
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
    asset_bundle: _pipe_ns.AssetBundle,
    ocr_lines: list[dict],
    out_dir: Path,
    ir_filename: str = 'slideir.json',
    layout_data: dict | None = None,
) -> tuple[dict, Path]:
    fn = _pipe_ns._synthesizer_mod.synthesize_slide_ir
    m_for_ir = _pipe_ns.clone_measured_state(measured)
    m_for_ir['_asset_bundle'] = asset_bundle
    # If `synthesizer.py` doesn't accept `asset_bundle` yet, apply bundle filter on the temporary clone ONLY
    sig = _override_signature(fn)
    has_bundle_param = (
        sig is None or 'asset_bundle' in sig.parameters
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
        ir, ir_path = _compatible_stage(fn)(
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
        ir, tmp_ir_path = _compatible_stage(fn)(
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
            decoded = _pipe_ns._decode_zip_name(info)
            parts = [p for p in Path(decoded.replace('\\', '/')).parts if p not in ('', '.')]
            if not parts or '..' in parts or any(p == '__MACOSX' for p in parts) or parts[-1].startswith('._'):
                continue
            base = parts[-1]
            if Path(base).suffix.lower() not in _pipe_ns._SLIDE_IMG_EXTS:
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
