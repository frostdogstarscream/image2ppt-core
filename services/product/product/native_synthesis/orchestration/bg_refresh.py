"""Native reconstruction: bg refresh."""
from __future__ import annotations
from ...materialize import digest
from ..contracts import AssetBundle
from ..contracts import CVAnchorPack
from ..contracts import NativeSlideBlueprint
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..core.state import clone_measured_state
from ..core.state import normalize_asset_bundle
from ..style_layout.decorations import measure_decoration
from ..style_layout.scenery_and_runs import _preserved_scenery_shells
from ..style_layout.typography_primitives import _build_fg_ink_mask
from .stage_adapters import _extracted_source_boxes
from .stage_adapters import _run_stage3_clean_canvas
from .stage_adapters import _run_stage6_synthesize_ir

import copy
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image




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
        ink = _build_fg_ink_mask(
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
                measured['decorations'][shape.id] = measure_decoration(
                    source, shape, measured['blueprint'], ink, measured['shape_styles'][shape.id]
                )
    # Individually accepted groups can combine two separately budgeted selections.
    bundle = state['asset_bundle']
    if bundle.preserved_shell_shape_ids:
        source = surface.plate_rgb if valid_surface else page['source_rgb']
        shell_ink = (measured.get('masks') or {}).get('fg_ink_mask')
        if shell_ink is not None:
            shell_ink = shell_ink.astype(bool) & ~settled
        bundle.preserved_shell_shape_ids = _preserved_scenery_shells(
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
