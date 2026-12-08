"""Native reconstruction: page runner."""
from __future__ import annotations
from ... import layout_evidence
from ...config.loader import config_scope
from ...config.loader import current_config
from ...config.loader import load_config
from ...config.schema import Image2PPTConfig
from ...fonts import font_manifest
from ...materialize import write
from ...perception_io import layer_evidence
from ...perception_io import local_ocr
from ...perception_io import snapshot
from ...repo_paths import ROOT
from ..contracts import CVAnchorPack
from ..contracts import NativeSlideBlueprint
from ..core.state import clone_measured_state
from ..core.state import normalize_asset_bundle
from ..perception.cv_discovery import build_cv_anchor_pack
from ..perception.layerd_surface import build_text_free_plate
from ..planning.blueprint_vlm import extract_blueprint
from ..source_context import source_scene_context
from .defaults import _UNSET
from .stage_adapters import _default_lama_client
from .stage_adapters import _default_ocr_manifest
from .stage_adapters import _run_stage2_solver
from .stage_adapters import _run_stage3_clean_canvas
from .stage_adapters import _run_stage4_extract_assets
from .stage_adapters import _run_stage6_synthesize_ir

import copy
from pathlib import Path
import shutil

import numpy as np
from PIL import Image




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
