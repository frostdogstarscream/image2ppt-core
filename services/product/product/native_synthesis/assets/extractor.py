"""Read-only asset preparation, extraction orchestration, and delivery gates."""
from __future__ import annotations
from .extraction_preparation import (
    _prepare_text_exclusions, _prepare_asset_sources, _build_asset_ownership_rules,
)
from .extraction_delivery import (
    _recover_standalone_widgets, _finalize_extraction_bundle,
)
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import matching_logo_bounds
from ..perception.ocr_hygiene import clean_ocr_lines
from .widget_solid_core import duplicate_badge_icons
from ..core.lineage import EntityLineage
from ..contracts import AssetBundle, AssetPatch, CVAnchorPack, CleanedOCRLine
from .widget_selector import WidgetMode, select_widget_mode
from .extraction_context import AssetTarget, ExtractionOutputs, PixelExtraction, SlideExtractionInputs
from PIL import Image
from ..contracts import NativeShapeSpec, NativeSlideBlueprint, VisualAssetSpec
from pathlib import Path
from collections.abc import Sequence
from ...contracts import Shape
from ..core.geometry import clip_box as _clip_box
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import cv2
from ...materialize import digest
import math
import numpy as np
import shutil
import inspect
from .icon_cutout import _annular_cutout
from .post_alignment import _build_decoupled_text_excl
from .sphere_disc_icons import _container_inner_mask
from .photo_clean import _discover_photo_white_icons_readonly
from .text_fence import claimed_text_fence_mask, icon_fence, fence_extracted_icons
from .widget_solid_core import _expand_asset_bbox_outward_cc
from .extractor_helpers import _extract_asset_pixels
from .photo_clean import _homologous_row_slots
from .widget_solid_core import _icon_clearance
from .alpha_unmix import _is_multi_cjk_word
from .icon_cutout import _is_text_in_asset_cavity
from .sphere_disc_icons import _is_vivid_or_dark_stroke
from .alpha_unmix import _pad_transparent
from .widget_solid_core import _rasterize_shape_layer_onto
from .widget_solid_core import _render_actual_parent_backing
from .widget_solid_core import _sibling_icon_bounds
from .photo_clean import _trim_photo_border_bands
from .photo_clean import _unify_photo_grid_bboxes
from .widget_solid_core import evaluate_widget_reconstruction
from .widget_solid_core import extract_solid_core_widget_png
def extract_visual_assets(
    source_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    parent_of: dict[str, str],
    shape_styles: dict[str, dict],
    ocr_lines: list[dict],
    out_dir: str | Path,
    *,
    lama_client=None,
    use_matting: bool = True,
    measured: dict | None = None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    assets_subdir: str = '',
    asset_patches: Sequence[AssetPatch | dict] | None = None,
    layer_dir=None,
    text_free_surface=None,
    icon_vector_pool=None,
) -> tuple[list[dict], dict]:
    """Read-only Stage 4 asset extraction with quantitative pixel reconstruction error gate
    and solid-core transparent PNG `<p:pic>` fallback.
    Strictly immutable: NEVER mutates `blueprint`, `parent_of`, `shape_styles`, `ocr_lines`,
    or `measured['blueprint']` in place. Returns the `AssetBundle` in `meta['asset_bundle']`.
    """
    h_img, w_img = source_rgb.shape[:2]
    source_lab = rgb_to_lab(source_rgb)
    out_root = Path(out_dir)
    if assets_subdir:
        sub_p = Path(assets_subdir)
        save_dir = out_root / sub_p
        rel_prefix = sub_p.as_posix().strip('/') + '/'
    else:
        save_dir = out_root
        rel_prefix = ''
    save_dir.mkdir(parents=True, exist_ok=True)
    # Pull optional read-only Stage 0/2 context from `measured` if not explicitly passed
    if anchor_pack is None and isinstance(measured, dict) and isinstance(measured.get('anchor_pack'), CVAnchorPack):
        anchor_pack = measured['anchor_pack']
    if masks is None and isinstance(measured, dict) and isinstance(measured.get('masks'), dict):
        masks = measured['masks']
    source_bboxes: dict[str, list[float]] = {}
    shape_recon_suspect: set[str] = set()
    host_of: dict[str, str] = {}
    shape_recon_suspect, host_of, work_bp, work_parent_of, work_styles, anchor_by_id, patch_by_id, bg_clean_rgb = _prepare_asset_sources(
        measured, source_bboxes, shape_recon_suspect, host_of, blueprint, parent_of, shape_styles,
        anchor_pack, asset_patches, out_root, save_dir, h_img, w_img,
    )
    # Obtain decoupled CleanedOCRLine + stroke masks (never using raw glued ocr_lines!)
    merged_masks: dict[str, np.ndarray] = dict(masks) if isinstance(masks, dict) else {}
    cleaned_ocr, icon_seeds, icon_print, regular_text_boxes, icon_slots, photo_boxes, text_excl = _prepare_text_exclusions(
        anchor_pack, ocr_lines, merged_masks, source_rgb, work_bp, w_img, h_img, work_parent_of,
        source_lab,
    )
    extracted_assets: list[dict] = []
    vector_shapes: list[Shape] = []
    shells = set((measured or {}).get('preserved_shell_shape_ids', ()))
    # A kept shell describes logical ownership, not a geometric clipping wall.
    inactive_shapes = shells | set((measured or {}).get('suppressed_shape_ids', ())) | {pid for pid, p in patch_by_id.items() if p.re_extract_mode == 'drop'}
    icon_blueprint = work_bp.model_copy(update={'shapes': [s for s in work_bp.shapes if s.id not in inactive_shapes]})
    icon_shapes = {s.id: s for s in icon_blueprint.shapes}
    shape_suppression_owner: dict[str, str] = {}
    lineage = measured.setdefault('lineage', EntityLineage()) if measured is not None else EntityLineage()
    suppressed_shape_ids: list[str] = []
    suppressed_text_ids: list[str] = []
    claimed_fence = claimed_text_fence_mask(h_img, w_img, work_bp, measured, anchor_pack, merged_masks, (measured or {}).get('suppressed_text_ids', []))
    raw_discovered_dividers: list[tuple[list[float], str | None]] = []
    quality_by_id: dict[str, dict] = {}
    matting_mod = None
    matting_mod, _resolve_asset_patch, _resolve_seed_bbox, icon_text_owners, initial_suppressed_text_ids, _suppress_icon_duplicate_texts, _has_regular_child_text = _build_asset_ownership_rules(
        use_matting, matting_mod, patch_by_id, source_bboxes, anchor_by_id, suppressed_text_ids,
        work_bp, cleaned_ocr, work_parent_of,
    )
    extracted_icon_boxes: list[list[float]] = []
    handled_shape_widgets: set[str] = set()
    hero_fg_mask = np.zeros((h_img, w_img), dtype=bool)
    ordered_vas = (
        [v for v in work_bp.visual_assets if v.asset_kind == 'hero_cutout']
        + [v for v in work_bp.visual_assets if v.asset_kind not in ('hero_cutout', 'photo')]
        + [v for v in work_bp.visual_assets if v.asset_kind == 'photo']
    )
    ring_results, vec_results = _discover_candidate_vectors(
        work_bp, measured, text_free_surface, h_img, w_img, ocr_lines, patch_by_id, source_rgb, shells,
        shape_recon_suspect, save_dir, out_root, icon_vector_pool,
    )
    emit_recovered, finalize_icon_boxes = _build_icon_finalizer(
        save_dir, rel_prefix, extracted_assets, quality_by_id, work_bp, out_root, w_img, h_img,
        source_bboxes, vector_shapes,
    )
    icons_finalized = False
    slide = SlideExtractionInputs(
        _has_regular_child_text=_has_regular_child_text, _resolve_seed_bbox=_resolve_seed_bbox,
        _suppress_icon_duplicate_texts=_suppress_icon_duplicate_texts, bg_clean_rgb=bg_clean_rgb,
        cleaned_ocr=cleaned_ocr, h_img=h_img, host_of=host_of, icon_blueprint=icon_blueprint,
        icon_shapes=icon_shapes, lama_client=lama_client, layer_dir=layer_dir,
        matting_mod=matting_mod, photo_boxes=photo_boxes, shape_recon_suspect=shape_recon_suspect,
        source_bboxes=source_bboxes, source_lab=source_lab, source_rgb=source_rgb,
        text_excl=text_excl, text_free_surface=text_free_surface, w_img=w_img, work_bp=work_bp,
        work_parent_of=work_parent_of, work_styles=work_styles,
    )
    outputs = ExtractionOutputs(
        extracted_assets=extracted_assets, extracted_icon_boxes=extracted_icon_boxes,
        handled_shape_widgets=handled_shape_widgets, hero_fg_mask=hero_fg_mask,
        quality_by_id=quality_by_id, raw_discovered_dividers=raw_discovered_dividers,
        shape_suppression_owner=shape_suppression_owner, suppressed_shape_ids=suppressed_shape_ids,
        vector_shapes=vector_shapes, lineage=lineage,
    )
    # Older injected extractors accept individual keywords.
    accepts_context = "context" in inspect.signature(_extract_asset_pixels).parameters
    icons_finalized = _extract_ordered_candidates(
        slide, outputs, ordered_vas, icons_finalized, finalize_icon_boxes, _resolve_asset_patch,
        ring_results, vec_results, emit_recovered, icon_slots, anchor_pack, icon_seeds,
        regular_text_boxes, icon_print, claimed_fence, save_dir, rel_prefix, accepts_context,
    )
    divider_specs = _recover_standalone_widgets(
        slide, outputs, shells, patch_by_id, save_dir, rel_prefix,
    )
    fence_extracted_icons(extracted_assets, icon_seeds, claimed_fence, save_dir)
    return _finalize_extraction_bundle(
        slide, outputs, icons_finalized, finalize_icon_boxes, shells, vec_results, emit_recovered,
        out_root, suppressed_text_ids, initial_suppressed_text_ids, icon_text_owners, measured,
        divider_specs,
    )


def _discover_candidate_vectors(
    work_bp, measured, text_free_surface, h_img, w_img, ocr_lines, patch_by_id, source_rgb, shells,
    shape_recon_suspect, save_dir, out_root, icon_vector_pool,
):
    logo_boxes = [v.bbox for v in work_bp.visual_assets if v.asset_kind in ('logo', 'embedded_ui')]
    measured_texts = {t['id']: t for t in (measured or {}).get('text_nodes', [])}
    clean_surface_active = text_free_surface is not None
    def surface_covers(box):
        if not clean_surface_active:
            return False
        x, y, w, h = box
        region = text_free_surface.settled_mask[max(0, math.floor(y)):min(h_img, math.ceil(y+h)), max(0, math.floor(x)):min(w_img, math.ceil(x+w))]
        return bool(region.size and region.mean() >= .90)
    vector_ocr = [line for line in ocr_lines if not (line.get('bbox') and surface_covers(line['bbox']))]
    editable_boxes = [list(measured_texts.get(t.id, {}).get('source_text_bbox') or t.bbox)
                      for t in work_bp.text_blocks if not t.intrinsic and t.role != 'badge_symbol'
                      and not (clean_surface_active and t.id in text_free_surface.settled_ids)]
    editable_boxes += [list(line['bbox']) for line in vector_ocr
                       if line.get('bbox') and not line.get('intrinsic_hint')
                       and not any(_inter_area_box(line['bbox'], box) > 0 for box in logo_boxes)]
    candidates = []
    ring_results = {}
    for visual in work_bp.visual_assets:
        if visual.id in patch_by_id:
            continue
        box = [round(n) for n in _clip_box(visual.bbox, w_img, h_img)]
        x, y, w, h = box
        if visual.asset_kind not in ('icon', 'hero_cutout') or min(w, h) < 14:
            continue
        ring = _annular_cutout(source_rgb, box, editable_boxes)
        if ring is not None:
            ring_results[visual.id] = (ring, box)
            continue
        crop = source_rgb[y:y+h, x:x+w]
        residual = np.abs(crop.astype(float) - cv2.GaussianBlur(crop, (5, 5), 0).astype(float)).mean(axis=2)
        natural_texture = float(np.mean(residual > 12)) > .22
        eligible = (visual.asset_kind == 'icon' and max(w, h) <= 360) or (visual.asset_kind == 'hero_cutout' and max(w, h) <= 320 and not natural_texture)
        if eligible:
            candidates.append(dict(id=visual.id, bbox=box, kind='icon' if visual.asset_kind == 'icon' else 'illustration',
                                   erase_text_bboxes=[b for b in editable_boxes if _inter_area_box(b, box) > 0]))
    for shape in work_bp.shapes:
        if (shape.id in shells or shape.id in shape_recon_suspect) and shape.role in ('header_pill', 'arrow_tag', 'section_tag', 'circle_badge') and max(shape.bbox[2:]) <= 520:
            box = [round(n) for n in _clip_box(shape.bbox, w_img, h_img)]
            candidates.append(dict(id='shell_' + shape.id, bbox=box, kind='badge',
                                   erase_text_bboxes=[b for b in editable_boxes if _inter_area_box(b, box) > 0]))
    try:
        import product.native_synthesis.assets.svg_vectorizer as svg_vectorizer
        vec_results = svg_vectorizer.try_vectorize_assets(source_rgb, candidates, vector_ocr, save_dir / 'vectorized', cache_dir=out_root / 'cache', clean_rgb=text_free_surface.plate_rgb if clean_surface_active else None, icon_pool=icon_vector_pool, settled_mask=text_free_surface.settled_mask if clean_surface_active else None)
    except Exception:
        # Optional inference must never interrupt the established bitmap path.
        vec_results = {}
    return ring_results, vec_results


def _build_icon_finalizer(
    save_dir, rel_prefix, extracted_assets, quality_by_id, work_bp, out_root, w_img, h_img,
    source_bboxes, vector_shapes,
):
    def emit_recovered(aid, kind, result, hollow=False, parent_id=None):
        rgba, box = (result if hollow else (result['rgba'], result['bbox']))
        destination = save_dir / f'{aid}.png'
        Image.fromarray(rgba).save(destination)
        if not hollow:
            shutil.copy2(result['svg_path'], destination.with_suffix('.svg'))
        else:
            destination.with_suffix('.svg').unlink(missing_ok=True)
        asset = dict(id=aid, asset_kind=kind, bbox=list(box), raw_bbox=list(box),
                     path=f'{rel_prefix}{destination.name}', sha256=digest(destination),
                     purpose='module', raw_cut_edge_px=0)
        if parent_id:
            asset['parent_id'] = parent_id
        if hollow:
            asset['is_hollow_ring'] = True
        else:
            asset['is_svg_vector'] = True
        extracted_assets.append(asset)
        quality_by_id[aid] = {'mode': 'hollow_ring' if hollow else 'unlimited_svg'}
        return box, rgba
    def finalize_icon_boxes():
        duplicates = duplicate_badge_icons(extracted_assets, work_bp)
        extracted_assets[:] = [a for a in extracted_assets if a['id'] not in duplicates]
        actual = {a['id']: a for a in extracted_assets if a.get('asset_kind') == 'icon'}
        for icon in work_bp.visual_assets:
            if icon.id in actual:
                icon.bbox = list(actual[icon.id]['bbox'])
        for aid, slot in _homologous_row_slots(work_bp, 'icon', 0.20).items():
            asset = actual.get(aid)
            if (
                not asset
                or asset.get('is_composite_widget')
                or asset.get('is_svg_vector')
                or asset.get('is_hollow_ring')
                or max(asset['bbox'][k] / slot[k] for k in (2, 3)) <= 1.45
            ):
                continue
            x, y, w, h = map(round, asset['bbox'])
            sx, sy, sw, sh = map(round, slot)
            left, top = max(x, sx), max(y, sy)
            right, bottom = min(x + w, sx + sw), min(y + h, sy + sh)
            if min(right - left, bottom - top) < 14:
                continue
            path = out_root / asset['path']
            with Image.open(path) as im:
                trimmed = np.array(im.convert('RGBA').crop((left - x, top - y, right - x, bottom - y)))
            if (
                np.count_nonzero(trimmed[..., 3] >= 128) < 0.35 * np.count_nonzero(trimmed[..., 3] > 0)
                or not trimmed[..., 3].any()
            ):
                continue
            rgba, box = _pad_transparent(trimmed, (left, top, right - left, bottom - top), (w_img, h_img), pad_px=2)
            Image.fromarray(rgba).save(path)
            asset.update(bbox=list(box), raw_bbox=list(box), sha256=digest(path))
        for icon in work_bp.visual_assets:
            if icon.id in actual:
                icon.bbox = list(actual[icon.id]['bbox'])
                source_bboxes[icon.id] = list(icon.bbox)
        return [list(a['bbox']) for a in actual.values()] + [
            list(s.bbox) for s in vector_shapes if s.id.startswith('svec-')
        ]
    return emit_recovered, finalize_icon_boxes


def _extract_ordered_candidates(
    slide, outputs, ordered_vas, icons_finalized, finalize_icon_boxes, _resolve_asset_patch,
    ring_results, vec_results, emit_recovered, icon_slots, anchor_pack, icon_seeds,
    regular_text_boxes, icon_print, claimed_fence, save_dir, rel_prefix, accepts_context,
):
    for va in ordered_vas:
        if va.asset_kind == 'photo' and not icons_finalized:
            outputs.extracted_icon_boxes[:] = finalize_icon_boxes()
            icons_finalized = True
        ap = _resolve_asset_patch(va)
        re_mode = (ap.re_extract_mode or 'auto') if ap is not None else 'auto'
        if re_mode == 'drop':
            continue
        if va.id in ring_results or va.id in vec_results:
            hollow = va.id in ring_results
            box, rgba = emit_recovered(va.id, va.asset_kind, ring_results[va.id] if hollow else vec_results[va.id], hollow)
            if va.asset_kind == 'icon':
                outputs.extracted_icon_boxes.append(list(box))
            else:
                rx, ry, rw, rh = map(int, box)
                outputs.hero_fg_mask[ry:ry+rh, rx:rx+rw] |= rgba[..., 3] >= 96
            continue
        base_box = list(ap.bbox) if (ap is not None and ap.bbox is not None) else slide._resolve_seed_bbox(
            va.id, va.bbox, getattr(va, 'anchor_id', None), getattr(va, 'merge_anchor_ids', ()),
        )
        peer_slot = icon_slots.get(va.id)
        if peer_slot and ap is None and (base_box[2] > 1.45 * peer_slot[2] or base_box[3] > 1.45 * peer_slot[3]):
            base_box = list(peer_slot)
            slide.source_bboxes[va.id] = list(base_box)
        if va.asset_kind == 'logo' and anchor_pack is not None and anchor_pack.theme.master_logo_bbox:
            if base_box[1] <= 0.18 * slide.h_img and matching_logo_bounds(base_box, anchor_pack.theme.master_logo_bbox):
                base_box = _union_box(base_box, anchor_pack.theme.master_logo_bbox)
        if va.asset_kind == 'logo':
            exp_box = _expand_asset_bbox_outward_cc(
                slide.source_rgb, slide.source_lab, base_box,
                asset_kind='logo',
                text_excl=None,
                pad_px_override=(ap.pad_px if ap is not None else None),
            )
            va.bbox = exp_box
        elif va.asset_kind == 'icon':
            # Respect right-side sibling text limit and parent container inner mask so outward CC expansion never swallows walls/text
            seed = icon_seeds[va.id]
            sibling_limits, sibling_boxes = _sibling_icon_bounds(seed, (b for key, b in icon_seeds.items() if key != va.id))
            limits = dict(sibling_limits)
            for key, value in _icon_clearance(base_box, regular_text_boxes).items():
                choose = max if key in ('left_limit_x', 'top_limit_y') else min
                limits[key] = choose(limits.get(key, value), value)
            b_cx = base_box[0] + base_box[2] * 0.5
            b_cy = base_box[1] + base_box[3] * 0.5
            pid_va = slide.work_parent_of.get(va.id)
            p_va_sh = slide.icon_shapes.get(pid_va) if pid_va else None
            encl_va = [
                s
                for s in slide.icon_blueprint.shapes
                if s.role != 'outer_group_frame'
                and s.bbox[0] - 6.0 <= b_cx <= s.bbox[0] + s.bbox[2] + 6.0
                and s.bbox[1] - 6.0 <= b_cy <= s.bbox[1] + s.bbox[3] + 6.0
            ]
            encl_va.sort(key=lambda s: s.bbox[2] * s.bbox[3])
            if p_va_sh is None:
                p_va_sh = encl_va[0] if encl_va else None
            elif (
                encl_va
                and encl_va[0].id != p_va_sh.id
                and encl_va[0].role in ('circle_badge', 'subcard', 'header_pill', 'banner', 'section_tag')
                and (encl_va[0].bbox[2] * encl_va[0].bbox[3]) < 0.55 * (p_va_sh.bbox[2] * p_va_sh.bbox[3])
            ):
                p_va_sh = encl_va[0]
            is_dd_right = va.id.startswith('va_dd_') or (
                p_va_sh is not None
                and p_va_sh.role == 'dropdown_box'
                and b_cx >= p_va_sh.bbox[0] + p_va_sh.bbox[2] * 0.65
            )
            if is_dd_right and ap is None:
                va.bbox = _clip_box(base_box, slide.w_img, slide.h_img)
            else:
                sib_r_lim: float | None = None
                cont_rim_excl: np.ndarray | None = None
                if pid_va or p_va_sh is not None:
                    r_sibs = [
                        ln.clean_bbox[0] - 2.0
                        for ln in slide.cleaned_ocr
                        if not ln.suspect_icon_ocr and ln.id not in icon_print
                        and ln.clean_bbox[0] >= base_box[0] + base_box[2] * 0.65
                        and abs((ln.clean_bbox[1] + ln.clean_bbox[3] * 0.5) - b_cy) <= max(28.0, base_box[3])
                    ]
                    if r_sibs:
                        sib_r_lim = min(r_sibs)
                if p_va_sh is not None and p_va_sh.role != 'outer_group_frame':
                    p_ln = slide.work_styles.get(p_va_sh.id, {}).get('line') or {}
                    has_p_border = (
                        p_va_sh.geometry == 'ellipse'
                        or p_va_sh.role in ('dropdown_box', 'header_pill', 'banner', 'circle_badge')
                        or _is_vivid_or_dark_stroke(p_ln, p_va_sh)
                    )
                    if has_p_border:
                        cr_p = slide.work_styles.get(p_va_sh.id, {}).get('corner_radius_px')
                        if p_va_sh.bbox[3] <= 64.0:
                            cr_p = max(float(cr_p or 0.0), min(p_va_sh.bbox[2], p_va_sh.bbox[3]) * 0.5)
                        elif cr_p is None and p_va_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                            cr_p = min(p_va_sh.bbox[2], p_va_sh.bbox[3]) * 0.5
                        cont_rim_excl = ~_container_inner_mask(p_va_sh, 0, 0, slide.w_img, slide.h_img, inset_px=4, corner_radius_px=cr_p)
                pad_ovr = ap.pad_px if ap is not None else (24.0 if re_mode in ('padded_cc', 'reextract_padded') else None)
                if sib_r_lim is not None:
                    limits['right_limit_x'] = min(limits.get('right_limit_x', sib_r_lim), sib_r_lim)
                exp_box = _expand_asset_bbox_outward_cc(
                    slide.source_rgb,
                    slide.source_lab,
                    base_box,
                    asset_kind='icon',
                    text_excl=icon_fence(claimed_fence, seed),
                    container_excl=cont_rim_excl,
                    pad_px_override=pad_ovr,
                    **limits,
                )
                if (
                    peer_slot
                    and ap is None
                    and (exp_box[2] > 1.45 * peer_slot[2] or exp_box[3] > 1.45 * peer_slot[3])
                ):
                    exp_box = list(peer_slot)
                va.bbox = exp_box
        elif ap is not None and ap.bbox is not None:
            va.bbox = _clip_box(base_box, slide.w_img, slide.h_img)
        x0 = max(0, int(round(va.bbox[0])))
        y0 = max(0, int(round(va.bbox[1])))
        x1 = min(slide.w_img, int(round(va.bbox[0] + va.bbox[2])))
        y1 = min(slide.h_img, int(round(va.bbox[1] + va.bbox[3])))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        bw, bh = x1 - x0, y1 - y0
        crop = slide.source_rgb[y0:y1, x0:x1].copy()
        png_path = save_dir / f'{va.id}.png'
        rel_asset_path = f'{rel_prefix}{png_path.name}'
        # A previous accepted SVG must not accompany a newly rejected bitmap.
        png_path.with_suffix('.svg').unlink(missing_ok=True)
        target = AssetTarget(
            va=va, ap=ap, base_box=base_box, re_mode=re_mode, limits=limits if va.asset_kind == 'icon'
            else None, peer_slot=peer_slot, sibling_boxes=sibling_boxes if va.asset_kind == 'icon' else
            None, sibling_limits=sibling_limits if va.asset_kind == 'icon' else None, crop=crop, x0=x0,
            x1=x1, y0=y0, y1=y1, bw=bw, bh=bh, png_path=png_path, rel_asset_path=rel_asset_path,
        )
        context = PixelExtraction(slide, target, outputs)
        if accepts_context:
            _extract_asset_pixels(context)
        else:
            _extract_asset_pixels(**context.legacy_keywords())
    return icons_finalized
