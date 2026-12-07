"""Read-only asset preparation, extraction orchestration, and delivery gates."""
from __future__ import annotations
from ..core.lineage import EntityLineage
from ..contracts import AssetBundle, AssetPatch, CVAnchorPack, CleanedOCRLine
from .widget_selector import WidgetMode, select_widget_mode
from .extraction_context import AssetExtractionContext
from PIL import Image
from ..contracts import NativeShapeSpec, NativeSlideBlueprint, VisualAssetSpec
from pathlib import Path
from collections.abc import Sequence
from ...contracts import Shape
from ..core.geometry import clip_box as _clip_box
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
from ..cv_anchors import clean_ocr_lines
import cv2
from ...materialize import digest
from ..cv_anchors import matching_logo_bounds
import math
import numpy as np
from ..cv_anchors import rgb_to_lab
import shutil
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
    from .. import asset_cutout as _facade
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
    if isinstance(measured, dict):
        for k, v in (measured.get('source_bboxes') or {}).items():
            if isinstance(v, (list, tuple)) and len(v) == 4:
                source_bboxes[str(k)] = [float(x) for x in v]
        raw_susp = measured.get('shape_recon_suspect')
        if isinstance(raw_susp, dict):
            shape_recon_suspect = {str(k) for k, v in raw_susp.items() if v}
        elif isinstance(raw_susp, (set, list, tuple)):
            shape_recon_suspect = {str(x) for x in raw_susp}
        if isinstance(measured.get('host_of'), dict):
            host_of = {str(k): str(v) for k, v in measured['host_of'].items() if v is not None}
    # Deep-copy working structures to guarantee 100% caller immutability
    work_bp = blueprint.model_copy(deep=True)
    work_parent_of = dict(parent_of or {})
    work_styles = {str(k): dict(v) for k, v in (shape_styles or {}).items()}
    anchor_by_id = {a.id: a for a in (anchor_pack.anchors if anchor_pack is not None else [])}
    # Normalize AssetPatch entries
    patch_by_id: dict[str, AssetPatch] = {}
    for raw_p in (asset_patches or ()):
        ap = raw_p if isinstance(raw_p, AssetPatch) else AssetPatch.model_validate(raw_p)
        patch_by_id[ap.id] = ap
        if ap.id.startswith('svec-'):
            patch_by_id.setdefault(ap.id[5:], ap)
        if ap.anchor_id:
            patch_by_id.setdefault(f'anchor:{ap.anchor_id}', ap)
    # Load clean background plate if already rendered in out_root (or pass1/)
    bg_clean_rgb: np.ndarray | None = None
    for cand_bg in (out_root / 'bg-clean.png', out_root / 'pass1' / 'bg-clean.png', save_dir.parent / 'bg-clean.png'):
        if cand_bg.is_file():
            try:
                with Image.open(cand_bg) as im_bg:
                    arr_bg = np.asarray(im_bg.convert('RGB'))
                if arr_bg.shape == (h_img, w_img, 3):
                    bg_clean_rgb = arr_bg
                    break
            except Exception:
                pass
    # Obtain decoupled CleanedOCRLine + stroke masks (never using raw glued ocr_lines!)
    merged_masks: dict[str, np.ndarray] = dict(masks) if isinstance(masks, dict) else {}
    if anchor_pack is not None and anchor_pack.ocr_lines:
        cleaned_ocr: list[CleanedOCRLine] = list(anchor_pack.ocr_lines)
        if not any(k.startswith('ink:') for k in merged_masks) and ocr_lines:
            _, _, local_inks = clean_ocr_lines(source_rgb, ocr_lines)
            merged_masks.update(local_inks)
    elif ocr_lines:
        cleaned_ocr, _, local_inks = clean_ocr_lines(source_rgb, ocr_lines)
        merged_masks.update(local_inks)
    else:
        cleaned_ocr = []
    native_ocr_ids = {oid for t in work_bp.text_blocks if not t.intrinsic for oid in t.ocr_ids}
    icon_seeds = {v.id: list(v.bbox) for v in work_bp.visual_assets if v.asset_kind == 'icon'}
    # OCR printed inside an extracted icon belongs to its pixels unless claimed by editable text.
    icon_print = {
        ln.id for ln in cleaned_ocr if ln.id not in native_ocr_ids
        and any(_inter_area_box(ln.clean_bbox, box) >= 0.8 * ln.clean_bbox[2] * ln.clean_bbox[3]
                for box in icon_seeds.values())
    }
    regular_text_boxes = [
        ln.clean_bbox
        for ln in cleaned_ocr
        if ln.id not in icon_print and not ln.suspect_icon_ocr and not ln.intrinsic_hint and len(ln.text.strip()) > 1
    ]
    regular_text_boxes += [
        t.bbox
        for t in work_bp.text_blocks
        if not t.intrinsic
        and t.role != 'badge_symbol'
        and not t.ocr_ids
        and len((t.explicit_text or '').strip()) > 1
    ]
    # Trim pale inter-photo border bands on `work_bp` ONLY, unify photo grids, and clamp inside parent cards
    card_shapes = [s for s in work_bp.shapes if s.role == 'card']
    photo_slots = _homologous_row_slots(work_bp, 'photo', 0.12)
    icon_slots = _homologous_row_slots(work_bp, 'icon', 0.20)
    original_photos = [v.model_copy(deep=True) for v in work_bp.visual_assets if v.asset_kind == 'photo']
    for va in work_bp.visual_assets:
        if va.asset_kind == 'photo' and va.photo_clip not in ('parallelogram_right', 'parallelogram_left'):
            px0 = max(0, int(round(va.bbox[0])))
            py0 = max(0, int(round(va.bbox[1])))
            px1 = min(w_img, int(round(va.bbox[0] + va.bbox[2])))
            py1 = min(h_img, int(round(va.bbox[1] + va.bbox[3])))
            if px1 > px0 + 40 and py1 > py0 + 40:
                _, dx0, dy0, nw, nh = _trim_photo_border_bands(source_rgb[py0:py1, px0:px1])
                peers = [
                    v
                    for v in original_photos
                    if v.id != va.id
                    and abs(v.bbox[1] - py0) <= 0.12 * va.bbox[3]
                    and abs(v.bbox[2] - va.bbox[2]) <= 0.12 * va.bbox[2]
                    and abs(v.bbox[3] - va.bbox[3]) <= 0.12 * va.bbox[3]
                ]
                slot = photo_slots.get(va.id)
                if slot and (dx0 > 16 or slot[3] - nh > 16) and abs(slot[2] - va.bbox[2]) <= 0.12 * slot[2]:
                    va.bbox = list(slot)
                    continue
                if len(peers) >= 2 and (dx0 > 16 or va.bbox[3] - nh > 16):
                    continue
                va.bbox = [float(px0 + dx0), float(py0 + dy0), float(nw), float(nh)]
    _unify_photo_grid_bboxes(work_bp)
    for va in work_bp.visual_assets:
        if va.asset_kind == 'photo':
            v_area = max(1.0, va.bbox[2] * va.bbox[3])
            for cs in card_shapes:
                c_area = cs.bbox[2] * cs.bbox[3]
                if c_area > v_area * 1.08 and _inter_area_box(va.bbox, cs.bbox) >= 0.78 * v_area:
                    cx0 = max(va.bbox[0], cs.bbox[0])
                    cy0 = max(va.bbox[1], cs.bbox[1])
                    cx1 = min(va.bbox[0] + va.bbox[2], cs.bbox[0] + cs.bbox[2])
                    cy1 = min(va.bbox[1] + va.bbox[3], cs.bbox[1] + cs.bbox[3])
                    if cx1 - cx0 >= 40.0 and cy1 - cy0 >= 40.0:
                        va.bbox = [round(cx0, 1), round(cy0, 1), round(cx1 - cx0, 1), round(cy1 - cy0, 1)]
                    break
    _discover_photo_white_icons_readonly(source_rgb, work_bp, work_parent_of)
    shape_by_id = {s.id: s for s in work_bp.shapes}
    photo_boxes = [a.bbox for a in work_bp.visual_assets if a.asset_kind == 'photo']
    # Photo analysis can discover additional icon seeds after OCR ownership is resolved.
    icon_seeds.update({a.id: list(a.bbox) for a in work_bp.visual_assets if a.asset_kind == 'icon'})
    icon_boxes = list(icon_seeds.values())
    text_excl = _build_decoupled_text_excl(source_rgb, source_lab, work_bp,
                                          [ln for ln in cleaned_ocr if ln.id not in icon_print], merged_masks, icon_boxes)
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
    if use_matting:
        try:
            from ... import matting as _m
            if _m.available():
                matting_mod = _m
        except Exception:
            matting_mod = None
    def _resolve_asset_patch(va: VisualAssetSpec) -> AssetPatch | None:
        if va.id in patch_by_id:
            return patch_by_id[va.id]
        if va.anchor_id and f'anchor:{va.anchor_id}' in patch_by_id:
            return patch_by_id[f'anchor:{va.anchor_id}']
        return None
    def _resolve_seed_bbox(obj_id: str, layout_box: Sequence[float], anchor_id: str | None = None, merge_ids: Sequence[str] = ()) -> list[float]:
        sb = [float(v) for v in layout_box[:4]]
        if obj_id in source_bboxes:
            sb = _union_box(sb, source_bboxes[obj_id])
        if anchor_id and anchor_id in anchor_by_id:
            sb = _union_box(sb, anchor_by_id[anchor_id].source_bbox)
        for mid in (merge_ids or ()):
            if mid in anchor_by_id:
                sb = _union_box(sb, anchor_by_id[mid].source_bbox)
        return sb
    icon_text_owners = {}
    initial_suppressed_text_ids = set(suppressed_text_ids)
    def _suppress_icon_duplicate_texts(icon_box: Sequence[float], asset_id: str) -> None:
        for tb in work_bp.text_blocks:
            t_txt = str(tb.explicit_text or '').strip()
            if not t_txt and tb.ocr_ids:
                t_txt = ''.join(ln.text for ln in cleaned_ocr if ln.id in tb.ocr_ids).strip()
            has_suspect_ocr = any(ln.id in (tb.ocr_ids or ()) and ln.suspect_icon_ocr for ln in cleaned_ocr)
            is_badge_or_glyph = tb.role == 'badge_symbol' or has_suspect_ocr or (len(t_txt) == 1 and not ('\u4e00' <= t_txt <= '\u9fff'))
            if (
                is_badge_or_glyph
                and len(t_txt) <= 2
                and not _is_multi_cjk_word(t_txt)
                and _inter_area_box(tb.bbox, icon_box) >= 0.45 * max(1.0, tb.bbox[2] * tb.bbox[3])
            ):
                icon_text_owners.setdefault(tb.id, set()).add(asset_id)
                if tb.id not in suppressed_text_ids:
                    suppressed_text_ids.append(tb.id)
    def _has_regular_child_text(sh_id: str, sh_box: Sequence[float], *, has_icon_asset: bool = False) -> bool:
        for tb in work_bp.text_blocks:
            if tb.id in suppressed_text_ids or getattr(tb, 'intrinsic', False):
                continue
            is_child = (work_parent_of.get(tb.id) == sh_id) or (
                _inter_area_box(tb.bbox, sh_box) >= 0.65 * max(1.0, tb.bbox[2] * tb.bbox[3])
            )
            if not is_child:
                continue
            t_txt = str(tb.explicit_text or '').strip()
            if not t_txt and tb.ocr_ids:
                t_txt = ''.join(ln.text for ln in cleaned_ocr if ln.id in tb.ocr_ids).strip()
            if has_icon_asset and tb.role == 'badge_symbol' and len(t_txt) <= 2 and not _is_multi_cjk_word(t_txt):
                continue
            return True
        return False
    extracted_icon_boxes: list[list[float]] = []
    handled_shape_widgets: set[str] = set()
    hero_fg_mask = np.zeros((h_img, w_img), dtype=bool)
    ordered_vas = (
        [v for v in work_bp.visual_assets if v.asset_kind == 'hero_cutout']
        + [v for v in work_bp.visual_assets if v.asset_kind not in ('hero_cutout', 'photo')]
        + [v for v in work_bp.visual_assets if v.asset_kind == 'photo']
    )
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
        from .. import svg_vectorizer
        vec_results = svg_vectorizer.try_vectorize_assets(source_rgb, candidates, vector_ocr, save_dir / 'vectorized', cache_dir=out_root / 'cache', clean_rgb=text_free_surface.plate_rgb if clean_surface_active else None, icon_pool=icon_vector_pool, settled_mask=text_free_surface.settled_mask if clean_surface_active else None)
    except Exception:
        # Optional inference must never interrupt the established bitmap path.
        vec_results = {}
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
        duplicates = _facade.duplicate_badge_icons(extracted_assets, work_bp)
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
    icons_finalized = False
    for va in ordered_vas:
        if va.asset_kind == 'photo' and not icons_finalized:
            extracted_icon_boxes = finalize_icon_boxes()
            icons_finalized = True
        ap = _resolve_asset_patch(va)
        re_mode = (ap.re_extract_mode or 'auto') if ap is not None else 'auto'
        if re_mode == 'drop':
            continue
        if va.id in ring_results or va.id in vec_results:
            hollow = va.id in ring_results
            box, rgba = emit_recovered(va.id, va.asset_kind, ring_results[va.id] if hollow else vec_results[va.id], hollow)
            if va.asset_kind == 'icon':
                extracted_icon_boxes.append(list(box))
            else:
                rx, ry, rw, rh = map(int, box)
                hero_fg_mask[ry:ry+rh, rx:rx+rw] |= rgba[..., 3] >= 96
            continue
        base_box = list(ap.bbox) if (ap is not None and ap.bbox is not None) else _resolve_seed_bbox(
            va.id, va.bbox, getattr(va, 'anchor_id', None), getattr(va, 'merge_anchor_ids', ()),
        )
        peer_slot = icon_slots.get(va.id)
        if peer_slot and ap is None and (base_box[2] > 1.45 * peer_slot[2] or base_box[3] > 1.45 * peer_slot[3]):
            base_box = list(peer_slot)
            source_bboxes[va.id] = list(base_box)
        if va.asset_kind == 'logo' and anchor_pack is not None and anchor_pack.theme.master_logo_bbox:
            if base_box[1] <= 0.18 * h_img and matching_logo_bounds(base_box, anchor_pack.theme.master_logo_bbox):
                base_box = _union_box(base_box, anchor_pack.theme.master_logo_bbox)
        if va.asset_kind == 'logo':
            exp_box = _expand_asset_bbox_outward_cc(
                source_rgb, source_lab, base_box,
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
            pid_va = work_parent_of.get(va.id)
            p_va_sh = icon_shapes.get(pid_va) if pid_va else None
            encl_va = [
                s
                for s in icon_blueprint.shapes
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
                va.bbox = _clip_box(base_box, w_img, h_img)
            else:
                sib_r_lim: float | None = None
                cont_rim_excl: np.ndarray | None = None
                if pid_va or p_va_sh is not None:
                    r_sibs = [
                        ln.clean_bbox[0] - 2.0
                        for ln in cleaned_ocr
                        if not ln.suspect_icon_ocr and ln.id not in icon_print
                        and ln.clean_bbox[0] >= base_box[0] + base_box[2] * 0.65
                        and abs((ln.clean_bbox[1] + ln.clean_bbox[3] * 0.5) - b_cy) <= max(28.0, base_box[3])
                    ]
                    if r_sibs:
                        sib_r_lim = min(r_sibs)
                if p_va_sh is not None and p_va_sh.role != 'outer_group_frame':
                    p_ln = work_styles.get(p_va_sh.id, {}).get('line') or {}
                    has_p_border = (
                        p_va_sh.geometry == 'ellipse'
                        or p_va_sh.role in ('dropdown_box', 'header_pill', 'banner', 'circle_badge')
                        or _is_vivid_or_dark_stroke(p_ln, p_va_sh)
                    )
                    if has_p_border:
                        cr_p = work_styles.get(p_va_sh.id, {}).get('corner_radius_px')
                        if p_va_sh.bbox[3] <= 64.0:
                            cr_p = max(float(cr_p or 0.0), min(p_va_sh.bbox[2], p_va_sh.bbox[3]) * 0.5)
                        elif cr_p is None and p_va_sh.role in ('dropdown_box', 'header_pill', 'banner'):
                            cr_p = min(p_va_sh.bbox[2], p_va_sh.bbox[3]) * 0.5
                        cont_rim_excl = ~_container_inner_mask(p_va_sh, 0, 0, w_img, h_img, inset_px=4, corner_radius_px=cr_p)
                pad_ovr = ap.pad_px if ap is not None else (24.0 if re_mode in ('padded_cc', 'reextract_padded') else None)
                if sib_r_lim is not None:
                    limits['right_limit_x'] = min(limits.get('right_limit_x', sib_r_lim), sib_r_lim)
                exp_box = _expand_asset_bbox_outward_cc(
                    source_rgb,
                    source_lab,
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
            va.bbox = _clip_box(base_box, w_img, h_img)
        x0 = max(0, int(round(va.bbox[0])))
        y0 = max(0, int(round(va.bbox[1])))
        x1 = min(w_img, int(round(va.bbox[0] + va.bbox[2])))
        y1 = min(h_img, int(round(va.bbox[1] + va.bbox[3])))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        bw, bh = x1 - x0, y1 - y0
        crop = source_rgb[y0:y1, x0:x1].copy()
        png_path = save_dir / f'{va.id}.png'
        rel_asset_path = f'{rel_prefix}{png_path.name}'
        # A previous accepted SVG must not accompany a newly rejected bitmap.
        png_path.with_suffix('.svg').unlink(missing_ok=True)
        context = AssetExtractionContext(
            crop=crop, bw=bw, bh=bh, y1=y1, _has_regular_child_text=_has_regular_child_text,
            _resolve_seed_bbox=_resolve_seed_bbox,
            _suppress_icon_duplicate_texts=_suppress_icon_duplicate_texts, ap=ap, base_box=base_box,
            bg_clean_rgb=bg_clean_rgb, cleaned_ocr=cleaned_ocr, extracted_assets=extracted_assets,
            extracted_icon_boxes=extracted_icon_boxes, h_img=h_img,
            handled_shape_widgets=handled_shape_widgets, hero_fg_mask=hero_fg_mask, host_of=host_of,
            icon_blueprint=icon_blueprint, icon_shapes=icon_shapes, lama_client=lama_client,
            layer_dir=layer_dir, limits=limits if va.asset_kind == 'icon' else None,
            matting_mod=matting_mod, peer_slot=peer_slot, photo_boxes=photo_boxes, png_path=png_path,
            quality_by_id=quality_by_id, raw_discovered_dividers=raw_discovered_dividers, re_mode=re_mode,
            rel_asset_path=rel_asset_path, shape_recon_suspect=shape_recon_suspect,
            sibling_boxes=sibling_boxes if va.asset_kind == 'icon' else None, sibling_limits=sibling_limits
            if va.asset_kind == 'icon' else None, source_bboxes=source_bboxes, source_lab=source_lab,
            source_rgb=source_rgb, suppressed_shape_ids=suppressed_shape_ids, text_excl=text_excl,
            shape_suppression_owner=shape_suppression_owner, lineage=lineage,
            text_free_surface=text_free_surface, va=va, vector_shapes=vector_shapes, w_img=w_img,
            work_bp=work_bp, work_parent_of=work_parent_of, work_styles=work_styles, x0=x0, x1=x1, y0=y0,
        )
        _extract_asset_pixels(**vars(context))
    # Evaluate standalone childless `<=160px` suspect shapes / patched shapes that lacked a VisualAssetSpec child
    shapes_with_assets: set[str] = set()
    for a in work_bp.visual_assets:
        p_aid = work_parent_of.get(a.id)
        if p_aid:
            shapes_with_assets.add(p_aid)
        acx, acy = a.bbox[0] + a.bbox[2] * 0.5, a.bbox[1] + a.bbox[3] * 0.5
        for s_chk in work_bp.shapes:
            if s_chk.bbox[0] - 6.0 <= acx <= s_chk.bbox[0] + s_chk.bbox[2] + 6.0 and s_chk.bbox[1] - 6.0 <= acy <= s_chk.bbox[1] + s_chk.bbox[3] + 6.0:
                shapes_with_assets.add(s_chk.id)
    for sh in work_bp.shapes:
        if sh.id in shells or sh.id in handled_shape_widgets or sh.id in suppressed_shape_ids:
            continue
        sh_patch = patch_by_id.get(sh.id)
        if sh_patch is not None and sh_patch.re_extract_mode == 'drop':
            suppressed_shape_ids.append(sh.id)
            continue
        is_patched_solid = sh_patch is not None and sh_patch.re_extract_mode in ('solid_core_png', 'solid_composite_png')
        mode = select_widget_mode(sh, (w_img, h_img),
                                  has_icon=sh.id in shapes_with_assets,
                                  has_text=_has_regular_child_text(sh.id, sh.bbox),
                                  reconstruction_suspect=sh.id in shape_recon_suspect,
                                  force_composite=is_patched_solid)
        if mode != WidgetMode.SOLID_COMPOSITE_PNG:
            continue
        sh_seed = list(sh_patch.bbox) if (sh_patch is not None and sh_patch.bbox is not None) else _resolve_seed_bbox(
            sh.id, sh.bbox, getattr(sh, 'anchor_id', None), getattr(sh, 'merge_anchor_ids', ()),
        )
        sx0_s, sy0_s = max(0, int(round(sh_seed[0]))), max(0, int(round(sh_seed[1])))
        sx1_s, sy1_s = min(w_img, int(round(sh_seed[0] + sh_seed[2]))), min(h_img, int(round(sh_seed[1] + sh_seed[3])))
        sw_s, sh_s = sx1_s - sx0_s, sy1_s - sy0_s
        if sw_s < 12 or sh_s < 12:
            continue
        if not is_patched_solid and sh.id not in shape_recon_suspect:
            gy_sh, gx_sh = np.mgrid[sy0_s:sy0_s + sh_s, sx0_s:sx0_s + sw_s]
            scx_s = sh.bbox[0] + sh.bbox[2] * 0.5
            scy_s = sh.bbox[1] + sh.bbox[3] * 0.5
            srad_s = min(sh.bbox[2], sh.bbox[3]) * 0.5 * 0.74
            eval_excl_s = text_excl.copy()
            eval_excl_s[sy0_s:sy0_s + sh_s, sx0_s:sx0_s + sw_s] |= (np.hypot(gx_sh - scx_s, gy_sh - scy_s) > max(5.0, srad_s))
            b_out_s = _render_actual_parent_backing(
                (sx0_s, sy0_s, sw_s, sh_s), source_rgb, work_bp, work_styles,
                bg_clean_rgb=bg_clean_rgb, exclude_shape_ids={sh.id},
            )
            r_sh_s = _rasterize_shape_layer_onto(b_out_s, (sx0_s, sy0_s, sw_s, sh_s), sh, work_styles.get(sh.id))
            g_sh = evaluate_widget_reconstruction(
                r_sh_s, [sx0_s, sy0_s, sw_s, sh_s], [sx0_s, sy0_s, sw_s, sh_s],
                source_rgb, b_out_s, text_ink_mask=eval_excl_s,
            )
            if g_sh['passed'] or g_sh.get('empty_source') or (g_sh['fg_recon_mae'] <= 18.0 and g_sh['de2000_p90'] <= 14.0):
                continue
        sc_sh = extract_solid_core_widget_png(
            source_rgb,
            sh_seed,
            work_bp,
            work_styles,
            bg_clean_rgb=bg_clean_rgb,
            exclude_shape_ids={sh.id},
            text_excl=text_excl,
            is_circle_badge=(sh.role == 'circle_badge'),
        )
        if sc_sh is not None:
            rgba_s, (fx_s, fy_s, fw_s, fh_s), sc_m = sc_sh
            aid_s = f'va_solid_{sh.id}'
            png_s = save_dir / f'{aid_s}.png'
            Image.fromarray(rgba_s).save(png_s)
            suppressed_shape_ids.append(sh.id)
            shape_suppression_owner[sh.id] = aid_s
            lineage.record(sh.id, aid_s, 'solid_png')
            _suppress_icon_duplicate_texts([float(fx_s), float(fy_s), float(fw_s), float(fh_s)], aid_s)
            quality_by_id[aid_s] = {**sc_m, 'mode': 'standalone_shape_solid_fallback', 'replaced_shape_id': sh.id}
            extracted_assets.append({
                'id': aid_s,
                'asset_kind': 'icon',
                'bbox': [float(fx_s), float(fy_s), float(fw_s), float(fh_s)],
                'raw_bbox': [float(fx_s), float(fy_s), float(fw_s), float(fh_s)],
                'parent_id': work_parent_of.get(sh.id),
                'path': f'{rel_prefix}{png_s.name}',
                'sha256': digest(png_s),
                'purpose': 'module',
                'raw_cut_edge_px': int(sc_m.get('raw_cut_edge_px', 0)),
                'description': f'Solid-core fallback widget for {sh.id}',
            })
    # Build deduplicated `NativeShapeSpec` objects for `AssetBundle.discovered_dividers`
    divider_specs: list[NativeShapeSpec] = []
    if raw_discovered_dividers:
        existing_ids = {s.id for s in work_bp.shapes}
        existing_divs = [s for s in work_bp.shapes if s.role == 'divider_line']
        for dbox, d_pid in raw_discovered_dividers:
            if any(abs(ed.bbox[0] - dbox[0]) <= 24.0 and abs(ed.bbox[1] - dbox[1]) <= 24.0 for ed in [*existing_divs, *divider_specs]):
                continue
            did = f'sh_div_{len(existing_ids) + len(divider_specs) + 1}'
            while did in existing_ids:
                did += '_d'
            existing_ids.add(did)
            divider_specs.append(NativeShapeSpec(
                id=did,
                role='divider_line',
                geometry='line',
                bbox=[round(float(v), 2) for v in dbox[:4]],
                parent_id=d_pid,
                fill_mode='none',
                stroke_color='FFFFFF',
                stroke_width_pt=1.5,
            ))
    fence_extracted_icons(extracted_assets, icon_seeds, claimed_fence, save_dir)
    # CC extraction can grow an initially correct seed into a neighbouring panel.
    # Compare the actual alpha extents against the other instances before publishing.
    if not icons_finalized:
        finalize_icon_boxes()
    initial_shells = set(shells)
    for shape in work_bp.shapes:
        aid = 'shell_' + shape.id
        if aid in vec_results:
            emit_recovered(aid, 'icon', vec_results[aid], parent_id=work_parent_of.get(shape.id))
            suppressed_shape_ids.append(shape.id)
            shape_suppression_owner[shape.id] = aid
            lineage.record(shape.id, aid, 'preserved_shell')
            shells.discard(shape.id)
    for source, representation in shape_suppression_owner.items():
        if representation not in lineage.sources:
            lineage.record(source, representation, 'solid_png')
    safe_assets = []
    for asset in extracted_assets:
        if not asset.get('path'):
            safe_assets.append(asset)
            continue
        file = out_root / asset['path']
        if file.suffix.lower() != '.png':
            safe_assets.append(asset)
            continue
        with Image.open(file) as image:
            rgba = np.array(image.convert('RGBA'))
        alpha = rgba[..., 3]
        if np.mean(alpha < 8) >= .94 or not np.any(alpha == 255):
            ys, xs = np.where(alpha >= 8)
            if not xs.size:
                file.unlink(missing_ok=True)
                file.with_suffix('.svg').unlink(missing_ok=True)
                asset.pop('svg_path', None)
                continue
            left, top, right, bottom = xs.min(), ys.min(), xs.max()+1, ys.max()+1
            if min(right-left, bottom-top) < 14:
                file.unlink(missing_ok=True)
                file.with_suffix('.svg').unlink(missing_ok=True)
                asset.pop('svg_path', None)
                continue
            crop = rgba[top:bottom, left:right].copy()
            if np.mean(crop[..., 3] < 8) >= .94 or not np.any(crop[..., 3] == 255):
                x, y, w, h = map(round, asset['bbox'])
                local = source_rgb[max(0, y-2):min(h_img, y+h+2), max(0, x-2):min(w_img, x+w+2)]
                if not local.size:
                    file.unlink(missing_ok=True)
                    file.with_suffix('.svg').unlink(missing_ok=True)
                    asset.pop('svg_path', None)
                    continue
                backdrop = np.median(np.concatenate((local[0], local[-1], local[:, 0], local[:, -1])), axis=0)
                opacity = crop[..., 3:4].astype(np.float32) / 255
                crop[..., :3] = np.rint(crop[..., :3]*opacity + backdrop*(1-opacity)).astype(np.uint8)
                crop[..., 3] = 255
                asset['description'] = 'Solid-core PNG on local clean backing'
                quality_by_id[asset['id']] = {'mode': 'solid_core_png'}
            x, y, w, h = asset['bbox']
            asset['bbox'] = [x+left*w/rgba.shape[1], y+top*h/rgba.shape[0], (right-left)*w/rgba.shape[1], (bottom-top)*h/rgba.shape[0]]
            Image.fromarray(crop).save(file)
            asset['is_svg_vector'] = False
            file.with_suffix('.svg').unlink(missing_ok=True)
            asset.pop('svg_path', None)
            asset['sha256'] = digest(file)
        safe_assets.append(asset)
    dropped_ids = {a['id'] for a in extracted_assets} - {a['id'] for a in safe_assets}
    released = lineage.released_sources(dropped_ids, [a['id'] for a in safe_assets])
    suppressed_shape_ids = [sid for sid in suppressed_shape_ids if sid not in released]
    shells.update(initial_shells & released)
    suppressed_text_ids = [tid for tid in suppressed_text_ids if tid in initial_suppressed_text_ids or not icon_text_owners.get(tid) or not icon_text_owners[tid].issubset(dropped_ids)]
    extracted_assets = safe_assets
    for asset in extracted_assets:
        if asset.get('is_hollow_ring'):
            for text in (measured or {}).get('text_nodes', []):
                if _is_text_in_asset_cavity(text, asset) and text['id'] in suppressed_text_ids:
                    suppressed_text_ids.remove(text['id'])
    if isinstance(measured, dict):
        measured['suppressed_text_ids'] = list(suppressed_text_ids)
    bundle = AssetBundle(
        assets=extracted_assets,
        preserved_shell_shape_ids=sorted(shells),
        suppressed_shape_ids=list(dict.fromkeys(suppressed_shape_ids)),
        suppressed_text_ids=list(dict.fromkeys(suppressed_text_ids)),
        discovered_dividers=divider_specs,
    )
    if isinstance(measured, dict):
        measured['_asset_bundle'] = bundle
    meta = {
        'asset_bundle': bundle,
        'vector_shapes': vector_shapes,
        'quality_by_id': quality_by_id,
        'preserved_shell_shape_ids': sorted(shells),
        'suppressed_shape_ids': list(bundle.suppressed_shape_ids),
        'suppressed_text_ids': list(bundle.suppressed_text_ids),
        'discovered_dividers': list(bundle.discovered_dividers),
    }
    return extracted_assets, meta
