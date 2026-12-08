"""Stage 3 deterministic clean-canvas background synthesis: master-template transfer,
stroke-halo scenic text erase, and full source CC + radial drop-shadow footprint erase."""

from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import expand_logo_bbox_cc
from ..perception.canvas_field import matching_logo_bounds
from .donor_and_layerd import _load_layerd_prefix_composites
from .donor_and_layerd import _pre_scrub_text_and_logos_with_layerd
from .donor_and_layerd import _try_layerd_base_fill
from .plane_and_lama import _band_smooth_fill_large_holes
from .plane_and_lama import _smooth_fill_components
import product.native_synthesis.canvas.donor_and_layerd as _helpers_donor_and_layerd
import product.native_synthesis.canvas.footprint as _helpers_footprint
import product.native_synthesis.canvas.plane_and_lama as _helpers_plane_and_lama

from ..core.geometry import union_box as _union_box

from ..core.geometry import inter_area as _inter_area

from collections.abc import Sequence

from .partition import CanvasState, partition_canvas
import math

from pathlib import Path

import cv2

import numpy as np

from PIL import Image

from ...materialize import digest

from ..contracts import CVAnchorPack, NativeSlideBlueprint



def build_clean_background(
    src_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    shape_styles: dict[str, dict],
    ocr_lines: list[dict],
    work_dir: str | Path,
    *,
    donor_paths: tuple[str | Path, ...] = (),
    layer_dir: str | Path | None = None,
    layerd_prefixes: list[tuple[int, np.ndarray]] | None = None,
    lama_client=None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    ink_masks: dict[str, np.ndarray] | None = None,
    master_plate: np.ndarray | None = None,
    source_bboxes: dict[str, list[float]] | None = None,
    decorations: dict | None = None,
    extra_erase_mask: np.ndarray | None = None,
    confirmed_asset_ids: set[str] | None = None,
    suppressed_shape_ids: set[str] | None = None,
    preserved_shell_shape_ids: set[str] | None = None,
    extracted_assets: Sequence[dict] = (),
    out_filename: str = 'bg-clean.png',
) -> dict:
    """Build native background color or clean deterministic background PNG without UI/text."""
    bg = blueprint.background
    h, w = src_rgb.shape[:2]
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    has_extra_erase = isinstance(extra_erase_mask, np.ndarray) and extra_erase_mask.shape == (h, w) and bool(extra_erase_mask.any())
    if bg.mode != 'scenery_cleanplate' and not bg.scenery_keep_bboxes and not has_extra_erase:
        return {
            'mode': bg.mode,
            'color': bg.primary_color.upper(),
            'asset_id': None,
            'asset_path': None,
            'sha256': None,
        }

    src_lab = rgb_to_lab(src_rgb)
    resolved_master = _helpers_footprint._resolve_master_plate(master_plate, masks, anchor_pack, (h, w))
    master_valid = _helpers_footprint._lookup_mask('master_valid_mask', masks, ink_masks, (h, w))
    static_master = _helpers_footprint._resolve_static_master_mask(masks, anchor_pack, (h, w))

    # Map CV anchor & solver source bboxes for pre-shrunk footprint union
    anchor_by_id = {a.id: a for a in (anchor_pack.anchors if anchor_pack is not None else [])}
    clean_ocr_by_id = {ln.id: ln for ln in (anchor_pack.ocr_lines if anchor_pack is not None else [])}
    raw_ocr_by_id = {str(ln.get('id', '')): ln for ln in (ocr_lines or []) if isinstance(ln, dict) and ln.get('id')}
    src_boxes: dict[str, list[float]] = {k: list(v) for k, v in (source_bboxes or {}).items() if isinstance(v, (list, tuple)) and len(v) == 4}

    def _get_source_union_box(obj_id: str, layout_box: Sequence[float], anchor_id: str | None = None, merge_ids: Sequence[str] = ()) -> list[float]:
        ub = list(float(v) for v in layout_box[:4])
        if obj_id in src_boxes:
            ub = _union_box(ub, src_boxes[obj_id])
        if anchor_id and anchor_id in anchor_by_id:
            ub = _union_box(ub, anchor_by_id[anchor_id].source_bbox)
        for mid in (merge_ids or ()):
            if mid in anchor_by_id:
                ub = _union_box(ub, anchor_by_id[mid].source_bbox)
        return ub

    # Build rough foreground seed union so local background estimators ignore sibling objects
    all_seed_union = np.zeros((h, w), dtype=bool)
    shells = set(preserved_shell_shape_ids or ())
    sup_shapes = set(suppressed_shape_ids or ())
    shape_u_boxes: dict[str, list[float]] = {}
    asset_u_boxes: dict[str, list[float]] = {}
    untouched_scenery, static_master, excluded_owners = _collect_canvas_owner_boxes(
        blueprint, _get_source_union_box, anchor_pack, shape_u_boxes, shells, all_seed_union, h,
        src_rgb, asset_u_boxes, w, bg, static_master, extracted_assets, confirmed_asset_ids,
    )
    for shape in blueprint.shapes:
        ub = shape_u_boxes.get(shape.id, shape.bbox)
        if shape.id not in shells and (ub[1] <= .14*h or (ub[1] >= .72*h and ub[1]+ub[3] >= .75*h)):
            _helpers_footprint._mask_bbox(excluded_owners, ub, pad=12)
    if static_master is not None:
        static_master = static_master.copy() & ~excluded_owners
    if master_valid is not None:
        master_valid = master_valid.copy() & ~excluded_owners
    untouched_scenery &= ~excluded_owners
    erase_mask = np.zeros((h, w), dtype=bool)

    global_protect_mask = np.zeros((h, w), dtype=bool)
    owners = np.zeros((h, w), dtype=np.uint16)

    def count_owner(box, pad=0):
        box = [box[0] - pad, box[1] - pad, box[2] + 2 * pad, box[3] + 2 * pad]
        left, top = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
        right, bottom = min(w, math.ceil(box[0] + box[2])), min(h, math.ceil(box[1] + box[3]))
        if right > left and bottom > top:
            owners[top:bottom, left:right] += 1

    opaque_boxes = []
    opaque_shape_ids = set()
    erase_mask, residual_protect, untouched_scenery, protection = _build_canvas_owner_masks(
        blueprint, shape_styles, sup_shapes, shells, opaque_boxes, opaque_shape_ids, shape_u_boxes,
        count_owner, asset_u_boxes, confirmed_asset_ids, global_protect_mask, _get_source_union_box,
        clean_ocr_by_id, raw_ocr_by_id, owners, decorations, erase_mask, untouched_scenery,
    )

    logo_erase_mask = np.zeros_like(erase_mask)
    non_logo_erase_mask = erase_mask.copy()
    icon_repairs = []
    extracted_by_id = {a['id']: a for a in extracted_assets}
    shell_asset_support = {}
    # 1. Erase ONLY confirmed extracted visual assets (NEVER erase unextracted icons/spheres/photos!)
    non_logo_erase_mask, erase_mask, untouched_scenery = _mark_canvas_visual_footprints(
        blueprint, confirmed_asset_ids, asset_u_boxes, extracted_by_id, out_root, h, w,
        global_protect_mask, shell_asset_support, non_logo_erase_mask, erase_mask, untouched_scenery,
        shells, shape_u_boxes, bg, src_rgb, src_lab, all_seed_union, protection, logo_erase_mask,
        icon_repairs, static_master, resolved_master, extracted_assets, decorations, shape_styles,
    )
    erase_mask |= non_logo_erase_mask
    global_protect_mask |= residual_protect & ~erase_mask

    valid_prefixes = isinstance(layerd_prefixes, list) and all(
        isinstance(entry, (tuple, list)) and len(entry) == 2
        and isinstance(entry[1], np.ndarray) and entry[1].shape == (*src_rgb.shape[:2], 4)
        for entry in layerd_prefixes
    )
    prefixes = layerd_prefixes if valid_prefixes else _load_layerd_prefix_composites(layer_dir, src_rgb)
    candidates = []
    work_src, layerd_settled_mask, erase_mask, scenic_text_boxes, scenic_records, scenic_mask, blocked_text, untouched_scenery = _protect_canvas_text_and_layers(
        blueprint, _get_source_union_box, clean_ocr_by_id, opaque_boxes, candidates, asset_u_boxes,
        confirmed_asset_ids, src_rgb, non_logo_erase_mask, extracted_by_id,
        out_root, h, w, shells, shape_u_boxes, extracted_assets, prefixes, global_protect_mask,
        all_seed_union, erase_mask, anchor_pack, opaque_shape_ids, shell_asset_support, masks,
        ink_masks, raw_ocr_by_id, src_lab, untouched_scenery,
    )

    if has_extra_erase:
        untouched_scenery &= ~extra_erase_mask.astype(bool)
        erase_mask |= extra_erase_mask.astype(bool)
    erase_mask = (erase_mask & ~layerd_settled_mask) | non_logo_erase_mask
    erase_mask &= ~global_protect_mask
    erase_mask &= ~untouched_scenery

    opaque_mask = np.zeros((h, w), bool)
    from ..assets.sphere_disc_icons import _container_inner_mask
    # Use actual round/elliptical interiors, never their rectangular bounding boxes.
    for shape in blueprint.shapes:
        if shape.id in opaque_shape_ids and shape.geometry in ('rect', 'roundRect', 'ellipse'):
            opaque_mask |= _container_inner_mask(shape, 0, 0, w, h, inset_px=2,
                                                 corner_radius_px=shape_styles.get(shape.id, {}).get('corner_radius_px'))
    partition = partition_canvas(erase_mask, global_protect_mask | untouched_scenery, opaque_mask)
    covered = partition == CanvasState.ERASE_OPAQUE_COVERED
    erase_mask = covered | (partition == CanvasState.ERASE_EXPOSED)

    # 4. Hierarchical Infill:
    # (1) master_plate / sibling donors -> (2) LayerD z=0 -> (3) flat-ring smooth prefill -> (4) Big-LaMa / Telea
    work = work_src.copy()
    donors: list[np.ndarray] = []
    return _fill_clean_background(
        donor_paths, w, h, donors, work, erase_mask, resolved_master, master_valid, scenic_mask,
        excluded_owners, layer_dir, prefixes, bg, global_protect_mask, scenic_text_boxes, covered,
        lama_client, static_master, untouched_scenery, work_src, layerd_settled_mask,
        non_logo_erase_mask, src_lab, icon_repairs, all_seed_union, scenic_records, blocked_text,
        out_filename, out_root,
    )




def _collect_canvas_owner_boxes(
    blueprint, _get_source_union_box, anchor_pack, shape_u_boxes, shells, all_seed_union, h,
    src_rgb, asset_u_boxes, w, bg, static_master, extracted_assets, confirmed_asset_ids,
):
    for s in blueprint.shapes:
        ub = _get_source_union_box(s.id, s.bbox, getattr(s, 'anchor_id', None), getattr(s, 'merge_anchor_ids', ()))
        if s.role == 'header_pill' and anchor_pack is not None and not s.anchor_id:
            # A layout-only pill may have been moved during a previous layout solve.
            # Recover the independent, similarly sized pixel anchor on the same row.
            matches = []
            x, y, width, height = ub
            for anchor in anchor_pack.anchors:
                ax, ay, aw, ah = anchor.source_bbox
                overlap = max(0., min(ax + aw, x + width) - max(ax, x))
                if (anchor.category_hint == 'pill_or_banner' and abs(ay + ah/2 - y - height/2) <= 4
                        and .85 * width <= aw <= 1.1 * width and .7 * height <= ah <= 1.2 * height
                        and overlap >= .45 * width and abs(ax - x) > 4):
                    matches.append(anchor.source_bbox)
            if len(matches) == 1:
                ub = list(matches[0])
        shape_u_boxes[s.id] = ub
        if s.id not in shells:
            _helpers_footprint._mask_bbox(all_seed_union, ub, pad=8)
    for a in blueprint.visual_assets:
        ub = _get_source_union_box(a.id, a.bbox, getattr(a, 'anchor_id', None), getattr(a, 'merge_anchor_ids', ()))
        if a.asset_kind == 'logo':
            if anchor_pack is not None and ub[1] <= 0.18 * h and matching_logo_bounds(ub, anchor_pack.theme.master_logo_bbox):
                ub = _union_box(ub, anchor_pack.theme.master_logo_bbox)
            ub = _union_box(ub, expand_logo_bbox_cc(src_rgb, ub))
        asset_u_boxes[a.id] = ub
        _helpers_footprint._mask_bbox(all_seed_union, ub, pad=8)
    for tb in blueprint.text_blocks:
        if not getattr(tb, 'intrinsic', False):
            _helpers_footprint._mask_bbox(all_seed_union, tb.bbox, pad=6)

    # Preserve declared scenery beyond the known foreground footprints. A
    # deck-wide master mask can omit page-specific waves or decorations.
    untouched_scenery = np.zeros((h, w), dtype=bool)
    for kb in bg.scenery_keep_bboxes:
        if len(kb) == 4:
            _helpers_footprint._mask_bbox(untouched_scenery, kb, pad=0)
    # Only confirmed owners can supersede declared scenery.
    if static_master is None and untouched_scenery.any():
        static_master = untouched_scenery

    excluded_owners = np.zeros((h, w), dtype=bool)
    for asset in extracted_assets:
        ub = asset_u_boxes.get(asset['id'], asset['bbox'])
        if asset.get('asset_kind') == 'logo' or any(a.id == asset['id'] and a.asset_kind == 'logo' for a in blueprint.visual_assets):
            _helpers_footprint._mask_bbox(excluded_owners, ub, pad=16)
        elif (confirmed_asset_ids is None or asset['id'] in confirmed_asset_ids) and (ub[1] <= .14*h or (ub[1] >= .72*h and ub[1]+ub[3] >= .75*h)):
            _helpers_footprint._mask_bbox(excluded_owners, ub, pad=12)
    return untouched_scenery, static_master, excluded_owners


def _build_canvas_owner_masks(
    blueprint, shape_styles, sup_shapes, shells, opaque_boxes, opaque_shape_ids, shape_u_boxes,
    count_owner, asset_u_boxes, confirmed_asset_ids, global_protect_mask, _get_source_union_box,
    clean_ocr_by_id, raw_ocr_by_id, owners, decorations, erase_mask, untouched_scenery,
):
    for s in blueprint.shapes:
        style = shape_styles.get(s.id) or {}
        opaque = (
            s.id not in sup_shapes
            and s.id not in shells
            and s.fill_mode != 'none'
            and style.get('fill', s.fill_color) != 'none'
            and style.get('fill_opacity', s.fill_opacity) >= 0.98
            and all(
                stop.get('opacity', 1.0) >= 0.98 for stop in (style.get('fill_gradient') or {}).get('stops', [])
            )
            and s.geometry != 'line'
        )
        if opaque:
            opaque_boxes.append(s.bbox)
            opaque_shape_ids.add(s.id)

    for sid, box in shape_u_boxes.items():
        if sid not in shells:
            count_owner(box)
    for aid, box in asset_u_boxes.items():
        if confirmed_asset_ids is None or aid in confirmed_asset_ids or f'svec-{aid}' in confirmed_asset_ids:
            count_owner(box)
        elif not any(_inter_area(box, ob) >= 0.8 * box[2] * box[3] for ob in opaque_boxes):
            _helpers_footprint._mask_bbox(global_protect_mask, box, pad=2)
    for text in blueprint.text_blocks:
        if not text.intrinsic:
            text_box = _get_source_union_box(text.id, text.bbox)
            for oid in text.ocr_ids or []:
                line = clean_ocr_by_id.get(str(oid))
                if line is not None:
                    text_box = _union_box(_union_box(text_box, line.raw_bbox), line.clean_bbox)
                else:
                    raw = raw_ocr_by_id.get(str(oid), {})
                    for key in ('raw_bbox', 'clean_bbox', 'bbox'):
                        if raw.get(key):
                            text_box = _union_box(text_box, raw[key])
            count_owner(text_box, pad=2)
    known_core = owners > 0
    decoration_mask = np.zeros_like(known_core)
    for sid, record in (decorations or {}).items():
        if sid in shells:
            continue
        if 'roi_bbox' in record:
            x, y, rw, rh = record['roi_bbox']
            decoration_mask[y : y + rh, x : x + rw] |= record['local_bool_mask']
    known_core |= decoration_mask
    erase_mask |= decoration_mask
    residual_protect = np.zeros_like(known_core)
    untouched_scenery &= ~known_core
    protection = dict(
        residual_protect=residual_protect,
        neighbor_core=owners,
        global_protect_mask=global_protect_mask,
        known_core=known_core,
    )
    return erase_mask, residual_protect, untouched_scenery, protection


def _mark_canvas_visual_footprints(
    blueprint, confirmed_asset_ids, asset_u_boxes, extracted_by_id, out_root, h, w,
    global_protect_mask, shell_asset_support, non_logo_erase_mask, erase_mask, untouched_scenery,
    shells, shape_u_boxes, bg, src_rgb, src_lab, all_seed_union, protection, logo_erase_mask,
    icon_repairs, static_master, resolved_master, extracted_assets, decorations, shape_styles,
):
    for a in blueprint.visual_assets:
        if confirmed_asset_ids is not None and a.id not in confirmed_asset_ids and f'svec-{a.id}' not in confirmed_asset_ids:
            continue
        ub = asset_u_boxes[a.id]
        if a.asset_kind == 'hero_cutout':
            from .donor_and_layerd import _asset_alpha_support
            sparse_support = _asset_alpha_support(extracted_by_id.get(a.id, {}), ub, out_root, (h, w))
            if sparse_support is not None:
                sparse_support &= ~global_protect_mask
                shell_asset_support[a.id] = sparse_support
                non_logo_erase_mask |= sparse_support
                erase_mask |= sparse_support
                untouched_scenery &= ~sparse_support
                continue
        near_shell = a.asset_kind in ('icon', 'hero_cutout') and any(
            _inter_area(ub, [x - 28, y - 28, width + 56, height + 56]) > 0
            for sid in shells
            if sid in shape_u_boxes
            for x, y, width, height in [shape_u_boxes[sid]]
        )
        alpha = None
        if (near_shell or bg.mode == 'scenery_cleanplate') and a.asset_kind in ('logo', 'icon', 'hero_cutout'):
            extracted = extracted_by_id.get(a.id, {})
            path = out_root / extracted.get('path', '')
            if path.is_file():
                ax, ay, aw, ah = map(round, extracted['bbox'])
                if aw <= 0 or ah <= 0:
                    continue
                with Image.open(path) as png:
                    alpha = np.asarray(png.convert('RGBA').getchannel('A').resize((aw, ah))) >= 12
        if near_shell or (alpha is not None and (~alpha).mean() >= 0.15):
            if alpha is not None:
                support = np.zeros_like(erase_mask)
                bx, by, ex, ey = max(0, ax), max(0, ay), min(w, ax + aw), min(h, ay + ah)
                if bx < ex and by < ey:
                    support[by:ey, bx:ex] = alpha[by - ay : ey - ay, bx - ax : ex - ax]
                radius = 5 if a.asset_kind == 'icon' else 3
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
                support = cv2.dilate(support.astype('uint8'), kernel).astype(bool)
                untouched_scenery &= ~support
            else:
                support = _helpers_footprint._expand_footprint_and_shadow(
                    src_rgb,
                    src_lab,
                    ub,
                    all_seed_union,
                    **protection,
                    grow_x=6,
                    grow_y=6,
                    shadow_sweep_px=0,
                    base_pad=3,
                )
                support &= _helpers_footprint._compute_scenic_text_halo_mask(src_rgb, src_lab, ub, ub[3], blocked=global_protect_mask)
            shell_asset_support[a.id] = support
            support &= ~global_protect_mask
            if a.asset_kind == 'logo':
                logo_erase_mask |= support
            else:
                non_logo_erase_mask |= support
            erase_mask |= support
            iy, ix = np.where(support)
            if ix.size and a.asset_kind == 'icon':
                x, y = int(ix.min()), int(iy.min())
                w_icon, h_icon = int(np.ptp(ix)) + 1, int(np.ptp(iy)) + 1
                icon_repairs.append(([x, y, w_icon, h_icon], None, support[y : y + h_icon, x : x + w_icon].copy()))
            continue
        if a.asset_kind == 'logo':
            logo_erase_mask |= _helpers_footprint._expand_footprint_and_shadow(
                src_rgb, src_lab, ub, all_seed_union, **protection,
                grow_x=80, grow_y=24, shadow_sweep_px=16, base_pad=10,
                static_guard=static_master, master_plate=resolved_master,
            )
        else:
            non_logo_erase_mask |= _helpers_footprint._expand_footprint_and_shadow(
                src_rgb, src_lab, ub, all_seed_union, **protection,
                grow_x=28, grow_y=24, shadow_sweep_px=24, base_pad=12,
                static_guard=static_master, master_plate=resolved_master,
            )

    erase_mask |= logo_erase_mask | non_logo_erase_mask
    blueprint_asset_ids = {asset.id for asset in blueprint.visual_assets}
    for asset in extracted_assets:
        if asset['id'].removeprefix('shell_').removeprefix('va_solid_') in shells:
            continue
        if asset['id'] in blueprint_asset_ids or (confirmed_asset_ids is not None and asset['id'] not in confirmed_asset_ids):
            continue
        ax, ay, aw, ah = map(round, asset['bbox'])
        if aw <= 0 or ah <= 0:
            continue
        alpha = None
        path = out_root / (asset.get('path') or '')
        try:
            if path.is_file():
                with Image.open(path) as png:
                    alpha = np.asarray(png.convert('RGBA').getchannel('A').resize((aw, ah))) >= 12
        except (OSError, ValueError):
            pass
        if alpha is None:
            for mask_key in ('cutout_mask', 'alpha_mask'):
                stored_mask = asset.get(mask_key)
                if stored_mask is not None:
                    stored_mask = np.asarray(stored_mask)
                    if stored_mask.shape == (ah, aw):
                        alpha = stored_mask.astype(bool) if mask_key == 'cutout_mask' or stored_mask.dtype == bool else stored_mask >= 12
                        break
        if alpha is None:
            continue
        support = np.zeros_like(erase_mask)
        bx, by, ex, ey = max(0, ax), max(0, ay), min(w, ax + aw), min(h, ay + ah)
        if bx < ex and by < ey:
            support[by:ey, bx:ex] = alpha[by-ay:ey-ay, bx-ax:ex-ax]
        support = cv2.dilate(support.astype('uint8'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
        support &= ~global_protect_mask
        non_logo_erase_mask |= support
        erase_mask |= support
        untouched_scenery &= ~support

    # 2. Erase emitted native/suppressed shapes (including semi_transparent cards/pills at y >= 0.84*h) with CC + 28px shadow sweep
    for s in blueprint.shapes:
        if s.id in shells:
            continue
        # Note: suppressed childless badges (`solid_badge_fallback`) had their owning PNG in `confirmed_asset_ids` -> safe to erase!
        ub = shape_u_boxes[s.id]
        is_pill_or_badge = s.role in ('header_pill', 'banner', 'section_tag', 'circle_badge', 'arrow_tag', 'connector_arrow', 'subcard', 'dropdown_box')
        gx = 76 if is_pill_or_badge else 30
        if s.geometry == 'ellipse' and s.bbox[2] >= 400:
            gx = max(gx, 96)
        gy = 52 if is_pill_or_badge else 24
        b_pad = 12 if s.role in ('outer_group_frame', 'section_tag', 'connector_arrow') else 10
        decoration = (decorations or {}).get(s.id)
        has_native_shadow = bool((shape_styles.get(s.id) or {}).get('shadow') or s.has_shadow)
        sw_px = 22 if s.role in ('card', 'outer_group_frame') else 28
        if s.role in ('card', 'subcard') and decoration is not None:
            has_support = decoration.get('fitted_shadow') and np.any(decoration.get('local_bool_mask'))
            if not has_native_shadow or has_support:
                sw_px = 0
        style = shape_styles.get(s.id) or {}
        non_logo_erase_mask |= _helpers_footprint._expand_footprint_and_shadow(
            src_rgb, src_lab, ub, all_seed_union, **protection,
            geometry=s.geometry, line_color=(style.get('line') or {}).get('color') or s.stroke_color,
            radius=style.get('corner_radius_px', s.corner_radius_px),
            grow_x=gx, grow_y=gy,
            shadow_sweep_px=sw_px,
            base_pad=b_pad,
            static_guard=static_master, master_plate=resolved_master,
        )
    return non_logo_erase_mask, erase_mask, untouched_scenery


def _protect_canvas_text_and_layers(
    blueprint, _get_source_union_box, clean_ocr_by_id, opaque_boxes, candidates, asset_u_boxes,
    confirmed_asset_ids, src_rgb, non_logo_erase_mask, extracted_by_id,
    out_root, h, w, shells, shape_u_boxes, extracted_assets, prefixes, global_protect_mask,
    all_seed_union, erase_mask, anchor_pack, opaque_shape_ids, shell_asset_support, masks,
    ink_masks, raw_ocr_by_id, src_lab, untouched_scenery,
):
    for tb in blueprint.text_blocks:
        box = _get_source_union_box(tb.id, tb.bbox)
        for oid in tb.ocr_ids or []:
            if str(oid) in clean_ocr_by_id:
                line = clean_ocr_by_id[str(oid)]
                box = _union_box(_union_box(box, line.raw_bbox), line.clean_bbox)
        if not tb.intrinsic and not any(_inter_area(box, parent) >= .85 * box[2] * box[3] for parent in opaque_boxes):
            candidates.append((tb.id, box, max(8, round(.24 * box[3]))))
    for asset in blueprint.visual_assets:
        box = asset_u_boxes.get(asset.id, asset.bbox)
        if asset.asset_kind == 'logo' and (confirmed_asset_ids is None or asset.id in confirmed_asset_ids) and not any(_inter_area(box, parent) >= .85 * box[2] * box[3] for parent in opaque_boxes):
            box = _union_box(box, expand_logo_bbox_cc(src_rgb, box))
            candidates.append((asset.id, box, 10))
    from .donor_and_layerd import _asset_alpha_support
    neighbor_cores = non_logo_erase_mask.copy()
    for asset in blueprint.visual_assets:
        if asset.asset_kind != 'logo' and (confirmed_asset_ids is None or asset.id in confirmed_asset_ids):
            support = _asset_alpha_support(extracted_by_id.get(asset.id, {}), asset.bbox, out_root, (h, w))
            if support is None:
                _helpers_footprint._mask_bbox(neighbor_cores, asset_u_boxes.get(asset.id, asset.bbox))
            else:
                neighbor_cores |= support
    for shape in blueprint.shapes:
        if shape.id not in shells:
            _helpers_footprint._mask_bbox(neighbor_cores, shape_u_boxes.get(shape.id, shape.bbox))
    for asset in extracted_assets:
        if (confirmed_asset_ids is None or asset['id'] in confirmed_asset_ids) and asset['id'].removeprefix('shell_').removeprefix('va_solid_') not in shells:
            support = _asset_alpha_support(asset, asset['bbox'], out_root, (h, w))
            if support is None:
                _helpers_footprint._mask_bbox(neighbor_cores, asset['bbox'])
            else:
                neighbor_cores |= support
    work_src, layerd_settled_mask, settled_ids = _pre_scrub_text_and_logos_with_layerd(src_rgb, prefixes, candidates, global_protect_mask, all_seed_union, neighbor_cores)
    erase_mask = (erase_mask & ~layerd_settled_mask) | non_logo_erase_mask

    # 3. Stroke-Halo Erase for Scenic/Unparented Text (preserves >80% inter-stroke sky gradient!)
    if anchor_pack is not None:
        for sb_b in anchor_pack.stripped_bullet_boxes:
            if len(sb_b) == 4:
                _helpers_footprint._mask_bbox(erase_mask, sb_b, pad=6)

    scenic_text_boxes = []
    scenic_records = []
    scenic_mask = np.zeros_like(erase_mask)
    blocked_text = global_protect_mask.copy()
    for s in blueprint.shapes:
        if s.id in shells:
            continue
        if s.id in opaque_shape_ids:
            _helpers_footprint._mask_bbox(blocked_text, shape_u_boxes[s.id], pad=0)
        elif s.geometry == 'line':
            _helpers_footprint._mask_bbox(blocked_text, shape_u_boxes[s.id], pad=1)
    for aid, box in asset_u_boxes.items():
        support = _helpers_donor_and_layerd._asset_alpha_support(extracted_by_id.get(aid, {}), box, out_root, (h, w))
        if support is not None:
            blocked_text |= support
        elif aid in shell_asset_support:
            blocked_text |= shell_asset_support[aid]
        else:
            _helpers_footprint._mask_bbox(blocked_text, box, pad=0)
    for intrinsic in blueprint.text_blocks:
        if intrinsic.intrinsic:
            _helpers_footprint._mask_bbox(blocked_text, intrinsic.bbox, pad=2)
    for tb in blueprint.text_blocks:
        if getattr(tb, 'intrinsic', False) or tb.id in settled_ids:
            continue
        t_ub = _get_source_union_box(tb.id, tb.bbox)
        t_area = max(1.0, t_ub[2] * t_ub[3])
        is_inside_erased_shape = any(_inter_area(t_ub, box) >= 0.85 * t_area for box in opaque_boxes)
        if is_inside_erased_shape:
            # Parent container's full interior is already erased; add tight margin for any overhanging stroke
            _helpers_footprint._mask_bbox(erase_mask, t_ub, pad=6)
            continue

        # Unparented scenic/background text: erase exact glyph stroke CCs + max(6, round(0.18 * h_line)) halo
        scenic_text_boxes.append(t_ub)
        text_mask = np.zeros_like(erase_mask)
        handled_by_ocr = False
        for oid in (tb.ocr_ids or []):
            s_oid = str(oid)
            m_ink = _helpers_footprint._lookup_mask(f'ink:{s_oid}', masks, ink_masks, (h, w))
            if m_ink is None:
                m_ink = _helpers_footprint._lookup_mask(s_oid, masks, ink_masks, (h, w))
            if s_oid in clean_ocr_by_id:
                ln_box = clean_ocr_by_id[s_oid].clean_bbox
                raw_box = clean_ocr_by_id[s_oid].raw_bbox
                scan_box = _union_box(ln_box, raw_box)
            elif s_oid in raw_ocr_by_id and raw_ocr_by_id[s_oid].get('bbox'):
                scan_box = [float(v) for v in raw_ocr_by_id[s_oid]['bbox'][:4]]
                ln_box = scan_box
            else:
                scan_box = t_ub
                ln_box = t_ub
            text_mask |= _helpers_footprint._compute_scenic_text_halo_mask(src_rgb, src_lab, scan_box, float(ln_box[3]), m_ink, blocked_text)
            handled_by_ocr = True

        if not handled_by_ocr:
            n_lines = max(1, str(tb.explicit_text or '').count('\n') + 1)
            est_h_line = float(t_ub[3]) / float(n_lines)
            text_mask |= _helpers_footprint._compute_scenic_text_halo_mask(src_rgb, src_lab, t_ub, est_h_line, None, blocked_text)
        ys, xs = np.where(text_mask)
        glyph_lab = None
        if xs.size:
            t_ub = _union_box(t_ub, [xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1])
            colors = src_lab[ys, xs]
            # Halos include clean background: take the most contrasting stroke samples.
            surrounding = cv2.dilate(text_mask.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
            surrounding &= ~(text_mask | blocked_text)
            if surrounding.any():
                distances = delta_e_cie2000(colors, np.median(src_lab[surrounding], axis=0))
                glyph_lab = np.median(colors[distances >= np.percentile(distances, 75)], axis=0)
            tx, ty, tw, th = t_ub
            glyph_mask = text_mask[
                max(0, math.floor(ty)) : min(h, math.ceil(ty + th)),
                max(0, math.floor(tx)) : min(w, math.ceil(tx + tw)),
            ].copy()
            scenic_records.append((t_ub, glyph_lab, glyph_mask))
        # Only stroke-connected pixels supersede a declared scenery region.
        untouched_scenery &= ~text_mask
        scenic_mask |= text_mask
        erase_mask |= text_mask
    return work_src, layerd_settled_mask, erase_mask, scenic_text_boxes, scenic_records, scenic_mask, blocked_text, untouched_scenery


def _fill_clean_background(
    donor_paths, w, h, donors, work, erase_mask, resolved_master, master_valid, scenic_mask,
    excluded_owners, layer_dir, prefixes, bg, global_protect_mask, scenic_text_boxes, covered,
    lama_client, static_master, untouched_scenery, work_src, layerd_settled_mask,
    non_logo_erase_mask, src_lab, icon_repairs, all_seed_union, scenic_records, blocked_text,
    out_filename, out_root,
):
    for dp in donor_paths:
        p = Path(dp)
        if not p.is_file():
            continue
        with Image.open(p) as im:
            if im.size == (w, h):
                donors.append(np.asarray(im.convert('RGB')))

    work, rem_mask = _helpers_donor_and_layerd._try_donor_fill(
        work,
        erase_mask,
        donors,
        master_plate=resolved_master,
        master_valid_mask=master_valid,
        scenic_text_mask=scenic_mask,
        forbidden_donor_mask=excluded_owners,
    )

    if layer_dir is not None or prefixes:
        work, rem_mask = _try_layerd_base_fill(work, rem_mask, Path(layer_dir) if layer_dir is not None else None, prefixes=prefixes)

    if bg.mode == 'scenery_cleanplate':
        _helpers_plane_and_lama._fill_highlight_text_bands(work, rem_mask, erase_mask | global_protect_mask, scenic_text_boxes)
    smooth_excl = erase_mask.copy()
    restored = erase_mask & ~rem_mask
    if restored.any():
        gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
        grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        steep = cv2.dilate((grad > 3).astype(np.uint8), np.ones((5,5), np.uint8)) > 0
        exterior = ~erase_mask & ~steep
        consistent = np.zeros_like(restored)
        # Compare against untouched canvas in each local horizontal strip.
        for row in range(h):
            strip = slice(max(0, row-4), min(h, row+5))
            pixels = work[strip][exterior[strip]]
            if len(pixels) >= 12:
                median = np.median(pixels, axis=0)
                consistent[row] = np.max(np.abs(work[row].astype(float)-median), axis=1) <= 10
        traversable = ~rem_mask & ~steep & consistent
        _, labels = cv2.connectedComponents(traversable.astype(np.uint8), connectivity=8)
        seeded = np.unique(labels[exterior & traversable])
        safe_restored = restored & traversable & np.isin(labels, seeded[seeded != 0])
        smooth_excl[safe_restored] = False
    work, rem_mask = _smooth_fill_components(work, rem_mask, smooth_excl)
    work, rem_mask = _band_smooth_fill_large_holes(work, rem_mask, smooth_excl)

    # Covered interiors are invisible beneath their opaque native containers.
    if (rem_mask & covered).any():
        hidden = rem_mask & covered
        fallback = cv2.inpaint(work, hidden.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        work[hidden] = fallback[hidden]
        rem_mask[hidden] = False
    if rem_mask.any():
        if lama_client is not None:
            dil = cv2.dilate(rem_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if static_master is not None:
                dil &= (erase_mask | (~static_master))
            dil &= ~(global_protect_mask | covered)
            inpainted = lama_client(work.copy(), dil)
            inpainted = _helpers_plane_and_lama._guard_lama_bright_band_smudge(inpainted, dil, erase_mask)
            work[dil] = inpainted[dil]
        else:
            work = cv2.inpaint(work, rem_mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)

    # Donor feathering and model dilation can also reach beyond erase_mask.
    preserve = ~erase_mask | untouched_scenery | global_protect_mask
    work[preserve] = work_src[preserve]
    settled_restore = layerd_settled_mask & ~non_logo_erase_mask
    work[settled_restore] = work_src[settled_restore]
    _helpers_plane_and_lama._repair_under_text_residuals(
        work,
        src_lab,
        icon_repairs,
        erase_mask,
        global_protect_mask | untouched_scenery,
        all_seed_union,
        None,
    )
    _helpers_plane_and_lama._repair_under_text_residuals(work, src_lab, scenic_records, erase_mask, blocked_text, all_seed_union, None)
    rel_out = Path(out_filename)
    bg_file = out_root / rel_out
    bg_file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(work).save(bg_file, optimize=True, compress_level=9)
    return {
        'mode': 'scenery_cleanplate',
        'color': bg.primary_color.upper(),
        'asset_id': 'bg-clean',
        'asset_path': rel_out.as_posix(),
        'sha256': digest(bg_file),
    }

__all__ = [name for name in globals() if not name.startswith("__")]
