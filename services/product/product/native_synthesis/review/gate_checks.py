"""Phase 5A deterministic regional quality gate & Phase 5C atomic disjoint PatchGroup rollback."""

from __future__ import annotations

from ..core.geometry import inter_area as _inter_area

from ..core.geometry import ioa as _ioa

from ..core.geometry import iou as _iou

from ..core.geometry import center_in as _center_in

from ..core.geometry import clip_xywh as _clip_xywh

from ..core.state import _clone_asset_record

from ..core.state import clone_measured_state

from ..core.state import normalize_asset_bundle

from collections.abc import Sequence

import copy

from difflib import SequenceMatcher

import math

from pathlib import Path

import re

import cv2

import numpy as np

from PIL import Image, ImageDraw

from ...parallel_office import _node_bleed_margin_px

from ...scorecard import inspect_pptx, text_layout_conflicts

from ..data_graphics import normalized_label, text_ownership

from ..contracts import (
    AssetBundle,
    CVAnchorPack,
    CropRefinementPatch,
    FailingRegion,
    NativeShapeSpec,
    NativeSlideBlueprint,
    RefinementPatch,
    contains_pictograph,
)

from ..cv_anchors import delta_e_cie2000, hex_to_rgb, rgb_to_lab

_SLIVER_EXEMPT_ROLES = {'accent_bar', 'divider_line', 'connector_arrow', 'arrow_tag'}

_SLIVER_EXEMPT_GEOMS = {'line', 'upArrow', 'downArrow', 'leftArrow', 'rightArrow'}

import json  # noqa: E402


from .. import regional_gate as _legacy_ns

def _norm_text(t: str) -> str:
    return re.sub(r'\s+', '', t or '')


def _lab_otsu_fg_bg(crop_lab: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Separate local foreground strokes vs background surface via CIE L* Otsu bimodality.
    Returns `(L_fg, L_bg, fg_mask)`."""
    ch, cw = crop_lab.shape[:2]
    if ch < 3 or cw < 3:
        m_val = float(np.median(crop_lab[..., 0])) if crop_lab.size else 50.0
        return m_val, m_val, np.zeros((ch, cw), dtype=bool)
    L_arr = crop_lab[..., 0]
    bdr = np.concatenate([L_arr[0, :], L_arr[-1, :], L_arr[:, 0], L_arr[:, -1]], axis=0)
    bg_ref_L = float(np.median(bdr))
    bg_ref_lab = np.median(
        np.concatenate([crop_lab[0, :], crop_lab[-1, :], crop_lab[:, 0], crop_lab[:, -1]], axis=0),
        axis=0,
    )
    L_u8 = np.clip(np.rint(L_arr * 2.55), 0, 255).astype(np.uint8)
    _, bin_m = cv2.threshold(L_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    c1 = bin_m > 0
    c0 = ~c1
    if not c1.any() or not c0.any():
        de_m = delta_e_cie2000(crop_lab, bg_ref_lab) >= 10.0
        if int(de_m.sum()) >= 4 and int((~de_m).sum()) >= 4:
            return float(np.median(L_arr[de_m])), float(np.median(L_arr[~de_m])), de_m
        return bg_ref_L, bg_ref_L, np.zeros((ch, cw), dtype=bool)
    m1 = float(np.median(L_arr[c1]))
    m0 = float(np.median(L_arr[c0]))
    # Bold glyphs can cover most of a tightly cropped edge. The surrounding surface
    # generally forms a single connected region between letters, even when its
    # total pixel count is smaller than that of the ink.
    connected_surface_areas = []
    for mask in (c0, c1):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
        boundary_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        boundary_labels = boundary_labels[boundary_labels != 0]
        area = stats[boundary_labels, cv2.CC_STAT_AREA].max(initial=0)
        connected_surface_areas.append(int(area))
    dark_area, light_area = connected_surface_areas
    light_background = abs(m1 - bg_ref_L) <= abs(m0 - bg_ref_L)
    if max(dark_area, light_area) >= 1.5 * max(1, min(dark_area, light_area)):
        light_background = light_area > dark_area
    if light_background:
        fg_mask = c0
        L_fg, L_bg = m0, m1
    else:
        fg_mask = c1
        L_fg, L_bg = m1, m0
    # Guard against flat surfaces where Otsu splits noise (< 8 L* units and low chroma delta)
    if abs(L_fg - L_bg) < 8.0:
        de_m = delta_e_cie2000(crop_lab, bg_ref_lab) >= 11.0
        if int(de_m.sum()) >= 4 and int((~de_m).sum()) >= 4:
            return float(np.median(L_arr[de_m])), float(np.median(L_arr[~de_m])), de_m
        return bg_ref_L, bg_ref_L, np.zeros((ch, cw), dtype=bool)
    return L_fg, L_bg, fg_mask


def _text_ink_region(lab, source_box, node=None):
    """Sample the OCR ink and its immediate surface, independently of text-box padding."""
    h, w = lab.shape[:2]
    x, y, width, height = source_box if node is None else node['bbox']
    if node is not None:
        ink_width = min(width, source_box[2])
        if node.get('align') == 'center':
            x += (width - ink_width) / 2.0
        elif node.get('align') == 'right':
            x += width - ink_width
        width = ink_width
        # The outer edges of a PowerPoint text frame can extend past its colored
        # backing. Use its inner lettering area with two pixels of surface context.
        dx = max(0.0, min(12.0, 0.06 * width) - 2.0)
        dy = max(0.0, 0.10 * height - 2.0)
        x, y, width, height = x + dx, y + dy, width - 2 * dx, height - 2 * dy
    else:
        x, y, width, height = x - 2.0, y - 2.0, width + 4.0, height + 4.0
    x, y, width, height = _clip_xywh([x, y, width, height], w, h)
    region = np.s_[int(y):int(math.ceil(y + height)), int(x):int(math.ceil(x + width))]
    fg, bg, strokes = _legacy_ns._lab_otsu_fg_bg(lab[region])
    return fg, bg, strokes, region


def _visible_text_contrast(node, fg, bg, sign):
    nominal = float(rgb_to_lab(np.array(hex_to_rgb(str(node.get('color') or '1F2937')), dtype=np.float32))[0])
    return min(sign * (nominal - bg), sign * (fg - bg))


def _is_ancestor(cid: str, anc_id: str, parent_of: dict[str, str]) -> bool:
    cur = parent_of.get(cid)
    seen: set[str] = set()
    while cur and cur not in seen:
        if cur == anc_id:
            return True
        seen.add(cur)
        cur = parent_of.get(cur)
    return False


def compute_sibling_overlaps(
    measured: dict,
    asset_bundle: AssetBundle | None = None,
    *,
    ir: dict | None = None,
    window: tuple[int, int, int, int] | None = None,
) -> list[dict]:
    """Detect sibling `IoA > 0.08` collisions across shapes, texts, bars, icons, and photos."""
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured.get('parent_of') or {}
    host_of: dict[str, str] = measured.get('host_of') or {}
    bundle = normalize_asset_bundle(asset_bundle, measured)
    sup_shapes = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
    sup_texts = set(bundle.suppressed_text_ids)

    active_ids = None if ir is None else {n['id'] for n in ir.get('nodes', ())}
    active_shapes = [
        s
        for s in list(bp.shapes) + list(bundle.discovered_dividers)
        if s.id not in sup_shapes and (active_ids is None or s.id in active_ids)
    ]
    active_texts = [
        tn
        for tn in (measured.get('text_nodes') or [])
        if tn['id'] not in sup_texts and (active_ids is None or tn['id'] in active_ids)
    ]
    bundle_by_id = {a['id']: a for a in bundle.assets if isinstance(a, dict) and 'id' in a}
    photo_specs = {a.id: a for a in bp.visual_assets if a.asset_kind == 'photo'}

    def _in_win(bb: Sequence[float]) -> bool:
        if window is None:
            return True
        wx0, wy0, wx1, wy1 = window
        return _inter_area(bb, [wx0, wy0, wx1 - wx0, wy1 - wy0]) > 0.0

    overlaps: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _record(id_a: str, id_b: str, bb_a: Sequence[float], bb_b: Sequence[float], kind: str, ioa_val: float) -> None:
        pair = (min(id_a, id_b), max(id_a, id_b))
        if pair in seen_pairs:
            return
        if not (_in_win(bb_a) or _in_win(bb_b)):
            return
        seen_pairs.add(pair)
        ux0 = min(float(bb_a[0]), float(bb_b[0]))
        uy0 = min(float(bb_a[1]), float(bb_b[1]))
        ux1 = max(float(bb_a[0]) + float(bb_a[2]), float(bb_b[0]) + float(bb_b[2]))
        uy1 = max(float(bb_a[1]) + float(bb_a[3]), float(bb_b[1]) + float(bb_b[3]))
        overlaps.append({
            'ids': [id_a, id_b],
            'kind': kind,
            'ioa': round(ioa_val, 4),
            'bbox': [round(ux0, 2), round(uy0, 2), round(ux1 - ux0, 2), round(uy1 - uy0, 2)],
        })

    # 1. Peer shapes of identical role in the same parent (catches P05 '...' pill over '商户',
    #    even if spatial containment accidentally nested two equal-height same-role pills!)
    for i, sa in enumerate(active_shapes):
        if sa.role in ('outer_group_frame', 'connector_arrow', 'divider_line') or sa.geometry == 'line':
            continue
        for sb in active_shapes[i + 1:]:
            if sb.role != sa.role:
                continue
            explicit_nested = (sa.parent_id == sb.id) or (sb.parent_id == sa.id)
            comparable_h = (min(float(sa.bbox[3]), float(sb.bbox[3])) / max(1.0, max(float(sa.bbox[3]), float(sb.bbox[3])))) >= 0.65
            if explicit_nested:
                continue
            if not comparable_h:
                if _legacy_ns._is_ancestor(sa.id, sb.id, parent_of) or _legacy_ns._is_ancestor(sb.id, sa.id, parent_of):
                    continue
                if parent_of.get(sa.id) != parent_of.get(sb.id):
                    continue
            else:
                # For equal-height same-role pills/cards, treat accidental mutual nesting as same-level collision
                eff_pa = parent_of.get(sb.id) if parent_of.get(sa.id) == sb.id else parent_of.get(sa.id)
                eff_pb = parent_of.get(sa.id) if parent_of.get(sb.id) == sa.id else parent_of.get(sb.id)
                if eff_pa != eff_pb and sa.parent_id != sb.parent_id:
                    continue
            val = _ioa(sa.bbox, sb.bbox)
            if val > 0.08:
                _record(sa.id, sb.id, sa.bbox, sb.bbox, 'sibling_shape_overlap', val)

    # 2. Text vs Text overlap
    for i, ta in enumerate(active_texts):
        for tb in active_texts[i + 1:]:
            val = _ioa(ta['bbox'], tb['bbox'])
            if val > 0.08:
                _record(ta['id'], tb['id'], ta['bbox'], tb['bbox'], 'sibling_text_overlap', val)

    # 3. Text vs Accent Bar / Divider Line / Icon overlap (catches P02, P08, P09 bar-title overlaps)
    bars_and_lines = [
        s for s in active_shapes
        if s.role in ('accent_bar', 'divider_line')
        or (s.role == 'section_tag' and s.bbox[2] <= 24.0 and s.bbox[3] >= 20.0)
    ]
    for tn in active_texts:
        tbb = tn['bbox']
        tid = tn['id']
        for bar in bars_and_lines:
            if parent_of.get(tid) == bar.id:
                continue
            val = _ioa(tbb, bar.bbox)
            if val > 0.08:
                _record(tid, bar.id, tbb, bar.bbox, 'text_bar_overlap', val)
        for aid, a_rec in bundle_by_id.items():
            if a_rec.get('asset_kind') not in ('icon', 'vector_icon'):
                continue
            abb = a_rec.get('bbox') or (a_rec['shape'].bbox if a_rec.get('shape') is not None else None)
            if not abb:
                continue
            # Badge symbol or text explicitly parented to same circle_badge does not coexist with icon, else flag
            val = _ioa(tbb, abb)
            if val > 0.08:
                _record(tid, aid, tbb, abb, 'text_icon_overlap', val)

    # 4. Text vs Sibling Photo overflow (catches P06 tb_row_body_4 overflowing into va_photo_4)
    for tn in active_texts:
        tbb = tn['bbox']
        tid = tn['id']
        pid = parent_of.get(tid)
        for ph_id, ph_spec in photo_specs.items():
            a_rec = bundle_by_id.get(ph_id)
            pbb = a_rec['bbox'] if a_rec and a_rec.get('bbox') else ph_spec.bbox
            # Intentional photo overlay labels have center inside photo or are listed in overlay_erase_ids / host_of
            is_hosted = (
                host_of.get(tid) == ph_id
                or parent_of.get(tid) == ph_id
                or (pid is not None and (host_of.get(pid) == ph_id or pid in (ph_spec.overlay_erase_ids or [])))
                or tid in (ph_spec.overlay_erase_ids or [])
                or _center_in(tbb, pbb)
            )
            if is_hosted:
                continue
            inter = _inter_area(tbb, pbb)
            t_area = max(1.0, float(tbb[2]) * float(tbb[3]))
            val = _ioa(tbb, pbb)
            if val > 0.08 or (inter / t_area) > 0.06:
                _record(tid, ph_id, tbb, pbb, 'text_photo_overlap', max(val, inter / t_area))

    return overlaps


def _check_source_cut_edge_px(
    src_lab: np.ndarray,
    bbox: Sequence[float],
    *,
    fg_ink_union: np.ndarray | None = None,
) -> int:
    """Count foreground pixels along `bbox` perimeter that continue seamlessly into the immediate
    2px exterior ring (catches clipped `5G++` logos and clipped icons even after `_pad_transparent`)."""
    h, w = src_lab.shape[:2]
    x0 = max(0, int(round(float(bbox[0]))))
    y0 = max(0, int(round(float(bbox[1]))))
    x1 = min(w, int(round(float(bbox[0]) + float(bbox[2]))))
    y1 = min(h, int(round(float(bbox[1]) + float(bbox[3]))))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0

    pad = 10
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
    win = src_lab[wy0:wy1, wx0:wx1]
    bdr = np.concatenate([win[0, :], win[-1, :], win[:, 0], win[:, -1]], axis=0)
    bg_lab = np.median(bdr, axis=0)
    de_all = delta_e_cie2000(win, bg_lab) >= 11.0
    if fg_ink_union is not None:
        # Mask non-overlapping adjacent text ink outside the asset bbox
        ext_txt = fg_ink_union[wy0:wy1, wx0:wx1].copy()
        ext_txt[(y0 - wy0):(y1 - wy0), (x0 - wx0):(x1 - wx0)] = False
        de_all &= ~ext_txt

    rx0, ry0 = x0 - wx0, y0 - wy0
    rx1, ry1 = x1 - wx0, y1 - wy0
    cut_px = 0
    # Left edge continuity
    if rx0 >= 2:
        in_e = de_all[ry0:ry1, rx0]
        out_e = de_all[ry0:ry1, rx0 - 1] | de_all[ry0:ry1, rx0 - 2]
        seam = in_e & out_e
        if 2 <= int(seam.sum()) < int(0.80 * (ry1 - ry0)):
            cut_px += int(seam.sum())
    # Right edge continuity
    if rx1 + 2 <= win.shape[1]:
        in_e = de_all[ry0:ry1, rx1 - 1]
        out_e = de_all[ry0:ry1, rx1] | de_all[ry0:ry1, rx1 + 1]
        seam = in_e & out_e
        if 2 <= int(seam.sum()) < int(0.80 * (ry1 - ry0)):
            cut_px += int(seam.sum())
    # Top edge continuity
    if ry0 >= 2:
        in_e = de_all[ry0, rx0:rx1]
        out_e = de_all[ry0 - 1, rx0:rx1] | de_all[ry0 - 2, rx0:rx1]
        seam = in_e & out_e
        if 2 <= int(seam.sum()) < int(0.80 * (rx1 - rx0)):
            cut_px += int(seam.sum())
    # Bottom edge continuity
    if ry1 + 2 <= win.shape[0]:
        in_e = de_all[ry1 - 1, rx0:rx1]
        out_e = de_all[ry1, rx0:rx1] | de_all[ry1 + 1, rx0:rx1]
        seam = in_e & out_e
        if 2 <= int(seam.sum()) < int(0.80 * (rx1 - rx0)):
            cut_px += int(seam.sum())
    return cut_px


def _inspect_ir_and_assets_exploded_view(
    ir: dict | None,
    bp: NativeSlideBlueprint,
    bundle: AssetBundle,
    work_dir: Path | None,
) -> dict:
    """Fast exploded-view & sliver inspection directly on IR + extracted PNG files."""
    nogrp_locks = 0
    sliver_ids: list[str] = []
    ghost_ids: list[str] = []
    washed_ids: list[str] = []
    punch_ids: list[str] = []

    shape_roles = {s.id: s.role for s in list(bp.shapes) + list(bundle.discovered_dividers)}
    text_boxes: list[list[float]] = []

    if isinstance(ir, dict):
        for g in ir.get('groups') or []:
            if g.get('locked') or g.get('noGrp'):
                nogrp_locks += 1
        for n in ir.get('nodes') or []:
            ntype = n.get('type')
            nb = n.get('bbox') or [0, 0, 0, 0]
            if ntype == 'text':
                text_boxes.append([float(v) for v in nb])
            elif ntype == 'shape':
                nid = str(n.get('id', ''))
                role = shape_roles.get(nid, 'card')
                geom = str(n.get('geometry', 'rect'))
                if (
                    not nid.startswith('svec-')
                    and role not in _SLIVER_EXEMPT_ROLES
                    and geom not in _SLIVER_EXEMPT_GEOMS
                    and not (role == 'section_tag' and min(float(nb[2]), float(nb[3])) < 24.0)
                    and min(float(nb[2]), float(nb[3])) < 14.0
                ):
                    sliver_ids.append(nid)
            elif ntype == 'image':
                nid = str(n.get('id', ''))
                if min(float(nb[2]), float(nb[3])) < 14.0:
                    sliver_ids.append(nid)

    if work_dir is not None:
        for a in bundle.assets:
            if not isinstance(a, dict) or a.get('asset_kind') == 'vector_icon':
                continue
            rel_p = a.get('path')
            if not rel_p:
                continue
            fp = work_dir / str(rel_p)
            if not fp.is_file():
                continue
            try:
                with Image.open(fp) as im:
                    rgba = np.asarray(im.convert('RGBA'))
            except Exception:
                continue
            alpha = rgba[..., 3]
            ah, aw = alpha.shape[:2]
            aid = str(a.get('id', ''))
            if min(aw, ah) < 14 and a.get('asset_kind') in ('photo', 'embedded_ui', 'hero_cutout'):
                if aid not in sliver_ids:
                    sliver_ids.append(aid)
            transparent_frac = float((alpha < 250).mean())
            if transparent_frac >= 0.05:
                zero_frac = float((alpha < 8).mean())
                if zero_frac >= 0.94:
                    ghost_ids.append(aid)
                vis_cnt = int((alpha > 0).sum())
                opaque_core = float((alpha >= 200).sum()) / float(max(1, vis_cnt))
                if aw >= 20 and ah >= 20 and float((alpha >= 8).mean()) >= 0.25 and opaque_core < 0.10:
                    washed_ids.append(aid)
                abb = a.get('bbox') or [0.0, 0.0, float(aw), float(ah)]
                ax, ay, bw_a, bh_a = [float(v) for v in abb]
                if aw >= 24 and ah >= 24:
                    for tb in text_boxes:
                        tx, ty, tw, th = tb
                        if tw < 12 or th < 12 or (tw * th) > 0.75 * (bw_a * bh_a):
                            continue
                        if not (tx >= ax + 2 and ty >= ay + 2 and tx + tw <= ax + bw_a - 2 and ty + th <= ay + bh_a - 2):
                            continue
                        sx = aw / max(1.0, bw_a)
                        sy = ah / max(1.0, bh_a)
                        ix0 = max(0, int(round((tx - ax) * sx)))
                        iy0 = max(0, int(round((ty - ay) * sy)))
                        ix1 = min(aw, int(round((tx + tw - ax) * sx)))
                        iy1 = min(ah, int(round((ty + th - ay) * sy)))
                        if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
                            continue
                        t_zero = float((alpha[iy0:iy1, ix0:ix1] == 0).mean())
                        if t_zero >= 0.85:
                            rx0, ry0 = max(0, ix0 - 8), max(0, iy0 - 8)
                            rx1, ry1 = min(aw, ix1 + 8), min(ah, iy1 + 8)
                            ring = np.zeros_like(alpha, dtype=bool)
                            ring[ry0:ry1, rx0:rx1] = True
                            ring[iy0:iy1, ix0:ix1] = False
                            if int(ring.sum()) >= 40:
                                surr_op = float((alpha[ring] >= 200).mean())
                                surr_zr = float((alpha[ring] == 0).mean())
                                if surr_op >= 0.65 and (t_zero - surr_zr) >= 0.45:
                                    punch_ids.append(aid)
                                    break

    return {
        'nogrp_lock_count': nogrp_locks,
        'sliver_count': len(sliver_ids),
        'sliver_ids': sliver_ids,
        'duplicate_backing_names': [], 'duplicate_backing_count': 0,
        'ghost_png_count': len(ghost_ids),
        'ghost_png_names': ghost_ids,
        'washed_out_asset_count': len(washed_ids),
        'washed_out_asset_names': washed_ids,
        'text_punch_hole_count': len(punch_ids),
        'text_punch_hole_names': punch_ids,
    }


def _source_text_rows(bp, pack):
    """Count physical source rows; an OCR engine can split one row into several words."""
    if pack is None:
        return {}
    by_id = {line.id: line.clean_bbox for line in pack.ocr_lines}
    counts = {}
    for block in bp.text_blocks:
        if not block.ocr_ids or not all(oid in by_id for oid in block.ocr_ids):
            continue
        bands = []
        for _, top, _, height in sorted((by_id[oid] for oid in block.ocr_ids), key=lambda b: b[1]):
            bottom = top + height
            if not any(min(y1, bottom) - max(y0, top) >= 0.5 * min(height, y1-y0) for y0, y1 in bands):
                bands.append((top, bottom))
        counts[block.id] = len(bands)
    return counts


def _native_layout_conflicts(measured, ir, office_lines):
    nodes = (ir or {}).get('nodes', measured.get('text_nodes', []))
    frames = {n['id']: n['bbox'] for n in nodes if n.get('type', 'text') == 'text'}
    bp = measured.get('blueprint')
    cards = {
        s.id: s.bbox
        for s in getattr(bp, 'shapes', ())
        if s.role in ('card', 'subcard', 'header_pill', 'section_tag', 'banner', 'arrow_tag', 'dropdown_box')
    }
    hosts = {
        t.id: cards[parent]
        for t in getattr(bp, 'text_blocks', ())
        if (parent := (measured.get('parent_of') or {}).get(t.id) or t.parent_id) in cards
    }
    return text_layout_conflicts(frames, office_lines, hosts)


def _office_card_overflows(measured, office_lines, pack):
    """Compare the actual multi-line text footprint with its source-backed card."""
    if not office_lines or pack is None:
        return {}
    blueprint = measured['blueprint']
    cards = {
        s.id: s.bbox
        for s in blueprint.shapes
        if s.role in ('card', 'subcard') and s.id not in measured.get('preserved_shell_shape_ids', ())
    }
    source = {ln.id: ln.clean_bbox for ln in pack.ocr_lines}
    parents = measured.get('parent_of') or {}
    overflows = {}
    for block in blueprint.text_blocks:
        card = cards.get(parents.get(block.id) or block.parent_id)
        lines = office_lines.get(block.id, [])
        if not card or len(lines) < 2 or not block.ocr_ids or not all(oid in source for oid in block.ocr_ids):
            continue
        top, bottom = card[1], card[1] + card[3]
        boxes = [source[oid] for oid in block.ocr_ids]
        original_top = min(b[1] for b in boxes)
        original_bottom = max(b[1] + b[3] for b in boxes)
        tolerance = max(3.0, min(8.0, 0.18 * np.median([b[3] for b in boxes])))
        overflow_top = min(top, original_top) - min(y for _, y, _, _ in lines)
        overflow_bottom = max(y + h for _, y, _, h in lines) - max(bottom, original_bottom)
        spill = max(overflow_top, overflow_bottom)
        if spill > tolerance:
            overflows[block.id] = round(float(spill), 2)
    return overflows


def _office_text_regressions(old_nodes, new_nodes, old_lines, new_lines, source_rows):
    """Protect the drawn text footprint; PowerPoint may wrap outside the IR frame."""
    regressions = {}
    for tid, current in new_lines.items():
        previous = old_lines.get(tid)
        node = new_nodes.get(tid)
        if not previous or previous == current or node is None:
            continue
        source_box = node.get('source_text_bbox') or node.get('orig_bbox') or node['bbox']
        source_bottom = source_box[1] + source_box[3]
        new_bottom = max(y + h for _, y, _, h in current)
        old_bottom = max(y + h for _, y, _, h in previous)
        allowed = source_rows.get(tid)
        if allowed is None:
            old_text = (old_nodes.get(tid) or {}).get('text')
            if old_text and old_text == node.get('text'):
                explicit = len(old_text.splitlines())
                if explicit > 1 or new_bottom > source_bottom + 5:
                    allowed = max(len(previous), explicit)
        if allowed is not None and len(current) > max(allowed, len(previous)):
            regressions[tid] = f'extra_rendered_line:{tid}({len(previous)}->{len(current)})'
            continue
        if new_bottom <= max(old_bottom, source_bottom) + 5:
            continue
        # Compare actual line rectangles with nearby labels. A larger bounding
        # box with blank space above a heading is harmless; overlapping ink lines
        # below its source frame are a real new collision.
        for peer, peer_lines in new_lines.items():
            if peer == tid or peer not in old_lines:
                continue
            spill = [box for box in current if box[1] + box[3] > source_bottom + 5]
            current_overlap = max((_ioa(box, other) for box in spill for other in peer_lines), default=0)
            previous_overlap = max((_ioa(box, other) for box in previous for other in old_lines[peer]), default=0)
            if current_overlap >= 0.20 and current_overlap > previous_overlap + 0.10:
                regressions[tid] = f'rendered_line_overlap:{tid}/{peer}'
                break
    return regressions




def detect_unpeeled_plate_containers(bg_clean_rgb: np.ndarray, ir: dict, *, source_rgb: np.ndarray | None = None) -> list[dict]:
    """Find bounded raster containers whose editable text has no editable backing."""
    from ..core.color_lab import rgb_to_lab, delta_e_cie2000
    from ..cv_anchors import measure_boundary_de2000
    lab = rgb_to_lab(bg_clean_rgb)
    height, width = lab.shape[:2]
    outer = np.median(np.concatenate((lab[0],lab[-1],lab[:,0],lab[:,-1])),axis=0)
    tinted = (delta_e_cie2000(lab,outer) >= 2.8).astype(np.uint8)
    tinted = cv2.morphologyEx(tinted,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(tinted,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    nodes = ir.get('nodes',[])
    backings = [n for n in nodes if n.get('type') in ('shape','table','chart','image')
        and n.get('geometry') != 'line' and n.get('role') != 'divider_line'
        and not (n.get('type') == 'image' and (n.get('purpose') in ('plate','background','background_plate','source_plate')
            or 'plate' in n.get('id','') or n.get('id','').startswith('bg')))]
    naked = [n for n in nodes if n.get('type') == 'text' and n.get('bbox') and not any(
        _inter_area(n['bbox'],b.get('bbox',[0,0,0,0])) >= .5*n['bbox'][2]*n['bbox'][3] for b in backings)]
    findings = []
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if w < 40 or h < 24 or w*h > .45*width*height or cv2.contourArea(contour) < .70*w*h:
            continue
        box = [x,y,w,h]
        # Include the perimeter itself so thin outlined cards retain their edge step.
        steps = []
        for outer_box, inner_box in [([x-6,y,5,h],[x,y,2,h]), ([x+w+1,y,5,h],[x+w-2,y,2,h]),
                                     ([x,y-6,w,5],[x,y,w,2]), ([x,y+h+1,w,5],[x,y+h-2,w,2])]:
            samples = []
            for bx, by, bw, bh in (outer_box, inner_box):
                samples.append(lab[max(0,by):max(0,min(height,by+bh)), max(0,bx):max(0,min(width,bx+bw))].reshape(-1,3))
            if all(len(values) >= 5 for values in samples):
                steps.append(float(delta_e_cie2000(*(np.median(values,axis=0) for values in samples))))
        if sum(step >= 2.6 for step in steps) < 2 and not (len(steps) == 1 and steps[0] >= 3.0):
            continue
        if measure_boundary_de2000(lab, box, None) < 2.8 and sum(step >= 4.0 for step in steps) < 2:
            continue
        text_ids = [n.get('id') for n in naked
            if x <= n['bbox'][0]-2 and y <= n['bbox'][1]-2
            and x+w >= n['bbox'][0]+n['bbox'][2]+2 and y+h >= n['bbox'][1]+n['bbox'][3]+2]
        if text_ids:
            findings.append(dict(bbox=box,text_ids=text_ids,reason='unpeeled_plate_container'))
    return findings

__all__ = [name for name in globals() if not name.startswith("__") and name != "_legacy_ns"]
