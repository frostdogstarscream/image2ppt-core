"""Phase 5A deterministic regional quality gate & Phase 5C atomic disjoint PatchGroup rollback."""
from __future__ import annotations

from collections.abc import Sequence
import copy
from difflib import SequenceMatcher
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..parallel_office import _node_bleed_margin_px, _windows_disjoint
from ..scorecard import inspect_pptx
from .contracts import (
    AssetBundle,
    CVAnchorPack,
    CropRefinementPatch,
    FailingRegion,
    NativeShapeSpec,
    NativeSlideBlueprint,
    RefinementPatch,
    contains_pictograph,
)
from .cv_anchors import delta_e_cie2000, hex_to_rgb, rgb_to_lab


_SLIVER_EXEMPT_ROLES = {'accent_bar', 'divider_line', 'connector_arrow', 'arrow_tag'}
_SLIVER_EXEMPT_GEOMS = {'line', 'upArrow', 'downArrow', 'leftArrow', 'rightArrow'}


def _inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _ioa(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    min_a = max(1.0, min(float(a[2]) * float(a[3]), float(b[2]) * float(b[3])))
    return inter / min_a


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, float(a[2]) * float(a[3])) + max(1.0, float(b[2]) * float(b[3])) - inter
    return inter / max(1.0, ua)


def _center_in(inner: Sequence[float], outer: Sequence[float]) -> bool:
    cx = float(inner[0]) + 0.5 * float(inner[2])
    cy = float(inner[1]) + 0.5 * float(inner[3])
    return (
        float(outer[0]) <= cx <= float(outer[0]) + float(outer[2])
        and float(outer[1]) <= cy <= float(outer[1]) + float(outer[3])
    )


def _clip_xywh(box: Sequence[float], w: int, h: int) -> list[float]:
    x0 = max(0.0, min(float(max(0, w - 1)), float(box[0])))
    y0 = max(0.0, min(float(max(0, h - 1)), float(box[1])))
    x1 = min(float(w), max(x0 + 1.0, float(box[0]) + float(box[2])))
    y1 = min(float(h), max(y0 + 1.0, float(box[1]) + float(box[3])))
    return [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0), 2), round(max(1.0, y1 - y0), 2)]


def _norm_text(t: str) -> str:
    return re.sub(r'\s+', '', t or '')


def _clone_asset_record(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if k == 'shape' and hasattr(v, 'model_copy'):
            out[k] = v.model_copy(deep=True)
        elif isinstance(v, (dict, list, set)):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out


def clone_measured_state(measured: dict) -> dict:
    """Deep-clone mutable solver fields without duplicating large read-only Stage-0 boolean masks."""
    out: dict = {}
    for k, v in measured.items():
        if k in ('masks', 'ink_masks') and isinstance(v, dict):
            out[k] = dict(v)
        elif k == 'blueprint' and isinstance(v, NativeSlideBlueprint):
            out[k] = v.model_copy(deep=True)
        elif k == 'anchor_pack' and isinstance(v, CVAnchorPack):
            out[k] = v.model_copy(deep=True)
        elif k == '_asset_bundle' and isinstance(v, AssetBundle):
            out[k] = AssetBundle(
                assets=[_clone_asset_record(a) for a in v.assets],
                suppressed_shape_ids=list(v.suppressed_shape_ids),
                suppressed_text_ids=list(v.suppressed_text_ids),
                discovered_dividers=[d.model_copy(deep=True) for d in v.discovered_dividers],
            )
        elif k == 'extracted_assets' and isinstance(v, list):
            out[k] = [_clone_asset_record(a) if isinstance(a, dict) else copy.deepcopy(v) for a in v]
        elif hasattr(v, 'model_copy'):
            out[k] = v.model_copy(deep=True)
        elif isinstance(v, np.ndarray):
            out[k] = v
        else:
            out[k] = copy.deepcopy(v)
    return out


def normalize_asset_bundle(
    asset_bundle: AssetBundle | dict | list[dict] | None,
    measured: dict | None = None,
) -> AssetBundle:
    """Coerce `AssetBundle | dict | list[dict] | None` into a canonical `AssetBundle`."""
    cand = asset_bundle
    if cand is None and isinstance(measured, dict):
        cand = measured.get('_asset_bundle') or measured.get('extracted_assets')
    if isinstance(cand, AssetBundle):
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in cand.assets],
            suppressed_shape_ids=list(cand.suppressed_shape_ids),
            suppressed_text_ids=list(cand.suppressed_text_ids),
            discovered_dividers=[
                (d.model_copy(deep=True) if isinstance(d, NativeShapeSpec) else NativeShapeSpec.model_validate(d))
                for d in cand.discovered_dividers
            ],
        )
    if isinstance(cand, dict):
        divs = []
        for d in cand.get('discovered_dividers', []) or []:
            if isinstance(d, NativeShapeSpec):
                divs.append(d.model_copy(deep=True))
            elif isinstance(d, dict):
                divs.append(NativeShapeSpec.model_validate(d))
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in (cand.get('assets') or [])],
            suppressed_shape_ids=[str(x) for x in (cand.get('suppressed_shape_ids') or cand.get('solid_fallbacks') or [])],
            suppressed_text_ids=[str(x) for x in (cand.get('suppressed_text_ids') or cand.get('suppressed_tids') or [])],
            discovered_dividers=divs,
        )
    if isinstance(cand, list):
        return AssetBundle(assets=[_clone_asset_record(a) for a in cand if isinstance(a, dict)])
    return AssetBundle()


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
    # Background class is the one closer to the perimeter border median L*
    if abs(m1 - bg_ref_L) <= abs(m0 - bg_ref_L):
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
    window: tuple[int, int, int, int] | None = None,
) -> list[dict]:
    """Detect sibling `IoA > 0.08` collisions across shapes, texts, bars, icons, and photos."""
    bp: NativeSlideBlueprint = measured['blueprint']
    parent_of: dict[str, str] = measured.get('parent_of') or {}
    host_of: dict[str, str] = measured.get('host_of') or {}
    bundle = normalize_asset_bundle(asset_bundle, measured)
    sup_shapes = set(bundle.suppressed_shape_ids)
    sup_texts = set(bundle.suppressed_text_ids)

    active_shapes = [
        s for s in list(bp.shapes) + list(bundle.discovered_dividers)
        if s.id not in sup_shapes
    ]
    active_texts = [
        tn for tn in (measured.get('text_nodes') or [])
        if tn['id'] not in sup_texts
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
                if _is_ancestor(sa.id, sb.id, parent_of) or _is_ancestor(sb.id, sa.id, parent_of):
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
        'ghost_png_count': len(ghost_ids),
        'ghost_png_names': ghost_ids,
        'washed_out_asset_count': len(washed_ids),
        'washed_out_asset_names': washed_ids,
        'text_punch_hole_count': len(punch_ids),
        'text_punch_hole_names': punch_ids,
    }


def evaluate_regional_gate(
    src_rgb: np.ndarray,
    render_rgb: np.ndarray,
    solved_measured: dict,
    asset_bundle: AssetBundle | dict | list[dict] | None,
    anchor_pack: CVAnchorPack | None,
    ir: dict | None,
    *,
    pptx_path: str | Path | None = None,
    slide: int = 1,
    work_dir: str | Path | None = None,
) -> dict:
    """Phase 5A deterministic 0-VLM regional self-check gate."""
    h, w = src_rgb.shape[:2]
    if render_rgb.shape[:2] != (h, w):
        rnd = cv2.resize(render_rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        rnd = render_rgb

    bp: NativeSlideBlueprint = solved_measured['blueprint']
    parent_of: dict[str, str] = solved_measured.get('parent_of') or {}
    host_of: dict[str, str] = solved_measured.get('host_of') or {}
    shape_styles: dict[str, dict] = solved_measured.get('shape_styles') or {}
    masks: dict[str, np.ndarray] = solved_measured.get('masks') or {}
    pack: CVAnchorPack | None = anchor_pack or solved_measured.get('anchor_pack')
    bundle = normalize_asset_bundle(asset_bundle, solved_measured)
    wdir = Path(work_dir) if work_dir is not None else None

    src_lab = rgb_to_lab(src_rgb)
    rnd_lab = rgb_to_lab(rnd)
    de_map = delta_e_cie2000(src_lab, rnd_lab)
    abs_diff_rgb = np.abs(src_rgb.astype(np.float32) - rnd.astype(np.float32))
    mae_map = abs_diff_rgb.mean(axis=2)
    max_ch_diff = abs_diff_rgb.max(axis=2)
    global_mae = float(mae_map.mean())

    sup_shapes = set(bundle.suppressed_shape_ids)
    sup_texts = set(bundle.suppressed_text_ids)
    raw_regions: list[FailingRegion] = []
    reg_seq = 1

    def _emit_region(
        bbox: Sequence[float],
        triggers: list[str],
        object_ids: list[str],
        mae_val: float = 0.0,
        de_val: float = 0.0,
    ) -> None:
        nonlocal reg_seq
        cb = _clip_xywh(bbox, w, h)
        if mae_val <= 0.0 or de_val <= 0.0:
            ix0, iy0 = int(cb[0]), int(cb[1])
            ix1, iy1 = min(w, int(math.ceil(cb[0] + cb[2]))), min(h, int(math.ceil(cb[1] + cb[3])))
            if ix1 > ix0 and iy1 > iy0:
                if mae_val <= 0.0:
                    mae_val = float(mae_map[iy0:iy1, ix0:ix1].mean())
                if de_val <= 0.0:
                    de_val = float(np.percentile(de_map[iy0:iy1, ix0:ix1], 95))
        raw_regions.append(FailingRegion(
            region_id=f'reg-{reg_seq:03d}',
            bbox=cb,
            triggers=list(dict.fromkeys(triggers)),
            object_ids=list(dict.fromkeys(object_ids)),
            mae=round(mae_val, 3),
            de2000_p95=round(de_val, 3),
        ))
        reg_seq += 1

    # 1. Lab Otsu Contrast Polarity & Pictograph Check on Text Nodes + Build Valid Glyph Mask
    glyph_mask = np.zeros((h, w), dtype=bool)
    fg_ink_union = masks.get('fg_ink_union')
    polarity_failures = 0
    pictograph_failures = 0
    ir_nodes_by_id = {str(n.get('id', '')): n for n in ((ir or {}).get('nodes') or [])}
    photo_nodes_z = {
        a.id: int(ir_nodes_by_id[a.id].get('z', 0))
        for a in bp.visual_assets
        if a.asset_kind == 'photo' and a.id in ir_nodes_by_id
    }

    for tn in (solved_measured.get('text_nodes') or []):
        tid = str(tn['id'])
        if tid in sup_texts:
            continue
        txt = str(tn.get('text') or '')
        rnd_bb = _clip_xywh(tn['bbox'], w, h)
        src_bb = _clip_xywh(tn.get('source_text_bbox') or tn.get('orig_bbox') or tn['bbox'], w, h)

        t_trigs: list[str] = []
        if contains_pictograph(txt):
            pictograph_failures += 1
            t_trigs.append('hallucinated_pictograph')

        sx0, sy0 = int(src_bb[0]), int(src_bb[1])
        sx1, sy1 = min(w, int(math.ceil(src_bb[0] + src_bb[2]))), min(h, int(math.ceil(src_bb[1] + src_bb[3])))
        rx0, ry0 = int(rnd_bb[0]), int(rnd_bb[1])
        rx1, ry1 = min(w, int(math.ceil(rnd_bb[0] + rnd_bb[2]))), min(h, int(math.ceil(rnd_bb[1] + rnd_bb[3])))

        src_fg_m = np.zeros((max(1, sy1 - sy0), max(1, sx1 - sx0)), dtype=bool)
        rnd_fg_m = np.zeros((max(1, ry1 - ry0), max(1, rx1 - rx0)), dtype=bool)
        if sx1 - sx0 >= 6 and sy1 - sy0 >= 6 and rx1 - rx0 >= 6 and ry1 - ry0 >= 6:
            L_fg_s, L_bg_s, src_fg_m = _lab_otsu_fg_bg(src_lab[sy0:sy1, sx0:sx1])
            L_fg_r, L_bg_r, rnd_fg_m = _lab_otsu_fg_bg(rnd_lab[ry0:ry1, rx0:rx1])
            nom_L = float(rgb_to_lab(np.array(hex_to_rgb(str(tn.get('color') or '1F2937')), dtype=np.float32))[0])
            src_delta = L_fg_s - L_bg_s
            if abs(src_delta) >= 14.0:
                pol_s = 1 if src_delta > 0 else -1
                nom_delta = nom_L - L_bg_r
                rnd_delta = L_fg_r - L_bg_r
                pol_nom = 1 if nom_delta > 0 else (-1 if nom_delta < 0 else 0)
                pol_rnd = 1 if rnd_delta > 0 else (-1 if rnd_delta < 0 else 0)
                if pol_nom != pol_s or abs(nom_delta) < min(18.0, 0.50 * abs(src_delta)):
                    polarity_failures += 1
                    t_trigs.append('contrast_polarity_inversion')
                elif abs(rnd_delta) < 8.0 or pol_rnd != pol_s:
                    # Rendered box lacks visible contrasting strokes (e.g. occluded underneath photo)
                    polarity_failures += 1
                    t_trigs.append('contrast_polarity_inversion')

        # Check P10 photo z-order occlusion
        for ph_id, ph_z in photo_nodes_z.items():
            ph_spec = next((a for a in bp.visual_assets if a.id == ph_id), None)
            if ph_spec and _center_in(rnd_bb, ph_spec.bbox) and tid in ir_nodes_by_id:
                if int(ir_nodes_by_id[tid].get('z', 0)) < ph_z:
                    t_trigs.append('photo_overlay_occluded')

        if t_trigs:
            _emit_region(rnd_bb, t_trigs, [tid])
        else:
            # Valid text node -> mask its glyph stroke edges for container/tile surface MAE checks
            k5 = np.ones((5, 5), np.uint8)
            if sy1 > sy0 and sx1 > sx0 and src_fg_m.shape == (sy1 - sy0, sx1 - sx0):
                glyph_mask[sy0:sy1, sx0:sx1] |= cv2.dilate(src_fg_m.astype(np.uint8), k5) > 0
            if ry1 > ry0 and rx1 > rx0 and rnd_fg_m.shape == (ry1 - ry0, rx1 - rx0):
                glyph_mask[ry0:ry1, rx0:rx1] |= cv2.dilate(rnd_fg_m.astype(np.uint8), k5) > 0

    if fg_ink_union is not None and fg_ink_union.shape == (h, w) and pictograph_failures == 0 and polarity_failures == 0:
        glyph_mask |= cv2.dilate(fg_ink_union.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    # 2. Asset Cutout Quality, Clipped Edges (`raw_cut_edge_px > 0`), Hollowed Slots & Icon-vs-Parent Contrast
    bundle_by_id = {str(a['id']): a for a in bundle.assets if isinstance(a, dict) and 'id' in a}
    svec_nodes = {
        str(n['id'])[5:]: n
        for n in ((ir or {}).get('nodes') or [])
        if str(n.get('id', '')).startswith('svec-')
    }
    cut_edge_count = 0
    missing_asset_count = 0
    invisible_icon_count = 0
    hollowed_icon_count = 0

    for va in bp.visual_assets:
        a_rec = bundle_by_id.get(va.id)
        svec_node = svec_nodes.get(va.id)
        if a_rec is None and svec_node is None:
            if va.asset_kind in ('icon', 'logo', 'photo', 'embedded_ui'):
                missing_asset_count += 1
                _emit_region(va.bbox, ['missing_visual_asset'], [va.id])
            continue

        cur_bb = _clip_xywh(
            (a_rec.get('bbox') if a_rec and a_rec.get('bbox') else (svec_node['bbox'] if svec_node else va.bbox)),
            w,
            h,
        )
        a_trigs: list[str] = []

        # (a) Clipped border check
        raw_cut_px = int((a_rec or {}).get('raw_cut_edge_px', 0) or 0)
        if (a_rec or {}).get('border_clipped') is True:
            raw_cut_px = max(raw_cut_px, 3)
        if va.asset_kind in ('logo', 'icon') and raw_cut_px == 0:
            raw_cut_px = _check_source_cut_edge_px(src_lab, cur_bb, fg_ink_union=fg_ink_union)
        if raw_cut_px > 0:
            cut_edge_count += 1
            a_trigs.append('raw_cut_edge')

        # (b) Hollowed / tiny icon check (`P07` 11x15px scraps)
        if va.asset_kind == 'icon':
            vx0, vy0 = max(0, int(va.bbox[0])), max(0, int(va.bbox[1]))
            vx1, vy1 = min(w, int(math.ceil(va.bbox[0] + va.bbox[2]))), min(h, int(math.ceil(va.bbox[1] + va.bbox[3])))
            src_slot_std = float(src_rgb[vy0:vy1, vx0:vx1].astype(np.float32).std()) if (vx1 > vx0 and vy1 > vy0) else 0.0
            slot_area = max(1.0, float(va.bbox[2]) * float(va.bbox[3]))
            ext_area = float(cur_bb[2]) * float(cur_bb[3])
            if src_slot_std >= 14.0 and (
                ext_area < 0.28 * slot_area
                or (min(cur_bb[2], cur_bb[3]) < 15.0 and min(va.bbox[2], va.bbox[3]) >= 22.0)
            ):
                hollowed_icon_count += 1
                a_trigs.append('hollowed_or_tiny_icon')

            # (c) Icon-vs-Parent `de2000 < 10.0` invisibility (`P02`, `P07`, `P09`)
            ix0, iy0 = int(cur_bb[0]), int(cur_bb[1])
            ix1, iy1 = min(w, int(math.ceil(cur_bb[0] + cur_bb[2]))), min(h, int(math.ceil(cur_bb[1] + cur_bb[3])))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4 and src_slot_std >= 16.0:
                pid = parent_of.get(va.id) or va.parent_id
                p_hex = str((shape_styles.get(pid or '') or {}).get('fill') or '')
                if len(p_hex) == 6:
                    parent_lab = rgb_to_lab(np.array(hex_to_rgb(p_hex), dtype=np.float32))
                else:
                    rx0_p, ry0_p = max(0, ix0 - 6), max(0, iy0 - 6)
                    rx1_p, ry1_p = min(w, ix1 + 6), min(h, iy1 + 6)
                    ring_m = np.ones((ry1_p - ry0_p, rx1_p - rx0_p), dtype=bool)
                    ring_m[(iy0 - ry0_p):(iy1 - ry0_p), (ix0 - rx0_p):(ix1 - rx0_p)] = False
                    parent_lab = (
                        np.median(rnd_lab[ry0_p:ry1_p, rx0_p:rx1_p][ring_m], axis=0)
                        if ring_m.any()
                        else np.median(rnd_lab[iy0:iy1, ix0:ix1].reshape(-1, 3), axis=0)
                    )
                if svec_node is not None and len(str(svec_node.get('fill') or '')) == 6:
                    ic_lab = rgb_to_lab(np.array(hex_to_rgb(str(svec_node['fill'])), dtype=np.float32))
                    ic_de = float(delta_e_cie2000(ic_lab, parent_lab))
                else:
                    de_sub = delta_e_cie2000(rnd_lab[iy0:iy1, ix0:ix1], parent_lab)
                    ic_de = float(np.percentile(de_sub, 85)) if de_sub.size else 0.0
                if ic_de < 10.0:
                    invisible_icon_count += 1
                    a_trigs.append('icon_parent_low_contrast')

        if a_trigs:
            oid_list = [va.id] + ([f'svec-{va.id}'] if svec_node is not None else [])
            _emit_region(cur_bb, a_trigs, oid_list)

    # 3. Object Bleed Windows (`parallel_office._node_bleed_margin_px`)
    high_obj_error_count = 0
    photo_boxes = [
        _clip_xywh(bundle_by_id[a.id]['bbox'] if a.id in bundle_by_id and bundle_by_id[a.id].get('bbox') else a.bbox, w, h)
        for a in bp.visual_assets
        if a.asset_kind in ('photo', 'embedded_ui')
    ]
    photo_mask = np.zeros((h, w), dtype=bool)
    for pb in photo_boxes:
        photo_mask[int(pb[1]):min(h, int(math.ceil(pb[1] + pb[3]))), int(pb[0]):min(w, int(math.ceil(pb[0] + pb[2])))] = True

    eval_nodes = list((ir or {}).get('nodes') or [])
    if not eval_nodes:
        for s in bp.shapes:
            if s.id not in sup_shapes:
                st = shape_styles.get(s.id) or {}
                eval_nodes.append({'id': s.id, 'type': 'shape', 'bbox': s.bbox, 'line': st.get('line'), 'shadow': st.get('shadow')})
        for a in bundle.assets:
            if isinstance(a, dict) and a.get('bbox'):
                eval_nodes.append({'id': a['id'], 'type': 'image', 'bbox': a['bbox']})

    for node in eval_nodes:
        ntype = node.get('type')
        nid = str(node.get('id', ''))
        if ntype == 'text' or nid in ('bg-clean', 'source-plate'):
            continue
        nb = node.get('bbox')
        if not nb or len(nb) != 4:
            continue
        if float(nb[2]) * float(nb[3]) >= 0.78 * (w * h):
            continue
        bleed = _node_bleed_margin_px(node)
        wx0 = max(0, int(math.floor(float(nb[0]))) - bleed)
        wy0 = max(0, int(math.floor(float(nb[1]))) - bleed)
        wx1 = min(w, int(math.ceil(float(nb[0]) + float(nb[2]))) + bleed)
        wy1 = min(h, int(math.ceil(float(nb[1]) + float(nb[3]))) + bleed)
        if wx1 - wx0 < 6 or wy1 - wy0 < 6:
            continue

        valid_m = ~glyph_mask[wy0:wy1, wx0:wx1]
        if ntype == 'shape':
            # Exclude enclosed photo interiors when scoring an outer container card
            valid_m = valid_m & (~photo_mask[wy0:wy1, wx0:wx1])
        if int(valid_m.sum()) < 16:
            continue

        obj_mae = float(mae_map[wy0:wy1, wx0:wx1][valid_m].mean())
        obj_de95 = float(np.percentile(de_map[wy0:wy1, wx0:wx1][valid_m], 95))
        obj_trigs: list[str] = []
        if obj_mae > 14.0 or obj_de95 > 18.0:
            high_obj_error_count += 1
            obj_trigs.append('high_object_visual_error')

        # Check if shape overlay on photo is occluded below photo z
        if ntype == 'shape':
            for ph_id, ph_z in photo_nodes_z.items():
                ph_spec = next((a for a in bp.visual_assets if a.id == ph_id), None)
                if ph_spec and (host_of.get(nid) == ph_id or _center_in(nb, ph_spec.bbox)):
                    if float(nb[2]) * float(nb[3]) < 0.65 * (ph_spec.bbox[2] * ph_spec.bbox[3]) and int(node.get('z', 0)) < ph_z:
                        obj_trigs.append('photo_overlay_occluded')

        if obj_trigs:
            _emit_region([wx0, wy0, wx1 - wx0, wy1 - wy0], obj_trigs, [nid], mae_val=obj_mae, de_val=obj_de95)

    # 4. Overlapping 240x180 (60px stride) Tile Grid
    tw_tile, th_tile, stride = min(240, w), min(180, h), 60
    xs = sorted(set(list(range(0, max(1, w - tw_tile + 1), stride)) + [max(0, w - tw_tile)]))
    ys = sorted(set(list(range(0, max(1, h - th_tile + 1), stride)) + [max(0, h - th_tile)]))
    tile_failures = 0
    all_obj_boxes = [(str(n.get('id', '')), n.get('bbox')) for n in eval_nodes if n.get('bbox')]

    for ty in ys:
        for tx in xs:
            tx1, ty1 = min(w, tx + tw_tile), min(h, ty + th_tile)
            valid_t = ~glyph_mask[ty:ty1, tx:tx1]
            if int(valid_t.sum()) < 64:
                continue
            t_mae = float(mae_map[ty:ty1, tx:tx1][valid_t].mean())
            t_de95 = float(np.percentile(de_map[ty:ty1, tx:tx1][valid_t], 95))
            severe_frac = float((max_ch_diff[ty:ty1, tx:tx1][valid_t] > 32.0).mean())
            if t_mae > 14.0 or (t_de95 > 18.0 and severe_frac >= 0.025):
                tile_failures += 1
                t_box = [float(tx), float(ty), float(tx1 - tx), float(ty1 - ty)]
                ov_ids = [oid for oid, ob in all_obj_boxes if oid and _inter_area(t_box, ob) > 0.0]
                _emit_region(t_box, ['high_tile_visual_error'], ov_ids, mae_val=t_mae, de_val=t_de95)

    # 5. Sibling `IoA > 0.08` Overlaps
    sibling_overlaps = compute_sibling_overlaps(solved_measured, bundle)
    for ov in sibling_overlaps:
        _emit_region(ov['bbox'], [ov['kind']], ov['ids'])

    # 6. Unmatched Non-Intrinsic OCR Lines
    unmatched_ocr_ids: list[str] = []
    if pack is not None and pack.ocr_lines:
        ui_and_logo_boxes = [
            a.bbox for a in bp.visual_assets
            if a.asset_kind in ('embedded_ui', 'logo')
        ]
        if pack.theme.master_logo_bbox:
            ui_and_logo_boxes.append(pack.theme.master_logo_bbox)
        native_texts = [
            (str(tn['id']), tn['bbox'], _norm_text(str(tn.get('text') or '')))
            for tn in (solved_measured.get('text_nodes') or [])
            if str(tn['id']) not in sup_texts and _norm_text(str(tn.get('text') or ''))
        ]
        claimed_oids = {
            str(oid)
            for tb in bp.text_blocks
            if str(tb.id) not in sup_texts
            for oid in (tb.ocr_ids or [])
        }
        for ln in pack.ocr_lines:
            if ln.intrinsic_hint or ln.suspect_icon_ocr or ln.score < 0.72:
                continue
            ref = _norm_text(ln.text)
            if not ref:
                continue
            lbb = ln.clean_bbox
            if any(_inter_area(lbb, ub) >= 0.55 * max(1.0, lbb[2] * lbb[3]) for ub in ui_and_logo_boxes):
                continue
            ref_core = ref.strip('•·●▪◆▶➤|丨｜')
            is_short_core = (2 <= len(ref_core) <= 6) and any(c.isalnum() for c in ref_core)
            matched_any = False
            for _, nbb, ntxt in native_texts:
                if _inter_area(lbb, nbb) <= 0.15 * max(1.0, lbb[2] * lbb[3]):
                    continue
                if is_short_core:
                    if ref_core in ntxt:
                        matched_any = True
                        break
                else:
                    ratio = sum(b.size for b in SequenceMatcher(None, ref, ntxt, autojunk=False).get_matching_blocks()) / max(1, len(ref))
                    if ratio >= 0.50:
                        matched_any = True
                        break
            if not matched_any:
                unmatched_ocr_ids.append(ln.id)
                _emit_region(lbb, ['unmatched_ocr'], [ln.id])

    # 7. `exploded_view` & Sliver Checks (`inspect_pptx` + IR/PNG direct check)
    ev_info = _inspect_ir_and_assets_exploded_view(ir, bp, bundle, wdir)
    ev_info.setdefault('occluded_text_count', 0)
    ev_info.setdefault('occluded_text_names', [])
    if pptx_path is not None and Path(pptx_path).is_file():
        try:
            pptx_sc = inspect_pptx(pptx_path, (w, h), slide=slide)
            pev = pptx_sc.get('exploded_view') or {}
            ev_info['nogrp_lock_count'] = max(ev_info['nogrp_lock_count'], int(pev.get('nogrp_lock_count', 0)))
            ev_info['ghost_png_count'] = max(ev_info['ghost_png_count'], int(pev.get('ghost_png_count', 0)))
            ev_info['washed_out_asset_count'] = max(ev_info['washed_out_asset_count'], int(pev.get('washed_out_asset_count', 0)))
            ev_info['text_punch_hole_count'] = max(ev_info['text_punch_hole_count'], int(pev.get('text_punch_hole_count', 0)))
            ev_info['occluded_text_count'] = max(ev_info['occluded_text_count'], int(pev.get('occluded_text_count', 0)))
            for gnm in pev.get('ghost_png_names') or []:
                if gnm not in ev_info['ghost_png_names']:
                    ev_info['ghost_png_names'].append(gnm)
            for pnm in pev.get('text_punch_hole_names') or []:
                if pnm not in ev_info['text_punch_hole_names']:
                    ev_info['text_punch_hole_names'].append(pnm)
            for onm in pev.get('occluded_text_names') or []:
                if onm not in ev_info['occluded_text_names']:
                    ev_info['occluded_text_names'].append(onm)
        except Exception:
            pass

    for onm in ev_info['occluded_text_names']:
        n_o = ir_nodes_by_id.get(onm)
        _emit_region((n_o or {}).get('bbox') or [0, 0, 120, 48], ['exploded_view_occluded_text'], [onm])

    for gid in ev_info['ghost_png_names']:
        n_g = ir_nodes_by_id.get(gid) or bundle_by_id.get(gid)
        _emit_region((n_g or {}).get('bbox') or [0, 0, 64, 64], ['exploded_view_ghost_png'], [gid])
    for sid in ev_info['sliver_ids']:
        n_s = ir_nodes_by_id.get(sid) or bundle_by_id.get(sid)
        _emit_region((n_s or {}).get('bbox') or [0, 0, 32, 32], ['exploded_view_sliver'], [sid])
    for pid_h in ev_info['text_punch_hole_names']:
        n_p = ir_nodes_by_id.get(pid_h) or bundle_by_id.get(pid_h)
        _emit_region((n_p or {}).get('bbox') or [0, 0, 64, 64], ['exploded_view_text_punch_hole'], [pid_h])
    if ev_info['nogrp_lock_count'] > 0:
        _emit_region([0, 0, min(w, 320), min(h, 240)], ['exploded_view_nogrp_lock'], [])

    # Consolidate heavily overlapping `raw_regions` (`IoU >= 0.55` or identical object_ids)
    merged_regions: list[FailingRegion] = []
    for reg in raw_regions:
        placed = False
        for m in merged_regions:
            same_single_obj = bool(reg.object_ids and reg.object_ids == m.object_ids and 'high_tile_visual_error' not in reg.triggers)
            if same_single_obj or _iou(reg.bbox, m.bbox) >= 0.55:
                ux0 = min(m.bbox[0], reg.bbox[0])
                uy0 = min(m.bbox[1], reg.bbox[1])
                ux1 = max(m.bbox[0] + m.bbox[2], reg.bbox[0] + reg.bbox[2])
                uy1 = max(m.bbox[1] + m.bbox[3], reg.bbox[1] + reg.bbox[3])
                m.bbox = _clip_xywh([ux0, uy0, ux1 - ux0, uy1 - uy0], w, h)
                m.triggers = list(dict.fromkeys([*m.triggers, *reg.triggers]))
                m.object_ids = list(dict.fromkeys([*m.object_ids, *reg.object_ids]))
                m.mae = round(max(m.mae, reg.mae), 3)
                m.de2000_p95 = round(max(m.de2000_p95, reg.de2000_p95), 3)
                placed = True
                break
        if not placed:
            merged_regions.append(reg.model_copy(deep=True))

    merged_regions.sort(key=lambda r: (-r.mae, -r.de2000_p95, r.bbox[1], r.bbox[0]))
    for idx_r, r in enumerate(merged_regions, 1):
        r.region_id = f'reg-{idx_r:03d}'

    checks = {
        'global_mae': round(global_mae, 3),
        'high_object_error_count': high_obj_error_count,
        'high_tile_error_count': tile_failures,
        'contrast_polarity_failures': polarity_failures,
        'hallucinated_pictograph_count': pictograph_failures,
        'raw_cut_edge_count': cut_edge_count,
        'missing_asset_count': missing_asset_count,
        'invisible_icon_count': invisible_icon_count,
        'hollowed_icon_count': hollowed_icon_count,
        'sibling_overlap_count': len(sibling_overlaps),
        'unmatched_ocr_count': len(unmatched_ocr_ids),
        'unmatched_ocr_ids': unmatched_ocr_ids,
        'exploded_view': ev_info,
    }
    return {
        'verdict': 'PASS' if not merged_regions else 'REVISE',
        'failing_regions': merged_regions,
        'global_mae': round(global_mae, 3),
        'checks': checks,
    }


def composite_local_preview(
    bg_rgb: np.ndarray,
    measured: dict,
    asset_bundle: AssetBundle | None,
    work_dir: Path | None,
    window: tuple[int, int, int, int],
) -> np.ndarray:
    """Fast `<50ms` Tier-1 local region compositor pre-filter (bg + shapes + RGBA assets + glyph bars)."""
    wx0, wy0, wx1, wy1 = window
    cw, ch = max(1, wx1 - wx0), max(1, wy1 - wy0)
    canvas = Image.fromarray(bg_rgb[wy0:wy1, wx0:wx1]).convert('RGBA')
    bp: NativeSlideBlueprint = measured['blueprint']
    styles: dict[str, dict] = measured.get('shape_styles') or {}
    bundle = normalize_asset_bundle(asset_bundle, measured)
    sup_s = set(bundle.suppressed_shape_ids)
    sup_t = set(bundle.suppressed_text_ids)

    for s in list(bp.shapes) + list(bundle.discovered_dividers):
        if s.id in sup_s or _inter_area(s.bbox, [wx0, wy0, cw, ch]) <= 0.0:
            continue
        st = styles.get(s.id) or {}
        fhex = str(st.get('fill') or s.fill_color or 'FFFFFF')
        if fhex == 'none':
            continue
        op = int(round(255.0 * float(st.get('fill_opacity', s.fill_opacity if s.fill_opacity is not None else 1.0))))
        rgb = hex_to_rgb(fhex)
        ov = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        rx0, ry0 = s.bbox[0] - wx0, s.bbox[1] - wy0
        rx1, ry1 = rx0 + s.bbox[2], ry0 + s.bbox[3]
        if s.geometry == 'ellipse':
            dr.ellipse([rx0, ry0, rx1, ry1], fill=(*rgb, op))
        elif s.geometry == 'roundRect':
            rad = int(round(float(st.get('corner_radius_px') or s.corner_radius_px or 8.0)))
            dr.rounded_rectangle([rx0, ry0, rx1, ry1], radius=max(1, rad), fill=(*rgb, op))
        else:
            dr.rectangle([rx0, ry0, rx1, ry1], fill=(*rgb, op))
        canvas = Image.alpha_composite(canvas, ov)

    if work_dir is not None:
        for a in bundle.assets:
            if not isinstance(a, dict) or a.get('asset_kind') == 'vector_icon' or not a.get('bbox') or not a.get('path'):
                continue
            abb = a['bbox']
            if _inter_area(abb, [wx0, wy0, cw, ch]) <= 0.0:
                continue
            fp = work_dir / str(a['path'])
            if not fp.is_file():
                continue
            try:
                with Image.open(fp) as im:
                    aw_t = max(1, int(round(float(abb[2]))))
                    ah_t = max(1, int(round(float(abb[3]))))
                    rgba_p = im.convert('RGBA').resize((aw_t, ah_t), Image.Resampling.BILINEAR)
                ov = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
                ov.paste(rgba_p, (int(round(float(abb[0]) - wx0)), int(round(float(abb[1]) - wy0))), rgba_p)
                canvas = Image.alpha_composite(canvas, ov)
            except Exception:
                continue

    for tn in (measured.get('text_nodes') or []):
        if tn['id'] in sup_t:
            continue
        # Lightweight proxy leaves text glyphs transparent so shape/asset backdrop error dominates
        _ = tn
    return np.asarray(canvas.convert('RGB'))


def _unpack_state(state: dict) -> tuple[dict, AssetBundle, dict | None, dict | None, Path | None]:
    measured = state['measured'] if 'measured' in state and isinstance(state['measured'], dict) else state
    bundle = normalize_asset_bundle(state.get('asset_bundle') or state.get('extracted_assets'), measured)
    bg_result = state.get('bg_result')
    ir = state.get('ir')
    wdir = Path(state['work_dir']) if state.get('work_dir') is not None else None
    return measured, bundle, bg_result, ir, wdir


def _collect_object_inventory(measured: dict, bundle: AssetBundle) -> dict[str, dict]:
    bp: NativeSlideBlueprint = measured['blueprint']
    styles: dict[str, dict] = measured.get('shape_styles') or {}
    sup_s = set(bundle.suppressed_shape_ids)
    sup_t = set(bundle.suppressed_text_ids)
    inv: dict[str, dict] = {}

    for s in bp.shapes:
        st = styles.get(s.id) or {}
        inv[s.id] = {
            'kind': 'shape',
            'bbox': list(s.bbox),
            'suppressed': s.id in sup_s,
            'sig': (
                s.role,
                s.geometry,
                tuple(round(float(x), 1) for x in s.bbox),
                st.get('fill'),
                round(float(st.get('fill_opacity', 1.0)), 3) if st.get('fill_opacity') is not None else 1.0,
                json.dumps(st.get('fill_gradient'), sort_keys=True) if st.get('fill_gradient') else '',
                json.dumps(st.get('line'), sort_keys=True) if st.get('line') else '',
                st.get('corner_radius_px'),
                st.get('adj_px'),
                s.id in sup_s,
            ),
            'node_hint': {'line': st.get('line'), 'shadow': st.get('shadow')},
        }
    for d in bundle.discovered_dividers:
        inv[d.id] = {
            'kind': 'divider',
            'bbox': list(d.bbox),
            'suppressed': d.id in sup_s,
            'sig': ('divider', tuple(round(float(x), 1) for x in d.bbox), d.stroke_color),
            'node_hint': {},
        }
    for tn in (measured.get('text_nodes') or []):
        tid = str(tn['id'])
        inv[tid] = {
            'kind': 'text',
            'bbox': list(tn['bbox']),
            'suppressed': tid in sup_t,
            'text': str(tn.get('text') or ''),
            'override_reason': tn.get('text_override_reason'),
            'sig': (
                tuple(round(float(x), 1) for x in tn['bbox']),
                str(tn.get('text') or ''),
                str(tn.get('color') or ''),
                round(float((tn.get('font') or {}).get('size_pt', 14.0)), 1),
                tn.get('align'),
                bool(tn.get('bold', False)),
                tid in sup_t,
            ),
            'node_hint': {},
        }
    bundle_by_id = {str(a['id']): a for a in bundle.assets if isinstance(a, dict) and 'id' in a}
    for va in bp.visual_assets:
        a_rec = bundle_by_id.get(va.id)
        bb = list(a_rec['bbox']) if a_rec and a_rec.get('bbox') else list(va.bbox)
        inv[va.id] = {
            'kind': 'asset',
            'bbox': bb,
            'suppressed': a_rec is None,
            'sig': (
                va.asset_kind,
                tuple(round(float(x), 1) for x in bb),
                (a_rec or {}).get('sha256'),
                (a_rec or {}).get('asset_kind'),
                a_rec is None,
            ),
            'node_hint': {},
        }
    for aid, a_rec in bundle_by_id.items():
        if aid not in inv and a_rec.get('bbox'):
            inv[aid] = {
                'kind': 'asset',
                'bbox': list(a_rec['bbox']),
                'suppressed': False,
                'sig': (
                    a_rec.get('asset_kind'),
                    tuple(round(float(x), 1) for x in a_rec['bbox']),
                    a_rec.get('sha256'),
                ),
                'node_hint': {},
            }
    return inv


import json  # noqa: E402


def build_disjoint_patch_groups(
    pass1_state: dict,
    pass2_state: dict,
    image_size: tuple[int, int],
    patch: CropRefinementPatch | RefinementPatch | None = None,
) -> list[dict]:
    """Partition all modified, added, or dropped objects into spatially disjoint `PatchGroup` windows `W_k`."""
    w, h = int(image_size[0]), int(image_size[1])
    m1, b1, _, _, _ = _unpack_state(pass1_state)
    m2, b2, _, _, _ = _unpack_state(pass2_state)

    inv1 = _collect_object_inventory(m1, b1)
    inv2 = _collect_object_inventory(m2, b2)

    explicit_ids: set[str] = set()
    text_fix_ids: set[str] = set()
    if patch is not None:
        explicit_ids.update(sp.id for sp in (patch.shape_patches or []))
        explicit_ids.update(tp.id for tp in (patch.text_patches or []))
        explicit_ids.update(s.id for s in (patch.added_shapes or []))
        explicit_ids.update(t.id for t in (patch.added_texts or []))
        explicit_ids.update(patch.dropped_ids or [])
        if isinstance(patch, CropRefinementPatch):
            explicit_ids.update(ap.id for ap in (patch.asset_patches or []))
            explicit_ids.update(aa.id for aa in (patch.added_assets or []))
        for tp in (patch.text_patches or []):
            if tp.text:
                text_fix_ids.add(tp.id)
        for at in (patch.added_texts or []):
            if at.explicit_text or at.ocr_ids:
                text_fix_ids.add(at.id)

    src_bbs_1 = m1.get('source_bboxes') or {}
    src_bbs_2 = m2.get('source_bboxes') or {}

    changed_items: list[tuple[str, tuple[int, int, int, int], bool]] = []
    for oid in sorted(set(inv1) | set(inv2)):
        r1 = inv1.get(oid)
        r2 = inv2.get(oid)
        if r1 is not None and r2 is not None and r1['sig'] == r2['sig'] and oid not in explicit_ids:
            continue
        boxes: list[list[float]] = []
        hint = {}
        if r1 is not None and r1.get('bbox'):
            boxes.append(r1['bbox'])
            hint = r1.get('node_hint') or hint
        if r2 is not None and r2.get('bbox'):
            boxes.append(r2['bbox'])
            hint = r2.get('node_hint') or hint
        if oid in src_bbs_1:
            boxes.append(list(src_bbs_1[oid]))
        if oid in src_bbs_2:
            boxes.append(list(src_bbs_2[oid]))
        if not boxes:
            continue
        pad = min(24, max(12, _node_bleed_margin_px(hint) + 8))
        wx0 = max(0, min(int(math.floor(b[0])) - pad for b in boxes))
        wy0 = max(0, min(int(math.floor(b[1])) - pad for b in boxes))
        wx1 = min(w, max(int(math.ceil(b[0] + b[2])) + pad for b in boxes))
        wy1 = min(h, max(int(math.ceil(b[1] + b[3])) + pad for b in boxes))
        if wx1 <= wx0 or wy1 <= wy0:
            continue

        is_tfix = oid in text_fix_ids
        if not is_tfix and r2 is not None and r2['kind'] == 'text':
            if r1 is None or _norm_text(r1.get('text', '')) != _norm_text(r2.get('text', '')):
                if not contains_pictograph(r2.get('text', '')):
                    is_tfix = True
        changed_items.append((oid, (wx0, wy0, wx1, wy1), is_tfix))

    if not changed_items:
        return []

    # Connected-component union of intersecting windows -> pairwise disjoint `W_k`!
    n = len(changed_items)
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    # Iteratively merge until all group bounding boxes are pairwise disjoint
    merged_any = True
    group_wins = [item[1] for item in changed_items]
    while merged_any:
        merged_any = False
        roots: dict[int, tuple[int, int, int, int]] = {}
        for idx in range(n):
            r = _find(idx)
            win = group_wins[idx]
            if r not in roots:
                roots[r] = win
            else:
                ow = roots[r]
                roots[r] = (min(ow[0], win[0]), min(ow[1], win[1]), max(ow[2], win[2]), max(ow[3], win[3]))
        r_keys = sorted(roots.keys())
        for a_i in range(len(r_keys)):
            for b_i in range(a_i + 1, len(r_keys)):
                ra, rb = r_keys[a_i], r_keys[b_i]
                if not _windows_disjoint(roots[ra], roots[rb]):
                    _union(ra, rb)
                    merged_any = True
        for idx in range(n):
            group_wins[idx] = roots[_find(idx)]

    grouped: dict[int, dict] = {}
    for idx, (oid, _, is_tfix) in enumerate(changed_items):
        r = _find(idx)
        entry = grouped.setdefault(r, {
            'window': group_wins[idx],
            'object_ids': [],
            'has_verified_text_fix': False,
        })
        entry['object_ids'].append(oid)
        if is_tfix:
            entry['has_verified_text_fix'] = True

    out_groups: list[dict] = []
    for seq, (_, g) in enumerate(sorted(grouped.items(), key=lambda kv: (kv[1]['window'][1], kv[1]['window'][0])), 1):
        wx0, wy0, wx1, wy1 = g['window']
        out_groups.append({
            'group_id': f'pg-{seq:02d}',
            'window': (int(wx0), int(wy0), int(wx1), int(wy1)),
            'bbox': [float(wx0), float(wy0), float(wx1 - wx0), float(wy1 - wy0)],
            'object_ids': g['object_ids'],
            'has_verified_text_fix': bool(g['has_verified_text_fix']),
        })
    return out_groups


def _merge_accepted_groups_into_state(
    pass1_state: dict,
    pass2_state: dict,
    accepted_ids: set[str],
    accepted_windows: list[tuple[int, int, int, int]],
) -> dict:
    """Atomically merge ONLY `accepted_ids` from `pass2_state` onto immutable `pass1_state`,
    reverting all rejected groups cleanly to `pass1_state`."""
    m1_orig, b1_orig, bg1, _, wdir = _unpack_state(pass1_state)
    m2_orig, b2_orig, bg2, _, wdir2 = _unpack_state(pass2_state)
    eff_wdir = wdir2 or wdir

    m_merged = clone_measured_state(m1_orig)
    bp1: NativeSlideBlueprint = m_merged['blueprint']
    bp2: NativeSlideBlueprint = m2_orig['blueprint']

    # 1. Merge shapes (`blueprint.shapes` + `shape_styles` + `parent_of` + `host_of`)
    s2_by_id = {s.id: s for s in bp2.shapes}
    new_shapes = []
    seen_sids: set[str] = set()
    for s1 in bp1.shapes:
        if s1.id in accepted_ids:
            if s1.id in s2_by_id:
                new_shapes.append(s2_by_id[s1.id].model_copy(deep=True))
                seen_sids.add(s1.id)
                if s1.id in (m2_orig.get('shape_styles') or {}):
                    m_merged.setdefault('shape_styles', {})[s1.id] = copy.deepcopy(m2_orig['shape_styles'][s1.id])
            else:
                # Dropped in accepted group
                m_merged.get('shape_styles', {}).pop(s1.id, None)
                m_merged.get('parent_of', {}).pop(s1.id, None)
                if 'host_of' in m_merged:
                    m_merged['host_of'].pop(s1.id, None)
        else:
            new_shapes.append(s1.model_copy(deep=True))
            seen_sids.add(s1.id)

    for s2 in bp2.shapes:
        if s2.id in accepted_ids and s2.id not in seen_sids:
            new_shapes.append(s2.model_copy(deep=True))
            seen_sids.add(s2.id)
            if s2.id in (m2_orig.get('shape_styles') or {}):
                m_merged.setdefault('shape_styles', {})[s2.id] = copy.deepcopy(m2_orig['shape_styles'][s2.id])
    bp1.shapes = new_shapes

    # 2. Merge text_blocks & text_nodes
    tb2_by_id = {t.id: t for t in bp2.text_blocks}
    new_tbs = []
    seen_tids: set[str] = set()
    for t1 in bp1.text_blocks:
        if t1.id in accepted_ids:
            if t1.id in tb2_by_id:
                new_tbs.append(tb2_by_id[t1.id].model_copy(deep=True))
                seen_tids.add(t1.id)
            else:
                m_merged.get('parent_of', {}).pop(t1.id, None)
        else:
            new_tbs.append(t1.model_copy(deep=True))
            seen_tids.add(t1.id)
    for t2 in bp2.text_blocks:
        if t2.id in accepted_ids and t2.id not in seen_tids:
            new_tbs.append(t2.model_copy(deep=True))
            seen_tids.add(t2.id)
    bp1.text_blocks = new_tbs

    tn2_by_id = {str(t['id']): t for t in (m2_orig.get('text_nodes') or [])}
    new_tns: list[dict] = []
    seen_tn_ids: set[str] = set()
    for tn1 in (m_merged.get('text_nodes') or []):
        tid = str(tn1['id'])
        if tid in accepted_ids:
            if tid in tn2_by_id:
                new_tns.append(copy.deepcopy(tn2_by_id[tid]))
                seen_tn_ids.add(tid)
        else:
            new_tns.append(copy.deepcopy(tn1))
            seen_tn_ids.add(tid)
    for tn2 in (m2_orig.get('text_nodes') or []):
        tid = str(tn2['id'])
        if tid in accepted_ids and tid not in seen_tn_ids:
            new_tns.append(copy.deepcopy(tn2))
            seen_tn_ids.add(tid)
    m_merged['text_nodes'] = new_tns

    # 3. Merge visual_assets & AssetBundle (keeping Pass-1 asset paths for rejected groups!)
    va2_by_id = {a.id: a for a in bp2.visual_assets}
    new_vas = []
    seen_vids: set[str] = set()
    for v1 in bp1.visual_assets:
        if v1.id in accepted_ids:
            if v1.id in va2_by_id:
                new_vas.append(va2_by_id[v1.id].model_copy(deep=True))
                seen_vids.add(v1.id)
        else:
            new_vas.append(v1.model_copy(deep=True))
            seen_vids.add(v1.id)
    for v2 in bp2.visual_assets:
        if v2.id in accepted_ids and v2.id not in seen_vids:
            new_vas.append(v2.model_copy(deep=True))
            seen_vids.add(v2.id)
    bp1.visual_assets = new_vas

    a2_by_id = {str(a['id']): a for a in b2_orig.assets if isinstance(a, dict) and 'id' in a}
    merged_assets: list[dict] = []
    seen_aids: set[str] = set()
    for a1 in b1_orig.assets:
        aid = str(a1['id'])
        if aid in accepted_ids:
            if aid in a2_by_id:
                merged_assets.append(_clone_asset_record(a2_by_id[aid]))
                seen_aids.add(aid)
        else:
            merged_assets.append(_clone_asset_record(a1))
            seen_aids.add(aid)
    for a2 in b2_orig.assets:
        aid = str(a2['id'])
        if aid in accepted_ids and aid not in seen_aids:
            merged_assets.append(_clone_asset_record(a2))
            seen_aids.add(aid)

    sup_s_merged = [
        sid for sid in b1_orig.suppressed_shape_ids if sid not in accepted_ids
    ] + [
        sid for sid in b2_orig.suppressed_shape_ids if sid in accepted_ids
    ]
    sup_t_merged = [
        tid for tid in b1_orig.suppressed_text_ids if tid not in accepted_ids
    ] + [
        tid for tid in b2_orig.suppressed_text_ids if tid in accepted_ids
    ]
    divs_merged = [
        d.model_copy(deep=True) for d in b1_orig.discovered_dividers if d.id not in accepted_ids
    ] + [
        d.model_copy(deep=True) for d in b2_orig.discovered_dividers if d.id in accepted_ids
    ]

    # Update parent_of & host_of for accepted objects
    active_all_ids = seen_sids | seen_tids | seen_vids | {d.id for d in divs_merged}
    p2_map = m2_orig.get('parent_of') or {}
    h2_map = m2_orig.get('host_of') or {}
    for oid in accepted_ids:
        if oid in active_all_ids:
            if oid in p2_map and p2_map[oid] in (seen_sids | seen_vids):
                m_merged.setdefault('parent_of', {})[oid] = p2_map[oid]
            else:
                m_merged.get('parent_of', {}).pop(oid, None)
            if 'host_of' in m2_orig:
                if oid in h2_map and h2_map[oid] in (seen_sids | seen_vids):
                    m_merged.setdefault('host_of', {})[oid] = h2_map[oid]
                else:
                    m_merged.get('host_of', {}).pop(oid, None)

    merged_bundle = AssetBundle(
        assets=merged_assets,
        suppressed_shape_ids=list(dict.fromkeys(sup_s_merged)),
        suppressed_text_ids=list(dict.fromkeys(sup_t_merged)),
        discovered_dividers=divs_merged,
    )
    m_merged['_asset_bundle'] = merged_bundle
    m_merged['extracted_assets'] = merged_assets

    # 4. Regionally blend `bg-clean.png` when both pass1 and pass2 have cleanplate PNGs
    merged_bg = copy.deepcopy(bg1) if bg1 is not None else copy.deepcopy(bg2)
    if (
        eff_wdir is not None
        and bg1 is not None
        and bg2 is not None
        and bg1.get('asset_path')
        and bg2.get('asset_path')
        and bg1.get('sha256') != bg2.get('sha256')
        and accepted_windows
    ):
        p1_bg_file = eff_wdir / str(bg1['asset_path'])
        p2_bg_file = eff_wdir / str(bg2['asset_path'])
        if p1_bg_file.is_file() and p2_bg_file.is_file():
            arr1 = np.asarray(Image.open(p1_bg_file).convert('RGB')).copy()
            arr2 = np.asarray(Image.open(p2_bg_file).convert('RGB'))
            if arr1.shape == arr2.shape:
                for wx0, wy0, wx1, wy1 in accepted_windows:
                    arr1[wy0:wy1, wx0:wx1] = arr2[wy0:wy1, wx0:wx1]
                hybrid_rel = 'pass2_cand/bg-clean-merged.png'
                hybrid_file = eff_wdir / hybrid_rel
                hybrid_file.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr1).save(hybrid_file)
                from ..materialize import digest
                merged_bg = {
                    **bg2,
                    'asset_path': hybrid_rel,
                    'sha256': digest(hybrid_file),
                }

    return {
        'measured': m_merged,
        'asset_bundle': merged_bundle,
        'extracted_assets': merged_assets,
        'bg_result': merged_bg,
        'work_dir': eff_wdir,
    }


def verify_and_merge_patch_groups(
    src_rgb: np.ndarray,
    pass1_render_rgb: np.ndarray,
    pass2_render_rgb: np.ndarray,
    pass1_state: dict,
    pass2_state: dict,
    patch_groups: list[dict] | CropRefinementPatch | RefinementPatch | None = None,
    *,
    pass2_pptx_path: str | Path | None = None,
    slide: int = 1,
) -> dict:
    """Phase 5C disjoint `PatchGroup` verification & atomic rollback to immutable `pass1_state`."""
    h, w = src_rgb.shape[:2]
    r1 = cv2.resize(pass1_render_rgb, (w, h), interpolation=cv2.INTER_AREA) if pass1_render_rgb.shape[:2] != (h, w) else pass1_render_rgb
    r2 = cv2.resize(pass2_render_rgb, (w, h), interpolation=cv2.INTER_AREA) if pass2_render_rgb.shape[:2] != (h, w) else pass2_render_rgb

    m1, b1, bg1, ir1, wdir1 = _unpack_state(pass1_state)
    m2, b2, bg2, ir2, wdir2 = _unpack_state(pass2_state)

    patch_hint: CropRefinementPatch | RefinementPatch | None = None
    if isinstance(patch_groups, (CropRefinementPatch, RefinementPatch)):
        patch_hint = patch_groups
        groups = build_disjoint_patch_groups(pass1_state, pass2_state, (w, h), patch=patch_hint)
    elif isinstance(patch_groups, list):
        groups = copy.deepcopy(patch_groups)
    else:
        patch_hint = pass2_state.get('patch') if isinstance(pass2_state, dict) else None
        groups = build_disjoint_patch_groups(pass1_state, pass2_state, (w, h), patch=patch_hint)

    if not groups:
        return {
            'accepted_groups': [],
            'rejected_groups': [],
            'all_accepted': False,
            'any_accepted': False,
            'any_rejected': False,
            'merged_state': {
                'measured': clone_measured_state(m1),
                'asset_bundle': b1,
                'extracted_assets': [_clone_asset_record(a) for a in b1.assets],
                'bg_result': copy.deepcopy(bg1),
                'work_dir': wdir1,
            },
            'patch_groups': [],
        }

    # Evaluate exploded_view violations on pass2 candidate
    ev2 = _inspect_ir_and_assets_exploded_view(ir2, m2['blueprint'], b2, wdir2 or wdir1)
    ev2.setdefault('occluded_text_count', 0)
    ev2.setdefault('occluded_text_names', [])
    if pass2_pptx_path is not None and Path(pass2_pptx_path).is_file():
        try:
            sc2 = inspect_pptx(pass2_pptx_path, (w, h), slide=slide)
            pev2 = sc2.get('exploded_view') or {}
            ev2['nogrp_lock_count'] = max(ev2['nogrp_lock_count'], int(pev2.get('nogrp_lock_count', 0)))
            ev2['ghost_png_count'] = max(ev2['ghost_png_count'], int(pev2.get('ghost_png_count', 0)))
            ev2['text_punch_hole_count'] = max(ev2['text_punch_hole_count'], int(pev2.get('text_punch_hole_count', 0)))
            ev2['occluded_text_count'] = max(ev2['occluded_text_count'], int(pev2.get('occluded_text_count', 0)))
            for gnm in pev2.get('ghost_png_names') or []:
                if gnm not in ev2['ghost_png_names']:
                    ev2['ghost_png_names'].append(gnm)
            for pnm in pev2.get('text_punch_hole_names') or []:
                if pnm not in ev2['text_punch_hole_names']:
                    ev2['text_punch_hole_names'].append(pnm)
            for onm in pev2.get('occluded_text_names') or []:
                if onm not in ev2['occluded_text_names']:
                    ev2['occluded_text_names'].append(onm)
        except Exception:
            pass

    src_lab = rgb_to_lab(src_rgb)
    r1_lab = rgb_to_lab(r1)
    r2_lab = rgb_to_lab(r2)
    tn1_by_id = {str(t['id']): t for t in (m1.get('text_nodes') or [])}
    tn2_by_id = {str(t['id']): t for t in (m2.get('text_nodes') or [])}
    sh1_by_id = {s.id: s for s in m1['blueprint'].shapes}
    sh2_by_id = {s.id: s for s in m2['blueprint'].shapes}
    parent_of1 = m1.get('parent_of') or {}
    parent_of2 = m2.get('parent_of') or {}
    styles1 = m1.get('shape_styles') or {}
    styles2 = m2.get('shape_styles') or {}
    live_recs_1 = list(b1.assets) + [
        {'id': n['id'], 'bbox': n['bbox']}
        for n in ((ir1 or {}).get('nodes') or [])
        if str(n.get('id', '')).startswith('svec-')
    ]
    live_recs_2 = list(b2.assets) + [
        {'id': n['id'], 'bbox': n['bbox']}
        for n in ((ir2 or {}).get('nodes') or [])
        if str(n.get('id', '')).startswith('svec-')
    ]
    evaluated: list[dict] = []
    accepted_groups: list[dict] = []
    rejected_groups: list[dict] = []
    accepted_obj_ids: set[str] = set()
    accepted_wins: list[tuple[int, int, int, int]] = []

    for g in groups:
        if 'window' in g and len(g['window']) == 4:
            wx0, wy0, wx1, wy1 = [int(v) for v in g['window']]
        else:
            gb = g['bbox']
            wx0, wy0 = max(0, int(math.floor(float(gb[0])))), max(0, int(math.floor(float(gb[1]))))
            wx1, wy1 = min(w, int(math.ceil(float(gb[0]) + float(gb[2])))), min(h, int(math.ceil(float(gb[1]) + float(gb[3]))))
        win = (max(0, wx0), max(0, wy0), min(w, max(wx0 + 1, wx1)), min(h, max(wy0 + 1, wy1)))
        oids = [str(x) for x in (g.get('object_ids') or [])]
        oids_set = set(oids)

        mae_before = float(np.abs(src_rgb[win[1]:win[3], win[0]:win[2]].astype(np.float32) - r1[win[1]:win[3], win[0]:win[2]].astype(np.float32)).mean())
        mae_after = float(np.abs(src_rgb[win[1]:win[3], win[0]:win[2]].astype(np.float32) - r2[win[1]:win[3], win[0]:win[2]].astype(np.float32)).mean())

        ov_before_list = compute_sibling_overlaps(m1, b1, window=win)
        ov_after_list = compute_sibling_overlaps(m2, b2, window=win)
        overlap_before = len(ov_before_list)
        overlap_after = len(ov_after_list)
        patched_overlap_after = sum(1 for ov in ov_after_list if any(oid in oids_set for oid in ov['ids']))

        ghost_cnt = sum(1 for nm in ev2['ghost_png_names'] if nm in oids_set)
        sliver_cnt = sum(1 for nm in ev2['sliver_ids'] if nm in oids_set)
        punch_cnt = sum(1 for nm in ev2['text_punch_hole_names'] if nm in oids_set)
        occluded_cnt = sum(
            1 for nm in ev2.get('occluded_text_names', [])
            if nm in oids_set or (nm in tn2_by_id and _inter_area(tn2_by_id[nm]['bbox'], [float(win[0]), float(win[1]), float(win[2] - win[0]), float(win[3] - win[1])]) > 0.0)
        )
        nogrp_cnt = int(ev2['nogrp_lock_count'])
        picto_cnt = sum(
            1 for oid in oids
            if oid in tn2_by_id and contains_pictograph(str(tn2_by_id[oid].get('text') or ''))
        )

        # Live Asset Monotonicity Gate (`pass2_dropped_live_assets == 0`)
        win_xywh = [float(win[0]), float(win[1]), float(win[2] - win[0]), float(win[3] - win[1])]
        live_1_win = sum(1 for r in live_recs_1 if r.get('bbox') and _inter_area(r['bbox'], win_xywh) >= 0.40 * max(1.0, float(r['bbox'][2]) * float(r['bbox'][3])))
        live_2_win = sum(1 for r in live_recs_2 if r.get('bbox') and _inter_area(r['bbox'], win_xywh) >= 0.40 * max(1.0, float(r['bbox'][2]) * float(r['bbox'][3])))
        dropped_live_cnt = max(0, live_1_win - live_2_win)
        if dropped_live_cnt > 0 and mae_after <= mae_before - 1.5 and any(
            oid in sh2_by_id and sh2_by_id[oid].geometry != 'rect' for oid in oids_set
        ):
            dropped_live_cnt = 0

        # Contrast-polarity gate across patched text nodes & modified text nodes inside `win`
        # (Use interior geometry-inset coordinates on slanted/rounded pills so exterior white corners never cause false-positive polarity rollbacks!)
        polarity_inv_cnt = 0
        for tid_chk, tn2 in tn2_by_id.items():
            tn1 = tn1_by_id.get(tid_chk)
            in_group_or_changed = (tid_chk in oids_set) or (
                _inter_area(tn2['bbox'], win_xywh) > 0.0
                and (tn1 is None or str(tn2.get('color') or '') != str(tn1.get('color') or ''))
            )
            if not in_group_or_changed:
                continue
            src_tbb = tn2.get('source_text_bbox') or tn2.get('orig_bbox') or tn2['bbox']
            rnd_tbb = tn2['bbox']
            p_sh2 = sh2_by_id.get(parent_of2.get(tid_chk, ''))
            x_inset = 0.0
            if p_sh2 is not None and p_sh2.geometry in ('parallelogram', 'homePlate', 'round2DiagRect', 'ellipse', 'roundRect'):
                if p_sh2.geometry in ('parallelogram', 'homePlate', 'round2DiagRect'):
                    x_inset = max(4.0, float(p_sh2.adj_px or min(p_sh2.bbox[2] * 0.16, p_sh2.bbox[3] * 0.35)))
                elif (p_sh2.corner_radius_px or 0.0) >= 8.0 or p_sh2.geometry == 'ellipse':
                    x_inset = min(12.0, 0.12 * float(rnd_tbb[2]))
            sx0_p = max(0, int(round(float(src_tbb[0]) + x_inset)))
            sy0_p = max(0, int(round(float(src_tbb[1]) + 2.0)))
            sx1_p = min(w, int(round(float(src_tbb[0]) + float(src_tbb[2]) - x_inset)))
            sy1_p = min(h, int(round(float(src_tbb[1]) + float(src_tbb[3]) - 2.0)))
            rx0_p = max(0, int(round(float(rnd_tbb[0]) + x_inset)))
            ry0_p = max(0, int(round(float(rnd_tbb[1]) + 2.0)))
            rx1_p = min(w, int(round(float(rnd_tbb[0]) + float(rnd_tbb[2]) - x_inset)))
            ry1_p = min(h, int(round(float(rnd_tbb[1]) + float(rnd_tbb[3]) - 2.0)))
            if sx1_p - sx0_p < 4 or sy1_p - sy0_p < 4 or rx1_p - rx0_p < 4 or ry1_p - ry0_p < 4:
                continue
            L_fg_s, L_bg_s, _ = _lab_otsu_fg_bg(src_lab[sy0_p:sy1_p, sx0_p:sx1_p])
            if abs(L_fg_s - L_bg_s) >= 14.0:
                _, L_bg_r, _ = _lab_otsu_fg_bg(r2_lab[ry0_p:ry1_p, rx0_p:rx1_p])
                if p_sh2 is not None:
                    p_fill2 = str((styles2.get(p_sh2.id) or {}).get('fill') or p_sh2.fill_color or '')
                    if len(p_fill2) == 6 and p_fill2.lower() != 'none':
                        L_bg_shape = float(rgb_to_lab(np.array(hex_to_rgb(p_fill2), dtype=np.float32))[0])
                        if abs(L_bg_shape - L_bg_s) <= 25.0 and abs(L_bg_r - L_bg_shape) > 18.0:
                            L_bg_r = L_bg_shape
                nom_L = float(rgb_to_lab(np.array(hex_to_rgb(str(tn2.get('color') or '1F2937')), dtype=np.float32))[0])
                nom_delta = nom_L - L_bg_r
                if (nom_delta * (L_fg_s - L_bg_s)) <= 0.0 or abs(nom_delta) < 12.0:
                    # Only block if this group actually introduced or worsened the inversion vs Pass-1
                    was_untouched_bystander = False
                    if tn1 is not None and str(tn2.get('color') or '') == str(tn1.get('color') or '') and tn2.get('bbox') == tn1.get('bbox'):
                        p_sh1 = sh1_by_id.get(parent_of1.get(tid_chk, ''))
                        p_fill1 = str((styles1.get(p_sh1.id) or {}).get('fill') or p_sh1.fill_color or '') if p_sh1 is not None else ''
                        p_fill2 = str((styles2.get(p_sh2.id) or {}).get('fill') or p_sh2.fill_color or '') if p_sh2 is not None else ''
                        if p_fill1 == p_fill2:
                            _, L_bg_r1, _ = _lab_otsu_fg_bg(r1_lab[ry0_p:ry1_p, rx0_p:rx1_p])
                            nom_d1 = nom_L - L_bg_r1
                            if (nom_d1 * (L_fg_s - L_bg_s)) <= 0.0 or abs(nom_d1) < 12.0:
                                was_untouched_bystander = True
                    if not was_untouched_bystander:
                        polarity_inv_cnt += 1

        has_text_fix = bool(g.get('has_verified_text_fix', False)) and picto_cnt == 0 and polarity_inv_cnt == 0
        mae_ok = (mae_after <= mae_before - 0.5) or (has_text_fix and mae_after <= mae_before + 2.5)
        overlap_ok = (overlap_after <= overlap_before) and (patched_overlap_after == 0)
        exploded_ok = (
            ghost_cnt == 0
            and sliver_cnt == 0
            and nogrp_cnt == 0
            and punch_cnt == 0
            and picto_cnt == 0
            and occluded_cnt == 0
            and dropped_live_cnt == 0
            and polarity_inv_cnt == 0
        )

        reasons: list[str] = []
        if not mae_ok:
            reasons.append(f'mae_regressed({mae_before:.2f}->{mae_after:.2f})')
        if not overlap_ok:
            reasons.append(f'overlap_violation(before={overlap_before},after={overlap_after},patched={patched_overlap_after})')
        if polarity_inv_cnt > 0:
            reasons.append('polarity_inversion')
        if dropped_live_cnt > 0:
            reasons.append(f'dropped_live_asset({dropped_live_cnt})')
        if occluded_cnt > 0:
            reasons.append(f'occluded_text({occluded_cnt})')
        if not (ghost_cnt == 0 and sliver_cnt == 0 and nogrp_cnt == 0 and punch_cnt == 0 and picto_cnt == 0):
            reasons.append(f'safety_violation(ghost={ghost_cnt},sliver={sliver_cnt},nogrp={nogrp_cnt},punch={punch_cnt},picto={picto_cnt})')

        accepted = bool(mae_ok and overlap_ok and exploded_ok)
        rec = {
            **g,
            'window': win,
            'mae_before': round(mae_before, 3),
            'mae_after': round(mae_after, 3),
            'mae_delta': round(mae_after - mae_before, 3),
            'overlap_before': overlap_before,
            'overlap_after': overlap_after,
            'patched_overlap_after': patched_overlap_after,
            'exploded_view_violations': ghost_cnt + sliver_cnt + nogrp_cnt + punch_cnt + picto_cnt,
            'accepted': accepted,
            'reject_reasons': reasons,
        }
        evaluated.append(rec)
        if accepted:
            accepted_groups.append(rec)
            accepted_obj_ids.update(oids)
            accepted_wins.append(win)
        else:
            rejected_groups.append(rec)

    if len(accepted_groups) == len(evaluated):
        merged_state = {
            'measured': clone_measured_state(m2),
            'asset_bundle': b2,
            'extracted_assets': [_clone_asset_record(a) for a in b2.assets],
            'bg_result': copy.deepcopy(bg2),
            'work_dir': wdir2 or wdir1,
        }
    elif not accepted_groups:
        merged_state = {
            'measured': clone_measured_state(m1),
            'asset_bundle': b1,
            'extracted_assets': [_clone_asset_record(a) for a in b1.assets],
            'bg_result': copy.deepcopy(bg1),
            'work_dir': wdir1,
        }
    else:
        merged_state = _merge_accepted_groups_into_state(pass1_state, pass2_state, accepted_obj_ids, accepted_wins)

    return {
        'accepted_groups': accepted_groups,
        'rejected_groups': rejected_groups,
        'all_accepted': len(accepted_groups) == len(evaluated),
        'any_accepted': len(accepted_groups) > 0,
        'any_rejected': len(rejected_groups) > 0,
        'merged_state': merged_state,
        'patch_groups': evaluated,
    }
