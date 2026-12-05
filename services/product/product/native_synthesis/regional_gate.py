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

from ..parallel_office import _node_bleed_margin_px
from ..scorecard import inspect_pptx, text_layout_conflicts
from .data_graphics import normalized_label, text_ownership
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
                preserved_shell_shape_ids=list(v.preserved_shell_shape_ids),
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
            preserved_shell_shape_ids=list(cand.preserved_shell_shape_ids),
            suppressed_shape_ids=list(cand.suppressed_shape_ids),
            suppressed_text_ids=list(cand.suppressed_text_ids),
            discovered_dividers=[
                (d.model_copy(deep=True) if isinstance(d, NativeShapeSpec) else NativeShapeSpec.model_validate(d))
                for d in cand.discovered_dividers
            ],
        )
    measured_shells = (measured or {}).get('preserved_shell_shape_ids', ())
    if isinstance(cand, dict):
        divs = []
        for d in cand.get('discovered_dividers', []) or []:
            if isinstance(d, NativeShapeSpec):
                divs.append(d.model_copy(deep=True))
            elif isinstance(d, dict):
                divs.append(NativeShapeSpec.model_validate(d))
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in (cand.get('assets') or [])],
            preserved_shell_shape_ids=list(cand.get('preserved_shell_shape_ids', measured_shells)),
            suppressed_shape_ids=[
                str(x) for x in (cand.get('suppressed_shape_ids') or cand.get('solid_fallbacks') or [])
            ],
            suppressed_text_ids=[
                str(x) for x in (cand.get('suppressed_text_ids') or cand.get('suppressed_tids') or [])
            ],
            discovered_dividers=divs,
        )
    if isinstance(cand, list):
        return AssetBundle(
            assets=[_clone_asset_record(a) for a in cand if isinstance(a, dict)],
            preserved_shell_shape_ids=list(measured_shells),
        )
    return AssetBundle(preserved_shell_shape_ids=list(measured_shells))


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
    fg, bg, strokes = _lab_otsu_fg_bg(lab[region])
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
    office_text_lines: dict | None = None,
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

    sup_shapes = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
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
    source_rows = _source_text_rows(bp, pack) if office_text_lines else {}
    office_wrap_ids = []
    card_overflows = _office_card_overflows(solved_measured, office_text_lines, pack)
    ir_nodes_by_id = {str(n.get('id', '')): n for n in ((ir or {}).get('nodes') or [])}
    inspected = None
    if pptx_path is not None and Path(pptx_path).is_file():
        inspected = inspect_pptx(pptx_path, (w, h), slide=slide, source=src_rgb)
    active, owners, invalid_text = text_ownership(solved_measured, ir, inspected['objects'] if inspected else None)
    invalid_text -= sup_texts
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

        if tid in invalid_text:
            _emit_region(src_bb, ['unmatched_ocr'], [tid])
        if tid not in active:
            _, _, strokes, region = _text_ink_region(src_lab, src_bb)
            glyph_mask[region] |= cv2.dilate(strokes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            continue
        t_trigs: list[str] = []
        displayed = (office_text_lines or {}).get(tid)
        if tid in card_overflows:
            t_trigs.append('text_outside_card')
        if displayed and tid in source_rows and len(displayed) > source_rows[tid]:
            t_trigs.append('extra_rendered_line')
            office_wrap_ids.append(tid)
        if contains_pictograph(txt):
            pictograph_failures += 1
            t_trigs.append('hallucinated_pictograph')

        glyph_regions = []
        if min(src_bb[2:]) >= 6 and min(rnd_bb[2:]) >= 6:
            L_fg_s, L_bg_s, src_strokes, src_region = _text_ink_region(src_lab, src_bb)
            L_fg_r, L_bg_r, rnd_strokes, rnd_region = _text_ink_region(rnd_lab, src_bb, tn)
            glyph_regions = [(src_region, src_strokes), (rnd_region, rnd_strokes)]
            src_delta = L_fg_s - L_bg_s
            if abs(src_delta) >= 14.0:
                pol_s = 1 if src_delta > 0 else -1
                contrast = _visible_text_contrast(tn, L_fg_r, L_bg_r, pol_s)
                if contrast < min(18.0, 0.50 * abs(src_delta)):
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
            for region, strokes in glyph_regions:
                glyph_mask[region] |= cv2.dilate(strokes.astype(np.uint8), k5) > 0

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
    sibling_overlaps = compute_sibling_overlaps(solved_measured, bundle, ir=ir)
    for ov in sibling_overlaps:
        _emit_region(ov['bbox'], [ov['kind']], ov['ids'])

    # 6. Unmatched Non-Intrinsic OCR Lines
    unmatched_ocr_ids: list[str] = sorted(invalid_text)
    if pack is not None and pack.ocr_lines:
        ui_and_logo_boxes = [
            a.bbox for a in bp.visual_assets
            if a.asset_kind in ('embedded_ui', 'logo')
        ]
        if pack.theme.master_logo_bbox:
            ui_and_logo_boxes.append(pack.theme.master_logo_bbox)
        native_texts = [
            (tid, node['bbox'], normalized_label(node.get('text', '')), False)
            for tid, node in active.items()
            if tid not in sup_texts and tid not in invalid_text
        ]
        native_texts.extend(
            (node['id'], node.get('source_text_bbox') or node['bbox'], normalized_label(node['text']), True)
            for node in solved_measured.get('text_nodes', ())
            if node['id'] in owners and node['id'] not in invalid_text
        )
        for ln in pack.ocr_lines:
            if ln.intrinsic_hint or ln.suspect_icon_ocr or ln.score < 0.72:
                continue
            ref = normalized_label(ln.text)
            if not ref:
                continue
            lbb = ln.clean_bbox
            if any(_inter_area(lbb, ub) >= 0.55 * max(1.0, lbb[2] * lbb[3]) for ub in ui_and_logo_boxes):
                continue
            ref_core = ref.strip('•·●▪◆▶➤|丨｜')
            is_short_core = (2 <= len(ref_core) <= 6) and any(c.isalnum() for c in ref_core)
            matched_any = False
            for _, nbb, ntxt, field in native_texts:
                if _inter_area(lbb, nbb) <= 0.15 * max(1.0, lbb[2] * lbb[3]):
                    continue
                if field or re.fullmatch(r'[-+0-9.,%]+', ref):
                    if ref == ntxt:
                        matched_any = True
                        break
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
            pptx_sc = inspected
            pev = pptx_sc.get('exploded_view') or {}
            ev_info['duplicate_backing_names'] = pev.get('duplicate_backing_names', [])
            ev_info['duplicate_backing_count'] = len(ev_info['duplicate_backing_names'])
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

    layout = _native_layout_conflicts(solved_measured, ir, office_text_lines)
    ev_info.update(layout)
    for pair in layout['text_on_text_overlap_pairs']:
        _emit_region((ir_nodes_by_id.get(pair[0]) or {}).get('bbox', [0, 0, 120, 48]), ['text_on_text_overlap'], pair)
    for name in layout['severe_card_overflow_names']:
        _emit_region((ir_nodes_by_id.get(name) or {}).get('bbox', [0, 0, 120, 48]), ['severe_card_overflow'], [name])

    for onm in ev_info['occluded_text_names']:
        n_o = ir_nodes_by_id.get(onm)
        _emit_region((n_o or {}).get('bbox') or [0, 0, 120, 48], ['exploded_view_occluded_text'], [onm])

    for name in ev_info['duplicate_backing_names']:
        node = ir_nodes_by_id.get(name) or bundle_by_id.get(name) or {}
        _emit_region(node.get('bbox') or [0,0,64,64], ['duplicate_backing'], [name])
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
        'extra_rendered_line_ids': office_wrap_ids,
        'text_outside_card_px': card_overflows,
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
    sup_s = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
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
    sup_s = set(bundle.suppressed_shape_ids) | set(bundle.preserved_shell_shape_ids)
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
                json.dumps(st.get('shadow'), sort_keys=True),
                (measured.get('decorations', {}).get(s.id) or {}).get('digest'),
                st.get('corner_radius_px'),
                st.get('adj_px'),
                s.id in bundle.suppressed_shape_ids,
                s.id in bundle.preserved_shell_shape_ids,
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
    """Give each changed source object its own verification window. Replacement layers share a decision."""
    w, h = int(image_size[0]), int(image_size[1])
    m1, b1, _, _, _ = _unpack_state(pass1_state)
    m2, b2, _, _, _ = _unpack_state(pass2_state)

    inv1 = _collect_object_inventory(m1, b1)
    inv2 = _collect_object_inventory(m2, b2)

    explicit_ids: set[str] = set()
    if patch is not None:
        explicit_ids.update(sp.id for sp in (patch.shape_patches or []))
        explicit_ids.update(tp.id for tp in (patch.text_patches or []))
        explicit_ids.update(s.id for s in (patch.added_shapes or []))
        explicit_ids.update(t.id for t in (patch.added_texts or []))
        explicit_ids.update(patch.dropped_ids or [])
        if isinstance(patch, CropRefinementPatch):
            explicit_ids.update(ap.id for ap in (patch.asset_patches or []))
            explicit_ids.update(aa.id for aa in (patch.added_assets or []))
    pack = m1.get('anchor_pack') or m2.get('anchor_pack')
    ocr = {line.id: line.text for line in pack.ocr_lines} if pack is not None else {}
    verified_text = {}
    for tb in m2['blueprint'].text_blocks:
        if tb.ocr_ids and all(oid in ocr for oid in tb.ocr_ids):
            verified_text[tb.id] = _norm_text(''.join(ocr[oid] for oid in tb.ocr_ids))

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

        expected = verified_text.get(oid)
        is_tfix = bool(expected and r2 and r2['kind'] == 'text'
                       and _norm_text(r2.get('text', '')) == expected
                       and (r1 is None or _norm_text(r1.get('text', '')) != expected))
        changed_items.append((oid, (wx0, wy0, wx1, wy1), is_tfix))

    if not changed_items:
        return []

    # Padding is for measuring antialiasing and shadows. Its intersection with a
    # neighbour is not evidence that the two changes must be accepted together.
    # A generated raster/vector replacement, however, must follow its original.
    owners = {oid: oid for oid, _, _ in changed_items}

    def root(oid):
        while owners[oid] != oid:
            owners[oid] = owners[owners[oid]]
            oid = owners[oid]
        return oid

    for oid in owners:
        native_id = oid.removeprefix('va_solid_').removeprefix('svec-').removeprefix('shell_')
        if native_id in owners:
            owners[root(oid)] = root(native_id)
        for measured in (m1, m2):
            parent = (measured.get('parent_of') or {}).get(oid) or (measured.get('host_of') or {}).get(oid)
            if parent in owners and ((parent in inv1) != (parent in inv2)):
                owners[root(oid)] = root(parent)

    grouped = {}
    for oid, window, text_fix in changed_items:
        owner = root(oid)
        group = grouped.setdefault(owner, {'window': window, 'object_ids': [], 'has_verified_text_fix': False})
        left, top, right, bottom = group['window']
        x0, y0, x1, y1 = window
        group['window'] = (min(left, x0), min(top, y0), max(right, x1), max(bottom, y1))
        group['object_ids'].append(oid)
        group['has_verified_text_fix'] |= text_fix

    out_groups = []
    for seq, group in enumerate(sorted(grouped.values(), key=lambda g: (g['window'][1], g['window'][0])), 1):
        x0, y0, x1, y1 = group['window']
        out_groups.append({**group, 'group_id': f'pg-{seq:02d}',
                           'bbox': [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]})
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
    records = m_merged.setdefault('decorations', {})
    for sid in accepted_ids:
        records.pop(sid, None)
        if sid in m2_orig.get('decorations', {}):
            records[sid] = copy.deepcopy(m2_orig['decorations'][sid])
    m_merged['_refresh_decorations'] = [
        shape.id
        for shape in new_shapes
        if shape.role in ('card', 'subcard')
        and any(
            _inter_area(
                [shape.bbox[0] - 52, shape.bbox[1] - 52, shape.bbox[2] + 104, shape.bbox[3] + 104],
                [x, y, r - x, b - y],
            )
            for x, y, r, b in accepted_windows
        )
    ]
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

    from .asset_cutout import duplicate_badge_icons

    duplicates = duplicate_badge_icons(merged_assets, bp1, preferred=accepted_ids)
    merged_assets = [a for a in merged_assets if a['id'] not in duplicates]
    bp1.visual_assets = [a for a in bp1.visual_assets if a.id not in duplicates]
    sup_s_merged = [
        sid for sid in b1_orig.suppressed_shape_ids if sid not in accepted_ids
    ] + [
        sid for sid in b2_orig.suppressed_shape_ids if sid in accepted_ids
    ]
    # Only undo suppression attributable to a replacement lost in this merge.
    # An accepted removal without a Pass-2 replacement is intentional (drop).
    rejected_replacements = {
        aid for aid in a2_by_id if aid not in accepted_ids
        and aid.removeprefix('shell_').removeprefix('va_solid_') in accepted_ids
    }
    replacement_ids = {aid for aid in duplicates | rejected_replacements
                       if aid.startswith(('shell_', 'va_solid_'))}
    surviving_ids = {a['id'] for a in merged_assets}
    restored_ids = {aid.removeprefix('shell_').removeprefix('va_solid_')
                    for aid in replacement_ids - surviving_ids}
    restored_ids -= {aid.removeprefix('shell_').removeprefix('va_solid_')
                     for aid in surviving_ids if aid.startswith(('shell_', 'va_solid_'))}
    restored_ids &= set(sup_s_merged)
    merged_shapes = {shape.id: shape for shape in bp1.shapes}
    restored_ids = {sid for sid in restored_ids if sid in merged_shapes and not any(
        asset.get('is_composite_widget') and _inter_area(merged_shapes[sid].bbox, asset['bbox']) > 0
        for asset in merged_assets)}
    sup_s_merged = [sid for sid in sup_s_merged if sid not in restored_ids]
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
    active_all_ids = seen_sids | seen_tids | seen_vids | {d.id for d in divs_merged} | {a['id'] for a in merged_assets}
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
        preserved_shell_shape_ids=[s for s in b1_orig.preserved_shell_shape_ids if s not in accepted_ids]
        + [s for s in b2_orig.preserved_shell_shape_ids if s in accepted_ids]
        + [s for s in b1_orig.preserved_shell_shape_ids if s in restored_ids and s in accepted_ids
           and s not in b2_orig.preserved_shell_shape_ids],
        suppressed_shape_ids=list(dict.fromkeys(sup_s_merged)),
        suppressed_text_ids=list(dict.fromkeys(sup_t_merged)),
        discovered_dividers=divs_merged,
    )
    for oid in accepted_ids:
        if oid in (m2_orig.get('source_bboxes') or {}):
            m_merged.setdefault('source_bboxes', {})[oid] = list(m2_orig['source_bboxes'][oid])
        elif oid not in active_all_ids:
            m_merged.get('source_bboxes', {}).pop(oid, None)

    m_merged['preserved_shell_shape_ids'] = list(merged_bundle.preserved_shell_shape_ids)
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
    pass1_pptx_path: str | Path | None = None,
    slide: int = 1,
) -> dict:
    """Phase 5C disjoint `PatchGroup` verification & atomic rollback to immutable `pass1_state`."""
    h, w = src_rgb.shape[:2]
    r1 = cv2.resize(pass1_render_rgb, (w, h), interpolation=cv2.INTER_AREA) if pass1_render_rgb.shape[:2] != (h, w) else pass1_render_rgb
    r2 = cv2.resize(pass2_render_rgb, (w, h), interpolation=cv2.INTER_AREA) if pass2_render_rgb.shape[:2] != (h, w) else pass2_render_rgb

    m1, b1, bg1, ir1, wdir1 = _unpack_state(pass1_state)
    m2, b2, bg2, ir2, wdir2 = _unpack_state(pass2_state)

    patch_hint: CropRefinementPatch | RefinementPatch | None = pass2_state.get('patch')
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
    sc2 = None
    pev1 = None
    pev2 = {}
    ev1 = _inspect_ir_and_assets_exploded_view(ir1, m1['blueprint'], b1, wdir1)
    if (pass1_pptx_path is not None and pass2_pptx_path is not None
            and Path(pass1_pptx_path).is_file() and Path(pass2_pptx_path).is_file()):
        try:
            pev1 = inspect_pptx(pass1_pptx_path, (w, h), slide=slide, source=src_rgb).get('exploded_view', {})
        except Exception:
            pev1 = None
    if pass2_pptx_path is not None and Path(pass2_pptx_path).is_file():
        try:
            sc2 = inspect_pptx(pass2_pptx_path, (w, h), slide=slide, source=src_rgb)
            pev2 = sc2.get('exploded_view') or {}
            ev2['duplicate_backing_names'] = pev2.get('duplicate_backing_names', [])
            ev2['duplicate_backing_count'] = len(ev2['duplicate_backing_names'])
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
    active1, owners1, _ = text_ownership(m1, ir1)
    # Promotion transfers a source label; a revised measurement cannot rewrite that source to match a bad field.
    source_texts = {**tn2_by_id, **tn1_by_id}
    if patch_hint is not None:
        for revision in patch_hint.text_patches or []:
            if (revision.id in tn2_by_id and getattr(revision, 'text', None) is not None
                    and normalized_label(revision.text) == normalized_label(tn2_by_id[revision.id].get('text', ''))):
                source_texts[revision.id] = tn2_by_id[revision.id]
    compiled_fields = None if pass2_pptx_path is None else (sc2 or {}).get('objects', [])
    active2, owners2, missing2 = text_ownership({'text_nodes': source_texts.values()}, ir2, compiled_fields)
    if ir2 is not None:
        for tid in owners1.keys() & active2.keys():
            if normalized_label(active2[tid].get('text', '')) != normalized_label(source_texts[tid].get('text', '')):
                missing2.add(tid)
    missing2 -= set(b2.suppressed_text_ids)
    layout1 = pass1_state.get('office_text_lines') or {}
    layout2 = pass2_state.get('office_text_lines') or {}
    source_rows = _source_text_rows(m1['blueprint'], m1.get('anchor_pack')) if layout1 and layout2 else {}
    layout_regressions = _office_text_regressions(active1, active2, layout1, layout2, source_rows)
    layout_regressions.update({tid: f'unmatched_ocr:{tid}' for tid in missing2})
    before_layout = _native_layout_conflicts(m1, ir1, layout1)
    after_layout = _native_layout_conflicts(m2, ir2, layout2)
    for pair in after_layout['text_on_text_overlap_pairs']:
        if pair not in before_layout['text_on_text_overlap_pairs']:
            for tid in pair:
                layout_regressions[tid] = 'text_on_text_overlap'
    before_frame_overflow = set(_native_layout_conflicts(m1, ir1, None)['severe_card_overflow_names'])
    frame_overflow_delta = (
        set(_native_layout_conflicts(m2, ir2, None)['severe_card_overflow_names'])
        - before_frame_overflow
    )
    frame_overflow_delta |= set(pev2.get('severe_card_overflow_names', ())) - (
        set(pev1.get('severe_card_overflow_names', ())) if pev1 is not None else before_frame_overflow
    )
    for tid in (set(after_layout['severe_card_overflow_names']) - set(before_layout['severe_card_overflow_names'])) | frame_overflow_delta:
        layout_regressions[tid] = 'severe_card_overflow'
    previous_spill = _office_card_overflows(m1, layout1, m1.get('anchor_pack'))
    for tid, spill in _office_card_overflows(m2, layout2, m2.get('anchor_pack')).items():
        if spill > previous_spill.get(tid, 0) + 1.0:
            layout_regressions[tid] = f'text_outside_card:{tid}({spill}px)'
    # A PNG and its native vector representation have the same source identity.
    # A newly recovered, unrelated picture must not compensate for a lost picture.
    def live_assets(ir, bundle):
        live = {str(rec['id']).removeprefix('svec-') for rec in bundle.assets if rec.get('id')}
        nodes = (ir or {}).get('nodes') or []
        live.update(n['id'][5:] for n in nodes if str(n.get('id', '')).startswith('svec-'))
        return live

    lost_assets = live_assets(ir1, b1) - live_assets(ir2, b2)
    active_shapes = {
        s.id
        for s in m2['blueprint'].shapes
        if s.id not in b2.suppressed_shape_ids and s.id not in b2.preserved_shell_shape_ids
    }
    lost_assets = {aid for aid in lost_assets if not (aid.startswith('va_solid_') and aid[9:] in active_shapes)}
    inventory1 = _collect_object_inventory(m1, b1)
    inventory2 = _collect_object_inventory(m2, b2)
    before_errors = np.abs(src_rgb.astype(np.float32) - r1).mean(axis=2)
    after_errors = np.abs(src_rgb.astype(np.float32) - r2).mean(axis=2)
    damaged_references = []
    for oid, old in inventory1.items():
        if old.get('suppressed'):
            continue
        box = (m1.get('source_bboxes') or {}).get(oid) or old['bbox']
        x, y, width, height = _clip_xywh(box, w, h)
        crop = np.s_[int(y):int(math.ceil(y + height)), int(x):int(math.ceil(x + width))]
        before = float(before_errors[crop].mean())
        if before <= 2.5 and float(after_errors[crop].mean()) > before + 2.5:
            damaged_references.append((oid, box))

    polarity_regressions = {}
    for tid, new_text in tn2_by_id.items():
        if tid in b2.suppressed_text_ids or tid not in active2:
            continue
        old_text = tn1_by_id.get(tid) if tid in active1 else None
        src_box = new_text.get('source_text_bbox') or new_text.get('orig_bbox') or new_text['bbox']
        fg, bg, _, _ = _text_ink_region(src_lab, src_box)
        if abs(fg - bg) < 14.0:
            continue
        sign = 1.0 if fg > bg else -1.0
        minimum = min(18.0, abs(fg - bg) * 0.5)
        new_fg, new_bg, _, _ = _text_ink_region(r2_lab, src_box, new_text)
        after = _visible_text_contrast(new_text, new_fg, new_bg, sign)
        before = minimum
        if old_text is not None:
            old_fg, old_bg, _, _ = _text_ink_region(r1_lab, src_box, old_text)
            before = _visible_text_contrast(old_text, old_fg, old_bg, sign)
        if after < minimum and after < min(before, minimum) - 1.0:
            polarity_regressions[tid] = new_text['bbox']

    evaluated: list[dict] = []
    accepted_groups: list[dict] = []
    rejected_groups: list[dict] = []
    accepted_obj_ids: set[str] = set()
    accepted_wins: list[tuple[int, int, int, int]] = []
    all_group_oids = {str(x) for group in groups for x in (group.get('object_ids') or [])}
    ir2_by_id = {node['id']: node for node in (ir2 or {}).get('nodes', [])}
    new_dup_backing = set(ev2['duplicate_backing_names']) - set(
        (pev1 if pev1 is not None else ev1).get('duplicate_backing_names', ())
    )

    for g in groups:
        if 'window' in g and len(g['window']) == 4:
            wx0, wy0, wx1, wy1 = [int(v) for v in g['window']]
        else:
            gb = g['bbox']
            wx0, wy0 = max(0, int(math.floor(float(gb[0])))), max(0, int(math.floor(float(gb[1]))))
            wx1, wy1 = min(w, int(math.ceil(float(gb[0]) + float(gb[2])))), min(h, int(math.ceil(float(gb[1]) + float(gb[3]))))
        for oid in g.get('object_ids', []):
            for x, y, width, height in [*layout1.get(oid, []), *layout2.get(oid, [])]:
                wx0, wy0 = min(wx0, math.floor(x)), min(wy0, math.floor(y))
                wx1, wy1 = max(wx1, math.ceil(x + width)), max(wy1, math.ceil(y + height))
        win = (max(0, wx0), max(0, wy0), min(w, max(wx0 + 1, wx1)), min(h, max(wy0 + 1, wy1)))
        oids = [str(x) for x in (g.get('object_ids') or [])]
        oids_set = set(oids)

        mae_before = float(before_errors[win[1]:win[3], win[0]:win[2]].mean())
        mae_after = float(after_errors[win[1]:win[3], win[0]:win[2]].mean())

        ov_before_list = compute_sibling_overlaps(m1, b1, window=win, ir=ir1)
        ov_after_list = compute_sibling_overlaps(m2, b2, window=win, ir=ir2)
        overlap_before = len(ov_before_list)
        overlap_after = len(ov_after_list)
        patched_overlap_after = sum(1 for ov in ov_after_list if any(oid in oids_set for oid in ov['ids']))

        backing_cnt = 0
        for name in ev2['duplicate_backing_names']:
            victim_box = (inventory2.get(name) or inventory1.get(name) or ir2_by_id.get(name) or {}).get('bbox')
            if name in oids_set or (
                name in new_dup_backing and name not in all_group_oids and victim_box
                and any(_inter_area(victim_box, rec['bbox']) > 0 for oid in oids
                        for rec in (inventory1.get(oid), inventory2.get(oid), ir2_by_id.get(oid)) if rec and rec.get('bbox'))
            ):
                backing_cnt += 1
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

        dropped_ids = sorted(lost_assets.intersection(oid.removeprefix('svec-') for oid in oids))
        dropped_live_cnt = len(dropped_ids)

        # Check each member's own source extent as well as the padded window.
        # A large improvement at the left edge cannot excuse damage to a member on the right.
        regressed_ids = []
        for oid in oids:
            old = inventory1.get(oid)
            new = inventory2.get(oid)
            if old is None or new is None or old.get('suppressed'):
                continue
            object_box = (m1.get('source_bboxes') or {}).get(oid) or old['bbox']
            x, y, width, height = _clip_xywh(object_box, w, h)
            crop = np.s_[int(y):int(math.ceil(y + height)), int(x):int(math.ceil(x + width))]
            object_before = float(before_errors[crop].mean())
            object_after = float(after_errors[crop].mean())
            if object_after > object_before + 2.5:
                regressed_ids.append(oid)

        # Attribute damage only to a changed object's actual footprint. Padding
        # shared by independent neighbours must not make their decisions inseparable.
        for neighbor, box in damaged_references:
            if neighbor in oids_set:
                continue
            if any(_inter_area(box, rec['bbox']) > 0.0 for oid in oids
                   for rec in (inventory1.get(oid), inventory2.get(oid)) if rec):
                regressed_ids.append(neighbor)

        polarity_ids = [
            tid for tid, box in polarity_regressions.items()
            if tid in oids_set or any(_inter_area(box, rec['bbox']) > 0.0 for oid in oids
                                      for rec in (inventory1.get(oid), inventory2.get(oid)) if rec)
        ]
        polarity_inv_cnt = len(polarity_ids)
        affected_text = set(oids)
        p_map2 = m2.get('parent_of') or {}
        p_map1 = m1.get('parent_of') or {}
        for tid in layout_regressions:
            if tid in all_group_oids:
                continue
            pid = p_map2.get(tid) or p_map1.get(tid)
            if pid and pid in all_group_oids:
                if pid in oids_set:
                    affected_text.add(tid)
                continue
            box = (tn2_by_id.get(tid) or tn1_by_id.get(tid) or {}).get('bbox')
            if box and any(_inter_area(box, rec['bbox']) > 0 for oid in oids
                           for rec in (inventory1.get(oid), inventory2.get(oid), ir2_by_id.get(oid)) if rec and rec.get('bbox')):
                affected_text.add(tid)
        for tid in missing2:
            box = (tn1_by_id.get(tid) or tn2_by_id.get(tid) or {}).get('bbox')
            if (owners1.get(tid) in oids_set or owners2.get(tid) in oids_set
                    or box and any(_inter_area(box, rec['bbox']) > 0 for oid in oids
                                   for rec in (inventory1.get(oid), inventory2.get(oid)) if rec)):
                affected_text.add(tid)
        layout_issues = [layout_regressions[oid] for oid in sorted(affected_text) if oid in layout_regressions]

        has_text_fix = bool(g.get('has_verified_text_fix', False)) and picto_cnt == 0 and polarity_inv_cnt == 0
        mae_ok = (mae_after <= mae_before - 0.5) or (has_text_fix and mae_after <= mae_before + 2.5)
        overlap_ok = (overlap_after <= overlap_before) and (patched_overlap_after == 0)
        exploded_ok = (
            backing_cnt == 0 and ghost_cnt == 0
            and sliver_cnt == 0
            and nogrp_cnt == 0
            and punch_cnt == 0
            and picto_cnt == 0
            and occluded_cnt == 0
            and dropped_live_cnt == 0
            and polarity_inv_cnt == 0
            and not regressed_ids
            and not layout_issues
        )

        reasons: list[str] = list(layout_issues)
        if not mae_ok:
            reasons.append(f'mae_regressed({mae_before:.2f}->{mae_after:.2f})')
        if not overlap_ok:
            reasons.append(f'overlap_violation(before={overlap_before},after={overlap_after},patched={patched_overlap_after})')
        if polarity_inv_cnt > 0:
            reasons.append('polarity_inversion:' + ','.join(sorted(polarity_ids)))
        if regressed_ids:
            reasons.append('object_mae_regressed:' + ','.join(regressed_ids))
        if dropped_live_cnt > 0:
            reasons.append(f'dropped_live_asset({dropped_live_cnt})')
        if occluded_cnt > 0:
            reasons.append(f'occluded_text({occluded_cnt})')
        if backing_cnt:
            reasons.append(f'duplicate_backing({backing_cnt})')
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
            'exploded_view_violations': backing_cnt + ghost_cnt + sliver_cnt + nogrp_cnt + punch_cnt + picto_cnt,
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
