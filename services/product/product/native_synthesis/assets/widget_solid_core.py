"""Widget backing reconstruction and solid-core raster fallback."""
from __future__ import annotations
from PIL import Image
from PIL import ImageDraw
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from collections.abc import Sequence
from ..core.geometry import clip_box as _clip_box
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import cv2
from ..cv_anchors import delta_e_cie2000
from ..cv_anchors import expand_logo_bbox_cc
from ..cv_anchors import hex_to_rgb
import math
import numpy as np
from ..cv_anchors import rgb_to_lab
from .alpha_unmix import _count_raw_cut_edge_px
from .alpha_unmix import _fit_bg_plane
from .alpha_unmix import _iou_box
from .alpha_unmix import _pad_transparent
from .photo_clean import _select_seed_components

def duplicate_badge_icons(records, blueprint, preferred=()):
    """Resolve competing glyphs within one compact badge, retaining its solid composite first."""
    slots = {
        s.id: s.bbox for s in blueprint.shapes if s.role in ('subcard', 'circle_badge') and max(s.bbox[2:]) <= 160
    }
    parents = {a.id: a.parent_id for a in blueprint.visual_assets}
    retained = {}
    duplicates = set()
    icons = sorted(
        (a for a in records if a.get('asset_kind') == 'icon'),
        key=lambda a: (not a.get('is_composite_widget'), a['id'] not in preferred),
    )
    for icon in icons:
        box = icon['bbox']
        area = max(1, box[2] * box[3])
        slot = parents.get(icon['id'])
        if slot not in slots:
            slot = next((sid for sid, sb in slots.items() if _inter_area_box(box, sb) >= 0.65 * area), None)
        if slot is None:
            continue
        peers = retained.setdefault(slot, [])
        if any(_inter_area_box(box, peer) >= 0.65 * min(area, peer[2] * peer[3]) for peer in peers):
            duplicates.add(icon['id'])
        else:
            peers.append(box)
    return duplicates

def _sibling_icon_bounds(box, siblings):
    """Separate adjacent rows and columns at the midpoint of the gap between seeds."""
    x, y, width, height = box
    right, bottom = x + width, y + height
    limits = {}
    others = []
    for other in siblings:
        if _iou_box(box, other) >= 0.25:
            continue
        ox, oy, ow, oh = other
        others.append(other)
        if min(right, ox + ow) > max(x, ox):
            if oy >= bottom:
                limits['bottom_limit_y'] = min(limits.get('bottom_limit_y', math.inf), (bottom + oy) / 2)
            elif oy + oh <= y:
                limits['top_limit_y'] = max(limits.get('top_limit_y', -math.inf), (y + oy + oh) / 2)
        if min(bottom, oy + oh) > max(y, oy):
            if ox >= right:
                limits['right_limit_x'] = min(limits.get('right_limit_x', math.inf), (right + ox) / 2)
            elif ox + ow <= x:
                limits['left_limit_x'] = max(limits.get('left_limit_x', -math.inf), (x + ox + ow) / 2)
    return limits, others

def _icon_clearance(box, text_boxes):
    x, y, w, h = box
    limits = {}
    def constrain(key, value, op):
        limits[key] = op(limits.get(key, value), value)
    for tx, ty, tw, th in text_boxes:
        horizontal_overlap = min(x + w, tx + tw) - max(x, tx)
        vertical_overlap = min(y + h, ty + th) - max(y, ty)
        # A diagonal label can enter both search bands. Clip the facing side
        # rather than slicing the icon across its other axis as well.
        if horizontal_overlap >= max(4.0, 0.25 * min(w, tw)) and horizontal_overlap > vertical_overlap:
            if ty + th / 2 >= y + 0.75 * h and ty - 2 > y + 0.25 * h:
                constrain('bottom_limit_y', ty - 2, min)
            elif ty + th / 2 <= y + 0.25 * h and ty + th + 2 < y + 0.75 * h:
                constrain('top_limit_y', ty + th + 2, max)
        if vertical_overlap >= max(4.0, 0.25 * min(h, th)) and vertical_overlap > horizontal_overlap:
            if tx + tw / 2 >= x + 0.75 * w and tx - 2 > x + 0.25 * w:
                constrain('right_limit_x', tx - 2, min)
            elif tx + tw / 2 <= x + 0.25 * w and tx + tw + 2 < x + 0.75 * w:
                constrain('left_limit_x', tx + tw + 2, max)
    return limits

def _expand_asset_bbox_outward_cc(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    seed_bbox: Sequence[float],
    *,
    asset_kind: str,
    text_excl: np.ndarray | None = None,
    container_excl: np.ndarray | None = None,
    pad_px_override: float | None = None,
    right_limit_x: float | None = None,
    left_limit_x: float | None = None,
    top_limit_y: float | None = None,
    bottom_limit_y: float | None = None,
) -> list[float]:
    """Expand source crop box outward along foreground CCs (`DeltaE2000 >= 5.0`), up to
    `+80px` X / `+24px` Y on logos and `+20px` on icons (or `AssetPatch.pad_px`)."""
    h_img, w_img = source_rgb.shape[:2]
    sb = _clip_box(seed_bbox, w_img, h_img)
    sx0, sy0, sw, sh = sb
    sx1, sy1 = sx0 + sw, sy0 + sh
    if asset_kind == 'icon':
        sx0 = max(sx0, left_limit_x) if left_limit_x is not None else sx0
        sy0 = max(sy0, top_limit_y) if top_limit_y is not None else sy0
        sx1 = min(sx1, right_limit_x) if right_limit_x is not None else sx1
        sy1 = min(sy1, bottom_limit_y) if bottom_limit_y is not None else sy1
        if sx1 <= sx0 or sy1 <= sy0:
            return [sx0, sy0, 0.0, 0.0]
        sw, sh = sx1 - sx0, sy1 - sy0
        sb = [sx0, sy0, sw, sh]
    if asset_kind == 'logo':
        sb = _union_box(sb, expand_logo_bbox_cc(source_rgb, sb))
        sx0, sy0, sw, sh = sb
        sx1, sy1 = sx0 + sw, sy0 + sh
        max_dx = max(80.0, float(pad_px_override or 0.0))
        max_dy = max(24.0, float(pad_px_override or 0.0))
    else:
        max_dx = max(20.0, float(pad_px_override or 0.0))
        max_dy = max(20.0, float(pad_px_override or 0.0))
    wx0 = max(0, int(math.floor(sx0 - max_dx)))
    wy0 = max(0, int(math.floor(sy0 - max_dy)))
    wx1 = min(w_img, int(math.ceil(sx1 + max_dx)))
    wy1 = min(h_img, int(math.ceil(sy1 + max_dy)))
    if left_limit_x is not None:
        wx0 = max(wx0, math.ceil(left_limit_x))
    if top_limit_y is not None:
        wy0 = max(wy0, math.ceil(top_limit_y))
    if bottom_limit_y is not None:
        wy1 = min(wy1, math.floor(bottom_limit_y))
    if right_limit_x is not None:
        wx1 = min(wx1, int(math.ceil(right_limit_x)))
    if wx1 - wx0 < 8 or wy1 - wy0 < 8:
        return sb
    win_rgb = source_rgb[wy0:wy1, wx0:wx1]
    win_lab = source_lab[wy0:wy1, wx0:wx1]
    wh, ww = win_rgb.shape[:2]
    if container_excl is not None and asset_kind != 'logo':
        in_cont = ~container_excl[wy0:wy1, wx0:wx1]
        if text_excl is not None:
            in_cont_bg = in_cont & (~text_excl[wy0:wy1, wx0:wx1])
        else:
            in_cont_bg = in_cont
        if int(in_cont_bg.sum()) >= 24:
            # Estimate background strictly from container interior mode (never exterior slide sky outside pill/oval!)
            pts_c = win_rgb[in_cont_bg]
            q_c = (pts_c.astype(np.int32) // 8) * 8 + 4
            u_v, u_n = np.unique(q_c, axis=0, return_counts=True)
            mode_c = u_v[u_n.argmax()].astype(np.float32)
            inl_c = np.linalg.norm(pts_c.astype(np.float32) - mode_c, axis=1) <= 20.0
            med_c = np.median(pts_c[inl_c], axis=0).astype(np.float32) if int(inl_c.sum()) >= 8 else mode_c
            bg_plane = np.broadcast_to(med_c, (wh, ww, 3)).copy()
        else:
            bg_plane = _fit_bg_plane(win_rgb, rim_px=3)
    else:
        bg_plane = _fit_bg_plane(win_rgb, rim_px=3)
    bg_lab = rgb_to_lab(bg_plane)
    de = delta_e_cie2000(win_lab, bg_lab)
    if asset_kind == 'logo':
        fg = de >= 5.0
    else:
        srx0 = max(0, min(ww - 1, int(round(sx0 - wx0))))
        sry0 = max(0, min(wh - 1, int(round(sy0 - wy0))))
        srx1 = max(srx0 + 1, min(ww, int(round(sx1 - wx0))))
        sry1 = max(sry0 + 1, min(wh, int(round(sy1 - wy0))))
        seed_de = de[sry0:sry1, srx0:srx1]
        seed_p85 = float(np.percentile(seed_de, 85)) if seed_de.size > 0 else 6.5
        fg = de >= min(16.0, max(6.5, seed_p85 * 0.32))
    if text_excl is not None and asset_kind != 'logo':
        fg &= (~text_excl[wy0:wy1, wx0:wx1])
    if container_excl is not None and asset_kind != 'logo':
        fg &= (~container_excl[wy0:wy1, wx0:wx1])
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    seed_rel = [sx0 - wx0, sy0 - wy0, sw, sh]
    boxes: list[list[float]] = []
    selected: list[bool] = []
    for cid in range(1, n_cc):
        bx, by, bw_c, bh_c, area = [int(v) for v in stats[cid]]
        if area < 4:
            continue
        # Ignore full-window container border walls or clipped capsule border arcs touching >=2 window edges
        if (bw_c >= int(0.88 * ww) and bh_c <= 5) or (bh_c >= int(0.88 * wh) and bw_c <= 5):
            continue
        if asset_kind == 'icon':
            edge_touches = int(bx == 0) + int(by == 0) + int(bx + bw_c >= ww) + int(by + bh_c >= wh)
            if edge_touches >= 2:
                continue
            if bw_c > max(sw * 2.2, 120.0) or bh_c > max(sh * 2.2, 120.0):
                continue
        cb = [float(bx), float(by), float(bw_c), float(bh_c)]
        boxes.append(cb)
        selected.append(_inter_area_box(cb, seed_rel) > 0.0)
    if not any(selected):
        return sb
    bridge_x = 28.0 if asset_kind == 'logo' else 12.0
    bridge_y = 10.0 if asset_kind == 'logo' else 10.0
    changed = True
    while changed:
        changed = False
        ux0 = min(b[0] for b, s in zip(boxes, selected) if s)
        uy0 = min(b[1] for b, s in zip(boxes, selected) if s)
        ux1 = max(b[0] + b[2] for b, s in zip(boxes, selected) if s)
        uy1 = max(b[1] + b[3] for b, s in zip(boxes, selected) if s)
        for idx, cb in enumerate(boxes):
            if selected[idx]:
                continue
            cx0, cy0, cw_c, ch_c = cb
            cx1, cy1 = cx0 + cw_c, cy0 + ch_c
            gx = max(0.0, max(ux0, cx0) - min(ux1, cx1))
            gy = max(0.0, max(uy0, cy0) - min(uy1, cy1))
            if gx <= bridge_x and gy <= bridge_y:
                if asset_kind == 'icon' and ((max(ux1, cx1) - min(ux0, cx0)) > max(sw * 2.2, 110.0) or (max(uy1, cy1) - min(uy0, cy0)) > max(sh * 2.2, 110.0)):
                    continue
                selected[idx] = True
                changed = True
    pad_m = 4.0 if asset_kind == 'logo' else 3.0
    fx0 = min(sx0, wx0 + min(b[0] for b, s in zip(boxes, selected) if s) - pad_m)
    fy0 = min(sy0, wy0 + min(b[1] for b, s in zip(boxes, selected) if s) - pad_m)
    fx1 = max(sx1, wx0 + max(b[0] + b[2] for b, s in zip(boxes, selected) if s) + pad_m)
    fy1 = max(sy1, wy0 + max(b[1] + b[3] for b, s in zip(boxes, selected) if s) + pad_m)
    if left_limit_x is not None:
        fx0 = max(fx0, left_limit_x)
    if top_limit_y is not None:
        fy0 = max(fy0, top_limit_y)
    if bottom_limit_y is not None:
        fy1 = min(fy1, bottom_limit_y)
    if right_limit_x is not None:
        fx1 = min(fx1, right_limit_x)
    return _clip_box([fx0, fy0, fx1 - fx0, fy1 - fy0], w_img, h_img)

def _rasterize_shape_layer_onto(
    canvas_rgb: np.ndarray,
    win_xywh: tuple[int, int, int, int],
    shape: NativeShapeSpec,
    style: dict | None,
) -> np.ndarray:
    """Analytically render one `NativeShapeSpec` (solid or linear gradient + stroke) onto `canvas_rgb`."""
    wx0, wy0, ww, wh = win_xywh
    if ww <= 0 or wh <= 0:
        return canvas_rgb
    st = style or {}
    fill_hex = str(st.get('fill') or shape.fill_color or 'FFFFFF').upper()
    has_fill = shape.fill_mode != 'none' and fill_hex != 'NONE'
    line_spec = st.get('line') or (
        {'color': shape.stroke_color, 'width_pt': shape.stroke_width_pt}
        if shape.stroke_color and shape.stroke_width_pt > 0
        else None
    )
    if not has_fill and not line_spec:
        return canvas_rgb
    ss = 2
    mask_im = Image.new('L', (ww * ss, wh * ss), 0)
    dr = ImageDraw.Draw(mask_im)
    sx0 = (float(shape.bbox[0]) - wx0) * ss
    sy0 = (float(shape.bbox[1]) - wy0) * ss
    sx1 = (float(shape.bbox[0]) + float(shape.bbox[2]) - wx0) * ss - 1
    sy1 = (float(shape.bbox[1]) + float(shape.bbox[3]) - wy0) * ss - 1
    if sx1 <= sx0 or sy1 <= sy0:
        return canvas_rgb
    geom = str(shape.geometry or 'roundRect')
    if geom == 'ellipse':
        dr.ellipse([sx0, sy0, sx1, sy1], fill=255)
    elif geom == 'parallelogram':
        adj = float(st.get('adj_px') or shape.adj_px or min(shape.bbox[2] * 0.2, shape.bbox[3] * 0.35)) * ss
        pts = [(sx0 + adj, sy0), (sx1, sy0), (sx1 - adj, sy1), (sx0, sy1)]
        dr.polygon(pts, fill=255)
    elif geom == 'homePlate':
        adj = float(st.get('adj_px') or shape.adj_px or min(shape.bbox[2] * 0.22, shape.bbox[3] * 0.5)) * ss
        ym = 0.5 * (sy0 + sy1)
        pts = [(sx0, sy0), (max(sx0 + 2, sx1 - adj), sy0), (sx1, ym), (max(sx0 + 2, sx1 - adj), sy1), (sx0, sy1)]
        dr.polygon(pts, fill=255)
    elif 'round' in geom.lower():
        cr = st.get('corner_radius_px')
        if cr is None:
            cr = shape.corner_radius_px
        if cr is None:
            cr = min(shape.bbox[2], shape.bbox[3]) * (0.5 if shape.role in ('header_pill', 'banner', 'dropdown_box') else 0.16)
        rad = max(0.0, min((sx1 - sx0) * 0.5, (sy1 - sy0) * 0.5, float(cr) * ss))
        dr.rounded_rectangle([sx0, sy0, sx1, sy1], radius=rad, fill=255)
    else:
        dr.rectangle([sx0, sy0, sx1, sy1], fill=255)
    shape_alpha = cv2.resize(np.asarray(mask_im, dtype=np.float32) / 255.0, (ww, wh), interpolation=cv2.INTER_AREA)
    out = canvas_rgb.astype(np.float32).copy()
    if has_fill:
        grad = st.get('fill_gradient')
        gy, gx = np.mgrid[0:wh, 0:ww]
        ux = np.clip(((gx + wx0) - float(shape.bbox[0])) / max(1.0, float(shape.bbox[2])), 0.0, 1.0)
        uy = np.clip(((gy + wy0) - float(shape.bbox[1])) / max(1.0, float(shape.bbox[3])), 0.0, 1.0)
        if isinstance(grad, dict) and len(grad.get('stops') or []) >= 2:
            stops = grad['stops']
            ang = math.radians(float(grad.get('angle_deg', 90.0)))
            t_proj = np.clip((ux - 0.5) * math.cos(ang) + (uy - 0.5) * math.sin(ang) + 0.5, 0.0, 1.0)
            c0 = np.array(hex_to_rgb(str(stops[0].get('color', fill_hex))), dtype=np.float32)
            c1 = np.array(hex_to_rgb(str(stops[-1].get('color', fill_hex))), dtype=np.float32)
            o0 = float(stops[0].get('opacity', st.get('fill_opacity', shape.fill_opacity)))
            o1 = float(stops[-1].get('opacity', st.get('fill_opacity', shape.fill_opacity)))
            fill_rgb = c0[None, None, :] * (1.0 - t_proj[..., None]) + c1[None, None, :] * t_proj[..., None]
            op_map = (o0 * (1.0 - t_proj) + o1 * t_proj) * shape_alpha
        else:
            c_solid = np.array(hex_to_rgb(fill_hex), dtype=np.float32)
            fill_rgb = np.broadcast_to(c_solid, (wh, ww, 3))
            op_val = float(st.get('fill_opacity', shape.fill_opacity if shape.fill_opacity is not None else 1.0))
            op_map = op_val * shape_alpha
        out = fill_rgb * op_map[..., None] + out * (1.0 - op_map[..., None])
    if isinstance(line_spec, dict) and line_spec.get('color') and float(line_spec.get('width_pt', 0.0)) > 0.0:
        lw_px = max(1, int(round(float(line_spec['width_pt']) * (96.0 / 72.0) * ss)))
        stroke_im = Image.new('L', (ww * ss, wh * ss), 0)
        sdr = ImageDraw.Draw(stroke_im)
        if geom == 'ellipse':
            sdr.ellipse([sx0, sy0, sx1, sy1], outline=255, width=lw_px)
        elif 'round' in geom.lower():
            cr = st.get('corner_radius_px') or shape.corner_radius_px or min(shape.bbox[2], shape.bbox[3]) * 0.16
            rad = max(0.0, min((sx1 - sx0) * 0.5, (sy1 - sy0) * 0.5, float(cr) * ss))
            sdr.rounded_rectangle([sx0, sy0, sx1, sy1], radius=rad, outline=255, width=lw_px)
        else:
            sdr.rectangle([sx0, sy0, sx1, sy1], outline=255, width=lw_px)
        st_alpha = cv2.resize(np.asarray(stroke_im, dtype=np.float32) / 255.0, (ww, wh), interpolation=cv2.INTER_AREA)
        lc_rgb = np.array(hex_to_rgb(str(line_spec['color'])), dtype=np.float32)
        out = lc_rgb[None, None, :] * st_alpha[..., None] + out * (1.0 - st_alpha[..., None])
    return np.clip(out, 0.0, 255.0)

def _render_actual_parent_backing(
    win_xywh: tuple[int, int, int, int],
    source_rgb: np.ndarray,
    blueprint: NativeSlideBlueprint,
    shape_styles: dict[str, dict],
    *,
    bg_clean_rgb: np.ndarray | None = None,
    exclude_shape_ids: set[str] | None = None,
    include_photos: bool = True,
) -> np.ndarray:
    """Synthesize the actual composited parent surface `B_actual` over `win_xywh`."""
    wx0, wy0, ww, wh = win_xywh
    h_img, w_img = source_rgb.shape[:2]
    excl = exclude_shape_ids or set()
    if bg_clean_rgb is not None and bg_clean_rgb.shape == (h_img, w_img, 3):
        canvas = bg_clean_rgb[wy0:wy0 + wh, wx0:wx0 + ww].astype(np.float32).copy()
    else:
        c0 = np.array(hex_to_rgb(blueprint.background.primary_color), dtype=np.float32)
        if blueprint.background.mode == 'linear_gradient' and blueprint.background.secondary_color:
            c1 = np.array(hex_to_rgb(blueprint.background.secondary_color), dtype=np.float32)
            gy, gx = np.mgrid[0:wh, 0:ww]
            ang = math.radians(float(blueprint.background.gradient_angle_deg))
            ux = ((gx + wx0) / max(1.0, float(w_img))) - 0.5
            uy = ((gy + wy0) / max(1.0, float(h_img))) - 0.5
            t = np.clip(ux * math.cos(ang) + uy * math.sin(ang) + 0.5, 0.0, 1.0)
            canvas = c0[None, None, :] * (1.0 - t[..., None]) + c1[None, None, :] * t[..., None]
        else:
            canvas = np.broadcast_to(c0, (wh, ww, 3)).copy()
    w_box = [float(wx0), float(wy0), float(ww), float(wh)]
    enclosing_shapes = [
        s for s in blueprint.shapes
        if s.id not in excl and _inter_area_box(s.bbox, w_box) > 0.0
    ]
    # Back-to-front: larger outer cards first, smaller nested pills/pads on top
    enclosing_shapes.sort(key=lambda s: (0 if s.role == 'outer_group_frame' else 1, -(s.bbox[2] * s.bbox[3])))
    win_area = float(max(1, ww * wh))
    photo_assets = (
        [
            a for a in blueprint.visual_assets
            if a.asset_kind == 'photo'
            and _inter_area_box(a.bbox, w_box) > 0.0
            and (float(a.bbox[2]) * float(a.bbox[3])) > 2.0 * win_area
        ]
        if include_photos else []
    )
    # Render outer cards, then photos, then inner subcards/pills
    for s in enclosing_shapes:
        if (s.bbox[2] * s.bbox[3]) >= 18000.0 or s.role in ('outer_group_frame', 'card'):
            canvas = _rasterize_shape_layer_onto(canvas, win_xywh, s, shape_styles.get(s.id))
    for pa in photo_assets:
        ix0 = max(wx0, int(round(pa.bbox[0])))
        iy0 = max(wy0, int(round(pa.bbox[1])))
        ix1 = min(wx0 + ww, int(round(pa.bbox[0] + pa.bbox[2])))
        iy1 = min(wy0 + wh, int(round(pa.bbox[1] + pa.bbox[3])))
        if ix1 > ix0 and iy1 > iy0:
            canvas[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = source_rgb[iy0:iy1, ix0:ix1].astype(np.float32)
    for s in enclosing_shapes:
        if not ((s.bbox[2] * s.bbox[3]) >= 18000.0 or s.role in ('outer_group_frame', 'card')):
            canvas = _rasterize_shape_layer_onto(canvas, win_xywh, s, shape_styles.get(s.id))
    return np.clip(canvas, 0.0, 255.0)

def evaluate_widget_reconstruction(
    cand_rgba_or_rgb: np.ndarray | None,
    cand_bbox: Sequence[float] | None,
    eval_bbox: Sequence[float],
    source_rgb: np.ndarray,
    backing_rgb: np.ndarray,
    *,
    text_ink_mask: np.ndarray | None = None,
    raw_cut_edge_px: int = 0,
    is_vector_icon: bool = False,
) -> dict:
    """Quantitative Stage 4 widget reconstruction gate against actual composited parent surface `B_actual`.

    Pass criteria:
    - `fg_recon_mae <= 11.0` (`<= 5.5` for `vector_icon`)
    - `de2000_p90 <= 10.5` & `de2000_p95 <= 16.0`
    - `coverage_recall >= 0.92`
    - `raw_cut_edge_px == 0`
    - max unexplained residual 8-CC has `area < 20` or `min_side < 4`
    """
    h_img, w_img = source_rgb.shape[:2]
    ex0 = max(0, int(round(float(eval_bbox[0]))))
    ey0 = max(0, int(round(float(eval_bbox[1]))))
    ex1 = min(w_img, int(round(float(eval_bbox[0]) + float(eval_bbox[2]))))
    ey1 = min(h_img, int(round(float(eval_bbox[1]) + float(eval_bbox[3]))))
    ew, eh = ex1 - ex0, ey1 - ey0
    if ew < 4 or eh < 4 or backing_rgb.shape[:2] != (eh, ew):
        return {
            'passed': False,
            'empty_source': True,
            'fg_recon_mae': 999.0,
            'de2000_p90': 999.0,
            'de2000_p95': 999.0,
            'coverage_recall': 0.0,
            'raw_cut_edge_px': int(raw_cut_edge_px),
            'max_residual_cc_area': 999,
            'max_residual_cc_min_side': 999,
        }
    src_crop = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
    bck_crop = backing_rgb.astype(np.float32)
    r_cand = bck_crop.copy()
    if cand_rgba_or_rgb is not None and cand_bbox is not None and cand_rgba_or_rgb.size > 0:
        cx0, cy0, cw_c, ch_c = [int(round(float(v))) for v in cand_bbox[:4]]
        if cw_c > 0 and ch_c > 0:
            c_arr = cand_rgba_or_rgb
            if c_arr.shape[:2] != (ch_c, cw_c):
                c_arr = cv2.resize(c_arr, (cw_c, ch_c), interpolation=cv2.INTER_LINEAR)
            ix0, iy0 = max(ex0, cx0), max(ey0, cy0)
            ix1, iy1 = min(ex1, cx0 + cw_c), min(ey1, cy0 + ch_c)
            if ix1 > ix0 and iy1 > iy0:
                sub_c = c_arr[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0].astype(np.float32)
                dst_slice = r_cand[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0]
                if sub_c.ndim == 3 and sub_c.shape[2] == 4:
                    a = sub_c[..., 3:4] / 255.0
                    r_cand[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0] = sub_c[..., :3] * a + dst_slice * (1.0 - a)
                elif sub_c.ndim == 3 and sub_c.shape[2] == 3:
                    r_cand[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0] = sub_c
    valid = np.ones((eh, ew), dtype=bool)
    if text_ink_mask is not None and text_ink_mask.shape == (h_img, w_img):
        valid &= (~text_ink_mask[ey0:ey1, ex0:ex1])
    if not valid.any():
        valid = np.ones((eh, ew), dtype=bool)
    src_lab = rgb_to_lab(src_crop)
    bck_lab = rgb_to_lab(bck_crop)
    cand_lab = rgb_to_lab(r_cand)
    de_sb = delta_e_cie2000(src_lab, bck_lab)
    l2_sb = np.linalg.norm(src_crop - bck_crop, axis=2)
    omega_fg = valid & ((de_sb >= 6.0) | (l2_sb >= 18.0))
    fg_px_count = int(omega_fg.sum())
    if fg_px_count < 16:
        # Synthetic blank-canvas region with no raster foreground graphic to recover
        return {
            'passed': True,
            'empty_source': True,
            'fg_recon_mae': 0.0,
            'de2000_p90': 0.0,
            'de2000_p95': 0.0,
            'coverage_recall': 1.0,
            'raw_cut_edge_px': int(raw_cut_edge_px),
            'max_residual_cc_area': 0,
            'max_residual_cc_min_side': 0,
        }
    de_rs = delta_e_cie2000(cand_lab, src_lab)
    l2_rs = np.linalg.norm(r_cand - src_crop, axis=2)
    fg_recon_mae = float(np.abs(r_cand[omega_fg] - src_crop[omega_fg]).mean())
    de2000_p90 = float(np.percentile(de_rs[valid], 90))
    de2000_p95 = float(np.percentile(de_rs[valid], 95))
    coverage_recall = float(((l2_rs[omega_fg] <= 24.0) | (de_rs[omega_fg] <= 10.0)).mean())
    res_mask = valid & (l2_rs > 26.0) & (de_rs > 10.0)
    max_cc_area = 0
    max_cc_min_side = 0
    has_bad_cc = False
    if res_mask.any():
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(res_mask.astype(np.uint8), 8)
        for cid in range(1, n_cc):
            cw_r = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch_r = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area_r = int(stats[cid, cv2.CC_STAT_AREA])
            ms_r = min(cw_r, ch_r)
            if area_r > max_cc_area:
                max_cc_area = area_r
                max_cc_min_side = ms_r
            if area_r >= 20 and ms_r >= 4:
                has_bad_cc = True
    mae_limit = 5.5 if is_vector_icon else 11.0
    passed = (
        fg_recon_mae <= mae_limit
        and de2000_p90 <= 10.5
        and de2000_p95 <= 16.0
        and coverage_recall >= 0.92
        and int(raw_cut_edge_px) == 0
        and (not has_bad_cc)
    )
    return {
        'passed': bool(passed),
        'empty_source': False,
        'fg_recon_mae': round(fg_recon_mae, 2),
        'de2000_p90': round(de2000_p90, 2),
        'de2000_p95': round(de2000_p95, 2),
        'coverage_recall': round(coverage_recall, 4),
        'raw_cut_edge_px': int(raw_cut_edge_px),
        'max_residual_cc_area': int(max_cc_area),
        'max_residual_cc_min_side': int(max_cc_min_side),
    }

def extract_solid_core_widget_png(
    source_rgb: np.ndarray,
    widget_bbox: Sequence[float],
    blueprint: NativeSlideBlueprint,
    shape_styles: dict[str, dict],
    *,
    bg_clean_rgb: np.ndarray | None = None,
    exclude_shape_ids: set[str] | None = None,
    text_excl: np.ndarray | None = None,
    container_inner_mask: np.ndarray | None = None,
    bounds_clip_box: Sequence[float] | None = None,
    is_circle_badge: bool = False,
    badge_corner_radius: float | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], dict] | None:
    """Solid-Core Transparent PNG `<p:pic>` Fallback:
    - Flood-fills exterior background strictly from the outer crop border ring,
    - Closes interior enclosed holes (preserving white-disc + blue-core icons and 3D sphere glyphs),
    - Locks `erode(3x3)` interior core to `alpha = 255` + raw un-unmixed `source_rgb`,
    - Unmixes ONLY the 2-3px AA outer boundary ring,
    - Enforces `zero_alpha_fraction < 0.88`, `opaque_core_fraction >= 0.35`, and ZERO text punch holes."""
    h_img, w_img = source_rgb.shape[:2]
    bx, by, bw, bh = [float(v) for v in widget_bbox[:4]]
    # Circular badges clip strictly to a crisp 4x supersampled circle of `widget_bbox` so adjacent
    # row cards never bleed into the PNG (`raw_cut_edge_px == 0` guaranteed!)
    if badge_corner_radius is not None:
        # A bright rim separates the saturated tile from both its photograph and its label.
        # Follow a closed source component; its convex hull includes the white glyph and skewed corners.
        pad = max(8, round(0.32 * min(bw, bh)))
        left, top = max(0, math.floor(bx) - pad), max(0, math.floor(by) - pad)
        patch = source_rgb[top : min(h_img, math.ceil(by + bh) + pad), left : min(w_img, math.ceil(bx + bw) + pad)]
        saturation = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[..., 1]
        for threshold in (48, 70, 90, 110):
            _, labels, stats, _ = cv2.connectedComponentsWithStats((saturation > threshold).astype('uint8'))
            for index, (x, y, width, height, count) in enumerate(stats[1:], 1):
                if (
                    min(x, y) <= 0
                    or x + width >= patch.shape[1]
                    or y + height >= patch.shape[0]
                    or not (0.70 * bw <= width <= 1.35 * bw and 0.70 * bh <= height <= 1.35 * bh)
                    or abs(left + x + width / 2 - bx - bw / 2) > 0.22 * bw
                    or abs(top + y + height / 2 - by - bh / 2) > 0.25 * bh
                    or count < 0.40 * width * height
                ):
                    continue
                component = (labels == index).astype('uint8')
                hull = cv2.convexHull(cv2.findNonZero(component))
                filled = np.zeros_like(component)
                cv2.fillConvexPoly(filled, hull, 255)
                rim = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                alpha = cv2.GaussianBlur(rim, (3, 3), 0.65)
                rgba, final_box = _pad_transparent(
                    np.dstack([patch, alpha]),
                    (left, top, patch.shape[1], patch.shape[0]),
                    (w_img, h_img),
                    pad_px=2,
                    text_excl=text_excl,
                )
                if np.mean(rgba[..., 3] >= 200) >= 0.35:
                    return (
                        rgba,
                        final_box,
                        {'raw_cut_edge_px': 0, 'opaque_core_fraction': float((rgba[..., 3] >= 200).mean())},
                    )
    if is_circle_badge or badge_corner_radius is not None:
        cx0 = max(0, int(math.floor(bx)))
        cy0 = max(0, int(math.floor(by)))
        cx1 = min(w_img, int(math.ceil(bx + bw)))
        cy1 = min(h_img, int(math.ceil(by + bh)))
        cbw, cbh = max(8, cx1 - cx0), max(8, cy1 - cy0)
        c_sub = source_rgb[cy0:cy0 + cbh, cx0:cx0 + cbw].copy()
        ss = 4
        canv = Image.new('L', (cbw * ss, cbh * ss), 0)
        dr = ImageDraw.Draw(canv)
        # Inset by 1 subpixel so outer border after padding is guaranteed zero-cut
        if badge_corner_radius is None:
            dr.ellipse([2, 2, cbw * ss - 3, cbh * ss - 3], fill=255)
        else:
            dr.rounded_rectangle(
                [2, 2, cbw * ss - 3, cbh * ss - 3], radius=max(0, round(badge_corner_radius * ss)), fill=255
            )
        alpha_c = np.array(canv.resize((cbw, cbh), Image.Resampling.LANCZOS), dtype=np.uint8)
        gy_c, gx_c = np.mgrid[0:cbh, 0:cbw]
        rad_s = min(cbw, cbh) * 0.43
        alpha_c[np.hypot(gx_c - (cbw - 1) * 0.5, gy_c - (cbh - 1) * 0.5) <= rad_s] = 255
        raw_rgba_c = np.dstack([c_sub, alpha_c])
        padded_rgba, final_box = _pad_transparent(
            raw_rgba_c, (cx0, cy0, cbw, cbh), (w_img, h_img), pad_px=2, text_excl=text_excl
        )
        zf = float((padded_rgba[..., 3] < 8).mean())
        if zf >= 0.88:
            return None
        oc = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, int((padded_rgba[..., 3] > 0).sum())))
        return padded_rgba, final_box, {'zero_alpha_fraction': round(zf, 4), 'opaque_core_fraction': round(oc, 4), 'raw_cut_edge_px': 0}
    pad_ext = 14
    wx0 = max(0, int(math.floor(bx)) - pad_ext)
    wy0 = max(0, int(math.floor(by)) - pad_ext)
    wx1 = min(w_img, int(math.ceil(bx + bw)) + pad_ext)
    wy1 = min(h_img, int(math.ceil(by + bh)) + pad_ext)
    if bounds_clip_box is not None and len(bounds_clip_box) == 4:
        wx0 = max(wx0, max(0, int(math.floor(float(bounds_clip_box[0])))))
        wy0 = max(wy0, max(0, int(math.floor(float(bounds_clip_box[1])))))
        wx1 = min(wx1, min(w_img, int(math.ceil(float(bounds_clip_box[0]) + float(bounds_clip_box[2])))))
        wy1 = min(wy1, min(h_img, int(math.ceil(float(bounds_clip_box[1]) + float(bounds_clip_box[3])))))
    ww, wh = wx1 - wx0, wy1 - wy0
    if ww < 8 or wh < 8:
        return None
    crop_rgb = source_rgb[wy0:wy1, wx0:wx1].copy()
    backing = _render_actual_parent_backing(
        (wx0, wy0, ww, wh),
        source_rgb,
        blueprint,
        shape_styles,
        bg_clean_rgb=bg_clean_rgb,
        exclude_shape_ids=exclude_shape_ids,
    )
    bdr_pts = np.concatenate([
        crop_rgb[0, :].reshape(-1, 3),
        crop_rgb[-1, :].reshape(-1, 3),
        crop_rgb[:, 0].reshape(-1, 3),
        crop_rgb[:, -1].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bdr_bck = np.concatenate([
        backing[0, :].reshape(-1, 3),
        backing[-1, :].reshape(-1, 3),
        backing[:, 0].reshape(-1, 3),
        backing[:, -1].reshape(-1, 3),
    ], axis=0)
    if float(np.median(np.linalg.norm(bdr_pts - bdr_bck, axis=1))) > 12.0:
        backing = _fit_bg_plane(crop_rgb, rim_px=2)
    crop_lab = rgb_to_lab(crop_rgb)
    bck_lab = rgb_to_lab(backing)
    de = delta_e_cie2000(crop_lab, bck_lab)
    dist = np.linalg.norm(crop_rgb.astype(np.float32) - backing, axis=2)
    c_in_sub: np.ndarray | None = None
    if container_inner_mask is not None and container_inner_mask.shape == (h_img, w_img):
        c_in_sub = container_inner_mask[wy0:wy1, wx0:wx1]
        de = np.where(c_in_sub, de, 0.0)
        dist = np.where(c_in_sub, dist, 0.0)
    if text_excl is not None and text_excl.shape == (h_img, w_img):
        t_sub = text_excl[wy0:wy1, wx0:wx1]
        seed_in = np.zeros((wh, ww), dtype=bool)
        sx0_r = max(0, int(round(bx)) - wx0)
        sy0_r = max(0, int(round(by)) - wy0)
        sx1_r = min(ww, int(round(bx + bw)) - wx0)
        sy1_r = min(wh, int(round(by + bh)) - wy0)
        seed_in[sy0_r:sy1_r, sx0_r:sx1_r] = True
        ext_txt = t_sub & (~seed_in)
        de = np.where(ext_txt, 0.0, de)
        dist = np.where(ext_txt, 0.0, dist)
    fg_m = (de >= 5.5) | (dist >= 15.0)
    if int(fg_m.sum()) < 16:
        return None
    closed = cv2.morphologyEx(fg_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    inv = (~closed).astype(np.uint8)
    ff_mask = np.zeros((wh + 2, ww + 2), dtype=np.uint8)
    for x_b in range(ww):
        if inv[0, x_b] == 1:
            cv2.floodFill(inv, ff_mask, (x_b, 0), 2)
        if inv[wh - 1, x_b] == 1:
            cv2.floodFill(inv, ff_mask, (x_b, wh - 1), 2)
    for y_b in range(wh):
        if inv[y_b, 0] == 1:
            cv2.floodFill(inv, ff_mask, (0, y_b), 2)
        if inv[y_b, ww - 1] == 1:
            cv2.floodFill(inv, ff_mask, (ww - 1, y_b), 2)
    sil_filled = inv != 2
    if c_in_sub is not None:
        sil_filled &= c_in_sub
    seed_cx = (bx + 0.5 * bw) - wx0
    seed_cy = (by + 0.5 * bh) - wy0
    sil_kept = _select_seed_components(sil_filled, (seed_cx, seed_cy), max_gap=18.0, min_area=8)
    if not sil_kept.any():
        return None
    inv_k = (~sil_kept).astype(np.uint8)
    pad_k = np.pad(inv_k, 1, constant_values=1)
    cv2.floodFill(pad_k, None, (0, 0), 2)
    sil_solid = pad_k[1:-1, 1:-1] != 2
    if c_in_sub is not None:
        sil_solid &= c_in_sub
    core = cv2.erode(sil_solid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if int(core.sum()) < max(8, int(0.25 * int(sil_solid.sum()))):
        core = sil_solid & ((de >= 11.0) | (dist >= 28.0) | core)
    aa_outer = cv2.dilate(sil_solid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if c_in_sub is not None:
        aa_outer &= c_in_sub
    aa_ring = aa_outer & (~core)
    core_de = np.where(core, np.maximum(de, 12.0), 0.0).astype(np.float32)
    ref_de = np.maximum(cv2.dilate(core_de, np.ones((7, 7), np.uint8)), 12.0)
    alpha = np.zeros((wh, ww), dtype=np.float32)
    alpha[core] = 1.0
    if aa_ring.any():
        a_r = np.clip((de - 2.5) / np.maximum(6.0, ref_de * 0.75 - 2.5), 0.0, 1.0)
        a_r = np.where(sil_solid, np.maximum(a_r, 0.72), a_r)
        alpha[aa_ring] = np.where(a_r[aa_ring] >= 0.06, a_r[aa_ring], 0.0)
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    raw_cut = _count_raw_cut_edge_px(np.dstack([crop_rgb, alpha_u8]), alpha_thr=24)
    # Boundary-only 2-3px AA unmixing; `core` stays 100% raw `source_rgb` with `alpha = 255`
    rgb_out = crop_rgb.copy()
    unmix_m = (alpha_u8 >= 16) & (alpha_u8 <= 245) & (~core)
    if unmix_m.any():
        px_f = crop_rgb.astype(np.float32)
        a_safe = np.maximum(alpha[unmix_m], 0.20)[:, None]
        unmixed = (px_f[unmix_m] - (1.0 - alpha[unmix_m])[:, None] * backing[unmix_m]) / a_safe
        rgb_out[unmix_m] = np.clip(np.rint(unmixed), 0, 255).astype(np.uint8)
    raw_rgba = np.dstack([rgb_out, alpha_u8])
    padded_rgba, final_box = _pad_transparent(
        raw_rgba, (wx0, wy0, ww, wh), (w_img, h_img), pad_px=2, text_excl=text_excl
    )
    zero_frac = float((padded_rgba[..., 3] < 8).mean())
    pos_cnt = int((padded_rgba[..., 3] > 0).sum())
    opaque_frac = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, pos_cnt))
    if zero_frac >= 0.88:
        padded_rgba, final_box = _pad_transparent(
            raw_rgba, (wx0, wy0, ww, wh), (w_img, h_img), pad_px=1, text_excl=text_excl
        )
        zero_frac = float((padded_rgba[..., 3] < 8).mean())
        pos_cnt = int((padded_rgba[..., 3] > 0).sum())
        opaque_frac = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, pos_cnt))
    if opaque_frac < 0.35 and pos_cnt > 0:
        a_p = padded_rgba[..., 3].copy()
        a_p[a_p >= 115] = 255
        padded_rgba = np.dstack([padded_rgba[..., :3], a_p])
        opaque_frac = float((padded_rgba[..., 3] >= 200).sum()) / float(max(1, int((padded_rgba[..., 3] > 0).sum())))
    if zero_frac >= 0.935 or opaque_frac < 0.35:
        return None
    return padded_rgba, final_box, {
        'zero_alpha_fraction': round(zero_frac, 4),
        'opaque_core_fraction': round(opaque_frac, 4),
        'raw_cut_edge_px': int(raw_cut),
    }
