"""Render native parent surfaces for widget reconstruction."""
from __future__ import annotations
from ..core.color_lab import hex_to_rgb
from PIL import Image
from PIL import ImageDraw
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..core.geometry import inter_area as _inter_area_box
import cv2
import math
import numpy as np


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
