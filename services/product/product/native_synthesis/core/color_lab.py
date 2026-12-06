"""core / color_lab implementation."""
from __future__ import annotations
from ..contracts import ThemePaletteSpec
from collections.abc import Sequence
import colorsys
import cv2
import math
import numpy as np

def rgb_to_hex(rgb: Sequence[float] | np.ndarray) -> str:
    """Format an RGB triplet in [0, 255] as an uppercase 6-hex string."""
    vals = [max(0, min(255, int(round(float(v))))) for v in list(rgb)[:3]]
    return f'{vals[0]:02X}{vals[1]:02X}{vals[2]:02X}'

def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Parse a 6-hex string into an (R, G, B) uint8 tuple."""
    s = (hex_str or 'FFFFFF').strip().lstrip('#')
    if len(s) != 6:
        return (255, 255, 255)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))

def rgb_to_lab(rgb: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert sRGB in [0, 255] of arbitrary shape (..., 3) to CIE L*a*b* float32
    (L* in [0, 100], a* in [-127, 127], b* in [-127, 127])."""
    arr = np.asarray(rgb, dtype=np.float32)
    orig_shape = arr.shape
    if orig_shape[-1] != 3:
        raise ValueError(f'Expected trailing channel dim 3, got {orig_shape}')
    if arr.size == 0:
        return np.empty(orig_shape, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] <= 32760 and arr.shape[1] <= 32760:
        return cv2.cvtColor(np.clip(arr / 255.0, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    flat = np.clip(arr.reshape(-1, 1, 3) / 255.0, 0.0, 1.0)
    if flat.shape[0] <= 32760:
        return cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).reshape(orig_shape)
    parts = [cv2.cvtColor(flat[i:i + 32760], cv2.COLOR_RGB2LAB) for i in range(0, flat.shape[0], 32760)]
    return np.concatenate(parts, axis=0).reshape(orig_shape)

def lab_to_rgb(lab: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convert CIE L*a*b* float32 (..., 3) back to uint8 sRGB [0, 255]."""
    arr = np.asarray(lab, dtype=np.float32)
    orig_shape = arr.shape
    if orig_shape[-1] != 3:
        raise ValueError(f'Expected trailing channel dim 3, got {orig_shape}')
    if arr.size == 0:
        return np.empty(orig_shape, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[0] <= 32760 and arr.shape[1] <= 32760:
        rgb01 = cv2.cvtColor(arr, cv2.COLOR_LAB2RGB)
    else:
        flat = arr.reshape(-1, 1, 3)
        if flat.shape[0] <= 32760:
            rgb01 = cv2.cvtColor(flat, cv2.COLOR_LAB2RGB).reshape(orig_shape)
        else:
            parts = [cv2.cvtColor(flat[i:i + 32760], cv2.COLOR_LAB2RGB) for i in range(0, flat.shape[0], 32760)]
            rgb01 = np.concatenate(parts, axis=0).reshape(orig_shape)
    return np.clip(np.rint(rgb01 * 255.0), 0.0, 255.0).astype(np.uint8)

def lab_chroma(lab: np.ndarray) -> np.ndarray:
    """Return CIE C*ab chroma sqrt(a*^2 + b*^2) for Lab array (..., 3)."""
    arr = np.asarray(lab, dtype=np.float32)
    return np.hypot(arr[..., 1], arr[..., 2])

def delta_e_cie2000(lab1: np.ndarray | Sequence[float], lab2: np.ndarray | Sequence[float]) -> np.ndarray:
    """Vectorized CIEDE2000 (kL=kC=kH=1) supporting arbitrary broadcastable shapes (..., 3)."""
    a = np.asarray(lab1, dtype=np.float32)
    b = np.asarray(lab2, dtype=np.float32)
    b_shape = np.broadcast_shapes(a.shape, b.shape)
    out_shape = b_shape[:-1]
    if 0 in out_shape:
        return np.empty(out_shape, dtype=np.float32)
    a_bc = np.broadcast_to(a, b_shape)
    b_bc = np.broadcast_to(b, b_shape)
    L1, a1, b1 = a_bc[..., 0], a_bc[..., 1], a_bc[..., 2]
    L2, a2, b2 = b_bc[..., 0], b_bc[..., 1], b_bc[..., 2]
    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    cbar = 0.5 * (c1 + c2)
    cbar7 = cbar ** 7
    c25_7 = np.float32(25.0 ** 7)
    g = 0.5 * (1.0 - np.sqrt(cbar7 / (cbar7 + c25_7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = c2p - c1p
    c_prod = c1p * c2p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(c_prod == 0.0, 0.0, dh)
    dHp = 2.0 * np.sqrt(np.maximum(0.0, c_prod)) * np.sin(np.radians(0.5 * dh))
    Lbar = 0.5 * (L1 + L2)
    Cbar = 0.5 * (c1p + c2p)
    hsum = h1p + h2p
    hbar = np.where(
        np.abs(h1p - h2p) > 180.0,
        np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0)),
        0.5 * hsum,
    )
    hbar = np.where(c_prod == 0.0, hsum, hbar)
    t = (
        1.0
        - 0.17 * np.cos(np.radians(hbar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbar))
        + 0.32 * np.cos(np.radians(3.0 * hbar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbar - 63.0))
    )
    l50_sq = (Lbar - 50.0) ** 2
    sl = 1.0 + (0.015 * l50_sq) / np.sqrt(20.0 + l50_sq)
    sc = 1.0 + 0.045 * Cbar
    sh = 1.0 + 0.015 * Cbar * t
    Cbar7 = Cbar ** 7
    rt = (
        -2.0
        * np.sqrt(Cbar7 / (Cbar7 + c25_7))
        * np.sin(np.radians(60.0 * np.exp(-(((hbar - 275.0) / 25.0) ** 2))))
    )
    de_sq = (dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh)
    return np.sqrt(np.maximum(0.0, de_sq)).astype(np.float32)

def delta_e_rgb(rgb1: np.ndarray | Sequence[float], rgb2: np.ndarray | Sequence[float]) -> np.ndarray:
    """Convenience CIEDE2000 between two sRGB [0, 255] arrays/triplets."""
    return delta_e_cie2000(rgb_to_lab(rgb1), rgb_to_lab(rgb2))

def parse_hex(h: str | None) -> tuple[int, int, int] | None:
    if not h:
        return None
    s = str(h).strip().lstrip('#')
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None

def rel_lum(rgb: Sequence[float]) -> float:
    def _c(u: float) -> float:
        u = max(0.0, min(1.0, float(u) / 255.0))
        return u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4
    return 0.2126 * _c(rgb[0]) + 0.7152 * _c(rgb[1]) + 0.0722 * _c(rgb[2])

def contrast_ratio(c1: Sequence[float], c2: Sequence[float]) -> float:
    l1, l2 = _rel_lum(c1), _rel_lum(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)

def surface_chroma_cstar(rgb: Sequence[float] | np.ndarray) -> float:
    lab = rgb_to_lab(np.asarray(rgb, dtype=np.float32)[:3])
    return float(lab_chroma(lab))

def hls_shift(
    rgb: tuple[float, float, float] | list[float] | np.ndarray,
    dl: float = 0.0,
    ds: float = 0.0,
    *,
    min_l: float = 0.0,
    max_l: float = 1.0,
    min_s: float = 0.0,
    max_s: float = 1.0,
) -> str:
    """Shift HLS lightness/saturation while locking `ds = 0` when CIELAB `C* < 6.0`
    so neutral whites, slates, and charcoals never acquire colour tint."""
    vals = [max(0.0, min(255.0, float(v))) for v in list(rgb)[:3]]
    c_star = _surface_chroma_cstar(vals)
    r, g, b = vals[0] / 255.0, vals[1] / 255.0, vals[2] / 255.0
    h, l_val, s_val = colorsys.rgb_to_hls(r, g, b)
    l2 = max(min_l, min(max_l, l_val + dl))
    if c_star < 6.0:
        # Lock chroma strictly: preserve neutral gray/black/white without saturation drift
        s2 = s_val if c_star >= 2.5 else 0.0
    else:
        s2 = max(min_s, min(max_s, s_val + ds))
    rr, gg, bb = colorsys.hls_to_rgb(h, l2, s2)
    return _rgb_to_hex((rr * 255.0, gg * 255.0, bb * 255.0))

def blend_hex(c1: str, c2: str, w2: float = 0.5) -> str:
    p1 = _parse_hex(c1) or (255, 255, 255)
    p2 = _parse_hex(c2) or (255, 255, 255)
    w1 = 1.0 - w2
    return rgb_to_hex((p1[0] * w1 + p2[0] * w2, p1[1] * w1 + p2[1] * w2, p1[2] * w1 + p2[2] * w2))

def adjust_ink_for_contrast_lab(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
    min_cr: float,
    polarity: int,
    theme: ThemePaletteSpec | None = None,
) -> tuple[int, int, int]:
    """Adjust ONLY CIELAB `L*` along `polarity` (`+1` lighter, `-1` darker) preserving
    source hue/chroma `(a*, b*)`; fall back to `theme.measured_light_ink`/`measured_dark_ink`
    only if `min_cr` is unreachable along `polarity`."""
    if _contrast_ratio(fg_rgb, bg_rgb) >= min_cr:
        return fg_rgb
    fg_lab = rgb_to_lab(np.asarray(fg_rgb, dtype=np.float32))
    L0, a0, b0 = float(fg_lab[0]), float(fg_lab[1]), float(fg_lab[2])
    if math.hypot(a0, b0) < 4.5:
        a0, b0 = 0.0, 0.0
    target_L = 99.5 if polarity >= 0 else 2.0
    best_rgb: tuple[int, int, int] | None = None
    for step_i in range(1, 25):
        u = step_i / 24.0
        L_cand = L0 + (target_L - L0) * u
        rgb_arr = lab_to_rgb(np.array([L_cand, a0, b0], dtype=np.float32))
        cand = (int(rgb_arr[0]), int(rgb_arr[1]), int(rgb_arr[2]))
        if _contrast_ratio(cand, bg_rgb) >= min_cr:
            best_rgb = cand
            break
    if best_rgb is not None:
        return best_rgb
    pure_light = (255, 255, 255)
    theme_dark = _parse_hex(theme.measured_dark_ink if theme else '1F2937') or (31, 41, 55)
    pure_dark = theme_dark if _rel_lum(theme_dark) <= 0.08 else (23, 32, 46)
    # A measured light glyph on mid-tone artwork can have legitimate contrast
    # below the target even in pure white. Preserve the source polarity.
    if polarity >= 0:
        return pure_light
    return pure_dark if _rel_lum(pure_dark) < _rel_lum(bg_rgb) else (0, 0, 0)

def contrast_ratio_rgb(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    def _lin(c: float) -> float:
        u = max(0.0, min(1.0, c / 255.0))
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4
    l1 = 0.2126 * _lin(rgb1[0]) + 0.7152 * _lin(rgb1[1]) + 0.0722 * _lin(rgb1[2])
    l2 = 0.2126 * _lin(rgb2[0]) + 0.7152 * _lin(rgb2[1]) + 0.0722 * _lin(rgb2[2])
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)

_contrast_ratio = contrast_ratio

_parse_hex = parse_hex

_rel_lum = rel_lum

_rgb_to_hex = rgb_to_hex

_surface_chroma_cstar = surface_chroma_cstar
