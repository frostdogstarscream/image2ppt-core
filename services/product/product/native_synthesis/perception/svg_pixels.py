"""Decode and validate SVG pixels shared by matching and asset recovery."""
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image


NUM = r'[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?'


def _require_fitz():
    try:
        import fitz
        return fitz
    except ImportError:
        return None


def _view(root):
    values = list(map(float, re.findall(NUM, root.get('viewBox', f"0 0 {root.get('width', '0')} {root.get('height', '0')}"))))
    if len(values) != 4 or not all(np.isfinite(values)) or min(values[2:]) <= 0:
        raise ValueError('Invalid SVG dimensions')
    return values


def _strip_border_bg_rgba(rgba: np.ndarray, src_crop: np.ndarray) -> np.ndarray:
    """If a sprite-sheet cell kept an opaque rectangular tile matching src_crop's border, make border-connected bg transparent."""
    import cv2
    h, w = rgba.shape[:2]
    if h < 8 or w < 8:
        return rgba
    alpha = rgba[:, :, 3]
    border_a = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    if float(np.mean(border_a >= 200)) < 0.45:
        return rgba
    src_border = np.concatenate([src_crop[0, :], src_crop[-1, :], src_crop[:, 0], src_crop[:, -1]]).astype(np.float32)
    bg_med = np.median(src_border, axis=0)
    diff = np.max(np.abs(rgba[:, :, :3].astype(np.float32) - bg_med[None, None, :]), axis=2)
    bg_like = ((diff <= 20.0) & (alpha >= 128)).astype(np.uint8)
    nlab, labels = cv2.connectedComponents(bg_like, connectivity=8)
    if nlab <= 1:
        return rgba
    border_lbls = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))) - {0}
    if not border_lbls:
        return rgba
    out = rgba.copy()
    kill = np.isin(labels, list(border_lbls))
    if float(np.mean(~kill & (out[:, :, 3] >= 180))) >= 0.04:
        out[:, :, 3][kill] = 0
    return out


def rasterize_svg(svg, width, height):
    _view(ET.fromstring(svg))
    fitz = _require_fitz()
    if fitz is None:
        raise RuntimeError('PyMuPDF unavailable; retain PNG')
    with fitz.open(stream=svg.encode(),filetype='svg') as document:
        page=document[0]
        if min(page.rect.width, page.rect.height, width, height) <= 0:
            raise ValueError('Invalid raster dimensions')
        pix=page.get_pixmap(matrix=fitz.Matrix(width*4/page.rect.width,height*4/page.rect.height),alpha=True)
        rgba=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,4).copy()
        # MuPDF produces premultiplied samples; Pillow expects straight alpha.
        alpha=rgba[:,:,3].astype(float); rgb=rgba[:,:,:3].astype(float)
        rgba[:,:,:3]=np.minimum(255,np.divide(rgb*255,alpha[:,:,None],out=np.zeros_like(rgb),where=alpha[:,:,None]>0)).astype(np.uint8)
        return np.array(Image.fromarray(rgba).resize((width,height),Image.Resampling.LANCZOS))
