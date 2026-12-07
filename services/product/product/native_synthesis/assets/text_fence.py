"""Pixel ownership barriers between editable text and extracted icons."""
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from types import SimpleNamespace
from ...materialize import digest


def claimed_text_fence_mask(h, w, bp, measured, anchor_pack, masks, suppressed_text_ids):
    fence = np.zeros((h, w), dtype=bool)
    nodes = {n['id']: n for n in (measured or {}).get('text_nodes', [])}
    protected = [a.bbox for a in bp.visual_assets if a.asset_kind in ('logo', 'embedded_ui')]
    ocr = {line.id: line for line in getattr(anchor_pack, 'ocr_lines', [])}
    blocks = list(bp.text_blocks)
    known = {block.id for block in blocks}
    blocks.extend(SimpleNamespace(id=key, intrinsic=node.get('intrinsic', False), bbox=node['bbox'], ocr_ids=node.get('ocr_ids', []))
                  for key, node in nodes.items() if key not in known and node.get('bbox'))
    for block in blocks:
        if block.intrinsic or block.id in suppressed_text_ids:
            continue
        node = nodes.get(block.id, {})
        box = node.get('source_text_bbox') or node.get('clean_bbox') or block.bbox
        x, y, width, height = box
        if any(px <= x and py <= y and px + pw >= x + width and py + ph >= y + height
               for px, py, pw, ph in protected):
            continue
        x0, y0 = min(w, max(0, int(x))), min(h, max(0, int(y)))
        x1, y1 = min(w, max(0, int(np.ceil(x + width)))), min(h, max(0, int(np.ceil(y + height))))
        if x1 <= x0 or y1 <= y0:
            continue
        stroke = np.zeros((h, w), dtype=np.uint8)
        keys = [block.id, 'ink:' + block.id]
        for oid in getattr(block, 'ocr_ids', []):
            line = ocr.get(oid)
            keys.extend([oid, 'ink:' + oid, getattr(line, 'ink_mask_ref', None)])
        found = False
        for key in keys:
            mask = (masks or {}).get(key)
            if isinstance(mask, np.ndarray) and mask.shape == (h, w):
                stroke[y0:y1, x0:x1] |= mask[y0:y1, x0:x1].astype(np.uint8)
                found = True
        if not found:
            union = (masks or {}).get('fg_ink_union')
            if isinstance(union, np.ndarray) and union.shape == (h, w):
                stroke[y0:y1, x0:x1] = union[y0:y1, x0:x1]
                found = bool(stroke.any())
        if found:
            fence |= cv2.dilate(stroke, np.ones((3, 3), np.uint8)).astype(bool)
        else:
            left, top = max(0, int(x) + 1), max(0, int(y) + 1)
            right, bottom = min(w, max(0, int(np.ceil(x + width)) - 1)), min(h, max(0, int(np.ceil(y + height)) - 1))
            if right > left and bottom > top:
                fence[top:bottom, left:right] = True
    return fence


def icon_fence(fence, seed):
    result = fence.copy()
    x, y, width, height = seed
    h, w = fence.shape
    result[min(h, max(0, int(y) - 2)):min(h, max(0, int(np.ceil(y + height)) + 2)),
           min(w, max(0, int(x) - 2)):min(w, max(0, int(np.ceil(x + width)) + 2))] = False
    return result


def fence_rgba(rgba, box, fence):
    x, y, width, height = map(int, box)
    rgba = rgba.copy()
    if rgba.shape != (height, width, 4):
        raise ValueError('RGBA dimensions must match the asset bbox')
    h, w = fence.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + width), min(h, y + height)
    if x1 > x0 and y1 > y0:
        rgba[y0-y:y1-y, x0-x:x1-x, 3][fence[y0:y1, x0:x1]] = 0
    ys, xs = np.nonzero(rgba[..., 3])
    if len(xs) and min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) >= 6:
        left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        return rgba[top:bottom, left:right], [x + int(left), y + int(top), int(right-left), int(bottom-top)]
    return rgba, list(box)


def fence_extracted_icons(assets, seeds, fence, directory):
    for asset in assets:
        if asset.get('asset_kind') != 'icon' or asset['id'] not in seeds:
            continue
        path = directory / Path(asset['path']).name
        with Image.open(path) as image:
            original = np.array(image.convert('RGBA'))
        barrier = icon_fence(fence, seeds[asset['id']])
        x, y, w, h = map(int, asset['bbox'])
        if x >= 0 and y >= 0 and not barrier[y:y+h, x:x+w].any():
            continue
        rgba, box = fence_rgba(original, asset['bbox'], barrier)
        if box == list(asset['bbox']) and np.array_equal(original, rgba):
            continue
        Image.fromarray(rgba).save(path)
        asset.update(bbox=box, sha256=digest(path))
        # A vector sibling still contains the pre-fence pixels.
        asset.pop('svg_path', None)
        path.with_suffix('.svg').unlink(missing_ok=True)
