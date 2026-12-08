"""Independent page scorecard for delivered PPTX files.

The scorecard inspects the delivered OOXML package directly (no SlideIR or
SceneGraph trust), optionally compares an actual Office render with the source
image, and optionally measures native text against an independent OCR
inventory. It produces measurements only; it never grants erase authority or
changes any product decision.

Ownership classes per visible pixel (top-most object in z order wins, transparent
picture pixels fall through):
  text        native text frame (frame area, not ink)
  shape       native non-text shape
  table/chart native graphic frame
  asset       picture with meaningful transparency (movable graphic)
  opaque_picture opaque picture smaller than the page (region crop or opaque container layer)
  duplicate_picture opaque picture whose pixels still exist unchanged in the plate beneath
              (e.g. MOVE_UNSAFE region crop); visually faithful but not counted as editable
  plate       page-sized picture (source-plate / raster backing)
  background  slide background only
"""
from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import io
import json
import math
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from PIL import Image

SCHEMA = 'PageScorecard/2'
NS = {
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
}
CLASSES = ('background', 'plate', 'duplicate_picture', 'opaque_picture', 'asset', 'shape', 'table', 'chart', 'text')
EDITABLE = ('shape', 'table', 'chart', 'text')
NATIVE_EDITABLE = EDITABLE
MOVABLE_RASTER = ('asset', 'opaque_picture')
PLATE_AREA_FRACTION = 0.90
TRANSPARENT_FRACTION = 0.02
NUMERIC_FIELD = re.compile(r'[+-]?\d+(?:[.,]\d+)*[%％]?')


def _q(tag: str) -> str:
    prefix, name = tag.split(':')
    return '{%s}%s' % (NS[prefix], name)


def _resolve(base_folder: str, target: str) -> str:
    if target.startswith('/'):
        return posixpath.normpath(target.lstrip('/'))
    return posixpath.normpath(posixpath.join(base_folder, target))


def _slide_parts(archive: zipfile.ZipFile) -> list[str]:
    pres = ET.fromstring(archive.read('ppt/presentation.xml'))
    rels = ET.fromstring(archive.read('ppt/_rels/presentation.xml.rels'))
    targets = {r.get('Id'): r.get('Target') for r in rels.findall('rel:Relationship', NS)}
    parts = []
    id_list = pres.find('p:sldIdLst', NS)
    for sld in (list(id_list) if id_list is not None else []):
        target = targets[sld.get(_q('r:id'))]
        parts.append(_resolve('ppt', target))
    return parts


def _slide_size(archive: zipfile.ZipFile) -> tuple[int, int]:
    pres = ET.fromstring(archive.read('ppt/presentation.xml'))
    size = pres.find('p:sldSz', NS)
    return int(size.get('cx')), int(size.get('cy'))


def _part_rels(archive: zipfile.ZipFile, part: str) -> dict[str, str]:
    folder, name = posixpath.split(part)
    rel_file = posixpath.join(folder, '_rels', name + '.rels')
    if rel_file not in archive.namelist():
        return {}
    rels = ET.fromstring(archive.read(rel_file))
    return {r.get('Id'): _resolve(folder, r.get('Target'))
            for r in rels.findall('rel:Relationship', NS)}


def _xfrm(element) -> tuple[float, float, float, float] | None:
    xfrm = None
    for path in ('p:spPr/a:xfrm', 'p:xfrm', 'p:grpSpPr/a:xfrm'):
        xfrm = element.find(path, NS)
        if xfrm is not None:
            break
    if xfrm is None:
        return None
    off, ext = xfrm.find('a:off', NS), xfrm.find('a:ext', NS)
    if off is None or ext is None:
        return None
    return float(off.get('x')), float(off.get('y')), float(ext.get('cx')), float(ext.get('cy'))


def _text_of(element) -> str:
    body = element.find('p:txBody', NS)
    if body is None:
        return ''
    paragraphs = []
    for para in body.findall('a:p', NS):
        paragraphs.append(''.join(t.text or '' for t in para.iter(_q('a:t'))))
    return '\n'.join(paragraphs).strip()


def _table_fields(element, record):
    table = element.find('.//a:tbl', NS)
    if table is None:
        return []
    widths = [int(c.get('w',0)) for c in table.findall('a:tblGrid/a:gridCol',NS)]
    rows = table.findall('a:tr',NS)
    heights = [int(r.get('h',0)) for r in rows]
    if not widths or not rows or min(widths+heights)<=0:
        return []
    x,y,w,h = record['bbox']
    xs = x+np.cumsum([0]+widths)*w/sum(widths)
    ys = y+np.cumsum([0]+heights)*h/sum(heights)
    cells=[]
    for r,row in enumerate(rows):
        for c,cell in enumerate(row.findall('a:tc',NS)):
            if c>=len(widths) or any(cell.get(k) in ('1','true') for k in ('vMerge','hMerge')):
                continue
            right=min(c+int(cell.get('gridSpan',1)),len(widths))
            bottom=min(r+int(cell.get('rowSpan',1)),len(heights))
            value='\n'.join(''.join(t.text or '' for t in p.iter(_q('a:t')))
                            for p in cell.findall('a:txBody/a:p',NS))
            if value:
                cells.append({'name':f"{record['name']}[{r+1},{c+1}]",'text':value,
                              'bbox':[xs[c],ys[r],xs[right]-xs[c],ys[bottom]-ys[r]]})
    return cells


def _bar_chart_labels(archive, relationships, element, record):
    """Visible row labels in the single-series horizontal chart emitted by the compiler."""
    link = element.find('.//c:chart', NS)
    part = relationships.get(link.get(_q('r:id'))) if link is not None else None
    if not part or part not in archive.namelist():
        return []
    plot = ET.fromstring(archive.read(part)).find('.//c:plotArea', NS)
    if plot is None:
        return []
    bars = plot.find('c:barChart', NS)
    axis = plot.find('c:catAx', NS)
    if bars is None or axis is None or bars.find("c:barDir[@val='bar']", NS) is None:
        return []
    series = bars.findall('c:ser', NS)
    if len(series) != 1:
        return []
    ser = series[0]
    cat_cache = ser.find('c:cat/c:strRef/c:strCache', NS)
    if cat_cache is None:
        return []
    categories = {int(pt.get('idx')): pt.findtext('c:v', '', NS) for pt in cat_cache.findall('c:pt', NS)}
    if set(categories) != set(range(len(categories))) or not categories:
        return []
    labels = bars.find('c:dLbls', NS)
    reverse = axis.find("c:scaling/c:orientation[@val='maxMin']", NS) is not None
    visible_axis = axis.find("c:delete[@val='1']", NS) is None and axis.find("c:tickLblPos[@val='none']", NS) is None
    values = {}
    if labels is not None and labels.find("c:showVal[@val='1']", NS) is not None and labels.find('c:dLbl', NS) is None:
        fmt = labels.find('c:numFmt', NS)
        from .native_synthesis.data_graphics import format_chart_number

        code = fmt.get('formatCode', '') if fmt is not None else 'General'
        for point in ser.findall('c:val/c:numRef/c:numCache/c:pt', NS):
            try:
                display = format_chart_number(float(point.findtext('c:v', '', NS)), code)
                idx = int(point.get('idx'))
            except (ValueError, TypeError):
                continue
            if display is not None:
                values[idx] = display
    x, y, width, height = record['bbox']
    manual = plot.find('c:layout/c:manualLayout', NS)
    if manual is not None:
        top, fraction = manual.find('c:y', NS), manual.find('c:h', NS)
        if top is not None and fraction is not None and manual.find("c:hMode[@val='factor']", NS) is not None:
            y += height * float(top.get('val'))
            height *= float(fraction.get('val'))
    step = height / len(categories)
    result = []
    for idx, category in categories.items():
        row = idx if reverse else len(categories) - 1 - idx
        for role, text in (('category', category if visible_axis else ''), ('value', values.get(idx))):
            if text:
                result.append({'name': f"{record['name']}[{idx+1},{role}]", 'text': text,
                               'bbox': [x, y + row*step, width, step], 'exact_only': True})
    return result


def _native_fields(objects):
    return [o for o in objects if o['class']=='text'] + [
        cell for o in objects if o['class']=='table' for cell in o.get('cells',())] + [
        label for o in objects if o['class']=='chart' for label in o.get('chart_labels', ())]


def _walk(tree, transform, axis_aligned=True):
    """Yield objects in drawing order with their frame and axis-alignment certainty."""
    sx, sy, ox, oy = transform
    for child in tree:
        tag = child.tag.split('}')[-1]
        if tag == 'grpSp':
            gx = child.find('p:grpSpPr/a:xfrm', NS)
            if gx is None:
                yield from _walk(child, transform, axis_aligned)
                continue
            off, ext = gx.find('a:off', NS), gx.find('a:ext', NS)
            choff, chext = gx.find('a:chOff', NS), gx.find('a:chExt', NS)
            if None in (off, ext, choff, chext):
                yield from _walk(child, transform, False)
                continue
            kx = float(ext.get('cx')) / max(1.0, float(chext.get('cx')))
            ky = float(ext.get('cy')) / max(1.0, float(chext.get('cy')))
            nx = float(off.get('x')) - float(choff.get('x')) * kx
            ny = float(off.get('y')) - float(choff.get('y')) * ky
            simple = not any(gx.get(attr, '0') not in ('0', 'false') for attr in ('rot', 'flipH', 'flipV'))
            yield from _walk(child, (sx * kx, sy * ky, ox + sx * nx, oy + sy * ny), axis_aligned and simple)
            continue
        if tag not in ('sp', 'pic', 'graphicFrame', 'cxnSp'):
            continue
        box = _xfrm(child)
        if box is None:
            continue
        x, y, w, h = box
        emu = (ox + sx * x, oy + sy * y, sx * w, sy * h)
        xfrm = child.find('p:spPr/a:xfrm', NS)
        aligned = axis_aligned and (xfrm is None or all(
            xfrm.get(attr, '0') in ('0', 'false') for attr in ('rot', 'flipH', 'flipV')
        ))
        if tag == 'pic':
            yield child, 'picture', emu, aligned
        elif tag == 'graphicFrame':
            uri = ''
            data = child.find('a:graphic/a:graphicData', NS)
            if data is not None:
                uri = data.get('uri', '')
            yield child, 'table' if uri.endswith('/table') else 'chart', emu, aligned
        elif tag == 'cxnSp':
            yield child, 'shape', emu, aligned
        else:
            yield child, 'text' if _text_of(child) else 'shape', emu, aligned


def _picture_pixels(archive, rels, element, size_px):
    blip = element.find('p:blipFill/a:blip', NS)
    if blip is None:
        return None
    target = rels.get(blip.get(_q('r:embed')))
    if not target or target not in archive.namelist():
        return None
    image = Image.open(io.BytesIO(archive.read(target)))
    image.load()
    rgba = image.convert('RGBA')
    src = element.find('p:blipFill/a:srcRect', NS)
    if src is not None:
        w, h = rgba.size
        l, t = int(src.get('l', 0)), int(src.get('t', 0))
        r, b = int(src.get('r', 0)), int(src.get('b', 0))
        box = (round(w * l / 1e5), round(h * t / 1e5), round(w * (1 - r / 1e5)), round(h * (1 - b / 1e5)))
        if box[2] > box[0] and box[3] > box[1]:
            rgba = rgba.crop(box)
    tw, th = max(1, size_px[0]), max(1, size_px[1])
    return np.asarray(rgba.resize((tw, th), Image.BILINEAR))


def _shape_is_opaque_occluder(element) -> bool:
    """Return True if a PPTX <p:sp> has an opaque fill (alpha >= 75%) capable of occluding lower layers."""
    sp_pr = element.find('p:spPr', NS)
    if sp_pr is not None:
        if sp_pr.find('a:noFill', NS) is not None:
            return False
        sf = sp_pr.find('a:solidFill', NS)
        if sf is not None:
            for ch in sf:
                al = ch.find('a:alpha', NS)
                if al is not None:
                    try:
                        if int(al.get('val', '100000')) < 75000:
                            return False
                    except ValueError:
                        pass
            return True
        gf = sp_pr.find('a:gradFill', NS)
        if gf is not None:
            alphas = []
            for gs in gf.findall('.//a:gs', NS):
                al = gs.find('.//a:alpha', NS)
                if al is not None:
                    try:
                        alphas.append(int(al.get('val', '100000')))
                    except ValueError:
                        pass
            if alphas and max(alphas) < 75000:
                return False
            return True
    style = element.find('p:style', NS)
    if style is not None:
        fref = style.find('a:fillRef', NS)
        if fref is not None and str(fref.get('idx', '0')) != '0':
            return True
    return False


def read_office_text_layout(render, index, image_size, file_hash, *, require_png=True):
    """Accept line bounds only from the same Office deck, slide, canvas and render."""
    receipt = Path(render).parent / f'page-{index:02d}-text.json'
    if not receipt.is_file():
        return None
    try:
        data = json.loads(receipt.read_text(encoding='utf-8'))
        if (
            data.get('pptx_sha256') != file_hash
            or data.get('slide') != index
            or data.get('source_px') != list(image_size)
        ):
            return None
        if require_png or 'png_sha256' in data:
            if data.get('png_sha256') != hashlib.sha256(Path(render).read_bytes()).hexdigest():
                return None
        objects = {}
        for oid, obj in data['objects'].items():
            boxes = []
            for line in obj['lines']:
                left, top, right, bottom = (float(line[k]) for k in ('left', 'top', 'right', 'bottom'))
                if all(math.isfinite(v) for v in (left, top, right, bottom)) and right > left and bottom > top:
                    boxes.append([left, top, right - left, bottom - top])
            if boxes:
                objects[oid] = boxes
        return objects
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None


def text_layout_conflicts(frames, lines, containers):
    """Use ink line rectangles when available; otherwise require strong frame overlap."""
    conflicts, overflow = [], []
    items = list(frames.items())
    lines = lines or {}
    for index, (name, frame) in enumerate(items):
        rows = lines.get(name) or [frame]
        for other, other_frame in items[:index]:
            observed = bool(lines.get(name) and lines.get(other))
            for a in rows:
                hit = False
                for b in lines.get(other) or [other_frame]:
                    area = _overlap(a, b)
                    smaller = min(a[2] * a[3], b[2] * b[3])
                    if smaller <= 0 or area < max(16, smaller * (0.22 if observed else 0.45)):
                        continue
                    # A containing layout slot can include another text's empty margins.
                    if not observed and area >= smaller * 0.98 and list(a) != list(b):
                        continue
                    if min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) >= max(3, 0.25 * min(a[3], b[3])):
                        hit = True
                        break
                if hit:
                    conflicts.append([other, name])
                    break
        if name in containers:
            x, y, w, h = containers[name]
            for rx, ry, rw, rh in rows:
                excess = max(x - rx, y - ry, rx + rw - x - w, ry + rh - y - h)
                if excess > max(6, min(12, 0.25 * rh)) and _overlap([x, y, w, h], [rx, ry, rw, rh]) < 0.85 * rw * rh:
                    overflow.append(name)
                    break
    return {
        'text_on_text_overlap_count': len(conflicts),
        'text_on_text_overlap_pairs': conflicts,
        'severe_card_overflow_count': len(overflow),
        'severe_card_overflow_names': overflow,
    }


def _duplicate_backing(plate, box, pixels=None, shape=None, source=None):
    """Compare visible foreground ink with the backing, excluding locally neutral pixels."""
    x, y, w, h = box
    height, width = plate.shape[:2]
    lx, ty, rx, by = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if rx <= lx or by <= ty:
        return False
    ring = [
        plate[max(0, ty - 6) : ty, lx:rx],
        plate[by : by + 6, lx:rx],
        plate[ty:by, max(0, lx - 6) : lx],
        plate[ty:by, rx : rx + 6],
    ]
    outside = np.concatenate([part.reshape(-1, 3) for part in ring])
    if len(outside) < 16:
        return False
    backdrop = np.median(outside, axis=0)
    under = plate[ty:by, lx:rx].astype(np.int16)
    if pixels is not None:
        crop = pixels[ty - y : by - y, lx - x : rx - x]
        opaque = crop[..., 3] >= 220
        if opaque.sum() < 400:
            return False
        ink = crop[..., :3].astype(np.int16)
        # Texture across opaque pixels also distinguishes subtle artwork from a plain card.
        cutoff = 14 if ink[opaque].std(axis=0).max() >= 14 else 24
        contrast = opaque & (np.abs(ink - backdrop).mean(axis=2) >= cutoff)
        return (
            contrast.sum() >= 32 and (np.abs(ink[contrast] - under[contrast]).max(axis=1) <= 6).mean() >= 0.65
        )
    if min(w, h) < 32:
        return False
    solid = shape.find('p:spPr/a:solidFill/a:srgbClr', NS)
    gradient = shape.find('p:spPr/a:gradFill', NS)
    stops = [(0.0, solid)] if solid is not None else []
    if gradient is not None:
        linear = gradient.find('a:lin', NS)
        if linear is None:
            return False
        stops = [
            (int(stop.get('pos')) / 100000, stop.find('a:srgbClr', NS))
            for stop in gradient.findall('a:gsLst/a:gs', NS)
        ]
    if not stops or any(
        color is None or any(t.tag != _q('a:alpha') or int(t.get('val', 0)) < 98000 for t in color)
        for _, color in stops
    ):
        return False
    colours = np.array([list(bytes.fromhex(color.get('val'))) for _, color in stops])
    # Use the central part of the shape, avoiding curved corners and its antialiased outline.
    xs = (np.arange(lx, rx) - x + 0.5) / w
    ys = (np.arange(ty, by) - y + 0.5) / h
    core = (ys[:, None] >= 0.18) & (ys[:, None] <= 0.82) & (xs >= 0.16) & (xs <= 0.84)
    if len(stops) == 1:
        expected = colours[0]
    else:
        angle = np.deg2rad(int(linear.get('ang', 0)) / 60000.0)
        dx, dy = np.cos(angle), np.sin(angle)
        pos = 0.5 + ((xs - 0.5) * dx + (ys[:, None] - 0.5) * dy) / (abs(dx) + abs(dy))
        expected = np.stack([np.interp(pos, [p for p, _ in stops], values) for values in colours.T], axis=2)
    contrasted = core & (np.abs(expected - backdrop).mean(axis=-1) >= 35)
    if contrasted.sum() < max(32, 0.7 * core.sum()):
        return False
    matches = np.abs(under - expected).mean(axis=-1) <= 12
    if source is not None:
        src = source[ty:by, lx:rx].astype(np.int16)
        matches |= (np.abs(under - src).max(axis=2) <= 6) & (np.abs(src - expected).mean(axis=2) <= 24)
    return matches[contrasted].mean() >= 0.70


def inspect_pptx(pptx: str | Path, canvas: tuple[int, int], slide: int = 1, *, office_lines=None, source=None, index_by_z=False) -> dict:
    """Return z-ordered objects and a per-pixel ownership class map at canvas size."""
    width, height = canvas
    with zipfile.ZipFile(pptx) as archive:
        parts = _slide_parts(archive)
        if not 1 <= slide <= len(parts):
            raise ValueError(f'slide {slide} not present (slides={len(parts)})')
        part = parts[slide - 1]
        cx, cy = _slide_size(archive)
        kx, ky = width / cx, height / cy
        rels = _part_rels(archive, part)
        root = ET.fromstring(archive.read(part))
        tree = root.find('p:cSld/p:spTree', NS)
        owner = np.zeros((height, width), np.uint8)  # index into CLASSES; 0 background
        owner_z = np.full((height, width), -1, np.int32)
        opaque_z = np.full((height, width), -1, np.int32)
        objects = []
        plate_rgb = None
        duplicate_backing = []
        bg_blip = root.find('p:cSld/p:bg/p:bgPr/a:blipFill/a:blip', NS)
        if bg_blip is not None:
            target = rels.get(bg_blip.get(_q('r:embed')))
            if target and target in archive.namelist():
                with Image.open(io.BytesIO(archive.read(target))) as bg:
                    plate_rgb = np.asarray(bg.convert('RGB').resize((width,height), Image.BILINEAR))
        nogrp_lock_count = sum(
            1 for elem in tree.iter()
            if elem.tag.split('}')[-1] in ('spLocks', 'picLocks', 'cxnSpLocks', 'grpSpLocks')
            and elem.get('noGrp') == '1'
        )
        asset_alpha_boxes = []
        text_boxes_z = []
        text_records_z = []
        opaque_shape_boxes_z = []
        pic_alpha_records_z = []
        pic_boxes_z = []
        for z, (element, kind, emu, aligned) in enumerate(_walk(tree, (1.0, 1.0, 0.0, 0.0))):
            x0 = int(round(emu[0] * kx)); y0 = int(round(emu[1] * ky))
            x1 = int(round((emu[0] + emu[2]) * kx)); y1 = int(round((emu[1] + emu[3]) * ky))
            cnv = element.find('.//p:cNvPr', NS)
            name = cnv.get('name', '') if cnv is not None else ''
            record = {'z': z, 'name': name, 'bbox': [x0, y0, x1 - x0, y1 - y0]}
            cls = kind
            alpha = None
            if kind == 'picture':
                pixels = _picture_pixels(archive, rels, element, (x1 - x0, y1 - y0))
                area_fraction = max(0, x1 - x0) * max(0, y1 - y0) / float(width * height)
                transparent = 0.0
                if pixels is not None:
                    alpha = pixels[..., 3] > 8
                    transparent = float((pixels[..., 3] < 250).mean())
                if area_fraction >= PLATE_AREA_FRACTION:
                    cls = 'plate'
                    if pixels is not None:
                        plate_rgb = np.full((height, width, 3), 255, np.uint8)
                        px0, py0 = max(0, x0), max(0, y0)
                        px1, py1 = min(width, x1), min(height, y1)
                        plate_rgb[py0:py1, px0:px1] = pixels[py0 - y0:py1 - y0, px0 - x0:px1 - x0, :3]
                elif transparent >= TRANSPARENT_FRACTION:
                    cls = 'asset'
                else:
                    cls = 'opaque_picture'
                    if pixels is not None and plate_rgb is not None:
                        qx0, qy0 = max(0, x0), max(0, y0)
                        qx1, qy1 = min(width, x1), min(height, y1)
                        if qx1 > qx0 and qy1 > qy0:
                            pic = pixels[qy0 - y0:qy1 - y0, qx0 - x0:qx1 - x0, :3].astype(np.int16)
                            under = plate_rgb[qy0:qy1, qx0:qx1].astype(np.int16)
                            same = float((np.abs(pic - under).max(2) <= 3).mean())
                            record['same_as_plate_fraction'] = round(same, 4)
                            if same >= 0.9:
                                cls = 'duplicate_picture'
                record['transparent_fraction'] = round(transparent, 4)
                if pixels is not None and cls == 'asset':
                    record['zero_alpha_fraction'] = round(float((pixels[..., 3] < 8).mean()), 4)
                    vis_cnt = int((pixels[..., 3] > 0).sum())
                    record['opaque_core_fraction'] = round(
                        float((pixels[..., 3] >= 200).sum()) / float(max(1, vis_cnt)), 4
                    )
                    asset_alpha_boxes.append((name, z, x0, y0, x1 - x0, y1 - y0, pixels[..., 3]))
                if pixels is not None and name != 'source-plate' and cls != 'plate':
                    pic_alpha_records_z.append((name, z, x0, y0, x1 - x0, y1 - y0, pixels[..., 3]))
                if name != 'source-plate':
                    pic_boxes_z.append((name, z, [x0, y0, x1 - x0, y1 - y0]))
            elif kind == 'text':
                record['text'] = _text_of(element)
                text_boxes_z.append((z, [x0, y0, x1 - x0, y1 - y0]))
                text_records_z.append((name, z, [x0, y0, x1 - x0, y1 - y0], aligned))
            elif kind == 'shape':
                if _shape_is_opaque_occluder(element):
                    opaque_shape_boxes_z.append((name, z, [x0, y0, x1 - x0, y1 - y0]))
            elif kind == 'table':
                record['cells'] = _table_fields(element,record)
            elif kind == 'chart':
                record['chart_labels'] = _bar_chart_labels(archive, rels, element, record)
            if plate_rgb is not None and name != 'source-plate' and aligned:
                if kind == 'picture' and cls != 'plate' and pixels is not None:
                    if _duplicate_backing(plate_rgb, record['bbox'], pixels=pixels):
                        duplicate_backing.append(name)
                elif kind == 'shape' and _duplicate_backing(plate_rgb, record['bbox'], shape=element, source=source):
                    duplicate_backing.append(name)
            record['class'] = cls
            objects.append(record)
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(width, x1), min(height, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            region = np.ones((cy1 - cy0, cx1 - cx0), bool)
            if alpha is not None:
                region = alpha[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            owner[cy0:cy1, cx0:cx1][region] = CLASSES.index(cls)
            owner_z[cy0:cy1, cx0:cx1][region] = z
            # Only ordinary unrotated rectangles can prove complete occlusion from their bounds.
            geom = element.find('p:spPr/a:prstGeom', NS)
            if not aligned or (geom is not None and geom.get('prst') != 'rect') or element.find('p:spPr/a:custGeom', NS) is not None:
                continue
            opaque = opaque_z[cy0:cy1, cx0:cx1]
            if kind == 'picture' and pixels is not None:
                blip = element.find('p:blipFill/a:blip', NS)
                if blip is not None and not len(blip):
                    mask = pixels[cy0-y0:cy1-y0, cx0-x0:cx1-x0, 3] == 255
                    opaque[mask] = z
            elif kind in ('shape', 'text') and geom is not None:
                fill = element.find('p:spPr/a:solidFill', NS)
                if fill is not None and len(fill) == 1 and not len(fill[0]):
                    opaque[:] = z

    ghost_names = [nm for nm, _, _, _, _, _, a_arr in asset_alpha_boxes if float((a_arr < 8).mean()) >= 0.94]
    washed_names = [
        nm for nm, _, _, _, aw_a, ah_a, a_arr in asset_alpha_boxes
        if aw_a >= 20 and ah_a >= 20 and float((a_arr >= 8).mean()) >= 0.25
        and (float((a_arr >= 200).sum()) / float(max(1, int((a_arr > 0).sum())))) < 0.10
    ]
    punch_names = []
    for nm, az, ax, ay, aw_a, ah_a, a_arr in asset_alpha_boxes:
        if aw_a < 16 or ah_a < 16:
            continue
        matched_punch = False
        if str(nm).startswith('a-c'):
            for tz, tb in text_boxes_z:
                if tz <= az or _overlap([ax, ay, aw_a, ah_a], tb) < 0.70 * max(1.0, float(tb[2]) * float(tb[3])):
                    continue
                in_x0 = max(0, int(round(tb[0] - ax)))
                in_y0 = max(0, int(round(tb[1] - ay)))
                in_x1 = min(aw_a, int(round(tb[0] + tb[2] - ax)))
                in_y1 = min(ah_a, int(round(tb[1] + tb[3] - ay)))
                if in_x1 <= in_x0 or in_y1 <= in_y0:
                    continue
                t_zero = float((a_arr[in_y0:in_y1, in_x0:in_x1] == 0).mean())
                rx0, ry0 = max(0, in_x0 - 8), max(0, in_y0 - 8)
                rx1, ry1 = min(aw_a, in_x1 + 8), min(ah_a, in_y1 + 8)
                ring_m = np.zeros_like(a_arr, dtype=bool)
                ring_m[ry0:ry1, rx0:rx1] = True
                ring_m[in_y0:in_y1, in_x0:in_x1] = False
                for _, tb2 in text_boxes_z:
                    tx0 = max(0, int(round(tb2[0] - ax)))
                    ty0 = max(0, int(round(tb2[1] - ay)))
                    tx1 = min(aw_a, int(round(tb2[0] + tb2[2] - ax)))
                    ty1 = min(ah_a, int(round(tb2[1] + tb2[3] - ay)))
                    if tx1 > tx0 and ty1 > ty0:
                        ring_m[ty0:ty1, tx0:tx1] = False
                if int(ring_m.sum()) >= 40:
                    surr_opaque = float((a_arr[ring_m] >= 200).mean())
                    surr_zero = float((a_arr[ring_m] == 0).mean())
                    if surr_opaque >= 0.70 and (t_zero - surr_zero) >= 0.25:
                        punch_names.append(nm)
                        matched_punch = True
                        break
        if matched_punch or aw_a < 24 or ah_a < 24:
            continue
        # Also catch any r-*/a-* asset punched with an alpha=0 hole around an enclosed foreground child.
        child_boxes = [tb for _, tb in text_boxes_z] + [pb for pnm, _, pb in pic_boxes_z if pnm != nm]
        for fb in child_boxes:
            fx, fy, fw, fh = fb
            if fw < 12 or fh < 12 or (fw * fh) > 0.75 * float(aw_a * ah_a):
                continue
            if not (fx >= ax + 2 and fy >= ay + 2 and fx + fw <= ax + aw_a - 2 and fy + fh <= ay + ah_a - 2):
                continue
            in_x0 = max(0, int(round(fx - ax)))
            in_y0 = max(0, int(round(fy - ay)))
            in_x1 = min(aw_a, int(round(fx + fw - ax)))
            in_y1 = min(ah_a, int(round(fy + fh - ay)))
            if in_x1 <= in_x0 + 4 or in_y1 <= in_y0 + 4:
                continue
            t_zero = float((a_arr[in_y0:in_y1, in_x0:in_x1] == 0).mean())
            if t_zero < 0.85:
                continue
            rx0, ry0 = max(0, in_x0 - 8), max(0, in_y0 - 8)
            rx1, ry1 = min(aw_a, in_x1 + 8), min(ah_a, in_y1 + 8)
            ring_m = np.zeros_like(a_arr, dtype=bool)
            ring_m[ry0:ry1, rx0:rx1] = True
            ring_m[in_y0:in_y1, in_x0:in_x1] = False
            if int(ring_m.sum()) >= 40:
                surr_opaque = float((a_arr[ring_m] >= 200).mean())
                surr_zero = float((a_arr[ring_m] == 0).mean())
                if surr_opaque >= 0.65 and (t_zero - surr_zero) >= 0.45:
                    punch_names.append(nm)
                    break

    occluded_text_names = []
    fully_covered_text_names = []
    for tname, tz, tb, aligned in text_records_z:
        x, y, w, h = tb
        if aligned and 0 <= x < x+w <= width and 0 <= y < y+h <= height and np.all(opaque_z[y:y+h, x:x+w] > tz):
            fully_covered_text_names.append(tname)
        t_area = max(1.0, float(tb[2]) * float(tb[3]))
        occluded = False
        for sname, sz, sb in opaque_shape_boxes_z:
            if sz <= tz:
                continue
            ov_st = _overlap(tb, sb)
            if ov_st >= 0.18 * t_area and min(float(sb[2]), float(sb[3])) >= 12.0:
                occluded = True
                break
        if not occluded:
            for pname, pz, px, py, pw_p, ph_p, pa_arr in pic_alpha_records_z:
                if pz <= tz or _overlap(tb, [px, py, pw_p, ph_p]) < 0.18 * t_area:
                    continue
                ox0 = max(0, int(round(tb[0] - px)))
                oy0 = max(0, int(round(tb[1] - py)))
                ox1 = min(pw_p, int(round(tb[0] + tb[2] - px)))
                oy1 = min(ph_p, int(round(tb[1] + tb[3] - py)))
                if ox1 > ox0 and oy1 > oy0:
                    covered_px = int((pa_arr[oy0:oy1, ox0:ox1] >= 180).sum())
                    if covered_px >= 0.20 * t_area:
                        occluded = True
                        break
        if occluded:
            occluded_text_names.append(tname)

    exploded_view = {
        'nogrp_lock_count': nogrp_lock_count,
        'duplicate_backing_count': len(duplicate_backing),
        'duplicate_backing_names': duplicate_backing,
        'ghost_png_count': len(ghost_names),
        'ghost_png_names': ghost_names,
        'washed_out_asset_count': len(washed_names),
        'washed_out_asset_names': washed_names,
        'text_punch_hole_count': len(punch_names),
        'text_punch_hole_names': punch_names,
        'occluded_text_count': len(occluded_text_names),
        'occluded_text_names': occluded_text_names,
    }
    # The native group explicitly associates a card surface with its editable children.
    objects_by_name = {o['name']: o for o in objects}
    containers = {}
    for group in tree.iter(f"{{{NS['p']}}}grpSp"):
        children = group.findall('p:sp', NS)
        if len(children) < 2:
            continue
        first = children[0].find('p:nvSpPr/p:cNvPr', NS)
        host = objects_by_name.get(first.get('name')) if first is not None else None
        if not host or host['class'] != 'shape' or min(host['bbox'][2:]) < 20:
            continue
        for child in children[1:]:
            prop = child.find('p:nvSpPr/p:cNvPr', NS)
            obj = objects_by_name.get(prop.get('name')) if prop is not None else None
            if obj and obj['class'] == 'text' and _overlap(obj['bbox'], host['bbox']) >= 0.5 * obj['bbox'][2] * obj['bbox'][3]:
                containers[obj['name']] = host['bbox']
    # Older packages may lack native grouping. Resolve an unambiguous lower carrier
    # from the authored slot before testing the actual Office line rectangles.
    for name, z, frame, aligned in text_records_z:
        if name in containers or not aligned:
            continue
        area = frame[2] * frame[3]
        candidates = [
            o['bbox']
            for o in objects
            if o['z'] < z
            and o['class'] == 'shape'
            and min(o['bbox'][2:]) >= 24
            and o['bbox'][2] * o['bbox'][3] > 1.2 * area
            and _overlap(frame, o['bbox']) >= 0.75 * area
        ]
        candidates.sort(key=lambda b: b[2] * b[3])
        if candidates and all(
            _overlap(candidates[0], box) >= 0.98 * candidates[0][2] * candidates[0][3] for box in candidates[1:]
        ):
            containers[name] = candidates[0]
    exploded_view.update(text_layout_conflicts({n: b for n, _, b, _ in text_records_z}, office_lines, containers))
    if fully_covered_text_names:
        exploded_view['fully_covered_text_names'] = fully_covered_text_names
    return {'slide_count': len(parts), 'objects': {o['z']: o for o in objects} if index_by_z else objects,
            'owner': owner, 'owner_z': owner_z, 'exploded_view': exploded_view}


def content_mask(source: np.ndarray, std_threshold: float = 6.0) -> np.ndarray:
    """Pixels carrying visible structure (edges, ink, texture) rather than flat fill."""
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    var = cv2.blur(gray * gray, (5, 5)) - mean * mean
    return np.sqrt(np.maximum(var, 0)) > std_threshold


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    value = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(value.mean())


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorised CIEDE2000 (kL=kC=kH=1) for (N,3) Lab arrays."""
    L1, a1, b1 = lab1.T
    L2, a2, b2 = lab2.T
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(cbar ** 7 / (cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0, dh)
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2)
    Lbar, Cbar = (L1 + L2) / 2, (c1p + c2p) / 2
    hsum = h1p + h2p
    hbar = np.where(np.abs(h1p - h2p) > 180, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2), hsum / 2)
    hbar = np.where(c1p * c2p == 0, hsum, hbar)
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    sl = 1 + 0.015 * (Lbar - 50) ** 2 / np.sqrt(20 + (Lbar - 50) ** 2)
    sc, sh = 1 + 0.045 * Cbar, 1 + 0.015 * Cbar * t
    rt = (-2 * np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7))
          * np.sin(np.radians(60 * np.exp(-(((hbar - 275) / 25) ** 2)))))
    return np.sqrt((dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh))


def fidelity(source: np.ndarray, render: np.ndarray, *, max_pixels: int = 400_000) -> dict:
    if render.shape != source.shape:
        render = cv2.resize(render, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(source.astype(np.int16) - render.astype(np.int16))
    step = max(1, int(np.ceil(np.sqrt(source.shape[0] * source.shape[1] / max_pixels))))
    de = ciede2000(_lab(source[::step, ::step]), _lab(render[::step, ::step]))
    return {
        'mae_rgb': round(float(diff.mean()), 3),
        'p95_abs_rgb': round(float(np.percentile(diff.max(2), 95)), 3),
        'ssim': round(ssim(source, render), 4),
        'delta_e2000_mean': round(float(de.mean()), 3),
        'delta_e2000_p95': round(float(np.percentile(de, 95)), 3),
        'delta_e2000_gt10_fraction': round(float((de > 10).mean()), 4),
        'delta_e_sample_step': step,
    }


def _norm(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


def _overlap(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    return max(0.0, w) * max(0.0, h)


def _is_logo_ocr_line(ln: dict, lb: list[float], image_size: tuple[int, int] | None) -> bool:
    if ln.get('is_logo'):
        return True
    if image_size is not None and len(lb) == 4:
        w_img, h_img = image_size
        if w_img > 0 and h_img > 0 and lb[0] >= 0.80 * w_img and lb[1] <= 0.16 * h_img and lb[2] <= 0.18 * w_img:
            return True
    return False


def text_metrics(objects: list[dict], ocr_lines: list[dict], min_score: float = 0.5, *,
                 image_size: tuple[int, int] | None = None,
                 ui_boxes: list[list[float]] | None = None) -> dict:
    """Match independent OCR lines to native text frames by spatial overlap and wording."""
    natives = _native_fields(objects)
    compact_icon_boxes = [
        o['bbox'] for o in objects
        if o.get('class') in ('asset', 'image')
        and len(o.get('bbox') or []) == 4
        and float(o['bbox'][2]) <= 220.0
        and float(o['bbox'][3]) <= 220.0
        and not any(k in str(o.get('name') or '').lower() for k in ('source-plate', 'bg-clean', 'clean-plate', 'background'))
    ]
    lines = [ln for ln in ocr_lines if _norm(ln.get('text')) and ln.get('score', 1.0) >= min_score]
    total_chars = sum(len(_norm(ln['text'])) for ln in lines)
    matched_chars = 0.0
    matched_lines = 0
    non_logo_total = 0
    non_logo_matched = 0
    non_logo_chars = 0
    non_logo_matched_chars = 0.0
    short_total = 0
    short_exact_matched = 0
    truncated_short_texts = []
    ious = []
    rows = []
    for ln in lines:
        ref = _norm(ln['text'])
        lb = [float(v) for v in ln['bbox']]
        is_logo = _is_logo_ocr_line(ln, lb, image_size)
        in_embedded_ui = bool(ui_boxes) and any(
            _overlap(lb, ub) >= 0.70 * max(1.0, lb[2] * lb[3]) for ub in ui_boxes
        )
        in_icon_glyph = bool(compact_icon_boxes) and any(
            _overlap(lb, ib) >= 0.55 * max(1.0, lb[2] * lb[3]) for ib in compact_icon_boxes
        )
        excluded_from_non_logo = is_logo or in_embedded_ui
        if not excluded_from_non_logo:
            non_logo_total += 1
            non_logo_chars += len(ref)
        ref_core = ref.strip('•·●▪◆▶➤|丨｜')
        numeric_field = NUMERIC_FIELD.fullmatch(ref_core) is not None
        is_short_core = (
            (not excluded_from_non_logo)
            and not (in_icon_glyph and len(ref_core) <= 3)
            and (2 <= len(ref_core) <= 6 or (numeric_field and len(ref_core) == 1))
            and any(c.isalnum() for c in ref_core)
        )
        if is_short_core:
            short_total += 1
        best, best_ratio, best_iou = None, 0.0, 0.0
        # OCR can join neighboring labels and their vertical divider into one
        # line. Credit only a complete, spatially ordered set of exact labels.
        segments = [s for s in re.split(r'[|丨｜]', ref) if s]
        if len(segments) > 1:
            neighbors = sorted(
                (n for n in natives if _norm(n['text']) in segments
                 and _overlap(lb, n['bbox']) >= 0.45 * max(1, n['bbox'][2] * n['bbox'][3])
                 and lb[1] <= n['bbox'][1] + n['bbox'][3] / 2 <= lb[1] + lb[3]),
                key=lambda n: n['bbox'][0],
            )
            if [_norm(n['text']) for n in neighbors] == segments:
                best = {'name': ' + '.join(n['name'] for n in neighbors), 'text': ref}
                best_ratio = 1.0
                best_iou = min(1.0, sum(_overlap(lb, n['bbox']) for n in neighbors) / max(1.0, lb[2]*lb[3]))
        exact_short_hit = is_short_core and best is not None
        best_short_exact = exact_short_hit
        for nat in natives:
            ov = _overlap(lb, nat['bbox'])
            if ov <= 0.25 * lb[2] * lb[3]:
                continue
            cand = _norm(nat['text'])
            if nat.get('exact_only') and cand != ref_core:
                continue
            short_hit = is_short_core and (
                ref_core in NUMERIC_FIELD.findall(cand) if numeric_field else ref_core in cand
            )
            if short_hit:
                exact_short_hit = True
            if ov <= 0.3 * lb[2] * lb[3]:
                continue
            # Partial match: a merged paragraph frame contains this OCR line.
            matcher = SequenceMatcher(None, ref, cand, autojunk=False)
            ratio = sum(block.size for block in matcher.get_matching_blocks()) / max(1, len(ref))
            if ratio > 0 and (short_hit, ratio) > (best_short_exact, best_ratio):
                union = lb[2] * lb[3] + nat['bbox'][2] * nat['bbox'][3] - ov
                best, best_ratio, best_iou = nat, ratio, ov / max(1.0, union)
                best_short_exact = short_hit
        if is_short_core:
            if exact_short_hit:
                short_exact_matched += 1
            else:
                truncated_short_texts.append({'ocr_text': ln['text'], 'matched_text': best['text'] if best else None, 'bbox': lb})
        matched = best is not None and best_ratio >= 0.5 and (not is_short_core or best_short_exact)
        if matched:
            matched_lines += 1
            matched_chars += best_ratio * len(ref)
            ious.append(best_iou)
            if not excluded_from_non_logo:
                non_logo_matched += 1
                non_logo_matched_chars += best_ratio * len(ref)
        rows.append({'ocr_text': ln['text'], 'bbox': lb, 'matched_object': best['name'] if matched else None,
                     'char_ratio': round(best_ratio, 3), 'is_logo': is_logo, 'in_embedded_ui': in_embedded_ui})
    return {
        'reference': 'independent OCR lines (not a human inventory)',
        'ocr_lines': len(lines),
        'ocr_chars': total_chars,
        'native_text_objects': sum(o['class']=='text' for o in objects),
        'native_table_cells_with_text': sum(len(o.get('cells',())) for o in objects),
        'matched_lines': matched_lines,
        'line_recall': round(matched_lines / len(lines), 4) if lines else None,
        'char_recall': round(matched_chars / total_chars, 4) if total_chars else None,
        'non_logo_ocr_lines': non_logo_total,
        'non_logo_matched_lines': non_logo_matched,
        'non_logo_line_recall': round(non_logo_matched / non_logo_total, 4) if non_logo_total else None,
        'non_logo_char_recall': round(non_logo_matched_chars / non_logo_chars, 4) if non_logo_chars else None,
        'short_text_count': short_total,
        'short_text_exact_matched': short_exact_matched,
        'short_text_exact_recall': round(short_exact_matched / short_total, 4) if short_total else None,
        'truncated_short_texts': truncated_short_texts[:30],
        'mean_frame_iou': round(float(np.mean(ious)), 4) if ious else None,
        'unmatched': [r for r in rows if r['matched_object'] is None and not r['in_embedded_ui']][:50],
    }


def score_page(source_path: str | Path, pptx_path: str | Path, *, render_path: str | Path | None = None,
               ocr: dict | None = None, slide: int = 1, checks: dict | None = None,
               ui_boxes: list[list[float]] | None = None,
               scenery_mask_boxes: list[list[float]] | None = None,
               protect_boxes: list[list[float]] | None = None) -> dict:
    source = np.asarray(Image.open(source_path).convert('RGB'))
    height, width = source.shape[:2]
    office_lines = None
    if render_path and (Path(render_path).parent / f'page-{slide:02d}-text.json').is_file():
        office_lines = read_office_text_layout(
            render_path, slide, (width, height), hashlib.sha256(Path(pptx_path).read_bytes()).hexdigest()
        )
    inspected = inspect_pptx(pptx_path, (width, height), slide, office_lines=office_lines, source=source)
    owner = inspected['owner']
    raw_content = content_mask(source)
    content = raw_content
    raw_plate_frac: float | None = None
    scenery_excluded_frac: float | None = None
    if scenery_mask_boxes:
        scenery_m = np.zeros((height, width), dtype=bool)
        for sb in scenery_mask_boxes:
            if not sb or len(sb) != 4:
                continue
            sx0 = max(0, int(round(float(sb[0]))))
            sy0 = max(0, int(round(float(sb[1]))))
            sx1 = min(width, int(round(float(sb[0]) + float(sb[2]))))
            sy1 = min(height, int(round(float(sb[1]) + float(sb[3]))))
            if sx1 > sx0 and sy1 > sy0:
                scenery_m[sy0:sy1, sx0:sx1] = True
        protect_m = np.zeros((height, width), dtype=bool)
        for pb in (protect_boxes or ()):
            if not pb or len(pb) != 4:
                continue
            px0 = max(0, int(round(float(pb[0]))) - 4)
            py0 = max(0, int(round(float(pb[1]))) - 4)
            px1 = min(width, int(round(float(pb[0]) + float(pb[2]))) + 4)
            py1 = min(height, int(round(float(pb[1]) + float(pb[3]))) + 4)
            if px1 > px0 and py1 > py0:
                protect_m[py0:py1, px0:px1] = True
        effective_scenery = scenery_m & (~protect_m)
        raw_total = float(max(1, raw_content.sum()))
        plate_cls_idx = CLASSES.index('plate')
        raw_plate_frac = round(float(((owner == plate_cls_idx) & raw_content).sum()) / raw_total, 4)
        scenery_excluded_frac = round(float((raw_content & effective_scenery).sum()) / raw_total, 4)
        content = raw_content & (~effective_scenery)
    total = float(width * height)
    content_total = float(max(1, content.sum()))
    area = {c: round(float((owner == i).sum()) / total, 4) for i, c in enumerate(CLASSES)}
    content_share = {c: round(float(((owner == i) & content).sum()) / content_total, 4)
                     for i, c in enumerate(CLASSES)}
    counts: dict[str, int] = {}
    for obj in inspected['objects']:
        counts[obj['class']] = counts.get(obj['class'], 0) + 1
    native_editable = round(sum(content_share[c] for c in NATIVE_EDITABLE), 4)
    movable_raster = round(sum(content_share[c] for c in MOVABLE_RASTER), 4)
    result = {
        'schema': SCHEMA,
        'source': str(source_path),
        'pptx': str(pptx_path),
        'slide': slide,
        'image_size': [width, height],
        'object_counts': counts,
        'visible_area_fraction': area,
        'content_fraction': content_share,
        'native_editable_content_fraction': native_editable,
        'editable_content_fraction': native_editable,
        'native_content_fraction': native_editable,
        'movable_raster_content_fraction': movable_raster,
        'duplicate_raster_content_fraction': content_share['duplicate_picture'],
        'picture_content_fraction': round(content_share['opaque_picture'] + content_share['asset'], 4),
        'duplicate_picture_fraction': content_share['duplicate_picture'],
        'native_editable_fraction': round(sum(content_share[c] for c in ('shape','table','chart','text')), 4),
        'raster_plate_content_fraction': content_share['plate'],
        'notes': [
            'content_fraction is measured on source pixels with local structure; text is frame area, not ink.',
            'editable_content_fraction includes native editable primitives only (shape/table/chart/text); movable raster graphics and duplicate crops are reported separately.',
            'Measurements only: not human, WPS or publication acceptance.',
        ],
    }
    if raw_plate_frac is not None:
        result['raster_plate_content_fraction_raw'] = raw_plate_frac
        result['scenery_excluded_content_fraction'] = scenery_excluded_frac
    result['movable_asset_fraction'] = None
    if checks is not None:
        digest = hashlib.sha256(Path(pptx_path).read_bytes()).hexdigest()
        office = checks.get('office', {})
        if checks.get('pptx_sha256') != digest or office.get('pptx_sha256') != digest:
            raise ValueError('Office checks refer to another PPTX')
        pages = checks.get('residuals', [])
        if office.get('status') == 'PASS_APP_AUTOMATED' and len(pages) >= slide:
            passed = {r['id'] for r in pages[slide - 1] if r.get('residual_check_status') == 'PASS'
                      and r.get('residual_pixels_confirmed') == 0}
            actions = {}
            for row in office.get('records', []):
                if row.get('page') == slide and row.get('saved_reopened') and row.get('outside_pixels') == 0:
                    actions.setdefault(row['id'], set()).add(row['action'])
            verified = [obj['z'] for obj in inspected['objects'] if obj['class'] in ('opaque_picture', 'asset')
                        and obj['name'] in passed and {'move-scale', 'delete'} <= actions.get(obj['name'], set())]
            pixels = np.isin(inspected['owner_z'], verified) & content
            result['movable_asset_fraction'] = round(float(pixels.sum()) / content_total, 4)
    if render_path is not None:
        render = np.asarray(Image.open(render_path).convert('RGB'))
        result['fidelity'] = fidelity(source, render)
        result['render'] = str(render_path)
        # A later object may overlap empty margins of a perfectly legible label.
        # Confirm a loss of visible strokes in the Office render before failing delivery.
        overlap_names = set(inspected['exploded_view']['occluded_text_names'])
        if overlap_names:
            if render.shape != source.shape:
                render = cv2.resize(render, (width, height), interpolation=cv2.INTER_AREA)
            rendered_content = content_mask(render)
            hidden = []
            for obj in inspected['objects']:
                if obj['class'] != 'text' or obj['name'] not in overlap_names:
                    continue
                x, y, w, h = obj['bbox']
                roi = np.s_[max(0, y):max(0, min(height, y+h)), max(0, x):max(0, min(width, x+w))]
                source_strokes = int(raw_content[roi].sum())
                if source_strokes >= 12 and rendered_content[roi].sum() < 0.15 * source_strokes:
                    hidden.append(obj['name'])
            inspected['exploded_view']['render_hidden_text_names'] = hidden
    result['non_logo_native_line_recall'] = None
    if ocr is not None and ocr.get('scope')=='independent_non_logo_editable_lines':
        lines = ocr.get('lines', [])
        native = _native_fields(inspected['objects'])
        hits = sum(any(_norm(line['text']) in _norm(obj['text'])
                       and _overlap(line['bbox'],obj['bbox']) > 0.5*line['bbox'][2]*line['bbox'][3]
                       for obj in native) for line in lines if _norm(line['text']))
        count = sum(bool(_norm(line['text'])) for line in lines)
        result.update(non_logo_reference_lines=count, non_logo_matched_lines=hits,
                      non_logo_native_line_recall=round(hits/count,4) if count else None)
    if ocr is not None:
        result['text'] = text_metrics(inspected['objects'], ocr.get('lines', []), image_size=(width, height), ui_boxes=ui_boxes)
    result['exploded_view'] = inspected['exploded_view']
    result['objects'] = inspected['objects']
    return result


def save_owner_preview(source_path: str | Path, pptx_path: str | Path, out_png: str | Path, slide: int = 1) -> None:
    """Colour-coded ownership overlay for human inspection."""
    source = np.asarray(Image.open(source_path).convert('RGB'))
    owner = inspect_pptx(pptx_path, (source.shape[1], source.shape[0]), slide)['owner']
    palette = np.array([[255, 255, 255], [220, 40, 40], [255, 160, 0], [250, 220, 60], [40, 170, 60],
                        [60, 120, 230], [150, 80, 200], [0, 170, 170], [30, 30, 30]], np.float32)
    overlay = (0.45 * source.astype(np.float32) + 0.55 * palette[owner]).clip(0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(out_png)


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
