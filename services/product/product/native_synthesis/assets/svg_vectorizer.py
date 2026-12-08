
from ...config import active_config, current_config
"""Batched optional SVG recovery; rejected vectors never replace raster assets."""
from pathlib import Path
from copy import deepcopy
import re
import os
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from ...adapters.unlimited_svg_adapter import UnlimitedSvgClient, default_unlimited_svg_url

NUM = r'[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)


def _require_fitz():
    try:
        import fitz
        return fitz
    except ImportError:
        return None


def _tag(element):
    return element.tag.split('}')[-1]


def _bounds(element, ids, seen=()):
    tag = _tag(element)
    def number(key, default=0):
        matches = re.findall(NUM, str(element.get(key, default)))
        return float(matches[0]) if matches else float(default)
    points = []
    if tag == 'use':
        ref = element.get('href', element.get('{http://www.w3.org/1999/xlink}href', '')).lstrip('#')
        if ref in ids and ref not in seen:
            box = _bounds(ids[ref], ids, seen + (ref,))
            if box:
                points = [(box[0]+number('x'), box[1]+number('y')), (box[2]+number('x'), box[3]+number('y'))]
    elif tag in ('text', 'tspan'):
        size = number('font-size', 16)
        x, y = number('x'), number('y')
        points = [(x, y-size), (x + size * len(''.join(element.itertext())), y)]
    elif tag == 'rect':
        points = [(number('x'), number('y')), (number('x')+number('width'), number('y')+number('height'))]
    elif tag in ('circle', 'ellipse'):
        rx, ry = (number('r'), number('r')) if tag == 'circle' else (number('rx'), number('ry'))
        points = [(number('cx')-rx, number('cy')-ry), (number('cx')+rx, number('cy')+ry)]
    elif tag in ('polygon', 'polyline'):
        values = list(map(float, re.findall(NUM, element.get('points', ''))))
        points = list(zip(values[::2], values[1::2]))
    elif tag == 'path':
        tokens = re.findall(r'[MmLlHhVvCcSsQqTtAaZz]|'+NUM, element.get('d', ''))
        current = np.zeros(2); start = current.copy(); index = 0; command = 'M'
        counts = dict(M=2,L=2,H=1,V=1,C=6,S=4,Q=4,T=2,A=7)
        while index < len(tokens):
            if tokens[index].isalpha():
                command = tokens[index]; index += 1
                if command.upper() == 'Z':
                    current = start.copy(); points.append(tuple(current)); continue
            count = counts.get(command.upper())
            if not count or index+count > len(tokens):
                break
            values = list(map(float, tokens[index:index+count])); index += count
            relative = command.islower(); kind = command.upper()
            if kind in ('H','V'):
                axis = 0 if kind == 'H' else 1
                current[axis] = values[0] + (current[axis] if relative else 0)
                points.append(tuple(current))
            else:
                pairs = [np.array(values[-2:])] if kind == 'A' else [np.array(values[i:i+2]) for i in range(0,count,2)]
                pairs = [pair + current if relative else pair for pair in pairs]
                if kind == 'A':
                    # Conservative arc envelope protects continuous underlying shapes.
                    radius = max(abs(values[0]), abs(values[1]))
                    points.extend([tuple(current-radius), tuple(current+radius), tuple(pairs[-1]-radius), tuple(pairs[-1]+radius)])
                points.extend(map(tuple,pairs)); current = pairs[-1]
                if kind == 'M':
                    start = current.copy(); command = 'l' if relative else 'L'
    elif tag not in ('defs','linearGradient','radialGradient'):
        eid = element.get('id')
        next_seen = seen + ((eid,) if eid else ())
        for child in element:
            box = _bounds(child, ids, next_seen)
            if box:
                points.extend([(box[0],box[1]),(box[2],box[1]),(box[0],box[3]),(box[2],box[3])])
    if not points:
        return None
    if tag in ('rect', 'circle', 'ellipse', 'text', 'tspan', 'use') and len(points) == 2:
        left, top = points[0]
        right, bottom = points[1]
        points = [(left, top), (right, top), (left, bottom), (right, bottom)]
    points = np.array(points)
    for name, args in reversed(re.findall(r'(\w+)\(([^)]*)\)', element.get('transform',''))):
        values = list(map(float,re.findall(NUM,args)))
        if (name in ('translate', 'scale') and not values) or (name == 'matrix' and len(values) != 6):
            raise ValueError('Invalid transform arguments')
        if name == 'translate': points += [values[0],values[1] if len(values)>1 else 0]
        elif name == 'scale': points *= [values[0],values[1] if len(values)>1 else values[0]]
        elif name == 'matrix':
            a,b,c,d,e,f = values; points = points @ np.array([[a,b],[c,d]]) + [e,f]
        else:
            raise ValueError('Unsupported transform; retain raster')
    return (*points.min(axis=0), *points.max(axis=0))


def _view(root):
    values = list(map(float, re.findall(NUM, root.get('viewBox', f"0 0 {root.get('width', '0')} {root.get('height', '0')}"))))
    if len(values) != 4 or not all(np.isfinite(values)) or min(values[2:]) <= 0:
        raise ValueError('Invalid SVG dimensions')
    return values


def _overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def clean_and_deletter_svg(svg: str, erase_text_bboxes=(), source_crop=None) -> str:
    root = ET.fromstring(svg); vx,vy,vw,vh = _view(root)
    ids = {e.get('id'):e for e in root.iter() if e.get('id')}
    parents = {child: parent for parent in root.iter() for child in parent}
    invalid_uses = []
    for element in root.iter():
        if _tag(element) != 'use':
            continue
        href = element.get('href', element.get('{http://www.w3.org/1999/xlink}href', ''))
        target = ids.get(href[1:]) if href.startswith('#') else None
        forbidden = {element}
        ancestor = parents.get(element)
        while ancestor is not None:
            if ancestor.get('id'):
                forbidden.add(ancestor)
            ancestor = parents.get(ancestor)
        pending = [target] if target is not None else []
        visited = set()
        cyclic = False
        while pending:
            current = pending.pop()
            if current in forbidden:
                cyclic = True
                break
            if current in visited:
                continue
            visited.add(current)
            pending.extend(current)
            if _tag(current) == 'use':
                reference = current.get('href', current.get('{http://www.w3.org/1999/xlink}href', ''))
                if reference.startswith('#') and reference[1:] in ids:
                    pending.append(ids[reference[1:]])
        if target is None or cyclic:
            invalid_uses.append(element)
    for element in invalid_uses:
        parents[element].remove(element)
    # Removing an invalid use can also invalidate references to that use's id.
    while invalid_uses:
        ids = {e.get('id'): e for e in root.iter() if e.get('id')}
        invalid_uses = []
        for parent in root.iter():
            for element in list(parent):
                if _tag(element) != 'use':
                    continue
                href = element.get('href', element.get('{http://www.w3.org/1999/xlink}href', ''))
                if not href.startswith('#') or href[1:] not in ids:
                    parent.remove(element)
                    invalid_uses.append(element)
    ids = {e.get('id'): e for e in root.iter() if e.get('id')}
    boxes = [(x-6,y-6,x+w+6,y+h+6) for x,y,w,h in erase_text_bboxes]
    seen_fg = False
    backdrop = None
    if source_crop is not None and source_crop.size:
        corners = np.array([source_crop[0,0,:3], source_crop[0,-1,:3], source_crop[-1,0,:3], source_crop[-1,-1,:3]], dtype=float)
        if np.max(np.ptp(corners, axis=0)) <= 12:
            backdrop = corners.mean(axis=0)
    def matches_backdrop(element):
        if backdrop is None or _tag(element) != 'rect' or element.get('rx') or element.get('ry'):
            return False
        from PIL import ImageColor
        try:
            color = ImageColor.getrgb(element.get('fill', 'black'))
            return len(color) == 3 and np.max(np.abs(np.array(color) - backdrop)) <= 12
        except ValueError:
            return False
    def visit(parent, transforms=''):
        nonlocal seen_fg
        for child in list(parent):
            tag = _tag(child)
            if tag == 'defs': continue
            transformed = deepcopy(child)
            transformed.set('transform', transforms + ' ' + child.get('transform', ''))
            box = _bounds(transformed,ids)
            area = max(0,(box[2]-box[0])*(box[3]-box[1])) if box else 0
            named_bg = False
            edges = sum([box[0]<=vx+2,box[1]<=vy+2,box[2]>=vx+vw-2,box[3]>=vy+vh-2]) if box else 0
            background = not seen_fg and matches_backdrop(child) and area>=.82*vw*vh and edges>=3
            lettering = box and any(_overlap(box,b)>0 for b in boxes) and tag=='g' and re.search(r'letter|text|label|caption|title|glyph|char|word',child.get('id',''),re.I)
            glyph = box and area>0 and area<.45*vw*vh and tag in ('path','use','text','tspan') and any(_overlap(box,b)/area>=.6 for b in boxes)
            if named_bg or background or lettering or glyph:
                parent.remove(child)
            else:
                visit(child, transforms + ' ' + child.get('transform', ''))
                if tag == 'g' and len(child) == 0:
                    parent.remove(child)
                if box and tag in ('path','rect','circle','ellipse','polygon','polyline','use'):
                    seen_fg = True
    visit(root)
    return ET.tostring(root,encoding='unicode')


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


def pack_sprite_sheet(src_rgb, candidates):
    sheets=[]; canvas=Image.new('RGB',(2048,2048),'white'); cells=[]; x=y=96; row=0
    for candidate in candidates:
        bx,by,bw,bh=map(int,candidate['bbox']); scale=3 if max(bw,bh)<60 else 2 if max(bw,bh)<140 else 1
        width,height=bw*scale,bh*scale
        if x+width+96>2048: x=96; y+=row+96; row=0
        if y+height+96>2048 or len(cells)==2:
            sheets.append((canvas,cells)); canvas=Image.new('RGB',(2048,2048),'white'); cells=[]; x=y=96; row=0
        canvas.paste(Image.fromarray(src_rgb[by:by+bh,bx:bx+bw]).resize((width,height),Image.Resampling.LANCZOS),(x,y))
        cells.append(dict(candidate=candidate,viewbox=[x,y,width,height])); x+=width+96; row=max(row,height)
    if cells: sheets.append((canvas,cells))
    return sheets


def split_sprite_svg(svg, cells):
    source=ET.fromstring(clean_and_deletter_svg(svg)); svx,svy,svw,svh=_view(source)
    sx,sy=svw/2048.0,svh/2048.0
    ids={e.get('id'):e for e in source.iter() if e.get('id')}; result={}
    for cell in cells:
        cx,cy,cw,ch=cell['viewbox']
        x,y,w,h=svx+cx*sx,svy+cy*sy,cw*sx,ch*sy
        mx,my=32.0*sx,32.0*sy
        candidate=cell['candidate']; root=deepcopy(source)
        root.set('width',str(candidate['bbox'][2])); root.set('height',str(candidate['bbox'][3])); root.set('viewBox',f'{x} {y} {w} {h}')
        def prune(parent, transforms=''):
            for child in list(parent):
                if _tag(child)=='defs': continue
                if _tag(child)=='g':
                    prune(child, transforms + ' ' + child.get('transform', ''))
                    continue
                transformed = deepcopy(child)
                transformed.set('transform', transforms + ' ' + child.get('transform', ''))
                box=_bounds(transformed,ids)
                if box and not (x-mx<=(box[0]+box[2])/2<=x+w+mx and y-my<=(box[1]+box[3])/2<=y+h+my): parent.remove(child)
        prune(root); result[candidate['id']]=ET.tostring(root,encoding='unicode')
    return result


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


def _max_svg_candidates() -> int:
    """Bound optional vectorization without changing the two-icon request size."""
    try:
        return max(0, current_config().synthesis.max_svg_candidates)
    except ValueError:
        return 12


def _max_svg_single_retries():
    # Preserve the historical direct-call budget; configured pipelines use SynthesisParams.
    if active_config.get() is None:
        try:
            return max(0, int(os.environ.get('IMAGE2PPT_MAX_SVG_SINGLE_RETRIES', '4')))
        except ValueError:
            return 4
    try:
        return max(0, current_config().synthesis.max_svg_single_retries)
    except ValueError:
        return 4


def _single_svg_max_tokens():
    if active_config.get() is None:
        try:
            return max(256, min(3072, int(os.environ.get('IMAGE2PPT_SVG_SINGLE_MAX_TOKENS', '3072'))))
        except ValueError:
            return 3072
    try:
        return max(256, min(3072, current_config().synthesis.svg_single_max_tokens))
    except ValueError:
        return 3072


def try_vectorize_assets(src_rgb, candidates, ocr_lines, out_dir: Path, *, cache_dir=None, service_url=None, clean_rgb=None, icon_pool=None, settled_mask=None):
    if not candidates or _require_fitz() is None: return {}
    cfg = current_config()
    if service_url is None and not cfg.services.unlimited_svg.enabled:
        return {}
    url = service_url or cfg.services.unlimited_svg.url
    if not url: return {}
    out_dir=Path(out_dir); client=UnlimitedSvgClient(url,cache_dir or out_dir/'svg-cache'); generated={}
    valid=[c for c in candidates if len(c['bbox'])==4 and min(c['bbox'][2:])>=14 and c['bbox'][0]>=0 and c['bbox'][1]>=0 and c['bbox'][0]+c['bbox'][2]<=src_rgb.shape[1] and c['bbox'][1]+c['bbox'][3]<=src_rgb.shape[0]]
    # Two icons per request keep generation within the server token budget.
    ordered=sorted(valid,key=lambda c:(0 if c.get('kind')=='badge' else 1, c['bbox'][2]*c['bbox'][3]))[:_max_svg_candidates()]
    feed_rgb = clean_rgb if isinstance(clean_rgb, np.ndarray) and clean_rgb.shape == src_rgb.shape else src_rgb
    if icon_pool is not None:
        allowed = []
        for candidate in ordered:
            x, y, w, h = map(int, candidate['bbox'])
            if not icon_pool.is_rejected(feed_rgb[y:y+h, x:x+w], w, h, candidate['kind']):
                allowed.append(candidate)
        ordered = allowed
    if icon_pool is not None:
        for candidate in ordered:
            x, y, w, h = map(int, candidate['bbox'])
            text_boxes = [(a-x, b-y, cw, ch) for a, b, cw, ch in candidate.get('erase_text_bboxes', [])]
            hit = icon_pool.lookup(feed_rgb[y:y+h, x:x+w], w, h, candidate['kind'], src_crop=src_rgb[y:y+h, x:x+w], erase_text_bboxes=text_boxes, settled_crop=settled_mask[y:y+h, x:x+w] if settled_mask is not None else None)
            if hit:
                generated[candidate['id']] = hit
    for sheet,cells in pack_sprite_sheet(feed_rgb,[c for c in ordered if max(c['bbox'][2:])<=520 and c['id'] not in generated]):
        svg=client.generate_svg(sheet,max_new_tokens=3072,trim_padding=False)
        if svg:
            try: generated.update(split_sprite_svg(svg,cells))
            except Exception: pass
    result={}
    single_attempted = set()
    deterministic_rejections = set()
    if _max_svg_single_retries() == 0:
        deterministic_rejections.update(generated)
    # Second pass retries only rejected or missing sprite candidates individually.
    retry_order = sorted(ordered, key=lambda c: 0 if c.get('kind') in ('icon', 'illustration') else 1)
    for attempt, c in [(False, c) for c in ordered] + [(True, c) for c in retry_order]:
        if c['id'] in result:
            continue
        try:
            x,y,w,h=map(int,c['bbox'])
            svg=generated.pop(c['id'], None)
            if not svg:
                if not attempt or c['id'] in single_attempted or len(single_attempted) >= _max_svg_single_retries():
                    continue
                single_attempted.add(c['id'])
                svg=client.generate_svg(feed_rgb[y:y+h,x:x+w],max_new_tokens=_single_svg_max_tokens(),trim_padding=True)
                if svg is not None:
                    deterministic_rejections.add(c['id'])
            if not svg: continue
            x,y,w,h=map(int,c['bbox']); boxes=list(c.get('erase_text_bboxes',[]))
            if c['kind'] in ('badge','connector'):
                boxes.extend(line['bbox'] for line in ocr_lines if 'bbox' in line and _overlap((x,y,x+w,y+h),(line['bbox'][0],line['bbox'][1],line['bbox'][0]+line['bbox'][2],line['bbox'][1]+line['bbox'][3]))>0)
            vx,vy,vw,vh=_view(ET.fromstring(svg))
            svg=clean_and_deletter_svg(svg,[(vx+(a-x)*vw/w,vy+(b-y)*vh/h,cw*vw/w,ch*vh/h) for a,b,cw,ch in boxes], source_crop=feed_rgb[y:y+h,x:x+w])
            rgba=_strip_border_bg_rgba(rasterize_svg(svg,w,h), feed_rgb[y:y+h,x:x+w]); alpha=rgba[:,:,3]
            if np.mean(alpha==0)>=.94 or np.mean(alpha>=200)<.03: continue
            mask=alpha>=180
            for a,b,cw,ch in boxes:
                mask[max(0,int(b-y)):min(h,int(b+ch-y)),max(0,int(a-x)):min(w,int(a+cw-x))]=False
            if not mask.any(): continue
            mae=float(np.abs(rgba[:,:,:3].astype(float)-feed_rgb[y:y+h,x:x+w])[mask].mean())
            unsettled_mask = mask & ~settled_mask[y:y+h,x:x+w].astype(bool) if settled_mask is not None else mask
            if unsettled_mask.any() and np.abs(rgba[:,:,:3].astype(float)-src_rgb[y:y+h,x:x+w])[unsettled_mask].mean() > 24:
                continue
            if mae>24: continue
            if Path(c['id']).name!=c['id']: continue
            out_dir.mkdir(parents=True,exist_ok=True); png=out_dir/f"{c['id']}.png"; vector=png.with_suffix('.svg')
            Image.fromarray(rgba).save(png); vector.write_text(svg,encoding='utf-8')
            if icon_pool is not None:
                icon_pool.store(feed_rgb[y:y+h, x:x+w], svg, w, h, c['kind'])
            result[c['id']]=dict(id=c['id'],png_path=png,svg_path=vector,bbox=[x,y,w,h],rgba=rgba,mae=mae,custom_paths=None)
        except (ValueError,IndexError,ET.ParseError,RuntimeError,OSError): continue
    if icon_pool is not None:
        for candidate in ordered:
            attempted = candidate['id'] in deterministic_rejections
            if attempted and candidate['id'] not in result:
                x, y, w, h = map(int, candidate['bbox'])
                icon_pool.mark_rejected(feed_rgb[y:y+h, x:x+w], w, h, candidate['kind'])
    return result
