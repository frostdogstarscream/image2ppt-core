"""Real Office checks, scoped to this worker's copies; never quit user Office."""
import gc
import json
import math
from pathlib import Path
import shutil
import time
import io, hashlib, posixpath, zipfile, xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from .materialize import digest, pptx_slide_count, write


class OfficeValidationError(ValueError):
    code='OFFICE_VALIDATION_FAILED'
    def __init__(self,object_id,reason):
        self.object_id=object_id
        super().__init__(reason)


def _normalize_com_runs(runs, size_tol: float = 0.12) -> list[tuple]:
    """Canonicalize COM text runs so WPS standalone `\\r` runs match pre-save trailing `\\r` runs."""
    norm: list[tuple] = []
    for r in runs:
        if len(r) != 6:
            norm.append(tuple(r))
            continue
        txt = str(r[0]).replace('\r', '').replace('\n', '')
        if not txt:
            continue
        cur = (txt, str(r[1]), str(r[2]), float(r[3]), int(r[4]), int(r[5]))
        if (
            norm
            and len(norm[-1]) == 6
            and (norm[-1][1], norm[-1][2], norm[-1][4], norm[-1][5]) == (cur[1], cur[2], cur[4], cur[5])
            and abs(norm[-1][3] - cur[3]) <= size_tol
        ):
            prev = norm[-1]
            norm[-1] = (prev[0] + cur[0], prev[1], prev[2], prev[3], prev[4], prev[5])
        else:
            norm.append(cur)
    return norm


def _text_runs_match(got_runs, want_runs, size_tol: float = 0.12) -> bool:
    """Compare COM text runs allowing OOXML/WPS 0.1pt quantization & standalone `\\r` run splits."""
    g_norm = _normalize_com_runs(got_runs, size_tol=size_tol)
    w_norm = _normalize_com_runs(want_runs, size_tol=size_tol)
    if len(g_norm) != len(w_norm):
        return False
    for g_run, w_run in zip(g_norm, w_norm):
        if len(g_run) != 6 or len(w_run) != 6:
            if g_run != w_run:
                return False
            continue
        if (g_run[0], g_run[1], g_run[2], g_run[4], g_run[5]) != (w_run[0], w_run[1], w_run[2], w_run[4], w_run[5]):
            return False
        if abs(float(g_run[3]) - float(w_run[3])) > size_tol:
            return False
    return True


def _shape_sig_matches(got_sig, want_sig, *, geom_tol: float = 0.1, size_tol: float = 0.12) -> bool:
    """Compare shape COM signatures allowing bounded geometry/font-size serialization jitter."""
    if len(got_sig) < 7 or len(want_sig) < 7:
        return got_sig == want_sig
    if any(abs(float(a) - float(b)) > geom_tol for a, b in zip(got_sig[:5], want_sig[:5])):
        return False
    if got_sig[5] != want_sig[5]:
        return False
    return _text_runs_match(got_sig[6], want_sig[6], size_tol=size_tol)


def scale_text(tr, factor):
    """Scale absolute paragraph pitch together with glyph size in an edit probe."""
    for index in range(1, tr.Runs().Count+1):
        font = tr.Runs(index).Font
        font.Size = max(1.0, round(float(font.Size) * factor, 2))
    for index in range(1, tr.Paragraphs().Count+1):
        paragraph = tr.Paragraphs(index).ParagraphFormat
        for rule, spacing in (('LineRuleWithin', 'SpaceWithin'),
                              ('LineRuleBefore', 'SpaceBefore'), ('LineRuleAfter', 'SpaceAfter')):
            value = getattr(paragraph, spacing)
            if getattr(paragraph, rule) == 0 and value > 0:
                setattr(paragraph, spacing, round(float(value) * factor, 2))


def verify_pictures(pptx,irs,deleted=None,*,cache=None):
    ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main',
        'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    if deleted is None:
        deleted_set=set()
    elif isinstance(deleted,tuple) and len(deleted)==2 and isinstance(deleted[0],int):
        deleted_set={deleted}
    else:
        deleted_set=set(deleted)
    if cache is not None and 'verified_media_sha' in cache:
        with zipfile.ZipFile(pptx) as z:
            for i,_ in enumerate(irs,1):
                xml=ET.fromstring(z.read(f'ppt/slides/slide{i}.xml'));rels=ET.fromstring(z.read(f'ppt/slides/_rels/slide{i}.xml.rels'))
                mapping={r.get('Id'):r.get('Target') for r in rels};pictures={}
                for pic in xml.findall('.//p:pic',ns):
                    name=pic.find('p:nvPicPr/p:cNvPr',ns).get('name')
                    if name in pictures:raise ValueError('duplicate final picture identity')
                    target=mapping[pic.find('.//a:blip',ns).get('{'+ns['r']+'}embed')]
                    media=target.lstrip('/') if target.startswith('/') else posixpath.normpath('ppt/slides/'+target)
                    pictures[name]=media
                for nid in cache['ir_image_ids'][i]:
                    if (i,nid) in deleted_set:continue
                    if nid not in pictures:raise ValueError('final picture asset binding mismatch')
                    raw_bytes=z.read(pictures[nid])
                    if hashlib.sha256(raw_bytes).hexdigest()==cache['verified_media_sha'][(i,nid)]:continue
                    wanted=np.array(Image.open(cache['wanted'][(i,nid)]).convert('RGBA'))
                    got=np.array(Image.open(io.BytesIO(raw_bytes)).convert('RGBA'))
                    if got.shape!=wanted.shape or not np.array_equal(got[...,3],wanted[...,3]) or not np.array_equal(got[...,:3][wanted[...,3]>0],wanted[...,:3][wanted[...,3]>0]):
                        raise ValueError('embedded Alpha or visible RGB changed')
        return
    cache_media_sha={};cache_wanted={};cache_ir_ids={}
    with zipfile.ZipFile(pptx) as z:
        for i,irfile in enumerate(irs,1):
            irfile=Path(irfile);ir=json.loads(irfile.read_text(encoding='utf-8'));assets={a['id']:a for a in ir['assets']}
            xml=ET.fromstring(z.read(f'ppt/slides/slide{i}.xml'));rels=ET.fromstring(z.read(f'ppt/slides/_rels/slide{i}.xml.rels'))
            mapping={r.get('Id'):r.get('Target') for r in rels};pictures={};media_sha={}
            for pic in xml.findall('.//p:pic',ns):
                name=pic.find('p:nvPicPr/p:cNvPr',ns).get('name')
                if name in pictures:raise ValueError('duplicate final picture identity')
                target=mapping[pic.find('.//a:blip',ns).get('{'+ns['r']+'}embed')]
                media=target.lstrip('/') if target.startswith('/') else posixpath.normpath('ppt/slides/'+target)
                pictures[name]=media
            cache_ir_ids[i]=[node['id'] for node in ir['nodes'] if node['type']=='image']
            for node in ir['nodes']:
                if node['type']!='image' or (i,node['id']) in deleted_set:continue
                a=assets[node['asset_id']];file=(irfile.parent/a['path']).resolve()
                if digest(file)!=a['sha256'] or node['id'] not in pictures:raise ValueError('final picture asset binding mismatch')
                raw_bytes=z.read(pictures[node['id']])
                media_sha[node['id']]=hashlib.sha256(raw_bytes).hexdigest()
                wanted=np.array(Image.open(file).convert('RGBA'));got=np.array(Image.open(io.BytesIO(raw_bytes)).convert('RGBA'))
                if got.shape!=wanted.shape or not np.array_equal(got[...,3],wanted[...,3]) or not np.array_equal(got[...,:3][wanted[...,3]>0],wanted[...,:3][wanted[...,3]>0]):
                    raise ValueError('embedded Alpha or visible RGB changed')
                if cache is not None:
                    cache_media_sha[(i,node['id'])]=media_sha[node['id']]
                    cache_wanted[(i,node['id'])]=str(file)
    if cache is not None and not deleted_set:
        cache['verified_media_sha']=cache_media_sha
        cache['wanted']=cache_wanted
        cache['ir_image_ids']=cache_ir_ids


def leaf_shapes(shapes):
    for shape in shapes:
        if shape.Type==6:
            yield from leaf_shapes(shape.GroupItems)
        else:
            yield shape


def _px_window(boxes_pt, sx, sy, pw, ph, pad_px, extra_px_boxes=()):
    """Compute clamped pixel window `(x0, y0, x1, y1)` covering point boxes and pixel boxes."""
    x0, y0, x1, y1 = pw, ph, 0, 0
    for b in boxes_pt:
        bx, by, bw, bh = b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy
        x0 = min(x0, max(0, int(bx) - pad_px))
        y0 = min(y0, max(0, int(by) - pad_px))
        x1 = max(x1, min(pw, int(np.ceil(bx + bw)) + pad_px))
        y1 = max(y1, min(ph, int(np.ceil(by + bh)) + pad_px))
    for pb in extra_px_boxes:
        if not pb or len(pb) != 4:
            continue
        bx, by, bw, bh = [float(v) for v in pb]
        x0 = min(x0, max(0, int(bx) - pad_px))
        y0 = min(y0, max(0, int(by) - pad_px))
        x1 = max(x1, min(pw, int(np.ceil(bx + bw)) + pad_px))
        y1 = max(y1, min(ph, int(np.ceil(by + bh)) + pad_px))
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0, 0)
    return (x0, y0, x1, y1)


def _windows_disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def _partition_disjoint_batches(names, windows, max_batch_size=16):
    """Partition object names into chromatic batches whose influence windows are pairwise disjoint."""
    batches = []
    batch_boxes = []
    for name in names:
        win = windows[name]
        placed = False
        for idx, b_names in enumerate(batches):
            if len(b_names) >= max_batch_size:
                continue
            if all(_windows_disjoint(win, other_win) for other_win in batch_boxes[idx]):
                b_names.append(name)
                batch_boxes[idx].append(win)
                placed = True
                break
        if not placed:
            batches.append([name])
            batch_boxes.append([win])
    return batches


def _node_bleed_margin_px(node: dict) -> int:
    """Compute safe pixel margin around a SlideIR node (accounts for outer shadows and thick/arrowed lines)."""
    margin = 4
    sh = node.get('shadow')
    if isinstance(sh, dict):
        blur = float(sh.get('blur_px', 0.0) or 0.0)
        dx = float(sh.get('offset_x_px', 0.0) or 0.0)
        dy = float(sh.get('offset_y_px', 0.0) or 0.0)
        margin = max(margin, math.ceil(blur * 2.5 + math.hypot(dx, dy)) + 6)
    ln = node.get('line')
    if isinstance(ln, dict):
        lw_px = float(ln.get('width_pt', 0.0) or 0.0) * 96.0 / 72.0
        has_end = ln.get('head_end') not in (None, 'none') or ln.get('tail_end') not in (None, 'none')
        if lw_px > 0 or has_end:
            margin = max(margin, math.ceil(lw_px * 1.5) + (10 if has_end else 0) + 4)
    return margin


def inspect(pptx,irs,output,*,render_only=False,target_ids=None,actions=('delete','move-scale')):
    import os
    import pythoncom
    from pywintypes import com_error
    import win32com.client
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);pptx=Path(pptx).resolve();original=digest(pptx)
    slide_count = pptx_slide_count(pptx)
    if not slide_count or slide_count != len(irs):
        raise ValueError('PPTX slide count does not match the supplied IR pages')
    pythoncom.CoInitialize()
    requested_actions=tuple(actions) if actions is not None else ('delete','move-scale')
    if not requested_actions:
        requested_actions=('delete','move-scale')
    app=None
    for attempt in range(3):
        for progid in ('PowerPoint.Application','KWPP.Application'):
            try:
                app=win32com.client.Dispatch(progid)
                try:
                    app.DisplayAlerts=0
                except Exception:
                    pass
                _ = app.Version
                break
            except Exception:
                app=None
        if app is not None:
            break
        if attempt==2:
            raise RuntimeError('Unable to dispatch PowerPoint.Application or KWPP.Application')
        time.sleep(0.4*(attempt+1))
    deck=None;records=[];current_id=None
    def text_styles(s):
        if not (s.HasTextFrame and s.TextFrame.HasText):return ()
        tr=s.TextFrame.TextRange
        return tuple((str(tr.Runs(j).Text),str(tr.Runs(j).Font.Name),str(tr.Runs(j).Font.NameFarEast),
            float(tr.Runs(j).Font.Size),int(tr.Runs(j).Font.Bold),int(tr.Runs(j).Font.Color.RGB)) for j in range(1,tr.Runs().Count+1))
    def shape_signature(s):
        return (float(s.Left),float(s.Top),float(s.Width),float(s.Height),float(s.Rotation),
            str(s.TextFrame.TextRange.Text) if s.HasTextFrame and s.TextFrame.HasText else '',text_styles(s))
    def signature(slide):
        return {str(s.Name):shape_signature(s) for s in leaf_shapes(slide.Shapes)}
    def _run_single(i,name,action,sig,before,pw,ph,sx,sy,pic_cache,margin_map):
        nonlocal deck,current_id
        current_id=name
        file=output/f'{i:02d}-{name}-{action}.pptx';shutil.copyfile(pptx,file)
        deck=app.Presentations.Open(str(file),ReadOnly=False,Untitled=False,WithWindow=False)
        slide=deck.Slides(i);s=next(s for s in leaf_shapes(slide.Shapes) if str(s.Name)==name);old=sig[name];wanted=None
        if action=='delete':s.Delete()
        else:
            s.Left+=12;s.Top+=8;s.Width*=.9;s.Height*=.9
            if s.HasTextFrame and s.TextFrame.HasText:
                tr=s.TextFrame.TextRange
                # A scale probe includes glyphs, not just the frame.
                scale_text(tr,.9)
            wanted=shape_signature(s)
        deck.Save();deck.Close();deck=None
        verify_pictures(file,irs,(i,name) if action=='delete' else None,cache=pic_cache)
        deck=app.Presentations.Open(str(file),ReadOnly=True,Untitled=False,WithWindow=False)
        slide=deck.Slides(i);got=signature(slide)
        if set(got) - {name} != set(sig) - {name} or any(not _shape_sig_matches(got[k], sig[k]) for k in sig if k != name):
            raise ValueError('Office changed sibling')
        if action=='delete' and name in got:raise ValueError('Office deletion did not persist')
        if wanted and (name not in got or any(abs(a-b)>.1 for a,b in zip(got[name][:5],wanted[:5]))):raise ValueError('Office transform did not persist')
        if wanted and (got[name][5] != wanted[5] or not _text_runs_match(got[name][6], wanted[6])):raise ValueError('Office target text or effective run style did not persist')
        png=output/f'{i:02d}-{name}-{action}.png';slide.Export(str(png),'PNG',pw,ph)
        after=np.array(Image.open(png).convert('RGB'))
        allowed=np.zeros((ph,pw),bool)
        pad=margin_map.get(name,4)
        for b in [old]+([wanted] if wanted else []):
            x,y,w,h=b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy
            allowed[max(0,int(y)-pad):min(ph,int(np.ceil(y+h))+pad),max(0,int(x)-pad):min(pw,int(np.ceil(x+w))+pad)]=True
        diff_out=np.abs(before.astype(np.int16)-after.astype(np.int16)).max(2)
        out_mask=(diff_out>2)&~allowed
        outside=int(out_mask.sum())
        if 0<outside<=8 and int(diff_out[out_mask].max())<=9:
            outside=0
        if outside:raise ValueError('Office changed pixels outside transaction')
        deck.Close();deck=None
        return {'page':i,'id':name,'action':action,'saved_reopened':True,'outside_pixels':outside}
    def _try_run_batch(i,b_idx,batch_names,action,sig,before,influence_windows,pw,ph,sx,sy,pic_cache,margin_map):
        nonlocal deck
        batch_file=output/f'{i:02d}-batch-{b_idx:02d}-{action}.pptx'
        batch_png=output/f'{i:02d}-batch-{b_idx:02d}-{action}.png'
        shutil.copyfile(pptx,batch_file)
        batch_set=set(batch_names)
        wanted_map={}
        local_deck=None
        try:
            local_deck=app.Presentations.Open(str(batch_file),ReadOnly=False,Untitled=False,WithWindow=False)
            slide=local_deck.Slides(i)
            by_name={str(s.Name):s for s in leaf_shapes(slide.Shapes)}
            for name in batch_names:
                s=by_name[name]
                if action=='delete':s.Delete()
                else:
                    s.Left+=12;s.Top+=8;s.Width*=.9;s.Height*=.9
                    if s.HasTextFrame and s.TextFrame.HasText:
                        scale_text(s.TextFrame.TextRange,.9)
                    wanted_map[name]=shape_signature(s)
            local_deck.Save();local_deck.Close();local_deck=None
            verify_pictures(batch_file,irs,{(i,n) for n in batch_names} if action=='delete' else None,cache=pic_cache)
            local_deck=app.Presentations.Open(str(batch_file),ReadOnly=True,Untitled=False,WithWindow=False)
            slide=local_deck.Slides(i);got=signature(slide)
            if set(got) - batch_set != set(sig) - batch_set or any(not _shape_sig_matches(got[k], sig[k]) for k in sig if k not in batch_set):
                raise ValueError('Office changed sibling in batch')
            for name in batch_names:
                if action=='delete':
                    if name in got:raise ValueError('Office deletion did not persist in batch')
                else:
                    wanted=wanted_map[name]
                    if name not in got or any(abs(a-b)>.1 for a,b in zip(got[name][:5],wanted[:5])):
                        raise ValueError('Office transform did not persist in batch')
                    if got[name][5] != wanted[5] or not _text_runs_match(got[name][6], wanted[6]):
                        raise ValueError('Office target text or effective run style did not persist in batch')
            slide.Export(str(batch_png),'PNG',pw,ph)
            local_deck.Close();local_deck=None
            batch_after=np.array(Image.open(batch_png).convert('RGB'))
            union_allowed=np.zeros((ph,pw),bool)
            for name in batch_names:
                pad=margin_map.get(name,4)
                boxes=[sig[name]]+([wanted_map[name]] if name in wanted_map else [])
                for b in boxes:
                    x,y,w,h=b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy
                    union_allowed[max(0,int(y)-pad):min(ph,int(np.ceil(y+h))+pad),max(0,int(x)-pad):min(pw,int(np.ceil(x+w))+pad)]=True
            diff_out_b=np.abs(before.astype(np.int16)-batch_after.astype(np.int16)).max(2)
            out_mask_b=(diff_out_b>2)&~union_allowed
            outside=int(out_mask_b.sum())
            if 0<outside<=8*max(1,len(batch_names)) and int(diff_out_b[out_mask_b].max())<=9:
                outside=0
            if outside:
                raise ValueError('Office changed pixels outside batch transaction')
            if action=='delete':
                for name in batch_names:
                    ix0,iy0,ix1,iy1=influence_windows[name]
                    single=before.copy()
                    single[iy0:iy1,ix0:ix1]=batch_after[iy0:iy1,ix0:ix1]
                    Image.fromarray(single).save(output/f'{i:02d}-{name}-delete.png')
            return {name:{'page':i,'id':name,'action':action,'saved_reopened':True,'outside_pixels':0} for name in batch_names}
        except Exception:
            return None
        finally:
            if local_deck is not None:
                try:local_deck.Close()
                except Exception:pass
            batch_file.unlink(missing_ok=True)
            batch_png.unlink(missing_ok=True)
    try:
        pic_cache={}
        verify_pictures(pptx,irs,cache=pic_cache)
        deck=app.Presentations.Open(str(pptx),ReadOnly=True,Untitled=False,WithWindow=False)
        if deck.Slides.Count != slide_count:
            raise ValueError('Office slide count does not match the PPTX')
        pw=round(float(deck.PageSetup.SlideWidth)/.75);ph=round(float(deck.PageSetup.SlideHeight)/.75)
        sx=pw/float(deck.PageSetup.SlideWidth);sy=ph/float(deck.PageSetup.SlideHeight);inventory=[];before_arrays={};restore_maps={};margin_maps={}
        page_sha256s = []
        for i,file in enumerate(irs,1):
            irpath=Path(file)
            ir=json.loads(irpath.read_text(encoding='utf-8'));slide=deck.Slides(i)
            before_png=output/f'page-{i:02d}-before.png'
            source_width, source_height = ir.get('canvas', {}).get('source_px', (pw, ph))
            export_size = (source_width, source_height) if render_only else (pw, ph)
            slide.Export(str(before_png), 'PNG', *export_size)
            before_arrays[i]=np.array(Image.open(before_png).convert('RGB'))
            # A text frame can fit on the slide while its last rendered line spills
            # over the following heading. Record the actual lines in source pixels.
            text_scale_x = source_width / float(deck.PageSetup.SlideWidth)
            text_scale_y = source_height / float(deck.PageSetup.SlideHeight)
            text_ids = {node['id'] for node in ir['nodes'] if node['type'] == 'text'}
            tables = {node['id']: node['rows'] for node in ir['nodes'] if node['type'] == 'table'}
            text_layout = {}

            def record_lines(name, shape, expected=None, origin=(0., 0.)):
                try:
                    text_range = shape.TextFrame.TextRange
                    lines = []
                    for line_index in range(1, text_range.Lines().Count + 1):
                        line = text_range.Lines(line_index, 1)
                        left, top = origin[0] + float(line.BoundLeft), origin[1] + float(line.BoundTop)
                        lines.append({'left': round(left * text_scale_x, 2), 'top': round(top * text_scale_y, 2),
                                      'right': round((left + float(line.BoundWidth)) * text_scale_x, 2),
                                      'bottom': round((top + float(line.BoundHeight)) * text_scale_y, 2)})
                        if expected is not None:
                            lines[-1]['text'] = str(line.Text).rstrip('\r\n\v')
                    if expected is not None:
                        expected_lines = [''.join(part.split()) for part in str(expected).splitlines()]
                        observed_lines = [''.join(item['text'].split()) for item in lines]
                        if ''.join(expected_lines) != ''.join(observed_lines):
                            return
                        # An equal line count can still contain a different word wrap after display scaling.
                        if len(expected_lines) == len(observed_lines) and expected_lines != observed_lines:
                            return
                    text_layout[name] = {'lines': lines}
                except (AttributeError, com_error):
                    # Some Office-compatible applications do not expose line bounds.
                    return

            for shape in leaf_shapes(slide.Shapes):
                name = str(shape.Name)
                if name in text_ids:
                    record_lines(name,shape)
                if name not in tables:
                    continue
                try:
                    table = shape.Table
                    # PowerPoint returns line bounds in the cell's local frame. Use the actual Office
                    # column widths and row heights because Office may expand a row to fit its contents.
                    columns = [float(shape.Left)]
                    for c in range(1, table.Columns.Count + 1):
                        columns.append(columns[-1] + float(table.Columns(c).Width))
                    row_top = float(shape.Top)
                    for r, row in enumerate(tables[name], 1):
                        for c, expected in enumerate(row, 1):
                            record_lines(f'{name}[{r},{c}]', table.Cell(r,c).Shape, expected, (columns[c-1], row_top))
                        row_top += float(table.Rows(r).Height)
                except (AttributeError, com_error):
                    continue
            page_sha256s.append(digest(before_png))
            write(output / f'page-{i:02d}-text.json',
                  {'pptx_sha256': original, 'png_sha256': page_sha256s[-1], 'slide': i, 'source_px': [source_width, source_height],
                   'objects': text_layout})
            sig=signature(slide);targets=[] if render_only else [n['id'] for n in ir['nodes'] if n['id']!='source-plate'
                and (target_ids is None or n['id'] in target_ids)]
            if not set(targets)<=set(sig):raise ValueError('compiled object inventory mismatch')
            scene_file=irpath.parent/'scene.json'
            rmap={}
            if scene_file.is_file():
                sel=json.loads(scene_file.read_text(encoding='utf-8')).get('selected',{})
                rmap={oid:rec.get('restore_bbox') for oid,rec in sel.items() if rec.get('restore_bbox')}
            restore_maps[i]=rmap
            margin_maps[i]={n['id']:_node_bleed_margin_px(n) for n in ir['nodes']}
            inventory.append((i,targets,sig))
        deck.Close();deck=None
        for i,targets,sig in inventory:
            before=before_arrays[i]
            rmap=restore_maps[i]
            margin_map=margin_maps[i]
            records_by_key={}
            for action in requested_actions:
                influence_windows={}
                for name in targets:
                    old=sig[name][:4]
                    boxes=[old]
                    if action=='move-scale':
                        boxes.append((old[0]+12,old[1]+8,old[2]*.9,old[3]*.9))
                    extra=[rmap[name]] if name in rmap else ()
                    win_pad=max(16,margin_map.get(name,4)+12)
                    influence_windows[name]=_px_window(boxes,sx,sy,pw,ph,pad_px=win_pad,extra_px_boxes=extra)
                batches=_partition_disjoint_batches(targets,influence_windows,max_batch_size=16)
                for b_idx,batch_names in enumerate(batches):
                    if len(batch_names)>1:
                        batch_recs=_try_run_batch(i,b_idx,batch_names,action,sig,before,influence_windows,pw,ph,sx,sy,pic_cache,margin_map)
                        if batch_recs is not None:
                            for name,rec in batch_recs.items():
                                records_by_key[(name,action)]=rec
                            continue
                    for name in batch_names:
                        records_by_key[(name,action)]=_run_single(i,name,action,sig,before,pw,ph,sx,sy,pic_cache,margin_map)
            for name in targets:
                for action in requested_actions:
                    records.append(records_by_key[(name,action)])
        if digest(pptx)!=original:raise ValueError('Office modified original')
        result={'status':'PASS_APP_AUTOMATED','pptx_sha256':original,'slide_count':slide_count,'page_sha256s':page_sha256s,'records':records,'human_acceptance':False,
                'edit_checked':not render_only,'embedded_alpha_and_visible_rgb_checked':True,'powerpoint_version':app.Version}
        write(output/'report.json',result);return result
    except Exception as exc:
        write(output/'report.json',{'status':'FAIL_APP_AUTOMATED','failed_object_id':current_id,
              'reason':str(exc)[:400],'error_type':type(exc).__name__,'records':records,
              'pptx_sha256':original,'slide_count':slide_count,'human_acceptance':False})
        raise OfficeValidationError(current_id,str(exc)) from None
    finally:
        if deck is not None:
            try:deck.Close()
            except Exception:pass
        deck=None
        app=None
        gc.collect()
        pythoncom.CoUninitialize()
