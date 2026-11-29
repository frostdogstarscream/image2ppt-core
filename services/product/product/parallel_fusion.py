"""First barrier: explicit ownership and relationships, never rectangle erasure."""
import copy
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .parallel_contracts import AssetEvidence, Relation, SceneGraph, SurfaceEvidence, TextEvidence
from .contracts import Shape, intersection
from .object_contracts import ClosedObject
from .object_extract import rectangle


def is_decorative_subspan(item, line):
    """True when item covers the complete alphanumeric core of an OCR line whose
    only omitted prefix/suffix characters are non-alphanumeric decorative marks."""
    item_text = (item.text if hasattr(item, 'text') else item['text']).replace(' ', '').replace('\n', '')
    line_text = line.get('text', '').replace(' ', '').replace('\n', '')
    if len(item_text) < 2 or item_text == line_text or line_text.count(item_text) != 1:
        return False
    idx = line_text.find(item_text)
    prefix, suffix = line_text[:idx], line_text[idx + len(item_text):]
    if not (prefix or suffix) or any(ch.isalnum() for ch in (prefix + suffix)):
        return False
    x, y, w, h = item.bbox if hasattr(item, 'bbox') else item['bbox']
    lx, ly, lw, lh = line['bbox']
    if lw <= 0 or lh <= 0 or w <= 0 or h <= 0:
        return False
    slack = max(3.0, min(8.0, lh * 0.15))
    bounded = (x >= lx - slack and y >= ly - slack and x + w <= lx + lw + slack and y + h <= ly + lh + slack)
    vertical = (y <= ly + 4.0 and y + h >= ly + lh - 4.0)
    min_width = lw * max(0.35, (len(item_text) / len(line_text)) * 0.6)
    anchor_left = True if prefix else (x <= lx + 4.0)
    anchor_right = True if suffix else (x + w >= lx + lw - 4.0)
    return bool(bounded and vertical and w >= min_width and anchor_left and anchor_right)


def fuse(snap,branches,ocr):
    text,asset,surface=(branches[k] for k in ('text','asset','surface'))
    ownership={n.id:'RESOLVED' for n in [*text.texts,*asset.objects,*surface.shapes]};relations=[]
    lines={n['id']:n for n in ocr.get('lines',[])}
    users={i:sorted([t for t in text.texts if i in text.members.get(t.id,[])],key=lambda t:(t.bbox[0],t.bbox[1])) for i in lines}
    styles={s.id for s in text.styles};w,h=snap['image_size']
    for n in [*text.texts,*asset.objects,*surface.shapes]:
        x,y,bw,bh=n.bbox
        if min(x,y)<0 or min(bw,bh)<=0 or x+bw>w or y+bh>h:ownership[n.id]='UNOWNED'
    for a in asset.objects:
        for p in [*a.parts,*a.exclusions]:
            x,y,bw,bh=p.bbox
            if min(x,y)<0 or min(bw,bh)<=0 or x+bw>w or y+bh>h:ownership[a.id]='UNOWNED'
        if any('/' in name or '\\' in name or not name.endswith('.png') for name in a.layers):ownership[a.id]='UNOWNED'
    for t in text.texts:
        ids=text.members.get(t.id,[])
        # OCR contradictions stay source raster. Spaces may differ in grouping.
        norm=lambda s:s.replace(' ','').replace('\n','')
        if not ids or any(i not in lines or lines[i]['score']<.85 for i in ids):ownership[t.id]='AMBIGUOUS'
        elif len(ids)==1 and len(users[ids[0]])>1:
            # One OCR line may contain a separate sequence number and heading.
            # Joint exact coverage is required; overlapping repeated text fails.
            if norm(''.join(x.text for x in users[ids[0]]))!=norm(lines[ids[0]]['text']):ownership[t.id]='AMBIGUOUS'
        elif norm(''.join(lines[i]['text'] for i in ids))!=norm(t.text):
            if not (len(ids)==1 and len(users[ids[0]])==1 and is_decorative_subspan(t,lines[ids[0]])):
                ownership[t.id]='AMBIGUOUS'
        if t.style not in styles or any(s.style not in styles for s in t.spans):ownership[t.id]='UNOWNED'
        if t.spans and ''.join(s.text for s in t.spans)!=t.text:ownership[t.id]='UNOWNED'
        for a in asset.objects:
            overlap=intersection(t.bbox,a.bbox)
            if not overlap:continue
            intrinsic=a.text_policy=='intrinsic_label' and t.text.replace('\n','').replace(' ','') in a.intrinsic_text.replace(' ','')
            kind='intrinsic_text' if intrinsic else 'label_for'
            relations.append(Relation(source=t.id,target=a.id,kind=kind,status='RESOLVED' if intrinsic else 'AMBIGUOUS',evidence=['source','ocr','asset-intent']))
            if intrinsic:ownership[t.id]='UNOWNED'  # lettering remains with the raster logo
    for b in surface.shapes:
        for n in [*text.texts,*asset.objects]:
            if intersection(b.bbox,n.bbox)>=n.bbox[2]*n.bbox[3]*.99:
                relations.append(Relation(source=b.id,target=n.id,kind='contains',status='RESOLVED',evidence=['surface-geometry','source']))
    for a in asset.objects:
        description=a.description.lower()
        background_intent=a.kind in ('decoration','shadow','glow') and any(word in description for word in
            ('background','card','banner','plate','底板','底色','背景','卡片'))
        if not background_intent:continue
        for b in surface.shapes:
            if ownership[b.id]!='RESOLVED':continue
            if b.geometry not in ('rect','roundRect'):continue
            overlap=intersection(a.bbox,b.bbox);union=a.bbox[2]*a.bbox[3]+b.bbox[2]*b.bbox[3]-overlap
            if overlap/max(1,union)>.75:
                # Two independent semantic branches agree on a backing role.
                # It is not a PNG allowed to erase text or neighboring icons.
                ownership[a.id]='UNOWNED'
                relations.append(Relation(source=a.id,target=b.id,kind='part_of',status='RESOLVED',evidence=['asset-background-intent','surface-geometry','source']))
                break
        if ownership[a.id]=='UNOWNED' or len(a.parts)<2:continue
        # A grouped set of backing panels can correspond to several native
        # Surface proposals. Each declared part needs its own corroboration.
        matches=[]
        for part in a.parts:
            candidates=[]
            for b in surface.shapes:
                if ownership[b.id]!='RESOLVED' or b.geometry not in ('rect','roundRect'):continue
                overlap=intersection(part.bbox,b.bbox)
                union=part.bbox[2]*part.bbox[3]+b.bbox[2]*b.bbox[3]-overlap
                ratios=[part.bbox[i]/b.bbox[i] for i in (2,3)]
                if overlap/max(1,union)>=.6 and all(.8<=ratio<=1.25 for ratio in ratios):candidates.append((overlap/union,b))
            if not candidates:break
            matches.append(max(candidates,key=lambda pair:pair[0])[1])
        if len(matches)==len(a.parts) and len({b.id for b in matches})==len(matches):
            ownership[a.id]='UNOWNED'
            for b in matches:
                relations.append(Relation(source=a.id,target=b.id,kind='part_of',status='RESOLVED',
                    evidence=['asset-background-intent','surface-geometry','source','complete-background-parts']))
    # Connectivity and 2D overlap alone are not semantic contradictions.
    return SceneGraph.model_validate({'schema':'SceneGraph/1',**{k:snap[k] for k in ('source_sha256','image_size','transform')},
        'method_version':'r10-fusion/1','text':text.model_dump(),'asset':asset.model_dump(),'surface':surface.model_dump(),
        'ownership':ownership,'relations':[r.model_dump() for r in relations]})


def _detect_thin_border_mask(delta_max):
    """Mask 1-2px straight box borders spanning >=75% of the rim or >=85% of a wide crop
    so primary and secondary glyph masks never treat card frame lines as text."""
    h, w = delta_max.shape
    mask = np.zeros((h, w), dtype=bool)
    vis = delta_max > 10.0
    if w >= 20 and h >= 6:
        x0, x1 = (min(3, w // 4), max(min(3, w // 4) + 1, w - min(3, w // 4))) if w > 8 else (0, w)
        if x1 - x0 >= 16:
            frac_row = vis[:, x0:x1].mean(axis=1)
            ys = np.arange(h)
            in_rim = (ys < 4) | (ys >= h - 4)
            row_cov = ((in_rim & (frac_row >= 0.65)) | ((w >= 40) & (frac_row >= 0.85)))
            r = 0
            while r < h:
                if row_cov[r]:
                    end = r
                    while end + 1 < h and row_cov[end + 1]:
                        end += 1
                    if end - r + 1 <= 2:
                        mask[r:end + 1, :] = True
                    r = end + 1
                else:
                    r += 1
    if h >= 12 and w >= 10:
        frac_col = vis.mean(axis=0)
        xs = np.arange(w)
        in_col_rim = (xs < 4) | (xs >= w - 4)
        col_cov = ((in_col_rim & (frac_col >= 0.65)) | ((h >= 36) & (frac_col >= 0.85)))
        c = 0
        while c < w:
            if col_cov[c]:
                end = c
                while end + 1 < w and col_cov[end + 1]:
                    end += 1
                if end - c + 1 <= 2:
                    mask[:, c:end + 1] = True
                c = end + 1
            else:
                c += 1
    return mask


def _cluster_secondary_colors(pts, bgs, *, max_clusters=2, min_pixels=12):
    """Find up to `max_clusters` distinct secondary RGB foreground medians."""
    if len(pts) < min_pixels:
        return []
    dnorms = np.linalg.norm(pts - bgs, axis=1)
    strong = dnorms >= 24.0
    cand = pts[strong]
    cand_bg = bgs[strong]
    clusters = []
    for _ in range(max_clusters):
        if len(cand) < min_pixels:
            break
        sample = cand if len(cand) <= 256 else cand[np.linspace(0, len(cand) - 1, 256, dtype=int)]
        diff = sample[:, None, :] - cand[None, :, :]
        counts = (np.sum(diff * diff, axis=2) <= 38.0 * 38.0).sum(axis=1)
        seed = sample[int(np.argmax(counts))]
        in_cluster = np.linalg.norm(cand - seed, axis=1) <= 38.0
        if int(in_cluster.sum()) < max(8, min_pixels // 2):
            break
        med_fg = np.median(cand[in_cluster], axis=0)
        med_bg = np.median(cand_bg[in_cluster], axis=0)
        if float(np.linalg.norm(med_fg - med_bg)) >= 30.0:
            clusters.append(med_fg)
        cand = cand[~in_cluster]
        cand_bg = cand_bg[~in_cluster]
    return clusters


def glyph_evidence(source,box,foreground,backing,*,multi_color:bool=False):
    """Cross-check source ink against color and a separately sampled backing.

    Return certain/uncertain pixels, NOT the OCR rectangle. No morphology can
    manufacture visible strokes. In ambiguous regions callers must keep source.
    """
    x,y,w,h=[round(v) for v in box];crop=source[y:y+h,x:x+w].astype(float)
    if w <= 0 or h <= 0 or crop.size == 0:
        empty = np.zeros((max(0, h), max(0, w)), dtype=bool)
        return empty, empty
    bg=backing.astype(float);fg=np.array([int(foreground[i:i+2],16) for i in (0,2,4)],float)
    direction=fg-bg;delta=crop-bg;den=(direction*direction).sum(2)
    alpha=np.clip((delta*direction).sum(2)/np.maximum(den,1),0,1.35)
    error=np.abs(bg+alpha[...,None]*direction-crop).max(2)
    # Low-amplitude compression/background uncertainty is retained, not erased.
    # Source screenshots contain color ringing; bounded color residual accepts
    # these only along the same foreground-to-backing color direction.
    delta_max = np.abs(delta).max(2)
    visible = delta_max > 6
    fg_norm2 = float((fg * fg).sum())
    s_dark = np.clip((crop * fg).sum(2) / max(fg_norm2, 1.0), 0.35, 1.0)
    dark_err = np.abs(s_dark[..., None] * fg - crop).max(2)
    is_dark_ink = bool(fg.mean() < bg.mean() - 40.0 and fg_norm2 >= 900.0)
    certain = visible & (((error <= 32) & (alpha > .005) & (den > 100)) | (is_dark_ink & (dark_err <= 28)))
    if multi_color:
        py = min(3, max(0, (h - 2) // 2)) if h > 6 else 0
        px = min(3, max(0, (w - 2) // 2)) if w > 6 else 0
        inner = np.zeros((h, w), dtype=bool)
        inner[py:h - py if py else h, px:w - px if px else w] = True
        border_mask = _detect_thin_border_mask(delta_max)
        certain &= ~border_mask
        rem = visible & ~certain & inner & ~border_mask
        if int(rem.sum()) >= 12:
            bg_full = np.broadcast_to(bg, crop.shape)
            for sec_fg in _cluster_secondary_colors(crop[rem], bg_full[rem], max_clusters=2, min_pixels=12):
                sec_dir = sec_fg[None, None, :] - bg_full
                sec_den = (sec_dir * sec_dir).sum(2)
                sec_alpha = np.clip((delta * sec_dir).sum(2) / np.maximum(sec_den, 1.0), 0.0, 1.35)
                sec_err = np.abs(bg_full + sec_alpha[..., None] * sec_dir - crop).max(2)
                sec_mask = visible & ~border_mask & (sec_err <= 36.0) & (sec_alpha > 0.005) & (sec_den > 100.0)
                certain |= sec_mask
        inner_vis = visible & inner & ~border_mask
        if not certain.any() and int(inner_vis.sum()) >= 12:
            inner_vals = delta_max[inner_vis]
            if float(np.percentile(inner_vals, 85)) >= 24.0:
                thr = max(18.0, float(np.percentile(inner_vals, 85)))
                certain |= inner_vis & (delta_max >= thr)
    uncertain=visible & ~certain
    return certain,uncertain


def fuse_incremental_scene(
    baseline_dir: Path | str,
    *,
    base_graph: SceneGraph | None = None,
    added_assets: list | tuple = (),
    added_shapes: list | tuple = (),
    background_hex: str | None = None,
) -> SceneGraph:
    """Derive scene ownership and relations exclusively through host fusion."""
    baseline = Path(baseline_dir)
    g = base_graph or SceneGraph.model_validate_json((baseline / 'scene.json').read_text('utf8'))
    ocr_file = baseline / 'runtime-ocr-protection.json'
    if ocr_file.is_file():
        ocr = json.loads(ocr_file.read_text('utf8'))
        if ocr.get('source_sha256') and ocr['source_sha256'] != g.source_sha256:
            raise ValueError('runtime OCR protection source mismatch')
    else:
        ocr = {'lines': []}

    snap = {
        'source_sha256': g.source_sha256,
        'image_size': g.image_size,
        'transform': g.transform,
    }
    text_ev = g.text.model_copy(deep=True)
    asset_ev = g.asset.model_copy(deep=True)
    surf_ev = g.surface.model_copy(deep=True)
    if background_hex is not None:
        surf_ev.background = background_hex

    existing_asset_ids = {a.id for a in asset_ev.objects}
    for raw_a in added_assets:
        a_obj = raw_a if isinstance(raw_a, ClosedObject) else ClosedObject.model_validate(raw_a)
        if a_obj.id not in existing_asset_ids:
            asset_ev.objects.append(a_obj)
            existing_asset_ids.add(a_obj.id)

    existing_shape_ids = {s.id for s in surf_ev.shapes}
    for raw_s in added_shapes:
        s_obj = raw_s if isinstance(raw_s, Shape) else Shape.model_validate(raw_s)
        if s_obj.id not in existing_shape_ids:
            surf_ev.shapes.append(s_obj)
            existing_shape_ids.add(s_obj.id)

    fused = fuse(snap, {'text': text_ev, 'asset': asset_ev, 'surface': surf_ev}, ocr)
    if ocr.get('lines'):
        from .runtime.primitives import text_geometry_conflicts
        conflicts = text_geometry_conflicts(fused.text, ocr) - set(g.selected)
        for tid in conflicts:
            if fused.ownership.get(tid) == 'RESOLVED':
                fused.ownership[tid] = 'AMBIGUOUS'

    fused.selected = copy.deepcopy(g.selected)
    fused.transactions = copy.deepcopy(g.transactions)
    fused.raster_backing = copy.deepcopy(g.raster_backing)
    for oid in g.selected:
        if oid in g.ownership:
            fused.ownership[oid] = g.ownership[oid]
    if not ocr_file.is_file():
        for t in g.text.texts:
            if t.id in g.ownership:
                fused.ownership[t.id] = g.ownership[t.id]
    return fused
