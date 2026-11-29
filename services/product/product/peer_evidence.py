"""Source-verified peer masks for foreground and shared text-bearing backings."""
import json
from pathlib import Path
import numpy as np
from .contracts import intersection
from .materialize import digest
from .object_extract import rectangle


def roles(graph):
    surfaces={s.id:s for s in graph.surface.shapes}
    aliases={}
    for relation in graph.relations:
        if (relation.kind=='part_of' and relation.status=='RESOLVED' and relation.target in surfaces
                and 'asset-background-intent' in relation.evidence):
            aliases.setdefault(relation.source,[]).append(relation.target)
    return {a.id:{'role':'BACKGROUND_PANEL_CANDIDATE' if a.id in aliases else
                  'FOREGROUND_OBJECT' if a.kind in ('icon','logo') else 'UNCERTAIN_COMPOSITE',
                  'surface_ids':aliases.get(a.id,[])} for a in graph.asset.objects}


def panel_evidence(asset,surface,graph,source):
    """Fit independently corroborated source backing, retaining all outliers."""
    size=source.shape[1::-1]
    scope=rectangle(asset.bbox,size)&rectangle(surface.bbox,size)
    excluded=np.zeros(source.shape[:2],bool)
    for text in graph.text.texts:excluded|=rectangle(text.bbox,size)
    classified=roles(graph)
    for peer in graph.asset.objects:
        if classified[peer.id]['role']!='BACKGROUND_PANEL_CANDIDATE':excluded|=rectangle(peer.bbox,size)
    x,y,w,h=map(round,surface.bbox)
    yy,xx=np.indices(source.shape[:2]);u=(xx-x)/max(w,1);v=(yy-y)/max(h,1)
    fill=np.array([int(surface.fill[i:i+2],16) for i in (0,2,4)])
    plausible=np.abs(source.astype(float)-fill).max(2)<=20
    samples=scope&~excluded&plausible&((xx%4)==0)&((yy%4)==0)
    if samples.sum()<100:return None,{'status':'UNKNOWN','reason':'insufficient independent panel pixels'}
    design=np.stack((np.ones_like(u),u,v),2)
    keep=samples.copy()
    for _ in range(3):
        values=source[keep].astype(float);matrix=design[keep]
        coeff=np.linalg.lstsq(matrix,values,rcond=None)[0]
        predicted=design@coeff
        error=np.abs(source.astype(float)-predicted).max(2)
        keep=samples&(error<=4)
        if keep.sum()<100:return None,{'status':'UNKNOWN','reason':'panel source fit is discontinuous'}
    agreement=float(keep.sum()/samples.sum())
    sy,sx=np.where(keep)
    if agreement<.85 or np.ptp(sx)<w*.5 or np.ptp(sy)<h*.3:
        return None,{'status':'UNKNOWN','reason':'panel continuity or spatial support unproved','agreement':agreement}
    backing=np.clip(np.rint(predicted),0,255).astype('uint8')
    # A backing relation authorizes no erasure. These pixels only become usable
    # source context. Every other contrast pixel remains protected unless the
    # existing source glyph model independently explains the target below.
    clean=scope&(np.abs(source.astype(float)-backing.astype(float)).max(2)<=6)
    return (clean,backing,scope),{'status':'SOURCE_BACKING_VERIFIED','agreement':agreement,
        'support_pixels':int(keep.sum()),'background_pixels':int(clean.sum()),
        'coefficients':coeff.tolist(),'method':'surface-intent+source-planar-inliers/1'}


def verified_owner(identifier,graph,source,baseline):
    if baseline is None:return None
    baseline=Path(baseline).resolve()
    scene=json.loads((baseline/'scene.json').read_text('utf8'))
    if scene['source_sha256']!=graph.source_sha256 or digest(baseline/'source.png')!=graph.source_sha256:
        raise ValueError('peer owner source binding mismatch')
    record=scene['selected'].get(identifier)
    if not record:return None
    if record.get('kind') not in ('asset','table') or not record.get('complete_owner_scope') or record.get('source_sha256')!=graph.source_sha256:
        raise ValueError('peer source owner closure unproved')
    proof=record.get('owner_evidence',{});file=(baseline/proof.get('file','')).resolve()
    if not file.is_relative_to(baseline) or not file.is_file() or digest(file)!=proof.get('sha256'):
        raise ValueError('peer owner proof mismatch')
    with np.load(file,allow_pickle=False) as data:mask=data['mask']
    import hashlib
    if mask.dtype!=bool or hashlib.sha256(mask.tobytes()).hexdigest()!=record.get('mask_sha256'):
        raise ValueError('peer source owner mask mismatch')
    if mask.shape!=source.shape[:2]:raise ValueError('peer owner mask dimensions differ')
    return mask


def _tight_peer_ink_mask(source, bbox, size, pad=2):
    """Return a tight dilated glyph/ink mask when a peer sits on a clean or smoothly graded surround."""
    import cv2
    w_img, h_img = size
    bx, by, bw, bh = [float(v) for v in bbox]
    x0 = max(0, int(np.floor(bx)))
    y0 = max(0, int(np.floor(by)))
    x1 = min(w_img, int(np.ceil(bx + bw)))
    y1 = min(h_img, int(np.ceil(by + bh)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    bx0, by0 = max(0, x0 - 2), max(0, y0 - 2)
    bx1, by1 = min(w_img, x1 + 2), min(h_img, y1 + 2)
    outer = source[by0:by1, bx0:bx1].astype(np.float32)
    inner_mask = np.zeros(outer.shape[:2], bool)
    inner_mask[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = True
    border_vals = outer[~inner_mask]
    if len(border_vals) < 12:
        border_vals = np.concatenate([outer[0, :], outer[-1, :], outer[:, 0], outer[:, -1]], axis=0)
    bg = np.median(border_vals, axis=0)
    crop = source[y0:y1, x0:x1].astype(np.float32)
    if float(np.percentile(np.abs(border_vals - bg).max(1), 80)) <= 14.0:
        ink = np.abs(crop - bg).max(2) > 14.0
    else:
        oh, ow = outer.shape[:2]
        if oh < 3:
            return None
        row_bg = np.zeros((oh, 3), dtype=np.float32)
        valid_rows = np.zeros(oh, dtype=bool)
        for r in range(oh):
            row_b = outer[r, ~inner_mask[r]]
            if len(row_b) >= 2:
                row_bg[r] = np.median(row_b, axis=0)
                valid_rows[r] = True
        if int(valid_rows.sum()) < max(3, oh // 2):
            return None
        vr_idx = np.flatnonzero(valid_rows)
        all_r = np.arange(oh, dtype=np.float32)
        for c_idx in range(3):
            row_bg[:, c_idx] = np.interp(all_r, vr_idx.astype(np.float32), row_bg[vr_idx, c_idx])
        outer_err = np.abs(outer - row_bg[:, None, :]).max(2)
        if float(np.percentile(outer_err[~inner_mask], 80)) > 14.0:
            return None
        crop_bg = row_bg[y0 - by0:y1 - by0, None, :]
        ink = np.abs(crop - crop_bg).max(2) > 14.0
    frac = float(ink.mean())
    if frac < 0.02 or frac > 0.72 or int(ink.sum()) < 6:
        return None
    full = np.zeros((h_img, w_img), bool)
    if pad > 0:
        k = 2 * pad + 1
        full[y0:y1, x0:x1] = cv2.dilate(ink.astype('uint8'), np.ones((k, k), np.uint8)) > 0
    else:
        full[y0:y1, x0:x1] = ink
    return full


def _voronoi_peer_erase_mask(peer_pad1, peer_core, own_core, region_box, size):
    """Clip tight peer halo along Voronoi midpoints between peer_core and own_core."""
    import cv2
    w_img, h_img = size
    x0 = max(0, int(np.floor(region_box[0])))
    y0 = max(0, int(np.floor(region_box[1])))
    x1 = min(w_img, int(np.ceil(region_box[0] + region_box[2])))
    y1 = min(h_img, int(np.ceil(region_box[1] + region_box[3])))
    if x1 <= x0 or y1 <= y0:
        return peer_pad1
    own_sub = own_core[y0:y1, x0:x1]
    peer_sub = peer_core[y0:y1, x0:x1]
    pad1_sub = peer_pad1[y0:y1, x0:x1]
    if not own_sub.any() or not peer_sub.any():
        return peer_pad1
    d_own = cv2.distanceTransform((~own_sub).astype(np.uint8), cv2.DIST_L2, 5)
    d_peer = cv2.distanceTransform((~peer_sub).astype(np.uint8), cv2.DIST_L2, 5)
    out = peer_pad1.copy()
    out[y0:y1, x0:x1] = (pad1_sub & ((d_peer <= d_own) | peer_sub)) & ~own_sub
    return out


def protection(text,graph,source,blocked,baseline=None,*,purpose='erase',diagnostics=None):
    from .parallel_fusion import glyph_evidence
    classified=roles(graph);surfaces={s.id:s for s in graph.surface.shapes}
    size=source.shape[1::-1];context=blocked.copy();erase_base=blocked.copy();panels=[];rows=[]
    near_box=[text.bbox[0]-8,text.bbox[1]-8,text.bbox[2]+16,text.bbox[3]+16]
    intersecting_peers = [p for p in graph.text.texts if p.id != text.id and intersection(p.bbox, near_box)]
    own_core = _tight_peer_ink_mask(source, text.bbox, size, pad=0) if intersecting_peers else None
    for peer in graph.text.texts:
        if peer.id==text.id:continue
        if intersection(peer.bbox, near_box):
            tight_ctx = _tight_peer_ink_mask(source, peer.bbox, size, pad=2)
            if tight_ctx is not None:
                context |= tight_ctx
                peer_core = _tight_peer_ink_mask(source, peer.bbox, size, pad=0)
                tight_pad1 = _tight_peer_ink_mask(source, peer.bbox, size, pad=1)
                if tight_pad1 is not None and peer_core is not None and own_core is not None:
                    ux0 = min(near_box[0], text.bbox[0], peer.bbox[0]) - 2
                    uy0 = min(near_box[1], text.bbox[1], peer.bbox[1]) - 2
                    ux1 = max(near_box[0] + near_box[2], text.bbox[0] + text.bbox[2], peer.bbox[0] + peer.bbox[2]) + 2
                    uy1 = max(near_box[1] + near_box[3], text.bbox[1] + text.bbox[3], peer.bbox[1] + peer.bbox[3]) + 2
                    erase_mask = _voronoi_peer_erase_mask(tight_pad1, peer_core, own_core, [ux0, uy0, ux1 - ux0, uy1 - uy0], size)
                    method = 'voronoi-tight-peer-glyph-mask/1'
                elif tight_pad1 is not None:
                    erase_mask = tight_pad1
                    method = 'tight-peer-glyph-mask-pad1/1'
                else:
                    erase_mask = tight_ctx
                    method = 'tight-peer-glyph-mask/1'
                erase_base |= erase_mask
                rows.append((peer.id, 'TEXT', erase_mask, {'method': method}))
            else:
                mask = rectangle(peer.bbox, size)
                context |= mask
                erase_base |= mask
                rows.append((peer.id, 'TEXT', mask, {'method': 'independent-text-scope'}))
        else:
            mask=rectangle(peer.bbox,size);context|=mask;erase_base|=mask
            rows.append((peer.id,'TEXT',mask,{'method':'independent-text-scope'}))
    for peer in graph.asset.objects:
        role=classified[peer.id];mask=verified_owner(peer.id,graph,source,baseline)
        if mask is not None:
            context|=mask;erase_base|=mask
            rows.append((peer.id,role['role'],mask,{'method':'hash-bound-verified-owner-mask'}))
            continue
        if (role['role']!='BACKGROUND_PANEL_CANDIDATE' and intersection(peer.bbox,near_box)
                and (min(peer.bbox[2],peer.bbox[3])<=14 or role['role']=='FOREGROUND_OBJECT')):
            tight=_tight_peer_ink_mask(source,peer.bbox,size,pad=2)
            if tight is not None:
                context|=tight;erase_base|=tight
                rows.append((peer.id,role['role'],tight,{'method':'tight-peer-ink-mask/1'}))
                continue
        mask=rectangle(peer.bbox,size)
        report={'method':'unproved-owner-conservative-scope'}
        if role['role']=='BACKGROUND_PANEL_CANDIDATE' and intersection(peer.bbox,text.bbox):
            containing=[surfaces[i] for i in role['surface_ids'] if intersection(surfaces[i].bbox,text.bbox)>0]
            if not containing:
                context|=mask;erase_base|=mask;rows.append((peer.id,role['role'],mask,report));continue
            surface=max(containing,key=lambda b:intersection(b.bbox,text.bbox))
            evidence,report=panel_evidence(peer,surface,graph,source)
            report['surface_id']=surface.id
            if evidence is not None:
                # Reading context does not claim pixels. The existing independent
                # local fit must still pass before a source-derived glyph mask
                # can exempt any target ink from this backing's veto.
                clean,_,_=evidence
                panels.append((peer.id,mask&~clean,report))
                continue
        context|=mask;erase_base|=mask;rows.append((peer.id,role['role'],mask,report))
    if purpose=='context':return context
    if purpose not in ('erase','both'):raise ValueError('unsupported protection purpose')
    allowed=np.zeros(source.shape[:2],bool)
    if panels:
        from .parallel_rebuild import background_model
        from .recovery.gradient_backing import fit_gradient
        from .recovery.text_mask_completion import TextMaskCompletion
        from .recovery.background_adapter import RecoveryBlocked
        x,y,w,h=map(round,text.bbox);box=[x-3,y-3,w+6,h+6]
        try:
            if min(box[:2])<0 or x+w+3>size[0] or y+h+3>size[1]:raise ValueError('target leaves source')
            backing,_=background_model(source,box,context)
            style=next(s for s in graph.text.styles if s.id==text.style)
            ink,_=glyph_evidence(source,box,style.color,backing,multi_color=True)
            original=np.zeros(source.shape[:2],bool);original[y-3:y+h+3,x-3:x+w+3]=ink
            reference,fit=fit_gradient(source,box,context)
            completion=TextMaskCompletion.analyze(source,original,context,box,reference,glyph_height=style.size_px)
            if fit['validation_p95_rgb']<=3 and not completion.report['unassigned_contrast_pixels']:
                allowed=completion.masks['semantic_completion']
        except (ValueError,RecoveryBlocked) as exc:
            for _,_,report in panels:report['target_mask_failure']=str(exc)
    protected=erase_base.copy()
    for identifier,mask,report in panels:
        mask=mask&~allowed
        report.update(target_authorized_pixels=int(allowed.sum()),remaining_unknown_pixels=int(mask.sum()))
        protected|=mask
        rows.append((identifier,'BACKGROUND_PANEL_CANDIDATE',mask,report))
    if diagnostics is not None:
        for identifier,role,mask,evidence in rows:
            diagnostics.append({'object_id':identifier,'role':role,'mask':mask,'evidence':evidence})
    return (protected,context) if purpose=='both' else protected


def save_diagnostics(directory,text,graph,source,protected,context,rows):
    from .materialize import write
    from .parallel_store import key
    from PIL import Image
    directory=Path(directory)
    old=np.zeros(source.shape[:2],bool);size=source.shape[1::-1]
    for peer in [*[t for t in graph.text.texts if t.id!=text.id],*graph.asset.objects]:old|=rectangle(peer.bbox,size)
    target=rectangle(text.bbox,size);masks={'protected':protected,'context_protected':context,'legacy_bbox_protected':old}
    for index,row in enumerate(rows):
        mask=row.pop('mask');name='peer_'+str(index);masks[name]=mask
        row.update(mask_key=name,pixels=int(mask.sum()),target_intersection_pixels=int((mask&target).sum()))
    np.savez_compressed(directory/'peer-protection.npz',**masks)
    write(directory/'peer-protection.json',{'schema':'PeerProtectionEvidence/1','source_sha256':graph.source_sha256,
        'scene_sha256':key(graph.model_dump()),'object_id':text.id,'mask_sha256':digest(directory/'peer-protection.npz'),
        'legacy_protected_pixels':int(old.sum()),'protected_pixels':int(protected.sum()),
        'removed_bbox_protection_pixels':int((old&~protected).sum()),
        'readable_context_pixels':int((~context).sum()),'peers':rows,
        'authority':'source context is read-only; original TextMaskCompletion and transactional ownership remain mandatory'})
    x,y,w,h=map(round,text.bbox);left=max(0,x-16);top=max(0,y-8);right=min(size[0],x+w+16);bottom=min(size[1],y+h+8)
    preview=source[top:bottom,left:right].copy()
    preview[protected[top:bottom,left:right]]=[220,60,60]
    Image.fromarray(preview).save(directory/'peer-protection.png')
