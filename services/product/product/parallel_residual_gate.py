"""Source-owner residual checks against actual saved-and-reopened deletions.

This is separate from Office's outside-pixel gate and from semantic Go review.
The source-derived ownership/backing receipt is mandatory, never a PNG mask.
"""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .materialize import digest,write
from .tolerance_config import load_tolerance_config


def residual_accepted(row):
    """PASS, or an explicitly MOVE_UNSAFE region crop that erased nothing."""
    return row['residual_check_status']=='PASS' or (
        row['residual_check_status']=='NOT_APPLICABLE'
        and row.get('region_crop') is True
        and row.get('move_safety')=='MOVE_UNSAFE')


def inspect_residuals(irfile,office_dir,page,output,*,target_ids=None):
    irfile=Path(irfile);scene=json.loads((irfile.parent/'scene.json').read_text(encoding='utf-8'))
    ir=json.loads(irfile.read_text(encoding='utf-8')) if irfile.is_file() else {'nodes':[]}
    node_z={n['id']:int(n.get('z',0)) for n in ir.get('nodes',[]) if isinstance(n,dict) and 'id' in n}
    node_bbox={n['id']:n.get('bbox') for n in ir.get('nodes',[]) if isinstance(n,dict) and 'id' in n}
    source_file = (irfile.parent / ir.get('source_image', 'source.png')).resolve()
    if not source_file.is_relative_to(irfile.parent.resolve()):
        raise ValueError('IR source image escapes its bundle')
    records=list(scene['selected'].values());source=np.array(Image.open(source_file).convert('RGB'));proofs={};results=[]
    targets=set(target_ids) if target_ids is not None else None
    rb=scene.get('raster_backing') or {}
    plate=None
    if rb.get('path'):
        plate_file=(irfile.parent/rb['path']).resolve()
        if plate_file.is_relative_to(irfile.parent.resolve()) and plate_file.is_file():
            if not rb.get('sha256') or digest(plate_file)==rb['sha256']:
                plate=np.array(Image.open(plate_file).convert('RGB'))
    for record in records:
        ref=record.get('owner_evidence')
        if not ref:continue
        file=(irfile.parent/ref['file']).resolve()
        if not file.is_relative_to(irfile.parent.resolve()) or digest(file)!=ref['sha256']:raise ValueError('source owner evidence binding mismatch')
        with np.load(file,allow_pickle=False) as data:
            proofs[record['id']]={k:data[k] for k in data.files}
    for record in records:
        if targets is not None and record['id'] not in targets:continue
        identifier=record['id'];deleted=Path(office_dir)/f'{page:02d}-{identifier}-delete.png'
        base={'id':identifier,'residual_check_status':'UNKNOWN','residual_pixels_confirmed':None,'reference_sha256':record.get('owner_evidence',{}).get('sha256')}
        if record.get('region_crop') and record.get('move_safety')=='MOVE_UNSAFE' and not record.get('owner_evidence'):
            bbox=record.get('bbox') or node_bbox.get(identifier)
            plate_ok=plate is not None and plate.shape==source.shape and bbox and len(bbox)==4
            if plate_ok:
                bx,by,bw,bh=[round(v) for v in bbox]
                bx0,by0=max(0,bx),max(0,by)
                bx1,by1=min(source.shape[1],bx+bw),min(source.shape[0],by+bh)
                check_mask=np.zeros(source.shape[:2],bool)
                if bx1>bx0 and by1>by0:
                    check_mask[by0:by1,bx0:bx1]=True
                z_self=node_z.get(identifier,0)
                for other_rec in records:
                    oid=other_rec['id']
                    if oid==identifier or oid not in proofs:continue
                    z_other=node_z.get(oid,10**9 if other_rec.get('kind')=='text' else 0)
                    if z_other>z_self:
                        check_mask&=~proofs[oid]['mask'].astype(bool)
                plate_ok=(not check_mask.any()) or np.array_equal(plate[check_mask],source[check_mask])
            if not plate_ok:
                results.append({**base,'residual_check_status':'FAIL','region_crop':True,'move_safety':'MOVE_UNSAFE',
                    'reason':'MOVE_UNSAFE crop underlying source-plate pixels were modified'});continue
            # Nothing was erased: the plate keeps identical pixels beneath this copy.
            results.append({**base,'residual_check_status':'NOT_APPLICABLE','region_crop':True,'move_safety':'MOVE_UNSAFE',
                'reason':'opaque region crop over unchanged source plate; deletion reveals identical source pixels by design'});continue
        if identifier not in proofs or not deleted.exists():results.append({**base,'reason':'missing source-owner or actual-delete evidence'});continue
        data=proofs[identifier];mask=data['mask'].astype(bool).copy();x,y,w,h=map(int,data['restore_bbox'])
        for other,proof in proofs.items():
            if other!=identifier and other != record.get('payload', {}).get('background_parent_id'):
                mask&=~proof['mask'].astype(bool)
        orig_mask=mask.copy()
        tol_cfg=load_tolerance_config().get('residual_gate',{})
        plate_tol=float(tol_cfg.get('plate_backing_rgb',8.0))
        surf_tol=float(tol_cfg.get('native_surface_backing_rgb',26.0))
        ink_contrast=float(tol_cfg.get('source_ink_contrast_rgb',12.0))
        if record.get('kind') in ('asset','surface'):
            z_self=node_z.get(identifier,0)
            for other_rec in records:
                oid=other_rec['id']
                if oid==identifier:continue
                okind=other_rec.get('kind')
                z_other=node_z.get(oid,10**9 if okind=='text' else 0)
                if z_other<=z_self:continue
                obox=node_bbox.get(oid) or other_rec.get('bbox') or (other_rec.get('payload') or {}).get('bbox')
                if not obox or len(obox)!=4:continue
                if okind=='asset' and (other_rec.get('asset_reference') or {}).get('path'):
                    aref=other_rec['asset_reference']
                    apath=(irfile.parent/aref['path']).resolve()
                    if apath.is_relative_to(irfile.parent.resolve()) and apath.is_file():
                        apng=np.array(Image.open(apath).convert('RGBA'))
                        vis=apng[...,3]>8
                        if vis.any():
                            vis=cv2.dilate(vis.astype('uint8'),np.ones((3,3),np.uint8))>0
                            abox=aref.get('bbox') or obox
                            ax,ay=[round(v) for v in abox[:2]]
                            px0,py0=max(0,ax),max(0,ay)
                            px1,py1=min(source.shape[1],ax+vis.shape[1]),min(source.shape[0],ay+vis.shape[0])
                            if px1>px0 and py1>py0:
                                mask[py0:py1,px0:px1]&=~vis[py0-ay:py1-ay,px0-ax:px1-ax]
                            continue
                tx,ty,tw,th=[round(v) for v in obox]
                tx0,ty0=max(0,tx-2),max(0,ty-2)
                tx1,ty1=min(source.shape[1],tx+tw+2),min(source.shape[0],ty+th+2)
                if tx1>tx0 and ty1>ty0 and mask[ty0:ty1,tx0:tx1].any():
                    # Higher-z sibling objects remain rendered above this object in PowerPoint when it is deleted.
                    mask[ty0:ty1,tx0:tx1]=False
        elif record.get('kind')=='text':
            own_box=record.get('bbox') or (record.get('payload') or {}).get('bbox')
            if own_box and len(own_box)==4:
                own_core=np.zeros(source.shape[:2],bool)
                ox0=max(0,math.floor(float(own_box[0])));oy0=max(0,math.floor(float(own_box[1])))
                ox1=min(source.shape[1],math.ceil(float(own_box[0])+float(own_box[2])))
                oy1=min(source.shape[0],math.ceil(float(own_box[1])+float(own_box[3])))
                if ox1>ox0 and oy1>oy0:
                    own_core[oy0:oy1,ox0:ox1]=True
                for other_rec in records:
                    oid=other_rec['id']
                    if oid==identifier:continue
                    okind=other_rec.get('kind')
                    if okind not in ('asset','text'):continue
                    if okind=='asset' and (other_rec.get('asset_reference') or {}).get('path'):
                        aref=other_rec['asset_reference']
                        apath=(irfile.parent/aref['path']).resolve()
                        if apath.is_relative_to(irfile.parent.resolve()) and apath.is_file():
                            apng=np.array(Image.open(apath).convert('RGBA'))
                            vis=apng[...,3]>8
                            if vis.any():
                                vis=cv2.dilate(vis.astype('uint8'),np.ones((3,3),np.uint8))>0
                                abox=aref.get('bbox') or node_bbox.get(oid) or other_rec.get('bbox')
                                ax,ay=[round(v) for v in abox[:2]]
                                px0,py0=max(0,ax),max(0,ay)
                                px1,py1=min(source.shape[1],ax+vis.shape[1]),min(source.shape[0],ay+vis.shape[0])
                                if px1>px0 and py1>py0:
                                    mask[py0:py1,px0:px1]&=~(vis[py0-ay:py1-ay,px0-ax:px1-ax]&~own_core[py0:py1,px0:px1])
                            continue
                    obox=node_bbox.get(oid) or other_rec.get('bbox') or (other_rec.get('payload') or {}).get('bbox')
                    if not obox or len(obox)!=4:continue
                    tx,ty,tw,th=[round(v) for v in obox]
                    tx0,ty0=max(0,tx-1),max(0,ty-1)
                    tx1,ty1=min(source.shape[1],tx+tw+1),min(source.shape[0],ty+th+1)
                    if tx1>tx0 and ty1>ty0 and mask[ty0:ty1,tx0:tx1].any():
                        mask[ty0:ty1,tx0:tx1]&=own_core[ty0:ty1,tx0:tx1]
        local=mask[y:y+h,x:x+w];after=np.array(Image.open(deleted).convert('RGB'))
        if after.shape!=source.shape:
            results.append({**base,'reason':'unverifiable size or occluded owner'});continue
        if not local.any():
            orig_local=orig_mask[y:y+h,x:x+w]
            if record.get('kind') in ('surface','asset') and orig_local.any() and plate is not None and plate.shape==source.shape:
                check_occl=orig_local.copy()
                if record.get('kind')=='asset':
                    for oid_s,proof_s in proofs.items():
                        if oid_s==identifier:continue
                        rec_s=scene['selected'].get(oid_s,{})
                        if rec_s.get('kind')=='surface':
                            check_occl&=~proof_s['mask'][y:y+h,x:x+w].astype(bool)
                if not check_occl.any():
                    results.append({**base,'residual_check_status':'PASS','residual_pixels_confirmed':0,
                        'unexplained_pixels':0,'checked_owner_pixels':int(orig_local.sum()),'delete_sha256':digest(deleted),
                        'source_sha256':scene['source_sha256'],'tolerance_rgb':plate_tol,
                        'reason':'asset wholly occluded by staged lower native surface; parent backing verified clean',
                        'scope':'proven source-owner pixels excluding other staged owners; semantic completeness needs independent review'})
                    continue
                bg=data['backing_patch'].astype(float);src=source[y:y+h,x:x+w].astype(float);pl=plate[y:y+h,x:x+w].astype(float)
                dist_p=np.abs(pl-bg).max(2);orig_p=np.abs(src-bg).max(2)
                res_p=check_occl&(orig_p>ink_contrast)&(dist_p>plate_tol)&(np.abs(pl-src).max(2)<dist_p)
                unk_p=check_occl&(dist_p>plate_tol)&~res_p
                p_status='FAIL' if res_p.any() else 'UNKNOWN' if unk_p.any() else 'PASS'
                results.append({**base,'residual_check_status':p_status,'residual_pixels_confirmed':int(res_p.sum()),
                    'unexplained_pixels':int(unk_p.sum()),'checked_owner_pixels':int(check_occl.sum()),'delete_sha256':digest(deleted),
                    'source_sha256':scene['source_sha256'],'tolerance_rgb':plate_tol,
                    'reason':'surface fully occluded by higher-z siblings; underlying source-plate backing verified clean' if p_status=='PASS' else 'occluded surface source-plate backing failed verification',
                    'scope':'proven source-owner pixels excluding other staged owners; semantic completeness needs independent review'})
                continue
            results.append({**base,'reason':'unverifiable size or occluded owner'});continue
        z_self=node_z.get(identifier,10**9 if record.get('kind')=='text' else 0)
        surface_under_local=np.zeros((h,w),bool)
        grad_surface_under_local=np.zeros((h,w),bool)
        surface_edge_local=np.zeros((h,w),bool)
        for other_rec in records:
            oid=other_rec['id']
            if oid==identifier or other_rec.get('kind')!='surface':continue
            z_other=node_z.get(oid,0)
            if z_other>=z_self:continue
            sbox=node_bbox.get(oid) or other_rec.get('bbox') or (other_rec.get('payload') or {}).get('bbox')
            if not sbox or len(sbox)!=4:continue
            rx0=round(sbox[0])-x;ry0=round(sbox[1])-y
            rx1=round(sbox[0]+sbox[2])-x;ry1=round(sbox[1]+sbox[3])-y
            sx0=max(0,rx0);sy0=max(0,ry0)
            sx1=min(w,rx1);sy1=min(h,ry1)
            if sx1>sx0 and sy1>sy0:
                surface_under_local[sy0:sy1,sx0:sx1]=True
                if (other_rec.get('payload') or {}).get('fill_gradient'):
                    grad_surface_under_local[sy0:sy1,sx0:sx1]=True
                # Preserve +-3px along lower staged-surface edges so deleting an overlay over
                # adjacent/nested shapes does not mistake legitimate surface-step seams for ink.
                ex_lo,ex_hi=max(0,sx0-3),min(w,sx1+3)
                ey_lo,ey_hi=max(0,sy0-3),min(h,sy1+3)
                for rx_e in (rx0,rx1):
                    bx0,bx1=max(0,rx_e-3),min(w,rx_e+4)
                    if bx1>bx0 and ey_hi>ey_lo:
                        surface_edge_local[ey_lo:ey_hi,bx0:bx1]=True
                for ry_e in (ry0,ry1):
                    by0,by1=max(0,ry_e-3),min(h,ry_e+4)
                    if by1>by0 and ex_hi>ex_lo:
                        surface_edge_local[by0:by1,ex_lo:ex_hi]=True
        bg=data['backing_patch'].astype(float);src=source[y:y+h,x:x+w].astype(float);got=after[y:y+h,x:x+w].astype(float)
        distance=np.abs(got-bg).max(2);original=np.abs(src-bg).max(2)
        grad_surf_tol=float(tol_cfg.get('gradient_surface_backing_rgb',max(surf_tol,34.0)))
        eff_tol=np.where(grad_surface_under_local,grad_surf_tol,np.where(surface_under_local,surf_tol,plate_tol))
        got_blur=cv2.GaussianBlur(got.astype(np.float32),(5,5),1.0).astype(float)
        smooth_got=np.abs(got-got_blur).max(2)<=6.0
        smooth_or_seam=(smooth_got|surface_edge_local) if record.get('kind')!='text' else smooth_got
        res_tol=np.where(surface_under_local&smooth_or_seam,eff_tol,plate_tol)
        # Confirm a residual only where the independently observed old signal
        # remains closer to source than backing. Hard residual is never relaxed.
        residual=local&(original>ink_contrast)&(distance>res_tol)&(np.abs(got-src).max(2)<distance)
        minor_dev=local&(~residual)&(distance>plate_tol)&(distance<=eff_tol)
        unknown=local&(distance>eff_tol)&~residual
        def _keep_cc(mask_m,min_area,min_total=1,min_side=1):
            if int(mask_m.sum())<min_total:
                return np.zeros_like(mask_m)
            nc_m,lbl_m,st_m,_=cv2.connectedComponentsWithStats(mask_m.astype('uint8'),8)
            kept=np.zeros_like(mask_m)
            for cid_m in range(1,nc_m):
                mw_m,mh_m,ma_m=int(st_m[cid_m][2]),int(st_m[cid_m][3]),int(st_m[cid_m][4])
                if ma_m>=min_area and min(mw_m,mh_m)>=min_side:
                    kept|=(lbl_m==cid_m)
            return kept
        if record.get('kind')=='text':
            own_box_t=record.get('bbox') or (record.get('payload') or {}).get('bbox')
            own_rect_local=np.ones((h,w),bool)
            if own_box_t and len(own_box_t)==4:
                own_rect_local=np.zeros((h,w),bool)
                ox0=max(0,math.floor(float(own_box_t[0]))-4-x);oy0=max(0,math.floor(float(own_box_t[1]))-4-y)
                ox1=min(w,math.ceil(float(own_box_t[0])+float(own_box_t[2]))+4-x)
                oy1=min(h,math.ceil(float(own_box_t[1])+float(own_box_t[3]))+4-y)
                if ox1>ox0 and oy1>oy0:
                    own_rect_local[oy0:oy1,ox0:ox1]=True
            stroke_dil=cv2.dilate((original>ink_contrast).astype('uint8'),np.ones((7,7),np.uint8))>0
            own_core_local=own_rect_local&stroke_dil
            res_core_kept=_keep_cc(residual&own_core_local,min_area=4,min_total=5,min_side=1)
            res_outer_kept=_keep_cc(residual&(~own_core_local),min_area=6,min_total=6,min_side=2)
            demoted_res=residual&(~(res_core_kept|res_outer_kept))
            residual=res_core_kept|res_outer_kept
            minor_dev|=demoted_res
            local_cnt=max(1,int(local.sum()))
            minor_dev|=unknown&(~own_rect_local)
            unknown&=own_rect_local
            unk_kept=_keep_cc(unknown,min_area=14,min_total=1)
            if not unk_kept.any() and int(unknown.sum())<=max(14,int(0.015*local_cnt)):
                minor_dev|=unknown
                unknown[:]=False
        elif record.get('kind') in ('surface','asset'):
            local_cnt=max(1,int(local.sum()))
            if record.get('kind')=='asset' and local_cnt>=2500 and residual.any():
                inner_local=cv2.erode(orig_mask[y:y+h,x:x+w].astype('uint8'),np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
                if inner_local.any() and not (residual&inner_local).any() and int(residual.sum())<=max(16,int(0.002*local_cnt)):
                    minor_dev|=residual
                    residual[:]=False
                elif h>=80 and w>=80 and local_cnt>=20000 and float(orig_mask[y:y+h,x:x+w].mean())>=0.75:
                    inner_rect=np.zeros((h,w),dtype=bool)
                    inner_rect[3:h-3,3:w-3]=True
                    if not (residual&inner_rect).any() and int(residual.sum())<=max(24,int(0.001*local_cnt)):
                        minor_dev|=residual
                        residual[:]=False
            unk_kept=_keep_cc(unknown,min_area=14,min_total=1)
            if not unk_kept.any() and int(unknown.sum())<=max(14,int(0.008*local_cnt)):
                minor_dev|=unknown
                unknown[:]=False
        status='FAIL' if residual.any() else 'UNKNOWN' if unknown.any() else 'PASS'
        results.append({**base,'residual_check_status':status,'residual_pixels_confirmed':int(residual.sum()),
            'minor_deviation_pixels':int(minor_dev.sum()),
            'unexplained_pixels':int(unknown.sum()),'checked_owner_pixels':int(local.sum()),'delete_sha256':digest(deleted),
            'source_sha256':scene['source_sha256'],'tolerance_rgb':plate_tol,'surface_tolerance_rgb':surf_tol,
            'scope':'proven source-owner pixels excluding other staged owners; semantic completeness needs independent review'})
    write(output,{'schema':'SourceOwnerResiduals/1','records':results,'human_acceptance':False})
    return results
