"""Copy-on-write isolated trial. No selection or generation publication here."""
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from .materialize import digest, write
from .parallel_store import key
from .parallel_contracts import SceneGraph
from .parallel_candidate_contracts import ReconstructionCandidate, PreflightResult, transition
from .parallel_rebuild import adapt, array_sha


def compatible_text(original, baseline):
    """Permit only prior staged local text definitions and declared new styles."""
    wanted={t.id:t.model_dump() for t in original.text.texts}
    if set(wanted)!={t.id for t in baseline.text.texts}:return False
    for text in baseline.text.texts:
        if text.model_dump()==wanted[text.id]:continue
        record=baseline.selected.get(text.id,{})
        if (record.get('state')!='STAGED' or record.get('source_text_definition')!=wanted[text.id]
                or record.get('payload')!=text.model_dump()):return False
    styles={s.id:s.model_dump() for s in original.text.styles}
    for record in baseline.selected.values():
        for style in record.get('style_definitions',[]):
            if style['id'] in styles and styles[style['id']]!=style:return False
            styles[style['id']]=style
    return styles=={s.id:s.model_dump() for s in baseline.text.styles}


def stage(candidate_dir, graph, baseline_dir, output, *, frame_minimum=None):
    candidate_dir,baseline_dir,output=map(Path,(candidate_dir,baseline_dir,output))
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    candidate=ReconstructionCandidate.model_validate(load(candidate_dir/'candidate.json'))
    preflight=PreflightResult.model_validate(load(candidate_dir/'preflight.json'))
    if candidate.status!='PRECHECK_PASS' or candidate.hard_gate!='PASS' or preflight.status!='PASS' or preflight.candidate_id!=candidate.candidate_id:
        raise ValueError('candidate has not passed preflight')
    if key(graph.model_dump())!=candidate.scene_sha256 or digest(baseline_dir/'source.png')!=candidate.source_sha256:
        raise ValueError('stale candidate binding')
    if set(candidate.references)!={'pixels.npz','payload.json'}:
        raise ValueError('incomplete candidate evidence')
    for file,sha in candidate.references.items():
        if digest(candidate_dir/file)!=sha:raise ValueError('candidate evidence tampered')
    baseline=SceneGraph.model_validate(load(baseline_dir/'scene.json'))
    if baseline.source_sha256!=graph.source_sha256 or not compatible_text(graph,baseline):
        raise ValueError('baseline scene/content mismatch')
    with np.load(candidate_dir/'pixels.npz',allow_pickle=False) as data:
        mask=data['mask'];patch=data['patch'];box=list(map(int,data['bbox']))
    if mask.dtype!=bool or mask.shape!=tuple(reversed(graph.image_size)):
        raise ValueError('invalid owner mask')
    if any(i in baseline.selected for i in candidate.object_ids):raise ValueError('trial would replace existing stable object')
    text_ids = {t.id for t in baseline.text.texts}
    target_text = next((t for t in baseline.text.texts if t.id in candidate.object_ids), None)
    trimmed_overlap_px = 0
    for owner_id, record in baseline.selected.items():
        proof=record.get('owner_evidence')
        if not proof:raise ValueError('baseline owner evidence missing')
        file=(baseline_dir/proof['file']).resolve()
        if not file.is_relative_to(baseline_dir.resolve()) or digest(file)!=proof['sha256']:raise ValueError('baseline owner binding mismatch')
        with np.load(file,allow_pickle=False) as data:
            existing = data['mask'].astype(bool)
            overlap = mask & existing
            if overlap.any():
                both_text = (record.get('kind') == 'text' or owner_id in text_ids) and (
                    candidate.representation == 'NATIVE_TEXT' or bool(target_text)
                )
                ov_px = int(overlap.sum())
                mask_px = int(mask.sum())
                ex_px = int(existing.sum())
                trimmed = mask & ~existing
                tb_ok = True
                if target_text is not None:
                    tbx, tby, tbw, tbh = [round(v) for v in target_text.bbox]
                    y0, y1 = max(0, tby), min(mask.shape[0], tby + tbh)
                    x0, x1 = max(0, tbx), min(mask.shape[1], tbx + tbw)
                    tb_ok = y1 > y0 and x1 > x0 and trimmed[y0:y1, x0:x1].any()
                if both_text and mask_px > 0 and ex_px > 0 and ov_px <= 0.25 * mask_px and ov_px <= 0.30 * ex_px and trimmed.any() and tb_ok:
                    mask = trimmed
                    trimmed_overlap_px += ov_px
                else:
                    raise ValueError('candidate conflicts with stable owner')
    shutil.copytree(baseline_dir,output)  # fails if destination exists
    plate=np.array(Image.open(output/'source-plate.png').convert('RGBA'))
    before=plate.copy();x,y,w,h=box;local=mask[y:y+h,x:x+w]
    plate[y:y+h,x:x+w,:3][local]=patch[local]
    if ((plate!=before).any(2)&~mask).any():raise ValueError('unauthorized plate mutation')
    Image.fromarray(plate).save(output/'source-plate.png')
    record=load(candidate_dir/'payload.json');identifier=record['id']
    if candidate.object_ids!=[identifier]:raise ValueError('region identity mismatch')
    orig_def=next((t.model_dump() for t in graph.text.texts if t.id==identifier),None)
    if orig_def is not None:
        record.setdefault('source_text_definition',orig_def)
    if frame_minimum is not None and isinstance(frame_minimum.get('size'),(list,tuple)) and len(frame_minimum['size'])==2:
        mw,mh=float(frame_minimum['size'][0]),float(frame_minimum['size'][1])
        cx0,cy0,cw0,ch0=[float(v) for v in record['payload']['bbox']]
        w_img,h_img=float(graph.image_size[0]),float(graph.image_size[1])
        nw=min(w_img,max(cw0,mw))
        nh=min(h_img,max(ch0,mh))
        if record['payload'].get('align')=='center':
            nx=min(max(0.0,cx0-0.5*(nw-cw0)),max(0.0,w_img-nw))
        else:
            nx=min(cx0,max(0.0,w_img-nw))
        ny=min(cy0,max(0.0,h_img-nh))
        record['payload']['bbox']=[round(nx,2),round(ny,2),round(nw,2),round(nh,2)]
        record['bbox']=list(record['payload']['bbox'])
        record['frame_minimum']=frame_minimum
    proof=output/(identifier+'-owner.npz')
    np.savez_compressed(proof,mask=mask,restore_bbox=box,backing_patch=patch)
    record.update(state='STAGED',quality='REVIEW_REQUIRED',candidate_id=candidate.candidate_id,
        region_id=candidate.region_id,source_sha256=candidate.source_sha256,original_owner='source-plate',
        complete_owner_scope=True,human_acceptance=False,mask_sha256=array_sha(mask.astype('uint8')),
        owner_evidence={'file':proof.name,'sha256':digest(proof),
                        'method':record.get('owner_method','source-derived-four-sided-backing-and-ink/1')})
    if trimmed_overlap_px:
        record['trimmed_owner_overlap_pixels'] = trimmed_overlap_px
    baseline.selected[identifier]=record;baseline.transactions.append(record)
    # Layout proposals are private SceneGraph changes; the existing adapter is
    # still the only writer of public SlideIR.
    for text in baseline.text.texts:
        if text.id==identifier:
            if record['payload']['text']!=text.text:raise ValueError('candidate rewrote content')
            text.bbox=record['payload']['bbox']
            text.style=record['payload']['style']
    from .contracts import Style
    for definition in record.get('style_definitions',[]):
        existing=next((s for s in baseline.text.styles if s.id==definition['id']),None)
        if existing and existing.model_dump()!=definition:raise ValueError('candidate changed shared style')
        if not existing:baseline.text.styles.append(Style.model_validate(definition))
    baseline.raster_backing['sha256']=digest(output/'source-plate.png')
    write(output/'scene.json',baseline.model_dump())
    reports=[r for r in load(output/'transactions.json') if r['id']!=identifier]+[record]
    write(output/'transactions.json',reports)
    write(output/'slideir.json',adapt(baseline,output))
    # Old build bindings and derived ownership maps cannot describe this trial.
    with np.load(output/'editable-mask.npz') as data:editable=data['mask'].copy()
    np.savez_compressed(output/'editable-mask.npz',mask=editable|mask)
    with np.load(output/'ownership.npz') as data:maps={k:data[k].copy() for k in data.files}
    maps['ownership'][mask]=1;np.savez_compressed(output/'ownership.npz',**maps)
    ownership=load(output/'ownership.json');ownership['map_sha256']=digest(output/'ownership.npz');write(output/'ownership.json',ownership)
    from .parallel_regions import regions,finish_regions
    write(output/'region-transactions.json',finish_regions(regions(baseline)[0],reports))
    write(output/'build-binding.json',{'candidate_id':candidate.candidate_id,'parent_scene_sha256':digest(baseline_dir/'scene.json'),
        'scene_sha256':digest(output/'scene.json'),'ir_sha256':digest(output/'slideir.json'),'trial_only':True})
    write(output/'candidate-stage.json',transition(candidate,'STAGED').model_dump(by_alias=True))
    return output/'slideir.json'
