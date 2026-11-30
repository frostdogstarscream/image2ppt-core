"""Pure candidates and the second barrier. One SceneGraph -> SlideIR adapter."""
import copy
import hashlib
import json
import subprocess
import re
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
from .contracts import intersection
from .materialize import digest,write,font_gate
from .object_extract import rectangle,load_page
from .object_closure import assemble
from .parallel_fusion import glyph_evidence
from .parallel_store import key
from .resource_lease import lease

ROOT=Path(__file__).resolve().parents[3]
CODE_SHA=key({str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),
    *[Path(__file__).with_name(n+'.py') for n in ('parallel_fusion','peer_evidence','parallel_text_candidates','parallel_typography','parallel_font_match','parallel_text_anchor','parallel_pixels','object_closure','parallel_regions','parallel_region_gate')],
    ROOT/'ppt-rebuild/src/reconstruction.py']})
sys.path.insert(0,str(ROOT/'ppt-rebuild/src'))
from reconstruction import background_model,extract_rgba

def array_sha(value):return hashlib.sha256(value.tobytes()).hexdigest()


def bounds(mask):
    yy,xx=np.nonzero(mask)
    if len(xx)==0:raise ValueError('empty candidate')
    return [int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)]


class OwnerConflict(ValueError):
    def __init__(self,component,protected,box,label,source,rgba):
        super().__init__('source component belongs to protected peer')
        self.component=component.copy();self.conflict=(component&protected).copy();self.box=box
        self.report={'schema':'OwnerConflictReport/1','component_id':int(label),'bbox':box,
            'component_mask_sha256':array_sha(component),'protected_mask_sha256':array_sha(protected),
            'candidate_rgba_sha256':array_sha(rgba),'source_pixels_sha256':array_sha(source),
            'overlap_pixels':int(self.conflict.sum()),'reason_code':'PROTECTED_PEER_COMPONENT',
            'status':'BLOCKED','semantic_attribution':'UNKNOWN'}


def source_owner(obj,rgba,source,protected,surface):
    """Prove source-ink closure independently of the proposed PNG's Alpha.

    The source components are retained whole, never clipped to the PNG. This is
    the distinction between a good-looking matte and removing all old ink.
    """
    size=(source.shape[1],source.shape[0]);scope=rectangle(obj.bbox,size)
    for p in obj.parts:scope|=rectangle(p.bbox,size)
    scope|=rgba[...,3]>0
    box=bounds(scope);window=rectangle(box,size,pad=8);x,y,w,h=bounds(window)
    backing,error,evidence=backing_from_evidence(source,[x,y,w,h],protected,surface)
    if not np.isfinite(error) or error>6:raise ValueError('source owner backing uncertain')
    crop=source[y:y+h,x:x+w];observed=np.abs(crop.astype(float)-backing).max(2)>max(6,error*2)
    support=(rgba[y:y+h,x:x+w,3]>0);seeds=observed&support
    _,labels,_,_=cv2.connectedComponentsWithStats(observed.astype('uint8'),8)
    owned=np.zeros((h,w),bool)
    for label in np.unique(labels[seeds]):
        if not label:continue
        component=labels==label
        if (component&protected[y:y+h,x:x+w]).any():
            raise OwnerConflict(component,protected[y:y+h,x:x+w],[x,y,w,h],label,source,rgba)
        sides=[(x>0,component[:,0]),(x+w<size[0],component[:,-1]),(y>0,component[0]),(y+h<size[1],component[-1])]
        if any(active and pixels.any() for active,pixels in sides):raise ValueError('source owner component escapes localization')
        owned|=component
    independent=observed&scope[y:y+h,x:x+w]&~protected[y:y+h,x:x+w]&~owned
    if independent.any():raise ValueError('source ink has no complete candidate owner')
    strong_missing=owned&~support&(np.abs(crop.astype(float)-backing).max(2)>40)
    if strong_missing.any():raise ValueError('candidate is missing independently observed strong strokes')
    if not owned.any():raise ValueError('no independently separated source ink')
    full=np.zeros(source.shape[:2],bool);full[y:y+h,x:x+w]=owned
    return [x,y,w,h],backing,full,{'source_owner_method':'source-components+semantic-parts+protected-peers/1',
        'source_owner_mask_sha256':array_sha(full),'png_visible_mask_sha256':array_sha(rgba[...,3]>0),
        'background_evidence':evidence,'source_background_error':error,'unowned_source_ink_pixels':int(independent.sum())}


def text_candidate(t,graph,source,fonts,blocked):
    styles={s.id:s for s in graph.text.styles};style=styles[t.style]
    # Reuse only the font validator, never the serial page contract/planner.
    from types import SimpleNamespace
    used={t.style,*[s.style for s in t.spans]}
    font_gate(SimpleNamespace(styles=[styles[i] for i in used],texts=[t]),fonts)
    box=[round(v) for v in t.bbox];x,y,w,h=box
    backing,error=background_model(source,box,blocked)
    if not np.isfinite(error) or error>4:raise ValueError('text backing uncertain')
    ink=np.zeros((h,w),bool);unknown=np.ones((h,w),bool)
    colors={style.color,*[styles[s.style].color for s in t.spans]}
    for color in colors:
        certain,uncertain=glyph_evidence(source,box,color,backing);ink|=certain;unknown&=uncertain
    # Unknown visible pixels are not background. Preserve whole text transaction.
    if unknown.any() or ink.sum()<2:raise ValueError('text source glyph ownership uncertain')
    full=np.zeros(source.shape[:2],bool);full[y:y+h,x:x+w]=ink
    if (full & blocked).any():raise ValueError('text intersects protected graphic ink')
    patch=source[y:y+h,x:x+w].copy();patch[ink]=backing[ink]
    return {'id':t.id,'kind':'text','bbox':box,'mask':full,'patch':patch,
            'payload':t.model_dump(),'background_error':error,'method':'source-color-glyph+local-background/1'}


from .object_unmix import candidate_from_evidence as matte_from_evidence,backing_from_evidence,CODE_SHA as UNMIX_CODE_SHA


def asset_candidates(obj,source,layers,protected,stable,strategy,sam=None,cache=None,surface=None):
    lock=key({'source':array_sha(source),'bbox':obj.bbox,'layers':obj.layers,
              'parts':[p.bbox for p in obj.parts],'exclusions':[p.bbox for p in obj.exclusions]})
    with lease('pixel-'+lock,capacity=1):return _asset_candidates(obj,source,layers,protected,stable,strategy,sam,cache,surface)


def _matting_binding(strategy):
    if strategy in ('alpha','off'):return None
    from . import matting
    return matting.binding()


def _asset_candidates(obj,source,layers,protected,stable,strategy,sam=None,cache=None,surface=None):
    size=(source.shape[1],source.shape[0]);results=[]
    # A stable source-bound PNG wins without resampling or a new segmentation.
    for r in stable:
        bx=rectangle(r['bbox'],size);ob=rectangle(obj.bbox,size)
        if obj.id!=r['id'] and ((bx&ob).sum()/max(1,bx.sum())<.9 or (bx&ob).sum()/max(1,ob.sum())<.5):continue
        if obj.id==r['id'] and (bx&ob).sum()/max(1,bx.sum())<.85:raise ValueError('stable identity boundary conflict requires adjudication')
        if digest(r['path'])!=r['sha256']:raise ValueError('stable asset hash mismatch')
        png=np.array(Image.open(r['path']).convert('RGBA'));x,y,w,h=[round(v) for v in r['bbox']]
        if png.shape!=(h,w,4):raise ValueError('stable asset dimensions mismatch')
        full=np.zeros((*source.shape[:2],4),np.uint8);full[y:y+h,x:x+w]=png
        if (protected & (full[...,3]>0)).any():continue
        results.append((full,{'method':'stable-reuse','original_file':r['path'],'original_sha256':r['sha256'],
                              'stable_id':r['id'],'stable_bbox':r['bbox']}));return results
    # Pixel inputs exclude names, descriptions, page numbers and semantic IDs.
    identity=key({'source_pixels':array_sha(source),'bbox':obj.bbox,'layers':obj.layers,
        'parts':[{'bbox':p.bbox,'layers':p.layers} for p in obj.parts],
        'exclusions':[{'bbox':p.bbox,'layers':p.layers} for p in obj.exclusions],
        'layer_hashes':[l.sha256 for l in layers.layers] if layers else [],
        'protection':array_sha(protected),'strategy':strategy,
        'sam_masks':[array_sha(c['mask']) for c in sam or []],
        'surfaces':[{k:v for k,v in s.model_dump().items() if k!='id'} for s in surface.shapes] if surface is not None else [],
        'implementation':[CODE_SHA,UNMIX_CODE_SHA],**({'matting':matting_binding} if (matting_binding:=_matting_binding(strategy)) else {})})
    cache=Path(cache)/identity if cache else None
    if cache and (cache/'manifest.json').exists():
        rows=json.loads((cache/'manifest.json').read_text(encoding='utf-8'));restored=[]
        for r in rows:
            if digest(cache/r['file'])!=r['sha256']:raise ValueError('pixel cache hash mismatch')
            with np.load(cache/r['file'],allow_pickle=False) as value:rgba=value['rgba']
            restored.append((rgba,r['metadata']))
        return restored
    prior=None
    if layers:
        arrays=[np.array(Image.open(l.path).convert('RGBA')) for l in layers.layers];names=[l.file for l in layers.layers]
        rgba,ambiguous,missing=assemble(obj,arrays,names,size)
        if not missing and not ambiguous and (rgba[...,3]>0).any() and not ((rgba[...,3]>0)&protected).any():
            results.append((rgba,{'method':'alpha','ambiguous':ambiguous,'missing':missing}));prior=rgba
    if strategy not in ('alpha','off'):
        try:results.append(matte_from_evidence(obj,source,protected,original_alpha=prior,surface=surface))
        except ValueError:pass
        if _matting_binding(strategy):
            from .matting import matte_candidate
            # Matting model hypothesis; acceptance remains the shared backing/owner gates.
            try:results.append(matte_candidate(obj,source,protected,surface))
            except (ValueError,OSError,subprocess.SubprocessError):pass
    if sam and layers:
        # Each model mask remains a separate assembly hypothesis. Good stable
        # assets above return early, so SAM cannot replace their bytes.
        for candidate in sam:
            rgba,ambiguous,missing=assemble(obj,arrays,names,size,sam=candidate['mask'],reserved=protected)
            if not missing and not ((rgba[...,3]>0)&protected).any():
                results.append((rgba,{'method':'sam3','mask_index':candidate['index'],'mask_score':candidate['score'],'ambiguous':ambiguous}))
    results=results[:6]
    if cache:
        cache.mkdir(parents=True,exist_ok=True);rows=[]
        for index,(rgba,metadata) in enumerate(results):
            file=cache/f'{index:02d}.npz';np.savez_compressed(file,rgba=rgba)
            rows.append({'file':file.name,'sha256':digest(file),'metadata':metadata,'quality':'UNKNOWN'})
        write(cache/'manifest.json',rows)
    return results


def build(graph,snap,fonts,directory,*,layers=None,stable=(),strategy='auto',sam_candidates=None,pixel_cache=None,text_candidates=True,surface_candidates=True):
    # A legacy build is itself an isolated trial, never a mutation of barrier 1.
    graph=graph.model_copy(deep=True)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    source=np.array(Image.open(snap['path']).convert('RGB'));size=tuple(graph.image_size);plate=source.copy()
    resolved_surface=graph.surface.model_copy(deep=True)
    resolved_surface.shapes=[s for s in resolved_surface.shapes if graph.ownership[s.id]=='RESOLVED']
    chosen=[];report=[];claimed=np.zeros(source.shape[:2],bool)
    from .parallel_pixels import graphic_ink
    blocked=graphic_ink(stable,size,graph.source_sha256)
    plate_alpha=np.full(source.shape[:2],255,np.uint8)
    # Asset search rectangles guard text reconstruction; true glyph masks guard
    # asset pixels. Empty text-box pixels remain available to graphic candidates.
    from .parallel_regions import regions,retain_atomic,finish_regions
    from .parallel_region_gate import region_ready
    region_records,region_by_id=regions(graph)
    text_masks={}
    for t in graph.text.texts:
        if not text_candidates:
            report.append({'id':t.id,'state':'FALLBACK','reason':'deferred to regional text candidate engine'})
            continue
        if graph.ownership[t.id]!='RESOLVED':
            report.append({'id':t.id,'state':'FALLBACK','reason':'text ownership is not resolved'});continue
        try:
            c=text_candidate(t,graph,source,fonts,blocked);chosen.append(c);text_masks[t.id]=c['mask'];claimed|=c['mask']
        except (ValueError,KeyError) as exc:
            report.append({'id':t.id,'state':'FALLBACK','reason':str(exc)})
    # Shared typography remains calibrated, but is not pixel ownership.
    # Only explicit indivisible text relationships can cascade a rollback.
    text_ids={t.id for t in graph.text.texts}
    chosen,rejected=retain_atomic(chosen,[r for r in region_records if set(r['member_ids'])<=text_ids])
    for identifier,code in rejected.items():
        report.append({'id':identifier,'state':'FALLBACK','reason':'indivisible text region member failed','reason_code':code})
    claimed[:]=False
    for c in chosen:claimed|=c['mask']
    text_protection=np.zeros_like(claimed);uncertain_text=np.zeros_like(claimed)
    ocr=None
    for ref in graph.text.references:
        file=Path(ref).resolve()
        if file.parent.name!='evidence' or not re.fullmatch(r'[a-f0-9]{64}',file.stem):continue
        if not file.is_relative_to(ROOT) or not file.is_file():continue
        record=json.loads(file.read_text(encoding='utf-8'))
        if record.get('schema')=='OCRLines/1' and record.get('source_sha256')==graph.source_sha256:
            if key(record)!=file.stem:raise ValueError('OCR evidence content hash mismatch')
            ocr=record;break
    if ocr:
        for line in ocr['lines']:
            if any(a.text_policy=='intrinsic_label' and line['text'].replace(' ','') in a.intrinsic_text.replace(' ','')
                   and rectangle(a.bbox,size)[round(line['bbox'][1]),round(line['bbox'][0])] for a in graph.asset.objects):continue
            poly=np.zeros_like(claimed,dtype='uint8');cv2.fillPoly(poly,[np.rint(line['polygon']).astype('int32')],1)
            try:
                x,y,w,h=[round(v) for v in line['bbox']];bg,error=background_model(source,[x,y,w,h],blocked)
                ink=np.abs(source[y:y+h,x:x+w].astype(float)-bg).max(2)>max(6,error*3)
                local=poly[y:y+h,x:x+w]>0
                target=text_protection if line['score']>=.85 and error<=4 else uncertain_text
                target[y:y+h,x:x+w]|=ink&local
            except ValueError:uncertain_text|=poly>0
    else:
        # No OCR cross-evidence: conservatively keep source, never claim the box
        # itself as a confirmed glyph mask.
        for t in graph.text.texts:uncertain_text|=rectangle(t.bbox,size)
    protected=text_protection|uncertain_text
    locked={}
    for r in stable:
        if digest(r['path'])!=r['sha256']:continue
        x,y,w,h=[round(v) for v in r['bbox']];png=np.array(Image.open(r['path']).convert('RGBA'))
        if png.shape!=(h,w,4):continue
        mask=np.zeros_like(claimed);mask[y:y+h,x:x+w]=png[...,3]>0;locked[r['id']]=mask
    for obj in graph.asset.objects:
        if strategy=='off' or graph.ownership[obj.id]!='RESOLVED':
            report.append({'id':obj.id,'state':'FALLBACK','reason':'source raster retained'});continue
        reserved=protected.copy()
        for identifier,mask in locked.items():
            if identifier!=obj.id:reserved|=mask
        try:
            from .recovery.stable_assets import verified_candidate
            verified=verified_candidate(obj,source,reserved,stable)
            if verified is not None:
                if (verified['mask']&claimed).any():raise ValueError('stable verified owner overlaps a staged owner')
                chosen.append(verified);claimed|=verified['mask'];continue
        except (ValueError,OSError) as exc:
            report.append({'id':obj.id,'state':'FALLBACK','reason':str(exc),'reason_code':'STABLE_EVIDENCE_CONFLICT'})
            continue
        try:candidates=asset_candidates(obj,source,layers,reserved,stable,strategy,(sam_candidates or {}).get(obj.id),pixel_cache,resolved_surface)
        except (ValueError,OSError) as exc:
            report.append({'id':obj.id,'state':'FALLBACK','reason':str(exc)});continue
        accepted=False;candidate_failures=[]
        def alternatives():
            yield from candidates
            if any(meta['method']=='stable-reuse' for _,meta in candidates):
                # Only reached if the source/ownership checks rejected the old
                # PNG. Retain its bytes/history and try equivalent candidates;
                # a successfully verified stable object never enters this path.
                for rgba,meta in asset_candidates(obj,source,layers,reserved,(),strategy,
                        (sam_candidates or {}).get(obj.id),pixel_cache,resolved_surface)[:max(0,6-len(candidates))]:
                    yield rgba,{**meta,'equivalent_of':[m['original_sha256'] for _,m in candidates if m['method']=='stable-reuse']}
        for index,(rgba,meta) in enumerate(alternatives()):
            mask=rgba[...,3]>0
            if not mask.any() or (mask & claimed).any():continue
            box=meta.get('stable_bbox',bounds(mask));x,y,w,h=[round(v) for v in box]
            try:
                backing,error,background_evidence=backing_from_evidence(source,box,reserved,resolved_surface)
                if not np.isfinite(error) or error>6:continue
                local=rgba[y:y+h,x:x+w];alpha=local[...,3:4]/255
                reconstructed=local[...,:3]*alpha+backing*(1-alpha)
                # This only rejects poor candidates; it cannot prove semantics.
                err=np.abs(reconstructed-source[y:y+h,x:x+w]).max(2)
                source_p95=float(np.percentile(err[mask[y:y+h,x:x+w]],95))
                if source_p95>24 and meta['method']!='stable-reuse':continue
                meta={**meta,'source_recomposition_p95':source_p95,'background_evidence':background_evidence,
                      'source_difference_requires_review':source_p95>24}
                restore_box,restore_backing,owner_mask,proof=source_owner(obj,rgba,source,reserved,resolved_surface)
                rx,ry,rw,rh=restore_box;patch=source[ry:ry+rh,rx:rx+rw].copy();patch[owner_mask[ry:ry+rh,rx:rx+rw]]=restore_backing[owner_mask[ry:ry+rh,rx:rx+rw]]
                chosen.append({'id':obj.id,'kind':'asset','bbox':box,'restore_bbox':restore_box,'mask':owner_mask,'patch':patch,'rgba':local,'payload':{**meta,**proof},
                               'candidate_index':index,'background_error':error})
                claimed|=owner_mask;accepted=True;break
            except ValueError as exc:candidate_failures.append({'candidate_index':index,'method':meta.get('method'),'reason':str(exc)})
        if not accepted:report.append({'id':obj.id,'state':'FALLBACK','reason':'no safe candidate; full source pixels retained','candidate_failures':candidate_failures})
    foreground_ids={t.id for t in graph.text.texts}|{a.id for a in graph.asset.objects}
    chosen,rejected=retain_atomic(chosen,[r for r in region_records if set(r['member_ids'])<=foreground_ids])
    for identifier,code in rejected.items():
        report.append({'id':identifier,'state':'FALLBACK','reason':'indivisible region member failed','reason_code':code})
    claimed[:]=False
    for c in chosen:claimed|=c['mask']
    # No branch mutates the parent: all source changes happen at this barrier.
    for c in chosen:
        x,y,w,h=c.get('restore_bbox',c['bbox']);mask=c['mask'][y:y+h,x:x+w];plate[y:y+h,x:x+w][mask]=c['patch'][mask]
        record={k:v for k,v in c.items() if k not in ('mask','patch','rgba')}
        record.update(state='STAGED',quality='REVIEW_REQUIRED',human_acceptance=False,source_sha256=graph.source_sha256,
            original_owner='source-plate',complete_owner_scope=True,mask_sha256=array_sha(c['mask'].astype('uint8')))
        proof_file=directory/(c['id']+'-owner.npz')
        np.savez_compressed(proof_file,mask=c['mask'],restore_bbox=c.get('restore_bbox',c['bbox']),backing_patch=c['patch'])
        record['owner_evidence']={'file':proof_file.name,'sha256':digest(proof_file),'method':'source-derived-backing-and-ink/1'}
        graph.transactions.append(record);graph.selected[c['id']]=record
        report.append(record)
    # Native surfaces sit behind a soft source-backed plate. Only independently
    # color-confirmed flat backing pixels become transparent; unknown lettering,
    # neighboring graphics and edges retain their original raster contribution.
    surface_claimed=np.zeros_like(claimed)
    accepted_ids={c['id'] for c in chosen}
    intrinsic_ids={r.source for r in graph.relations if r.kind=='intrinsic_text' and r.target in accepted_ids and r.status=='RESOLVED'}
    for s in graph.surface.shapes:
        if not surface_candidates:
            report.append({'id':s.id,'state':'FALLBACK','reason':'surface retained for Agent candidate selection'})
            continue
        if not region_ready(region_by_id[s.id],region_records,accepted_ids|intrinsic_ids):
            report.append({'id':s.id,'state':'FALLBACK','reason':'local surface foreground closure is incomplete','reason_code':'SURFACE_REGION_UNPROVEN'});continue
        if graph.ownership[s.id]!='RESOLVED' or s.fill=='none' or s.fill_gradient or s.geometry!='rect' or s.line_width_pt:
            report.append({'id':s.id,'state':'FALLBACK','reason':'complex surface remains source raster'});continue
        area=rectangle(s.bbox,size);color=np.array([int(s.fill[i:i+2],16) for i in (0,2,4)])
        # MoMA supplies geometry/intent; actual source samples determine fill.
        values,counts=np.unique(source[area],axis=0,return_counts=True)
        dominant=values[counts.argmax()]
        if counts.max()/max(1,area.sum())>=.7 and np.abs(dominant.astype(float)-color).max()<=16:
            color=dominant;s.fill=''.join(f'{int(c):02X}' for c in color)
        matching=area & (np.abs(source.astype(float)-color).max(2)<=1)
        if (area&~matching&~claimed).any() or matching.sum()<area.sum()*.7 or (area&surface_claimed).any():
            report.append({'id':s.id,'state':'FALLBACK','reason':'surface geometry/color or overlap uncertain'});continue
        parents=graph.surface.model_copy(deep=True);parents.shapes=[b for b in parents.shapes if b.id!=s.id]
        x,y,w,h=[round(v) for v in s.bbox]
        try:
            parent,error,evidence=backing_from_evidence(source,[x,y,w,h],claimed,parents)
            if error>4:raise ValueError('parent backing uncertain')
        except ValueError:
            report.append({'id':s.id,'state':'FALLBACK','reason':'surface parent cannot be safely restored'});continue
        # Native backing is above the source plate and below its reconstructed
        # foreground. It remains visible when moved away from its old location.
        plate[y:y+h,x:x+w]=parent;claimed|=area;surface_claimed|=area
        c={'id':s.id,'kind':'surface','bbox':s.bbox,'payload':s.model_dump(),'method':'source-color-confirmed-flat/1'}
        chosen.append(c);record={**c,'state':'STAGED','quality':'REVIEW_REQUIRED','human_acceptance':False,
            'mask_sha256':array_sha(area.astype('uint8'))}
        proof_file=directory/(s.id+'-owner.npz')
        np.savez_compressed(proof_file,mask=area,restore_bbox=[x,y,w,h],backing_patch=parent)
        record['owner_evidence']={'file':proof_file.name,'sha256':digest(proof_file),'method':'source-sampled-parent-backing/1'}
        graph.transactions.append(record);graph.selected[s.id]=record;report.append(record)
    outside=np.any(plate!=source,2)&~claimed
    if outside.any():raise ValueError('transaction changed unauthorized source pixels')
    Image.fromarray(np.dstack([plate,plate_alpha])).save(directory/'source-plate.png')
    graph.raster_backing={'path':'source-plate.png','sha256':digest(directory/'source-plate.png'),
        'source_sha256':graph.source_sha256,'bbox':[0,0,*graph.image_size]}
    for c in chosen:
        if c['kind']!='asset':continue
        file=directory/(c['id']+'.png');meta=c['payload']
        if meta['method']=='stable-reuse':file.write_bytes(Path(meta['original_file']).read_bytes())
        else:Image.fromarray(c['rgba']).save(file)
        graph.selected[c['id']]['asset_reference']={'path':file.name,'sha256':digest(file),
            'source_sha256':graph.source_sha256,'bbox':c['bbox'],'crop_offset':c['bbox'][:2]}
    ownership=np.full(source.shape[:2],4,np.uint8)  # uncertain
    ownership[surface_claimed]=2
    for a in stable:
        if digest(a['path'])!=a['sha256']:continue
        x,y,w,h=[round(v) for v in a['bbox']];old=np.array(Image.open(a['path']).convert('RGBA'))
        ownership[y:y+h,x:x+w][old[...,3]>0]=3  # another known graphic's contribution
    for c in chosen:
        if c['kind']=='asset':ownership[c['mask']]=0
    ownership[text_protection]=1
    for c in chosen:
        if c['kind']=='text':ownership[c['mask']]=1
    np.savez_compressed(directory/'ownership.npz',ownership=ownership,uncertain_text=uncertain_text)
    write(directory/'ownership.json',{'schema':'PixelOwnership/1','source_sha256':graph.source_sha256,
        'map_sha256':digest(directory/'ownership.npz'),'classes':{'0':'graphic','1':'text','2':'background','3':'other_object','4':'uncertain'},
        'uncertain_is_not_background':True})
    shutil_source=Path(snap['path']);(directory/'source.png').write_bytes(shutil_source.read_bytes())
    ir=adapt(graph,directory)
    for r in report:r['region_id']=region_by_id[r['id']]['region_id']
    region_records=finish_regions(region_records,report)
    write(directory/'region-transactions.json',region_records)
    np.savez_compressed(directory/'editable-mask.npz',mask=claimed)
    write(directory/'scene.json',graph.model_dump());write(directory/'transactions.json',report)
    write(directory/'slideir.json',ir)
    write(directory/'build-binding.json',{'rebuild_sha256':CODE_SHA,'unmix_sha256':UNMIX_CODE_SHA,
        'text_candidates':text_candidates,
        'scene_sha256':digest(directory/'scene.json'),'ir_sha256':digest(directory/'slideir.json')})
    return directory/'slideir.json',report


def adapt(graph,directory):
    """The sole r10 SceneGraph-to-existing-SlideIR conversion."""
    directory=Path(directory).resolve();chosen=list(graph.selected.values())
    if digest(directory/'source.png')!=graph.source_sha256:raise ValueError('SceneGraph source snapshot mismatch')
    def reference(record):
        file=(directory/record['path']).resolve()
        if not file.is_relative_to(directory) or record['source_sha256']!=graph.source_sha256 or digest(file)!=record['sha256']:
            raise ValueError('SceneGraph asset reference binding mismatch')
        with Image.open(file) as image:
            if list(image.size)!=[round(v) for v in record['bbox'][2:]]:raise ValueError('SceneGraph asset dimensions mismatch')
        return file
    if graph.raster_backing is None:raise ValueError('SceneGraph source backing missing')
    backing=reference(graph.raster_backing)
    ir={'schema_version':'0.1','source_image':'source.png','source_sha256':graph.source_sha256,
        'canvas':{'source_px':graph.image_size,'target_px':graph.image_size},'background':{'color':graph.surface.background},
        'review_status':'needs_review','review_notes':['r10 parallel branches; human acceptance pending'],
        'nodes':[],'assets':[],'evidence':[],'groups':[]}
    def image(id,bbox,file,description,z,*,corner_radius_px=None,clip_geometry=None,crop=None):
        ev='ev-'+id;ir['evidence'].append({'id':ev,'kind':'image','bbox':bbox,'description':description})
        ir['assets'].append({'id':id,'path':file.name,'purpose':'module','sha256':digest(file),'contains_evidence_ids':[ev],'description':description})
        inode={'id':id,'type':'image','bbox':bbox,'z':z,'asset_id':id,'evidence_ids':[]}
        if corner_radius_px is not None:
            inode['corner_radius_px']=min(float(corner_radius_px),min(bbox[2],bbox[3])/2.0)
        if clip_geometry is not None:
            inode['clip_geometry']=clip_geometry
        if crop is not None:
            inode['crop']=[float(v) for v in crop]
        ir['nodes'].append(inode)
    shape_by_id={s.id:s for s in graph.surface.shapes}
    def _emit_shape_node(s,z):
        ev='ev-'+s.id
        ir['evidence'].append({'id':ev,'kind':'shape','bbox':s.bbox,'description':'source-confirmed flat backing'})
        ln_obj={'color':s.line_color,'width_pt':s.line_width_pt}
        if s.line_opacity is not None:ln_obj['opacity']=s.line_opacity
        if s.line_dash is not None:ln_obj['dash']=s.line_dash
        if s.head_end is not None:ln_obj['head_end']=s.head_end
        if s.tail_end is not None:ln_obj['tail_end']=s.tail_end
        snode={'id':s.id,'type':'shape','geometry':s.geometry,'bbox':s.bbox,'z':z,'fill':s.fill,
               'line':ln_obj,'evidence_ids':[ev]}
        if s.fill_opacity is not None:
            snode['fill_opacity']=s.fill_opacity
        if s.corner_radius_px is not None:
            snode['corner_radius_px']=min(float(s.corner_radius_px),min(s.bbox[2],s.bbox[3])/2.0)
        if getattr(s,'adj_px',None) is not None:
            snode['adj_px']=min(float(s.adj_px),max(float(s.bbox[2]),float(s.bbox[3])))
        if s.fill_gradient is not None:
            snode['fill_gradient']=s.fill_gradient.model_dump(exclude_none=True)
        if s.shadow is not None:
            snode['shadow']=s.shadow.model_dump()
        if s.custom_paths is not None:
            snode['custom_paths']=[p.model_dump(exclude_none=True) for p in s.custom_paths]
        ir['nodes'].append(snode)
    surfaces=sorted([c for c in chosen if c['kind']=='surface' and not c.get('foreground_shape')],
                    key=lambda c:(shape_by_id[c['id']].z,-(shape_by_id[c['id']].bbox[2]*shape_by_id[c['id']].bbox[3])))
    image('source-plate',[0,0,*graph.image_size],backing,'Safe source backing with only committed replacement ink cleared',0)
    for z,c in enumerate(surfaces,1):
        _emit_shape_node(shape_by_id[c['id']],z)
    styles={s.id:s for s in graph.text.styles}
    def attrs(s):return {'font':{'ea':s.ea,'latin':s.latin,'size_pt':s.size_px*.75},'bold':s.bold,'color':s.color}
    container_assets=sorted([c for c in chosen if c['kind']=='asset' and c.get('container_layer')],
                            key=lambda c:-(c['bbox'][2]*c['bbox'][3]))
    # Opaque region crops sit above backings/containers and below editable foreground.
    region_crops=[c for c in chosen if c['kind']=='asset' and c.get('region_crop')]
    foreground_assets=[c for c in chosen if c['kind']=='asset' and not c.get('container_layer') and not c.get('region_crop')]
    foreground_shapes=sorted([c for c in chosen if c['kind']=='surface' and c.get('foreground_shape')],
                             key=lambda c:(shape_by_id[c['id']].z,-(shape_by_id[c['id']].bbox[2]*shape_by_id[c['id']].bbox[3])))
    ordered=container_assets+region_crops+foreground_assets+foreground_shapes+[c for c in chosen if c['kind'] not in ('surface','asset')]
    for z,c in enumerate(ordered,len(surfaces)+1):
        if c['kind']=='surface':
            _emit_shape_node(shape_by_id[c['id']],z)
        elif c['kind']=='asset' and c.get('region_crop'):
            file=reference(c['asset_reference']);meta=c.get('payload',{})
            image(c['id'],c['bbox'],file,'Opaque source region crop ('+c.get('move_safety','MOVE_UNSAFE')+'); intrinsic content is not editable',z,
                  corner_radius_px=meta.get('corner_radius_px'),clip_geometry=meta.get('clip_geometry'),crop=meta.get('crop'))
        elif c['kind']=='asset':
            file=reference(c['asset_reference']);meta=c['payload']
            image(c['id'],c['bbox'],file,'Complete transparent graphic candidate; '+meta['method'],z,
                  corner_radius_px=meta.get('corner_radius_px'),clip_geometry=meta.get('clip_geometry'),crop=meta.get('crop'))
        elif c['kind']=='chart':
            meta=c['payload'];ev='ev-'+c['id']
            ir['evidence'].append({'id':ev,'kind':'shape','bbox':c['bbox'],'description':'Source data chart reconstructed as native PowerPoint chart'})
            cnode={'id':c['id'],'type':'chart','bbox':c['bbox'],'z':z,'evidence_ids':[ev],
                   'chart_type':meta['chart_type'],'font':meta['font'],
                   'categories':meta['categories'],'series':meta['series']}
            for k in ('title','legend_position','value_format','bar_direction','bar_grouping'):
                if meta.get(k):cnode[k]=meta[k]
            for k in ('has_legend','show_data_labels'):
                if k in meta:cnode[k]=bool(meta[k])
            ir['nodes'].append(cnode)
        elif c['kind']=='table':
            ev='ev-'+c['id']
            ir['evidence'].append({'id':ev,'kind':'shape','bbox':c['bbox']})
            refs=[ev]
            for line in c['cell_evidence']:
                eid=ev+'-'+line['id']
                ir['evidence'].append({'id':eid,'kind':'text','bbox':line['bbox'],'text':line['text']})
                refs.append(eid)
            ir['nodes'].append({'id':c['id'],'type':'table','bbox':c['bbox'],'z':z,'evidence_ids':refs,**c['payload']})
        elif c['kind']=='text':
            t=next(t for t in graph.text.texts if t.id==c['id']);s=styles[t.style];ev='ev-'+t.id
            ir['evidence'].append({'id':ev,'kind':'text','bbox':t.bbox,'text':t.text})
            tbbox = list(t.bbox)
            tx0_orig, ty0_orig, tw0_orig, th0_orig = [float(v) for v in tbbox]
            slide_w = float(((ir.get('canvas') or {}).get('target_px') or graph.image_size or [1280.0, 720.0])[0])
            enclosing_surf = [
                s_n.bbox for s_n in graph.surface.shapes
                if s_n.bbox[2] >= max(64.0, tw0_orig + 8.0)
                and intersection(t.bbox, s_n.bbox) >= 0.80 * max(1.0, tw0_orig * th0_orig)
            ]
            best_sb = min(enclosing_surf, key=lambda sb: float(sb[2]) * float(sb[3])) if enclosing_surf else None
            peers = [
                *[o.bbox for o in graph.text.texts if o.id != t.id],
                *[o.bbox for o in graph.asset.objects if o.id != t.id],
            ]
            eff_align = t.align
            if (eff_align == 'left' and '\n' not in t.text and not getattr(t, 'bullet_char', None)
                    and len(t.text.strip()) <= 18 and best_sb is not None and tw0_orig <= 0.78 * float(best_sb[2])):
                sbx, sby, sbw, sbh = [float(v) for v in best_sb]
                ml = tx0_orig - sbx
                mr = (sbx + sbw) - (tx0_orig + tw0_orig)
                band_has_peer = any(
                    ob and len(ob) == 4
                    and min(ty0_orig + th0_orig, float(ob[1]) + float(ob[3])) > max(ty0_orig, float(ob[1]))
                    and float(ob[0]) + float(ob[2]) > sbx + 4.0 and float(ob[0]) < sbx + sbw - 4.0
                    and intersection(t.bbox, ob) == 0.0
                    for ob in peers
                )
                if not band_has_peer and min(ml, mr) >= 8.0 and abs(ml - mr) <= max(7.0, 0.05 * sbw):
                    eff_align = 'center'
            allow_wrap = (
                ('\n' in t.text)
                or (len(t.text) >= 10 and tw0_orig >= 3.0 * float(s.size_px))
                or (best_sb is not None and len(t.text) >= 5 and tw0_orig >= 2.2 * float(s.size_px))
            )
            if allow_wrap and eff_align == 'left':
                max_right = slide_w - 4.0
                if best_sb is not None:
                    max_right = min(max_right, float(best_sb[0]) + float(best_sb[2]) - 6.0)
                for ob in peers:
                    if not ob or len(ob) != 4:
                        continue
                    ox, oy, ow, oh = [float(v) for v in ob]
                    if min(ty0_orig + th0_orig, oy + oh) <= max(ty0_orig, oy):
                        continue
                    if ox >= tx0_orig + tw0_orig - 2.0:
                        max_right = min(max_right, ox - 4.0)
                if max_right >= tx0_orig + tw0_orig + 4.0:
                    slack = min(12.0, max(4.0, 0.45 * float(s.size_px)))
                    tbbox[2] = round(max(tw0_orig, min(max_right - tx0_orig, tw0_orig + slack)), 2)
                elif '\n' not in t.text and best_sb is None:
                    allow_wrap = False
            elif eff_align == 'center':
                bound_l, bound_r = 12.0, slide_w - 12.0
                if best_sb is not None:
                    bound_l = max(bound_l, float(best_sb[0]) + 4.0)
                    bound_r = min(bound_r, float(best_sb[0]) + float(best_sb[2]) - 4.0)
                max_sym = min(
                    max(0.0, tx0_orig - bound_l),
                    max(0.0, bound_r - (tx0_orig + tw0_orig)),
                )
                for ob in peers:
                    if not ob or len(ob) != 4:
                        continue
                    ox, oy, ow, oh = [float(v) for v in ob]
                    if min(ty0_orig + th0_orig, oy + oh) <= max(ty0_orig, oy):
                        continue
                    if intersection(t.bbox, ob) > 0.0:
                        continue
                    if ox + ow <= tx0_orig:
                        max_sym = min(max_sym, max(0.0, tx0_orig - (ox + ow) - 4.0))
                    elif ox >= tx0_orig + tw0_orig:
                        max_sym = min(max_sym, max(0.0, ox - (tx0_orig + tw0_orig) - 4.0))
                half = min(max_sym, max(32.0, 1.1 * float(s.size_px)))
                if half > 0.01:
                    tbbox[0] = round(tx0_orig - half, 2)
                    tbbox[2] = round(tw0_orig + 2.0 * half, 2)
            bullet_indent = float(c.get('bullet_indent_px') or 0.0)
            if getattr(t, 'bullet_char', None) and bullet_indent > 0.0:
                shift = min(bullet_indent, max(0.0, float(tbbox[0])))
                if shift > 0.5:
                    tbbox[0] = round(float(tbbox[0]) - shift, 2)
                    tbbox[2] = round(float(tbbox[2]) + shift, 2)
            node={'id':t.id,'type':'text','bbox':tbbox,'z':z,'evidence_ids':[ev],'text':t.text,**attrs(s),
                  'align':eff_align,'wrap':allow_wrap,'insets':[0,0,0,0],'vertical_anchor':'top','paragraphs':[]}
            lines=[[]]
            for content,style in ([(x.text,styles[x.style]) for x in t.spans] or [(t.text,s)]):
                for i,part in enumerate(content.split('\n')):
                    if i:lines.append([])
                    if part:lines[-1].append({'text':part,**attrs(style)})
            for runs in lines:
                p={'text':''.join(r['text'] for r in runs),**attrs(s),'align':eff_align,'runs':runs}
                if t.line_spacing_px:
                    pitch_scale = 0.975 if len(lines) >= 3 else 1.0
                    p['line_spacing_pt']=round(t.line_spacing_px*.75*pitch_scale, 2)
                if getattr(t, 'bullet_char', None):
                    bullet_obj = {'char': str(t.bullet_char)}
                    if getattr(t, 'bullet_color', None):
                        bullet_obj['color'] = t.bullet_color
                    p['bullet'] = bullet_obj
                    if bullet_indent > 0.0:
                        p['left_indent_px'] = round(min(28.0, bullet_indent), 2)
                node['paragraphs'].append(p)
            ir['nodes'].append(node)
    by_id = {c['id']: c for c in chosen}
    node_by_id = {n['id']: n for n in ir['nodes']}
    for c in chosen:
        if not (c.get('card_move_group') and c.get('move_members') and len(c.get('bbox', [])) == 4):
            continue
        sx, sy, sw, sh = [float(v) for v in c['bbox']]
        for mid in c['move_members']:
            node = node_by_id.get(mid)
            if not node or node.get('type') != 'text' or len(node.get('bbox', [])) != 4:
                continue
            rec = by_id.get(mid)
            rest = (rec.get('restore_bbox') or rec.get('bbox')) if rec else None
            tx, ty, tw, th = [float(v) for v in node['bbox']]
            if tx + tw > sx + sw and (tx + tw) - (sx + sw) <= 20.0 and tx >= sx - 2.0:
                max_w = (sx + sw) - tx
                rest_w = float(rest[2]) if rest and len(rest) == 4 else (tw - 16.0)
                if rest is None or (float(rest[0]) + rest_w <= sx + sw + 2.0 and max_w >= rest_w - 2.0):
                    node['bbox'] = [tx, ty, round(min(tw, max(min(rest_w + 4.0, max_w), max_w)), 2), th]
                    tx, ty, tw, th = [float(v) for v in node['bbox']]
            if ty + th > sy + sh and (ty + th) - (sy + sh) <= 12.0 and ty >= sy - 2.0:
                max_h = (sy + sh) - ty
                rest_h = float(rest[3]) if rest and len(rest) == 4 else (th - 10.0)
                if rest is None or (float(rest[1]) + rest_h <= sy + sh + 2.0 and max_h >= rest_h - 2.0):
                    node['bbox'] = [tx, ty, tw, round(min(th, max(min(rest_h + 2.0, max_h), max_h)), 2)]
    canvas = ir.get('canvas') or {}
    target_px = canvas.get('target_px') or graph.image_size or [1280.0, 720.0]
    slide_w, slide_h = float(target_px[0]), float(target_px[1])
    slide_area = max(1.0, slide_w * slide_h)

    def _bbox_union_area(ids):
        boxes = [node_by_id[i]['bbox'] for i in ids if i in node_by_id]
        if not boxes:
            return float('inf')
        ux0 = min(float(b[0]) for b in boxes)
        uy0 = min(float(b[1]) for b in boxes)
        ux1 = max(float(b[0]) + float(b[2]) for b in boxes)
        uy1 = max(float(b[1]) + float(b[3]) for b in boxes)
        return max(0.0, ux1 - ux0) * max(0.0, uy1 - uy0)

    def _bbox_inter(a, b):
        ix0 = max(float(a[0]), float(b[0]))
        iy0 = max(float(a[1]), float(b[1]))
        ix1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
        iy1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
        return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)

    # Pre-export 2.5D sanitizer: drop near-empty ghost or completely buried container PNGs (a-c*)
    from pathlib import Path as _Path
    import numpy as _np
    from PIL import Image as _Image
    out_root = _Path(backing).parent if backing else None
    assets_by_id = {a['id']: a for a in ir['assets']}
    opaque_shapes = [
        n for n in ir['nodes']
        if n.get('type') == 'shape' and n.get('geometry') == 'rect'
        and not n.get('corner_radius_px') and n.get('fill') not in (None, 'none', '')
        and n.get('fill_opacity', 1.0) == 1.0
        and all(stop.get('opacity', 1.0) == 1.0 for stop in (n.get('fill_gradient') or {}).get('stops', []))
        and len(n.get('bbox', [])) == 4
    ]
    sanitized_nodes = []
    for n in ir['nodes']:
        if n.get('type') == 'image' and str(n.get('id', '')).startswith('a-c'):
            drop_node = False
            a_entry = assets_by_id.get(n.get('asset_id'))
            if out_root is not None and a_entry and a_entry.get('path'):
                ap = out_root / a_entry['path']
                if ap.is_file():
                    with _Image.open(ap) as im:
                        arr_a = _np.array(im.convert('RGBA'))[..., 3]
                    if arr_a.size and float((arr_a < 8).mean()) >= 0.98:
                        drop_node = True
            if not drop_node and len(n.get('bbox', [])) == 4:
                na = max(1.0, float(n['bbox'][2]) * float(n['bbox'][3]))
                if any(
                    int(s.get('z', 0)) > int(n.get('z', 0))
                    and _bbox_inter(n['bbox'], s['bbox']) >= na
                    for s in opaque_shapes
                ):
                    drop_node = True
            if drop_node:
                continue
        sanitized_nodes.append(n)
    if len(sanitized_nodes) != len(ir['nodes']):
        ir['nodes'] = sanitized_nodes
        used_asset_ids = {n['asset_id'] for n in ir['nodes'] if n.get('asset_id')}
        removed_evidence = {ev for asset in ir['assets'] if asset['id'] not in used_asset_ids
                            for ev in asset['contains_evidence_ids']}
        ir['evidence'] = [e for e in ir['evidence'] if e['id'] not in removed_evidence]
        ir['assets'] = [a for a in ir['assets'] if a['id'] in used_asset_ids]
        node_by_id = {n['id']: n for n in ir['nodes']}

    explicit_movements = [(list(c['move_members']), 0) for c in chosen if c.get('move_members')]
    explicit_primary_surfaces = {m[0] for m, _ in explicit_movements if m}
    auto_movements = []
    containers = [
        n for n in ir['nodes']
        if (
            (n.get('type') == 'shape' and str(n.get('id', '')).startswith('s-'))
            or (n.get('type') == 'image' and by_id.get(n.get('id', ''), {}).get('container_layer'))
        )
        and float(n['bbox'][2]) >= 24.0 and float(n['bbox'][3]) >= 16.0
        and float(n['bbox'][2]) * float(n['bbox'][3]) <= 0.45 * slide_area
    ]
    for parent in sorted(containers, key=lambda n: float(n['bbox'][2]) * float(n['bbox'][3])):
        px, py, pw, ph = [float(v) for v in parent['bbox']]
        p_area = max(1.0, pw * ph)
        children_ids = []
        for m in sorted(ir['nodes'], key=lambda n: n['z']):
            mid = m.get('id', '')
            if mid == parent['id'] or mid == 'source-plate':
                continue
            if int(m.get('z', 0)) <= int(parent.get('z', 0)):
                continue
            mx, my, mw, mh = [float(v) for v in m['bbox']]
            m_area = max(1.0, mw * mh)
            if m_area >= 0.96 * p_area or m_area > 0.45 * slide_area:
                continue
            if mx < px - 6.0 or my < py - 6.0 or (mx + mw) > (px + pw + 6.0) or (my + mh) > (py + ph + 6.0):
                continue
            inter = _bbox_inter(parent['bbox'], m['bbox'])
            min_frac = 0.90 if (m.get('type') == 'image' and str(mid).startswith('r-')) else 0.85
            if inter / m_area >= min_frac:
                children_ids.append(mid)
        if children_ids:
            if any(
                cid in explicit_primary_surfaces
                and (float(node_by_id[cid]['bbox'][2]) * float(node_by_id[cid]['bbox'][3])) >= 0.35 * p_area
                for cid in children_ids if cid in node_by_id
            ):
                continue
            auto_movements.append(([parent['id'], *children_ids], 1))

    movement_entries = sorted(
        [*explicit_movements, *auto_movements],
        key=lambda item: (_bbox_union_area(item[0]), item[1], len(item[0])),
    )
    movement = [ids for ids, _ in movement_entries]
    if movement:
        from .runtime.marked_routes import apply_move_groups
        apply_move_groups(ir,movement)
    return ir
