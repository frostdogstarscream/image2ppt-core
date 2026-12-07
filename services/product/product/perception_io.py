"""Shared source, OCR and LayerD I/O without legacy object planning."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import threading
import numpy as np
from PIL import Image
from .config import current_config
from .materialize import digest, write
from .parallel_store import key
from .resource_lease import lease
from .repo_bootstrap import bootstrap
bootstrap('ppt-rebuild/src')
ROOT = Path(__file__).resolve().parents[3]
OCR_LOCK = threading.Lock()

def obtain_layers(source,directory,*,resume=False):
    """Fresh uploads use LayerD; experiment callers inject an immutable saved pack."""
    service = current_config().services.layerd
    if not service.enabled:
        raise RuntimeError('layerd_disabled')
    directory=Path(directory)
    if (directory/'manifest.json').is_file():
        meta=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        if all((directory/r['file']).is_file() and digest(directory/r['file'])==r['sha256'] for r in meta['layers']):return directory
        if not resume:raise ValueError('incomplete LayerD pack; resume explicitly')
    token=os.environ.get('LAYERD_TOKEN_FILE')
    url=service.url
    if (not token or not url) and (ROOT/'.runtime/parallel-services.json').is_file():
        cfg=json.loads((ROOT/'.runtime/parallel-services.json').read_text(encoding='utf-8')).get('layerd') or {}
        token=token or cfg.get('token_file')
        url=url or cfg.get('url')
    if not token:raise RuntimeError('layerd_token_file_missing')
    url=url or 'http://127.0.0.1:18840'
    directory.parent.mkdir(parents=True,exist_ok=True)
    log=directory.with_suffix('.log')
    args=[sys.executable,str(ROOT/'services/layerd/client.py'),'--input',str(source),'--output',str(directory),
          '--url',str(url),'--token-file',str(token)]
    timeout=int(os.environ.get('IMAGE2PPT_LAYERD_TIMEOUT','1200'))
    if not 1<=timeout<=1200:raise ValueError('invalid LayerD tool timeout')
    args.extend(['--timeout',str(timeout)])
    if resume:args.append('--resume')
    with log.open('w',encoding='utf-8') as stream:
        result=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,timeout=timeout+100,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    if result.returncode:raise RuntimeError('layerd_decomposition_failed')
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest['source_sha256']!=digest(source):raise ValueError('layerd_upload_binding_mismatch')
    if not np.array_equal(np.array(Image.open(source).convert('RGB')),np.array(Image.open(directory/'source.png').convert('RGB'))):raise ValueError('layerd_normalized_pixels_changed')
    binding={'source_sha256':digest(source),'normalized_sha256':digest(directory/'source.png')}
    receipt=directory/'request.json'
    if receipt.exists():
        original=json.loads(receipt.read_text(encoding='utf-8'))
        if any(original.get(k)!=v for k,v in binding.items()):raise ValueError('layerd_request_receipt_binding_mismatch')
    else:write(receipt,binding)
    write(directory/'upload-binding.json',binding)
    return directory


def snapshot(source,directory):
    source=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    sha=digest(source);file=directory/(sha+'.png')
    if not file.exists():shutil.copyfile(source,file)
    if digest(file)!=sha:raise ValueError('immutable source corrupted')
    with Image.open(file) as image:size=list(image.size)
    return {'source_sha256':sha,'image_size':size,'path':str(file.resolve()),'transform':[1.,0.,0.,1.,0.,0.]}


def local_ocr(snap,cache,model_manifest):
    config=json.loads(Path(model_manifest).read_text(encoding='utf-8'))
    for name in ('det.onnx','cls.onnx','rec.onnx'):
        r=config['models'][name]
        if digest(r['path'])!=r['sha256']:raise ValueError('offline OCR model missing or hash mismatch')
    identity=key({'source':snap['source_sha256'],'models':{n:r['sha256'] for n,r in config['models'].items()},
                  'preprocess':'rapidocr-3.10.0-bgr/1','implementation':digest(ROOT/'ppt-rebuild/src/ocr_engine.py')})
    file=Path(cache)/'ocr'/f'{identity}.json'
    with lease('ocr-'+identity,capacity=1):
        if file.exists():
            result=json.loads(file.read_text(encoding='utf-8'))
            if result['source_sha256']!=snap['source_sha256'] or result['identity']!=identity:raise ValueError('OCR cache binding mismatch')
            return result
        # One engine per process; separate processes protected by CPU capacity.
        with OCR_LOCK,lease('cpu'):
            modulefile=ROOT/'ppt-rebuild/src/ocr_engine.py'
            spec=importlib.util.spec_from_file_location('r10_local_ocr',modulefile)
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
            dirs={str(Path(r['path']).parent) for r in config['models'].values()}
            if len(dirs)!=1:raise ValueError('OCR models must share a verified directory')
            module.MODELS=Path(next(iter(dirs)))
            lines=module.detect(snap['path']);boxes=module.group_lines(lines)
            result=module.to_record(lines,boxes,snap['image_size'])
        result.update(source_sha256=snap['source_sha256'],identity=identity,model_manifest_sha256=digest(model_manifest))
        write(file,result);return result


def layer_evidence(snap,cache,saved=None):
    from layerd_loader import load_page
    expected=os.environ.get('LAYERD_MODEL_BINDING')
    if not expected and (ROOT/'.runtime/parallel-services.json').is_file():
        cfg=json.loads((ROOT/'.runtime/parallel-services.json').read_text(encoding='utf-8')).get('layerd') or {}
        expected=cfg.get('model_binding')
    identity=snap['source_sha256']+('-'+expected[:16] if expected else '')
    target=Path(cache)/'layers'/identity
    with lease('layer-'+snap['source_sha256'],capacity=1):
        directory=Path(saved) if saved else obtain_layers(snap['path'],target,resume=True)
        # Strict loader validates layer/normalized source hashes and receipts.
        page=load_page(directory)
        if not np.array_equal(np.array(Image.open(snap['path']).convert('RGB')),np.array(Image.open(page.source_path).convert('RGB'))):raise ValueError('LayerD source pixels mismatch')
        meta=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        if not saved and expected and meta.get('model_binding')!=expected:raise ValueError('LayerD active model binding mismatch')
        refs=[{'file':r['file'],'sha256':r['sha256'],'z':r['z']} for r in meta['layers']]
        return directory,refs



def rectangle(box,size,pad=0):
    w,h=size;x,y,bw,bh=box
    x0=max(0,int(np.floor(x-pad)));y0=max(0,int(np.floor(y-pad)))
    x1=min(w,int(np.ceil(x+bw+pad)));y1=min(h,int(np.ceil(y+bh+pad)))
    result=np.zeros((h,w),bool);result[y0:y1,x0:x1]=True
    return result
