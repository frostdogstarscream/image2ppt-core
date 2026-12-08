"""Loopback product UI and durable single-worker job queue. No Codex process needed."""
from __future__ import annotations
from contextlib import asynccontextmanager
import hashlib
import asyncio
import hmac
import io
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from uuid import uuid4
from fastapi import FastAPI, Depends, File, Header, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from .materialize import write, digest
from .config import load_config, validate_provider_base_url
from .vlm_provider import SUPPORTED_PROVIDERS

ROOT=Path(__file__).resolve().parents[3]
TERMINAL={'SUCCEEDED','REVIEW_REQUIRED','QUALITY_FAILED','FAILED','INTERRUPTED','CANCELLED'}


class Queue:
    def __init__(self, root, runtime_store=None):
        self.runtime_store = runtime_store
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.Lock();self.stop_event=threading.Event();self.process=None;self.thread=None
        self.processes={};self.threads=[]
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, state TEXT, created REAL)')

    def connect(self):
        return sqlite3.connect(self.root/'jobs.sqlite',timeout=10)

    def set(self,id,state):
        with self.connect() as db:db.execute('UPDATE jobs SET state=? WHERE id=?',(state,id))

    def start(self):
        # Never duplicate or replay paid requests after restart.
        self.lease=(self.root/'worker.lock').open('a+b')
        if self.lease.tell()==0:self.lease.write(b'0');self.lease.flush()
        self.lease.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(self.lease.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(self.lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with self.connect() as db:
            db.execute("UPDATE jobs SET state='INTERRUPTED' WHERE state='RUNNING'")
        count=int(os.environ.get('IMAGE2PPT_JOB_WORKERS','1'))
        if count not in (1,2):raise ValueError('job workers must be 1 or 2')
        self.threads=[threading.Thread(target=self.loop,daemon=True) for _ in range(count)]
        self.thread=self.threads[0]
        for thread in self.threads:thread.start()

    def take(self):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute("SELECT id FROM jobs WHERE state='QUEUED' ORDER BY created LIMIT 1").fetchone()
            if row:db.execute("UPDATE jobs SET state='RUNNING' WHERE id=?",(row[0],))
        return row[0] if row else None

    def loop(self):
        while not self.stop_event.wait(.2):
            id=self.take()
            if not id:continue
            job=self.root/id
            process=None
            try:
                with (job/'worker.log').open('w',encoding='utf-8') as log:
                    env=os.environ.copy()
                    request=json.loads((job/'request.json').read_text(encoding='utf-8'))
                    selected=request.get('agent_inference_provider')
                    if self.runtime_store is not None:
                        env.update(self.runtime_store.to_subprocess_env(provider=selected))
                        if request.get('agent_base_url'):
                            prefix=self.runtime_store.prefixes[selected]
                            env[prefix + '_BASE_URL']=request['agent_base_url']
                            env['PLANNER_BASE_URL']=request['agent_base_url']
                        if request.get('agent_model'):
                            env['IMAGE2PPT_AGENT_MODEL']=request['agent_model']
                            env['IMAGE2PPT_VISION_MODEL']=request['agent_model']
                            env['PLANNER_MODEL']=request['agent_model']
                    env['PYTHONPATH']=os.pathsep.join(dict.fromkeys([str(Path(__file__).resolve().parents[1]),
                        *filter(None,env.get('PYTHONPATH','').split(os.pathsep))]))
                    # Fixed module only; uploaded names and model output never become commands.
                    process=subprocess.Popen([sys.executable,'-m','product.job_dispatch',str(job)],cwd=ROOT,
                        env=env,stdout=log,stderr=log,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                    with self.lock:self.processes[id]=process
                    request=json.loads((job/'request.json').read_text(encoding='utf-8'))
                    start_mono=time.monotonic()
                    runtime_s=request.get('runtime_seconds',7200)
                    deadline=start_mono+runtime_s
                    while process.poll() is None and not self.stop_event.wait(.2) and time.monotonic()<deadline and not (job/'cancel.requested').exists():
                        pass
                    if process.poll() is None:
                        cancelled = (job/'cancel.requested').exists()
                        if not self.stop_event.is_set() and not (job/'cancel.requested').exists():
                            try:
                                (job/'cancel.requested').write_text('{"requested":true}',encoding='utf-8')
                            except OSError:
                                pass
                        self.kill(process)
                        self.set(id,'CANCELLED' if cancelled else ('INTERRUPTED' if self.stop_event.is_set() else 'FAILED'))
                    else:
                        try:result=json.loads((job/'result.json').read_text(encoding='utf-8'))
                        except (OSError,ValueError):result={'status':'FAILED'}
                        self.set(id,result['status'] if result.get('status') in TERMINAL else 'FAILED')
            except Exception as exc:
                import traceback
                print(f'Queue worker error for job {id}: {type(exc).__name__}: {exc}', file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                if process is not None and process.poll() is None:
                    try:self.kill(process)
                    except Exception:pass
                try:
                    with self.connect() as db:
                        row=db.execute('SELECT state FROM jobs WHERE id=?',(id,)).fetchone()
                    if not row or row[0] not in TERMINAL:
                        self.set(id,'FAILED')
                except Exception:pass
            finally:
                with self.lock:self.processes.pop(id,None)

    def kill(self,process=None):
        if process is None:
            with self.lock:processes=list(self.processes.values())
            for process in processes:self.kill(process)
            return
        if process.poll() is None:
            if os.name=='nt':
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:process.kill()
            process.wait(timeout=10)

    def stop(self):
        self.stop_event.set()
        for thread in self.threads:thread.join(15)
        self.kill()
        if hasattr(self,'lease'):self.lease.close()

    def status(self,id):
        if not re.fullmatch(r'[a-f0-9]{32}',id):raise HTTPException(404)
        with self.connect() as db:row=db.execute('SELECT state FROM jobs WHERE id=?',(id,)).fetchone()
        if not row:raise HTTPException(404)
        result={'id':id,'status':row[0]}
        for name in ('progress','result'):
            file=self.root/id/(name+'.json')
            if file.exists():result[name]=json.loads(file.read_text(encoding='utf-8'))
        return result


def create_app(root=None, token=None, run_worker=True):
    root=Path(root or ROOT/'outputs/product-jobs').resolve()
    configured_root=os.environ.get('IMAGE2PPT_RUNTIME_JOBS_ROOT')
    if not root.is_relative_to(ROOT) and (not configured_root or root!=Path(configured_root).resolve()):
        raise ValueError('jobs must stay under compiler workspace or explicit runtime job root')
    token=token or os.environ.get('IMAGE2PPT_PRODUCT_TOKEN')
    if not token or len(token)<24:raise ValueError('IMAGE2PPT_PRODUCT_TOKEN needs at least 24 characters')
    class RuntimeProviderStore:
        prefixes = {'moma': 'MOMA', 'deepseek': 'DEEPSEEK', 'opencode_go': 'OPENCODE_GO',
            'openai': 'OPENAI', 'dashscope': 'DASHSCOPE', 'openrouter': 'OPENROUTER',
            'gemini_openai': 'GEMINI', 'custom': 'CUSTOM_VLM'}

        def __init__(self):
            self.lock = threading.RLock()
            self.overrides = {'providers': {}, 'models': {}}

        def configure(self, provider, keys, base_url=None, model=None,
                      review_provider=None, review_model=None, review_key=None):
            with self.lock:
                profile = self.overrides['providers'].setdefault(provider, {})
                profile['api_keys'] = list(keys)
                if base_url:
                    profile['base_url'] = base_url
                else:
                    profile.pop('base_url', None)
                if model:
                    profile['default_model'] = model
                else:
                    profile.pop('default_model', None)
                chosen_model = model or profile.get('default_model', '')
                for role in ('agent', 'blueprint', 'crop_review'):
                    self.overrides['models'][role] = {'provider': provider, 'model': chosen_model}
                if review_provider is not None:
                    self.overrides['models']['review'] = {'provider': review_provider, 'model': review_model or ''}
                    if review_key:
                        self.overrides['providers'].setdefault(review_provider, {})['api_keys'] = [review_key]

        def config(self):
            with self.lock:
                return load_config(self.overrides)

        def to_subprocess_env(self, provider=None):
            cfg = self.config()
            selected = provider or cfg.models.agent.provider
            env = {}
            for name, prefix in self.prefixes.items():
                profile = cfg.providers[name]
                keys = profile.raw_keys()
                if keys:
                    env[prefix + '_API_KEY'] = keys[0]
                    env[prefix + '_API_KEYS'] = '\n'.join(keys)
                if profile.base_url:
                    env[prefix + '_BASE_URL'] = profile.base_url
            profile = cfg.providers[selected]
            model = (cfg.models.agent.model if selected == cfg.models.agent.provider else '') or profile.default_model
            env.update(IMAGE2PPT_AGENT_PROVIDER=selected, IMAGE2PPT_AGENT_MODEL=model,
                IMAGE2PPT_VISION_PROVIDER=selected, IMAGE2PPT_VISION_MODEL=model,
                PLANNER_BASE_URL=profile.base_url, PLANNER_MODEL=model)
            if profile.raw_keys():
                env['IMAGE2PPT_AGENT_API_KEY'] = profile.raw_keys()[0]
                env['PLANNER_API_KEY'] = profile.raw_keys()[0]
            if cfg.models.review:
                env['IMAGE2PPT_REVIEW_PROVIDER'] = cfg.models.review.provider
                env['IMAGE2PPT_REVIEW_MODEL'] = cfg.models.review.model or cfg.providers[cfg.models.review.provider].default_model
            return env

    runtime_store = RuntimeProviderStore()
    queue=Queue(root, runtime_store)
    @asynccontextmanager
    async def lifespan(app):
        if run_worker:queue.start()
        yield
        if run_worker:queue.stop()
    app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    app.state.runtime_store = runtime_store
    app.state.queue = queue
    @app.middleware('http')
    async def bound_upload(request,call_next):
        if request.method=='POST':
            from fastapi.responses import JSONResponse
            length=request.headers.get('content-length','')
            if not length.isdigit():return JSONResponse({'detail':'需要 Content-Length'},status_code=411)
            limit=101*1024*1024 if request.url.path in ('/api/jobs','/api/v1/jobs') else 8192
            if request.url.path=='/api/v1/office/result':limit=512*1024*1024
            if int(length)>limit:return JSONResponse({'detail':'请求体积超限'},status_code=413)
        return await call_next(request)
    def auth(authorization: str=Header(default='')):
        if not hmac.compare_digest(authorization,'Bearer '+token):raise HTTPException(401)
    def office_auth(authorization: str=Header(default='')):
        worker_token=os.environ.get('IMAGE2PPT_OFFICE_WORKER_TOKEN','')
        if len(worker_token)<24 or not hmac.compare_digest(authorization,'Bearer '+worker_token):raise HTTPException(401)
    from .office_queue import OfficeQueue
    office_queue=OfficeQueue(root)
    @app.post('/api/v1/office/claim',dependencies=[Depends(office_auth)])
    def office_claim(x_image2ppt_worker_binding:str=Header(default='')):
        if x_image2ppt_worker_binding:
            if not re.fullmatch('[a-f0-9]{64}',x_image2ppt_worker_binding):raise HTTPException(422,'Invalid worker binding')
            write(root/'office-worker-binding.json',{'binding':x_image2ppt_worker_binding})
        return office_queue.claim()
    @app.post('/api/v1/office/input',dependencies=[Depends(office_auth)])
    async def office_input(request:Request):
        from fastapi.responses import Response
        try:
            data=await request.json();directory=office_queue.directory(data['ticket'],data['token'])
        except (ValueError,KeyError,OSError):raise HTTPException(409,'Office lease unavailable') from None
        return Response((directory/'input.zip').read_bytes(),media_type='application/zip')
    @app.post('/api/v1/office/result',dependencies=[Depends(office_auth)])
    async def office_result(request:Request,ticket:str,token:str):
        try:directory=office_queue.directory(ticket,token)
        except (ValueError,OSError):raise HTTPException(409,'Office lease unavailable') from None
        data=await request.body()
        temporary=directory/'output-upload.zip'
        temporary.write_bytes(data)
        temporary.replace(directory/'output.zip')
        return {'status':'RECEIVED'}
    @app.get('/',response_class=HTMLResponse)
    def home():
        page=(Path(__file__).parent/'index.html').read_text(encoding='utf-8')
        if os.environ.get('IMAGE2PPT_DEFAULT_ORCHESTRATOR')=='opencode':
            page=page.replace('每批 1–12 页','每批 1–32 页')
        return page
    @app.get('/api/health',dependencies=[Depends(auth)])
    def health():
        cfg = runtime_store.config()
        provider = cfg.models.agent.provider
        profile = cfg.providers[provider]
        ready = bool(profile.raw_keys() and profile.base_url)
        configured = {name: bool(item.raw_keys() and item.base_url) for name, item in cfg.providers.items()}
        review = cfg.models.review
        ambient_key = os.environ.get(runtime_store.prefixes[provider] + '_API_KEY') or os.environ.get(runtime_store.prefixes[provider] + '_API_KEYS')
        if os.environ.get('IMAGE2PPT_AGENT_PROVIDER', 'moma') == provider:
            ambient_key = ambient_key or os.environ.get('IMAGE2PPT_AGENT_API_KEY')
        if provider == 'moma' and (not os.environ.get('PLANNER_BASE_URL') or 'moma.cmecloud.cn' in os.environ.get('PLANNER_BASE_URL', '')):
            ambient_key = ambient_key or os.environ.get('PLANNER_API_KEY')
        return {'model_ready': ready, 'agent_inference_provider': provider,
            'agent_model': cfg.models.agent.model or profile.default_model,
            'providers': configured, **{name + '_configured': value for name, value in configured.items()},
            'moma_key_count': len(cfg.providers['moma'].api_keys),
            'review_provider': review.provider if review else None,
            'review_model': review.model if review else None,
            'opencode_runtime_configured': bool(ambient_key and os.environ.get('IMAGE2PPT_OPENCODE_URL')),
            'max_pages': 12, 'opencode_max_pages': 32, 'max_calls_per_page': None,
            'independent_worker': True, 'italic_difference_ignored': True}

    @app.post('/api/provider-key',dependencies=[Depends(auth)])
    async def provider_key(request:Request):
        def valid_secret(value):
            return isinstance(value, str) and 8 <= len(value) <= 4096 and all(33 <= ord(c) <= 126 for c in value)
        try:
            data = await request.json()
            provider = data.get('provider', 'moma')
            if provider not in SUPPORTED_PROVIDERS:
                raise ValueError()
            keys = data.get('keys', data.get('key', ''))
            if isinstance(keys, str):
                keys = [key.strip() for key in re.split(r'[,\r\n]+', keys) if key.strip()]
            if not isinstance(keys, list) or not keys or not all(valid_secret(key) for key in keys):
                raise ValueError()
            model = data.get('model') or None
            review_provider = data.get('review_provider')
            review_model = data.get('review_model')
            review_key = data.get('review_key')
            if review_provider is not None and review_provider not in SUPPORTED_PROVIDERS:
                raise ValueError()
            if review_key is not None and (not review_provider or not valid_secret(review_key)):
                raise ValueError()
            for value in (model, review_model):
                if value is not None and (not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9._:/-]{1,120}', value)):
                    raise ValueError()
        except (ValueError, AttributeError, TypeError):
            raise HTTPException(422, 'Invalid provider configuration') from None
        base_url = data.get('base_url') or None
        if base_url is not None:
            try:
                base_url = validate_provider_base_url(base_url,
                    allow_http=load_config().services.allow_http_custom_base_url)
            except (ValueError, TypeError, AttributeError):
                raise HTTPException(422, '无效或不安全的 Base URL') from None
        if provider == 'custom' and not (base_url or load_config().providers['custom'].base_url):
            raise HTTPException(422, '无效或不安全的 Base URL')
        runtime_store.configure(provider, list(dict.fromkeys(keys)), base_url, model,
            review_provider, review_model, review_key)
        return {'configured': True, 'storage': 'process_memory'}
    @app.post('/api/jobs',status_code=202,dependencies=[Depends(auth)])
    @app.post('/api/v1/jobs',status_code=202,dependencies=[Depends(auth)])
    def submit(request:Request,files:list[UploadFile]=File(...),object_extraction:str='default',pipeline_mode:str='native_synthesis',
               orchestrator:str='native_synthesis',goal:str='Restore these images as an editable PPTX.',fresh_perception:bool=True,
               native_variant:str='combined',baseline_only:bool=False,experiment_profile:str|None=None,agent_steps:int|None=None,runtime_seconds:int|None=None,candidate_limit:int=4,model_calls:int=12,office_validations:int=60,tool_profile:str='all',agent_thinking:bool=False,agent_model:str|None=None,agent_provider:str|None=None,office_mode:str|None=None):
        from .experiment import PROFILES
        if office_mode is not None and office_mode not in ('local','remote'):
            raise HTTPException(422,'未知 Office 模式')
        if agent_provider is not None and agent_provider not in SUPPORTED_PROVIDERS:
            raise HTTPException(422,'未知模型供应商')
        if native_variant not in ('combined','shape-only','joint-only'):
            raise HTTPException(422,'unknown native ablation')
        if experiment_profile is not None:
            if experiment_profile not in PROFILES or tool_profile!='all':
                raise HTTPException(422,'unsupported experiment profile or tool catalog')
            agent_model = 'hy4' if agent_model is None else agent_model
            if agent_model not in ('hy4', 'hy4-flash-free') or os.environ.get('IMAGE2PPT_AGENT_PROVIDER')!='opencode_go':
                raise HTTPException(422,'comparison requires OpenCode Go hy4 or hy4-flash-free')
            orchestrator = 'opencode'
        agent_steps = agent_steps if agent_steps is not None else (192 if experiment_profile else 64)
        runtime_seconds = runtime_seconds if runtime_seconds is not None else (10800 if experiment_profile else 7200)
        if agent_model is not None and ('..' in agent_model or not re.fullmatch(r'[A-Za-z0-9._:-]{1,40}(?:/[A-Za-z0-9._:-]{1,60})?',agent_model)):raise HTTPException(422,'模型标识格式无效')
        if orchestrator == 'opencode':
            orchestrator = 'native_synthesis'
        if orchestrator != 'native_synthesis':
            raise HTTPException(422, 'Unknown execution engine')
        if tool_profile not in ('all','basic','planner'):raise HTTPException(422,'未知工具目录')
        from .job_dispatch import strategy,mode
        try:object_route=strategy(object_extraction);selected_mode=mode(pipeline_mode)
        except ValueError:raise HTTPException(422,'未知对象提取模式') from None
        max_pages=32
        if not 1<=len(files)<=max_pages:raise HTTPException(422,f'请上传 1–{max_pages} 张图片')
        if not (1<=agent_steps<=192 and 60<=runtime_seconds<=21600 and 1<=candidate_limit<=12
                and 0<=model_calls<=200 and 1<=office_validations<=200):raise HTTPException(422,'执行预算超出支持范围')
        cfg = runtime_store.config()
        selected_provider = agent_provider or cfg.models.agent.provider
        profile = cfg.providers[selected_provider]
        selected_model = agent_model or (cfg.models.agent.model if selected_provider == cfg.models.agent.provider else '') or profile.default_model
        selected_base = profile.base_url
        if selected_provider == 'custom' and not selected_base:
            raise HTTPException(422, '无效或不安全的 Base URL')
        if selected_base:
            try:
                selected_base = validate_provider_base_url(selected_base,
                    allow_http=cfg.services.allow_http_custom_base_url)
            except ValueError:
                raise HTTPException(422, '无效或不安全的 Base URL') from None
        if not 1<=len(goal)<=4000:raise HTTPException(422,'交付目标长度无效')
        # Serialize admission, bounded decode and queue insertion.
        with queue.lock:
            with queue.connect() as db:
                if db.execute("SELECT count(*) FROM jobs WHERE state IN ('QUEUED','RUNNING')").fetchone()[0]>=2:
                    raise HTTPException(429,'已有两项任务，请等待完成')
            images=[];originals=[];total=0;size=None
            for upload in files:
                data=upload.file.read(20*1024*1024+1);total+=len(data)
                if len(data)>20*1024*1024 or total>100*1024*1024:raise HTTPException(413,'图片体积超限')
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format not in ('PNG','JPEG','WEBP') or getattr(image,'n_frames',1)!=1:
                            raise ValueError()
                        format=image.format.lower();image=ImageOps.exif_transpose(image)
                        w,h=image.size
                        if max(w,h)>4000 or w*h>12_000_000:raise ValueError()
                        if size is not None and image.size!=size:raise HTTPException(422,'同一批页面需相同尺寸')
                        size=image.size;images.append(image.convert('RGB'));originals.append((data,format))
                except (OSError,ValueError,UnidentifiedImageError,Image.DecompressionBombError):
                    raise HTTPException(422,'图片无效，支持尺寸不超过 4000px 的单帧 PNG/JPEG/WebP') from None
            id=uuid4().hex;job=root/id;(job/'inputs').mkdir(parents=True)
            names=[];original_refs=[];(job/'originals').mkdir()
            for i,image in enumerate(images,1):
                name=f'{i:02d}.png';image.save(job/'inputs'/name);names.append(name)
                data,format=originals[i-1];original=job/'originals'/f'{i:02d}.{format}';original.write_bytes(data)
                original_refs.append({'path':str(original.relative_to(job)),'sha256':digest(original),
                                      'canonical_file':name,'canonical_sha256':digest(job/'inputs'/name)})
            write(job/'request.json',{'sources':names,'max_calls':None,'italic_difference_ignored':True,
                                     'agent_inference_provider':selected_provider,
                                     'agent_base_url':selected_base,
                                     'agent_model':selected_model,
                                     'object_extraction':object_route,'pipeline_mode':selected_mode,'original_inputs':original_refs,
                                     'orchestrator':orchestrator,'host_stage0':False,'baseline_only':baseline_only,'native_variant':native_variant,
                                     'visual_review_backend':'native_synthesis',
                                     'goal':goal,'fresh_perception':fresh_perception,'candidate_engine':'native_synthesis',
                                     'agent_steps':agent_steps,'runtime_seconds':runtime_seconds,
                                     'tool_profile':tool_profile, **({'experiment_profile':experiment_profile} if experiment_profile else {}),
                                     **({'office_mode':office_mode} if office_mode else {}),
                                     'agent_thinking':agent_thinking,
                                     **({'adaptive_budget':{'region_candidates':min(2,candidate_limit),'complex_region_candidates':candidate_limit,
                                         'model_calls':model_calls,'office_validations':office_validations,'max_seconds':runtime_seconds}} if orchestrator=='opencode' else {})})
            with queue.connect() as db:db.execute('INSERT INTO jobs VALUES(?,?,?)',(id,'QUEUED',time.time()))
        return {'id':id,'status':'QUEUED','max_model_calls':None}
    @app.get('/api/jobs',dependencies=[Depends(auth)])
    def jobs():
        with queue.connect() as db:
            rows=db.execute('SELECT id,state,created FROM jobs ORDER BY created DESC LIMIT 20').fetchall()
        return {'jobs':[{'id':id,'status':state,'created':created} for id,state,created in rows]}
    @app.get('/api/jobs/{id}',dependencies=[Depends(auth)])
    @app.get('/api/v1/jobs/{id}',dependencies=[Depends(auth)])
    def status(id:str):return queue.status(id)
    @app.get('/api/v1/jobs/{id}/events',dependencies=[Depends(auth)])
    async def events(id:str,request:Request,after:int=0):
        queue.status(id)
        async def stream():
            cursor=max(0,after)
            while not await request.is_disconnected():
                current=queue.status(id)
                if current['status'] in TERMINAL:
                    yield 'event: complete\ndata: '+json.dumps(current,ensure_ascii=False)+'\n\n'
                    break
                yield ': heartbeat\n\n'
                await asyncio.sleep(1)
        return StreamingResponse(stream(),media_type='text/event-stream')
    @app.post('/api/v1/jobs/{id}/cancel',dependencies=[Depends(auth)])
    def cancel(id:str):
        current=queue.status(id)
        if current['status'] in TERMINAL:return current
        write(root/id/'cancel.requested',{'requested':time.time()})
        if current['status']=='QUEUED':queue.set(id,'CANCELLED')
        return {'id':id,'status':'CANCEL_REQUESTED'}
    @app.get('/api/v1/jobs/{id}/artifacts',dependencies=[Depends(auth)])
    def artifacts(id:str):
        current=queue.status(id)
        return {'id':id,'status':current['status'],'artifacts':[
            {'name':name,'sha256':sha,'url':f'/api/jobs/{id}/files/{name}'}
            for name,sha in current.get('result',{}).get('artifacts',{}).items()]}
    @app.get('/api/jobs/{id}/files/{name}',dependencies=[Depends(auth)])
    def artifact(id:str,name:str):
        status=queue.status(id)
        if status['status'] not in ('SUCCEEDED','REVIEW_REQUIRED'):raise HTTPException(409,'该任务尚无可交付文件')
        manifest=status.get('result',{}).get('artifacts',{})
        if name not in manifest or Path(name).name!=name:raise HTTPException(404)
        path=root/id/'delivery'/name
        if not path.is_file() or digest(path)!=manifest[name]:raise HTTPException(409,'文件校验失败')
        return FileResponse(path,filename=name)
    return app
