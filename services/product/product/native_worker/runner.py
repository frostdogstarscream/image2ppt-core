"""Page isolation, portable reuse and durable completion receipts."""
import hashlib
import json
import os
import re
from urllib.parse import urlsplit
from uuid import uuid4
from pathlib import Path
from PIL import Image
import httpx
from .bundle import pack_page_bundle, unpack_page_bundle
from .key_pool_adapter import KeyPool, render_preference
from ..native_synthesis.compiler_bridge import compile_slide_irs, render_pptx_slides_once


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def validate_spec(spec):
    if not re.fullmatch(r'[1-9][0-9]*-v[1-9][0-9]*', spec.get('jobKey', '')):
        raise ValueError('Invalid jobKey')
    if spec['jobKey'] != f"{spec['taskId']}-v{spec['versionNo']}":
        raise ValueError('Job version mismatch')
    numbers = [page['originalPage'] for page in spec['pages']]
    if not numbers or len(numbers) != len(set(numbers)) or any(type(n) is not int or n < 1 for n in numbers):
        raise ValueError('Invalid page numbers')


class Runner:
    def __init__(self, config, client=None, reconstruct=None):
        self.config = config
        self.client = client or httpx.Client(timeout=300, follow_redirects=False)
        self.reconstruct = reconstruct or self._reconstruct

    def request(self, method, url, **kwargs):
        address = url if urlsplit(url).scheme else self.base + '/' + url.lstrip('/')
        if urlsplit(address).netloc != urlsplit(self.base).netloc:
            raise ValueError('Worker file URL must use the backend origin')
        response = self.client.request(method, address,
            headers={**kwargs.pop('headers', {}), 'Authorization': 'Bearer ' + self.config.token,
                     'X-Worker-Id': self.config.worker_id}, **kwargs)
        response.raise_for_status()
        return response

    def _reconstruct(self, source, directory, spec):
        from ..native_synthesis.pipeline import reconstruct_page_native, reconstruct_deck_native
        model = spec.get('modelConfig', {})
        if model.get('runVlmReview', False) or self.config.render_backend == 'office_com':
            result = reconstruct_deck_native([source], directory / 'synthesis',
                canonical_16_9=None, run_vlm_review=model.get('runVlmReview', False),
                use_matting=model.get('useMatting', True))
            return Path(result['pages'][0]['ir'])
        result = reconstruct_page_native(source, directory, use_matting=model.get('useMatting', True))
        return Path(result['ir_path'])

    def run(self, spec):
        validate_spec(spec)
        self.base = spec.get('backendBaseUrl', self.config.backend_url).rstrip('/')
        root = self.config.work_root.resolve() / spec['jobKey']
        root.mkdir(parents=True, exist_ok=True)
        if (root / 'result.json').is_file():
            result = json.loads((root / 'result.json').read_text('utf-8'))
            self.request('POST', '/ppt/internal/worker/jobs/' + spec['jobKey'] + '/complete', json=result)
            return result
        pool = KeyPool(spec)
        pages = []
        irs = []
        processed = 0
        endpoint = '/ppt/internal/worker/jobs/' + spec['jobKey']
        for page in sorted(spec['pages'], key=lambda item: item['originalPage']):
            number = page['originalPage']
            directory = root / f'page-{number:02d}'
            directory.mkdir(exist_ok=True)
            receipt = dict(originalPage=number, regenerated=page['regenerate'], attemptStatus='REUSED',
                finalIncluded=False, outputPage=None, failureReason=None, previewUploaded=False, bundleUploaded=False)
            ir = None

            def reuse():
                previous = directory / 'previous.zip'
                previous.write_bytes(self.request('GET', page['previousBundleUrl']).content)
                return unpack_page_bundle(previous, directory / 'reused')

            try:
                if not page['regenerate']:
                    ir = reuse()
                else:
                    source_file = directory / 'source-image'
                    source_bytes = source_file.read_bytes() if source_file.is_file() else self.request('GET', page['sourceUrl']).content
                    source_sha = hashlib.sha256(source_bytes).hexdigest()
                    checkpoint = directory / 'checkpoint-done.json'
                    bundle = directory / 'bundle.zip'
                    saved = json.loads(checkpoint.read_text('utf-8')) if checkpoint.exists() else {}
                    if saved.get('source_sha256') == source_sha and bundle.is_file():
                        try:
                            ir = unpack_page_bundle(bundle, directory / 'restored')
                        except (ValueError, OSError):
                            ir = None
                    if ir is None:
                        source = directory / 'source-image'
                        source.write_bytes(source_bytes)
                        normalized = directory / 'normalized.png'
                        with Image.open(source) as image:
                            image.convert('RGB').resize((spec.get('canvasWidth') or 1920,
                                spec.get('canvasHeight') or 1080)).save(normalized)
                        with pool.scope():
                            render_token = render_preference.set(self.config.render_backend)
                            try:
                                ir = self.reconstruct(normalized, directory, spec)
                            finally:
                                render_preference.reset(render_token)
                        pack_page_bundle(directory, ir, bundle)
                        ir = unpack_page_bundle(bundle, directory)
                    self.request('PUT', page['uploadBundleUrl'], content=bundle.read_bytes(),
                                 headers={'Content-Type': 'application/octet-stream'})
                    receipt.update(attemptStatus='SUCCESS', bundleUploaded=True)
                    atomic_json(checkpoint, {'source_sha256': source_sha, 'ir_path': str(ir)})
            except Exception as exc:
                ir = None
                receipt.update(attemptStatus='FAILED' if page['regenerate'] else 'REUSED',
                    failureReason=pool.redact(str(exc)).replace(self.config.token, '[REDACTED]')[:500])
                if page['regenerate'] and spec['versionNo'] >= 2 and page.get('hasPreviousBundle'):
                    try:
                        ir = reuse()
                    except Exception:
                        pass
            if ir is not None:
                irs.append(ir)
                receipt.update(finalIncluded=True, outputPage=len(irs))
            pages.append(receipt)
            processed += int(page['regenerate'])
            progress = dict(workerId=self.config.worker_id, state='PROCESSING', processed=processed,
                pageStages={str(item['originalPage']): item['attemptStatus'] for item in pages}, keyMetrics=pool.drain())
            atomic_json(root / 'progress.json', progress)
            self.request('POST', endpoint + '/progress', json=progress)
        output_uploaded = False
        render_backend = 'preview'
        if irs:
            compiled = compile_slide_irs(irs, root / ('deck-' + uuid4().hex[:12]))
            previews = compiled['previews']
            if self.config.render_backend != 'preview' and os.name == 'nt':
                previews = render_pptx_slides_once(compiled['pptx'], irs, root / 'render', previews)
                if not (root / 'render' / 'office-error.json').exists():
                    render_backend = 'office_com'
            for receipt in pages:
                if receipt['finalIncluded'] and receipt['outputPage'] <= len(previews):
                    page = next(item for item in spec['pages'] if item['originalPage'] == receipt['originalPage'])
                    self.request('PUT', page['uploadPreviewUrl'], content=Path(previews[receipt['outputPage'] - 1]).read_bytes(),
                                 headers={'Content-Type': 'image/png'})
                    receipt['previewUploaded'] = True
            self.request('PUT', spec['uploadOutputUrl'], content=Path(compiled['pptx']).read_bytes(),
                headers={'Content-Type': 'application/vnd.openxmlformats-officedocument.presentationml.presentation'})
            output_uploaded = True
        result = dict(workerId=self.config.worker_id, renderBackend=render_backend,
                      outputUploaded=output_uploaded, pages=pages, keyMetrics=pool.drain())
        atomic_json(root / 'result.json', result)
        self.request('POST', endpoint + '/complete', json=result)
        return result
