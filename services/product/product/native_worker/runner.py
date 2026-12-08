"""Page isolation, portable reuse and durable completion receipts."""
import hashlib
import io
import json
import os
import re
import threading
import time
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4
from pathlib import Path
from PIL import Image
import numpy as np
import httpx
from .bundle import digest, pack_page_bundle, unpack_page_bundle
from .key_pool_adapter import KeyPool, render_preference
from ..vlm_reservation import job_reservation_directory, vlm_reservation_scope
from ..office_host import pptx_slide_count, verified_receipt_backend, verified_render_backend
from ..native_synthesis.compiler_bridge import (
    compile_slide_irs, preview_png_sha256, render_pptx_slides_once, resolve_render_backend,
)

_ATOMIC_REPLACE_LOCK = threading.RLock()


def atomic_json(path, data):
    atomic_bytes(path, json.dumps(data, ensure_ascii=False).encode('utf-8'))


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        with _ATOMIC_REPLACE_LOCK:
            for attempt in range(6):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.01 * 2 ** attempt)
    finally:
        temporary.unlink(missing_ok=True)


def validate_spec(spec):
    if not re.fullmatch(r'[1-9][0-9]*-v[1-9][0-9]*', spec.get('jobKey', '')):
        raise ValueError('Invalid jobKey')
    if spec['jobKey'] != f"{spec['taskId']}-v{spec['versionNo']}":
        raise ValueError('Job version mismatch')
    numbers = [page['originalPage'] for page in spec['pages']]
    if not numbers or len(numbers) != len(set(numbers)) or any(type(n) is not int or n < 1 for n in numbers):
        raise ValueError('Invalid page numbers')


def _json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def _verified_result(root, spec_digest, spec_pages):
    """A completion retry may describe only the files that were successfully uploaded."""
    try:
        result = json.loads((root / 'result.json').read_text('utf-8'))
        if result['specDigest'] != spec_digest:
            return None
        pages = result['pages']
        if [p['originalPage'] for p in pages] != [p['originalPage'] for p in spec_pages]:
            return None
        included = [page for page in pages if page['finalIncluded']]
        backend = result['renderBackend']
        attestation = json.loads((root / 'delivery-attestation.json').read_text('utf-8'))
        if (attestation['specDigest'] != spec_digest or attestation['renderBackend'] != backend
                or result['outputUploaded'] is not bool(included)
                or attestation['outputUploaded'] is not result['outputUploaded']
                or attestation['includedOriginalPages'] != [p['originalPage'] for p in included]
                or attestation['pagesDigest'] != _json_digest(pages)):
            return None
        if not included:
            return result
        if any(page['outputPage'] != i or page['previewUploaded'] is not True
               for i, page in enumerate(included, 1)):
            return None
        pptx = (root / 'delivered.pptx').read_bytes()
        if digest(pptx) != attestation['pptxSha256'] or pptx_slide_count(io.BytesIO(pptx)) != len(included):
            return None
        numbers = range(1, len(included) + 1)
        hashes = [preview_png_sha256((root / 'delivered-previews' / f'page-{i:02d}.png').read_bytes()) for i in numbers]
        if hashes != attestation['pageSha256s']:
            return None
        if backend != 'preview':
            if backend not in ('office_com', 'libreoffice') or verified_receipt_backend(
                    pptx, root / 'render', hashes) != backend:
                return None
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _normalize_source_canvas(source_path, dst_path, target_w, target_h):
    with Image.open(source_path) as image:
        if image.mode in ('RGBA', 'LA', 'PA') or (image.mode == 'P' and 'transparency' in image.info):
            rgba = image.convert('RGBA')
            image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
        else:
            image = image.convert('RGB')
        width, height = image.size
        if image.size == (target_w, target_h):
            image.save(dst_path)
            return
        if abs((width / height) / (target_w / target_h) - 1) <= .03:
            image.resize((target_w, target_h), Image.Resampling.LANCZOS).save(dst_path)
            return
        pixels = np.asarray(image)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
        color = tuple(int(value) for value in np.median(border, axis=0))
        scale = min(target_w / width, target_h / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        canvas = Image.new('RGB', (target_w, target_h), color)
        canvas.paste(image.resize(size, Image.Resampling.LANCZOS),
                     ((target_w - size[0]) // 2, (target_h - size[1]) // 2))
        canvas.save(dst_path)


class Runner:
    def __init__(self, config, client=None, reconstruct=None):
        self.config = config
        self._client = client
        self._local = threading.local()
        self._run_lock = threading.RLock()
        self.lease_valid = None
        self._job = None
        self.reconstruct = reconstruct or self._reconstruct

    @property
    def client(self):
        if self._client is not None:
            return self._client
        if not hasattr(self._local, 'client'):
            self._local.client = httpx.Client(timeout=300, follow_redirects=False, trust_env=False)
        return self._local.client

    def request(self, method, url, **kwargs):
        if self.lease_valid and self._job and not self.lease_valid(self._job['jobKey'], self._job.get('leaseId')):
            raise RuntimeError('Worker lease superseded or expired')
        if url.startswith('//'):
            raise ValueError('Protocol-relative worker URL rejected')
        address = url if urlsplit(url).scheme else self.base + '/' + url.lstrip('/')
        parsed, trusted = urlsplit(address), urlsplit(self.config.backend_url)
        if parsed.scheme not in ('http', 'https') or (parsed.scheme, parsed.netloc) != (trusted.scheme, trusted.netloc):
            raise ValueError('Worker file URL must use the backend origin')
        response = self.client.request(method, address,
            headers={**kwargs.pop('headers', {}), 'Authorization': 'Bearer ' + self.config.token,
                     'X-Worker-Id': self.config.worker_id}, **kwargs)
        response.raise_for_status()
        return response

    def _reconstruct(self, source, directory, spec):
        from ..native_synthesis.pipeline import reconstruct_page_native, reconstruct_deck_native
        from ..config import Image2PPTConfig
        cfg = Image2PPTConfig.from_worker_spec(spec)
        if cfg.synthesis.run_vlm_review or resolve_render_backend(self.config.render_backend) != 'preview':
            result = reconstruct_deck_native([source], directory / 'synthesis',
                config=cfg, canonical_16_9=None, run_vlm_review=cfg.synthesis.run_vlm_review,
                use_matting=cfg.synthesis.use_matting)
            return Path(result['pages'][0]['ir'])
        result = reconstruct_page_native(source, directory, config=cfg, use_matting=cfg.synthesis.use_matting)
        return Path(result['ir_path'])

    def _batch_reconstruct(self, spec, root, pool, spec_digest):
        """Prepare only unfinished pages; failures leave the normal page isolation path intact."""
        if self.reconstruct != self._reconstruct:
            return {}
        prepared = []
        for page in sorted(spec['pages'], key=lambda item: item['originalPage']):
            if not page['regenerate']:
                continue
            directory = root / f"page-{page['originalPage']:02d}"
            directory.mkdir(exist_ok=True)
            try:
                source = directory / 'source-image'
                metadata = directory / 'source-meta.json'
                saved = json.loads(metadata.read_text('utf-8')) if metadata.is_file() else {}
                data = source.read_bytes() if source.is_file() and saved.get('sourceUrl') == page['sourceUrl'] else self.request('GET', page['sourceUrl']).content
                atomic_bytes(source, data)
                atomic_json(metadata, {'sourceUrl': page['sourceUrl']})
                checkpoint = directory / 'checkpoint-done.json'
                done = json.loads(checkpoint.read_text('utf-8')) if checkpoint.is_file() else {}
                if done.get('source_sha256') == hashlib.sha256(data).hexdigest() and done.get('specDigest') == spec_digest and (directory / 'bundle.zip').is_file():
                    try:
                        unpack_page_bundle(directory / 'bundle.zip', directory / 'restored')
                        continue
                    except (ValueError, OSError):
                        pass
                normalized = directory / 'normalized.png'
                _normalize_source_canvas(source, normalized, spec.get('canvasWidth') or 1920, spec.get('canvasHeight') or 1080)
                prepared.append((page['originalPage'], normalized))
            except Exception:
                continue
        if len(prepared) < 2:
            return {}
        from ..native_synthesis.pipeline import reconstruct_deck_native
        from ..config import Image2PPTConfig
        cfg = Image2PPTConfig.from_worker_spec(spec)
        try:
            with pool.scope():
                token = render_preference.set(self.config.render_backend)
                try:
                    result = reconstruct_deck_native([path for _, path in prepared], root / 'batch_synthesis',
                        config=cfg, canonical_16_9=None, run_vlm_review=cfg.synthesis.run_vlm_review,
                        use_matting=cfg.synthesis.use_matting)
                finally:
                    render_preference.reset(token)
            if len(result['pages']) != len(prepared):
                return {}
            return {number: Path(item['ir']) for (number, _), item in zip(prepared, result['pages'])}
        except Exception:
            return {}

    def run(self, spec):
        validate_spec(spec)
        root = self.config.work_root.resolve() / spec['jobKey']
        with self._run_lock:
            with vlm_reservation_scope(job_reservation_directory(root), legacy_root=root):
                return self._run(spec, root)

    def _reuse_page(self, page, directory):
        previous = directory / 'previous.zip'
        previous.write_bytes(self.request('GET', page['previousBundleUrl']).content)
        return unpack_page_bundle(previous, directory / 'reused')

    def _failed_page(self, error, page, directory, receipt, spec, pool):
        receipt.update(attemptStatus='FAILED',
                       failureReason=pool.redact(str(error)).replace(self.config.token, '[REDACTED]')[:500])
        if spec['versionNo'] >= 2 and page.get('hasPreviousBundle'):
            try:
                return self._reuse_page(page, directory)
            except Exception:
                pass
        return None

    def _snapshot_delivery(self, irs, root, spec_digest):
        compiled = compile_slide_irs(irs, root / ('deck-' + uuid4().hex[:12]))
        pptx_bytes = Path(compiled['pptx']).read_bytes()
        previews = compiled['previews']
        backend = resolve_render_backend(self.config.render_backend)
        if backend != 'preview':
            render_token = render_preference.set(backend)
            try:
                previews = render_pptx_slides_once(compiled['pptx'], irs, root / 'render', previews)
            finally:
                render_preference.reset(render_token)
        preview_blobs = [Path(path).read_bytes() for path in previews]
        if not (pptx_slide_count(io.BytesIO(pptx_bytes)) == len(irs) == len(preview_blobs)):
            raise RuntimeError('PPTX slide count or delivery preview count differs from the requested pages')
        preview_hashes = [preview_png_sha256(blob) for blob in preview_blobs]
        pptx_hash = digest(pptx_bytes)
        if backend == 'preview':
            if ('pptx_sha256' in compiled and pptx_hash != compiled['pptx_sha256']
                    or 'preview_sha256s' in compiled and preview_hashes != compiled['preview_sha256s']):
                raise RuntimeError('Compiler digests do not match this PPTX and its previews')
        elif verified_render_backend(pptx_bytes, irs, root / 'render', previews, snapshot_hashes=preview_hashes) != backend:
            raise RuntimeError('Native render receipt does not verify this PPTX and its previews')
        attestation = dict(specDigest=spec_digest, renderBackend=backend, pptxSha256=pptx_hash,
                           pageSha256s=preview_hashes)
        return pptx_bytes, preview_blobs, attestation

    def _run(self, spec, root):
        self._job = spec
        self.base = spec.get('backendBaseUrl', self.config.backend_url).rstrip('/')
        parsed, trusted = urlsplit(self.base), urlsplit(self.config.backend_url)
        if (parsed.scheme, parsed.netloc) != (trusted.scheme, trusted.netloc):
            raise ValueError('Untrusted backend origin')
        root.mkdir(parents=True, exist_ok=True)
        execution_spec = {k: v for k, v in spec.items() if k not in ('leaseId', 'leaseExpiresAt', 'maxAttempts')}
        execution_spec['configuredRenderBackend'] = self.config.render_backend
        spec_digest = _json_digest(execution_spec)
        spec_pages = sorted(spec['pages'], key=lambda item: item['originalPage'])
        result_path = root / 'result.json'
        if result_path.is_file():
            result = _verified_result(root, spec_digest, spec_pages)
            if result is not None:
                result['leaseId'] = spec.get('leaseId')
                self.request('POST', '/ppt/internal/worker/jobs/' + spec['jobKey'] + '/complete', json=result)
                return result
            result_path.unlink()
        pool = KeyPool(spec)
        batch_irs = self._batch_reconstruct(spec, root, pool, spec_digest)
        pages = []
        page_irs = []
        pending_bundles = {}
        processed = 0
        endpoint = '/ppt/internal/worker/jobs/' + spec['jobKey']
        for page in spec_pages:
            number = page['originalPage']
            directory = root / f'page-{number:02d}'
            directory.mkdir(exist_ok=True)
            receipt = dict(originalPage=number, regenerated=page['regenerate'], attemptStatus='REUSED',
                finalIncluded=False, outputPage=None, failureReason=None, previewUploaded=False, bundleUploaded=False)
            ir = None

            try:
                if not page['regenerate']:
                    ir = self._reuse_page(page, directory)
                else:
                    source_file = directory / 'source-image'
                    source_meta = directory / 'source-meta.json'
                    saved_source = json.loads(source_meta.read_text('utf-8')) if source_meta.is_file() else {}
                    source_bytes = source_file.read_bytes() if source_file.is_file() and saved_source.get('sourceUrl') == page['sourceUrl'] else self.request('GET', page['sourceUrl']).content
                    atomic_bytes(source_file, source_bytes)
                    atomic_json(source_meta, {'sourceUrl': page['sourceUrl']})
                    source_sha = hashlib.sha256(source_bytes).hexdigest()
                    checkpoint = directory / 'checkpoint-done.json'
                    bundle = directory / 'bundle.zip'
                    saved = json.loads(checkpoint.read_text('utf-8')) if checkpoint.exists() else {}
                    if saved.get('source_sha256') == source_sha and saved.get('specDigest') == spec_digest and bundle.is_file():
                        try:
                            ir = unpack_page_bundle(bundle, directory / 'restored')
                        except (ValueError, OSError):
                            ir = None
                    if ir is None:
                        source = directory / 'source-image'
                        atomic_bytes(source, source_bytes)
                        normalized = directory / 'normalized.png'
                        _normalize_source_canvas(source, normalized, spec.get('canvasWidth') or 1920,
                                                 spec.get('canvasHeight') or 1080)
                        ir = batch_irs.get(number)
                        if ir is None:
                            with pool.scope():
                                render_token = render_preference.set(self.config.render_backend)
                                try:
                                    ir = self.reconstruct(normalized, directory, spec)
                                finally:
                                    render_preference.reset(render_token)
                        pack_page_bundle(directory, ir, bundle)
                        ir = unpack_page_bundle(bundle, directory)
                    atomic_json(checkpoint, {'source_sha256': source_sha, 'specDigest': spec_digest, 'ir_path': str(ir)})
                    pending_bundles[number] = bundle.read_bytes()
                    receipt['attemptStatus'] = 'SUCCESS'
            except Exception as exc:
                if not page['regenerate']:
                    raise RuntimeError('Required reused page unavailable') from exc
                ir = self._failed_page(exc, page, directory, receipt, spec, pool)
            page_irs.append(ir)
            pages.append(receipt)
            processed += int(page['regenerate'])
            progress = dict(workerId=self.config.worker_id, leaseId=spec.get('leaseId'), state='PROCESSING', processed=processed,
                pageStages={str(item['originalPage']): item['attemptStatus'] for item in pages}, keyMetrics=pool.peek())
            atomic_json(root / 'progress.json', progress)
            try:
                self.request('POST', endpoint + '/progress', json=progress)
            finally:
                pool.drain()
        irs = [ir for ir in page_irs if ir is not None]
        delivery = self._snapshot_delivery(irs, root, spec_digest) if irs else None
        for index, (page, receipt) in enumerate(zip(spec_pages, pages)):
            number = page['originalPage']
            if number in pending_bundles:
                try:
                    self.request('PUT', page['uploadBundleUrl'], content=pending_bundles.pop(number),
                                 headers={'Content-Type': 'application/octet-stream'})
                    receipt['bundleUploaded'] = True
                except Exception as exc:
                    page_irs[index] = self._failed_page(exc, page, root / f'page-{number:02d}', receipt, spec, pool)
        # A failed bundle PUT can exclude a page or restore its previous version.
        final_irs = [ir for ir in page_irs if ir is not None]
        if final_irs != irs:
            delivery = self._snapshot_delivery(final_irs, root, spec_digest) if final_irs else None
        render_backend = 'preview'
        if delivery is not None:
            pptx_bytes, preview_blobs, attestation = delivery
            render_backend = attestation['renderBackend']
            output_page = 0
            for ir, receipt, page in zip(page_irs, pages, spec_pages):
                if ir is None:
                    continue
                output_page += 1
                receipt.update(finalIncluded=True, outputPage=output_page)
                self.request('PUT', page['uploadPreviewUrl'], content=preview_blobs[receipt['outputPage'] - 1],
                             headers={'Content-Type': 'image/png'})
                receipt['previewUploaded'] = True
            self.request('PUT', spec['uploadOutputUrl'], content=pptx_bytes,
                headers={'Content-Type': 'application/vnd.openxmlformats-officedocument.presentationml.presentation'})
            atomic_bytes(root / 'delivered.pptx', pptx_bytes)
            for i, blob in enumerate(preview_blobs, 1):
                atomic_bytes(root / 'delivered-previews' / f'page-{i:02d}.png', blob)
        else:
            attestation = dict(specDigest=spec_digest, renderBackend=render_backend)
        included_original_pages = [r['originalPage'] for r in pages if r['finalIncluded']]
        attestation.update(outputUploaded=delivery is not None, includedOriginalPages=included_original_pages,
                           pagesDigest=_json_digest(pages))
        atomic_json(root / 'delivery-attestation.json', attestation)
        result = dict(specDigest=spec_digest, workerId=self.config.worker_id, leaseId=spec.get('leaseId'), renderBackend=render_backend,
                      outputUploaded=delivery is not None, pages=pages, keyMetrics=pool.peek())
        atomic_json(result_path, result)
        try:
            self.request('POST', endpoint + '/complete', json=result)
        finally:
            pool.drain()
        return result
