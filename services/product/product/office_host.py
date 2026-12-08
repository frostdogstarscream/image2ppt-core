"""Shared compiler discovery, process ownership and Office render dispatch."""
from contextvars import ContextVar
import ctypes
import hashlib
import io
import json
import os
import signal
import shutil
import subprocess
from threading import Thread
import time
from pathlib import Path
from uuid import uuid4
from .repo_bootstrap import bootstrap
bootstrap()
from image2ppt_vision.conversion import _final_json
render_preference = ContextVar('native_worker_render_preference', default='auto')
ROOT = Path(__file__).resolve().parents[3]

def compiler_runtime():
    override = next((os.environ[name] for name in
        ('IMAGE2PPT_NODE_EXE', 'NODE_EXE', 'VISION_NODE', 'IMAGE2PPT_NODE') if os.environ.get(name)), None)
    executable = 'node.exe' if os.name == 'nt' else 'node'
    if override:
        candidates = [Path(shutil.which(override) or override).expanduser()]
    else:
        candidates = [ROOT / '.runtime/bundle' / executable,
            Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin' / executable,
            ROOT / '.runtime/bundle/codex-primary-runtime/dependencies/node/bin' / executable]
        found = shutil.which('node')
        if found:
            candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() not in ('.cmd', '.bat', '.ps1', '.sh'):
            return ROOT, candidate.resolve()
    raise RuntimeError('invalid_node_executable' if override else 'node_executable_missing')

def resolve_render_backend(preference='auto', *, platform=None):
    if preference != 'auto':
        if preference not in ('office_com', 'libreoffice', 'preview'):
            raise ValueError('Invalid render backend')
        return preference
    if (platform or os.name) == 'nt':
        return 'office_com'
    return 'libreoffice' if shutil.which('soffice') or shutil.which('libreoffice') else 'preview'


def _terminate_process_tree(proc, *, platform=None, killpg=None):
    if (platform or os.name) == 'nt':
        try:
            subprocess.run(['taskkill', '/F', '/PID', str(proc.pid), '/T'],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            group_kill = killpg or getattr(os, 'killpg', None)
            if group_kill is not None:
                group_kill(proc.pid, getattr(signal, 'SIGKILL', 9))
        except OSError:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _attach_windows_job(process):
    """Assign the suspended process before it can launch any descendants."""
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64),
                    ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t),
                    ('max_working_set', ctypes.c_size_t), ('active_limit', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
                    ('scheduling', wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('basic', BasicLimits), ('io_counters', ctypes.c_uint64 * 6),
                    ('memory_limits_and_peaks', ctypes.c_size_t * 4)]

    kernel = ctypes.windll.kernel32
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = wintypes.HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ctypes.WinError()
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, no breakaway
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError()
        handle = wintypes.HANDLE(process._handle)
        if not kernel.AssignProcessToJobObject(job, handle):
            raise ctypes.WinError()
        # Popen closes the primary thread handle. Resume using the retained process handle.
        if ctypes.windll.ntdll.NtResumeProcess(handle) != 0:
            raise OSError('Unable to resume job-owned child process')
    except BaseException:
        kernel.CloseHandle(job)
        raise
    return job


def _terminate_windows_job(job):
    from ctypes import wintypes

    class Accounting(ctypes.Structure):
        _fields_ = [('times', ctypes.c_int64 * 4), ('page_faults', wintypes.DWORD),
                    ('total_processes', wintypes.DWORD), ('active_processes', wintypes.DWORD),
                    ('terminated_processes', wintypes.DWORD)]

    kernel = ctypes.windll.kernel32
    if not kernel.TerminateJobObject(job, 1):
        return False
    # Termination is asynchronous. Wait briefly for *all* members, including orphans.
    accounting = Accounting()
    deadline = time.monotonic() + .5
    while kernel.QueryInformationJobObject(job, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None):
        if accounting.active_processes == 0 or time.monotonic() >= deadline:
            break
        time.sleep(.01)
    return True


def run_process_tree(command, *, timeout, check=False, capture_output=False, **options):
    """Run a contained child and clean its descendants on every interrupted wait."""
    options.setdefault('start_new_session', os.name != 'nt')
    options.setdefault('creationflags', subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if os.name == 'nt':
        options['creationflags'] |= 0x00000004  # CREATE_SUSPENDED
    if capture_output:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process = subprocess.Popen(command, **options)
    deadline = time.monotonic() + timeout
    readers = []
    outputs = {}
    errors = []
    job = None

    def drain(name, stream):
        try:
            with stream:
                outputs[name] = stream.read()
        except Exception as error:
            errors.append(error)

    try:
        if os.name == 'nt' and isinstance(getattr(process, '_handle', None), int):
            job = _attach_windows_job(process)
        if capture_output:
            for name in ('stdout', 'stderr'):
                reader = Thread(target=drain, args=(name, getattr(process, name)), daemon=True)
                reader.start()
                readers.append(reader)
        wait_timeout = max(0, deadline - time.monotonic()) if capture_output else timeout
        returncode = process.wait(timeout=wait_timeout)
        for reader in readers:
            reader.join(max(0, deadline - time.monotonic()))
            if reader.is_alive():
                raise subprocess.TimeoutExpired(command, timeout)
        if errors:
            raise errors[0]
    except BaseException:
        if job is None or not _terminate_windows_job(job):
            _terminate_process_tree(process)
        raise
    finally:
        if job is not None:
            ctypes.windll.kernel32.CloseHandle(job)
        for reader in readers:
            if reader.is_alive():
                reader.join(.1)
    stdout, stderr = outputs.get('stdout'), outputs.get('stderr')
    if check and returncode:
        raise subprocess.CalledProcessError(returncode, command, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def render_pptx_slides_once(
    pptx_path: str | Path,
    ir_paths: list[str | Path],
    out_dir: str | Path,
    fallback_previews: list[Path] = (),
    *, backend_resolver=None, command_runner=None,
) -> list[Path]:
    """Render in an isolated directory, then publish only this attempt's artifacts."""
    out_root = Path(out_dir)
    stage = out_root.parent / ('.render-stage-' + uuid4().hex)
    stage.mkdir(parents=True)
    output = stage / 'output'
    try:
        backend = (backend_resolver or resolve_render_backend)(render_preference.get())
        try:
            staged_pptx = stage / Path(pptx_path).name
            shutil.copyfile(pptx_path, staged_pptx)
            input_sha256 = digest(staged_pptx)
            slide_count = pptx_slide_count(staged_pptx)
            if slide_count == 0 or slide_count != len(ir_paths):
                raise ValueError('PPTX slide count does not match the supplied IR pages')
            rendered = _render_in_stage(backend, staged_pptx, ir_paths, output, fallback_previews, command_runner)
            if len(rendered) != slide_count or not all(path.is_file() for path in rendered):
                raise ValueError('Renderer did not export every PPTX slide')
            if digest(staged_pptx) != input_sha256:
                raise ValueError('Renderer modified the staged PPTX')
            if backend != 'office_com':
                native = backend == 'libreoffice'
                write(output / 'render-receipt.json', {
                    'backend': backend if native else 'preview_fallback',
                    'status': 'PASS_LIBREOFFICE' if native else 'PREVIEW_FALLBACK',
                    'pptx_sha256': input_sha256, 'slide_count': slide_count,
                    'page_sha256s': [digest(path) for path in rendered]})
        except Exception as error:
            # Retain the failure diagnostic without publishing any partial render/receipt.
            failures = stage / 'failure'
            write(failures / 'office-error.json', {'backend': backend, 'error_type': type(error).__name__, 'error': str(error)})
            _publish_render(failures, out_root)
            raise RuntimeError(f'{backend} rendering failed') from error
        _publish_render(output, out_root)
        return [out_root / path.name for path in rendered]
    finally:
        shutil.rmtree(stage)


def verified_render_backend(pptx, ir_paths, out_root, renders, *, snapshot_hashes=None, allow_legacy=False):
    """Bind native provenance to the package and the ordered PNGs or their frozen upload hashes."""
    try:
        if len(ir_paths) != len(renders) or any(
                Path(path) != out_root / f'page-{i:02d}-before.png' or not Path(path).is_file()
                for i, path in enumerate(renders, 1)):
            return 'preview_fallback'
        hashes = snapshot_hashes if snapshot_hashes is not None else [digest(path) for path in renders]
        if len(hashes) == len(renders):
            return verified_receipt_backend(pptx, out_root, hashes, allow_legacy=allow_legacy)
    except OSError:
        pass
    return 'preview_fallback'


def verified_receipt_backend(pptx, out_root, page_sha256s, *, allow_legacy=False):
    """Verify a render receipt against the exact package and an ordered set of page digests."""
    receipt = out_root / 'render-receipt.json'
    if receipt.is_file():
        backend, status = 'libreoffice', 'PASS_LIBREOFFICE'
    else:
        receipt = out_root / 'report.json'
        backend, status = 'office_com', 'PASS_APP_AUTOMATED'
    try:
        report = json.loads(receipt.read_text('utf-8'))
        count = report.get('slide_count')
        if (report.get('status') != status or report.get('backend', 'office_com') != backend
                or type(count) is not int or count <= 0 or count != len(page_sha256s)):
            return 'preview_fallback'
        if not allow_legacy or 'page_sha256s' in report:
            if report.get('page_sha256s') != page_sha256s:
                return 'preview_fallback'
        contents = pptx if isinstance(pptx, bytes) else Path(pptx).read_bytes()
        if (report.get('pptx_sha256') == hashlib.sha256(contents).hexdigest()
                and pptx_slide_count(io.BytesIO(contents)) == count):
            return backend
    except (ValueError, OSError, AttributeError):
        pass
    return 'preview_fallback'


def _publish_render(output, out_root):
    backup = out_root.parent / ('.render-prev-' + uuid4().hex[:10])
    try:
        if out_root.exists():
            out_root.rename(backup)
        try:
            output.rename(out_root)
        except OSError:
            if backup.exists():
                backup.rename(out_root)
            raise
    except OSError as error:
        raise RuntimeError('Could not replace render output directory') from error
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _render_in_stage(backend, pptx, ir_paths, output, fallback_previews, command_runner):
    if backend == 'office_com':
        from .office_metrics import inspect
        inspect(pptx, ir_paths, output, render_only=True)
        rendered = [output / f'page-{i:02d}-before.png' for i in range(1, len(ir_paths) + 1)]
        return rendered

    output.mkdir()
    rendered = []
    if backend == 'libreoffice':
        import fitz
        executable = shutil.which('soffice') or shutil.which('libreoffice')
        if not executable:
            raise RuntimeError('LibreOffice unavailable')
        profile = (output.parent / 'profile').resolve()
        (command_runner or run_process_tree)([executable, '-env:UserInstallation=' + profile.as_uri(),
            '--headless', '--convert-to', 'pdf', '--outdir', str(output.resolve()), str(pptx.resolve())],
            check=True, timeout=180)
        pdf = output / (pptx.stem + '.pdf')
        if not pdf.is_file():
            raise RuntimeError('LibreOffice did not produce the expected PDF')
        with fitz.open(pdf) as document:
            if len(document) != len(ir_paths):
                raise ValueError('Rendered slide count mismatch')
            for index, page in enumerate(document, 1):
                destination = output / f'page-{index:02d}-before.png'
                page.get_pixmap(matrix=fitz.Matrix(2, 2)).save(destination)
                rendered.append(destination)
    elif backend == 'preview':
        for index, preview in enumerate(fallback_previews, 1):
            destination = output / f'page-{index:02d}-before.png'
            shutil.copy2(preview, destination)
            rendered.append(destination)
    else:
        raise ValueError('Invalid render backend')
    return rendered


class OfficeHost:
    compiler_runtime = staticmethod(compiler_runtime)
    terminate_process_tree = staticmethod(_terminate_process_tree)
    resolve_render_backend = staticmethod(resolve_render_backend)
    render_pptx_slides_once = staticmethod(render_pptx_slides_once)

import gc
import sys
from .model_protocol import PipelineError
from .materialize import write, digest, pptx_slide_count, verify_package
from image2ppt_vision.conversion import _compiled_artifacts
_COMPILE_RETRY_PAUSE_S = 2.5


def _release_compile_headroom() -> None:
    """Release cached OCR/SAM models and CUDA/Python buffers before invoking child compiler processes."""
    models_mod = sys.modules.get('image2ppt_vision.models')
    if models_mod is not None:
        for attr in ('ocr_engine', 'sam_model'):
            fn = getattr(models_mod, attr, None)
            clear = getattr(fn, 'cache_clear', None)
            if callable(clear):
                clear()
    gc.collect()
    torch_mod = sys.modules.get('torch')
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


def _transient_compiler_failure(error: str) -> str | None:
    if 'ETIMEDOUT' in error and 'verifyFirstPartyImport' in error and 'spawnSync' in error:
        return 'first_party_import_timeout'
    if 'AllocImageMemory' in error or 'Could not encode as png' in error:
        return 'vulkan_image_memory'
    if 'node::Realloc' in error or 'ret != nullptr' in error or (
        "validator: 'first-party-import'" in error and 'exitCode: 134' in error
    ):
        return 'node_realloc_oom'
    if 'Allocation failed' in error or 'bad allocation' in error or 'out of memory' in error.lower():
        return 'subprocess_oom'
    return None


def compile_pages(irs, output, pages):
    compiler,node=compiler_runtime()
    output.mkdir(parents=True,exist_ok=False)
    write(output/'input-irs.json',[str(Path(p).resolve()) for p in irs])
    command=[str(node),str(ROOT/'services/product/compose_objects.mjs'),str((output/'input-irs.json').resolve()),str(output.resolve())]
    _release_compile_headroom()
    for attempt in range(3):
        with (output/'compiler.stdout').open('w',encoding='utf-8') as stdout, (output/'compiler.stderr').open('w',encoding='utf-8') as stderr:
            try:
                result=run_process_tree(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,timeout=1800,
                                      creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            except subprocess.TimeoutExpired:
                raise PipelineError('compiler_timeout') from None
        if not result.returncode:break
        error=(output/'compiler.stderr').read_text(encoding='utf-8',errors='replace')
        reason=_transient_compiler_failure(error)
        if attempt>=2 or reason is None:break
        for name in ('stdout','stderr'):shutil.copyfile(output/('compiler.'+name),output/(f'compiler-attempt-{attempt}.'+name))
        write(output/f'compile-retry-{attempt}.json',{'reason':reason,'attempt':attempt,'node':str(node),
            'stderr_sha256':digest(output/f'compiler-attempt-{attempt}.stderr')})
        _release_compile_headroom()
        if _COMPILE_RETRY_PAUSE_S > 0:
            time.sleep(_COMPILE_RETRY_PAUSE_S)
    if result.returncode:
        raise PipelineError('fixed_compiler_failed')
    artifacts=_compiled_artifacts(_final_json((output/'compiler.stdout').read_bytes()),output,len(pages))
    if any((Path(ir).parent/'vector-assets.json').is_file() for ir in irs):
        from .experiment_svg import attach
        attach(artifacts['pptx'],irs)
    verify_package(artifacts['pptx'],pages)
    return artifacts


def check_local(pptx, irs, directory, *, target_ids=None, actions=('delete', 'move-scale')):
    """Inspect a portable Office packet using the current shared Office implementation."""
    from .office_metrics import inspect
    from .resource_lease import lease
    with lease('office'):
        return inspect(pptx, irs, directory, target_ids=target_ids, actions=actions)
