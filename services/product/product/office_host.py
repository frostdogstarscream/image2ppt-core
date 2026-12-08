"""Shared compiler discovery, process ownership and Office render dispatch."""
from contextvars import ContextVar
import os
import json
import signal
import shutil
import subprocess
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


def run_process_tree(command, *, timeout, check=False, capture_output=False, **options):
    """Run a contained child and clean its descendants on every interrupted wait."""
    options.setdefault('start_new_session', os.name != 'nt')
    options.setdefault('creationflags', subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if capture_output:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process = subprocess.Popen(command, **options)
    stdout = stderr = None
    try:
        if capture_output:
            stdout, stderr = process.communicate(timeout=timeout)
            returncode = process.returncode
        else:
            returncode = process.wait(timeout=timeout)
    except BaseException:
        _terminate_process_tree(process)
        if capture_output:
            process.stdout.close()
            process.stderr.close()
        raise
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
    """Export each slide through the selected renderer; surface native-render failures."""
    out_root = Path(out_dir)
    backend = 'preview'
    if out_root.exists():
        shutil.rmtree(out_root, ignore_errors=True)
    try:
        backend = (backend_resolver or resolve_render_backend)(render_preference.get())
        if backend == 'libreoffice':
            import fitz
            executable = shutil.which('soffice') or shutil.which('libreoffice')
            if not executable:
                raise RuntimeError('LibreOffice unavailable')
            out_root.mkdir(parents=True, exist_ok=True)
            profile = (out_root / ('profile-' + uuid4().hex)).resolve()
            try:
                (command_runner or run_process_tree)([executable, '-env:UserInstallation=' + profile.as_uri(), '--headless',
                                '--convert-to', 'pdf', '--outdir', str(out_root.resolve()),
                                str(Path(pptx_path).resolve())], check=True, timeout=180)
                rendered = []
                with fitz.open(out_root / (Path(pptx_path).stem + '.pdf')) as document:
                    if len(document) != len(ir_paths):
                        raise ValueError('Rendered slide count mismatch')
                    for index, page in enumerate(document, 1):
                        destination = out_root / f'page-{index:02d}-before.png'
                        page.get_pixmap(matrix=fitz.Matrix(2, 2)).save(destination)
                        rendered.append(destination)
            finally:
                shutil.rmtree(profile, ignore_errors=True)
            write(out_root / 'render-receipt.json', {
                'backend': backend, 'status': 'PASS_LIBREOFFICE',
                'pptx_sha256': digest(Path(pptx_path)), 'slide_count': len(rendered),
            })
            return rendered
        if backend == 'preview':
            raise RuntimeError('Compiler preview rendering selected')
        from .office_metrics import inspect
        inspect(pptx_path, ir_paths, out_root, render_only=True)
        rendered = [out_root / f'page-{i:02d}-before.png' for i in range(1, len(ir_paths) + 1)]
        if all(p.is_file() for p in rendered):
            return rendered
        raise RuntimeError('Office did not export every slide')
    except Exception as error:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / 'office-error.json').write_text(json.dumps({
            'backend': 'preview_fallback', 'error_type': type(error).__name__, 'error': str(error),
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        if backend != 'preview':
            raise RuntimeError(f'{backend} rendering failed') from error
    out_root.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for i, fp in enumerate(fallback_previews, 1):
        dst = out_root / f'page-{i:02d}-before.png'
        shutil.copy2(fp, dst)
        out.append(dst)
    return out


class OfficeHost:
    compiler_runtime = staticmethod(compiler_runtime)
    terminate_process_tree = staticmethod(_terminate_process_tree)
    resolve_render_backend = staticmethod(resolve_render_backend)
    render_pptx_slides_once = staticmethod(render_pptx_slides_once)

import gc
import sys
import time
from .model_protocol import PipelineError
from .materialize import write, digest, verify_package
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
