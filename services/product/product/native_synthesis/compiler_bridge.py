"""Bridge to compose SlideIRs via the fixed compiler and run 1-shot whole-slide Office render."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from ..pipeline import ROOT, _final_json, compiler_runtime


def compile_slide_irs(ir_paths: list[str | Path], output_dir: str | Path) -> dict:
    """Compile SlideIR 0.1 files into a verified multi-slide PPTX via compose_objects.mjs."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    _, node = compiler_runtime()
    resolved_irs = [str(Path(p).resolve()) for p in ir_paths]

    use_scratch = not out_root.is_relative_to(ROOT)
    compile_dir = (ROOT / 'outputs/oc' / f'ns-{uuid4().hex[:10]}') if use_scratch else (out_root / 'build')
    compile_dir.mkdir(parents=True, exist_ok=True)

    try:
        manifest_file = compile_dir / 'input-irs.json'
        manifest_file.write_text(json.dumps(resolved_irs, indent=2), encoding='utf-8')
        cmd = [str(node), str(ROOT / 'services/product/compose_objects.mjs'), str(manifest_file), str(compile_dir)]
        with (compile_dir / 'compiler.stdout').open('w', encoding='utf-8') as out_f, (compile_dir / 'compiler.stderr').open('w', encoding='utf-8') as err_f:
            res = subprocess.run(
                cmd,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                timeout=1800,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
        if res.returncode != 0:
            err_txt = (compile_dir / 'compiler.stderr').read_text('utf-8', errors='replace')
            raise RuntimeError(f'compose_objects failed ({res.returncode}): {err_txt[-1200:]}')

        payload = _final_json((compile_dir / 'compiler.stdout').read_bytes())
        pptx_src = Path(payload['pptx'])
        preview_dir = Path(payload['preview']) if payload.get('preview') else None
        previews_src = sorted(preview_dir.glob('page-*.png')) if preview_dir and preview_dir.is_dir() else []

        pptx_dst = out_root / 'result.pptx'
        shutil.copy2(pptx_src, pptx_dst)
        previews_dst: list[Path] = []
        for idx, pp in enumerate(previews_src, 1):
            if pp.is_file():
                dst_p = out_root / f'preview-{idx:02d}.png'
                shutil.copy2(pp, dst_p)
                previews_dst.append(dst_p)
        return {
            'pptx': pptx_dst,
            'previews': previews_dst,
            'compile_info': payload,
        }
    finally:
        if use_scratch:
            shutil.rmtree(compile_dir, ignore_errors=True)


def render_pptx_slides_once(
    pptx_path: str | Path,
    ir_paths: list[str | Path],
    out_dir: str | Path,
    fallback_previews: list[Path] = (),
) -> list[Path]:
    """Export 1 whole-slide PNG per slide via Office COM if available, else fallback preview PNGs."""
    out_root = Path(out_dir)
    if out_root.exists():
        shutil.rmtree(out_root, ignore_errors=True)
    try:
        from ..native_worker.key_pool_adapter import render_preference
        if render_preference.get() == 'preview' or os.name != 'nt':
            raise RuntimeError('Compiler preview rendering selected')
        from ..parallel_office import inspect
        inspect(pptx_path, ir_paths, out_root, render_only=True)
        rendered = [out_root / f'page-{i:02d}-before.png' for i in range(1, len(ir_paths) + 1)]
        if all(p.is_file() for p in rendered):
            return rendered
    except Exception as error:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / 'office-error.json').write_text(json.dumps({
            'backend': 'preview_fallback', 'error_type': type(error).__name__, 'error': str(error),
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    out_root.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for i, fp in enumerate(fallback_previews, 1):
        dst = out_root / f'page-{i:02d}-before.png'
        shutil.copy2(fp, dst)
        out.append(dst)
    return out
