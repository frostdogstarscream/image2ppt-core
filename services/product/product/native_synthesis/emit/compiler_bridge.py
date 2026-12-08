"""Bridge to compose SlideIRs via the fixed compiler and run 1-shot whole-slide Office render."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import signal
import os
from pathlib import Path
import shutil
import struct
import subprocess
from uuid import uuid4

from PIL import Image

from ...materialize import digest
from ...office_host import ROOT, _final_json, compiler_runtime


from ... import office_host
from ...office_host import _terminate_process_tree as _host_terminate_process_tree

def resolve_render_backend(*args, **kwargs):
    kwargs.setdefault('platform', os.name)
    return office_host.resolve_render_backend(*args, **kwargs)


def _run_compose_once(cmd, compile_dir, compile_timeout):
    with (compile_dir / 'compiler.stdout').open('w', encoding='utf-8') as out_f, (compile_dir / 'compiler.stderr').open('w', encoding='utf-8') as err_f:
        result = office_host.run_process_tree(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                             stdout=out_f, stderr=err_f, timeout=compile_timeout)
        returncode = result.returncode
    if returncode != 0:
        err_txt = (compile_dir / 'compiler.stderr').read_text('utf-8', errors='replace')
        raise RuntimeError(f'compose_objects failed ({returncode}): {err_txt[-1200:]}')


def preview_png_sha256(blob: bytes) -> str:
    """Hash the exact PNG after checking its chunks and decoding its pixels."""
    try:
        with Image.open(io.BytesIO(blob), formats=('PNG',)) as image:
            image.verify()
        # Pillow's verify() stops before reading the final IEND checksum.
        if not blob.endswith(b'\x00\x00\x00\x00IEND\xaeB\x60\x82'):
            raise ValueError('Incomplete PNG end chunk')
        with Image.open(io.BytesIO(blob), formats=('PNG',)) as image:
            image.load()
    except (OSError, SyntaxError, ValueError, EOFError, struct.error, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid delivery preview PNG') from exc
    return hashlib.sha256(blob).hexdigest()


def compile_slide_irs(ir_paths: list[str | Path], output_dir: str | Path, *,
                      timeout_s: int | float | None = None, max_attempts: int = 2) -> dict:
    """Compile SlideIR 0.1 files into a verified multi-slide PPTX via compose_objects.mjs."""
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError('max_attempts must be at least 1')
    if timeout_s is not None and (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                                  or not math.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError('timeout_s must be positive')
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    _, node = compiler_runtime()
    resolved_irs = [str(Path(p).resolve()) for p in ir_paths]
    from .ir_normalize import normalize_presentation_fonts
    original_slides = [json.loads(Path(p).read_text('utf-8-sig')) for p in resolved_irs]
    normalized_slides = normalize_presentation_fonts(original_slides)

    compile_timeout = timeout_s if timeout_s is not None else max(180, 90 * max(1, len(resolved_irs)))
    last_timeout = None
    use_scratch = not out_root.is_relative_to(ROOT)
    for attempt in range(max_attempts):
        compile_dir = (ROOT / 'outputs/oc' / f'ns-{uuid4().hex[:10]}') if use_scratch else (out_root / 'build')
        if not use_scratch and compile_dir.exists():
            shutil.rmtree(compile_dir)
        compile_dir.mkdir(parents=True, exist_ok=True)

        try:
            compiler_irs = []
            for index, original in enumerate(resolved_irs):
                ir = copy.deepcopy(normalized_slides[index])
                if ir != original_slides[index] or any('is_svg_vector' in asset for asset in ir.get('assets', [])):
                    # Product transport metadata is not part of the fixed SlideIR schema.
                    normalized_dir = compile_dir / f'normalized-{index}'
                    normalized_dir.mkdir()
                    for asset_index, asset in enumerate(ir.get('assets', [])):
                        asset.pop('is_svg_vector', None)
                        asset_source = Path(original).parent / asset['path']
                        asset['path'] = f'asset-{asset_index}{asset_source.suffix}'
                        shutil.copy2(asset_source, normalized_dir / asset['path'])
                    if ir.get('source_image'):
                        source = Path(original).parent / ir['source_image']
                        ir['source_image'] = 'source' + source.suffix
                        shutil.copy2(source, normalized_dir / ir['source_image'])
                    normalized = normalized_dir / 'slideir.json'
                    normalized.write_text(json.dumps(ir), encoding='utf-8')
                    compiler_irs.append(str(normalized))
                else:
                    compiler_irs.append(original)
            manifest_file = compile_dir / 'input-irs.json'
            manifest_file.write_text(json.dumps(compiler_irs, indent=2), encoding='utf-8')
            cmd = [str(node), str(ROOT / 'services/product/compose_objects.mjs'), str(manifest_file), str(compile_dir)]
            _run_compose_once(cmd, compile_dir, compile_timeout)

            payload = _final_json((compile_dir / 'compiler.stdout').read_bytes())
            pptx_src = Path(payload['pptx'])
            preview_dir = Path(payload['preview']) if payload.get('preview') else None
            previews_src = (sorted(preview_dir.glob('page-*.png'), key=lambda p: int(p.stem.removeprefix('page-')))
                            if preview_dir and preview_dir.is_dir() else [])
            previews_dst: list[Path] = []
            preview_sha256s = []
            for idx, preview in enumerate(previews_src, 1):
                blob = preview.read_bytes()
                preview_sha256s.append(preview_png_sha256(blob))
                destination = out_root / f'preview-{idx:02d}.png'
                destination.write_bytes(blob)
                previews_dst.append(destination)

            pptx_dst = out_root / 'result.pptx'
            shutil.copy2(pptx_src, pptx_dst)
            attach_svg_blips_to_pptx(pptx_dst, resolved_irs)
            return {
                'pptx': pptx_dst,
                'previews': previews_dst,
                'compile_info': payload,
                'pptx_sha256': digest(pptx_dst),
                'preview_sha256s': preview_sha256s,
            }
        except subprocess.TimeoutExpired as error:
            last_timeout = error
        finally:
            if use_scratch:
                shutil.rmtree(compile_dir, ignore_errors=True)
    raise RuntimeError(f'compose_objects timed out after {compile_timeout:g}s ({max_attempts} attempts)') from last_timeout


from ...svg_ooxml import attach_svg_blips_to_pptx, _default_xml

from ...office_host import render_pptx_slides_once as _host_render_pptx_slides_once


def render_pptx_slides_once(pptx_path, ir_paths, out_dir, fallback_previews=()):
    return _host_render_pptx_slides_once(pptx_path, ir_paths, out_dir, fallback_previews,
                                       backend_resolver=resolve_render_backend)

def _terminate_process_tree(proc):
    return _host_terminate_process_tree(proc, platform=os.name, killpg=getattr(os, "killpg", None))
