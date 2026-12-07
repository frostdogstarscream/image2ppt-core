"""Bridge to compose SlideIRs via the fixed compiler and run 1-shot whole-slide Office render."""
from __future__ import annotations

import json
import math
import signal
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from ...pipeline import ROOT, _final_json, compiler_runtime


def resolve_render_backend(preference='auto'):
    if preference != 'auto':
        if preference not in ('office_com', 'libreoffice', 'preview'):
            raise ValueError('Invalid render backend')
        return preference
    if os.name == 'nt':
        return 'office_com'
    return 'libreoffice' if shutil.which('soffice') or shutil.which('libreoffice') else 'preview'


def _terminate_process_tree(proc):
    if os.name == 'nt':
        try:
            subprocess.run(['taskkill', '/F', '/PID', str(proc.pid), '/T'],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _run_compose_once(cmd, compile_dir, compile_timeout):
    with (compile_dir / 'compiler.stdout').open('w', encoding='utf-8') as out_f, (compile_dir / 'compiler.stderr').open('w', encoding='utf-8') as err_f:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out_f,
                                stderr=err_f, start_new_session=os.name != 'nt', creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            returncode = proc.wait(timeout=compile_timeout)
        except BaseException:
            _terminate_process_tree(proc)
            raise
    if returncode != 0:
        err_txt = (compile_dir / 'compiler.stderr').read_text('utf-8', errors='replace')
        raise RuntimeError(f'compose_objects failed ({returncode}): {err_txt[-1200:]}')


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
                ir = json.loads(Path(original).read_text('utf-8-sig'))
                if any('is_svg_vector' in asset for asset in ir.get('assets', [])):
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
            previews_src = sorted(preview_dir.glob('page-*.png')) if preview_dir and preview_dir.is_dir() else []

            pptx_dst = out_root / 'result.pptx'
            shutil.copy2(pptx_src, pptx_dst)
            attach_svg_blips_to_pptx(pptx_dst, resolved_irs)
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
        except subprocess.TimeoutExpired as error:
            last_timeout = error
        finally:
            if use_scratch:
                shutil.rmtree(compile_dir, ignore_errors=True)
    raise RuntimeError(f'compose_objects timed out after {compile_timeout:g}s ({max_attempts} attempts)') from last_timeout


def render_pptx_slides_once(
    pptx_path: str | Path,
    ir_paths: list[str | Path],
    out_dir: str | Path,
    fallback_previews: list[Path] = (),
) -> list[Path]:
    """Export each slide through the selected renderer; surface native-render failures."""
    out_root = Path(out_dir)
    backend = 'preview'
    if out_root.exists():
        shutil.rmtree(out_root, ignore_errors=True)
    try:
        from ...native_worker.key_pool_adapter import render_preference
        backend = resolve_render_backend(render_preference.get())
        if backend == 'libreoffice':
            import fitz
            executable = shutil.which('soffice') or shutil.which('libreoffice')
            if not executable:
                raise RuntimeError('LibreOffice unavailable')
            out_root.mkdir(parents=True, exist_ok=True)
            profile = (out_root / ('profile-' + uuid4().hex)).resolve()
            try:
                subprocess.run([executable, '-env:UserInstallation=' + profile.as_uri(), '--headless',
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
            return rendered
        if backend == 'preview':
            raise RuntimeError('Compiler preview rendering selected')
        from ...parallel_office import inspect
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


def attach_svg_blips_to_pptx(pptx_path: Path, ir_paths: list[str | Path]) -> int:
    """Attach Office SVG extensions without replacing the PNG fallback."""
    import xml.etree.ElementTree as ET
    import zipfile
    namespaces = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main', 'a': 'http://schemas.openxmlformats.org/drawingml/2006/main', 'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships', 'asvg': 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'}
    for prefix, uri in namespaces.items():
        ET.register_namespace(prefix, uri)
    q = lambda prefix, name: '{' + namespaces[prefix] + '}' + name
    with zipfile.ZipFile(pptx_path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    count = 0
    for index, ir_path in enumerate(ir_paths, 1):
        ir_path = Path(ir_path)
        ir = json.loads(ir_path.read_text('utf-8-sig'))
        disabled_vectors = {asset['id'] for asset in ir.get('assets', []) if asset.get('is_svg_vector') is False}
        assets = {asset['id']: ir_path.parent / asset['path'] for asset in ir.get('assets', [])}
        slide_name = f'ppt/slides/slide{index}.xml'
        rel_name = f'ppt/slides/_rels/slide{index}.xml.rels'
        slide = ET.fromstring(entries[slide_name]); rels = ET.fromstring(entries[rel_name])
        def nodes(items):
            for item in items:
                yield item
                yield from nodes(item.get('children', []))
        for node in nodes(ir.get('nodes', [])):
            if node.get('type') != 'image': continue
            asset_id = node.get('asset_id', node.get('asset'))
            if asset_id in disabled_vectors: continue
            png = assets.get(asset_id)
            if png is None or not png.with_suffix('.svg').exists(): continue
            vector = png.with_suffix('.svg').read_bytes()
            try:
                if ET.fromstring(vector).tag.split('}')[-1] != 'svg': continue
            except ET.ParseError: continue
            for pic in slide.findall('.//p:pic', namespaces):
                properties = pic.find('p:nvPicPr/p:cNvPr', namespaces)
                if properties is None or properties.get('name') != node['id']: continue
                blip = pic.find('p:blipFill/a:blip', namespaces)
                if blip is None or blip.find('.//asvg:svgBlip', namespaces) is not None: continue
                import re
                safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', str(asset_id))
                media_name = f'svg_s{index}_{safe_id}.svg'
                rid = 'rIdSvg' + uuid4().hex
                ET.SubElement(rels, '{http://schemas.openxmlformats.org/package/2006/relationships}Relationship', {'Id': rid, 'Type': namespaces['r'] + '/image', 'Target': '../media/' + media_name})
                ext_list = blip.find('a:extLst', namespaces)
                if ext_list is None: ext_list = ET.SubElement(blip, q('a','extLst'))
                ext = ET.SubElement(ext_list,q('a','ext'), {'uri':'{96DAC541-7B7A-43D3-8B79-37D633B846F1}'})
                ET.SubElement(ext,q('asvg','svgBlip'),{q('r','embed'):rid})
                entries['ppt/media/' + media_name] = vector; count += 1
        entries[slide_name] = ET.tostring(slide,encoding='utf-8',xml_declaration=True)
        entries[rel_name] = _default_xml(rels)
    if not count: return 0
    content = ET.fromstring(entries['[Content_Types].xml'])
    if not any(e.get('Extension') == 'svg' for e in content):
        ET.SubElement(content,'{http://schemas.openxmlformats.org/package/2006/content-types}Default',{'Extension':'svg','ContentType':'image/svg+xml'})
    entries['[Content_Types].xml'] = _default_xml(content)
    for name, data in entries.items():
        if name.endswith(('.xml', '.rels', '.svg')):
            ET.fromstring(data)
        if name.endswith('.xml.rels') and name.startswith('ppt/slides/'):
            for relationship in ET.fromstring(data):
                if relationship.get('Id', '').startswith('rIdSvg'):
                    target = relationship.get('Target', '')
                    if not target.startswith('../media/') or 'ppt/' + target[3:] not in entries:
                        raise ValueError('Missing SVG relationship target')
    if not any(item.get('Extension') == 'svg' and item.get('ContentType') == 'image/svg+xml' for item in content):
        raise ValueError('Missing SVG content type')
    temporary = pptx_path.with_suffix('.' + uuid4().hex + '.tmp')
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,data in entries.items(): archive.writestr(name,data)
        os.replace(temporary,pptx_path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def _default_xml(root):
    """Serialize package XML without changing ElementTree's global namespace registry."""
    from copy import deepcopy
    import xml.etree.ElementTree as ET
    namespace = root.tag.split('}')[0][1:]
    clean = deepcopy(root)
    for element in clean.iter():
        if element.tag.startswith('{' + namespace + '}'):
            element.tag = element.tag.split('}', 1)[1]
    clean.set('xmlns', namespace)
    return ET.tostring(clean, encoding='utf-8', xml_declaration=True)
