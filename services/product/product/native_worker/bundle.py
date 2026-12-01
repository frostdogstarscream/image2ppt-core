"""Portable, digest-checked SlideIR bundles with bounded safe extraction."""
import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _rewrite_paths(ir, replace):
    if ir.get('source_image'):
        ir['source_image'] = replace(ir['source_image'])
    for asset in ir.get('assets', []):
        asset['path'] = replace(asset['path'])
    return ir


def pack_page_bundle(page_work_dir: Path, ir_path: Path, out_zip: Path):
    ir_path = Path(ir_path).resolve()
    files = {}

    def pack(value):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = ir_path.parent / candidate
        try:
            exists = candidate.is_file()
        except OSError:
            exists = False
        if not exists:
            raise ValueError('Missing local bundle asset')
        data = candidate.read_bytes()
        name = 'assets/' + digest(data) + candidate.suffix.lower()
        files[name] = data
        return name

    ir = _rewrite_paths(json.loads(ir_path.read_text('utf-8')), pack)
    files['slideir.json'] = json.dumps(ir, ensure_ascii=False).encode('utf-8')
    manifest = {name: digest(data) for name, data in files.items()}
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_zip.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr('bundle-manifest.json', json.dumps(manifest))
    temporary.replace(out_zip)


def unpack_page_bundle(bundle_zip: Path, target_page_dir: Path) -> Path:
    target = Path(target_page_dir).resolve()
    with zipfile.ZipFile(bundle_zip) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate bundle member')
        if sum(info.file_size for info in archive.infolist()) > 512 * 1024 * 1024:
            raise ValueError('Bundle too large')
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
                raise ValueError('Unsafe bundle path')
            if name not in ('slideir.json', 'bundle-manifest.json') and not re.fullmatch(r'assets/[a-f0-9]{64}\.[a-z0-9]+', name):
                raise ValueError('Unexpected bundle member')
        manifest = json.loads(archive.read('bundle-manifest.json'))
        if set(manifest) != set(names) - {'bundle-manifest.json'}:
            raise ValueError('Manifest member mismatch')
        files = {name: archive.read(name) for name in manifest}
        if any(digest(data) != manifest[name] for name, data in files.items()):
            raise ValueError('Bundle digest mismatch')
    ir = json.loads(files['slideir.json'])

    def restore(value):
        if value.startswith('assets/'):
            if value not in files:
                raise ValueError('Missing bundled asset')
            # The fixed compiler requires paths relative to the restored IR.
            return value
        raise ValueError('Asset reference outside bundle')

    ir = _rewrite_paths(ir, restore)
    for name, data in files.items():
        destination = target / name
        if not destination.resolve().is_relative_to(target):
            raise ValueError('Unsafe destination')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    result = target / 'slideir.json'
    result.write_text(json.dumps(ir, ensure_ascii=False), encoding='utf-8')
    return result
