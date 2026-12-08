"""Keep alternate IR destinations self-contained under the compiler's path policy."""
import hashlib
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import shutil
import os
from tempfile import NamedTemporaryFile
from threading import Lock
import numpy as np
from PIL import Image


def stage_ir_resources(ir: dict, out_root: Path, ir_path: Path) -> None:
    destination = ir_path.parent.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if destination == out_root.resolve():
        return

    def stage(relative):
        source = (out_root / relative).resolve(strict=True)
        raster = source.read_bytes()
        sidecar = source.with_suffix('.svg')
        svg = sidecar.read_bytes() if source.suffix.lower() != '.svg' and sidecar.is_file() else None
        payload = raster if svg is None else len(raster).to_bytes(8, 'big') + raster + svg
        data_hash = hashlib.sha256(payload).hexdigest()
        target = destination / 'resources' / (data_hash + source.suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise ValueError(f'Conflicting staged resource: {target.name}')
        else:
            shutil.copyfile(source, target)
        if svg is not None:
            target.with_suffix('.svg').write_bytes(svg)
        return target.relative_to(destination).as_posix()

    # SlideIR images, including group members and backgrounds, reference this asset table.
    ir['source_image'] = stage(ir['source_image'])
    for asset in ir['assets']:
        asset['path'] = stage(asset['path'])


_card_cache = OrderedDict()
_card_cache_lock = Lock()
_CARD_CACHE_SIZE = 16


def encode_card_resource(rgba):
    pixels = np.ascontiguousarray(rgba)
    key = (pixels.shape, pixels.dtype.str, hashlib.blake2b(pixels).digest())
    with _card_cache_lock:
        if key in _card_cache:
            _card_cache.move_to_end(key)
            return _card_cache[key]
    # Keep the original filename and PNG bytes used by existing SlideIR documents.
    filename_hash = hashlib.sha256(pixels)
    filename_hash.update(str(pixels.shape).encode())
    with BytesIO() as stream:
        Image.fromarray(pixels).save(stream, format='PNG')
        resource = (f'assets/card-{filename_hash.hexdigest()}.png', stream.getvalue())
    with _card_cache_lock:
        _card_cache[key] = resource
        if len(_card_cache) > _CARD_CACHE_SIZE:
            _card_cache.popitem(last=False)
    return resource


def stage_card_bytes(path, payload, expected_sha):
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.card-', delete=False) as handle:
        staged = Path(handle.name)
    try:
        staged.write_bytes(payload)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def stage_card_resources(ir, measured, out_root):
    for asset in ir['assets']:
        ident = asset['id']
        if not ident.startswith('ast-card-'):
            continue
        record = measured.get('decorations', {}).get(ident[len('ast-card-'):], {})
        rgba = record.get('card_rgba')
        if rgba is None:
            continue
        relative, payload = encode_card_resource(rgba)
        if relative != asset['path']:
            continue
        stage_card_bytes(out_root / relative, payload, asset['sha256'])
