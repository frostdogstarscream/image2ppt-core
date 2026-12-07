"""Keep alternate IR destinations self-contained under the compiler's path policy."""
import hashlib
from pathlib import Path
import shutil
import os
from tempfile import NamedTemporaryFile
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


def stage_card_resource(rgba, out_root):
    """Atomically persist a content-addressed card raster."""
    key = hashlib.sha256(rgba.tobytes() + str(rgba.shape).encode()).hexdigest()
    path = out_root / 'assets' / f'card-{key}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, prefix='.card-', delete=False) as handle:
            staged = Path(handle.name)
        try:
            Image.fromarray(rgba).save(staged, format='PNG')
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
    return path
