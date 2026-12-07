"""Keep alternate IR destinations self-contained under the compiler's path policy."""
import hashlib
from pathlib import Path
import shutil


def stage_ir_resources(ir: dict, out_root: Path, ir_path: Path) -> None:
    destination = ir_path.parent.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if destination == out_root.resolve():
        return

    def stage(relative):
        source = (out_root / relative).resolve(strict=True)
        data_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        target = destination / 'resources' / (data_hash + source.suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise ValueError(f'Conflicting staged resource: {target.name}')
        else:
            shutil.copyfile(source, target)
        return target.relative_to(destination).as_posix()

    # SlideIR images, including group members and backgrounds, reference this asset table.
    ir['source_image'] = stage(ir['source_image'])
    for asset in ir['assets']:
        asset['path'] = stage(asset['path'])
