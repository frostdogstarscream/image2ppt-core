"""Rendered slide and Office layout provenance."""
from ...materialize import digest
from ...scorecard import read_office_text_layout
from ..emit.compiler_bridge import render_pptx_slides_once
from pathlib import Path
from ...office_host import verified_render_backend


def _render_deck_with_provenance(
    pptx_path: str | Path,
    ir_paths: list[str | Path],
    out_dir: str | Path,
    fallback_previews: list[Path] = (),
) -> tuple[list[Path], str]:
    """Identify the renderer from its receipt for this deck."""
    out_root = Path(out_dir)
    renders = render_pptx_slides_once(pptx_path, ir_paths, out_root, fallback_previews=fallback_previews)
    return renders, verified_render_backend(pptx_path, ir_paths, out_root, renders, allow_legacy=True)


def _office_text_layouts(renders, backend, pptx_path, pages, *, require_png=False):
    """Read actual line rectangles only for the rendered deck, page and coordinate system."""
    layouts = {}
    if backend != 'office_com':
        return layouts
    file_hash = digest(Path(pptx_path))
    for index, (render, page) in enumerate(zip(renders, pages), 1):
        boxes = read_office_text_layout(render, index, page['image_size'], file_hash, require_png=require_png)
        if boxes is not None:
            layouts[index] = boxes
    return layouts
