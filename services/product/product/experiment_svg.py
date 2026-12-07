"""Historical vector-manifest entry point for the shared SVG packager."""
from pathlib import Path
from .svg_ooxml import attach_svg_blips_to_pptx

def attach(pptx, irs):
    if any((Path(ir).parent / 'vector-assets.json').is_file() for ir in irs):
        attach_svg_blips_to_pptx(Path(pptx), irs)

REL='http://schemas.openxmlformats.org/package/2006/relationships'
OFF='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
SVG='http://schemas.microsoft.com/office/drawing/2016/SVG/main'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
