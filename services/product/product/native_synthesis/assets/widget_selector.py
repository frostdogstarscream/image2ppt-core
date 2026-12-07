"""Choose widget representation without weakening pixel ownership gates."""
from enum import Enum


class WidgetMode(str, Enum):
    NATIVE_SHAPE = 'NATIVE_SHAPE'
    SHAPE_WITH_ICON = 'SHAPE_WITH_ICON'
    SOLID_COMPOSITE_PNG = 'SOLID_COMPOSITE_PNG'


NATIVE_SHAPE = WidgetMode.NATIVE_SHAPE
SHAPE_WITH_ICON = WidgetMode.SHAPE_WITH_ICON
SOLID_COMPOSITE_PNG = WidgetMode.SOLID_COMPOSITE_PNG


def select_widget_mode(shape, canvas_size, *, has_icon=False, has_text=False,
                       reconstruction_suspect=False, force_composite=False):
    """Small round badges may keep their integral shading as a solid asset.

    This selects a candidate only. Extraction still applies solid-core,
    transparency, text-fence and lineage rollback acceptance checks.
    """
    width, height = shape.bbox[2:4]
    scale = min(canvas_size) / 1080.0
    compact = min(width, height) >= 14 and max(width, height) <= 160 * scale
    roundish = .68 <= width / max(1, height) <= 1.45
    eligible = shape.role in ('circle_badge', 'subcard', 'arrow_tag')
    if force_composite or (compact and eligible and not has_text and not has_icon
                           and (shape.role != 'subcard' or roundish)
                           and (reconstruction_suspect or shape.role == 'circle_badge')):
        return WidgetMode.SOLID_COMPOSITE_PNG
    return WidgetMode.SHAPE_WITH_ICON if has_icon else WidgetMode.NATIVE_SHAPE
