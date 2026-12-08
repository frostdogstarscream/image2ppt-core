"""Compatibility alias for optional SVG recovery."""
import sys
from .assets import svg_vectorizer as _impl
from ..facade import install_facade
from .perception import svg_pixels, icon_vector_pool

install_facade(_impl.__name__, (svg_pixels, icon_vector_pool))
sys.modules[__name__] = _impl
