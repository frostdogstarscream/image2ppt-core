"""Compatibility alias for optional SVG recovery."""
import sys
from .assets import svg_vectorizer as _impl
sys.modules[__name__] = _impl
