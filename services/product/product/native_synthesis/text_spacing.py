"""Alias preserving the historical module identity."""
import sys
from .calibration import text_spacing as _impl
sys.modules[__name__] = _impl
