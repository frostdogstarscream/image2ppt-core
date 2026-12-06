"""Alias preserving the historical module identity."""
import sys
from .calibration import table_calibration as _impl
sys.modules[__name__] = _impl
