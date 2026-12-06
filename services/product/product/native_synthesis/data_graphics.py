"""Alias preserving the historical module identity."""
import sys
from .emit import data_graphics as _impl
sys.modules[__name__] = _impl
