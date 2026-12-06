"""Alias preserving the historical module identity."""
import sys
from .emit import compiler_bridge as _impl
sys.modules[__name__] = _impl
