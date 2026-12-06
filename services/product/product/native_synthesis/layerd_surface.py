"""Compatibility module alias preserving monkeypatch identity."""
import sys
from .perception import layerd_surface as _impl
sys.modules[__name__] = _impl
