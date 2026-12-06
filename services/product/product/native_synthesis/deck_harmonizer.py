"""Compatibility module alias preserving monkeypatch identity."""
import sys
from .planning import deck_harmonizer as _impl
sys.modules[__name__] = _impl
