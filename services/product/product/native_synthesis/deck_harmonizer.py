"""Compatibility module alias preserving monkeypatch identity."""
import sys
from .planning import deck_harmonizer as _impl
from ..facade import install_facade

_consumers = ('orchestration.deck_runner',)
install_facade(_impl.__name__, (), tuple(__package__ + "." + name for name in _consumers))
sys.modules[__name__] = _impl
