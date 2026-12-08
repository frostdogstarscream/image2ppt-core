"""Compatibility module alias preserving monkeypatch identity."""
import sys
from .perception import layerd_surface as _impl
from ..facade import install_facade

_consumers = ('assets.extractor_helpers', 'assets.media_extraction', 'orchestration.page_runner')
install_facade(_impl.__name__, (), tuple(__package__ + "." + name for name in _consumers))
sys.modules[__name__] = _impl
