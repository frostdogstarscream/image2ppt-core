"""Alias preserving the historical module identity."""
import sys
from .emit import compiler_bridge as _impl
from ..facade import install_facade

_consumers = ('calibration.office_loop', 'orchestration.cli', 'orchestration.deck_runner', 'orchestration.render_budget', 'orchestration.render_evidence')
install_facade(_impl.__name__, (), tuple(__package__ + "." + name for name in _consumers))
sys.modules[__name__] = _impl
