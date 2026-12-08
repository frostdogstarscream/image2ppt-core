"""Alias preserving the historical module identity."""
import sys
from .emit import data_graphics as _impl
from ..facade import install_facade

_consumers = ('emit.ir_emitter', 'review.auto_repairs', 'review.hybrid_merge', 'review.quality_hard_gate', 'review.regional_evaluator')
install_facade(_impl.__name__, (), tuple(__package__ + "." + name for name in _consumers))
sys.modules[__name__] = _impl
