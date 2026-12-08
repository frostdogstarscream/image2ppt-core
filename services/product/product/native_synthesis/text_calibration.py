"""Alias preserving the historical module identity."""
import sys
from .calibration import text_calibration as _impl
from ..facade import install_facade

_consumers = ('calibration.office_loop', 'calibration.text_spacing', 'review.auto_repairs', 'review.quality_hard_gate')
install_facade(_impl.__name__, (), tuple(__package__ + "." + name for name in _consumers))
sys.modules[__name__] = _impl
