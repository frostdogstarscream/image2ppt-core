"""Compatibility alias for the native reconstruction CLI."""
import sys
from .orchestration import cli as _impl
sys.modules[__name__] = _impl
