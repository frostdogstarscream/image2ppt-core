"""Backward-compatible exports for the emit implementation."""
import sys as _sys
from types import ModuleType as _ModuleType
from .emit import group_order as _group_order
from .emit.group_order import *  # noqa: F403
from .emit import ir_emitter as _ir_emitter
from .emit.ir_emitter import *  # noqa: F403

from .emit import ir_normalize as _ir_normalize, ir_nodes as _ir_nodes
_modules = (_group_order, _ir_emitter, _ir_normalize, _ir_nodes)

class _Facade(_ModuleType):
    """Forward legacy monkeypatches to the implementation globals."""

    def __setattr__(self, name, value):
        for module in _modules:
            if name in module.__all__:
                setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Facade
