"""Backward-compatible exports for the canvas implementation."""
import sys as _sys
from types import ModuleType as _ModuleType
from .canvas import footprint as _footprint
from .canvas.footprint import *  # noqa: F403
from .canvas import donor_and_layerd as _donor_and_layerd
from .canvas.donor_and_layerd import *  # noqa: F403
from .canvas import plane_and_lama as _plane_and_lama
from .canvas.plane_and_lama import *  # noqa: F403
from .canvas import builder as _builder
from .canvas.builder import *  # noqa: F403

_modules = (_footprint, _donor_and_layerd, _plane_and_lama, _builder,)

class _Facade(_ModuleType):
    """Forward legacy monkeypatches to the implementation globals."""

    def __setattr__(self, name, value):
        for module in _modules:
            if name in module.__all__:
                setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Facade
