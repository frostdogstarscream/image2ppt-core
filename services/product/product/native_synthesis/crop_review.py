"""Backward-compatible exports for the review implementation."""
import sys as _sys
from types import ModuleType as _ModuleType
from .review import auto_repairs as _auto_repairs
from .review.auto_repairs import *  # noqa: F403
from .review import crop_vlm as _crop_vlm
from .review.crop_vlm import *  # noqa: F403

_modules = (_auto_repairs, _crop_vlm,)

class _Facade(_ModuleType):
    """Forward legacy monkeypatches to the implementation globals."""

    def __setattr__(self, name, value):
        for module in _modules:
            if name in module.__all__:
                setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Facade
