"""Backward-compatible exports for the review implementation."""
import sys as _sys
from types import ModuleType as _ModuleType
from .review import patch_request as _patch_request
from .review.patch_request import *  # noqa: F403
from .review import patch_apply as _patch_apply
from .review.patch_apply import *  # noqa: F403

_modules = (_patch_request, _patch_apply,)

class _Facade(_ModuleType):
    """Forward legacy monkeypatches to the implementation globals."""

    def __setattr__(self, name, value):
        for module in _modules:
            if name in module.__all__:
                setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Facade
