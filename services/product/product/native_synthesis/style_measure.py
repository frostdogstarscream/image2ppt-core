"""Backward-compatible facade for the focused style/layout implementation."""
import sys as _sys
from types import ModuleType as _ModuleType

from . import style_layout as _layout
from .style_layout import *  # noqa: F403 -- includes historical underscore helpers
from .style_layout import __all__


class _StyleMeasureFacade(_ModuleType):
    """Keep legacy monkeypatches effective in the passes that use each helper."""

    def __setattr__(self, name, value):
        if name in __all__:
            setattr(_layout, name, value)
            for module in vars(_layout).values():
                if (isinstance(module, _ModuleType)
                        and module.__name__.startswith(_layout.__name__ + '.')
                        and name in vars(module)):
                    setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _StyleMeasureFacade
