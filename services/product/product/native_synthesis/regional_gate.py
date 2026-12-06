"""Backward-compatible exports for the review implementation."""
import sys as _sys
from types import ModuleType as _ModuleType
from .review import gate_checks as _gate_checks
from .review.gate_checks import *  # noqa: F403
from .review import regional_evaluator as _regional_evaluator
from .review.regional_evaluator import *  # noqa: F403
from .review import patch_groups as _patch_groups
from .review.patch_groups import *  # noqa: F403
from .review import hybrid_merge as _hybrid_merge
from .review.hybrid_merge import *  # noqa: F403

_modules = (_gate_checks, _regional_evaluator, _patch_groups, _hybrid_merge,)

class _Facade(_ModuleType):
    """Forward legacy monkeypatches to the implementation globals."""

    def __setattr__(self, name, value):
        for module in _modules:
            if name in module.__all__:
                setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Facade
