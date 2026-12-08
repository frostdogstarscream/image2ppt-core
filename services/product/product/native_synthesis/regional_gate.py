"""Backward-compatible exports for the review implementation."""
from .review import gate_checks as _gate_checks
from .review.gate_checks import *  # noqa: F403
from .review import regional_evaluator as _regional_evaluator
from .review.regional_evaluator import *  # noqa: F403
from .review import patch_groups as _patch_groups
from .review.patch_groups import *  # noqa: F403
from .review import hybrid_merge as _hybrid_merge
from .review.hybrid_merge import *  # noqa: F403

from ..facade import install_facade as _install_facade
_modules = (
    _gate_checks, _regional_evaluator, _hybrid_merge, _patch_groups,
)
_consumers = ('orchestration.deck_runner', 'orchestration.deck_completion', 'calibration.office_loop', 'orchestration.render_budget')
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
