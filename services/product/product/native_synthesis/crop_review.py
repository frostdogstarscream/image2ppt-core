"""Backward-compatible exports for the review implementation."""
from .review import auto_repairs as _auto_repairs
from .review.auto_repairs import *  # noqa: F403
from .review import crop_vlm as _crop_vlm
from .review.crop_vlm import *  # noqa: F403

from ..facade import install_facade as _install_facade
_modules = (
    _auto_repairs, _crop_vlm,
)
_consumers = ('orchestration.deck_runner',)
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
