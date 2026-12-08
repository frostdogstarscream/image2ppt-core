"""Backward-compatible exports for the review implementation."""
from .review import patch_request as _patch_request
from .review.patch_request import *  # noqa: F403
from .review import patch_apply as _patch_apply
from .review.patch_apply import *  # noqa: F403

from .review import patch_geometry as _patch_geometry
from ..facade import install_facade as _install_facade
_modules = (
    _patch_request, _patch_apply, _patch_geometry,
)
_consumers = ('orchestration.deck_runner',)
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))

__all__ = list(dict.fromkeys([*_patch_request.__all__, *_patch_apply.__all__]))
