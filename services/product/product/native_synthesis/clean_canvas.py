"""Backward-compatible exports for the canvas implementation."""
from .canvas import footprint as _footprint
from .canvas.footprint import *  # noqa: F403
from .canvas import donor_and_layerd as _donor_and_layerd
from .canvas.donor_and_layerd import *  # noqa: F403
from .canvas import plane_and_lama as _plane_and_lama
from .canvas.plane_and_lama import *  # noqa: F403
from .canvas import builder as _builder
from .canvas.builder import *  # noqa: F403

from .canvas import partition as _partition
from ..facade import install_facade as _install_facade
_modules = (
    _builder, _donor_and_layerd, _footprint, _partition, _plane_and_lama,
)
_consumers = ('orchestration.stage_adapters',)
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
