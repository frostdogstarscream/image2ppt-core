"""Backward-compatible exports for the emit implementation."""
from .emit import group_order as _group_order
from .emit.group_order import *  # noqa: F403
from .emit import ir_emitter as _ir_emitter
from .emit.ir_emitter import *  # noqa: F403

from .emit import ir_normalize as _ir_normalize, ir_nodes as _ir_nodes

from .emit import resource_staging as _resource_staging
from ..facade import install_facade as _install_facade
__all__ = list(dict.fromkeys([*_group_order.__all__, *_ir_emitter.__all__]))
_modules = (
    _group_order, _ir_emitter, _ir_normalize, _ir_nodes, _resource_staging,
)
_consumers = ('orchestration.stage_adapters',)
_install_facade(__name__, _modules, tuple(__package__ + "." + name for name in _consumers))
