"""Layered configuration loading without process environment mutation."""
from contextlib import contextmanager
from .redact import active_config
from pathlib import Path
from typing import Mapping
from ..facade import install_facade as _install_facade
import product.config.layers as layers
from .layers import ROOT, read_config_layers
from .schema import Image2PPTConfig

_install_facade(__name__, (layers,))


@contextmanager
def config_scope(cfg: Image2PPTConfig):
    token = active_config.set(cfg)
    try:
        yield cfg
    finally:
        active_config.reset(token)


def load_config(override: Image2PPTConfig | dict | str | Path | None = None, *,
                env: Mapping[str, str] | None = None, load_local_file: bool = True,
                use_dpapi_fallback: bool = False, worker_defaults: bool = False) -> Image2PPTConfig:
    overlay = override.model_dump() if isinstance(override, Image2PPTConfig) else override
    data = read_config_layers(Image2PPTConfig().model_dump(), ROOT, overlay, env=env,
                              load_local_file=load_local_file, use_dpapi_fallback=use_dpapi_fallback,
                              worker_defaults=worker_defaults)
    return Image2PPTConfig.model_validate(data)


def current_config() -> Image2PPTConfig:
    return active_config.get() or load_config()
