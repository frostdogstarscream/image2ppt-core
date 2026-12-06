"""Public configuration API."""
from .schema import (Image2PPTConfig, ProviderProfile, RoleModelBinding, ModelsConfig,
    ServiceEndpointConfig, ServicesConfig, RmbgMattingConfig, OcrServiceConfig,
    SynthesisParams, validate_provider_base_url)
from .loader import active_config, config_scope, current_config, load_config
from .gateway import resolve_role_spec
from .redact import redact_secrets, secret_fingerprint

__all__ = ['Image2PPTConfig', 'ProviderProfile', 'RoleModelBinding', 'ModelsConfig',
    'ServiceEndpointConfig', 'ServicesConfig', 'RmbgMattingConfig', 'OcrServiceConfig',
    'SynthesisParams', 'validate_provider_base_url', 'active_config', 'config_scope',
    'current_config', 'load_config', 'resolve_role_spec', 'redact_secrets', 'secret_fingerprint']
