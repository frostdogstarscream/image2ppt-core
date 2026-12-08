"""Public configuration API."""
from ..facade import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    '.schema': (
        'Image2PPTConfig', 'ProviderProfile', 'RoleModelBinding', 'ModelsConfig',
        'ServiceEndpointConfig', 'ServicesConfig', 'RmbgMattingConfig', 'OcrServiceConfig',
        'SynthesisParams', 'validate_provider_base_url',
    ),
    '.loader': ('active_config', 'config_scope', 'current_config', 'load_config'),
    '.gateway': ('resolve_role_spec',),
    '.redact': ('redact_secrets', 'secret_fingerprint'),
})
