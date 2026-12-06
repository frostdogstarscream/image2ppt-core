"""Resolve a model role without changing shared process state."""
from .schema import Image2PPTConfig, validate_provider_base_url


def resolve_role_spec(cfg: Image2PPTConfig, role: str) -> tuple[str, str, list[str], str, str, dict[str, str], float]:
    role = 'blueprint' if role == 'vision' else role
    if role not in ('blueprint', 'crop_review', 'agent', 'review'):
        raise ValueError('Unknown model role')
    binding = getattr(cfg.models, role)
    if binding is None:
        raise ValueError('Independent reviewer is not configured')
    profile = cfg.providers[binding.provider]
    url = validate_provider_base_url(profile.base_url, allow_http=cfg.services.allow_http_custom_base_url)
    return (binding.provider, url, profile.raw_keys(), binding.model or profile.default_model,
            profile.thinking_mode, dict(profile.headers), profile.timeout_s)
