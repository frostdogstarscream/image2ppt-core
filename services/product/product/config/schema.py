"""Typed job-local configuration, with credentials kept as SecretStr values."""
from __future__ import annotations

import ipaddress
import re
from typing import Literal
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


def validate_provider_base_url(url: str, *, allow_http: bool = False) -> str:
    url = url.strip(' ')
    if any(ord(char) <= 32 or ord(char) >= 127 for char in url):
        raise ValueError('Invalid provider endpoint')
    url = url.rstrip('/')
    try:
        parsed = urlsplit(url)
        _ = parsed.port
        host = (parsed.hostname or '').lower().rstrip('.')
    except ValueError:
        raise ValueError('Invalid provider endpoint') from None
    if (parsed.scheme not in (('https', 'http') if allow_http else ('https',))
            or not host or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or host == 'metadata.google.internal'):
        raise ValueError('Invalid provider endpoint')
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Reject legacy inet_aton decimal, hex and octal spellings, including
        # shortened numeric hosts, instead of letting a resolver reinterpret them.
        if (re.fullmatch(r'[0-9.xXoO]+', host)
                or re.fullmatch(r'(?:0[xX][0-9a-fA-F]+|[0-9]+)(?:\.(?:0[xX][0-9a-fA-F]+|[0-9]+))*', host)):
            raise ValueError('Invalid provider endpoint')
    else:
        address = getattr(address, 'ipv4_mapped', None) or address
        if (address.is_link_local or address.is_unspecified or address.is_multicast
                or address in (ipaddress.ip_address('fd00:ec2::254'), ipaddress.ip_address('100.100.100.200'))
                or not allow_http and (address.is_loopback or address.is_private)):
            raise ValueError('Invalid provider endpoint')
    return url



class ProviderProfile(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    protocol: Literal['openai_compatible'] = 'openai_compatible'
    base_url: str = ''
    api_keys: list[SecretStr] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    thinking_mode: Literal['none', 'thinking', 'enable_thinking'] = 'none'
    timeout_s: float = 300.0
    default_model: str = ''

    def raw_keys(self) -> list[str]:
        return [key.get_secret_value() for key in self.api_keys]


class RoleModelBinding(BaseModel):
    provider: str = 'moma'
    model: str = ''
    max_tokens: int = 16000


class ModelsConfig(BaseModel):
    blueprint: RoleModelBinding = Field(default_factory=RoleModelBinding)
    crop_review: RoleModelBinding = Field(default_factory=RoleModelBinding)
    agent: RoleModelBinding = Field(default_factory=RoleModelBinding)
    review: RoleModelBinding | None = None
    vlm_concurrency: int = 3


class ServiceEndpointConfig(BaseModel):
    enabled: bool = True
    url: str
    timeout_s: float = 90.0


class RmbgMattingConfig(BaseModel):
    enabled: bool = True
    model_dir: str | None = None
    python_bin: str | None = None
    pythonpath: str | None = None


class OcrServiceConfig(BaseModel):
    manifest_path: str | None = None


class ServicesConfig(BaseModel):
    layerd: ServiceEndpointConfig = Field(default_factory=lambda: ServiceEndpointConfig(url='http://127.0.0.1:18847', timeout_s=120))
    unlimited_svg: ServiceEndpointConfig = Field(default_factory=lambda: ServiceEndpointConfig(url='http://127.0.0.1:18845'))
    big_lama: ServiceEndpointConfig = Field(default_factory=lambda: ServiceEndpointConfig(url='http://127.0.0.1:18841', timeout_s=60))
    pp_doclayout: ServiceEndpointConfig = Field(default_factory=lambda: ServiceEndpointConfig(url='http://127.0.0.1:18849', timeout_s=60))
    sam: ServiceEndpointConfig = Field(default_factory=lambda: ServiceEndpointConfig(url='http://127.0.0.1:18843', enabled=False))
    rmbg_matting: RmbgMattingConfig = Field(default_factory=RmbgMattingConfig)
    ocr: OcrServiceConfig = Field(default_factory=OcrServiceConfig)
    allow_http_custom_base_url: bool = False


class SynthesisParams(BaseModel):
    canonical_canvas: tuple[int, int] | None = (1920, 1080)
    run_vlm_review: bool = True
    use_matting: bool = True
    fit_spacing: bool = False
    max_office_renders: int = 3
    max_svg_candidates: int = 12
    max_svg_single_retries: int = 3
    svg_single_max_tokens: int = 1536
    fidelity_tolerance_path: str = 'configs/fidelity_tolerance.json'


def default_providers():
    definitions = {
        'moma': ('https://moma.cmecloud.cn/v1', 'qwen/qwen3.8-max', 'enable_thinking'),
        'deepseek': ('https://api.deepseek.com/v1', 'deepseek-flash', 'thinking'),
        'opencode_go': ('https://opencode.ai/inference/go/openai/v1', 'hy4-flash-free', 'thinking'),
        'openai': ('https://api.openai.com/v1', 'gpt-4.1', 'none'),
        'dashscope': ('https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-vl-max', 'enable_thinking'),
        'openrouter': ('https://openrouter.ai/api/v1', 'qwen/qwen-2.5-vl-72b-instruct', 'none'),
        'gemini_openai': ('https://generativelanguage.googleapis.com/v1beta/openai', 'gemini-2.5-pro', 'none'),
        'custom': ('', '', 'none'),
    }
    return {name: ProviderProfile(base_url=url, default_model=model, thinking_mode=mode)
            for name, (url, model, mode) in definitions.items()}


class Image2PPTConfig(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    schema_version: str = '1.0'
    providers: dict[str, ProviderProfile] = Field(default_factory=default_providers)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    services: ServicesConfig = Field(default_factory=ServicesConfig)
    synthesis: SynthesisParams = Field(default_factory=SynthesisParams)

    @model_validator(mode='after')
    def validate_urls(self):
        for profile in self.providers.values():
            if profile.base_url:
                profile.base_url = validate_provider_base_url(profile.base_url,
                    allow_http=self.services.allow_http_custom_base_url)
        return self

    def all_raw_secrets(self) -> list[str]:
        return [key for profile in self.providers.values() for key in [*profile.raw_keys(), *profile.headers.values()] if key]

    def redacted_dict(self) -> dict:
        from .redact import secret_fingerprint, redact_secrets
        secrets = self.all_raw_secrets()
        def redact_value(value):
            if isinstance(value, str):
                return redact_secrets(value, secrets)
            if isinstance(value, dict):
                return {key: redact_value(item) for key, item in value.items()}
            if isinstance(value, list):
                return [redact_value(item) for item in value]
            return value
        # Redact values before serialization so short header secrets cannot
        # turn numeric JSON values into invalid JSON or damage fingerprints.
        data = redact_value(self.model_dump(mode='json'))
        for name, profile in self.providers.items():
            data['providers'][name]['headers'] = {key: secret_fingerprint(value) for key, value in profile.headers.items() if value}
            data['providers'][name]['api_keys'] = {'count': len(profile.api_keys),
                'fingerprints': [secret_fingerprint(key) for key in profile.raw_keys()]}
        return data

    @classmethod
    def from_worker_spec(cls, spec: dict, base: Image2PPTConfig | None = None):
        from .layers import ROOT, read_config_layers
        data = base.model_dump() if base is not None else read_config_layers(cls().model_dump(), ROOT, worker_defaults=True)
        model = spec.get('modelConfig') or {}
        if model.get('allowHttpCustomBaseUrl') is not None:
            data['services']['allow_http_custom_base_url'] = model['allowHttpCustomBaseUrl']
        for prefix, roles in (('vision', ('blueprint', 'crop_review')), ('review', ('review',))):
            if not spec.get(prefix + 'Keys') and not any(model.get(prefix + suffix) is not None for suffix in ('Provider', 'Model', 'BaseUrl')):
                continue
            if prefix == 'review' and not spec.get('reviewKeys') and not model.get('reviewModel') and not model.get('reviewProvider'):
                continue
            provider = model.get(prefix + 'Provider') or 'moma'
            profile = dict(data['providers'].get(provider, ProviderProfile().model_dump()))
            if model.get(prefix + 'BaseUrl'):
                profile['base_url'] = model[prefix + 'BaseUrl']
            if spec.get(prefix + 'Keys') is not None:
                profile['api_keys'] = [entry['apiKey'] if isinstance(entry, dict) else entry
                                       for entry in spec[prefix + 'Keys']]
            if model.get('visionTimeoutSec') is not None:
                profile['timeout_s'] = model['visionTimeoutSec']
            if model.get('thinkingEnabled') is False:
                profile['thinking_mode'] = 'none'
            # Keep independently supplied review credentials isolated even on the same provider.
            profile_name = provider
            if prefix == 'review' and profile != data['providers'].get(provider):
                profile_name = provider + '_review'
            data['providers'][profile_name] = profile
            for role in roles:
                data['models'][role] = {'provider': profile_name, 'model': model.get(prefix + 'Model') or ''}
        for external, internal in {
            'runVlmReview': 'run_vlm_review', 'useMatting': 'use_matting', 'fitSpacing': 'fit_spacing',
            'maxOfficeRenders': 'max_office_renders', 'maxSvgCandidates': 'max_svg_candidates',
            'maxSvgSingleRetries': 'max_svg_single_retries', 'svgSingleMaxTokens': 'svg_single_max_tokens',
        }.items():
            if model.get(external) is not None:
                data['synthesis'][internal] = model[external]
        if model.get('vlmConcurrency') is not None:
            data['models']['vlm_concurrency'] = model['vlmConcurrency']
        for external, internal in {'layerdUrl': 'layerd', 'unlimitedSvgUrl': 'unlimited_svg',
                                  'bigLamaUrl': 'big_lama', 'doclayoutUrl': 'pp_doclayout'}.items():
            if model.get(external) is not None:
                data['services'][internal]['url'] = model[external]
        return cls.model_validate(data)
