"""Host-selected Agent and independent reviewer inference credentials and endpoint configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import ssl
import time

import httpx
from ..model_gateway import gateway, retry_delay

GO_BASE_URL = 'https://opencode.ai/inference/go/openai/v1'
DEFAULT_GO_MODEL = 'hy4-flash-free'
GO_MODEL_ALIASES = {
    'hunyuan4': 'hy4',
    'hunyuan-4': 'hy4',
    'opencode-go/hy4': 'hy4',
    'opencode-go/hunyuan4': 'hy4',
    'hunyuan4-flash-free': 'hy4-flash-free',
    'hunyuan-4-flash-free': 'hy4-flash-free',
    'opencode-go/hy4-flash-free': 'hy4-flash-free',
    'opencode-go/hunyuan4-flash-free': 'hy4-flash-free',
}

DEEPSEEK_BASE_URL = 'https://api.deepseek.com/v1'
DEFAULT_DEEPSEEK_MODEL = 'deepseek-flash'
DEEPSEEK_MODEL_ALIASES = {
    'deepseek-v4.1-flash': 'deepseek-flash',
    'deepseek-v4.1-flash-1017': 'deepseek-flash',
    'deepseek/deepseek-v4.1-flash': 'deepseek-flash',
    'deepseek/deepseek-flash': 'deepseek-flash',
    'deepseek-v4-flash': 'deepseek-flash',
    'deepseek-chat': 'deepseek-flash',
    'deepseek/deepseek-v4-pro': 'deepseek-v4-pro',
}

MOMA_BASE_URL = 'https://moma.cmecloud.cn/v1'
DEFAULT_MOMA_MODEL = 'qwen/qwen3.8-max'
SUPPORTED_PROVIDERS = ('opencode_go', 'deepseek', 'moma', 'openai', 'dashscope', 'openrouter', 'gemini_openai', 'custom')

from ..config import active_config, load_config, resolve_role_spec, redact_secrets, validate_provider_base_url


def _dedupe_nonempty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        val = (raw or '').strip()
        if val and val not in seen:
            seen.add(val)
            ordered.append(val)
    return ordered


def moma_api_keys() -> list[str]:
    """Collect configured MoMA keys in priority order without leaking secrets."""
    raw: list[str] = []
    for name in ('MOMA_API_KEY',):
        v = os.environ.get(name, '').strip()
        if v:
            raw.append(v)
    multi = os.environ.get('MOMA_API_KEYS', '')
    if multi:
        raw.extend(part.strip() for part in re.split(r'[,;\r\n]+', multi) if part.strip())
    for name in ('MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2'):
        v = os.environ.get(name, '').strip()
        if v:
            raw.append(v)
    planner_url = os.environ.get('PLANNER_BASE_URL', '').strip()
    if not planner_url or 'moma.cmecloud.cn' in planner_url:
        pk = os.environ.get('PLANNER_API_KEY', '').strip()
        if pk:
            raw.append(pk)
    return _dedupe_nonempty(raw)


def deepseek_api_key() -> str:
    """Return configured DeepSeek API key, if present."""
    ds = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if ds:
        return ds
    if os.environ.get('IMAGE2PPT_AGENT_PROVIDER', '').strip() == 'deepseek':
        ak = os.environ.get('IMAGE2PPT_AGENT_API_KEY', '').strip()
        if ak:
            return ak
    planner_url = os.environ.get('PLANNER_BASE_URL', '').strip()
    if planner_url.startswith('https://api.deepseek.com'):
        pk = os.environ.get('PLANNER_API_KEY', '').strip()
        if pk:
            return pk
    return ''


def all_secret_env_values() -> list[str]:
    """Return all active API keys / service tokens for log and transcript redaction."""
    candidates: list[str] = []
    for name in (
        'MOMA_API_KEY', 'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2',
        'DEEPSEEK_API_KEY', 'PLANNER_API_KEY', 'IMAGE2PPT_AGENT_API_KEY',
        'OPENCODE_GO_API_KEY', 'IMAGE2PPT_OPENCODE_PASSWORD',
        'IMAGE2PPT_PRODUCT_TOKEN', 'IMAGE2PPT_OFFICE_WORKER_TOKEN',
    ):
        val = os.environ.get(name, '').strip()
        if val:
            candidates.append(val)
    multi = os.environ.get('MOMA_API_KEYS', '')
    if multi:
        candidates.extend(part.strip() for part in re.split(r'[,;\r\n]+', multi) if part.strip())
    from ..config.redact import SECRET_ENV_VARS
    from ..native_worker.key_pool_adapter import active_pool
    for name in SECRET_ENV_VARS:
        candidates.extend(re.split(r'[,;\r\n]+', os.environ.get(name, '')))
    if active_config.get() is not None:
        candidates.extend(active_config.get().all_raw_secrets())
    if active_pool.get() is not None:
        candidates.extend(active_pool.get().secrets)
    return sorted(_dedupe_nonempty(candidates), key=len, reverse=True)


def _read_request(job=None) -> dict:
    if job is not None:
        req_file = Path(job) / 'request.json'
        if req_file.is_file():
            return json.loads(req_file.read_text('utf8'))
    return {}



def _configured_spec(role, job=None):
    cfg = active_config.get()
    if cfg is None:
        selected = _read_request(job).get('agent_inference_provider') if role == 'agent' else None
        selected = selected or os.environ.get('IMAGE2PPT_' + ('VISION' if role in ('vision', 'blueprint', 'crop_review') else role.upper()) + '_PROVIDER', '')
        cfg = load_config()
        binding = getattr(cfg.models, 'blueprint' if role == 'vision' else role)
        selected = selected or (binding.provider if binding is not None else '')
        request = _read_request(job)
        req_base = request.get('agent_base_url') if role == 'agent' else None
        if selected not in SUPPORTED_PROVIDERS[3:]:
            return None
        if role == 'agent' and _read_request(job):
            previous_provider = cfg.models.agent.provider
            cfg.models.agent.provider = selected
            cfg.models.agent.model = request.get('agent_model') or (cfg.models.agent.model if previous_provider == selected else '')
            if req_base:
                cfg.providers[selected].base_url = validate_provider_base_url(req_base,
                    allow_http=cfg.services.allow_http_custom_base_url)
    return resolve_role_spec(cfg, role)


def _configured_actor(spec, session):
    provider, url, keys, model, thinking, headers, timeout = spec
    return OpenAICompatReviewer(provider=provider, base_url=url, api_keys=keys, model=model,
        session=session, thinking_mode=thinking, extra_headers=headers, timeout_s=timeout)

def inspect_agent_spec(job=None) -> tuple[str, str, list[str], str]:
    """Resolve (provider, base_url, api_keys, model_id) without mutating os.environ."""
    from ..native_worker.key_pool_adapter import active_pool
    if active_pool.get() is not None:
        actor = active_pool.get().actor('vision')
        return actor.provider, actor.base_url, actor.keys, actor.model
    spec = _configured_spec('agent', job)
    if spec is not None:
        return spec[:4]
    request = _read_request(job)
    provider = request.get('agent_inference_provider') or os.environ.get('IMAGE2PPT_AGENT_PROVIDER', 'moma')
    req_base = request.get('agent_base_url')
    if req_base:
        req_base = validate_provider_base_url(req_base,
            allow_http=load_config().services.allow_http_custom_base_url)
    if provider == 'opencode_go':
        key = os.environ.get('IMAGE2PPT_AGENT_API_KEY') or os.environ.get('OPENCODE_GO_API_KEY') or ''
        raw_model = request.get('agent_model') or os.environ.get('IMAGE2PPT_AGENT_MODEL') or DEFAULT_GO_MODEL
        model = GO_MODEL_ALIASES.get(raw_model, raw_model)
        base_url = req_base or os.environ.get('OPENCODE_GO_BASE_URL') or GO_BASE_URL
        return provider, base_url, ([key] if key else []), model
    if provider == 'deepseek':
        key = deepseek_api_key()
        raw_model = request.get('agent_model') or os.environ.get('IMAGE2PPT_AGENT_MODEL') or DEFAULT_DEEPSEEK_MODEL
        model = DEEPSEEK_MODEL_ALIASES.get(raw_model, raw_model)
        base_url = req_base or os.environ.get('DEEPSEEK_BASE_URL') or DEEPSEEK_BASE_URL
        return provider, base_url, ([key] if key else []), model
    if provider == 'moma':
        keys = moma_api_keys()
        prev_base = os.environ.get('PLANNER_BASE_URL', '').strip()
        planner_model = os.environ.get('PLANNER_MODEL', '').strip() if (not prev_base or 'moma.cmecloud.cn' in prev_base) else ''
        model = (
            request.get('agent_model')
            or os.environ.get('IMAGE2PPT_AGENT_MODEL')
            or os.environ.get('MOMA_MODEL')
            or planner_model
            or DEFAULT_MOMA_MODEL
        )
        base_url = req_base or os.environ.get('MOMA_BASE_URL') or MOMA_BASE_URL
        return provider, base_url, keys, model
    raise ValueError('unsupported Agent inference provider')


def configure_model(job=None):
    provider, base_url, keys, model = inspect_agent_spec(job)
    from dataclasses import replace
    from ..repo_bootstrap import bootstrap
    bootstrap()
    from image2ppt_planner.config import Settings
    cfg = Settings.from_env()
    api_key = keys[0] if keys else ''
    # Only the historical MoMA route may use its own legacy credential store.
    # An absent provider credential must never inherit another job's planner key.
    if not api_key and provider == 'moma':
        previous_base = os.environ.get('PLANNER_BASE_URL', '').strip()
        if not previous_base or 'moma.cmecloud.cn' in previous_base:
            api_key = cfg.api_key
        if not api_key and os.name == 'nt':
            try:
                from credentials import load
                api_key = load('moma')
            except (OSError, RuntimeError, ValueError):
                pass
    cfg = replace(cfg, api_key=api_key,
                  base_url=base_url, model=model, transport_attempts=1, max_attempts=1)
    cfg.require_key()
    from ..config import current_config
    validate_provider_base_url(cfg.base_url, allow_http=current_config().services.allow_http_custom_base_url)
    return provider, cfg



def provider_id(provider):
    if provider == 'opencode_go':
        return 'image2ppt-go'
    return f"image2ppt-{provider.replace('_', '-')}"


def _strip_code_fence(text: str) -> str:
    s = (text or '').strip()
    if s.startswith('```'):
        first_nl = s.find('\n')
        if first_nl >= 0:
            s = s[first_nl + 1:]
        else:
            s = s[3:]
        if s.endswith('```'):
            s = s[:-3]
    return s.strip()


class VisionUnavailable(RuntimeError):
    """Raised when no multimodal vision model is configured for image inspection."""


def format_vlm_error(exc: Exception) -> str:
    """Format a secret-redacted error summary safe to persist in JSON artifacts."""
    cls_name = type(exc).__name__
    secrets = all_secret_env_values()
    msg = redact_secrets(str(exc or ''), secrets)[:200]
    detail = getattr(exc, 'transport_detail', '')
    combined = f'{cls_name}: {msg}' if msg else cls_name
    if detail:
        combined = f'{combined} | {redact_secrets(str(detail), secrets)[:200]}'
    for secret in all_secret_env_values():
        if secret and secret in combined:
            combined = combined.replace(secret, '***REDACTED***')
    return combined[:420]


def _build_ssl_context() -> ssl.SSLContext:
    """Create a strict TLS context trusting OS system CAs plus certifi and custom CA bundles."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ca_bundle = certifi.where()
        if ca_bundle and Path(ca_bundle).is_file():
            ctx.load_verify_locations(cafile=ca_bundle)
    except Exception:
        pass
    for env_var in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE'):
        ca_path = os.environ.get(env_var, '').strip()
        if ca_path and Path(ca_path).is_file():
            ctx.load_verify_locations(cafile=ca_path)
    return ctx


class OpenAICompatReviewer:
    """OpenAI-compatible multimodal client with multi-key failover and credential redaction."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        api_keys: list[str],
        model: str,
        session: str,
        thinking_mode: str = 'enable_thinking',
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 300.0,
    ):
        self.provider = provider
        self.base_url = base_url.rstrip('/')
        self.keys = _dedupe_nonempty(list(api_keys))
        if not self.keys:
            raise RuntimeError(f'{provider} credentials absent')
        self.key = self.keys[0]
        self.model = model
        self.session = str(session)
        self.thinking_mode = thinking_mode
        self.extra_headers = dict(extra_headers or {})
        self.timeout_s = timeout_s
        self.last_usage = None
        self.reported_model = None
        self._ssl_context = _build_ssl_context()

    def _redact(self, text: str) -> str:
        return redact_secrets(text, [*self.keys, *self.extra_headers.values()])

    def _post(self, body: dict) -> dict:
        from ..model_protocol import PipelineError
        last_error: Exception | None = None
        headers_base = {
            'User-Agent': 'image2ppt-product/1.0',
            'x-opencode-session': self.session,
            **self.extra_headers,
        }
        backoff_waits = (15.0, 30.0, 60.0)
        for backoff_idx in range(len(backoff_waits) + 1):
            pass_transient = True
            for idx, api_key in enumerate(self.keys):
                has_next = idx + 1 < len(self.keys)
                try:
                    response = gateway.request(self.base_url, json=body,
                        headers={'Authorization': 'Bearer ' + api_key, **headers_base},
                        client_options={'verify': self._ssl_context,
                                        'timeout': httpx.Timeout(self.timeout_s, connect=20)})
                    if response.status_code != 200:
                        err = PipelineError(f'{self.provider}_http_{response.status_code}')
                        if response.status_code not in (429, 503):
                            pass_transient = False
                        last_error = err
                        if has_next and (response.status_code in (401, 402, 403, 429) or response.status_code >= 500):
                            continue
                        break
                    data = response.json()
                    choice = data['choices'][0]
                    content = choice['message']['content']
                    if isinstance(content, list):
                        content = ''.join(p if isinstance(p, str) else p.get('text', '') for p in content if isinstance(p, (str, dict)))
                    if any(k in content for k in self.keys):
                        raise PipelineError('credential_echo_rejected')
                    if choice.get('finish_reason') not in ('stop', None):
                        raise ValueError(f'{self.provider} response truncated')
                    self.last_usage = data.get('usage')
                    self.reported_model = data.get('model')
                    return {'data': data, 'content': content, 'finish_reason': choice.get('finish_reason')}
                except httpx.HTTPError as exc:
                    pass_transient = False
                    err = PipelineError(f'{self.provider}_{type(exc).__name__}')
                    err.transport_detail = self._redact(str(exc))[:500]
                    last_error = err
                    if has_next:
                        continue
                    break
            if pass_transient and backoff_idx < len(backoff_waits):
                time.sleep(retry_delay(backoff_idx, backoff_waits))
                continue
            break
        raise last_error or PipelineError(f'{self.provider}_request_failed')

    def _build_body(self, system: str, context: dict, images: list, contract, *, max_tokens: int | None = None) -> dict:
        from ..model_protocol import image_part
        text = json.dumps({**context, 'output_schema': contract.model_json_schema()}, ensure_ascii=False)
        sys_prompt = (
            system
            if 'json' in system.lower()
            else (system.rstrip() + ' Respond in valid JSON matching output_schema.')
        )
        content = [{'type': 'text', 'text': text}, *[image_part(p) for p in images]] if images else text
        body = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': content},
            ],
            'temperature': 0,
            'stream': False,
            'max_tokens': 16000 if max_tokens is None else max_tokens,
            'response_format': {'type': 'json_object'},
        }
        if self.thinking_mode == 'thinking':
            body['thinking'] = {'type': 'disabled'}
        elif self.thinking_mode == 'enable_thinking':
            body['enable_thinking'] = False
        return body

    def ask(self, system, context, images, contract, *, max_tokens: int | None = None):
        res = self._post(self._build_body(system, context, images, contract, **({} if max_tokens is None else {'max_tokens': max_tokens})))
        return json.loads(_strip_code_fence(res['content']))

    def ask_receipted(self, system, context, images, contract, receipt):
        from ..model_protocol import PipelineError
        from ..parallel_provider import parse_reply, save_reply
        receipt_path = Path(receipt)
        if receipt_path.exists():
            return parse_reply(json.loads(receipt_path.read_text(encoding='utf-8')))
        res = self._post(self._build_body(system, context, images, contract))
        raw = res['data']
        data = {
            'content': res['content'],
            'finish_reason': res['finish_reason'],
            'usage': self.last_usage,
            'raw_response': raw,
            'model': raw.get('model', self.model),
        }
        encoded = json.dumps(data, ensure_ascii=False)
        if any(k in encoded for k in self.keys):
            raise PipelineError('credential_echo_rejected')
        save_reply(receipt_path, data, self.keys[0])
        return parse_reply(data)


def resolve_review_config(job=None, *, mutate_env: bool = False) -> tuple[str, str, list[str], str]:
    """Select independent reviewer (provider, base_url, api_keys, model) distinct from the builder Agent."""
    from ..native_worker.key_pool_adapter import active_pool
    if active_pool.get() is not None:
        actor = active_pool.get().actor('review')
        return actor.provider, actor.base_url, actor.keys, actor.model
    spec = _configured_spec('review', job)
    if spec is not None:
        if not spec[2]:
            raise ValueError('independent reviewer credentials unavailable')
        agent = inspect_agent_spec(job)
        if (spec[1], spec[3]) == (agent[1], agent[3]):
            raise ValueError('independent reviewer model must differ from builder agent')
        return spec[:4]
    if mutate_env:
        agent_provider, cfg = configure_model(job)
        agent_model = cfg.model
    else:
        agent_provider, _, _, agent_model = inspect_agent_spec(job)

    explicit_prov = os.environ.get('IMAGE2PPT_REVIEW_PROVIDER', '').strip()
    explicit_model = os.environ.get('IMAGE2PPT_REVIEW_MODEL', '').strip()

    if explicit_prov:
        if explicit_prov not in SUPPORTED_PROVIDERS:
            raise ValueError('unsupported independent review provider')
        rev_prov = explicit_prov
        if rev_prov == 'moma':
            rev_keys = moma_api_keys()
            rev_base = os.environ.get('MOMA_BASE_URL') or MOMA_BASE_URL
            rev_model = explicit_model or DEFAULT_MOMA_MODEL
        elif rev_prov == 'deepseek':
            k = deepseek_api_key()
            rev_keys = [k] if k else []
            rev_base = os.environ.get('DEEPSEEK_BASE_URL') or DEEPSEEK_BASE_URL
            raw_m = explicit_model or DEFAULT_DEEPSEEK_MODEL
            rev_model = DEEPSEEK_MODEL_ALIASES.get(raw_m, raw_m)
        else:
            k = os.environ.get('OPENCODE_GO_API_KEY') or (os.environ.get('IMAGE2PPT_AGENT_API_KEY') if agent_provider == 'opencode_go' else '')
            rev_keys = [k] if k else []
            rev_base = os.environ.get('OPENCODE_GO_BASE_URL') or GO_BASE_URL
            raw_m = explicit_model or 'hy4'
            rev_model = GO_MODEL_ALIASES.get(raw_m, raw_m)
    else:
        ds_k = deepseek_api_key()
        mm_keys = moma_api_keys()
        go_k = os.environ.get('OPENCODE_GO_API_KEY') or (os.environ.get('IMAGE2PPT_AGENT_API_KEY') if agent_provider == 'opencode_go' else '')
        if agent_provider == 'deepseek' and mm_keys:
            rev_prov = 'moma'
            rev_base = os.environ.get('MOMA_BASE_URL') or MOMA_BASE_URL
            rev_keys = mm_keys
            rev_model = explicit_model or DEFAULT_MOMA_MODEL
        elif agent_provider == 'moma' and ds_k:
            rev_prov = 'deepseek'
            rev_base = os.environ.get('DEEPSEEK_BASE_URL') or DEEPSEEK_BASE_URL
            rev_keys = [ds_k]
            raw_m = explicit_model or DEFAULT_DEEPSEEK_MODEL
            rev_model = DEEPSEEK_MODEL_ALIASES.get(raw_m, raw_m)
        elif agent_provider == 'opencode_go' and go_k:
            rev_prov = 'opencode_go'
            rev_base = os.environ.get('OPENCODE_GO_BASE_URL') or GO_BASE_URL
            rev_keys = [go_k]
            raw_m = explicit_model or 'hy4'
            rev_model = GO_MODEL_ALIASES.get(raw_m, raw_m)
        elif agent_provider == 'moma' and mm_keys:
            rev_prov = 'moma'
            rev_base = os.environ.get('MOMA_BASE_URL') or MOMA_BASE_URL
            rev_keys = mm_keys
            rev_model = explicit_model or (DEFAULT_MOMA_MODEL if agent_model != DEFAULT_MOMA_MODEL else 'deepseek-v4.1-flash')
        else:
            raise ValueError('independent reviewer credentials unavailable')

    if not rev_keys:
        raise ValueError('independent reviewer credentials unavailable')
    if rev_prov == agent_provider and rev_model == agent_model:
        raise ValueError('independent reviewer model must differ from builder agent')
    return rev_prov, rev_base, rev_keys, rev_model


def has_independent_vlm_reviewer(job=None) -> bool:
    """Return True only when an independent multimodal VLM reviewer is actually configured."""
    from ..native_worker.key_pool_adapter import active_pool
    pool = active_pool.get()
    if pool is not None:
        return bool(pool.keys['review'] and pool.config.get('reviewModel') and
                    (pool.config.get('reviewModel'), pool.config.get('reviewBaseUrl')) !=
                    (pool.config.get('visionModel'), pool.config.get('visionBaseUrl')))
    try:
        rev_prov, _, rev_keys, _ = resolve_review_config(job, mutate_env=False)
    except ValueError:
        return False
    if not rev_keys:
        return False
    if active_config.get() is None and rev_prov == 'deepseek' and not os.environ.get('IMAGE2PPT_REVIEW_PROVIDER', '').strip():
        return False
    return True


def review_actor(job, session: str):
    from ..native_worker.key_pool_adapter import active_pool
    pool = active_pool.get()
    if pool is not None:
        actor = pool.actor('review')
        return actor.provider, actor.model, actor
    spec = _configured_spec('review', job)
    if spec is not None:
        resolve_review_config(job, mutate_env=False)
        actor = _configured_actor(spec, session)
        return actor.provider, actor.model, actor
    prov, base_url, keys, model = resolve_review_config(job, mutate_env=False)
    thinking_mode = 'thinking' if prov in ('deepseek', 'opencode_go') else 'enable_thinking'
    return prov, model, OpenAICompatReviewer(
        provider=prov,
        base_url=base_url,
        api_keys=keys,
        model=model,
        session=session,
        thinking_mode=thinking_mode,
    )


def resolve_vision_spec(job=None) -> tuple[str, str, list[str], str]:
    """Resolve dedicated multimodal vision (provider, base_url, api_keys, model_id).

    DeepSeek text models are never automatically routed to multimodal vision calls.
    """
    spec = _configured_spec('vision', job)
    if spec is not None:
        if not spec[2]:
            raise VisionUnavailable('no_vision_model')
        return spec[:4]
    request = _read_request(job)
    agent_provider = request.get('agent_inference_provider') or os.environ.get('IMAGE2PPT_AGENT_PROVIDER', 'moma')
    explicit_prov = os.environ.get('IMAGE2PPT_VISION_PROVIDER', '').strip()
    explicit_model = os.environ.get('IMAGE2PPT_VISION_MODEL', '').strip()

    if explicit_prov:
        if explicit_prov == 'deepseek' or explicit_prov not in SUPPORTED_PROVIDERS:
            raise VisionUnavailable('no_vision_model')
        if explicit_prov == 'moma':
            keys = moma_api_keys()
            if not keys:
                raise VisionUnavailable('no_vision_model')
            return 'moma', (os.environ.get('MOMA_BASE_URL') or MOMA_BASE_URL), keys, (explicit_model or DEFAULT_MOMA_MODEL)
        key = os.environ.get('OPENCODE_GO_API_KEY') or (os.environ.get('IMAGE2PPT_AGENT_API_KEY') if agent_provider == 'opencode_go' else '')
        if not key:
            raise VisionUnavailable('no_vision_model')
        raw_m = explicit_model or DEFAULT_GO_MODEL
        return 'opencode_go', (os.environ.get('OPENCODE_GO_BASE_URL') or GO_BASE_URL), [key], GO_MODEL_ALIASES.get(raw_m, raw_m)

    mm_keys = moma_api_keys()
    if mm_keys:
        req_model = str(request.get('agent_model') or os.environ.get('IMAGE2PPT_AGENT_MODEL') or '').strip()
        if req_model and 'deepseek' in req_model.lower():
            req_model = ''
        model = explicit_model or req_model or os.environ.get('MOMA_MODEL') or DEFAULT_MOMA_MODEL
        return 'moma', (os.environ.get('MOMA_BASE_URL') or MOMA_BASE_URL), mm_keys, model

    if agent_provider == 'opencode_go':
        go_key = os.environ.get('IMAGE2PPT_AGENT_API_KEY') or os.environ.get('OPENCODE_GO_API_KEY') or ''
        if go_key:
            raw_m = explicit_model or request.get('agent_model') or os.environ.get('IMAGE2PPT_AGENT_MODEL') or DEFAULT_GO_MODEL
            return 'opencode_go', (os.environ.get('OPENCODE_GO_BASE_URL') or GO_BASE_URL), [go_key], GO_MODEL_ALIASES.get(raw_m, raw_m)

    raise VisionUnavailable('no_vision_model')


def has_vision_model(job=None, *, role: str = 'vision') -> bool:
    """Return True when a multimodal vision model is configured for image inspection."""
    from ..native_worker.key_pool_adapter import active_pool
    pool = active_pool.get()
    if pool is not None:
        return bool(pool.keys.get({'blueprint': 'vision', 'crop_review': 'review', 'agent': 'vision'}.get(role, role)))
    try:
        spec = _configured_spec(role, job)
        if spec is not None:
            return bool(spec[2])
        resolve_vision_spec(job)
        return True
    except (VisionUnavailable, ValueError):
        return False


def vision_actor(job=None, *, role='vision') -> OpenAICompatReviewer:
    """Return an OpenAICompatReviewer pinned to a multimodal-capable vision provider."""
    from ..native_worker.key_pool_adapter import active_pool
    pool = active_pool.get()
    if pool is not None:
        return pool.actor({'blueprint': 'vision', 'crop_review': 'review', 'agent': 'vision'}.get(role, role))
    spec = _configured_spec(role, job)
    if spec is not None:
        return _configured_actor(spec, str(job or role))
    prov, base_url, keys, model = resolve_vision_spec(job)
    thinking_mode = 'thinking' if prov == 'opencode_go' else 'enable_thinking'
    session = Path(job).name if job is not None else 'vision'
    return OpenAICompatReviewer(
        provider=prov,
        base_url=base_url,
        api_keys=keys,
        model=model,
        session=f'vision-{session}',
        thinking_mode=thinking_mode,
    )


def planning_actor(job):
    from ..native_worker.key_pool_adapter import active_pool
    if active_pool.get() is not None:
        return active_pool.get().actor('vision')
    spec = _configured_spec('agent', job)
    if spec is not None:
        return _configured_actor(spec, Path(job).name if job is not None else 'agent')
    from ..parallel_provider import Planner, Reviewer
    from ..go_provider import GoProvider
    selected, cfg = configure_model(job)
    if selected == 'opencode_go':
        class GoAgentPlanner:
            # Reuse the receipted Go transport for planning under this Agent's job.
            ask = GoProvider.ask
            ask_receipted = Reviewer.ask_receipted

            def __init__(self):
                self.key = cfg.api_key
                self.model = cfg.model
                self.base_url = cfg.base_url
                self.session = Path(job).name

        return GoAgentPlanner()
    if selected == 'deepseek':
        return OpenAICompatReviewer(
            provider='deepseek',
            base_url=cfg.base_url,
            api_keys=[cfg.api_key],
            model=cfg.model,
            session=Path(job).name,
            thinking_mode='thinking',
        )
    keys = moma_api_keys()
    if len(keys) > 1:
        return OpenAICompatReviewer(
            provider='moma',
            base_url=cfg.base_url,
            api_keys=keys,
            model=cfg.model,
            session=Path(job).name,
            thinking_mode='enable_thinking',
        )
    return Planner(cfg)
