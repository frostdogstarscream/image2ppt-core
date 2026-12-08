"""Central credential redaction for configuration and runtime errors."""
from contextvars import ContextVar
import hashlib
import json
import os
import re
from typing import Iterable

active_config = ContextVar('image2ppt_active_config', default=None)
active_pool = ContextVar('native_worker_key_pool', default=None)

SECRET_ENV_VARS = tuple(prefix + suffix for prefix in (
    'MOMA', 'DEEPSEEK', 'OPENCODE_GO', 'OPENAI', 'DASHSCOPE', 'OPENROUTER', 'GEMINI', 'CUSTOM_VLM')
    for suffix in ('_API_KEY', '_API_KEYS')) + (
    'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2', 'PLANNER_API_KEY', 'IMAGE2PPT_AGENT_API_KEY',
    'VISION_LLM_API_KEY', 'VISION_LAYER_API_KEY', 'IMAGE2PPT_OPENCODE_PASSWORD', 'OPENCODE_PASSWORD',
    'OPENCODE_SERVER_PASSWORD', 'IMAGE2PPT_PRODUCT_TOKEN', 'IMAGE2PPT_OFFICE_WORKER_TOKEN')


def secret_fingerprint(secret: str) -> str:
    return 'sha256:' + hashlib.sha256(secret.encode('utf-8')).hexdigest()[:8]


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    secrets = list(extra_secrets)
    cfg, pool = active_config.get(), active_pool.get()
    if cfg is not None:
        secrets.extend(cfg.all_raw_secrets())
    if pool is not None:
        secrets.extend(pool.secrets)
    for name in SECRET_ENV_VARS:
        secrets.extend(re.split(r'[,;\r\n]+', os.environ.get(name, '')))
    variants = {variant for secret in secrets if secret
                for variant in (secret, json.dumps(secret)[1:-1])}
    for secret in sorted(variants, key=len, reverse=True):
        text = text.replace(secret, '[REDACTED]')
    return text
