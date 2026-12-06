"""Central credential redaction for configuration and runtime errors."""
import hashlib
import os
import re
from typing import Iterable

SECRET_ENV_VARS = ('MOMA_API_KEY', 'MOMA_API_KEYS', 'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2',
    'DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'DASHSCOPE_API_KEY', 'OPENROUTER_API_KEY',
    'GEMINI_API_KEY', 'OPENCODE_GO_API_KEY', 'PLANNER_API_KEY', 'IMAGE2PPT_AGENT_API_KEY', 'CUSTOM_VLM_API_KEY')


def secret_fingerprint(secret: str) -> str:
    return 'sha256:' + hashlib.sha256(secret.encode('utf-8')).hexdigest()[:8]


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    from .loader import active_config
    from ..native_worker.key_pool_adapter import active_pool
    secrets = list(extra_secrets)
    cfg, pool = active_config.get(), active_pool.get()
    if cfg is not None:
        secrets.extend(cfg.all_raw_secrets())
    if pool is not None:
        secrets.extend(pool.secrets)
    for name in SECRET_ENV_VARS:
        secrets.extend(re.split(r'[,;\r\n]+', os.environ.get(name, '')))
    for secret in sorted(set(filter(None, secrets)), key=len, reverse=True):
        text = text.replace(secret, '[REDACTED]')
    return text
