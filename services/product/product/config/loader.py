"""Layered configuration loading without process environment mutation."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Mapping
from .schema import Image2PPTConfig

ROOT = Path(__file__).resolve().parents[4]
active_config: ContextVar[Image2PPTConfig | None] = ContextVar('image2ppt_active_config', default=None)


@contextmanager
def config_scope(cfg: Image2PPTConfig):
    token = active_config.set(cfg)
    try:
        yield cfg
    finally:
        active_config.reset(token)


def _merge(base, overlay):
    result = deepcopy(base)
    for key, value in overlay.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_config(override: Image2PPTConfig | dict | str | Path | None = None, *,
                env: Mapping[str, str] | None = None, load_local_file: bool = True,
                use_dpapi_fallback: bool = False, worker_defaults: bool = False) -> Image2PPTConfig:
    environment = dict(os.environ if env is None else env)
    data = Image2PPTConfig().model_dump()
    default = ROOT / 'configs/default.json'
    if default.is_file():
        data = _merge(data, _read(default))
    # RuoYi historically skips VLM review unless explicitly configured. Apply
    # this below local files and environment, never on an explicit base object.
    if worker_defaults:
        data['synthesis']['run_vlm_review'] = False
    if load_local_file:
        legacy_file = ROOT / '.runtime/parallel-services.json'
        if legacy_file.is_file():
            legacy = _read(legacy_file)
            for old_name, service in {'layerd': 'layerd', 'layout': 'pp_doclayout',
                    'lama': 'big_lama', 'unlimited_svg': 'unlimited_svg', 'sam': 'sam'}.items():
                url = (legacy.get(old_name) or {}).get('url')
                if url:
                    data['services'][service]['url'] = url
            if legacy.get('ocr_manifest'):
                data['services']['ocr']['manifest_path'] = legacy['ocr_manifest']
            for old_name, field in {'model': 'model_dir', 'python': 'python_bin',
                                    'python_path': 'pythonpath'}.items():
                value = (legacy.get('matting') or {}).get(old_name)
                if value:
                    data['services']['rmbg_matting'][field] = value
        local = Path(environment.get('IMAGE2PPT_CONFIG', ROOT / 'configs/local.json'))
        if local.is_file():
            data = _merge(data, _read(local))
    dotenv = Path(environment.get('IMAGE2PPT_ENV_FILE', ROOT / '.env'))
    if dotenv.is_file():
        from dotenv import dotenv_values
        environment = {**{key: value for key, value in dotenv_values(dotenv).items() if value is not None}, **environment}
    if use_dpapi_fallback and not environment.get('OPENCODE_GO_API_KEY'):
        profile_path = environment.get('IMAGE2PPT_OPENCODE_PROFILE')
        if profile_path:
            # Run the existing legacy loader in a child process: its environment
            # writes must never affect concurrent jobs in this process.
            import subprocess
            import sys
            child_env = dict(environment)
            child_env['PYTHONPATH'] = str(ROOT / 'services/product')
            code = ('import os,sys; from product.go_provider import load_profile; '
                    'load_profile(sys.argv[1]); '
                    'print(os.environ["OPENCODE_GO_API_KEY"])')
            result = subprocess.run([sys.executable, '-c', code, profile_path],
                env=child_env, capture_output=True, text=True, timeout=30,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode:
                raise RuntimeError('OpenCode Go credential unavailable')
            environment['OPENCODE_GO_API_KEY'] = result.stdout.strip()
    for provider, prefix in {'moma': 'MOMA', 'deepseek': 'DEEPSEEK', 'opencode_go': 'OPENCODE_GO',
            'openai': 'OPENAI', 'dashscope': 'DASHSCOPE', 'openrouter': 'OPENROUTER',
            'gemini_openai': 'GEMINI', 'custom': 'CUSTOM_VLM'}.items():
        profile = data['providers'][provider]
        key_names = [prefix + '_API_KEY', prefix + '_API_KEYS']
        if provider == 'moma':
            key_names += ['MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2']
        if any(name in environment for name in key_names):
            profile['api_keys'] = list(dict.fromkeys(part.strip() for name in key_names
                for part in re.split(r'[,;\r\n]+', environment.get(name, '')) if part.strip()))
        for suffix, field in (('_BASE_URL', 'base_url'), ('_MODEL', 'default_model')):
            if prefix + suffix in environment:
                profile[field] = environment[prefix + suffix]
    for prefix, roles in (('VISION', ('blueprint', 'crop_review')), ('AGENT', ('agent',)), ('REVIEW', ('review',))):
        for role in roles:
            for suffix, field in (('PROVIDER', 'provider'), ('MODEL', 'model')):
                name = 'IMAGE2PPT_' + prefix + '_' + suffix
                if name in environment:
                    if data['models'].get(role) is None:
                        data['models'][role] = {'provider': 'moma', 'model': ''}
                    data['models'][role][field] = environment[name]
    if environment.get('IMAGE2PPT_AGENT_API_KEY'):
        profile = data['providers'][data['models']['agent']['provider']]
        existing = [key.get_secret_value() if hasattr(key, 'get_secret_value') else key for key in profile['api_keys']]
        profile['api_keys'] = list(dict.fromkeys([environment['IMAGE2PPT_AGENT_API_KEY'], *existing]))
    for name, service in {'LAYERD_URL': 'layerd', 'UNLIMITED_SVG_URL': 'unlimited_svg', 'BIG_LAMA_URL': 'big_lama',
                          'IMAGE2PPT_LAYOUT_URL': 'pp_doclayout', 'IMAGE2PPT_SAM_URL': 'sam'}.items():
        if name in environment:
            data['services'][service]['url'] = environment[name]
    for name, field in {'IMAGE2PPT_MATTING_MODEL': 'model_dir', 'IMAGE2PPT_MATTING_PYTHON': 'python_bin',
                        'IMAGE2PPT_MATTING_PYTHONPATH': 'pythonpath'}.items():
        if name in environment:
            data['services']['rmbg_matting'][field] = environment[name]
    if 'IMAGE2PPT_OCR_MANIFEST' in environment:
        data['services']['ocr']['manifest_path'] = environment['IMAGE2PPT_OCR_MANIFEST']
    if 'IMAGE2PPT_ALLOW_HTTP_CUSTOM_BASE_URL' in environment:
        data['services']['allow_http_custom_base_url'] = environment['IMAGE2PPT_ALLOW_HTTP_CUSTOM_BASE_URL'].lower() in ('true', '1', 'yes')
    if 'IMAGE2PPT_VLM_CONCURRENCY' in environment:
        try:
            data['models']['vlm_concurrency'] = int(environment['IMAGE2PPT_VLM_CONCURRENCY'])
        except ValueError:
            pass
    for field in ('max_svg_candidates', 'max_svg_single_retries', 'svg_single_max_tokens', 'max_office_renders'):
        name = 'IMAGE2PPT_' + field.upper()
        if name in environment:
            try:
                data['synthesis'][field] = int(environment[name])
            except ValueError:
                pass
    for field in ('run_vlm_review', 'use_matting', 'fit_spacing'):
        name = 'IMAGE2PPT_' + field.upper()
        if name in environment:
            data['synthesis'][field] = environment[name].lower() in ('true', '1', 'yes')
    if override is not None:
        overlay = override.model_dump() if isinstance(override, Image2PPTConfig) else override
        data = _merge(data, _read(overlay) if isinstance(overlay, (str, Path)) else overlay)
    return Image2PPTConfig.model_validate(data)


def current_config() -> Image2PPTConfig:
    return active_config.get() or load_config()
