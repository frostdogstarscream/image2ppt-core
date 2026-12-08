"""Unified local diagnostics and native reconstruction entry point."""
from __future__ import annotations
from ..emit.compiler_bridge import resolve_render_backend
from .deck_runner import reconstruct_deck_native

import argparse
import json
from pathlib import Path

import httpx

from ...config import load_config, config_scope, redact_secrets, validate_provider_base_url
from ...config.loader import ROOT
from ...vlm_provider import SUPPORTED_PROVIDERS


def _configuration(args):
    cfg = load_config(args.config)
    provider = args.provider or cfg.models.agent.provider
    profile = cfg.providers[provider]
    if args.base_url:
        profile.base_url = validate_provider_base_url(args.base_url,
            allow_http=cfg.services.allow_http_custom_base_url)
    if args.model:
        profile.default_model = args.model
    if getattr(args, 'api_key', None):
        from pydantic import SecretStr
        profile.api_keys = [SecretStr(args.api_key)]
    if args.provider or args.base_url or args.model or getattr(args, 'api_key', None):
        for role in ('agent', 'blueprint', 'crop_review'):
            binding = getattr(cfg.models, role)
            binding.provider = provider
            binding.model = args.model or profile.default_model
    if getattr(args, 'no_vlm_review', False):
        cfg.synthesis.run_vlm_review = False
    if getattr(args, 'no_matting', False):
        cfg.synthesis.use_matting = False
    for argument, field in (('max_svg', 'max_svg_candidates'), ('max_office_renders', 'max_office_renders')):
        value = getattr(args, argument, None)
        if value is not None:
            if value < 0:
                raise ValueError('Budgets must be nonnegative')
            setattr(cfg.synthesis, field, value)
    if getattr(args, 'vlm_concurrency', None) is not None:
        if args.vlm_concurrency < 1:
            raise ValueError('Concurrency must be positive')
        cfg.models.vlm_concurrency = args.vlm_concurrency
    return cfg


def _doctor(cfg):
    services = {}
    with httpx.Client(timeout=1.5, trust_env=False, follow_redirects=False) as client:
        for name in ('layerd', 'unlimited_svg', 'big_lama', 'pp_doclayout', 'sam'):
            service = getattr(cfg.services, name)
            if not service.enabled:
                continue
            reachable = False
            from urllib.parse import urlsplit, urlunsplit
            parts = urlsplit(service.url)
            origin = urlunsplit((parts.scheme, parts.netloc, '', '', ''))
            for route in ('/ready', '/health'):
                try:
                    reachable = client.get(origin + route).is_success
                except httpx.HTTPError:
                    pass
                if reachable:
                    break
            services[name] = {'reachable': reachable, 'url': service.url}
    return {'config': cfg.redacted_dict(), 'services': services,
        'compiler': (ROOT / 'scripts/compile.mjs').is_file(),
        'render_backend': resolve_render_backend('auto')}


def _inputs(items):
    paths = []
    extensions = {'.png', '.jpg', '.jpeg', '.webp'}
    for item in items:
        path = Path(item).resolve()
        candidates = sorted(path.iterdir(), key=lambda value: value.name) if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in extensions and candidate not in paths:
                paths.append(candidate)
        if not path.exists():
            raise ValueError('Input path does not exist')
    if not paths:
        raise ValueError('No PNG, JPG, JPEG or WebP inputs found')
    return paths


def _build(args, cfg):
    from ... import scorecard
    inputs = _inputs(args.input)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = reconstruct_deck_native(inputs, output, config=cfg)
    pptx = Path(result.get('pptx') or output / 'result.pptx')
    renders = result.get('renders', [])
    pages = result.get('pages', [])
    scores = []
    for index, source in enumerate(inputs, 1):
        render = Path(renders[index - 1]) if index <= len(renders) else None
        if index <= len(pages):
            source = Path(pages[index - 1].get('source', source))
        if pptx.is_file() and render is not None and render.is_file():
            scores.append({'page': index, 'scorecard': scorecard.score_page(source, pptx,
                render_path=render, slide=index)})
        else:
            scores.append({'page': index, 'status': 'NOT_SCORED', 'reason': 'Missing PPTX or matched render'})
    report = {'config': cfg.redacted_dict(), 'result': result, 'pages': scores}
    encoded = redact_secrets(json.dumps(report, ensure_ascii=False, indent=2, default=str), cfg.all_raw_secrets())
    (output / 'audit_summary.json').write_text(encoded + '\n', encoding='utf-8')
    return json.loads(encoded)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Native editable slide reconstruction')
    commands = parser.add_subparsers(dest='command', required=True)
    doctor = commands.add_parser('doctor', help='Inspect configuration and local services')
    build = commands.add_parser('build', help='Reconstruct images as an editable deck')
    for command in (doctor, build):
        command.add_argument('--config', type=Path)
        command.add_argument('--provider', choices=SUPPORTED_PROVIDERS)
        command.add_argument('--base-url')
        command.add_argument('--model')
        command.add_argument('--json', action='store_true')
    build.add_argument('--input', nargs='+', required=True)
    build.add_argument('--output', required=True)
    build.add_argument('--api-key')
    build.add_argument('--no-vlm-review', action='store_true')
    build.add_argument('--no-matting', action='store_true')
    build.add_argument('--max-svg', type=int)
    build.add_argument('--vlm-concurrency', type=int)
    build.add_argument('--max-office-renders', type=int)
    args = parser.parse_args(argv)
    cfg = None
    try:
        cfg = _configuration(args)
        with config_scope(cfg):
            report = _doctor(cfg) if args.command == 'doctor' else _build(args, cfg)
            if args.json:
                print(redact_secrets(json.dumps(report, ensure_ascii=False, default=str)))
            elif args.command == 'doctor':
                print(f"Compiler: {report['compiler']}; render backend: {report['render_backend']}")
                for name, service in report['services'].items():
                    print(f"{name}: {'ready' if service['reachable'] else 'unreachable'}")
            else:
                print(redact_secrets(f"Built {len(report['pages'])} slides; audit: {Path(args.output) / 'audit_summary.json'}"))
        return 0
    except Exception as exc:
        secrets = cfg.all_raw_secrets() if cfg is not None else []
        secrets.append(getattr(args, 'api_key', None) or '')
        print(redact_secrets(f'{type(exc).__name__}: {exc}', secrets))
        return 1
