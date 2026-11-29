"""Deck-level multimodal VLM overview & shared cross-page style/component inventory.

Runs at most once per deck (cached & lock-coordinated under `.runtime/deck-context/<deck_key>/`)
so multi-job benchmarks (or >=3-page production decks) share a consistent `DeckStyleInventory/1`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Literal

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from ..materialize import write
from ..parallel_config import ROOT
from ..parallel_store import Store, key
from .provider import VisionUnavailable, format_vlm_error, resolve_vision_spec, vision_actor

SCHEMA = 'DeckStyleInventory/1'
DEFAULT_CELL_SIZE = (640, 360)
DEFAULT_COLS = 3
PENDING_TTL_SECONDS = 600.0
DEFAULT_POLL_INTERVAL = 5.0
DEFAULT_WAIT_TIMEOUT = 180.0


class DeckPageRole(BaseModel):
    model_config = ConfigDict(extra='ignore')
    deck_page: int
    role: Literal['cover', 'agenda', 'section', 'content', 'ui_showcase', 'closing']


class DeckTemplateElement(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id: str
    kind: Literal['logo', 'header_bar', 'footer', 'title_band', 'page_number', 'watermark']
    pages: list[int] = Field(default_factory=list)
    bbox_norm: list[float] = Field(min_length=4, max_length=4)
    treatment: Literal['preserve_raster', 'native_shape', 'native_text']


class DeckComponentSpec(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id: str
    kind: Literal[
        'card', 'ribbon', 'title_bar', 'badge', 'kpi_tile',
        'list_panel', 'embedded_ui', 'photo_frame', 'background_scenery',
    ]
    pages: list[int] = Field(default_factory=list)
    split_rule: Literal['native_container_with_children', 'single_picture', 'keep_in_plate']
    group_rule: Literal['group_with_children', 'no_group']
    fill_hint: str | None = None
    description: str = ''


class DeckPalette(BaseModel):
    model_config = ConfigDict(extra='ignore')
    primary: str = ''
    accents: list[str] = Field(default_factory=list)
    text_dark: str = ''
    text_light: str = ''


class DeckTypeScaleItem(BaseModel):
    model_config = ConfigDict(extra='ignore')
    role: str
    approx_px: float


class DeckOverviewReply(BaseModel):
    model_config = ConfigDict(extra='ignore')
    pages: list[DeckPageRole] = Field(default_factory=list, max_length=64)
    template_elements: list[DeckTemplateElement] = Field(default_factory=list, max_length=40)
    components: list[DeckComponentSpec] = Field(default_factory=list, max_length=60)
    palette: DeckPalette = Field(default_factory=DeckPalette)
    type_scale: list[DeckTypeScaleItem] = Field(default_factory=list, max_length=16)


def compute_deck_key(sha256_list: list[str]) -> str:
    """Deterministic 16-hex deck identifier from ordered source sha256 values."""
    joined = '|'.join(str(s).strip().lower() for s in sha256_list)
    return hashlib.sha256(joined.encode('utf-8')).hexdigest()[:16]


def deck_context_root(base_root: Path | None = None) -> Path:
    return (base_root or ROOT) / '.runtime' / 'deck-context'


def _empty_overview(
    deck_key: str,
    *,
    deck_status: str,
    vlm_status: str,
    vlm_error: str | None = None,
    model: str | None = None,
) -> dict:
    return {
        'schema': SCHEMA,
        'deck_key': deck_key,
        'model': model,
        'deck_status': deck_status,
        'vlm_status': vlm_status,
        'vlm_error': vlm_error,
        'pages': [],
        'template_elements': [],
        'components': [],
        'palette': {'primary': '', 'accents': [], 'text_dark': '', 'text_light': ''},
        'type_scale': [],
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def find_deck_context(job: Path | str, *, context_root: Path | None = None) -> dict | None:
    """Match a job's uploaded original images to a registered deck, or self-form a >=3p deck."""
    job_dir = Path(job)
    req_file = job_dir / 'request.json'
    if not req_file.is_file():
        return None
    req = json.loads(req_file.read_text('utf8'))
    orig_inputs = req.get('original_inputs') or []
    sources = req.get('sources') or []

    job_shas: list[str] = []
    if orig_inputs:
        for item in orig_inputs:
            s = str(item.get('sha256') or '').strip().lower()
            if s:
                job_shas.append(s)
    if not job_shas and sources:
        for src_name in sources:
            p = job_dir / 'inputs' / str(src_name)
            if p.is_file():
                job_shas.append(_file_sha256(p))
    if not job_shas:
        return None

    # 1. Check registered deck directories (all pages of this job must belong to the SAME deck)
    ctx_root = context_root if context_root is not None else deck_context_root()
    if ctx_root.is_dir():
        for deck_json in sorted(ctx_root.glob('*/deck.json')):
            try:
                manifest = json.loads(deck_json.read_text('utf8'))
                if manifest.get('schema') != 'DeckContext/1':
                    continue
                pages_meta = manifest.get('pages') or []
                sha_to_page = {
                    str(p.get('sha256') or '').strip().lower(): int(p['deck_page'])
                    for p in pages_meta
                    if p.get('sha256') and p.get('deck_page') is not None
                }
                if all(s in sha_to_page for s in job_shas):
                    deck_dir = deck_json.parent
                    resolved_pages = []
                    for p in sorted(pages_meta, key=lambda x: int(x['deck_page'])):
                        img_p = deck_dir / str(p['file'])
                        if not img_p.is_file():
                            resolved_pages = []
                            break
                        resolved_pages.append({
                            'deck_page': int(p['deck_page']),
                            'sha256': str(p['sha256']).lower(),
                            'file': str(p['file']),
                            'path': str(img_p),
                        })
                    if resolved_pages:
                        page_mapping = {idx + 1: sha_to_page[s] for idx, s in enumerate(job_shas)}
                        return {
                            'schema': 'DeckContext/1',
                            'deck_key': str(manifest.get('deck_key') or deck_dir.name),
                            'deck_dir': str(deck_dir),
                            'registered': True,
                            'pages': resolved_pages,
                            'page_mapping': page_mapping,
                        }
            except Exception:
                continue

    # 2. Fallback: native multi-page job (>=3 pages) forms its own deck locally inside job cache
    if len(sources) >= 3:
        deck_key = compute_deck_key(job_shas)
        deck_dir = job_dir / 'cache' / 'deck-context' / deck_key
        resolved_pages = []
        for idx, src_name in enumerate(sources, 1):
            img_p = job_dir / 'inputs' / str(src_name)
            if not img_p.is_file():
                return None
            sha = job_shas[idx - 1] if idx - 1 < len(job_shas) else _file_sha256(img_p)
            resolved_pages.append({
                'deck_page': idx,
                'sha256': sha,
                'file': str(src_name),
                'path': str(img_p),
            })
        return {
            'schema': 'DeckContext/1',
            'deck_key': deck_key,
            'deck_dir': str(deck_dir),
            'registered': False,
            'pages': resolved_pages,
            'page_mapping': {idx: idx for idx in range(1, len(sources) + 1)},
        }

    return None


def build_contact_sheet(
    pages: list[dict | Path | str],
    output_path: Path | None = None,
    *,
    cols: int = DEFAULT_COLS,
    cell_size: tuple[int, int] = DEFAULT_CELL_SIZE,
) -> Image.Image:
    """Deterministically tile deck pages into a 3-column contact sheet with corner page badges."""
    if not pages:
        raise ValueError('contact sheet requires at least 1 page')
    cell_w, cell_h = int(cell_size[0]), int(cell_size[1])
    n_pages = len(pages)
    cols = max(1, min(int(cols), n_pages))
    rows = int(math.ceil(n_pages / float(cols)))

    canvas = Image.new('RGB', (cols * cell_w, rows * cell_h), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, entry in enumerate(pages):
        if isinstance(entry, dict):
            page_no = int(entry.get('deck_page', idx + 1))
            img_path = Path(entry['path'])
        else:
            page_no = idx + 1
            img_path = Path(entry)
        r = idx // cols
        c = idx % cols
        ox, oy = c * cell_w, r * cell_h

        with Image.open(img_path) as raw_im:
            im = raw_im.convert('RGB')
            sw, sh = im.size
            scale = min((cell_w - 8) / max(1.0, float(sw)), (cell_h - 8) / max(1.0, float(sh)))
            nw = max(1, int(round(sw * scale)))
            nh = max(1, int(round(sh * scale)))
            thumb = im.resize((nw, nh), Image.Resampling.LANCZOS)

        px = ox + (cell_w - nw) // 2
        py = oy + (cell_h - nh) // 2
        canvas.paste(thumb, (px, py))
        draw.rectangle([ox + 2, oy + 2, ox + cell_w - 3, oy + cell_h - 3], outline=(72, 82, 98), width=2)

        label = f'P{page_no:02d}'
        bx0, by0 = ox + 8, oy + 8
        draw.rectangle([bx0, by0, bx0 + 38, by0 + 18], fill=(15, 23, 42), outline=(96, 165, 250), width=1)
        draw.text((bx0 + 6, by0 + 3), label, fill=(248, 250, 252), font=font)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_name(f'{output_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.png')
        canvas.save(tmp, format='PNG', optimize=False, compress_level=6)
        try:
            os.replace(tmp, output_path)
        except PermissionError:
            if output_path.is_file():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            else:
                raise
    return canvas


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.json')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _acquire_pending_lock(pending_file: Path, model: str | None) -> bool:
    fd = os.open(pending_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        payload = json.dumps(
            {'pid': os.getpid(), 'tid': threading.get_ident(), 'started_at': time.time(), 'model': model},
            ensure_ascii=False,
        ).encode('utf-8')
        os.write(fd, payload)
    finally:
        os.close(fd)
    return True


def ensure_deck_overview(
    state,
    deck: dict,
    *,
    use_vlm: bool = True,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT,
) -> dict:
    """Return cached or freshly inferred `DeckStyleInventory/1` with cross-job lock coordination."""
    deck_key = str(deck['deck_key'])
    deck_dir = Path(deck['deck_dir'])

    try:
        prov, _, _, model = resolve_vision_spec(state.job)
    except VisionUnavailable as exc:
        err_msg = format_vlm_error(exc)
        return _empty_overview(
            deck_key,
            deck_status='UNAVAILABLE:no_vision_model',
            vlm_status='UNAVAILABLE:no_vision_model',
            vlm_error=err_msg,
            model=None,
        )

    model_slug = re.sub(r'[^A-Za-z0-9._-]+', '_', f'{prov}_{model}').strip('_') or 'default'
    cache_file = deck_dir / f'overview-{model_slug}.json'
    pending_file = deck_dir / f'overview-{model_slug}.pending'

    if cache_file.is_file():
        cached = json.loads(cache_file.read_text('utf-8'))
        cached['deck_status'] = 'CACHED'
        cached['vlm_status'] = 'CACHED'
        return cached

    if not use_vlm:
        return _empty_overview(deck_key, deck_status='SKIPPED', vlm_status='SKIPPED', model=model)

    # Coordinate concurrent group jobs/threads via atomic O_EXCL .pending lock before contact sheet build
    owns_lock = False
    try:
        deck_dir.mkdir(parents=True, exist_ok=True)
        try:
            owns_lock = _acquire_pending_lock(pending_file, model)
        except FileExistsError:
            try:
                age = time.time() - pending_file.stat().st_mtime
            except OSError:
                age = 0.0
            if age >= PENDING_TTL_SECONDS:
                try:
                    pending_file.unlink()
                except OSError:
                    pass
                try:
                    owns_lock = _acquire_pending_lock(pending_file, model)
                except FileExistsError:
                    owns_lock = False
            if not owns_lock:
                deadline = time.monotonic() + max(0.0, float(wait_timeout))
                while time.monotonic() < deadline:
                    if cache_file.is_file():
                        cached = json.loads(cache_file.read_text('utf-8'))
                        cached['deck_status'] = 'CACHED'
                        cached['vlm_status'] = 'CACHED'
                        return cached
                    if not pending_file.is_file():
                        break
                    time.sleep(min(float(poll_interval), max(0.05, deadline - time.monotonic())))
                if cache_file.is_file():
                    cached = json.loads(cache_file.read_text('utf-8'))
                    cached['deck_status'] = 'CACHED'
                    cached['vlm_status'] = 'CACHED'
                    return cached
                if not pending_file.is_file():
                    try:
                        owns_lock = _acquire_pending_lock(pending_file, model)
                    except FileExistsError:
                        owns_lock = False
                if not owns_lock:
                    return _empty_overview(
                        deck_key,
                        deck_status='WAIT_TIMEOUT',
                        vlm_status='WAIT_TIMEOUT',
                        vlm_error='Timed out waiting for concurrent deck overview',
                        model=model,
                    )

        sheet_path = deck_dir / 'contact-sheet.png'
        build_contact_sheet(deck['pages'], sheet_path)

        from ..recovery.adaptive_policy import AdaptiveBudget
        req_file = Path(state.job) / 'request.json'
        req = json.loads(req_file.read_text('utf8')) if req_file.is_file() else {}
        page_count = max(1, len(req.get('sources') or [1]))
        budget = AdaptiveBudget(Store(Path(state.job) / 'state'), req.get('adaptive_budget'), page_count=page_count)
        reserve_key = key({'schema': SCHEMA, 'deck_key': deck_key, 'model': model})

        actor = vision_actor(state.job)
        if not budget.reserve('model_calls', {'tool': 'deck_overview', 'key': reserve_key}):
            raise RuntimeError('previous deck-overview response unknown')

        system_prompt = (
            'You are a presentation deck architect reviewing all pages of ONE cohesive PPT deck in the attached '
            '3-column contact sheet (each tile is labeled P01, P02, ... in the top-left corner). '
            'Analyze the ENTIRE deck together before any page-by-page decomposition:\n'
            '1) `pages`: Classify every page\'s `role` (`cover`, `agenda`, `section`, `content`, `ui_showcase`, `closing`).\n'
            '2) `template_elements`: Identify recurring deck-level template items (`logo`, `header_bar`, `footer`, '
            '`title_band`, `page_number`, `watermark`) with normalized `[x, y, w, h]` (0..1) and `treatment`.\n'
            '3) `components`: Identify recurring or major visual component archetypes (`card`, `ribbon`, `title_bar`, '
            '`badge`, `kpi_tile`, `list_panel`, `embedded_ui`, `photo_frame`, `background_scenery`), which pages use them, '
            'their `split_rule` (`native_container_with_children` for cards/ribbons/title bars, `single_picture` for '
            'embedded UI screenshots/photos, `keep_in_plate` ONLY for decorative full-bleed cover/section scenery), '
            'and `group_rule` (`group_with_children` vs `no_group`).\n'
            '4) `palette` and `type_scale`: Capture the deck theme colors and headline/body hierarchy.\n'
            'Respond in strict valid JSON matching `output_schema`.'
        )
        raw_reply = actor.ask(
            system_prompt,
            {
                'deck_key': deck_key,
                'page_count': len(deck['pages']),
                'page_numbers': [int(p['deck_page']) for p in deck['pages']],
            },
            [sheet_path],
            DeckOverviewReply,
        )
        parsed = DeckOverviewReply.model_validate(raw_reply)
        result = {
            'schema': SCHEMA,
            'deck_key': deck_key,
            'model': model,
            'deck_status': 'READY',
            'vlm_status': 'READY',
            'vlm_error': None,
            **parsed.model_dump(),
        }
        _atomic_write_json(cache_file, result)
        return result
    except Exception as exc:
        err_msg = format_vlm_error(exc)
        status = f'UNAVAILABLE:{type(exc).__name__}'
        return _empty_overview(
            deck_key,
            deck_status=status,
            vlm_status=status,
            vlm_error=err_msg,
            model=model,
        )
    finally:
        if owns_lock:
            try:
                if pending_file.exists():
                    pending_file.unlink()
            except OSError:
                pass
