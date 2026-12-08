"""Optional local Unlimited-SVG inference with content-addressed caching."""
from pathlib import Path
import base64
import hashlib
import io
import json
import os
import uuid
import threading
import time
import xml.etree.ElementTree as ET
import httpx
import numpy as np
from PIL import Image


def default_unlimited_svg_url(root: Path) -> str | None:
    explicit = os.environ.get('UNLIMITED_SVG_URL', '').strip()
    if explicit:
        return explicit.rstrip('/')
    try:
        configured = json.loads((root / '.runtime/parallel-services.json').read_text('utf-8')).get('unlimited_svg', {}).get('url', '').strip()
        if configured:
            return configured.rstrip('/')
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            response = client.get('http://127.0.0.1:18845/health')
            response.raise_for_status()
            if response.json().get('loaded') is not False:
                return 'http://127.0.0.1:18845'
    except Exception:
        pass
    return None


_FAILED_KEYS: dict[str, float] = {}
_FAILED_LOCK = threading.Lock()


class UnlimitedSvgClient:
    def __init__(self, base_url: str | None, cache_dir: Path):
        self.base_url = base_url.rstrip('/') if base_url else None
        self.cache_dir = Path(cache_dir)

    def generate_svg(self, image_rgb_or_rgba: np.ndarray | Image.Image, *, temperature=0.0, max_new_tokens=3072, trim_padding=True) -> str | None:
        if not self.base_url:
            return None
        temporary = None
        cache_key = None
        cooldown = 20
        try:
            max_new_tokens = max(1, min(3072, int(max_new_tokens)))
            image = image_rgb_or_rgba if isinstance(image_rgb_or_rgba, Image.Image) else Image.fromarray(image_rgb_or_rgba)
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            data = buffer.getvalue()
            legacy_key = f'{hashlib.sha256(data).hexdigest()}_{temperature:.2f}_{int(trim_padding)}'
            cache_key = f'{legacy_key}_{max_new_tokens}'
            target = self.cache_dir / f'{cache_key}.svg'
            legacy = self.cache_dir / f'{legacy_key}.svg'
            with _FAILED_LOCK:
                expired = [key for key, deadline in _FAILED_KEYS.items() if deadline <= time.monotonic()]
                for key in expired:
                    del _FAILED_KEYS[key]
                cooling = _FAILED_KEYS.get(self.base_url + cache_key, 0) > time.monotonic()
            if target.exists():
                svg = target.read_text('utf-8')
            elif max_new_tokens == 3072 and legacy.exists():
                svg = legacy.read_text('utf-8')
            elif cooling:
                return None
            else:
                with httpx.Client(trust_env=False, timeout=120.0) as client:
                    response = client.post(self.base_url + '/v1/svg', json={'image_base64': base64.b64encode(data).decode(), 'temperature': temperature, 'max_new_tokens': max_new_tokens, 'trim_padding': trim_padding})
                    if response.status_code >= 400:
                        cooldown = 300 if response.status_code in (400, 422) else 20
                    response.raise_for_status()
                    svg = response.json().get('svg') if 'json' in response.headers.get('content-type', '') else response.text
            if ET.fromstring(svg).tag.split('}')[-1] != 'svg':
                return None
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.' + uuid.uuid4().hex + '.tmp')
                temporary.write_text(svg, encoding='utf-8')
                os.replace(temporary, target)
            return svg
        except Exception:
            if cache_key:
                with _FAILED_LOCK:
                    _FAILED_KEYS[self.base_url + cache_key] = time.monotonic() + cooldown
            return None
        finally:
            if temporary and temporary.exists():
                temporary.unlink()
