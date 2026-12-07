"""Cached FreeType advances; font access is serialized across worker threads."""
from functools import lru_cache
from pathlib import Path
import os
import threading
from PIL import ImageFont
from ..core.units import PX_PER_PT

_font_lock = threading.RLock()


@lru_cache(maxsize=64)
def resolve_font_path(family='', cjk=False):
    direct = Path(family)
    if direct.is_file():
        return str(direct)
    roots = [Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts',
             Path('/usr/share/fonts'), Path('/usr/local/share/fonts')]
    candidates = ['msyh.ttc', 'simhei.ttf', 'NotoSansCJK-Regular.ttc'] if cjk else ['arial.ttf', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf']
    aliases = {'Microsoft YaHei': 'msyh.ttc', '微软雅黑': 'msyh.ttc', 'SimHei': 'simhei.ttf', 'Arial': 'arial.ttf'}
    candidates.insert(0, aliases.get(family, family.replace(' ', '') + '.ttf'))
    for name in candidates:
        for root in roots:
            if root.is_dir():
                found = next(root.rglob(name), None)
                if found:
                    return str(found)
    return None


@lru_cache(maxsize=128)
def _load_metrics_font(path):
    return ImageFont.truetype(path, 128)


def measure_text_width_px(text, size_pt, family='', *, ink_width=False):
    """Measure at a fixed high resolution for strictly linear font scaling."""
    if size_pt <= 0:
        return 0.0
    cjk = any(ord(char) >= 0x2E80 for char in text)
    path = resolve_font_path(family, cjk)
    if path:
        with _font_lock:
            font = _load_metrics_font(path)
            if ink_width:
                left, _, right, _ = font.getbbox(text)
                advance = right - left
            else:
                advance = font.getlength(text)
        return advance / 128 * float(size_pt) * PX_PER_PT
    advance = sum(1.0 if ord(char) >= 0x2E80 else .30 if char.isspace() else
                  .36 if char in "ilI.,:;!'|" else .60 if char.isupper() else .52 for char in text)
    return advance * float(size_pt) * PX_PER_PT


def estimate_wrapped_lines(text, width_px, size_pt, family=''):
    """Count explicit lines and greedy glyph wraps, including CJK without spaces."""
    if width_px <= 0:
        raise ValueError('Text width must be positive')
    count = 0
    for paragraph in text.split('\n'):
        count += 1
        line = ''
        for char in paragraph:
            if line and measure_text_width_px(line + char, size_pt, family) > width_px:
                count += 1
                line = char
            else:
                line += char
    return count
