"""Worker source normalization preserves alpha, color mode and geometry."""
from pathlib import Path
import sys
import numpy as np
import pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_worker.runner import _normalize_source_canvas


@pytest.mark.parametrize('mode', ['RGBA', 'LA', 'P-transparent', 'P', 'L', 'CMYK'])
@pytest.mark.parametrize('target', [(40, 40), (64, 36)])
def test_source_modes_composite_before_padding(tmp_path, mode, target):
    if mode == 'RGBA':
        image = Image.new('RGBA', (40, 40), (0, 0, 0, 0))
    elif mode == 'LA':
        image = Image.new('LA', (40, 40), (0, 0))
    elif mode.startswith('P'):
        image = Image.new('P', (40, 40), 0)
        image.putpalette([0, 0, 0] + [255, 255, 255] * 255)
        if mode == 'P-transparent':
            image.info['transparency'] = 0
    elif mode == 'CMYK':
        image = Image.new('CMYK', (40, 40), (0, 0, 0, 0))
    else:
        image = Image.new('L', (40, 40), 60)
    source = tmp_path / ('source.tif' if mode == 'CMYK' else 'source.png')
    image.save(source)
    output = tmp_path/'output.png'
    _normalize_source_canvas(source, output, *target)
    expected = 0 if mode == 'P' else 60 if mode == 'L' else 255
    result = np.asarray(Image.open(output))
    assert result.shape == (target[1], target[0], 3)
    assert np.all(result == expected)


def test_semitransparent_edges_are_composited_before_resampling(tmp_path):
    image = Image.new('RGBA', (40, 40), (0, 0, 0, 0))
    image.paste((255, 0, 0, 128), (10, 10, 30, 30))
    source, output = tmp_path/'source.png', tmp_path/'output.png'
    image.save(source)
    _normalize_source_canvas(source, output, 64, 36)
    reference = Image.new('RGB', (64, 36), 'white')
    flattened = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB')
    reference.paste(flattened.resize((36, 36), Image.Resampling.LANCZOS), (14, 0))
    actual = np.asarray(Image.open(output))
    assert np.array_equal(actual, np.asarray(reference))
    assert tuple(actual[18, 32]) == (255, 127, 127)
