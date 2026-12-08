from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from product import matting
from product.materialize import digest, write


def _scene():
    src = np.full((60, 80, 3), 240, np.uint8)
    yy, xx = np.indices((60, 80))
    disk = (yy - 30) ** 2 + (xx - 40) ** 2 <= 100
    src[disk] = [20, 90, 200]
    return src, disk


def test_soft_alpha_unmix_recovers_foreground_colour():
    backing = np.full((4, 4, 3), 200.0)
    fg = np.array([10.0, 20.0, 30.0])
    alpha = np.full((4, 4), 0.5, np.float32)
    crop = (alpha[..., None] * fg + (1 - alpha[..., None]) * backing).astype(np.uint8)
    rgba = matting.unmix(crop, backing, alpha)
    assert np.abs(rgba[..., :3].astype(int) - fg).max() <= 2 and (rgba[..., 3] == 128).all()


def test_predict_alpha_uses_in_process_cached_session(tmp_path, monkeypatch):
    model = tmp_path / 'fake.onnx'
    model.write_bytes(b'fake')
    calls = []

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name='pixel_values', type='tensor(float)')]

        def run(self, _out, feed):
            calls.append(feed['pixel_values'].shape)
            return [np.full((1, 1, 16, 16), 2.0, np.float32)]

    monkeypatch.setenv('IMAGE2PPT_MATTING_MODEL', str(model))
    monkeypatch.setattr(matting, '_ort_session', lambda m, p: FakeSession())
    alpha = matting.predict_alpha(np.zeros((10, 12, 3), np.uint8), size=16)
    assert alpha.shape == (10, 12) and alpha.min() > 0.8 and len(calls) == 1


def test_predict_alpha_uses_cached_pytorch_directory_model(tmp_path, monkeypatch):
    import torch

    model_dir = tmp_path / 'rmbg-pt'
    model_dir.mkdir()
    for name in ('model.safetensors', 'birefnet.py', 'BiRefNet_config.py'):
        (model_dir / name).write_bytes(b'x')

    class FakeNet:
        def __call__(self, tensor):
            return [torch.full((1, 1, tensor.shape[2], tensor.shape[3]), 2.0, dtype=torch.float32)]

    monkeypatch.setenv('IMAGE2PPT_MATTING_MODEL', str(model_dir))
    monkeypatch.setattr(matting, '_torch_model', lambda _d: (FakeNet(), 'cpu'))
    alpha = matting.predict_alpha(np.zeros((10, 12, 3), np.uint8), size=16)
    assert alpha.shape == (10, 12) and alpha.min() > 0.8
