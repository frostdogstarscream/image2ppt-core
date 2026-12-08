"""Input adapters only. Mock transport does not establish service acceptance."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.adapters.lama_adapter import LamaClient


def inputs():
    source = np.full((20, 30, 3), 230, np.uint8)
    mask = np.zeros((20, 30), bool)
    mask[5:15, 10:20] = True
    return source, mask


@pytest.mark.parametrize('url', ['ssh://host/inpaint', 'http://user:password@localhost/inpaint',
                                 'http://localhost/inpaint?token=secret'])
def test_lama_rejects_unsupported_transport_or_embedded_credentials(tmp_path, url):
    with pytest.raises(ValueError):
        LamaClient(url, 'test-model', tmp_path)
