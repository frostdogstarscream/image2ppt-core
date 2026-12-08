import json

import numpy as np
import pytest
from types import SimpleNamespace
from PIL import Image

from product.experiment import mark_page, mark_blocks
from product.artifact_store import Store, BudgetExceeded


def test_numbered_blocks_preserve_ocr_identity_and_card_parent(tmp_path):
    source = tmp_path / 'source.png'
    Image.new('RGB', (300, 200), 'white').save(source)
    layout = {'regions': [{'id': 'card', 'bbox': [0, 0, 285, 190], 'label': 'icon'}]}
    texts = [
        {
            'id': f't{i}',
            'bbox': [5 + 30 * (i % 8), 5 + 20 * (i // 8), 20, 12],
            'text': str(i),
            'ocr_line_ids': [f'line{i}'],
        }
        for i in range(40)
    ]
    rows = mark_page(source, layout, texts, tmp_path)
    blocks = list(mark_blocks(source, rows, tmp_path))
    inventory = [m for _, _, f in blocks for m in json.loads(f.read_text(encoding='utf8'))]
    assert max(b['count'] for b, _, _ in blocks) <= 30
    assert sorted(m['mark'] for m in inventory) == list(range(1, 42))
    assert all(m['parent'] == 'card' for m in inventory if m['label'] == 'text')
    assert 'ocr_ids' not in layout['regions'][0]
