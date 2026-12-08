"""Text boundary, independent background and local staging regressions."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.artifact_store import key
from product.materialize import digest


def scene():
    source = np.full((80, 120, 3), 235, np.uint8)
    backing = source.copy()
    source[30:48, 45:50] = 30
    source[30:48, 44] = 150
    source[30:48, 50] = 150
    source[30:48, 43] = 250
    source[30:48, 51] = 250
    mask = np.zeros(source.shape[:2], bool)
    mask[30:48, 45:50] = True
    protected = np.zeros_like(mask)
    return source, backing, mask, protected


def test_office_scale_probe_scales_absolute_pitch_only():
    from types import SimpleNamespace
    from product.office_metrics import scale_text
    class Ranges:
        def __init__(self, values):
            self.values = values
            self.Count = len(values)
        def __call__(self, index=None):
            return self if index is None else self.values[index-1]
    absolute = SimpleNamespace(LineRuleWithin=0, SpaceWithin=19.5,
                               LineRuleBefore=0, SpaceBefore=2.0, LineRuleAfter=0, SpaceAfter=0)
    relative = SimpleNamespace(LineRuleWithin=-1, SpaceWithin=1.2,
                               LineRuleBefore=-1, SpaceBefore=1.0, LineRuleAfter=0, SpaceAfter=0)
    run = SimpleNamespace(Font=SimpleNamespace(Size=13.5))
    tr = SimpleNamespace(Runs=Ranges([run]), Paragraphs=Ranges([
        SimpleNamespace(ParagraphFormat=absolute), SimpleNamespace(ParagraphFormat=relative)]))
    scale_text(tr, .9)
    assert run.Font.Size == pytest.approx(12.15)
    assert absolute.SpaceWithin == pytest.approx(17.55)
    assert absolute.SpaceBefore == pytest.approx(1.8)
    assert relative.SpaceWithin == 1.2 and relative.SpaceBefore == 1.0
