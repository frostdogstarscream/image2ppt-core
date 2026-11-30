"""Only restore a line ending when its isolated ink matches a known glyph."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from product.native_synthesis.cv_anchors import clean_ocr_lines
from product.native_synthesis.ocr_punctuation import recover_trailing_punctuation


def make_row():
    text = "甲乙，丙丁戊己"
    box = [20, 20, 197, 30]
    image = np.full((96, 320, 3), 245, np.uint8)
    comma = np.array(
        [
            [0, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=bool,
    )
    for position, char in enumerate(text + "，"):
        left = box[0] + position * 28
        if char == "，":
            image[40:48, left + 1 : left + 5][comma] = 20
        else:
            image[23:43, left + 3 : left + 22] = 20
    return image, text, box


def test_source_mark_extends_editable_text_and_ink_mask_without_touching_raw_ocr():
    image, text, box = make_row()
    raw = [
        {"id": "first", "text": text, "bbox": box.copy()},
        {"id": "second", "text": "第二行", "bbox": [20, 52, 85, 30]},
    ]
    lines, _, masks = clean_ocr_lines(image, raw)
    assert [(line.id, line.text) for line in lines] == [
        ("first", text + "，"),
        ("second", "第二行"),
    ]
    assert lines[0].raw_bbox == box
    assert sum(lines[0].clean_bbox[::2]) > box[0] + box[2]
    assert masks["first"][40:48, 218:221].any()
    assert raw[0] == {"id": "first", "text": text, "bbox": box}
    assert recover_trailing_punctuation(image, lines[0].text, box) is None


def test_same_baseline_reference_can_be_light_ink_on_a_dark_background():
    image, text, box = make_row()
    assert recover_trailing_punctuation(255 - image, text, box) == ("，", 222)


def test_two_different_ocr_labels_matching_the_same_ink_are_ambiguous():
    image, text, box = make_row()
    # Replace the fourth character's source pixels with the known mark.
    image[20:50, 104:132] = image[20:50, 76:104].copy()
    assert recover_trailing_punctuation(image, text.replace("丙", "、"), box) is None


@pytest.mark.parametrize("alter", ["terminal", "reference", "baseline", "shape", "color", "adjacent"])
def test_rejects_missing_mismatched_or_separately_owned_marks(alter):
    image, text, box = make_row()
    others = []
    terminal = image[40:48, 217:221]
    if alter == "terminal":
        terminal[:] = 245
    elif alter == "reference":
        image[40:48, 77:81] = 245
    elif alter == "baseline":
        image[29:37, 217:221] = terminal.copy()
        terminal[:] = 245
    elif alter == "shape":
        terminal[:] = terminal[::-1].copy()
    elif alter == "color":
        terminal[terminal[:, :, 0] < 245] = (125, 15, 15)
    elif alter == "adjacent":
        others = [[217, 21, 86, 30]]
    assert recover_trailing_punctuation(image, text, box, others) is None
