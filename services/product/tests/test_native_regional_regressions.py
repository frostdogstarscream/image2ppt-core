from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from product.native_synthesis.contracts import AssetBundle, NativeShapeSpec, NativeSlideBlueprint
from product.native_synthesis.pipeline import _normalize_canvas, _office_text_layouts
from product.native_synthesis.contracts import CVAnchorPack, CleanedOCRLine, TextBlockSpec
from product.native_synthesis.regional_gate import (
    build_disjoint_patch_groups,
    evaluate_regional_gate,
    verify_and_merge_patch_groups,
)


def test_accept_left_repair_and_retain_right_object():
    shapes = [NativeShapeSpec(id="left", geometry="rect", bbox=[40,40,30,30]),
              NativeShapeSpec(id="right", geometry="rect", bbox=[80,40,160,30])]
    def state(left, right):
        return {"blueprint": NativeSlideBlueprint(shapes=shapes),
                "shape_styles": {"left":{"fill":left}, "right":{"fill":right}}}
    first, second = state("000000", "FFFFFF"), state("FFFFFF", "E6E6E6")
    source = np.full((360,640,3), 255, dtype=np.uint8)
    before, after = source.copy(), source.copy()
    before[40:70,40:70] = 0
    after[40:70,80:240] = 230
    groups = build_disjoint_patch_groups(first, second, (640,360))
    assert any("right" in g["object_ids"] and g["window"][2] >= 240 for g in groups)
    result = verify_and_merge_patch_groups(source, before, after, first, second)
    assert result["merged_state"]["measured"]["shape_styles"] == {
        "left":{"fill":"FFFFFF"}, "right":{"fill":"FFFFFF"}}
    assert result["any_accepted"] and result["any_rejected"]


def test_recovering_icon_cannot_pay_for_a_missing_logo():
    bp = NativeSlideBlueprint()
    def state(name, x):
        return {"measured":{"blueprint":bp}, "asset_bundle":AssetBundle(assets=[
            {"id":name,"bbox":[x,40,16,16],"asset_kind":"icon"}])}
    src = np.full((110,180,3),255,dtype=np.uint8)
    src[40:56,55:71] = 160
    src[40:56,72:88] = 18
    before, after = src.copy(), src.copy()
    before[40:56,72:88] = 255
    after[40:56,55:71] = 255
    groups = [{"window":(43,28,100,68),"object_ids":["logo","separate-icon"]}]
    result = verify_and_merge_patch_groups(src,before,after,state("logo",55),state("separate-icon",72),groups)
    assert not result["any_accepted"]
    assert any("dropped_live_asset" in r for r in result["rejected_groups"][0]["reject_reasons"])


def test_changed_backdrop_cannot_hide_an_unchanged_caption():
    source = np.full((100, 160, 3), 255, dtype=np.uint8)
    source[20:80, 25:130] = 85
    source[39:50, 90:100] = 255
    before = source.copy()
    before[20:80, 25:80] = 160
    after = source.copy()
    after[31:59, 83:117] = 255
    rect = NativeShapeSpec(id="panel", geometry="rect", bbox=[25, 20, 105, 60])
    caption = {"id": "caption", "text": "7", "color": "FFFFFF", "bbox": [83, 31, 34, 28]}
    def state(fill):
        return {"blueprint": NativeSlideBlueprint(shapes=[rect]), "text_nodes": [caption],
                "shape_styles": {"panel": {"fill": fill}}}
    # The panel's overall pixel error improves, while white text is now on white.
    result = verify_and_merge_patch_groups(source, before, after, state("A0A0A0"), state("555555"))
    assert not result["any_accepted"]
    assert "polarity_inversion:caption" in result["rejected_groups"][0]["reject_reasons"]


def test_dense_dark_glyphs_touching_the_ocr_boundary_keep_their_polarity():
    source = np.full((80, 220, 3), 245, dtype=np.uint8)
    for x in range(32, 152, 16):
        source[25:45, x:x + 11] = (8, 40, 88)
    vanished = np.full_like(source, 245)
    source_box = [32, 25, 123, 20]

    def state(color):
        return {
            "blueprint": NativeSlideBlueprint(),
            "text_nodes": [{
                "id": "bold-caption",
                "text": "行业治理更加规范",
                "bbox": [32, 21, 163, 28],
                "source_text_bbox": source_box,
                "color": color,
            }],
        }

    before, after = state("F5F5F5"), state("082858")
    for rendered, model, expected_failures in [(source, after, 0), (vanished, before, 1)]:
        report = evaluate_regional_gate(source, rendered, model, None, None, None)
        failures = [region for region in report["failing_regions"]
                    if "contrast_polarity_inversion" in region.triggers]
        assert len(failures) == expected_failures
    restored = verify_and_merge_patch_groups(source, vanished, source, before, after)
    assert restored["all_accepted"]


def test_normalized_png_tracks_input_content_on_collision_and_retry(tmp_path):
    cache = tmp_path / "inputs"
    outputs = []
    for directory,color in [("a","red"),("b","blue"),("a","green")]:
        src = tmp_path / directory / "page.png"
        src.parent.mkdir(exist_ok=True)
        Image.new("RGB",(32,18),color).save(src)
        output = _normalize_canvas(src, cache, (32,18))
        with Image.open(output) as image, Image.open(src) as original:
            assert image.getpixel((8,8)) == original.getpixel((8,8))
        outputs.append(output)
    assert len(set(outputs)) == 3


def test_actual_lines_prevent_wrap_outside_frame_despite_better_pixels():
    source = np.full((120, 300, 3), 255, dtype=np.uint8)
    before = source.copy()
    before[15:65, 15:265] = 210
    block = TextBlockSpec(id="intro", bbox=[15, 15, 250, 44], ocr_ids=["a", "b", "c"])
    blueprint = NativeSlideBlueprint(text_blocks=[block])
    # OCR found two chunks on the first row and one on the second.
    pack = CVAnchorPack(image_size=(300, 120), ocr_lines=[
        CleanedOCRLine(id=key, text=key, clean_bbox=box, raw_bbox=box)
        for key, box in [("a", [15, 15, 40, 14]), ("b", [62, 16, 45, 14]), ("c", [15, 39, 89, 14])]
    ])
    old_lines = [[15, 12, 207, 20], [15, 35, 200, 20]]
    new_lines = [[15, 12, 170, 20], [15, 40, 30, 20], [15, 72, 180, 24]]
    def state(color, displayed):
        node = {"id": "intro", "text": "ab\nc", "bbox": block.bbox, "color": color}
        return {"measured": {"blueprint": blueprint, "anchor_pack": pack, "text_nodes": [node]},
                "office_text_lines": {"intro": displayed}}

    first, second = state("111111", old_lines), state("222222", new_lines)
    group = [{"object_ids": ["intro"], "window": [4, 4, 280, 70]}]
    rejected = verify_and_merge_patch_groups(source, before, source, first, second, group)
    record = rejected["rejected_groups"][0]
    assert "extra_rendered_line:intro(2->3)" in record["reject_reasons"]
    assert record["window"][3] >= 96
    # The restored source line breaks remain eligible for an otherwise improving patch.
    restored = state("222222", old_lines)
    assert verify_and_merge_patch_groups(source, before, source, second, restored, group)["all_accepted"]
    gate = evaluate_regional_gate(source, source, second["measured"], None, pack, None,
                                  office_text_lines=second["office_text_lines"])
    assert gate["checks"]["extra_rendered_line_ids"] == ["intro"]


def test_office_line_layout_requires_same_pptx_page_and_source_coordinates(tmp_path):
    deck = tmp_path / "example.pptx"
    deck.write_bytes(b"source-backed package")
    renders = [tmp_path / "page-01-before.png"]
    pages = [{"image_size": (160, 90)}]
    receipt = tmp_path / "page-01-text.json"
    data = {"pptx_sha256": hashlib.sha256(deck.read_bytes()).hexdigest(), "slide": 1, "source_px": [160, 90],
            "objects": {"caption": {"lines": [{"left": 12, "top": 8, "right": 80, "bottom": 26}]}}}
    receipt.write_text(json.dumps(data))
    assert _office_text_layouts(renders, "office_com", deck, pages)[1]["caption"] == [[12, 8, 68, 18]]
    for invalid in [{"pptx_sha256": "wrong"}, {"slide": 2}, {"source_px": [320, 180]}]:
        receipt.write_text(json.dumps({**data, **invalid}))
        assert _office_text_layouts(renders, "office_com", deck, pages) == {}
    assert _office_text_layouts(renders, "preview_fallback", deck, pages) == {}
    renders[0].write_bytes(b'first raster')
    receipt.write_text(json.dumps({**data, "png_sha256": hashlib.sha256(renders[0].read_bytes()).hexdigest()}))
    assert _office_text_layouts(renders, "office_com", deck, pages, require_png=True)
    renders[0].write_bytes(b'other raster')
    assert not _office_text_layouts(renders, "office_com", deck, pages, require_png=True)
def test_office_text_registration_recovers_small_stroke_offset():
    import cv2
    import numpy as np
    from product.native_synthesis.crop_review import _text_ink_offset

    original = np.full((70, 180, 3), 243, np.uint8)
    cv2.putText(original, 'Edit 42', (25, 43), cv2.FONT_HERSHEY_SIMPLEX, .85, (36, 36, 36), 2, cv2.LINE_AA)
    shifted = cv2.warpAffine(original, np.float32([[1, 0, 4], [0, 1, 2]]), (180, 70),
                             borderMode=cv2.BORDER_REPLICATE)
    box = [24, 21, 94, 28]
    assert _text_ink_offset(original, shifted, box, '242424') == (-4, -2)
    assert _text_ink_offset(original, original, box, '242424') is None
    assert _text_ink_offset(original, np.full_like(original, 243), box, '242424') is None


def test_ui_module_uses_inner_bounds_and_requires_content_evidence():
    from product.native_synthesis.source_context import embedded_panel_bounds

    data = {
        'shapes': [
            {'id': 'frame', 'role': 'outer_group_frame', 'bbox': [0, 0, 500, 360]},
            {'id': 'search', 'role': 'dropdown_box', 'bbox': [30, 30, 180, 24], 'parent_id': 'frame'},
        ],
        'visual_assets': [{'id': 'photo', 'asset_kind': 'photo', 'bbox': [100, 70, 260, 110], 'parent_id': 'frame'}],
        'text_blocks': [{'id': 'labels', 'bbox': [40, 190, 350, 145], 'parent_id': 'frame',
                         'ocr_ids': [f'word-{i}' for i in range(12)]}],
    }
    plan = NativeSlideBlueprint.model_validate(data)
    assert embedded_panel_bounds(plan) == {'frame': [30, 30, 360, 305]}
    plan.text_blocks[0].ocr_ids = ['word-1'] * 12
    assert embedded_panel_bounds(plan) == {}


def test_office_refinement_rejects_new_wrap_or_a_worse_neighbor():
    from product.native_synthesis.pipeline import _verify_calibrated_text

    source = np.zeros((40, 100, 3), dtype=np.uint8)
    source[8:14, 8:26] = 175
    first = {'id':'title', 'type':'text', 'text':'标题', 'bbox':[4,4,30,14], 'source_text_bbox':[7,7,20,9]}
    second = {**first, 'id':'side', 'bbox':[64,4,30,14], 'source_text_bbox':[67,7,20,9]}
    page = {'source_rgb':source, 'ir':{'nodes':[first,second]}, 'measured':{}}
    previous = source.copy()
    previous[8:14, 8:26] = 0
    candidate = source.copy()
    candidate[8:14,68:86] = 175
    lines = {'title':[[7,7,20,9]],'side':[[67,7,20,9]]}
    replacements = {'title':first,'side':second}
    assert _verify_calibrated_text(page, previous, candidate, replacements, lines, lines) == {'side'}
    wrapped = {**lines,'title':[[7,7,20,9],[7,17,20,9]]}
    assert 'title' in _verify_calibrated_text(page, previous, candidate, replacements, lines, wrapped)


def test_office_obstacle_gate_uses_added_ink_and_table_carrier():
    from product.native_synthesis.pipeline import _verify_calibrated_text

    source = np.full((80, 140, 3), 255, np.uint8)
    previous = source.copy()
    previous[20:28, 20:36] = 0
    text = dict(id='t', type='text', text='t', bbox=[10, 18, 72, 14], source_text_bbox=[35, 20, 18, 8], z=3)
    old = {'t': [[15, 20, 18, 8]]}
    new = {'t': [[35, 20, 18, 8]]}
    for obj in [
        dict(id='icon', type='image', bbox=[38, 18, 20, 20], z=2),
        dict(id='sep', type='shape', geometry='line', bbox=[44, 5, 1, 60], z=2),
        dict(id='logo', type='image', bbox=[52, 0, 80, 75], z=2),
    ]:
        page = {'source_rgb': source, 'measured': {}, 'ir': {'nodes': [text, obj]}}
        candidate = source.copy()
        candidate[20:28, 52:53] = 244
        assert _verify_calibrated_text(page, previous, candidate, {'t': text}, old, new) == {'t'}
    table = dict(id='tab', type='table', rows=[['x']], transparent_cells=True, bbox=[10, 12, 65, 26], z=2)
    card = dict(id='bg', type='shape', geometry='rect', bbox=[4, 6, 90, 60], z=1)
    page = {'source_rgb': source, 'measured': {}, 'ir': {'nodes': [card, table]}}
    assert not _verify_calibrated_text(
        page, previous, source, {'tab': table}, {'tab[1,1]': old['t']}, {'tab[1,1]': new['t']}
    )


def test_graphic_ownership_requires_content_and_independent_evidence():
    from product.native_synthesis.data_graphics import text_ownership

    measured = {'text_nodes': [{'id': 'cat', 'text': 'North'}, {'id': 'val', 'text': '35%'}]}
    chart = dict(
        type='chart',
        id='bars',
        categories=['North'],
        series=[{'values': [0.35]}],
        value_format='0%',
        show_data_labels=True,
        evidence_ids=['ev-cat', 'ev-val'],
    )
    ir = {'nodes': [chart]}
    assert text_ownership(measured, ir) == ({}, {'cat': 'bars', 'val': 'bars'}, set())
    for evidence in ([], [{'id': 'ev-cat', 'kind': 'shape'}, {'id': 'ev-val', 'kind': 'text'}]):
        assert text_ownership(measured, {**ir, 'evidence': evidence})[2]
    assert text_ownership(measured, {'nodes': [dict(chart, series=[{'values': [0.34]}])]})[2] == {'val'}
    assert text_ownership(measured, ir, [{'chart_labels': [{'name': 'bars[1,category]', 'text': 'North'}]}])[
        2
    ] == {'val'}
    assert text_ownership(measured, {'nodes': []})[2] == {'cat', 'val'}
    assert not text_ownership(measured, {'nodes': [dict(t, type='text') for t in measured['text_nodes']]})[2]


def test_consumed_fields_and_independent_text_run_through_the_regional_gate():
    from product.native_synthesis.crop_review import run_deterministic_auto_repairs
    from product.native_synthesis.contracts import FailingRegion

    source = np.full((80, 220, 3), 250, np.uint8)
    texts = [
        dict(type='text', id=tid, text=label, bbox=box, color='232323')
        for tid, label, box in [
            ('cat', 'North', [8, 30, 42, 15]),
            ('val', '35%', [100, 30, 32, 15]),
            ('caption', 'Caption', [151, 30, 52, 15]),
        ]
    ]
    measured = dict(blueprint=NativeSlideBlueprint(), text_nodes=texts)
    pack = CVAnchorPack(image_size=(220, 80), ocr_lines=[
        CleanedOCRLine(id='ocr-' + n['id'], text=n['text'], clean_bbox=n['bbox'], raw_bbox=n['bbox'], score=.99)
        for n in texts
    ])
    chart = dict(id='bars', type='chart', bbox=[0, 15, 145, 48], show_data_labels=True, z=1,
                 value_format='0%', categories=['North'], series=[dict(values=[.35])], evidence_ids=['ev-cat', 'ev-val'])
    evidence = [dict(id='ev-' + n['id'], kind='text') for n in texts]
    def check(value, standalone=True):
        nodes = [value, texts[-1]] if standalone else [value]
        ir = dict(nodes=nodes, evidence=evidence)
        gate = evaluate_regional_gate(source, source, measured, None, pack, ir)
        return set(gate['checks']['unmatched_ocr_ids']), ir

    assert check(chart)[0] == set()
    assert check(chart, False)[0] == {'caption', 'ocr-caption'}
    missing, bad_ir = check(dict(chart, series=[dict(values=[.34])]))
    assert missing == {'val', 'ocr-val'}
    region = FailingRegion(region_id='region', bbox=chart['bbox'], triggers=['high_object_visual_error'],
                           object_ids=['bars'], mae=30, de2000_p95=25)
    _, meta = run_deterministic_auto_repairs(source, dict(measured=measured, ir=bad_ir), [region], pack)
    assert meta['remaining_regions'] == [] and meta['repaired_region_ids'] == []
    assert meta['promotion_field_reviews'] == [dict(region='region', graphic='bars', invalid_fields=['val'])]


def test_empty_decoration_roi_and_uncovered_pixels_keep_canvas_dimensions(tmp_path):
    from product.native_synthesis.pipeline import refresh_clean_background_incremental

    source = np.full((80, 240, 3), 250, np.uint8)
    Image.fromarray(source).save(tmp_path / 'old.png')
    def state(x):
        bp = NativeSlideBlueprint(background={'mode': 'scenery_cleanplate'},
                                  shapes=[dict(id='card', role='card', bbox=[x, 20, 50, 28])])
        return dict(blueprint=bp, shape_styles={}, decorations={'card': {
            'digest': str(x), 'roi_bbox': (x, 20, 0, 0), 'local_bool_mask': np.empty((0, 0), bool)}})
    bundle = AssetBundle()
    result, info = refresh_clean_background_incremental(
        source, state(16), bundle, {'asset_path': 'old.png'}, state(92), bundle, [], tmp_path,
        masks={'master_plate': source, 'master_valid_mask': np.ones(source.shape[:2], bool)})
    assert info['refreshed'] and info['delta_pixels'] > 0
    assert np.array(Image.open(tmp_path / result['asset_path'])).shape == source.shape
