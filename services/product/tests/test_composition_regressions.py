"""Focused regression fixtures for compositing, clean plates and native delivery."""
from pathlib import Path
import shutil
import sys
import tempfile
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from product.materialize import digest, write
from product.native_synthesis.clean_canvas import build_clean_background, _guard_lama_bright_band_smudge
from product.native_synthesis.contracts import BackgroundSpec, NativeShapeSpec, NativeSlideBlueprint, TextBlockSpec, VisualAssetSpec
from product.native_synthesis.style_measure import _resolve_shape_children, _resolve_unified_host_dag
from product.native_synthesis.synthesizer import synthesize_slide_ir


@pytest.mark.parametrize("inside_card", (False, True), ids=("rejected-parent", "confirmed-parent"))
def test_group_and_stacking_follow_measured_containment(tmp_path, inside_card):
    # The outside accent crosses the blue card's edge by 40 pixels. It belongs in
    # front of that card; grouping it under the distant grey card hides this part.
    accent_left = 60 if inside_card else 360
    items = [
        ("grey_card", "card", [10, 10, 240, 150], "AAAAAA", None),
        ("blue_card", "card", [300, 30, 100, 120], "0000FF", None),
        ("accent", "accent_bar", [accent_left, 50, 100, 25], "FF0000", "grey_card"),
    ]
    shapes = [
        NativeShapeSpec(id=name, role=role, geometry="rect", bbox=box, fill_color=color, parent_id=parent)
        for name, role, box, color, parent in items
    ]
    parents = _resolve_shape_children(shapes, [], [])
    hosts = _resolve_unified_host_dag(shapes, [], [], parents)
    assert hosts.get("accent") == ("grey_card" if inside_card else None)
    measured = {
        "blueprint": NativeSlideBlueprint(shapes=shapes),
        "parent_of": parents,
        "host_of": hosts,
        "shape_styles": {name: {"fill": color} for name, _, _, color, _ in items},
        "text_nodes": [],
    }
    source = tmp_path / "page.png"
    page = Image.new("RGB", (600, 240), "white")
    draw = ImageDraw.Draw(page)
    for _, _, (x, y, width, height), color, _ in items:
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill="#" + color)
    page.save(source)

    ir, _ = synthesize_slide_ir(source, digest(source), page.size, page.size, measured, {}, out_dir=tmp_path)
    grouped_with_grey = any(
        {"grey_card", "accent"}.issubset(group["member_ids"]) for group in ir["groups"]
    )
    z = {node["id"]: node["z"] for node in ir["nodes"]}
    if inside_card:
        assert grouped_with_grey and z["accent"] > z["grey_card"]
    else:
        assert (grouped_with_grey, z["accent"] > z["blue_card"]) == (False, True), (
            "The red accent must remain outside the grey card's edit group, in front of the blue card."
        )


def test_slide_ir_rebuild_binds_changed_source_without_overwriting_prior_input(tmp_path):
    source = tmp_path / "page.png"
    output = tmp_path / "bundle"
    measured = {"blueprint": NativeSlideBlueprint()}
    def synthesize():
        return synthesize_slide_ir(source, digest(source), (160, 90), (160, 90), measured, {}, out_dir=output)[0]

    Image.new("RGB", (160, 90), "red").save(source)
    original = synthesize()
    assert original["source_image"] == source.name
    Image.new("RGB", (160, 90), "blue").save(source)
    revised = synthesize()
    assert revised["source_image"] != original["source_image"]
    for ir in (original, revised):
        assert digest(output / ir["source_image"]) == ir["source_sha256"]
    assert synthesize()["source_image"] == revised["source_image"]
    with pytest.raises(ValueError, match="declared SHA-256"):
        synthesize_slide_ir(source, original["source_sha256"], (160, 90), (160, 90), measured, {}, out_dir=output)


@pytest.mark.parametrize("overlay_x,expected_host", [(25, "photo"), (400, None)])
def test_photo_parent_requires_spatial_evidence(tmp_path, overlay_x, expected_host):
    photo = VisualAssetSpec(id="photo", asset_kind="photo", bbox=[10, 10, 300, 180])
    shape = NativeShapeSpec(id="shape", role="accent_bar", geometry="rect",
                            bbox=[overlay_x, 45, 60, 20], host_id="photo")
    label = TextBlockSpec(id="label", explicit_text="Label", bbox=[overlay_x, 80, 60, 20], parent_id="photo")
    blueprint = NativeSlideBlueprint(shapes=[shape], visual_assets=[photo], text_blocks=[label])
    parents = _resolve_shape_children([shape], [photo], [label])
    hosts = _resolve_unified_host_dag([shape], [photo], [label], parents)
    assert hosts.get("shape") == hosts.get("label") == expected_host
    source = tmp_path / "page.png"
    photo_file = tmp_path / "photo.png"
    Image.new("RGB", (600, 240), "white").save(source)
    Image.new("RGB", (300, 180), "blue").save(photo_file)
    assets = [{"id": photo.id, "asset_kind": "photo", "path": photo_file.name,
               "bbox": photo.bbox, "sha256": digest(photo_file)}]
    measured = {"blueprint": blueprint, "parent_of": parents, "host_of": hosts,
                "shape_styles": {"shape": {"fill": "FF0000"}}, "text_nodes": []}
    ir, _ = synthesize_slide_ir(source, digest(source), (600, 240), (600, 240), measured, {}, assets, out_dir=tmp_path)
    assert any({"photo", "shape"}.issubset(group["member_ids"]) for group in ir["groups"]) == bool(expected_host)


def test_header_cleaning_preserves_unextracted_icon_between_columns(tmp_path):
    source = np.full((240, 640, 3), 245, dtype=np.uint8)
    # Draw the actual independent headers and card so the erasure case has real object pixels.
    source[80:120, 40:120] = [84, 126, 169]
    source[80:120, 470:550] = [84, 126, 169]
    source[150:200, 50:180] = [221, 228, 240]
    source[90:116, 290:316] = [210, 40, 40]
    blueprint = NativeSlideBlueprint(
        background=BackgroundSpec(mode="scenery_cleanplate", primary_color="F5F5F5"),
        shapes=[
            NativeShapeSpec(id="left-header", role="header_pill", bbox=[40, 80, 80, 40]),
            NativeShapeSpec(id="right-header", role="header_pill", bbox=[470, 80, 80, 40]),
            NativeShapeSpec(id="card", role="card", bbox=[50, 150, 130, 50]),
        ],
        visual_assets=[VisualAssetSpec(id="icon", asset_kind="icon", bbox=[290, 90, 26, 26])],
    )
    info = build_clean_background(source, blueprint, {}, [], tmp_path, confirmed_asset_ids=set())
    with Image.open(tmp_path / info["asset_path"]) as image:
        actual = np.asarray(image.convert("RGB"))
    same = np.all(actual[90:116, 290:316] == source[90:116, 290:316], axis=2)
    assert same.all(), f"only {same.sum()} of {same.size} unextracted icon pixels survived"


def test_logo_cutout_and_clean_plate_ignore_distant_template_hint(tmp_path):
    from product.native_synthesis.asset_cutout import extract_visual_assets
    from product.native_synthesis.blueprint import sanitize_blueprint
    from product.native_synthesis.contracts import CVAnchorPack, ThemePaletteSpec

    image = Image.new("RGB", (1080, 480), "white")
    draw = ImageDraw.Draw(image)
    # A subtitle and a pale decorative band are separate from the rightmost brand.
    draw.rectangle((650, 30, 702, 53), fill="#264F97")
    draw.polygon([(700, 8), (725, 9), (843, 72), (820, 72)], fill="#DBF0FD")
    draw.ellipse((920, 20, 959, 59), fill="#1671CE")
    draw.rectangle((968, 24, 1023, 50), fill="#46A72E")
    rgb = np.asarray(image)
    pack = CVAnchorPack(image_size=image.size, theme=ThemePaletteSpec(master_logo_bbox=[650, 27, 75, 31]))
    blueprint = NativeSlideBlueprint(
        background=BackgroundSpec(mode="scenery_cleanplate", primary_color="FFFFFF"),
        visual_assets=[VisualAssetSpec(id="brand", asset_kind="logo", bbox=[920, 20, 104, 41])],
    )
    plan = sanitize_blueprint(blueprint, [], image.size, src_rgb=rgb, anchor_pack=pack)
    assert plan.visual_assets[0].bbox[0] >= 910
    assets, _ = extract_visual_assets(rgb, plan, {}, {}, [], tmp_path, use_matting=False, anchor_pack=pack)
    brand = next(asset for asset in assets if asset["id"] == "brand")
    assert brand["bbox"][0] >= 900
    with Image.open(tmp_path / brand["path"]) as asset:
        x, y = map(int, brand["bbox"][:2])
        assert asset.getpixel((939-x, 40-y))[3] == 255
        assert asset.getpixel((985-x, 35-y))[3] == 255
    clean = build_clean_background(rgb, plan, {}, [], tmp_path, anchor_pack=pack, confirmed_asset_ids={"brand"})
    with Image.open(tmp_path / clean["asset_path"]) as plate:
        actual = np.asarray(plate.convert("RGB"))
    assert np.array_equal(actual[5:85, 625:850], rgb[5:85, 625:850])
    assert np.all(actual[40, 939] >= 245)


def test_light_background_repair_respects_neighboring_dark_panel():
    image = np.full((120, 600, 3), 245, dtype=np.uint8)
    image[30:68, 100:174] = 45
    holes = np.zeros(image.shape[:2], dtype=bool)
    holes[42:52, 120:150] = True
    holes[42:52, 320:350] = True
    image[42:52, 320:350] = 120
    result = _guard_lama_bright_band_smudge(image, holes, holes)
    assert np.all(result[42:52, 120:150] == 45)
    assert np.all(result[42:52, 320:350] == 245)


def test_export_keeps_native_table_edges_and_validation_receipt(tmp_path):
    from product.native_synthesis.compiler_bridge import compile_slide_irs
    from product.repo_paths import ROOT
    import json

    source = tmp_path / "page.png"
    Image.new("RGB", (800, 600), "white").save(source)
    font = {"latin": "Arial", "ea": "Arial", "size_pt": 12}
    chart = {
        "id": "bar", "type": "shape", "bbox": [20, 20, 520, 300], "z": 1,
        "evidence_ids": ["ev-bar"], "geometry": "rect", "fill": "2266DD",
    }
    table = {
        "id": "table", "type": "table", "bbox": [30, 350, 350, 180], "z": 2,
        "evidence_ids": ["ev-table"], "rows": [["A", "B"], ["C", "D"]],
        "font": font, "borders": {"color": "FF0088", "width_pt": 3},
    }
    ir = tmp_path / "slideir.json"
    write(ir, {
        "schema_version": "0.1", "source_image": source.name, "source_sha256": digest(source),
        "canvas": {"source_px": [800, 600], "target_px": [800, 600]}, "background": {"color": "FFFFFF"},
        "review_status": "needs_review", "review_notes": [], "nodes": [chart, table],
        "evidence": [{"id": n["evidence_ids"][0], "kind": "shape", "bbox": n["bbox"]} for n in (chart, table)],
        "groups": [], "assets": [], "unresolved_evidence_ids": [],
    })
    scratch = ROOT / ".build"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        result = compile_slide_irs([ir], directory)
        quality = Path(result["compile_info"]["quality"])
        receipt = ROOT / json.loads(quality.read_text(encoding='utf-8'))["validation_receipt"]
        assert receipt.is_file() and not receipt.is_relative_to(quality.parent)
        with ZipFile(result["pptx"]) as package:
            slide = ElementTree.fromstring(package.read("ppt/slides/slide1.xml"))
    # Each side of the 2x2 grid can be declared on either adjacent cell.
    grid_edges = set()
    for row, table_row in enumerate(slide.findall(".//{*}tbl/{*}tr")):
        for col, cell in enumerate(table_row.findall("{*}tc")):
            for side, edge in {"lnT": ("h", row, col), "lnB": ("h", row+1, col),
                               "lnL": ("v", row, col), "lnR": ("v", row, col+1)}.items():
                line = cell.find(f"{{*}}tcPr/{{*}}{side}")
                if line is not None and line.find("{*}solidFill/{*}srgbClr") is not None:
                    assert line.get("w") == "38100"
                    assert line.find("{*}solidFill/{*}srgbClr").get("val") == "FF0088"
                    grid_edges.add(edge)
    assert len(grid_edges) == 12


@pytest.mark.parametrize('latin_family', ['Arial', 'Calibri'])
def test_mixed_font_deck_normalizes_and_compiles_without_mutating_inputs(tmp_path, latin_family):
    import copy
    import json
    from product.native_synthesis.compiler_bridge import compile_slide_irs
    from product.native_synthesis.emit.ir_normalize import normalize_presentation_fonts

    source = tmp_path / 'source.png'
    Image.new('RGB', (800, 600), 'white').save(source)
    font = {'latin': latin_family, 'ea': 'Arial', 'size_pt': 18}
    text = {'id': 'heading', 'type': 'text', 'bbox': [40, 40, 680, 100], 'z': 1,
            'evidence_ids': ['heading-evidence'], 'text': 'Long English slide heading with English content and a distinct Latin typeface',
            'font': font, 'bold': False, 'color': '111111', 'align': 'left', 'wrap': True}
    table = {'id': 'table', 'type': 'table', 'bbox': [40, 180, 600, 180], 'z': 1,
             'evidence_ids': ['table-evidence'], 'rows': [['中文', '数字'], ['数据', '42']],
             'font': {'latin': 'Microsoft YaHei', 'ea': 'Microsoft YaHei', 'size_pt': 16}}
    slides = []
    paths = []
    for index, node in enumerate([text, table]):
        slide = {'schema_version': '0.1', 'source_image': source.name, 'source_sha256': digest(source),
                 'canvas': {'source_px': [800, 600], 'target_px': [800, 600]},
                 'background': {'color': 'FFFFFF'}, 'review_status': 'needs_review', 'review_notes': [],
                 'nodes': [node], 'evidence': [{'id': node['evidence_ids'][0],
                     'kind': 'text' if index == 0 else 'shape', 'bbox': node['bbox'],
                     **({'text': node['text']} if index == 0 else {})}],
                 'groups': [], 'assets': [], 'unresolved_evidence_ids': []}
        slides.append(slide)
        path = tmp_path / f'slide-{index}.json'
        write(path, slide)
        paths.append(path)
    original = copy.deepcopy(slides)
    original_bytes = [path.read_bytes() for path in paths]
    normalized = normalize_presentation_fonts(slides)
    assert slides == original
    assert all(n['font']['latin'] == n['font']['ea'] == 'Microsoft YaHei'
               for slide in normalized for n in slide['nodes'])
    result = compile_slide_irs(paths, tmp_path / 'compiled')
    assert [path.read_bytes() for path in paths] == original_bytes
    with ZipFile(result['pptx']) as package:
        for index in [1, 2]:
            xml = ElementTree.fromstring(package.read(f'ppt/slides/slide{index}.xml'))
            families = {node.get('typeface') for node in xml.iter()
                        if node.tag.rsplit('}', 1)[-1] in ('latin', 'ea') and node.get('typeface')}
            assert families == {'Microsoft YaHei'}


def test_font_normalization_covers_nested_text_chart_and_cjk_fallback():
    from product.native_synthesis.emit.ir_normalize import normalize_presentation_fonts
    font = {'latin': 'Arial', 'ea': 'Arial', 'size_pt': 12}
    nodes = [{'type': 'text', 'text': '中文', 'font': font,
              'paragraphs': [{'text': '正文', 'font': font, 'runs': [{'text': '字', 'font': font}]}]},
             {'type': 'chart', 'title': '图表', 'font': font}]
    normalized = normalize_presentation_fonts([{'nodes': nodes}])[0]['nodes']
    assert normalized[0]['font']['latin'] == 'Microsoft YaHei'
    assert normalized[0]['paragraphs'][0]['runs'][0]['font']['ea'] == 'Microsoft YaHei'
    assert normalized[1]['font']['latin'] == 'Microsoft YaHei'
    assert font['latin'] == 'Arial'
    latin = normalize_presentation_fonts([{'nodes': [
        {'text': 'Long dominant Latin heading', 'font': {'latin': 'Calibri', 'ea': 'Calibri'}},
        {'text': 'A', 'font': font}]}])[0]
    assert all(node['font']['latin'] == node['font']['ea'] == 'Calibri' for node in latin['nodes'])
    explicit_ea = normalize_presentation_fonts([{'nodes': [
        {'text': '42', 'font': {'latin': 'Arial', 'ea': 'Noto Sans SC', 'size_pt': 12}}]}])[0]
    assert explicit_ea['nodes'][0]['font']['latin'] == explicit_ea['nodes'][0]['font']['ea'] == 'Noto Sans SC'


@pytest.mark.parametrize('family', [
    'Microsoft YaHei', '微软雅黑', 'YaHei', 'SimHei', '黑体', 'SimSun', '宋体',
    'NSimSun', 'FangSong', '仿宋', 'KaiTi', '楷体', 'DengXian', '等线', 'PingFang',
    '苹方', 'Heiti', 'Songti', 'Kaiti', 'Source Han', '思源', 'Noto Sans CJK',
    'Noto Serif CJK', 'Noto Sans SC', 'Noto Sans TC', 'HarmonyOS', 'MiSans',
    'PuHuiTi', 'WenQuanYi', 'STHeiti', 'STKaiti', 'STSong', 'Malgun', 'Meiryo',
    'Yu Gothic', 'MS Gothic', 'Microsoft YaHei UI', 'Source Han Sans SC',
])
def test_cjk_font_candidates_recognize_known_families_case_insensitively(family):
    from product.native_synthesis.emit.ir_normalize import _is_cjk_capable_font
    assert _is_cjk_capable_font(family)
    assert _is_cjk_capable_font(f'  {family.swapcase()}  ')


@pytest.mark.parametrize('family', [
    'Arial', 'Calibri', 'Helvetica', 'Times New Roman', 'Segoe UI', 'Verdana',
    'Tahoma', 'Trebuchet MS', 'Georgia', 'Courier New', 'Consolas', 'Cambria',
    'Candara', 'Corbel', 'Impact', 'Roboto', 'Inter', 'Open Sans', 'Lato',
    'Unknown Custom Font',
])
def test_cjk_font_candidates_reject_latin_and_unverified_families(family):
    from product.native_synthesis.emit.ir_normalize import _is_cjk_capable_font
    assert not _is_cjk_capable_font(family)
    assert not _is_cjk_capable_font(family.swapcase())


def test_cjk_text_with_only_latin_font_slots_uses_cjk_fallback():
    import copy
    from product.native_synthesis.emit.ir_normalize import normalize_presentation_fonts
    slides = [{'nodes': [{'type': 'text', 'text': '中文标题',
                         'font': {'latin': 'Calibri', 'ea': 'Arial', 'size_pt': 18}}]}]
    original = copy.deepcopy(slides)
    normalized = normalize_presentation_fonts(slides)
    assert normalized[0]['nodes'][0]['font'] == {
        'latin': 'Microsoft YaHei', 'ea': 'Microsoft YaHei', 'size_pt': 18}
    assert slides == original


def test_latin_only_deck_keeps_dominant_latin_family_with_split_slots():
    from product.native_synthesis.emit.ir_normalize import normalize_presentation_fonts
    slides = [{'nodes': [
        {'text': 'Long dominant English heading', 'font': {'latin': 'Arial', 'ea': 'Calibri'}},
        {'text': 'Short', 'font': {'latin': 'Calibri', 'ea': 'Arial'}},
    ]}]
    normalized = normalize_presentation_fonts(slides)
    assert all(node['font']['latin'] == node['font']['ea'] == 'Arial' for node in normalized[0]['nodes'])
