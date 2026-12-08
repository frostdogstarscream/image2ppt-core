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
