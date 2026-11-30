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
from product.parallel_contracts import SceneGraph
from product.parallel_rebuild import adapt
from product.runtime import host_baseline
from product.runtime.service import RuntimeService


@pytest.mark.parametrize(
    "geometry,shape_x,expected_red",
    [("ellipse", 20, 2148), ("ellipse", 140, 10000), ("rect", 20, 0), ("rect", 21, 100)],
    ids=["visible-corners", "separate-shapes", "fully-covered", "one-visible-column"],
)
def test_exported_layers_preserve_visible_lower_image(tmp_path, geometry, shape_x, expected_red):
    size = (260, 140)
    asset_box = [20, 20, 100, 100]
    shape_box = [shape_x, 20, 100, 100]
    plate = Image.new("RGB", size, "white")
    plate.save(tmp_path / "backing.png")
    square = Image.new("RGBA", (100, 100), "red")
    square.save(tmp_path / "square.png")
    reference = plate.copy()
    reference.paste(square, (20, 20))
    draw = ImageDraw.Draw(reference)
    paint = draw.ellipse if geometry == "ellipse" else draw.rectangle
    paint((shape_x, 20, shape_x + 99, 119), fill="blue")
    reference.save(tmp_path / "source.png")
    binding = {"source_sha256": digest(tmp_path / "source.png"), "image_size": list(size), "method_version": "regression"}

    def image_ref(name, bbox):
        return {"path": name, "bbox": bbox, "sha256": digest(tmp_path / name), "source_sha256": binding["source_sha256"]}

    graph = SceneGraph.model_validate({
        "schema": "SceneGraph/1", **binding, "transform": [1, 0, 0, 1, 0, 0],
        "text": {"schema": "TextEvidence/1", **binding, "styles": [], "texts": [], "members": {}},
        "asset": {"schema": "AssetEvidence/1", **binding, "objects": [{
            "id": "a-c01", "kind": "illustration", "bbox": asset_box,
            "description": "Red square", "prompt_en": "Red square",
            "layers": ["square.png"], "components": ["whole"], "text_policy": "exclude_independent_text",
            "parts": [{"name": "whole", "bbox": asset_box, "layers": ["square.png"]}],
        }]},
        "surface": {"schema": "SurfaceEvidence/1", **binding, "background": "FFFFFF",
                    "shapes": [{"id": "s-overlay", "geometry": geometry, "bbox": shape_box, "z": 2,
                                "fill": "0000FF", "line_color": "0000FF", "line_width_pt": 0}]},
        "raster_backing": image_ref("backing.png", [0, 0, *size]),
        "selected": {
            "a-c01": {"id": "a-c01", "kind": "asset", "bbox": asset_box, "container_layer": True,
                      "payload": {"method": "container"}, "asset_reference": image_ref("square.png", asset_box)},
            "s-overlay": {"id": "s-overlay", "kind": "surface", "bbox": shape_box, "foreground_shape": True},
        },
        "ownership": {"a-c01": "RESOLVED", "s-overlay": "RESOLVED"}, "relations": [],
    })
    slide_ir = adapt(graph, tmp_path)
    # Recompose only the two supported primitives, using the returned paths, positions and draw order.
    composite = Image.new("RGBA", size, "white")
    assets = {a["id"]: a for a in slide_ir["assets"]}
    assert ("a-c01" in assets) == bool(expected_red)
    assert ("ev-a-c01" in {e["id"] for e in slide_ir["evidence"]}) == bool(expected_red)
    for node in sorted(slide_ir["nodes"], key=lambda n: n["z"]):
        x, y, w, h = map(int, node["bbox"])
        if node["type"] == "image":
            with Image.open(tmp_path / assets[node["asset_id"]]["path"]) as image:
                composite.alpha_composite(image.convert("RGBA"), (x, y))
        else:
            assert node["type"] == "shape" and node["geometry"] == geometry
            draw = ImageDraw.Draw(composite)
            paint = draw.ellipse if geometry == "ellipse" else draw.rectangle
            paint((x, y, x + w - 1, y + h - 1), fill="#" + node["fill"])
    expected_mask = (np.asarray(reference) == [255, 0, 0]).all(axis=2)
    actual_mask = (np.asarray(composite.convert("RGB")) == [255, 0, 0]).all(axis=2)
    assert expected_mask.sum() == expected_red
    assert np.array_equal(actual_mask, expected_mask), f"source {expected_red} visible red pixels, export {actual_mask.sum()}"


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


def test_export_keeps_native_chart_labels_table_edges_and_validation_receipt(tmp_path):
    from product.native_synthesis.compiler_bridge import compile_slide_irs
    from product.pipeline import ROOT

    source = tmp_path / "page.png"
    Image.new("RGB", (800, 600), "white").save(source)
    font = {"latin": "Arial", "ea": "Arial", "size_pt": 12}
    chart = {
        "id": "bar", "type": "chart", "bbox": [20, 20, 520, 300], "z": 1,
        "evidence_ids": ["ev-bar"], "chart_type": "bar", "categories": ["A", "B"],
        "series": [{"name": "S", "values": [10, 20], "color": "2266DD"}],
        "font": font, "has_legend": False, "show_data_labels": True,
        "bar_direction": "column", "bar_grouping": "clustered",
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
        receipt = ROOT / host_baseline.read(quality)["validation_receipt"]
        assert receipt.is_file() and not receipt.is_relative_to(quality.parent)
        with ZipFile(result["pptx"]) as package:
            chart_path = next(name for name in package.namelist() if name.endswith("/charts/chart1.xml"))
            chart_xml = ElementTree.fromstring(package.read(chart_path))
            assert chart_xml.find(".//{*}dLbls/{*}showVal").get("val") == "1"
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


@pytest.mark.parametrize("skip_edits,resume_legacy", [(False, False), (True, False), (True, True)])
def test_native_baseline_registers_ir_and_deck_before_scoring(tmp_path, monkeypatch, skip_edits, resume_legacy):
    from product import native_synthesis
    from product.runtime.state import RuntimeConflict, RuntimeState

    job = tmp_path / "job"
    inputs = job / "inputs"
    inputs.mkdir(parents=True)
    source = inputs / "page.png"
    Image.new("RGB", (160, 90), "white").save(source)
    source_sha = digest(source)
    write(job / "request.json", {
        "sources": [source.name], "reconstruction_mode": "native_synthesis",
        "skip_office_item_checks": skip_edits,
    })
    probes = []

    def prepare(service, state, current, directory, *, sources):
        scene, marks, ocr = (directory / name for name in ("scene.json", "marks.json", "ocr.json"))
        write(scene, {"selected": {}})
        write(marks, {"rows": []})
        write(ocr, {"lines": []})
        current.update(
            pages=[{"scene": str(scene), "snapshot": {"path": str(source), "source_sha256": sources[0]}}],
            experiment_marks={"1": str(marks)}, ocr={"1": str(ocr)}, host_evidence={"1": {"source_sha256": sources[0]}},
        )
        return {"pages": 1}

    def reconstruct(paths, output, **kwargs):
        page = output / "page-01"
        ir = page / "slideir.json"
        write(ir, {
            "source_sha256": source_sha,
            "nodes": [{"id": "chart-band", "type": "shape", "bbox": [20, 20, 20, 20]}],
        })
        pptx = output / "result.pptx"
        pptx.write_bytes(b"test-bound-result")
        preview = page / "page-01-before.png"
        shutil.copyfile(source, preview)
        return {"pages": [{"ir": str(ir)}], "renders": [str(preview)], "pptx": str(pptx), "pptx_sha256": digest(pptx)}

    def unavailable_office(state, pptx, irs, directory):
        probes.append(str(pptx))
        return {"status": "UNKNOWN", "pptx_sha256": digest(pptx), "office_directory": str(directory)}

    if resume_legacy:
        state = RuntimeState(job)
        arguments = {"sources": [source_sha]}
        state.mutate("prepare", arguments, None, "host-stage0-prepare",
                     lambda c, d: prepare(None, state, c, d, sources=arguments["sources"]))

        def legacy_binding(current, directory):
            scene = job / "host-baseline/native-synthesis/page-01/scene.json"
            write(scene, {"selected": {}})
            current["pages"][0]["scene"] = str(scene)
            current["composition"] = {"artifacts": {}, "office": {"status": "NOT_RUN"}}
            return {"mode": "native_synthesis"}

        state.mutate("native-synthesis", arguments, None, "host-stage0-native-synthesis", legacy_binding)

    monkeypatch.setattr(host_baseline, "prepare_all", prepare)
    monkeypatch.setattr(native_synthesis, "reconstruct_deck_native", reconstruct)
    monkeypatch.setattr(RuntimeService, "office_check", staticmethod(unavailable_office))
    monkeypatch.setattr(host_baseline, "score_page", lambda *args, **kwargs: {"objects": []})
    host_baseline.ensure_baseline(job)
    current = host_baseline.read(job / "host-baseline/state.json")
    comp = RuntimeService.composition(current)
    pptx = Path(comp["artifacts"]["pptx"])
    page = current["pages"][0]
    assert comp["files"][str(pptx)] == digest(pptx)
    assert page["ir"] in comp["files"]
    assert page["scene"] != comp["object_scenes"]["1"]
    assert set(RuntimeService.composed_objects(comp, 1, page)) == {"chart-band"}
    assert probes == ([] if skip_edits else [str(pptx)])
    score = host_baseline.read(job / "host-baseline/scorecard.json")
    assert score["pages"][0]["staged_selected_ids"] == ["chart-band"]
    assert not score["verified"]
    pptx.write_bytes(b"changed-after-composition")
    with pytest.raises(RuntimeConflict, match="artifacts changed"):
        RuntimeService.composition(current)
