"""Guard the v22 module boundaries and historical import contracts."""
import ast
import builtins
import dis
import importlib
from pathlib import Path
from types import CodeType

import pytest

ROOT = Path(__file__).parents[1] / 'product' / 'native_synthesis'


def test_recursive_bytecode_has_no_unresolved_globals():
    missing = []
    paths = sorted([*ROOT.rglob('*.py'), *(ROOT.parent / 'config').rglob('*.py')])
    for path in paths:
        parts = path.relative_to(ROOT.parent.parent).with_suffix('').parts
        module_name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        module = importlib.import_module(module_name)
        available = set(vars(module)) | set(vars(builtins))
        pending = [compile(path.read_text(encoding='utf-8'), str(path), 'exec')]
        while pending:
            code = pending.pop()
            for instruction in dis.get_instructions(code):
                if instruction.opname == 'LOAD_GLOBAL' and instruction.argval not in available:
                    missing.append((module_name, code.co_qualname, instruction.argval))
            pending.extend(value for value in code.co_consts if isinstance(value, CodeType))
    assert not missing, missing


def test_retained_scripts_do_not_import_deleted_modules():
    deleted = set('''check_parallel_baseline check_parallel_result diagnose_candidate_assets
        diagnose_region_baseline freeze_candidate_evidence freeze_parallel_baseline
        inspect_review_deck object_build object_experiment object_experiment_server
        object_review package_candidate_report package_region_report package_review_previews
        prepare_parallel_rebuild probe_go_vision review_region_regression run_batch_assets
        run_r1205_assets_local run_region_regression run_single_asset summarize_r1205'''.split())
    violations = []
    for path in ROOT.parents[1].glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '', *(alias.name for alias in node.names)]
            else:
                continue
            for name in names:
                if deleted.intersection(name.split('.')):
                    violations.append((path.name, node.lineno, name))
    assert not violations, violations


def test_module_size_limits():
    for path in ROOT.rglob('*.py'):
        assert len(path.read_text(encoding='utf-8').splitlines()) <= 750, path
    for name in ('style_measure', 'asset_cutout', 'cv_anchors', 'blueprint',
                 'clean_canvas', 'regional_gate', 'one_shot_review', 'crop_review',
                 'synthesizer', 'pipeline'):
        assert len((ROOT / f'{name}.py').read_text(encoding='utf-8').splitlines()) <= 95
    modules = list(ROOT.rglob('*.py')) + list((ROOT.parent / 'config').rglob('*.py'))
    assert len(modules) >= 45
    orchestration = ROOT / 'orchestration'
    assert {path.stem for path in orchestration.glob('*.py')} >= {
        '__init__', 'stage_adapters', 'bg_refresh', 'page_runner', 'deck_runner', 'cli',
    }
    for path in orchestration.glob('*.py'):
        assert len(path.read_text(encoding='utf-8').splitlines()) <= 680, path
    assert len((ROOT / 'pipeline.py').read_text(encoding='utf-8').splitlines()) <= 90
    limits = {'geometry.py': 239, 'color_lab.py': 239,
              'ink_masks.py': 239, 'state.py': 179}
    for package in ('core', 'perception', 'planning'):
        for path in (ROOT / package).glob('*.py'):
            limit = limits.get(path.name, 700) if package == 'core' else 700
            assert len(path.read_text(encoding='utf-8').splitlines()) <= limit, path
    style_layout = ROOT / 'style_layout'
    expected = {
        '__init__', 'typography_primitives', 'decorations', 'surface_sampling',
        'containment_dag', 'grid_alignment', 'badge_composites', 'typography_fit',
        'scenery_and_runs', 'text_grid', 'text_deoverlap', 'solver',
    }
    assert {path.stem for path in style_layout.glob('*.py')} >= expected
    for path in style_layout.glob('*.py'):
        assert len(path.read_text(encoding='utf-8').splitlines()) <= 750, path
    assert len((ROOT / 'style_measure.py').read_text(encoding='utf-8').splitlines()) <= 90
    assets = ROOT / 'assets'
    assert {path.stem for path in assets.glob('*.py')} >= {
        '__init__', 'alpha_unmix', 'widget_solid_core', 'sphere_disc_icons',
        'icon_cutout', 'photo_clean', 'post_alignment', 'svg_vectorizer',
        'extractor_helpers', 'extractor',
    }
    for path in assets.glob('*.py'):
        assert len(path.read_text(encoding='utf-8').splitlines()) <= 750, path
    for name in ('asset_cutout', 'svg_vectorizer'):
        assert len((ROOT / f'{name}.py').read_text(encoding='utf-8').splitlines()) <= 80
    packages = {
        'canvas': {'footprint', 'donor_and_layerd', 'plane_and_lama', 'builder'},
        'calibration': {'text_calibration', 'table_calibration', 'text_spacing', 'office_loop'},
        'review': {'gate_checks', 'regional_evaluator', 'patch_groups', 'hybrid_merge',
                   'auto_repairs', 'crop_vlm', 'patch_apply', 'patch_request'},
        'emit': {'group_order', 'ir_emitter', 'compiler_bridge', 'data_graphics'},
    }
    for package, expected in packages.items():
        paths = list((ROOT / package).glob('*.py'))
        assert {path.stem for path in paths} >= expected | {'__init__'}
        for path in paths:
            assert len(path.read_text(encoding='utf-8').splitlines()) <= 750, path
    for name in ('clean_canvas', 'regional_gate', 'one_shot_review', 'crop_review',
                 'synthesizer', 'compiler_bridge', 'data_graphics',
                 'text_calibration', 'table_calibration', 'text_spacing'):
        assert len((ROOT / f'{name}.py').read_text(encoding='utf-8').splitlines()) <= 80


@pytest.mark.parametrize('module,names', [
    ('cv_anchors', '''rgb_to_hex hex_to_rgb rgb_to_lab lab_to_rgb lab_chroma
        delta_e_cie2000 delta_e_rgb matching_logo_bounds expand_logo_bbox_cc
        measure_boundary_de2000 measure_slant_adj_px extract_deck_master_and_theme
        clean_ocr_lines dark_banner_surface_bbox build_cv_anchor_pack _clip_box
        _inter_area _iou _center_in _box_mask _estimate_canvas_field_lab
        _fit_channel_affine _apply_affine _geometric_median_stack _measure_slide_theme
        _quick_interior_fg_mask _estimate_char_em _line_local_bg_lab _col_runs_from_mask
        _deoverlap_ocr_rows_lab _is_enclosed_by_graphic_contour _detect_intrinsic_hint
        _is_ascii_alnum _surface_polarity_hint _detect_corner_geometry
        _discover_layerd_candidates _discover_polarity_agnostic_cv_candidates
        _assign_containment_and_grids _resolve_deck_page_entry'''),
    ('blueprint', '''BLUEPRINT_SYSTEM_PROMPT render_guide_image sanitize_blueprint
        extract_blueprint has_visible_ellipse_surface rejects_anchor_geometry
        _correct_domain_ocr _union_boxes _ground_compact_children _is_valid_ocr_typo_fix
        _release_sibling_anchor_collisions _is_clean_overlay_card_surface
        _trim_text_bbox_against_obstacles _is_ocr_covered_by_clean_texts
        _unwrap_blueprint_payload _is_empty_blueprint _build_deterministic_fallback_blueprint
        _draw_labeled_box _compact_ocr_context _compact_anchor_pack_context
        _load_static_master_mask _clip_box _inter_area _iou _center_in vision_actor'''),
    ('layerd_surface', '''LayerDStack TextFreeSurface DeckIconVectorPool
        load_layerd_stack build_text_free_plate extract_verified_layerd_rgba'''),
    ('deck_harmonizer', '''run_pipelined_perception_and_blueprints
        harmonize_deck_blueprints ThreadPoolExecutor'''),
])
def test_facade_exports(module, names):
    assert len((ROOT / f'{module}.py').read_text(encoding='utf-8').splitlines()) <= 65
    facade = importlib.import_module(f'product.native_synthesis.{module}')
    for name in names.split():
        assert hasattr(facade, name), (module, name)


def test_single_geometry_and_color_implementation():
    definitions = {name: [] for name in ('_inter_area', 'inter_area', 'rgb_to_lab', 'delta_e_cie2000')}
    for path in ROOT.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.FunctionDef) and node.name in definitions:
                definitions[node.name].append(path)
    assert definitions['_inter_area'] == []
    for name in ('inter_area', 'rgb_to_lab', 'delta_e_cie2000'):
        assert len(definitions[name]) == 1, definitions[name]
        assert definitions[name][0].parent.name == 'core'


@pytest.mark.parametrize('name,package', [
    ('cli', 'orchestration'),
    ('deck_harmonizer', 'planning'), ('layerd_surface', 'perception'), ('svg_vectorizer', 'assets'),
    ('text_calibration', 'calibration'), ('table_calibration', 'calibration'),
    ('text_spacing', 'calibration'), ('compiler_bridge', 'emit'), ('data_graphics', 'emit'),
])
def test_facade_module_identity(name, package, monkeypatch):
    facade = importlib.import_module(f'product.native_synthesis.{name}')
    implementation = importlib.import_module(f'product.native_synthesis.{package}.{name}')
    assert facade is implementation
    if name == 'deck_harmonizer':
        sentinel = object()
        monkeypatch.setattr(facade, 'ThreadPoolExecutor', sentinel)
        assert implementation.ThreadPoolExecutor is sentinel


def test_clipping_policies_and_rounding():
    from product.native_synthesis import asset_cutout, blueprint, cv_anchors, style_measure
    from product.native_synthesis.core import geometry
    box = [-5.123, 2.345, 20.567, 12.789]
    assert cv_anchors._clip_box(box, 100, 100) == [0.0, 2.35, 15.44, 12.79]
    assert blueprint._clip_box(box, 100, 100) == [0.0, 2.35, 20.57, 12.79]
    assert style_measure._clip_box(box, 100, 100) == blueprint._clip_box(box, 100, 100)
    assert blueprint._clip_box([], 100, 100) == [0.0, 0.0, 1.0, 1.0]
    assert cv_anchors._inter_area is geometry.inter_area
    assert cv_anchors._iou is geometry.iou
    subpixel_box = [0, 0, .5, .5]
    assert asset_cutout._iou_box(subpixel_box, subpixel_box) == 1.0
    assert geometry.iou(subpixel_box, subpixel_box) == .25 / 1.75


def test_disabled_perception_services_ignore_supplied_evidence(monkeypatch):
    import numpy as np
    from product.config import Image2PPTConfig, config_scope
    from product.native_synthesis.perception import cv_discovery

    config = Image2PPTConfig()
    config.services.layerd.enabled = False
    config.services.pp_doclayout.enabled = False
    observed = []

    def layer_candidates(source, layer_dir, ink, lines):
        observed.append(layer_dir)
        return []

    monkeypatch.setattr(cv_discovery, '_discover_layerd_candidates', layer_candidates)
    with config_scope(config):
        pack, _ = cv_discovery.build_cv_anchor_pack(
            np.full((64, 64, 3), 255, dtype=np.uint8), [],
            layer_dir='disabled-evidence',
            layout_data={'regions': [{'bbox': [4, 4, 50, 50], 'label': 'table'}]},
        )
    assert observed == [None]
    assert not any(anchor.source_kind == 'doclayout' for anchor in pack.anchors)


def test_shared_state_and_ink_functions_keep_legacy_identity():
    from product.native_synthesis import one_shot_review, regional_gate
    from product.native_synthesis.core import ink_masks, state

    for name in ('build_pixel_fg_ink_mask', 'build_shape_surface_excl_mask', 'sample_clean_surface_rgb_lab'):
        assert getattr(one_shot_review, name) is getattr(ink_masks, name)
    for name in ('_clone_asset_record', 'clone_measured_state', 'normalize_asset_bundle'):
        assert getattr(regional_gate, name) is getattr(state, name)


@pytest.mark.parametrize('facade_name,package,modules', [
    ('clean_canvas', 'canvas', 'footprint donor_and_layerd plane_and_lama builder'),
    ('regional_gate', 'review', 'gate_checks regional_evaluator patch_groups hybrid_merge'),
    ('one_shot_review', 'review', 'patch_request patch_apply'),
    ('crop_review', 'review', 'auto_repairs crop_vlm'),
    ('synthesizer', 'emit', 'group_order ir_emitter'),
])
def test_m4a_facade_exports_and_patch_forwarding(facade_name, package, modules, monkeypatch):
    facade = importlib.import_module(f'product.native_synthesis.{facade_name}')
    for name in modules.split():
        module = importlib.import_module(f'product.native_synthesis.{package}.{name}')
        path = ROOT / package / f'{name}.py'
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.FunctionDef):
                assert getattr(facade, node.name) is getattr(module, node.name)
    # Attribute replacement and restoration must reach the new implementation.
    helper = 'vision_actor' if facade_name in ('one_shot_review', 'crop_review') else 'rgb_to_lab'
    if facade_name == 'synthesizer':
        helper = '_clamp_canvas_bbox'
    original = getattr(facade, helper)
    with monkeypatch.context() as patch:
        sentinel = object()
        patch.setattr(facade, helper, sentinel)
        for name in modules.split():
            module = importlib.import_module(f'product.native_synthesis.{package}.{name}')
            if helper in module.__all__:
                assert getattr(module, helper) is sentinel
    assert getattr(facade, helper) is original


def test_asset_facade_exports_and_patch_forwarding(monkeypatch):
    from product.native_synthesis import asset_cutout
    from product.native_synthesis.assets import extractor_helpers

    for path in (ROOT / 'assets').glob('*.py'):
        if path.stem == 'svg_vectorizer':
            continue
        module = importlib.import_module(f'product.native_synthesis.assets.{path.stem}')
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.FunctionDef):
                assert getattr(asset_cutout, node.name) is getattr(module, node.name)
    original = asset_cutout.try_vectorize_monochrome_icon
    with monkeypatch.context() as patch:
        sentinel = object()
        patch.setattr(asset_cutout, 'try_vectorize_monochrome_icon', sentinel)
        assert extractor_helpers.try_vectorize_monochrome_icon is sentinel
    assert extractor_helpers.try_vectorize_monochrome_icon is original
    package = extractor_helpers.__package__
    importlib.reload(asset_cutout)
    assert extractor_helpers.__package__ == package


def test_style_facade_exports_and_patch_forwarding(monkeypatch):
    from product.native_synthesis import style_layout, style_measure
    from product.native_synthesis.style_layout import solver, text_deoverlap

    for path in (ROOT / 'style_layout').glob('*.py'):
        module = importlib.import_module(f'product.native_synthesis.style_layout.{path.stem}')
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.FunctionDef):
                assert getattr(style_measure, node.name) is getattr(module, node.name)
    for name in (
        'PX_PER_PT', '_rgb_to_hex', '_parse_hex', '_rel_lum', '_contrast_ratio',
        '_surface_chroma_cstar', '_hls_shift', '_blend_hex',
        '_adjust_ink_for_contrast_lab', '_clip_box', '_inter', '_center_in',
        '_container_usable_chord_x',
    ):
        assert getattr(style_measure, name) is getattr(style_layout, name)
    with monkeypatch.context() as patch:
        sentinel = object()
        patch.setattr(style_measure, 'measure_decoration', sentinel)
        patch.setattr(style_measure, '_align_text_grid', sentinel)
        assert solver.measure_decoration is sentinel
        assert text_deoverlap._align_text_grid is sentinel
    assert solver.measure_decoration is style_measure.measure_decoration
    assert text_deoverlap._align_text_grid is style_measure._align_text_grid
