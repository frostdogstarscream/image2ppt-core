"""Permanent dependency, modularity and pure serialization contracts."""
import ast
import builtins
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

PRODUCT = Path(__file__).resolve().parents[1] / 'product'
ROOT = PRODUCT.parents[2]
NATIVE = 'product.native_synthesis.'
FACADES = set("""
    pipeline blueprint cv_anchors style_measure asset_cutout clean_canvas regional_gate
    one_shot_review crop_review synthesizer cli compiler_bridge data_graphics deck_harmonizer
    layerd_surface svg_vectorizer text_calibration table_calibration text_spacing
""".split())
LAYERS = set("core perception planning style_layout assets canvas emit calibration review orchestration".split())


@pytest.fixture(scope='module')
def sources():
    modules = {}
    for path in PRODUCT.rglob('*.py'):
        name = '.'.join(path.relative_to(PRODUCT.parent).with_suffix('').parts).removesuffix('.__init__')
        source = path.read_text(encoding='utf-8-sig')
        modules[name] = (path, len(source.splitlines()), ast.parse(source, filename=str(path)))
    return modules


def import_graph(sources, *, include_base=True, local=True, prefixes=False, parents=False):
    result = {}
    for name, (path, _, tree) in sources.items():
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        targets = set()
        pending = [tree]
        while pending:
            statement = pending.pop()
            if not local and isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            pending.extend(ast.iter_child_nodes(statement))
            if isinstance(statement, ast.Import):
                targets.update(alias.name for alias in statement.names)
            elif isinstance(statement, ast.ImportFrom):
                base = importlib.util.resolve_name('.' * statement.level + (statement.module or ''), package)
                if include_base:
                    targets.add(base)
                for alias in statement.names:
                    child = base + '.' + alias.name
                    targets.add(child if child in sources else base)
        targets.intersection_update(sources)
        if prefixes:
            for target in targets.copy():
                while '.' in target:
                    target = target.rpartition('.')[0]
                    if not name.startswith(target + '.') and target in sources:
                        targets.add(target)
        parent = name.rpartition('.')[0]
        if parents and parent in sources:
            targets.add(parent)
        result[name] = targets - {name}
    return result


def strongly_connected_components(graph):
    """Tarjan traversal. Each completed root pops one maximal component."""
    indices = {}
    low = {}
    stack = []
    pending = set()
    components = []

    def visit(node):
        indices[node] = low[node] = len(indices)
        stack.append(node)
        pending.add(node)
        for child in graph[node]:
            if child not in indices:
                visit(child)
                low[node] = min(low[node], low[child])
            elif child in pending:
                low[node] = min(low[node], indices[child])
        if low[node] == indices[node]:
            component = []
            while True:
                child = stack.pop()
                pending.remove(child)
                component.append(child)
                if child == node:
                    break
            components.append(sorted(component))

    for node in graph:
        if node not in indices:
            visit(node)
    return components


@pytest.mark.parametrize('rules', [
    pytest.param(dict(include_base=False), id='concrete'),
    pytest.param(dict(include_base=False, local=False), id='concrete-module-scope'),
    pytest.param({}, id='base-and-child'),
    pytest.param(dict(prefixes=True), id='target-ancestors'),
    pytest.param(dict(parents=True), id='parent-initializers'),
    pytest.param(dict(parents=True, local=False), id='parent-initializers-module-scope'),
    pytest.param(dict(prefixes=True, parents=True), id='target-ancestors-and-parent-initializers'),
    pytest.param(dict(prefixes=True, parents=True, local=False), id='ancestors-and-parents-module-scope'),
])
def test_product_import_graph_is_acyclic(sources, rules):
    edges = import_graph(sources, **rules)
    cycles = [group for group in strongly_connected_components(edges) if len(group) > 1]
    assert cycles == []


def test_implementation_imports_point_downward(sources):
    edges = import_graph(sources)
    violations = []
    for name, targets in edges.items():
        layer = name.removeprefix(NATIVE).split('.')[0]
        for target in targets:
            if name.startswith(NATIVE) and layer in LAYERS and target.removeprefix(NATIVE) in FACADES:
                violations.append((name, target))
            if name.startswith(NATIVE + 'core.') and target.startswith(NATIVE + 'assets'):
                violations.append((name, target))
            if name.startswith(NATIVE + 'perception.') and target.startswith((NATIVE + 'canvas', NATIVE + 'assets')):
                violations.append((name, target))
            if (name == 'product.office_host' or name.startswith('product.config')) and target.startswith('product.native_worker'):
                violations.append((name, target))
    assert violations == []


def test_cold_geometry_import_loads_at_most_fifteen_product_modules():
    result = subprocess.run(
        [sys.executable, '-c', "import json, sys; import product.native_synthesis.core.geometry; "
         "print(json.dumps(sorted(m for m in sys.modules if m.startswith('product.'))))"],
        cwd=PRODUCT.parent, capture_output=True, text=True, check=True,
    )
    modules = json.loads(result.stdout)
    assert NATIVE + 'core.geometry' in modules
    assert len(modules) <= 15, modules


def test_package_exports_are_discoverable_before_loading_implementations():
    script = """
import importlib
import sys

packages = ['product.config', 'product.native_synthesis'] + [
    'product.native_synthesis.' + layer
    for layer in ('style_layout', 'assets', 'core', 'perception', 'planning', 'emit', 'review')
]
for package in packages:
    module = importlib.import_module(package)
    assert set(module.__all__) <= set(dir(module))
children = {name for name in sys.modules if any(name.startswith(package + '.') for package in packages)}
assert not children.difference(packages), children
for package in packages:
    module = sys.modules[package]
    for name in module.__all__:
        assert getattr(module, name) is vars(module)[name], (package, name)
"""
    subprocess.run([sys.executable, '-c', script], cwd=PRODUCT.parent, check=True)


def test_module_and_function_line_budgets(sources):
    violations = []
    for name, (path, length, tree) in sources.items():
        limit = 249 if name == NATIVE + 'emit.ir_emitter' else 750
        if name == 'product.scorecard':
            limit = 350
        if length > limit:
            violations.append((name, length, limit))
        if name.startswith(NATIVE):
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.end_lineno - fn.lineno + 1 > 250:
                    violations.append((name, fn.name, fn.end_lineno - fn.lineno + 1))
    assert violations == []


def test_build_slide_ir_in_memory_is_repeatable_and_write_free(tmp_path, monkeypatch):
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from product.native_synthesis.emit.ir_emitter import build_slide_ir_document, synthesize_slide_ir
    from PIL import Image

    source = tmp_path / 'input.png'
    Image.new('RGB', (100, 80), 'white').save(source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    rgba = np.full((32, 40, 4), 255, np.uint8)
    rgba[0, :, 3] = 0
    measured = {
        'blueprint': NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[1, 2, 40, 32])]),
        'decorations': {'card': {'card_rgba': rgba, 'card_bbox': [1, 2, 40, 32]}},
        'text_nodes': [dict(id='label', text='Value', bbox=[1, 45, 50, 20], color='000000',
                            font=dict(latin='Microsoft YaHei', ea='Microsoft YaHei', size_pt=12))],
    }
    assets = {'assets': [], 'suppressed_text_ids': ['unused']}
    before = copy.deepcopy(measured)
    before_bundle = copy.deepcopy(assets)
    args = (source, sha, (100, 80), (100, 80), measured, {'color': 'FFFFFF'})
    dest = tmp_path / 'new-output'

    def reject(*args, **kwargs):
        pytest.fail('filesystem mutation during in-memory SlideIR construction')

    def read_only(original):
        def open_file(file, mode='r', *args, **kwargs):
            if any(flag in mode for flag in 'wax+'):
                reject()
            return original(file, mode, *args, **kwargs)
        return open_file

    with monkeypatch.context() as patch:
        for module, name in [(os, 'mkdir'), (os, 'replace'), (os, 'rename'), (os, 'link'),
                             (shutil, 'copyfile'), (shutil, 'copy2')]:
            patch.setattr(module, name, reject)
        patch.setattr(builtins, 'open', read_only(builtins.open))
        patch.setattr(io, 'open', read_only(io.open))
        ir = build_slide_ir_document(*args, out_dir=dest, asset_bundle=assets)
        assert ir == build_slide_ir_document(*args, out_dir=dest, asset_bundle=assets)
    assert not dest.exists()
    for key in ('blueprint', 'text_nodes'):
        assert measured[key] == before[key]
    assert measured.keys() == before.keys()
    assert measured['decorations']['card'].keys() == before['decorations']['card'].keys()
    assert measured['decorations']['card']['card_bbox'] == before['decorations']['card']['card_bbox']
    np.testing.assert_array_equal(rgba, before['decorations']['card']['card_rgba'])
    assert assets == before_bundle
    staged, path = synthesize_slide_ir(*args, out_dir=dest, asset_bundle=assets)
    assert staged == ir and path.is_file()
    card = next(a for a in ir['assets'] if a['id'] == 'ast-card-card')
    assert hashlib.sha256((dest / card['path']).read_bytes()).hexdigest() == card['sha256']


def test_active_skill_contracts():
    codex = ROOT / 'skills/image2ppt'
    claude = ROOT / 'skills/image2ppt-claude'
    for root in (codex, claude):
        docs = '\n'.join(path.read_text('utf-8') for path in root.rglob('*.md'))
        assert not re.search(r'`(?:replay|regress|resume)`|image2ppt\.(?:ps1|sh)\s+(?:replay|regress|resume)\b', docs)
        assert not re.search(r'<\s*10\s*px', docs)
        assert not re.search(r'"latin"\s*:\s*"Arial"\s*,\s*"ea"\s*:\s*"Microsoft YaHei"', docs)
        spec = (root / 'references/slideir.md').read_text('utf-8')
        assert '"latin": "Microsoft YaHei", "ea": "Microsoft YaHei"' in spec
        assert '<14px' in spec and '1080p' in spec
    codex_entry = (codex / 'SKILL.md').read_text('utf-8')
    claude_entry = (claude / 'SKILL.md').read_text('utf-8')
    assert 'text-only' in codex_entry and 'sync_codex_skill' in codex_entry
    assert './image2ppt.sh doctor' in claude_entry and 'bash' in claude_entry
    assert codex_entry != claude_entry
    assert not (codex / 'references/legacy-manual-workflow.md').exists()
    assert (ROOT / 'docs/archive/legacy-manual-workflow.md').is_file()


def test_sync_manifest_covers_product_tree(sources):
    manifest = set(runpy.run_path(str(ROOT / 'scripts/sync_to_4090.py'))['SYNC_FILES'])
    expected = {path.relative_to(ROOT).as_posix() for path, _, _ in sources.values()}
    expected.add('docs/archive/legacy-manual-workflow.md')
    assert expected <= manifest
    assert all((ROOT / relative).is_file() for relative in manifest)


def test_archived_workflow_reference_links_resolve_and_sync():
    archive = ROOT / 'docs/archive/legacy-manual-workflow.md'
    links = re.findall(r'\[[^\]]+\]\(([^)]+)\)', archive.read_text('utf-8'))
    manifest = runpy.run_path(str(ROOT / 'scripts/sync_to_4090.py'))['STATIC_SYNC_FILES']
    targets = {(archive.parent / link).resolve() for link in links}
    for filename in ('slideir.md', 'core.md', 'native-product.md'):
        target = ROOT / 'skills/image2ppt/references' / filename
        assert target.is_file()
        assert target in targets
        assert target.relative_to(ROOT).as_posix() in manifest


def test_standalone_source_archive_runs_its_own_tests(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / 'exports/build_source_package.py'), '--output-dir', str(tmp_path)],
        capture_output=True, check=True, encoding='utf-8',
    )
    archive = Path(json.loads(result.stdout)['archive'])
    with ZipFile(archive) as bundle:
        bundle.extractall(tmp_path / 'unpacked')
    package = tmp_path / 'unpacked/image2ppt'
    assert (package / 'scripts/fidelity_gate.py').read_bytes() == (ROOT / 'scripts/fidelity_gate.py').read_bytes()
    for source in (ROOT / 'skills/image2ppt').rglob('*'):
        if source.is_file():
            installed = package / '.agents/skills/image2ppt' / source.relative_to(ROOT / 'skills/image2ppt')
            assert source.read_bytes() == installed.read_bytes()
    command = (['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'image2ppt.ps1', 'test']
               if os.name == 'nt' else ['bash', 'image2ppt.sh', 'test'])
    subprocess.run(command, cwd=package, check=True)


@pytest.mark.parametrize('order', ['single', 'native-first', 'native-second'])
def test_facade_patch_keeps_distinct_geometry_clipping_policy(monkeypatch, order):
    from product.native_synthesis import cv_anchors
    from product.native_synthesis.core import geometry
    from product.native_synthesis.perception import cv_discovery

    def check_bindings(expected):
        assert cv_anchors._clip_box is cv_discovery._clip_box is expected
        assert geometry._clip_box is geometry.clip_box_preserve_size
        assert geometry.union_boxes([[-5, 2, 20, 10]], 100, 80)[2] == 20

    check_bindings(geometry.clip_box)
    native = geometry.clip_box_preserve_size
    replacement = lambda box, w, h: geometry.clip_box(box, w, h)
    first, second = (replacement, native) if order == 'native-second' else (native, replacement)
    with monkeypatch.context() as outer:
        outer.setattr(cv_anchors, '_clip_box', first)
        check_bindings(first)
        if order != 'single':
            with monkeypatch.context() as inner:
                inner.setattr(cv_anchors, '_clip_box', second)
                check_bindings(second)
            check_bindings(first)
    check_bindings(geometry.clip_box)


@pytest.mark.parametrize(('native_first', 'expected_width'), [
    pytest.param(True, 20, id='native-first'),
    pytest.param(False, 18, id='native-second'),
])
def test_facade_undo_preserves_consumers_choice_of_outer_function(monkeypatch, native_first, expected_width):
    from product.native_synthesis import cv_anchors
    from product.native_synthesis.core import geometry
    from product.native_synthesis.perception import cv_discovery

    def cap_width(box, w, h):
        clipped = geometry.clip_box_preserve_size(box, w, h)
        clipped[2] = min(18, clipped[2])
        return clipped

    native = geometry.clip_box_preserve_size
    outer_fn, inner_fn = (native, cap_width) if native_first else (cap_width, native)
    # Restore the consumer's independent assignment at test teardown.
    monkeypatch.setattr(cv_discovery, '_clip_box', geometry.clip_box)
    with monkeypatch.context() as outer:
        outer.setattr(cv_anchors, '_clip_box', outer_fn)
        with monkeypatch.context() as inner:
            inner.setattr(cv_anchors, '_clip_box', inner_fn)
            assert cv_discovery._clip_box is inner_fn
            cv_discovery._clip_box = outer_fn
        assert cv_discovery._clip_box is outer_fn

    box = [-5, 2, 20, 10]
    pixels = np.full((80, 100, 3), 255, np.uint8)
    pixels[2:12, :20] = 0
    pack, _ = cv_discovery.build_cv_anchor_pack(
        pixels, [], layout_data={'regions': [{'bbox': box, 'label': 'picture'}]})
    anchor = next(anchor for anchor in pack.anchors if anchor.source_kind == 'doclayout')
    assert anchor.source_bbox[2] == expected_width
    assert cv_discovery._clip_box is outer_fn
    assert cv_anchors._clip_box is geometry.clip_box
    assert geometry.union_boxes([box], 100, 80)[2] == 20


def test_nested_facade_patch_recognizes_newly_loaded_consumers(monkeypatch):
    from types import ModuleType
    from product.facade import install_facade

    facade, owner, independent, late = map(ModuleType, ('facade_test', 'owner_test', 'independent_test', 'late_test'))
    original, alias, nested, rebound = (object() for _ in range(4))
    facade.hook = owner.hook = original
    independent.hook = alias
    for module in (facade, independent):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    install_facade(facade.__name__, [owner], [independent.__name__, late.__name__])
    with monkeypatch.context() as outer:
        outer.setattr(facade, 'hook', alias)
        late.hook = facade.hook
        monkeypatch.setitem(sys.modules, late.__name__, late)
        with monkeypatch.context() as inner:
            inner.setattr(facade, 'hook', nested)
            assert owner.hook is late.hook is nested
            assert independent.hook is alias
            owner.hook = rebound
        assert late.hook is alias and owner.hook is rebound
    assert facade.hook is original and owner.hook is rebound
    assert independent.hook is late.hook is alias


@pytest.mark.parametrize('manager', ['pytest', 'unittest.mock'])
def test_nested_facade_patch_reuses_earlier_and_current_values(monkeypatch, manager):
    from contextlib import contextmanager
    from types import ModuleType
    from unittest.mock import patch
    from product.facade import install_facade

    facade, owner, late = map(ModuleType, ('reuse_facade', 'reuse_owner', 'reuse_late'))
    original, outer_value = object(), object()
    facade.hook = owner.hook = original
    monkeypatch.setitem(sys.modules, facade.__name__, facade)
    install_facade(facade.__name__, [owner], [late.__name__])

    @contextmanager
    def replace(value):
        if manager == 'pytest':
            with monkeypatch.context() as layer:
                layer.setattr(facade, 'hook', value)
                yield
        else:
            with patch.object(facade, 'hook', value):
                yield

    with replace(outer_value):
        with replace(original):
            late.hook = facade.hook
            monkeypatch.setitem(sys.modules, late.__name__, late)
            with replace(outer_value):
                assert facade.hook is owner.hook is late.hook is outer_value
                with replace(outer_value):
                    stack = facade.__patch_history__['hook']
                    assert len(stack) == 4 and stack[-1] == (outer_value, [])
                assert len(stack) == 3
                owner.hook = original
            assert facade.hook is owner.hook is late.hook is original
        assert facade.hook is outer_value
        assert owner.hook is late.hook is original
    assert facade.hook is owner.hook is late.hook is original
    assert not facade.__patch_history__


def test_facade_pop_preserves_late_consumers_choice_on_next_push(monkeypatch):
    from types import ModuleType
    from unittest.mock import patch
    from product.facade import install_facade

    facade, late = ModuleType('pop_facade'), ModuleType('late_consumer')
    original, outer, middle = object(), object(), object()
    facade.hook = original
    monkeypatch.setitem(sys.modules, facade.__name__, facade)
    install_facade(facade.__name__, (), [late.__name__])

    with patch.object(facade, 'hook', outer), patch.object(facade, 'hook', middle):
        with patch.object(facade, 'hook', outer):
            late.hook = facade.hook
            monkeypatch.setitem(sys.modules, late.__name__, late)
            late.hook = middle
        with patch.object(facade, 'hook', outer):
            assert facade.hook is outer
            assert late.hook is middle
    assert facade.hook is original and late.hook is middle
    assert not facade.__patch_history__


def test_facade_repeat_push_remembers_existing_divergence(monkeypatch):
    from types import ModuleType
    from unittest.mock import patch
    from product.facade import install_facade

    facade, owner = ModuleType('repeat_facade'), ModuleType('repeat_owner')
    original, replacement = object(), object()
    facade.hook = owner.hook = original
    monkeypatch.setitem(sys.modules, facade.__name__, facade)
    install_facade(facade.__name__, [owner])

    with patch.object(facade, 'hook', replacement):
        owner.hook = original
        with patch.object(facade, 'hook', replacement):
            assert owner.hook is original
            owner.hook = replacement
            with patch.object(facade, 'hook', original):
                assert facade.hook is original
                assert owner.hook is replacement
    assert facade.hook is original and owner.hook is replacement
    assert not facade.__patch_history__


@pytest.mark.parametrize('early_load', [True, False], ids=['early', 'late'])
def test_facade_restores_tracked_consumer_while_registry_is_masked(monkeypatch, early_load):
    from types import ModuleType
    from product.facade import install_facade

    facade = ModuleType('masked_facade')
    consumer = ModuleType('masked_consumer')
    substitute = ModuleType(consumer.__name__)
    original, outer, inner, child = (object() for _ in range(4))
    facade.hook = original
    monkeypatch.setitem(sys.modules, facade.__name__, facade)
    install_facade(facade.__name__, (), [consumer.__name__])
    if early_load:
        consumer.hook = facade.hook
        monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
    with monkeypatch.context() as outer_scope:
        outer_scope.setattr(facade, 'hook', outer)
        if not early_load:
            consumer.hook = facade.hook
            monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
        with monkeypatch.context() as inner_scope:
            inner_scope.setattr(facade, 'hook', inner)
            substitute.hook = facade.hook
            inner_scope.setitem(sys.modules, consumer.__name__, substitute)
            with monkeypatch.context() as child_scope:
                child_scope.setattr(facade, 'hook', child)
                assert consumer.hook is substitute.hook is child
            assert consumer.hook is substitute.hook is inner
        assert sys.modules[consumer.__name__] is consumer
        assert consumer.hook is outer
        assert substitute.hook is inner
    assert consumer.hook is (original if early_load else outer)
    assert facade.hook is original and not facade.__patch_history__


def test_pipeline_module_hooks_drive_all_four_stage_adapters(tmp_path, monkeypatch):
    from product.native_synthesis import pipeline
    from product.native_synthesis.contracts import AssetBundle, NativeSlideBlueprint
    from product.native_synthesis.orchestration import stage_adapters

    blueprint = NativeSlideBlueprint()
    measured = dict(blueprint=blueprint, shape_styles={}, parent_of={})
    rgb = np.zeros((20, 20, 3), np.uint8)
    calls = []

    def hook(name, result):
        def invoke(*args, **kwargs):
            calls.append(name)
            return result
        return SimpleNamespace(**{name: invoke})

    hooks = {
        '_style_measure_mod': hook('solve_style_and_layout', {}),
        '_clean_canvas_mod': hook('build_clean_background', {}),
        '_asset_cutout_mod': hook('extract_visual_assets', ([], {})),
        '_synthesizer_mod': hook('synthesize_slide_ir', ({}, tmp_path / 'slideir.json')),
    }
    with monkeypatch.context() as patch:
        for name, replacement in hooks.items():
            patch.setattr(pipeline, name, replacement)
            assert getattr(stage_adapters, name) is replacement
        pipeline._run_stage2_solver(rgb, None, blueprint, [], {})
        pipeline._run_stage3_clean_canvas(rgb, measured, [], tmp_path, rel_out_path='bg.png')
        pipeline._run_stage4_extract_assets(rgb, measured, [], tmp_path, assets_subdir='assets')
        pipeline._run_stage6_synthesize_ir(
            source_path=tmp_path / 'source.png', source_sha256='a' * 64, image_size=(20, 20),
            measured=measured, bg_result={}, asset_bundle=AssetBundle(), ocr_lines=[], out_dir=tmp_path,
        )
    assert calls == ['solve_style_and_layout', 'build_clean_background', 'extract_visual_assets', 'synthesize_slide_ir']
    for name, replacement in hooks.items():
        assert getattr(stage_adapters, name) is getattr(pipeline, name)
        assert getattr(pipeline, name) is not replacement


@pytest.fixture
def card_slide(tmp_path):
    from PIL import Image
    from product.native_synthesis.contracts import NativeSlideBlueprint

    source = tmp_path / 'input.png'
    Image.new('RGB', (64, 48), 'white').save(source)
    bbox = [2, 3, 35, 23]
    rgba = np.random.default_rng(195).integers(0, 256, (23, 35, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    measured = dict(
        blueprint=NativeSlideBlueprint(shapes=[dict(id='glow', role='card', bbox=bbox)]),
        decorations={'glow': dict(card_rgba=rgba, card_bbox=bbox)},
    )
    return source, hashlib.sha256(source.read_bytes()).hexdigest(), (64, 48), (64, 48), measured, {}


def test_historical_serializer_exports_calls_and_patch_forwarding(card_slide, tmp_path, monkeypatch):
    from product.native_synthesis import synthesizer
    from product.native_synthesis.emit import ir_emitter, ir_nodes, ir_normalize, resource_staging
    from product.native_synthesis.synthesizer import (
        normalize_ir_inputs, normalize_presentation_fonts, serialize_ir_nodes, stage_ir_resources,
    )

    assert normalize_presentation_fonts([]) == []
    normalized = normalize_ir_inputs(card_slide[4], None, [], 64, 48)
    in_memory = serialize_ir_nodes(normalized, {}, 64, 48)
    assert in_memory == serialize_ir_nodes(normalized, {}, cw=64, ch=48)
    destination = tmp_path / 'old-caller'
    staged = serialize_ir_nodes(normalized, {}, destination, 64, 48)
    assert in_memory == staged
    card = staged[2][0]
    assert hashlib.sha256((destination / card['path']).read_bytes()).hexdigest() == card['sha256']
    for fn, implementation in [
        (normalize_ir_inputs, ir_normalize), (normalize_presentation_fonts, ir_normalize),
        (serialize_ir_nodes, ir_nodes), (stage_ir_resources, resource_staging),
    ]:
        name = fn.__name__
        assert name in ir_emitter.__all__ and name in synthesizer.__all__
        with monkeypatch.context() as patch:
            replacement = object()
            patch.setattr(synthesizer, name, replacement)
            assert getattr(implementation, name) is getattr(ir_emitter, name) is replacement
        assert getattr(implementation, name) is getattr(ir_emitter, name) is fn


@pytest.mark.parametrize('occupied_count', [1, 2, 3])
def test_source_name_collision_matches_pure_and_staged_ir(card_slide, tmp_path, monkeypatch, occupied_count):
    from product.native_synthesis.emit import group_order
    from product.native_synthesis.emit.ir_emitter import build_slide_ir_document, synthesize_slide_ir

    destination = tmp_path / 'reused'
    destination.mkdir()
    source, sha = card_slide[:2]
    names = [source.name, f'source-{sha[:12]}.png', f'source-{sha}.png']
    occupied = {destination / name: name.encode() for name in names[:occupied_count]}
    for path, content in occupied.items():
        path.write_bytes(content)
    if occupied_count == len(names):
        def reject_staging(*args, **kwargs):
            pytest.fail('source filename conflict must be detected before staging')

        monkeypatch.setattr(group_order, 'NamedTemporaryFile', reject_staging)
        for build in (build_slide_ir_document, synthesize_slide_ir):
            with pytest.raises(ValueError, match='^Staged source image filename conflict in output directory$'):
                build(*card_slide, out_dir=destination)
            assert {path: path.read_bytes() for path in destination.iterdir()} == occupied
        return

    ir = build_slide_ir_document(*card_slide, out_dir=destination)
    assert {path: path.read_bytes() for path in destination.iterdir()} == occupied
    assert ir['source_image'] == names[occupied_count]
    staged, saved = synthesize_slide_ir(*card_slide, out_dir=destination)
    assert staged == ir == json.loads(saved.read_text('utf-8'))
    assert hashlib.sha256((destination / ir['source_image']).read_bytes()).hexdigest() == ir['source_sha256'] == sha
    assert {path: path.read_bytes() for path in occupied} == occupied


def test_staged_source_skips_directories_and_reuses_matching_file(card_slide, tmp_path, monkeypatch):
    from product.native_synthesis.emit import group_order
    from product.native_synthesis.emit.ir_emitter import build_slide_ir_document, synthesize_slide_ir

    source, sha = card_slide[:2]
    destination = tmp_path / 'reused'
    (destination / source.name).mkdir(parents=True)
    (destination / f'source-{sha[:12]}.png').mkdir()
    existing = destination / f'source-{sha}.png'
    existing.write_bytes(source.read_bytes())
    monkeypatch.setattr(group_order, 'NamedTemporaryFile', lambda **kw: pytest.fail('matching source copied'))
    ir = build_slide_ir_document(*card_slide, out_dir=destination)
    staged, _ = synthesize_slide_ir(*card_slide, out_dir=destination)
    assert ir == staged and ir['source_image'] == existing.name


def test_card_png_encodes_once_then_reuses_exact_bytes(card_slide, tmp_path, monkeypatch):
    from PIL import Image
    from product.native_synthesis.emit.ir_emitter import synthesize_slide_ir

    # Distinct pixels keep the first emit cold regardless of other tests' ordering.
    card_slide[4]['decorations']['glow']['card_rgba'][0, 0, 0] ^= 1
    save = Image.Image.save
    encodes = []

    def count(image, *args, **kwargs):
        if image.mode == 'RGBA' and kwargs.get('format') == 'PNG':
            encodes.append(image.size)
        return save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, 'save', count)
    destination = tmp_path / 'cards'
    for iteration in range(2):
        ir, path = synthesize_slide_ir(*card_slide, out_dir=destination)
        assert encodes == ([(35, 23)] if iteration == 0 else [])
        encodes.clear()
        assert json.loads(path.read_text('utf-8')) == ir
        card = ir['assets'][0]
        assert hashlib.sha256((destination / card['path']).read_bytes()).hexdigest() == card['sha256']
