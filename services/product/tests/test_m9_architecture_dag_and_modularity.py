"""Permanent dependency, modularity and pure serialization contracts."""
import ast
import builtins
import copy
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import re
import runpy
import shutil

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


@pytest.fixture(scope='module')
def edges(sources):
    result = {}
    for name, (path, _, tree) in sources.items():
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        targets = set()
        for statement in ast.walk(tree):
            if isinstance(statement, ast.Import):
                targets.update(alias.name for alias in statement.names)
            elif isinstance(statement, ast.ImportFrom):
                base = importlib.util.resolve_name('.' * statement.level + (statement.module or ''), package)
                targets.add(base)
                targets.update(base + '.' + alias.name for alias in statement.names)
        result[name] = targets.intersection(sources)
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


def test_product_import_graph_is_acyclic(edges):
    cycles = [group for group in strongly_connected_components(edges) if len(group) > 1]
    assert cycles == []


def test_implementation_imports_point_downward(edges):
    violations = []
    for name, targets in edges.items():
        layer = name.removeprefix(NATIVE).split('.')[0]
        for target in targets:
            if name.startswith(NATIVE) and layer in LAYERS and target.removeprefix(NATIVE) in FACADES:
                violations.append((name, target))
            if name.startswith(NATIVE + 'core.') and target.startswith(NATIVE + 'assets'):
                violations.append((name, target))
            if (name == 'product.office_host' or name.startswith('product.config')) and target.startswith('product.native_worker'):
                violations.append((name, target))
    assert violations == []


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
    assert expected <= manifest
    assert all((ROOT / relative).is_file() for relative in manifest)
