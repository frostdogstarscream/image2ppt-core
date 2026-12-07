"""Timeout isolation and optional Office calibration fallback regressions."""
import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.emit import compiler_bridge as bridge


@pytest.mark.parametrize('scratch', [True, False])
@pytest.mark.parametrize('outcomes', [('timeout', 0), ('timeout', 'timeout'), (7,), (0,)])
@pytest.mark.parametrize('slides', [1, 3])
def test_compose_attempts(tmp_path, monkeypatch, scratch, outcomes, slides):
    root = tmp_path / 'repo'
    root.mkdir()
    output = tmp_path / 'external' if scratch else root / 'output'
    ir = root / 'input.json'
    ir.write_text('{}')
    monkeypatch.setattr(bridge, 'ROOT', root)
    monkeypatch.setattr(bridge, 'compiler_runtime', lambda: (None, 'node'))
    monkeypatch.setattr(bridge, 'attach_svg_blips_to_pptx', lambda *args: None)
    processes = []
    kills = []

    class Process:
        def __init__(self, cmd, **kwargs):
            assert all(p.out.closed and p.err.closed for p in processes)
            if processes:
                assert not processes[-1].directory.exists() if scratch else not (Path(cmd[-1]) / 'stale').exists()
            self.directory = Path(cmd[-1])
            self.out, self.err = kwargs['stdout'], kwargs['stderr']
            self.outcome = outcomes[len(processes)]
            self.pid = 100 + len(processes)
            self.killed = False
            processes.append(self)
            (self.directory / 'stale').write_text('stale')

        def wait(self, timeout):
            if self.killed:
                assert timeout == 15
                return -9
            assert timeout == max(180, 90 * slides)
            if self.outcome == 'timeout':
                raise subprocess.TimeoutExpired('node', timeout)
            pptx = self.directory / 'deck.pptx'
            pptx.write_bytes(b'pptx')
            preview = self.directory / 'preview'
            preview.mkdir()
            (preview / 'page-01.png').write_bytes(b'png')
            self.out.write(json.dumps({'pptx': str(pptx), 'preview': str(preview)}))
            return self.outcome

        def poll(self):
            return None

        def kill(self):
            self.killed = True
            kills.append(self.pid)

    taskkills = []
    monkeypatch.setattr(bridge.subprocess, 'Popen', Process)
    monkeypatch.setattr(bridge.subprocess, 'run', lambda cmd, **kwargs: taskkills.append(cmd))
    if outcomes[-1] == 'timeout':
        with pytest.raises(RuntimeError, match='2 attempts') as caught:
            bridge.compile_slide_irs([ir] * slides, output)
        assert isinstance(caught.value.__cause__, subprocess.TimeoutExpired)
    elif outcomes[-1] == 7:
        with pytest.raises(RuntimeError, match='failed \\(7\\)'):
            bridge.compile_slide_irs([ir] * slides, output)
    else:
        result = bridge.compile_slide_irs([ir] * slides, output)
        assert result['pptx'].read_bytes() == b'pptx'
        assert result['previews'][0].read_bytes() == b'png'
    assert len(processes) == len(outcomes)
    assert len(kills) == outcomes.count('timeout')
    if bridge.os.name == 'nt':
        assert len(taskkills) == len(kills)
        assert all(command[0] == 'taskkill' and command[-1] == '/T' for command in taskkills)
    assert all(p.out.closed and p.err.closed for p in processes)
    assert not list((root / 'outputs/oc').glob('ns-*'))


@pytest.mark.parametrize('options', [{'timeout_s': 0}, {'timeout_s': -1}, {'max_attempts': 0}, {'max_attempts': -1}])
def test_invalid_options(tmp_path, options):
    with pytest.raises(ValueError):
        bridge.compile_slide_irs([], tmp_path, **options)


@pytest.mark.parametrize('error', [RuntimeError('compile failed'), subprocess.TimeoutExpired('node', 180)])
@pytest.mark.parametrize('phase', ['candidate_1', 'candidate_2', 'final_verify'])
def test_calibration_fallback(tmp_path, monkeypatch, error, phase):
    import json
    import pytest
    from PIL import Image
    from product.native_synthesis import pipeline
    from product.materialize import digest

    # Page A needs font then spacing. B and C prefer spacing with a font fallback.
    def run(case, budget=None):
        root = tmp_path / case
        root.mkdir()
        pages = []

        def write_ir(i, node):
            directory = root / str(i)
            directory.mkdir()
            ir = {'nodes': [node]}
            path = directory / 'base.json'
            path.write_text(json.dumps(ir))
            pages.append(
                dict(
                    work_dir=directory,
                    source_rgb=np.full((32, 50, 3), i, np.uint8),
                    image_size=(50, 32),
                    ir=ir,
                    ir_path=path,
                    measured={},
                )
            )

        for i, key in enumerate(('A', 'B', 'C')):
            write_ir(i, dict(id=key, type='text', text=key, bbox=[0, 0, 15, 10], version='base'))

        if case == 'center':
            from product.native_synthesis.contracts import NativeSlideBlueprint
            node = pages[0]['ir']['nodes'][0]
            pages[0]['measured'] = dict(
                blueprint=NativeSlideBlueprint(shapes=[dict(id='host', role='circle_badge', bbox=[0,0,15,10])],
                    text_blocks=[dict(id='A', parent_id='host', bbox=node['bbox'])]),
                text_nodes=[{**node, 'align':'center', 'vertical_anchor':'middle'}], font_peer_groups=[])

        def compile_(paths, directory):
            if phase in directory.name:
                raise error
            directory.mkdir()
            package = directory / 'result.pptx'
            package.write_text(json.dumps([json.loads(p.read_text()) for p in paths]) + directory.name)
            return {'pptx': package, 'previews': []}

        def render_(pptx, paths, directory, *args):
            directory.mkdir()
            pictures = []
            assert len(paths) == 3
            for i, path in enumerate(paths, 1):
                node = json.loads(path.read_text())['nodes'][0]
                value = {'base': 70, 'font': 40, 'spacing': 20}[node['version']]
                pic = directory / f'page-{i:02d}-before.png'
                Image.new('RGB', (50, 32), (value,) * 3).save(pic)
                receipt = {
                    'pptx_sha256': digest(pptx),
                    'png_sha256': digest(pic),
                    'slide': i,
                    'source_px': [50, 32],
                    'objects': {node['id']: {'lines': [dict(left=value / 10, top=2, right=20, bottom=8)]}},
                }
                (directory / f'page-{i:02d}-text.json').write_text(json.dumps(receipt))
                pictures.append(pic)
            return pictures, 'office_com'

        def font(src, image, ir, lines):
            n = ir['nodes'][0]
            if case == 'zero':
                return {}
            return {n['id']: {**n, 'version': 'font', 'bbox': [10 if n['id'] == 'A' else 0, 0, 15, 10]}}

        def spacing(src, image, ir, lines):
            n = ir['nodes'][0]
            k = n['id']
            assert case != 'default', 'default calibration must never call the spacing fitter'
            if case in ('zero', 'one', 'aa', 'ssim', 'de95', 'over_worse'):
                return {}
            if k == 'A' and n['version'] == 'font':
                assert lines[k][0][0] == 4
            return {k: {**n, 'version': 'spacing'}}

        def verify(page, original, candidate, changes, old, new):
            if phase == 'candidate_2':
                return set()
            k = next(iter(changes))
            v = changes[k]['version']
            if case == 'lock' and k == 'B':
                return set()
            if case != 'one' and (
                k in ('B', 'C') and v == 'spacing' or k == 'C' and case in ('mixed', 'budget', 'bad')
            ):
                return {k}
            return set()

        paths = [p['ir_path'] for p in pages]
        baseline = compile_(paths, root / 'baseline')
        pics, backend = render_(baseline['pptx'], paths, root / 'original')
        monkeypatch.setattr(pipeline, 'compile_slide_irs', compile_)
        monkeypatch.setattr(pipeline, '_render_deck_with_provenance', render_)
        monkeypatch.setattr(pipeline, '_verify_calibrated_text', verify)
        monkeypatch.setattr('product.native_synthesis.text_calibration.propose_text_calibration', font)
        def tables(*args, fit_spacing):
            assert fit_spacing is (case != 'default')
            return {}

        monkeypatch.setattr('product.native_synthesis.table_calibration.propose_table_calibration', tables)
        monkeypatch.setattr('product.native_synthesis.text_spacing.propose_text_spacing', spacing)
        monkeypatch.setattr(
            'product.scorecard.fidelity',
            lambda src, img: {
                'mae_rgb': float(img.mean()),
                'ssim': (0.60 if case == 'bad' and img.mean() == 70
                         else 0.9894 if case == 'ssim' and img.mean() < 70
                         else 0.9896 if case == 'aa' and img.mean() < 70 else 0.99),
                'delta_e2000_p95': (32 if case in ('over', 'over_worse') and src.mean() == 0 and img.mean() == 70
                                    else 32.1 if case == 'over_worse' and src.mean() == 0
                                    else 29 if case == 'over' and src.mean() == 0
                                    else 1.16 if case == 'de95' and img.mean() < 70
                                    else 1.14 if case == 'aa' and img.mean() < 70 else 1),
            },
        )
        ledger = {}
        package, rendered, method, changed = pipeline._calibrate_office_text(
            pages, baseline, pics, backend, root, report=ledger, max_office_renders=budget,
            **({} if case == 'default' else {'fit_spacing': True})
        )
        assert len(pipeline._office_text_layouts(rendered, method, package['pptx'], pages, require_png=True)) == 3
        if case == 'lock':
            assert ledger['office_calibration_rounds'][1][2]['proposed'] == []
            def receipt(round_no):
                directory = root / f'office_candidate_{round_no}_render'
                return ((directory / 'page-02-before.png').read_bytes(),
                        json.loads((directory / 'page-02-text.json').read_text())['objects'])
            assert receipt(1) == receipt(2)
        if case == 'center':
            assert pages[0]['ir']['nodes'][0]['bbox'] == [0, 0, 15, 10]
        versions = [p['ir']['nodes'][0]['version'] for p in pages]
        assert ledger.get('office_calibration_error') == str(error)
        expected = ['font', 'spacing', 'spacing'] if phase == 'candidate_2' else ['base'] * 3
        assert versions == expected
        if phase == 'candidate_2':
            assert 'office_candidate_1' in str(package['pptx'])
        else:
            assert package == baseline

    run('two' if phase == 'candidate_2' else 'mixed')


def test_deck_runner_optional_guards_preserve_packages():
    from product.native_synthesis.orchestration import deck_runner
    tree = ast.parse(inspect.getsource(deck_runner))
    guards = [node for node in ast.walk(tree) if isinstance(node, ast.Try)
              and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                      and child.func.attr == '_calibrate_office_text'
                      for statement in node.body for child in ast.walk(statement))]
    assert len(guards) == 2
    for guard in guards:
        probe = ast.Try(body=ast.parse('raise timeout').body, handlers=guard.handlers, orelse=[], finalbody=[])
        package = object()
        namespace = dict(deck_runner.__dict__, timeout=subprocess.TimeoutExpired('node', 180),
                         max_office_renders=None, pre_ledger={}, draft_comp=package, final_comp=package)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[])), '<guard>', 'exec'), namespace)
        assert namespace['draft_comp'] is package and namespace['final_comp'] is package
        assert namespace.get('calibration_error') or namespace['pre_ledger'].get('pre_stage5_calibration_error')
