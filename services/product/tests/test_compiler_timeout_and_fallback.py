"""Timeout isolation and optional Office calibration fallback regressions."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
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
    output.mkdir(parents=True)
    sentinel = output / 'keep.txt'
    sentinel.write_text('keep')
    ir = root / 'input.json'
    ir.write_text('{}')
    preview_bytes = io.BytesIO()
    Image.new('RGB', (2, 2), 'blue').save(preview_bytes, 'PNG')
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
            (preview / 'page-01.png').write_bytes(preview_bytes.getvalue())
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
        assert result['previews'][0].read_bytes() == preview_bytes.getvalue()
    assert sentinel.read_text() == 'keep'
    assert len(processes) == len(outcomes)
    assert len(kills) == outcomes.count('timeout')
    if bridge.os.name == 'nt':
        assert len(taskkills) == len(kills)
        assert all(command[0] == 'taskkill' and command[-1] == '/T' for command in taskkills)
    assert all(p.out.closed and p.err.closed for p in processes)
    assert not list((root / 'outputs/oc').glob('ns-*'))


@pytest.mark.parametrize('options', [{'timeout_s': 0}, {'timeout_s': -1}, {'max_attempts': 0}, {'max_attempts': -1}] + [{'max_attempts': value} for value in [True, False, 1.5]] + [{'timeout_s': value} for value in [True, False, float('nan'), float('inf')]])
def test_invalid_options(tmp_path, options):
    with pytest.raises(ValueError):
        bridge.compile_slide_irs([], tmp_path, **options)


@pytest.mark.parametrize('error', [RuntimeError('compile failed'), subprocess.TimeoutExpired('node', 180)])
@pytest.mark.parametrize('phase', ['candidate_1', 'candidate_2', 'final_verify', 'unverified'])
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

        def compile_(paths, directory):
            if phase in directory.name or phase == 'unverified' and 'candidate' in directory.name:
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
            return {n['id']: {**n, 'version': 'font', 'bbox': [10 if n['id'] == 'A' else 0, 0, 15, 10]}}

        def spacing(src, image, ir, lines):
            n = ir['nodes'][0]
            k = n['id']
            if k == 'A' and n['version'] == 'font':
                assert lines[k][0][0] == 4
            return {k: {**n, 'version': 'spacing'}}

        def verify(page, original, candidate, changes, old, new):
            if phase == 'candidate_2':
                return set()
            k = next(iter(changes))
            v = changes[k]['version']
            if k in ('B', 'C') and v == 'spacing' or k == 'C':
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
            assert fit_spacing
            return {}

        monkeypatch.setattr('product.native_synthesis.table_calibration.propose_table_calibration', tables)
        monkeypatch.setattr('product.native_synthesis.text_spacing.propose_text_spacing', spacing)
        monkeypatch.setattr(
            'product.scorecard.fidelity',
            lambda src, img: {
                'mae_rgb': float(img.mean()),
                'ssim': 0.60 if phase == 'unverified' else 0.99,
                'delta_e2000_p95': 1,
            },
        )
        ledger = {}
        package, rendered, method, changed = pipeline._calibrate_office_text(
            pages, baseline, pics, backend, root, report=ledger, max_office_renders=budget,
            fit_spacing=True
        )
        assert len(pipeline._office_text_layouts(rendered, method, package['pptx'], pages, require_png=True)) == 3
        versions = [p['ir']['nodes'][0]['version'] for p in pages]
        assert ledger.get('office_calibration_error') == str(error)
        expected = ['font', 'spacing', 'spacing'] if phase == 'candidate_2' else ['base'] * 3
        assert versions == expected
        for page in pages:
            assert json.loads(page['ir_path'].read_text()) == page['ir']
            assert page['ir_path'].name == ('joint-fit-1.json' if phase == 'candidate_2' else 'base.json')
        if phase == 'candidate_2':
            assert 'office_candidate_1' in str(package['pptx'])
        else:
            assert package == baseline

    if phase == 'unverified':
        with pytest.raises(pipeline.CalibrationVerificationError):
            run('unverified', budget=2)
    else:
        run('two' if phase == 'candidate_2' else 'mixed')


@pytest.mark.parametrize('phase,error_kind,budget', [
    ('pre', 'timeout', None), ('pre', 'runtime', None),
    ('post', 'timeout', None), ('post', 'runtime', None),
    ('post', 'verification', None), ('post', 'timeout', 2),
])
def test_real_deck_calibration_fallback(tmp_path, monkeypatch, phase, error_kind, budget):
    from PIL import Image
    from product.native_synthesis import pipeline
    from product.native_synthesis.contracts import NativeSlideBlueprint
    from test_deck_harmonizer import AssetBundle
    source=tmp_path/'source.png'
    Image.new('RGB',(40,30),'white').save(source)
    draft=tmp_path/'draft.png'
    calibrated=tmp_path/'calibrated.png'
    Image.new('RGB',(40,30),'gray').save(draft)
    Image.new('RGB',(40,30),'white').save(calibrated)
    pptx=tmp_path/'fake.pptx'; pptx.write_bytes(b'fixture')
    node=dict(id='text',type='text',bbox=[1,1,20,10],font={'size_pt':20},text='Title')
    page={}
    def reconstruct(src,work_dir,donor_paths,icon_vector_pool,ocr_data,deck_master,job,use_matting):
        work_dir.mkdir(parents=True,exist_ok=True)
        ir={'nodes':[copy.deepcopy(node)],'groups':[]}
        measured={'blueprint':NativeSlideBlueprint(),'text_nodes':[copy.deepcopy(node)],'shape_styles':{},'parent_of':{}}
        page.update(work_dir=work_dir,source_path=source,source_rgb=np.full((30,40,3),255,np.uint8),source_sha256='test',image_size=(40,30),
            measured=measured,ir=ir,ir_path=work_dir/'slideir.json',asset_bundle=AssetBundle(),bg_result={},anchor_pack=None,masks={},fonts_data={},ocr_data={},
            text_free_surface=SimpleNamespace(stack=None,prefixes=None,plate_rgb=np.full((30,40,3),255,np.uint8),settled_mask=np.zeros((30,40),bool)),
            layer_dir=None,lama_client=None,donor_paths=())
        page['pass1_state']=copy.deepcopy({k:page[k] for k in ('ir','measured','asset_bundle','bg_result')})
        page['pass1_state']['extracted_assets']=[]
        page['pass1_state']['ir_path']=work_dir/'pass1'/'slideir.json'
        pipeline.write(page['ir_path'],ir)
        return page
    monkeypatch.setattr(pipeline,'reconstruct_page_native',reconstruct)

    monkeypatch.setattr(pipeline, '_default_ocr_manifest', lambda: None)
    monkeypatch.setattr(pipeline, 'extract_deck_master_and_theme', lambda *a, **kw: {'theme': SimpleNamespace(theme_polarity='light')})
    package = {'pptx': pptx, 'previews': [draft]}
    monkeypatch.setattr(pipeline, 'compile_slide_irs', lambda *a, **kw: package)
    monkeypatch.setattr(pipeline, '_render_deck_with_provenance', lambda *a, **kw: ([draft], 'office_com'))
    monkeypatch.setattr(pipeline, '_office_text_layouts', lambda *a, **kw: {1: {}})
    errors = {'timeout': subprocess.TimeoutExpired('node', 180), 'runtime': RuntimeError('failed'),
              'verification': pipeline.CalibrationVerificationError('unverified')}
    error = errors[error_kind]
    calls = []
    def calibrate(pages, compiled, renders, backend, directory, **kwargs):
        assert compiled is package
        is_pre = directory.name == 'pre_stage5_cal'
        calls.append(is_pre)
        if is_pre and phase == 'pre' or not is_pre and phase == 'post':
            raise error
        kwargs['report']['pending_pages'] = [1]
        return compiled, renders, backend, {}
    monkeypatch.setattr(pipeline, '_calibrate_office_text', calibrate)
    def gate(*args, **kwargs):
        assert package['pptx'].read_bytes() == b'fixture'
        return dict(verdict='PASS', global_mae=0, failing_regions=[], checks={})
    monkeypatch.setattr(pipeline, 'evaluate_regional_gate', gate)
    if error_kind == 'verification' or budget is not None:
        with pytest.raises(type(error)):
            pipeline.reconstruct_deck_native([source], tmp_path/'out', canonical_16_9=None, max_office_renders=budget)
    else:
        summary = pipeline.reconstruct_deck_native([source], tmp_path/'out', canonical_16_9=None)
        assert Path(summary['pptx']).read_bytes() == b'fixture'
        if phase == 'pre':
            assert summary['pre_stage5_calibration']['pre_stage5_calibration_error'] == str(error)
        else:
            assert summary['office_calibration_error'] == str(error)
        assert json.loads((tmp_path/'out'/'summary.json').read_text()) == summary
    assert calls == [True, False]


@pytest.mark.parametrize('platform', ['nt', 'posix'])
@pytest.mark.parametrize('error', [KeyboardInterrupt(), OSError('wait failed')])
def test_interrupt_terminates_process(tmp_path, monkeypatch, error, platform):
    from product import office_host
    process = Mock()
    monkeypatch.setattr(office_host, 'os', SimpleNamespace(name=platform, killpg=Mock()))
    monkeypatch.setattr(bridge.subprocess, 'run', Mock())
    process.poll.return_value = None
    process.wait.side_effect = [error, 0]
    monkeypatch.setattr(bridge.subprocess, 'Popen', Mock(return_value=process))
    cleanup = Mock(wraps=office_host._terminate_process_tree)
    monkeypatch.setattr(office_host, '_terminate_process_tree', cleanup)
    with pytest.raises(type(error)):
        bridge._run_compose_once(['node'], tmp_path, 180)
    cleanup.assert_called_once_with(process)
    process.kill.assert_called_once_with()
    assert process.wait.call_args.kwargs == {'timeout': 15}
    options = bridge.subprocess.Popen.call_args.kwargs
    assert options['start_new_session'] is (platform == 'posix')
    assert options['stdout'].closed and options['stderr'].closed


@pytest.mark.parametrize('error', [FileNotFoundError(), subprocess.TimeoutExpired('taskkill', 15)])
def test_taskkill_failure_still_kills_and_reaps(monkeypatch, error):
    monkeypatch.setattr(bridge, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(bridge.subprocess, 'run', Mock(side_effect=error))
    process = Mock(pid=123)
    process.poll.return_value = None
    bridge._terminate_process_tree(process)
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=15)


def test_posix_group_cleanup(monkeypatch):
    monkeypatch.setattr(bridge, 'signal', SimpleNamespace(SIGKILL=9))
    killpg = Mock(side_effect=ProcessLookupError())
    monkeypatch.setattr(bridge, 'os', SimpleNamespace(name='posix', killpg=killpg))
    process = Mock(pid=123)
    process.poll.return_value = None
    bridge._terminate_process_tree(process)
    killpg.assert_called_once_with(123, bridge.signal.SIGKILL)
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=15)
