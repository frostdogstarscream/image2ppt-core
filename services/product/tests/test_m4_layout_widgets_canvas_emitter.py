"""M4 physical primitives, typed extraction and side-effect-free emission."""
import copy
from dataclasses import fields
from pathlib import Path
from unittest.mock import Mock
import zipfile

import numpy as np
from PIL import Image
import pytest

from product.materialize import digest
from product.native_synthesis.contracts import NativeSlideBlueprint, NativeShapeSpec, TextBlockSpec
from product.native_synthesis.core.planar_fit import fit_planar_rgb, render_planar_rgb
from product.native_synthesis.core.state import SlideState
from product.native_synthesis.core.geometry import clip_bbox_to_canvas, clamp_bbox_preserve_size
from product.native_synthesis.canvas.partition import CanvasState, partition_canvas
from product.native_synthesis.canvas.builder import build_clean_background
from product.native_synthesis.style_layout.font_metrics import measure_text_width_px, estimate_wrapped_lines
from product.native_synthesis.style_layout.text_grid import _unify_text_siblings
from product.native_synthesis.assets.extraction_context import AssetExtractionContext
from product.native_synthesis.assets.extractor_helpers import _extract_asset_pixels
from product.native_synthesis.assets.widget_selector import WidgetMode, select_widget_mode
from product.native_synthesis.emit.ir_emitter import synthesize_slide_ir
from product.native_synthesis.emit.compiler_bridge import compile_slide_irs


def test_planar_exact_recovery_and_texture_residual():
    coefficients = np.array([[30, 70, 120], [1, 2, 0], [2, 0, 1]], float)
    image = render_planar_rgb(coefficients, (40, 50))
    mask = np.ones((40, 50), bool)
    recovered, mae, p95 = fit_planar_rgb(image, mask)
    assert np.allclose(recovered, coefficients)
    assert max(mae, p95) < 1e-10
    assert np.array_equal(render_planar_rgb(recovered, image.shape[:2]), image)
    texture = np.repeat(((np.indices((40, 50)).sum(0) % 2) * 255)[..., None], 3, axis=2)
    _, mae, p95 = fit_planar_rgb(texture, mask)
    assert mae > 100 and p95 > 100


def test_explicit_geometry_policies():
    assert clip_bbox_to_canvas([-5, 5, 20, 10], 100, 100) == [0, 5, 15, 10]
    assert clamp_bbox_preserve_size([-5, 5, 20, 10], 100, 100) == [0, 5, 20, 10]
    assert clamp_bbox_preserve_size([95, 5, 20, 10], 100, 100) == [80, 5, 20, 10]
    assert clip_bbox_to_canvas([110, 5, 20, 10], 100, 100)[2] == 0


def test_metrics_and_scoped_peers():
    for text in ('中文测试', 'Western words'):
        width = measure_text_width_px(text, 20)
        assert width > 0
        assert measure_text_width_px(text, 10) == pytest.approx(width / 2)
        assert estimate_wrapped_lines(text, width * 1.1, 20) == 1
        assert estimate_wrapped_lines(text, width * .4, 20) > 1
    blocks = [TextBlockSpec(id=key, role='body', text='text', bbox=[0, 0, 100, 50], parent_id=parent)
              for key, parent in [('a', 'left'), ('b', 'left'), ('c', 'right'), ('d', 'right')]]
    nodes = [dict(id=block.id, text='text', font={'size_pt': size})
             for block, size in zip(blocks, [18, 20, 26, 28])]
    for node in nodes:
        node['paragraphs'] = [dict(text='text', font=dict(node['font']))]
    _unify_text_siblings(nodes, blocks)
    assert [n['font']['size_pt'] for n in nodes] == [18, 18, 26, 26]
    assert [n['paragraphs'][0]['font']['size_pt'] for n in nodes] == [18, 18, 26, 26]


def test_partition_is_exclusive_and_protection_wins():
    erase = np.array([[0, 1], [1, 1]], bool)
    protect = np.array([[0, 1], [0, 0]], bool)
    opaque = np.array([[0, 1], [1, 0]], bool)
    result = partition_canvas(erase, protect, opaque)
    assert result.tolist() == [[CanvasState.KEEP_BACKGROUND, CanvasState.PROTECT_ASSET],
                               [CanvasState.ERASE_OPAQUE_COVERED, CanvasState.ERASE_EXPOSED]]


@pytest.mark.parametrize('textured', [False, True])
def test_canvas_analytic_before_single_lama_rpc(tmp_path, textured):
    y, x = np.indices((100, 160))
    background = (40 + (x % 2 + y % 2) % 2 * 180) if textured else 100 + x // 4 + y // 4
    clean = np.repeat(background[..., None], 3, axis=2).astype(np.uint8)
    source = clean.copy()
    hole = np.zeros(source.shape[:2], bool)
    hole[40:55, 60:85] = True
    source[hole] = 0
    lama = Mock(return_value=clean)
    build_clean_background(source, NativeSlideBlueprint(), {}, [], tmp_path,
                           extra_erase_mask=hole, lama_client=lama)
    assert lama.call_count == int(textured)
    output = np.asarray(Image.open(tmp_path / 'bg-clean.png'))
    assert np.array_equal(output[~hole], source[~hole])
    assert np.abs(output[hole].astype(float) - clean[hole]).mean() < 1


def test_context_legacy_kwargs_and_widget_modes(tmp_path):
    kwargs = {field.name: None for field in fields(AssetExtractionContext)}
    kwargs.update(crop=np.full((20, 20, 3), 100, np.uint8), bw=20, bh=20,
                  x0=0, y0=0, x1=20, y1=20, png_path=tmp_path/'ui.png',
                  rel_asset_path='ui.png', extracted_assets=[],
                  va=type('Asset', (), {'asset_kind': 'embedded_ui', 'id': 'ui'})())
    _extract_asset_pixels(**kwargs)
    assert len(kwargs['extracted_assets']) == 1
    kwargs['extracted_assets'] = []
    _extract_asset_pixels(AssetExtractionContext(**kwargs))
    assert len(kwargs['extracted_assets']) == 1
    shape = NativeShapeSpec(id='badge', role='circle_badge', bbox=[0, 0, 80, 80])
    assert select_widget_mode(shape, (1920, 1080)) == WidgetMode.SOLID_COMPOSITE_PNG
    assert select_widget_mode(shape, (1920, 1080), has_icon=True) == WidgetMode.SHAPE_WITH_ICON
    assert select_widget_mode(shape, (1920, 1080), has_text=True) == WidgetMode.NATIVE_SHAPE


@pytest.mark.parametrize('destination', ['default', 'nested', 'sibling'])
def test_real_compile_svg_sidecars_and_pure_emission(tmp_path, destination):
    work = tmp_path/'work'
    work.mkdir()
    source = work/'source.png'
    Image.new('RGB', (160, 90), 'white').save(source)
    assets = []
    for index, color in enumerate(('red', 'blue', 'green')):
        path = work / f'icon{index}.png'
        # Deliberately identical raster bytes with distinct SVG sidecars.
        Image.new('RGB', (20, 20), 'red').save(path)
        path.with_suffix('.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="{color}"/></svg>')
        assets.append(dict(id=f'icon{index}', asset_kind='icon', path=path.name,
                           sha256=digest(path), bbox=[index*30, 0, 20, 20]))
    text = dict(id='text', text='\u2009Item', bbox=[0, 40, 130, 30],
                font=dict(latin='Microsoft YaHei', ea='Microsoft YaHei', size_pt=12.4), color='000000',
                paragraphs=[dict(text='\u2009Item', bullet={'char': '•'})])
    state = SlideState(blueprint=NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[0, 30, 150, 55])]),
                       text_nodes=[text], shape_styles={}, suppressed_text_ids=['unrelated'])
    before = copy.deepcopy({key: value for key, value in state.items() if key != 'lineage'})
    lineage_before = copy.deepcopy(vars(state.lineage))
    assets_before = copy.deepcopy(assets)
    output = None if destination == 'default' else (work/'nested'/'candidate.json' if destination == 'nested' else tmp_path/'sibling'/'candidate.json')
    ir, path = synthesize_slide_ir(source, digest(source), (160, 90), (160, 90), state,
                                  {'color': 'FFFFFF'}, extracted_assets=assets, out_dir=work, output_ir_path=output)
    assert {key: value for key, value in state.items() if key != 'lineage'} == before
    assert vars(state.lineage) == lineage_before
    assert assets == assets_before
    emitted_text = next(n for n in ir['nodes'] if n['id']=='text')
    assert '\u2009' not in emitted_text['text']
    assert emitted_text['font']['size_pt'] == 12
    assert emitted_text['paragraphs'][0]['font']['size_pt'] == 12
    compiled = compile_slide_irs([path], tmp_path/'compiled')
    with zipfile.ZipFile(compiled['pptx']) as archive:
        assert len([name for name in archive.namelist() if name.endswith('.svg')]) == 3
    from product.native_synthesis.emit import ir_emitter
    assert len(Path(ir_emitter.__file__).read_text(encoding='utf-8').splitlines()) < 250


@pytest.mark.parametrize('count', [1, 2, 20])
def test_rank_deficient_background_estimates_and_strict_rejection(count):
    image = np.full((20, 20, 3), 100, np.uint8)
    image[7, :, :] = np.arange(20)[:, None] + 50
    samples = np.zeros((20, 20), bool)
    samples[7, :count] = True
    with pytest.raises(ValueError):
        fit_planar_rgb(image, samples)
    coefficients, mae, p95 = fit_planar_rgb(image, samples, require_full_rank=False)
    assert max(mae, p95) < 1e-8
    assert np.allclose(coefficients[2], 0)
    assert np.array_equal(render_planar_rgb(coefficients, image.shape[:2])[samples], image[samples])
    if count == 1:
        assert np.allclose(coefficients[1:], 0)
    with pytest.raises(ValueError):
        fit_planar_rgb(image, np.zeros_like(samples), require_full_rank=False)


def test_collinear_icon_quality_and_analytic_ring_fallback():
    from product.native_synthesis.assets.alpha_unmix import measure_icon_cutout_quality
    from product.native_synthesis.canvas.plane_and_lama import _smooth_fill_components, _fit_band_plane_rgb
    rgba = np.full((20, 20, 4), 255, np.uint8)
    rgba[0, :, 3] = 0
    quality = measure_icon_cutout_quality(rgba, [10, 10, 20, 20], np.full((50, 50, 3), 255, np.uint8))
    assert quality['border_clipped'] and quality['recon_mae'] == 0
    source = np.full((60, 80, 3), 120, np.uint8)
    hole = np.zeros((60, 80), bool)
    hole[30:35, 15:65] = True
    excluded = np.ones_like(hole)
    excluded[20:25, :] = False  # dilation leaves exactly one usable sampling row
    result, remaining = _smooth_fill_components(source, hole, excluded)
    assert np.array_equal(result, source) and np.array_equal(remaining, hole)
    assert _fit_band_plane_rgb(source, np.full(40, 22), np.arange(40), 0, 60, 0, 80) is None
    assert measure_text_width_px('中文 ABC', 0) == measure_text_width_px('中文 ABC', -1) == 0


def test_restored_cavity_text_remains_reviewable_and_stage_publishes_ownership(tmp_path):
    from product.native_synthesis.contracts import AssetBundle
    from product.native_synthesis.core.suppression import resolve_effective_suppressed_text_ids
    from product.native_synthesis.review.gate_checks import compute_sibling_overlaps
    from product.native_synthesis.review.regional_evaluator import evaluate_regional_gate
    from product.native_synthesis.review.hybrid_merge import _merge_accepted_groups_into_state
    from product.native_synthesis.orchestration.stage_adapters import _run_stage6_synthesize_ir

    source = tmp_path/'source.png'
    ring = tmp_path/'ring.png'
    Image.new('RGB', (300, 200), 'white').save(source)
    Image.new('RGBA', (100, 100), (0, 0, 0, 0)).save(ring)
    asset = dict(id='ring', asset_kind='icon', bbox=[0, 0, 100, 100], path='ring.png',
                 sha256=digest(ring), is_hollow_ring=True)
    bundle = AssetBundle(assets=[asset], suppressed_text_ids=['label'])
    texts = [dict(id=key, text='Inside 😀', bbox=[20, 40, 30, 15], color='000000',
                  font=dict(latin='Arial', ea='Arial', size_pt=12),
                  paragraphs=[dict(text='Inside 😀', runs=[dict(text='Inside 😀', bold=True)])])
             for key in ('label', 'peer')]
    measured = dict(blueprint=NativeSlideBlueprint(), text_nodes=texts, shape_styles={},
                    parent_of={}, host_of={}, _asset_bundle=bundle, suppressed_text_ids=['label'])
    before = copy.deepcopy(measured)
    ir, _ = synthesize_slide_ir(source, digest(source), (300, 200), (300, 200), measured,
                               {'color': 'FFFFFF'}, asset_bundle=bundle, out_dir=tmp_path)
    assert measured == before and bundle.suppressed_text_ids == ['label']
    for doc in (None, ir):
        assert resolve_effective_suppressed_text_ids(measured, bundle, doc) == set()
        assert any(hit['kind'] == 'sibling_text_overlap'
                   for hit in compute_sibling_overlaps(measured, bundle, ir=doc))
    unrelated_bundle = AssetBundle(suppressed_text_ids=['label', 'absent'])
    assert resolve_effective_suppressed_text_ids(measured, unrelated_bundle, ir) == {'absent'}
    white = np.full((200, 300, 3), 255, np.uint8)
    review = evaluate_regional_gate(white, white, measured, bundle, None, ir, work_dir=tmp_path)
    assert review['checks']['hallucinated_pictograph_count'] == 2
    assert review['checks']['sibling_overlap_count'] > 0
    state = dict(measured=measured, asset_bundle=bundle, ir=ir, work_dir=tmp_path)
    merged = _merge_accepted_groups_into_state(state, state, set(), [])
    assert merged['asset_bundle'].suppressed_text_ids == []
    assert measured == before
    stage_ir, _ = _run_stage6_synthesize_ir(source_path=source, source_sha256=digest(source),
        image_size=(300, 200), measured=measured, bg_result={'color': 'FFFFFF'},
        asset_bundle=bundle, ocr_lines=[], out_dir=tmp_path)
    assert bundle.suppressed_text_ids == measured['suppressed_text_ids'] == []
    assert measured['_asset_bundle'].suppressed_text_ids == []
    assert measured['text_nodes'] == before['text_nodes']
    assert resolve_effective_suppressed_text_ids(measured, bundle, stage_ir) == set()
