import json
import numpy as np
import pytest
from PIL import Image
from product.native_synthesis.contracts import NativeSlideBlueprint, CVAnchorPack
from product.native_synthesis.layerd_surface import (
    LayerDStack, TextFreeSurface, load_layerd_stack, build_text_free_plate,
    extract_verified_layerd_rgba, DeckIconVectorPool,
)
from product.native_synthesis import style_measure as sm, svg_vectorizer as svg, asset_cutout as assets


@pytest.mark.parametrize('gradient', [False, True])
def test_card_surface_and_protected_regions(tmp_path, gradient):
    base = np.full((120, 180, 4), [70, 100, 140, 255], np.uint8)
    card = np.zeros_like(base)
    card[10:110, 10:170] = [245, 245, 245, 255]
    if gradient:
        card[10:110, 10:170, :3] = np.arange(230, 250, .125).astype('uint8')[None, :, None]
    text = np.zeros_like(base)
    for x in range(30, 140, 10):
        text[40:60, x:x+4] = [20, 30, 120, 255]
    layers = [base, card, text]
    canvas = Image.new('RGBA', (180, 120))
    rows = []
    for z, layer in enumerate(layers):
        name = f'layer-{z:02d}.png'
        Image.fromarray(layer).save(tmp_path / name)
        rows.append(dict(z=z, file=name))
        canvas = Image.alpha_composite(canvas, Image.fromarray(layer))
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(layers=rows)))
    source = np.array(canvas)[..., :3]
    bp = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[10,10,160,100])], text_blocks=[
        dict(id='text', text='TEST', bbox=[30,40,114,20]),
        dict(id='intrinsic', text='keep', bbox=[90,40,14,20], intrinsic=True),
    ], visual_assets=[dict(id='ui', asset_kind='embedded_ui', bbox=[120,40,24,20])])
    before = source.copy(), bp.model_dump()
    surface = build_text_free_plate(source, bp, [], tmp_path)
    assert 'text' in surface.settled_ids
    np.testing.assert_array_equal(surface.plate_rgb[40:60,30:34], card[40:60,30:34,:3])
    np.testing.assert_array_equal(surface.plate_rgb[40:60,90:104], source[40:60,90:104])
    np.testing.assert_array_equal(surface.plate_rgb[40:60,120:144], source[40:60,120:144])
    np.testing.assert_array_equal(surface.plate_rgb[:10], source[:10])
    np.testing.assert_array_equal(source, before[0])
    assert bp.model_dump() == before[1]
    assert [z for z, _ in surface.prefixes] == [2, 1]
    assert load_layerd_stack(tmp_path, np.zeros_like(source)) is None


def test_no_layer_fallback():
    source = np.full((20, 20, 3), 123, np.uint8)
    result = build_text_free_plate(source, NativeSlideBlueprint(), [], None)
    assert result.stack is None and not result.settled_mask.any()
    assert result.plate_rgb is not source
    np.testing.assert_array_equal(result.plate_rgb, source)


def test_layer_cutout_core_slab_and_recomposition():
    background = np.full((50, 50, 3), 160, np.uint8)
    layer = np.zeros((50,50,4), np.uint8)
    layer[10:40,10:40] = [220,20,30,255]
    layer[20:30,20:30] = [255,255,255,0]
    source = background.copy()
    source[10:40,10:40] = [220,20,30]
    source[20:30,20:30] = 255
    stack = LayerDStack([(1,layer)], [])
    result = extract_verified_layerd_rgba(source,[0,0,50,50],stack=stack,backing_rgb=background)
    assert result is not None and result[0][25,25,3] == 255
    slab = np.full_like(layer, [220,20,30,255])
    assert extract_verified_layerd_rgba(source,[0,0,50,50],stack=LayerDStack([(1,slab)],[]),backing_rgb=background) is None
    assert extract_verified_layerd_rgba(np.zeros_like(source),[0,0,50,50],stack=stack,backing_rgb=background) is None


def test_dual_surface_preserves_glyph_sampling(monkeypatch):
    clean = np.full((100,160,3), [230,210,180], np.uint8)
    source = clean.copy()
    ink = np.zeros((100,160),bool)
    ink[20:75,15:145] = True
    source[ink] = [20,40,110]
    bp = NativeSlideBlueprint(shapes=[dict(id='card',role='card',bbox=[10,10,140,80])], text_blocks=[dict(id='t',text='TEST',bbox=[15,20,130,55])])
    monkeypatch.setattr(sm, '_build_fg_ink_mask', lambda *args: ink.copy())
    real = sm._calibrate_text_block
    seen = []
    def calibrate(rgb, lab, mask, *args, **kwargs):
        seen.append(True)
        np.testing.assert_array_equal(rgb, source)
        np.testing.assert_array_equal(mask, ink)
        return real(rgb, lab, mask, *args, **kwargs)
    monkeypatch.setattr(sm, '_calibrate_text_block', calibrate)
    result = sm.solve_style_and_layout(source,CVAnchorPack(image_size=(160,100)),bp,[],{},surface_rgb=clean,surface_settled_mask=ink)
    assert seen
    assert result['text_nodes'][0]['color'].upper() == '14286E'
    fill = result['shape_styles']['card']['fill']
    assert fill.upper().lstrip('#') == 'E6D2B4'
    np.testing.assert_array_equal(source[ink], np.tile([20,40,110], (ink.sum(),1)))


@pytest.mark.parametrize('extra_shape', [False,True])
def test_photo_settled_text_skips_inpaint(tmp_path,monkeypatch,extra_shape):
    clean = np.full((120,160,3), [150,170,190], np.uint8)
    source = clean.copy(); source[40:60,40:80] = 20
    mask = np.zeros((120,160),bool); mask[35:65,35:85] = True
    surface = TextFreeSurface(clean,mask,{'t'},[],LayerDStack([],[]))
    bp = NativeSlideBlueprint(visual_assets=[dict(id='photo',asset_kind='photo',bbox=[0,0,160,120],photo_clip='rect')],text_blocks=[dict(id='t',text='TEST',bbox=[40,40,40,20])],shapes=[dict(id='overlay',role='header_pill',bbox=[95,80,40,20])] if extra_shape else [])
    calls=[]
    monkeypatch.setattr(assets,'_clean_photo_overlays',lambda crop,*a,**kw: calls.append(True) or crop)
    monkeypatch.setattr(svg,'try_vectorize_assets',lambda *a,**kw: {})
    measured = {'sentinel': 'unchanged'}
    original = source.copy(), bp.model_dump(), surface.plate_rgb.copy(), surface.settled_mask.copy()
    output,_=assets.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False,text_free_surface=surface,measured=measured)
    assert measured == {'sentinel': 'unchanged'} and bp.model_dump() == original[1]
    np.testing.assert_array_equal(source, original[0])
    np.testing.assert_array_equal(surface.plate_rgb, original[2])
    np.testing.assert_array_equal(surface.settled_mask, original[3])
    assert bool(calls) == extra_shape
    photo=next(a for a in output if a['id']=='photo')
    with Image.open(tmp_path/photo['path']) as image:
        np.testing.assert_array_equal(np.array(image)[45,45,:3],clean[45,45])


def test_six_icons_and_pool(tmp_path,monkeypatch):
    source=np.full((100,600,3),255,np.uint8)
    candidates=[dict(id=f'icon{i}',bbox=[i*100,0,100,100],kind='icon') for i in range(6)]
    for i in range(6): source[10:90,i*100+10:i*100+90]=[255,0,0]
    calls=[]
    def generate(self,image,**kwargs):
        calls.append(kwargs)
        _,cells=svg.pack_sprite_sheet(source,candidates)[0]
        shapes=''.join(f'<rect x="{c["viewbox"][0]+20}" y="{c["viewbox"][1]+20}" width="160" height="160" fill="red"/>' for c in cells)
        return '<svg xmlns="http://www.w3.org/2000/svg" width="2048" height="2048" viewBox="0 0 2048 2048">'+shapes+'</svg>'
    monkeypatch.setattr(svg.UnlimitedSvgClient,'generate_svg',generate)
    monkeypatch.delenv('IMAGE2PPT_MAX_SVG_CANDIDATES',raising=False)
    pool=DeckIconVectorPool()
    result=svg.try_vectorize_assets(source,candidates,[],tmp_path/'a',service_url='http://mock',icon_pool=pool)
    assert len(result)==6 and len(calls)==3
    assert len(svg.try_vectorize_assets(source,candidates,[],tmp_path/'b',service_url='http://mock',icon_pool=pool))==6
    assert len(calls)==3
    assert pool.lookup(np.full((100,100,3),[0,0,255],np.uint8),100,100,'icon') is None
    monkeypatch.setenv('IMAGE2PPT_MAX_SVG_CANDIDATES','2')
    assert len(svg.try_vectorize_assets(source,candidates,[],tmp_path/'c',service_url='http://mock',icon_pool=pool))==2
    for value, expected in [('invalid',12),('',12),('-1',0)]:
        monkeypatch.setenv('IMAGE2PPT_MAX_SVG_CANDIDATES',value)
        assert svg._max_svg_candidates()==expected
