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


@pytest.mark.parametrize('settled', [False, True])
def test_photo_icon_cleanup_survives_surface(settled,tmp_path,monkeypatch):
    source = np.full((100,160,3),180,np.uint8)
    source[20:40,20:40] = [200,20,20]
    bp = NativeSlideBlueprint(visual_assets=[
        dict(id='icon',asset_kind='icon',bbox=[15,15,30,30]),
        dict(id='photo',asset_kind='photo',bbox=[0,0,160,100],photo_clip='rect',clean_overlay_text=True)],
        text_blocks=[dict(id='t',text='TEST',bbox=[80,60,30,15])] if settled else [])
    surface = build_text_free_plate(source,bp,[],None)
    if settled:
        surface.settled_ids.add('t')
        surface.settled_mask[55:80,75:115] = True
    monkeypatch.setattr(svg,'try_vectorize_assets',lambda *a,**kw: {})
    monkeypatch.setattr(assets,'try_vectorize_monochrome_icon',lambda *a,**kw: None)
    rgba = np.zeros((30,30,4),np.uint8)
    rgba[5:25,5:25] = [200,20,20,255]
    monkeypatch.setattr(assets,'_extract_icon_zero_clip',lambda *a,**kw: (rgba,[15,15,30,30],0))
    calls=[]
    def clean(crop,box,plan,**kwargs):
        calls.append(kwargs['extra_icon_boxes'])
        result=crop.copy()
        for x,y,w,h in kwargs['extra_icon_boxes']:
            result[int(y):int(y+h),int(x):int(x+w)] = 180
        return result
    monkeypatch.setattr(assets,'_clean_photo_overlays',clean)
    output,_=assets.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False,text_free_surface=surface)
    assert calls and calls[0]
    with Image.open(tmp_path/next(a['path'] for a in output if a['id']=='photo')) as image:
        assert np.all(np.array(image)[20:40,20:40,:3] == 180)


def test_settled_badge_svg_and_pool_preserve_solid_interior(tmp_path,monkeypatch):
    clean=np.full((60,100,3),[20,40,100],np.uint8)
    clean[:5]=255
    clean[-5:]=255
    clean[:,:5]=255
    clean[:,-5:]=255
    source=clean.copy()
    mask=np.zeros((60,100),bool)
    mask[10:50,20:80]=True
    source[mask]=255
    vector='<svg xmlns="http://www.w3.org/2000/svg" width="100" height="60"><rect x="5" y="5" width="90" height="50" fill="#142864"/></svg>'
    monkeypatch.setattr(svg,'pack_sprite_sheet',lambda *a: [])
    monkeypatch.setattr(svg.UnlimitedSvgClient,'generate_svg',lambda *a,**kw: vector)
    pool=DeckIconVectorPool()
    candidates=[dict(id='shell_header',kind='badge',bbox=[0,0,100,60],erase_text_bboxes=[])]
    result=svg.try_vectorize_assets(source,candidates,[],tmp_path,service_url='http://mock',clean_rgb=clean,settled_mask=mask,icon_pool=pool)
    assert 'shell_header' in result
    assert np.all(result['shell_header']['rgba'][10:50,20:80,3] == 255)
    assert pool.lookup(clean,100,60,'badge',src_crop=source,settled_crop=mask)
    corrupted=source.copy()
    corrupted[~mask]=255
    assert pool.lookup(clean,100,60,'badge',src_crop=corrupted,settled_crop=mask) is None


def test_grounded_icon_and_sibling_badge_survive_glued_ocr():
    clean = np.full((100, 180, 3), 240, np.uint8)
    source = clean.copy()
    source[40:60, 20:40] = [200, 20, 30]
    source[40:60, 103:115] = [20, 40, 200]
    source[40:60, 50:95:5] = 15
    prefix = np.dstack([clean, np.full((100, 180), 255, np.uint8)])
    bp = NativeSlideBlueprint(
        shapes=[dict(id='parent', role='card', bbox=[0,0,180,100]),
                dict(id='badge', role='circle_badge', bbox=[130,40,12,20], anchor_id='badge_anchor')],
        visual_assets=[dict(id='icon', asset_kind='icon', bbox=[22,42,16,16], anchor_id='icon_anchor')],
        text_blocks=[dict(id='text', text='TITLE', bbox=[50,40,45,20], ocr_ids=['ocr'])],
    )
    pack = CVAnchorPack(image_size=(180,100), anchors=[
        dict(id='icon_anchor', source_bbox=[20,40,20,20], category_hint='icon'),
        dict(id='badge_anchor', source_bbox=[103,40,12,20], category_hint='circle_or_pad'),
    ])
    line = dict(id='ocr', bbox=[20,40,75,20], raw_bbox=[20,40,75,20], clean_bbox=[50,40,45,20], suspect_icon_ocr=True)
    result = build_text_free_plate(source, bp, [line], None, anchor_pack=pack, layerd_stack=LayerDStack([], [(1,prefix)]))
    assert 'text' in result.settled_ids
    np.testing.assert_array_equal(result.plate_rgb[40:60,20:40], source[40:60,20:40])
    np.testing.assert_array_equal(result.plate_rgb[40:60,103:115], source[40:60,103:115])
    assert np.all(result.plate_rgb[40:60,50:95] == 240)


def test_unchanged_horizon_text_is_not_settled():
    source = np.full((100,160,3), 220, np.uint8)
    source[50:] = 100
    source[40:60,50:100:5] = 10
    prefix = np.dstack([source, np.full((100,160),255,np.uint8)])
    bp = NativeSlideBlueprint(text_blocks=[dict(id='title',text='TITLE',bbox=[50,40,50,20])])
    result = build_text_free_plate(source,bp,[],None,layerd_stack=LayerDStack([],[(1,prefix)]))
    assert not result.settled_ids and not result.settled_mask.any()
    np.testing.assert_array_equal(result.plate_rgb, source)


def test_crossing_line_preserved_but_not_settled():
    clean = np.full((100,160,3),240,np.uint8)
    clean[50:52,:] = 70
    source = clean.copy()
    source[30:42,55:100:5] = 10
    prefix = np.dstack([clean,np.full((100,160),255,np.uint8)])
    bp = NativeSlideBlueprint(text_blocks=[dict(id='t',text='TEST',bbox=[55,30,45,22])])
    result = build_text_free_plate(source,bp,[],None,layerd_stack=LayerDStack([],[(1,prefix)]))
    assert 't' in result.settled_ids
    assert not result.settled_mask[50:52].any()
    np.testing.assert_array_equal(result.plate_rgb[50:52], source[50:52])


def test_pool_without_viewbox_scales_and_checks_original_pixels():
    import copy
    pool = DeckIconVectorPool()
    source = np.full((40,40,3),255,np.uint8)
    source[8:32,8:32] = [255,0,0]
    vector = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect x="8" y="8" width="24" height="24" fill="red"/></svg>'
    pool.store(source,vector,40,40,'icon')
    resized = np.array(Image.fromarray(source).resize((41,41),Image.Resampling.LANCZOS))
    hit = pool.lookup(resized,41,41,'icon',src_crop=resized)
    assert hit is not None and 'viewBox="0 0 40 40"' in hit
    assert pool.lookup(resized,41,41,'icon',src_crop=np.zeros_like(resized)) is None
    assert copy.deepcopy(pool) is pool


def test_svg_rejects_corrupted_clean_surface(tmp_path,monkeypatch):
    source = np.full((40,40,3),255,np.uint8)
    source[5:35,5:35] = [0,0,255]
    clean = source.copy()
    clean[5:35,5:35] = [255,0,0]
    vector = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40"><rect x="5" y="5" width="30" height="30" fill="red"/></svg>'
    monkeypatch.setattr(svg.UnlimitedSvgClient,'generate_svg',lambda *a,**kw: vector)
    monkeypatch.setattr(svg,'pack_sprite_sheet',lambda *a: [])
    assert svg.try_vectorize_assets(source,[dict(id='i',kind='icon',bbox=[0,0,40,40])],[],tmp_path,service_url='http://mock',clean_rgb=clean) == {}


def test_settled_shell_text_not_sent_for_svg_erasure(tmp_path,monkeypatch):
    clean = np.full((80,120,3),200,np.uint8)
    mask = np.zeros((80,120),bool)
    mask[20:40,30:60] = True
    source = clean.copy()
    source[mask] = 0
    surface = TextFreeSurface(clean,mask,{'t'},[],LayerDStack([],[]))
    bp = NativeSlideBlueprint(shapes=[dict(id='badge',role='header_pill',bbox=[10,10,90,50])],text_blocks=[dict(id='t',text='TEST',bbox=[30,20,30,20])])
    seen = []
    def vectorize(rgb,candidates,lines,*args,**kwargs):
        seen.append((candidates,lines))
        return {}
    monkeypatch.setattr(svg,'try_vectorize_assets',vectorize)
    assets.extract_visual_assets(source,bp,{}, {},[dict(id='o',text='TEST',bbox=[30,20,30,20])],tmp_path,
        measured={'preserved_shell_shape_ids':['badge']},use_matting=False,text_free_surface=surface)
    assert seen and seen[0][1] == []
    assert next(c for c in seen[0][0] if c['id']=='shell_badge')['erase_text_bboxes'] == []


def test_ring_background_cavity_is_not_made_opaque():
    background = np.full((50,50,3),160,np.uint8)
    layer = np.zeros((50,50,4),np.uint8)
    layer[10:40,10:40] = [220,20,30,255]
    layer[19:31,19:31] = [220,20,30,80]
    layer[20:30,20:30] = 0
    alpha = layer[...,3:4]/255.
    source = np.rint(layer[...,:3]*alpha+background*(1-alpha)).astype(np.uint8)
    result = extract_verified_layerd_rgba(source,[0,0,50,50],stack=LayerDStack([(1,layer)],[]),backing_rgb=background)
    assert result is not None
    assert result[0][25,25,3] == 0 and result[0][19,25,3] == 80


def test_small_layerd_icon_uses_padding_and_duplicate_suppression(tmp_path,monkeypatch):
    source = np.full((60,60,3),160,np.uint8)
    layer = np.zeros((60,60,4),np.uint8)
    layer[23:30,23:30] = [220,20,30,255]
    source[23:30,23:30] = [220,20,30]
    bp = NativeSlideBlueprint(visual_assets=[dict(id='icon',asset_kind='icon',bbox=[20,20,12,12])],
        text_blocks=[dict(id='symbol',role='badge_symbol',text='+',bbox=[23,23,7,7])])
    surface = TextFreeSurface(source.copy(),np.zeros((60,60),bool),set(),[],LayerDStack([(1,layer)],[]))
    monkeypatch.setattr(svg,'try_vectorize_assets',lambda *a,**kw: {})
    monkeypatch.setattr(assets,'try_vectorize_monochrome_icon',lambda *a,**kw: None)
    seen=[]
    real = assets.evaluate_widget_reconstruction
    def gate(*a,**kw):
        seen.append(True)
        return real(*a,**kw)
    monkeypatch.setattr(assets,'evaluate_widget_reconstruction',gate)
    measured = {}
    output,meta = assets.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False,text_free_surface=surface,measured=measured)
    icon = next(a for a in output if a['id']=='icon')
    assert min(icon['bbox'][2:]) >= 14 and icon['raw_cut_edge_px'] == 0
    assert 'symbol' in measured['suppressed_text_ids']
    assert seen


@pytest.mark.parametrize('keep_intrinsic', [False, True])
def test_photo_scrub_uses_source_union_and_actual_applied_mask(tmp_path,monkeypatch,keep_intrinsic):
    clean = np.full((100,160,3),180,np.uint8)
    source = clean.copy()
    source[40:60,25:85] = 10
    settled = np.zeros((100,160),bool)
    settled[30:70,15:95] = True
    surface = TextFreeSurface(clean,settled,{'t'},None,None)
    keep = [[25,40,20,20]] if keep_intrinsic else []
    bp = NativeSlideBlueprint(visual_assets=[dict(id='photo',asset_kind='photo',bbox=[0,0,160,100],photo_clip='rect',intrinsic_keep_bboxes=keep)],
        text_blocks=[dict(id='t',text='TEST',bbox=[45,40,20,20])])
    measured = {'source_bboxes':{'t':[25,40,60,20]}}
    calls=[]
    def clean_photo(crop,box,plan,**kwargs):
        calls.append([t.id for t in plan.text_blocks])
        return crop
    monkeypatch.setattr(assets,'_clean_photo_overlays',clean_photo)
    monkeypatch.setattr(svg,'try_vectorize_assets',lambda *a,**kw: {})
    output,_ = assets.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False,text_free_surface=surface,measured=measured)
    assert bool(calls) == keep_intrinsic
    if keep_intrinsic:
        assert calls == [['t']]
    with Image.open(tmp_path/next(a['path'] for a in output if a['id']=='photo')) as image:
        pixels = np.array(image)
    assert np.all(pixels[40:60,65:85,:3] == 180)
    assert np.all(pixels[40:60,25:45,:3] == (10 if keep_intrinsic else 180))


def test_negative_z_layers_are_valid(tmp_path):
    base = np.full((20,30,4),[160,160,160,255],np.uint8)
    front = np.zeros_like(base)
    front[5:15,10:20] = [20,30,40,255]
    Image.fromarray(base).save(tmp_path/'base.png')
    Image.fromarray(front).save(tmp_path/'front.png')
    (tmp_path/'manifest.json').write_text(json.dumps({'layers':[{'z':-2,'file':'base.png'},{'z':-1,'file':'front.png'}]}))
    source = np.array(Image.alpha_composite(Image.fromarray(base),Image.fromarray(front)))[...,:3]
    stack = load_layerd_stack(tmp_path,source)
    assert stack is not None and [z for z,_ in stack.layers] == [-2,-1]
    np.testing.assert_array_equal(stack.prefixes[0][1],base)


@pytest.mark.parametrize('provided', [None, [(1,np.zeros((2,2,4),np.uint8))], ['malformed']])
def test_invalid_prefixes_reload_and_memory_prefixes_need_no_directory(tmp_path,monkeypatch,provided):
    from product.native_synthesis import clean_canvas as canvas
    source = np.full((60,80,3),210,np.uint8)
    prefix = [(1,np.dstack([source,np.full((60,80),255,np.uint8)]))]
    loaded=[]
    used=[]
    monkeypatch.setattr(canvas,'_load_layerd_prefix_composites',lambda *a: loaded.append(True) or prefix)
    real = canvas._try_layerd_base_fill
    def fill(*args,**kwargs):
        used.append(kwargs['prefixes'])
        return real(*args,**kwargs)
    monkeypatch.setattr(canvas,'_try_layerd_base_fill',fill)
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'))
    canvas.build_clean_background(source,bp,{},[],tmp_path,layerd_prefixes=provided)
    assert loaded and used and used[0] is prefix


def test_shell_budget_samples_original_content(monkeypatch):
    from product import scorecard
    source = np.full((60,80,3),240,np.uint8)
    source[20:40,20:60] = 10
    clean = np.full_like(source,240)
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'))
    seen=[]
    real = scorecard.content_mask
    monkeypatch.setattr(scorecard,'content_mask',lambda pixels: seen.append(pixels) or real(pixels))
    sm._preserved_scenery_shells(clean,sm.rgb_to_lab(clean),bp,{}, {},{},None,content_source=source)
    assert seen[0] is source


def test_section_column_fill_uses_settled_surface_mask(monkeypatch):
    source = np.full((120,160,3),220,np.uint8)
    bp = NativeSlideBlueprint(shapes=[
        dict(id='a',role='header_pill',bbox=[10,10,100,20]),
        dict(id='b',role='header_pill',bbox=[10,50,40,20]),
        dict(id='c',role='header_pill',bbox=[10,90,40,20]),
        dict(id='obstacle',role='circle_badge',bbox=[70,10,20,20]),
    ])
    mask = np.zeros((120,160),bool)
    seen=[]
    real = sm._sample_shape_style
    def sample(rgb,shape,exclusion):
        seen.append(exclusion)
        return real(rgb,shape,exclusion)
    monkeypatch.setattr(sm,'_sample_shape_style',sample)
    sm._guard_section_columns(bp,source,{},measured={'masks':{'fg_ink_mask':np.ones_like(mask)}},surface_ink_mask=mask)
    assert seen and seen[0] is mask


@pytest.mark.parametrize('malformed', [False, True])
def test_review_fill_surface_guards(monkeypatch,malformed):
    from product.native_synthesis import one_shot_review as review
    from product.native_synthesis.contracts import CropRefinementPatch, ShapePatch
    source = np.full((80,120,3),220,np.uint8)
    clean = np.full_like(source,180)
    bp = NativeSlideBlueprint(shapes=[dict(id='card',role='card',bbox=[10,10,100,60])])
    measured = dict(blueprint=bp,text_nodes=[],shape_styles={},parent_of={})
    patch = CropRefinementPatch(verdict='REVISE',shape_patches=[ShapePatch(id='card',fill_color='B4B4B4')])
    surface = np.zeros((2,2,3),np.uint8) if malformed else clean
    mask = np.ones((2,2),np.uint8) if malformed else np.ones((80,120),np.uint8)
    seen=[]
    real = review.sample_clean_surface_rgb_lab
    def sample(rgb,lab,box,exclusion,**kwargs):
        seen.append((rgb,exclusion))
        return real(rgb,lab,box,exclusion,**kwargs)
    monkeypatch.setattr(review,'sample_clean_surface_rgb_lab',sample)
    result,changed = review.apply_refinement_patch(source,measured,patch,[],{},surface_rgb=surface,surface_settled_mask=mask)
    assert changed and seen
    np.testing.assert_array_equal(seen[0][0],source if malformed else clean)
    assert seen[0][1].dtype == bool


@pytest.mark.parametrize('malformed', [False, True])
def test_verified_subset_surface_guards(tmp_path,monkeypatch,malformed):
    from product.native_synthesis import pipeline
    from product.native_synthesis.contracts import AssetBundle
    source = np.full((80,120,3),220,np.uint8)
    clean = np.full_like(source,180)
    surface = TextFreeSurface(np.zeros((2,2,3),np.uint8) if malformed else clean,
        np.ones((2,2),np.uint8) if malformed else np.ones((80,120),np.uint8),set(),None,None)
    bp = NativeSlideBlueprint(shapes=[dict(id='card',role='card',bbox=[10,10,100,60])])
    measured = dict(blueprint=bp,text_nodes=[],shape_styles={'card':{'fill':'B4B4B4'}},parent_of={},decorations={},_refresh_decorations=['card'])
    state = dict(measured=measured,asset_bundle=AssetBundle(assets=[]),bg_result={})
    page = dict(pass1_state=state,source_rgb=source,text_free_surface=surface,work_dir=tmp_path,
        ocr_data={},donor_paths=[],layer_dir=None,lama_client=None,anchor_pack=None,masks=None)
    seen=[]
    real = sm.measure_decoration
    def measure(rgb,shape,blueprint,ink,*args,**kwargs):
        seen.append((rgb,ink))
        return real(rgb,shape,blueprint,ink,*args,**kwargs)
    class StopBeforeRendering(Exception):
        pass
    def stop(*args,**kwargs):
        raise StopBeforeRendering()
    monkeypatch.setattr(sm,'measure_decoration',measure)
    monkeypatch.setattr(pipeline,'refresh_clean_background_incremental',stop)
    with pytest.raises(StopBeforeRendering):
        pipeline._stage_verified_subset(page,state,1)
    np.testing.assert_array_equal(seen[0][0],source if malformed else clean)
    assert seen[0][1].dtype == bool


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
    real_runs = sm._detect_multicolor_runs
    def detect_runs(rgb, *args, **kwargs):
        np.testing.assert_array_equal(rgb, source)
        return real_runs(rgb, *args, **kwargs)
    monkeypatch.setattr(sm, '_detect_multicolor_runs', detect_runs)
    result = sm.solve_style_and_layout(source,CVAnchorPack(image_size=(160,100)),bp,[],{},surface_rgb=clean,surface_settled_mask=ink)
    assert seen
    assert result['text_nodes'][0]['color'].upper() == '14286E'
    fill = result['shape_styles']['card']['fill']
    assert fill.upper().lstrip('#') == 'E6D2B4'
    np.testing.assert_array_equal(source[ink], np.tile([20,40,110], (ink.sum(),1)))


@pytest.mark.parametrize('extra_shape', [False,True,'enclosing_card'])
def test_photo_settled_text_skips_inpaint(tmp_path,monkeypatch,extra_shape):
    clean = np.full((120,160,3), [150,170,190], np.uint8)
    source = clean.copy(); source[40:60,40:80] = 20
    mask = np.zeros((120,160),bool); mask[35:65,35:85] = True
    surface = TextFreeSurface(clean,mask,{'t'},[],LayerDStack([],[]))
    shapes = [dict(id='parent',role='card',bbox=[0,0,160,120])] if extra_shape == 'enclosing_card' else ([dict(id='overlay',role='header_pill',bbox=[95,80,40,20])] if extra_shape else [])
    bp = NativeSlideBlueprint(visual_assets=[dict(id='photo',asset_kind='photo',bbox=[0,0,160,120],photo_clip='rect')],text_blocks=[dict(id='t',text='TEST',bbox=[40,40,40,20])],shapes=shapes)
    calls=[]
    monkeypatch.setattr(assets,'_clean_photo_overlays',lambda crop,*a,**kw: calls.append(True) or crop)
    monkeypatch.setattr(svg,'try_vectorize_assets',lambda *a,**kw: {})
    measured = {'sentinel': 'unchanged'}
    original = source.copy(), bp.model_dump(), surface.plate_rgb.copy(), surface.settled_mask.copy()
    output,_=assets.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False,text_free_surface=surface,measured=measured)
    assert measured['sentinel'] == 'unchanged' and bp.model_dump() == original[1]
    assert measured['_asset_bundle'].assets == output
    assert 'suppressed_text_ids' in measured
    np.testing.assert_array_equal(source, original[0])
    np.testing.assert_array_equal(surface.plate_rgb, original[2])
    np.testing.assert_array_equal(surface.settled_mask, original[3])
    assert bool(calls) == (extra_shape is True)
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
