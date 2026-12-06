"""Pixel and ownership regressions for v23 container peeling."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis import clean_canvas, style_measure
from product.native_synthesis.blueprint import sanitize_blueprint
from product.native_synthesis.contracts import NativeSlideBlueprint, CVAnchorPack, CVAnchor
from product.native_synthesis.cv_anchors import rgb_to_lab, clean_ocr_lines, build_cv_anchor_pack
from product.native_synthesis.style_layout.containment_dag import _ground_source_boxes
from product.native_synthesis.assets.photo_clean import _clean_hero_overlay_pills
from product.native_synthesis.regional_gate import detect_unpeeled_plate_containers
from product.native_synthesis.core.color_lab import delta_e_cie2000


def text_node(ident, box, text='Summary', parent=None):
    return dict(id=ident, type='text', bbox=box, source_text_bbox=box, text=text,
                font=dict(size_pt=40), color='123456', parent_id=parent)


@pytest.mark.parametrize('layout', ['banner', 'steps', 'flow', 'hero'])
def test_real_backings_survive_foreground_content(layout):
    source = np.full((1080, 1920, 3), 255, np.uint8)
    shapes, nodes, assets = [], [], []
    if layout == 'banner':
        boxes = [[78, 945, 1766, 62]]
    elif layout == 'steps':
        boxes = [[80+i*350, 300, 310, 500] for i in range(5)]
    elif layout == 'flow':
        boxes = [[80+x*900, 200+y*370, 800, 320] for y in range(2) for x in range(2)]
    else:
        boxes = [[30, 150, 300, 120]]
        assets = [dict(id='hero', asset_kind='hero_cutout', bbox=[30, 20, 300, 250])]
    for index, box in enumerate(boxes):
        x,y,w,h = box
        ident = f'card{index}'
        source[y:y+h,x:x+w] = (234,242,252) if layout == 'banner' else (250,250,250)
        cv2.rectangle(source,(x,y),(x+w-1,y+h-1),(190,205,220),2)
        shapes.append(dict(id=ident,role='banner' if layout == 'banner' else 'card',bbox=box))
        bbox = [x+12,y-7 if layout == 'steps' else y+4,90,57]
        node = text_node(f't{index}',bbox,f'{index+1:02}',ident)
        node['source_text_bbox'] = [x+12,y+2,70,48]
        nodes.append(node)
        cv2.putText(source, node['text'],(x+12,y+43),cv2.FONT_HERSHEY_SIMPLEX,1.2,(10,30,60),3)
        if layout in ('flow','hero'):
            for j in range(2):
                pill=[x+30,y+80+j*65,200,50]
                shapes.append(dict(id=f'p{index}_{j}',role='header_pill',bbox=pill,parent_id=ident))
                px,py,pw,ph=pill
                source[py:py+ph,px:px+pw]=(238,244,252) if j == 0 else (236,246,244)
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),shapes=shapes,visual_assets=assets)
    measured=dict(blueprint=bp,text_nodes=nodes,parent_of={n['id']:n['parent_id'] for n in nodes})
    style_measure._guard_display_backings(measured,source)
    assert {s.id for s in bp.shapes} == {s['id'] for s in shapes}


@pytest.mark.parametrize('role', ['subcard', 'header_pill'])
def test_pale_siblings_and_mint_anchor_wings(role):
    source=np.full((500,800,3),255,np.uint8)
    shapes=[]
    for i,x in enumerate((30,300)):
        source[100:400,x:x+250]=(235,244,251)
        shapes.append(dict(id=f'sub{i}',role=role,bbox=[x,100,250,300],bbox_source='vlm_fallback'))
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),shapes=shapes,
        text_blocks=[dict(id=f't{i}',parent_id=f'sub{i}',bbox=[x+20,140,100,30],explicit_text='Content') for i,x in enumerate((30,300))])
    sanitized=sanitize_blueprint(bp,[],(800,500),src_rgb=source)
    assert {'sub0','sub1'} <= {s.id for s in sanitized.shapes}
    source[:]=255
    source[100:137,100:480]=(228,244,242)
    pill=dict(id='pill',role='header_pill',bbox=[100,100,380,37],merge_anchor_ids=['c1','c2'])
    anchors=[CVAnchor(id=f'c{i+1}',source_kind='nested_cc',category_hint='pill_or_banner',source_bbox=box)
             for i,box in enumerate(([124,100,130,37],[254,100,133,37]))]
    pack=CVAnchorPack(image_size=[800,500],anchors=anchors)
    bp=NativeSlideBlueprint(shapes=[pill])
    sanitized=sanitize_blueprint(bp,[],(800,500),src_rgb=source,anchor_pack=pack)
    assert sanitized.shapes[0].bbox == pill['bbox']
    _ground_source_boxes(bp,pack,rgb_to_lab(source),800,500,{}, {})
    assert bp.shapes[0].bbox == pill['bbox'] and bp.shapes[0].merge_anchor_ids == []


def test_pale_banner_cv_recall():
    source=np.full((400,800,3),255,np.uint8)
    source[280:350,60:740]=(234,242,252)
    cv2.putText(source,'Summary',(100,325),cv2.FONT_HERSHEY_SIMPLEX,1,(20,40,60),2)
    pack,_=build_cv_anchor_pack(source,[dict(id='text',text='Summary',bbox=[95,295,180,38],score=.99)])
    assert any(a.source_bbox[2] >= 640 and 55 <= a.source_bbox[3] <= 90 for a in pack.anchors)


def test_specular_fit_ignores_child_header_and_badges():
    source=np.full((400,800,3),245,np.uint8)
    source[100:350,100:700]=(234,242,252)
    source[104:160,104:696]=(0,45,155)
    shapes=[dict(id='card',role='card',bbox=[100,100,600,250]),
        dict(id='header',role='header_pill',parent_id='card',bbox=[104,104,592,56])]
    for i in range(4):
        cv2.circle(source,(150+i*150,220),30,(0,120,240),-1)
        shapes.append(dict(id=f'badge{i}',role='circle_badge',parent_id='card',bbox=[120+i*150,190,60,60]))
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),shapes=shapes,
        text_blocks=[dict(id='text',parent_id='card',bbox=[200,280,200,30],explicit_text='Content')])
    assert style_measure._preserved_scenery_shells(source,rgb_to_lab(source),bp,{'text':'card'},{'card':dict(fill='EAF2FC')},{},None) == []


def test_partial_master_restores_crystal_pixels():
    master=np.full((180,240,3),240,np.uint8)
    master[60:140,110:180]=(80,140,220)
    work=master.copy()
    mask=np.zeros((180,240),bool); mask[40:150,40:190]=True
    work[mask]=255
    valid=np.zeros_like(mask);valid[:,100:]=True
    result,remaining=clean_canvas._try_donor_fill(work,mask,[],master_plate=master,master_valid_mask=valid)
    assert np.array_equal(result[mask & valid],master[mask & valid])
    assert not remaining[mask & valid].any() and remaining[mask & ~valid].all()


def test_background_restores_partial_master_crystal(tmp_path):
    master=np.full((240,400,3),240,np.uint8)
    master[50:160,240:330]=(80,140,220)
    source=master.copy();source[40:170,120:340]=255
    valid=np.zeros((240,400),bool);valid[:,220:]=True
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='card',role='card',bbox=[120,40,220,130])])
    clean_canvas.build_clean_background(source,bp,{'card':dict(fill='FFFFFF')},[],tmp_path,
        master_plate=master,masks={'master_valid_mask':valid})
    clean=np.asarray(Image.open(tmp_path/'bg-clean.png'))
    assert np.abs(clean[65:145,255:315].astype(int)-master[65:145,255:315].astype(int)).max() <= 2


def test_narrow_pill_ring_uses_local_tint():
    work=np.full((100,240,3),255,np.uint8)
    work[30:86,20:220]=(234,242,252)
    donor=np.full_like(work,(234,242,252))
    mask=np.zeros(work.shape[:2],bool);mask[33:83,80:130]=True
    work[mask]=20
    result,remaining=clean_canvas._try_donor_fill(work,mask,[],master_plate=donor,scenic_text_mask=mask)
    assert not remaining.any()
    assert np.abs(result[mask].astype(int)-[234,242,252]).max() <= 1


def test_transparent_neighbor_and_partial_settlement(tmp_path,monkeypatch):
    alpha=np.zeros((80,100),np.uint8);alpha[:,40:]=255
    support=clean_canvas._asset_alpha_support(dict(bbox=[100,10,100,80],alpha_mask=alpha),[100,10,100,80],tmp_path,(120,240))
    assert not support[30,110] and support[30,150]
    source=np.full((120,240,3),240,np.uint8);source[35:65,80:120]=20
    blocker=np.zeros((120,240),bool);blocker[:,110:]=True
    monkeypatch.setattr(clean_canvas,'_try_layerd_base_fill',lambda work,mask,*a,**kw:(np.full_like(work,240),np.zeros_like(mask)))
    result,settled,ids=clean_canvas._pre_scrub_text_and_logos_with_layerd(source,[(1,np.dstack([source,np.full(source.shape[:2],255,np.uint8)]))],[('text',[80,35,40,30],4)],np.zeros_like(blocker),np.zeros_like(blocker),blocker)
    assert 'text' not in ids and settled[40,90] and not settled[40,115]


def test_hero_pills_clean_rgb_without_alpha_holes():
    crop=np.full((180,360,3),(80,140,210),np.uint8)
    crop[50:94,70:242]=255
    alpha=np.full((180,360),255,np.uint8);alpha[:20]=0
    before=alpha.copy()
    bp=NativeSlideBlueprint(shapes=[dict(id='pill',role='header_pill',bbox=[70,50,172,44])])
    cleaned=_clean_hero_overlay_pills(crop,alpha,[0,0,360,180],bp,[])
    assert np.abs(cleaned[60:84,90:220].astype(int)-[80,140,210]).mean() < 8
    assert np.array_equal(alpha,before)


@pytest.mark.parametrize('number',['11','21','31'])
def test_page_numbers_ending_in_one(number):
    source=np.full((1080,1920,3),255,np.uint8)
    source[1037:1058,1820:1824]=20;source[1037:1058,1828:1831]=20
    rows,_,_=clean_ocr_lines(source,[dict(id='page',text=number,bbox=[1820,1037,11,21],score=.99)])
    assert rows[0].text == number


def test_unpeeled_detector_tracks_native_backing():
    source=np.full((300,600,3),255,np.uint8);source[210:270,40:560]=(234,242,252)
    text=text_node('text',[70,220,300,30])
    assert detect_unpeeled_plate_containers(source,dict(nodes=[text]))[0]['text_ids'] == ['text']
    shape=dict(id='banner',type='shape',geometry='roundRect',bbox=[40,210,520,60])
    assert detect_unpeeled_plate_containers(source,dict(nodes=[text,shape])) == []
    assert detect_unpeeled_plate_containers(np.full_like(source,255),dict(nodes=[text])) == []
    source[:]=255
    cv2.putText(source,'Summary',(70,245),cv2.FONT_HERSHEY_SIMPLEX,1,(10,30,60),3)
    assert detect_unpeeled_plate_containers(source,dict(nodes=[text])) == []
    cv2.rectangle(source,(40,210),(559,269),(40,70,100),2)
    assert detect_unpeeled_plate_containers(source,dict(nodes=[text]))


@pytest.mark.parametrize('relative', [False, True])
def test_background_clears_headline_inside_transparent_hero(tmp_path,relative):
    source=np.full((180,360,3),240,np.uint8)
    source[60:95,100:145]=20
    source[30:140,190:290]=(60,140,210)
    rgba=np.zeros((120,180,4),np.uint8)
    rgba[10:120,70:170]=[60,140,210,255]
    asset_path = 'pass1/assets/hero.png' if relative else 'hero.png'
    (tmp_path/asset_path).parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgba).save(tmp_path/asset_path)
    if relative:
        tmp_path = tmp_path/'pass2_cand'
        tmp_path.mkdir()
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        visual_assets=[dict(id='hero',asset_kind='hero_cutout',bbox=[120,20,180,120])],
        text_blocks=[dict(id='headline',bbox=[100,60,45,35],explicit_text='H')])
    clean_canvas.build_clean_background(source,bp,{},[],tmp_path,
        extracted_assets=[dict(id='hero',bbox=[120,20,180,120],path=asset_path)],confirmed_asset_ids={'hero'})
    clean=np.array(Image.open(tmp_path/'bg-clean.png'))
    assert clean[65:90,122:144].min() >= 225


@pytest.mark.parametrize('drop',[False,True])
def test_extraction_cleans_capsules_on_opaque_hero(tmp_path,monkeypatch,drop):
    from product.native_synthesis import asset_cutout, layerd_surface
    source=np.full((240,440,3),240,np.uint8)
    source[20:220,20:420]=(80,140,210)
    source[60:104,80:252]=255
    def verified(rgb,box,**kwargs):
        x,y,w,h=map(round,box)
        alpha=np.full((h,w),255,np.uint8)
        return np.dstack([rgb[y:y+h,x:x+w],alpha]), {}
    monkeypatch.setattr(layerd_surface,'extract_verified_layerd_rgba',verified)
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='pill',role='header_pill',bbox=[80,60,172,44])],
        visual_assets=[dict(id='hero',asset_kind='hero_cutout',bbox=[20,20,400,200])])
    assets,meta=asset_cutout.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False,
        asset_patches=[dict(id='pill',re_extract_mode='drop')] if drop else None)
    hero=next(a for a in assets if a['id']=='hero')
    pixels=np.array(Image.open(tmp_path/hero['path']).convert('RGBA'))
    x,y,_,_=map(round,hero['bbox'])
    assert np.abs(pixels[70-y:94-y,100-x:230-x,:3].astype(int)-([255,255,255] if drop else [80,140,210])).mean() < 8
    assert (pixels[70-y:94-y,100-x:230-x,3] == 255).all()


@pytest.mark.parametrize('box', [[0,10,450,120], [0,0,450,120], [50,10,450,120]])
def test_round2_flush_gradient_phantoms(box):
    source = np.broadcast_to(np.linspace([100,160,230],[255,255,255],800,dtype=np.uint8)[None,:,:], (400,800,3)).copy()
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='ph',role='card',bbox=box)])
    measured = dict(blueprint=bp,text_nodes=[text_node('t',[box[0]+20,30,200,40],parent='ph')])
    style_measure._guard_display_backings(measured,source)
    assert not bp.shapes


def test_round2_real_flush_banner():
    source = np.full((400,800,3),255,np.uint8)
    source[:80] = (234,242,252)
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='banner',role='banner',bbox=[0,0,800,80])])
    style_measure._guard_display_backings(dict(blueprint=bp,text_nodes=[text_node('t',[30,20,200,40],parent='banner')]),source)
    assert len(bp.shapes) == 1


@pytest.mark.parametrize('color', [(238,244,252),(228,244,242)])
@pytest.mark.parametrize('bloated', [True,False])
@pytest.mark.parametrize('y', [0,100])
def test_round2_pill_wings_need_exterior_contrast(color,bloated,y):
    from product.native_synthesis.planning.sanitize_rules import shrinks_continuous_pill_surface
    source = np.full((240,500,3),255,np.uint8)
    original, candidate = [100,y,280,40], [140,y,200,40]
    box = candidate if bloated else original
    x,y,w,h = box
    source[y:y+h,x:x+w] = color
    shape = NativeSlideBlueprint(shapes=[dict(id='pill',role='header_pill',bbox=original)]).shapes[0]
    assert shrinks_continuous_pill_surface(rgb_to_lab(source),shape,original,candidate,None) == (not bloated)


@pytest.mark.parametrize('color', [(255,255,255),(240,245,252),(238,244,252)])
def test_round2_siblings_require_visible_surfaces(color):
    source = np.full((400,700,3),255,np.uint8)
    shapes, texts = [], []
    for i,x in enumerate((40,350)):
        source[80:300,x:x+250] = color
        shapes.append(dict(id=f's{i}',role='subcard',fill_mode='solid',bbox_source='vlm_fallback',bbox=[x,80,250,220]))
        texts.append(dict(id=f't{i}',parent_id=f's{i}',bbox=[x+20,120,100,30],explicit_text='Content'))
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),shapes=shapes,text_blocks=texts)
    result = sanitize_blueprint(bp,[],(700,400),src_rgb=source)
    assert len(result.shapes) == (0 if color == (255,255,255) else 2)


def test_round2_partial_master_then_matching_sibling():
    master = np.full((300,800,3),255,np.uint8)
    master[:,460:] = (80,140,220)
    source = master.copy()
    mask = np.zeros((300,800),bool); mask[40:260,100:640] = True
    source[mask] = 230
    valid = np.zeros_like(mask); valid[:,420:] = True
    donor = np.full_like(master,255)
    result, remaining = clean_canvas._try_donor_fill(source,mask,[donor],master_plate=master,master_valid_mask=valid)
    assert not remaining.any()
    assert np.array_equal(result[mask & valid],master[mask & valid])
    assert result[80:220,140:380].min() == 255


@pytest.mark.parametrize('crystal_start',[420,460])
def test_round2_restored_margin_band_fill(tmp_path,monkeypatch,crystal_start):
    master = np.full((400,800,3),255,np.uint8)
    master[100:300,crystal_start:720] = (80,140,220)
    source = master.copy(); source[80:320,100:640] = 245
    valid = np.zeros((400,800),bool); valid[:,420:] = True
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='card',role='card',bbox=[100,80,540,240])])
    remaining_counts = []
    original = clean_canvas._band_smooth_fill_large_holes
    def record(work,remaining,excluded):
        result, rem = original(work,remaining,excluded)
        remaining_counts.append(int(rem.sum()))
        assert result[80:320,110:420].min() == 255
        return result, rem
    monkeypatch.setattr(clean_canvas,'_band_smooth_fill_large_holes',record)
    clean_canvas.build_clean_background(source,bp,{'card':dict(fill='F5F5F5')},[],tmp_path,
        master_plate=master,masks={'master_valid_mask':valid})
    clean = np.asarray(Image.open(tmp_path/'bg-clean.png'))
    if crystal_start == 460:
        assert clean[80:320,110:420].min() == 255
        assert remaining_counts == [0]
        assert np.abs(clean[100:300,460:640].astype(int)-master[100:300,460:640].astype(int)).max() <= 2
    else:
        # Telea may interpolate across the touching crystal seam after band fill.
        assert clean[85:170,110:420].min() == 255
        assert clean[80:320,110:411].min() == 255


@pytest.mark.parametrize('kind',['sky','card','banner','pale_banner'])
def test_round2_plate_gate_local_edges(kind):
    source = np.full((1080,1920,3),255,np.uint8)
    box = [120,60,600,60]
    if kind == 'sky':
        ramp = np.linspace([175,210,245],[255,255,255],1080).astype(np.uint8)
        source[:] = ramp[:,None,:]
    elif kind == 'card':
        source[120:300,100:520] = (234,242,252)
        box = [130,150,300,40]
    else:
        source[960:] = (242,246,252) if kind == 'pale_banner' else (234,242,252)
        box = [120,990,600,40]
    findings = detect_unpeeled_plate_containers(source,dict(nodes=[text_node('t',box)]))
    assert len(findings) == (0 if kind == 'sky' else 1)


@pytest.mark.parametrize('background,outline', [((245,247,250),(208,215,222)), ((255,255,255),(0,0,0))])
def test_round3_one_pixel_outlined_white_cards(background,outline):
    source = np.full((1080,1920,3),background,np.uint8)
    source[120:300,100:520] = 255
    cv2.rectangle(source,(100,120),(519,299),outline,1)
    findings = detect_unpeeled_plate_containers(source,dict(nodes=[text_node('t',[130,150,300,40])]))
    assert len(findings) == 1
    assert findings[0]['text_ids'] == ['t']


@pytest.mark.parametrize('banner_color', [None,(27,54,93),(238,244,252)])
def test_round3_steep_sky_phantom_and_real_top_banners(banner_color):
    source = np.broadcast_to(np.linspace([40,120,230],[255,255,255],1080,dtype=np.uint8)[:,None,:],(1080,1920,3)).copy()
    box = [0,0,600,360]
    if banner_color is not None:
        source[:] = 255
        source[:88] = banner_color
        box = [0,0,1920,88]
    bp = NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        shapes=[dict(id='backing',role='banner' if banner_color is not None else 'card',bbox=box)])
    measured = dict(blueprint=bp,text_nodes=[text_node('t',[30,20,300,40],parent='backing')])
    style_measure._guard_display_backings(measured,source)
    assert [shape.id for shape in bp.shapes] == ([] if banner_color is None else ['backing'])


@pytest.mark.parametrize('text,expected,split',[('21|','21',True),('2021','2021',False),('1991','1991',False),('021','02',True),('211','21',True)])
def test_round2_ocr_pipe_and_year(text,expected,split):
    source = np.full((400,600,3),255,np.uint8)
    source[20:44,40:50] = 20
    source[20:44,54:64] = 20
    source[20:44,74:77] = 20
    rows,anchors,_ = clean_ocr_lines(source,[dict(id='t',text=text,bbox=[40,20,37,24],score=.99)])
    assert rows[0].text == expected
    assert any(a.source_kind == 'ocr_split_bar' for a in anchors) == split
    if split:
        assert rows[0].clean_bbox[0]+rows[0].clean_bbox[2] <= 65


@pytest.mark.parametrize('radial',[False,True])
def test_round2_pale_sky_candidates(radial):
    from product.native_synthesis.perception.canvas_field import _pale_container_candidates
    from types import SimpleNamespace
    source = np.broadcast_to(np.linspace([175,210,245],[255,255,255],400).astype(np.uint8)[:,None,:],(400,800,3)).copy()
    if radial:
        yy, xx = np.indices((400,800))
        radius = np.clip(np.hypot((xx-400)/500,(yy-100)/400),0,1)
        source = (np.array([175,210,245]) + radius[...,None]*np.array([80,45,10])).astype(np.uint8)
    lab = rgb_to_lab(source)
    mask = np.zeros((400,800),bool)
    assert not _pale_container_candidates(lab,np.broadcast_to(lab[-1,0],lab.shape),mask,mask,[SimpleNamespace(clean_bbox=[100,40,300,40])])
    assert detect_unpeeled_plate_containers(source,dict(nodes=[text_node('t',[100,40,300,40])])) == []


def test_round2_empty_asset_path_and_degenerate_pill(tmp_path):
    assert clean_canvas._asset_alpha_support({},[0,0,10,10],tmp_path,(20,20)) is None
    crop = np.full((40,80,3),200,np.uint8)
    bp = NativeSlideBlueprint(shapes=[dict(id='empty',role='header_pill',bbox=[10,10,0,20])])
    assert np.array_equal(_clean_hero_overlay_pills(crop,np.full((40,80),255,np.uint8),[0,0,80,40],bp,[]),crop)


def test_round2_none_photo_id_does_not_claim_unhosted_shapes():
    from product.native_synthesis.assets.photo_clean import _clean_photo_overlays
    crop = np.full((100,200,3),200,np.uint8)
    crop[30:60,40:100] = 20
    bp = NativeSlideBlueprint(shapes=[dict(id='unhosted',role='header_pill',bbox=[40,30,60,30])])
    result = _clean_photo_overlays(crop,[0,0,200,100],bp,photo_id=None,
        clean_all_overlays=False,clean_blueprint_icons=False)
    assert np.array_equal(result,crop)


def test_layerd_1080p_scattered_components_runtime():
    from hashlib import sha256
    from time import perf_counter
    source = np.full((1080,1920,3),240,np.uint8)
    for row in range(15):
        for column in range(20):
            x, y = 10 + column*95, 10 + row*70
            source[y:y+4,x:x+4] = 30
    prefixes = [(index,np.dstack([source.copy(),np.full(source.shape[:2],255,np.uint8)])) for index in range(4)]
    candidates = []
    for index in range(25):
        x, y = 30 + (index % 5)*350, 30 + (index // 5)*200
        source[y:y+12,x:x+40] = 20
        candidates.append((str(index),[x,y,40,12],3))
    blank = np.zeros(source.shape[:2],bool)
    started = perf_counter()
    result, settled, identifiers = clean_canvas._pre_scrub_text_and_logos_with_layerd(source,prefixes,candidates,blank,blank)
    elapsed = perf_counter() - started
    print(f'1080p LayerD: {elapsed:.3f}s')
    # Frozen bitwise output of 01c5807's original formulas on this exact fixture.
    assert identifiers == {str(index) for index in range(25)} - {'11','14','16','19'}
    assert sha256(result.tobytes()).hexdigest() == 'bdd2c25d36c42ff119c0c4ce7df8b0d8a7b7c3a06524230e7c3adc2006578fdb'
    assert sha256(settled.tobytes()).hexdigest() == '8506adc1b485f3ce06845f13c7c24b796f87efb5a142eb96c19a4f1db7b82efe'
    assert elapsed < 4.0


# Frozen pre-optimization formulas for independent bitwise regression checks.
@pytest.mark.parametrize('seed_value', range(8))
def test_layerd_bitwise_original_formulas(seed_value):
    rng = np.random.default_rng(seed_value)
    source = np.full((100,160,3),240,np.uint8)
    if seed_value % 2:
        source[:] = np.linspace([200,220,240],[250,250,250],160,dtype=np.uint8)[None,:,:]
    source[40:43,:] = 20  # Continuous line through several candidates.
    for x,y in rng.integers([0,0],[155,95],size=(20,2)):
        source[y:y+4,x:x+4] = rng.integers(0,255,3)
    prefixes = [(i,np.dstack([source.copy(),np.full(source.shape[:2],255,np.uint8)])) for i in range(4)]
    prefixes[0][1][20:35,20:50,:3] = 50  # Retained foreground must be rejected.
    prefixes[1][1][:20,:20,3] = 0
    source[20:35,20:50] = 20
    source[60:70,80:110] = 35
    blank = np.zeros(source.shape[:2],bool)
    protect = blank.copy(); protect[22:25,22:25] = True
    neighbors = blank.copy(); neighbors[65:75,105:115] = True
    candidates = [('a',[20,20,30,15],3),('b',[80,60,30,10],3),('overlap',[75,55,35,15],2),('edge',[0,0,10,10],0)]
    actual = clean_canvas._pre_scrub_text_and_logos_with_layerd(source,prefixes,candidates,protect,blank,neighbors)
    expected = _reference_layerd_pre_scrub(source,prefixes,candidates,protect,blank,neighbors)
    assert all(np.array_equal(a,b) for a,b in zip(actual[:2],expected[:2]))
    assert actual[2] == expected[2]
    mask = blank.copy(); mask[15:38,15:55] = True; mask[55:75,75:115] = True
    actual_fill = clean_canvas._try_layerd_base_fill(source,mask,None,prefixes=prefixes,excluded=protect)
    expected_fill = _reference_layerd_base_fill(source,mask,None,prefixes=prefixes,excluded=protect)
    assert all(np.array_equal(a,b) for a,b in zip(actual_fill,expected_fill))


def test_layerd_squared_thresholds_match_original_norms():
    values = np.arange(-36,37,dtype=np.float32) / 2
    differences = np.stack(np.meshgrid(values,values,values,indexing='ij'),axis=-1)
    squared = (differences**2).sum(axis=-1)
    assert np.array_equal(squared >= 324.0,np.linalg.norm(differences.astype(float),axis=-1) >= 18)
    assert np.array_equal(squared < 100.0,np.linalg.norm(differences,axis=-1) < 10)
    assert np.array_equal(np.einsum('...k,...k->...',differences,differences),squared)


def _reference_layerd_base_fill(work, mask, layer_dir, *, prefixes=None, excluded=None):
    prefixes = clean_canvas._load_layerd_prefix_composites(layer_dir, work) if prefixes is None else prefixes
    out, rem = work.copy(), mask.copy()
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), 8)
    for label in range(1, count):
        comp = labels == label
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~mask
        if excluded is not None:
            ring &= ~excluded
        if ring.sum() < 20:
            continue
        background = np.median(work[ring], axis=0)
        for _, rgba in prefixes:
            rgb = rgba[..., :3].astype(np.float32)
            difference = np.abs(rgb[ring] - work[ring])
            if difference.mean() > 4.5 or np.percentile(difference, 95) > 12 or not (rgba[comp, 3] >= 245).all():
                continue
            contrast = np.linalg.norm(work.astype(float) - background, axis=2) >= 18
            unchanged = np.linalg.norm(rgb - work, axis=2) < 10
            suspect = contrast & unchanged
            n, cc, stats, _ = cv2.connectedComponentsWithStats(suspect.astype(np.uint8), 8)
            interior = any(stats[k, cv2.CC_STAT_AREA] >= 12 and (comp & (cc == k)).any() and not (ring & (cc == k)).any() for k in range(1, n))
            if (suspect & comp).sum() / max(1, comp.sum()) > .02 and interior:
                continue
            # Reject duplicate foreground on the underlayer, including shifted ink.
            new_ink = np.linalg.norm(rgb - background, axis=2) >= 18
            n, cc, stats, _ = cv2.connectedComponentsWithStats(new_ink.astype(np.uint8), 8)
            if any(stats[k, cv2.CC_STAT_AREA] >= 12 and (comp & (cc == k)).any() and not (ring & (cc == k)).any() for k in range(1, n)):
                continue
            offset = np.clip(np.median(work[ring].astype(float) - rgb[ring], axis=0), -6, 6)
            weight = cv2.GaussianBlur(comp.astype(np.float32), (7, 7), 1.0)
            ink = cv2.dilate(contrast.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            weight[comp & ink] = 1.0
            weight[~comp] = 0
            out = np.clip(out * (1 - weight[..., None]) + (rgb + offset) * weight[..., None], 0, 255).astype(np.uint8)
            rem[comp] = False
            break
    return out, rem


def _reference_layerd_pre_scrub(src_rgb, prefixes, candidates, protect, seeds, neighbor_cores=None):
    work = src_rgb.copy()
    settled = np.zeros(src_rgb.shape[:2], bool)
    settled_ids = set()
    for ident, box, pad in candidates:
        candidate = np.zeros_like(settled)
        clean_canvas._mask_bbox(candidate, box, pad=pad)
        candidate &= ~protect
        seed = np.zeros_like(settled)
        clean_canvas._mask_bbox(seed, box)
        if neighbor_cores is not None:
            candidate &= ~neighbor_cores
        if not candidate.any():
            continue
        ring = cv2.dilate(candidate.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~(candidate | seeds | protect)
        if ring.sum() < 20:
            continue
        gray = cv2.cvtColor(src_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
        hf_src = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
        background = np.median(src_rgb[ring], axis=0)
        contrast = np.linalg.norm(src_rgb.astype(float) - background, axis=2)
        accepted = []
        for below_z, rgba in prefixes:
            pref = rgba[..., :3].astype(np.float32)
            unchanged = (np.linalg.norm(pref - src_rgb, axis=2) < 10) & (contrast >= 18)
            _, components = cv2.connectedComponents(unchanged.astype(np.uint8), 8)
            crossing = np.unique(components[ring & unchanged])
            continuous_line = unchanged & np.isin(components, crossing[crossing != 0])
            # Reconstruct line continuity on the prefix: foreground text can
            # interrupt the source line and its blur affects neighboring pixels.
            pref_line = np.linalg.norm(pref - background, axis=2) >= 18
            _, pref_cc = cv2.connectedComponents(pref_line.astype(np.uint8), 8)
            ring_labels = np.unique(pref_cc[ring & pref_line])
            line_support = pref_line & np.isin(pref_cc, ring_labels[ring_labels != 0])
            continuous_line |= cv2.dilate(line_support.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            old_stroke = seed & candidate & (hf_src > 10) & (contrast >= 18) & ~continuous_line
            if old_stroke.sum() >= 6:
                gray_pref = cv2.cvtColor(pref, cv2.COLOR_RGB2GRAY)
                hf_pref = np.abs(gray_pref - cv2.GaussianBlur(gray_pref, (0, 0), 1.6))
                if (hf_pref[old_stroke] > 6.5).mean() > .04 or (np.linalg.norm(pref[old_stroke] - src_rgb[old_stroke], axis=1) >= 10).mean() < .85:
                    continue
                ring_lab = np.median(rgb_to_lab(src_rgb[ring]), axis=0)
                before = delta_e_cie2000(rgb_to_lab(src_rgb[old_stroke]), ring_lab)
                after = delta_e_cie2000(rgb_to_lab(pref[old_stroke]), ring_lab)
                if (after <= np.maximum(6.0, before * .35)).mean() < .96:
                    continue
            accepted.append((below_z, rgba))
        filled, remaining = _reference_layerd_base_fill(work, candidate, None, prefixes=accepted, excluded=seeds)
        if not remaining.any():
            work = filled
            settled |= candidate
            if not (seed & ~candidate).any():
                settled_ids.add(ident)
    return work, settled, settled_ids
