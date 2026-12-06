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
    result,settled,ids=clean_canvas._pre_scrub_text_and_logos_with_layerd(source,[],[('text',[80,35,40,30],4)],np.zeros_like(blocker),np.zeros_like(blocker),blocker)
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


def test_background_clears_headline_inside_transparent_hero(tmp_path):
    source=np.full((180,360,3),240,np.uint8)
    source[60:95,100:145]=20
    source[30:140,190:290]=(60,140,210)
    rgba=np.zeros((120,180,4),np.uint8)
    rgba[10:120,70:170]=[60,140,210,255]
    Image.fromarray(rgba).save(tmp_path/'hero.png')
    bp=NativeSlideBlueprint(background=dict(mode='scenery_cleanplate'),
        visual_assets=[dict(id='hero',asset_kind='hero_cutout',bbox=[120,20,180,120])],
        text_blocks=[dict(id='headline',bbox=[100,60,45,35],explicit_text='H')])
    clean_canvas.build_clean_background(source,bp,{},[],tmp_path,
        extracted_assets=[dict(id='hero',bbox=[120,20,180,120],path='hero.png')],confirmed_asset_ids={'hero'})
    clean=np.array(Image.open(tmp_path/'bg-clean.png'))
    assert clean[65:90,122:144].min() >= 225


def test_extraction_cleans_capsules_on_opaque_hero(tmp_path,monkeypatch):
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
    assets,meta=asset_cutout.extract_visual_assets(source,bp,{}, {},[],tmp_path,use_matting=False)
    hero=next(a for a in assets if a['id']=='hero')
    pixels=np.array(Image.open(tmp_path/hero['path']).convert('RGBA'))
    x,y,_,_=map(round,hero['bbox'])
    assert np.abs(pixels[70-y:94-y,100-x:230-x,:3].astype(int)-[80,140,210]).mean() < 8
    assert (pixels[70-y:94-y,100-x:230-x,3] == 255).all()
