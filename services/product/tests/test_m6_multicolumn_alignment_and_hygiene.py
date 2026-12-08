"""M6 physical geometry regressions; no customer content or model calls."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.contracts import CleanedOCRLine, TextBlockSpec, NativeSlideBlueprint, NativeShapeSpec
from product.native_synthesis.planning.column_split import split_columns, restore_column_slots
from product.native_synthesis.planning.container_envelope import enforce_envelopes, prune_empty_containers, is_empty_container
from product.native_synthesis.perception.ocr_hygiene import strip_surface_prefixes
from product.native_synthesis.planning.sanitize_rules import _trim_text_bbox_against_obstacles


def line(ident, text, box):
    return CleanedOCRLine(id=ident, text=text, raw_bbox=box, clean_bbox=box, score=.99)


@pytest.mark.parametrize('columns,rows', [(5,1),(6,3),(5,2),(3,2)])
def test_column_tracks(columns, rows):
    ocr = {f'l{r}_{c}': line(f'l{r}_{c}', f'Cell {c}', [40+c*180, 40+r*30, 65, 20]) for r in range(rows) for c in range(columns)}
    block = TextBlockSpec(id='cells', bbox=[40,40,1100,90], ocr_ids=list(ocr), explicit_text='wrong merged text', align='center')
    split = split_columns([block], ocr, 1920,1080)
    assert len(split) == columns
    assert all(len(t.ocr_ids)==rows and t.align=='center' and 'wrong' not in t.explicit_text for t in split)
    assert set(i for t in split for i in t.ocr_ids)==set(ocr)


@pytest.mark.parametrize('boxes', [[[10,10,80,20],[100,10,80,20]], [[10,10,180,20],[10,40,160,20]]])
def test_inline_and_wrapped_paragraph_remain_whole(boxes):
    ocr={str(i):line(str(i),text,b) for i,(text,b) in enumerate(zip(['Label:', 'Value'],boxes))}
    block=TextBlockSpec(id='p',bbox=[10,10,180,50],ocr_ids=list(ocr))
    assert split_columns([block],ocr,1920,1080)==[block]


def test_mixed_form_rows_keep_right_field():
    ocr={str(i):line(str(i),'Field',b) for i,b in enumerate([[10,10,80,20],[400,10,80,20],[10,40,90,20]])}
    split=split_columns([TextBlockSpec(id='form',bbox=[10,10,480,50],ocr_ids=list(ocr))],ocr,1920,1080)
    assert len(split)==3 and split[1].bbox[0]==400


@pytest.mark.parametrize('text',['100%','01','8\u9879','37.5%','19.5%~23.5%','2024-05-20','1. \u672c\u6b21','80%+','2,458\u9879'])
def test_uniform_surface_preserves_numbers(text):
    item=line('n',text,[10,10,100,20]); image=np.full((80,180,3),245,np.uint8)
    strip_surface_prefixes([item],image,[[0,0,150,60]])
    assert item.text==text and not item.suspect_icon_ocr


def test_colored_prefix_is_detached_with_bbox_advance():
    image=np.full((100,300,3),250,np.uint8); image[20:40,20:40]=[10,80,220]
    item=line('t','44 \u5b89\u5168\u4f5c\u4e1a',[20,20,180,20])
    strip_surface_prefixes([item],image,[[20,20,20,20]])
    assert item.text=='\u5b89\u5168\u4f5c\u4e1a' and item.clean_bbox[0]>=40


def test_standalone_badge_requires_ownership():
    image=np.full((100,300,3),250,np.uint8); image[20:40,20:40]=[10,80,220]
    badge=line('b','81',[20,20,20,20]); title=line('t','\u5b89\u5168\u4f5c\u4e1a',[50,20,100,20])
    strip_surface_prefixes([badge,title],image)
    assert not badge.suspect_icon_ocr
    strip_surface_prefixes([badge,title],image,[[15,15,30,30]])
    assert badge.suspect_icon_ocr


def test_middle_icon_cannot_crush_wide_text():
    box=[100,100,1000,70]
    assert _trim_text_bbox_against_obstacles(box,[[600,100,50,50]],[],1920,1080)==box
    changed=_trim_text_bbox_against_obstacles(box,[[100,100,40,50]],[],1920,1080)
    assert changed[2]>=.65*box[2]


def test_container_envelope_and_empty_inner_guard():
    parent=NativeShapeSpec(id='parent',role='card',bbox=[100,100,200,150],fill_color='F5F7FA')
    ghost=NativeShapeSpec(id='ghost',role='subcard',bbox=[150,200,80,30],parent_id='parent',fill_color='FFFFFF')
    ocr={'l':line('l','Long paragraph',[80,130,350,20])}
    bp=NativeSlideBlueprint(shapes=[parent,ghost],text_blocks=[TextBlockSpec(id='text',parent_id='parent',ocr_ids=['l'],bbox=[80,130,350,20])])
    enforce_envelopes(bp,ocr,1920,1080)
    assert parent.bbox[0]<80 and parent.bbox[0]+parent.bbox[2]>430
    assert is_empty_container(ghost,bp)
    prune_empty_containers(bp)
    assert [s.id for s in bp.shapes]==['parent']


def test_owned_inner_box_is_preserved():
    bp=NativeSlideBlueprint(shapes=[NativeShapeSpec(id='p',role='card',bbox=[0,0,200,200],fill_color='FFFFFF'),NativeShapeSpec(id='c',role='subcard',parent_id='p',bbox=[10,10,100,100],fill_color='FFFFFF')],text_blocks=[TextBlockSpec(id='t',parent_id='c',bbox=[20,20,30,20],explicit_text='Text')])
    prune_empty_containers(bp)
    assert len(bp.shapes)==2


def test_column_slot_survives_whole_card_centering():
    spec=TextBlockSpec(id='row__c1',ocr_ids=['x'],bbox=[20,30,40,20],align='center')
    node={'id':spec.id,'bbox':[200,30,1,20]}
    restore_column_slots([node],NativeSlideBlueprint(text_blocks=[spec]))
    assert node['bbox']==[20,30,40,20] and node['align']=='center'


def test_canvas_visits_every_original_ocr_box(monkeypatch, tmp_path):
    from product.native_synthesis.canvas import builder, footprint
    from product.native_synthesis.contracts import CVAnchorPack
    from PIL import Image
    image=np.full((120,400,3),245,np.uint8)
    image[40:54,30:55]=20; image[40:54,300:325]=20
    rows=[line('a','8',[28,38,30,20]),line('b','3',[298,38,30,20])]
    bp=NativeSlideBlueprint(background={'mode':'scenery_cleanplate'},text_blocks=[TextBlockSpec(id='t',bbox=[180,38,30,20],ocr_ids=['a','b'])])
    pack=CVAnchorPack(source_sha256='x',image_size=[400,120],ocr_lines=rows)
    builder.build_clean_background(image,bp,{},[],tmp_path,anchor_pack=pack,source_bboxes={'t':[180,38,30,20]})
    cleaned=np.array(Image.open(tmp_path/'bg-clean.png'))
    assert cleaned[40:54,30:55].min()>220
    assert cleaned[40:54,300:325].min()>220


def test_review_rejects_empty_inner_shape_patch():
    from product.native_synthesis.contracts import CropRefinementPatch
    from product.native_synthesis.review.patch_apply import apply_refinement_patch
    bp=NativeSlideBlueprint(shapes=[NativeShapeSpec(id='p',role='card',bbox=[0,0,200,150],fill_color='F5F7FA'),NativeShapeSpec(id='c',role='subcard',parent_id='p',bbox=[20,40,100,60],fill_color='FFFFFF')])
    measured={'blueprint':bp,'text_nodes':[],'shape_styles':{},'parent_of':{'c':'p'}}
    patch=CropRefinementPatch(verdict='REVISE',shape_patches=[{'id':'c','fill_color':'FAFAFA'}])
    updated,changed=apply_refinement_patch(np.full((150,200,3),250,np.uint8),measured,patch,[],{})
    assert not changed
    assert 'shape_patch:c:empty_inner_container' in updated['rejected_patch_items']


@pytest.mark.parametrize('scale',[.5,2])
def test_column_split_scales_with_resolution(scale):
    ocr={str(c):line(str(c),str(c),[scale*(20+c*100),20*scale,30*scale,20*scale]) for c in range(5)}
    block=TextBlockSpec(id='row',bbox=[10,10,500,50],ocr_ids=list(ocr))
    assert len(split_columns([block],ocr,int(1920*scale),int(1080*scale)))==5


def test_solver_preserves_ocr_width_with_interior_icons():
    from product.native_synthesis.contracts import CVAnchorPack, VisualAssetSpec
    from product.native_synthesis.style_layout.solver import solve_style_and_layout
    ocr=line('l','A long measured text',[100,100,670,30])
    bp=NativeSlideBlueprint(text_blocks=[TextBlockSpec(id='text',bbox=list(ocr.clean_bbox),ocr_ids=['l'])],visual_assets=[VisualAssetSpec(id='icon',asset_kind='icon',bbox=[500,100,50,30])])
    pack=CVAnchorPack(source_sha256='x',image_size=[1000,300],ocr_lines=[ocr])
    result=solve_style_and_layout(np.full((300,1000,3),250,np.uint8),pack,bp,[],{})
    node=next(t for t in result['text_nodes'] if t['id']=='text')
    assert node['bbox'][2]>=.65*670


@pytest.mark.parametrize('role', ['card', 'subcard', 'dropdown_box'])
@pytest.mark.parametrize('scale', [.5, 1, 2])
def test_r2_small_mistaken_parent_cannot_expand(role, scale):
    box = [value * scale for value in [100, 100, 40, 40]]
    child = [value * scale for value in [135, 105, 600, 25]]
    parent = NativeShapeSpec(id='p', role=role, bbox=box)
    bp = NativeSlideBlueprint(shapes=[parent], text_blocks=[TextBlockSpec(id='t', parent_id='p', bbox=child, ocr_ids=['l'])])
    enforce_envelopes(bp, {'l': line('l', 'Paragraph', child)}, int(1920*scale), int(1080*scale))
    assert parent.bbox == box


def test_r2_envelope_growth_cap_and_substantial_containment():
    for child, expands in [([135,105,600,25], False), ([80,105,260,25], True), ([295,105,300,25], False)]:
        parent = NativeShapeSpec(id='p', role='card', bbox=[100,100,200,60])
        bp = NativeSlideBlueprint(shapes=[parent], text_blocks=[TextBlockSpec(id='t', parent_id='p', bbox=child, ocr_ids=['l'])])
        enforce_envelopes(bp, {'l': line('l', 'Paragraph', child)}, 1920,1080)
        assert (parent.bbox != [100,100,200,60]) == expands


@pytest.mark.parametrize('text', ['01 核心优势', '02 方案架构', '1 Core', '44 核心优势'])
def test_r2_numbered_heading_needs_more_than_surface_jump(text):
    image = np.full((80,400,3),255,np.uint8)
    image[20:45,10:40] = [10,80,220]
    item = line('heading',text,[10,20,240,25])
    strip_surface_prefixes([item],image)
    assert item.text == text and not item.stripped_prefix


def test_r2_two_clean_digit_components_are_not_icon_clutter():
    image = np.full((80,400,3),255,np.uint8)
    image[20:45,10:40] = [10,80,220]
    image[25:40,16:19] = 255
    image[25:40,25:28] = 255
    item = line('heading','44 核心优势',[10,20,100,25])
    strip_surface_prefixes([item],image)
    assert item.text == '44 核心优势' and not item.stripped_prefix


@pytest.mark.parametrize('background', ['white', 'blue', 'gradient'])
@pytest.mark.parametrize('text', ['01 核心优势','100%','15% -> 5%','2024-05-20','3.5%','44 万','v2.1','01 编号标题'])
def test_r2_number_controls(background, text):
    image = np.full((80,400,3),255,np.uint8)
    if background == 'blue':
        image[:] = [10,80,220]
    elif background == 'gradient':
        image[:] = np.linspace([10,80,220],[230,240,255],400).astype(np.uint8)[None,:,:]
    item = line('l',text,[10,20,300,25])
    strip_surface_prefixes([item],image,[[0,0,400,80]])
    assert item.text == text and not item.suspect_icon_ocr


@pytest.mark.parametrize('words,boxes', [
    (['GB 30871-2022','化学品生产单位特殊作业安全规范'], [[20,20,150,20],[210,20,400,20]]),
    (['ISO 9001','Quality management'], [[20,20,150,20],[400,20,300,20]]),
    (['作业时间：','2024-05-20 09:00~15:00'], [[20,20,110,20],[170,20,260,20]]),
    (['Label:','Value'], [[20,20,110,20],[170,20,260,20]]),
    (['JHA','+','LEC'], [[20,20,40,20],[100,20,12,20],[152,20,40,20]]),
    (['Alpha','Beta'], [[20,20,60,20],[120,20,60,20]]),
    (['1.','Paragraph text','continued'], [[20,20,15,20],[85,20,250,20],[85,50,150,20]]),
])
def test_r2_inline_and_hanging_text_remains_one_block(words, boxes):
    ocr = {str(i): line(str(i),text,box) for i,(text,box) in enumerate(zip(words,boxes))}
    block = TextBlockSpec(id='phrase',bbox=[20,20,700,70],ocr_ids=list(ocr))
    assert split_columns([block],ocr,1920,1080) == [block]


@pytest.mark.parametrize('operator', ['+', '-', '/', '~', '→', '&', 'vs', '|'])
def test_r2_operators_link_adjacent_tokens(operator):
    ocr = {str(i): line(str(i),text,[20+i*100,20,30,20]) for i,text in enumerate(['A',operator,'B'])}
    assert len(split_columns([TextBlockSpec(id='formula',bbox=[20,20,230,20],ocr_ids=list(ocr))],ocr,1920,1080)) == 1


@pytest.mark.parametrize('marker', ['1.', '(1)', '①', '•', '-'])
def test_r2_hanging_markers(marker):
    ocr = {str(i): line(str(i),text,box) for i,(text,box) in enumerate(zip([marker,'Body','Continued'],[[20,20,15,20],[85,20,250,20],[85,50,150,20]]))}
    assert len(split_columns([TextBlockSpec(id='paragraph',bbox=[20,20,315,50],ocr_ids=list(ocr))],ocr,1920,1080)) == 1


def test_r2_two_true_columns_still_split():
    ocr = {'a':line('a','Alpha',[20,20,60,20]),'b':line('b','Beta',[250,20,60,20])}
    assert len(split_columns([TextBlockSpec(id='columns',bbox=[20,20,290,20],ocr_ids=list(ocr))],ocr,1920,1080)) == 2


@pytest.mark.parametrize('box', [[20,80,600,40],[20,160,300,8],[20,200,20,20],[20,20,100,60]])
def test_r2_declared_controls_and_strokes_survive_without_pixels(box):
    parent = NativeShapeSpec(id='p',bbox=[0,0,800,600],fill_color='FFFFFF')
    child = NativeShapeSpec(id='c',role='subcard',parent_id='p',bbox=box,fill_color='F0F0F0',stroke_color='777777',stroke_width_pt=1)
    assert not is_empty_container(child,NativeSlideBlueprint(shapes=[parent,child]))


@pytest.mark.parametrize('visible', [False, True])
def test_r2_real_border_overrides_invented_stroke(visible):
    from product.native_synthesis.core.color_lab import rgb_to_lab
    image = np.full((1080,1920,3),250,np.uint8)
    if visible:
        image[100:104,100:300] = 80
        image[196:200,100:300] = 80
        image[100:200,100:104] = 80
        image[100:200,296:300] = 80
    parent = NativeShapeSpec(id='p',bbox=[50,50,600,400],fill_color='FAFAFA')
    child = NativeShapeSpec(id='c',role='subcard',parent_id='p',bbox=[100,100,200,100],fill_color='F4F7FC',stroke_color='777777',stroke_width_pt=1)
    assert is_empty_container(child,NativeSlideBlueprint(shapes=[parent,child]),rgb_to_lab(image)) == (not visible)


@pytest.mark.parametrize('scale', [.5, 1, 2])
@pytest.mark.parametrize('label', ['Field:', '字段：', '+'])
def test_r3_wide_form_rows_are_columns_despite_punctuation(scale, label):
    ocr = {}
    for row in range(3):
        for column, text in enumerate([label, 'Value']):
            ident = f'{row}-{column}'
            box = [scale * (20 + column * 400), scale * (20 + row * 35), scale * 80, scale * 20]
            ocr[ident] = line(ident, text, box)
    block = TextBlockSpec(id='form',bbox=[20,20,480,100],ocr_ids=list(ocr))
    columns = split_columns([block],ocr,int(1920*scale),int(1080*scale))
    assert len(columns) == 2
    assert all(len(column.ocr_ids) == 3 for column in columns)
    assert [column.bbox[0] for column in columns] == [20*scale,420*scale]


@pytest.mark.parametrize('number,title', [('01','核心优势'),('12','安全规范'),('25','风险项'),('1','核心优势')])
@pytest.mark.parametrize('native_backing', [False, True])
def test_r3_pad_backing_does_not_confirm_icon_ownership(number, title, native_backing):
    import cv2
    from product.native_synthesis.contracts import CVAnchorPack, CVAnchor
    from product.native_synthesis.planning.blueprint_sanitize import sanitize_blueprint
    image = np.full((1080,1920,3),255,np.uint8)
    image[100:140,100:150] = [10,80,220]
    cv2.putText(image,number,(107,129),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_8)
    text = number + ' ' + title
    item = line('l',text,[100,100,180,40])
    anchor = CVAnchor(id='pad',category_hint='circle_or_pad',surface_polarity='vivid',source_bbox=[100,100,50,40],boundary_de2000=40)
    pack = CVAnchorPack(source_sha256='synthetic',image_size=[1920,1080],ocr_lines=[item],anchors=[anchor])
    shapes = [NativeShapeSpec(id='backing',role='circle_badge',bbox=[100,100,50,40],fill_color='0A50DC',anchor_id='pad')] if native_backing else []
    bp = NativeSlideBlueprint(shapes=shapes,text_blocks=[TextBlockSpec(id='heading',bbox=item.clean_bbox,ocr_ids=['l'],explicit_text=text)])
    clean = sanitize_blueprint(bp,[],(1920,1080),src_rgb=image,anchor_pack=pack)
    assert next(t for t in clean.text_blocks if t.id=='heading').explicit_text == text
    assert not clean.visual_assets
    assert item.text == text and not item.suspect_icon_ocr


@pytest.mark.parametrize('number', ['01','12','25','1'])
def test_r3_separate_badge_ocr_keeps_number_inside_existing_shape(number):
    from product.native_synthesis.contracts import CVAnchorPack
    from product.native_synthesis.planning.blueprint_sanitize import sanitize_blueprint
    from product.native_synthesis.style_layout.solver import solve_style_and_layout
    image = np.full((1080,1920,3),255,np.uint8)
    image[100:140,100:150] = [10,80,220]
    rows = [line('n',number,[110,110,28,20]),line('h','Heading',[165,110,100,20])]
    pack = CVAnchorPack(source_sha256='synthetic',image_size=[1920,1080],ocr_lines=rows)
    bp = NativeSlideBlueprint(shapes=[NativeShapeSpec(id='pad',role='circle_badge',bbox=[100,100,50,40],fill_color='0A50DC')],text_blocks=[TextBlockSpec(id='heading',bbox=[110,110,155,20],ocr_ids=['n','h'],explicit_text=number+' Heading')])
    clean = sanitize_blueprint(bp,[],(1920,1080),src_rgb=image,anchor_pack=pack)
    badge = next(t for t in clean.text_blocks if t.ocr_ids==['n'])
    heading = next(t for t in clean.text_blocks if t.ocr_ids==['h'])
    assert badge.parent_id=='pad' and badge.role=='badge_symbol'
    assert heading.id=='heading' and badge.id!=heading.id
    measured = solve_style_and_layout(image,pack,clean,[],{})
    box = next(t['bbox'] for t in measured['text_nodes'] if t['id']==badge.id)
    host = next(s.bbox for s in measured['blueprint'].shapes if s.id=='pad')
    assert host[0]<=box[0] and box[0]+box[2]<=host[0]+host[2]
    assert host[1]<=box[1] and box[1]+box[3]<=host[1]+host[3]
    assert abs(box[0]+box[2]/2-host[0]-host[2]/2)<=1
    assert abs(box[1]+box[3]/2-host[1]-host[3]/2)<=1
    assert next(t['text'] for t in measured['text_nodes'] if t['id']==badge.id)==number
    again = sanitize_blueprint(clean,[],(1920,1080),src_rgb=image,anchor_pack=pack)
    assert [t.id for t in again.text_blocks]==[t.id for t in clean.text_blocks]


@pytest.mark.parametrize('number', ['01','81','44'])
@pytest.mark.parametrize('combined', [False, True])
def test_r3_explicit_visual_icon_still_corroborates_prefix_cleanup(number, combined):
    from product.native_synthesis.contracts import CVAnchorPack, VisualAssetSpec
    from product.native_synthesis.planning.blueprint_sanitize import sanitize_blueprint
    image = np.full((1080,1920,3),255,np.uint8)
    image[100:140,100:150] = [10,80,220]
    text = number + ' 核心优势'
    item = line('l',text,[100,100,180,40])
    rows = [item] if combined else [line('n',number,[110,110,28,20]),line('h','核心优势',[165,110,100,20])]
    pack = CVAnchorPack(source_sha256='synthetic',image_size=[1920,1080],ocr_lines=rows)
    bp = NativeSlideBlueprint(visual_assets=[VisualAssetSpec(id='confirmed_symbol',asset_kind='icon',bbox=[100,100,50,40])],text_blocks=[TextBlockSpec(id='heading',bbox=item.clean_bbox,ocr_ids=[row.id for row in rows],explicit_text=text)])
    clean = sanitize_blueprint(bp,[],(1920,1080),src_rgb=image,anchor_pack=pack)
    assert next(t for t in clean.text_blocks if t.id=='heading').explicit_text == '核心优势'
    assert any(a.id=='confirmed_symbol' for a in clean.visual_assets)
