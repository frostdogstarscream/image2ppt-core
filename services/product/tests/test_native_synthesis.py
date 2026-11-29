"""Unit and end-to-end compiler roundtrip tests for `native_synthesis`."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / 'services/product') not in sys.path:
    sys.path.insert(0, str(ROOT / 'services/product'))

from product.fonts import font_manifest  # noqa: E402
from product.native_synthesis.asset_cutout import (  # noqa: E402
    extract_visual_assets,
    lock_post_asset_alignment,
    measure_icon_cutout_quality,
)
from product.native_synthesis.blueprint import sanitize_blueprint  # noqa: E402
from product.native_synthesis.clean_canvas import build_clean_background  # noqa: E402
from product.native_synthesis.compiler_bridge import compile_slide_irs  # noqa: E402
from product.native_synthesis.contracts import (  # noqa: E402
    BackgroundSpec,
    NativeShapeSpec,
    NativeSlideBlueprint,
    TextBlockSpec,
    VisualAssetSpec,
)
from product.native_synthesis.style_measure import refine_and_measure  # noqa: E402
from product.native_synthesis.synthesizer import synthesize_slide_ir  # noqa: E402
from product.scorecard import inspect_pptx  # noqa: E402


def test_sanitize_blueprint_excludes_embedded_ui_and_recovers_missing_ocr():
    ocr_lines = [
        {'id': 'l001', 'text': 'Page Title', 'bbox': [60, 40, 260, 42], 'score': 0.99},
        {'id': 'l002', 'text': 'Chat inside phone', 'bbox': [560, 260, 180, 24], 'score': 0.99},
        {'id': 'l003', 'text': 'Missed Card Subtitle', 'bbox': [80, 220, 210, 26], 'score': 0.95},
    ]
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='FFFFFF'),
        visual_assets=[
            VisualAssetSpec(id='phone_1', asset_kind='embedded_ui', bbox=[500, 120, 320, 560]),
        ],
        text_blocks=[
            TextBlockSpec(id='t1', ocr_ids=['l001'], bbox=[60, 40, 260, 42], role='main_title'),
            # Erroneously claimed inside embedded_ui -> must be purged
            TextBlockSpec(id='t_in_phone', ocr_ids=['l002'], bbox=[560, 260, 180, 24]),
        ],
    )
    san = sanitize_blueprint(bp, ocr_lines, (1280, 720))
    all_ocr = {oid for tb in san.text_blocks for oid in tb.ocr_ids}
    assert 'l001' in all_ocr
    assert 'l003' in all_ocr
    assert 'l002' not in all_ocr
    assert not any(tb.id == 't_in_phone' for tb in san.text_blocks)


def test_refine_and_measure_aligns_grid_cards_and_samples_glassmorphic_opacity():
    w, h = 800, 480
    src = np.full((h, w, 3), [225, 240, 253], dtype=np.uint8)
    # Paint two aligned cards slightly jittered by VLM, and two high-contrast headers
    src[100:200, 60:360] = [243, 249, 255]
    src[100:200, 400:700] = [243, 249, 255]
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='E1F0FD'),
        shapes=[
            NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[62, 102, 296, 97], grid_group='cards', fill_mode='semi_transparent'),
            NativeShapeSpec(id='c2', role='card', geometry='roundRect', bbox=[397, 98, 304, 103], grid_group='cards', fill_mode='semi_transparent'),
        ],
        text_blocks=[
            TextBlockSpec(id='t1', explicit_text='Card One', bbox=[80, 120, 140, 28], grid_group='titles', role='card_title'),
            TextBlockSpec(id='t2', explicit_text='Card Two', bbox=[415, 118, 130, 32], grid_group='titles', role='card_title'),
        ],
    )
    fonts = font_manifest(['Card One', 'Card Two'])
    res = refine_and_measure(src, bp, [], fonts)
    s1, s2 = res['blueprint'].shapes[0], res['blueprint'].shapes[1]
    assert s1.bbox[1] == s2.bbox[1]
    assert s1.bbox[2] == s2.bbox[2]
    assert s1.bbox[3] == s2.bbox[3]
    assert res['shape_styles']['c1']['fill_opacity'] == 1.0
    assert 'fill_gradient' in res['shape_styles']['c1']
    assert res['text_nodes'][0]['insets'] == [0.0, 0.0, 0.0, 0.0]
    assert res['text_nodes'][0]['font']['size_pt'] == res['text_nodes'][1]['font']['size_pt']


def test_clean_canvas_solid_mode_emits_no_plate_and_scenery_preserves_footer(tmp_path: Path):
    w, h = 640, 360
    src = np.full((h, w, 3), [240, 248, 255], dtype=np.uint8)
    bp_solid = NativeSlideBlueprint(background=BackgroundSpec(mode='solid', primary_color='F0F8FF'))
    res_solid = build_clean_background(src, bp_solid, {}, [], tmp_path / 'solid')
    assert res_solid['asset_id'] is None
    assert res_solid['asset_path'] is None

    # Scenery mode: blue footer band at bottom should remain intact while card/text in upper area is wiped cleanly
    src[280:360, :] = [30, 110, 220]
    src[80:160, 120:420] = [200, 230, 255]
    src[100:130, 140:280] = [10, 30, 80]
    bp_scen = NativeSlideBlueprint(
        background=BackgroundSpec(
            mode='scenery_cleanplate',
            primary_color='F0F8FF',
            scenery_keep_bboxes=[[0, 275, 640, 85]],
        ),
        shapes=[NativeShapeSpec(id='card1', role='card', geometry='roundRect', bbox=[120, 80, 300, 80], fill_mode='semi_transparent')],
        text_blocks=[TextBlockSpec(id='txt1', explicit_text='Header', bbox=[140, 100, 140, 30])],
    )
    res_scen = build_clean_background(src, bp_scen, {'card1': {'fill_opacity': 0.78}}, [], tmp_path / 'scen')
    assert res_scen['asset_id'] == 'bg-clean'
    bg_arr = np.asarray(Image.open(tmp_path / 'scen' / 'bg-clean.png').convert('RGB'))
    # Footer ocean band preserved; text dark box wiped to pale sky
    assert bg_arr[320, 320, 2] > 180 and bg_arr[320, 320, 0] < 80
    assert bg_arr[115, 200].mean() > 215


def test_native_synthesis_full_compile_roundtrip_with_embedded_ui_photo_and_groups(tmp_path: Path):
    w, h = 1280, 720
    src = np.full((h, w, 3), [240, 247, 255], dtype=np.uint8)
    # Paint dark green scenic photo on right + white overlay text to strip from photo
    src[140:320, 760:1140] = [38, 115, 62]
    src[255:295, 790:960] = [255, 255, 255]
    # Paint phone mockup in center
    src[110:610, 460:710] = [30, 40, 60]
    src[130:590, 475:695] = [248, 250, 255]
    # Paint left glassmorphic card + blue circle badge
    src[140:300, 60:420] = [225, 240, 254]
    im = Image.fromarray(src)
    draw = ImageDraw.Draw(im)
    draw.ellipse([78, 178, 138, 238], fill=(22, 110, 225))
    src_rgb = np.asarray(im)
    src_path = tmp_path / 'src.png'
    im.save(src_path)

    ocr_lines = [
        {'id': 'l0', 'text': 'Left Native Card', 'bbox': [156, 188, 210, 30], 'score': 0.99},
        {'id': 'l1', 'text': 'Photo Label', 'bbox': [790, 258, 160, 32], 'score': 0.99},
    ]
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='scenery_cleanplate', primary_color='F0F7FF', scenery_keep_bboxes=[[0, 640, 1280, 80]]),
        shapes=[
            NativeShapeSpec(id='s_card', role='card', geometry='roundRect', bbox=[60, 140, 360, 160], fill_mode='semi_transparent'),
            NativeShapeSpec(id='s_badge', role='circle_badge', geometry='ellipse', bbox=[78, 178, 60, 60], parent_id='s_card', fill_mode='linear_gradient'),
        ],
        visual_assets=[
            VisualAssetSpec(id='ui_phone', asset_kind='embedded_ui', bbox=[460, 110, 250, 500]),
            VisualAssetSpec(id='photo_right', asset_kind='photo', bbox=[760, 140, 380, 180], photo_clip='roundRect', clean_overlay_text=True),
        ],
        text_blocks=[
            TextBlockSpec(id='t_card', ocr_ids=['l0'], bbox=[156, 188, 210, 30], parent_id='s_card', role='card_title'),
            TextBlockSpec(id='t_photo', ocr_ids=['l1'], bbox=[790, 258, 160, 32], role='pill_label', color_hint='FFFFFF'),
        ],
    )
    fonts = font_manifest(['Left Native Card', 'Photo Label'])
    measured = refine_and_measure(src_rgb, bp, ocr_lines, fonts)
    bg_res = build_clean_background(src_rgb, measured['blueprint'], measured['shape_styles'], ocr_lines, tmp_path / 'page1')
    assets, _ = extract_visual_assets(
        src_rgb, measured['blueprint'], measured['parent_of'], measured['shape_styles'], ocr_lines, tmp_path / 'page1', use_matting=False,
    )
    from product.materialize import digest
    ir, ir_path = synthesize_slide_ir(
        source_path=src_path,
        source_sha256=digest(src_path),
        image_size=(w, h),
        target_size=(w, h),
        measured=measured,
        bg_result=bg_res,
        extracted_assets=assets,
        ocr_lines=ocr_lines,
        out_dir=tmp_path / 'page1',
    )
    # Compile via fixed compiler compose_objects.mjs
    comp = compile_slide_irs([ir_path], tmp_path / 'out')
    pptx = comp['pptx']
    assert pptx.is_file()

    ns = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main'}
    with zipfile.ZipFile(pptx) as zf:
        root = ET.fromstring(zf.read('ppt/slides/slide1.xml'))
        pic_names = [el.find('p:nvPicPr/p:cNvPr', ns).attrib.get('name', '') for el in root.findall('.//p:pic', ns)]
        grp_count = len(root.findall('.//p:grpSp', ns))
    assert 'source-plate' not in pic_names
    assert 'ui_phone' in pic_names
    assert 'photo_right' in pic_names
    assert grp_count >= 2  # grp-s_card + grp-photo-photo_right

    # Photo crop had white overlay stripped cleanly
    clean_photo = np.asarray(Image.open(tmp_path / 'page1' / 'photo_right.png').convert('RGB'))
    assert clean_photo[125, 110].mean() < 150

    sc = inspect_pptx(pptx, canvas=(w, h), slide=1)
    assert sc['exploded_view']['nogrp_lock_count'] == 0
    assert sc['exploded_view']['ghost_png_count'] == 0


def test_zero_clip_icons_and_banner_divider_extraction(tmp_path: Path):
    w, h = 800, 480
    src = np.full((h, w, 3), [240, 248, 255], dtype=np.uint8)
    im = Image.fromarray(src)
    draw = ImageDraw.Draw(im)
    # 1. Light card with multi-part blue pin+dot icon (VLM bbox intentionally clipped!)
    draw.rounded_rectangle([40, 40, 360, 180], radius=16, fill=(244, 249, 255))
    draw.ellipse([70, 82, 102, 114], outline=(20, 115, 230), width=4)
    draw.ellipse([108, 98, 124, 114], fill=(20, 115, 230))
    # 2. Dark blue circle_badge with bright white ring & pure white center icon
    draw.ellipse([440, 50, 520, 130], fill=(22, 105, 220), outline=(255, 255, 255), width=4)
    draw.rectangle([466, 76, 494, 104], outline=(255, 255, 255), width=3)
    # 3. Dark blue banner with white target icon + white vertical separator '|'
    draw.rounded_rectangle([80, 260, 720, 340], radius=36, fill=(18, 105, 220))
    draw.ellipse([120, 280, 160, 320], outline=(255, 255, 255), width=3)
    draw.rectangle([180, 280, 183, 320], fill=(255, 255, 255))
    src_rgb = np.asarray(im)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F0F8FF'),
        shapes=[
            NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[40, 40, 320, 140], fill_mode='semi_transparent'),
            NativeShapeSpec(id='sp1', role='circle_badge', geometry='ellipse', bbox=[444, 54, 72, 72], fill_mode='linear_gradient'),
            NativeShapeSpec(id='bn1', role='banner', geometry='roundRect', bbox=[80, 260, 640, 80], fill_mode='linear_gradient'),
        ],
        visual_assets=[
            # Intentionally tight/shifted VLM bboxes
            VisualAssetSpec(id='ic_light', asset_kind='icon', bbox=[74, 84, 22, 22], parent_id='c1'),
            VisualAssetSpec(id='ic_sphere', asset_kind='icon', bbox=[440, 50, 80, 80], parent_id='sp1'),
            VisualAssetSpec(id='ic_banner', asset_kind='icon', bbox=[125, 285, 25, 25], parent_id='bn1'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_card', explicit_text='Service', bbox=[150, 85, 130, 30], parent_id='c1', role='card_title'),
            TextBlockSpec(id='t_bn', explicit_text='Unified Banner.', bbox=[210, 282, 280, 34], parent_id='bn1', color_hint='FFFFFF'),
        ],
    )
    fonts = font_manifest(['Service', 'Unified Banner.'])
    measured = refine_and_measure(src_rgb, bp, [], fonts)
    bp_before = measured['blueprint'].model_copy(deep=True)
    assets, meta = extract_visual_assets(
        src_rgb, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    # Strict Stage 4 immutability: measured['blueprint'] is untouched; divider lives in AssetBundle
    assert measured['blueprint'].model_dump() == bp_before.model_dump()
    assert not any(s.role == 'divider_line' for s in measured['blueprint'].shapes)
    assert any(d.role == 'divider_line' for d in meta['asset_bundle'].discovered_dividers)
    assert any(d.role == 'divider_line' for d in measured['_asset_bundle'].discovered_dividers)

    by_id = {a['id']: a for a in assets}
    for key_id in ('ic_light', 'ic_sphere', 'ic_banner'):
        assert key_id in by_id
        arr = np.asarray(Image.open(tmp_path / by_id[key_id]['path']).convert('RGBA'))
        a = arr[..., 3]
        assert int((a[0, :] >= 64).sum()) == 0
        assert int((a[-1, :] >= 64).sum()) == 0
        assert int((a[:, 0] >= 64).sum()) == 0
        assert int((a[:, -1] >= 64).sum()) == 0
    # Light icon captured both ellipse and dot (~54px wide)
    assert by_id['ic_light']['bbox'][2] >= 48.0

    # Stage 6 synthesize_slide_ir emits the discovered divider from AssetBundle cleanly
    src_p = tmp_path / 'src_div.png'
    im.save(src_p)
    from product.materialize import digest
    ir, _ = synthesize_slide_ir(
        source_path=src_p,
        source_sha256=digest(src_p),
        image_size=(w, h),
        target_size=(w, h),
        measured=measured,
        bg_result={'mode': 'solid', 'color': 'F0F8FF'},
        extracted_assets=assets,
        asset_bundle=meta['asset_bundle'],
        out_dir=tmp_path,
    )
    assert any(n['type'] == 'shape' and n.get('geometry') == 'line' for n in ir['nodes'])
    assert measured['blueprint'].model_dump() == bp_before.model_dump()


def test_photo_auto_discovers_white_icon_locks_white_text_and_protects_building_plaque(tmp_path: Path):
    w, h = 640, 360
    src = np.full((h, w, 3), [235, 245, 255], dtype=np.uint8)
    im = Image.fromarray(src)
    draw = ImageDraw.Draw(im)
    # Bright blue scenic sky photo on right + dark ground
    draw.rectangle([100, 60, 460, 260], fill=(85, 165, 235))
    draw.rectangle([100, 190, 460, 260], fill=(150, 135, 110))
    # Overlaid white hollow icon on top-left of photo + white overlay label
    draw.ellipse([118, 76, 152, 110], outline=(255, 255, 255), width=3)
    draw.rectangle([130, 88, 140, 98], fill=(255, 255, 255))
    # Small architectural facade plaque in bottom half
    draw.rectangle([250, 210, 320, 224], fill=(40, 30, 20))
    src_rgb = np.asarray(im)

    ocr_lines = [
        {'id': 'l_title', 'text': 'Sky Route', 'bbox': [162, 82, 120, 28], 'score': 0.99},
        {'id': 'l_plaque', 'text': 'Museum Plaque', 'bbox': [250, 210, 70, 14], 'score': 0.99},
    ]
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='EBF5FF'),
        visual_assets=[
            VisualAssetSpec(id='ph1', asset_kind='photo', bbox=[100, 60, 360, 200], photo_clip='roundRect', clean_overlay_text=True),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_label', ocr_ids=['l_title'], bbox=[162, 82, 120, 28], role='card_title'),
        ],
    )
    san = sanitize_blueprint(bp, ocr_lines, (w, h))
    # Tiny <24px facade plaque OCR must NOT be recovered as native slide text or wiped from photo!
    assert not any('l_plaque' in t.ocr_ids for t in san.text_blocks)

    fonts = font_manifest(['Sky Route'])
    measured = refine_and_measure(src_rgb, san, ocr_lines, fonts)
    assert measured['text_nodes'][0]['color'] == 'FFFFFF'

    assets, _ = extract_visual_assets(
        src_rgb, measured['blueprint'], measured['parent_of'], measured['shape_styles'], ocr_lines, tmp_path,
        use_matting=False, measured=measured,
    )
    picons = [a for a in assets if a['id'].startswith('va_picon_')]
    assert len(picons) == 1
    # Dark building plaque inside photo stayed untouched (not LaMa-erased)
    clean_ph = np.asarray(Image.open(tmp_path / 'ph1.png').convert('RGB'))
    assert clean_ph[157, 185].mean() < 60


def test_row_synchronized_subcard_clearance():
    w, h = 1280, 720
    src = np.full((h, w, 3), [240, 248, 255], dtype=np.uint8)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F0F8FF'),
        shapes=[
            NativeShapeSpec(id='pill_hdr', role='header_pill', geometry='roundRect', bbox=[500, 180, 280, 42]),
            NativeShapeSpec(id='sub1', role='subcard', geometry='roundRect', bbox=[120, 210, 320, 120], fill_mode='semi_transparent'),
            NativeShapeSpec(id='sub2', role='subcard', geometry='roundRect', bbox=[480, 210, 320, 120], fill_mode='semi_transparent'),
            NativeShapeSpec(id='sub3', role='subcard', geometry='roundRect', bbox=[840, 210, 320, 120], fill_mode='semi_transparent'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['Header']))
    subs = [s for s in res['blueprint'].shapes if s.role == 'subcard']
    assert len(subs) == 3
    assert subs[0].bbox[1] == subs[1].bbox[1] == subs[2].bbox[1] >= 227.0
    assert subs[0].bbox[3] == subs[1].bbox[3] == subs[2].bbox[3]


def test_parent_resolution_prefers_header_oval_over_outer_group_frame_pedestal():
    w, h = 1920, 1080
    src = np.full((h, w, 3), [235, 246, 255], dtype=np.uint8)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='EBF6FF'),
        shapes=[
            NativeShapeSpec(id='sh_top_oval', role='header_pill', geometry='ellipse', bbox=[720, 220, 920, 100], fill_mode='linear_gradient'),
            NativeShapeSpec(id='sh_top_oval_pedestal', role='outer_group_frame', geometry='ellipse', bbox=[680, 260, 1000, 80], fill_mode='semi_transparent'),
            NativeShapeSpec(id='sh_div', role='divider_line', geometry='line', bbox=[1020, 256, 2, 28], fill_mode='none', stroke_color='FFFFFF'),
        ],
        visual_assets=[
            VisualAssetSpec(id='va_icon_ai', asset_kind='icon', bbox=[950, 245, 50, 50]),
        ],
        text_blocks=[
            # Intentionally test mis-assigned pedestal parent_id -> must be reclaimed by header_pill!
            TextBlockSpec(id='tb_top_oval_sub', explicit_text='AI Digital Human', bbox=[1035, 254, 240, 34], parent_id='sh_top_oval_pedestal', color_hint='FFFFFF'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['AI Digital Human']))
    parent_of = res['parent_of']
    assert parent_of['va_icon_ai'] == 'sh_top_oval'
    assert parent_of['sh_div'] == 'sh_top_oval'
    assert parent_of['tb_top_oval_sub'] == 'sh_top_oval'
    assert parent_of.get('sh_top_oval') != 'sh_top_oval_pedestal'


def test_zero_inset_container_centering_and_column_row_text_grid_alignment():
    w, h = 1920, 1080
    src = np.full((h, w, 3), [235, 246, 255], dtype=np.uint8)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='EBF6FF'),
        shapes=[
            NativeShapeSpec(id='hdr1', role='header_pill', geometry='roundRect', bbox=[100, 240, 560, 54], grid_group='hdrs'),
            NativeShapeSpec(id='hdr2', role='header_pill', geometry='roundRect', bbox=[680, 240, 560, 54], grid_group='hdrs'),
            NativeShapeSpec(id='c_r1_1', role='card', geometry='roundRect', bbox=[100, 320, 560, 140], grid_group='col1', fill_mode='semi_transparent'),
            NativeShapeSpec(id='c_r2_1', role='card', geometry='roundRect', bbox=[102, 480, 558, 140], grid_group='col1', fill_mode='semi_transparent'),
            NativeShapeSpec(id='c_r1_2', role='card', geometry='roundRect', bbox=[680, 320, 560, 140], grid_group='col2', fill_mode='semi_transparent'),
            NativeShapeSpec(id='c_r2_2', role='card', geometry='roundRect', bbox=[680, 480, 560, 140], grid_group='col2', fill_mode='semi_transparent'),
        ],
        text_blocks=[
            TextBlockSpec(id='th1', explicit_text='Column One', bbox=[120, 248, 180, 30], parent_id='hdr1', align='center', role='pill_label'),
            TextBlockSpec(id='th2', explicit_text='Column Two', bbox=[700, 248, 180, 30], parent_id='hdr2', align='center', role='pill_label'),
            # Jittered column left X inside stacked col1 cards
            TextBlockSpec(id='t_r1_1', explicit_text='Item One', bbox=[190, 340, 180, 28], parent_id='c_r1_1', role='card_title'),
            TextBlockSpec(id='t_r2_1', explicit_text='Item Two', bbox=[206, 500, 180, 28], parent_id='c_r2_1', role='card_title'),
            # Horizontal peer cards on right
            TextBlockSpec(id='t_r1_2', explicit_text='Detail A', bbox=[710, 342, 160, 28], parent_id='c_r1_2', role='card_title'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['Column One', 'Item One', 'Detail A']))
    tns = {t['id']: t for t in res['text_nodes']}
    assert tns['th1']['insets'] == [0.0, 0.0, 0.0, 0.0]
    assert tns['th1']['wrap'] is False
    assert abs((tns['th1']['bbox'][0] + tns['th1']['bbox'][2] * 0.5) - (100 + 280)) <= 1.0
    assert abs((tns['th1']['bbox'][1] + tns['th1']['bbox'][3] * 0.5) - (240 + 27)) <= 1.0
    assert tns['t_r1_1']['bbox'][0] == tns['t_r2_1']['bbox'][0]


def test_homeplate_full_height_lock_and_dropdown_height_preservation():
    w, h = 1920, 1080
    src = np.full((h, w, 3), [238, 246, 255], dtype=np.uint8)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='EEF6FF'),
        shapes=[
            NativeShapeSpec(id='row_l1', role='card', geometry='roundRect', bbox=[92, 320, 820, 102], fill_mode='semi_transparent'),
            NativeShapeSpec(id='cb_l1', role='circle_badge', geometry='ellipse', bbox=[66, 338, 60, 60], fill_mode='linear_gradient'),
            NativeShapeSpec(id='at_l1', role='arrow_tag', geometry='homePlate', bbox=[102, 344, 290, 50], parent_id='row_l1', fill_mode='linear_gradient'),
            NativeShapeSpec(id='row_r1', role='card', geometry='roundRect', bbox=[1020, 320, 800, 72], grid_group='filt', fill_mode='semi_transparent'),
            NativeShapeSpec(id='row_r2', role='card', geometry='roundRect', bbox=[1020, 404, 800, 72], grid_group='filt', fill_mode='semi_transparent'),
            NativeShapeSpec(id='db_1', role='dropdown_box', geometry='roundRect', bbox=[1200, 331, 590, 48], parent_id='row_r1', grid_group='dbs'),
            NativeShapeSpec(id='db_2', role='dropdown_box', geometry='roundRect', bbox=[1202, 415, 588, 50], parent_id='row_r2', grid_group='dbs'),
        ],
        text_blocks=[
            TextBlockSpec(id='tl_at', explicit_text='Feature', bbox=[140, 355, 110, 28], parent_id='row_l1', role='card_title'),
            TextBlockSpec(id='t_lbl1', explicit_text='Season', bbox=[1045, 342, 80, 28], parent_id='row_r1', role='card_title'),
            TextBlockSpec(id='t_val1', explicit_text='All Seasons', bbox=[1218, 342, 160, 28], parent_id='db_1', role='body'),
            TextBlockSpec(id='t_ch1', explicit_text='∨', bbox=[1752, 342, 22, 24], parent_id='db_1', role='pill_label', align='center'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['Feature', 'Season', 'All Seasons', '∨']))
    shs = {s.id: s for s in res['blueprint'].shapes}
    assert shs['at_l1'].bbox[1] == shs['row_l1'].bbox[1]
    assert shs['at_l1'].bbox[3] == shs['row_l1'].bbox[3]
    assert shs['db_1'].bbox[3] >= 46.0
    assert shs['db_1'].bbox[3] == shs['db_2'].bbox[3]
    tns = {t['id']: t for t in res['text_nodes']}
    assert 't_ch1' not in tns
    dd_ic = next(a for a in res['blueprint'].visual_assets if a.id == 'va_dd_t_ch1')
    assert abs((dd_ic.bbox[1] + dd_ic.bbox[3] * 0.5) - (shs['db_1'].bbox[1] + shs['db_1'].bbox[3] * 0.5)) <= 2.0


def test_trim_photo_border_bands_strips_inter_photo_gap_and_bleed():
    from product.native_synthesis.asset_cutout import _trim_photo_border_bands

    crop = np.full((150, 220, 3), [35, 95, 140], dtype=np.uint8)
    # Pale card separator gap rows 138..145 + bleed of next photo rows 146..150
    crop[138:146, :] = [242, 248, 255]
    crop[146:150, :] = [25, 65, 105]
    trimmed, dx0, dy0, nw, nh = _trim_photo_border_bands(crop)
    assert dx0 == 0 and dy0 == 0
    assert nh == 138
    assert nw == 220
    assert trimmed.shape[:2] == (138, 220)


def test_multiline_banner_and_oval_no_vertical_overlap_and_subtitle_bar_guard():
    from product.native_synthesis.asset_cutout import lock_post_asset_alignment

    w, h = 1920, 1080
    src = np.full((h, w, 3), [235, 246, 255], dtype=np.uint8)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='EBF6FF'),
        shapes=[
            NativeShapeSpec(id='bar_sub', role='card', geometry='roundRect', bbox=[100, 165, 8, 38], fill_mode='linear_gradient'),
            NativeShapeSpec(id='sh_oval', role='banner', geometry='ellipse', bbox=[720, 210, 880, 110], fill_mode='linear_gradient'),
            NativeShapeSpec(id='sh_div', role='divider_line', geometry='line', bbox=[1030, 240, 2, 40], fill_mode='none', stroke_color='FFFFFF'),
            NativeShapeSpec(id='c_pre', role='card', geometry='roundRect', bbox=[640, 400, 390, 130], fill_mode='semi_transparent'),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_ai', asset_kind='icon', bbox=[950, 240, 50, 50], parent_id='sh_oval'),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_m', explicit_text='Main Title', bbox=[100, 95, 500, 52], role='main_title'),
            TextBlockSpec(id='tb_s', explicit_text='Subtitle text right of bar', bbox=[132, 168, 600, 32], role='subtitle'),
            TextBlockSpec(id='tb_ov1', explicit_text='Top Headline', bbox=[1060, 225, 340, 38], parent_id='sh_oval', role='card_title', color_hint='FFFFFF'),
            TextBlockSpec(id='tb_ov2', explicit_text='Bottom Subhead', bbox=[1060, 275, 240, 28], parent_id='sh_oval', role='body', color_hint='FFFFFF'),
            TextBlockSpec(id='tb_c_t', explicit_text='Phase Title', bbox=[790, 446, 170, 32], parent_id='c_pre', role='card_title'),
            TextBlockSpec(id='tb_c_b', explicit_text='Item A | Item B', bbox=[680, 500, 320, 26], parent_id='c_pre', role='body'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['Main Title', 'Top Headline', 'Phase Title']))
    assets = [{'id': 'ic_ai', 'asset_kind': 'icon', 'bbox': [950.0, 240.0, 50.0, 50.0], 'path': 'ic.png', 'sha256': '0' * 64}]
    lock_post_asset_alignment(res, assets, (w, h))
    tns = {t['id']: t for t in res['text_nodes']}

    # Subtitle stayed clearly right of accent bar (not snapped onto x=100)
    assert tns['tb_s']['bbox'][0] >= 122.0
    # Card title stayed ABOVE card body
    assert tns['tb_c_t']['bbox'][1] < tns['tb_c_b']['bbox'][1]
    # Top oval stacked texts do NOT overlap vertically
    ov1_y1 = tns['tb_ov1']['bbox'][1] + tns['tb_ov1']['bbox'][3]
    assert ov1_y1 <= tns['tb_ov2']['bbox'][1] + 2.0


def test_font_size_solver_uncapped_and_width_matched_with_gentle_wrap():
    from product.native_synthesis.style_measure import _align_text_grid, _fit_size_pt

    # 60px-tall main title must exceed old 32pt cap and track OCR width within <= 4% at 96 DPI (4/3 px/pt)
    title_txt = ['强化数智赋能破解文旅瓶颈']
    title_box = [[80.0, 40.0, 720.0, 60.0]]
    pt = _fit_size_pt(title_txt, title_box, True, 'main_title')
    assert pt > 32.0
    assert pt >= 40.0
    pred_w = (96.0 / 72.0) * pt * len(title_txt[0])
    assert abs(pred_w - 720.0) / 720.0 <= 0.04

    # Body container widens first before shrinking <= 1.5pt
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F0F7FF'),
        shapes=[NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[60, 200, 600, 220], fill_mode='solid')],
        text_blocks=[TextBlockSpec(id='tb_b', explicit_text='第一行完整说明文字长度测试很长很长\n第二行补充说明', bbox=[80, 220, 360, 90], parent_id='c1', role='body')],
    )
    tn = {
        'id': 'tb_b',
        'bbox': [80.0, 220.0, 360.0, 90.0],
        'text': '第一行完整说明文字长度测试很长很长\n第二行补充说明',
        'font': {'latin': 'Microsoft YaHei', 'ea': 'Microsoft YaHei', 'size_pt': 16.5},
        'align': 'left',
        'wrap': True,
    }
    _align_text_grid([tn], bp, {'tb_b': 'c1'}, (1920, 1080))
    assert tn['bbox'][2] > 360.0
    assert tn['font']['size_pt'] >= 15.0


def test_connector_arrows_preserve_pixel_positions_and_dark_fill():
    w, h = 1920, 1080
    src = np.full((h, w, 3), [245, 250, 255], dtype=np.uint8)
    # Paint vivid cobalt arrows centered at x=960, y=312 and y=568 (size 44x28)
    for cy_a in (312, 568):
        src[cy_a - 14:cy_a + 14, 960 - 22:960 + 22] = [18, 92, 205]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F5FAFF'),
        shapes=[
            NativeShapeSpec(id='o1', role='outer_group_frame', geometry='roundRect', bbox=[100, 140, 1720, 140]),
            NativeShapeSpec(id='hp1', role='header_pill', geometry='roundRect', bbox=[840, 130, 220, 44], fill_mode='linear_gradient'),
            NativeShapeSpec(id='o2', role='outer_group_frame', geometry='roundRect', bbox=[100, 350, 1720, 180]),
            NativeShapeSpec(id='hp2', role='header_pill', geometry='roundRect', bbox=[840, 340, 220, 44], fill_mode='linear_gradient'),
            NativeShapeSpec(id='ar1', role='connector_arrow', geometry='upArrow', bbox=[942, 300, 38, 26], fill_color='125CCD'),
            NativeShapeSpec(id='ar2', role='connector_arrow', geometry='upArrow', bbox=[942, 556, 38, 26], fill_color='125CCD'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest([]))
    shs = {s.id: s for s in res['blueprint'].shapes}
    styles = res['shape_styles']
    # Centered wide pill aligns to outer frame axis (cx=960)
    assert abs((shs['hp1'].bbox[0] + shs['hp1'].bbox[2] * 0.5) - 960.0) <= 2.0
    # Connector arrow retains detected height >= 15 & width >= 26 without *0.60 squash or midpoint pull
    assert shs['ar1'].bbox[2] >= 26.0 and shs['ar1'].bbox[3] >= 15.0
    assert abs((shs['ar1'].bbox[1] + shs['ar1'].bbox[3] * 0.5) - 312.0) <= 6.0
    r, g, b = [int(styles['ar1']['fill'][i:i + 2], 16) for i in (0, 2, 4)]
    assert (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0 <= 0.48


def test_photo_rim_white_icon_extracts_before_photo_and_preserves_provenance(tmp_path):
    from product.native_synthesis.asset_cutout import extract_visual_assets

    w, h = 600, 400
    src = np.full((h, w, 3), [240, 246, 255], dtype=np.uint8)
    # Scenic blue sky photo at [60, 80, 260, 220] with bright white hollow icon glyph near top-left rim
    src[80:300, 60:320] = [42, 118, 198]
    src[88:116, 76:104] = [252, 253, 255]
    src[94:110, 82:98] = [42, 118, 198]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F0F6FF'),
        visual_assets=[
            # Photo listed first in blueprint; icon must still extract BEFORE photo!
            VisualAssetSpec(id='ph_1', asset_kind='photo', bbox=[60, 80, 260, 220], clean_overlay_text=True),
            # Icon center y=84 is just 4px inside photo rim (tests expanded rim overlap trigger)
            VisualAssetSpec(id='v_icon_1', asset_kind='icon', bbox=[74, 80, 32, 34]),
            # Rejected phantom icon in blue sky must NOT be painted off photo
            VisualAssetSpec(id='v_ghost', asset_kind='icon', bbox=[220, 120, 28, 28]),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_ph', explicit_text='盘 楚汉文化', bbox=[76, 86, 150, 28], role='card_title', color_hint='FFFFFF'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest(['楚汉文化']))
    bp_before = measured['blueprint'].model_copy(deep=True)
    assets, meta = extract_visual_assets(
        src,
        measured['blueprint'],
        measured['parent_of'],
        measured['shape_styles'],
        [],
        str(tmp_path),
        use_matting=False,
        measured=measured,
    )
    assert measured['blueprint'].model_dump() == bp_before.model_dump()
    assert meta['asset_bundle'] is measured['_asset_bundle']
    by_id = {a['id']: a for a in assets}
    assert 'v_icon_1' in by_id
    assert 'v_ghost' not in by_id
    # Photo label stripped misread '盘 ' and retained provenance
    tns = {t['id']: t for t in measured['text_nodes']}
    assert tns['tb_ph']['text'] == '楚汉文化'
    assert tns['tb_ph']['source_text'] == '盘 楚汉文化'
    assert 'photo_icon_glyph_strip' in tns['tb_ph'].get('text_override_reason', '')

    src_p = Path(tmp_path) / 'src_rim.png'
    Image.fromarray(src).save(src_p)
    from product.materialize import digest
    ir, _ = synthesize_slide_ir(
        source_path=src_p,
        source_sha256=digest(src_p),
        image_size=(w, h),
        target_size=(w, h),
        measured=measured,
        bg_result={'mode': 'solid', 'color': 'F0F6FF'},
        extracted_assets=assets,
        asset_bundle=meta['asset_bundle'],
        out_dir=tmp_path,
    )
    ir_by_id = {n['id']: n for n in ir['nodes']}
    assert ('v_icon_1' in ir_by_id or 'svec-v_icon_1' in ir_by_id)
    assert 'v_ghost' not in ir_by_id and 'svec-v_ghost' not in ir_by_id
    assert ir_by_id['tb_ph']['text'] == '楚汉文化'


def test_hue_preserving_hls_shift_and_adaptive_opacity_without_hardcoded_blues():
    w, h = 1280, 720
    src = np.full((h, w, 3), [250, 242, 236], dtype=np.uint8)
    # Warm terracotta / coral card fill + subtle noise texture
    rng = np.random.default_rng(7)
    card_patch = np.clip(np.array([232, 168, 146], dtype=np.int16) + rng.integers(-24, 25, size=(180, 360, 3)), 0, 255).astype(np.uint8)
    src[200:380, 120:480] = card_patch

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='FAF2EC'),
        shapes=[
            NativeShapeSpec(id='c_warm', role='card', geometry='roundRect', bbox=[120, 200, 360, 180], fill_mode='semi_transparent'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest([]))
    st = res['shape_styles']['c_warm']
    r, g, b = [int(st['fill'][i:i + 2], 16) for i in (0, 2, 4)]
    # Hue-preserving fill stays warm (R > B), never snaps to hardcoded blue
    assert r > b
    # High interior std triggers adaptive translucent fill opacity (< 0.96)
    assert float(st['fill_opacity']) < 0.96


def test_detail_fidelity_parallelogram_fade_pill_capsule_chevron_runs_and_formatting_filter(tmp_path: Path):
    from product.native_synthesis.contracts import RefinementPatch, TextPatch
    from product.native_synthesis.one_shot_review import apply_refinement_patch

    w, h = 1920, 1080
    src = np.full((h, w, 3), [242, 248, 255], dtype=np.uint8)
    # 1. Right-leaning parallelogram section_tag at [60, 24, 240, 48]
    for row in range(24, 72):
        shift = int(round((72 - row) * 0.35))
        src[row, 60 + shift:260 + shift] = [24, 110, 210]
    # 2. Left-fading header_pill at [80, 220, 300, 44]
    for col in range(300):
        u = col / 299.0
        rgb_col = (np.array([242, 248, 255]) * (1.0 - u) + np.array([22, 96, 200]) * u).astype(np.uint8)
        src[220:264, 80 + col] = rgb_col
    # 3. Single-line dark banner with amber/gold highlight span
    src[940:1010, 120:1420] = [18, 62, 132]
    src[962:988, 240:600] = [255, 255, 255]
    src[962:988, 620:820] = [255, 204, 48]
    src[962:988, 840:1060] = [255, 255, 255]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='tag_1', role='section_tag', geometry='roundRect', bbox=[60, 24, 240, 48]),
            NativeShapeSpec(id='hp_fade', role='header_pill', geometry='roundRect', bbox=[80, 220, 300, 44], fill_mode='linear_gradient'),
            NativeShapeSpec(id='db_1', role='dropdown_box', geometry='roundRect', bbox=[80, 320, 260, 48]),
            NativeShapeSpec(id='cb_l', role='circle_badge', geometry='ellipse', bbox=[80, 460, 64, 64]),
            NativeShapeSpec(id='c_cap', role='card', geometry='roundRect', bbox=[105, 452, 420, 80]),
            NativeShapeSpec(id='ban_bot', role='banner', geometry='roundRect', bbox=[120, 940, 1300, 70]),
        ],
        text_blocks=[
            TextBlockSpec(id='t_ch', explicit_text='v', bbox=[300, 330, 24, 28], parent_id='db_1', role='badge_symbol'),
            TextBlockSpec(id='t_ban', explicit_text='实现收益增长 30% 目标达成', bbox=[240, 962, 820, 26], parent_id='ban_bot', role='pill_label', color_hint='FFFFFF'),
            TextBlockSpec(id='t_typo', explicit_text='错字原文', bbox=[80, 390, 140, 28], role='body'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['∨', '实现收益增长 30% 目标达成', '错字原文']))
    shs = {s.id: s for s in res['blueprint'].shapes}
    st = res['shape_styles']
    assert shs['tag_1'].geometry == 'parallelogram' and float(st['tag_1'].get('adj_px', 0.0)) >= 6.0
    fg = st['hp_fade'].get('fill_gradient', {})
    assert fg.get('angle_deg') == 0.0 and float(fg['stops'][0]['opacity']) <= 0.30
    assert float(st['c_cap'].get('corner_radius_px', 0.0)) >= 30.0
    tns = {t['id']: t for t in res['text_nodes']}
    assert 't_ch' not in tns
    assert any(a.id == 'va_dd_t_ch' and a.asset_kind == 'icon' for a in res['blueprint'].visual_assets)
    assets_dd, _vec_dd = extract_visual_assets(
        src, res['blueprint'], res['parent_of'], res['shape_styles'], [], tmp_path,
        use_matting=False, measured=res,
    )
    assert any(a['id'] == 'va_dd_t_ch' and a['path'] == 'va_dd_t_ch.png' for a in assets_dd)
    assert len(tns['t_ban'].get('runs', [])) >= 2
    assert ''.join(r['text'] for r in tns['t_ban']['runs']) == tns['t_ban']['text']

    # Pure formatting text_patch ('丨' -> '|') must be rejected; genuine typo fix keeps provenance
    res['blueprint'].text_blocks[0].explicit_text = '行业A丨方案B ≤ 3,000 元'
    patch = RefinementPatch(verdict='REVISE', text_patches=[
        TextPatch(id='t_ban', text='行业A|方案B ≤3,000 元'),
        TextPatch(id='t_typo', text='错字修复'),
    ])
    patched, changed = apply_refinement_patch(src, res, patch, [], font_manifest(['∨', '实现收益增长 30% 目标达成', '错字原文']))
    assert changed is True
    p_tns = {t['id']: t for t in patched['text_nodes']}
    assert p_tns['t_ban']['text'] == '行业A丨方案B ≤ 3,000 元'
    assert p_tns['t_typo']['text'] == '错字修复'
    assert p_tns['t_typo']['text_override_reason'] == 'vlm_review_ocr_correction'


def test_sphere_badge_icon_cutout_no_bottom_clip_or_specular(tmp_path: Path):
    """3D sphere circle_badge snaps off shifted VLM box, keeps bottom white glyph, skips specular rim."""
    h, w = 260, 320
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    cx, cy, rad = 110, 130, 46
    gy, gx = np.mgrid[0:h, 0:w]
    d = np.hypot(gx - cx, gy - cy)
    in_sph = d <= rad - 2.5
    # 3D blue vertical-radial gradient sphere + soft top specular highlight + 2.5px white outer ring
    norm_y = (gy - cy) / float(rad)
    sph_r = np.clip(28.0 - norm_y * 14.0 + np.maximum(0.0, 1.0 - np.hypot(gx - cx, gy - (cy - 28.0)) / 24.0) * 68.0, 4.0, 150.0)
    sph_g = np.clip(145.0 - norm_y * 42.0 + np.maximum(0.0, 1.0 - np.hypot(gx - cx, gy - (cy - 28.0)) / 24.0) * 45.0, 30.0, 230.0)
    sph_b = np.clip(238.0 - norm_y * 18.0, 140.0, 255.0)
    canvas[in_sph, 0] = np.clip(np.rint(sph_r[in_sph]), 0, 255).astype(np.uint8)
    canvas[in_sph, 1] = np.clip(np.rint(sph_g[in_sph]), 0, 255).astype(np.uint8)
    canvas[in_sph, 2] = np.clip(np.rint(sph_b[in_sph]), 0, 255).astype(np.uint8)
    ring = (d > rad - 3.0) & (d <= rad)
    canvas[ring] = (255, 255, 255)

    # White glyph extending from top (~cy - 30) all the way down to 0.78*R (~cy + 36)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    dr.rectangle([cx - 22, cy - 28, cx + 22, cy + 36], outline=(255, 255, 255), width=4)
    dr.line([cx - 22, cy - 10, cx + 22, cy - 10], fill=(255, 255, 255), width=4)
    dr.line([cx - 8, cy + 16, cx + 8, cy + 16], fill=(255, 255, 255), width=4)
    src = np.array(img, dtype=np.uint8)

    # Shifted VLM circle_badge bbox (+10px too high) & slightly tight icon bbox
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='cb_sph', role='circle_badge', geometry='ellipse', bbox=[cx - rad, cy - rad - 10.0, rad * 2, rad * 2]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_sph', asset_kind='icon', bbox=[cx - 18.0, cy - 26.0, 36.0, 48.0], parent_id='cb_sph'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest([]))
    cb_after = next(s for s in measured['blueprint'].shapes if s.id == 'cb_sph')
    assert abs((cb_after.bbox[1] + cb_after.bbox[3] * 0.5) - cy) <= 4.0
    fg = measured['shape_styles']['cb_sph'].get('fill_gradient', {})
    assert fg.get('angle_deg') == 90.0 and len(fg.get('stops', [])) == 2

    assets, _vec = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    assert len(assets) == 1 and assets[0]['asset_kind'] == 'icon'
    ic = assets[0]
    rgba = np.array(Image.open(tmp_path / ic['path']).convert('RGBA'))
    q = measure_icon_cutout_quality(rgba, ic['bbox'], src)
    assert not q['border_clipped']
    assert q['recon_mae'] <= 24.0
    # Must retain the full bottom bar around cy + 36 (height >= 58px without 0.72*R clip)
    assert ic['bbox'][3] >= 58.0
    assert ic['bbox'][1] + ic['bbox'][3] >= cy + 32.0


def test_subcard_thin_line_icon_beyond_left_wall_preserved(tmp_path: Path):
    """Subcard thin blue line icon extending left of VLM subcard edge stays intact and cleanly bounded."""
    h, w = 180, 640
    canvas = np.full((h, w, 3), (242, 247, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # Two adjacent thin-bordered tiles; left icon starts at x=118 while VLM tile starts at x=122
    dr.rounded_rectangle([120, 56, 300, 114], radius=10, fill=(247, 250, 255), outline=(205, 224, 245), width=1)
    dr.rounded_rectangle([320, 56, 500, 114], radius=10, fill=(247, 250, 255), outline=(205, 224, 245), width=1)
    # Thin 2px blue house/traffic-like icon at x=116..158, y=68..102
    dr.rounded_rectangle([116, 68, 158, 102], radius=5, outline=(24, 120, 232), width=2)
    dr.polygon([(122, 95), (132, 78), (142, 95)], outline=(24, 120, 232), width=2)
    dr.line([140, 88, 152, 88], fill=(24, 120, 232), width=2)
    src = np.array(img, dtype=np.uint8)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F7FF'),
        shapes=[
            NativeShapeSpec(id='sc_1', role='subcard', geometry='roundRect', bbox=[122.0, 56.0, 178.0, 58.0]),
            NativeShapeSpec(id='sc_2', role='subcard', geometry='roundRect', bbox=[320.0, 56.0, 180.0, 58.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_1', explicit_text='景区', bbox=[170.0, 72.0, 56.0, 26.0], parent_id='sc_1', role='card_title'),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_res', asset_kind='icon', bbox=[122.0, 68.0, 36.0, 34.0], parent_id='sc_1'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest(['景区']))
    assets, _vec = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    lock_post_asset_alignment(measured, assets, (w, h))
    assert len(assets) == 1
    ic = assets[0]
    assert ic['asset_kind'] == 'icon'
    # Icon capture reaches leftward to ~116 (includes padding, zero slicing at 122+5=127)
    assert ic['bbox'][0] <= 117.0
    assert ic['bbox'][2] >= 40.0
    rgba = np.array(Image.open(tmp_path / ic['path']).convert('RGBA'))
    q = measure_icon_cutout_quality(rgba, ic['bbox'], src)
    assert not q['border_clipped']
    assert q['recon_mae'] <= 20.0
    sc1_after = next(s for s in measured['blueprint'].shapes if s.id == 'sc_1')
    assert sc1_after.bbox[0] < ic['bbox'][0]


def test_circle_badge_bad_cutout_falls_back_to_solid_badge(tmp_path: Path):
    """When sphere icon extraction yields no crisp foreground, fall back to solid-interior badge and drop circle shape."""
    h, w = 220, 220
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # Pale flat sphere (too pale for vivid separation & no white glyph) -> triggers clean solid-badge fallback
    dr.ellipse([60, 60, 150, 150], fill=(215, 224, 236), outline=(255, 255, 255), width=2)
    src = np.array(img, dtype=np.uint8)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='cb_bad', role='circle_badge', geometry='ellipse', bbox=[60.0, 60.0, 90.0, 90.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_bad', asset_kind='icon', bbox=[78.0, 78.0, 54.0, 54.0], parent_id='cb_bad'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest([]))
    bp_before = measured['blueprint'].model_copy(deep=True)
    styles_before = dict(measured['shape_styles'])
    assets, meta = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    assert len(assets) == 1
    assert 'fallback' in assets[0]['description'].lower()
    rgba = np.array(Image.open(tmp_path / assets[0]['path']).convert('RGBA'))
    cy_p, cx_p = rgba.shape[0] // 2, rgba.shape[1] // 2
    assert int(rgba[cy_p - 10:cy_p + 10, cx_p - 10:cx_p + 10, 3].min()) == 255
    # Strict immutability: measured['blueprint'] & shape_styles are NOT mutated in place;
    # suppression is recorded in AssetBundle and honored by Stage 6 synthesize_slide_ir!
    assert measured['blueprint'].model_dump() == bp_before.model_dump()
    assert measured['shape_styles'] == styles_before
    assert any(s.id == 'cb_bad' for s in measured['blueprint'].shapes)
    assert 'cb_bad' in meta['asset_bundle'].suppressed_shape_ids
    assert 'cb_bad' in measured['_asset_bundle'].suppressed_shape_ids

    src_p = tmp_path / 'src_cb_bad.png'
    img.save(src_p)
    from product.materialize import digest
    ir, _ = synthesize_slide_ir(
        source_path=src_p,
        source_sha256=digest(src_p),
        image_size=(w, h),
        target_size=(w, h),
        measured=measured,
        bg_result={'mode': 'solid', 'color': 'F2F8FF'},
        extracted_assets=assets,
        asset_bundle=meta['asset_bundle'],
        out_dir=tmp_path,
    )
    assert all(n['id'] != 'cb_bad' for n in ir['nodes'])
    assert any(n['id'] == 'ic_bad' and n['type'] == 'image' for n in ir['nodes'])


def test_unpack_slide_zip_gbk_names_and_natural_sort(tmp_path: Path):
    """Unpack non-UTF8 GBK Chinese zip entries cleanly, ignore __MACOSX noise, and sort naturally."""
    import io
    import zipfile
    from product.native_synthesis import unpack_slide_zip

    buf = io.BytesIO()
    Image.new('RGB', (16, 9), (10, 20, 30)).save(buf, format='PNG')
    png_bytes = buf.getvalue()

    class _GbkZipInfo(zipfile.ZipInfo):
        def _encodeFilenameFlags(self):
            return self.filename.encode('gb18030'), self.flag_bits & ~0x800

    zp = tmp_path / 'wenlvju_test.zip'
    entries = [
        ('文旅局/p10.png', False),
        ('文旅局/P02_目录.png', True),
        ('文旅局/p08.png', False),
        ('__MACOSX/._P02_目录.png', True),
    ]
    with zipfile.ZipFile(zp, 'w') as zf:
        for name, use_gbk in entries:
            zi = _GbkZipInfo(name) if use_gbk else zipfile.ZipInfo(name)
            zf.writestr(zi, png_bytes)

    unpacked = unpack_slide_zip(zp, tmp_path / 'out_zip')
    assert [p.name for p in unpacked] == ['P02_目录.png', 'p08.png', 'p10.png']
    assert all(p.is_file() for p in unpacked)


def test_hero_cutout_float01_matte_scaled_and_isolated_from_adjacent_icon(tmp_path: Path, monkeypatch):
    """Normalized [0..1] RMBG mattes scale cleanly to [0..255] alpha and isolate adjacent icons."""
    import product.matting as matting_mod

    h, w = 260, 420
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # Brown/dark hero rectangle at x=40..150, y=40..220
    dr.rectangle([40, 40, 150, 220], fill=(120, 58, 34))
    # Adjacent blue check icon just to the right at x=166..196, y=130..160
    dr.line([(170, 146), (178, 154), (192, 136)], fill=(26, 138, 240), width=4)
    src = np.array(img, dtype=np.uint8)

    monkeypatch.setattr(matting_mod, 'available', lambda: True)

    def _fake_predict_alpha(crop: np.ndarray) -> np.ndarray:
        ch, cw = crop.shape[:2]
        out = np.zeros((ch, cw), dtype=np.float32)
        out[20:min(ch, 200), 20:min(cw, 130)] = 0.95
        return out

    monkeypatch.setattr(matting_mod, 'predict_alpha', _fake_predict_alpha)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        visual_assets=[
            VisualAssetSpec(id='va_check_adj', asset_kind='icon', bbox=[164.0, 128.0, 34.0, 34.0]),
            VisualAssetSpec(id='va_hero', asset_kind='hero_cutout', bbox=[20.0, 20.0, 140.0, 200.0]),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest([]))
    assets, _vec = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=True, measured=measured,
    )
    by_id = {a['id']: a for a in assets}
    hero_rgba = np.array(Image.open(tmp_path / by_id['va_hero']['path']).convert('RGBA'))
    assert int(hero_rgba[..., 3].max()) == 255
    assert float((hero_rgba[..., 3] < 16).mean()) < 0.90
    chk_a = by_id['va_check_adj']
    assert chk_a['bbox'][0] >= 158.0


def test_intrinsic_text_preserved_and_excluded_from_rec_and_lama(tmp_path: Path):
    """Intrinsic calligraphy/plaques inside photos/scenery stay untouched in photo, skipped by LaMa & t-rec-*."""
    from product.native_synthesis.blueprint import sanitize_blueprint
    from product.native_synthesis.clean_canvas import build_clean_background

    h, w = 1080, 1920
    canvas = np.full((h, w, 3), (240, 246, 255), dtype=np.uint8)
    # Paint dark calligraphy stroke inside photo & plaque inside scenery & blue text outside at header
    canvas[360:400, 180:250] = (180, 32, 32)
    canvas[925:945, 130:270] = (32, 48, 82)
    canvas[48:72, 95:270] = (15, 58, 128)

    raw = NativeSlideBlueprint(
        background=BackgroundSpec(
            mode='scenery_cleanplate',
            primary_color='FFFFFF',
            scenery_keep_bboxes=[[60.0, 820.0, 320.0, 200.0]],
        ),
        visual_assets=[
            VisualAssetSpec(id='va_p1', asset_kind='photo', bbox=[100.0, 200.0, 400.0, 300.0]),
            VisualAssetSpec(id='va_h1', asset_kind='hero_cutout', bbox=[1100.0, 600.0, 250.0, 320.0]),
        ],
        shapes=[
            NativeShapeSpec(id='sh_ov_pill', role='header_pill', geometry='roundRect', bbox=[140.0, 230.0, 200.0, 44.0]),
            NativeShapeSpec(id='sh_ov_pill_2', role='header_pill', geometry='roundRect', bbox=[140.0, 290.0, 200.0, 44.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='t_calli', explicit_text='徐州', bbox=[160.0, 340.0, 110.0, 90.0], intrinsic=True, role='main_title'),
            TextBlockSpec(id='t_ov', explicit_text='拍照识文物', bbox=[150.0, 238.0, 180.0, 28.0], parent_id='sh_ov_pill', role='pill_label'),
        ],
    )
    ocr_lines = [
        {'id': 'ocr_1', 'text': '徐州', 'bbox': [160.0, 340.0, 110.0, 90.0]},
        {'id': 'ocr_2', 'text': '拍照识文物', 'bbox': [150.0, 238.0, 180.0, 28.0]},
        {'id': 'ocr_3', 'text': '徐州博物馆', 'bbox': [120.0, 920.0, 180.0, 30.0]},
        {'id': 'ocr_4', 'text': '戏马台', 'bbox': [360.0, 420.0, 120.0, 45.0]},
        {'id': 'ocr_5', 'text': '景区直通车', 'bbox': [152.0, 298.0, 160.0, 24.0]},
        {'id': 'ocr_6', 'text': '页面主标题', 'bbox': [80.0, 40.0, 220.0, 40.0]},
    ]
    clean = sanitize_blueprint(raw, ocr_lines, image_size=(1920, 1080))
    tids = {t.id for t in clean.text_blocks}
    ocr_ids = {oid for t in clean.text_blocks for oid in t.ocr_ids}
    texts = {t.explicit_text for t in clean.text_blocks if t.explicit_text}
    assert 't_calli' not in tids
    assert 'ocr_1' not in ocr_ids and 'ocr_3' not in ocr_ids and 'ocr_4' not in ocr_ids
    assert 'ocr_6' in ocr_ids  # header OCR recreated via t-rec-*
    assert 'ocr_5' in ocr_ids  # overlapped overlay UI pill >= 50% recreated via t-rec-*
    assert '拍照识文物' in texts

    # Only non-intrinsic claimed OCRs are erased in background cleanplate (calligraphy + building plaque stay intact)
    bg_meta = build_clean_background(canvas, clean, {}, ocr_lines, tmp_path)
    bg_arr = np.array(Image.open(tmp_path / bg_meta['asset_path']).convert('RGB'))
    assert int(bg_arr[360:400, 180:250, 0].mean()) >= 140  # red calligraphy NOT erased
    assert int(bg_arr[925:945, 130:270, 0].mean()) <= 60   # dark plaque NOT erased
    assert int(bg_arr[48:72, 95:270, 0].mean()) >= 200     # header text erased to pale bg


def test_tone_aware_badge_and_pale_sphere_branch_d_extraction(tmp_path: Path):
    """Pale circle_badge keeps dark blue icon strokes (not inverted white) and refuses stroke shrinkage."""
    from product.native_synthesis.style_measure import _measure_container_tone

    h, w = 220, 620
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # 2 pale subtle circular gradient pads (RGB ~224,236,252) with blue stroke icon (28,125,240) inside
    for idx, cx in enumerate((90, 240)):
        dr.ellipse([cx - 34, 70 - 34, cx + 34, 70 + 34], fill=(224, 236, 252), outline=(196, 218, 245), width=2)
        dr.ellipse([cx - 18, 70 - 18, cx + 18, 70 + 18], outline=(28, 125, 240), width=4)
        dr.line([(cx - 10, 70), (cx + 10, 70)], fill=(28, 125, 240), width=3)
    src = np.array(img, dtype=np.uint8)

    tone0, _ = _measure_container_tone(src, [56.0, 36.0, 68.0, 68.0], is_ellipse=True)
    assert tone0 == 'pale'

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='b1', role='circle_badge', geometry='ellipse', bbox=[52.0, 32.0, 76.0, 76.0]),
            NativeShapeSpec(id='b2', role='circle_badge', geometry='ellipse', bbox=[202.0, 32.0, 76.0, 76.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic1', asset_kind='icon', bbox=[68.0, 48.0, 44.0, 44.0], parent_id='b1'),
            VisualAssetSpec(id='ic2', asset_kind='icon', bbox=[218.0, 48.0, 44.0, 44.0], parent_id='b2'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest([]))
    b1 = next(s for s in measured['blueprint'].shapes if s.id == 'b1')
    assert b1.bbox[2] >= 54.0 and b1.bbox[3] >= 54.0  # did NOT shrink onto inner 36px blue ring
    st_b1 = measured['shape_styles']['b1']
    assert int(st_b1['fill'][0:2], 16) >= 210  # soft pale surface, NOT dark 3D sphere blue
    if 'fill_gradient' in st_b1:
        assert all(int(stop['color'][0:2], 16) >= 195 for stop in st_b1['fill_gradient']['stops'])

    assets, _ = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    by_id = {a['id']: a for a in assets}
    rgba1 = np.array(Image.open(tmp_path / by_id['ic1']['path']).convert('RGBA'))
    fg_px = rgba1[rgba1[..., 3] >= 128][:, :3]
    assert len(fg_px) >= 40
    # Must extract the blue icon strokes, NOT white inverted pixels (255,255,255)
    assert float(fg_px[:, 2].mean()) - float(fg_px[:, 0].mean()) >= 80.0


def test_icon_pad_normalization_and_row_pale_pad_completion():
    """Card icon pads stay inside parent card (<=96px), and horizontal pale badge rows recover missing circular pads."""
    h, w = 360, 720
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # Row card with square tinted pad inside
    dr.rounded_rectangle([60, 40, 340, 160], radius=16, fill=(246, 250, 255), outline=(190, 218, 246), width=2)
    dr.rounded_rectangle([76, 62, 152, 138], radius=14, fill=(214, 232, 254), outline=(170, 206, 248), width=1)
    dr.rectangle([98, 84, 130, 116], outline=(24, 128, 242), width=3)
    # Horizontal row of 4 bright white circular pads over pale blue bg (y=260); items 3-4 lack shapes in VLM blueprint
    for cx in (120, 260, 400, 540):
        dr.ellipse([cx - 42, 260 - 42, cx + 42, 260 + 42], fill=(252, 254, 255), outline=(228, 238, 252), width=2)
        dr.ellipse([cx - 16, 260 - 16, cx + 16, 260 + 16], outline=(24, 125, 240), width=3)
    src = np.array(img, dtype=np.uint8)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[60.0, 40.0, 280.0, 120.0]),
            # Bloated VLM pad overflowing c1 left edge (50 < 60), must snap & clamp inside c1
            NativeShapeSpec(id='pad1', role='subcard', geometry='roundRect', bbox=[50.0, 56.0, 108.0, 96.0], parent_id='c1'),
            # Only first 2 circular badges reported by VLM
            NativeShapeSpec(id='cb_1', role='circle_badge', geometry='ellipse', bbox=[78.0, 218.0, 84.0, 84.0]),
            NativeShapeSpec(id='cb_2', role='circle_badge', geometry='ellipse', bbox=[218.0, 218.0, 84.0, 84.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic1', asset_kind='icon', bbox=[98.0, 84.0, 32.0, 32.0], parent_id='pad1'),
            VisualAssetSpec(id='nav1', asset_kind='icon', bbox=[102.0, 242.0, 36.0, 36.0], parent_id='cb_1'),
            VisualAssetSpec(id='nav2', asset_kind='icon', bbox=[242.0, 242.0, 36.0, 36.0], parent_id='cb_2'),
            VisualAssetSpec(id='nav3', asset_kind='icon', bbox=[382.0, 242.0, 36.0, 36.0]),
            VisualAssetSpec(id='nav4', asset_kind='icon', bbox=[522.0, 242.0, 36.0, 36.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='t1', explicit_text='智能规划', bbox=[164.0, 72.0, 120.0, 32.0], parent_id='c1'),
        ],
    )
    res = refine_and_measure(src, bp, [], font_manifest(['智能规划']))
    sh_by_id = {s.id: s for s in res['blueprint'].shapes}
    pad1 = sh_by_id['pad1']
    assert pad1.bbox[0] >= 66.0  # clamped inside c1 (60 + 6/8 inset), never overflows left
    assert pad1.bbox[2] <= 96.0 and pad1.bbox[3] <= 96.0
    # Items 3 & 4 in horizontal nav row recover missing pale circle_badge pads
    assert any(s.role == 'circle_badge' and res['parent_of'].get('nav3') == s.id for s in res['blueprint'].shapes)
    assert any(s.role == 'circle_badge' and res['parent_of'].get('nav4') == s.id for s in res['blueprint'].shapes)


def test_branch_d_prevents_right_arc_bleed_and_photo_overlay_lock_isolation(tmp_path: Path):
    """Thin pill icon cutout avoids left border arc bleed, and photo overlay lock skips icons inside pills."""
    from product.native_synthesis.asset_cutout import lock_post_asset_alignment

    h, w = 260, 520
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # Pill at x=120..280, y=60..112 with saturated blue border (38,142,240) and small ticket icon at x=142..172
    dr.rounded_rectangle([120, 60, 280, 112], radius=26, fill=(244, 249, 255), outline=(38, 142, 240), width=3)
    dr.rectangle([144, 74, 172, 98], outline=(24, 122, 232), width=3)
    # Scenic photo tile below with a pill container holding an icon at x=300..440, y=150..190
    dr.rectangle([80, 140, 460, 240], fill=(86, 128, 168))
    dr.rounded_rectangle([290, 152, 440, 192], radius=18, fill=(240, 245, 250))
    dr.ellipse([302, 160, 326, 184], outline=(28, 125, 240), width=3)
    src = np.array(img, dtype=np.uint8)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='pill_r', role='subcard', geometry='roundRect', bbox=[120.0, 60.0, 160.0, 52.0]),
            NativeShapeSpec(id='pill_photo', role='subcard', geometry='roundRect', bbox=[290.0, 152.0, 150.0, 40.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_pill', asset_kind='icon', bbox=[140.0, 70.0, 36.0, 32.0], parent_id='pill_r'),
            VisualAssetSpec(id='va_photo', asset_kind='photo', bbox=[80.0, 140.0, 380.0, 100.0]),
            VisualAssetSpec(id='ic_in_photo_pill', asset_kind='icon', bbox=[298.0, 156.0, 32.0, 32.0], parent_id='pill_photo'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_pill', explicit_text='预订', bbox=[186.0, 74.0, 70.0, 24.0], parent_id='pill_r'),
            TextBlockSpec(id='t_in_pp', explicit_text='行程规划', bbox=[334.0, 160.0, 96.0, 24.0], parent_id='pill_photo'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest(['预订', '行程规划']))
    assets, _ = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    by_id = {a['id']: a for a in assets}
    # Left border at x=120 must NOT bleed into ic_pill (icon is at x>=140)
    assert by_id['ic_pill']['bbox'][0] >= 134.0

    # Step 2 of lock_post_asset_alignment must NOT teleport ic_in_photo_pill to photo top-left (x=92)
    before_x = by_id['ic_in_photo_pill']['bbox'][0]
    lock_post_asset_alignment(measured, assets, (w, h))
    assert abs(by_id['ic_in_photo_pill']['bbox'][0] - before_x) <= 12.0


def test_hero_cutout_subtracts_lower_panel_and_trims_bottom(tmp_path: Path, monkeypatch):
    """hero_cutout zeroes alpha over lower opaque panel cards and trims trailing blank rows."""
    import product.matting as matting_mod

    h, w = 320, 420
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    dr.rectangle([80, 40, 220, 260], fill=(120, 62, 34))
    dr.rounded_rectangle([40, 200, 360, 290], radius=18, fill=(248, 251, 255))
    src = np.array(img, dtype=np.uint8)

    monkeypatch.setattr(matting_mod, 'available', lambda: True)
    monkeypatch.setattr(matting_mod, 'predict_alpha', lambda crop: np.full(crop.shape[:2], 1.0, dtype=np.float32))

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='bot_card', role='card', geometry='roundRect', bbox=[40.0, 200.0, 320.0, 90.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='va_hero', asset_kind='hero_cutout', bbox=[70.0, 30.0, 160.0, 240.0]),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest([]))
    assets, _ = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=True, measured=measured,
    )
    hero = next(a for a in assets if a['id'] == 'va_hero')
    assert hero['bbox'][3] < 185.0  # trimmed above lower bot_card y=200 (was 240)
    hero_rgba = np.array(Image.open(tmp_path / hero['path']).convert('RGBA'))
    assert hero_rgba.shape[0] < 185


def test_review_patch_guards_media_shapes_weak_edges_shift_and_pixel_colors():
    """apply_refinement_patch guards hallucinated media overlays, weak edge bbox shifts, >12px text shifts, and photo text color."""
    from product.native_synthesis.contracts import RefinementPatch, ShapePatch, TextPatch
    from product.native_synthesis.one_shot_review import apply_refinement_patch

    h, w = 320, 560
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # Sharp card at x=40..220, y=40..130
    dr.rectangle([40, 40, 220, 130], fill=(246, 250, 255), outline=(30, 110, 210), width=4)
    # Photo at x=260..520, y=40..240 with a genuine white pill inside at x=280..440, y=150..190 (dark text)
    dr.rectangle([260, 40, 520, 240], fill=(42, 92, 148))
    dr.rounded_rectangle([280, 150, 440, 190], radius=16, fill=(255, 255, 255))
    src = np.array(img, dtype=np.uint8)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[40.0, 40.0, 180.0, 90.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ph1', asset_kind='photo', bbox=[260.0, 40.0, 260.0, 200.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='t_c1', explicit_text='标题', bbox=[56.0, 54.0, 120.0, 28.0], parent_id='c1'),
            TextBlockSpec(id='t_pill_ph', explicit_text='拍照识文物', bbox=[296.0, 156.0, 120.0, 26.0], color_hint='0F3A80'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest(['标题', '拍照识文物']))
    patch = RefinementPatch(
        verdict='REVISE',
        added_shapes=[
            # Empty hallucinated badge over top-right of photo (must be rejected)
            NativeShapeSpec(id='sh_hallu', role='subcard', geometry='roundRect', bbox=[380.0, 52.0, 110.0, 36.0], fill_color='2881DB'),
            # Genuine white pill enclosing t_pill_ph (must stay FFFFFF, NOT get repainted blue!)
            NativeShapeSpec(id='sh_real_pill', role='subcard', geometry='roundRect', bbox=[280.0, 150.0, 160.0, 40.0], fill_color='FFFFFF'),
        ],
        shape_patches=[
            # Large shift onto blank region with weak edges (must be rejected)
            ShapePatch(id='c1', bbox=[80.0, 190.0, 150.0, 70.0]),
        ],
        text_patches=[
            TextPatch(id='t_c1', bbox=[200.0, 210.0, 120.0, 28.0]),  # >12px shift (must be rejected)
            TextPatch(id='t_pill_ph', color='FFFFFF'),  # white on white pill contrast < 3.0 (must be rejected)
        ],
    )
    updated, changed = apply_refinement_patch(src, measured, patch, [], font_manifest(['标题', '拍照识文物']))
    assert changed is True
    sh_ids = {s.id for s in updated['blueprint'].shapes}
    assert 'sh_hallu' not in sh_ids
    assert 'sh_real_pill' in sh_ids
    assert updated['shape_styles']['sh_real_pill']['fill'] == 'FFFFFF'
    # Sharp c1 card bbox & t_c1 text bbox were preserved
    c1 = next(s for s in updated['blueprint'].shapes if s.id == 'c1')
    assert abs(c1.bbox[0] - 40.0) <= 4.0 and abs(c1.bbox[1] - 40.0) <= 4.0
    t_c1 = next(t for t in updated['text_nodes'] if t['id'] == 't_c1')
    assert abs(t_c1['bbox'][0] - 56.0) <= 12.0
    # Dark text inside white overlay pill on photo was NOT forced to FFFFFF
    t_ph = next(t for t in updated['text_nodes'] if t['id'] == 't_pill_ph')
    assert t_ph['color'] != 'FFFFFF'
    assert any('added_shape:sh_hallu' in r for r in updated.get('rejected_patch_items', []))
    assert any('text_patch_color:t_pill_ph' in r for r in updated.get('rejected_patch_items', []))


def test_v61_accent_bar_bloated_badge_snap_pad_alignment_and_wide_ocr_icon(tmp_path: Path):
    """Covers P02 thin accent bar & bloated badge snap, P04 non-ink pad sizing, P09 wide OCR trim, and P10 photo white pill recovery."""
    from product.native_synthesis.blueprint import sanitize_blueprint

    h, w = 420, 760
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    # 1. Thin blue vertical accent bar at [40, 20, 12, 80] and bloated parallelogram tag [100..260, 20..100] with true blue rhombus [100..200, 32..88]
    dr.rectangle([40, 20, 52, 100], fill=(24, 130, 238))
    dr.polygon([(115, 32), (200, 32), (185, 88), (100, 88)], fill=(26, 126, 234))
    # 2. Card with pale square pad [60..140, 130..210] and dark blue icon [84..116, 154..186]
    dr.rounded_rectangle([40, 120, 380, 224], radius=14, fill=(247, 250, 255), outline=(200, 220, 245), width=2)
    dr.rounded_rectangle([54, 134, 134, 210], radius=14, fill=(212, 232, 254))
    dr.rectangle([78, 152, 110, 188], outline=(20, 118, 235), width=4)
    # 3. Photo with unmodeled white capsule pill [430..690, 260..304], blue mic icon [442..468, 270..294], dark text [476..660, 268..296]
    dr.rectangle([410, 120, 740, 380], fill=(38, 86, 136))
    dr.rounded_rectangle([430, 260, 690, 304], radius=22, fill=(255, 255, 255))
    dr.ellipse([444, 270, 468, 294], outline=(24, 124, 236), width=3)
    dr.rectangle([482, 272, 620, 292], fill=(24, 58, 126))
    # 4. Wide OCR text overlapping icon inside pill at bottom-left [60..240, 320..370]
    dr.rounded_rectangle([40, 316, 260, 372], radius=24, fill=(244, 249, 255), outline=(180, 210, 245), width=2)
    dr.rectangle([58, 330, 84, 356], outline=(24, 124, 236), width=3)
    src = np.array(img, dtype=np.uint8)

    raw_bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='bar1', role='section_tag', geometry='rect', bbox=[40.0, 20.0, 12.0, 80.0]),
            NativeShapeSpec(id='bloated', role='header_pill', geometry='parallelogram', bbox=[95.0, 20.0, 175.0, 88.0]),
            NativeShapeSpec(id='card1', role='card', geometry='roundRect', bbox=[40.0, 120.0, 340.0, 104.0]),
            NativeShapeSpec(id='pad1', role='subcard', geometry='roundRect', bbox=[66.0, 140.0, 58.0, 58.0], parent_id='card1'),
            NativeShapeSpec(id='pill_o', role='subcard', geometry='roundRect', bbox=[40.0, 316.0, 220.0, 56.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_c1', asset_kind='icon', bbox=[74.0, 150.0, 40.0, 40.0], parent_id='pad1'),
            VisualAssetSpec(id='ph1', asset_kind='photo', bbox=[410.0, 120.0, 330.0, 260.0]),
            VisualAssetSpec(id='ic_ocr_ov', asset_kind='icon', bbox=[56.0, 328.0, 30.0, 30.0], parent_id='pill_o'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_c1', explicit_text='智能规划', bbox=[160.0, 145.0, 140.0, 30.0], parent_id='card1'),
            TextBlockSpec(id='t_ph_lbl', explicit_text='小语音问历史', bbox=[456.0, 268.0, 196.0, 28.0], color_hint='1A3C8B'),
            TextBlockSpec(id='t_ov_ocr', ocr_ids=['l_ov'], explicit_text='预订', bbox=[102.0, 330.0, 70.0, 26.0], parent_id='pill_o'),
        ],
    )
    ocr_lines = [{'id': 'l_ov', 'text': '预订', 'bbox': [58.0, 330.0, 120.0, 28.0]}]
    clean_bp = sanitize_blueprint(raw_bp, ocr_lines, (w, h))
    # Wide OCR bbox l_ov [58..178] overlapping ic_ocr_ov [56..86] trimmed rightward past 86+4=90
    t_ov = next(t for t in clean_bp.text_blocks if t.id == 't_ov_ocr')
    assert t_ov.bbox[0] >= 88.0

    measured = refine_and_measure(src, clean_bp, ocr_lines, font_manifest(['智能规划', '小语音问历史', '预订']))
    # 1. Thin accent bar stays vivid blue (NOT pale F2F8FF)
    assert int(measured['shape_styles']['bar1']['fill'][0:2], 16) < 90
    # 2. Bloated parallelogram badge snapped tightly onto [100..200, 32..88]
    bloated = next(s for s in measured['blueprint'].shapes if s.id == 'bloated')
    assert bloated.bbox[2] <= 120.0 and bloated.bbox[3] <= 70.0
    # 3. Pad1 expanded nicely (~72..86px), NOT shrunk inside [78..110] icon
    pad1 = next(s for s in measured['blueprint'].shapes if s.id == 'pad1')
    assert pad1.bbox[2] >= 68.0 and pad1.bbox[0] >= 50.0 and (pad1.bbox[0] + pad1.bbox[2]) <= 152.0
    # 4. Unmodeled white capsule pill + blue icon recovered cleanly inside photo
    sh_pp = next(s for s in measured['blueprint'].shapes if s.id.startswith('sh_ppill_'))
    assert measured['shape_styles'][sh_pp.id]['fill'] == 'FFFFFF'
    assert any(a.id.startswith('va_ppill_ic_') for a in measured['blueprint'].visual_assets)
    # 5. Wide OCR overlap icon extracts cleanly & glued '小' prefix stripped
    assets, _ = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], ocr_lines, tmp_path,
        use_matting=False, measured=measured,
    )
    by_a = {a['id']: a for a in assets}
    assert 'ic_ocr_ov' in by_a
    t_ph = next(t for t in measured['text_nodes'] if t['id'] == 't_ph_lbl')
    assert t_ph['color'] != 'FFFFFF'
    assert t_ph['text'] == '语音问历史'


def test_v62_col_header_split_dropdown_fit_and_cjk_pill_guards(tmp_path: Path):
    """Covers P04 vivid header column splitting & pad isolation, P08 dropdown chevron/fit, and P09 2-char/4-char CJK pills."""
    from product.native_synthesis.blueprint import sanitize_blueprint

    h, w = 520, 1000
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)

    # 1. Three-column table header vivid blue runs & merged row card with pale blue pad + blue icon
    dr.rounded_rectangle([60, 64, 260, 108], radius=16, fill=(24, 120, 232))
    dr.rounded_rectangle([280, 64, 620, 108], radius=16, fill=(24, 120, 232))
    dr.rounded_rectangle([640, 64, 960, 108], radius=16, fill=(24, 120, 232))
    dr.rounded_rectangle([60, 118, 960, 240], radius=16, fill=(248, 251, 255), outline=(198, 220, 246), width=2)
    dr.rounded_rectangle([662, 138, 742, 218], radius=14, fill=(214, 233, 254))
    dr.rectangle([684, 158, 720, 198], outline=(18, 108, 228), width=4)

    # 2. Dropdown box [60..420, 262..308] with dark value text + right blue chevron [386..406, 277..293]
    dr.rounded_rectangle([60, 262, 420, 308], radius=22, fill=(250, 252, 255), outline=(182, 210, 242), width=2)
    dr.line([(388, 278), (396, 288), (404, 278)], fill=(20, 74, 152), width=3)

    # 3. Bottom flow pill row at y=360..420 with 2-char CJK & 4-char CJK labels
    for px0, pw_p, icx_p in [(60, 190, 86), (310, 190, 336), (560, 220, 586)]:
        dr.rounded_rectangle([px0, 360, px0 + pw_p, 420], radius=28, fill=(245, 250, 255), outline=(188, 214, 245), width=2)
        dr.rectangle([icx_p, 376, icx_p + 28, 404], outline=(24, 118, 232), width=3)
    src = np.array(img, dtype=np.uint8)

    raw_bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='h1', role='header_pill', geometry='roundRect', bbox=[60.0, 64.0, 200.0, 44.0]),
            NativeShapeSpec(id='h2', role='header_pill', geometry='roundRect', bbox=[280.0, 64.0, 390.0, 44.0]),
            NativeShapeSpec(id='h3', role='header_pill', geometry='roundRect', bbox=[690.0, 64.0, 270.0, 44.0]),
            NativeShapeSpec(id='row_m', role='card', geometry='roundRect', bbox=[60.0, 118.0, 900.0, 122.0]),
            NativeShapeSpec(id='pad_c3', role='subcard', geometry='roundRect', bbox=[672.0, 148.0, 60.0, 60.0], parent_id='row_m'),
            NativeShapeSpec(id='dd1', role='dropdown_box', geometry='roundRect', bbox=[60.0, 262.0, 360.0, 46.0]),
            NativeShapeSpec(id='fp_1', role='subcard', geometry='roundRect', bbox=[60.0, 360.0, 190.0, 60.0]),
            NativeShapeSpec(id='fp_2', role='subcard', geometry='roundRect', bbox=[310.0, 360.0, 190.0, 60.0]),
            NativeShapeSpec(id='fp_3', role='subcard', geometry='roundRect', bbox=[560.0, 360.0, 220.0, 60.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_c3', asset_kind='icon', bbox=[684.0, 158.0, 36.0, 40.0], parent_id='pad_c3'),
            VisualAssetSpec(id='ic_dd', asset_kind='icon', bbox=[386.0, 274.0, 20.0, 20.0], parent_id='dd1'),
            VisualAssetSpec(id='ic_fp1', asset_kind='icon', bbox=[84.0, 374.0, 32.0, 32.0], parent_id='fp_1'),
            VisualAssetSpec(id='ic_fp2', asset_kind='icon', bbox=[334.0, 374.0, 32.0, 32.0], parent_id='fp_2'),
            VisualAssetSpec(id='ic_fp3', asset_kind='icon', bbox=[584.0, 374.0, 32.0, 32.0], parent_id='fp_3'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_c3', explicit_text='智能化规划', bbox=[768.0, 162.0, 150.0, 32.0], parent_id='row_m'),
            TextBlockSpec(id='t_dd_val', explicit_text='带父母+孩子（家庭游）父母孩子全陪', bbox=[118.0, 270.0, 255.0, 30.0], parent_id='dd1', role='body'),
            TextBlockSpec(id='t_fp1', ocr_ids=['l_fp1'], explicit_text='预订', bbox=[148.0, 374.0, 60.0, 32.0], parent_id='fp_1'),
            TextBlockSpec(id='t_fp2', explicit_text='预约', bbox=[396.0, 374.0, 60.0, 32.0], parent_id='fp_2'),
            TextBlockSpec(id='t_fp3', ocr_ids=['l_fp3'], explicit_text='行程管理', bbox=[638.0, 374.0, 120.0, 32.0], parent_id='fp_3'),
        ],
    )
    ocr_lines = [
        {'id': 'l_fp1', 'text': '预订', 'bbox': [86.0, 374.0, 122.0, 32.0]},
        {'id': 'l_fp3', 'text': '行程管理', 'bbox': [584.0, 374.0, 174.0, 32.0]},
    ]
    clean_bp = sanitize_blueprint(raw_bp, ocr_lines, (w, h))
    measured = refine_and_measure(src, clean_bp, ocr_lines, font_manifest(['智能化规划', '带父母+孩子（家庭游）父母孩子全陪', '预订', '预约', '行程管理']))
    # 1. Column 3 split snapped near x=634 (vivid header run started at 640, NOT 690)
    row_c3 = next(s for s in measured['blueprint'].shapes if s.id == 'row_m_c3')
    assert 620.0 <= row_c3.bbox[0] <= 650.0
    pad_c3 = next(s for s in measured['blueprint'].shapes if s.id == 'pad_c3')
    assert pad_c3.bbox[0] >= row_c3.bbox[0] + 4.0

    assets, _ = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], ocr_lines, tmp_path,
        use_matting=False, measured=measured,
    )
    by_a = {a['id']: a for a in assets}
    by_t = {t['id']: t for t in measured['text_nodes']}
    # 2. Dropdown text fits cleanly left of chevron without overflowing dropdown_box
    assert 'ic_dd' in by_a
    assert by_a['ic_dd']['bbox'][0] >= 376.0
    assert by_t['t_dd_val']['bbox'][0] + by_t['t_dd_val']['bbox'][2] <= by_a['ic_dd']['bbox'][0]
    assert by_t['t_dd_val']['font']['size_pt'] < 18.0
    # 3. 2-char CJK '预订' is kept (not swallowed by ic_fp1), '预约' stays centered inside pill, '行程管理' keeps '行'
    assert 't_fp1' in by_t and by_t['t_fp1']['text'] == '预订'
    assert by_a['ic_fp1']['bbox'][0] + by_a['ic_fp1']['bbox'][2] <= by_t['t_fp1']['bbox'][0] + 2.0
    assert by_t['t_fp2']['bbox'][1] >= 358.0 and (by_t['t_fp2']['bbox'][1] + by_t['t_fp2']['bbox'][3]) <= 422.0
    assert 't_fp3' in by_t and by_t['t_fp3']['text'] == '行程管理'

    # 4. 2nd-pass idempotency via apply_refinement_patch + 2nd extract_visual_assets
    from product.native_synthesis.contracts import RefinementPatch, TextPatch
    from product.native_synthesis.one_shot_review import apply_refinement_patch

    fm_full = font_manifest(['智能化规划', '带父母+孩子（家庭游）父母孩子全陪', '预订', '预约', '行程管理', '行程规划'])
    patch = RefinementPatch(
        verdict='REVISE',
        text_patches=[TextPatch(id='t_c3', text='行程规划')],
    )
    updated, changed = apply_refinement_patch(src, measured, patch, ocr_lines, fm_full)
    assert changed is True
    assets2, _ = extract_visual_assets(
        src, updated['blueprint'], updated['parent_of'], updated['shape_styles'], ocr_lines, tmp_path / 'pass2',
        use_matting=False, measured=updated,
    )
    by_a2 = {a['id']: a for a in assets2}
    by_t2 = {t['id']: t for t in updated['text_nodes']}
    assert by_a2['ic_dd']['bbox'][2] <= 36.0
    assert by_t2['t_fp1']['text'] == '预订' and by_t2['t_fp1']['bbox'][2] >= 48.0
    assert by_t2['t_fp1']['bbox'][0] >= by_a2['ic_fp1']['bbox'][0] + by_a2['ic_fp1']['bbox'][2] - 2.0
    assert by_t2['t_fp3']['text'] == '行程管理' and by_t2['t_fp3']['bbox'][2] >= 48.0
    assert by_t2['t_fp3']['bbox'][0] >= by_a2['ic_fp3']['bbox'][0] + by_a2['ic_fp3']['bbox'][2] - 2.0


def test_v7_pictograph_stripping_and_empty_block_drop(tmp_path: Path):
    """(1) Strip hallucinated Unicode pictographs ('📚', '👥') and drop empty emoji-only text blocks."""
    from product.materialize import digest
    from product.native_synthesis.contracts import (
        RefinementPatch,
        TextPatch,
        contains_pictograph,
        strip_hallucinated_pictographs,
    )
    from product.native_synthesis.one_shot_review import apply_refinement_patch

    assert contains_pictograph('📚') is True
    assert contains_pictograph('👥 游客服务') is True
    assert contains_pictograph('纯正中文标题 5G++') is False
    assert strip_hallucinated_pictographs('📚') is None
    assert strip_hallucinated_pictographs('👥 游客服务') == '游客服务'

    tb_empty = TextBlockSpec(id='t_emo_only', explicit_text='📚', bbox=[80.0, 120.0, 48.0, 48.0], role='badge_symbol')
    tb_mixed = TextBlockSpec(id='t_emo_mix', explicit_text='👥 游客全旅程服务', bbox=[160.0, 128.0, 260.0, 32.0], role='card_title')
    assert tb_empty.explicit_text is None
    assert tb_mixed.explicit_text == '游客全旅程服务'

    src = np.full((320, 640, 3), (242, 248, 255), dtype=np.uint8)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[60.0, 96.0, 440.0, 100.0])],
        text_blocks=[tb_empty, tb_mixed],
    )
    san = sanitize_blueprint(bp, [], (640, 320), src_rgb=src)
    assert all(t.id != 't_emo_only' for t in san.text_blocks)
    assert [t.explicit_text for t in san.text_blocks] == ['游客全旅程服务']

    measured = refine_and_measure(src, san, [], font_manifest(['游客全旅程服务']))
    patch = RefinementPatch(
        verdict='REVISE',
        text_patches=[TextPatch(id='t_emo_mix', text='📚')],
        added_texts=[TextBlockSpec(id='t_hallu_emo', explicit_text='👥', bbox=[90.0, 130.0, 40.0, 40.0])],
    )
    updated, _ = apply_refinement_patch(src, measured, patch, [], font_manifest(['游客全旅程服务']))
    tns = {t['id']: t for t in updated['text_nodes']}
    assert 't_hallu_emo' not in tns
    assert tns['t_emo_mix']['text'] == '游客全旅程服务'

    src_p = tmp_path / 'src_picto.png'
    Image.fromarray(src).save(src_p)
    ir, _ = synthesize_slide_ir(
        source_path=src_p,
        source_sha256=digest(src_p),
        image_size=(640, 320),
        target_size=(640, 320),
        measured=updated,
        bg_result={'mode': 'solid', 'color': 'F2F8FF'},
        extracted_assets=[],
        out_dir=tmp_path,
    )
    assert all(not contains_pictograph(n.get('text', '')) for n in ir['nodes'] if n['type'] == 'text')


def test_v7_phantom_frameless_pad_rejected_by_boundary_de2000():
    """(2) Reject VLM-hallucinated frameless icon pads with `boundary_de2000 < 4.5` (`P04` pattern)."""
    from product.native_synthesis.cv_anchors import build_cv_anchor_pack, measure_boundary_de2000, rgb_to_lab

    h, w = 360, 560
    canvas = np.full((h, w, 3), (240, 247, 255), dtype=np.uint8)
    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    dr.rounded_rectangle([40, 40, 500, 310], radius=16, fill=(247, 250, 255), outline=(196, 218, 245), width=2)
    # Row 1: Bare blue line icon directly on flat card surface (NO backing pad -> boundary_de2000 < 4.5)
    dr.ellipse([86, 86, 122, 122], outline=(24, 118, 232), width=3)
    dr.line([(96, 104), (112, 104)], fill=(24, 118, 232), width=3)
    # Row 2: Genuine tinted blue icon pad (`boundary_de2000 >= 4.5`) + blue icon inside
    dr.rounded_rectangle([72, 196, 140, 264], radius=14, fill=(198, 224, 252))
    dr.rectangle([90, 214, 122, 246], outline=(20, 112, 228), width=3)
    src = np.array(img, dtype=np.uint8)

    pack, masks = build_cv_anchor_pack(src, [])
    src_lab = rgb_to_lab(src)
    fg_mask = np.zeros((h, w), dtype=bool)
    fg_mask[84:125, 84:125] = True
    bde_phantom = measure_boundary_de2000(src_lab, [72.0, 72.0, 68.0, 68.0], fg_mask)
    bde_real = measure_boundary_de2000(src_lab, [72.0, 196.0, 68.0, 68.0], fg_mask)
    assert bde_phantom < 4.5
    assert bde_real >= 4.5

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F0F7FF'),
        shapes=[
            NativeShapeSpec(id='c_main', role='card', geometry='roundRect', bbox=[40.0, 40.0, 460.0, 270.0]),
            NativeShapeSpec(id='icon_pad_1_left', role='subcard', geometry='roundRect', bbox=[72.0, 72.0, 68.0, 68.0], parent_id='c_main', bbox_source='vlm_fallback'),
            NativeShapeSpec(id='icon_pad_2_real', role='subcard', geometry='roundRect', bbox=[72.0, 196.0, 68.0, 68.0], parent_id='c_main', bbox_source='vlm_fallback'),
        ],
        visual_assets=[
            VisualAssetSpec(id='ic_1', asset_kind='icon', bbox=[86.0, 86.0, 36.0, 36.0], parent_id='icon_pad_1_left'),
            VisualAssetSpec(id='ic_2', asset_kind='icon', bbox=[90.0, 214.0, 32.0, 32.0], parent_id='icon_pad_2_real'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_r1', explicit_text='行前信息分散', bbox=[164.0, 90.0, 180.0, 28.0], parent_id='c_main'),
            TextBlockSpec(id='t_r2', explicit_text='景区购票排队', bbox=[164.0, 216.0, 180.0, 28.0], parent_id='c_main'),
        ],
    )
    san = sanitize_blueprint(bp, [], (w, h), src_rgb=src, anchor_pack=pack, masks=masks)
    kept_sids = {s.id for s in san.shapes}
    assert 'icon_pad_1_left' not in kept_sids
    assert 'icon_pad_2_real' in kept_sids
    assert {a.id for a in san.visual_assets} == {'ic_1', 'ic_2'}


def test_v7_dark_theme_container_and_light_ink_preservation():
    """(3) Preserve dark `#01264E` cyber containers & light text with zero `#ADD5FF` / `#0F3A80` inversion."""
    from product.native_synthesis.contracts import RefinementPatch, TextPatch
    from product.native_synthesis.cv_anchors import build_cv_anchor_pack, delta_e_rgb, hex_to_rgb, rgb_to_lab
    from product.native_synthesis.one_shot_review import apply_refinement_patch
    from product.native_synthesis.style_measure import solve_style_and_layout

    h, w = 480, 860
    src = np.full((h, w, 3), (0, 18, 42), dtype=np.uint8)
    # Dark #01264E cyber panel & subcard + bright white glyph strokes
    src[80:380, 60:400] = (1, 38, 78)
    src[80:380, 440:780] = (1, 38, 78)
    src[124:146, 96:260] = (255, 255, 255)
    src[124:146, 476:640] = (232, 246, 255)

    ocr_lines = [
        {'id': 'l_d1', 'text': '态势感知中心', 'bbox': [96.0, 120.0, 168.0, 30.0], 'score': 0.99},
        {'id': 'l_d2', 'text': '算力调度监控', 'bbox': [476.0, 120.0, 168.0, 30.0], 'score': 0.99},
    ]
    pack, masks = build_cv_anchor_pack(src, ocr_lines)
    assert pack.theme.theme_polarity == 'dark'

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='00122A'),
        shapes=[
            NativeShapeSpec(id='dk_card', role='card', geometry='roundRect', bbox=[60.0, 80.0, 340.0, 300.0], fill_mode='semi_transparent'),
            NativeShapeSpec(id='dk_sub', role='subcard', geometry='roundRect', bbox=[440.0, 80.0, 340.0, 300.0], fill_mode='solid'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_d1', ocr_ids=['l_d1'], bbox=[96.0, 120.0, 168.0, 30.0], parent_id='dk_card', role='card_title'),
            TextBlockSpec(id='t_d2', ocr_ids=['l_d2'], bbox=[476.0, 120.0, 168.0, 30.0], parent_id='dk_sub', role='card_title'),
        ],
    )
    san = sanitize_blueprint(bp, ocr_lines, (w, h), src_rgb=src, anchor_pack=pack, masks=masks)
    solved = solve_style_and_layout(src, pack, san, ocr_lines, font_manifest(['态势感知中心', '算力调度监控']), masks=masks)

    for sid in ('dk_card', 'dk_sub'):
        fhex = solved['shape_styles'][sid]['fill'].upper()
        assert fhex not in ('ADD5FF', '0F3A80')
        frgb = hex_to_rgb(fhex)
        flab = rgb_to_lab(np.asarray(frgb, dtype=np.float32))
        assert float(flab[0]) < 25.0
        assert float(delta_e_rgb(frgb, (1, 38, 78))) <= 8.0

    for tn in solved['text_nodes']:
        chex = tn['color'].upper()
        assert chex != '0F3A80'
        clab = rgb_to_lab(np.asarray(hex_to_rgb(chex), dtype=np.float32))
        assert float(clab[0]) >= 75.0

    # Stage 5 patch review must also preserve dark polarity and reject dark-on-dark color regression
    patch = RefinementPatch(verdict='REVISE', text_patches=[TextPatch(id='t_d1', color='0F3A80')])
    patched, _ = apply_refinement_patch(
        src, solved, patch, ocr_lines, font_manifest(['态势感知中心', '算力调度监控']), anchor_pack=pack, masks=masks,
    )
    for tn in patched['text_nodes']:
        assert tn['color'].upper() != '0F3A80'
        assert float(rgb_to_lab(np.asarray(hex_to_rgb(tn['color']), dtype=np.float32))[0]) >= 75.0


def test_v7_neutral_gray_low_chroma_zero_tint_preservation():
    """(4) Lock `ds == 0` on low-chroma neutral gray surfaces (`C* < 6`) so zero blue tint is injected."""
    from product.native_synthesis.cv_anchors import build_cv_anchor_pack, hex_to_rgb, lab_chroma, rgb_to_lab
    from product.native_synthesis.style_measure import solve_style_and_layout

    h, w = 400, 760
    src = np.full((h, w, 3), (255, 255, 255), dtype=np.uint8)
    src[60:240, 50:350] = (236, 236, 236)   # Light neutral gray card
    src[60:116, 400:700] = (128, 128, 128)  # Mid neutral gray header pill
    src[150:220, 400:412] = (54, 54, 54)    # Dark charcoal vertical accent bar

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='FFFFFF'),
        shapes=[
            NativeShapeSpec(id='g_card', role='card', geometry='roundRect', bbox=[50.0, 60.0, 300.0, 180.0], fill_mode='semi_transparent'),
            NativeShapeSpec(id='g_pill', role='header_pill', geometry='roundRect', bbox=[400.0, 60.0, 300.0, 56.0], fill_mode='solid'),
            NativeShapeSpec(id='g_bar', role='accent_bar', geometry='rect', bbox=[400.0, 150.0, 12.0, 70.0], fill_mode='solid'),
        ],
    )
    pack, masks = build_cv_anchor_pack(src, [])
    solved = solve_style_and_layout(src, pack, bp, [], font_manifest([]), masks=masks)

    for sid in ('g_card', 'g_pill', 'g_bar'):
        st = solved['shape_styles'][sid]
        colors_to_check = [st['fill']]
        for stop in (st.get('fill_gradient') or {}).get('stops', []):
            colors_to_check.append(stop['color'])
        for hx in colors_to_check:
            r, g, b = hex_to_rgb(hx)
            c_star = float(lab_chroma(rgb_to_lab(np.asarray([r, g, b], dtype=np.float32))))
            assert c_star < 6.0, f'{sid} injected chroma C*={c_star:.2f} ({hx})'
            assert max(r, g, b) - min(r, g, b) <= 4, f'{sid} RGB channel spread too large: {(r, g, b)}'


def test_v7_pixel_fg_ink_mask_narrow_accent_bar_and_badge_under_wide_ocr():
    """(5) Sample narrow accent bars & badges with pixel-level `fg_ink_mask` even when covered by wide OCR bboxes."""
    from product.native_synthesis.cv_anchors import build_cv_anchor_pack, hex_to_rgb
    from product.native_synthesis.style_measure import solve_style_and_layout

    h, w = 360, 720
    src = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    # Narrow vivid blue accent bar [48..58, 40..88] + dark title strokes [76..260, 48..78]
    src[40:88, 48:58] = (24, 138, 244)
    src[50:76, 78:248] = (22, 42, 74)
    # Vivid blue circle_badge [80..144, 150..214] with small centered white 'AI' strokes [102..122, 174..190]
    im = Image.fromarray(src)
    dr = ImageDraw.Draw(im)
    dr.ellipse([80, 150, 144, 214], fill=(22, 118, 236))
    dr.rectangle([104, 175, 110, 191], fill=(255, 255, 255))
    dr.rectangle([115, 175, 120, 191], fill=(255, 255, 255))
    src_rgb = np.asarray(im)

    # Wide raw OCR bboxes completely blanketing both the narrow accent bar and the circle_badge!
    ocr_lines = [
        {'id': 'l_wide_hdr', 'text': '| 目录导览', 'bbox': [46.0, 38.0, 220.0, 52.0], 'score': 0.98},
        {'id': 'l_wide_bdg', 'text': 'AI', 'bbox': [76.0, 146.0, 72.0, 72.0], 'score': 0.95},
    ]
    pack, masks = build_cv_anchor_pack(src_rgb, ocr_lines)
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='title_bar', role='accent_bar', geometry='rect', bbox=[48.0, 40.0, 10.0, 48.0]),
            NativeShapeSpec(id='ai_sphere', role='circle_badge', geometry='ellipse', bbox=[80.0, 150.0, 64.0, 64.0], fill_mode='linear_gradient'),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_hdr', ocr_ids=['l_wide_hdr'], explicit_text='目录导览', bbox=[74.0, 46.0, 180.0, 34.0], role='main_title'),
            TextBlockSpec(id='tb_bdg', ocr_ids=['l_wide_bdg'], explicit_text='AI', bbox=[96.0, 168.0, 32.0, 28.0], parent_id='ai_sphere', role='badge_symbol', color_hint='FFFFFF'),
        ],
    )
    solved = solve_style_and_layout(src_rgb, pack, bp, ocr_lines, font_manifest(['目录导览', 'AI']), masks=masks)
    r_bar, _, b_bar = hex_to_rgb(solved['shape_styles']['title_bar']['fill'])
    r_sph, _, b_sph = hex_to_rgb(solved['shape_styles']['ai_sphere']['fill'])
    assert b_bar - r_bar >= 120, f"title_bar blinded to pale/gray {solved['shape_styles']['title_bar']['fill']}"
    assert b_sph - r_sph >= 120, f"ai_sphere blinded to white {solved['shape_styles']['ai_sphere']['fill']}"
    tb_hdr_node = next(t for t in solved['text_nodes'] if t['id'] == 'tb_hdr')
    assert tb_hdr_node['bbox'][0] >= 64.0


def test_v7_prepad_cut_edge_outward_cc_and_solid_core_widget_fallback(tmp_path: Path):
    """(6) Verify pre-pad `raw_cut_edge_px`, outward CC logo expansion, and solid-core PNG composite fallback
    (`erode(3x3)` `alpha==255`, `zero_alpha_fraction < 0.88`, outer pill & text remain native `<p:sp>`)."""
    import cv2
    from product.materialize import digest
    from product.native_synthesis.asset_cutout import _pad_transparent, evaluate_widget_reconstruction

    # Part A: Severed stroke hidden behind _pad_transparent is still caught by measure_icon_cutout_quality
    h, w = 260, 620
    canvas = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    # Multi-wing header logo at x=440..585, y=24..64 ('5G++' wings extending right of seed x1=520)
    dr.rounded_rectangle([440, 26, 515, 62], radius=8, fill=(16, 102, 218))
    dr.rectangle([522, 34, 550, 54], fill=(24, 168, 96))
    dr.rectangle([556, 34, 584, 54], fill=(24, 168, 96))
    # Dark-blue capsule pill [60..360, 110..170] with P07-style white-disc + blue-core composite icon + native text
    dr.rounded_rectangle([60, 110, 360, 170], radius=30, fill=(22, 98, 214))
    dr.ellipse([74, 117, 120, 163], fill=(255, 255, 255))
    dr.ellipse([88, 131, 106, 149], fill=(22, 108, 228))
    dr.rectangle([144, 128, 290, 152], fill=(255, 255, 255))
    src = np.asarray(im)

    # Artificially clip logo at x=500, add 3px transparent pad, and verify pre-pad/severed-stroke detection
    clipped_crop = src[26:62, 440:500]
    clipped_raw = np.dstack([clipped_crop, np.full(clipped_crop.shape[:2], 255, dtype=np.uint8)])
    padded_clip, pad_box = _pad_transparent(clipped_raw, (440, 26, 60, 36), (w, h), pad_px=3)
    q_pre = measure_icon_cutout_quality(padded_clip, pad_box, src, pre_pad_rgba=clipped_raw)
    q_post = measure_icon_cutout_quality(padded_clip, pad_box, src)
    assert q_pre['raw_cut_edge_px'] > 0 and q_pre['border_clipped'] is True
    assert q_post['raw_cut_edge_px'] > 0 and q_post['border_clipped'] is True

    # Part B: Outward CC logo expansion + composite disc-core solid-core PNG fallback inside native pill
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='sh_pill', role='header_pill', geometry='roundRect', bbox=[60.0, 110.0, 300.0, 60.0], fill_mode='solid', fill_color='1662D6'),
        ],
        visual_assets=[
            VisualAssetSpec(id='va_logo', asset_kind='logo', bbox=[440.0, 24.0, 80.0, 42.0]),  # tight x1=520 < 584!
            VisualAssetSpec(id='va_comp_ic', asset_kind='icon', bbox=[74.0, 117.0, 46.0, 46.0], parent_id='sh_pill'),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_pill', explicit_text='拍照识文物', bbox=[142.0, 124.0, 160.0, 32.0], parent_id='sh_pill', role='pill_label', color_hint='FFFFFF'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest(['拍照识文物']))
    # Verify evaluate_widget_reconstruction rejects a broken all-white cutout over the blue core
    broken_white = np.zeros((46, 46, 4), dtype=np.uint8)
    broken_white[..., :3] = 255
    broken_white[6:40, 6:40, 3] = 255
    bck_pill = np.full((46, 46, 3), (22.0, 98.0, 214.0), dtype=np.float32)
    gate_bad = evaluate_widget_reconstruction(broken_white, [74, 117, 46, 46], [74, 117, 46, 46], src, bck_pill)
    assert gate_bad['passed'] is False

    assets, meta = extract_visual_assets(
        src, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    by_id = {a['id']: a for a in assets}
    # Outward CC expanded va_logo past x=580 with zero cut edge pixels
    assert by_id['va_logo']['bbox'][0] + by_id['va_logo']['bbox'][2] >= 582.0
    assert by_id['va_logo']['raw_cut_edge_px'] == 0

    # Composite sub-widget fell back to solid-core PNG preserving white disc AND blue center core
    comp_rgba = np.asarray(Image.open(tmp_path / by_id['va_comp_ic']['path']).convert('RGBA'))
    vis_sil = comp_rgba[..., 3] >= 128
    eroded_core = cv2.erode(vis_sil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert eroded_core.any()
    assert int(comp_rgba[..., 3][eroded_core].min()) == 255
    zero_alpha_frac = float((comp_rgba[..., 3] < 8).mean())
    assert zero_alpha_frac < 0.88
    # Center of composite icon retains blue core (B - R >= 100), NOT painted pure white!
    cy_c, cx_c = comp_rgba.shape[0] // 2, comp_rgba.shape[1] // 2
    assert int(comp_rgba[cy_c, cx_c, 2]) - int(comp_rgba[cy_c, cx_c, 0]) >= 100

    # Outer pill and text remain 100% native <p:sp> in SlideIR and compiled PPTX
    src_p = tmp_path / 'src_comp.png'
    im.save(src_p)
    ir, ir_path = synthesize_slide_ir(
        source_path=src_p,
        source_sha256=digest(src_p),
        image_size=(w, h),
        target_size=(w, h),
        measured=measured,
        bg_result={'mode': 'solid', 'color': 'F2F8FF'},
        extracted_assets=assets,
        asset_bundle=meta['asset_bundle'],
        out_dir=tmp_path,
    )
    nodes_by_id = {n['id']: n for n in ir['nodes']}
    assert nodes_by_id['sh_pill']['type'] == 'shape'
    assert nodes_by_id['tb_pill']['type'] == 'text'
    comp_pptx = compile_slide_irs([ir_path], tmp_path / 'comp_out')['pptx']
    sc = inspect_pptx(comp_pptx, canvas=(w, h), slide=1)
    assert sc['exploded_view']['ghost_png_count'] == 0
    assert sc['exploded_view']['text_punch_hole_count'] == 0
    assert sc['exploded_view']['nogrp_lock_count'] == 0


def test_v7_synthesizer_unified_grp_photo_dag_z_order_and_zero_nogrp(tmp_path: Path):
    """(7) Emit `grp-photo-<id>` in topological z-order (`photo.z < overlay_pill.z < overlay_icon.z < overlay_text.z`) with `noGrp=\"1\" == 0`."""
    from product.materialize import digest

    w, h = 1280, 720
    src = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    im = Image.fromarray(src)
    dr = ImageDraw.Draw(im)
    # Two sibling thumbnail photos; thumb_1 hosts a white overlay capsule + blue icon + dark label (`P10` pattern)
    dr.rectangle([80, 420, 520, 660], fill=(44, 96, 148))
    dr.rounded_rectangle([104, 594, 344, 640], radius=20, fill=(255, 255, 255))
    dr.ellipse([116, 604, 142, 630], outline=(24, 120, 232), width=3)
    dr.rectangle([580, 420, 1020, 660], fill=(56, 118, 92))
    src_rgb = np.asarray(im)
    src_p = tmp_path / 'src_p10.png'
    im.save(src_p)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='sh_ov_pill', role='subcard', geometry='roundRect', bbox=[104.0, 594.0, 240.0, 46.0], host_id='va_thumb_1', fill_color='FFFFFF'),
        ],
        visual_assets=[
            VisualAssetSpec(id='va_thumb_1', asset_kind='photo', bbox=[80.0, 420.0, 440.0, 240.0], photo_clip='roundRect'),
            VisualAssetSpec(id='va_thumb_2', asset_kind='photo', bbox=[580.0, 420.0, 440.0, 240.0], photo_clip='roundRect'),
            VisualAssetSpec(id='va_ov_ic', asset_kind='icon', bbox=[116.0, 604.0, 26.0, 26.0], parent_id='sh_ov_pill'),
        ],
        text_blocks=[
            TextBlockSpec(id='tb_ov_txt', explicit_text='语音导览讲解', bbox=[152.0, 603.0, 170.0, 28.0], parent_id='sh_ov_pill', role='pill_label', color_hint='1F2937'),
        ],
    )
    measured = refine_and_measure(src_rgb, bp, [], font_manifest(['语音导览讲解']))
    assets, meta = extract_visual_assets(
        src_rgb, measured['blueprint'], measured['parent_of'], measured['shape_styles'], [], tmp_path,
        use_matting=False, measured=measured,
    )
    ir, ir_path = synthesize_slide_ir(
        source_path=src_p,
        source_sha256=digest(src_p),
        image_size=(w, h),
        target_size=(w, h),
        measured=measured,
        bg_result={'mode': 'solid', 'color': 'F2F8FF'},
        extracted_assets=assets,
        asset_bundle=meta['asset_bundle'],
        out_dir=tmp_path,
    )
    z_by_id = {n['id']: n['z'] for n in ir['nodes']}
    ov_ic_id = 'svec-va_ov_ic' if 'svec-va_ov_ic' in z_by_id else 'va_ov_ic'
    assert z_by_id['va_thumb_1'] < z_by_id['sh_ov_pill'] < z_by_id[ov_ic_id] < z_by_id['tb_ov_txt']
    grp_ids = {g['id']: g['member_ids'] for g in ir['groups']}
    assert 'grp-photo-va_thumb_1' in grp_ids
    assert 'va_thumb_1' in grp_ids['grp-photo-va_thumb_1']

    comp = compile_slide_irs([ir_path], tmp_path / 'p10_out')
    with zipfile.ZipFile(comp['pptx']) as zf:
        slide_xml = zf.read('ppt/slides/slide1.xml').decode('utf-8')
    assert 'noGrp="1"' not in slide_xml
    sc = inspect_pptx(comp['pptx'], canvas=(w, h), slide=1)
    assert sc['exploded_view']['nogrp_lock_count'] == 0


def test_v7_regional_gate_patch_group_atomic_rollback(tmp_path: Path):
    """(8) Atomically accept improving `PatchGroup` while rolling back regressed disjoint `PatchGroup` to `pass1_state`."""
    from product.native_synthesis.contracts import AssetBundle, CropRefinementPatch, ShapePatch
    from product.native_synthesis.regional_gate import verify_and_merge_patch_groups

    h, w = 360, 960
    src = np.full((h, w, 3), (244, 248, 255), dtype=np.uint8)
    # Left card ground truth: vivid cobalt (28, 118, 232); Right card ground truth: vivid teal (24, 156, 140)
    src[90:250, 60:340] = (28, 118, 232)
    src[90:250, 620:900] = (24, 156, 140)

    bp1 = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F4F8FF'),
        shapes=[
            NativeShapeSpec(id='c_left', role='card', geometry='roundRect', bbox=[60.0, 90.0, 280.0, 160.0], fill_color='DCE6F2'),
            NativeShapeSpec(id='c_right', role='card', geometry='roundRect', bbox=[620.0, 90.0, 280.0, 160.0], fill_color='189C8C'),
        ],
    )
    m1 = {
        'blueprint': bp1,
        'shape_styles': {
            'c_left': {'fill': 'DCE6F2', 'fill_opacity': 1.0},
            'c_right': {'fill': '189C8C', 'fill_opacity': 1.0},
        },
        'text_nodes': [],
        'parent_of': {},
        'host_of': {},
        'source_bboxes': {'c_left': [60.0, 90.0, 280.0, 160.0], 'c_right': [620.0, 90.0, 280.0, 160.0]},
    }
    pass1_render = src.copy()
    pass1_render[90:250, 60:340] = (220, 230, 242)  # Left card wrong in Pass-1 (MAE ~ 115)

    bp2 = bp1.model_copy(deep=True)
    bp2.shapes[0].fill_color = '1C76E8'
    bp2.shapes[1].fill_color = 'FFD6D6'
    m2 = {
        'blueprint': bp2,
        'shape_styles': {
            'c_left': {'fill': '1C76E8', 'fill_opacity': 1.0},   # Repaired!
            'c_right': {'fill': 'FFD6D6', 'fill_opacity': 1.0},  # Regressed!
        },
        'text_nodes': [],
        'parent_of': {},
        'host_of': {},
        'source_bboxes': dict(m1['source_bboxes']),
    }
    pass2_render = src.copy()
    pass2_render[90:250, 620:900] = (255, 214, 214)  # Right card regressed in Pass-2!

    patch = CropRefinementPatch(
        verdict='REVISE',
        shape_patches=[
            ShapePatch(id='c_left', fill_color='1C76E8'),
            ShapePatch(id='c_right', fill_color='FFD6D6'),
        ],
    )
    p1_state = {'measured': m1, 'asset_bundle': AssetBundle(), 'bg_result': {'mode': 'solid', 'color': 'F4F8FF'}, 'work_dir': tmp_path}
    p2_state = {'measured': m2, 'asset_bundle': AssetBundle(), 'bg_result': {'mode': 'solid', 'color': 'F4F8FF'}, 'work_dir': tmp_path, 'patch': patch}

    ver = verify_and_merge_patch_groups(src, pass1_render, pass2_render, p1_state, p2_state, patch)
    assert len(ver['accepted_groups']) == 1
    assert len(ver['rejected_groups']) == 1
    assert 'c_left' in ver['accepted_groups'][0]['object_ids']
    assert 'c_right' in ver['rejected_groups'][0]['object_ids']

    merged_styles = ver['merged_state']['measured']['shape_styles']
    assert merged_styles['c_left']['fill'] == '1C76E8'
    assert merged_styles['c_right']['fill'] == '189C8C'
    # Original pass1_state remains strictly untouched
    assert m1['shape_styles']['c_left']['fill'] == 'DCE6F2'


def test_v8_clean_ocr_cjk_no_first_char_chop_and_glued_bars():
    """(v8-1/2) Python 3 CJK `isalnum()` must NOT trigger 1st-char chop, while glued `'103'`/`'02 |'` bars decouple cleanly."""
    from product.native_synthesis.cv_anchors import clean_ocr_lines

    h, w = 240, 720
    src = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    im = Image.fromarray(src)
    dr = ImageDraw.Draw(im)
    # 1. Left colored icon [40..66, 30..56] + 4-CJK text [74..190, 28..58]
    dr.rectangle([40, 30, 66, 56], fill=(24, 130, 236))
    dr.rectangle([76, 32, 188, 54], fill=(24, 52, 118))
    # 2. Vertical blue bar [40..48, 92..126] + '03文旅' text [60..160, 92..126]
    dr.rectangle([40, 92, 48, 126], fill=(24, 130, 236))
    dr.rectangle([60, 94, 156, 124], fill=(24, 52, 118))
    # 3. Left text '02' [40..84, 152..184] + trailing vertical divider [94..97, 152..184]
    dr.rectangle([40, 154, 82, 182], fill=(24, 52, 118))
    dr.rectangle([94, 152, 97, 184], fill=(140, 160, 188))
    src_rgb = np.asarray(im)

    raw_ocr = [
        {'id': 'l1', 'text': '文旅运营', 'bbox': [38.0, 26.0, 156.0, 34.0], 'score': 0.99},
        {'id': 'l2', 'text': '103文旅', 'bbox': [38.0, 90.0, 124.0, 38.0], 'score': 0.99},
        {'id': 'l3', 'text': '021', 'bbox': [38.0, 150.0, 62.0, 36.0], 'score': 0.99},
    ]
    cleaned, splits, _ = clean_ocr_lines(src_rgb, raw_ocr)
    by_id = {c.id: c for c in cleaned}
    assert by_id['l1'].text == '文旅运营'
    assert by_id['l1'].stripped_prefix is False
    assert by_id['l2'].text == '03文旅'
    assert by_id['l2'].stripped_prefix is True
    assert by_id['l3'].text == '02'
    assert by_id['l3'].stripped_prefix is True
    assert any(sa.category_hint == 'divider_line' for sa in splits)


def test_v8_icon_above_text_not_crushed_and_monochrome_symbol_kept():
    """(v8-3/6) Icon centered above text never crushes width to 14px; `'✓'`/`'★'`/`'❶'` are preserved; `fill_color='none'` keeps `fill_mode='none'`."""
    from product.native_synthesis.blueprint import sanitize_blueprint

    tb_sym = TextBlockSpec(id='t_chk', explicit_text='✓', bbox=[40.0, 40.0, 28.0, 28.0], role='badge_symbol')
    tb_star = TextBlockSpec(id='t_star', explicit_text='★', bbox=[80.0, 40.0, 28.0, 28.0], role='badge_symbol')
    sh_none = NativeShapeSpec(id='s_trans', role='card', bbox=[20.0, 20.0, 200.0, 120.0], fill_color='none')
    assert tb_sym.explicit_text == '✓'
    assert tb_star.explicit_text == '★'
    assert sh_none.fill_mode == 'none'

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='FFFFFF'),
        shapes=[sh_none],
        visual_assets=[
            # Icon directly ABOVE text box (cx ~ 200, bottom y=110 overlaps top of text [104..138])
            VisualAssetSpec(id='ic_top', asset_kind='icon', bbox=[160.0, 26.0, 80.0, 86.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='t_below', explicit_text='文旅运营', bbox=[140.0, 104.0, 120.0, 34.0]),
            tb_sym,
        ],
    )
    san = sanitize_blueprint(bp, [], (640, 320))
    t_b = next(t for t in san.text_blocks if t.id == 't_below')
    assert t_b.bbox[2] >= 115.0  # NEVER crushed to 14-23px!
    assert any(t.id == 't_chk' and t.explicit_text == '✓' for t in san.text_blocks)


def test_v8_unify_grid_outliers_no_occluding_row_pad_and_font_fit():
    """(v8-Stage2) Unify grid outliers (`for m in rep_pool:`), never pair dropdown chevrons into 114px occluding pads, and allow font >1.5pt downscale + vertical fit."""
    h, w = 480, 1200
    canvas = np.full((h, w, 3), (240, 247, 255), dtype=np.uint8)
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    # Row of 3 header pills; 3rd pill has contaminated brown patch outside center edge
    for x0_p in (60, 360, 660):
        dr.rounded_rectangle([x0_p, 40, x0_p + 240, 88], radius=22, fill=(33, 131, 210))
    dr.rectangle([668, 46, 892, 82], fill=(151, 145, 147))  # Simulate contaminated sample on 3rd pill interior edge
    dr.rounded_rectangle([720, 48, 840, 80], radius=10, fill=(33, 131, 210))
    # Lower icon row + dropdown chevron at same y=220..290 with text inside dropdown_box
    for bx_p in (80, 340, 600):
        dr.ellipse([bx_p, 200, bx_p + 100, 300], fill=(224, 240, 255))
        dr.rectangle([bx_p + 32, 232, bx_p + 68, 268], fill=(24, 118, 232))
    dr.rounded_rectangle([840, 224, 1140, 276], radius=20, fill=(255, 255, 255), outline=(180, 210, 242), width=2)
    src = np.array(im, dtype=np.uint8)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F0F7FF'),
        shapes=[
            NativeShapeSpec(id='p1', role='header_pill', geometry='roundRect', bbox=[60.0, 40.0, 240.0, 48.0], grid_group='pills'),
            NativeShapeSpec(id='p2', role='header_pill', geometry='roundRect', bbox=[360.0, 40.0, 240.0, 48.0], grid_group='pills'),
            NativeShapeSpec(id='p3', role='header_pill', geometry='roundRect', bbox=[660.0, 40.0, 240.0, 48.0], grid_group='pills'),
            NativeShapeSpec(id='b1', role='circle_badge', geometry='ellipse', bbox=[80.0, 200.0, 100.0, 100.0]),
            NativeShapeSpec(id='b2', role='circle_badge', geometry='ellipse', bbox=[340.0, 200.0, 100.0, 100.0]),
            NativeShapeSpec(id='b3', role='circle_badge', geometry='ellipse', bbox=[600.0, 200.0, 100.0, 100.0]),
            NativeShapeSpec(id='dd', role='dropdown_box', geometry='roundRect', bbox=[840.0, 224.0, 300.0, 52.0]),
            NativeShapeSpec(id='long_c', role='card', geometry='roundRect', bbox=[60.0, 340.0, 260.0, 110.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='i1', asset_kind='icon', bbox=[110.0, 230.0, 40.0, 40.0], parent_id='b1'),
            VisualAssetSpec(id='i2', asset_kind='icon', bbox=[370.0, 230.0, 40.0, 40.0], parent_id='b2'),
            VisualAssetSpec(id='i3', asset_kind='icon', bbox=[630.0, 230.0, 40.0, 40.0], parent_id='b3'),
            VisualAssetSpec(id='va_dd_1', asset_kind='icon', bbox=[1104.0, 240.0, 20.0, 20.0], parent_id='dd'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_dd', explicit_text='带父母+孩子（家庭游）', bbox=[860.0, 234.0, 220.0, 32.0], parent_id='dd'),
            TextBlockSpec(id='t_long', explicit_text='这是一段超过卡片宽度的多字长文本用于测试自适应缩放能力确保不会溢出现有容器边界', bbox=[74.0, 354.0, 232.0, 44.0], parent_id='long_c'),
        ],
    )
    measured = refine_and_measure(src, bp, [], font_manifest(['带父母+孩子（家庭游）']))
    # 1. All 3 grid pills unified to blue (p3 outlier unified!)
    assert measured['shape_styles']['p3']['fill'] == measured['shape_styles']['p1']['fill']
    # 2. Zero sh_pad_va_dd_* circle_badge synthesized over dropdown!
    assert not any(s.id.startswith('sh_pad_va_dd_') for s in measured['blueprint'].shapes)
    # 3. Tall 44px wrapped text inside 110px card scales down > 1.5pt so it fits vertically
    t_long = next(t for t in measured['text_nodes'] if t['id'] == 't_long')
    assert t_long['font']['size_pt'] < 26.0


def test_v8_gradient_multicolor_guard_and_stage4_before_stage3_preservation(tmp_path: Path):
    """(v8-Stage2/3/4) Dark-on-dark gradient stop-1 highlight run is rejected; Stage 3 never erases failed/unconfirmed assets."""
    from product.native_synthesis.clean_canvas import build_clean_background
    from product.native_synthesis.style_measure import _detect_multicolor_runs

    # 1. Horizontal blue gradient pill (#2485E8 left -> #0155B0 right) with crisp pure-white text everywhere
    gw, gh = 320, 48
    grad_img = np.zeros((gh, gw, 3), dtype=np.uint8)
    for x_i in range(gw):
        t = x_i / float(gw - 1)
        grad_img[:, x_i] = (
            int(round(36 * (1 - t) + 1 * t)),
            int(round(133 * (1 - t) + 85 * t)),
            int(round(232 * (1 - t) + 176 * t)),
        )
    grad_img[14:34, 24:296] = (255, 255, 255)
    tn_g = {'text': '核心能力与大模型底座引擎', 'bbox': [24.0, 14.0, 272.0, 20.0], 'color': 'FFFFFF', 'bold': True}
    runs = _detect_multicolor_runs(grad_img, tn_g, {'fill': '2485E8', 'fill_gradient': {'stops': [{'offset': 0, 'color': '2485E8'}, {'offset': 100000, 'color': '0155B0'}]}})
    if runs is not None:
        assert all(r['color'] == 'FFFFFF' for r in runs)

    # 2. Stage 3 clean_canvas must NOT erase an asset missing from `confirmed_asset_ids`
    bg_src = np.full((200, 300, 3), (242, 248, 255), dtype=np.uint8)
    # Gradient mountain band so scenery_cleanplate runs
    bg_src[110:200, :] = (180, 210, 240)
    # Put distinct red star/icon pixels at [80..120, 80..120]
    bg_src[80:120, 80:120] = (220, 40, 40)
    bp_c = NativeSlideBlueprint(
        background=BackgroundSpec(mode='scenery_cleanplate', primary_color='F2F8FF', scenery_keep_bboxes=[[0.0, 110.0, 300.0, 90.0]]),
        visual_assets=[VisualAssetSpec(id='unextracted_ic', asset_kind='icon', bbox=[80.0, 80.0, 40.0, 40.0])],
    )
    res_bg = build_clean_background(
        bg_src, bp_c, {}, [], tmp_path, confirmed_asset_ids=set(),
    )
    out_bg = np.asarray(Image.open(tmp_path / res_bg['asset_path']).convert('RGB'))
    # Unconfirmed asset pixels stay preserved in bg-clean.png!
    assert float(np.abs(out_bg[85:115, 85:115].astype(np.float32) - np.array([220.0, 40.0, 40.0])).mean()) < 2.0


def test_v8_scorecard_occlusion_short_recall_and_live_asset_monotonicity(tmp_path: Path):
    """(v8-Gates) Scorecard flags occluded text & truncated 4-char text; Phase 5C rejects live-asset deletion and stops false polarity rollback on slanted pills."""
    from product.materialize import digest
    from product.native_synthesis.contracts import AssetBundle, CropRefinementPatch, TextPatch
    from product.native_synthesis.regional_gate import verify_and_merge_patch_groups
    from product.scorecard import score_page

    w, h = 640, 360
    src = np.full((h, w, 3), (242, 248, 255), dtype=np.uint8)
    im = Image.fromarray(src)
    dr = ImageDraw.Draw(im)
    # Slanted dark-blue pill [60..240, 40..84] -> white exterior corners inside text rect!
    dr.polygon([(76, 40), (240, 40), (224, 84), (60, 84)], fill=(20, 98, 200))
    src_rgb = np.asarray(im)
    src_p = tmp_path / 'src_v8.png'
    im.save(src_p)

    # Check scorecard occluded_text_count + short_text_exact_recall
    bp_occ = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        shapes=[
            NativeShapeSpec(id='upper_pad', role='circle_badge', geometry='ellipse', bbox=[100.0, 120.0, 114.0, 114.0], fill_color='FFFFFF'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_hidden', explicit_text='家庭游', bbox=[110.0, 150.0, 90.0, 34.0]),
            TextBlockSpec(id='t_chop', explicit_text='旅运营', bbox=[300.0, 150.0, 120.0, 34.0]),
        ],
    )
    m_occ = {
        'blueprint': bp_occ,
        'shape_styles': {'upper_pad': {'fill': 'FFFFFF', 'fill_opacity': 1.0}},
        'text_nodes': [
            {
                'id': 't_hidden', 'bbox': [110.0, 150.0, 90.0, 34.0], 'text': '家庭游',
                'font': {'latin': 'Arial', 'ea': 'Microsoft YaHei', 'size_pt': 16.0},
                'bold': False, 'color': '1F2937', 'align': 'left', 'wrap': False,
            },
            {
                'id': 't_chop', 'bbox': [300.0, 150.0, 120.0, 34.0], 'text': '旅运营',
                'font': {'latin': 'Arial', 'ea': 'Microsoft YaHei', 'size_pt': 16.0},
                'bold': False, 'color': '1F2937', 'align': 'left', 'wrap': False,
            },
        ],
        'parent_of': {}, 'host_of': {},
    }
    ir_occ, ir_occ_p = synthesize_slide_ir(
        source_path=src_p, source_sha256=digest(src_p), image_size=(w, h), target_size=(w, h),
        measured=m_occ, bg_result={'mode': 'solid', 'color': 'F2F8FF'}, extracted_assets=[], out_dir=tmp_path / 'occ',
    )
    # Force upper_pad z > t_hidden z to simulate occlusion
    for n in ir_occ['nodes']:
        if n['id'] == 't_hidden':
            n['z'] = 1
        elif n['id'] == 'upper_pad':
            n['z'] = 5
    ir_occ_p.write_text(json.dumps(ir_occ, ensure_ascii=False), encoding='utf-8')
    comp_occ = compile_slide_irs([ir_occ_p], tmp_path / 'occ_comp')
    sc_occ = score_page(src_p, comp_occ['pptx'], ocr={'lines': [{'id': 'o1', 'text': '文旅运营', 'bbox': [300.0, 150.0, 120.0, 34.0], 'score': 0.99}]})
    assert sc_occ['exploded_view']['occluded_text_count'] >= 1
    assert sc_occ['text']['short_text_exact_recall'] == 0.0

    # Check Phase 5C rejects live asset drop even when MAE drops
    bp_m = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F2F8FF'),
        visual_assets=[VisualAssetSpec(id='live_ic', asset_kind='icon', bbox=[400.0, 100.0, 48.0, 48.0])],
    )
    m1_l = {'blueprint': bp_m, 'shape_styles': {}, 'text_nodes': [], 'parent_of': {}, 'host_of': {}, 'source_bboxes': {}}
    m2_l = {'blueprint': bp_m.model_copy(deep=True), 'shape_styles': {}, 'text_nodes': [], 'parent_of': {}, 'host_of': {}, 'source_bboxes': {}}
    p1_l = {'measured': m1_l, 'asset_bundle': AssetBundle(assets=[{'id': 'live_ic', 'asset_kind': 'icon', 'bbox': [400.0, 100.0, 48.0, 48.0], 'path': 'a.png', 'sha256': 'x'}]), 'bg_result': {}, 'work_dir': tmp_path}
    p2_l = {'measured': m2_l, 'asset_bundle': AssetBundle(assets=[]), 'bg_result': {}, 'work_dir': tmp_path}
    r1_l = src_rgb.copy()
    r2_l = src_rgb.copy()
    r1_l[100:148, 400:448] = (20, 20, 20)
    ver_l = verify_and_merge_patch_groups(
        src_rgb, r1_l, r2_l, p1_l, p2_l,
        patch_groups=[{'group_id': 'pg-1', 'window': (390, 90, 460, 160), 'bbox': [390.0, 90.0, 70.0, 70.0], 'object_ids': ['live_ic']}],
    )
    assert ver_l['rejected_groups'] and any('dropped_live_asset' in r for r in ver_l['rejected_groups'][0]['reject_reasons'])


def test_v9_horizontal_bar_clearance_and_trim_guard(tmp_path: Path):
    """(v9-Step1) Horizontal bars never trim left X to slivers in Stage 1 or Pass 2 `crop_review`."""
    from product.native_synthesis.blueprint import _trim_text_bbox_against_obstacles
    from product.native_synthesis.crop_review import run_deterministic_auto_repairs
    from product.native_synthesis.contracts import AssetBundle, FailingRegion

    # Horizontal bar [150, 700, 200, 6] must not clip text [150, 710, 220, 28]; narrow right sliver trim rejected
    trimmed = _trim_text_bbox_against_obstacles([150.0, 710.0, 220.0, 28.0], [], [[150.0, 700.0, 200.0, 6.0], [340.0, 710.0, 4.0, 28.0]], 1920, 1080)
    assert trimmed[0] == 150.0 and trimmed[2] == 220.0

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F8FAFF'),
        shapes=[
            NativeShapeSpec(id='s_ul', role='accent_bar', geometry='roundRect', bbox=[880.0, 700.0, 200.0, 7.0], fill_color='1D4ED8'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_sub', explicit_text='权益服务', bbox=[880.0, 703.0, 110.0, 28.0]),
        ],
    )
    measured = {
        'blueprint': bp,
        'parent_of': {},
        'host_of': {},
        'shape_styles': {'s_ul': {'fill': '1D4ED8', 'fill_opacity': 1.0}},
        'text_nodes': [{'id': 't_sub', 'bbox': [880.0, 702.0, 110.0, 28.0], 'text': '权益服务', 'font': {'latin': 'Arial', 'ea': 'Microsoft YaHei', 'size_pt': 14.0}, 'color': '1F2937'}],
        'asset_bundle': AssetBundle(),
    }
    reg = FailingRegion(region_id='r-1', bbox=[870.0, 695.0, 220.0, 45.0], triggers=['text_bar_overlap'], object_ids=['s_ul', 't_sub'])
    patch, info = run_deterministic_auto_repairs(np.full((1080, 1920, 3), 245, dtype=np.uint8), measured, [reg], None)
    assert not info['remaining_regions']
    tp = next(p for p in patch.text_patches if p.id == 't_sub')
    assert tp.bbox[0] == 880.0 and tp.bbox[2] == 110.0 and tp.bbox[1] >= 709.0


def test_v9_nested_subcontainer_left_peers_banner_collapse_and_divider_split():
    """(v9-Step2) Nested subcontainer parenting, non-shoving left_peers, banner collapse, and inline pipe split."""
    w, h = 1920, 1080
    src = np.full((h, w, 3), [245, 249, 255], dtype=np.uint8)
    src[318:432, 604:1011] = [219, 235, 253]
    src[939:1007, 483:1499] = [24, 112, 220]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F5F9FF'),
        shapes=[
            NativeShapeSpec(id='s_row1_card', role='card', geometry='roundRect', bbox=[604.0, 318.0, 1250.0, 114.0]),
            NativeShapeSpec(id='s_row1_arrow', role='arrow_tag', geometry='homePlate', bbox=[604.0, 318.0, 407.0, 114.0], parent_id='s_row1_card'),
            NativeShapeSpec(id='s_ban', role='banner', geometry='roundRect', bbox=[483.0, 939.0, 1016.0, 68.0]),
            NativeShapeSpec(id='s_ban_in', role='subcard', geometry='roundRect', bbox=[579.0, 948.0, 845.0, 47.0], parent_id='s_ban'),
            NativeShapeSpec(id='s_div_mid', role='divider_line', geometry='line', bbox=[885.5, 600.0, 2.0, 32.0]),
        ],
        visual_assets=[
            VisualAssetSpec(id='a_ban_ic', asset_kind='icon', bbox=[577.0, 947.0, 54.0, 52.0], parent_id='s_ban_in'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_row1_title', explicit_text='游客需求升级', bbox=[740.0, 355.0, 200.0, 36.0], parent_id='s_row1_card', role='card_title'),
            TextBlockSpec(id='t_ban', explicit_text='让AI文旅服务升级', bbox=[650.0, 954.0, 400.0, 36.0], parent_id='s_ban_in', align='center'),
            TextBlockSpec(id='t_stage_mid', explicit_text='游中 | 身在徐州，全程陪伴', bbox=[800.0, 596.0, 430.0, 39.0]),
        ],
    )
    san = sanitize_blueprint(bp, [], (w, h), src_rgb=src)
    assert not any(s.id == 's_ban_in' for s in san.shapes)
    assert not any(t.id == 't_stage_mid' for t in san.text_blocks)
    assert any((t.explicit_text or '') == '游中' for t in san.text_blocks)
    assert any((t.explicit_text or '') == '身在徐州，全程陪伴' for t in san.text_blocks)

    m = refine_and_measure(src, san, [], font_manifest(['游客需求升级', '让AI文旅服务升级', '游中', '身在徐州，全程陪伴']))
    assert m['parent_of']['t_row1_title'] == 's_row1_arrow'
    tns = {t['id']: t for t in m['text_nodes']}
    assert tns['t_row1_title']['bbox'][0] < 960.0
    assert tns['t_ban']['bbox'][0] >= 631.0  # Clears `a_ban_ic` (577+54=631)


def test_v9_protected_ui_header_pill_and_bullet_dot_dedup():
    """(v9-Step3&4) Protected `header_pill` over `embedded_ui` retains text; tiny bullet icons dedup against `<a:buChar>`."""
    w, h = 1280, 720
    src = np.full((h, w, 3), [244, 248, 255], dtype=np.uint8)
    src[220:260, 100:340] = [1, 151, 168]
    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F4F8FF'),
        shapes=[
            NativeShapeSpec(id='hp_ui', role='header_pill', geometry='roundRect', bbox=[100.0, 220.0, 240.0, 40.0], fill_color='0197A8'),
        ],
        visual_assets=[
            VisualAssetSpec(id='ui_1', asset_kind='embedded_ui', bbox=[80.0, 215.0, 500.0, 450.0]),
            VisualAssetSpec(id='a_dot_1', asset_kind='icon', bbox=[706.0, 320.0, 18.0, 18.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='t_hp', ocr_ids=['o_hp'], explicit_text='监督重点', bbox=[130.0, 224.0, 140.0, 32.0], parent_id='hp_ui', role='pill_label'),
            TextBlockSpec(id='t_bul', explicit_text='• 第一条痛点\n• 第二条痛点', bbox=[735.0, 314.0, 320.0, 72.0], is_bullet_list=True, role='bullet_list'),
        ],
    )
    ocr = [{'id': 'o_hp', 'text': '监督重点', 'bbox': [130, 224, 140, 32], 'score': 0.99}]
    san = sanitize_blueprint(bp, ocr, (w, h), src_rgb=src)
    assert any(t.id == 't_hp' and t.explicit_text == '监督重点' for t in san.text_blocks)
    m = refine_and_measure(src, san, ocr, font_manifest(['监督重点', '第一条痛点', '第二条痛点']))
    assert not any(a.id == 'a_dot_1' for a in m['blueprint'].visual_assets)


def test_v9_multiline_intro_anticollision_and_top_021_split():
    """(v9-Step5) Top wrapped subtitle shrinks away from lower pill; tight top `021` bar splits to `02`."""
    from product.native_synthesis.cv_anchors import clean_ocr_lines

    w, h = 1920, 1080
    src = np.full((h, w, 3), [244, 248, 255], dtype=np.uint8)
    # Tight '02 |' drawn at top-left [60..114, 24..64] with 1px gap before bar
    src[24:64, 62:76] = [8, 40, 104]
    src[24:64, 82:96] = [8, 40, 104]
    src[24:64, 98:102] = [8, 40, 104]
    rows, splits, _ = clean_ocr_lines(src, [{'id': 'o_num', 'text': '021', 'bbox': [60, 24, 44, 42], 'score': 0.96}])
    assert rows[0].text == '02' and any(sp.source_kind == 'ocr_split_bar' for sp in splits)

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F4F8FF'),
        shapes=[
            NativeShapeSpec(id='hp_below', role='header_pill', geometry='roundRect', bbox=[785.0, 200.0, 453.0, 56.0], fill_color='1D4ED8'),
        ],
        text_blocks=[
            TextBlockSpec(
                id='t_intro',
                explicit_text='依托现有形象为其赋予知识语言交互服务与运营能力，\n打造全域智能服务入口让游客在一个入口即可获得全流程咨询规划预订与导览等全方位服务，\n持续提升运营转化水平。',
                bbox=[775.0, 89.0, 1040.0, 102.0],
                role='subtitle',
            ),
        ],
    )
    m = refine_and_measure(src, bp, [], font_manifest(['依托现有形象']))
    tn_intro = next(t for t in m['text_nodes'] if t['id'] == 't_intro')
    assert tn_intro['bbox'][1] + tn_intro['bbox'][3] <= 196.0
    assert tn_intro['font']['size_pt'] < 20.5


def test_v10_clean_canvas_inter_card_gap_and_lama_bright_guard(tmp_path):
    """(v10-Fix1) Multi-row card holes & bright backdrop bands resist Big-LaMa dark-grey smudge hallucinations."""
    from product.native_synthesis.clean_canvas import build_clean_background

    w, h = 1280, 720
    src = np.full((h, w, 3), [246, 250, 254], dtype=np.uint8)
    src[620:720, :, :] = [70, 120, 185]  # Bottom scenic footer creating global top/bottom difference
    # Two rows of cards separated by 36px clean white gap at y=360..396
    src[140:360, 80:600] = [228, 238, 250]
    src[140:360, 640:1200] = [228, 238, 250]
    src[396:590, 80:1200] = [228, 238, 250]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='scenery_cleanplate', primary_color='F6FAFE'),
        shapes=[
            NativeShapeSpec(id='c1', role='card', geometry='roundRect', bbox=[80.0, 140.0, 520.0, 220.0], fill_color='E4EEFA'),
            NativeShapeSpec(id='c2', role='card', geometry='roundRect', bbox=[640.0, 140.0, 560.0, 220.0], fill_color='E4EEFA'),
            NativeShapeSpec(id='c3', role='card', geometry='roundRect', bbox=[80.0, 396.0, 1120.0, 194.0], fill_color='E4EEFA'),
        ],
    )

    def _bad_grey_lama(work: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = work.copy()
        out[mask] = [155, 160, 168]
        return out

    res = build_clean_background(src, bp, {}, [], tmp_path, lama_client=_bad_grey_lama)
    with Image.open(tmp_path / res['asset_path']) as im:
        bg = np.asarray(im.convert('RGB'))
    # Gap between rows MUST stay clean bright backdrop (>= 240), never grey LaMa smudge (~155)
    assert float(bg[368:388, 120:1100].mean()) >= 240.0


def test_v10_dropdown_ov_y_guard_and_embedded_ui_rescue_purity():
    """(v10-Fix2&3) Dropdown alignment requires vertical overlap + clears left search icon;
    textured charts / sibling phone mockups are NOT rescued into empty `sh_rescued_*` shapes."""
    w, h = 1280, 720
    src = np.full((h, w, 3), [245, 249, 254], dtype=np.uint8)
    # Left panel with search box [200, 180, 500, 44] + search icon [212, 190, 24, 24] + hero title BELOW [340, 260, 220, 32]
    src[170:420, 180:720] = [255, 255, 255]
    src[190:214, 212:236] = [40, 100, 200]
    src[260:292, 340:560] = [24, 60, 130]
    # Textured financial chart at [820, 180, 340, 180] with dark navy & red bars (high non-ink plane residual)
    src[180:360, 820:1160] = [10, 32, 82]
    src[220:320, 860:920] = [220, 50, 60]
    src[200:310, 960:1030] = [40, 200, 220]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F5F9FE'),
        shapes=[
            NativeShapeSpec(id='s_panel', role='card', geometry='roundRect', bbox=[180.0, 170.0, 540.0, 250.0], fill_color='FFFFFF'),
            NativeShapeSpec(id='s_search', role='dropdown_box', geometry='roundRect', bbox=[200.0, 180.0, 500.0, 44.0], parent_id='s_panel', fill_color='FFFFFF'),
        ],
        visual_assets=[
            VisualAssetSpec(id='a_search', asset_kind='icon', bbox=[212.0, 190.0, 24.0, 24.0], parent_id='s_search'),
            VisualAssetSpec(id='a_chart', asset_kind='embedded_ui', bbox=[820.0, 180.0, 340.0, 180.0]),
        ],
        text_blocks=[
            TextBlockSpec(id='t_ph', explicit_text='请输入问题...', bbox=[248.0, 191.0, 180.0, 24.0], parent_id='s_search'),
            TextBlockSpec(id='t_hero', explicit_text='让AI成为得力助手', bbox=[340.0, 260.0, 220.0, 32.0], parent_id='s_panel', align='center'),
        ],
    )
    ocr = [{'id': 'o_ch1', 'text': '200', 'bbox': [830, 210, 28, 18], 'score': 0.95}]
    san = sanitize_blueprint(bp, ocr, (w, h), src_rgb=src)
    assert any(a.id == 'a_chart' and a.asset_kind == 'embedded_ui' for a in san.visual_assets)
    assert not any(s.id.startswith('sh_rescued_') for s in san.shapes)

    m = refine_and_measure(src, san, ocr, font_manifest(['请输入问题...', '让AI成为得力助手']))
    tns = {t['id']: t for t in m['text_nodes']}
    assert tns['t_hero']['bbox'][2] >= 180.0
    assert tns['t_hero']['bbox'][1] >= 245.0
    assert tns['t_ph']['bbox'][0] >= 240.0  # Clears left search icon [212..236]


def test_v10_twozone_card_header_chart_excl_and_thin_accent_bar():
    """(v10-Fix4&6) Two-zone header+white-body card avoids teal gradient bleed; chart card excludes bars;
    horizontal `accent_bar` row stays thin (`<14px`, not clamped to 14px)."""
    w, h = 1280, 720
    src = np.full((h, w, 3), [248, 251, 255], dtype=np.uint8)
    # Two-zone card [80..400, 120..520]: top 56px teal header + crisp #F5FBFE body
    src[120:176, 80:400] = [10, 130, 190]
    src[136:162, 160:320] = [255, 255, 255]  # white title stroke contrast
    src[176:520, 80:400] = [245, 251, 254]
    # Chart card [480..1080, 420..640] white with bright orange bar [560..960, 440..476]
    src[420:640, 480:1080] = [255, 255, 255]
    src[440:476, 560:960] = [247, 181, 43]
    # Thin horizontal underline bars row [120, 620, 46, 4] and [260, 620, 46, 4]
    src[620:624, 120:166] = [40, 95, 195]
    src[620:624, 260:306] = [40, 95, 195]

    bp = NativeSlideBlueprint(
        background=BackgroundSpec(mode='solid', primary_color='F8FBFF'),
        shapes=[
            NativeShapeSpec(id='s_col', role='card', geometry='roundRect', bbox=[80.0, 120.0, 320.0, 400.0]),
            NativeShapeSpec(id='s_hdr', role='header_pill', geometry='roundRect', bbox=[150.0, 132.0, 180.0, 34.0], parent_id='s_col', fill_mode='linear_gradient'),
            NativeShapeSpec(id='s_chart', role='card', geometry='roundRect', bbox=[480.0, 420.0, 600.0, 220.0]),
            NativeShapeSpec(id='s_bar1', role='accent_bar', geometry='roundRect', bbox=[560.0, 440.0, 400.0, 36.0], parent_id='s_chart'),
            NativeShapeSpec(id='s_ul1', role='accent_bar', geometry='rect', bbox=[120.0, 620.0, 46.0, 4.0], grid_group='uls'),
            NativeShapeSpec(id='s_ul2', role='accent_bar', geometry='rect', bbox=[260.0, 620.0, 46.0, 4.0], grid_group='uls'),
        ],
        text_blocks=[
            TextBlockSpec(id='t_hdr', explicit_text='工程建设领域', bbox=[160.0, 134.0, 160.0, 30.0], parent_id='s_hdr', role='card_title'),
        ],
    )
    m = refine_and_measure(src, bp, [], font_manifest(['工程建设领域']))
    sh_map = {s.id: s for s in m['blueprint'].shapes}
    assert sh_map['s_hdr'].bbox[2] >= 310.0
    assert sh_map['s_ul1'].bbox[3] <= 6.0 and sh_map['s_ul2'].bbox[3] <= 6.0
    st = m['shape_styles']
    # Body fill of s_col must stay pale white/ice-blue (not flooded with teal), and chart card must stay neutral white
    from product.native_synthesis.cv_anchors import hex_to_rgb
    assert min(hex_to_rgb(st['s_col']['fill'])) >= 230
    assert min(hex_to_rgb(st['s_chart']['fill'])) >= 245
    assert min(hex_to_rgb(next(t['color'] for t in m['text_nodes'] if t['id'] == 't_hdr'))) >= 240



