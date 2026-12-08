import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.native_synthesis import asset_cutout as cut
from product.native_synthesis.contracts import NativeSlideBlueprint


def test_vector_extraction_and_compilation(tmp_path, monkeypatch):
    from test_unlimited_svg_pipeline import SVG
    from product.native_synthesis import svg_vectorizer as vector
    from product.adapters import unlimited_svg_adapter as adapter
    from product.native_synthesis.compiler_bridge import compile_slide_irs
    from test_native_worker_phase2 import fixture_ir
    import json
    import zipfile
    source=np.full((100,100,3),255,np.uint8)
    source[10:90,10:90]=[255,0,0]
    plan=NativeSlideBlueprint(visual_assets=[dict(id='icon',asset_kind='icon',bbox=[0,0,100,100])],text_blocks=[dict(id='text',bbox=[38,38,15,15],explicit_text='Text')])
    monkeypatch.setattr(vector,'default_unlimited_svg_url',lambda root:'http://mock')
    # One sheet contains a single 2x cell at (64,64).
    sheet=SVG.replace('width="100" height="100" viewBox="0 0 100 100"','width="2048" height="2048" viewBox="0 0 2048 2048"').replace('<defs>','<g transform="translate(64 64) scale(2)"><defs>').replace('</svg>','</g></svg>')
    # Keep the test focused on extraction plumbing; splitting geometry has separate coverage.
    monkeypatch.setattr(adapter.UnlimitedSvgClient,'generate_svg',lambda *a,**k:sheet)
    monkeypatch.setattr(vector,'split_sprite_svg',lambda svg,cells:{'icon':SVG})
    assets,_=cut.extract_visual_assets(source,plan,{}, {}, [],tmp_path/'assets',use_matting=False)
    asset=next(a for a in assets if a['id']=='icon')
    path=tmp_path/'assets'/asset['path']
    assert path.with_suffix('.svg').exists()
    assert 'lettering' not in path.with_suffix('.svg').read_text()
    assert np.array(Image.open(path))[20,20,3]==255
    ir_path=fixture_ir(tmp_path/'ir')
    import shutil
    shutil.copy2(path, ir_path.parent/'vector.png')
    shutil.copy2(path.with_suffix('.svg'), ir_path.parent/'vector.svg')
    ir=json.loads(ir_path.read_text()); ir['assets'][0].update(path='vector.png',sha256=asset['sha256'])
    ir_path.write_text(json.dumps(ir))
    output=compile_slide_irs([ir_path],tmp_path/'compiled')['pptx']
    with zipfile.ZipFile(output) as deck:
        assert b'svgBlip' in deck.read('ppt/slides/slide1.xml')


def test_offline_fallback(tmp_path,monkeypatch):
    source=np.full((100,100,3),255,np.uint8); source[25:75,25:75]=[20,80,180]
    plan=NativeSlideBlueprint(visual_assets=[dict(id='icon',asset_kind='icon',bbox=[20,20,60,60])])
    monkeypatch.setattr(cut.svg_vectorizer,'try_vectorize_assets',lambda *a,**k:{})
    first,_=cut.extract_visual_assets(source,plan,{}, {}, [],tmp_path/'first',use_matting=False)
    def unavailable(*args,**kwargs): raise ConnectionError('offline')
    monkeypatch.setattr(cut.svg_vectorizer,'try_vectorize_assets',unavailable)
    second,_=cut.extract_visual_assets(source,plan,{}, {}, [],tmp_path/'second',use_matting=False)
    assert first==second


def test_hollow_ring_preserves_shield_and_native_text(tmp_path,monkeypatch):
    from product import scorecard
    from test_scorecard import build_pptx, _sp, _pic, _png
    source=np.full((240,240,3),255,np.uint8)
    cv2.ellipse(source,(120,120),(95,95),0,0,180,(255,130,10),20)
    cv2.ellipse(source,(120,120),(95,95),0,180,360,(20,90,200),20)
    cv2.fillPoly(source,[np.array([[105,77],[135,77],[132,98],[120,108],[108,98]])],(20,90,200))
    source[120:130,95:145]=0; source[140:150,95:145]=0
    boxes=[[95,120,50,10],[95,140,50,10]]
    plan=NativeSlideBlueprint(visual_assets=[dict(id='ring',asset_kind='hero_cutout',bbox=[10,10,220,220])],text_blocks=[dict(id=f't{i}',bbox=b,explicit_text='Editable text') for i,b in enumerate(boxes)])
    monkeypatch.setattr(cut.svg_vectorizer,'try_vectorize_assets',lambda *a,**k:{})
    assets,_=cut.extract_visual_assets(source,plan,{}, {}, [],tmp_path,use_matting=False)
    asset=assets[0]; rgba=np.array(Image.open(tmp_path/asset['path']))
    assert asset['is_hollow_ring']
    assert rgba[75,110,3]==255 and tuple(rgba[75,110,:3])==(20,90,200)
    assert rgba[105,110,3]==0
    assert not rgba[110:120,85:135,3].any()
    assert not rgba[130:140,85:135,3].any()
    source_path=tmp_path/'source.png'; Image.fromarray(source).save(source_path)
    deck=tmp_path/'ring.pptx'
    build_pptx(deck,(240,240),[_pic('rRing','ring',10,10,220,220),*[_sp(f't{i}',*b,'Editable text') for i,b in enumerate(boxes)]],{'rRing':_png(rgba)})
    report=scorecard.score_page(source_path,deck,render_path=source_path)
    assert report['exploded_view']['occluded_text_count']==0
