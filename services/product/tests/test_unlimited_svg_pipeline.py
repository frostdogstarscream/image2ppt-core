import json
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import httpx
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.native_synthesis import svg_vectorizer as v
from product.recovery import unlimited_svg_adapter as adapter
from product.native_synthesis.compiler_bridge import compile_slide_irs, attach_svg_blips_to_pptx

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><defs><linearGradient id="g"><stop stop-color="red"/></linearGradient></defs><g id="background"><rect width="100" height="100" fill="white"/></g><g id="badge"><rect x="10" y="10" width="80" height="80" fill="red"/></g><g id="stacked-layers"><rect x="12" y="12" width="10" height="10" fill="url(#g)"/></g><g id="lettering"><path d="M40 40h10v10H40z"/></g></svg>'


def test_clean():
    root=ET.fromstring(v.clean_and_deletter_svg(SVG,[[38,38,15,15]]))
    ids={e.get('id') for e in root.iter()}
    assert 'background' not in ids and 'lettering' not in ids
    assert {'badge','stacked-layers','g'} <= ids
    assert ET.tostring(root.find('{*}defs')) == ET.tostring(ET.fromstring(SVG).find('{*}defs'))


def test_http_cache(tmp_path,monkeypatch):
    calls=[]; real=httpx.Client
    def handler(request):
        calls.append(request); return httpx.Response(200,json={'svg':SVG})
    monkeypatch.setattr(adapter.httpx,'Client',lambda **kw:real(transport=httpx.MockTransport(handler),**kw))
    client=adapter.UnlimitedSvgClient('http://mock',tmp_path)
    assert client.generate_svg(Image.new('RGB',(20,20))) == SVG
    assert client.generate_svg(Image.new('RGB',(20,20))) == SVG
    assert len(calls)==1


def test_batch_and_gate(tmp_path,monkeypatch):
    source=np.full((100,400,3),255,np.uint8)
    candidates=[dict(id=f'icon{i}',bbox=[i*100,0,100,100],kind='icon') for i in range(4)]
    for i in range(4): source[10:90,i*100+10:i*100+90]=[255,0,0]
    calls=[]
    def generate(self,image,**kw):
        calls.append(kw)
        _,cells=v.pack_sprite_sheet(source,candidates)[0]
        shapes=''.join(f'<rect x="{c["viewbox"][0]+20}" y="{c["viewbox"][1]+20}" width="160" height="160" fill="red"/>' for c in cells)
        return '<svg xmlns="http://www.w3.org/2000/svg" width="2048" height="2048" viewBox="0 0 2048 2048"><rect width="2048" height="2048" fill="white"/>'+shapes+'</svg>'
    monkeypatch.setattr(v.UnlimitedSvgClient,'generate_svg',generate)
    result=v.try_vectorize_assets(source,candidates,[],tmp_path,service_url='http://mock')
    assert len(result)==4 and calls==[{'trim_padding':False}]
    assert all(r['rgba'].shape==(100,100,4) and r['rgba'][0,0,3]==0 for r in result.values())
    source[:]=[0,0,255]
    assert v.try_vectorize_assets(source,candidates,[],tmp_path,service_url='http://mock')=={}


def test_compile_dual_embed(tmp_path):
    from test_native_worker_phase2 import fixture_ir
    ir_path=fixture_ir(tmp_path/'ir')
    ir=json.loads(ir_path.read_text('utf-8'))
    ir['nodes'].append(dict(ir['nodes'][0],id='photo2',asset_id='photo2',z=2,evidence_ids=['visual2'],bbox=[50,10,30,30]))
    ir['assets'].append(dict(ir['assets'][0],id='photo2'))
    ir['evidence'].append(dict(id='visual2',kind='image',bbox=[50,10,30,30]))
    ir['groups']=[{'id':'vector-group','member_ids':['photo','photo2']}]
    ir_path.write_text(json.dumps(ir),encoding='utf-8')
    ir_path.with_name('photo.svg').write_text(SVG,encoding='utf-8')
    output=compile_slide_irs([ir_path],tmp_path/'compiled')['pptx']
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert any(name.endswith('.svg') for name in archive.namelist())
        assert b'image/svg+xml' in archive.read('[Content_Types].xml')
        assert b'grpSp' in archive.read('ppt/slides/slide1.xml')
        assert b'svgBlip' in archive.read('ppt/slides/slide1.xml')
        assert b'rIdSvg' in archive.read('ppt/slides/_rels/slide1.xml.rels')
    assert attach_svg_blips_to_pptx(output,[ir_path])==0



def test_missing_fitz_retains_png(monkeypatch, tmp_path):
    import builtins
    from product.native_synthesis import svg_vectorizer
    original_import = builtins.__import__
    def unavailable(name, *args, **kwargs):
        if name == 'fitz':
            raise ImportError('not installed')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable)
    assert svg_vectorizer._require_fitz() is None
    assert svg_vectorizer.try_vectorize_assets(None, [{'id': 'icon'}], [], tmp_path) == {}

