import json
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import httpx
import pytest
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.native_synthesis import svg_vectorizer as v
from product.recovery import unlimited_svg_adapter as adapter
from product.native_synthesis.compiler_bridge import compile_slide_irs, attach_svg_blips_to_pptx

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><defs><linearGradient id="g"><stop stop-color="red"/></linearGradient></defs><g id="background"><rect width="100" height="100" fill="white"/></g><g id="badge"><rect x="10" y="10" width="80" height="80" fill="red"/></g><g id="stacked-layers"><rect x="12" y="12" width="10" height="10" fill="url(#g)"/></g><g id="lettering"><path d="M40 40h10v10H40z"/></g></svg>'


def test_clean():
    root=ET.fromstring(v.clean_and_deletter_svg(SVG,[[38,38,15,15]], source_crop=np.full((100,100,3),255,np.uint8)))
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
    assert len(result)==4 and calls==[{'trim_padding':False, 'max_new_tokens':3072}] * 2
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
        for name in ('ppt/slides/_rels/slide1.xml.rels', '[Content_Types].xml'):
            assert b'ns0:' not in archive.read(name)
            assert b'xmlns="http://schemas.openxmlformats.org/package/2006/' in archive.read(name)
        rels = ET.fromstring(archive.read('ppt/slides/_rels/slide1.xml.rels'))
        svg_rels = {item.get('Id'): item.get('Target') for item in rels if item.get('Id').startswith('rIdSvg')}
        slide = ET.fromstring(archive.read('ppt/slides/slide1.xml'))
        for blip in slide.findall('.//{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip'):
            target = svg_rels[blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')]
            assert 'ppt/' + target.removeprefix('../') in archive.namelist()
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
    import importlib
    importlib.reload(svg_vectorizer)
    assert svg_vectorizer._require_fitz() is None
    assert svg_vectorizer.try_vectorize_assets(None, [{'id': 'icon'}], [], tmp_path) == {}


@pytest.mark.parametrize('failure', ['none', 'exception', 'missing', 'invalid'])
def test_sprite_single_fallback(tmp_path, monkeypatch, failure):
    source = np.full((100,200,3), 255, np.uint8)
    source[10:90,10:90] = [255,0,0]
    source[10:90,110:190] = [255,0,0]
    candidates = [dict(id=str(i), bbox=[i*100,0,100,100], kind='icon') for i in range(2)]
    icon = '<svg width="100" height="100"><rect x="10" y="10" width="80" height="80" fill="red"/></svg>'
    calls = []
    def generate(self, image, **kwargs):
        calls.append(kwargs)
        return icon if kwargs['trim_padding'] else (None if failure == 'none' else '<svg width="2048" height="2048"/>')
    def split(svg, cells):
        if failure == 'exception':
            raise RuntimeError('bad split')
        return {'0': icon} if failure == 'missing' else {'0': '<svg width="0" height="0"/>', '1': '<svg width="100" height="100"/>'}
    monkeypatch.setattr(v.UnlimitedSvgClient, 'generate_svg', generate)
    monkeypatch.setattr(v, 'split_sprite_svg', split)
    result = v.try_vectorize_assets(source, candidates, [], tmp_path, service_url='http://mock')
    assert set(result) == {'0', '1'}
    assert sum(call['trim_padding'] for call in calls) == (1 if failure == 'missing' else 2)
    assert all(call['max_new_tokens'] == 3072 for call in calls)


def test_units_transforms_text_and_badge():
    assert v._view(ET.fromstring('<svg width="20px" height="30pt"/>')) == [0,0,20,30]
    assert v._view(ET.fromstring('<svg width="100%" height="50%"/>')) == [0,0,100,50]
    with pytest.raises(ValueError):
        v.rasterize_svg('<svg width="0" height="0"/>', 10, 10)
    group = ET.fromstring('<g transform="translate(100 50)"><g transform="scale(2)"><text x="1" y="10" font-size="5">AB</text></g></g>')
    assert v._bounds(group,{}) == (102,60,122,70)
    assert v._bounds(ET.fromstring('<tspan x="1" y="10" font-size="5">A</tspan>'),{}) == (1,5,6,10)
    svg = '<svg width="2048" height="2048"><g transform="translate(1000 0)"><g transform="matrix(1 0 0 1 10 0)"><rect x="0" y="100" width="30" height="30"/></g></g></svg>'
    cells = [dict(candidate=dict(id='right',bbox=[0,0,100,100]),viewbox=[990,90,100,100]), dict(candidate=dict(id='left',bbox=[0,0,100,100]),viewbox=[0,90,100,100])]
    split = v.split_sprite_svg(svg,cells)
    assert len(ET.fromstring(split['right']).findall('.//rect')) == 1
    assert len(ET.fromstring(split['left']).findall('.//rect')) == 0
    badge = '<svg width="100" height="100"><rect width="100" height="100" rx="8" fill="red"/></svg>'
    assert ET.fromstring(v.clean_and_deletter_svg(badge, source_crop=np.full((100,100,3),255,np.uint8))).find('rect') is not None
    flat = badge.replace(' rx="8"','').replace('red','white')
    assert ET.fromstring(v.clean_and_deletter_svg(flat, source_crop=np.full((100,100,3),255,np.uint8))).find('rect') is None
    assert ET.fromstring(v.clean_and_deletter_svg(flat)).find('rect') is not None


@pytest.mark.parametrize('status, cooldown', [(429,20),(503,20),(422,300),('timeout',20)])
def test_failure_ttl(tmp_path, monkeypatch, status, cooldown):
    adapter._FAILED_KEYS.clear()
    clock = [100.0]
    monkeypatch.setattr(adapter.time, 'monotonic', lambda: clock[0])
    calls = []
    real = httpx.Client
    def handle(request):
        calls.append(request)
        if len(calls) > 1:
            return httpx.Response(200, json={'svg':SVG})
        if status == 'timeout':
            raise httpx.ReadTimeout('timeout')
        return httpx.Response(status)
    monkeypatch.setattr(adapter.httpx,'Client',lambda **kw:real(transport=httpx.MockTransport(handle),**kw))
    client = adapter.UnlimitedSvgClient('http://mock',tmp_path)
    image = Image.new('RGB',(10,10))
    assert client.generate_svg(image) is None
    assert client.generate_svg(image) is None
    assert len(calls) == 1
    clock[0] += cooldown + 1
    assert client.generate_svg(image) == SVG
    assert len(calls) == 2


def test_token_cache_and_legacy(tmp_path,monkeypatch):
    import hashlib
    import io
    image = Image.new('RGB',(15,15))
    buffer = io.BytesIO(); image.save(buffer,format='PNG')
    key = hashlib.sha256(buffer.getvalue()).hexdigest() + '_0.00_1'
    (tmp_path / (key + '.svg')).write_text(SVG)
    calls = []
    real = httpx.Client
    def handle(request):
        calls.append(json.loads(request.content)); return httpx.Response(200,json={'svg':SVG})
    monkeypatch.setattr(adapter.httpx,'Client',lambda **kw:real(transport=httpx.MockTransport(handle),**kw))
    client = adapter.UnlimitedSvgClient('http://mock',tmp_path)
    assert client.generate_svg(image) == SVG and not calls
    assert client.generate_svg(image,max_new_tokens=1024) == SVG
    assert calls[0]['max_new_tokens'] == 1024
    assert (tmp_path / (key + '_1024.svg')).exists()
    client.generate_svg(Image.new('RGB',(16,16)),max_new_tokens=4000)
    assert calls[-1]['max_new_tokens'] == 3072

