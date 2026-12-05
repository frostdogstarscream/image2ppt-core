import copy
import json
import threading
import time
import contextvars
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from product.native_synthesis import deck_harmonizer as harmonizer, pipeline, svg_vectorizer as svg
from product.native_synthesis.contracts import NativeSlideBlueprint, CVAnchorPack, AssetBundle, CropRefinementPatch


def test_pipeline_overlaps_remote_only_and_is_deterministic(monkeypatch):
    caller = threading.get_ident()
    remote_started = threading.Event()
    next_prepared = threading.Event()
    state = {'gpu': 0, 'remote': 0, 'overlap': False}
    lock = threading.Lock()
    def prepare(idx, source):
        assert threading.get_ident() == caller
        with lock:
            state['gpu'] += 1
            assert state['gpu'] == 1
        if idx == 2 and harmonizer._vlm_concurrency() > 1:
            assert remote_started.wait(3)
            with lock:
                state['overlap'] = state['remote'] > 0
            next_prepared.set()
        with lock:
            state['gpu'] -= 1
        return {'idx': idx, 'source': source}
    def plan(prep):
        with lock:
            state['remote'] += 1
        if prep['idx'] == 1 and harmonizer._vlm_concurrency() > 1:
            remote_started.set()
            assert next_prepared.wait(3)
        time.sleep(.002 * (5-prep['idx']))
        with lock:
            state['remote'] -= 1
        return {'page': prep['source']}, {'raw': prep['idx']}
    monkeypatch.setenv('IMAGE2PPT_VLM_CONCURRENCY', '3')
    concurrent = harmonizer.run_pipelined_perception_and_blueprints(list('abcd'), prepare_page_perception_fn=prepare, extract_blueprint_fn=plan)
    assert state['overlap']
    monkeypatch.setenv('IMAGE2PPT_VLM_CONCURRENCY', '1')
    sequential = harmonizer.run_pipelined_perception_and_blueprints(list('abcd'), prepare_page_perception_fn=prepare, extract_blueprint_fn=plan)
    assert sequential == concurrent


def test_pipeline_exception_joins_workers(monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_VLM_CONCURRENCY', '3')
    def fail(prep):
        if prep == 2:
            raise ValueError('page two')
        return prep, {}
    with pytest.raises(ValueError, match='page two'):
        harmonizer.run_pipelined_perception_and_blueprints(range(10), prepare_page_perception_fn=lambda i,s:i, extract_blueprint_fn=fail)
    assert not any(t.name.startswith('deck-blueprint') for t in threading.enumerate())


@pytest.mark.parametrize('count,workers', [(1,'3'),(3,'1')])
def test_sequential_modes_never_spawn_threads(monkeypatch,count,workers):
    monkeypatch.setenv('IMAGE2PPT_VLM_CONCURRENCY',workers)
    monkeypatch.setattr(harmonizer,'ThreadPoolExecutor',lambda *a,**kw:pytest.fail('sequential mode spawned threads'))
    caller=threading.get_ident()
    def plan(prep):
        assert threading.get_ident()==caller
        return prep,{}
    assert len(harmonizer.run_pipelined_perception_and_blueprints(range(count),
        prepare_page_perception_fn=lambda i,s:i,extract_blueprint_fn=plan))==count


@pytest.mark.parametrize('value,expected', [('bad',3),('0',1),('99',8)])
def test_concurrency_config(monkeypatch,value,expected):
    monkeypatch.setenv('IMAGE2PPT_VLM_CONCURRENCY',value)
    assert harmonizer._vlm_concurrency() == expected


def test_chrome_consensus_preserves_body_anchors_highlight_and_receipt():
    plans=[]
    for idx in range(5):
        plans.append(NativeSlideBlueprint(shapes=[
            dict(id='header',role='section_tag',geometry='roundRect' if idx == 3 else 'parallelogram',
                 bbox=[20,20+idx,200,40],fill_color=['203F80','203F80','203F80','244385','FFCC00'][idx]),
            dict(id='body',role='card',bbox=[20,200,200,100],fill_color='FF0000')],
            visual_assets=[dict(id='brand',asset_kind='icon',bbox=[800,10,100,40])]))
    plans[2].shapes[0].anchor_id='header_anchor'
    packs=[CVAnchorPack(image_size=(1000,600)) for _ in plans]
    packs[2]=CVAnchorPack(image_size=(1000,600),anchors=[dict(id='header_anchor',source_bbox=[20,22,200,40])])
    receipts=[{'blueprint':p.model_dump()} for p in plans]
    originals=copy.deepcopy(receipts)
    result,report=harmonizer.harmonize_deck_blueprints(plans,image_sizes=[(1000,600)]*5,
        anchor_packs=packs,deck_master={'master_logo_bbox':[800,10,100,40]})
    assert result[3].shapes[0].geometry == 'parallelogram'
    assert result[3].shapes[0].fill_color == '203F80'
    assert result[4].shapes[0].fill_color == 'FFCC00'
    assert all(p.shapes[1].model_dump()==plans[i].shapes[1].model_dump() for i,p in enumerate(result))
    assert result[2].shapes[0].bbox == plans[2].shapes[0].bbox
    assert report['harmonized_logos']==5 and report['clusters']==1
    assert receipts==originals and [p.model_dump() for p in plans]==[r['blueprint'] for r in originals]


def test_no_consensus_across_sizes_or_two_pages():
    plan=NativeSlideBlueprint(shapes=[dict(id='h',role='header_pill',bbox=[10,10,200,40])])
    result,report=harmonizer.harmonize_deck_blueprints([plan]*3,image_sizes=[(1000,600),(1200,600),(1400,600)])
    assert report['clusters']==0 and result[0] is not plan
    assert harmonizer.harmonize_deck_blueprints([plan]*2,image_sizes=[(1000,600)]*2)[1]['clusters']==0


def test_gradient_majority_aligns_mild_endpoint_drift():
    plans=[NativeSlideBlueprint(shapes=[dict(id='header',role='header_pill',bbox=[10,10,200,40],
        fill_color='203F80',fill_mode='linear_gradient' if i<4 else 'solid',
        fill_color_end='808080' if i==3 else '707070')]) for i in range(5)]
    result,_=harmonizer.harmonize_deck_blueprints(plans,image_sizes=[(1000,600)]*5)
    assert result[3].shapes[0].fill_color_end=='707070'
    assert result[4].shapes[0].fill_mode=='solid'


@pytest.mark.parametrize('limit,expected', [('4',4),('0',0),('bad',4)])
def test_bounded_svg_retries_prioritize_icons(monkeypatch,tmp_path,limit,expected):
    monkeypatch.setenv('IMAGE2PPT_MAX_SVG_SINGLE_RETRIES',limit)
    monkeypatch.setenv('IMAGE2PPT_SVG_SINGLE_MAX_TOKENS','bad')
    source=np.zeros((40,320,3),np.uint8)
    candidates=[]
    for i in range(8):
        source[:,i*40:(i+1)*40]=i*20
        candidates.append(dict(id=str(i),kind='badge' if i<4 else 'icon',bbox=[i*40,0,40,40]))
    calls=[]
    def generate(self,image,**kwargs):
        calls.append((int(np.asarray(image)[0,0,0]),kwargs))
        return None
    monkeypatch.setattr(svg.UnlimitedSvgClient,'generate_svg',generate)
    svg.try_vectorize_assets(source,candidates,[],tmp_path,service_url='http://mock')
    assert len([c for c in calls if not c[1]['trim_padding']])==4
    singles=[c for c in calls if c[1]['trim_padding']]
    assert len(singles)==expected and all(c[0]>=80 for c in singles)
    assert all(c[1]['max_new_tokens']==3072 for c in singles)


@pytest.mark.parametrize('reject_icon', [False, True])
@pytest.mark.parametrize('pre_support', [False, True])
def test_deck_calibrates_before_gate_and_preserves_rollback(monkeypatch,tmp_path,reject_icon,pre_support):
    source=tmp_path/'source.png'
    Image.new('RGB',(40,30),'white').save(source)
    draft=tmp_path/'draft.png'
    calibrated=tmp_path/'calibrated.png'
    Image.new('RGB',(40,30),'gray').save(draft)
    Image.new('RGB',(40,30),'white').save(calibrated)
    pptx=tmp_path/'fake.pptx'; pptx.write_bytes(b'fixture')
    node=dict(id='text',type='text',bbox=[1,1,20,10],font={'size_pt':20},text='Title')
    page={}
    def reconstruct(src,work_dir,donor_paths,icon_vector_pool,ocr_data,deck_master,job,use_matting):
        work_dir.mkdir(parents=True,exist_ok=True)
        ir={'nodes':[copy.deepcopy(node)],'groups':[]}
        measured={'blueprint':NativeSlideBlueprint(),'text_nodes':[copy.deepcopy(node)],'shape_styles':{},'parent_of':{}}
        page.update(work_dir=work_dir,source_path=source,source_rgb=np.full((30,40,3),255,np.uint8),source_sha256='test',image_size=(40,30),
            measured=measured,ir=ir,ir_path=work_dir/'slideir.json',asset_bundle=AssetBundle(),bg_result={},anchor_pack=None,masks={},fonts_data={},ocr_data={},
            text_free_surface=SimpleNamespace(stack=None,prefixes=None,plate_rgb=np.full((30,40,3),255,np.uint8),settled_mask=np.zeros((30,40),bool)),
            layer_dir=None,lama_client=None,donor_paths=())
        page['pass1_state']=copy.deepcopy({k:page[k] for k in ('ir','measured','asset_bundle','bg_result')})
        page['pass1_state']['extracted_assets']=[]
        page['pass1_state']['ir_path']=work_dir/'pass1'/'slideir.json'
        pipeline.write(page['ir_path'],ir)
        return page
    monkeypatch.setattr(pipeline,'reconstruct_page_native',reconstruct)
    if pre_support:
        def prepare(*a,**kw):
            mask = np.zeros((30, 40), bool)
            mask[4:8, 6:10] = True
            return dict(page_src_path=source,src_rgb=np.full((30,40,3),255,np.uint8),
                ocr_data={},fonts_data={},layer_dir=None,layout_data={},lama_client=None,
                anchor_pack=CVAnchorPack(image_size=(40,30)),masks={'a': mask, 'anchor:a': mask},cache_dir=tmp_path)
        monkeypatch.setattr(pipeline,'_prepare_page_perception',prepare)
        raw = NativeSlideBlueprint().model_dump()
        monkeypatch.setattr(pipeline,'extract_blueprint',lambda *a,**kw:(NativeSlideBlueprint(),{'blueprint':raw}))
        def wrapper(*args,**kwargs):
            masks = kwargs['masks']
            assert masks['a'] is masks['anchor:a']
            assert masks['a'].shape == (30, 40) and masks['a'].sum() == 16
            assert kwargs.pop('pre_blueprint_receipt')['blueprint'] == raw
            assert isinstance(kwargs.pop('pre_blueprint'),NativeSlideBlueprint)
            for key in ('fonts_data','layer_dir','layout_data','lama_client','anchor_pack','masks'):
                kwargs.pop(key)
            return reconstruct(*args,**kwargs)
        monkeypatch.setattr(pipeline,'reconstruct_page_native',wrapper)
    monkeypatch.setattr(pipeline,'_default_ocr_manifest',lambda:None)
    monkeypatch.setattr(pipeline,'extract_deck_master_and_theme',lambda *a,**kw:{'theme':SimpleNamespace(theme_polarity='light')})
    monkeypatch.setattr(pipeline,'compile_slide_irs',lambda *a,**kw:{'pptx':pptx,'previews':[draft]})
    monkeypatch.setattr(pipeline,'_render_deck_with_provenance',lambda *a,**kw:([draft],'office_com'))
    monkeypatch.setattr(pipeline,'_office_text_layouts',lambda *a,**kw:{1:{}})
    calls=[]
    def calibrate(pages,compiled,renders,backend,directory,**kwargs):
        calls.append(kwargs)
        assert len(calls)==1
        pages[0]['ir']=copy.deepcopy(pages[0]['ir'])
        pages[0]['ir']['nodes'][0]['font']['size_pt']=18
        kwargs['report'].update(candidate_renders=1,final_verify_renders=0,office_calibrated_text={1:['text']})
        return compiled,[calibrated],backend,{1:['text']}
    monkeypatch.setattr(pipeline,'_calibrate_office_text',calibrate)
    def gate(src,render,measured,*args,**kwargs):
        assert np.all(render==255)
        assert measured['text_nodes'][0]['font']['size_pt']==18
        return dict(verdict='REVISE' if reject_icon else 'PASS',global_mae=0,failing_regions=['icon'] if reject_icon else [],checks={})
    monkeypatch.setattr(pipeline,'evaluate_regional_gate',gate)
    vlm=[]
    patch=CropRefinementPatch(verdict='REVISE')
    monkeypatch.setattr(pipeline,'run_deterministic_auto_repairs',lambda *a,**kw:(patch,{'remaining_regions':['icon']}))
    monkeypatch.setattr(pipeline,'request_crop_refinement_patches',lambda *a,**kw:(vlm.append(True) or patch,{'status':'READY'}))
    monkeypatch.setattr(pipeline,'merge_crop_patches',lambda *a:patch)
    monkeypatch.setattr(pipeline,'apply_refinement_patch',lambda *a,**kw:(copy.deepcopy(page['measured']),True))
    monkeypatch.setattr(pipeline,'_run_stage4_extract_assets',lambda *a,**kw:([],AssetBundle()))
    monkeypatch.setattr(pipeline,'refresh_clean_background_incremental',lambda *a,**kw:({},{}))
    def synthesize(**kwargs):
        assert kwargs['measured']['text_nodes'][0]['font']['size_pt']==18
        ir=copy.deepcopy(page['ir'])
        ir['nodes'].append(dict(id='bad_icon',type='image',bbox=[0,0,10,10]))
        path=kwargs['out_dir']/kwargs['ir_filename']
        pipeline.write(path,ir)
        return ir,path
    monkeypatch.setattr(pipeline,'_run_stage6_synthesize_ir',synthesize)
    verified=[]
    def verify(*args,**kwargs):
        verified.append(True)
        assert args[3]['ir']['nodes'][0]['font']['size_pt']==18
        return dict(patch_groups=[],accepted_groups=[],rejected_groups=[{}],all_accepted=False,any_accepted=False)
    monkeypatch.setattr(pipeline,'verify_and_merge_patch_groups',verify)
    summary=pipeline.reconstruct_deck_native([source],tmp_path/'out',canonical_16_9=None)
    assert len(vlm)==int(reject_icon)
    assert len(verified)==int(reject_icon)
    assert summary['candidate_renders']==1
    assert json.loads((page['work_dir']/'pass1'/'slideir.json').read_text())['nodes'][0]['font']['size_pt']==18


def test_preblueprint_preserves_raw_source_context(tmp_path,monkeypatch):
    source=tmp_path/'source.png'
    Image.new('RGB',(100,80),'white').save(source)
    raw=NativeSlideBlueprint(visual_assets=[dict(id='ui',asset_kind='embedded_ui',bbox=[10,10,60,50])])
    blueprint=NativeSlideBlueprint()
    receipt={'blueprint':raw.model_dump(),'source_sha256':pipeline.digest(source)}
    original=copy.deepcopy(receipt)
    monkeypatch.setattr(pipeline,'extract_blueprint',lambda *a,**kw:pytest.fail('precomputed blueprint must bypass VLM'))
    monkeypatch.setattr(pipeline,'_run_stage2_solver',lambda *a,**kw:dict(blueprint=blueprint,text_nodes=[],parent_of={},shape_styles={}))
    monkeypatch.setattr(pipeline,'_run_stage4_extract_assets',lambda *a,**kw:([],AssetBundle()))
    monkeypatch.setattr(pipeline,'_run_stage3_clean_canvas',lambda *a,**kw:{})
    def synthesize(**kw):
        path=kw['out_dir']/kw['ir_filename']
        ir={'nodes':[],'groups':[]}
        pipeline.write(path,ir)
        return ir,path
    monkeypatch.setattr(pipeline,'_run_stage6_synthesize_ir',synthesize)
    page=pipeline.reconstruct_page_native(source,tmp_path/'page',ocr_data={'lines':[]},fonts_data={},
        anchor_pack=CVAnchorPack(image_size=(100,80)),masks={},pre_blueprint=blueprint,pre_blueprint_receipt=receipt)
    context=json.loads((page['work_dir']/'native-source-context.json').read_text())
    assert context==pipeline.source_scene_context(raw,receipt['source_sha256'])
    assert receipt==original


@pytest.mark.parametrize('eligible', [set(), {1}])
def test_calibration_zero_rounds_and_frozen_pages(tmp_path,monkeypatch,eligible):
    from product.native_synthesis import text_calibration, table_calibration
    image=tmp_path/'render.png'
    Image.new('RGB',(40,30),'white').save(image)
    node=dict(id='t',type='text',text='Title',bbox=[1,1,20,10],font={'size_pt':20})
    page=dict(ir={'nodes':[node]},ir_path=tmp_path/'ir.json',work_dir=tmp_path,
        source_rgb=np.full((30,40,3),255,np.uint8),measured={})
    monkeypatch.setattr(pipeline,'_office_text_layouts',lambda *a,**kw:{1:{}})
    seen=[]
    def propose(*a):
        seen.append(True)
        return {'t':{**node,'font':{'size_pt':18}}}
    monkeypatch.setattr(text_calibration,'propose_text_calibration',propose)
    monkeypatch.setattr(table_calibration,'propose_table_calibration',lambda *a,**kw:{})
    monkeypatch.setattr(pipeline,'compile_slide_irs',lambda *a,**kw:pytest.fail('zero rounds cannot render candidates'))
    report={}
    pipeline._calibrate_office_text([page],{'pptx':tmp_path/'fake.pptx'},[image],'office_com',tmp_path,
        max_rounds=0,eligible_pages=eligible,report=report)
    assert bool(seen)==bool(eligible)
    assert report['candidate_renders']==0 and page['ir']['nodes'][0]['font']['size_pt']==20


@pytest.mark.parametrize('value,expected', [('0',256),('9999',3072),('512',512),('oops',3072)])
def test_svg_token_bound(monkeypatch,value,expected):
    monkeypatch.setenv('IMAGE2PPT_SVG_SINGLE_MAX_TOKENS',value)
    assert svg._single_svg_max_tokens()==expected


def test_worker_context_and_compacted_mask_aliases(monkeypatch):
    from product.native_worker.key_pool_adapter import KeyPool, active_pool, render_preference
    monkeypatch.setenv('IMAGE2PPT_VLM_CONCURRENCY', '3')
    active = contextvars.ContextVar('audit_active_pool')
    active.set('pool')
    barrier = threading.Barrier(3)
    plate = np.zeros((100, 120, 3), np.uint8)
    pool = KeyPool({})
    def prepare(idx, source):
        mask = np.zeros((100, 120), bool)
        mask[10:14, 20:26] = True
        return {'src_rgb': plate, 'masks': {'a': mask, 'anchor:a': mask, 'master_plate': plate}}
    def plan(prep):
        assert active_pool.get() is pool
        assert render_preference.get() == 'office_com'
        assert active.get() == 'pool'
        active.set(threading.get_ident())
        barrier.wait(timeout=5)
        assert active.get() == threading.get_ident()
        return NativeSlideBlueprint(), {}
    token = render_preference.set('office_com')
    try:
        with pool.scope():
            rows = harmonizer.run_pipelined_perception_and_blueprints(range(3),
                prepare_page_perception_fn=prepare, extract_blueprint_fn=plan)
    finally:
        render_preference.reset(token)
    for prep, _, _ in rows:
        assert 'src_rgb' not in prep and prep['image_size'] == (120, 100)
        packed = prep['masks']['a']
        assert packed is prep['masks']['anchor:a']
        assert packed[:5] == ((100, 120), 10, 14, 20, 26)
        assert packed[5].shape == (4, 6) and packed[5].all()
        assert prep['masks']['master_plate'] is plate
    assert active.get() == 'pool'


def test_mixed_resolution_logo_and_active_tab_geometry():
    sizes = [(1000, 600), (1920, 1080), (1000, 600)]
    plans = [NativeSlideBlueprint(visual_assets=[dict(id='icon', asset_kind='icon', bbox=[800, 10, 100, 40])]) for _ in sizes]
    result, _ = harmonizer.harmonize_deck_blueprints(plans, image_sizes=sizes,
        deck_master={'master_logo_bbox': [800, 10, 100, 40], 'per_page': [
            {'master_logo_bbox': [800, 10, 100, 40], 'image_size': [1000, 600]},
            {'master_logo_bbox': [800, 10, 100, 40], 'image_size': [1000, 600]}]})
    assert [p.visual_assets[0].asset_kind for p in result] == ['logo', 'icon', 'icon']
    tabs = [NativeSlideBlueprint(shapes=[dict(id='tab', role='section_tag',
        geometry='roundRect' if i == 4 else 'rect', bbox=[20, 24 if i == 4 else 20, 200, 40],
        fill_color='FFCC00' if i == 4 else '203F80')]) for i in range(5)]
    result, _ = harmonizer.harmonize_deck_blueprints(tabs, image_sizes=[(1000, 600)] * 5)
    assert result[4].shapes[0].model_dump() == tabs[4].shapes[0].model_dump()


@pytest.mark.parametrize('references', [
    '<g id="self"><use href="#self"/></g>',
    '<defs><g id="a"><use href="#b"/></g><g id="b"><use href="#a"/></g></defs><use href="#a"/>',
    '<defs><use href="#missing"/></defs>',
    '<defs><use id="dangling" href="#missing"/></defs><use href="#dangling"/>',
])
def test_svg_removes_cycles_and_dangling_references(references):
    cleaned = svg.clean_and_deletter_svg(f'<svg xmlns="{svg.SVG}" viewBox="0 0 40 40">{references}<rect x="5" y="5" width="30" height="30" fill="red"/></svg>')
    root = ET.fromstring(cleaned)
    ids = {e.get('id'): e for e in root.iter() if e.get('id')}
    for element in root.iter():
        if svg._tag(element) == 'use':
            assert element.get('href')[1:] in ids
            assert not any(svg._tag(child) == 'use' for child in ids[element.get('href')[1:]].iter())
    assert svg.rasterize_svg(cleaned, 40, 40)[20, 20, 3] == 255


@pytest.mark.parametrize('response', ['', '<bad', '<svg viewBox="0 0 40 40"/>', None])
def test_svg_negative_cache_only_for_deterministic_attempts(monkeypatch, tmp_path, response):
    from product.native_synthesis.layerd_surface import DeckIconVectorPool
    calls = []
    class Client:
        def __init__(self, *args): pass
        def generate_svg(self, *args, **kwargs):
            calls.append(kwargs)
            return response
    monkeypatch.setattr(svg, 'UnlimitedSvgClient', Client)
    monkeypatch.setenv('IMAGE2PPT_MAX_SVG_SINGLE_RETRIES', '3')
    pool = DeckIconVectorPool()
    crop = np.full((40, 40, 3), 200, np.uint8)
    candidates = [dict(id='icon', kind='icon', bbox=[0, 0, 40, 40])]
    for phase in ('pass1', 'pass2'):
        assert svg.try_vectorize_assets(crop, candidates, [], tmp_path / phase, service_url='mock', icon_pool=pool) == {}
    assert len(calls) == (4 if response is None else 2)
    assert pool.is_rejected(crop, 40, 40, 'icon') is (response is not None)
    changed = crop.copy(); changed[0, 0] = 201
    assert not pool.is_rejected(changed, 40, 40, 'icon')


def _audit_deck(monkeypatch, tmp_path, node_groups, outside_limits=False):
    source = tmp_path / 'source.png'
    Image.new('RGB', (40, 30), 'white').save(source)
    pages = []
    def reconstruct(src, work_dir, donor_paths, icon_vector_pool, ocr_data, deck_master, job, use_matting):
        work_dir.mkdir(parents=True, exist_ok=True)
        nodes = [dict(id=key, type='text', text=key, bbox=[1, 1, 20, 10], font={'size_pt': 20}) for key in node_groups[len(pages)]]
        ir = {'nodes': nodes, 'groups': []}
        measured = {'text_nodes': copy.deepcopy(nodes), 'shape_styles': {}, 'parent_of': {}}
        page = dict(work_dir=work_dir, source_path=src, source_rgb=np.full((30, 40, 3), 255, np.uint8),
            ir=ir, ir_path=work_dir / 'slideir.json', measured=measured, asset_bundle=AssetBundle(),
            bg_result={}, anchor_pack=None, masks={'ink': np.ones((30, 40), bool)})
        page['pass1_state'] = copy.deepcopy({k: page[k] for k in ('ir', 'measured', 'asset_bundle', 'bg_result')})
        pipeline.write(page['ir_path'], ir)
        pages.append(page)
        return page
    def compile_(paths, directory):
        directory.mkdir(parents=True, exist_ok=True)
        pptx = directory / 'fake.pptx'
        pptx.write_text(json.dumps([json.loads(path.read_text()) for path in paths]))
        return {'pptx': pptx, 'previews': []}
    def render_(pptx, paths, directory, *args, **kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        pictures = []
        for idx, ir in enumerate(json.loads(pptx.read_text())):
            improved = any(node['font']['size_pt'] == 18 for node in ir['nodes'])
            picture = directory / f'{idx}.png'
            Image.new('RGB', (40, 30), (220 if improved else 200,) * 3).save(picture)
            pictures.append(picture)
        return pictures, 'office_com'
    monkeypatch.setattr(pipeline, 'reconstruct_page_native', reconstruct)
    monkeypatch.setattr(pipeline, '_default_ocr_manifest', lambda: None)
    monkeypatch.setattr(pipeline, 'extract_deck_master_and_theme', lambda *a, **kw: {'theme': SimpleNamespace(theme_polarity='light')})
    monkeypatch.setattr(pipeline, 'compile_slide_irs', compile_)
    monkeypatch.setattr(pipeline, '_render_deck_with_provenance', render_)
    monkeypatch.setattr(pipeline, '_office_text_layouts', lambda *a, **kw: {i: {} for i in range(1, len(pages) + 1)})
    monkeypatch.setattr(pipeline, 'evaluate_regional_gate', lambda *a, **kw: dict(verdict='PASS', global_mae=0, failing_regions=[], checks={}))
    monkeypatch.setattr('product.scorecard.fidelity', lambda src, image: dict(mae_rgb=255 - float(image.mean()), ssim=.99,
        delta_e2000_p95=(29 if image.mean() == 220 else 32) if outside_limits else 1))
    monkeypatch.setattr('product.native_synthesis.text_calibration.propose_text_calibration',
        lambda src, image, ir, lines: {n['id']: {**n, 'font': {'size_pt': 18}} for n in ir['nodes'] if n['font']['size_pt'] != 18})
    monkeypatch.setattr('product.native_synthesis.table_calibration.propose_table_calibration', lambda *a, **kw: {})
    monkeypatch.setattr(pipeline, '_verify_calibrated_text', lambda page, before, after, updates, *a: {'bad'} & updates.keys())
    return source, pages


@pytest.mark.parametrize('node_groups', [[['good'], ['bad']], [['good', 'bad']]])
def test_partial_calibration_survives_post_stage5(monkeypatch, tmp_path, node_groups):
    source, pages = _audit_deck(monkeypatch, tmp_path, node_groups)
    summary = pipeline.reconstruct_deck_native([source] * len(node_groups), tmp_path / 'out', canonical_16_9=None)
    assert pages[0]['ir']['nodes'][0]['font']['size_pt'] == 18
    assert summary['pre_stage5_calibration']['unapplied_pages'] or summary['pre_stage5_calibration']['pending_pages']
    assert summary['candidate_renders'] + summary['final_verify_renders'] <= 3
    assert summary['office_calibrated_text'][1] == ['good']
    assert all(page['masks'] == {} for page in pages)


@pytest.mark.parametrize('budget', [None, 1, 2])
def test_hard_budget_accepts_original_baseline_improvement(monkeypatch, tmp_path, budget):
    source, pages = _audit_deck(monkeypatch, tmp_path, [['good']], outside_limits=True)
    summary = pipeline.reconstruct_deck_native([source], tmp_path / 'out', canonical_16_9=None, max_office_renders=budget)
    assert pages[0]['ir']['nodes'][0]['font']['size_pt'] == 18
    assert summary['office_pages_outside_absolute_fidelity_limits'] == [1]
    assert summary['candidate_renders'] + summary['final_verify_renders'] <= (3 if budget is None else budget)
    assert 'office_calibration_rounds' in summary and 'unapplied_pages' in summary


def test_table_and_character_spacing_survive_resynthesis(monkeypatch, tmp_path):
    from product.native_synthesis.synthesizer import synthesize_slide_ir
    source = tmp_path / 'source.png'
    Image.new('RGB', (400, 300), 'white').save(source)
    text = dict(id='text', type='text', text='Title', bbox=[10, 10, 100, 30], color='000000', align='left', font={'size_pt': 20, 'latin': 'Arial', 'ea': 'Arial'})
    table = dict(id='table', type='table', rows=[['A']], bbox=[10, 100, 100, 50], column_tracks=[100], row_heights=[50], cell_styles=[])
    measured = dict(blueprint=NativeSlideBlueprint(text_blocks=[dict(id='text', bbox=text['bbox'])]),
        text_nodes=[copy.deepcopy(text)], shape_styles={}, parent_of={})
    page = dict(measured=measured, ir={'nodes': [copy.deepcopy(text), copy.deepcopy(table)]}, work_dir=tmp_path,
        pass1_state={'ir': {'nodes': [text, table]}})
    page['ir']['nodes'][0].update(character_spacing_pt=1.5, line_spacing_pt=26)
    page['ir']['nodes'][1].update(bbox=[12, 101, 110, 55], column_tracks=[110], row_heights=[55], cell_styles=[{'font_size_pt': 18}])
    pipeline._sync_calibrated_ir_to_measured(page)
    assert page['pass1_state']['measured']['_calibrated_tables']['table'] == page['ir']['nodes'][1]
    from product.native_synthesis import one_shot_review
    from product.native_synthesis.contracts import ShapePatch
    measured['blueprint'].shapes.append(harmonizer.NativeSlideBlueprint(shapes=[dict(
        id='card', role='card', bbox=[200, 100, 100, 100], fill_color='FFFFFF')]).shapes[0])
    measured['source_panel_ids'] = ['card']
    def solve(source, blueprint, *args, **kwargs):
        return dict(blueprint=blueprint, text_nodes=copy.deepcopy(measured['text_nodes']),
            shape_styles={'card': {'fill': 'FFFFFF'}}, parent_of={})
    monkeypatch.setattr(one_shot_review, '_call_stage2_solver', solve)
    updated, changed = one_shot_review.apply_refinement_patch(np.full((300, 400, 3), 255, np.uint8),
        measured, CropRefinementPatch(verdict='REVISE', shape_patches=[ShapePatch(id='card', fill_color='FF0000')]), [], {})
    assert changed and updated['_calibrated_tables'] == measured['_calibrated_tables']
    assert updated['_calibrated_tables'] is not measured['_calibrated_tables']
    assert updated['source_panel_ids'] == ['card']
    measured = updated
    def promote(ir, *args):
        ir['nodes'].append(copy.deepcopy(table))
    monkeypatch.setattr('product.native_synthesis.data_graphics.promote_data_graphics', promote)
    ir, _ = synthesize_slide_ir(source, pipeline.digest(source), (400, 300), (400, 300), measured,
        {'mode': 'solid', 'color': 'FFFFFF'}, out_dir=tmp_path / 'synth')
    nodes = {n['id']: n for n in ir['nodes']}
    assert nodes['text']['character_spacing_pt'] == 1.5 and nodes['text']['line_spacing_pt'] == 26
    assert nodes['table'] == page['ir']['nodes'][1]


def test_sprite_failure_then_transient_single_retry_is_not_cached(monkeypatch, tmp_path):
    from product.native_synthesis.layerd_surface import DeckIconVectorPool
    class Client:
        def __init__(self, *args): pass
        def generate_svg(self, *args, **kwargs):
            return None if kwargs['trim_padding'] else '<svg viewBox="0 0 2048 2048"/>'
    monkeypatch.setattr(svg, 'UnlimitedSvgClient', Client)
    monkeypatch.setenv('IMAGE2PPT_MAX_SVG_SINGLE_RETRIES', '4')
    pool = DeckIconVectorPool()
    crop = np.full((40, 40, 3), 200, np.uint8)
    result = svg.try_vectorize_assets(crop, [dict(id='icon', kind='icon', bbox=[0, 0, 40, 40])],
        [], tmp_path, service_url='mock', icon_pool=pool)
    assert result == {} and not pool.is_rejected(crop, 40, 40, 'icon')


def test_b03_caption_clamp_and_stateless_overflow_rejection(monkeypatch):
    from product.native_synthesis import one_shot_review, regional_gate as gate
    from product.native_synthesis.contracts import TextPatch
    tid, sid = 't_r4_caption', 's_r4_caption'
    host_box = [297, 832, 1565, 74]
    patched_box = [303, 849.52, 1553, 72]
    node = dict(id=tid, type='text', text='Caption', bbox=[303, 834, 1553, 72],
        source_text_bbox=[698, 855, 624, 28], vertical_anchor='middle', wrap=False,
        font={'size_pt': 20, 'latin': 'Arial', 'ea': 'Arial'}, color='000000')
    plan = NativeSlideBlueprint(shapes=[dict(id=sid, role='card', bbox=host_box)],
        text_blocks=[dict(id=tid, parent_id=sid, bbox=node['source_text_bbox'])])
    measured = dict(blueprint=plan, text_nodes=[node], parent_of={tid: sid}, shape_styles={})
    def solve(source, blueprint, *args, **kwargs):
        return {**copy.deepcopy(measured), 'blueprint': blueprint}
    monkeypatch.setattr(one_shot_review, '_call_stage2_solver', solve)
    source = np.full((1080, 1920, 3), 255, np.uint8)
    updated, changed = one_shot_review.apply_refinement_patch(source, measured,
        CropRefinementPatch(verdict='REVISE', text_patches=[TextPatch(id=tid, bbox=patched_box, anchor_id='caption_anchor')]), [], {})
    assert changed and updated['text_nodes'][0]['bbox'] == [303, 834, 1553, 72]
    first = dict(measured=measured, asset_bundle=AssetBundle(), ir={'nodes': [copy.deepcopy(node)]},
        office_text_lines={tid: [[698, 855, 624, 28]]})
    second = copy.deepcopy(first)
    second['measured']['text_nodes'][0]['bbox'] = patched_box
    second['ir']['nodes'][0]['bbox'] = patched_box
    assert tid not in gate._native_layout_conflicts(second['measured'], second['ir'], second['office_text_lines'])['severe_card_overflow_names']
    assert tid in gate._native_layout_conflicts(second['measured'], second['ir'], None)['severe_card_overflow_names']
    result = gate.verify_and_merge_patch_groups(source, source, source, first, second)
    assert not result['any_accepted'] and result['rejected_groups']
    assert 'severe_card_overflow' in str(result['rejected_groups'])


@pytest.mark.parametrize('defect', ['severe_card_overflow', 'duplicate_backing'])
def test_collateral_defect_rejects_overlapping_shape_group(monkeypatch, tmp_path, defect):
    from product.native_synthesis import regional_gate as gate
    overflow = defect == 'severe_card_overflow'
    owner = 's_body_b2' if overflow else 's_outer_frame'
    victim = 't_b2_body' if overflow else 's_card_model'
    owner_box = [714, 761, 491, 104] if overflow else [393, 366, 1447, 545]
    victim_box = [715, 746, 507, 130] if overflow else [1331, 438, 474, 234]
    shapes = [dict(id=owner, role='card', bbox=owner_box),
              dict(id='s_card_b2' if overflow else victim, role='card',
                   bbox=[680, 700, 600, 220] if overflow else victim_box)]
    text = dict(id=victim, type='text', text='Body', bbox=victim_box, color='000000', font={'size_pt': 20})
    measured = dict(blueprint=NativeSlideBlueprint(shapes=shapes),
        text_nodes=[text] if overflow else [], parent_of={victim: 's_card_b2'} if overflow else {}, shape_styles={})
    first = dict(measured=measured, asset_bundle=AssetBundle(), ir={'nodes': [text] if overflow else []})
    second = copy.deepcopy(first)
    before, after = tmp_path / 'before.pptx', tmp_path / 'after.pptx'
    before.touch(); after.touch()
    def inspect(path, *args, **kwargs):
        return {'exploded_view': {defect + '_names': [victim] if path == after else []}}
    monkeypatch.setattr(gate, 'inspect_pptx', inspect)
    source = np.full((1080, 1920, 3), 255, np.uint8)
    group = dict(group_id='pg-02', object_ids=[owner], bbox=owner_box, has_verified_text_fix=True)
    result = gate.verify_and_merge_patch_groups(source, source, source, first, second, [group],
        pass1_pptx_path=before, pass2_pptx_path=after)
    assert not result['any_accepted'] and defect in str(result['rejected_groups'])
    # A pre-existing collateral defect must not be attributed as a new regression.
    monkeypatch.setattr(gate, 'inspect_pptx', lambda *a, **kw: {'exploded_view': {defect + '_names': [victim]}})
    result = gate.verify_and_merge_patch_groups(source, source, source, first, second, [group],
        pass1_pptx_path=before, pass2_pptx_path=after)
    assert defect not in str(result['rejected_groups'])


@pytest.mark.parametrize('inner_owner', ['t_cap', 's_inner'])
def test_layout_regression_stays_with_its_explicit_group(monkeypatch, inner_owner):
    from product.native_synthesis import regional_gate as gate
    plan = NativeSlideBlueprint(shapes=[dict(id='s_outer', role='card', bbox=[10, 10, 280, 180]),
        dict(id='s_inner', role='subcard', bbox=[80, 70, 140, 60])],
        text_blocks=[dict(id='t_cap', parent_id='s_inner', bbox=[90, 80, 100, 30])])
    text = dict(id='t_cap', type='text', text='Caption', bbox=[90, 80, 100, 30], color='000000', font={'size_pt': 20})
    measured = dict(blueprint=plan, text_nodes=[text], parent_of={'t_cap': 's_inner'}, shape_styles={})
    first = dict(measured=measured, asset_bundle=AssetBundle(), ir={'nodes': [text]})
    second = copy.deepcopy(first)
    second['measured']['text_nodes'][0]['bbox'] = [90, 110, 100, 50]
    second['ir']['nodes'][0]['bbox'] = [90, 110, 100, 50]
    groups = [dict(group_id='pg-01', object_ids=['s_outer'], bbox=[10, 10, 280, 180]),
              dict(group_id='pg-02', object_ids=[inner_owner], bbox=[80, 70, 140, 90])]
    source = np.full((200, 300, 3), 255, np.uint8)
    result = gate.verify_and_merge_patch_groups(source, np.full_like(source, 240), source, first, second, groups)
    assert [group['group_id'] for group in result['accepted_groups']] == ['pg-01']
    assert [group['group_id'] for group in result['rejected_groups']] == ['pg-02']
    assert 'severe_card_overflow' in str(result['rejected_groups'])


def test_nonzip_pptx_baseline_falls_back_without_raising(tmp_path):
    from product.native_synthesis import regional_gate as gate
    plan = NativeSlideBlueprint(shapes=[dict(id='card', role='card', bbox=[10, 10, 80, 60])])
    state = dict(measured=dict(blueprint=plan, text_nodes=[], parent_of={}, shape_styles={}),
        asset_bundle=AssetBundle(), ir={'nodes': []})
    before, after = tmp_path / 'p1.pptx', tmp_path / 'p2.pptx'
    before.write_bytes(b'fixture'); after.write_bytes(b'fixture')
    source = np.full((100, 100, 3), 255, np.uint8)
    result = gate.verify_and_merge_patch_groups(source, np.full_like(source, 240), source, state, copy.deepcopy(state),
        [dict(group_id='pg-01', object_ids=['card'], bbox=[10, 10, 80, 60])],
        pass1_pptx_path=before, pass2_pptx_path=after)
    assert result['any_accepted']
