import copy
import json
import threading
import time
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
            return dict(page_src_path=source,src_rgb=np.full((30,40,3),255,np.uint8),
                ocr_data={},fonts_data={},layer_dir=None,layout_data={},lama_client=None,
                anchor_pack=CVAnchorPack(image_size=(40,30)),masks={},cache_dir=tmp_path)
        monkeypatch.setattr(pipeline,'_prepare_page_perception',prepare)
        raw = NativeSlideBlueprint().model_dump()
        monkeypatch.setattr(pipeline,'extract_blueprint',lambda *a,**kw:(NativeSlideBlueprint(),{'blueprint':raw}))
        def wrapper(*args,**kwargs):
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
