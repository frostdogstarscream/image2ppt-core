import copy,json,sys
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.artifact_store import Store,UnknownCall,Conflict
from product.materialize import digest,write


@pytest.fixture(autouse=True)
def isolated_resources(tmp_path,monkeypatch):
    monkeypatch.setenv('IMAGE2PPT_RESOURCE_ROOT',str(tmp_path/'test-resource-leases'))


def test_single_generation_cas_and_tamper(tmp_path):
    store=Store(tmp_path/'db');file=tmp_path/'asset';file.write_text('a')
    manifest={'files':{str(file):digest(file)},'result':{'pages':12}}
    assert store.publish(manifest,0)==1
    with pytest.raises(Conflict):store.publish(manifest,0)
    assert store.committed()['result']['pages']==12
    file.write_text('b')
    with pytest.raises(ValueError):store.committed()


def test_dag_invalidation_is_local(tmp_path):
    s=Store(tmp_path)
    s.task('text','text','COMPLETED',{})
    s.task('asset','asset','COMPLETED',{})
    s.task('relation','fusion','COMPLETED',{},['text'])
    assert s.dependents('text')=={'text','relation'}


def test_failed_generation_cannot_publish_half_artifacts(tmp_path):
    s=Store(tmp_path/'db');present=tmp_path/'exists';present.write_text('x')
    with pytest.raises(FileNotFoundError):s.publish({'files':{str(present):digest(present),str(tmp_path/'missing'):'a'},'result':{}},0)
    assert s.head()==0 and s.committed() is None


def test_repair_budget_is_durable_and_deduplicated(tmp_path):
    from product.artifact_store import BudgetExceeded
    s=Store(tmp_path)
    assert s.consume('object','sam','prompt1',2)
    assert not s.consume('object','sam','prompt1',2)
    assert Store(tmp_path).consume('object','sam','prompt2',2)
    with pytest.raises(BudgetExceeded):Store(tmp_path).consume('object','sam','prompt3',2)


def test_shared_gpu_lease_blocks_another_process(tmp_path):
    import os,subprocess
    from product.resource_lease import lease
    services=Path(__file__).resolve().parents[2]
    code='from resource_lease import lease\nwith lease("gpu-fixture",timeout=.2):print("unexpected")'
    env={**os.environ,'PYTHONPATH':str(services),'IMAGE2PPT_RESOURCE_ROOT':str(tmp_path/'locks')}
    with lease('gpu-fixture',root=tmp_path/'locks',timeout=1):
        r=subprocess.run([sys.executable,'-c',code],env=env,capture_output=True,timeout=10)
    assert r.returncode!=0 and b'resource wait exceeded' in r.stderr


@pytest.mark.parametrize('target',['../media/icon.png','/ppt/media/icon.png'])
def test_office_picture_verifier_handles_relative_and_absolute_media(tmp_path,target):
    import zipfile
    from product.office_metrics import verify_pictures
    rgba=np.zeros((6,8,4),np.uint8);rgba[1:5,2:7]=[255,255,255,128]
    asset=tmp_path/'icon.png';Image.fromarray(rgba).save(asset)
    ir=tmp_path/'ir.json';write(ir,{'assets':[{'id':'icon','path':'icon.png','sha256':digest(asset)}],
        'nodes':[{'id':'logo','type':'image','asset_id':'icon'}]})
    pptx=tmp_path/'fixture.pptx'
    xml='<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:pic><p:nvPicPr><p:cNvPr name="logo"/></p:nvPicPr><p:blipFill><a:blip r:embed="rId1"/></p:blipFill></p:pic></p:sld>'
    with zipfile.ZipFile(pptx,'w') as z:
        z.writestr('ppt/slides/slide1.xml',xml)
        z.writestr('ppt/slides/_rels/slide1.xml.rels',f'<Relationships><Relationship Id="rId1" Target="{target}"/></Relationships>')
        z.write(asset,'ppt/media/icon.png')
    verify_pictures(pptx,[ir])
    rgba[1,2,3]=255;Image.fromarray(rgba).save(asset)
    with pytest.raises(ValueError):verify_pictures(pptx,[ir])
