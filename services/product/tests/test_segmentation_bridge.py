import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.materialize import digest, write


def fixture(tmp_path,*,text=False,ambiguous=False):
    d=tmp_path/'layers';d.mkdir();base=tmp_path/'base';base.mkdir()
    bg=np.full((40,60,4),255,np.uint8);fg=np.zeros_like(bg)
    fg[10:20,10:20]=[20,50,180,255];fg[10:20,19]=[20,50,180,90]
    fg[23:25,12:17]=[20,50,180,255]
    if ambiguous:fg[0:40,19]=[20,50,180,255]
    Image.fromarray(bg).save(d/'layer-00.png');Image.fromarray(fg).save(d/'layer-01.png')
    source=Image.alpha_composite(Image.fromarray(bg),Image.fromarray(fg)).convert('RGB');source.save(d/'source.png');source.save(base/'source.png');source.crop((8,8,23,28)).save(base/'crop.png')
    write(d/'manifest.json',{'layer_order':'back_to_front','image_size':[60,40],'source_sha256':digest(d/'source.png'),'layers':[{'file':f'layer-0{i}.png','z':i,'size':[60,40],'sha256':digest(d/f'layer-0{i}.png')} for i in range(2)]})
    nodes=[{'id':'old','type':'image','bbox':[8,8,15,20],'z':0,'asset_id':'oldasset','evidence_ids':[]}]
    if text:nodes.append({'id':'t','type':'text','text':'X','bbox':[10,10,6,6],'z':1})
    write(base/'slideir.json',{'canvas':{'source_px':[60,40]},'source_image':'source.png','nodes':nodes,'assets':[{'id':'oldasset','path':'crop.png','contains_evidence_ids':['old-e']}],'evidence':[{'id':'old-e'}],'groups':[]})
    p={'schema':'LogicalObjects/1','source_sha256':digest(d/'source.png'),'image_size':[60,40],'objects':[{'id':'icon','description':'blue icon','prompt_en':'blue icon','bbox':[8,8,15,20],'layers':['layer-01.png'],'text_policy':'exclude_independent_text','components':['square','detached underline'],'replaces':['old']}],'limitations':[]}
    write(tmp_path/'plan.json',p)
    return d,base,tmp_path/'plan.json'


def test_single_frame_box_uses_xywh_not_center_coordinates():
    import importlib.util
    file=Path(__file__).resolve().parents[2]/'segmentation/single_frame.py'
    spec=importlib.util.spec_from_file_location('single_frame',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.normalize_box([20,10,40,30],(100,50))==[.2,.2,.4,.6]
    with pytest.raises(ValueError):module.normalize_box([90,10,40,30],(100,50))


def test_sam31_bridge_only_omits_disabled_unsupported_state_offload():
    import importlib.util
    file=Path(__file__).resolve().parents[2]/'segmentation/single_frame.py'
    spec=importlib.util.spec_from_file_location('sam_bridge',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    class Model:
        def init_state(self,resource_path,offload_video_to_cpu=False):return resource_path,offload_video_to_cpu
    model=Model();assert module.bridge_disabled_state_offload(model)
    assert model.init_state(resource_path='fixture',offload_video_to_cpu=True,offload_state_to_cpu=False)==('fixture',True)
    with pytest.raises(ValueError):model.init_state(resource_path='fixture',offload_state_to_cpu=True)
    class Supported:
        def init_state(self,offload_state_to_cpu=False):return offload_state_to_cpu
    supported=Supported();assert not module.bridge_disabled_state_offload(supported)
    assert supported.init_state(offload_state_to_cpu=True)
