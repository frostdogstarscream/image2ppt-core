import copy
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.materialize import digest,write


def test_sam_remote_cache_ignores_names_but_binds_model():
    file=Path(__file__).resolve().parents[2]/'segmentation/service.py'
    spec=importlib.util.spec_from_file_location('sam_service',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    p={'source_sha256':'a'*64,'image_size':[60,40],'objects':[{'id':'cloud','bbox':[5,5,20,20],'prompt_en':'a cloud','description':'old'}]}
    key,_,mapping=module.canonical(p,'a'*64,{'sha256':'model'})
    p['objects'][0].update(id='renamed',description='new')
    assert module.canonical(p,'a'*64,{'sha256':'model'})[0]==key
    assert module.canonical(p,'a'*64,{'sha256':'other'})[0]!=key
    assert mapping['cloud']=='obj-000'
