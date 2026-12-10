import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

P=Path(__file__).resolve().parents[1]/"experiments"/"launch_qcenn_instruct_v640.py"
spec=importlib.util.spec_from_file_location("launch_v640",P)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def fixture(tmp_path):
    src=tmp_path/"old"; dst=tmp_path/"new"; src.mkdir(); dst.mkdir()
    meta={"version":"qcenn-instruct-v6.4.0","model":"test-model","dataset":"HuggingFaceH4/ultrachat_200k","max_length":8,
          "model_revision":"a"*40,"dataset_revision":"b"*40}
    for split,key in (("train_sft","c"),("test_sft","d")):
        path=src/(split+".json")
        path.write_text(json.dumps([{"ids":[0,1,2,3,4],"start":1,"prompt_sha256":key*64}]))
        meta[split+"_sha256"]=m.sha(path)
    (src/"data.json").write_text(json.dumps(meta))
    return src,dst,SimpleNamespace(model="test-model",max_length=8,examples=1,validation=1)

def test_reuse(tmp_path):
    src,dst,a=fixture(tmp_path)
    r=m.reuse_prepared(src,dst,a)
    assert r["manifest_sha256"]==m.sha(src/"data.json")==m.sha(dst/"data.json")
    for name in ("train_sft.json","test_sft.json"):
        assert (src/name).read_bytes()==(dst/name).read_bytes()

def test_bad_hash(tmp_path):
    src,dst,a=fixture(tmp_path)
    (src/"test_sft.json").write_text("[]")
    with pytest.raises(RuntimeError,match="hash mismatch"):
        m.reuse_prepared(src,dst,a)
