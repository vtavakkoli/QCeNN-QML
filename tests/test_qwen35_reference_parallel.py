import importlib.util
import sys
from pathlib import Path
import pytest

pytest.importorskip("torch")
path=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(path))
spec=importlib.util.spec_from_file_location("parallel_eval",path/"evaluate_qwen35_reference_parallel.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_plan_unique_coverage():
    bins=m.plan(m.DEFAULT,8,len(m.PROMPTS))
    assert sorted(t for b in bins for t in b["tasks"])==sorted(m.DEFAULT)
    assert sorted(i for b in bins for i in b["prompts"])==list(range(len(m.PROMPTS)))
    assert sum(b["wiki"] for b in bins)==1

def report(tasks,prompts,wiki=False):
    x={"model":"base","revision":"rev","checkpoint_sha256":"hash","source_commit":"commit",
       "source_sha256":{},"status":"COMPLETE","tasks":{t:{"status":"COMPLETE"} for t in tasks},
       "prompts":[{"index":i} for i in prompts]}
    if wiki: x["wiki"]={"summary":{}}
    return x

def test_merge():
    x=m.merge_reports([report(["a"],[1]),report(["b"],[0],True)],["a","b"],2,"hash","rev")
    assert x["status"]=="COMPLETE"
    assert [p["index"] for p in x["prompts"]]==[0,1]

def test_reject_duplicate_task():
    with pytest.raises(RuntimeError,match="duplicate"):
        m.merge_reports([report(["a"],[]),report(["a"],[],True)],["a"],0,"hash","rev")

def test_missing_result_fails():
    x=m.merge_reports([report(["a"],[],True)],["a","b"],0,"hash","rev")
    assert x["status"]=="FAILED"
    assert x["tasks"]["b"]["status"]=="FAILED"
