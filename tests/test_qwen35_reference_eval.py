import importlib.util
from pathlib import Path
import pytest

pytest.importorskip("torch")
spec=importlib.util.spec_from_file_location("ref_eval",Path(__file__).resolve().parents[1]/"scripts"/"evaluate_qwen35_reference.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_shuffle_preserves_answer():
    item={"id":"x","question":"q","choices":["one","two","three"],"gold":1}
    x=m.shuffle_item(item,42,"test")
    assert x["choices"][x["gold"]]=="two"
    assert x==m.shuffle_item(item,42,"test")

def test_redux_filters_unreliable():
    row={"question":"q","choices":["a","b","c","d"],"answer":1,"error_type":"wrong_groundtruth"}
    assert m.new_mc("mmlu-redux-ok",row,"x") is None
    row["error_type"]="ok"
    assert m.new_mc("mmlu-redux-ok",row,"x")["gold"]==1

def test_math_conservative():
    assert m.math_answer("reasoning\nFinal answer: 42")=="42"
    assert m.math_answer(r"\boxed{42}")=="42"
    assert m.math_answer("Maybe 42 or 43")!="42"

def test_paired():
    row=lambda b,c:{"models":{"native-qwen":{"correct":b},"qcenn24-reference":{"correct":c}}}
    assert m.mcnemar([row(False,True),row(True,False)])=={"wins":1,"losses":1,"exact_p_unadjusted":1.}
