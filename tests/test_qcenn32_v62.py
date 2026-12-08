import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_qcenn32_v62 import schedule, assign, rank, TASKS

def test_exact_cosine():
    vals=[schedule(i,512) for i in range(1,513)]
    assert vals[0]==.1 and vals[-1]==.001
    assert all(x>=y for x,y in zip(vals,vals[1:]))
    with pytest.raises(ValueError): schedule(1,1)

def test_shards():
    items=[(t,i) for t in TASKS for i in range(50)]
    shards=assign(items,8)
    assert sum(map(len,shards))==250
    assert set(x for shard in shards for x in shard)==set(items)
    assert max(map(len,shards))-min(map(len,shards))<=1

def test_gate_first():
    assert rank({"both_gates_pass":True,"score":2.})<rank({"both_gates_pass":False,"score":.01})
