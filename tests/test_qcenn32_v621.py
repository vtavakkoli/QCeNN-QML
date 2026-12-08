import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_qcenn32_v621 import schedule, assign, rank, TASKS, guard_reason

@pytest.mark.parametrize("lr",[1e-4,3e-4,5e-4,1e-3,2e-3,3e-3,5e-3,1e-2])
def test_schedule(lr):
    values=[schedule(i,512,lr,lr*.01) for i in range(1,513)]
    assert values[0]==lr and values[-1]==lr*.01
    assert all(x>=y for x,y in zip(values,values[1:]))
    with pytest.raises(ValueError): schedule(1,1)

def row(score,clean,noisy,passed=False):
    return {"score":score,"clean":{"teacher_top1":clean},"noisy":{"teacher_top1":noisy},"both_gates_pass":passed}

def test_guard():
    b=row(.668,.83,.79)
    assert guard_reason(row(32.55,0.,0.),b)
    assert guard_reason(row(.65,.6,.79),b)
    assert guard_reason(row(float("nan"),.83,.79),b)
    assert guard_reason(row(.65,.84,.80),b) is None
    assert rank(row(2.,.95,.95,True))<rank(b)

def test_shards():
    items=[(t,i) for t in TASKS for i in range(50)]
    shards=assign(items,8)
    assert sorted(x for shard in shards for x in shard)==sorted(items)
    assert max(map(len,shards))-min(map(len,shards))<=1
