import sys
from pathlib import Path
import math
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_qcenn32_v63 import task_loss, PROFILES, guard_reason, rank, functional_gate, schedule, assign, TASKS, compare_parent_nll

def test_pure_nll_without_teacher():
    z=torch.tensor([[1.,2.,3.],[2.,1.,0.],[3.,1.,0.]],requires_grad=True)
    ids=torch.tensor([[0,2,1]])
    loss,nll=task_loss(z,ids,PROFILES["D"])
    expected=torch.nn.functional.cross_entropy(z[:-1],ids[0,1:])
    assert torch.allclose(loss,expected) and torch.allclose(nll,expected)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

def test_kl_only_guidance():
    z=torch.tensor([[1.,2.,3.],[2.,1.,0.]],requires_grad=True)
    ids=torch.tensor([[0,2]])
    loss,nll=task_loss(z,ids,PROFILES["E"],ref=z.detach().clone())
    assert torch.allclose(loss,nll,atol=1e-6)

def row(nll,agreement):
    return {"score":nll,"clean":{"nll":nll,"teacher_top1":agreement},"noisy":{"nll":nll,"teacher_top1":agreement}}

def test_selection_and_guard_ignore_agreement():
    best=row(3.8,.95)
    assert guard_reason(row(3.7,.1),best) is None
    assert rank(row(3.7,.1))<rank(best)
    assert guard_reason(row(4.3,.99),best)
    assert guard_reason(row(float("nan"),.99),best)

def test_functional_gate():
    s={"predictions":992,"delta_nll_vs_native":.03,"teacher_top1":.2}
    assert functional_gate({"clean":s,"noisy":s})
    assert not functional_gate({"clean":s,"noisy":dict(s,delta_nll_vs_native=.06)})
    assert not functional_gate({"clean":s,"noisy":dict(s,predictions=99)})

def test_schedule_shards():
    vals=[schedule(i,256,.0005,.000005) for i in range(1,257)]
    assert vals[0]==.0005 and vals[-1]==.000005
    assert all(x>=y for x,y in zip(vals,vals[1:]))
    items=[(t,i) for t in TASKS for i in range(50)]
    shards=assign(items,8)
    assert sorted(x for shard in shards for x in shard)==sorted(items)


def test_parent_nll_comparison():
    parent = {
        "clean": {"nll": 4.50},
        "noisy": {"nll": 4.60},
    }
    better = {
        "clean": {"nll": 4.48},
        "noisy": {"nll": 4.59},
    }
    result = compare_parent_nll(parent, better)
    assert result["improved"]
    assert result["non_degradation_passed"]
    assert result["deltas"] == {"clean": pytest.approx(-0.02), "noisy": pytest.approx(-0.01)}

    worse = {
        "clean": {"nll": 4.52},
        "noisy": {"nll": 4.62},
    }
    result = compare_parent_nll(parent, worse)
    assert not result["improved"]
    assert not result["non_degradation_passed"]
