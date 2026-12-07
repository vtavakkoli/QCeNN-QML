import json
from types import SimpleNamespace
import numpy as np
import torch
from qcenn_qml.qcenn32_v54 import ParallelMeasured,V54Backend
from qcenn_qml.qwen35_hybrid import delta_scan

def args(resume=False):
    return SimpleNamespace(threads=2,compile_workers=2,worker_threads=1,worker_chunk=2,
        batch_circuits=8,seed=17,shots=65536,max_qubits=16,max_circuits=1000,
        max_total_shots=65536000,value_group=8,softmax_bits=8,
        softmax_fraction_bits=4,max_softmax_qubits=16,resume=resume)

def test_parallel_and_replay(tmp_path):
    a=args()
    jobs=[((i,),np.array([.1,.2]),np.array([.3,-.4])) for i in range(8)]
    m=ParallelMeasured(a,tmp_path)
    try:
        x=m.measure(0,"test",jobs)
        assert np.allclose(x,-.05,atol=.006)
        assert m.stats["new_circuits"]==8
        audit=(tmp_path/"measurements.jsonl").read_text()
    finally: m.close()
    m=ParallelMeasured(args(True),tmp_path)
    try:
        assert x==m.measure(0,"test",jobs)
        assert m.stats["replayed_circuits"]==8
        assert m.stats["new_circuits"]==0
        # JSON normalizes tuples on first serialization, so audit is identical.
        assert (tmp_path/"measurements.jsonl").read_text()==audit
        assert json.loads((tmp_path/"progress.json").read_text())["circuits"]==8
    finally: m.close()

def test_explicit_recurrence(tmp_path):
    a=args(); kw=dict(mode="full",shots=a.shots,seed=a.seed,device="cpu",block=128)
    q=torch.tensor([[[[.25,.25],[.5,.1]]]])
    k=torch.tensor([[[[1.,0.],[0.,1.]]]])
    v=torch.tensor([[[[.1,-.2],[.4,.3]]]])
    g=torch.tensor([[[0.,-.1]]]); beta=torch.full_like(g,.5)
    plan=V54Backend(**kw,planning=True)
    ref=plan.delta_state(0,q,k,v,g,beta)
    assert torch.allclose(ref,delta_scan(q,k,v,g,beta)[0],atol=.01)
    assert "0:recurrence:recurrent-innovation" in plan.planned
    m=ParallelMeasured(a,tmp_path)
    try:
        b=V54Backend(**kw,measured=m)
        y=b.delta_state(0,q,k,v,g,beta)
        assert torch.allclose(y,ref,atol=.025)
        assert m.stats["circuits"]==sum(plan.planned.values())
        assert b.planned==plan.planned
    finally: m.close()

def test_parallel_attention(tmp_path):
    m=ParallelMeasured(args(),tmp_path)
    try:
        q=k=torch.tensor([[[[1.,0.],[0.,1.]]]])
        allowed=torch.ones(1,1,2,2,dtype=torch.bool).tril()
        scores=m.attention(3,q,k,allowed)
        v=torch.tensor([[[[.2,-.4],[.6,.3]]]])
        y,p=m.quantum_values(3,scores,v,allowed)
        assert torch.allclose(y,scores.masked_fill(~allowed,-torch.inf).softmax(-1)@v,atol=.06)
        assert m.stats["circuits"]==5
        assert torch.allclose(p.sum(-1),torch.ones_like(p.sum(-1)))
    finally: m.close()
