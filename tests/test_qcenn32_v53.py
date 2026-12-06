import numpy as np
import torch
from types import SimpleNamespace
from qcenn_qml.qcenn32_v53 import BatchedMeasured,V53Backend,summarize_metrics
from qcenn_qml.qwen35_hybrid import delta_scan

def args():
    return SimpleNamespace(threads=1,compile_workers=1,batch_circuits=8,
        seed=17,shots=4096,max_qubits=16,max_circuits=200,
        value_group=8,softmax_bits=8,softmax_fraction_bits=4,max_softmax_qubits=16)

def test_measured_recurrent(tmp_path):
    a=args(); m=BatchedMeasured(a,tmp_path)
    q=torch.tensor([[[[.25,.25],[.5,.1]]]])
    k=torch.tensor([[[[1.,0.],[0.,1.]]]])
    v=torch.tensor([[[[.1,-.2],[.4,.3]]]])
    g=torch.tensor([[[0.,-.1]]]); beta=torch.full_like(g,.5)
    y=m.recurrent(0,q,k,v,g,beta)
    ref=delta_scan(q,k,v,g,beta)[0]
    assert torch.allclose(y,ref,atol=.01)
    assert m.stats["circuits"]==4
    assert len((tmp_path/"measurements.jsonl").read_text().splitlines())==4

def test_full_linear(tmp_path):
    m=BatchedMeasured(args(),tmp_path)
    x=torch.tensor([[1.,-2.]])
    w=torch.tensor([[.3,.1],[.5,-.4]])
    y=m.full_linear(0,"mlp-gate_proj",x,w,None,1)
    assert torch.allclose(y,x@w.T,atol=.07)
    assert m.stats["circuits"]==2

def test_attention_fused(tmp_path):
    m=BatchedMeasured(args(),tmp_path)
    q=k=torch.tensor([[[[1.,0.],[0.,1.]]]])
    allowed=torch.ones(1,1,2,2,dtype=torch.bool).tril()
    scores=m.attention(3,q,k,allowed)
    v=torch.tensor([[[[.2,-.4],[.6,.3]]]])
    y,p=m.quantum_values(3,scores,v,allowed)
    expected=scores.masked_fill(~allowed,-torch.inf).softmax(-1)@v
    assert torch.allclose(y,expected,atol=.08)
    assert m.stats["circuits"]==5
    assert torch.allclose(p.sum(-1),torch.ones_like(p.sum(-1)))

def test_planning_full_vocabulary_linear():
    b=V53Backend(mode="full",shots=128,seed=2,device="cpu",block=128,planning=True)
    x=torch.ones(1,2,3); w=torch.ones(7,3)
    y=b.linear(-1,"lm-head",x,w)
    assert y.shape==(1,2,7)
    assert b.planned["-1:head:lm-head"]==14
