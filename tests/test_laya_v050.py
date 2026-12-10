import numpy as np
import pytest
import torch
from dataclasses import replace
from qcenn_qml.laya_v050 import Config,DecisionModel,encode,schema,audit
from run_qcenn_laya_v050 import probs,metrics,collect_teacher,synthetic_cases

def test_terminal_exact():
    from qiskit.quantum_info import Statevector
    torch.manual_seed(7)
    for ent in (True,False):
        cfg=Config(memory=3,output_bits=3,features=16,blocks=2,rounds=1,entangle=ent)
        m=DecisionModel(cfg).double()
        for n in (2,3,5,8):
            b,w,_=encode("example ticket",{"type":"choice","criteria":{str(i):str(i) for i in range(n)}},cfg)
            p=m(torch.tensor(b[None]).double(),torch.tensor(w[None]).double(),torch.tensor([n]))[0].detach().numpy()
            qc=m.circuit(b,w,n,measure=False)
            raw=Statevector.from_instruction(qc).probabilities().reshape(8,8).sum(-1)
            # Output registers are physically least-significant-first reversed.
            expected=np.array([raw[int(f"{i:03b}"[::-1],2)] for i in range(8)])
            np.testing.assert_allclose(p,expected,rtol=1e-8,atol=1e-9)
            assert abs(p.sum()-1)<1e-9 and not p[n:].any()
            assert audit(m.circuit(b,w,n),cfg)["intermediate_measurements"]==0

def test_actual_aer_and_gradients():
    from qiskit_aer import AerSimulator
    torch.manual_seed(8); cfg=Config(memory=4,output_bits=3,features=32,blocks=2)
    q=DecisionModel(cfg); c=DecisionModel(replace(cfg,kind="classical"))
    assert sum(p.numel() for p in q.parameters())==sum(p.numel() for p in c.parameters())
    b=torch.randn(4,2,32)*.1; w=torch.randn(4,32)*.1; n=torch.tensor([2,3,5,8])
    for m in (q,c):
        p=m(b,w,n)
        torch.testing.assert_close(p.sum(1),torch.ones(4),atol=2e-6,rtol=0)
        assert not p[0,2:].any()
        (-p[:,0].clamp_min(1e-30).log().mean()).backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    qc=q.circuit(b[2].numpy(),w[2].numpy(),5)
    counts=AerSimulator(method="statevector",max_parallel_threads=1).run(qc,shots=4096,seed_simulator=42).result().get_counts()
    raw=np.zeros(8)
    for k,v in counts.items(): raw[int(k,2)]=v/4096
    assert raw[5:].sum()==0
    assert abs(raw-q(b,w,n)[2].detach().numpy()).sum()/2<.05

def test_encoding_and_teacher_contract():
    cfg=Config(features=32,blocks=4)
    q={"type":"choice","criteria":{"z":"last","a":"first"}}
    assert schema(q)==["a","z"]
    np.testing.assert_allclose(probs({"probabilities":{"z":.7,"a":.3}},q,schema(q)),[.3,.7])
    np.testing.assert_allclose(probs({"noul":.9},{"type":"noul"},["false","true"]),[.1,.9])
    np.testing.assert_allclose(probs({"probabilities":{0:.2,1:.8}},{"type":"score"},["0","1"]),[.2,.8])
    b,w,n=encode("x"*3800,q,cfg)
    assert n>3800 and np.isfinite(b).all()
    with pytest.raises(ValueError): encode("x"*4100,q,cfg)
    class Mock:
        def predict_batch(self,states,questions,batch_size):
            return [{"answers":{k:{"probabilities":dict.fromkeys(schema(v),1/len(schema(v)))} for k,v in questions.items()}} for _ in states]
    r,_=collect_teacher(synthetic_cases(),Mock(),4)
    assert len(r)==40 and len(r["train-0"])==3
    assert metrics(np.array([[.4,.6]]),np.array([[.4,.6]]),np.array([1]))["kl_from_gold"]==0

def test_max_option_width():
    cfg=Config(memory=3,output_bits=8,features=16,blocks=1,rounds=1)
    m=DecisionModel(cfg); b,w,_=encode("state",{"type":"noul"},cfg)
    p=m(torch.tensor(b[None]),torch.tensor(w[None]),torch.tensor([255]))[0]
    assert p.shape==(256,) and p[255]==0 and abs(float(p.detach().sum())-1)<1e-5
    assert Config(memory=16,output_bits=8).width==24
    from qiskit.quantum_info import Statevector
    qc=m.circuit(b,w,255,measure=False)
    raw=Statevector.from_instruction(qc).probabilities().reshape(256,8).sum(-1)
    expected=np.array([raw[int(f"{i:08b}"[::-1],2)] for i in range(256)])
    np.testing.assert_allclose(p.detach().numpy(),expected,rtol=2e-5,atol=2e-7)


def test_microbatch_gradient_equivalence():
    torch.manual_seed(50)
    cfg=Config(memory=3,features=16,blocks=2,output_bits=3)
    a=DecisionModel(cfg); b=DecisionModel(cfg); b.load_state_dict(a.state_dict())
    x=torch.randn(5,2,16)*.1; w=torch.randn(5,16)*.1; counts=torch.tensor([2,3,4,5,8])
    loss=lambda m,i: -m(x[i],w[i],counts[i])[:,0].clamp_min(1e-30).log().mean()
    loss(a,slice(None)).backward()
    for lo,hi in ((0,2),(2,4),(4,5)):
        (loss(b,slice(lo,hi))*((hi-lo)/5)).backward()
    for p,q in zip(a.parameters(),b.parameters()): torch.testing.assert_close(p.grad,q.grad,rtol=2e-5,atol=2e-6)
