import numpy as np
import torch
import pytest
from qcenn_qml.qcoherent_stream import Config,StreamModel,audit

def test_strict_joint_exact():
    from qiskit.quantum_info import Statevector
    torch.manual_seed(7); m=StreamModel(Config(2,3,4)).double()
    x=[0,3,2,1]
    qc=m.circuit(x,3,"strict",measure=False)
    p=Statevector.from_instruction(qc).probabilities().reshape(4,4,4,8).sum(-1).transpose(2,1,0)
    y=torch.tensor([[i,j,k] for i in range(4) for j in range(4) for k in range(4)])
    gold=m(torch.tensor([x]).expand(len(y),-1),y).squeeze(-1).prod(1).detach().numpy().reshape(4,4,4)
    np.testing.assert_allclose(p,gold,atol=2e-9,rtol=1e-7)
    assert audit(m.circuit(x,3,"strict"),m.cfg,3,"strict")["intermediate_output_measurements"]==0

def test_actual_streaming_circuit_reuse():
    from qiskit_aer import AerSimulator
    torch.manual_seed(8); m=StreamModel(Config(2,3,4)).double()
    x=[1,3,0,2]; steps=5
    qc=m.circuit(x,steps,"stream"); r=audit(qc,m.cfg,steps,"stream")
    assert r["logical_qubits"]==9 and r["output_resets"]==4 and r["memory_resets"]==0
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=1)
    counts=sim.run(qc,shots=2048,seed_simulator=19).result().get_counts()
    aer=np.zeros((steps,4))
    for key,n in counts.items():
        v=int(key.replace(" ",""),2)
        for j in range(steps): aer[j,(v>>(2*j))&3]+=n/2048
    samples=m.generate(torch.tensor([x]).expand(4096,-1),steps,seed=29).numpy()
    empirical=np.stack([np.bincount(samples[:,j],minlength=4)/len(samples) for j in range(steps)])
    assert np.max(abs(aer-empirical).sum(-1)/2)<.08
    assert abs(aer[0]-m.first(torch.tensor([x])).detach().numpy()[0]).sum()/2<.06
    # Pair correlations after register reuse, not only individual marginals.
    for j in range(steps-1):
        ap=np.zeros((4,4))
        for key,n in counts.items():
            v=int(key.replace(" ",""),2)
            ap[(v>>(2*j))&3,(v>>(2*(j+1)))&3]+=n/2048
        ep=np.bincount(samples[:,j]*4+samples[:,j+1],minlength=16).reshape(4,4)/len(samples)
        assert abs(ap-ep).sum()/2<.12

def test_full_byte_strict_and_long_stream():
    torch.set_num_threads(1); torch.manual_seed(3); m=StreamModel(Config(8,8,4096))
    # Actual 32-qubit circuit construction; no dense 32-qubit allocation.
    qc=m.circuit([65,32],3,"strict"); assert audit(qc,m.cfg,3,"strict")["logical_qubits"]==32
    with pytest.raises(ValueError): m.circuit([65,32],4,"strict")
    x=torch.randint(256,(1,4096))
    y=m.generate(x,512,12)
    assert y.shape==(1,512) and ((y>=0)&(y<256)).all()
    # Full-context encoding is not equivalent to suffix truncation.
    with torch.no_grad():
        assert not torch.allclose(m.initial(x),m.initial(x[:,-8:]))

def test_gradient_and_classical_matching():
    from dataclasses import replace
    cfg=Config(4,3,128); q=StreamModel(cfg); c=StreamModel(replace(cfg,kind="classical"))
    assert sum(p.numel() for p in q.parameters())==sum(p.numel() for p in c.parameters())
    x=torch.randint(16,(3,128)); y=torch.randint(16,(3,4))
    for m in (q,c):
        m.init_prior(y)
        p=m(x,y,all_probs=True); gold=m(x,y)
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p.sum(-1)),atol=2e-5,rtol=0)
        torch.testing.assert_close(p.gather(-1,y[...,None]),gold,atol=1e-6,rtol=1e-5)
        (-gold.log().mean()).backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())


def test_full_prompt_diagnostic():
    from fast_eval_qcenn32_v635 import prompts,evaluate
    items=[("piqa",{"id":i,"question":q,"choices":["cat","dog"],"gold":i}) for i,q in enumerate(["first question","second query"])]
    m=StreamModel(Config(8,3,32))
    for _,item in items:
        p=prompts(item)
        assert len({len(v) for v in p.values()})==1
        assert p["full_prompt"]!=p["question_blind"]
    r=evaluate(m,items,"cpu")
    assert r["overall"]["full_prompt"]["eligible"]==2
    assert r["overall"]["full_prompt"]["unique_encoded_contexts"]==2
