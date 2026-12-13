"""Quantum-first V8.9: exact contraction, all native IDs, gate export."""
import math
import os
import pytest
import torch
from qcenn_qml.quantum_diffusion_v890 import QuantumFirst89,VOCAB,REGISTERS,LINKS
from qcenn_qml.quantum_diffusion_v810 import MASK,PAD

def fixture(linked=True,entangle=True):
    torch.manual_seed(890)
    m=QuantumFirst89(torch.randn(VOCAB,5),context=5,block=3,chunk=4,passes=2,linked=linked,entangle=entangle)
    x=torch.tensor([[PAD,0,1,3,4,MASK,2,MASK],[0,2,3,4,5,4,MASK,1]])
    p=torch.tensor([0,1])
    return m,x,p

@pytest.mark.parametrize("linked",[True,False])
@pytest.mark.parametrize("entangle",[True,False])
def test_native_marginal(linked,entangle):
    m,x,p=fixture(linked,entangle)
    m.initialize_prior(torch.tensor([0,2,49151,7,2,3,210,210,PAD]),.1)
    enc=m.encode(x,p)
    mass,cond,shift=m.components(enc)
    torch.testing.assert_close(mass.sum(-1),torch.ones(2),atol=2e-6,rtol=0)
    torch.testing.assert_close(cond.sum(-1),torch.ones_like(cond[...,0]),atol=2e-6,rtol=0)
    full=m.full(enc[:1])
    assert full.shape==(VOCAB,) and (full>=0).all() and torch.isfinite(full).all()
    assert abs(float(full.sum())-1)<3e-6
    gold=torch.tensor([[0,15,16,4095,4096,49151,4,23456]])
    torch.testing.assert_close(m.many(enc[:1],gold).exp()[0],full[gold[0]],atol=1e-8,rtol=1e-5)
    y,lp=m.mode(enc[:1]); assert y.item()==int(full.argmax())
    torch.testing.assert_close(lp.exp(),full[y])
    y,lp=m.beam(enc,32)
    assert ((y>=0)&(y<VOCAB)).all()
    torch.testing.assert_close(lp,m.logprob(enc,y))
    y,lp=m.sample(enc,torch.Generator().manual_seed(7))
    assert ((y>=0)&(y<VOCAB)).all()
    torch.testing.assert_close(lp,m.logprob(enc,y))

def test_independent_explicit_route_sum():
    # Directly enumerate every 16**4 local hidden configuration, rather than
    # using the production 16-path variable elimination.
    m,x,p=fixture()
    m.double(); x=x[:1]; p=p[:1]
    enc=m.encode(x,p); mass,cond,shift=m.components(enc)
    diff=torch.arange(16); h=torch.arange(4096)
    local=(h[:,None]>>(3*torch.arange(4)))&7
    total=0.
    token=12345; prev=0
    banks=[]
    for g in range(4):
        nib=(token>>(12-4*g))&15
        banks.append(m.bank(g,torch.tensor([[prev]]),shift)[0,0,:,nib])
        prev=nib
    for d in range(16):
        raw=[(d>>g)&1 for g in range(4)]
        linked=raw.copy()
        for u,v in LINKS: linked[v]^=linked[u]
        weight=mass[0,d].expand(len(h))
        for g in range(4):
            q=local[:,g]
            weight=weight*cond[0,g,raw[g],q]*banks[g][q+8*linked[g]]
        total=total+weight.sum()
    torch.testing.assert_close(total,m.logprob(enc,torch.tensor([token])).exp()[0],atol=1e-12,rtol=1e-9)

def test_gradients_and_binding():
    m,x,p=fixture(); y=torch.tensor([2,49151]); targets=torch.tensor([[2,3,4],[49151,1,7]])
    hard,kd,seq=m(x,p,y,x,p,targets,x,p,y)
    loss=-.45*hard.mean()-.35*kd.mean()-.20*seq.mean()
    loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    enc=m.encode(x,p).detach()
    m.bind(); torch.testing.assert_close(m.encode(x,p),enc,rtol=1e-5,atol=1e-6)
    m.train(); assert m.lookup is None
    with pytest.raises(ValueError): m.encode(x,1-p)
    with pytest.raises(ValueError): m(x,p,torch.tensor([0,VOCAB]))

def test_circuit_terminal_measurements_and_control_wires():
    pytest.importorskip("qiskit")
    m,x,p=fixture()
    qc=m.circuit(x[:1],p[:1])
    assert qc.num_qubits==32 and qc.num_clbits==16
    assert [ins.operation.name for ins in qc.data[-16:]]==["measure"]*16
    assert all(ins.operation.name!="measure" for ins in qc.data[:-16])
    assert len(set(m.read_wires))==16
    assert set(m.read_wires).isdisjoint(REGISTERS["output"])
    for q in m.read_wires:
        assert any(q in [qc.find_bit(w).index for w in ins.qubits[1:]]
                   and ins.operation.name.startswith("ucr") for ins in qc.data)

@pytest.mark.skipif(os.environ.get("V890Q_AER")!="1",reason="Opt-in expensive 32-wire native MPS integration")
def test_full_native_mps_marginal():
    import numpy as np
    from run_qcenn_v870 import mps_output
    from qcenn_qml.quantum_diffusion_v870 import QuantumDiffusion87
    m,x,p=fixture(); m.double()
    qc=QuantumDiffusion87.compile(m.circuit(x[:1],p[:1],False))
    got=mps_output(qc,QuantumDiffusion87.simulator(2))
    expected=m.full(m.encode(x[:1],p[:1])).numpy()
    assert abs(got.sum()-1)<1e-6
    assert np.abs(got[VOCAB:]).sum()<1e-8
    assert np.abs(got[:VOCAB]-expected).sum()/2<1e-5

def test_curriculum_and_reference_metric():
    import run_qcenn_v890_quantum as w
    d={"source":torch.tensor([0,0,1,2]),"answer":torch.tensor([[1,2,3],[4,9,PAD],[8,9,PAD],[1,2,3]])}
    short=w.short_targets(d,9,3)
    assert short.tolist()==[[2,0],[2,1]]
    all_targets=(d["answer"]>=0).nonzero()
    draw=w.curriculum_draw(all_targets,short,32,1,100,True,torch.Generator().manual_seed(1))
    assert len(draw)==32 and int((draw[:,0]==2).sum())>=24
    assert w.reference_f1([1,1,2],[1,2,3])==pytest.approx(2/3)
