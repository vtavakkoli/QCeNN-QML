"""V8.4 codebook, four-route circuit, training objective and measurement tests."""
from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
import torch
from qcenn_qml.quantum_diffusion_v810 import MASK,PAD
from qcenn_qml.quantum_diffusion_v840 import HierarchicalDenoiser,vocabulary_codes,VERSION
import run_qcenn_v840 as worker

def fixture(codebook="semantic",route_bits=2,entangle=True):
    torch.manual_seed(840)
    return HierarchicalDenoiser(torch.randn(12,7),context=3,block=3,memory=3,layers=2,
        controls=2,route_bits=route_bits,codebook=codebook,entangle=entangle)

def inputs():
    return torch.tensor([[PAD,0,1,MASK,2,MASK],[0,2,3,4,MASK,1]]),torch.tensor([0,1])

def test_codebook_deterministic_bijection():
    e=torch.randn(48,9)
    native=vocabulary_codes(e,"native"); semantic=vocabulary_codes(e,"semantic")
    assert torch.equal(native,torch.arange(48))
    assert torch.equal(semantic.sort().values,native)
    assert torch.equal(semantic,vocabulary_codes(e,"semantic"))
    m=fixture(); assert torch.equal(m.token_to_code[m.code_to_token],torch.arange(12))

@pytest.mark.parametrize("kind",["native","semantic"])
@pytest.mark.parametrize("route",[1,2])
@pytest.mark.parametrize("entangle",[False,True])
def test_statevector_full_marginal(kind,route,entangle):
    from qiskit.quantum_info import Statevector
    m=fixture(kind,route,entangle).double()
    with torch.no_grad():
        for param in m.parameters(): param.normal_(std=.55)
    for x,p in zip(*inputs()):
        x,p=x[None],p[None]
        qc=m.circuit(x,p,False)
        raw=Statevector.from_instruction(qc).probabilities(list(reversed(range(m.memory,m.qubits))))
        y=torch.arange(m.vocab)
        expected=m.logprob(m.encode(x,p).expand(len(y),-1),y).exp().detach()
        np.testing.assert_allclose(raw[m.token_to_code.numpy()],expected.numpy(),atol=2e-9,rtol=1e-6)
        assert raw[m.vocab:].sum()<1e-12
        assert abs(float(expected.sum())-1)<1e-10
        token,lp=m.beam(m.encode(x,p),16)
        assert int(token)==int(expected.argmax())
        torch.testing.assert_close(lp.exp()[0],expected.max())

def test_gradient_and_distillation_objective():
    m=fixture(); x,p=inputs()
    y=torch.tensor([2,9]); candidates=torch.tensor([[2,3,4],[9,1,7]])
    teacher=torch.tensor([[.4,.2,.1],[.5,.1,.05]])
    hard,lp=m(x,p,y,x,p,candidates)
    direct=torch.stack([m(x,p,candidates[:,j]) for j in range(3)],1)
    torch.testing.assert_close(lp,direct)
    loss=-.65*hard.mean()+.35*worker.grouped_distillation_loss(lp,teacher)
    loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    v=torch.tensor([[.25,.25]]).log()
    assert worker.grouped_distillation_loss(v,torch.tensor([[.25,.25]])).item()==pytest.approx(1.03972077)
    assert worker.architecture(VERSION) is HierarchicalDenoiser

def test_sampling_binding_and_mask():
    m=fixture(); x,p=inputs()
    enc=m.encode(x,p); y,lp=m.sample(enc,torch.Generator().manual_seed(7))
    torch.testing.assert_close(lp,m(x,p,y))
    m.bind(); torch.testing.assert_close(m.encode(x,p),enc)
    with pytest.raises(ValueError): m.encode(x,1-p)
    with pytest.raises(ValueError): m(x,p,torch.tensor([1,12]))
    corrupted=worker.replace_visible(x,3,1.,m.vocab,torch.Generator().manual_seed(8))
    assert torch.equal(corrupted[:,:3],x[:,:3])
    assert torch.equal(corrupted[:,3:]==MASK,x[:,3:]==MASK)
    assert bool((corrupted[:,3:].gather(1,p[:,None])==MASK).all())

def test_aer_static_code_decode():
    m=fixture().bind(); x,p=inputs()
    cfg=SimpleNamespace(threads=1,shots=4096,aer_device="CPU",aer_memory_mb=512)
    _,rows=worker.measured_batch(m,x,p,cfg,840)
    for i,r in enumerate(rows):
        assert sum(r["counts"].values())==sum(r["raw_code_counts"].values())==4096
        assert {int(m.code_to_token[c]):v for c,v in r["raw_code_counts"].items()}==r["counts"]
        pobs=torch.tensor([r["counts"].get(j,0)/4096 for j in range(m.vocab)])
        state=m.encode(x[i:i+1],p[i:i+1]).expand(m.vocab,-1)
        ref=m.logprob(state,torch.arange(m.vocab)).exp()
        assert (pobs-ref).abs().sum()<.12
        qc=m.circuit(x[i:i+1],p[i:i+1])
        assert all(ins.operation.name!="measure" for ins in qc.data[:-m.bits])
        assert [ins.operation.name for ins in qc.data[-m.bits:]]==["measure"]*m.bits

def test_sentence_metrics_not_semantic_grading():
    a=worker.sentence_metrics(" intelligence intelligence?",[1,1,2],[1,2,3])
    assert not a["sentence_like"] and a["novel_token_fraction"]==0
    b=worker.sentence_metrics("This is a short test sentence.",[1,2,3,4,5],[1,2])
    assert b["sentence_like"] and b["novel_token_fraction"]==.6
