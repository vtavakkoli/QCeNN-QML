"""V8.6 recurrent cellular memory, sequence objective and quantum parity."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qcenn_qml.quantum_diffusion_v810 import MASK,PAD
from qcenn_qml.quantum_diffusion_v860 import CellularDenoiser,VERSION
import run_qcenn_v860 as worker

def fixture(memory=4,passes=1,entangle=True,direct=True):
    torch.manual_seed(860)
    return CellularDenoiser(torch.randn(12,7),context=5,block=3,memory=memory,
        layers=1,controls=2,chunk=4,passes=passes,entangle=entangle,direct=direct)

def inputs():
    return torch.tensor([[PAD,0,1,3,4,MASK,2,MASK],[0,2,3,4,5,4,MASK,1]]),torch.tensor([0,1])

@pytest.mark.parametrize("memory,passes,entangle,direct",[
    (4,1,True,True),(4,2,True,True),(4,1,False,False),
    (8,1,True,True),(8,2,True,False),(12,1,True,True)])
def test_complete_marginal(memory,passes,entangle,direct):
    from qiskit.quantum_info import Statevector
    m=fixture(memory,passes,entangle,direct).double()
    with torch.no_grad():
        for param in m.parameters(): param.normal_(std=.4)
    x,p=inputs(); x=x[:1]; p=p[:1]
    enc=m.encode(x,p)
    y=torch.arange(m.vocab)
    expected=m.logprob(enc.expand(len(y),-1),y).exp().detach()
    qc=m.circuit(x,p,False)
    raw=Statevector.from_instruction(qc).probabilities(list(reversed(range(m.memory,m.qubits))))
    np.testing.assert_allclose(raw[:m.vocab],expected.numpy(),atol=2e-8,rtol=1e-6)
    assert raw[m.vocab:].sum()<1e-12
    assert abs(float(expected.sum())-1)<1e-10
    assert qc.num_qubits==memory+m.bits
    token,lp=m.beam(enc,16)
    assert int(token)==int(expected.argmax())
    torch.testing.assert_close(lp.exp()[0],expected.max())

@pytest.mark.parametrize("memory",[4,8,12])
def test_gradient_and_native_vocabulary(memory):
    m=fixture(memory); x,p=inputs()
    y=torch.tensor([2,9]); candidates=torch.tensor([[2,3,4],[9,1,7]])
    hard,lp,seq=m(x,p,y,x,p,candidates,x,p,y)
    torch.testing.assert_close(hard,m(x,p,y))
    torch.testing.assert_close(seq,hard)
    teacher=torch.tensor([[.4,.2,.1],[.5,.1,.05]])
    loss=-.45*hard.mean()+.35*worker.grouped_distillation_loss(lp,teacher)-.2*seq.mean()
    loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    enc=m.encode(x,p)
    sample,prob=m.sample(enc,torch.Generator().manual_seed(7))
    torch.testing.assert_close(prob,m(x,p,sample))
    m.bind(); torch.testing.assert_close(m.encode(x,p),enc)
    m.train(); assert m.lookup is None
    assert worker.architecture(VERSION) is CellularDenoiser

def dataset():
    return {"prompt":torch.tensor([[PAD,0,1,2,3],[0,1,2,3,4],[PAD,0,5,6,7]]),
        "answer":torch.tensor([[4,5,6],[1,2,PAD],[8,9,PAD]]),
        "source":torch.tensor([0,0,1])}

def test_sequence_and_contrast_batches():
    d=dataset(); g=torch.Generator().manual_seed(860)
    x,p,y=worker.sequence_batch(d,3,g)
    assert bool((x[:,5:].gather(1,p[:,None])==MASK).all())
    assert bool((y>=0).all())
    assert all(bool((row[5+j+1:]==MASK).all()) for row,j in zip(x,p))
    first=worker.first_blocks(d); assert first.tolist()==[0,2]
    x,p,y,group=worker.contrast_batch(d,first,3,g); n=len(group)
    assert torch.equal(p[:n],p[n:]) and torch.equal(y[:n],y[n:])
    assert bool((x[:,5:]==MASK).all())
    assert bool((x[:n,:5]!=x[n:,:5]).any(1).all())
    assert worker.contrast_loss(torch.zeros(2*n),group,3,.15).item()==pytest.approx(.15)
    assert worker.contrast_loss(torch.cat((torch.ones(n),torch.zeros(n))),group,3,.15).item()==0

def test_model_rollin_does_not_unmask_gold():
    m=fixture(); x,p=inputs()
    result,n=worker.model_rollin(m,x,p,5,1.,torch.Generator().manual_seed(9))
    assert n==2
    assert torch.equal(x[:,:5],result[:,:5])
    assert torch.equal(x[:,5:]==MASK,result[:,5:]==MASK)
    assert bool((result[:,5:].gather(1,p[:,None])==MASK).all())

def test_measured_terminal():
    m=fixture().bind(); x,p=inputs()
    a=SimpleNamespace(threads=1,shots=2048,aer_device="CPU",aer_memory_mb=512)
    _,rows=worker.measured_batch(m,x,p,a,860)
    for i,r in enumerate(rows):
        counts=r["counts"]
        assert sum(counts.values())==2048 and max(counts)<m.vocab
        assert counts==r["raw_code_counts"]
        actual=torch.tensor([counts.get(j,0)/2048 for j in range(m.vocab)])
        expected=m.logprob(m.encode(x[i:i+1],p[i:i+1]).expand(m.vocab,-1),torch.arange(m.vocab)).exp()
        assert (actual-expected).abs().sum()<.16
        qc=m.circuit(x[i:i+1],p[i:i+1])
        assert all(ins.operation.name!="measure" for ins in qc.data[:-m.bits])
        assert [ins.operation.name for ins in qc.data[-m.bits:]]==["measure"]*m.bits
