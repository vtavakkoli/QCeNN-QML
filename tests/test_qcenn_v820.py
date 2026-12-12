"""V8.2 probability, circuit and data integrity regressions."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qcenn_qml.quantum_diffusion_v810 import QuantumDenoiser,MASK,PAD
from qcenn_qml.quantum_diffusion_v820 import QuantumPointerDenoiser
import run_qcenn_v820 as worker

def model(p=2,seed=820,**kwargs):
    torch.manual_seed(seed)
    return QuantumPointerDenoiser(torch.randn(12,7),context=4,block=3,memory=3,layers=2,controls=2,pointer_bits=p,**kwargs)
def inputs():
    return torch.tensor([[PAD,3,3,5,MASK,2,MASK],[0,2,3,4,2,MASK,1]]),torch.tensor([0,1])

@pytest.mark.parametrize("p",[0,2,3])
def test_normalization_sampling_and_gradients(p):
    m=model(p); x,t=inputs()
    s=m.encode(x[:1],t[:1])
    y=torch.arange(m.vocab)
    full=m.expand_state(s,len(y))
    prob=m.logprob(full,y).exp()
    torch.testing.assert_close(prob.sum(),torch.tensor(1.),rtol=0,atol=2e-6)
    loss=-m(x,t,torch.tensor([3,8])).mean(); loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    s=m.encode(x,t)
    g=torch.Generator().manual_seed(7); y,lp=m.sample(s,g)
    torch.testing.assert_close(lp,m.logprob(s,y),rtol=1e-5,atol=2e-6)
    y,lp=m.beam(s,64)
    torch.testing.assert_close(lp,m.logprob(s,y),rtol=1e-5,atol=2e-6)
    before=m(x,t,torch.tensor([3,8])).detach(); m.bind()
    torch.testing.assert_close(m(x,t,torch.tensor([3,8])),before,rtol=1e-5,atol=2e-6)

@pytest.mark.parametrize("p",[0,2,3])
def test_complete_circuit_probabilities(p):
    from qiskit.quantum_info import Statevector
    m=model(p).double(); x,t=inputs(); x=x[:1]; t=t[:1]
    expected=m.logprob(m.expand_state(m.encode(x,t),m.vocab),torch.arange(m.vocab)).exp().detach().numpy()
    qc=m.circuit(x,t,False)
    sv=Statevector.from_instruction(qc).data
    extra=1<<(p+1) if p else 1
    state=sv.reshape(extra,1<<m.bits,1<<m.memory)
    if p: assert np.sum(abs(state[1<<p:])**2)<1e-9
    raw=(abs(state)**2).sum((0,2))
    actual=np.array([raw[int(f"{i:0{m.bits}b}"[::-1],2)] for i in range(1<<m.bits)])
    np.testing.assert_allclose(actual[:m.vocab],expected,atol=2e-7,rtol=2e-5)
    assert actual[m.vocab:].sum()<1e-9
    assert qc.num_qubits==m.qubits

def test_copy_routes_are_fixed_and_duplicates_add():
    m=model(3)
    x,t=inputs()
    source=m.source_ids(x)
    assert source[0].tolist()==[5,3,3,5,5,5,5]
    assert source[1].tolist()==[4,3,2,0,4,4,4]
    state=m.encode(x[:1],t[:1]); routes=m.routes(state)
    assert routes.shape==(1,8,8)
    torch.testing.assert_close(routes.square().sum(),torch.tensor(1.),atol=2e-6,rtol=0)
    target=torch.tensor([5])
    gen=QuantumDenoiser.logprob(m,routes[:,0],target).exp()
    copy=(routes[:,1:].square().sum(-1)*(source[:1]==5)).sum(1)
    torch.testing.assert_close(m.logprob(state,target).exp(),gen+copy,rtol=1e-5,atol=2e-6)

def test_pointer_off_matches_base_model():
    m=model(0); base=QuantumDenoiser(m.embedding,context=4,block=3,memory=3,layers=2,controls=2)
    base.load_state_dict(m.state_dict()); x,t=inputs(); y=torch.tensor([3,8])
    torch.testing.assert_close(m(x,t,y),base(x,t,y))

def test_aer_measured_pointer():
    m=model(2).bind(); x,t=inputs()
    cfg=SimpleNamespace(threads=1,shots=256,aer_device="CPU",aer_memory_mb=512)
    y,r=worker.measured(m,x[:1],t[:1],cfg,820)
    assert 0<=y<m.vocab and sum(r["counts"].values())==256 and r["logical_qubits"]==m.qubits

def test_grouped_composition_split(tmp_path):
    import runpy
    from pathlib import Path
    records=runpy.run_path(str(Path(__file__).resolve().parents[1]/"examples/v820_composition.py"))["records"]
    rows=records(); path=tmp_path/"pairs.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    groups={}
    for r in rows:
        if r["group"] in groups: assert groups[r["group"]]==r["split"]
        groups[r["group"]]=r["split"]
    parts=worker.grouped_composition_split(path,192,32,32)
    assert len({q for part in parts.values() for q,_ in part})==256
    rows[0]["split"]="test" if rows[0]["split"]!="test" else "train"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError): worker.grouped_composition_split(path,192,32,32)

def test_confidence_schedule_only_reveals_proposed_tokens(monkeypatch):
    m=model(2); seen=[]
    class Tok:
        eos_token_id=9
        def apply_chat_template(self,*a,**kw): return "p"
        def encode(self,s,**kw): return [1,2]
        def decode(self,ids,**kw): return str(ids)
    def predict(m,history,answer,positions,a,rng,seed):
        seen.append((list(answer),list(positions)))
        return [9 if p==2 else 4+p for p in positions],[{"log_probability":-float(p)} for p in positions]
    monkeypatch.setattr(worker,"predict",predict)
    a=SimpleNamespace(seed=7,new_tokens=6,rounds=3,refine=0,engine="beam",schedule="confidence")
    r=worker.generate(m,Tok(),"p",a,"diffusion")
    assert r["finish"]=="eos" and r["output_ids"]==[4,5]
    assert r["quantum_calls"]==6
    assert seen[1][0][0]==4 and seen[1][1]==[1,2]


@pytest.mark.parametrize("route",[0,1,2,3])
def test_forced_quantum_route(route):
    # A limiting unitary parameter configuration verifies the copy operation
    # itself; it is not evidence that a trained model learns this routing.
    m=model(2).double()
    x,t=inputs(); x=x[:1]; t=t[:1]
    with torch.no_grad():
        m.pointer_head.zero_(); m.pointer_position.zero_(); m.pointer_bias.zero_()
        first=(route>>1)&1; second=route&1
        m.pointer_bias[0,0]=first*np.pi
        m.pointer_bias[1,first]=second*np.pi
    state=m.encode(x,t); y=torch.arange(m.vocab)
    p=m.logprob(m.expand_state(state,m.vocab),y).exp().detach()
    if route==0:
        ref=QuantumDenoiser.logprob(m,state[0].expand(m.vocab,-1),y).exp().detach()
    else:
        ref=torch.zeros_like(p); ref[int(state[1][0,route-1])]=1.
    torch.testing.assert_close(p,ref,atol=2e-7,rtol=1e-5)
    from qiskit.quantum_info import Statevector
    qc=m.circuit(x,t,False)
    raw=(abs(Statevector.from_instruction(qc).data.reshape(8,1<<m.bits,1<<m.memory))**2).sum((0,2))
    actual=np.array([raw[int(f"{i:0{m.bits}b}"[::-1],2)] for i in range(1<<m.bits)])
    np.testing.assert_allclose(actual[:m.vocab],ref.numpy(),atol=2e-7,rtol=1e-5)
    assert actual[m.vocab:].sum()<1e-9
