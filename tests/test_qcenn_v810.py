import json
from types import SimpleNamespace
import pytest
import torch
import numpy as np
from qcenn_qml.quantum_diffusion_v810 import QuantumDenoiser,MASK,PAD
from qcenn_qml.diffusion_data_v810 import corrupt,make_blocks,target_index,split_rows,fixed_inputs
import run_qcenn_v810 as worker

def fixture_model(vocab=12,**kw):
    torch.manual_seed(810)
    return QuantumDenoiser(torch.randn(vocab,7),context=3,block=3,memory=3,layers=2,controls=2,**kw)
def fixtures():
    return torch.tensor([[PAD,0,1,MASK,2,MASK],[0,2,3,4,MASK,1]]),torch.tensor([0,1])

def test_normalized_probabilities_gradients_and_binding():
    m=fixture_model(); x,p=fixtures()
    for i in range(len(x)):
        y=torch.arange(m.vocab)
        state=m.encode(x[i:i+1],p[i:i+1]).expand(len(y),-1)
        prob=m.logprob(state,y).exp()
        torch.testing.assert_close(prob.sum(),torch.tensor(1.),rtol=0,atol=2e-6)
    loss=-m(x,p,torch.tensor([4,8])).mean(); loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    with torch.no_grad():
        a=m(x,p,torch.tensor([4,8])); m.bind(); b=m(x,p,torch.tensor([4,8]))
    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
    s=m.encode(x,p)
    token,lp=m.sample(s,torch.Generator().manual_seed(7))
    torch.testing.assert_close(lp,m.logprob(s,token),rtol=1e-5,atol=2e-6)
    y,v=m.beam(s,64)
    assert bool((y<m.vocab).all())
    torch.testing.assert_close(v,m.logprob(s,y),rtol=1e-5,atol=2e-6)

@pytest.mark.parametrize("passes",[1,2])
@pytest.mark.parametrize("entangle",[False,True])
def test_circuit_exact_full_vocab_parity(passes,entangle):
    from qiskit.quantum_info import Statevector
    m=fixture_model(passes=passes,entangle=entangle).double()
    x,p=fixtures(); x=x[:1]; p=p[:1]
    y=torch.arange(m.vocab); s=m.encode(x,p).expand(len(y),-1)
    expected=m.logprob(s,y).exp().detach().numpy()
    qc=m.circuit(x,p,False)
    sv=Statevector.from_instruction(qc).data.reshape(1<<m.bits,1<<m.memory)
    raw=(abs(sv)**2).sum(1)
    ordered=np.array([raw[int(f"{i:0{m.bits}b}"[::-1],2)] for i in range(1<<m.bits)])
    np.testing.assert_allclose(ordered[:m.vocab],expected,atol=1e-7,rtol=1e-5)
    assert ordered[m.vocab:].sum()<1e-9
    assert qc.num_qubits==m.qubits

def test_mask_policy_no_target_or_padding_leak():
    d={"prompt":torch.tensor([[PAD,0,1]]),"answer":torch.tensor([[4,5,PAD]])}
    ix=target_index(d)
    x,p,y=corrupt(d,ix,"ar",torch.Generator().manual_seed(7))
    assert x.tolist()==[[PAD,0,1,MASK,MASK,MASK],[PAD,0,1,4,MASK,MASK]]
    x,p,y=corrupt(d,ix,"diffusion",torch.Generator().manual_seed(7),full_mask_fraction=1.,causal_fraction=0.)
    assert bool((x[:,3:]==MASK).all())
    assert y.tolist()==[4,5]
    for i in range(20):
        x,p,y=corrupt(d,ix,"diffusion",torch.Generator().manual_seed(i))
        assert bool((x[:,3:].gather(1,p[:,None])==MASK).all())
        assert bool((x[:,-1]==MASK).all())
    with pytest.raises(ValueError): corrupt(d,torch.tensor([[0,2]]),"ar",torch.Generator())

def test_splits_eos_and_truncation(tmp_path):
    p=tmp_path/"data.jsonl"
    p.write_text("".join(json.dumps({"instruction":f"q{i}","response":"a"})+"\n" for i in range(8)))
    rows=split_rows(p,4,2,2,810)
    assert len({q for group in rows.values() for q,_ in group})==8
    class Tok:
        eos_token_id=9
        def apply_chat_template(self,*a,**kw): return "p"
        def encode(self,s,**kw): return [1,2,3] if s=="long" else [1]
    d=make_blocks([("q","a"),("p","long")],Tok(),3,2,2)
    assert int((d["answer"]==9).sum())==1 and d["truncated_answers"]==1

def test_generation_uses_bidirectional_schedule_and_stops(monkeypatch):
    m=fixture_model()
    class Tok:
        eos_token_id=9
        def apply_chat_template(self,*a,**kw): return "p"
        def encode(self,s,**kw): return [1,2]
        def decode(self,ids,**kw): return str(ids)
    def predict(model,history,answer,positions,a,rng,seed):
        return [9 if p==1 else 4 for p in positions],[{} for p in positions]
    monkeypatch.setattr(worker,"predict",predict)
    a=SimpleNamespace(seed=7,new_tokens=6,rounds=2,refine=0,engine="sample")
    r=worker.generate(m,Tok(),"p",a,"diffusion")
    assert r["finish"]=="eos" and r["output_ids"]==[4] and r["quantum_calls"]==3

def test_measured_terminal_shots():
    m=fixture_model().bind(); x,p=fixtures()
    a=SimpleNamespace(threads=1,shots=256)
    token,r=worker.measured(m,x[:1],p[:1],a,810)
    assert 0<=token<m.vocab and sum(r["counts"].values())==256 and r["logical_qubits"]==m.qubits


def test_measured_parallel_position_batch():
    m=fixture_model().bind(); x,p=fixtures()
    a=SimpleNamespace(threads=2,shots=256,aer_device="CPU",aer_memory_mb=512)
    tokens,rows=worker.measured_batch(m,x,p,a,810)
    assert len(tokens)==len(rows)==2
    assert all(0<=y<m.vocab for y in tokens)
    assert all(sum(r["counts"].values())==256 for r in rows)
    assert all(r["batch_size"]==2 for r in rows)
