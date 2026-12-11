from types import SimpleNamespace

import numpy as np
import pytest
import torch
from qcenn_qml.quantum_decoder_v650 import QuantumDecoder
import run_qcenn_v650 as worker

def test_probability_validity_and_gradients():
    for vocab in (5,8,13,16,19):
        m=QuantumDecoder(vocab,3,layers=2,depth=2)
        x=torch.tensor([[0,1,2],[2,1,0]])
        y=torch.arange(vocab)[None,:].expand(2,-1)
        p=m(x,y).exp()
        torch.testing.assert_close(p.sum(1),torch.ones(2),atol=2e-6,rtol=0)
        (-m(x,y[:,:2]).mean()).backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
        s=m.decode_state(m.encode(x))
        assert int(m.sample(s,42).max())<vocab

def test_full_circuit_parity():
    from qiskit.quantum_info import Statevector
    for vocab in (5,8,13,16,19):
        m=QuantumDecoder(vocab,3,layers=2,depth=2).double()
        x=[0,1,2]
        p=m(torch.tensor([x]),torch.arange(vocab)[None,:]).exp().detach().numpy()[0]
        qc=m.circuit(x,measure=False)
        whole=Statevector.from_instruction(qc).data.reshape(1<<m.flag,1<<m.bits,1<<m.qubits)
        if m.flag: assert np.sum(abs(whole[1])**2)<1e-10
        state=whole[0]
        # Physical output wires carry generated MSB first, so reverse bits.
        raw=(abs(state)**2).sum(1)
        q=np.array([raw[int(f"{i:0{m.bits}b}"[::-1],2)] for i in range(1<<m.bits)])
        np.testing.assert_allclose(q[:vocab],p,atol=2e-6,rtol=1e-5)
        assert q[vocab:].sum()<1e-9

def test_progressive_bridge_removed():
    m=QuantumDecoder(13,3,layers=24,depth=2)
    x=torch.tensor([[0,1,2]]); y=torch.tensor([[4]])
    bridge=torch.zeros(1,3,3)
    for stage in range(25):
        assert torch.isfinite(m(x,y,bridge=bridge,replaced=stage)).all()
    # Final path does not use a bridge or teacher.
    assert torch.isfinite(m(x,y)).all()


def test_identity_insert():
    m=QuantumDecoder(13,3,layers=24,depth=2)
    with torch.no_grad(): m.layer_angles.zero_()
    s=m.encode(torch.tensor([[0,1,2]]))
    torch.testing.assert_close(m.decode_state(s),s)


@pytest.mark.parametrize("isolated", [False, True])
def test_full_aer_writes_json_report(tmp_path, monkeypatch, isolated):
    torch.manual_seed(7)
    model = QuantumDecoder(5, 3, layers=2, depth=2).eval()
    validation = {"ids": torch.tensor([[2, 3]]), "gold": torch.tensor([4])}
    monkeypatch.setattr(worker, "restore", lambda root, device: (model, {}))
    monkeypatch.setattr(worker, "load_cache", lambda root: ({}, {"validation": validation}))

    # Real verifier requires selection provenance even when restore is mocked.
    worker.dump(tmp_path / "selection.json", {"test_fixture": True})
    args = SimpleNamespace(root=tmp_path, threads=1, full_aer=True, shots=1024, seed=650)
    out = tmp_path
    if isolated:
        out = tmp_path / "isolated"
        args.verify_output = str(out)
        args.aer_method = "statevector"
        args.aer_device = "CPU"
        args.aer_memory_mb = 256
    worker.verify(args)

    report = worker.read(out / "circuit-report.json")
    segment = worker.read(out / "segment-report.json")
    assert report["selection_sha256"] == segment["selection_sha256"] == worker.sha(tmp_path / "selection.json")
    assert segment["segment_agreement"] is True
    assert segment["full_circuit_executed"] is False
    if isolated:
        assert not (tmp_path / "circuit-report.json").exists()
    assert report["segment_agreement"] is True
    assert report["full_circuit"]["executed"] is True
    assert report["full_circuit"]["agreement"] is True
    assert report["full_circuit"]["shots"] == 1024
    assert worker.sha(out / "quantum-next-token.qpy") == report["qpy_sha256"] == segment["qpy_sha256"]


def test_target_sampling_does_not_force_eos():
    import random
    positions=list(range(100))
    samples=[worker.sampled_target_positions(positions,random.Random(i),3) for i in range(1000)]
    eos=sum(99 in sample for sample in samples)
    assert all(len(sample)==3 for sample in samples)
    assert 10<eos<60
    assert worker.sampled_target_positions(positions,random.Random(1),3,True)==positions

def test_generation_reports_eos_and_uses_training_context(tmp_path,monkeypatch):
    model=QuantumDecoder(5,3,layers=2,depth=2).eval()
    seen=[]; sampled=iter([2,4])
    original_encode=model.encode
    def encode(ids=None,bridge=None):
        seen.append(ids.shape[1])
        return original_encode(ids,bridge)
    monkeypatch.setattr(model,"encode",encode)
    monkeypatch.setattr(model,"sample",lambda state,seed:torch.tensor([next(sampled)]))
    tok=SimpleNamespace(eos_token_id=4,decode=lambda ids,skip_special_tokens=True: " ".join(map(str,ids)))
    monkeypatch.setattr(worker,"restore",lambda root,device:(model,{"context":2}))
    monkeypatch.setattr(worker,"tokenizer",lambda root:tok)
    monkeypatch.setattr(worker,"chat",lambda tokenizer,prompt:[0,1,2,3])
    path=tmp_path/"trace.json"
    worker.generate(SimpleNamespace(root=tmp_path,device="cpu",prompt="test",engine="exact",
        new_tokens=10,seed=1,trace_output=str(path)))
    r=worker.read(path)
    assert r["finish"]=="eos" and r["generated_tokens"]==1 and r["generation_context"]==2
    assert r["trace"][-1]["token_id"]==4 and r["trace"][-1]["eos_probability"] is not None
    assert all(n==2 for n in seen)
