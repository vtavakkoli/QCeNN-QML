from types import SimpleNamespace

import numpy as np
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


def test_full_aer_writes_json_report(tmp_path, monkeypatch):
    torch.manual_seed(7)
    model = QuantumDecoder(5, 3, layers=2, depth=2).eval()
    validation = {"ids": torch.tensor([[2, 3]]), "gold": torch.tensor([4])}
    monkeypatch.setattr(worker, "restore", lambda root, device: (model, {}))
    monkeypatch.setattr(worker, "load_cache", lambda root: ({}, {"validation": validation}))

    worker.verify(SimpleNamespace(root=tmp_path, threads=1, full_aer=True, shots=1024, seed=650))

    report = worker.read(tmp_path / "circuit-report.json")
    assert report["segment_agreement"] is True
    assert report["full_circuit"]["executed"] is True
    assert report["full_circuit"]["agreement"] is True
    assert report["full_circuit"]["shots"] == 1024
    assert worker.sha(tmp_path / "quantum-next-token.qpy") == report["qpy_sha256"]
