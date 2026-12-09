import numpy as np
import pytest
import torch
from qcenn_qml.qcoherent_byte import Config,ByteModel,audit

def test_width_no_other_and_parameter_match():
    q=ByteModel(Config())
    c=ByteModel(Config(kind="classical"))
    assert q.cfg.width==22 and q.cfg.vocab==256
    assert sum(p.numel() for p in q.parameters())==sum(p.numel() for p in c.parameters())
    assert audit(q.circuit([0,255,1,128]),16)["logical_qubits"]==22

def test_exact_joint_gray_rotations_and_gradients():
    from qiskit.quantum_info import Statevector
    torch.manual_seed(7); m=ByteModel(Config(2,2,3,2)).double()
    for x in ([0,1,3],[3,2,1]):
        q=m.circuit(x,measure=False)
        vec=Statevector.from_instruction(q).probabilities()
        p=np.zeros((4,4))
        for i,v in enumerate(vec): p[(i>>2)&3,i>>4]+=v
        np.testing.assert_allclose(p,m.joint(torch.tensor(x)).numpy(),atol=1e-9,rtol=1e-8)
    x=torch.tensor([[1,2,3],[2,1,0]]); y=torch.tensor([[2,3],[1,2]])
    p=m(x,y,all_probs=True); gold=m(x,y)
    assert torch.allclose(p.sum(-1),torch.ones_like(p.sum(-1)),atol=1e-8)
    assert torch.allclose(p.gather(-1,y[...,None]),gold,atol=1e-8)
    (-gold.log().mean()).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())

def test_classical_control():
    m=ByteModel(Config(2,2,3,1,"classical"))
    x=torch.tensor([[1,2,3],[3,2,1]]); y=torch.tensor([[0,1],[2,3]])
    m.init_prior(y)
    p=m(x,y,all_probs=True); q=m(x,y)
    assert torch.allclose(p.sum(-1),torch.ones_like(p.sum(-1)),atol=1e-6)
    assert torch.allclose(p.gather(-1,y[...,None]),q,atol=1e-6)
    (-q.log().mean()).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())

def test_actual_aer_and_echo():
    from qiskit_aer import AerSimulator
    from qiskit import QuantumCircuit
    m=ByteModel(Config(2,2,3,1))
    x=[1,3,2]; q=m.circuit(x); audit(q,4)
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=1)
    counts=sim.run(q,shots=4096,seed_simulator=42).result().get_counts()
    p=np.zeros((4,4))
    for k,n in counts.items():
        v=int(k,2); p[v&3,v>>2]=n/4096
    assert abs(p-m.joint(torch.tensor(x)).numpy()).sum()/2<.07
    u=m.circuit(x,measure=False); echo=QuantumCircuit(u.num_qubits,u.num_qubits)
    echo.compose(u,inplace=True); echo.compose(u.inverse(),inplace=True)
    echo.measure(range(u.num_qubits),range(u.num_qubits))
    assert sim.run(echo,shots=16,seed_simulator=42).result().get_counts()=={"0"*u.num_qubits:16}


def test_full_byte_batched_distribution():
    torch.manual_seed(29)
    m=ByteModel(Config(8,4,4,1))
    x=torch.tensor([[0,1,128,255],[255,33,12,10]])
    m.init_prior(torch.tensor([[65,66],[66,67],[10,32],[32,255]]))
    joint=m.joint_batch(x)
    assert joint.shape==(2,256,256)
    torch.testing.assert_close(joint.sum((1,2)),torch.ones(2),atol=2e-5,rtol=0)
    torch.testing.assert_close(joint[0],m.joint(x[0]),atol=1e-6,rtol=1e-5)
    y=torch.tensor([[65,66],[32,255]])
    p=m(x,y,all_probs=True)
    torch.testing.assert_close(p[:,0],joint.sum(2),atol=2e-5,rtol=1e-5)
    for i in range(2):
        conditional=joint[i,y[i,0]]/joint[i,y[i,0]].sum()
        torch.testing.assert_close(p[i,1],conditional,atol=2e-5,rtol=1e-5)


def test_eight_bit_gate_circuit_independent_aer_statevector():
    from qiskit_aer import AerSimulator
    torch.manual_seed(23)
    m=ByteModel(Config(8,2,2,1)).double()
    x=[65,32]
    qc=m.circuit(x,measure=False)
    qc.save_probabilities()
    sim=AerSimulator(method="statevector",max_parallel_threads=2)
    res=sim.run(qc).result()
    assert res.success
    v=np.asarray(res.data(0)["probabilities"])
    # Qiskit little-endian: latent bits low, byte 0 then byte 1.
    p=v.reshape(256,256,4).sum(-1).T
    np.testing.assert_allclose(p,m.joint(torch.tensor(x)).numpy(),atol=2e-9,rtol=1e-7)
