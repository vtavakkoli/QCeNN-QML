import math
import numpy as np
import pytest
import torch
from qcenn_qml.qcoherent_student import Config,Student,audit

def test_width_contract():
    c=Config()
    assert c.width==30 and c.vocab==64
    with pytest.raises(ValueError): Config(6,8,3,2)
    m=Student(c)
    qc=m.circuit([0,63])
    assert audit(qc,12)["logical_qubits"]==30

def test_exact_statevector_joint_and_gradients():
    from qiskit.quantum_info import Statevector
    torch.manual_seed(7)
    m=Student(Config(2,2,2,1)).double()
    for context in ([0,0],[1,2],[3,3]):
        q=m.circuit(context,measure=False)
        v=Statevector.from_instruction(q).probabilities()
        p=np.zeros((4,4))
        for i,a in enumerate(v):
            f=(i>>6)&3; s=(i>>8)&3
            p[f,s]+=a
        exact=m.joint_two(torch.tensor(context)).numpy()
        np.testing.assert_allclose(p,exact,rtol=1e-8,atol=1e-10)
    x=torch.tensor([[1,2],[2,1]]); y=torch.tensor([[2,3],[1,2]])
    p=m(x,y)
    assert torch.allclose(p.sum(-1),torch.ones_like(p.sum(-1)))
    loss=-p.gather(-1,y[...,None]).log().mean()
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())

def test_aer_measurement_distribution():
    from qiskit_aer import AerSimulator
    torch.manual_seed(17)
    m=Student(Config(2,2,2,1))
    context=[1,3]; qc=m.circuit(context)
    audit(qc,4)
    counts=AerSimulator(method="matrix_product_state",max_parallel_threads=1).run(qc,shots=4096,seed_simulator=42).result().get_counts()
    p=np.zeros((4,4))
    for code,n in counts.items():
        i=int(code,2); p[i&3,i>>2]=n/4096
    expected=m.joint_two(torch.tensor(context)).numpy()
    assert np.abs(p-expected).sum()/2<.06
    assert np.count_nonzero(p)>4

def test_default_width_aer_terminal():
    from qiskit_aer import AerSimulator
    # Fixed initial angles, NOT a trained model quality claim.
    torch.manual_seed(8); m=Student(Config())
    q=m.circuit([7,29])
    a=audit(q,12)
    assert a["logical_qubits"]==30 and a["intermediate_measurements"]==0
    counts=AerSimulator(method="matrix_product_state",max_parallel_threads=2,mps_sample_measure_algorithm="mps_apply_measure").run(q,shots=128,seed_simulator=8).result().get_counts()
    assert sum(counts.values())==128
