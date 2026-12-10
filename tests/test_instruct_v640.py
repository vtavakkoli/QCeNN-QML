import torch
import numpy as np
from qcenn_qml.instruct_v640 import Adapter

def test_shape_and_grad():
    q=Adapter(16,4,"quantum"); c=Adapter(16,4,"classical")
    assert sum(p.numel() for p in q.parameters())==sum(p.numel() for p in c.parameters())
    x=torch.randn(2,3,16)
    for m in (q,c):
        y=m(x); assert y.shape==x.shape
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_exact_circuit():
    from qiskit.quantum_info import Statevector
    q=Adapter(16,4); a=q.angles(torch.randn(1,16))[0]
    p=Statevector.from_instruction(q.circuit(a)).probabilities()
    expected=p@np.array([[1-2*((i>>j)&1) for j in range(4)] for i in range(16)])
    np.testing.assert_allclose(q.features(a[None])[0].detach().numpy(),expected,atol=2e-6)
