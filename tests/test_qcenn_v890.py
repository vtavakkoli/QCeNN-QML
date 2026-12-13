"""Internal branch parity, gradients, conversion boundaries, and measured features."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from qcenn_qml.hybrid_v890 import QuantumBranch,MixedMLP,install,mode,export,restore

@pytest.mark.parametrize("q",[3,4,6])
def test_exact_gate_parity(q):
    from qiskit.quantum_info import Statevector
    torch.manual_seed(890)
    m=QuantumBranch(12,q,2)
    a=m.angles(torch.randn(4,12))
    z=m.exact(a)
    for i,angle in enumerate(a):
        sv=Statevector.from_instruction(m.circuit(angle)).probabilities()
        ref=torch.tensor(sv,dtype=z.dtype)@m.features_z
        torch.testing.assert_close(z[i],ref,atol=2e-6,rtol=1e-5)
    z.sum().backward()
    assert m.down.weight.grad is not None and torch.isfinite(m.down.weight.grad).all()

@pytest.mark.parametrize("kind",["quantum","classical"])
def test_branch_replacement_and_gradient(kind):
    torch.manual_seed(890)
    orig=nn.Sequential(nn.Linear(12,24),nn.SiLU(),nn.Linear(24,12))
    m=MixedMLP(orig,12,4,2,kind,.2)
    x=torch.randn(2,7,12)
    y=orig(x); z=m.branch(x)
    torch.testing.assert_close(m(x),.8*y+.2*z)
    with mode([m],"base"): torch.testing.assert_close(m(x),y)
    with mode([m],"removed"): torch.testing.assert_close(m(x),.8*y)
    assert m.mode=="hybrid"
    m.capture=True; out=m(x); (out.square().mean()+m.fit).backward()
    assert all(p.grad is None for p in orig.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.branch.parameters())

def test_install_export_restore():
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.model=nn.Module()
            self.model.layers=nn.ModuleList([nn.Module() for _ in range(3)])
            for l in self.model.layers: l.mlp=nn.Linear(12,12)
            self.config=SimpleNamespace(hidden_size=12)
    m=Model(); w=install(m,[0,2],4,2,"quantum",.1)
    assert isinstance(m.model.layers[0].mlp,MixedMLP) and not isinstance(m.model.layers[1].mlp,MixedMLP)
    x=torch.randn(3,12); expected=w[0](x).detach()
    state=[{k:v.clone() for k,v in s.items()} for s in export(w)]
    with torch.no_grad(): w[0].branch.up.weight.zero_()
    restore(w,state); torch.testing.assert_close(w[0](x),expected)
    with pytest.raises(ValueError): install(m,[0],4)

def test_actual_aer_measurement():
    m=QuantumBranch(12,4,2); m.shots=8192; m.aer_threads=1
    a=m.angles(torch.randn(2,12))
    measured=m.measured(a); exact=m.exact(a)
    assert m.calls==2
    assert (measured-exact).abs().max()<.07
