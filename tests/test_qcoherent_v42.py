import itertools
import random
import pytest
import torch

from qcenn_qml.reversible_integer import compile_signed_mac,run_basis_mac,circuit
from qcenn_qml.qcoherent_full import StaticArithmetic,affine_update


@pytest.mark.parametrize("bits",[2,3,4])
def test_exact_signed_mac_all_codes(bits):
    p=compile_signed_mac(bits,2*bits+1)
    lo=-(1<<(bits-1)); hi=1<<(bits-1)
    for a,b in itertools.product(range(lo,hi),repeat=2):
        for c in (-3,0,5):
            out,clean=run_basis_mac(p,a,b,c)
            assert clean and out==(a*b+c)&((1<<p.accumulator_bits)-1)


@pytest.mark.parametrize("bits",[8,12,16,24])
def test_signed_mac_larger(bits):
    p=compile_signed_mac(bits,2*bits+4)
    r=random.Random(42)
    for _ in range(32):
        a,b=[r.randrange(-(1<<(bits-1)),1<<(bits-1)) for _ in range(2)]
        c=r.randrange(-(1<<(p.accumulator_bits-1)),1<<(p.accumulator_bits-1))
        out,clean=run_basis_mac(p,a,b,c)
        assert clean and out==(a*b+c)&((1<<p.accumulator_bits)-1)
    assert len(p.gates)<30*bits*p.accumulator_bits


def test_mac_superposition_inverse():
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    p=compile_signed_mac(2)
    qc=QuantumCircuit(p.wires)
    qc.h(0); qc.x(2)
    u=circuit(p)
    qc.compose(u,inplace=True)
    # a is 0 or 1, b=1, therefore low accumulator bit is correlated.
    qc.z(p.output_offset)
    qc.compose(u.inverse(),inplace=True)
    qc.h(0)
    state=Statevector.from_instruction(qc)
    assert state.probabilities([0])[1]==pytest.approx(1.0)


def test_static_calibration_freezes_and_rejects_missing():
    a=StaticArithmetic(12)
    x=torch.tensor([-.02,.012,.003])
    assert torch.equal(a("embedding",x),x)
    scales=a.freeze()
    q=StaticArithmetic(12,"fixed",scales=scales)
    y=q("embedding",x)
    assert torch.max(torch.abs(y-x))<=scales["embedding"]
    with pytest.raises(RuntimeError,match="Missing frozen scale"): q("unknown",x)
    assert q.scales==scales


def test_affine_update_matches_direct_equation():
    torch.manual_seed(3)
    s=torch.randn(3,4,5); q=torch.randn(3,4); k=torch.randn(3,4)
    v=torch.randn(3,5); d=torch.rand(3); b=torch.rand(3)
    actual,y=affine_update(s,q,k,v,d,b)
    for h in range(3):
        aged=s[h]*d[h]
        want=aged+torch.outer(k[h],b[h]*(v[h]-k[h]@aged))
        assert torch.allclose(actual[h],want,atol=1e-6)
        assert torch.allclose(y[h],q[h]@want,atol=1e-6)


def test_channel_calibration_preserves_small_values_and_zero_coordinates():
    a=StaticArithmetic(16,"calibrate",scale_mode="channel",critical_bits=24)
    x=torch.tensor([[1.e3,1.e-5,0.],[-1.e3,1.e-6,0.]])
    a("0.norm1.epsilon",x); scales=a.freeze()
    q=StaticArithmetic(16,"fixed",scales=scales,scale_mode="channel",critical_bits=24)
    assert q.width("0.norm1.epsilon")==24
    assert q.width("0.mlp.gate")==16
    y=q("0.norm1.epsilon",x)
    assert torch.allclose(y,x,rtol=1e-6,atol=1e-10)
    assert q.report()["register_bits"]["0.norm1.epsilon"]==24


def test_variable_prefix_scales_and_power_of_two():
    a=StaticArithmetic(16,"calibrate",scale_mode="channel",scale_format="pow2")
    for t in (1,2,7):
        a("3.attention.score",torch.ones(8,t))
        a("0.delta.conv_product",torch.ones(32,min(4,t)))
    scales=a.freeze()
    q=StaticArithmetic(16,"fixed",scales=scales,scale_mode="channel",scale_format="pow2")
    assert q("3.attention.score",torch.ones(8,9)).shape==(8,9)
    assert q("0.delta.conv_product",torch.ones(32,3)).shape==(32,3)
    s=torch.tensor(scales["3.attention.score"])
    assert torch.equal(torch.log2(s),torch.log2(s).round())


def test_state_scale_shape_and_full_vocab_common_scale():
    a=StaticArithmetic(16,"calibrate",scale_mode="channel",critical_bits=24)
    a("0.delta.state",torch.rand(2,3,4))
    a("lm_head",torch.rand(256))
    scales=a.freeze()
    assert torch.tensor(scales["0.delta.state"]).shape==(2,1,4)
    assert isinstance(scales["lm_head"],float)
