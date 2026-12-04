import pytest
torch=pytest.importorskip("torch")
from qcenn_qml.qwen35_final import ExpectationBackend
from qcenn_qml.qwen35_hybrid import delta_scan,unit


def test_overlap_and_linear():
    b=ExpectationBackend()
    x=torch.randn(2,3,7); w=torch.randn(11,7)
    torch.testing.assert_close(b.linear(0,"test",x,w),torch.nn.functional.linear(x,w))
    a=ExpectationBackend(65536,1.,42); c=ExpectationBackend(65536,1.,42)
    torch.testing.assert_close(a.linear(0,"test",x,w),c.linear(0,"test",x,w))


def test_quantum_score_encoding_and_value_mean():
    b=ExpectationBackend()
    s=torch.tensor([[[[0.,-100.],[.12,.03]]]])
    allowed=torch.ones_like(s,dtype=torch.bool).tril()
    v=torch.randn(1,1,2,4)
    out,p=b.quantum_values(0,s,v,allowed)
    want=torch.tensor([0.,-1/16]).softmax(0)
    torch.testing.assert_close(p[0,0,1],want)
    torch.testing.assert_close(out,p@v)
    assert p[0,0,0,1]==0


def test_delta_reference_and_noise_gradient():
    q=unit(torch.randn(1,2,4,5))/5**.5
    k=unit(torch.randn_like(q)); v=torch.randn(1,2,4,3,requires_grad=True)
    g=-torch.rand(1,2,4); beta=torch.rand(1,2,4)
    b=ExpectationBackend()
    y=b.delta_state(0,q,k,v,g,beta)
    torch.testing.assert_close(y,delta_scan(q,k,v,g,beta)[0])
    noisy=ExpectationBackend(65536,1.,42).delta_state(0,q,k,v,g,beta)
    noisy.square().mean().backward()
    assert torch.isfinite(v.grad).all()


def test_norm_and_swiglu():
    b=ExpectationBackend()
    x=torch.tensor([[1.,-2.,3.]])
    w=torch.zeros(3)
    torch.testing.assert_close(b.norm(0,"test",x,w,1e-6),x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6))
    torch.testing.assert_close(b.swiglu(0,x,x),torch.nn.functional.silu(x)*x)
