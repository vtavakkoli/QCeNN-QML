import pytest
torch=pytest.importorskip("torch")
from qcenn_qml.qwen35_hybrid import delta_scan, unit, Quantizer, schedule


def sequential(q,k,v,g,beta):
    s=q.new_zeros((*q.shape[:2],q.shape[-1],v.shape[-1]))
    out=[]
    for t in range(q.shape[-2]):
        s=s*g[:,:,t,None,None].exp()
        kt=k[:,:,t,:,None]
        innovation=beta[:,:,t,None]*(v[:,:,t]-(kt*s).sum(-2))
        s=s+kt*innovation.unsqueeze(-2)
        out.append((q[:,:,t,:,None]*s).sum(-2))
    return torch.stack(out,dim=-2),s


@pytest.mark.parametrize("chunk",[1,3,16])
def test_delta_scan_parity_and_causality(chunk):
    torch.manual_seed(42)
    q=unit(torch.randn(2,3,9,5))/5**.5
    k=unit(torch.randn_like(q))
    v=torch.randn(2,3,9,7)
    g=-torch.rand(2,3,9)
    beta=torch.rand(2,3,9)
    expected,state=sequential(q,k,v,g,beta)
    actual,final=delta_scan(q,k,v,g,beta,chunk)
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(final,state,rtol=2e-5,atol=2e-6)
    short,_=delta_scan(q[:,:,:4],k[:,:,:4],v[:,:,:4],g[:,:,:4],beta[:,:,:4],chunk)
    torch.testing.assert_close(actual[:,:,:4],short,rtol=2e-5,atol=2e-6)


def test_trainable_quantizer_delta_gradients():
    torch.manual_seed(2)
    q=Quantizer(2,4,2,4)
    k=Quantizer(2,4,2,4)
    x=torch.randn(1,2,5,4)
    y=torch.randn_like(x)
    v=torch.randn(1,2,5,3)
    g=-torch.rand(1,2,5)
    beta=torch.rand(1,2,5)
    out,_=delta_scan(unit(q(x))/2,unit(k(y)),v,g,beta,3)
    out.square().mean().backward()
    for module in (q,k):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_schedule():
    assert schedule(1,100,.01,.0005)==pytest.approx(.01)
    assert schedule(100,100,.01,.0005)==pytest.approx(.0005)
    assert schedule(50,100,.0005,.0005)==pytest.approx(.0005)
