import numpy as np
import pytest
import torch
from qcenn_qml.qcenn32_v51 import dual_coefficients
from qcenn_qml.qcenn32_v52 import dual_matrix,sample_dual
from qcenn_qml.qwen35_hybrid import delta_scan

@pytest.mark.parametrize("t",[1,3,16,64])
def test_dual_matrix(t):
    gen=torch.Generator().manual_seed(7)
    q=torch.randn(1,2,t,8,generator=gen)
    k=torch.nn.functional.normalize(torch.randn(1,2,t,8,generator=gen),dim=-1)
    v=torch.randn(1,2,t,5,generator=gen)
    g=-torch.rand(1,2,t,generator=gen)
    b=torch.rand(1,2,t,generator=gen)
    C=dual_matrix(q,k,g,b)
    ref=delta_scan(q,k,v,g,b)[0]
    assert torch.allclose((C@v.double()).float(),ref,rtol=2e-5,atol=2e-6)
    assert not C.triu(1).count_nonzero()
    for j in range(t):
        c=dual_coefficients(k[0,0,:j+1].numpy(),g[0,0,:j+1].double().exp().numpy(),b[0,0,:j+1].numpy(),q[0,0,j].numpy())
        assert np.allclose(C[0,0,j,:j+1].numpy(),c,atol=1e-12)

def test_single_token_and_zero():
    q=k=torch.ones(1,1,1,1)
    g=torch.zeros(1,1,1); b=torch.ones_like(g)
    v=torch.tensor([[[[-2.,0.,3.]]]])
    y=sample_dual(q,k,v,g,b,64,torch.Generator().manual_seed(2))
    assert torch.equal(y,v)

def test_shot_variance():
    n=20000
    q=torch.ones(n,1,2,1); k=torch.ones_like(q)
    v=torch.tensor([1.,-2.]).reshape(1,1,2,1).expand(n,1,2,1)
    g=torch.zeros(n,1,2); b=torch.full_like(g,.5)
    C=dual_matrix(q,k,g,b)
    mu=(C@v.double())[0,0,-1,0].item()
    scale=C[0,0,-1].norm().item()*np.sqrt(5.)
    shots=128
    y=sample_dual(q,k,v,g,b,shots,torch.Generator().manual_seed(42))[:,0,-1,0]
    expected=(scale**2-mu**2)/shots
    assert abs(y.mean().item()-mu)<.01
    assert y.var().item()==pytest.approx(expected,rel=.05)
