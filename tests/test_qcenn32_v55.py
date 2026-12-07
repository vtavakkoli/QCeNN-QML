from types import SimpleNamespace
import torch
import pytest
from qcenn_qml.qcenn32_v54 import ParallelMeasured
from qcenn_qml.qcenn32_v55 import pow2_scale,shots_for,V55Backend,PrecisionMeasured
from run_qcenn32_v55_kernels import bounds,exact_controls,integer
import numpy as np

def test_local_scales():
    x=torch.tensor([0.,.125,.17,-1.,1.001,16.])
    s=pow2_scale(x)
    assert torch.equal(s,torch.tensor([0.,.125,.25,1.,2.,16.]))
    assert np.allclose(bounds(x.numpy()),s.numpy())

def test_shots_and_plan():
    a=SimpleNamespace(shots=4096,dense_shots=16384,critical_shots=8192,
        dense_block=2,prefix_layers=1,experiment="full",product_scale="dyadic")
    assert shots_for("projection-in_proj_qkv",a)==16384
    assert shots_for("delta-output-gate",a)==8192
    assert shots_for("attention-softmax-value",a)==4096
    b=V55Backend(precision=a,mode="full",shots=a.shots,seed=1,device="cpu",block=128,planning=True)
    x=torch.ones(1,2,3); w=torch.ones(5,3)
    assert b.linear(0,"mlp-gate_proj",x,w).shape==(1,2,5)
    assert b.planned["0:mlp:mlp-gate_proj"]==20
    b.linear(1,"mlp-gate_proj",x,w)
    assert "1:mlp:mlp-gate_proj" not in b.planned

def test_exact_controls():
    r=exact_controls(np.random.default_rng(42))
    assert r["pass"],r

def test_variable_shots(tmp_path):
    a=SimpleNamespace(threads=2,compile_workers=2,worker_threads=1,worker_chunk=2,
        batch_circuits=8,seed=17,shots=4096,max_qubits=16,max_circuits=100,
        max_total_shots=1000000,value_group=8,softmax_bits=8,softmax_fraction_bits=4,
        max_softmax_qubits=16,resume=False,dense_shots=16384,critical_shots=8192,dense_block=2)
    m=PrecisionMeasured(a,tmp_path)
    try:
        jobs=[((i,),np.array([.1,.2]),np.array([.3,-.4])) for i in range(4)]
        y=m.measure(0,"projection-test",jobs)
        assert np.allclose(y,-.05,atol=.006)
        assert m.stats["shots"]==4*16384 and a.shots==4096
        x=torch.tensor([[1.,2.,-1.]])
        w=torch.tensor([[.1,.2,.3]])
        z=m.full_linear(0,"mlp-down_proj",x,w,None,1)
        assert torch.allclose(z,x@w.T,atol=.025)
        assert m.stats["circuits"]==6
        assert m.stats["shots"]==6*16384
    finally: m.close()


def test_integer_measured():
    r=integer(np.random.default_rng(42),5,17)
    assert r['pass'],r
    assert [row['qubits'] for row in r['rows']]==[20,26,32]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sampled_product_readout_transfer(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    a = torch.tensor([[.125, -.17, 0.], [1., -2., 4.]], device=device)
    b = torch.ones_like(a)
    sa, sb = pow2_scale(a), pow2_scale(b)
    expected = torch.tensor([[.12, -.16, 0.], [.99, -1.98, 3.99]])
    # Deliberately different from a*b: verify that sampled readouts are
    # returned unchanged, rather than a classical product fallback.
    def measured(layer, kind, op, jobs):
        assert op == "product"
        assert len(jobs) == a.numel()
        assert jobs[1][1:] == (float(a.cpu()[0, 1]), 1., .25, 1.)
        return [{"value": float(v)} for v in expected.flatten()]
    stub = SimpleNamespace(_parallel=measured)
    result = ParallelMeasured.products(stub, 0, "test", a, b, sa, sb, 0)
    assert result.device == a.device
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_dyadic_cuda_transfers():
    # Reproduce the QLM2 CUDA transfer smoke test.
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(55)
    for _ in range(100):
        x = torch.randn(2, 1024, device=device, generator=generator)
        x[0, 0] = 0
        scale = pow2_scale(x)
        assert scale.device.type == "cpu"
        assert torch.isfinite(scale).all()
        assert (scale >= x.cpu().abs()).all()
        expected = pow2_scale(x.cpu())
        torch.testing.assert_close(scale, expected, rtol=0, atol=0)
        transferred = scale.to(device, non_blocking=False)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(transferred.cpu(), scale, rtol=0, atol=0)
