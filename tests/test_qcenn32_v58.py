from types import SimpleNamespace
import numpy as np
import pytest
import torch

from qcenn_qml.qcenn32_v54 import ParallelMeasured
from qcenn_qml.qcenn32_v58 import (VERSION, PrecisionMeasured, V58Backend,
    allocate_shots, block_weights, validate_prior)
from qcenn_qml.qcenn32_v57_kernels import partition


def settings(**overrides):
    a=dict(shots=16384,dense_shots=65536,critical_shots=32768,
           dense_block=2,moment_block=2,moment_shots=262144,
           operator_blocks={},operator_shots={},prefix_layers=1,
           experiment="full",product_scale="dyadic",sample_families=[],
           partition_policy="min-bound",fused_swiglu=False,seed=58,
           shot_allocation="norm",allocation_quantum=16384,
           allocation_floor=.25,allocation_kinds=[],batch_circuits=4)
    a.update(overrides)
    return SimpleNamespace(**a)


@pytest.mark.parametrize("average,quantum",[(1,1024),(17,4),(65536,16384),(524288,16384)])
@pytest.mark.parametrize("weights",[[0,0,0],[1,1,1],[0,1,100],[.3,.001,4,8]])
def test_allocation_conservation_and_bound(weights,average,quantum):
    weights=np.asarray(weights,dtype=float)
    counts=allocate_shots(weights,average,quantum,.25)
    assert np.all(counts>=1)
    assert counts.sum()==average*len(weights)
    assert np.all(counts>=average*.25)
    assert np.sum(weights**2/counts)<=np.sum(weights**2/average)+1e-12
    np.testing.assert_array_equal(counts,allocate_shots(weights,average,quantum,.25))


def test_nonuniform_allocation():
    counts=allocate_shots([1.,10.,100.],65536,16384,.25)
    assert counts[-1]>counts[0]
    assert counts[-1]>65536
    for bad in ([float("nan")],[-1],[]):
        with pytest.raises(ValueError):
            allocate_shots(bad,16)


def test_weights_cover_tail():
    a=np.array([1.,2.,3.,4.,5.])
    b=np.array([5.,4.,3.,2.,1.])
    order=partition(a,b,2)
    weights=block_weights(a,b,order,2)
    assert len(weights)==3
    for j,w in enumerate(weights):
        ind=order[j*2:j*2+2]
        assert np.isclose(w,np.linalg.norm(a[ind])*np.linalg.norm(b[ind]))


def test_measured_readout_and_audit(monkeypatch):
    a=settings(partition_policy="contiguous")
    x=torch.tensor([[1.,2.,3.,4.,5.]])
    w=torch.tensor([[1.,-2.,3.,4.,-5.]])
    seen=[]
    def parallel(self,layer,kind,op,jobs):
        assert op=="overlap"
        seen.extend((self.args.shots,j) for j in jobs)
        return [{"value":1.0} for _ in jobs]
    monkeypatch.setattr(ParallelMeasured,"_parallel",parallel)
    stub=SimpleNamespace(args=a,stats={},compare=lambda *args:None)
    y=PrecisionMeasured.full_linear(stub,0,"projection-test",x,w,None,1)
    torch.testing.assert_close(y,torch.tensor([[3.]]))
    assert not torch.equal(y,x@w.T)
    assert len(seen)==3 and sum(s for s,_ in seen)==3*65536
    assert a.shots==16384
    pairs=sorted((float(a),float(b)) for _,(_,aa,bb) in seen for a,b in zip(aa,bb))
    assert pairs==sorted(zip(x[0].tolist(),w[0].tolist()))
    rec=stub.stats["shot_allocation"]["0:projection-test"]
    assert rec["dots"]==1 and rec["circuits"]==3 and rec["shots"]==3*65536
    assert rec["allocated_variance_bound"]<=rec["uniform_variance_bound"]+1e-12


def test_real_sampled_overlap_resource_conservation(tmp_path):
    a=settings(threads=2,compile_workers=1,worker_threads=1,worker_chunk=2,
        seed=17,max_qubits=16,max_circuits=100,max_total_shots=2_000_000,
        value_group=8,softmax_bits=8,softmax_fraction_bits=4,max_softmax_qubits=16,
        resume=False,partition_policy="contiguous",dense_shots=16384,allocation_quantum=1024)
    m=PrecisionMeasured(a,tmp_path)
    try:
        x=torch.tensor([[1.,.1,2.,-.3,3.]])
        w=torch.tensor([[.8,-.4,1.5,.1,2.]])
        bias=torch.tensor([.2])
        y=m.full_linear(0,"projection-test",x,w,bias,1)
        torch.testing.assert_close(y,x@w.T+bias,rtol=.05,atol=.03)
        assert m.stats["circuits"]==3 and m.stats["shots"]==3*16384
        assert m.stats["shot_allocation"]["0:projection-test"]["shots"]==3*16384
        assert a.shots==16384
    finally:
        m.close()


def test_planning_and_predecessor():
    a=settings()
    b=V58Backend(precision=a,mode="full",shots=a.shots,seed=1,
                 device="cpu",block=128,planning=True)
    b.linear(0,"projection-test",torch.ones(1,5),torch.ones(2,5))
    assert b.planned["0:projection:projection-test"]==6
    a.prefix_layers=2
    with pytest.raises(ValueError):
        validate_prior({"version":"qcenn32-v5.7-variance-fusion"},a)
    with pytest.raises(ValueError):
        validate_prior({"version":VERSION,"configuration":{"shot_allocation":"uniform"}},a)
