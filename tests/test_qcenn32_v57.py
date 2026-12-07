from types import SimpleNamespace
import numpy as np
import pytest
import torch

from qcenn_qml.qcenn32_v57 import (
    VERSION,V57Backend,PrecisionMeasured,families,validate_prior,
)
from qcenn_qml.qcenn32_v57_kernels import partition,partition_bound,fused_swiglu_circuit
from qcenn_qml.qcenn32_v57_integer import encode_digits,dot_tile
from qcenn_qml.qcenn32_v54 import _build,_decode
from qcenn_qml.qwen35_qfull import FUNCTIONS,LEVELS


def settings(**overrides):
    a=dict(shots=16384,dense_shots=65536,critical_shots=32768,
           dense_block=2,moment_block=2,moment_shots=262144,
           operator_blocks={},operator_shots={},prefix_layers=1,
           experiment="full",product_scale="dyadic",sample_families=[],
           partition_policy="min-bound",fused_swiglu=True,seed=57)
    a.update(overrides)
    return SimpleNamespace(**a)


@pytest.mark.parametrize("size",[1,2,4,8])
def test_partition_preserves_dot_and_bound(size):
    a=np.array([1.,-.01,7.,0.,5.,-3.,.5])
    b=np.array([.01,8.,-1.,2.,-3.,.1,5.])
    order=partition(a,b,size)
    assert sorted(order.tolist())==list(range(len(a)))
    assert partition_bound(a,b,order,size)<=partition_bound(a,b,np.arange(len(a)),size)
    assert np.isclose(np.dot(a[order],b[order]),np.dot(a,b))


def test_measured_partition_returns_sampled_readouts():
    a=settings(batch_circuits=2)
    x=torch.tensor([[1.,2.,3.,4.,5.]])
    w=torch.tensor([[1.,-2.,3.,4.,-5.]])
    observed=[]
    def measure(layer,kind,jobs):
        observed.extend(jobs)
        return [1.0 for _ in jobs]  # intentionally not the exact dot
    def compare(layer,kind,y,ref):
        assert not torch.equal(y,ref)
    stub=SimpleNamespace(args=a,stats={},measure=measure,compare=compare)
    y=PrecisionMeasured.full_linear(stub,0,"projection-test",x,w,None,1)
    torch.testing.assert_close(y,torch.tensor([[3.]]))
    assert sum(len(j[1]) for j in observed)==5
    pairs=sorted((float(a),float(b)) for _,aa,bb in observed for a,b in zip(aa,bb))
    assert pairs==sorted(zip(x[0].tolist(),w[0].tolist()))
    rec=stub.stats["partition_bounds"]["0:projection-test"]
    assert rec["dots"]==1 and rec["selected"]<=rec["contiguous"]


def test_isolated_scope_and_fusion_planning():
    assert families("all")==[]
    with pytest.raises(ValueError):
        families("projection,projection")
    a=settings(sample_families=["gates"])
    b=V57Backend(precision=a,mode="full",shots=a.shots,seed=1,
                 device="cpu",block=128,planning=True)
    x=torch.tensor([[.3,-.4]])
    b.linear(0,"projection-test",x,torch.ones(2,2))
    b.swiglu(0,x,x)
    assert b.planned=={"0:gates:mlp-fused-swiglu":2}


def test_fused_circuit_expectation_and_decode():
    from qiskit.quantum_info import Statevector
    g,u,gs,us=-.37,.81,.5,1.
    qc,meta=_build("fused_swiglu_v57",((1,),g,u,gs,us),32)
    assert qc.num_qubits==13
    state=Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
    probs=state.probabilities()
    b=meta["bits"]
    basis=np.arange(len(probs))
    parity=(1-2*((basis>>(b+1))&1))*(1-2*((basis>>(b+2))&1))
    value=gs*us*np.sum(probs*((basis>>b)&1)*parity)
    lo,hi,_=FUNCTIONS["sigmoid"]
    z=lo+meta["code"]*(hi-lo)/LEVELS
    expect=g*u/(1+np.exp(-z))
    assert np.isclose(value,expect,atol=1e-10)
    readout,_=_decode("fused_swiglu_v57",{"001":10,"011":6},meta,16)
    assert np.isclose(readout,gs*us*.25)


def test_real_fused_parallel_accounting(tmp_path):
    a=settings(threads=2,compile_workers=1,worker_threads=1,worker_chunk=2,
        batch_circuits=4,seed=17,shots=16384,max_qubits=16,max_circuits=100,
        max_total_shots=1000000,value_group=8,softmax_bits=8,softmax_fraction_bits=4,
        max_softmax_qubits=16,resume=False,operator_shots={"mlp-fused-swiglu":32768})
    m=PrecisionMeasured(a,tmp_path)
    try:
        g=torch.tensor([[-.3,1.]])
        u=torch.tensor([[.7,-.5]])
        y=m.fused(0,g,u,1)
        torch.testing.assert_close(y,g*torch.sigmoid(g)*u,rtol=0.05,atol=0.01)
        assert m.stats["circuits"]==2
        assert m.stats["shots"]==65536 and a.shots==16384
    finally:
        m.close()


@pytest.mark.parametrize("bits,limbs",[(4,1),(4,2),(5,1),(5,2)])
def test_integer_digits(bits,limbs):
    x=np.array([-1.,-.6,0.,.03,.8,1.])
    d,s,radix=encode_digits(x,bits,limbs)
    assert np.max(np.abs(d))<1<<(bits-1)
    z=sum(d[i]*radix**i for i in range(limbs))*s
    assert np.max(np.abs(z-x))<=s/2+1e-12


def test_measured_integer_tile():
    r=dot_tile(np.array([-.31,.72]),np.array([.28,-.85]),4,2,shots=4)
    assert r["circuits"]==8 and r["shots"]==32 and r["qubits"]==26
    assert r["encoded_readout_error"]<1e-10
    assert r["measured_error"]<.02


def test_isolation_is_not_valid_predecessor():
    a=settings(prefix_layers=2)
    prior=dict(version=VERSION,status="ISOLATION_COMPLETE",
               quality_gate_passed=True,prefix_hidden_gate_passed=True,
               configuration={"sample_families":["projection"]})
    with pytest.raises(ValueError):
        validate_prior(prior,a)
