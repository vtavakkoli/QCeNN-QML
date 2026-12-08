from types import SimpleNamespace
import numpy as np
import pytest
import torch

from qcenn_qml.qcenn32_v60_integer import (
    program, limit, encode_rows, accumulator_circuit, decode_accumulator,
    IntegerSimulator, IntegerEngine, table_cost, direct_matrix)
from qcenn_qml.qcenn32_v60 import V60Backend, VERSION, validate_prior


def reference_table(bits):
    # Test fixture only. Production tables must be circuit readouts.
    digits=np.arange(-limit(bits),limit(bits)+1)
    return (digits[:,None]*digits[None,:]).astype(np.int16)


@pytest.mark.parametrize("bits,lim,qubits",[(4,112,26),(5,480,32)])
def test_balanced_fixed_point(bits,lim,qubits):
    a=np.array([[-1.,-.1,0.,.2,1.],[0.,0.,0.,0.,0.]])
    d,s,radix=encode_rows(a,bits)
    assert program(bits,2*bits).wires==qubits
    assert np.max(np.abs(d))<=limit(bits)
    assert np.isclose(s[0],1/lim)
    np.testing.assert_array_less(np.abs((d[0]+radix*d[1])*s[:,None]-a),
                                s[:,None]/2+1e-12)


def test_budget_and_overflow():
    assert table_cost("4")==225
    assert table_cost("5")==961
    assert table_cost("adaptive")==1186
    with pytest.raises(ValueError):
        program(5,11)
    with pytest.raises(ValueError):
        accumulator_circuit([15]*3,[15]*3,5,10)
    with pytest.raises(ValueError):
        accumulator_circuit([7]*21,[7]*21,4,11)


def test_signed_readout_and_dirty_ancilla():
    p=program(4,11)
    word=(-19)&((1<<11)-1)
    count={format(word<<p.output_offset,f"0{p.wires}b"):4}
    assert decode_accumulator(count,4,11,4)==-19
    with pytest.raises(RuntimeError):
        decode_accumulator({format((word<<p.output_offset)|1,f"0{p.wires}b"):4},4,11,4)
    with pytest.raises(RuntimeError):
        decode_accumulator(count,4,11,8)


def test_direct_real_accumulator():
    sim=IntegerSimulator(shots=2,seed=60,batch=4)
    jobs=[([7,-6,2],[-7,5,-3]),([0,1,-1],[7,2,2])]
    assert sim.execute(jobs,4,11)==[-85,0]
    assert sim.stats["circuits"]==2
    assert sim.stats["shots"]==4
    assert sim.stats["max_qubits"]==32
    assert sim.stats["ccx_total"]>0
    assert len(sim.audit)==2
    assert sim.execute([([15,-15],[15,-15])],5,10)==[450]
    assert sim.stats["circuits"]==3 and sim.stats["shots"]==6


def test_direct_matrix_readouts():
    sim=IntegerSimulator(shots=1,seed=61,batch=4)
    a=np.array([[.4,-.7,.3]])
    b=np.array([[-.2,.9,.1]])
    y=direct_matrix(a,b,4,sim)
    da,sa,r=encode_rows(a,4); db,sb,_=encode_rows(b,4)
    ref=((da[0]+r*da[1])*sa[:,None])@((db[0]+r*db[1])*sb[:,None]).T
    np.testing.assert_allclose(y,ref,rtol=0,atol=1e-12)
    assert sim.stats["circuits"]==4 and sim.stats["shots"]==4


@pytest.mark.parametrize("bits",["4","5","adaptive"])
def test_matrix_and_paired_lookup(bits):
    rng=np.random.default_rng(60)
    a=rng.normal(size=(3,17))
    b=rng.normal(size=(4,17))
    engine=IntegerEngine(bits,{4:reference_table(4),5:reference_table(5)},block=8,chunk=2)
    y=engine.contract(a,b,"matrix")
    np.testing.assert_allclose(y,a@b.T,rtol=.1,atol=.2)
    assert engine.stats["matrix"]["outputs"]==12
    assert engine.stats["matrix"]["digit_lookups"]==12*17*4
    z=engine.contract(a,b[:3],"pair",paired=True)
    np.testing.assert_allclose(z,np.sum(a*b[:3],axis=-1),rtol=.1,atol=.2)
    assert engine.stats["pair"]["digit_lookups"]==3*17*4


def test_readout_table_is_used_not_native_product():
    # Deliberately nonphysical table to establish data dependency.
    engine=IntegerEngine("4",{4:np.zeros((15,15),np.int16)},block=2)
    a=np.array([[1.,2.,3.]])
    b=np.array([[2.,3.,4.]])
    y=engine.contract(a,b,"test")
    np.testing.assert_array_equal(y,[[0.]])
    assert not np.array_equal(y,a@b.T)


def settings(**overrides):
    a=dict(shots=65536,dense_shots=65536,critical_shots=131072,
        dense_block=128,moment_block=32,moment_shots=524288,operator_blocks={},
        operator_shots={},prefix_layers=1,experiment="full",product_scale="dyadic",
        sample_families=[],partition_policy="min-bound",fused_swiglu=False,seed=60,
        shot_allocation="norm",allocation_quantum=16384,allocation_floor=.25,
        allocation_kinds=[],integer_families=["projection","recurrence"],
        integer_bits="5",integer_block=128,integer_shots=4,integer_tolerance=.005)
    a.update(overrides)
    return SimpleNamespace(**a)


def test_integer_route_and_sampled_route_planning():
    a=settings()
    b=V60Backend(precision=a,mode="full",shots=a.shots,seed=1,
                 device="cpu",block=128,planning=True)
    x=torch.ones(2,5); w=torch.ones(3,5)
    b.linear(0,"projection-test",x,w)
    b.linear(0,"mlp-test_proj",x,w)
    b.pair(0,"recurrence","recurrent-qk",x,x)
    assert b.integer_planned["0:projection:projection-test"]==2*3*5*4
    assert b.integer_planned["0:recurrence:recurrent-qk"]==2*5*4
    assert b.integer_outputs["0:projection:projection-test"]==6
    assert b.planned["0:mlp:mlp-test_proj"]==6
    assert "0:projection:projection-test" not in b.planned
    b.linear(1,"projection-test",x,w)
    assert "1:projection:projection-test" not in b.integer_planned


def test_integer_model_uses_measured_readout():
    a=settings()
    engine=IntegerEngine("5",{5:np.zeros((31,31),np.int16)})
    measured=SimpleNamespace(integer_engine=engine,compare=lambda *args:None)
    b=V60Backend(precision=a,mode="full",shots=a.shots,seed=1,
                 device="cpu",block=128,measured=measured)
    y=b.linear(0,"projection-test",torch.ones(2,5),torch.ones(3,5))
    torch.testing.assert_close(y,torch.zeros(2,3))
    assert engine.stats["0:projection:projection-test"]["digit_lookups"]==120


def test_prerequisite_rejects_old_versions_and_changed_integer_policy():
    a=settings(prefix_layers=2)
    with pytest.raises(ValueError):
        validate_prior({"version":"qcenn32-v5.8-variance-allocation"},a)
    with pytest.raises(ValueError):
        validate_prior({"version":VERSION,"configuration":{}},a)
