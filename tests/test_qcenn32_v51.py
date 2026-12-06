import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qcenn_qml.qcenn32 import classical_head_reference
from qcenn_qml.qcenn32_v51 import (dual_coefficients,history_overlap_circuit,
    decode_history_counts,exact_overlap_from_statevector,worst_case_shots,summarize_readouts)

@pytest.mark.parametrize("t",[1,3,17,128])
def test_dual_identity(t):
    rng=np.random.default_rng(42+t)
    k=rng.normal(size=(t,8))
    k/=np.linalg.norm(k,axis=1,keepdims=True)
    v=rng.normal(size=(t,9))
    d=rng.uniform(.2,1,t); b=rng.uniform(0,1,t); q=rng.normal(size=8)
    c=dual_coefficients(k,d,b,q)
    assert np.allclose(c@v,q@classical_head_reference(k,v,d,b),rtol=1e-10,atol=1e-12)
    # The dual depends only on q,k,decays and betas, not the values.
    assert np.allclose(c@(2*v),2*q@classical_head_reference(k,v,d,b))

@pytest.mark.parametrize("c,v",[([1e-7,-3e-7,1e-7],[.1,.2,-.4]),
    ([0.,0.,0.],[1.,2.,3.]),([1.,-1.],[1.,1.]),([-1.],[2.])])
def test_signed_overlap(c,v):
    c=np.array(c); v=np.array(v)
    qc,m=history_overlap_circuit(c,v)
    psi=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).data
    assert exact_overlap_from_statevector(psi,m["scale"])==pytest.approx(c@v,abs=1e-12)
    assert qc.num_qubits<=32

def test_counts_uncertainty():
    x=decode_history_counts({"0":600,"1":400},1000,.1)
    assert x["value"]==pytest.approx(.02)
    assert x["wilson95"][0]<.02<x["wilson95"][1]
    edge=decode_history_counts({"0":1000},1000,.1)
    assert edge["wilson95"][0]<.1
    assert worst_case_shots(.1,.01)>1
    with pytest.raises(ValueError): decode_history_counts({"0":999},1000,.1)

def test_small_signal_sampling():
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    c=np.array([1.e-7,-2.e-7,3.e-7]); v=np.array([.3,-.2,.1])
    qc,m=history_overlap_circuit(c,v)
    sim=AerSimulator(method="statevector",max_parallel_threads=1)
    counts=sim.run(transpile(qc,sim),shots=65536,seed_simulator=123).result().get_counts()
    r=decode_history_counts(counts,65536,m["scale"])
    r["reference"]=float(c@v)
    s=summarize_readouts([r])
    assert s["relative_rmse"]<.03
    assert abs(r["value"]-r["reference"])<5e-9

def test_full_width_guard():
    with pytest.raises(ValueError,match="Hard ceiling"):
        history_overlap_circuit([1.],[1.],33)
