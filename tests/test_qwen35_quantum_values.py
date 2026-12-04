import numpy as np
import pytest
from qcenn_qml.qwen35_quantum_values import value_circuit,decode_values


@pytest.mark.parametrize("scores,values",[
    ([0.],[[1.,-2.,0.]]),
    ([0.,-1.,-2.],[[1.,-2.,0.],[0.,3.,0.],[-4.,1.,0.]]),
    ([0.,1.],[[1.,-1.],[-1.,1.]]),
])
def test_exact_conditional_value_expectation(scores,values):
    from qiskit.quantum_info import Statevector
    qc=value_circuit(scores,values,6,3)
    meta=qc.metadata; ib=meta["index_bits"]; flag=ib+6
    sv=Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
    p=sv.probabilities()
    accepted=0.; signed=np.zeros(len(values[0]))
    hist=np.zeros(len(scores))
    for code,prob in enumerate(p):
        if not prob or not (code>>flag)&1:
            continue
        i=code&((1<<ib)-1)
        if i>=len(scores):
            assert prob<1e-12
            continue
        accepted+=prob; hist[i]+=prob
        for j in range(len(signed)):
            signed[j]+=prob*(1-2*((code>>(ib+j))&1))
    w=np.exp(-np.asarray(meta["codes"])/8); w/=w.sum()
    np.testing.assert_allclose(hist/accepted,w,atol=1e-10)
    np.testing.assert_allclose(signed/accepted*np.asarray(meta["value_scales"]),
        w@np.asarray(values),atol=1e-10)
    assert qc.num_qubits==ib+7


def test_measured_values():
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    scores=[0.,-1.,-2.]
    vals=np.array([[1.,-2.,0.],[0.,3.,0.],[-4.,1.,0.]])
    qc=value_circuit(scores,vals,6,3)
    sim=AerSimulator(method="statevector")
    counts=sim.run(transpile(qc,sim),shots=65536,seed_simulator=42).result().get_counts()
    out,hist,accepted=decode_values(counts,3,qc.metadata["index_bits"],qc.metadata["value_scales"],65536)
    ideal=np.exp(scores); ideal/=ideal.sum()
    np.testing.assert_allclose(out,ideal@vals,atol=.07)
    np.testing.assert_allclose(hist/accepted,ideal,atol=.02)


def test_decode_signed_and_reject():
    out,hist,n=decode_values({"0010":5,"1110":3,"0000":2},2,1,[2.,3.],10)
    np.testing.assert_allclose(out,[.5,.75])
    assert hist.tolist()==[8,0] and n==8
    with pytest.raises(RuntimeError,match="Zero accepted"):
        decode_values({"000":10},2,1,[1.],10)
    with pytest.raises(RuntimeError,match="padded"):
        decode_values({"0111":10},3,2,[1.],10)


def test_group_width():
    with pytest.raises(ValueError,match="width"):
        value_circuit([0.],np.ones((1,9)),8,4)
