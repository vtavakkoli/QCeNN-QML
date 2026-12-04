import numpy as np
import pytest
from qcenn_qml.qwen35_quantum_softmax import encode_deficits,decode_softmax,softmax_circuit


def test_encoding_shift_and_clipping():
    a,meta=encode_deficits([2.,1.5,-100.],8,4)
    b,_=encode_deficits([12.,11.5,-90.],8,4)
    assert a.tolist()==b.tolist()==[0,8,255]
    assert meta["clipped_gaps"]==1


@pytest.mark.parametrize("scores",[[0.],[-1.,2.,0.],[-.37,.91,-.22,.19],[-100.,0.,1.]])
def test_conditional_distribution(scores):
    from qiskit.quantum_info import Statevector
    qc=softmax_circuit(scores,6,3)
    ib=qc.metadata["index_bits"]; flag=ib+6
    sv=Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
    p=sv.probabilities()
    accepted=np.array([p[i+(1<<flag)] for i in range(len(scores))])
    expected=np.exp(-np.array(qc.metadata["codes"])/8)
    np.testing.assert_allclose(accepted/accepted.sum(),expected/expected.sum(),atol=1e-10)
    # Verify padded addresses and nonzero score workspace have zero population.
    allowed=[i+(f<<flag) for i in range(len(scores)) for f in (0,1)]
    assert p.sum()-p[allowed].sum()==pytest.approx(0.,abs=1e-10)


def test_measured_softmax():
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qc=softmax_circuit([0.,-1.,-2.],6,3)
    sim=AerSimulator(method="statevector")
    counts=sim.run(transpile(qc,sim),shots=32768,seed_simulator=42).result().get_counts()
    w,n=decode_softmax(counts,3,qc.metadata["index_bits"],32768)
    ideal=np.exp([0.,-1.,-2.]); ideal/=ideal.sum()
    np.testing.assert_allclose(w,ideal,atol=.025)
    assert n>0


def test_no_fallback_and_invalid_padding():
    with pytest.raises(RuntimeError,match="Zero accepted"):
        decode_softmax({"00":10},2,1,10)
    with pytest.raises(RuntimeError,match="padded"):
        decode_softmax({"111":10},3,2,10)
    with pytest.raises(ValueError,match="budget"):
        softmax_circuit([0.,1.,2.],8,4,max_qubits=10)
