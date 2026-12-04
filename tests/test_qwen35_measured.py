import numpy as np
import pytest

torch=pytest.importorskip("torch")
from qcenn_qml.qwen35_measured import overlap_circuit,decode_overlap,temporal_recurrence
from qcenn_qml.qwen35_hybrid import delta_scan,unit


@pytest.mark.parametrize("a,b",[
    ([1,-2,3,0],[-2,1,-1,2]),
    ([1,-2,3],[1,-2,3]),
    ([1,0],[0,1]),
    ([0,0],[1,1]),
])
def test_signed_overlap(a,b):
    from qiskit.quantum_info import Statevector
    qc,norm=overlap_circuit(a,b)
    p=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities([qc.num_qubits-1])
    assert (p[0]-p[1])*norm==pytest.approx(np.dot(a,b),abs=1e-8)


def test_measured_negative_overlap():
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qc,norm=overlap_circuit([1,-2],[-1,2])
    sim=AerSimulator(method="statevector")
    counts=sim.run(transpile(qc,sim),shots=128,seed_simulator=42).result().get_counts()
    assert decode_overlap(counts,128,norm)==pytest.approx(-5.)


def test_temporal_gram_matches_delta():
    torch.manual_seed(42)
    q=unit(torch.randn(2,3,7,5))/5**.5
    k=unit(torch.randn_like(q))
    v=torch.randn(2,3,7,4)
    g=-torch.rand(2,3,7); beta=torch.rand(2,3,7)
    expected,_=delta_scan(q,k,v,g,beta,3)
    actual=temporal_recurrence(q@k.transpose(-1,-2),k@k.transpose(-1,-2),v,g,beta)
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)


def test_decode_reject_missing_shots():
    with pytest.raises(RuntimeError):
        decode_overlap({"0":3},4,1.)
