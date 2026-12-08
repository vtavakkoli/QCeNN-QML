import pytest
from qiskit import QuantumCircuit
from run_qcenn32_v63_coherent import audit

def test_terminal_only():
    q=QuantumCircuit(3,2)
    q.h(0); q.cx(0,1); q.ccx(0,1,2)
    q.measure(0,0); q.measure(2,1)
    assert audit(q)["terminal_measured_qubits"]==2
    assert audit(q)["intermediate_measurements"]==0

@pytest.mark.parametrize("kind",["reset","mid_measure","duplicate","barrier"])
def test_fail_closed(kind):
    q=QuantumCircuit(2,2)
    q.x(0)
    if kind=="reset": q.reset(0)
    elif kind=="mid_measure": q.measure(0,0); q.x(1)
    elif kind=="duplicate": q.measure(1,0)
    else: q.barrier()
    q.measure(1,1)
    with pytest.raises(RuntimeError): audit(q)
