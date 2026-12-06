import math
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qcenn_qml.qcenn32 import (embedding_circuit,head_memory_circuit,decode_head_statevector,
    head_readout_circuit,classical_head_reference,head_update_parameters)


def test_coherent_embedding_signed_rows():
    w=np.array([[1.,-2.,3.],[-1.,2.,-3.],[0.,0.,0.],[-1.,0.,0.]])
    u,meta=embedding_circuit(w)
    qc=QuantumCircuit(u.num_qubits)
    qc.h(range(meta["data_qubits"],u.num_qubits)); qc.compose(u,inplace=True)
    actual=Statevector.from_instruction(qc).data.reshape(4,4)
    want=np.zeros_like(actual)
    for i,x in enumerate(w):
        n=np.linalg.norm(x)
        if n: want[i,:3]=x/n/2
        else: want[i,0]=.5
    assert abs(np.vdot(want,actual))**2==pytest.approx(1.,abs=1e-10)


@pytest.mark.parametrize("scale",[.1,1.,10.])
def test_joint_head_all_columns(scale):
    k=np.array([[.6,.8],[-.8,.6],[0.,0.]])
    v=np.array([[.2,-.4,.7],[-.1,.3,.2],[0.,0.,0.]])
    d=np.array([.8,.9,.4]); b=np.array([.3,.7,.5])
    qc,meta=head_memory_circuit(k,v,d,b,scale=scale)
    state=Statevector.from_instruction(qc).data
    observed,stats=decode_head_statevector(state,meta)
    assert np.allclose(observed,classical_head_reference(k,v,d,b),atol=1e-9)
    assert stats["anchor_probability_observed"]==pytest.approx(meta["anchor_probability"],abs=1e-10)
    assert meta["intermediate_memory_measurements"]==0
    assert meta["all_value_columns_encoded"]
    q=np.array([.4,-.7])
    for c in range(3):
        x=head_readout_circuit(qc,meta,q,c,"x").remove_final_measurements(inplace=False)
        psi=Statevector.from_instruction(x).data
        plus=abs(psi[0])**2; minus=abs(psi[1<<meta["anchor_qubit"]])**2
        read=scale*np.linalg.norm(q)*(plus-minus)/(2*meta["anchor_probability"])
        assert read==pytest.approx(q@observed[:,c],abs=1e-9)


def test_32_qubit_budget_and_full_head_shape():
    k=np.zeros((18,128)); v=k.copy(); d=np.ones(18); b=np.zeros(18)
    with pytest.raises(ValueError,match="exceeds budget"):
        head_memory_circuit(k,v,d,b)
    with pytest.raises(ValueError,match="hard ceiling"):
        head_memory_circuit(k[:1],v[:1],d[:1],b[:1],max_qubits=33)
    qc,meta=head_memory_circuit(k[:1],v[:1],d[:1],b[:1])
    assert qc.num_qubits==16 and meta["matrix_data_qubits"]==14
    assert head_update_parameters(k[0],v[0],1.,0.,1.)[-1]==1.


def test_reset_only_herald():
    k=np.array([[.5,.5],[.3,.4]])
    v=np.array([[.2,-.2],[.4,.1]])
    qc,meta=head_memory_circuit(k,v,[.8,.9],[.3,.5],flag_mode="reset")
    assert meta["intermediate_herald_measurements"]==2
    assert meta["intermediate_memory_resets"]==0
    assert qc.count_ops()["reset"]==2
    for op in qc.data:
        if op.operation.name in ("measure","reset"):
            assert qc.find_bit(op.qubits[0]).index==meta["memory_qubits"]
