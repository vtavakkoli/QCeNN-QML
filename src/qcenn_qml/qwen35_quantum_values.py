"""Fused quantum softmax and signed value expectations.

Input values are loaded as conditional single-qubit rotations, not
precomputed products or weighted sums. Reuse the clean score register after
softmax uncomputation, measuring several value components per circuit.
"""
import numpy as np
from .qwen35_quantum_softmax import softmax_prefix


def value_circuit(scores,values,bits=8,fraction_bits=4,max_qubits=14):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=2 or values.shape[0]!=len(scores) or not 1<=values.shape[1]<=bits or not np.isfinite(values).all():
        raise ValueError("Expected finite key-by-component matrix within score-register width")
    prefix=softmax_prefix(scores,bits,fraction_bits,max_qubits)
    ib=prefix.metadata["index_bits"]
    n,group=values.shape
    address=list(range(ib)); flag=ib+bits
    # The entire score register has been uncomputed to |0>. Reuse it.
    readout=list(range(ib,ib+group))
    scales=np.max(np.abs(values),axis=0)
    normalized=np.divide(values,scales,out=np.zeros_like(values),where=scales!=0)
    qc=QuantumCircuit(prefix.num_qubits,ib+1+group)
    qc.compose(prefix,inplace=True)
    for j,target in enumerate(readout):
        # E[Z | key i] = v_ij / scale_j. Padding is never populated.
        angles=np.zeros(1<<ib)
        angles[:n]=np.arccos(np.clip(normalized[:,j],-1.,1.))
        qc.append(UCRYGate(angles.tolist()),[target,*address])
    qc.measure(address,range(ib))
    qc.measure(flag,ib)
    qc.measure(readout,range(ib+1,ib+1+group))
    qc.metadata={**prefix.metadata,"value_scales":scales.tolist(),
        "value_components":group,"score_register_reused_after_uncompute":True,
        "classical_value_weighted_sum":False}
    return qc


def decode_values(counts,n,ib,scales,shots):
    """Conditional Z means and key histogram from raw joint measurements.

    The host sums observed signed bits, not attention probabilities times V.
    No raw values or classical weighted products enter this decoder.
    """
    scales=np.asarray(scales,dtype=np.float64)
    group=len(scales)
    if n<1 or shots<1 or group<1 or not np.isfinite(scales).all() or (scales<0).any() or sum(counts.values())!=shots:
        raise RuntimeError("Invalid joint measurement budget or scales")
    hist=np.zeros(n,dtype=np.int64)
    signed=np.zeros(group,dtype=np.int64)
    for binary,count in counts.items():
        binary=binary.replace(" ","")
        if len(binary)!=ib+1+group or any(b not in "01" for b in binary) or count<0:
            raise RuntimeError("Invalid joint measurement")
        code=int(binary,2)
        key=code&((1<<ib)-1)
        if key>=n and count:
            raise RuntimeError("Invalid padded key measured")
        if not (code>>ib)&1:
            continue
        hist[key]+=count
        packed=code>>(ib+1)
        for j in range(group):
            signed[j]+=count*(1-2*((packed>>j)&1))
    accepted=int(hist.sum())
    if not accepted:
        raise RuntimeError("Zero accepted value shots; no classical fallback")
    return signed.astype(np.float64)/accepted*scales,hist,accepted
