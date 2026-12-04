"""Measured, fixed-point quantum softmax for real attention logits.

Host loads quantized score deficits, not exponential weights or normalized
probabilities. The circuit loads a score register in superposition, applies
a universal (input-independent) exponential rotation and uncomputes the score
register. The conditional address distribution is the encoded softmax.
"""
import math
from functools import lru_cache

import numpy as np


def encode_deficits(scores,bits=8,fraction_bits=4):
    """Stable fixed-point input encoding, with explicit saturation telemetry."""
    z=np.asarray(scores,dtype=np.float64)
    if z.ndim!=1 or not z.size or not np.isfinite(z).all():
        raise ValueError("Expected finite nonempty allowed scores")
    if not 2<=bits<=10 or not 0<=fraction_bits<=bits:
        raise ValueError("Invalid fixed-point precision")
    scale=1<<fraction_bits
    maximum=(1<<bits)-1
    gaps=z.max()-z
    if not np.isfinite(gaps).all():
        raise ValueError("Nonfinite score gap")
    # Shift is softmax-invariant. No exponential or normalizer is computed.
    rounded=np.rint(np.minimum(gaps,(maximum+1)/scale)*scale)
    codes=np.minimum(rounded,maximum).astype(np.int64)
    clipped=int(np.count_nonzero(gaps>maximum/scale))
    return codes,{"clipped_gaps":clipped,"max_gap":float(gaps.max()),
                  "max_encoding_error":float(np.max(np.abs(gaps-codes/scale)))}


@lru_cache(maxsize=32)
def exponential_angles(bits,fraction_bits):
    """Universal function of integer code, independent of all model scores."""
    return tuple(2*math.asin(math.exp(-code/(2*(1<<fraction_bits))))
                 for code in range(1<<bits))


def softmax_prefix(scores,bits=8,fraction_bits=4,max_qubits=14):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    from .coherent import uniform_records,qrom
    codes,info=encode_deficits(scores,bits,fraction_bits)
    n=len(codes)
    ib=max(1,(n-1).bit_length())
    width=ib+bits+1
    if width>max_qubits:
        raise ValueError(f"Quantum softmax needs {width} qubits, budget {max_qubits}")
    address=list(range(ib))
    reg=list(range(ib,ib+bits))
    flag=ib+bits
    qc=QuantumCircuit(width)
    qc.compose(uniform_records(n),address,inplace=True)
    loader=QuantumCircuit(ib+bits)
    qrom(loader,address,reg,codes.tolist())
    qc.compose(loader,[*address,*reg],inplace=True)
    qc.append(UCRYGate(list(exponential_angles(bits,fraction_bits))),[flag,*reg])
    qc.compose(loader.inverse(),[*address,*reg],inplace=True)
    qc.metadata={"index_bits":ib,"codes":codes.tolist(),"score_bits":bits,
                 "fraction_bits":fraction_bits,"score_register_uncomputed":True,
                 "exponential_rotation_input_independent":True,**info}
    return qc


def softmax_circuit(scores,bits=8,fraction_bits=4,max_qubits=14):
    from qiskit import QuantumCircuit
    prefix=softmax_prefix(scores,bits,fraction_bits,max_qubits)
    ib=prefix.metadata["index_bits"]
    qc=QuantumCircuit(prefix.num_qubits,ib+1)
    qc.compose(prefix,inplace=True)
    qc.measure(range(ib),range(ib))
    qc.measure(ib+bits,ib)
    qc.metadata=dict(prefix.metadata)
    return qc


def decode_softmax(counts,n,ib,shots):
    if n<1 or shots<1 or sum(counts.values())!=shots:
        raise RuntimeError("Incorrect softmax shot count")
    accepted=np.zeros(n,dtype=np.int64)
    for binary,count in counts.items():
        binary=binary.replace(" ","")
        if len(binary)!=ib+1 or any(b not in "01" for b in binary) or count<0:
            raise RuntimeError("Invalid quantum softmax measurement")
        code=int(binary,2)
        address=code&((1<<ib)-1)
        if address>=n and count:
            raise RuntimeError("Invalid padded key address measured")
        if code>>ib:
            accepted[address]+=count
    total=int(accepted.sum())
    if not total:
        raise RuntimeError("Zero accepted softmax shots; no classical fallback")
    # Conditional frequencies are the measurement readout, not host softmax.
    return accepted.astype(np.float64)/total,total
