"""V5.7 circuit primitives and variance-bound partition policies.

The partition selector uses only independent operand energies, never the
native dot product or teacher outputs. All outputs are measured readouts.
"""
import math
import numpy as np


def partition_bound(a, b, order, block):
    """Sum of squared norm products (a bound on shot-normalized variance)."""
    aa=np.asarray(a,dtype=np.float64)[order]
    bb=np.asarray(b,dtype=np.float64)[order]
    starts=np.arange(0,len(order),block)
    return float(np.sum(np.add.reduceat(aa*aa,starts)*np.add.reduceat(bb*bb,starts)))


def partition(a,b,block):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or block<1:
        raise ValueError("Invalid overlap partition")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite overlap operands")
    n=len(a)
    original=np.arange(n)
    if block>=n:
        return original
    # Stable permutations preserve coordinate pairing, including zeros/tails.
    # Round-robin ordering scatters large magnitudes between blocks.
    count=math.ceil(n/block)
    def stripe(magnitude):
        ordered=np.argsort(-magnitude,kind="stable")
        return np.concatenate([ordered[j::count] for j in range(count)])
    aabs=np.abs(a.astype(np.float64)); babs=np.abs(b.astype(np.float64))
    tiny=np.finfo(np.float64).tiny
    ratio=np.log(np.maximum(aabs,tiny))-np.log(np.maximum(babs,tiny))
    candidates=(original,np.argsort(ratio,kind="stable"),
                stripe(aabs),stripe(babs))
    return min(candidates,key=lambda idx:partition_bound(a,b,idx,block))


def fused_swiglu_circuit(g,u,gs,us):
    """Measure sigmoid(code(g)) times signed g and u in one circuit.

    Use the same input-independent ten-bit sigmoid table as QFull.
    Classical host prepares the independent operands/ranges and code, not g*u.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    from .qwen35_qfull import BITS,LEVELS,FUNCTIONS,angles
    if not all(math.isfinite(x) for x in (g,u,gs,us)) or gs<abs(g) or us<abs(u):
        raise ValueError("Invalid fused activation operands")
    lo,hi,_=FUNCTIONS["sigmoid"]
    raw=round((g-lo)*LEVELS/(hi-lo))
    code=max(0,min(LEVELS,raw))
    qc=QuantumCircuit(BITS+3,3)
    for i in range(BITS):
        if code>>i&1:
            qc.x(i)
    qc.append(UCRYGate(list(angles("sigmoid"))),[BITS,*range(BITS)])
    qc.ry(math.acos(float(np.clip(g/gs if gs else 0.,-1.,1.))),BITS+1)
    qc.ry(math.acos(float(np.clip(u/us if us else 0.,-1.,1.))),BITS+2)
    qc.measure([BITS,BITS+1,BITS+2],[0,1,2])
    return qc,{"scale_a":gs,"scale_b":us,"gate":g,"up":u,"code":code,
               "bits":BITS,"clipped":raw!=code}


def decode_fused(counts,shots,meta):
    from .qwen35_extended import decode_swiglu
    return decode_swiglu(counts,shots,meta["scale_a"],meta["scale_b"])
