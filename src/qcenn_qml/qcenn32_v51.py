"""V5.1: query-dual, scale-normalized quantum history readout.

This is a complementary hybrid readout, not a measurement of V5's
persistent matrix state. The host propagates a query through known
input-only linear maps, not a value-dependent recurrent memory.
A quantum signed overlap estimates the final contraction with values.
No exact dot-product fallback, and no claim of coherent interlayer state.
"""
import math
import numpy as np

VERSION="qcenn32-v5.1-query-dual-readout"


def dual_coefficients(keys,decays,betas,query):
    """Return c such that q^T S_T = sum_j c_j v_j^T.

    S_0=0, S_j = d_j(I-b_j k_j k_j^T) S_(j-1) + b_j k_j v_j^T.
    Work backwards with r_T=q: c_j=b_j k_j^T r_j,
    r_(j-1)=d_j(r_j-c_j k_j).
    Coefficients do not use values or the recurrent state S.
    """
    k,d,b,q=[np.asarray(x,dtype=np.float64) for x in (keys,decays,betas,query)]
    if k.ndim!=2 or len(k)<1 or q.shape!=(k.shape[1],) or d.shape!=(len(k),) or b.shape!=d.shape:
        raise ValueError("Invalid history shapes")
    if not all(np.isfinite(x).all() for x in (k,d,b,q)):
        raise ValueError("Nonfinite history")
    if np.any((d<0)|(d>1)) or np.any((b<0)|(b>1)):
        raise ValueError("Invalid decay/beta")
    r=q.copy()
    c=np.empty(len(k),dtype=np.float64)
    for j in range(len(k)-1,-1,-1):
        c[j]=b[j]*float(k[j]@r)
        r=d[j]*(r-c[j]*k[j])
    if not np.isfinite(c).all(): raise RuntimeError("Nonfinite dual coefficients")
    return c


def history_overlap_circuit(coefficients,values,max_qubits=32):
    """Signed overlap over token history with separate norm scales.

    All coefficients of one selected value column enter the circuit.
    The host supplies only preparation vectors and their norms.
    Width is ceil(log2(T)) + 1 (at least two qubits).
    No postselection required; the final ancilla is measured.
    """
    from .qwen35_qfull import real_overlap
    c,v=[np.asarray(x,np.float64) for x in (coefficients,values)]
    if c.ndim!=1 or c.shape!=v.shape or not len(c) or not np.isfinite(c).all() or not np.isfinite(v).all():
        raise ValueError("Invalid overlap inputs")
    if not 1<=max_qubits<=32: raise ValueError("Hard ceiling 32")
    qc,scale=real_overlap(c,v,max_qubits)
    return qc,{"history_tokens":len(c),"logical_qubits":qc.num_qubits,
               "coefficient_norm":float(np.linalg.norm(c)),
               "value_norm":float(np.linalg.norm(v)),
               "scale":float(scale),"postselection":False}


def decode_history_counts(counts,shots,scale):
    """Unbiased signed overlap and Wilson interval for P(ancilla=0).

    Wilson interval avoids reporting zero uncertainty at all-equal shots.
    Standard error is the empirical plug-in estimate; Wilson limits
    are the more robust uncertainty diagnostic at the boundaries.
    """
    if shots<1 or scale<0 or not math.isfinite(scale) or set(counts)-{"0","1"} or sum(counts.values())!=shots or any(n<0 or int(n)!=n for n in counts.values()):
        raise ValueError("Invalid overlap measurement")
    p=counts.get("0",0)/shots
    m=2*p-1
    z=1.959963984540054
    den=1+z*z/shots
    center=(p+z*z/(2*shots))/den
    half=z*math.sqrt(p*(1-p)/shots+z*z/(4*shots*shots))/den
    lo=max(0.,center-half); hi=min(1.,center+half)
    return {"value":scale*m,"standard_error":scale*math.sqrt(max(0.,1-m*m)/shots),
            "wilson95":[scale*(2*lo-1),scale*(2*hi-1)],"shots":shots,
            "plus_hits":int(counts.get("0",0)),"minus_hits":int(counts.get("1",0))}


def exact_overlap_from_statevector(state,scale):
    """Simulator diagnostic only; not used for sampled inference."""
    psi=np.asarray(state,np.complex128)
    if psi.ndim!=1 or len(psi)<4 or len(psi)&(len(psi)-1): raise ValueError("Invalid statevector")
    mid=len(psi)//2
    return float(scale*(np.vdot(psi[:mid],psi[:mid]).real-np.vdot(psi[mid:],psi[mid:]).real))


def worst_case_shots(scale,absolute_error,confidence=.95):
    """Hoeffding bound for signed variables in [-scale,+scale].

    P(|mean-error| >= absolute_error) <= 2 exp(-N*error^2/(2 scale^2)).
    This is a conservative absolute-error bound, not an observed cost.
    """
    if scale<0 or absolute_error<=0 or not 0<confidence<1 or not all(math.isfinite(x) for x in (scale,absolute_error,confidence)):
        raise ValueError("Invalid accuracy request")
    return max(1,math.ceil(2*(scale/absolute_error)**2*math.log(2/(1-confidence))))


def summarize_readouts(rows,relative_floor=1e-12):
    """Aggregate physical readout errors, never infer quality from model logits alone."""
    if not rows: raise ValueError("No sampled readouts")
    want=np.array([r["reference"] for r in rows],np.float64)
    got=np.array([r["value"] for r in rows],np.float64)
    err=got-want
    signal=float(np.linalg.norm(want))
    rms=float(np.sqrt(np.mean(want**2)))
    return {"coordinates":len(rows),"absolute_rmse":float(np.sqrt(np.mean(err**2))),
            "signal_rms":rms,"relative_rmse":float(np.linalg.norm(err)/signal) if rms>relative_floor else None,
            "max_absolute_error":float(np.max(np.abs(err))),
            "sign_agreement":float(np.mean(np.sign(got)==np.sign(want))),
            "wilson95_coverage":float(np.mean([r["wilson95"][0]<=r["reference"]<=r["wilson95"][1] for r in rows])),
            "shots":sum(r["shots"] for r in rows)}
