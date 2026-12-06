"""QCeNN-32 V5: bounded amplitude-encoded quantum operator circuits.

One full DeltaNet head uses a joint key/value address space and one anchor.
Inputs to circuit synthesis are classical token coefficients. The memory
itself is NOT re-prepared between updates. Exact statevector extraction is
a simulator diagnostic, not a physical readout primitive. No full coherent
LLM or speedup claim.
"""
import math
import numpy as np

VERSION="qcenn32-v5-amplitude-head-v1"


def width_for(d):
    if d<1: raise ValueError("Empty dimension")
    return max(1,(int(d)-1).bit_length())


def _guard(width,max_qubits):
    if not 1<=max_qubits<=32 or width>max_qubits:
        raise ValueError(f"Circuit width {width} exceeds budget {max_qubits} (hard ceiling 32)")


def _signed_tree(qc,data,addresses,vectors):
    """Prepare a signed normalized row conditional on the address register.

    Fixed offline rows only. No QRAM oracle is assumed. The multiplexed
    rotation count scales with bank size times embedding dimension.
    """
    from qiskit.circuit.library import UCRYGate
    x=np.asarray(vectors,np.float64)
    for target in range(len(data)-1,-1,-1):
        groups=x.reshape(-1,2,1<<target)
        if target:
            left=np.linalg.norm(groups[:,0,:],axis=-1)
            right=np.linalg.norm(groups[:,1,:],axis=-1)
        else:
            left=groups[:,0,0]; right=groups[:,1,0]
        theta=(2*np.arctan2(right,left)).tolist()
        controls=[*data[target+1:],*addresses]
        if controls: qc.append(UCRYGate(theta),[data[target],*controls])
        else: qc.ry(theta[0],data[target])


def embedding_circuit(weights,max_qubits=32):
    """U|address,0> = |address,normalized embedding(address)>.

    weights is an explicitly selected static bank of complete-width rows.
    The circuit preserves the local address in superposition. Offline row
    norms are necessary for recovering original unnormalized coordinates.
    Unused addresses map to |0>. Zero vectors have norm 0 and |0> encoding.
    """
    from qiskit import QuantumCircuit
    w=np.asarray(weights,np.float64)
    if w.ndim!=2 or not w.size or not np.isfinite(w).all(): raise ValueError("Invalid bank")
    count,d=w.shape; n=width_for(d); a=width_for(count); _guard(n+a,max_qubits)
    p=np.zeros((1<<a,1<<n)); norms=np.linalg.norm(w,axis=1)
    p[:,0]=1.
    for j in range(count):
        if norms[j]:
            p[j]=0.; p[j,:d]=w[j]/norms[j]
    qc=QuantumCircuit(n+a)
    _signed_tree(qc,list(range(n)),list(range(n,n+a)),p)
    return qc,{"data_qubits":n,"address_qubits":a,"dimension":d,"bank_rows":count,
               "row_norms":norms.tolist(),"rotation_table_entries":(1<<a)*((1<<n)-1),
               "logical_qubits":n+a,"full_vocabulary_bank":False}


def _on_pattern(qc,controls,pattern,target,angle):
    """No additional logical registers; explicit open controls."""
    from qiskit.circuit.library import RYGate
    if abs(angle)<1e-14: return
    if len(controls)!=len(pattern) or len(set(controls+[target]))!=len(controls)+1:
        raise ValueError("Invalid controls")
    zeros=[q for q,b in zip(controls,pattern,strict=True) if not b]
    if zeros: qc.x(zeros)
    if controls: qc.append(RYGate(float(angle)).control(len(controls)),[*controls,target])
    else: qc.ry(float(angle),target)
    if zeros: qc.x(zeros)


def _orthogonal_pair(qc,rows,anchor,o):
    """Apply real O(2) on {|all rows zero, anchor=0/1>}."""
    if np.linalg.det(o)<0:
        qc.x(rows); qc.mcp(math.pi,rows,anchor); qc.x(rows)
    angle=2*math.atan2(float(o[1,0]),float(o[0,0]))
    _on_pattern(qc,rows,[0]*len(rows),anchor,angle)


def _prepare_data(qc,rows,anchor,vector,inverse=False):
    # Ancilla-free signed RY tree, controlled on anchor=0.
    from .qwen35_qmemory import _prepare
    _prepare(qc,rows,anchor,vector,inverse=inverse)


def head_update_parameters(k,v,decay,beta,scale):
    """S' = decay(I-beta kk^T) S + beta k v^T.

    The nontrivial singular block on |khat,vhat> and the anchor is 2x2.
    All other key-direction value states have singular value
    decay*(1-beta||k||^2); orthogonal key states have singular value decay.
    No S-dependent gate coefficients or classical state update.
    """
    k,v=np.asarray(k,np.float64),np.asarray(v,np.float64)
    if k.ndim!=1 or v.ndim!=1 or not k.size or not v.size or not np.isfinite(k).all() or not np.isfinite(v).all():
        raise ValueError("Invalid key/value")
    if not all(math.isfinite(x) for x in (decay,beta,scale)) or not 0<=decay<=1 or not 0<=beta<=1 or scale<=0:
        raise ValueError("Invalid affine coefficients")
    kn,vn=float(np.linalg.norm(k)),float(np.linalg.norm(v))
    gamma=beta*kn*kn
    if gamma>1+1e-6: raise ValueError("Key update is not contractive")
    gamma=min(gamma,1.)
    dk=decay*(1-gamma); write=beta*kn*vn/scale
    block=np.array([[dk,write],[0.,1.]])
    u,s,vt=np.linalg.svd(block)
    alpha=max(1.,decay,float(s[0]))
    kh=k/kn if kn else np.eye(1,len(k),0)[0]
    vh=v/vn if vn else np.eye(1,len(v),0)[0]
    return kh,vh,dk,u,s/alpha,vt,alpha


def _step(qc,key,value,anchor,herald,k,v,decay,beta,scale):
    kh,vh,dk,u,s,vt,alpha=head_update_parameters(k,v,decay,beta,scale)
    rows=key+value
    _prepare_data(qc,key,anchor,kh,True)
    _prepare_data(qc,value,anchor,vh,True)
    _orthogonal_pair(qc,rows,anchor,vt)
    # Hierarchical uniformly controlled RY diagonal: four sparse corrections
    # instead of a dense 2^(key+value+anchor) rotation table.
    angle=lambda x:2*math.acos(float(np.clip(x,0.,1.)))
    base=angle(decay/alpha)
    ka=angle(dk/alpha); aa=angle(1./alpha)
    qc.ry(base,herald)
    _on_pattern(qc,[anchor],[1],herald,aa-base)
    _on_pattern(qc,key+[anchor],[0]*len(key)+[0],herald,ka-base)
    _on_pattern(qc,rows+[anchor],[0]*len(rows)+[0],herald,angle(s[0])-ka)
    _on_pattern(qc,rows+[anchor],[0]*len(rows)+[1],herald,angle(s[1])-aa)
    _orthogonal_pair(qc,rows,anchor,u)
    _prepare_data(qc,value,anchor,vh)
    _prepare_data(qc,key,anchor,kh)
    return alpha


def head_memory_circuit(keys,values,decays,betas,*,scale=1.,max_qubits=32,flag_mode="deferred"):
    """Joint full matrix state, not per-column replay.

    Deferred flags keep all updates unitary; reset mode measures and resets
    only the herald and records every success bit. The memory and anchor are
    never measured or reinitialized within the prefix. The circuit returns
    without final measurements (readout is separate).
    """
    from qiskit import QuantumCircuit
    k,v,d,b=[np.asarray(x,np.float64) for x in (keys,values,decays,betas)]
    if k.ndim!=2 or v.ndim!=2 or not len(k) or len(v)!=len(k) or d.shape!=(len(k),) or b.shape!=(len(k),):
        raise ValueError("Invalid head prefix")
    if flag_mode not in ("deferred","reset"): raise ValueError("Invalid herald mode")
    nk,nv=width_for(k.shape[1]),width_for(v.shape[1]); m=nk+nv+1
    t=len(k); width=m+(t if flag_mode=="deferred" else 1); _guard(width,max_qubits)
    qc=QuantumCircuit(width,t if flag_mode=="reset" else 0)
    key=list(range(nk)); value=list(range(nk,nk+nv)); anchor=nk+nv
    qc.x(anchor); logalpha=0.
    for j in range(t):
        herald=m+j if flag_mode=="deferred" else m
        alpha=_step(qc,key,value,anchor,herald,k[j],v[j],float(d[j]),float(b[j]),scale)
        logalpha+=math.log(alpha)
        if flag_mode=="reset":
            qc.measure(herald,j); qc.reset(herald)
    meta={"key_dim":k.shape[1],"value_dim":v.shape[1],"key_qubits":nk,"value_qubits":nv,
          "matrix_data_qubits":nk+nv,"anchor_qubit":anchor,"memory_qubits":m,
          "logical_qubits":width,"prefix_tokens":t,"flag_mode":flag_mode,"scale":float(scale),
          "anchor_probability":math.exp(-2*logalpha),"memory_initializations":1,
          "intermediate_memory_measurements":0,"intermediate_memory_resets":0,
          "intermediate_herald_measurements":t if flag_mode=="reset" else 0,
          "classical_recurrent_state_updates":0,"all_value_columns_encoded":True}
    qc.metadata=meta
    return qc,meta


def decode_head_statevector(state,meta):
    """Read all amplitudes from a deferred simulator state, not a QPU API."""
    if meta["flag_mode"]!="deferred": raise ValueError("Statevector decode requires deferred flags")
    psi=np.asarray(state,np.complex128)
    m=meta["memory_qubits"]; nk=meta["key_qubits"]; nv=meta["value_qubits"]
    if psi.shape!=(1<<meta["logical_qubits"],): raise ValueError("Statevector shape")
    accepted=psi[:1<<m]
    anchor=accepted[1<<(m-1)]
    if abs(anchor)<1e-15: raise RuntimeError("Vanishing anchor amplitude")
    block=accepted[:1<<(m-1)].reshape(1<<nv,1<<nk).T
    decoded=block[:meta["key_dim"],:meta["value_dim"]]*meta["scale"]/anchor
    if np.max(np.abs(decoded.imag))>1e-8: raise RuntimeError("Unexpected imaginary memory")
    return decoded.real,{"anchor_probability_observed":float(abs(anchor)**2),
                         "herald_acceptance_probability":float(np.vdot(accepted,accepted).real)}


def head_readout_circuit(memory,meta,query,column,basis="x"):
    """Physical signed scalar readout q^T S[:,column] with postselection.

    X readout aligns the query and column on the all-zero data address and
    interferes with the anchor. Z audits the anchor probability. All other
    columns are still present in the same quantum memory register.
    """
    from qiskit import QuantumCircuit
    q=np.asarray(query,np.float64)
    if q.shape!=(meta["key_dim"],) or not np.isfinite(q).all() or not 0<=column<meta["value_dim"] or basis not in ("x","z"):
        raise ValueError("Invalid query or column")
    m=meta["memory_qubits"]; t=meta["prefix_tokens"]; nk=meta["key_qubits"]
    qc=QuantumCircuit(meta["logical_qubits"],m+t)
    mapping=list(range(m,m+t)) if meta["flag_mode"]=="reset" else []
    qc.compose(memory,qubits=list(range(qc.num_qubits)),clbits=mapping,inplace=True)
    a=meta["anchor_qubit"]
    if basis=="x":
        _prepare_data(qc,list(range(nk)),a,q,True)
        qc.x(a)
        for j in range(meta["value_qubits"]):
            if (column>>j)&1: qc.cx(a,nk+j)
        qc.x(a); qc.h(a)
    qc.measure(range(m),range(m))
    if meta["flag_mode"]=="deferred": qc.measure(range(m,m+t),range(m,m+t))
    return qc


def decode_head_counts(x,z,shots,meta,query):
    from .qwen35_qmemory import decode_readout
    m=meta["memory_qubits"]
    return decode_readout(x,z,shots,{"memory_qubits":m,"herald_bits":meta["prefix_tokens"],
                         "anchor_index":1<<(m-1),"reference_probability":meta["anchor_probability"],
                         "scale":meta["scale"],"query_norm":float(np.linalg.norm(query))})


def classical_head_reference(keys,values,decays,betas):
    """Independent diagnostic only; not used in circuit preparation."""
    k,v,d,b=[np.asarray(x,np.float64) for x in (keys,values,decays,betas)]
    s=np.zeros((k.shape[1],v.shape[1]))
    for kk,vv,dd,bb in zip(k,v,d,b,strict=True):
        s=dd*s
        s=s+bb*np.outer(kk,vv-kk@s)
    return s
