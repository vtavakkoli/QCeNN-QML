"""V3 persistent, heralded amplitude memory for actual Qwen Gated DeltaNet.

One independent register per value column. The augmented amplitude is
[ S[:,j]/C, anchor=1 ]. The state is evolved by unitary dilations with
herald flags; no classical recurrence or state preparation from an
updated state is used in selected measured coordinates. Other model
operators remain V2 dispatch. Prefix circuits are replayed for classical
output readout; this is not coherent end-to-end autoregressive inference.
"""
import math
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from .qwen35_qfull import QFullBackend
from .qwen35_hybrid import delta_scan

MEMORY_VERSION="anchored-delta-dilation-v1"


def update_block(key,value,g,beta,scale=1.):
    """Only current input coefficients enter gate construction (no state)."""
    k=np.asarray(key,dtype=np.float64)
    if k.ndim!=1 or not k.size or not np.isfinite(k).all():
        raise ValueError("Invalid key")
    if not all(math.isfinite(x) for x in (value,g,beta,scale)) or g>1e-7 or not 0<=beta<=1 or scale<=0:
        raise ValueError("Invalid decay, beta, value or scale")
    norm=float(np.linalg.norm(k))
    decay=math.exp(min(g,0.))
    gamma=beta*norm*norm
    b=beta*norm*value/scale
    matrix=np.array([[decay*(1-gamma),b],[0.,1.]],dtype=np.float64)
    u,s,vt=np.linalg.svd(matrix)
    alpha=max(1.,decay,float(s[0]))
    return k/norm if norm else np.eye(1,len(k),0)[0],decay,u,s/alpha,vt,alpha


def reference_probability(keys,values,g,beta,scale):
    log_alpha=0.
    for k,v,gg,bb in zip(keys,values,g,beta,strict=True):
        log_alpha+=math.log(update_block(k,float(v),float(gg),float(bb),scale)[-1])
    return math.exp(-2*log_alpha)


def _prepare(qc,rows,flag,vector,inverse=False):
    """Data-branch-only signed RY tree. No generic StatePreparation or HLS."""
    from qiskit.circuit.library import UCRYGate
    x=np.asarray(vector,dtype=np.float64)
    p=np.zeros(1<<len(rows)); p[:len(x)]=x
    norm=float(np.linalg.norm(p))
    if norm: p/=norm
    else: p[0]=1.
    order=list(range(len(rows)-1,-1,-1))
    if inverse: order.reverse()
    for target in order:
        groups=p.reshape(-1,2,1<<target)
        if target:
            left=np.linalg.norm(groups[:,0,:],axis=-1); right=np.linalg.norm(groups[:,1,:],axis=-1)
        else:
            left=groups[:,0,0]; right=groups[:,1,0]
        a=2*np.arctan2(right,left)
        if inverse: a=-a
        qc.append(UCRYGate(np.concatenate((a,np.zeros_like(a))).tolist()),
                  [rows[target],*rows[target+1:],flag])


def _orthogonal(qc,rows,flag,o):
    """Real O(2) on flag when row is zero, including det=-1."""
    from qiskit.circuit.library import UCRYGate
    if np.linalg.det(o)<0:
        qc.x(rows)
        qc.mcp(math.pi,rows,flag)
        qc.x(rows)
    angle=2*math.atan2(float(o[1,0]),float(o[0,0]))
    a=[angle]+[0.] *((1<<len(rows))-1)
    qc.append(UCRYGate(a),[flag,*rows])


def _step(qc,rows,flag,herald,key,value,g,beta,scale):
    from qiskit.circuit.library import UCRYGate
    direction,a,u,s,vt,alpha=update_block(key,value,g,beta,scale)
    _prepare(qc,rows,flag,direction,inverse=True)
    _orthogonal(qc,rows,flag,vt)
    n=1<<len(rows)
    # Controls are row bits, then anchor flag. Unused anchor-sector rows
    # are kept separate; their evolution cannot enter the occupied subspace.
    sig=np.concatenate((np.full(n,a/alpha),np.full(n,1./alpha)))
    sig[0],sig[n]=s
    qc.append(UCRYGate((2*np.arccos(np.clip(sig,0.,1.))).tolist()),
              [herald,*rows,flag])
    _orthogonal(qc,rows,flag,u)
    _prepare(qc,rows,flag,direction)
    return alpha


def memory_circuit(keys,values,g,beta,query,*,scale=1.,basis="x",flag_mode="deferred",max_qubits=20):
    """A single persistent memory circuit for one column and one prefix.

    Deferred mode keeps all herald ancillas until the final measurements.
    Reset mode measures and resets ONLY the herald between updates.
    Both keep the memory register unmeasured until the final readout.
    """
    from qiskit import QuantumCircuit
    k=np.asarray(keys,dtype=np.float64); v=np.asarray(values,dtype=np.float64)
    g=np.asarray(g,dtype=np.float64); b=np.asarray(beta,dtype=np.float64); q=np.asarray(query,dtype=np.float64)
    if k.ndim!=2 or len(k)<1 or q.shape!=(k.shape[1],) or any(x.shape!=(len(k),) for x in (v,g,b)):
        raise ValueError("Invalid memory prefix shapes")
    if not np.isfinite(q).all() or basis not in ("x","z") or flag_mode not in ("deferred","reset"):
        raise ValueError("Invalid readout configuration")
    n=max(1,(k.shape[1]-1).bit_length()); m=n+1; t=len(k)
    width=m+(t if flag_mode=="deferred" else 1)
    if width>max_qubits: raise RuntimeError(f"Persistent memory width {width} exceeds {max_qubits}")
    qc=QuantumCircuit(width,m+t)
    rows=list(range(n)); anchor=n
    qc.x(anchor) # fixed initial reference, independent of all inputs
    log_alpha=0.
    for j in range(t):
        herald=m+j if flag_mode=="deferred" else m
        alpha=_step(qc,rows,anchor,herald,k[j],float(v[j]),float(g[j]),float(b[j]),scale)
        log_alpha+=math.log(alpha)
        if flag_mode=="reset":
            qc.measure(herald,m+j); qc.reset(herald)
    if basis=="x":
        _prepare(qc,rows,anchor,q,inverse=True)
        qc.h(anchor)
    qc.measure(range(m),range(m))
    if flag_mode=="deferred":
        qc.measure(range(m,m+t),range(m,m+t))
    meta={"memory_qubits":m,"herald_bits":t,"total_qubits":width,"basis":basis,
          "flag_mode":flag_mode,"anchor_index":1<<n,"reference_probability":math.exp(-2*log_alpha),
          "scale":scale,"query_norm":float(np.linalg.norm(q)),
          "memory_initializations":1,"intermediate_memory_measurements":0,
          "intermediate_memory_resets":0,"classical_recurrent_state_updates":0}
    qc.metadata=meta
    return qc,meta


def decode_readout(x_counts,z_counts,shots,meta):
    """Unbiased ideal-gate signed readout, using known anchor amplitude.

    For accepted flags the unnormalized anchor is 1/prod(alpha).
    E[p_plus-p_minus] = 2 p_anchor * (qhat^T S/C). The independent
    Z-basis experiment audits the predicted anchor probability.
    """
    m=meta["memory_qubits"]; t=meta["herald_bits"]; anchor=meta["anchor_index"]
    def collect(counts):
        if sum(counts.values())!=shots: raise RuntimeError("Shot count mismatch")
        out={}
        for key,count in counts.items():
            bits=key.replace(" ","")
            if len(bits)!=m+t or set(bits)-{"0","1"} or count<0:
                raise RuntimeError("Invalid memory counts")
            x=int(bits,2)
            if x>>m==0: out[x]=out.get(x,0)+int(count)
        return out
    x,z=collect(x_counts),collect(z_counts)
    p=meta["reference_probability"]
    ref=z.get(anchor,0)
    if p<=0 or not ref or not sum(x.values()):
        raise RuntimeError("Insufficient accepted reference/readout shots; no fallback")
    nplus,nminus=x.get(0,0),x.get(anchor,0)
    diff=(nplus-nminus)/shots
    fac=meta["scale"]*meta["query_norm"]/(2*p)
    value=fac*diff
    se=abs(fac)*math.sqrt(max(0.,(nplus+nminus)/shots-diff**2)/shots)
    return {"value":value,"estimated_standard_error":se,"accepted_x":sum(x.values()),
            "accepted_z":sum(z.values()),"reference_hits":ref,"reference_expected":shots*p,
            "reference_frequency":ref/shots,"reference_zscore":(ref-shots*p)/math.sqrt(max(1.,shots*p*(1-p))),
            "plus_hits":nplus,"minus_hits":nminus}


def affine_expectation(q,k,v,g,beta):
    """Differentiable exact affine recurrence, not a quantum execution."""
    return delta_scan(q,k,v,g,beta,chunk=32)[0]


class PersistentMemoryRunner:
    """Bounded measured experiment, with raw counts for every prefix/column."""
    def __init__(self,args,out):
        from qiskit_aer import AerSimulator
        self.args=args; self.out=Path(out)
        self.audit=self.out/"measurements.jsonl"
        self.sim=AerSimulator(method="statevector",max_parallel_threads=args.threads,
                              max_parallel_experiments=1,max_parallel_shots=1)
        self.stats={"circuits":0,"shots":0,"compile_seconds":0.,"simulation_seconds":0.,
                    "max_qubits":0,"max_depth":0,"cx_total":0,"memory_readouts":0,
                    "cx_shot_weighted":0,"prefix_updates_per_circuit_total":0}
    def read(self,layer,head,col,keys,values,g,beta,query):
        from qiskit import transpile
        a=self.args
        if self.stats["circuits"]+2>a.max_circuits: raise RuntimeError("Memory circuit budget exhausted")
        p=reference_probability(keys,values,g,beta,a.memory_scale)
        if a.shots*p<a.min_reference_hits:
            raise RuntimeError(f"Expected reference hits {a.shots*p:.3g} below budget {a.min_reference_hits}")
        tick=perf_counter()
        x,meta=memory_circuit(keys,values,g,beta,query,scale=a.memory_scale,flag_mode=a.flag_mode,max_qubits=a.max_qubits)
        z,_=memory_circuit(keys,values,g,beta,query,scale=a.memory_scale,basis="z",flag_mode=a.flag_mode,max_qubits=a.max_qubits)
        seed=int(np.random.SeedSequence([a.seed,self.stats["circuits"],0x4d454d]).generate_state(1)[0])&0x7fffffff
        native=transpile([x,z],basis_gates=["u","cx","reset"],optimization_level=0,seed_transpiler=seed,num_processes=1)
        self.stats["compile_seconds"]+=perf_counter()-tick
        if any(c.num_qubits>a.max_qubits for c in native): raise RuntimeError("Transpiled width exceeded")
        tick=perf_counter()
        result=self.sim.run(native,shots=a.shots,seed_simulator=seed).result()
        self.stats["simulation_seconds"]+=perf_counter()-tick
        if not result.success: raise RuntimeError(str(result.status))
        counts=[result.get_counts(i) for i in range(2)]
        for c in native:
            cx=int(c.count_ops().get("cx",0)); self.stats["circuits"]+=1; self.stats["shots"]+=a.shots
            self.stats["cx_total"]+=cx; self.stats["cx_shot_weighted"]+=cx*a.shots
            self.stats["max_qubits"]=max(self.stats["max_qubits"],c.num_qubits)
            self.stats["max_depth"]=max(self.stats["max_depth"],c.depth())
            self.stats["prefix_updates_per_circuit_total"]+=len(keys)
        # Keep raw counts even if reference acceptance is inadequate.
        record={"layer":layer,"head":head,"column":col,"prefix":len(keys),"seed":seed,
                "metadata":meta,"counts_x":counts[0],"counts_z":counts[1],
                "depths":[c.depth() for c in native],"cx":[int(c.count_ops().get("cx",0)) for c in native]}
        try:
            decoded=decode_readout(*counts,a.shots,meta); record.update(decoded)
        except Exception as exc:
            record["error"]=str(exc); raise
        finally:
            with self.audit.open("a",encoding="utf-8") as f: f.write(json.dumps(record,allow_nan=False)+"\n")
        self.stats["memory_readouts"]+=1
        print("MEMORY",layer,head,col,len(keys),self.stats["circuits"],"/",a.max_circuits,flush=True)
        return decoded["value"]


class QMemoryBackend(QFullBackend):
    """All V2 operators, with a V3 exact affine/persistent memory dispatch.

    Default classical training/evaluation emulates the exact memory mean.
    V2 finite-shot surrogates may be applied to non-memory operators; memory
    shot variance and postselection are evaluated by actual scoped circuits.
    """
    def __init__(self,*args,memory_runner=None,memory_layers=(),memory_heads=(),memory_columns=(),
                 memory_plan=None,memory_scale=1.,flag_mode="deferred",**kwargs):
        super().__init__(*args,**kwargs)
        self.memory_runner=memory_runner; self.memory_layers=set(memory_layers)
        self.memory_heads=tuple(memory_heads); self.memory_columns=tuple(memory_columns)
        self.memory_plan=memory_plan; self.memory_scale=memory_scale; self.flag_mode=flag_mode
        self.memory_errors=[]
    def delta_state(self,i,q,k,v,g,beta):
        if not self.enabled("recurrence"):
            return super().delta_state(i,q,k,v,g,beta)
        expected=affine_expectation(q,k,v,g,beta)
        if i not in self.memory_layers: return expected
        if q.shape[0]!=1: raise RuntimeError("Measured memory requires one unpadded sequence")
        t,d=q.shape[-2:]; h=q.shape[1]; dv=v.shape[-1]
        if not self.memory_heads or not self.memory_columns or not set(self.memory_heads)<=set(range(h)) or not set(self.memory_columns)<=set(range(dv)):
            raise ValueError("Invalid memory scope")
        kn,vn,gn,bn,qn=[x[0].detach().float().cpu().numpy() for x in (k,v,g,beta,q)]
        width=max(1,(d-1).bit_length())+1+(t if self.flag_mode=="deferred" else 1)
        if self.memory_plan is not None:
            min_p=1.
            for head in self.memory_heads:
                for col in self.memory_columns:
                    log_alpha=0.
                    for j in range(t):
                        log_alpha+=math.log(update_block(kn[head,j],float(vn[head,j,col]),float(gn[head,j]),float(bn[head,j]),self.memory_scale)[-1])
                        min_p=min(min_p,math.exp(-2*log_alpha))
            self.memory_plan[str(i)]={"heads":list(self.memory_heads),"columns":list(self.memory_columns),
                "head_count":h,"value_dim":dv,"key_dim":d,"tokens":t,"circuits":2*len(self.memory_heads)*len(self.memory_columns)*t,
                "max_qubits":width,"minimum_reference_probability":min_p}
        if self.memory_runner is None: return expected
        out=expected.clone()
        # Every selected coordinate is overwritten by a measured readout.
        # The classical reference is used only for unselected coordinates
        # and post-measurement numerical error diagnostics.
        for head in self.memory_heads:
            for col in self.memory_columns:
                for j in range(t):
                    y=self.memory_runner.read(i,head,col,kn[head,:j+1],vn[head,:j+1,col],gn[head,:j+1],
                                              bn[head,:j+1],qn[head,j])
                    out[0,head,j,col]=y
                    self.memory_errors.append({"layer":i,"head":head,"column":col,"token":j,
                                               "measured":y,"expected":float(expected[0,head,j,col])})
        return out
