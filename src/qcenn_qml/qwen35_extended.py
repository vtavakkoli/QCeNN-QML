"""Bounded measured Qwen3.5 operator conversion, separate from QSV.

Delta: causal innovation/readout dot products measured in circuits, with
host decay coefficients and measured innovation history. No persistent
coherent state. RMS: measured squared norm by independent uniform-index
sampling. MLP: all selected gate/up/down projection dots measured, optional
measured SwiGLU. LM head: explicitly selected vocabulary rows, not full-vocabulary
inference unless all IDs are explicitly requested. No hidden exact fallback.
"""
import argparse
import contextlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import MethodType
import zipfile

import numpy as np
import torch

from .qwen35_measured import MeasuredBackend, REFERENCE_SHA, REFERENCE_REV, required_circuits
from functools import lru_cache
from .qwen35_hybrid import hybrid_kernel, load_bank, module_map
from .qwen35_fast_eval import load_model, logits, check_calls, sha256
from .qwen35_attention import save_report


def rms_circuit(x,max_qubits=14):
    """Uniform index -> RY encoding of x_i/scale -> probability of 1.

    A pair of independently controlled rotations and joint 11 measurement
    would estimate x_i^2 but is unnecessarily noisy. Instead load raw signed
    amplitude via RY(2 asin(x_i/scale)); flag probability is x_i^2/scale^2.
    Host computes neither squares nor mean. Includes every real coordinate.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    from .coherent import uniform_records
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid RMS input")
    ib=max(1,(len(x)-1).bit_length())
    if ib+1>max_qubits:
        raise ValueError("RMS circuit width budget")
    scale=float(np.max(np.abs(x)))
    angles=np.zeros(1<<ib)
    if scale: angles[:len(x)]=2*np.arcsin(np.clip(x/scale,-1.,1.))
    qc=QuantumCircuit(ib+1,1)
    qc.compose(uniform_records(len(x)),range(ib),inplace=True)
    qc.append(UCRYGate(angles.tolist()),[ib,*range(ib)])
    qc.measure(ib,0)
    return qc,scale


def decode_rms(counts,shots,scale):
    if set(counts)-{"0","1"} or sum(counts.values())!=shots or shots<1:
        raise RuntimeError("Invalid RMS measurement")
    return scale**2*counts.get("1",0)/shots


@lru_cache(maxsize=1)
def sigmoid_angles():
    """Input-independent sigmoid function over signed 8-bit codes."""
    return tuple(2*math.asin(math.sqrt(1/(1+math.exp(-(i-128)/16))))
                 for i in range(256))


def swiglu_circuit(g,u,gs,us):
    """E[Z_g Z_u 1_flag] = (g/gs)(u/us) sigmoid(encoded g).

    The signed gate and up activations load into separate qubits. A fixed
    8-bit function rotation evaluates sigmoid, not a host activation lookup.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    if not all(math.isfinite(x) for x in (g,u,gs,us)) or gs<abs(g) or us<abs(u):
        raise ValueError("Invalid activation scales")
    raw=round(g*16)+128
    code=max(0,min(255,raw))
    qc=QuantumCircuit(11,3)
    for i in range(8):
        if (code>>i)&1: qc.x(i)
    qc.append(UCRYGate(list(sigmoid_angles())),[8,*range(8)])
    qc.ry(math.acos(float(np.clip(g/gs if gs else 0.,-1.,1.))),9)
    qc.ry(math.acos(float(np.clip(u/us if us else 0.,-1.,1.))),10)
    qc.measure([8,9,10],[0,1,2])
    return qc,code,raw!=code


def decode_swiglu(counts,shots,gs,us):
    if shots<1 or sum(counts.values())!=shots or set(counts)-{format(i,"03b") for i in range(8)}:
        raise RuntimeError("Invalid activation measurement")
    signed=0
    for bits,n in counts.items():
        i=int(bits,2)
        if i&1: signed+=n*(1-2*((i>>1)&1))*(1-2*((i>>2)&1))
    return gs*us*signed/shots


class ExtendedBackend(MeasuredBackend):
    def __init__(self,args,directory):
        super().__init__(args,directory)
        self.stats["extended_calls"]={}
        self.stats["local_operator_errors"]={}

    def compare(self,layer,kind,observed,reference):
        """Independent local error diagnostic only, never inference input."""
        a=observed.detach().float(); b=reference.detach().float()
        if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise RuntimeError("Invalid local comparison")
        d=a-b
        record=self.stats["local_operator_errors"].setdefault(f"{layer}:{kind}",
            {"elements":0,"sse":0.,"sae":0.,"reference_energy":0.,"max_abs_error":0.})
        record["elements"]+=d.numel()
        record["sse"]+=float(d.square().sum())
        record["sae"]+=float(d.abs().sum())
        record["reference_energy"]+=float(b.square().sum())
        record["max_abs_error"]=max(record["max_abs_error"],float(d.abs().max()))

    def hit(self,name):
        d=self.stats["extended_calls"]; d[name]=d.get(name,0)+1

    def dots(self,layer,kind,a,b):
        """Measure all rows of A against all rows of B, without host matmul.

        Chunk the input list by batch to avoid materializing a huge Cartesian
        product. Existing narrow overlap backend validates every shot.
        """
        a=np.asarray(a,dtype=np.float32); b=np.asarray(b,dtype=np.float32)
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1]:
            raise ValueError("Dot matrix shape mismatch")
        if self.stats["circuits"]+len(a)*len(b)>self.args.max_circuits:
            raise RuntimeError("Operator circuit budget exceeded; no fallback")
        out=np.empty((len(a),len(b)),dtype=np.float32)
        for start in range(0,len(a)*len(b),self.args.batch_circuits):
            batch=[]
            for idx in range(start,min(start+self.args.batch_circuits,len(a)*len(b))):
                i,j=divmod(idx,len(b)); batch.append(((i,j),a[i],b[j]))
            values=self.measure(layer,kind,batch)
            for (tag,_,_),val in zip(batch,values,strict=True): out[tag]=val
        return out

    def linear(self,layer,kind,x,weight,bias=None):
        shape=x.shape
        a=x.detach().float().reshape(-1,shape[-1]).cpu().numpy()
        b=weight.detach().float().cpu().numpy()
        y=torch.from_numpy(self.dots(layer,kind,a,b)).to(x.device).reshape(*shape[:-1],len(b))
        if bias is not None: y=y+bias.float()
        y=y.to(x.dtype)
        # Diagnostic is evaluated only after the measured output exists.
        exact=torch.nn.functional.linear(x.float(),weight.float(),None if bias is None else bias.float())
        self.compare(layer,kind,y,exact.to(x.dtype))
        return y

    def norm(self,layer,name,x,weight,eps):
        from qiskit import transpile
        a=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        means=[]
        if self.stats["circuits"]+len(a)>self.args.max_circuits:
            raise RuntimeError("RMS budget exceeded")
        for start in range(0,len(a),self.args.batch_circuits):
            batch=a[start:start+self.args.batch_circuits]
            seed=int(np.random.SeedSequence([self.args.seed,0x524d,self.stats["circuits"]]).generate_state(1)[0])&0x7fffffff
            tick=perf_counter()
            built=[rms_circuit(row,self.args.max_qubits) for row in batch]
            native=transpile([p[0] for p in built],basis_gates=["u","cx"],optimization_level=0,seed_transpiler=seed,num_processes=1)
            self.stats["compile_seconds"]+=perf_counter()-tick
            self.stats["circuits"]+=len(native)
            tick=perf_counter()
            result=self.sim.run(native,shots=self.args.shots,seed_simulator=seed).result()
            self.stats["simulation_seconds"]+=perf_counter()-tick
            if not result.success: raise RuntimeError(str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kr=record["kinds"].setdefault(name,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,(qc,(_,scale)) in enumerate(zip(native,built,strict=True)):
                    counts=result.get_counts(i); mean=decode_rms(counts,self.args.shots,scale)
                    if scale and mean<=0: raise RuntimeError("Nonzero RMS vector with zero measured mass; raise shots")
                    means.append(mean)
                    cx=int(qc.count_ops().get("cx",0)); depth=qc.depth()
                    for obj in (self.stats,record,kr): obj["shots"]+=self.args.shots
                    for obj in (record,kr): obj["circuits"]+=1
                    self.stats["max_qubits"]=max(self.stats["max_qubits"],qc.num_qubits)
                    self.stats["max_depth"]=max(self.stats["max_depth"],depth)
                    self.stats["cx_total"]+=cx; self.stats["cx_shot_weighted"]+=cx*self.args.shots
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":name,"row":start+i,
                        "counts":counts,"scale":scale,"mean_square":mean,"seed":seed,
                        "qubits":qc.num_qubits,"depth":depth,"cx":cx},allow_nan=False)+"\n")
            print("MEASURED",layer,name,self.stats["circuits"],"/",self.args.max_circuits,flush=True)
        ms=torch.tensor(means,device=x.device,dtype=torch.float32).reshape(*x.shape[:-1],1)
        # Native RMSNorm's final reciprocal root and gain remain classical.
        out=(x.float()*torch.rsqrt(ms+eps)*(1.+weight.float())).to(x.dtype)
        exact=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)*(1.+weight.float())).to(x.dtype)
        self.compare(layer,name,out,exact)
        return out

    def swiglu(self,layer,gate,up):
        from qiskit import transpile
        if gate.shape!=up.shape: raise ValueError("SwiGLU shape mismatch")
        shape=gate.shape
        a=gate.detach().float().reshape(-1,shape[-1]).cpu().numpy()
        b=up.detach().float().reshape(a.shape).cpu().numpy()
        gs=np.max(np.abs(a),axis=-1); us=np.max(np.abs(b),axis=-1)
        out=np.empty_like(a)
        if self.stats["circuits"]+a.size>self.args.max_circuits:
            raise RuntimeError("SwiGLU circuit budget exceeded")
        kind="mlp-swiglu"
        for start in range(0,a.size,self.args.batch_circuits):
            tags=[divmod(idx,a.shape[1]) for idx in range(start,min(start+self.args.batch_circuits,a.size))]
            seed=int(np.random.SeedSequence([self.args.seed,0x5357,self.stats["circuits"]]).generate_state(1)[0])&0x7fffffff
            tick=perf_counter()
            built=[swiglu_circuit(float(a[i,j]),float(b[i,j]),float(gs[i]),float(us[i])) for i,j in tags]
            native=transpile([p[0] for p in built],basis_gates=["u","cx"],optimization_level=0,seed_transpiler=seed,num_processes=1)
            self.stats["compile_seconds"]+=perf_counter()-tick
            self.stats["circuits"]+=len(native)
            tick=perf_counter()
            result=self.sim.run(native,shots=self.args.shots,seed_simulator=seed).result()
            self.stats["simulation_seconds"]+=perf_counter()-tick
            if not result.success: raise RuntimeError(str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kr=record["kinds"].setdefault(kind,{"circuits":0,"shots":0,"clipped":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for ix,((i,j),qc,(_,code,clipped)) in enumerate(zip(tags,native,built,strict=True)):
                    counts=result.get_counts(ix)
                    val=decode_swiglu(counts,self.args.shots,float(gs[i]),float(us[i]))
                    out[i,j]=val
                    cx=int(qc.count_ops().get("cx",0)); depth=qc.depth()
                    for obj in (self.stats,record,kr): obj["shots"]+=self.args.shots
                    for obj in (record,kr): obj["circuits"]+=1
                    kr["clipped"]+=int(clipped)
                    self.stats["max_qubits"]=max(self.stats["max_qubits"],qc.num_qubits)
                    self.stats["max_depth"]=max(self.stats["max_depth"],depth)
                    self.stats["cx_total"]+=cx; self.stats["cx_shot_weighted"]+=cx*self.args.shots
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":kind,
                        "component":[i,j],"gate":float(a[i,j]),"up":float(b[i,j]),
                        "gate_scale":float(gs[i]),"up_scale":float(us[i]),
                        "sigmoid_code":code,"clipped":clipped,"counts":counts,"value":val,
                        "seed":seed,"qubits":qc.num_qubits,"depth":depth,"cx":cx},allow_nan=False)+"\n")
            print("MEASURED",layer,kind,self.stats["circuits"],"/",self.args.max_circuits,flush=True)
        observed=torch.from_numpy(out).to(gate.device).reshape(shape).to(gate.dtype)
        exact=torch.nn.functional.silu(gate)*up
        self.compare(layer,kind,observed,exact)
        return observed

    def delta_state(self,layer,q,k,v,g,beta):
        """Quantum-measured compressed state update and readout.

        Store measured innovations u_j on host; each update includes the
        original value, decay/write coefficients, and previous innovations
        in a signed inner-product circuit. No host temporal weighted sum.
        Each readout also measured. The Q/K and K/K overlaps are measured
        as before. This is not a coherent persistent quantum register.
        """
        self.hit("delta:"+str(layer))
        qn=q.detach().float().cpu().numpy(); kn=k.detach().float().cpu().numpy()
        vn=v.detach().float().cpu().numpy(); gn=g.detach().float().cpu().numpy()
        bn=beta.detach().float().cpu().numpy()
        b,h,t,d=qn.shape; vd=vn.shape[-1]
        qk=np.zeros((b,h,t,t),np.float32); kk=np.zeros_like(qk)
        tags=[(bi,hi,i,j) for bi in range(b) for hi in range(h) for i in range(t) for j in range(i+1)]
        for kind,out,items in (
            ("delta-qk",qk,[(tag,qn[bi,hi,i],kn[bi,hi,j]) for tag in tags for bi,hi,i,j in [tag]]),
            ("delta-kk",kk,[(tag,kn[bi,hi,i],kn[bi,hi,j]) for tag in tags if tag[-1]<tag[-2] for bi,hi,i,j in [tag]])):
            for tag,val in zip((p[0] for p in items),self.measure(layer,kind,items),strict=True): out[tag]=val
        cumulative=np.cumsum(gn,axis=-1,dtype=np.float64)
        u=np.zeros_like(vn); y=np.zeros_like(vn)
        for i in range(t):
            write=[]; read=[]
            for bi in range(b):
                for hi in range(h):
                    decay=np.exp(cumulative[bi,hi,i]-cumulative[bi,hi,:i])
                    # u_i = beta_i * v_i - beta_i * sum_j decay * kk * u_j
                    coeff=np.concatenate(([bn[bi,hi,i]],-bn[bi,hi,i]*decay*kk[bi,hi,i,:i]))
                    for z in range(vd):
                        vec=np.concatenate(([vn[bi,hi,i,z]],u[bi,hi,:i,z]))
                        write.append(((bi,hi,i,z),coeff,vec))
            for tag,val in zip((p[0] for p in write),self.measure(layer,"delta-state-innovation",write),strict=True): u[tag]=val
            for bi in range(b):
                for hi in range(h):
                    decay=np.exp(cumulative[bi,hi,i]-cumulative[bi,hi,:i+1])
                    coeff=decay*qk[bi,hi,i,:i+1]
                    for z in range(vd):
                        read.append(((bi,hi,i,z),coeff,u[bi,hi,:i+1,z]))
            for tag,val in zip((p[0] for p in read),self.measure(layer,"delta-state-readout",read),strict=True): y[tag]=val
        observed=torch.from_numpy(y).to(v.device)
        from .qwen35_hybrid import delta_scan
        exact,_=delta_scan(q,k,v,g,beta)
        self.compare(layer,"delta-state",observed,exact)
        return observed


def decoder_modules(model):
    """Resolve actual text decoder via exact layer class, never vision MLP."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    layers=[m for m in model.modules() if isinstance(m,native.Qwen3_5DecoderLayer)]
    if len(layers)!=24: raise RuntimeError("Expected 24 text decoder layers")
    return layers


@contextlib.contextmanager
def patch_operators(model,backend,layer_ids,norm,mlp,head_ids,quantum_swiglu=False,final_norm=False):
    layers=decoder_modules(model)
    saved=[]
    def patch(module,fn):
        saved.append((module,module.forward)); module.forward=MethodType(fn,module)
    try:
        for i in layer_ids:
            layer=layers[i]
            if norm:
                for name in ("input_layernorm","post_attention_layernorm"):
                    module=getattr(layer,name)
                    if type(module).__name__!="Qwen3_5RMSNorm":
                        raise RuntimeError("Unexpected RMSNorm semantics: "+type(module).__name__)
                    eps=float(module.eps)
                    def forward(m,x,_i=i,_name=name,_eps=eps):
                        backend.hit(f"norm:{_i}:{_name}")
                        return backend.norm(_i,_name,x,m.weight,_eps)
                    patch(module,forward)
            if mlp:
                module=layer.mlp
                for name in ("gate_proj","up_proj","down_proj"):
                    linear=getattr(module,name)
                    if not isinstance(linear,torch.nn.Linear):
                        raise RuntimeError("Unexpected MLP projection type")
                    def forward(m,x,_i=i,_name=name):
                        backend.hit(f"mlp:{_i}:{_name}")
                        return backend.linear(_i,"mlp-"+_name,x,m.weight,m.bias)
                    patch(linear,forward)
                if quantum_swiglu:
                    if model.config.text_config.hidden_act!="silu":
                        raise RuntimeError("Expected SiLU activation")
                    def mlp_forward(m,x,_i=i):
                        backend.hit(f"mlp:{_i}:swiglu")
                        return m.down_proj(backend.swiglu(_i,m.gate_proj(x),m.up_proj(x)))
                    patch(module,mlp_forward)
        if final_norm:
            module=model.model.language_model.norm
            if type(module).__name__!="Qwen3_5RMSNorm":
                raise RuntimeError("Unexpected final RMSNorm")
            def final_forward(m,x):
                backend.hit("final-norm")
                return backend.norm(-1,"final-norm",x,m.weight,float(m.eps))
            patch(module,final_forward)
        if head_ids is not None:
            head=model.get_output_embeddings()
            if not isinstance(head,torch.nn.Linear):
                raise RuntimeError("Unexpected vocabulary projection")
            def head_forward(m,x):
                backend.hit("lm-head")
                idx=torch.tensor(head_ids,device=m.weight.device)
                bias=m.bias.index_select(0,idx) if m.bias is not None else None
                return backend.linear(-1,"lm-head",x,m.weight.index_select(0,idx),bias)
            patch(head,head_forward)
        yield
    finally:
        for module,forward in reversed(saved): module.forward=forward


def parse_layers(s):
    if not s: return []
    ids=[int(x) for x in s.split(",")]
    if len(set(ids))!=len(ids) or any(not 0<=i<24 for i in ids):
        raise ValueError("Invalid decoder layer IDs")
    return ids


def run(args):
    import qiskit, qiskit_aer, transformers
    from .recurrent_mnist import provenance
    if args.seq_len<2 or min(args.shots,args.threads,args.batch_circuits,args.max_circuits)<1 or not 2<=args.max_qubits<=14:
        raise ValueError("Invalid resource limits")
    directory=Path(args.output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()): raise FileExistsError("Use fresh output directory")
    path=Path(args.checkpoint)
    if sha256(path)!=REFERENCE_SHA: raise RuntimeError("Frozen checkpoint mismatch")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    args.model=ck["model"]; args.revision=REFERENCE_REV
    tok,model,rev,_,_=load_model(args)
    bank=load_bank(model,path,args.model,rev,args.device)
    all_layers=sorted(bank.full+bank.delta)
    delta=parse_layers(args.delta_layers); ops=parse_layers(args.operator_layers); qsv=parse_layers(args.qsv_layers)
    if not set(qsv)<=set(bank.full): raise ValueError("Select full attention layers for QSV")
    if args.quantum_swiglu and not args.mlp: raise ValueError("--quantum-swiglu requires --mlp")
    if not set(delta)<=set(bank.delta): raise ValueError("Select DeltaNet layers only")
    if ops and not (args.norm or args.mlp): raise ValueError("Select --norm or --mlp")
    if (args.norm or args.mlp) and not ops: raise ValueError("Specify operator layers")
    if not (delta or ops or qsv or args.head_size or args.final_norm): raise ValueError("No requested operators")
    # Match the earlier demonstrations by using the same fixed window policy.
    from .qwen35_attention import DEMO
    import random
    raw=Path(args.text_file).read_text(encoding="utf-8") if args.text_file else DEMO
    tokens=tok.encode(raw,add_special_tokens=False)
    starts=list(range(0,len(tokens)-args.seq_len+1,args.seq_len))
    if not starts: raise ValueError("Insufficient input text")
    offset=random.Random(args.seed).sample(starts,1)[0]
    ids=torch.tensor([tokens[offset:offset+args.seq_len]],device=args.device)
    cfg=model.config.text_config; n=args.seq_len
    _,dm=module_map(model); layers=decoder_modules(model)
    dims=[]; planned={}
    if qsv:
        args.value_group=8; args.softmax_bits=8; args.softmax_fraction_bits=4; args.max_softmax_qubits=args.max_qubits
        planned["qsv"]=required_circuits(model,qsv,n,True,args.value_group)
        dims.append(cfg.head_dim)
        if max(1,(n-1).bit_length())+9>args.max_qubits: raise RuntimeError("QSV width budget")
    if args.final_norm:
        planned["final-norm"]=n; dims.append(cfg.hidden_size)
    for i in delta:
        m=dm[i]; planned[f"delta:{i}"]=m.num_v_heads*(n*n+2*n*m.head_v_dim)
        dims.extend([m.head_k_dim,n])
    for i in ops:
        if args.norm:
            planned[f"norm:{i}"]=2*n
            dims.append(cfg.hidden_size)
        if args.mlp:
            projections=[getattr(layers[i].mlp,k) for k in ("gate_proj","up_proj","down_proj")]
            planned[f"mlp:{i}"]=n*sum(m.out_features for m in projections)
            dims.extend(m.in_features for m in projections)
            if args.quantum_swiglu:
                planned[f"swiglu:{i}"]=n*projections[0].out_features
                if args.max_qubits<11: raise RuntimeError("SwiGLU needs 11 qubits")
    head=model.get_output_embeddings()
    head_ids=None
    if args.head_size:
        vocab=head.weight.shape[0]
        if not 1<=args.head_size<=vocab: raise ValueError("Invalid vocabulary sample size")
        # Fixed uniform random IDs independent of logits/labels; no top-k oracle.
        head_ids=sorted(random.Random(args.seed+1).sample(range(vocab),args.head_size))
        planned["lm-head"]=n*args.head_size
        dims.append(head.weight.shape[1])
    need=sum(planned.values())
    if need>args.max_circuits: raise RuntimeError(f"Need {need} circuits; budget {args.max_circuits}")
    if any(max(1,(int(d)-1).bit_length())+1>args.max_qubits for d in dims):
        raise RuntimeError("Operator width exceeds explicit budget")
    backend=ExtendedBackend(args,directory)
    report={"experiment":"qcenn24_extended_measured_operators","status":"RUNNING",
        "source":provenance(),"configuration":vars(args),"checkpoint_sha256":REFERENCE_SHA,
        "revision":rev,"runtime":{"torch":torch.__version__,"qiskit":qiskit.__version__,
        "aer":qiskit_aer.__version__,"transformers":transformers.__version__},
        "input_ids":ids[0].tolist(),"offset":offset,"planned":planned,"planned_circuits":need,
        "delta_layers":delta,"operator_layers":ops,"vocabulary_ids":head_ids,
        "full_vocabulary":head_ids is None or len(head_ids)==head.weight.shape[0],
        "qsv_layers":qsv,"classical_attention":len(qsv)!=len(bank.full),
        "quantum_swiglu_layers":ops if args.quantum_swiglu else [],
        "classical_swiglu":not args.quantum_swiglu or len(ops)!=24,"classical_rms_inverse_root_gain":True,
        "quantum_final_norm":args.final_norm,
        "classical_delta_decay_write_coefficients":True,"classical_innovation_history":True,
        "coherent_persistent_state":False,"physical_qpu":False,"additional_training_steps":0,
        "classical_target_dot_fallback":False,"resources":backend.stats}
    save_report(directory,report)
    try:
        with torch.inference_mode():
            tick=perf_counter(); native=logits(model,ids)
            report["native_seconds"]=perf_counter()-tick
            tick=perf_counter(); calls={}
            with hybrid_kernel(model,bank,all_layers,calls): reference=logits(model,ids)
            check_calls(all_layers,calls); report["reference_seconds"]=perf_counter()-tick
            tick=perf_counter(); calls={}
            with patch_operators(model,backend,ops,args.norm,args.mlp,head_ids,args.quantum_swiglu,args.final_norm):
                with hybrid_kernel(model,bank,all_layers,calls,quantum_layers=delta+qsv,
                    delta_backend=backend.delta_state,attention_backend=backend.attention if qsv else None,
                    softmax_backend=backend.softmax if qsv else None,value_backend=backend.quantum_values if qsv else None):
                    measured=logits(model,ids)
            check_calls(all_layers,calls); report["measured_seconds"]=perf_counter()-tick
            if backend.stats["circuits"]!=need or backend.stats["shots"]!=need*args.shots:
                raise RuntimeError("Incomplete planned circuit coverage")
            expected=[f"delta:{i}" for i in delta]
            if args.norm: expected += [f"norm:{i}:{name}" for i in ops for name in ("input_layernorm","post_attention_layernorm")]
            if args.mlp: expected += [f"mlp:{i}:{name}" for i in ops for name in ("gate_proj","up_proj","down_proj")]
            if args.quantum_swiglu: expected += [f"mlp:{i}:swiglu" for i in ops]
            if args.final_norm: expected+=["final-norm"]
            if qsv:
                expected_rows=len(qsv)*cfg.num_attention_heads*n
                if backend.stats["values"]["rows"]!=expected_rows or backend.stats["values"]["components"]!=expected_rows*cfg.head_dim:
                    raise RuntimeError("Incomplete fused QSV value coverage")
                for name in ("softmax","values"):
                    ss=backend.stats[name]; ss["acceptance_fraction"]=ss["accepted_shots"]/ss["shots"]
            if head_ids is not None: expected+=["lm-head"]
            if any(backend.stats["extended_calls"].get(k)!=1 for k in expected):
                raise RuntimeError("Operator hook coverage mismatch")
            if head_ids is not None:
                native=native[:,head_ids]; reference=reference[:,head_ids]
            if measured.shape!=reference.shape or not torch.isfinite(measured).all():
                raise RuntimeError("Unexpected candidate output")
            diff=(measured-reference).float()
            report["logit_rmse"]=float(diff.square().mean().sqrt())
            report["logit_relative_rmse"]=float((diff.square().sum()/reference.square().sum().clamp_min(1e-20)).sqrt())
            report["top1_agreement"]=float((measured.argmax(-1)==reference.argmax(-1)).float().mean())
            if report["full_vocabulary"]:
                targets=ids[0,1:,None]
                report["summary"]={}
                for name,z in (("native",native),("trained_reference",reference),("measured",measured)):
                    nll=float(-z[:-1].log_softmax(-1).gather(-1,targets).mean())
                    report["summary"][name]={"nll":nll,"perplexity":math.exp(nll)}
            else:
                report["subset_logits"]={"native":native.cpu().tolist(),"reference":reference.cpu().tolist(),"measured":measured.cpu().tolist()}
                report["metric_scope"]="fixed vocabulary subset only; no full-vocabulary perplexity"
        for record in backend.stats["local_operator_errors"].values():
            record["rmse"]=math.sqrt(record["sse"]/record["elements"])
            record["mae"]=record["sae"]/record["elements"]
            record["relative_rmse"]=math.sqrt(record["sse"]/record["reference_energy"]) if record["reference_energy"]>0 else None
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        if sha256(path)!=REFERENCE_SHA: report["status"]="FAILED"; report["error"]="Checkpoint changed"
        save_report(directory,report)
        with zipfile.ZipFile(directory/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in ("report.json","measurements.jsonl"):
                if (directory/name).exists(): z.write(directory/name,name)
        with zipfile.ZipFile(directory/"research-results.zip") as z:
            if z.testzip() is not None: raise RuntimeError("ZIP CRC failure")
        print("STATUS",report["status"],"OUTPUT",directory,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--delta-layers",default="")
    p.add_argument("--operator-layers",default="")
    p.add_argument("--qsv-layers",default="",help="Optional comma-separated full-attention layers with measured QSV")
    p.add_argument("--final-norm",action="store_true")
    p.add_argument("--quantum-swiglu",action="store_true")
    p.add_argument("--norm",action="store_true")
    p.add_argument("--mlp",action="store_true")
    p.add_argument("--head-size",type=int,default=0)
    p.add_argument("--seq-len",type=int,default=2)
    p.add_argument("--shots",type=int,default=65536)
    p.add_argument("--threads",type=int,default=32)
    p.add_argument("--batch-circuits",type=int,default=32)
    p.add_argument("--max-qubits",type=int,default=14)
    p.add_argument("--max-circuits",type=int,default=30000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda")
    p.add_argument("--text-file")
    p.add_argument("--output-dir",required=True)
    args=p.parse_args()
    if args.head_size<0: p.error("head-size must be nonnegative")
    return 0 if run(args)["status"]=="COMPLETE" else 1


if __name__=="__main__":
    raise SystemExit(main())
