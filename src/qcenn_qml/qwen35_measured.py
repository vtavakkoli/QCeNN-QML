"""Measured signed-overlap backend for the frozen trained QCeNN-24.

Separate hybrid research track: quantum circuits measure dot products and optionally
attention softmax. Host prepares inputs and applies norms, value sums, and DeltaNet's
temporal recurrence. No quantum-persistent state, quantum training, physical
QPU, or speedup claim. No classical dot-product fallback for targeted pairs.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
import zipfile

import numpy as np
import torch

from .qwen35_attention import DEMO, save_report
from .qwen35_fast_eval import load_model, logits, check_calls, sha256
from .qwen35_hybrid import load_bank, hybrid_kernel, module_map
from .qwen35_quantum_softmax import softmax_circuit, decode_softmax
from .qwen35_quantum_values import value_circuit, decode_values

REFERENCE_SHA="5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f"
REFERENCE_REV="2fc06364715b967f1860aea9cf38778875588b17"


def overlap_circuit(a,b,max_qubits=10):
    """Prepare (|0>|a_hat> + |1>|b_hat>)/sqrt(2), H on branch, measure Z.

    E[Z]=Re(<a_hat|b_hat>), including negative signs. Encoding computes
    separate norms only, never a dot product. Zero vectors are encoded as
    |0> with zero rescaling, and still consume a measured circuit.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    a=np.asarray(a,dtype=np.float64)
    b=np.asarray(b,dtype=np.float64)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite matching real vectors")
    n=max(1,(len(a)-1).bit_length())
    if n+1>max_qubits:
        raise ValueError("Amplitude encoding width exceeds explicit budget")
    vectors=[]; norms=[]
    for x in (a,b):
        norm=float(np.linalg.norm(x))
        padded=np.zeros(1<<n,dtype=np.float64)
        if norm:
            padded[:len(x)]=x/norm
        else:
            padded[0]=1.
        vectors.append(padded)
        norms.append(norm)
    amplitudes=np.concatenate(vectors)/math.sqrt(2.)
    qc=QuantumCircuit(n+1,1)
    qc.append(StatePreparation(amplitudes),range(n+1))
    qc.h(n)
    qc.measure(n,0)
    return qc,norms[0]*norms[1]


def decode_overlap(counts,shots,norm_product):
    if set(counts)-{"0","1"} or sum(counts.values())!=shots:
        raise RuntimeError("Unexpected measured overlap counts")
    z=(counts.get("0",0)-counts.get("1",0))/shots
    return z*norm_product


def temporal_recurrence(qk,kk,v,g,beta):
    """Host causal recurrence driven by measured temporal Gram coefficients.

    qk[t,j] = <q_t,k_j>, kk[t,j] = <k_t,k_j> for j<t.
    With S_0=0 and u_t=beta_t(v_t-k_t^T exp(g_t)S_(t-1)),
    S_t=sum_{j<=t} exp(sum_{r=j+1}^t g_r) k_j u_j^T.
    No explicit full matrix state, nor host Q/K dot products in this path.
    The host stores innovations and applies gates/weighted sums.
    """
    if qk.shape!=kk.shape or qk.shape[:-1]!=g.shape or g.shape!=beta.shape or v.shape[:-1]!=g.shape:
        raise ValueError("Invalid temporal Gram shapes")
    t=v.shape[-2]
    if qk.shape[-1]!=t:
        raise ValueError("Non-square temporal Gram")
    c=g.float().cumsum(-1)
    innovations=[]; outputs=[]
    for i in range(t):
        if i:
            prior=torch.stack(innovations,dim=-2)
            decay=(c[...,i,None]-c[...,:i]).exp()
            pred=((kk[...,i,:i]*decay)[...,None]*prior).sum(-2)
            u=beta[...,i,None]*(v[...,i,:].float()-pred)
            old=((qk[...,i,:i]*decay)[...,None]*prior).sum(-2)
        else:
            u=beta[...,i,None]*v[...,i,:].float()
            old=torch.zeros_like(u)
        innovations.append(u)
        outputs.append(old+qk[...,i,i,None]*u)
    return torch.stack(outputs,dim=-2)


class MeasuredBackend:
    def __init__(self,args,directory):
        from qiskit_aer import AerSimulator
        self.args=args
        self.directory=directory
        # Narrow circuits only. Independent CPU statevector simulations
        # avoid competing with Qwen's CUDA memory. No exact probability readout.
        self.sim=AerSimulator(method="statevector",device="CPU",
            max_parallel_threads=args.threads,max_parallel_experiments=args.threads,
            max_parallel_shots=1)
        self.stats={"circuits":0,"shots":0,"max_qubits":0,"max_depth":0,
                    "cx_total":0,"cx_shot_weighted":0,"compile_seconds":0.,
                    "simulation_seconds":0.,"layers":{},
                    "softmax":{"circuits":0,"shots":0,"accepted_shots":0,"clipped_gaps":0,
                               "max_qubits":0,"max_encoding_error":0.,"max_depth":0,"cx_total":0},
                    "values":{"circuits":0,"rows":0,"components":0,"shots":0,"accepted_shots":0,
                              "max_qubits":0,"max_depth":0,"cx_total":0}}
        self.audit=directory/"measurements.jsonl"
        self.sample=0

    def measure(self,layer,kind,pairs):
        from qiskit import transpile
        if not pairs:
            return []
        if self.stats["circuits"]+len(pairs)>self.args.max_circuits:
            raise RuntimeError("Circuit budget exhausted; no dot-product fallback")
        values=[]
        for start in range(0,len(pairs),self.args.batch_circuits):
            batch=pairs[start:start+self.args.batch_circuits]
            # Preserve the original overlap seed sequence when adding softmax circuits.
            overlap_index=self.stats["circuits"]-self.stats["softmax"]["circuits"]
            seed=int(np.random.SeedSequence([self.args.seed,overlap_index]).generate_state(1)[0]) & 0x7fffffff
            build=perf_counter()
            encoded=[overlap_circuit(a,b,self.args.max_qubits) for _,a,b in batch]
            circuits=[x[0] for x in encoded]
            native=transpile(circuits,basis_gates=["u","cx"],optimization_level=0,
                seed_transpiler=seed,num_processes=1)
            compilation=perf_counter()-build
            self.stats["compile_seconds"]+=compilation
            # Reserve/count requested circuits before execution; failed runs
            # are explicit and cannot silently fall back to reference logits.
            self.stats["circuits"]+=len(native)
            tick=perf_counter()
            result=self.sim.run(native,shots=self.args.shots,seed_simulator=seed).result()
            elapsed=perf_counter()-tick
            self.stats["simulation_seconds"]+=elapsed
            if not result.success:
                raise RuntimeError("Aer execution failed: "+str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kind_record=record["kinds"].setdefault(kind,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,(tag,_,_) in enumerate(batch):
                    counts=result.get_counts(i)
                    norm=encoded[i][1]
                    value=decode_overlap(counts,self.args.shots,norm)
                    cx=int(native[i].count_ops().get("cx",0))
                    width=native[i].num_qubits
                    depth=native[i].depth()
                    self.stats["max_qubits"]=max(self.stats["max_qubits"],width)
                    self.stats["max_depth"]=max(self.stats["max_depth"],depth)
                    self.stats["cx_total"]+=cx
                    self.stats["cx_shot_weighted"]+=cx*self.args.shots
                    self.stats["shots"]+=self.args.shots
                    record["circuits"]+=1
                    record["shots"]+=self.args.shots
                    kind_record["circuits"]+=1
                    kind_record["shots"]+=self.args.shots
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":kind,"pair":tag,"seed":seed,
                        "batch_index":i,"counts":counts,"norm_product":norm,"dot":value,
                        "qubits":width,"depth":depth,"cx":cx},allow_nan=False)+"\n")
                    values.append(value)
            print("MEASURED",layer,kind,self.stats["circuits"],"/",self.args.max_circuits,flush=True)
        return values

    def softmax(self,layer,scores,allowed):
        """One quantum postselection circuit per complete causal row."""
        from qiskit import transpile
        z=scores.detach().float().cpu().numpy()
        mask=allowed.detach().cpu().numpy()
        out=np.zeros(mask.shape,dtype=np.float32)
        tags=list(np.ndindex(mask.shape[:-1]))
        if self.stats["circuits"]+len(tags)>self.args.max_circuits:
            raise RuntimeError("Softmax circuit budget exhausted; no fallback")
        ss=self.stats["softmax"]
        kind="attention-softmax"
        for start in range(0,len(tags),self.args.batch_circuits):
            batch=tags[start:start+self.args.batch_circuits]
            seed=int(np.random.SeedSequence([self.args.seed,0x534d,ss["circuits"]]).generate_state(1)[0]) & 0x7fffffff
            tick=perf_counter()
            keys=[np.flatnonzero(mask[tag]) for tag in batch]
            circuits=[softmax_circuit(z[tag][ix],self.args.softmax_bits,
                self.args.softmax_fraction_bits,self.args.max_softmax_qubits) for tag,ix in zip(batch,keys,strict=True)]
            native=transpile(circuits,basis_gates=["u","cx"],optimization_level=0,
                seed_transpiler=seed,num_processes=1)
            self.stats["compile_seconds"]+=perf_counter()-tick
            self.stats["circuits"]+=len(native)
            tick=perf_counter()
            result=self.sim.run(native,shots=self.args.shots,seed_simulator=seed).result()
            self.stats["simulation_seconds"]+=perf_counter()-tick
            if not result.success:
                raise RuntimeError("Quantum softmax execution failed: "+str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kind_record=record["kinds"].setdefault(kind,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,(tag,ix,circuit,compiled) in enumerate(zip(batch,keys,circuits,native,strict=True)):
                    meta=circuit.metadata
                    counts=result.get_counts(i)
                    w,accepted=decode_softmax(counts,len(ix),meta["index_bits"],self.args.shots)
                    out[tag][ix]=w
                    cx=int(compiled.count_ops().get("cx",0))
                    width=compiled.num_qubits; depth=compiled.depth()
                    for obj in (self.stats,ss,record,kind_record):
                        obj["shots"]+=self.args.shots
                    for obj in (ss,record,kind_record):
                        obj["circuits"]+=1
                    for obj in (self.stats,ss):
                        obj["max_qubits"]=max(obj["max_qubits"],width)
                        obj["max_depth"]=max(obj["max_depth"],depth)
                        obj["cx_total"]+=cx
                    self.stats["cx_shot_weighted"]+=cx*self.args.shots
                    ss["accepted_shots"]+=accepted
                    ss["clipped_gaps"]+=meta["clipped_gaps"]
                    ss["max_encoding_error"]=max(ss["max_encoding_error"],meta["max_encoding_error"])
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":kind,"row":tag,
                        "keys":ix.tolist(),"seed":seed,"batch_index":i,"counts":counts,
                        "accepted_shots":accepted,"weights":w.tolist(),"qubits":width,
                        "depth":depth,"cx":cx,**meta},allow_nan=False)+"\n")
            print("MEASURED",layer,kind,self.stats["circuits"],"/",self.args.max_circuits,flush=True)
        return torch.from_numpy(out).to(scores.device)

    def quantum_values(self,layer,scores,values,allowed):
        """Measure joint key/flag/signed-value bits; no w @ v in this path."""
        from qiskit import transpile
        z=scores.detach().float().cpu().numpy()
        v=values.detach().float().cpu().numpy()
        mask=allowed.detach().cpu().numpy()
        out=np.zeros((*mask.shape[:-1],v.shape[-1]),dtype=np.float32)
        weights=np.zeros(mask.shape,dtype=np.float32)
        group=self.args.value_group
        tags=list(np.ndindex(mask.shape[:-1]))
        jobs=[(tag,lo,min(lo+group,v.shape[-1])) for tag in tags for lo in range(0,v.shape[-1],group)]
        if self.stats["circuits"]+len(jobs)>self.args.max_circuits:
            raise RuntimeError("Quantum value circuit budget exhausted; no fallback")
        histograms=np.zeros(mask.shape,dtype=np.int64)
        ss=self.stats["softmax"]; vs=self.stats["values"]
        kind="attention-softmax-value"
        for start in range(0,len(jobs),self.args.batch_circuits):
            batch=jobs[start:start+self.args.batch_circuits]
            seed=int(np.random.SeedSequence([self.args.seed,0x5356,vs["circuits"]]).generate_state(1)[0]) & 0x7fffffff
            tick=perf_counter()
            keys=[np.flatnonzero(mask[tag]) for tag,_,_ in batch]
            circuits=[value_circuit(z[tag][ix],v[tag[:2]][ix,lo:hi],
                self.args.softmax_bits,self.args.softmax_fraction_bits,self.args.max_softmax_qubits)
                for (tag,lo,hi),ix in zip(batch,keys,strict=True)]
            native=transpile(circuits,basis_gates=["u","cx"],optimization_level=0,
                seed_transpiler=seed,num_processes=1)
            self.stats["compile_seconds"]+=perf_counter()-tick
            self.stats["circuits"]+=len(native)
            tick=perf_counter()
            result=self.sim.run(native,shots=self.args.shots,seed_simulator=seed).result()
            self.stats["simulation_seconds"]+=perf_counter()-tick
            if not result.success:
                raise RuntimeError("Quantum value execution failed: "+str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kr=record["kinds"].setdefault(kind,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,((tag,lo,hi),ix,circuit,compiled) in enumerate(zip(batch,keys,circuits,native,strict=True)):
                    meta=circuit.metadata
                    counts=result.get_counts(i)
                    mean,hist,accepted=decode_values(counts,len(ix),meta["index_bits"],meta["value_scales"],self.args.shots)
                    out[tag][lo:hi]=mean
                    histograms[tag][ix]+=hist
                    cx=int(compiled.count_ops().get("cx",0)); width=compiled.num_qubits; depth=compiled.depth()
                    for obj in (self.stats,ss,vs,record,kr):
                        obj["shots"]+=self.args.shots
                    for obj in (ss,vs,record,kr):
                        obj["circuits"]+=1
                    for obj in (self.stats,ss,vs):
                        obj["max_qubits"]=max(obj["max_qubits"],width)
                        obj["max_depth"]=max(obj["max_depth"],depth)
                        obj["cx_total"]+=cx
                    self.stats["cx_shot_weighted"]+=cx*self.args.shots
                    ss["accepted_shots"]+=accepted; vs["accepted_shots"]+=accepted
                    vs["components"]+=hi-lo
                    ss["clipped_gaps"]+=meta["clipped_gaps"]
                    ss["max_encoding_error"]=max(ss["max_encoding_error"],meta["max_encoding_error"])
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":kind,
                        "row":tag,"keys":ix.tolist(),"component_start":lo,"component_stop":hi,
                        "seed":seed,"batch_index":i,"counts":counts,"accepted_shots":accepted,
                        "key_histogram":hist.tolist(),"weighted_values":mean.tolist(),
                        "input_values":v[tag[:2]][ix,lo:hi].tolist(),"input_scores":z[tag][ix].tolist(),
                        "qubits":width,"depth":depth,"cx":cx,**meta},allow_nan=False)+"\n")
            print("MEASURED",layer,kind,self.stats["circuits"],"/",self.args.max_circuits,flush=True)
        for tag in tags:
            total=int(histograms[tag].sum())
            if not total:
                raise RuntimeError("Missing joint readout")
            weights[tag]=histograms[tag]/total
        vs["rows"]+=len(tags)
        return torch.from_numpy(out).to(values.device),torch.from_numpy(weights).to(scores.device)

    def attention(self,layer,q,k,allowed):
        qn=q.detach().float().cpu().numpy()
        kn=k.detach().float().cpu().numpy()
        mask=allowed.detach().cpu().numpy()
        tags=[tuple(int(x) for x in p) for p in np.argwhere(mask)]
        pairs=[(tag,qn[b,h,t],kn[b,h,j]) for tag in tags for b,h,t,j in [tag]]
        out=np.zeros(mask.shape,dtype=np.float32)
        for tag,val in zip(tags,self.measure(layer,"attention-qk",pairs),strict=True):
            out[tag]=val
        return torch.from_numpy(out).to(q.device)

    def delta(self,layer,q,k,v,g,beta):
        qn=q.detach().float().cpu().numpy()
        kn=k.detach().float().cpu().numpy()
        b,h,t,d=qn.shape
        qk=np.zeros((b,h,t,t),dtype=np.float32)
        kk=np.zeros_like(qk)
        tags=[(bi,hi,i,j) for bi in range(b) for hi in range(h) for i in range(t) for j in range(i+1)]
        pairs=[(tag,qn[bi,hi,i],kn[bi,hi,j]) for tag in tags for bi,hi,i,j in [tag]]
        for tag,val in zip(tags,self.measure(layer,"delta-qk",pairs),strict=True):
            qk[tag]=val
        tags=[tag for tag in tags if tag[-1]<tag[-2]]
        pairs=[(tag,kn[bi,hi,i],kn[bi,hi,j]) for tag in tags for bi,hi,i,j in [tag]]
        for tag,val in zip(tags,self.measure(layer,"delta-kk",pairs),strict=True):
            kk[tag]=val
        return temporal_recurrence(torch.from_numpy(qk).to(q.device),
            torch.from_numpy(kk).to(q.device),v,g,beta)


def required_circuits(model,selected,n,quantum_softmax=False,value_group=0):
    full,delta=module_map(model)
    heads=model.config.text_config.num_attention_heads
    groups=math.ceil(model.config.text_config.head_dim/value_group) if value_group else 1
    return sum(heads*(n*(n+1)//2+(n*groups if quantum_softmax else 0)) if i in full else delta[i].num_v_heads*n*n for i in selected)


def evaluate(args):
    import qiskit
    import qiskit_aer
    import transformers
    from .recurrent_mnist import provenance
    if min(args.samples,args.seq_len,args.shots,args.threads,args.batch_circuits,args.max_circuits)<1 or args.seq_len<2 or not 2<=args.max_qubits<=10:
        raise ValueError("Invalid explicit resource budget")
    directory=Path(args.output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    path=Path(args.checkpoint)
    if sha256(path)!=args.checkpoint_sha:
        raise RuntimeError("Reference checkpoint hash mismatch; no substitute")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["revision"]!=REFERENCE_REV or ck["options"]["bits"]!=4:
        raise RuntimeError("Expected frozen 4-bit QCeNN-24 reference")
    args.model=ck["model"]; args.revision=ck["revision"]
    tok,model,rev,_,_=load_model(args)
    bank=load_bank(model,path,args.model,rev,args.device)
    all_layers=sorted(bank.full+bank.delta)
    selected=sorted(bank.full if args.scope=="full" else bank.delta if args.scope=="delta" else all_layers)
    if args.layers:
        selected=[int(x) for x in args.layers.split(",")]
        if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(all_layers):
            raise ValueError("Invalid explicit measured layers")
    quantum_softmax=args.softmax=="quantum"
    measured_full=set(selected)&set(bank.full)
    quantum_values=args.value_aggregation=="quantum"
    if quantum_values and (not quantum_softmax or not 1<=args.value_group<=args.softmax_bits):
        raise ValueError("Quantum values require quantum softmax and 1..score_bits components/group")
    if quantum_softmax:
        if not measured_full:
            raise ValueError("Quantum softmax requires a selected full-attention layer")
        if not 2<=args.softmax_bits<=10 or not 0<=args.softmax_fraction_bits<=args.softmax_bits:
            raise ValueError("Invalid fixed-point softmax precision")
        width=max(1,(args.seq_len-1).bit_length())+args.softmax_bits+1
        if not width<=args.max_softmax_qubits<=14:
            raise ValueError(f"Quantum softmax needs {width} qubits; supported budget <=14")
    per_sample=required_circuits(model,selected,args.seq_len,quantum_softmax,args.value_group if quantum_values else 0)
    need=per_sample*args.samples
    if need>args.max_circuits:
        raise RuntimeError(f"Need {need} circuits; budget {args.max_circuits}. Reduce scope or explicitly raise budget.")
    raw=Path(args.text_file).read_text(encoding="utf-8") if args.text_file else DEMO
    token_ids=tok.encode(raw,add_special_tokens=False)
    starts=list(range(0,len(token_ids)-args.seq_len+1,args.seq_len))
    if len(starts)<args.samples: raise ValueError("Insufficient text")
    offsets=random.Random(args.seed).sample(starts,args.samples)
    windows=[token_ids[i:i+args.seq_len] for i in offsets]
    backend=MeasuredBackend(args,directory)
    report={"experiment":"qcenn24_measured_quantum_softmax_values" if quantum_values else "qcenn24_measured_quantum_softmax" if quantum_softmax else "qcenn24_measured_overlap_reference","status":"RUNNING",
        "model":args.model,"revision":rev,"checkpoint_sha256":args.checkpoint_sha,
        "source":provenance(),"runtime":{"torch":torch.__version__,"transformers":transformers.__version__,
            "qiskit":qiskit.__version__,"aer":qiskit_aer.__version__},
        "configuration":vars(args),"checkpoint_options":ck["options"],"layers":selected,
        "classical_other_mixers":sorted(set(all_layers)-set(selected)),
        "additional_training_steps":0,"physical_qpu":False,"classical_input_encoding":True,
        "classical_attention_softmax":not quantum_softmax or len(measured_full)!=len(bank.full),
        "classical_softmax_value_aggregation":not quantum_values or len(measured_full)!=len(bank.full),
        "quantum_softmax":quantum_softmax,"quantum_softmax_layers":sorted(measured_full) if quantum_softmax else [],
        "classical_attention_value_aggregation":not quantum_values or len(measured_full)!=len(bank.full),
        "quantum_value_aggregation":quantum_values,"quantum_value_layers":sorted(measured_full) if quantum_values else [],
        "classical_value_fallback":False,"classical_score_scaling_clipping":True,
        "classical_value_input_rotation_encoding":quantum_values,
        "joint_softmax_value_circuits_shared":quantum_values,
        "classical_output_log_softmax_for_metrics":True,"classical_softmax_fallback":False,
        "classical_delta_innovation_memory":True,
        "coherent_persistent_delta_state":False,"classical_dot_fallback":False,
        "planned_circuits":need,"text_source":str(args.text_file or "embedded demonstration; not a benchmark"),
        "offsets":offsets,"rows":[],"resources":backend.stats}
    save_report(directory,report)
    try:
        with torch.inference_mode():
            for sample,window in enumerate(windows):
                backend.sample=sample
                ids=torch.tensor([window],device=args.device)
                targets=ids[0,1:,None]
                tick=perf_counter()
                native=logits(model,ids)[:-1].log_softmax(-1)
                native_seconds=perf_counter()-tick
                tick=perf_counter(); calls={}
                with hybrid_kernel(model,bank,all_layers,calls):
                    reference=logits(model,ids)[:-1].log_softmax(-1)
                check_calls(all_layers,calls)
                reference_seconds=perf_counter()-tick
                tick=perf_counter(); calls={}
                before=backend.stats["circuits"]
                with hybrid_kernel(model,bank,all_layers,calls,quantum_layers=selected,
                    attention_backend=backend.attention,delta_backend=backend.delta,
                    softmax_backend=backend.softmax if quantum_softmax else None,
                    value_backend=backend.quantum_values if quantum_values else None):
                    measured=logits(model,ids)[:-1].log_softmax(-1)
                check_calls(all_layers,calls)
                if backend.stats["circuits"]-before!=per_sample:
                    raise RuntimeError("Measured pair coverage mismatch")
                if not torch.isfinite(measured).all():
                    raise RuntimeError("Nonfinite measured model logits")
                pred={"native":native,"trained_reference":reference,"measured_hybrid":measured}
                row={"sample":sample,"tokens":args.seq_len-1,"input_ids":window,
                    "seconds":{"native":native_seconds,"trained_reference":reference_seconds,"measured_hybrid":perf_counter()-tick},
                    "nll_sum":{k:float(-p.gather(-1,targets).sum()) for k,p in pred.items()},
                    "top1":{k:p.argmax(-1).cpu().tolist() for k,p in pred.items()},
                    "measured_vs_reference_kl":float((reference.exp()*(reference-measured)).sum(-1).mean()),
                    "measured_vs_reference_agreement":float((reference.argmax(-1)==measured.argmax(-1)).float().mean())}
                report["rows"].append(row)
                save_report(directory,report)
        n=sum(r["tokens"] for r in report["rows"])
        summary={}
        for name in ("native","trained_reference","measured_hybrid"):
            nll=sum(r["nll_sum"][name] for r in report["rows"])/n
            summary[name]={"nll":nll,"perplexity":math.exp(nll)}
        report["summary"]=summary
        report["delta_nll_vs_reference"]=summary["measured_hybrid"]["nll"]-summary["trained_reference"]["nll"]
        report["reference_kl"]=sum(r["measured_vs_reference_kl"]*r["tokens"] for r in report["rows"])/n
        report["reference_agreement"]=sum(r["measured_vs_reference_agreement"]*r["tokens"] for r in report["rows"])/n
        if quantum_softmax:
            ss=backend.stats["softmax"]
            expected_rows=len(measured_full)*model.config.text_config.num_attention_heads*args.seq_len*args.samples
            dim=model.config.text_config.head_dim
            expected=expected_rows*(math.ceil(dim/args.value_group) if quantum_values else 1)
            if ss["circuits"]!=expected or ss["shots"]!=expected*args.shots:
                raise RuntimeError("Incomplete measured quantum softmax coverage")
            ss["acceptance_fraction"]=ss["accepted_shots"]/ss["shots"]
            if quantum_values:
                vs=backend.stats["values"]
                if (vs["circuits"]!=expected or vs["rows"]!=expected_rows or
                        vs["components"]!=expected_rows*dim or vs["shots"]!=expected*args.shots):
                    raise RuntimeError("Incomplete measured quantum value coverage")
                vs["acceptance_fraction"]=vs["accepted_shots"]/vs["shots"]
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"
        report["error"]=str(e)
        raise
    finally:
        if sha256(path)!=args.checkpoint_sha:
            report["status"]="FAILED"; report["error"]="Original checkpoint changed"
        save_report(directory,report)
        with zipfile.ZipFile(directory/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in ("report.json","measurements.jsonl"):
                if (directory/name).exists(): z.write(directory/name,name)
        with zipfile.ZipFile(directory/"research-results.zip") as z:
            if z.testzip() is not None: raise RuntimeError("Archive CRC failed")
        print("STATUS",report["status"],"OUTPUT",directory,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--checkpoint-sha",default=REFERENCE_SHA)
    p.add_argument("--scope",choices=["full","delta","all"],default="all")
    p.add_argument("--layers",help="Explicit layer IDs override scope")
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--samples",type=int,default=1)
    p.add_argument("--seq-len",type=int,default=2)
    p.add_argument("--shots",type=int,default=4096)
    p.add_argument("--max-qubits",type=int,default=10)
    p.add_argument("--softmax",choices=["classical","quantum"],default="classical")
    p.add_argument("--value-aggregation",choices=["classical","quantum"],default="classical")
    p.add_argument("--value-group",type=int,default=8)
    p.add_argument("--softmax-bits",type=int,default=8)
    p.add_argument("--softmax-fraction-bits",type=int,default=4)
    p.add_argument("--max-softmax-qubits",type=int,default=14)
    p.add_argument("--max-circuits",type=int,default=2048)
    p.add_argument("--batch-circuits",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--text-file")
    p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    return 0 if evaluate(a)["status"]=="COMPLETE" else 1


if __name__=="__main__":
    raise SystemExit(main())
