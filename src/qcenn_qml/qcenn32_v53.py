"""V5.3 batched measured hybrid decoder, with strict resource accounting.

No statevector extraction, no exact fallback for selected outputs.
V5.2 query-dual coefficients, softmax score encodings, embedding row
selection and fixed parameter preparation remain classical. Circuit
outputs are injected into the same actual text decoder.
"""
import contextlib
import json
import math
from time import perf_counter
from types import MethodType
import numpy as np
import torch
import torch.nn.functional as F

from .qcenn32_v52 import dual_matrix
from .qwen35_qmemory import QMemoryBackend
from .qwen35_qfull import NarrowMeasured, NEW, real_overlap, decode_signed

VERSION="qcenn32-v5.3-batched-measured-decoder"
ARITHMETIC=("projection","conv","gates","rope","normalization","adapter","residual","mlp","head","attention")


class BatchedMeasured(NarrowMeasured):
    """Reuse audited quantum primitives and replace overlap execution batching.

    One append-only JSONL audit; no rewriting a growing report per circuit.
    Each batch uses an independently seeded ideal Aer simulator call.
    """
    def run_jobs(self,layer,kind,jobs,build,decode):
        from qiskit import transpile
        a=self.args
        if self.stats["circuits"]+len(jobs)>a.max_circuits:
            raise RuntimeError("Circuit budget exhausted; no fallback")
        values=[]
        for start in range(0,len(jobs),a.batch_circuits):
            batch=jobs[start:start+a.batch_circuits]
            seed=int(np.random.SeedSequence([a.seed,self.sample,self.stats["circuits"],0x5333]).generate_state(1)[0])&0x7fffffff
            tick=perf_counter()
            built=[build(job) for job in batch]
            circuits=transpile([p[0] for p in built],basis_gates=["u","cx"],optimization_level=0,
                seed_transpiler=seed,num_processes=min(a.compile_workers,len(batch)))
            self.stats["compile_seconds"]+=perf_counter()-tick
            if any(not 1<=q.num_qubits<=a.max_qubits<=32 for q in circuits):
                raise RuntimeError("Width budget")
            tick=perf_counter()
            result=self.sim.run(circuits,shots=a.shots,seed_simulator=seed).result()
            self.stats["simulation_seconds"]+=perf_counter()-tick
            if not result.success: raise RuntimeError(str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kr=record["kinds"].setdefault(kind,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,(job,qc,(_,metadata)) in enumerate(zip(batch,circuits,built,strict=True)):
                    counts=result.get_counts(i)
                    if sum(counts.values())!=a.shots: raise RuntimeError("Shot count mismatch")
                    val=float(decode(counts,metadata))
                    if not math.isfinite(val): raise RuntimeError("Nonfinite measured output")
                    cx=int(qc.count_ops().get("cx",0)); depth=qc.depth()
                    for obj in (self.stats,record,kr):
                        obj["circuits"]+=1; obj["shots"]+=a.shots
                    self.stats["max_qubits"]=max(self.stats["max_qubits"],qc.num_qubits)
                    self.stats["max_depth"]=max(self.stats["max_depth"],depth)
                    self.stats["cx_total"]+=cx; self.stats["cx_shot_weighted"]+=cx*a.shots
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":kind,
                        "tag":job[0],"counts":counts,"value":val,"encoding":metadata,
                        "seed":seed,"batch_index":i,"qubits":qc.num_qubits,"depth":depth,"cx":cx},
                        allow_nan=False)+"\n")
                    values.append(val)
            print("MEASURED",self.sample,layer,kind,self.stats["circuits"],"/",a.max_circuits,flush=True)
        return values

    def recurrent(self,layer,q,k,v,g,beta):
        """One signed overlap per complete causal output coordinate."""
        C=dual_matrix(q,k,g,beta)
        c=C.detach().cpu().numpy()
        vn=v.detach().double().cpu().numpy()
        expected=(C@v.double()).float()
        want=expected.detach().cpu().numpy()
        b,h,t,d=vn.shape
        y=np.empty_like(want)
        # One bounded job list per head; no all-layer Cartesian allocation.
        for bi in range(b):
            for hi in range(h):
                jobs=[((bi,hi,j,z),c[bi,hi,j,:j+1],vn[bi,hi,:j+1,z],
                       float(want[bi,hi,j,z]))
                      for j in range(t) for z in range(d)]
                def build(job):
                    qc,scale=real_overlap(job[1],job[2],self.args.max_qubits)
                    return qc,{"norm_product":scale,"reference":job[3],"prefix":len(job[1])}
                result=self.run_jobs(layer,"recurrent-dual-readout",jobs,build,
                    lambda counts,m:decode_signed(counts,self.args.shots,m["norm_product"]))
                for job,value in zip(jobs,result,strict=True): y[job[0]]=value
        observed=torch.from_numpy(y).to(v.device)
        self.compare(layer,"recurrent-dual-readout",observed,expected)
        return observed

    def full_linear(self,layer,kind,x,weight,bias,call):
        """One full-input signed overlap per output row; no block reduction."""
        a=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        w=weight.detach().float().cpu().numpy()
        if bias is not None:
            a=np.concatenate((a,np.ones((len(a),1),np.float32)),axis=-1)
            w=np.concatenate((w,bias.detach().float().cpu().numpy()[:,None]),axis=-1)
        total=len(a)*len(w)
        if self.stats["circuits"]+total>self.args.max_circuits: raise RuntimeError("Linear budget exceeded")
        out=np.empty(total,np.float32)
        for start in range(0,total,self.args.batch_circuits):
            jobs=[]
            for idx in range(start,min(total,start+self.args.batch_circuits)):
                i,j=divmod(idx,len(w)); jobs.append(((call,i,j),a[i],w[j]))
            out[start:start+len(jobs)]=self.measure(layer,kind,jobs)
        observed=torch.from_numpy(out.reshape(*x.shape[:-1],len(w))).to(x.device).to(x.dtype)
        self.compare(layer,kind,observed,F.linear(x,weight,bias))
        return observed

    def embedding(self,rows,call):
        """Measure selected full embedding row against basis vectors.

        Host chooses the pretrained token row; this is coordinate readout,
        NOT a coherent full-vocabulary QRAM lookup.
        """
        a=rows.detach().float().reshape(-1,rows.shape[-1]).cpu().numpy()
        basis=np.eye(a.shape[1],dtype=np.float32)
        out=np.empty_like(a)
        for i,row in enumerate(a):
            jobs=[((call,i,j),row,basis[j]) for j in range(len(row))]
            out[i]=self.measure(-1,"embedding-coordinate",jobs)
        y=torch.from_numpy(out.reshape(tuple(rows.shape))).to(rows.device).to(rows.dtype)
        self.compare(-1,"embedding-coordinate",y,rows)
        return y


class V53Backend(QMemoryBackend):
    def __init__(self,*,mode,shots,seed,device,block,measured=None,planning=False):
        if mode not in ("generalization","attention","full","joint"):
            raise ValueError("Invalid scope")
        families=ARITHMETIC if mode=="full" else ("attention",) if mode in ("attention","joint") else ()
        super().__init__(shots,0.,seed,device,families=NEW,block=block,measured=measured,
            measure_families=families,measure_layers=list(range(-1,24)),planning=planning)
        self.mode=mode; self.recurrent_layers=set()
        self.attention_layers=set(); self.embedding_calls=0

    def delta_state(self,i,q,k,v,g,beta):
        if self.mode not in ("generalization","joint","full"):
            return super().delta_state(i,q,k,v,g,beta)
        self.recurrent_layers.add(i)
        n=v.numel()
        key=f"{i}:recurrence:recurrent-dual-readout"
        self.planned[key]=self.planned.get(key,0)+n
        self.coverage[key]={"calls":1,"logical_circuits":n}
        if self.measured is None or self.planning:
            return super().delta_state(i,q,k,v,g,beta)
        return self.measured.recurrent(i,q,k,v,g,beta)

    def attention(self,i,q,k,allowed):
        if self.mode in ("attention","joint","full"): self.attention_layers.add(i)
        return super().attention(i,q,k,allowed)

    def linear(self,i,kind,x,weight,bias=None):
        if self.mode!="full": return super().linear(i,kind,x,weight,bias)
        family="projection" if kind.startswith("projection-") else "adapter" if kind.startswith("adapter-") else "head" if kind=="lm-head" else "mlp"
        n=(x.numel()//x.shape[-1])*len(weight)
        if self.route(i,family,kind,n):
            return self.measured.full_linear(i,kind,x,weight,bias,self.call_id)
        return F.linear(x,weight,bias)


@contextlib.contextmanager
def measured_embedding(model,backend):
    if backend.mode!="full":
        yield; return
    emb=model.get_input_embeddings()
    original=emb.forward
    def forward(module,ids):
        backend.embedding_calls+=1
        # The only host lookup: static pretrained input coefficients.
        rows=F.embedding(ids,module.weight)
        n=rows.numel()
        key="-1:embedding:embedding-coordinate"
        backend.planned[key]=backend.planned.get(key,0)+n
        backend.coverage[key]={"calls":backend.embedding_calls,"logical_circuits":backend.planned[key]}
        if backend.measured is None or backend.planning: return rows
        return backend.measured.embedding(rows,backend.embedding_calls)
    emb.forward=MethodType(forward,emb)
    try: yield
    finally: emb.forward=original


def summarize_metrics(rows):
    if not rows: raise ValueError("No evaluated windows")
    total=sum(r["predictions"] for r in rows)
    out={"windows":len(rows),"predictions":total}
    for ref in ("candidate","teacher"):
        out[ref+"_top1"]=sum(r[ref+"_matches"] for r in rows)/total
        out[ref+"_logit_rmse"]=math.sqrt(sum(r[ref+"_sse"] for r in rows)/
            max(sum(r[ref+"_energy"] for r in rows),1e-30))
    for key in ("measured","candidate","teacher"):
        out[key+"_nll"]=sum(r[key+"_nll_sum"] for r in rows)/total
        out[key+"_perplexity"]=math.exp(out[key+"_nll"])
    out["delta_nll_vs_teacher"]=out["measured_nll"]-out["teacher_nll"]
    return out


def bootstrap_windows(rows,seed,draws=2000):
    """Paired window bootstrap; repeated shots of one window are not independent."""
    if len(rows)<2: return None
    rng=np.random.default_rng(seed)
    n=np.array([r["predictions"] for r in rows],np.float64)
    match=np.array([r["teacher_matches"] for r in rows],np.float64)
    delta=np.array([r["measured_nll_sum"]-r["teacher_nll_sum"] for r in rows])
    ix=rng.integers(0,len(rows),(draws,len(rows)))
    den=n[ix].sum(-1)
    return {"unit":"window","draws":draws,
        "teacher_top1_ci95":np.quantile(match[ix].sum(-1)/den,[.025,.975]).tolist(),
        "delta_nll_ci95":np.quantile(delta[ix].sum(-1)/den,[.025,.975]).tolist()}
