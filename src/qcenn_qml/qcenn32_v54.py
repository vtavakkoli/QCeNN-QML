"""V5.4: parallel shot-based decoder arithmetic, excluding input embedding.

Independent circuit chunks use persistent spawned CPU workers. Each worker
constructs, compiles, simulates and decodes actual circuits. Model dependencies,
encoding, readout rescaling and classical host orchestration remain explicit.
"""
import contextlib
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

from .qcenn32_v53 import BatchedMeasured, V53Backend, ARITHMETIC
from .qwen35_qfull import QFullBackend, real_overlap, decode_signed, angles, FUNCTIONS, BITS
from .qwen35_extended import rms_circuit, decode_rms
from .qwen35_quantum_values import value_circuit, decode_values

VERSION = "qcenn32-v5.4-parallel-measured-decoder"
_SIM = None

def _init_worker(threads):
    global _SIM
    from qiskit_aer import AerSimulator
    torch.set_num_threads(1)
    _SIM = AerSimulator(method="statevector", device="CPU",
        max_parallel_threads=threads, max_parallel_experiments=threads,
        max_parallel_shots=1)

def _build(op, job, width):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    if op == "fused_swiglu_v57":
        from .qcenn32_v57_kernels import fused_swiglu_circuit
        return fused_swiglu_circuit(*job[1:])
    if op == "overlap":
        qc, scale = real_overlap(job[1], job[2], width)
        return qc, {"norm_product": scale}
    if op == "product":
        _, x, y, sx, sy = job
        qc = QuantumCircuit(2, 2)
        qc.ry(math.acos(float(np.clip(x/sx if sx else 0., -1., 1.))), 0)
        qc.ry(math.acos(float(np.clip(y/sy if sy else 0., -1., 1.))), 1)
        qc.measure([0,1],[0,1])
        return qc, {"scale_a":sx,"scale_b":sy,"a":x,"b":y}
    if op == "function":
        _, name, code = job
        qc = QuantumCircuit(BITS+1, 1)
        for i in range(BITS):
            if (code>>i)&1: qc.x(i)
        qc.append(UCRYGate(list(angles(name))), [BITS,*range(BITS)])
        qc.measure(BITS,0)
        return qc, {"function":name,"code":code,"scale":FUNCTIONS[name][2],"bits":BITS}
    if op == "moment":
        qc, scale = rms_circuit(job[1], width)
        return qc, {"scale":scale}
    if op == "values":
        _, scores, values, keys, bits, frac = job
        qc = value_circuit(scores, values, bits, frac, width)
        return qc, {**qc.metadata,"keys":keys,"input_scores":scores.tolist(),
                    "input_values":values.tolist()}
    raise ValueError(op)

def _decode(op, counts, meta, shots):
    if sum(counts.values()) != shots: raise RuntimeError("Shot count mismatch")
    if op == "fused_swiglu_v57":
        from .qcenn32_v57_kernels import decode_fused
        return decode_fused(counts,shots,meta), {}
    if op == "overlap":
        return decode_signed(counts,shots,meta["norm_product"]), {}
    if op == "product":
        if set(counts)-{"00","01","10","11"}: raise RuntimeError("Product counts")
        val = meta["scale_a"]*meta["scale_b"]*(counts.get("00",0)+counts.get("11",0)
            -counts.get("01",0)-counts.get("10",0))/shots
        return val, {}
    if op == "function":
        if set(counts)-{"0","1"}: raise RuntimeError("Function counts")
        return meta["scale"]*counts.get("1",0)/shots, {}
    if op == "moment":
        return decode_rms(counts,shots,meta["scale"]), {}
    if op == "values":
        mean,hist,accepted = decode_values(counts,len(meta["keys"]),meta["index_bits"],
                                           meta["value_scales"],shots)
        return mean.tolist(), {"key_histogram":hist.tolist(),"accepted_shots":accepted}
    raise ValueError(op)

def _worker(task):
    from qiskit import transpile
    op,jobs,width,shots,seed = task
    tick = perf_counter()
    built = [_build(op,j,width) for j in jobs]
    build = perf_counter()-tick
    tick = perf_counter()
    native = transpile([x[0] for x in built],basis_gates=["u","cx"],
        optimization_level=0,seed_transpiler=seed,num_processes=1)
    compile_s = perf_counter()-tick
    if any(not 1<=q.num_qubits<=width<=32 for q in native): raise RuntimeError("Width budget")
    tick=perf_counter()
    result=_SIM.run(native,shots=shots,seed_simulator=seed).result()
    simulate=perf_counter()-tick
    if not result.success: raise RuntimeError(str(result.status))
    tick=perf_counter()
    records=[]
    for i,(job,qc,(_,meta)) in enumerate(zip(jobs,native,built,strict=True)):
        counts=result.get_counts(i)
        val,extra=_decode(op,counts,meta,shots)
        if not np.isfinite(np.asarray(val)).all(): raise RuntimeError("Nonfinite readout")
        records.append({"tag":job[0],"counts":counts,"value":val,"encoding":meta,
            "seed":seed,"batch_index":i,"qubits":qc.num_qubits,"depth":qc.depth(),
            "cx":int(qc.count_ops().get("cx",0)),**extra})
    return records, {"build":build,"compile":compile_s,"simulate":simulate,
                     "decode":perf_counter()-tick}

class ParallelMeasured(BatchedMeasured):
    """Bounded process-pool execution, ordered results and atomic batch replay.

    SQLite stores completed raw measurements before the audit append. A restart
    replays the same forward pass and checks the exact serialized circuit inputs
    at each batch boundary. A mismatch fails closed; no classical substitution.
    """
    def __init__(self,args,out):
        super().__init__(args,out)
        self.out=Path(out)
        self.pool=None
        self.db=None
        self.stats.update(worker_seconds={k:0. for k in ("build","compile","simulate","decode")},
            parallel_wall_seconds=0.,replayed_circuits=0,new_circuits=0,batches=0)
        self.db=sqlite3.connect(self.out/"batch-checkpoint.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS batches (start INTEGER PRIMARY KEY, digest TEXT NOT NULL, payload TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        import qiskit,qiskit_aer
        conf={k:v for k,v in vars(args).items() if k!="resume"}
        # Pin the execution source and library versions. Replaying under a
        # different numerical environment may change inputs and is rejected.
        files=list(Path(__file__).parent.glob("*.py"))+list(Path(__file__).parents[2].joinpath("scripts").glob("*.py"))
        hashes={str(p.name)+":"+str(p.parent.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        manifest=json.dumps({"config":conf,"source":hashes,"torch":str(torch.__version__),
            "numpy":np.__version__,"qiskit":qiskit.__version__,"aer":qiskit_aer.__version__},sort_keys=True)
        old=self.db.execute("SELECT body FROM manifest WHERE id=1").fetchone()
        if old is not None and (not args.resume or old[0]!=manifest):
            self.db.close(); self.db=None
            raise RuntimeError("Checkpoint exists or execution manifest changed")
        if old is None:
            if args.resume:
                self.db.close(); self.db=None
                raise RuntimeError("No compatible checkpoint manifest")
            with self.db: self.db.execute("INSERT INTO manifest VALUES (1,?)",(manifest,))
        # Rebuild audit deterministically from the committed batches.
        self.audit.write_text("",encoding="utf-8")
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
            os.environ[key]="1"
        self.pool=ProcessPoolExecutor(max_workers=args.compile_workers,
            mp_context=mp.get_context("spawn"),initializer=_init_worker,
            initargs=(args.worker_threads,))

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True,cancel_futures=True); self.pool=None
        if self.db is not None:
            self.db.close(); self.db=None

    def _parallel(self,layer,kind,op,jobs):
        a=self.args
        if self.stats["circuits"]+len(jobs)>a.max_circuits: raise RuntimeError("Circuit budget")
        if self.stats["shots"]+len(jobs)*a.shots>a.max_total_shots: raise RuntimeError("Shot budget")
        output=[]
        for start in range(0,len(jobs),a.batch_circuits):
            batch=jobs[start:start+a.batch_circuits]
            first=self.stats["circuits"]
            digest=hashlib.sha256(pickle.dumps((self.sample,layer,kind,op,batch),protocol=5)).hexdigest()
            cached=self.db.execute("SELECT digest,payload FROM batches WHERE start=?",(first,)).fetchone()
            tick=perf_counter()
            if cached:
                if cached[0]!=digest: raise RuntimeError("Checkpoint circuit input mismatch")
                records=json.loads(cached[1]); self.stats["replayed_circuits"]+=len(records)
            else:
                tasks=[]
                for off in range(0,len(batch),a.worker_chunk):
                    seed=int(np.random.SeedSequence([a.seed,self.sample,first+off,0x5434]).generate_state(1)[0])&0x7fffffff
                    tasks.append((op,batch[off:off+a.worker_chunk],a.max_qubits,a.shots,seed))
                records=[]
                for part,timing in self.pool.map(_worker,tasks):
                    records.extend(part)
                    for k,v in timing.items(): self.stats["worker_seconds"][k]+=v
                if len(records)!=len(batch): raise RuntimeError("Missing worker output")
                for i,r in enumerate(records):
                    r.update(sample=self.sample,layer=layer,kind=kind,circuit_index=first+i)
                payload=json.dumps(records,allow_nan=False,separators=(",",":"))
                with self.db: self.db.execute("INSERT INTO batches VALUES (?,?,?)",(first,digest,payload))
                self.stats["new_circuits"]+=len(records)
            if len(records)!=len(batch): raise RuntimeError("Checkpoint count mismatch")
            self.stats["parallel_wall_seconds"]+=perf_counter()-tick
            rec=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kr=rec["kinds"].setdefault(kind,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,r in enumerate(records):
                    if r["circuit_index"]!=first+i or sum(r["counts"].values())!=a.shots:
                        raise RuntimeError("Audit sequence/shot mismatch")
                    for obj in (self.stats,rec,kr):
                        obj["circuits"]+=1; obj["shots"]+=a.shots
                    self.stats["max_qubits"]=max(self.stats["max_qubits"],r["qubits"])
                    self.stats["max_depth"]=max(self.stats["max_depth"],r["depth"])
                    self.stats["cx_total"]+=r["cx"]
                    self.stats["cx_shot_weighted"]+=r["cx"]*a.shots
                    log.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
            self.stats["batches"]+=1
            self.stats["compile_seconds"]=self.stats["worker_seconds"]["build"]+self.stats["worker_seconds"]["compile"]
            self.stats["simulation_seconds"]=self.stats["worker_seconds"]["simulate"]
            output.extend(records)
            live={"sample":self.sample,"layer":layer,"kind":kind,
                  "circuits":self.stats["circuits"],"shots":self.stats["shots"],
                  "planned_circuits":getattr(a,"planned_circuits",a.max_circuits),
                  "replayed_circuits":self.stats["replayed_circuits"],
                  "new_circuits":self.stats["new_circuits"],"worker_seconds":self.stats["worker_seconds"],
                  "parallel_wall_seconds":self.stats["parallel_wall_seconds"]}
            tmp=self.out/"progress.tmp"; tmp.write_text(json.dumps(live),encoding="utf-8")
            tmp.replace(self.out/"progress.json")
            print("MEASURED",self.sample,layer,kind,self.stats["circuits"],"/",
                  live["planned_circuits"],"batch_seconds",round(perf_counter()-tick,3),flush=True)
        return output

    def measure(self,layer,kind,pairs):
        return [r["value"] for r in self._parallel(layer,kind,"overlap",pairs)]

    def products(self,layer,kind,a,b,sa,sb,call):
        shape=a.shape; device=a.device
        arrays=[x.detach().float().reshape(-1).cpu().numpy() for x in (a,b,sa,sb)]
        jobs=[((call,i),*(float(x[i]) for x in arrays)) for i in range(len(arrays[0]))]
        r=self._parallel(layer,kind,"product",jobs)
        values=np.asarray(
            [x["value"] for x in r], dtype=np.float32
        )
        host=torch.from_numpy(values.copy()).reshape(shape)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        result=host.to(device=device, non_blocking=False)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        return result

    def function(self,layer,kind,name,codes,call):
        jobs=[((call,i),name,int(c)) for i,c in enumerate(codes.detach().reshape(-1).cpu().tolist())]
        r=self._parallel(layer,kind,"function",jobs)
        return torch.tensor([x["value"] for x in r],device=codes.device,dtype=torch.float32).reshape(codes.shape)

    def moments(self,layer,kind,x,call):
        rows=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        r=self._parallel(layer,kind,"moment",[((call,i),row) for i,row in enumerate(rows)])
        means=[x["value"] for x in r]
        if any(np.any(row) and m<=0 for row,m in zip(rows,means,strict=True)):
            raise RuntimeError("Nonzero norm with zero measured mass; raise shots")
        return torch.tensor(means,device=x.device,dtype=torch.float32).reshape(*x.shape[:-1],1)

    def quantum_values(self,layer,scores,values,allowed):
        z=scores.detach().float().cpu().numpy()
        v=values.detach().float().cpu().numpy()
        mask=allowed.detach().cpu().numpy()
        out=np.zeros((*mask.shape[:-1],v.shape[-1]),np.float32)
        hist=np.zeros(mask.shape,np.int64)
        jobs=[]
        for tag in np.ndindex(mask.shape[:-1]):
            ix=np.flatnonzero(mask[tag])
            for lo in range(0,v.shape[-1],self.args.value_group):
                hi=min(lo+self.args.value_group,v.shape[-1])
                jobs.append(((tag,lo,hi),z[tag][ix],v[tag[:2]][ix,lo:hi],ix.tolist(),
                    self.args.softmax_bits,self.args.softmax_fraction_bits))
        ss=self.stats["softmax"]; vs=self.stats["values"]
        for r in self._parallel(layer,"attention-softmax-value","values",jobs):
            tag,lo,hi=r["tag"]; tag=tuple(tag); meta=r["encoding"]
            out[tag][lo:hi]=r["value"]
            hist[tag][meta["keys"]]+=r["key_histogram"]
            for obj in (ss,vs):
                obj["circuits"]+=1; obj["shots"]+=self.args.shots
                obj["accepted_shots"]+=r["accepted_shots"]
                obj["max_qubits"]=max(obj["max_qubits"],r["qubits"])
                obj["max_depth"]=max(obj["max_depth"],r["depth"]); obj["cx_total"]+=r["cx"]
            vs["components"]+=hi-lo
            ss["clipped_gaps"]+=meta["clipped_gaps"]
            ss["max_encoding_error"]=max(ss["max_encoding_error"],meta["max_encoding_error"])
        totals=hist.sum(-1,keepdims=True)
        if (totals==0).any(): raise RuntimeError("Missing joint readout")
        vs["rows"]+=math.prod(mask.shape[:-1])
        return torch.from_numpy(out).to(values.device),torch.from_numpy((hist/totals).astype(np.float32)).to(scores.device)

class V54Backend(V53Backend):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        if self.mode not in ("full","joint","generalization","attention"):
            raise ValueError("Invalid scope")
        if self.mode in ("full","joint","generalization"):
            self.measure_families.add("recurrence")

    def delta_state(self,i,q,k,v,g,beta):
        if self.mode=="attention": return super().delta_state(i,q,k,v,g,beta)
        self.recurrent_layers.add(i)
        # Explicit causal quantum Gram products, decay, innovation and
        # readout; no host triangular solve in planned or sampled execution.
        return QFullBackend.delta_state(self,i,q,k,v,g,beta)

    def pair(self,i,family,kind,a,b):
        # One complete signed overlap, including long vectors, eliminating
        # the classical sum across separately measured block products.
        a,b=torch.broadcast_tensors(a.float(),b.float())
        shape=a.shape[:-1]; d=a.shape[-1]; rows=a.numel()//d
        if not self.route(i,family,kind,rows): return (a*b).sum(-1)
        an=a.detach().reshape(rows,d).cpu().numpy()
        bn=b.detach().reshape(rows,d).cpu().numpy()
        out=np.empty(rows,np.float32)
        for start in range(0,rows,self.measured.args.batch_circuits):
            jobs=[((self.call_id,r),an[r],bn[r]) for r in range(start,min(rows,start+self.measured.args.batch_circuits))]
            out[start:start+len(jobs)]=self.measured.measure(i,kind,jobs)
        host=torch.from_numpy(out.copy()).reshape(shape)
        if a.device.type=="cuda":
            torch.cuda.synchronize(a.device)
        y=host.to(device=a.device, non_blocking=False)
        if a.device.type=="cuda":
            torch.cuda.synchronize(a.device)
        self.measured.compare(i,kind,y,(a*b).sum(-1))
        return y

@contextlib.contextmanager
def classical_embedding(model,backend):
    # The unmodified pretrained lookup is the explicitly excluded operator.
    yield
