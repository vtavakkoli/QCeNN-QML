#!/usr/bin/env python
"""V6.3.4 byte-level study and fully sharded GPU/CPU evaluation workers."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time
import os
import sys
import subprocess
import numpy as np
import torch

from qcenn_qml.qcoherent_adaptive import Config,AdaptiveModel as ByteModel,audit,restore,save_angles
import run_qcenn32_v633 as prior
VERSION="qcenn32-v6.3.4-adaptive-readout"

def dump(p,v):
    p=Path(p); tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n"); tmp.replace(p)
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
def fresh(p):
    p=Path(p); p.mkdir(parents=True,exist_ok=False); return p

def prepare(a):
    out=fresh(a.output_dir); n=a.context+2; manifest={}; data={}
    for split,count in (("train",a.train_examples),("validation",a.val_examples),("test",a.test_examples)):
        rng=random.Random(str(a.seed)+split)
        if a.synthetic:
            rows=[bytes([rng.randrange(1<<a.bits) for _ in range(n)]) for i in range(count)]
            ids=[(i,0) for i in range(count)]; meta={"synthetic":True}
        else:
            if a.bits!=8: raise ValueError("Real UTF-8 bytes require eight bits")
            from qcenn_qml.qwen35_fast_eval import dataset_files,read_rows,WIKITEXT_REVISION
            paths,meta=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/"+split+"-",".parquet",WIKITEXT_REVISION)
            rows=[r["text"].encode("utf-8") for r in read_rows(paths)]
            ids=[(j,i) for j,row in enumerate(rows) for i in range(0,len(row)-n+1,n)]
        if len(ids)<count: raise RuntimeError("Insufficient independent windows "+split)
        selected=rng.sample(ids,count)
        data[split]=np.stack([np.frombuffer(rows[j][i:i+n],dtype=np.uint8) for j,i in selected])
        data[split+"_ids"]=np.array(selected,dtype=np.int64)
        manifest[split]={**meta,"population":len(ids),"examples":count}
        print("PREPARE",split,count,flush=True)
    np.savez(out/"data.npz",**data)
    dump(out/"manifest.json",{"version":VERSION,"dataset":manifest,"context":a.context,"bits":a.bits,
         "data_sha256":sha(out/"data.npz"),"seed":a.seed,"synthetic":a.synthetic,
         "vocabulary":"lossless UTF-8 byte values 0..255; no OTHER bucket" if not a.synthetic else "synthetic symbols",
         "windows":"disjoint within each original corpus row; no cross-row continuation",
         "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})
def load_data(p):
    p=Path(p); meta=read(p/"manifest.json")
    if meta["version"] not in (VERSION,prior.VERSION) or sha(p/"data.npz")!=meta["data_sha256"]: raise RuntimeError("Data hash mismatch")
    with np.load(p/"data.npz",allow_pickle=False) as f: data={k:f[k] for k in f.files}
    return meta,data
def reuse(a):
    parent=Path(a.parent).resolve(); out=fresh(a.output_dir)
    r=read(parent/"final/report.json"); s=read(parent/"selection.json")
    meta,data=prior.load_data(parent/"data")
    if (r.get("version")!=prior.VERSION or r.get("status") not in ("QUALITY_PASS","QUALITY_FAILED")
        or meta.get("synthetic") or r["data_sha256"]!=meta["data_sha256"] or r["selection_sha256"]!=sha(parent/"selection.json")
        or r["selection"]!=s or meta["bits"]!=8 or meta["context"]!=8):
        raise RuntimeError("Require completed real V6.3.3 parent and immutable matching dataset")
    import shutil
    for name in ("data.npz","manifest.json"): shutil.copyfile(parent/"data"/name,out/name)
    load_data(out)
    print("REUSED",meta["data_sha256"],{k:len(data[k]) for k in ("train","validation","test")},flush=True)

def tensor(z,device): return torch.as_tensor(z,device=device,dtype=torch.long)

@torch.no_grad()
def score(m,z,batch,device,full=False):
    x=tensor(z,device); loss=[]; pred=[]
    for j in range(0,len(x),batch):
        w=x[j:j+batch]; y=w[:,-2:]
        p=m(w[:,:-2],y,all_probs=full)
        if full:
            if torch.max(torch.abs(p.sum(-1)-1))>2e-4: raise RuntimeError("Probability normalization")
            pred.append(p.argmax(-1).cpu().numpy())
            p=p.gather(-1,y[...,None])
        loss.append(-p.squeeze(-1).clamp_min(1e-30).log().cpu().numpy())
    return np.concatenate(loss),np.concatenate(pred) if pred else None

def metric(loss,pred,y):
    nll=float(np.mean(loss))
    return {"predictions":int(loss.size),"nll":nll,"bits_per_byte":nll/math.log(2),
            "perplexity":math.exp(nll),"accuracy":None if pred is None else float((pred==y).mean()),
            "per_position_nll":loss.mean(0).tolist()}

def train(a):
    out=fresh(a.output_dir); meta,data=load_data(a.data)
    cfg=Config(meta["bits"],a.memory,a.context,a.rounds,a.kind,not a.no_entangle,a.rank,a.tree_depth,not a.additive_only)
    if cfg.context>meta["context"]: raise ValueError("Context beyond data window")
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    m=ByteModel(cfg).to(a.device); z=tensor(data["train"],a.device)
    m.init_prior(z[:,-2:])
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.steps,eta_min=a.lr*.10)
    report={"version":VERSION,"status":"RUNNING","config":vars(cfg),"data_sha256":meta["data_sha256"],
            "parameters":sum(p.numel() for p in m.parameters()),"seed":a.seed,"lr":a.lr,
            "steps":a.steps,"batch":a.batch,"device":a.device,"cpu_affinity":sorted(os.sched_getaffinity(0)),
            "history":[],"best":None}
    tick=time.perf_counter()
    def validate(step):
        loss,_=score(m,data["validation"],a.batch,a.device)
        row=metric(loss,None,None); row["step"]=step
        report["history"].append(row)
        if report["best"] is None or row["nll"]<report["best"]["nll"]:
            report["best"]=row; save_angles(out/"angles.npz",m); report["angles_sha256"]=sha(out/"angles.npz")
        dump(out/"report.json",report)
        print("VALIDATION",step,row["nll"],"best",report["best"]["nll"],flush=True)
    try:
        validate(0)
        for i in range(1,a.steps+1):
            idx=tensor(rng.integers(len(z),size=a.batch),a.device); w=z[idx]
            p=m(w[:,:-2],w[:,-2:])
            loss=-p.clamp_min(1e-30).log().mean()
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
            if not torch.isfinite(norm): raise RuntimeError("Nonfinite gradients")
            opt.step(); scheduler.step()
            if i%a.eval_interval==0 or i==a.steps: validate(i)
        m=restore(out/"angles.npz",cfg,a.device)
        loss,pred=score(m,data["validation"],min(a.batch,64),a.device,full=True)
        report["frozen_validation"]=metric(loss,pred,data["validation"][:,-2:])
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick; dump(out/"report.json",report)
        print("STATUS",report["status"],out,flush=True)

def get_model(root,meta,device,expected_hash=None):
    root=Path(root); r=read(root/"report.json")
    if r.get("version")==prior.VERSION: return prior.get_model(root,meta,device,expected_hash)
    if r.get("version")!=VERSION: raise RuntimeError("Unknown frozen model version")
    if r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or r["angles_sha256"]!=sha(root/"angles.npz"):
        raise RuntimeError("Invalid frozen model "+str(root))
    if expected_hash is not None and r["angles_sha256"]!=expected_hash: raise RuntimeError("Frozen selection changed")
    return restore(root/"angles.npz",Config(**r["config"]),device),r

def ngrams(train,test,V):
    uni=np.full(V,.5); big=np.zeros((V,V)); tri={}
    for row in train:
        for a,b,y in ((row[-4],row[-3],row[-2]),(row[-3],row[-2],row[-1])):
            a,b,y=map(int,(a,b,y)); uni[y]+=1; big[b,y]+=1
            if (a,b) not in tri: tri[a,b]=np.zeros(V)
            tri[a,b][y]+=1
    uni/=uni.sum(); big=(big+8*uni)/(big.sum(-1,keepdims=True)+8)
    loss={k:[] for k in ("unigram","bigram","trigram")}; pred={k:[] for k in loss}
    for row in test:
        l={k:[] for k in loss}; q={k:[] for k in loss}
        for a,b,y in ((row[-4],row[-3],row[-2]),(row[-3],row[-2],row[-1])):
            a,b,y=map(int,(a,b,y)); t=tri.get((a,b))
            for k,p in (("unigram",uni),("bigram",big[b]),("trigram",big[b] if t is None else (t+8*big[b])/(t.sum()+8))):
                l[k].append(-math.log(p[y])); q[k].append(int(p.argmax()))
        for k in loss: loss[k].append(l[k]); pred[k].append(q[k])
    return {k:(np.array(loss[k]),np.array(pred[k])) for k in loss}

def indices(n,worker,workers):
    return np.arange(worker,n,workers,dtype=np.int64)

@torch.no_grad()
def joint(m,x,device):
    q=m.joint(tensor(x,device)).double()
    if not torch.isfinite(q).all() or abs(float(q.sum())-1)>2e-4 or (q<0).any():
        raise RuntimeError("Invalid joint Born distribution")
    return q/q.sum()

def distribution_summary(p):
    # Compact projections for independently comparing actual Aer counts
    # to the GPU-computed Born probabilities, without duplicate CPU
    # contraction of every full joint state.
    V=len(p); bins=np.arange(V)
    coarse=[]
    for group in (bins//(V//4),bins%4):
        matrix=np.eye(4)[group]
        coarse.append((matrix.T@p@matrix).tolist())
    return {"marginals":[p.sum(1).tolist(),p.sum(0).tolist()],"coarse":coarse}

def compare_summary(empirical,expected):
    got=distribution_summary(empirical)
    marg=[float(abs(np.array(a)-np.array(b)).sum()/2) for a,b in zip(got["marginals"],expected["marginals"],strict=True)]
    coarse=[float(abs(np.array(a)-np.array(b)).sum()/2) for a,b in zip(got["coarse"],expected["coarse"],strict=True)]
    return marg,coarse

@torch.no_grad()
def gpu_sample(m,z,ids,a,out):
    import time
    V=m.cfg.vocab; rows=[]; tick=time.perf_counter()
    if a.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
    for start in range(0,len(ids),a.joint_batch):
        batch_ids=ids[start:start+a.joint_batch]
        x=z[batch_ids,:-2]; y=z[batch_ids,-2:]
        t=time.perf_counter()
        q=m.joint_batch(tensor(x,a.device)).double()
        sums=q.sum((-1,-2),keepdim=True)
        if not torch.isfinite(q).all() or (q<0).any() or torch.max(abs(sums-1))>2e-4:
            raise RuntimeError("Invalid batched terminal distribution")
        q=q/sums
        exact=q.cpu().numpy()
        p=m(tensor(x,a.device),tensor(y,a.device),all_probs=True).cpu().numpy()
        batch_counts=[]
        for j,i in enumerate(batch_ids):
            gen=torch.Generator(device=a.device).manual_seed(a.seed+int(i))
            draw=torch.multinomial(q[j].flatten(),a.shots,replacement=True,generator=gen)
            batch_counts.append(torch.bincount(draw,minlength=V*V).reshape(V,V).cpu().numpy())
        if a.device.startswith("cuda"): torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        for j,i in enumerate(batch_ids):
            cnt=batch_counts[j]; expected=exact[j]; target=y[j]
            if np.max(abs(p[j,0]-expected.sum(1)))>2e-4 or (expected[target[0]].sum()>1e-12 and np.max(abs(p[j,1]-expected[target[0]]/expected[target[0]].sum()))>2e-4):
                raise RuntimeError("Joint/conditional contraction disagreement")
            keys=np.flatnonzero(cnt.flatten()); emp=cnt/a.shots
            summary=distribution_summary(expected)
            marg,coarse=compare_summary(emp,summary)
            row={"index":int(i),"gold":target.tolist(),"counts":{str(int(k)):int(cnt.flat[k]) for k in keys},
                 "shots":a.shots,"seconds":elapsed/len(batch_ids),"batch_seconds":elapsed,
                 "marginal_tv":marg,"coarse_joint_tv":coarse,"expected_projection":summary,
                 "exact_joint_entropy":float(-(expected*np.log2(np.maximum(expected,1e-30))).sum()),
                 "exact_repeat":float(np.trace(expected))}
            rows.append(row)
            with (out/"gpu-counts.jsonl").open("a") as f: f.write(json.dumps(row)+"\n")
        print("GPU SAMPLED",len(rows),"/",len(ids),flush=True)
    return {"contexts":len(rows),"shots":len(rows)*a.shots,"seconds":time.perf_counter()-tick,
            "joint_batch":a.joint_batch,"gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated() if a.device.startswith("cuda") else None}

def eval_shard(a):
    out=fresh(a.output_dir); meta,data=load_data(a.data)
    sel=read(a.selection)
    z=data["test"]; ix=indices(len(z),a.worker,a.workers)
    arrays={"indices":ix,"gold":z[ix,-2:]}
    for name,root in sel["models"].items():
        m,r=get_model(root,meta,a.device,sel.get("model_hashes",{}).get(name))
        l,p=score(m,z[ix],a.batch,a.device,full=True)
        arrays[name+"_loss"]=l; arrays[name+"_pred"]=p
        del m
    for name,(l,p) in ngrams(data["train"],z[ix],1<<meta["bits"]).items():
        arrays[name+"_loss"]=l; arrays[name+"_pred"]=p
    np.savez(out/"predictions.npz",**arrays)
    ids=indices(min(a.sample_contexts,len(z)),a.worker,a.workers)
    m,r=get_model(sel["models"]["quantum"],meta,a.device,sel.get("model_hashes",{}).get("quantum"))
    stats=gpu_sample(m,z,ids,a,out)
    dump(out/"report.json",{"status":"COMPLETE","worker":a.worker,"workers":a.workers,
         "data_sha256":meta["data_sha256"],"selection_sha256":sha(a.selection),
         "predictions_sha256":sha(out/"predictions.npz"),"sampling":stats,
         "device":a.device,"affinity":sorted(os.sched_getaffinity(0))})
    print("STATUS COMPLETE",out,flush=True)

def aer_shard(a):
    from qiskit_aer import AerSimulator
    from qiskit import qpy
    out=fresh(a.output_dir); meta,data=load_data(a.data)
    sel=read(a.selection); m,r=get_model(sel["models"]["quantum"],meta,"cpu",sel.get("model_hashes",{}).get("quantum"))
    V=m.cfg.vocab; z=data["test"]; ids=indices(min(a.sample_contexts,len(z)),a.worker,a.workers)
    options={"method":a.aer_method,"max_parallel_threads":a.threads,
             "max_parallel_experiments":1,"max_parallel_shots":1,"max_memory_mb":a.aer_memory_mb}
    if a.aer_method=="matrix_product_state":
        options.update(matrix_product_state_truncation_threshold=1e-16,
                       mps_sample_measure_algorithm="mps_apply_measure")
    else:
        options.update(precision="double",statevector_parallel_threshold=14)
    sim=AerSimulator(**options)
    tick=time.perf_counter()
    for j,i in enumerate(ids):
        x=z[i,:-2]; y=z[i,-2:]
        qc=m.circuit(x); resources=audit(qc,2*m.cfg.bits)
        if j==0:
            with (out/"representative.qpy").open("wb") as f: qpy.dump(qc,f)
        t=time.perf_counter()
        res=sim.run(qc,shots=a.shots,seed_simulator=a.seed+int(i)).result()
        if not res.success: raise RuntimeError(str(res.status))
        counts=res.get_counts(); cnt=np.zeros((V,V),np.int64)
        for s,n in counts.items():
            code=int(s.replace(" ",""),2); cnt[code&(V-1),code>>m.cfg.bits]+=n
        if cnt.sum()!=a.shots: raise RuntimeError("Shot count")
        keys=np.flatnonzero(cnt.flatten())
        row={"index":int(i),"gold":y.tolist(),"shots":a.shots,"seconds":time.perf_counter()-t,
             "counts":{str(int(k)):int(cnt.flat[k]) for k in keys},"resources":resources,
             "aer_method":a.aer_method}
        with (out/"aer-counts.jsonl").open("a") as f: f.write(json.dumps(row)+"\n")
        print("AER COMPLETE",int(i),flush=True)
    dump(out/"report.json",{"status":"COMPLETE","worker":a.worker,"workers":a.workers,
         "data_sha256":meta["data_sha256"],"selection_sha256":sha(a.selection),
         "contexts":len(ids),"shots":len(ids)*a.shots,"seconds":time.perf_counter()-tick,
         "affinity":sorted(os.sched_getaffinity(0))})

def read_counts(roots,filename,V,expected_n,expected_shots,meta,selection_hash,gold,projections=None):
    rows=[]
    for p in roots:
        p=Path(p); r=read(p/"report.json")
        if r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or r["selection_sha256"]!=selection_hash:
            raise RuntimeError("Unverified sampling shard")
        if (p/filename).exists(): rows.extend(json.loads(l) for l in (p/filename).read_text().splitlines())
    if sorted(r["index"] for r in rows)!=list(range(expected_n)):
        raise RuntimeError("Missing or duplicate measured context")
    agg=Counter(); repeats=0; losses=[]; acc=[]; second_covered=0; support=[]
    own_projections={}
    for r in rows:
        cnt=np.zeros((V,V),np.int64)
        for k,v in r["counts"].items():
            k=int(k)
            if not 0<=k<V*V or not isinstance(v,int) or v<1: raise RuntimeError("Invalid count")
            cnt.flat[k]=v; agg[k]+=v
        if cnt.sum()!=expected_shots or r["shots"]!=expected_shots or r["gold"]!=gold[r["index"]].tolist(): raise RuntimeError("Invalid shot/gold accounting")
        if projections is None:
            summary=r["expected_projection"]; own_projections[r["index"]]=summary
        else: summary=projections[r["index"]]
        for prob in summary["marginals"]+summary["coarse"]:
            p=np.asarray(prob)
            if not np.isfinite(p).all() or (p<0).any() or abs(p.sum()-1)>2e-5:
                raise RuntimeError("Invalid expected Born projection")
        r["marginal_tv"],r["coarse_joint_tv"]=compare_summary(cnt/expected_shots,summary)
        repeats+=int(np.trace(cnt)); support.append(int(np.count_nonzero(cnt)))
        y=r["gold"]; fc=cnt.sum(1); sc=cnt[y[0]]
        second_covered+=int(sc.sum()>0)
        for c,t in ((fc,y[0]),(sc,y[1])):
            losses.append(-math.log((c[t]+.5)/(c.sum()+.5*V)))
            acc.append(int(c.argmax()==t) if c.sum() else 0)
    n=expected_n*expected_shots
    if not n: raise ValueError("No sampled contexts")
    entropy=-sum(k/n*math.log2(k/n) for k in agg.values())
    return {"contexts":expected_n,"total_shots":n,"shots_per_context":expected_shots,
            "distinct_pairs":len(agg),"distinct_bytes":len({k//V for k in agg}|{k%V for k in agg}),
            "mean_distinct_pairs_per_context":float(np.mean(support)),
            "repeat_rate":repeats/n,"gold_repeat_rate":float((gold[:expected_n,0]==gold[:expected_n,1]).mean()),
            "aggregate_entropy_bits":entropy,"mean_marginal_tv":float(np.mean([r["marginal_tv"] for r in rows])),
            "mean_coarse_joint_tv":float(np.mean([r["coarse_joint_tv"] for r in rows])),
            "sampled_nll_laplace_half":float(np.mean(losses)),"sampled_accuracy":float(np.mean(acc)),
            "second_byte_conditioning_coverage":second_covered/expected_n,
            "mean_context_seconds":float(np.mean([r["seconds"] for r in rows])),
            "sum_context_seconds":sum(r["seconds"] for r in rows),
            "most_common_pairs":[{"bytes":[k//V,k%V],"count":v} for k,v in agg.most_common(24)],
            "representative_resources":rows[0].get("resources"),"aer_method":rows[0].get("aer_method")},own_projections

def aggregate(a):
    out=fresh(a.output_dir); meta,data=load_data(a.data); sel=read(a.selection)
    h=sha(a.selection); files=[]
    for p in a.gpu_roots:
        p=Path(p); r=read(p/"report.json")
        if r["status"]!="COMPLETE" or r["selection_sha256"]!=h or r["data_sha256"]!=meta["data_sha256"] or r["predictions_sha256"]!=sha(p/"predictions.npz"):
            raise RuntimeError("Prediction shard mismatch")
        with np.load(p/"predictions.npz",allow_pickle=False) as f: files.append({k:f[k] for k in f.files})
    ix=np.concatenate([f["indices"] for f in files]); order=np.argsort(ix)
    if not np.array_equal(ix[order],np.arange(len(data["test"]))): raise RuntimeError("Incomplete test coverage")
    gold=np.concatenate([f["gold"] for f in files])[order]
    if not np.array_equal(gold,data["test"][:,-2:]): raise RuntimeError("Test labels changed")
    models=list(sel["models"])+["unigram","bigram","trigram"]
    result={name:metric(np.concatenate([f[name+"_loss"] for f in files])[order],
                        np.concatenate([f[name+"_pred"] for f in files])[order],gold) for name in models}
    # Paired window bootstrap of NLL differences, not independent token
    # resampling. Selection is already frozen; CIs are descriptive.
    qloss=np.concatenate([f["quantum_loss"] for f in files])[order]
    rng=np.random.default_rng(20261209); intervals={}
    for name in models:
        if name=="quantum": continue
        diff=(qloss-np.concatenate([f[name+"_loss"] for f in files])[order]).mean(1)
        draws=np.array([diff[rng.integers(len(diff),size=len(diff))].mean() for _ in range(1000)])
        intervals[name]={"delta_nll_quantum_minus_comparator":float(diff.mean()),
                         "paired_window_bootstrap_95pct":np.quantile(draws,[.025,.975]).tolist()}
    V=1<<meta["bits"]
    if a.aer_contexts>a.gpu_contexts: raise RuntimeError("Aer comparison requires matched GPU contexts")
    gpu,projections=read_counts(a.gpu_roots,"gpu-counts.jsonl",V,min(a.gpu_contexts,len(gold)),a.gpu_shots,meta,h,gold)
    aer,_=read_counts(a.aer_roots,"aer-counts.jsonl",V,min(a.aer_contexts,len(gold)),a.aer_shots,meta,h,gold,projections)
    gates={"beats_unigram":result["quantum"]["nll"]+.01<=result["unigram"]["nll"],
           "beats_bigram":result["quantum"]["nll"]+.01<=result["bigram"]["nll"],
           "beats_trigram":result["quantum"]["nll"]+.01<=result["trigram"]["nll"],
           "beats_matched_classical":result["quantum"]["nll"]+.01<=result["classical"]["nll"],
           "no_majority_collapse":result["quantum"]["accuracy"]>result["unigram"]["accuracy"]+.01,
           "diverse_gpu_outputs":gpu["distinct_bytes"]>=min(32,V) and gpu["distinct_pairs"]>=min(64,V*V),
           "nonrepetitive_gpu":gpu["repeat_rate"]<=max(.10,gpu["gold_repeat_rate"]+.05),
           "gpu_sampling_agreement":gpu["mean_marginal_tv"]<=min(.5,math.sqrt(V/a.gpu_shots)),
           "aer_sampling_agreement":aer["mean_marginal_tv"]<=min(.65,math.sqrt(V/a.aer_shots)),
           "gpu_joint_agreement":gpu["mean_coarse_joint_tv"]<=min(.5,math.sqrt(16/a.gpu_shots)),
           "aer_joint_agreement":aer["mean_coarse_joint_tv"]<=min(.5,math.sqrt(16/a.aer_shots)),
           "aer_context_count":aer["contexts"]>=32,
           "test_predictions":result["quantum"]["predictions"]>=100}
    if "v633_quantum" in result:
        gates["beats_v633_quantum"]=result["quantum"]["nll"]+.01<=result["v633_quantum"]["nll"]
    quality=not meta["synthetic"] and all(gates.values())
    dump(out/"report.json",{"status":"SMOKE_COMPLETE" if meta["synthetic"] else ("QUALITY_PASS" if quality else "QUALITY_FAILED"),
          "version":VERSION,"data_sha256":meta["data_sha256"],"selection":sel,"selection_sha256":h,
          "test":result,"paired_nll_differences":intervals,"gpu_terminal_contraction_samples":gpu,"actual_aer_samples":aer,
          "quality_gates":gates,"quality_gate_passed":quality,"physical_qpu":False,
          "quantum_training":False,"full_qwen_model":False,"v622_weight_distillation":False,
          "inference":"input-conditioned unitary; exact terminal Born contraction on GPU and independent Aer circuit execution on CPU",
          "test_scope":"V6.3.3 comparison dataset reused after prior results were observed; development test, not a fresh confirmatory holdout" if meta["version"]==prior.VERSION else "new dataset",
          "metric_scope":"byte-level NLL, not comparable to full-vocabulary token perplexity",
          "dataset_source_commit":meta["source_commit"],"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})
    print("STATUS",read(out/"report.json")["status"],flush=True)
    return 0 if meta["synthetic"] or quality else 2

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("reuse"); q.add_argument("--parent",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--context",type=int,default=8); q.add_argument("--bits",type=int,default=8)
    q.add_argument("--train-examples",type=int,default=65536); q.add_argument("--val-examples",type=int,default=4096)
    q.add_argument("--test-examples",type=int,default=8192); q.add_argument("--synthetic",action="store_true")
    q=sub.add_parser("train")
    q.add_argument("--data",required=True); q.add_argument("--device",default="cuda:0")
    q.add_argument("--memory",type=int,default=6); q.add_argument("--context",type=int,default=8)
    q.add_argument("--rounds",type=int,default=2); q.add_argument("--kind",choices=("quantum","classical"),default="quantum")
    q.add_argument("--no-entangle",action="store_true"); q.add_argument("--additive-only",action="store_true")
    q.add_argument("--rank",type=int,default=24); q.add_argument("--tree-depth",type=int,default=3)
    q.add_argument("--steps",type=int,default=8192)
    q.add_argument("--eval-interval",type=int,default=512); q.add_argument("--batch",type=int,default=512)
    q.add_argument("--lr",type=float,default=.003)
    for name in ("eval-shard","aer-shard"):
        q=sub.add_parser(name); q.add_argument("--data",required=True); q.add_argument("--selection",required=True)
        q.add_argument("--worker",type=int,required=True); q.add_argument("--workers",type=int,required=True)
        q.add_argument("--sample-contexts",type=int,required=True); q.add_argument("--shots",type=int,required=True)
        q.add_argument("--device",default="cuda:0"); q.add_argument("--batch",type=int,default=64)
        q.add_argument("--joint-batch",type=int,default=4)
        q.add_argument("--aer-method",choices=("statevector","matrix_product_state"),default="statevector")
        q.add_argument("--aer-memory-mb",type=int,default=2048)
    q=sub.add_parser("aggregate")
    q.add_argument("--data",required=True); q.add_argument("--selection",required=True)
    q.add_argument("--gpu-roots",nargs="+",required=True); q.add_argument("--aer-roots",nargs="+",required=True)
    for name in ("gpu-contexts","gpu-shots","aer-contexts","aer-shots"): q.add_argument("--"+name,type=int,required=True)
    for q in sub.choices.values():
        q.add_argument("--output-dir",required=True); q.add_argument("--threads",type=int,default=4); q.add_argument("--seed",type=int,default=20261209)
    a=p.parse_args()
    if a.threads<1: p.error("Positive thread count")
    if a.action in ("eval-shard","aer-shard") and (not 0<=a.worker<a.workers or min(a.shots,a.sample_contexts,a.batch,a.joint_batch,a.aer_memory_mb)<1):
        p.error("Invalid evaluation shard configuration")
    torch.set_num_threads(a.threads)
    if a.action=="reuse": reuse(a)
    elif a.action=="prepare": prepare(a)
    elif a.action=="train": train(a)
    elif a.action=="eval-shard": eval_shard(a)
    elif a.action=="aer-shard": aer_shard(a)
    else: return aggregate(a)
    return 0
if __name__=="__main__": raise SystemExit(main())
