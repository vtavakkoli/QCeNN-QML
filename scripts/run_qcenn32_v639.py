#!/usr/bin/env python
"""V6.3.9 long-context training, memory probes, streaming and independent circuits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import numpy as np
import torch
from qcenn_qml.qcoherent_stream_v639 import Config,StreamModel,audit,save,restore,segment,project_output,build_prior,disjoint_prior_windows
from run_qcenn32_v633 import dump,read,sha,fresh,tensor,ngrams,metric
VERSION="qcenn32-v6.3.9-streaming"
def prepare(a):
    out=fresh(a.output_dir); data={}; meta={}
    width=a.context+a.targets
    for split,count in (("train",a.train_examples),("validation",a.val_examples),("test",a.test_examples)):
        rng=np.random.default_rng(a.seed+len(split))
        if a.synthetic:
            stream=rng.integers(1<<a.bits,size=(width*count+width,),dtype=np.uint8)
            info={"synthetic":True}
        else:
            if a.bits!=8: raise ValueError("Real bytes require 8 bits")
            from qcenn_qml.qwen35_fast_eval import dataset_files,read_rows,WIKITEXT_REVISION
            paths,info=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/"+split+"-",".parquet",WIKITEXT_REVISION)
            raw="\n".join(r["text"] for r in read_rows(paths)).encode("utf-8")
            stream=np.frombuffer(raw,dtype=np.uint8)
        # Disjoint target spans. Long prefixes can overlap within a split.
        anchors=np.arange(a.context,len(stream)-a.targets+1,a.targets,dtype=np.int64)
        if len(anchors)<count: raise RuntimeError("Insufficient disjoint targets: "+split)
        ids=rng.choice(anchors,count,replace=False)
        data[split]=np.stack([stream[i-a.context:i+a.targets] for i in ids])
        data[split+"_anchors"]=ids
        meta[split]={**info,"examples":count,"available_anchors":len(anchors),"stream_sha256":hashlib.sha256(stream.tobytes()).hexdigest()}
        print("PREPARE",split,count,flush=True)
        if split=="train":
            prior_windows,prior_positions=disjoint_prior_windows(stream,ids,a.targets,a.prior_examples,a.seed+639)
            keys,logits=build_prior(prior_windows,1,a.bits)
            np.savez(out/"prior.npz",keys=keys,logits=logits)
            np.save(out/"prior-positions.npy",prior_positions)
            print("PRIOR_ROWS",len(keys),"DISJOINT_TARGETS",len(prior_positions),flush=True)
    np.savez(out/"data.npz",**data)
    dump(out/"manifest.json",{"version":VERSION,"data_sha256":sha(out/"data.npz"),"prior_sha256":sha(out/"prior.npz"),"prior_scope":"train positions disjoint from all residual-training target spans; fixed backoff 8/8/8","prior_target_count":len(prior_positions),"prior_positions_sha256":sha(out/"prior-positions.npy"),"bits":a.bits,"context":a.context,
         "targets":a.targets,"synthetic":a.synthetic,"seed":a.seed,"dataset":meta,
         "windows":"official splits concatenated independently with newline; disjoint target spans, overlapping prefixes",
         "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})
def load(p):
    p=Path(p); meta=read(p/"manifest.json")
    if meta["version"]!=VERSION or sha(p/"data.npz")!=meta["data_sha256"]: raise RuntimeError("Data hash")
    if sha(p/"prior.npz")!=meta["prior_sha256"] or sha(p/"prior-positions.npy")!=meta["prior_positions_sha256"]: raise RuntimeError("Prior hash")
    with np.load(p/"data.npz",allow_pickle=False) as f: data={k:f[k] for k in f.files}
    positions=np.load(p/"prior-positions.npy",allow_pickle=False)
    train_targets=data["train_anchors"][:,None]+np.arange(meta["targets"])
    if len(positions)!=meta["prior_target_count"] or len(np.unique(positions))!=len(positions) or np.intersect1d(positions,train_targets).size: raise RuntimeError("Prior target overlap")
    meta["_prior_path"]=str((p/"prior.npz").resolve())
    return meta,data

_prior_cache={}
def bind(m,meta):
    key=meta["_prior_path"]
    if key not in _prior_cache:
        with np.load(key,allow_pickle=False) as f: _prior_cache[key]=(f["keys"],f["logits"])
    m.bind_prior(*_prior_cache[key]); return m
def split(w,meta,n):
    t=meta["targets"]; return w[:,-t-n:-t],w[:,-t:]
@torch.no_grad()
def score(m,z,meta,n,batch,device,full=False,reverse=False):
    losses=[]; pred=[]
    for start in range(0,len(z),batch):
        w=tensor(z[start:start+batch],device); x,y=split(w,meta,n)
        if reverse and x.shape[1]>8:
            x=torch.cat((x[:,:-8].flip(1),x[:,-8:]),1)
        p=m(x,y,all_probs=full)
        if full:
            if torch.max(abs(p.sum(-1)-1))>2e-4: raise RuntimeError("Non-normalized predictions")
            pred.append(p.argmax(-1).cpu().numpy()); p=p.gather(-1,y[...,None])
        losses.append(-p.squeeze(-1).clamp_min(1e-30).log().cpu().numpy())
    return np.concatenate(losses),np.concatenate(pred) if pred else None
def train(a):
    out=fresh(a.output_dir); meta,data=load(a.data)
    if a.context>meta["context"]: raise ValueError("Context beyond dataset")
    cfg=Config(meta["bits"],a.memory,a.context,a.tree_depth,a.kind,not a.no_entangle)
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    m=bind(StreamModel(cfg).to(a.device),meta); z=tensor(data["train"],a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.steps,eta_min=a.lr*.1)
    report={"version":VERSION,"status":"RUNNING","config":vars(cfg),"data_sha256":meta["data_sha256"],
            "parameters":sum(p.numel() for p in m.parameters()),"seed":a.seed,"lr":a.lr,"steps":a.steps,"batch":a.batch,
            "history":[],"best":None,"prior_sha256":meta["prior_sha256"],"validation_context":min(32,meta["context"]),"residual_reg":a.residual_reg}
    tick=time.perf_counter()
    def validate(step):
        # Common validation context for every trial, independent of training context.
        l,_=score(m,data["validation"],meta,report["validation_context"],a.batch,a.device)
        r=metric(l,None,None); r["step"]=step; report["history"].append(r)
        improved=report["best"] is None or r["nll"]<report["best"]["nll"]-1e-5
        if improved:
            report["best"]=r; save(out/"angles.npz",m); report["angles_sha256"]=sha(out/"angles.npz")
        dump(out/"report.json",report); print("VALIDATION",step,r["nll"],flush=True)
        return improved
    try:
        validate(0); stale=0
        for i in range(1,a.steps+1):
            w=z[tensor(rng.integers(len(z),size=a.batch),a.device)]; x,y=split(w,meta,cfg.context)
            p=m(x,y); loss=-p.clamp_min(1e-30).log().mean()+a.residual_reg*(m.tree.square().mean()+m.recent.square().mean()+m.head_memory.square().mean())
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),2.)): raise RuntimeError("Nonfinite gradient")
            opt.step(); sched.step()
            if i==1 or i%min(a.eval_interval,32)==0: print("TRAIN",i,a.steps,"loss",float(loss.detach()),flush=True)
            if i%a.eval_interval==0 or i==a.steps:
                stale=0 if validate(i) else stale+1
                if i>=256 and stale>=a.patience:
                    print("EARLY_STOP",i,flush=True); break
        report["steps_completed"]=i
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick; dump(out/"report.json",report)
        print("STATUS",report["status"],flush=True)
def get_model(root,meta,device,digest=None):
    root=Path(root); r=read(root/"report.json"); h=sha(root/"angles.npz")
    if r["version"]!=VERSION or r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or r["prior_sha256"]!=meta["prior_sha256"] or h!=r["angles_sha256"] or (digest is not None and h!=digest):
        raise RuntimeError("Invalid frozen model")
    return bind(restore(root/"angles.npz",Config(**r["config"]),device),meta),r
def select(a):
    out=fresh(a.output_dir); meta,_=load(a.data); roots=[Path(p).resolve() for p in a.trials]
    rows={p.name:read(p/"report.json") for p in roots}; groups={}
    if len(rows)!=len(roots): raise RuntimeError("Duplicate trial")
    for p in roots:
        r=rows[p.name]; cfg=r["config"]
        if r["status"]!="COMPLETE" or r["version"]!=VERSION or r["data_sha256"]!=meta["data_sha256"] or r["prior_sha256"]!=meta["prior_sha256"] or sha(p/"angles.npz")!=r["angles_sha256"]:
            raise RuntimeError("Incomplete trial")
        groups.setdefault((cfg["kind"],cfg["memory"],cfg["context"],cfg["entangle"]),[]).append(p)
    def mean(g): return float(np.mean([rows[p.name]["best"]["nll"] for p in g]))
    def best(g): return min(g,key=lambda p:(rows[p.name]["best"]["nll"],p.name))
    qs=[k for k in groups if k[0]=="quantum" and k[3]]
    if not qs: raise RuntimeError("No primary quantum models")
    for k in qs:
        ck=("classical",*k[1:])
        if ck not in groups or sorted(rows[p.name]["seed"] for p in groups[k])!=sorted(rows[p.name]["seed"] for p in groups[ck]): raise RuntimeError("Unmatched seed groups")
    qkey=min(qs,key=lambda k:(mean(groups[k]),k)); ck=("classical",*qkey[1:])
    winner=best(groups[qkey]); classical=best(groups[ck])
    if rows[winner.name]["parameters"]!=rows[classical.name]["parameters"]: raise RuntimeError("Parameter match")
    models={"quantum":str(winner),"classical":str(classical)}
    for k,g in groups.items():
        name=f"{k[0]}_m{k[1]}_ctx{k[2]}_ent{int(k[3])}"
        models[name]=str(best(g))
        for i,p in enumerate(sorted(g)):
            models[name+"_seed"+str(i)]=str(p)
    # Evaluation worker deduplicates identical checkpoints.
    sel={"selected":winner.name,"models":models,"hashes":{k:rows[Path(v).name]["angles_sha256"] for k,v in models.items()},
         "data_sha256":meta["data_sha256"],"prior_sha256":meta["prior_sha256"],"trials":rows,"selection":"minimum group-mean validation NLL; matched classical width/context/seeds"}
    dump(out/"selection.json",sel); print("SELECTED",winner.name,flush=True)
def flat_ngram(z,meta):
    # Every training/evaluation target byte receives its actual preceding two bytes.
    n=meta["targets"]
    return np.stack([z[:,j:j+4] for j in range(z.shape[1]-n-2,z.shape[1]-2,2)],1).reshape(-1,4) if n%2==0 else None
def eval_shard(a):
    out=fresh(a.output_dir); meta,data=load(a.data); sel=read(a.selection)
    if sel["data_sha256"]!=meta["data_sha256"] or sel["prior_sha256"]!=meta["prior_sha256"]: raise RuntimeError("Selection/data mismatch")
    ids=np.arange(a.worker,len(data["test"]),a.workers)
    z=data["test"][ids]; gold=z[:,-meta["targets"]:]
    arrays={"indices":ids,"gold":gold}; cache={}
    for name,path in sel["models"].items():
        if path not in cache:
            m,r=get_model(path,meta,a.device,sel["hashes"][name])
            cache[path]=score(m,z,meta,min(32,meta["context"]),min(a.batch,16),a.device,full=True)
        arrays[name+"_loss"],arrays[name+"_pred"]=cache[path]
    n=meta["targets"]
    # Exact same fixed prior without any trainable recurrence: essential control.
    pm,_=get_model(sel["models"]["quantum"],meta,a.device,sel["hashes"]["quantum"])
    with torch.no_grad():
        for name,order in (("prior_only",4),("prior_trigram",3)):
            pl=[]; pp=[]
            for start in range(0,len(z),128):
                w=tensor(z[start:start+128],a.device); t=w[:,-n:]; ls=[]; ps=[]
                for j in range(n):
                    k=w.shape[1]-n+j
                    p=pm.prior_probs(w[:,k-1],w[:,k-2],w[:,k-3],order)
                    ls.append(-p.gather(1,t[:,j,None]).clamp_min(1e-30).log()[:,0].cpu().numpy()); ps.append(p.argmax(1).cpu().numpy())
                pl.append(np.stack(ls,1)); pp.append(np.stack(ps,1))
            arrays[name+"_loss"]=np.concatenate(pl); arrays[name+"_pred"]=np.concatenate(pp)
        # Frozen-weight readout intervention. This isolates the incremental
        # memory coupling from the learned local residual and fixed prior.
        pm.head_memory.zero_()
        arrays["memory_disabled_loss"],arrays["memory_disabled_pred"]=score(pm,z,meta,min(32,meta["context"]),min(a.batch,16),a.device,full=True)
    del pm
    for name,(l,p) in ngrams(flat_ngram(data["train"],meta),flat_ngram(z,meta),1<<meta["bits"]).items():
        arrays[name+"_loss"]=l.reshape(len(z),n); arrays[name+"_pred"]=p.reshape(len(z),n)
    np.savez(out/"predictions.npz",**arrays)
    # Evaluate all supported prefix lengths, including extrapolation beyond training.
    m,r=get_model(sel["models"]["quantum"],meta,a.device,sel["hashes"]["quantum"])
    probes=[]; sample_ids=np.arange(a.worker,min(a.probe_contexts,len(data["test"])),a.workers)
    for i in sample_ids:
        w=tensor(data["test"][i:i+1],a.device); _,y=split(w,meta,2)
        rec={"index":int(i),"contexts":{}}
        short,_=split(w,meta,min(8,meta["context"]))
        with torch.no_grad(): ref=m.first(short)
        for length in sorted(set(min(v,meta["context"]) for v in (8,32,128,512,1024,4096,m.cfg.context))):
            x,_=split(w,meta,length)
            with torch.no_grad():
                p=m.first(x); prob=float(p[0,y[0,0]])
                rev=torch.cat((x[:,:-8].flip(1),x[:,-8:]),1) if length>8 else x
                q=m.first(rev); tv=float((p-q).abs().sum()/2)
            rec["contexts"][str(length)]={"first_nll":-math.log(max(prob,1e-30)),"tv_vs_8byte":float((p-ref).abs().sum()/2),"prefix_order_tv":tv}
        probes.append(rec)
    dump(out/"probes.json",probes)
    # Long generation on independent contexts, with persistent conditional state.
    generated=[]; ids2=np.arange(a.worker,min(a.generation_contexts,len(data["test"])),a.workers)
    for i in ids2:
        x=tensor(data["test"][i:i+1,:meta["context"]],a.device)
        t=time.perf_counter(); result=m.generate(x,a.generate_bytes,a.seed+int(i))
        if a.device.startswith("cuda"): torch.cuda.synchronize()
        values=result[0].cpu().tolist()
        generated.append({"index":int(i),"input_bytes":int(x.shape[1]),"output_bytes":values,
                          "seconds":time.perf_counter()-t,"strict_utf8_valid":valid_utf8(values) if meta["bits"]==8 else None})
        print("GENERATED",int(i),len(values),flush=True)
    dump(out/"generated.json",generated)
    dump(out/"report.json",{"status":"COMPLETE","data_sha256":meta["data_sha256"],"selection_sha256":sha(a.selection),
         "predictions_sha256":sha(out/"predictions.npz"),"probes_sha256":sha(out/"probes.json"),"generated_sha256":sha(out/"generated.json")})
    print("STATUS COMPLETE",out,flush=True)
def valid_utf8(v):
    try: bytes(v).decode("utf-8"); return True
    except UnicodeDecodeError: return False
def aer_shard(a):
    from qiskit_aer import AerSimulator
    from qiskit import qpy
    out=fresh(a.output_dir); meta,data=load(a.data); sel=read(a.selection)
    if sel["data_sha256"]!=meta["data_sha256"] or sel["prior_sha256"]!=meta["prior_sha256"]: raise RuntimeError("Selection provenance")
    m,_=get_model(sel["models"]["quantum"],meta,"cpu",sel["hashes"]["quantum"])
    ids=np.arange(a.worker,min(a.aer_contexts,len(data["test"])),a.workers)
    sim=AerSimulator(method="statevector",device="CPU",precision="double",max_parallel_threads=a.threads,
                     max_parallel_experiments=1,max_parallel_shots=1,max_memory_mb=256,fusion_enable=True,
                     statevector_parallel_threshold=14)
    rows=[]; h,k,V=m.cfg.memory,m.cfg.bits,m.cfg.vocab
    def sampled(i,x,mode):
        qc=m.circuit(x,1,"strict",max_gates=a.max_gates); resources=audit(qc,m.cfg,1,"strict")
        if qc.num_qubits>16: raise RuntimeError("Width")
        print("AER_START",int(i),mode,"qubits",qc.num_qubits,"gates",qc.size(),flush=True)
        if not (out/(mode+".qpy")).exists():
            with (out/(mode+".qpy")).open("wb") as f: qpy.dump(qc,f)
        t=time.perf_counter(); result=sim.run(qc,shots=a.shots,seed_simulator=a.seed+int(i)).result()
        if not result.success: raise RuntimeError(str(result.status))
        counts=result.get_counts(); raw=np.zeros(V,dtype=np.int64)
        for key,n in counts.items(): raw[int(key.replace(" ",""),2)]+=n
        if raw.sum()!=a.shots: raise RuntimeError("Shot accounting")
        with torch.no_grad(): p=m.first(tensor([x],"cpu"))[0].numpy()
        md=result.results[0].metadata
        return dict(index=int(i),mode=mode,prefix_bytes=len(x),steps=1,shots=a.shots,resources=resources,
                    counts=counts,seconds=time.perf_counter()-t,first_marginal_tv=float(abs(raw/a.shots-p).sum()/2),
                    measure_sampling=bool(md.get("measure_sampling",False)))
    def conditional_path(i,x):
        # Independent Aer amplitudes at every segment; NumPy draws and
        # projections implement the instrument. No Torch state is injected.
        t=time.perf_counter(); rng=np.random.default_rng(a.seed+int(i)+100000)
        memory=None; recent=list(x); codes=[]; distributions=[]; resources=[]
        for j in range(a.aer_bytes):
            pos=None if j==0 else len(x)+j-1
            q,gate,r=segment(m,recent if j==0 else recent[-3:],memory,pos,a.max_gates)
            print("PATH_START",int(i),j,"qubits",q.num_qubits,"gates",gate.size(),flush=True)
            result=sim.run(q,shots=1,seed_simulator=a.seed+int(i)+j).result()
            if not result.success: raise RuntimeError(str(result.status))
            state=np.asarray(result.data(0)["statevector"])
            p=np.sum(abs(state.reshape(V,1<<h))**2,axis=1)
            if not np.isfinite(p).all() or abs(p.sum()-1)>1e-8: raise RuntimeError("Invalid distribution")
            code=int(rng.choice(V,p=p/p.sum()))
            p,memory=project_output(state,h,k,code)
            distributions.append(p); codes.append(code); recent.append(code); resources.append(r)
        with torch.no_grad():
            ref=m(tensor([x],"cpu"),tensor([codes],"cpu"),all_probs=True)[0].numpy()
        probs=np.asarray(distributions); tv=abs(probs-ref).sum(1)/2
        ix=np.arange(len(codes)); path_nll=float(-np.log(np.maximum(probs[ix,codes],1e-30)).mean())
        return dict(index=int(i),mode="conditional",prefix_bytes=len(x),steps=len(codes),shots=0,
                    resources=resources[0],segment_resources=resources,output_bytes=codes,
                    conditional_tv=tv.tolist(),max_conditional_tv=float(tv.max()),
                    mean_conditional_tv=float(tv.mean()),path_nll=path_nll,
                    reference_path_nll=float(-np.log(np.maximum(ref[ix,codes],1e-30)).mean()),
                    seconds=time.perf_counter()-t,engine="Aer statevector segments with simulator-only conditional state injection and NumPy output draws")
    for i in ids:
        full=data["test"][i,:meta["context"]].tolist(); short=full[-min(a.aer_prefix,len(full)):]
        for mode,x in (("short",short),("long_prefix",full),("conditional",short)):
            row=conditional_path(i,x) if mode=="conditional" else sampled(i,x,mode)
            rows.append(row); dump(out/"measurements.partial.json",rows)
            print("AER_COMPLETE",int(i),mode,row["seconds"],flush=True)
    dump(out/"measurements.json",rows)
    dump(out/"report.json",{"status":"COMPLETE","data_sha256":meta["data_sha256"],"selection_sha256":sha(a.selection),
                            "measurements_sha256":sha(out/"measurements.json")})
def aggregate(a):
    out=fresh(a.output_dir); meta,data=load(a.data); sel=read(a.selection); h=sha(a.selection)
    files=[]; probes=[]; gen=[]; aer=[]
    for p in map(Path,a.gpu_roots):
        r=read(p/"report.json")
        if r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or r["selection_sha256"]!=h: raise RuntimeError("GPU shard provenance")
        for f in ("predictions.npz","probes.json","generated.json"):
            if sha(p/f)!=r[f.split(".")[0]+"_sha256"]: raise RuntimeError("Shard hash")
        with np.load(p/"predictions.npz",allow_pickle=False) as f: files.append({k:f[k] for k in f.files})
        probes.extend(read(p/"probes.json")); gen.extend(read(p/"generated.json"))
    for p in map(Path,a.aer_roots):
        r=read(p/"report.json")
        if r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or r["selection_sha256"]!=h or sha(p/"measurements.json")!=r["measurements_sha256"]: raise RuntimeError("Aer provenance")
        aer.extend(read(p/"measurements.json"))
    ix=np.concatenate([f["indices"] for f in files]); order=np.argsort(ix)
    if not np.array_equal(ix[order],np.arange(len(data["test"]))): raise RuntimeError("Incomplete test")
    gold=np.concatenate([f["gold"] for f in files])[order]
    if not np.array_equal(gold,data["test"][:,-meta["targets"]:]): raise RuntimeError("Gold changed")
    for rows,n in ((probes,a.probe_contexts),(gen,a.generation_contexts)):
        if sorted(r["index"] for r in rows)!=list(range(min(n,len(gold)))): raise RuntimeError("Missing context")
    if sorted((r["index"],r["mode"]) for r in aer)!=[(i,m) for i in range(min(a.aer_contexts,len(gold))) for m in ("conditional","long_prefix","short")]:
        raise RuntimeError("Incomplete independent verification")
    for r in gen:
        if len(r["output_bytes"])!=a.generate_bytes or r["input_bytes"]!=meta["context"]: raise RuntimeError("Generation budget")
    result={name:metric(np.concatenate([f[name+"_loss"] for f in files])[order],
                        np.concatenate([f[name+"_pred"] for f in files])[order],gold) for name in list(sel["models"])+["unigram","bigram","trigram","prior_only","prior_trigram","memory_disabled"]}
    # Window-paired descriptive bootstrap, not a fresh confirmatory test.
    qloss=np.concatenate([f["quantum_loss"] for f in files])[order].mean(1)
    rng=np.random.default_rng(a.seed+639); boot=rng.integers(len(gold),size=(1000,len(gold)))
    paired={}
    for name in ("classical","trigram","prior_only","prior_trigram","memory_disabled"):
        delta=qloss-np.concatenate([f[name+"_loss"] for f in files])[order].mean(1)
        paired[name]={"delta_nll":float(delta.mean()),"window_bootstrap_95pct":np.quantile(delta[boot].mean(1),[.025,.975]).tolist()}
    probe={k:{m:float(np.mean([r["contexts"][k][m] for r in probes])) for m in probes[0]["contexts"][k]} for k in probes[0]["contexts"]}
    samples=[r["output_bytes"] for r in gen]
    modes=("short","long_prefix")
    tv={mode:float(np.mean([r["first_marginal_tv"] for r in aer if r["mode"]==mode])) for mode in modes}
    paths=[r for r in aer if r["mode"]=="conditional"]
    path_tv=max(r["max_conditional_tv"] for r in paths)
    actual=[r for r in aer if r["mode"] in modes]
    if any(r["shots"]!=a.aer_shots or sum(r["counts"].values())!=a.aer_shots for r in actual): raise RuntimeError("Independent shot coverage")
    if any(r["steps"]!=a.aer_bytes or len(r["conditional_tv"])!=a.aer_bytes for r in paths): raise RuntimeError("Path coverage")
    gates={f"beats_{name}":result["quantum"]["nll"]+.01<=result[name]["nll"] for name in ("unigram","bigram","trigram","classical")}
    gates["beats_prior_only"]=result["quantum"]["nll"]+.001<=result["prior_only"]["nll"]
    gates["beats_prior_trigram"]=result["quantum"]["nll"]+.001<=result["prior_trigram"]["nll"]
    gates["beats_memory_disabled"]=result["quantum"]["nll"]+.001<=result["memory_disabled"]["nll"]
    gates.update(stream_length=all(len(s)==a.generate_bytes for s in samples),prefix_length=all(r["input_bytes"]==meta["context"] for r in gen),
                 aer_first_marginal_agreement=all(v<=min(.65,math.sqrt((1<<meta["bits"])/a.aer_shots)) for v in tv.values()),
                 conditional_path_agreement=path_tv<=1e-4,
                 independent_full_prefix=all(r["prefix_bytes"]==meta["context"] for r in actual if r["mode"]=="long_prefix"),
                 circuit_budget=all(r["resources"]["logical_qubits"]<=16 and r["resources"]["memory_resets"]==0 for r in actual)
                    and all(s["logical_qubits"]<=16 and s["memory_resets"]==0 for r in paths for s in r["segment_resources"]),
                 real_eval_size=len(gold)*meta["targets"]>=100)
    quality=not meta["synthetic"] and all(gates.values())
    dump(out/"report.json",{"version":VERSION,"status":"SMOKE_COMPLETE" if meta["synthetic"] else ("QUALITY_PASS" if quality else "QUALITY_FAILED"),
          "quality_gates":gates,"quality_gate_passed":quality,"test":result,"memory_probes":probe,"paired_nll_differences":paired,"common_test_context":min(32,meta["context"]),"prior_target_count":meta["prior_target_count"],"prior_sha256":meta["prior_sha256"],
          "generation":{"contexts":len(gen),"input_bytes":meta["context"],"generated_bytes_per_context":a.generate_bytes,
                        "total_bytes":sum(map(len,samples)),"distinct_bytes":len({b for s in samples for b in s}),
                        "adjacent_repeat_rate":float(np.mean([x==y for s in samples for x,y in zip(s,s[1:])])) if a.generate_bytes>1 else None,
                        "strict_utf8_valid_fraction":float(np.mean([r["strict_utf8_valid"] for r in gen])) if meta["bits"]==8 else None,
                        "sum_context_seconds":sum(r["seconds"] for r in gen),"engine":"exact streaming quantum-instrument trajectories; not actual long Aer circuit shots"},
          "independent_aer":{"contexts":min(a.aer_contexts,len(gold)),"first_marginal_tv":tv,"shots":sum(r["shots"] for r in actual),
                             "all_terminal_sampling":all(r["measure_sampling"] for r in actual),
                             "representative":{mode:next(r for r in actual if r["mode"]==mode)["resources"] for mode in modes},
                             "scope":"Actual terminal measurement shots for first byte at short and full input lengths"},
          "conditional_segments":{"paths":len(paths),"bytes_per_path":a.aer_bytes,"max_conditional_tv":path_tv,
                                  "mean_conditional_tv":float(np.mean([r["mean_conditional_tv"] for r in paths])),
                                  "scope":"Independent Aer statevector segments, conditional memory projection and simulator-only state injection; not a single coherent circuit, not hardware execution, not actual multi-byte Aer shots"},
          "physical_qpu":False,"quantum_training":False,"data_sha256":meta["data_sha256"],"selection_sha256":h,
          "test_scope":"new anchors in previously studied official WikiText splits; development comparison, not untouched confirmatory holdout"})
    dump(out/"generated.json",gen); dump(out/"probes.json",probes); dump(out/"measurements.json",aer)
    print("STATUS",read(out/"report.json")["status"],flush=True)
    return 0 if meta["synthetic"] or quality else 2
def infer(a):
    out=fresh(a.output_dir); root=Path(a.run); meta,_=load(root/"data"); sel=read(root/"selection"/"selection.json")
    m,r=get_model(sel["models"]["quantum"],meta,a.device,sel["hashes"]["quantum"])
    x=list(a.prompt.encode("utf-8"))
    if meta["bits"]!=8 or not 3<=len(x)<=4096: raise ValueError("Prompt must contain 3..4096 UTF-8 bytes")
    if a.engine=="trajectory":
        if a.mode!="stream": raise ValueError("Trajectory is streaming only; use Aer for strict mode")
        y=m.generate(tensor([x],a.device),a.generate_bytes,a.seed)[0].cpu().tolist()
        report={"mode":"stream","engine":"exact instrument trajectory","input_bytes":len(x),"output_bytes":y,
                "decoded_text":bytes(y).decode("utf-8",errors="replace"),"logical_qubits_per_segment":m.cfg.memory+m.cfg.bits,"physical_qpu":False}
    else:
        from qiskit_aer import AerSimulator
        from qiskit import qpy
        m=m.to("cpu"); qc=m.circuit(x,a.generate_bytes,a.mode,max_gates=a.max_gates)
        resources=audit(qc,m.cfg,a.generate_bytes,a.mode)
        with (out/"circuit.qpy").open("wb") as f: qpy.dump(qc,f)
        res=AerSimulator(method="statevector",device="CPU",precision="double",max_parallel_threads=a.threads,max_parallel_shots=1,max_memory_mb=256).run(qc,shots=a.shots,seed_simulator=a.seed).result()
        if not res.success: raise RuntimeError(str(res.status))
        counts=res.get_counts(); rows=[]
        for key,n in sorted(counts.items(),key=lambda z:-z[1]):
            v=int(key.replace(" ",""),2); y=[(v>>(8*j))&255 for j in range(a.generate_bytes)]
            rows.append({"output_bytes":y,"decoded_text":bytes(y).decode("utf-8",errors="replace"),"count":n})
        if sum(counts.values())!=a.shots: raise RuntimeError("Shot accounting")
        report={"mode":a.mode,"engine":"Aer statevector terminal measurement","input_bytes":len(x),"resources":resources,"outputs":rows,"physical_qpu":False}
    dump(out/"report.json",report); print(json.dumps(report,ensure_ascii=False),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--context",type=int,default=4096); q.add_argument("--targets",type=int,default=16); q.add_argument("--bits",type=int,default=8)
    q.add_argument("--train-examples",type=int,default=16384); q.add_argument("--val-examples",type=int,default=512); q.add_argument("--test-examples",type=int,default=1024)
    q.add_argument("--synthetic",action="store_true"); q.add_argument("--prior-examples",type=int,default=524288)
    q=sub.add_parser("train")
    q.add_argument("--data",required=True); q.add_argument("--context",type=int,default=128); q.add_argument("--memory",type=int,default=8)
    q.add_argument("--kind",choices=("quantum","classical"),default="quantum"); q.add_argument("--no-entangle",action="store_true")
    q.add_argument("--tree-depth",type=int,default=2); q.add_argument("--steps",type=int,default=1024); q.add_argument("--batch",type=int,default=128)
    q.add_argument("--eval-interval",type=int,default=128); q.add_argument("--patience",type=int,default=2); q.add_argument("--residual-reg",type=float,default=.02); q.add_argument("--lr",type=float,default=.004); q.add_argument("--device",default="cuda:0")
    q=sub.add_parser("select"); q.add_argument("--data",required=True); q.add_argument("--trials",nargs="+",required=True)
    for name in ("eval-shard","aer-shard"):
        q=sub.add_parser(name); q.add_argument("--data",required=True); q.add_argument("--selection",required=True)
        q.add_argument("--worker",type=int,required=True); q.add_argument("--workers",type=int,required=True)
        q.add_argument("--device",default="cpu"); q.add_argument("--batch",type=int,default=16)
        q.add_argument("--probe-contexts",type=int,default=32); q.add_argument("--generation-contexts",type=int,default=16)
        q.add_argument("--generate-bytes",type=int,default=512); q.add_argument("--aer-contexts",type=int,default=320)
        q.add_argument("--aer-prefix",type=int,default=32); q.add_argument("--aer-bytes",type=int,default=4); q.add_argument("--shots",type=int,default=16384)
        q.add_argument("--max-gates",type=int,default=4000000)
    q=sub.add_parser("aggregate"); q.add_argument("--data",required=True); q.add_argument("--selection",required=True)
    q.add_argument("--gpu-roots",nargs="+",required=True); q.add_argument("--aer-roots",nargs="+",required=True)
    q.add_argument("--probe-contexts",type=int,default=32); q.add_argument("--generation-contexts",type=int,default=16)
    q.add_argument("--generate-bytes",type=int,default=512); q.add_argument("--aer-contexts",type=int,default=320); q.add_argument("--aer-shots",type=int,default=16384); q.add_argument("--aer-bytes",type=int,default=4)
    q=sub.add_parser("infer"); q.add_argument("--run",required=True); q.add_argument("--prompt",required=True)
    q.add_argument("--device",default="cpu"); q.add_argument("--generate-bytes",type=int,default=512)
    q.add_argument("--mode",choices=("strict","stream"),default="stream"); q.add_argument("--engine",choices=("trajectory","aer"),default="trajectory")
    q.add_argument("--shots",type=int,default=8); q.add_argument("--max-gates",type=int,default=4000000)
    for q in sub.choices.values():
        q.add_argument("--output-dir",required=True); q.add_argument("--threads",type=int,default=4); q.add_argument("--seed",type=int,default=20261209)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    if a.action=="train" and (min(a.steps,a.batch,a.eval_interval,a.patience)<1 or a.residual_reg<0): p.error("Invalid training budget")
    if a.action=="prepare" and (not 3<=a.context<=4096 or a.targets<2 or a.targets%2 or a.prior_examples<1): p.error("Even target count >=2 and context 2..4096 required")
    if a.action in ("eval-shard","aer-shard") and not 0<=a.worker<a.workers: p.error("Invalid shard")
    if a.action=="infer" and a.engine=="aer" and (a.mode!="strict" or a.generate_bytes!=1): p.error("Use trajectory for multi-byte inference; direct Aer inference is restricted to one byte")
    return {"prepare":prepare,"train":train,"select":select,"eval-shard":eval_shard,"aer-shard":aer_shard,"aggregate":aggregate,"infer":infer}[a.action](a) or 0
if __name__=="__main__": raise SystemExit(main())
