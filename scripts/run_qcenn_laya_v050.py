#!/usr/bin/env python
"""Offline Laya distillation; frozen decision students and terminal circuit verification."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from qcenn_qml.laya_v050 import VERSION,Config,DecisionModel,canonical,schema,encode,audit,save,restore

DATASET="LocalLLaMA/typed-decisions"
TEACHER="convaiinnovations/laya-typed-decisions"
WORKFLOWS=("agent_trace_observability","customer_service","invoice_processing","security_incidents")
SPLITS=("train","validation","test")
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
def dump(p,r):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+"\n"); t.replace(p)
def read(p): return json.loads(Path(p).read_text())
def fresh(p):
    p=Path(p); p.mkdir(parents=True,exist_ok=False); return p
def obj(x): return json.loads(x) if isinstance(x,str) else x
def probs(answer,q,labels):
    if q["type"]=="noul" and "noul" in answer:
        v=float(answer["noul"]); p=np.array([1-v,v],dtype=np.float64)
    else:
        raw=answer["probabilities"]
        if not isinstance(raw,dict): raise ValueError("Expected probability mapping")
        raw={str(k):v for k,v in raw.items()}
        if set(raw)!=set(labels): raise ValueError("Probability keys differ from schema")
        p=np.array([raw[k] for k in labels],dtype=np.float64)
    if not np.isfinite(p).all() or (p<0).any() or (p>1.00001).any() or abs(p.sum()-1)>.005:
        raise ValueError("Invalid probability distribution")
    return p/p.sum()

def synthetic_cases():
    # Pure CI fixtures: not Laya predictions and not the real benchmark.
    cases={s:[] for s in SPLITS}
    for split,n in zip(SPLITS,(24,8,8)):
        for i in range(n):
            q={"department":{"type":"choice","instructions":"Choose category","criteria":{"a":"first","b":"second","c":"third"}},
               "review":{"type":"noul","instructions":"Review required?"},
               "urgency":{"type":"score","instructions":"Urgency","criteria":["low","medium","high"]}}
            state={"ticket":f"{split}-{i}","category":i%3,"review":bool(i%2)}
            g={}
            for key,question in q.items():
                labels=schema(question); p=np.full(len(labels),.1/(len(labels)-1)); p[i%len(labels)]=.9
                g[key]={"label":labels[i%len(labels)],"probabilities":dict(zip(labels,p.tolist()))}
            cases[split].append({"id":f"{split}-{i}","workflow":"synthetic","state":state,"questions":q,"gold":g})
    return cases

def official_cases(revision,seed):
    from datasets import load_dataset
    cases={s:[] for s in SPLITS}
    for w in WORKFLOWS:
        rows={}
        for s in ("train","test"):
            ds=load_dataset(DATASET,w,split=s,revision=revision)
            if len(ds)!=(300 if s=="train" else 100): raise RuntimeError("Unexpected official split size: "+w+" "+s)
            rows[s]=[{"id":r["id"],"workflow":w,"state":obj(r["state"]),"questions":obj(r["questions"]),"gold":obj(r["gold"])} for r in ds]
        idx=np.random.default_rng(seed+WORKFLOWS.index(w)).permutation(300); val=set(idx[:60])
        cases["train"].extend(r for i,r in enumerate(rows["train"]) if i not in val)
        cases["validation"].extend(r for i,r in enumerate(rows["train"]) if i in val)
        cases["test"].extend(rows["test"])
    return cases

def collect_teacher(cases,agent,batch):
    result={}; tick=time.perf_counter()
    for split,rows in cases.items():
        groups=defaultdict(list)
        for row in rows: groups[canonical(row["questions"])].append(row)
        for key,group in groups.items():
            q=json.loads(key)
            for start in range(0,len(group),batch):
                chunk=group[start:start+batch]
                answers=agent.predict_batch([r["state"] for r in chunk],q,batch_size=batch)
                if len(answers)!=len(chunk): raise RuntimeError("Incomplete teacher batch")
                for row,response in zip(chunk,answers,strict=True):
                    a=response["answers"]
                    if set(a)!=set(q): raise RuntimeError("Incomplete teacher answers")
                    result[row["id"]]={k:probs(a[k],q[k],schema(q[k])).tolist() for k in q}
                print("TEACHER",split,len(result),flush=True)
    return result,time.perf_counter()-tick

def prepare(a):
    out=fresh(a.output_dir); cfg=Config(features=a.features,blocks=a.blocks,output_bits=a.output_bits,max_bytes=a.max_bytes)
    teacher={}; teacher_meta=None; revision=None
    if a.synthetic:
        cases=synthetic_cases()
    else:
        from huggingface_hub import HfApi
        api=HfApi(); revision=api.dataset_info(DATASET,revision=a.dataset_revision).sha
        if not revision: raise RuntimeError("Cannot pin dataset revision")
        cases=official_cases(revision,a.seed)
    seen=set(); prior_states=set()
    for split,rows in cases.items():
        this_states=set()
        for row in rows:
            h=hashlib.sha256(canonical(row["state"]).encode()).hexdigest()
            if row["id"] in seen or h in prior_states: raise RuntimeError("Cross-split case or state leakage")
            seen.add(row["id"]); this_states.add(h)
        prior_states.update(this_states)
    # Validate coverage and feature budget before downloading/running teacher.
    arrays={}; records={}
    for split,rows in cases.items():
        b=[]; w=[]; counts=[]; g=[]; gold=[]; ids=[]; lens=[]; rec=[]
        for row in rows:
            if not a.synthetic and len(row["questions"])!=5: raise ValueError("Unexpected official decision count")
            if set(row["questions"])!=set(row["gold"]): raise ValueError("Question/gold mismatch")
            for key,q in sorted(row["questions"].items()):
                labels=schema(q); n=len(labels)
                if n>cfg.vocab: raise ValueError("Increase --output-bits; too many options")
                p=probs(row["gold"][key],q,labels)
                label=str(row["gold"][key]["label"]).lower() if q["type"]=="noul" else str(row["gold"][key]["label"])
                if label not in labels: raise ValueError("Unknown gold label "+label)
                x,y,l=encode(row["state"],q,cfg); pad=np.zeros(cfg.vocab,np.float32); pad[:n]=p
                b.append(x); w.append(y); counts.append(n); g.append(pad); gold.append(labels.index(label)); ids.append(row["id"]); lens.append(l)
                rec.append({"case":row["id"],"workflow":row["workflow"],"question":key,"type":q["type"],"labels":labels})
        prefix=split+"_"
        for k,v in (("blocks",b),("whole",w),("counts",counts),("gold",g),("labels",gold),("case",ids),("length",lens)):
            arrays[prefix+k]=np.asarray(v)
        records[split]=rec
        print("PREPARE",split,len(rows),len(rec),"max_bytes",max(lens),flush=True)
    if not a.synthetic and not a.gold_only:
        # Use the exact independent checkpoint snapshot, avoiding SDK alias
        # routing. Pin revision and report installed SDK version.
        os.environ.setdefault("USE_TF","0")
        import laya
        from huggingface_hub import snapshot_download
        rev=api.model_info(a.teacher,revision=a.teacher_revision).sha
        if not rev: raise RuntimeError("Cannot pin teacher revision")
        path=snapshot_download(a.teacher,revision=rev,allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
        agent=laya.load(str(Path(path).resolve()),device=a.device)
        teacher,seconds=collect_teacher(cases,agent,a.teacher_batch)
        teacher_meta={"repo":a.teacher,"revision":rev,"sdk_version":importlib.metadata.version("laya"),
                      "device_requested":a.device,"seconds":seconds,"cases":len(teacher),
                      "weights":{str(p.relative_to(path)):sha(p) for p in Path(path).rglob("*.safetensors")}}
        if not teacher_meta["weights"]: raise RuntimeError("Missing teacher weights")
    for split,rec in records.items():
        t=np.zeros_like(arrays[split+"_gold"])
        if teacher_meta:
            for i,r in enumerate(rec): t[i,:len(r["labels"])]=teacher[r["case"]][r["question"]]
        arrays[split+"_teacher"]=t
    np.savez(out/"data.npz",**arrays); dump(out/"records.json",records)
    dump(out/"manifest.json",{"version":VERSION,"synthetic":a.synthetic,"dataset":None if a.synthetic else DATASET,
         "dataset_revision":revision,"teacher":teacher_meta,"data_sha256":sha(out/"data.npz"),"records_sha256":sha(out/"records.json"),
         "encoding":vars(cfg),"seed":a.seed,"splits":{s:{"cases":len(cases[s]),"decisions":len(records[s])} for s in SPLITS},
         "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "input_fields":["state","question"],"excluded_fields":["gold","factors","label_agreement"],
         "gold_semantics":"soft model-generated benchmark targets; not independent ground truth"})
def load(root):
    root=Path(root); m=read(root/"manifest.json")
    if m["version"]!=VERSION or m["data_sha256"]!=sha(root/"data.npz") or m["records_sha256"]!=sha(root/"records.json"): raise RuntimeError("Data provenance")
    with np.load(root/"data.npz",allow_pickle=False) as f: z={k:f[k] for k in f.files}
    return m,z,read(root/"records.json")
def tensor(z,device,dtype=torch.float32): return torch.as_tensor(z,device=device,dtype=dtype)
def batch(z,split,idx,device):
    p=split+"_"; return tensor(z[p+"blocks"][idx],device),tensor(z[p+"whole"][idx],device),tensor(z[p+"counts"][idx],device,torch.long)
def metrics(p,g,y):
    p=np.asarray(p,dtype=np.float64); g=np.asarray(g,dtype=np.float64)
    if not len(p) or not np.isfinite(p).all() or (p< -1e-7).any() or np.max(abs(p.sum(-1)-1))>2e-4: raise RuntimeError("Invalid predictions")
    log=np.log(np.maximum(p,1e-30)); ix=np.arange(len(y)); pred=p.argmax(1); conf=p[ix,pred]; correct=(pred==y)
    kl=(g*(np.log(np.maximum(g,1e-30))-log)).sum(1)
    brier=((p-g)**2).sum(1)
    ece=0.; soft_ece=0.
    for j in range(10):
        ids=np.minimum((conf*10).astype(int),9)==j
        if ids.any():
            ece+=ids.mean()*abs(conf[ids].mean()-correct[ids].mean())
            soft_ece+=ids.mean()*abs(conf[ids].mean()-g[ix,pred][ids].mean())
    return {"decisions":len(y),"accuracy":float(correct.mean()),"hard_nll":float(-log[ix,y].mean()),
            "soft_cross_entropy":float(-(g*log).sum(1).mean()),"kl_from_gold":float(kl.mean()),
            "brier_sum":float(brier.mean()),"ece_10":float(ece),"soft_ece_10":float(soft_ece),
            "soft_accuracy":float(g[ix,pred].mean())}
@torch.no_grad()
def predict(m,z,split,indices,device,bsize):
    out=[]
    for i in range(0,len(indices),bsize): out.append(m(*batch(z,split,indices[i:i+bsize],device)).cpu().numpy())
    return np.concatenate(out)
def train(a):
    out=fresh(a.output_dir); meta,z,_=load(a.data)
    if not 0<=a.teacher_weight<=1 or a.teacher_weight and not meta["teacher"]: raise RuntimeError("Teacher unavailable; use --teacher-weight 0 explicitly")
    cfg=replace(Config(**meta["encoding"]),memory=a.memory,kind=a.kind,entangle=not a.no_entangle)
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); m=DecisionModel(cfg).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.steps,eta_min=.1*a.lr)
    vi=np.arange(len(z["validation_labels"])); report={"version":VERSION,"status":"RUNNING","data_sha256":meta["data_sha256"],
         "config":vars(cfg),"parameters":sum(p.numel() for p in m.parameters()),"seed":a.seed,"teacher_weight":a.teacher_weight,
         "lr":a.lr,"steps":a.steps,"batch":a.batch,"microbatch":a.microbatch,"history":[],"best":None}
    tick=time.perf_counter()
    def validate(step):
        p=predict(m,z,"validation",vi,a.device,min(a.batch,a.microbatch))
        r=metrics(p,z["validation_gold"],z["validation_labels"]); r["step"]=step; report["history"].append(r)
        if report["best"] is None or r["kl_from_gold"]<report["best"]["kl_from_gold"]:
            report["best"]=r; save(out/"angles.npz",m); report["angles_sha256"]=sha(out/"angles.npz")
        dump(out/"report.json",report); print("VALIDATION",step,r["kl_from_gold"],r["accuracy"],flush=True)
    try:
        validate(0)
        for i in range(1,a.steps+1):
            ix=rng.integers(len(z["train_labels"]),size=a.batch)
            # Accumulate gradients over bounded microbatches; identical effective batch.
            opt.zero_grad(set_to_none=True); step_loss=0.
            for start in range(0,len(ix),a.microbatch):
                part=ix[start:start+a.microbatch]
                p=m(*batch(z,"train",part,a.device))
                gold=tensor(z["train_gold"][part],a.device)
                target=(1-a.teacher_weight)*gold+a.teacher_weight*tensor(z["train_teacher"][part],a.device)
                loss=(-(target*p.clamp_min(1e-30).log()).sum(1).mean()+.1*(p-gold).square().sum(1).mean())*(len(part)/len(ix))
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
                loss.backward(); step_loss+=float(loss.detach())
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),2.)): raise RuntimeError("Nonfinite gradients")
            opt.step(); sched.step()
            if i==1 or i%min(a.eval_interval,32)==0: print("TRAIN",i,a.steps,"loss",step_loss,flush=True)
            if i%a.eval_interval==0 or i==a.steps: validate(i)
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick; dump(out/"report.json",report); print("STATUS",report["status"],flush=True)
def get_model(root,meta,digest,device):
    root=Path(root); r=read(root/"report.json")
    if r["version"]!=VERSION or r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or r["angles_sha256"]!=digest or sha(root/"angles.npz")!=digest: raise RuntimeError("Checkpoint provenance")
    return restore(root/"angles.npz",Config(**r["config"]),device),r
def select(a):
    out=fresh(a.output_dir); meta,_,_=load(a.data); groups=defaultdict(list); rows={}
    for x in a.trials:
        p=Path(x).resolve(); r=read(p/"report.json")
        if p.name in rows or r["status"]!="COMPLETE" or r["data_sha256"]!=meta["data_sha256"] or sha(p/"angles.npz")!=r["angles_sha256"]: raise RuntimeError("Invalid trial")
        rows[p.name]=r; c=r["config"]; groups[(c["kind"],c["memory"],c["entangle"],r["teacher_weight"])].append(p)
    def score(g): return np.mean([rows[p.name]["best"]["kl_from_gold"] for p in g])
    def best(g): return min(g,key=lambda p:(rows[p.name]["best"]["kl_from_gold"],p.name))
    weight=a.teacher_weight
    keys=[k for k in groups if k[0]=="quantum" and k[2] and k[3]==weight]
    for k in keys:
        ck=("classical",*k[1:])
        if ck not in groups or sorted(rows[p.name]["seed"] for p in groups[k])!=sorted(rows[p.name]["seed"] for p in groups[ck]): raise RuntimeError("Unmatched seed groups")
    k=min(keys,key=lambda k:(score(groups[k]),k)); ck=("classical",*k[1:])
    q,c=best(groups[k]),best(groups[ck])
    if rows[q.name]["parameters"]!=rows[c.name]["parameters"]: raise RuntimeError("Parameter match")
    models={"quantum":str(q),"classical":str(c)}
    for gkey,g in groups.items():
        name=f"{gkey[0]}_m{gkey[1]}_ent{int(gkey[2])}_teacher{gkey[3]:g}"
        models[name]=str(best(g))
        for i,p in enumerate(sorted(g)): models[name+"_seed"+str(i)]=str(p)
    dump(out/"selection.json",{"version":VERSION,"data_sha256":meta["data_sha256"],"selected":q.name,"models":models,
         "hashes":{k:rows[Path(v).name]["angles_sha256"] for k,v in models.items()},
         "trials":rows,"selection":"minimum group mean validation KL, best seed within group; matched classical width and teacher weight"})
    print("SELECTED",q.name,flush=True)
def verify_selection(meta,s):
    if s["version"]!=VERSION or s["data_sha256"]!=meta["data_sha256"]: raise RuntimeError("Selection provenance")
def eval_shard(a):
    out=fresh(a.output_dir); meta,z,_=load(a.data); s=read(a.selection); verify_selection(meta,s)
    ix=np.arange(a.worker,len(z["test_labels"]),a.workers); arrays={"indices":ix}; cache={}
    for name,p in s["models"].items():
        if p not in cache:
            m,_=get_model(p,meta,s["hashes"][name],a.device)
            cache[p]=predict(m,z,"test",ix,a.device,a.batch)
        arrays[name]=cache[p]
    np.savez(out/"predictions.npz",**arrays)
    dump(out/"report.json",{"status":"COMPLETE","selection_sha256":sha(a.selection),"predictions_sha256":sha(out/"predictions.npz")})
def aer_shard(a):
    from qiskit_aer import AerSimulator
    from qiskit import qpy
    out=fresh(a.output_dir); meta,z,_=load(a.data); s=read(a.selection); verify_selection(meta,s)
    m,r=get_model(s["models"]["quantum"],meta,s["hashes"]["quantum"],"cpu")
    # Seeded stratified-independent random sample of decisions, identical indices across workers.
    n=min(a.aer_contexts,len(z["test_labels"])); ids=np.random.default_rng(a.seed).choice(len(z["test_labels"]),n,replace=False)
    sim=AerSimulator(method="statevector",max_parallel_threads=a.threads,max_parallel_experiments=1,max_parallel_shots=1,max_memory_mb=2048,device="CPU",fusion_enable=True)
    rows=[]
    for i in ids[a.worker::a.workers]:
        k=int(z["test_counts"][i]); qc=m.circuit(z["test_blocks"][i],z["test_whole"][i],k); resources=audit(qc,m.cfg)
        if not rows:
            with (out/"representative.qpy").open("wb") as f: qpy.dump(qc,f)
        print("AER_START",int(i),"qubits",qc.num_qubits,"gates",qc.size(),"shots",a.shots,flush=True)
        tick=time.perf_counter(); result=sim.run(qc,shots=a.shots,seed_simulator=a.seed+int(i)).result()
        if not result.success: raise RuntimeError(str(result.status))
        counts=result.get_counts(); raw=np.zeros(m.cfg.vocab,dtype=np.int64)
        for key,v in counts.items(): raw[int(key.replace(" ",""),2)]+=v
        if raw.sum()!=a.shots: raise RuntimeError("Shot accounting")
        with torch.no_grad(): p=m(*batch(z,"test",[i],"cpu"))[0].numpy()
        rows.append({"index":int(i),"counts":raw.tolist(),"shots":a.shots,"invalid_shots":int(raw[k:].sum()),
                     "tv":float(abs(raw/a.shots-p).sum()/2),"resources":resources,"seconds":time.perf_counter()-tick})
        dump(out/"measurements.partial.json",rows)
        print("AER COMPLETE",int(i),"seconds",rows[-1]["seconds"],"sampling",result.results[0].metadata.get("measure_sampling"),flush=True)
    dump(out/"measurements.json",rows); dump(out/"report.json",{"status":"COMPLETE","selection_sha256":sha(a.selection),"measurements_sha256":sha(out/"measurements.json")})
def prior_predictions(z,records):
    bank=defaultdict(list)
    for i,r in enumerate(records["train"]): bank[(r["workflow"],r["question"],tuple(r["labels"]))].append(z["train_gold"][i])
    out=[]
    for r in records["test"]:
        k=(r["workflow"],r["question"],tuple(r["labels"])); n=len(r["labels"])
        if k not in bank: p=np.pad(np.full(n,1/n),(0,z["test_gold"].shape[1]-n))
        else: p=np.mean(bank[k],axis=0)
        out.append(p)
    return np.asarray(out)
def aggregate(a):
    out=fresh(a.output_dir); meta,z,rec=load(a.data); s=read(a.selection); verify_selection(meta,s); h=sha(a.selection)
    shards=[]; aer=[]
    for p in map(Path,a.gpu_roots):
        r=read(p/"report.json")
        if r["status"]!="COMPLETE" or r["selection_sha256"]!=h or r["predictions_sha256"]!=sha(p/"predictions.npz"): raise RuntimeError("Prediction provenance")
        with np.load(p/"predictions.npz",allow_pickle=False) as f: shards.append({k:f[k] for k in f.files})
    ix=np.concatenate([f["indices"] for f in shards]); order=np.argsort(ix); y=z["test_labels"]; g=z["test_gold"]; n=len(y)
    if not np.array_equal(ix[order],np.arange(n)): raise RuntimeError("Test coverage")
    predictions={name:np.concatenate([f[name] for f in shards])[order] for name in s["models"]}
    counts=z["test_counts"]; mask=np.arange(g.shape[1])[None,:]<counts[:,None]
    predictions["uniform"]=mask/counts[:,None]; predictions["prior"]=prior_predictions(z,rec)
    if meta["teacher"]: predictions["laya_teacher"]=z["test_teacher"]
    for k,p in predictions.items():
        if (p[~mask]>1e-6).any(): raise RuntimeError("Invalid label probability: "+k)
    for p in map(Path,a.aer_roots):
        r=read(p/"report.json")
        if r["status"]!="COMPLETE" or r["selection_sha256"]!=h or r["measurements_sha256"]!=sha(p/"measurements.json"): raise RuntimeError("Measurement provenance")
        aer.extend(read(p/"measurements.json"))
    expected=np.random.default_rng(a.seed).choice(n,min(a.aer_contexts,n),replace=False)
    if sorted(r["index"] for r in aer)!=sorted(expected.tolist()): raise RuntimeError("Aer context coverage")
    for r in aer:
        i=r["index"]; raw=np.asarray(r["counts"])
        if raw.sum()!=a.shots or r["shots"]!=a.shots or raw[counts[i]:].sum()!=r["invalid_shots"]: raise RuntimeError("Counts mismatch")
        if abs(float(abs(raw/a.shots-predictions["quantum"][i]).sum()/2)-r["tv"])>1e-5: raise RuntimeError("Aer/GPU reference mismatch")
    result={k:metrics(p,g,y) for k,p in predictions.items()}
    for k,p in predictions.items():
        result[k]["by_workflow"]={}; result[k]["by_type"]={}
        for field in ("workflow","type"):
            for name in sorted({r[field] for r in rec["test"]}):
                ids=np.array([r[field]==name for r in rec["test"]]); m=metrics(p[ids],g[ids],y[ids])
                if field=="type" and name=="score":
                    levels=np.arange(g.shape[1]); m["expected_score_mae"]=float(abs(p[ids]@levels-g[ids]@levels).mean())
                result[k]["by_"+field][name]=m
        if meta["teacher"]:
            t=predictions["laya_teacher"]; result[k]["teacher_argmax_agreement"]=float((p.argmax(1)==t.argmax(1)).mean())
            result[k]["kl_from_laya_teacher"]=float((t*(np.log(np.maximum(t,1e-30))-np.log(np.maximum(p,1e-30)))).sum(1).mean())
    # Case-clustered bootstrap, preserving dependence between five decisions.
    case=z["test_case"]; unique,inv=np.unique(case,return_inverse=True)
    rng=np.random.default_rng(a.seed+1); boot=rng.integers(len(unique),size=(1000,len(unique)))
    pair={}
    for name in ("classical","prior","laya_teacher"):
        if name not in predictions: continue
        d=(g*(np.log(np.maximum(predictions[name],1e-30))-np.log(np.maximum(predictions["quantum"],1e-30)))).sum(1)
        sums=np.bincount(inv,weights=d); sizes=np.bincount(inv)
        dist=sums[boot].sum(1)/sizes[boot].sum(1)
        pair[name]={"delta_kl_quantum_minus_comparator":float(d.mean()),"case_bootstrap_95pct":np.quantile(dist,[.025,.975]).tolist()}
    tv=float(np.mean([r["tv"] for r in aer]))
    invalid=sum(r["invalid_shots"] for r in aer)
    ai=np.array([r["index"] for r in aer]); sampled=np.asarray([r["counts"] for r in aer],dtype=np.float64)/a.shots
    measured=metrics(sampled,g[ai],y[ai])
    # Explicitly label the independently sampled subset and exact scores on the same subset.
    measured["matched_exact"]=metrics(predictions["quantum"][ai],g[ai],y[ai])
    gates={"beats_prior_kl":result["quantum"]["kl_from_gold"]+.001<result["prior"]["kl_from_gold"],
           "beats_prior_accuracy":result["quantum"]["accuracy"]>result["prior"]["accuracy"],
           "beats_matched_classical_kl":result["quantum"]["kl_from_gold"]+.001<result["classical"]["kl_from_gold"],
           "aer_sampling_agreement":all(r["tv"]<=min(.5,math.sqrt(counts[r["index"]]/a.shots)) for r in aer),
           "valid_label_shots":invalid==0,"terminal_only":all(r["resources"]["intermediate_measurements"]==0 and r["resources"]["resets"]==0 and r["resources"]["logical_qubits"]<=32 for r in aer),
           "real_test_coverage":not meta["synthetic"] and n==2000}
    passed=all(gates.values())
    np.savez(out/"predictions.npz",**predictions)
    report={"version":VERSION,"status":"SMOKE_COMPLETE" if meta["synthetic"] else ("QUALITY_PASS" if passed else "QUALITY_FAILED"),
            "quality_gates":gates,"test":result,"paired_kl_differences":pair,"selection_sha256":h,"data_sha256":meta["data_sha256"],
            "selected":s["selected"],"teacher":meta["teacher"],"test_cases":len(unique),"test_decisions":n,
            "predictions_sha256":sha(out/"predictions.npz"),"physical_qpu":False,"quantum_training":False,
            "aer":{"contexts":len(aer),"shots":sum(r["shots"] for r in aer),"mean_tv":tv,"invalid_shots":invalid,
                   "representative_resources":aer[0]["resources"],"sampled_subset_metrics":measured},
            "scope":"specialist on four synthetic workflows; gold is teacher-derived; no general decision or quantum advantage claim"}
    dump(out/"report.json",report); dump(out/"measurements.json",aer)
    print("STATUS",report["status"],flush=True)
    return 0 if meta["synthetic"] or passed else 2
def infer(a):
    # Only the frozen quantum student and actual terminal measurements.
    from qiskit_aer import AerSimulator
    out=fresh(a.output_dir); root=Path(a.run); meta=read(root/"data/manifest.json"); s=read(root/"selection/selection.json")
    final=read(root/"final/report.json")
    if final["version"]!=VERSION or final["status"] not in ("QUALITY_PASS","QUALITY_FAILED") or final["selection_sha256"]!=sha(root/"selection/selection.json"): raise RuntimeError("Require completed real experiment")
    verify_selection(meta,s); m,r=get_model(s["models"]["quantum"],meta,s["hashes"]["quantum"],"cpu")
    request=read(a.request); answers={}
    for i,(name,q) in enumerate(request["questions"].items()):
        labels=schema(q); b,w,length=encode(request["state"],q,m.cfg)
        qc=m.circuit(b,w,len(labels)); resources=audit(qc,m.cfg)
        print("INFER_START",name,"qubits",qc.num_qubits,"gates",qc.size(),flush=True)
        sim=AerSimulator(method="statevector",max_parallel_threads=a.threads,max_memory_mb=2048,device="CPU",fusion_enable=True)
        result=sim.run(qc,shots=a.shots,seed_simulator=a.seed+i).result()
        if not result.success: raise RuntimeError(str(result.status))
        counts=result.get_counts(); raw=np.zeros(m.cfg.vocab,dtype=int)
        for key,v in counts.items(): raw[int(key.replace(" ",""),2)]+=v
        if raw.sum()!=a.shots: raise RuntimeError("Shot accounting")
        n=len(labels); valid=int(raw[:n].sum()); p=raw[:n]/a.shots; invalid=int(raw[n:].sum())
        # No renormalization or classical probability fallback for invalid outcomes.
        top=int(p.argmax()); tied=int((p==p[top]).sum())>1
        answer={"type":q["type"],"probabilities":dict(zip(labels,p.tolist())),"answer_confidence":float(p[top]),
                "prediction":None if invalid or tied or p[top]<a.min_confidence else labels[top],
                "invalid_shots":invalid,"shots":a.shots,"input_bytes":length,"resources":resources,"counts":counts}
        if q["type"]=="noul": answer["noul"]=float(p[1])
        if q["type"]=="score": answer["score"]=float(np.arange(n)@p) if invalid==0 else None
        if q["type"]=="choice": answer["choice"]=answer["prediction"]
        answers[name]=answer
    report={"version":VERSION,"engine":"Aer statevector terminal measurement","physical_qpu":False,"checkpoint_sha256":r["angles_sha256"],
            "answers":answers,"calibration":"raw sampled probabilities; confidence threshold is optional and not a validated deployment policy"}
    dump(out/"report.json",report); print(json.dumps(report,indent=2),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare"); q.add_argument("--synthetic",action="store_true"); q.add_argument("--gold-only",action="store_true")
    q.add_argument("--dataset-revision",default="main"); q.add_argument("--teacher",default=TEACHER); q.add_argument("--teacher-revision",default="main")
    q.add_argument("--teacher-batch",type=int,default=8); q.add_argument("--device",default="cuda:0"); q.add_argument("--features",type=int,default=256)
    q.add_argument("--blocks",type=int,default=8); q.add_argument("--output-bits",type=int,default=4); q.add_argument("--max-bytes",type=int,default=4096)
    q=sub.add_parser("train"); q.add_argument("--data",required=True); q.add_argument("--memory",type=int,default=8)
    q.add_argument("--kind",choices=("quantum","classical"),default="quantum"); q.add_argument("--no-entangle",action="store_true")
    q.add_argument("--teacher-weight",type=float,default=.5); q.add_argument("--steps",type=int,default=1024)
    q.add_argument("--batch",type=int,default=32); q.add_argument("--microbatch",type=int,default=8); q.add_argument("--lr",type=float,default=.003); q.add_argument("--eval-interval",type=int,default=128); q.add_argument("--device",default="cuda:0")
    q=sub.add_parser("select"); q.add_argument("--data",required=True); q.add_argument("--trials",nargs="+",required=True); q.add_argument("--teacher-weight",type=float,default=.5)
    for name in ("eval-shard","aer-shard"):
        q=sub.add_parser(name); q.add_argument("--data",required=True); q.add_argument("--selection",required=True)
        q.add_argument("--worker",type=int,required=True); q.add_argument("--workers",type=int,required=True)
        q.add_argument("--device",default="cpu"); q.add_argument("--batch",type=int,default=32)
        q.add_argument("--aer-contexts",type=int,default=64); q.add_argument("--shots",type=int,default=1024)
    q=sub.add_parser("aggregate"); q.add_argument("--data",required=True); q.add_argument("--selection",required=True)
    q.add_argument("--gpu-roots",nargs="+",required=True); q.add_argument("--aer-roots",nargs="+",required=True)
    q.add_argument("--aer-contexts",type=int,default=64); q.add_argument("--shots",type=int,default=1024)
    q=sub.add_parser("infer"); q.add_argument("--run",required=True); q.add_argument("--request",required=True)
    q.add_argument("--shots",type=int,default=4096); q.add_argument("--min-confidence",type=float,default=0.)
    for q in sub.choices.values():
        q.add_argument("--output-dir",required=True); q.add_argument("--threads",type=int,default=4); q.add_argument("--seed",type=int,default=20261210)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    for k in ("threads","teacher_batch","steps","batch","microbatch","eval_interval","workers","aer_contexts","shots"):
        if hasattr(a,k) and getattr(a,k)<1: p.error("Positive "+k+" required")
    if a.action in ("eval-shard","aer-shard") and not 0<=a.worker<a.workers: p.error("Invalid shard")
    if a.action=="infer" and not 0<=a.min_confidence<=1: p.error("Invalid confidence")
    return {"prepare":prepare,"train":train,"select":select,"eval-shard":eval_shard,"aer-shard":aer_shard,"aggregate":aggregate,"infer":infer}[a.action](a) or 0
if __name__=="__main__": raise SystemExit(main())
