#!/usr/bin/env python
"""Frozen byte-model FastEval-50 diagnostic, with a question-blind control.

Scores byte-level likelihood only. Not a standard token/chat benchmark,
not a measured quantum benchmark. No benchmark-specific training.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import run_qcenn32_v633 as v633
import run_qcenn32_v634 as v634

TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval")

def utf(s): return list(s.encode("utf-8"))
def context(s,n):
    x=utf(s)
    return tuple(([32]*n+x)[-n:])

@torch.inference_mode()
def first(m,x,y=None):
    if hasattr(m,"first"): return m.first(x,y)
    state=m.initial(x)
    return m.conditional(state,x[:,-1],x[:,-2],y)[0]

def rank(scores,gold):
    scores=np.asarray(scores,dtype=np.float64)
    tied=np.flatnonzero(np.isclose(scores,scores.max(),rtol=0,atol=1e-10)).tolist()
    return {"prediction":tied[0] if len(tied)==1 else None,"ties":tied,
            "correct":len(tied)==1 and tied[0]==gold,
            "tie_credit":float(gold in tied)/len(tied),"scores":scores.tolist()}

def summary(rows,key):
    n=len(rows); r=[x[key] for x in rows]
    ctx=Counter(tuple(x["context"]) for x in r if "context" in x)
    return {"questions":n,"correct":sum(x["correct"] for x in r),"accuracy":sum(x["correct"] for x in r)/n,
            "tie_adjusted_accuracy":sum(x["tie_credit"] for x in r)/n,
            "abstentions":sum(x["prediction"] is None for x in r),
            "chance_accuracy":sum(1/x["choices"] for x in rows)/n,
            "unique_encoded_contexts":len(ctx) if ctx else None,
            "largest_context_fraction":max(ctx.values())/n if ctx else None,
            "constant_context":len(ctx)==1 if ctx else None}

def make_items(source):
    items=[]
    for task in TASKS:
        q=source["tasks"][task]["items"]
        if len(q)!=50 or len({str(x["id"]) for x in q})!=50:
            raise RuntimeError("Require original 50 distinct questions for "+task)
        for r in q:
            n=len(r["choices"]); gold=int(r["gold"])
            if not 2<=n<=10 or not 0<=gold<n: raise RuntimeError("Invalid benchmark question")
            items.append((task,r))
    return items

def prepare_items(items,n):
    spec=[]; contexts=set(); targets=set()
    for task,item in items:
        choices=item["choices"]; labels=[65+i for i in range(len(choices))]
        prompt=item["question"]+"\n"+"\n".join(f"{chr(l)}. {c}" for l,c in zip(labels,choices))+"\nAnswer:"
        fixed=context(prompt,n); tail=context(item["question"],n); contexts.update((fixed,tail))
        variants=[]
        for choice in choices:
            option=utf(" "+choice)
            if not option: raise RuntimeError("Empty option")
            pair=[]
            for prefix in (context(item["question"]+"\n",n),context("\nAnswer:",n)):
                x=prefix; seq=[]
                for b in option:
                    key=(x,b); targets.add(key); seq.append(key); x=x[1:]+(b,)
                pair.append(seq)
            variants.append(pair)
        spec.append((task,item["id"],int(item["gold"]),labels,fixed,tail,variants))
    return spec,sorted(contexts),sorted(targets)

@torch.inference_mode()
def evaluate_model(m,items,device,batch):
    n=m.cfg.context
    spec,contexts,targets=prepare_items(items,n); pm={}; gm={}
    for i in range(0,len(contexts),batch):
        chunk=contexts[i:i+batch]; x=torch.tensor(chunk,dtype=torch.long,device=device)
        p=first(m,x)
        if not torch.isfinite(p).all() or torch.max(abs(p.sum(-1)-1))>2e-4: raise RuntimeError("Invalid marginal")
        pm.update(zip(chunk,p.cpu().numpy()))
    for i in range(0,len(targets),batch):
        chunk=targets[i:i+batch]
        x=torch.tensor([k[0] for k in chunk],dtype=torch.long,device=device)
        y=torch.tensor([k[1] for k in chunk],dtype=torch.long,device=device)
        p=first(m,x,y).reshape(-1)
        if not torch.isfinite(p).all() or (p<0).any() or (p>1.0002).any(): raise RuntimeError("Invalid target probabilities")
        gm.update(zip(chunk,p.clamp_min(1e-30).log().cpu().numpy()))
    rows=[]
    for task,id,gold,labels,fixed,tail,variants in spec:
        f=rank(pm[fixed][labels],gold); f["context"]=list(fixed)
        t=rank(pm[tail][labels],gold); t["context"]=list(tail)
        a,b=([float(np.mean([gm[k] for k in option[j]])) for option in variants] for j in range(2))
        cond=rank(a,gold); blind=rank(b,gold)
        rows.append({"task":task,"id":id,"gold":gold,"choices":len(labels),
                     "fixed_suffix_letters":f,"question_tail_letters":t,
                     "option_continuation":cond,"question_blind_continuation":blind,
                     "context_gain_option_continuation":rank(np.array(a)-np.array(b),gold)})
    return rows,{"unique_label_contexts":len(contexts),"unique_target_context_byte_pairs":len(targets)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",default="results/qcenn32-v633-full"); p.add_argument("--questions",required=True)
    p.add_argument("--output-dir",required=True); p.add_argument("--device",default="cpu"); p.add_argument("--threads",type=int,default=8)
    p.add_argument("--batch",type=int,default=256); p.add_argument("--models",nargs="+",default=["quantum","classical","short_context"])
    a=p.parse_args()
    if min(a.threads,a.batch)<1: p.error("Positive budget")
    torch.set_num_threads(a.threads)
    root=Path(a.run); final=v633.read(root/"final/report.json"); sel=v633.read(root/"selection.json")
    if final["status"] not in ("QUALITY_PASS","QUALITY_FAILED") or final["selection_sha256"]!=v633.sha(root/"selection.json") or final["selection"]!=sel:
        raise RuntimeError("Invalid frozen selection")
    api=v633 if final["version"]==v633.VERSION else v634
    meta,_=api.load_data(root/"data")
    if meta["bits"]!=8 or meta["synthetic"] or final["data_sha256"]!=meta["data_sha256"]: raise RuntimeError("Invalid dataset provenance")
    items=make_items(v633.read(a.questions)); out=v633.fresh(a.output_dir)
    report={"status":"RUNNING","model_version":final["version"],"selection_sha256":v633.sha(root/"selection.json"),
            "question_manifest_sha256":v633.sha(a.questions),"physical_qpu":False,"measured_circuits":0,
            "protocol":"Frozen byte model, exact first-output probabilities. Fixed suffix letters are context-collision diagnostic; question-tail letters are nonstandard. Option continuation uses length-normalized rolling byte likelihood, with question-blind control and context-gain diagnostic. No chat instruction tuning or standard benchmark claim.",
            "models":{}}
    tick=time.perf_counter()
    keys=("fixed_suffix_letters","question_tail_letters","option_continuation","question_blind_continuation","context_gain_option_continuation")
    try:
        for name in a.models:
            m,r=api.get_model(sel["models"][name],meta,a.device,sel["model_hashes"][name])
            rows,stats=evaluate_model(m,items,a.device,a.batch)
            section={"config":r["config"],"checkpoint_sha256":r["angles_sha256"],"scoring":stats,
                     "overall":{k:summary(rows,k) for k in keys},
                     "tasks":{task:{k:summary([r for r in rows if r["task"]==task],k) for k in keys} for task in TASKS},
                     "rows":rows}
            report["models"][name]=section
            v633.dump(out/"report.json",report)
            print("FAST50",name,json.dumps(section["overall"]),flush=True)
        report["status"]="COMPLETE_DIAGNOSTIC"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick
        v633.dump(out/"report.json",report)
        v633.dump(out/"summary.json",{**report,"models":{k:{x:y for x,y in v.items() if x!="rows"} for k,v in report["models"].items()}})
        print("STATUS",report["status"],flush=True)
if __name__=="__main__": main()
