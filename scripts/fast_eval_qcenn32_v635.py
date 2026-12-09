#!/usr/bin/env python
"""Frozen V6.3.5 full-prompt byte answer diagnostics; no instruction tuning."""
import argparse
import hashlib
import math
import time
from pathlib import Path
import numpy as np
import torch
from run_qcenn32_v635 import load,get_model,VERSION
from run_qcenn32_v633 import read,dump,fresh,sha,tensor
from fast_eval_qcenn32_bytes import make_items,rank

@torch.no_grad()
def probs(m,x,device):
    p=m.first(tensor([x],device))[0]
    if not torch.isfinite(p).all() or abs(float(p.sum())-1)>2e-4:
        raise RuntimeError("Invalid marginal")
    return p.cpu().numpy()

def prompts(item):
    q=list(item["question"].encode("utf-8"))
    suffix=list(("\n"+"\n".join(f"{chr(65+i)}. {c}" for i,c in enumerate(item["choices"]))+"\nAnswer:").encode("utf-8"))
    # Keep options, suffix, and input length constant in all controls.
    return {"full_prompt":q+suffix,"question_blind":[32]*len(q)+suffix,
            "question_reversed":q[::-1]+suffix}

def summarize(rows,mode):
    eligible=[r for r in rows if r.get(mode) is not None]
    n=len(rows); k=len(eligible); correct=sum(r[mode]["correct"] for r in eligible)
    return {"questions":n,"eligible":k,"coverage":k/n,"correct":correct,
            "accuracy_all":correct/n,"accuracy_eligible":correct/k if k else None,
            "tie_adjusted_accuracy":sum(r[mode]["tie_credit"] for r in eligible)/k if k else None,
            "chance_accuracy":sum(1/r["choices"] for r in rows)/n,
            "unique_encoded_contexts":len({r[mode]["context_sha256"] for r in eligible}),
            "abstentions":n-sum(r[mode]["prediction"] is not None for r in eligible),
            "mean_input_bytes":float(np.mean([r[mode]["input_bytes"] for r in eligible])) if k else None}

def evaluate(m,items,device):
    rows=[]
    for task,item in items:
        n=len(item["choices"]); gold=int(item["gold"]); labels=np.arange(65,65+n)
        row={"task":task,"id":item["id"],"gold":gold,"choices":n}
        for mode,x in prompts(item).items():
            if not 2<=len(x)<=4096: row[mode]=None; continue
            p=probs(m,x,device)
            row[mode]=rank(p[labels],gold)
            row[mode].update(input_bytes=len(x),context_sha256=hashlib.sha256(bytes(x)).hexdigest(),
                             answer_probability_mass=float(p[labels].sum()))
        rows.append(row)
    modes=("full_prompt","question_blind","question_reversed")
    return {"overall":{k:summarize(rows,k) for k in modes},
            "tasks":{task:{k:summarize([r for r in rows if r["task"]==task],k) for k in modes} for task in sorted({r["task"] for r in rows})},
            "rows":rows}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",default="results/qcenn32-v635-full"); p.add_argument("--questions",required=True)
    p.add_argument("--output-dir",required=True); p.add_argument("--device",default="cpu"); p.add_argument("--threads",type=int,default=8)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    root=Path(a.run); final=read(root/"final/report.json"); selection=root/"selection/selection.json"
    if final["version"]!=VERSION or final["status"] not in ("QUALITY_PASS","QUALITY_FAILED") or final["selection_sha256"]!=sha(selection):
        raise RuntimeError("Invalid frozen final report")
    sel=read(selection); meta,_=load(root/"data")
    if meta["synthetic"] or meta["bits"]!=8 or meta["data_sha256"]!=final["data_sha256"]: raise RuntimeError("Invalid real dataset")
    items=make_items(read(a.questions)); out=fresh(a.output_dir); tick=time.perf_counter()
    report={"status":"RUNNING","version":VERSION,"question_manifest_sha256":sha(a.questions),"selection_sha256":sha(selection),
            "protocol":"Full UTF-8 prompt (no truncation), constrained exact Born letter ranking; identical-length question-blind and reversed-byte controls. Overlength abstains. No chat tuning, standard token score, measured benchmark circuit or QPU claim.",
            "physical_qpu":False,"measured_circuits":0,"models":{}}
    try:
        for name in ("quantum","classical"):
            m,r=get_model(sel["models"][name],meta,a.device,sel["hashes"][name])
            result=evaluate(m,items,a.device); result["checkpoint_sha256"]=r["angles_sha256"]
            report["models"][name]=result
            print("FAST50",name,result["overall"],flush=True)
        report["status"]="COMPLETE_DIAGNOSTIC"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick
        dump(out/"report.json",report)
        dump(out/"summary.json",{**report,"models":{k:{x:y for x,y in v.items() if x!="rows"} for k,v in report["models"].items()}})
if __name__=="__main__": main()
