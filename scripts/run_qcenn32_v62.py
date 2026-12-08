#!/usr/bin/env python
"""V6.2: scheduled joint QAT from a verified V6.1 checkpoint, plus fast MC tests.
Training and quick tests are classical emulation, not measured circuit inference.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import torch
from qcenn_qml.qcenn32_v61 import ALL_LAYERS, VERSION as V61, TrainBackend, scoped_qfull, verify_scoped_routes
from qcenn_qml.qwen35_fast_eval import calibration_windows, sha256, LETTERS
from run_qwen35_final import base, checked_state, dump, source
from train_qcenn32_v61 import (freeze_except, native, student, objective, validation,
    tensor_ids, evaluate, save_joint, test_windows)
from evaluate_qwen35_reference import get_task, chat, mc_prompt

VERSION = "qcenn32-v6.2-scheduled-joint-distillation"
TASKS = ("mmlu-pro", "piqa", "mmmlu-de", "mmlu-redux-ok", "ceval")

def read(p):
    return json.loads(Path(p).read_text())

def schedule(step, steps, start=.1, end=.001):
    if not 1 <= step <= steps or steps < 2 or not 0 < end <= start:
        raise ValueError("Invalid LR schedule")
    if step == 1: return start
    if step == steps: return end
    return end + (start-end)*.5*(1+math.cos(math.pi*(step-1)/(steps-1)))

def rank(row):
    return (not row["both_gates_pass"], row["score"])

def parent_info(root):
    root=Path(root)
    r=read(root/"joint"/"report.json")
    c=read(root/"joint"/"final"/"candidate.json")
    if (r.get("status")!="COMPLETE" or r.get("version")!=V61
        or c.get("v61_version")!=V61 or c.get("converted_layers")!=list(range(24))
        or r.get("candidate_sha256")!=c.get("candidate_sha256")
        or sha256(root/"joint"/"final"/"candidate.safetensors")!=c["candidate_sha256"]
        or set(r.get("layer_candidate_sha256",{}))!=set(map(str,range(24)))):
        raise RuntimeError("Wait for verified V6.1 joint COMPLETE; missing or incompatible parent")
    return r,c

def configure(a,r):
    for k,v in r["contract"]["config"].items():
        setattr(a,k,v)
    # Pinned training/validation data and noise policy from V6.1.
    a.window_seed=r["joint_protocol"]["window_seed"]
    a.test_windows=r["joint_protocol"]["test_windows"]
    a.shards=1; a.shard_index=0; a.token_ids=None
    a.windows=a.test_windows

def load_parent(a):
    parent,conf=parent_info(a.parent)
    configure(a,parent)
    tok,model=base(a)
    bank,cal,loaded=checked_state(model,Path(a.parent)/"joint"/"final",a.device)
    if loaded["candidate_sha256"]!=conf["candidate_sha256"]:
        raise RuntimeError("Parent changed")
    return parent,conf,tok,model,bank,cal

def verified_windows(tok,a,parent):
    wins,manifest=calibration_windows(tok,a)
    h=hashlib.sha256(json.dumps(wins,separators=(",",":")).encode()).hexdigest()
    if h!=parent["contract"]["train_validation_token_sha256"] or manifest!=parent["contract"]["dataset"]:
        raise RuntimeError("Training/validation data differs from parent")
    return wins

def train(a):
    parent,conf,tok,model,bank,cal=load_parent(a)
    wins=verified_windows(tok,a,parent)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING","parent_sha256":conf["candidate_sha256"],
        "trial":a.trial,"training_seed":a.trial_seed,"contract":parent["contract"],
        "lr_start":a.lr_start,"lr_end":a.lr_end,"steps":a.steps,"eval_interval":a.eval_interval,
        "schedule":"cosine; exact first and last optimizer-update LR",
        "converted_layers":sorted(ALL_LAYERS),"physical_qpu":False,"measured_training":False,
        "history":[],**source()}
    tick=perf_counter()
    def save(row):
        h=save_joint(root/"final",bank,cal,a,{"stage":"v62-best","validation":row},
                     parent["layer_candidate_sha256"])
        path=root/"final"/"candidate.json"
        c=read(path); c.update(v62_version=VERSION,v62_parent_sha256=conf["candidate_sha256"],
            v62_trial=a.trial,v62_best_step=row["step"])
        dump(path,c)
        return h
    try:
        params=freeze_except(model,bank,cal,ALL_LAYERS)
        if not params: raise RuntimeError("No replacement parameters")
        report["trainable_parameters"]=sum(p.numel() for p in params)
        best=validation(model,bank,cal,ALL_LAYERS,wins["validation"],a)
        best.update(step=0,lr=None)
        report["history"].append(best); report["best"]=best
        report["candidate_sha256"]=save(best)
        dump(root/"report.json",report)
        opt=torch.optim.AdamW(params,lr=a.lr_start,weight_decay=0.)
        rng=random.Random(a.trial_seed)
        order=list(range(len(wins["train"])))
        for step in range(1,a.steps+1):
            if (step-1)%len(order)==0: rng.shuffle(order)
            ids=tensor_ids(wins["train"][order[(step-1)%len(order)]],a)
            with torch.no_grad(): ref,rh=native(model,ids,ALL_LAYERS)
            lr=schedule(step,a.steps,a.lr_start,a.lr_end)
            for group in opt.param_groups: group["lr"]=lr
            opt.zero_grad(set_to_none=True)
            z,h=student(model,ids,bank,cal,ALL_LAYERS,a,a.trial_seed+step,a.noise)
            loss=objective(z,ref,h,rh,ids,a)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            loss.backward()
            grads=[p for p in params if p.grad is not None]
            if not grads or any(not torch.isfinite(p.grad).all() for p in grads):
                raise RuntimeError("Invalid replacement gradients")
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Native backbone gradient leak")
            norm=torch.nn.utils.clip_grad_norm_(grads,1.,error_if_nonfinite=True)
            opt.step()
            if any(not torch.isfinite(p).all() for p in params):
                raise RuntimeError("Nonfinite updated parameters")
            report["completed_steps"]=step
            if step==1 or step%10==0 or step==a.steps:
                print("TRAIN",a.trial,step,"/",a.steps,"lr",lr,"loss",float(loss.detach()),"grad",float(norm),flush=True)
            if step==1 or step%a.eval_interval==0 or step==a.steps:
                row=validation(model,bank,cal,ALL_LAYERS,wins["validation"],a)
                row.update(step=step,lr=lr,gradient_norm=float(norm),training_loss=float(loss.detach()))
                report["history"].append(row)
                if rank(row)<rank(best):
                    best=row; report["best"]=best; report["candidate_sha256"]=save(best)
                dump(root/"report.json",report)
                print("VALIDATION",a.trial,step,"lr",lr,"score",row["score"],
                    "clean",row["clean"]["teacher_top1"],"noisy",row["noisy"]["teacher_top1"],flush=True)
        report["status"]="COMPLETE"
        report["retained_parent"]=best["step"]==0
        report["last_update_lr"]=schedule(a.steps,a.steps,a.lr_start,a.lr_end)
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["wall_seconds"]=perf_counter()-tick
        dump(root/"report.json",report)

def prepare(a):
    # Resolve each official dataset exactly once; workers share immutable items.
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    a.limit=50; a.seed=a.benchmark_seed; a.gpqa_csv=None
    out={"tasks":{},"seed":a.seed,"limit":a.limit}
    for task in TASKS:
        try:
            qs,manifest=get_task(task,a)
            if len(qs)!=a.limit or len({str(x["id"]) for x in qs})!=a.limit:
                raise RuntimeError("Expected 50 distinct eligible questions")
            out["tasks"][task]={"status":"READY","manifest":manifest,"items":qs}
        except Exception as e:
            out["tasks"][task]={"status":"UNAVAILABLE","error":str(e),"items":[]}
    dump(root/"questions.json",out)

def load_winner(model,a,conf):
    b,c,m=checked_state(model,Path(a.winner),a.device)
    if (m.get("converted_layers")!=list(range(24)) or m.get("v61_version")!=V61
        or m.get("integer_bits")!=a.integer_bits or m.get("integer_block")!=a.integer_block):
        raise RuntimeError("Incompatible selected candidate")
    if m.get("v62_version")==VERSION:
        if m.get("v62_parent_sha256")!=conf["candidate_sha256"]:
            raise RuntimeError("Selected candidate parent mismatch")
    elif m["candidate_sha256"]!=conf["candidate_sha256"]:
        raise RuntimeError("Unrecognized winner")
    return b,c,m

def assign(items,n):
    if n<1: raise ValueError("Invalid worker count")
    return [items[i::n] for i in range(n)]

@torch.inference_mode()
def benchmark(a):
    parent,conf,tok,model,b61,c61=load_parent(a)
    b62,c62,selected=load_winner(model,a,conf)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    payload=read(a.questions)
    items=[(task,item) for task in TASKS for item in payload["tasks"][task]["items"]]
    chunk=assign(items,a.workers)[a.worker]
    report={"version":VERSION,"status":"RUNNING","worker":a.worker,
        "parent_sha256":conf["candidate_sha256"],"selected_sha256":selected["candidate_sha256"],
        "question_manifest_sha256":sha256(Path(a.questions)),"rows":[],
        "protocol":"shuffled letter continuation log-likelihood, no thinking; one forward per model/question",
        "measured_circuits":0,"max_context":a.max_context}
    tick=perf_counter()
    try:
        for index,(task,item) in enumerate(chunk):
            row={"task":task,"id":item["id"],"gold":item["gold"],"models":{}}
            try:
                prefix=tok.encode(chat(tok,mc_prompt(item,True)+" Reply with only the letter.",False),
                                  add_special_tokens=False)
                # Same separately tokenized letters as the earlier reference's label score.
                labels=[tok.encode(x,add_special_tokens=False) for x in LETTERS[:len(item["choices"])]]
                if not prefix or len(prefix)>a.max_context or any(len(x)!=1 for x in labels) or len({x[0] for x in labels})!=len(labels):
                    raise ValueError("Context limit or non-single-token answer label")
                ids=torch.tensor([prefix],device=a.device,dtype=torch.long)
                for name,b,c in (("native",None,None),("v61",b61,c61),("v62",b62,c62)):
                    start=perf_counter()
                    if b is None:
                        z=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                    else:
                        backend=TrainBackend(shots=a.shots,noise=0.,seed=a.seed,device=a.device,
                            block=128,integer_block=a.integer_block,integer_bits=a.integer_bits,
                            moment_shots=a.moment_shots)
                        with scoped_qfull(model,b,c,backend,ALL_LAYERS):
                            z=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                        verify_scoped_routes(backend,ALL_LAYERS)
                    scores=z.log_softmax(-1)[[x[0] for x in labels]]
                    if not torch.isfinite(scores).all(): raise RuntimeError("Nonfinite answer scores")
                    choice=int(scores.argmax())
                    row["models"][name]={"choice":choice,"correct":choice==item["gold"],
                        "seconds":perf_counter()-start}
                row["status"]="COMPLETE"
            except Exception as e:
                row["status"]="FAILED"; row["error"]=str(e)
                if isinstance(e,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
            report["rows"].append(row)
            dump(root/"report.json",report)
            print("BENCH",a.worker,index+1,"/",len(chunk),task,row["status"],flush=True)
        report["status"]="COMPLETE" if all(r["status"]=="COMPLETE" for r in report["rows"]) else "PARTIAL"
    finally:
        report["wall_seconds"]=perf_counter()-tick
        dump(root/"report.json",report)

def final_test(a):
    parent,conf,tok,model,b61,c61=load_parent(a)
    b62,c62,m=load_winner(model,a,conf)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    seqs,meta=test_windows(tok,a)
    sequences=[w for _,w in seqs]
    r={"version":VERSION,"status":"RUNNING","dataset":meta,"parent_sha256":conf["candidate_sha256"],
        "selected_sha256":m["candidate_sha256"],"test":{},"measured_circuits":0}
    try:
        for name,b,c in (("v61",b61,c61),("v62",b62,c62)):
            clean,cr=evaluate(model,b,c,ALL_LAYERS,sequences,a)
            noisy,nr=evaluate(model,b,c,ALL_LAYERS,sequences,a,noise=a.noise,seed_offset=300000)
            r["test"][name]={"clean":clean,"noisy":noisy,"clean_rows":cr,"noisy_rows":nr}
            dump(root/"report.json",r)
        r["emulation_quality_gate_passed"]=all(r["test"]["v62"][m]["quality_gate_passed"] and
            r["test"]["v62"][m]["predictions"]>=100 for m in ("clean","noisy"))
        r["status"]="COMPLETE"
    except BaseException as e:
        r["status"]="FAILED"; r["error"]=str(e); raise
    finally: dump(root/"report.json",r)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("train","prepare","benchmark","final-test"),required=True)
    p.add_argument("--parent",default="results/qcenn32-v61-independent")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--winner")
    p.add_argument("--questions")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=40)
    p.add_argument("--trial",type=int,default=0)
    p.add_argument("--trial-seed",type=int,default=20261230)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--eval-interval",type=int,default=32)
    p.add_argument("--lr-start",type=float,default=.1)
    p.add_argument("--lr-end",type=float,default=.001)
    p.add_argument("--benchmark-seed",type=int,default=12345)
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--max-context",type=int,default=2048)
    a=p.parse_args()
    if (a.steps<2 or a.eval_interval<1 or not 0<a.lr_end<=a.lr_start
        or not math.isfinite(a.lr_start) or not math.isfinite(a.lr_end)
        or not 0<=a.worker<a.workers or not 1<=a.threads<=len(os.sched_getaffinity(0))
        or a.max_context<2):
        p.error("Invalid resource or training configuration")
    if a.mode in ("benchmark","final-test") and not a.winner: p.error("--winner required")
    if a.mode=="benchmark" and not a.questions: p.error("--questions required")
    torch.backends.cuda.matmul.allow_tf32=False
    {"train":train,"prepare":prepare,"benchmark":benchmark,"final-test":final_test}[a.mode](a)

if __name__=="__main__": main()
