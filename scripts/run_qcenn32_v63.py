#!/usr/bin/env python
"""V6.3: task-oriented joint QAT selected by validation NLL, plus fast MC tests.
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
import torch.nn.functional as F
from qcenn_qml.qcenn32_v61 import ALL_LAYERS, VERSION as V61, TrainBackend, scoped_qfull, verify_scoped_routes
from qcenn_qml.qwen35_fast_eval import calibration_windows, sha256, LETTERS
from run_qwen35_final import base, checked_state, dump, source
from train_qcenn32_v61 import (freeze_except, native, capture,
    tensor_ids, save_joint, test_windows)
from evaluate_qwen35_reference import get_task, chat, mc_prompt

VERSION = "qcenn32-v6.3-task-nll"
TASKS = ("mmlu-pro", "piqa", "mmmlu-de", "mmlu-redux-ok", "ceval")
# KL, hidden, supervised next-token NLL coefficients, fixed before training.
PROFILES = {
    "A": (1.,1.,.1),
    "B": (.5,.5,1.),
    "C": (.1,.1,1.),
    "D": (0.,0.,1.),
    "E": (1.,0.,1.),
    "F": (0.,.1,1.),
    "G": (.01,.01,1.),
    "H": (.1,0.,2.),
}

def task_loss(z,ids,weights,ref=None,h=None,rh=None):
    k,hw,nw=weights
    labels=ids[0,1:]
    logits=z[:-1].float()
    lp=logits.log_softmax(-1) if k else None
    nll=-lp.gather(-1,labels[:,None]).mean() if k else F.cross_entropy(logits,labels)
    loss=nw*nll
    if k:
        tp=ref[:-1].float().log_softmax(-1)
        loss=loss+k*(tp.exp()*(tp-lp)).sum(-1).mean()
    if hw:
        if set(h)!=set(rh) or set(h)!=ALL_LAYERS:
            raise RuntimeError("Missing hidden guidance")
        hidden=torch.stack([(h[i]-rh[i]).square().sum()/rh[i].square().sum().clamp_min(1e-12)
                            for i in sorted(h)]).mean()
        loss=loss+hw*hidden
    return loss,nll

def student_forward(model,ids,bank,cal,a,seed,noise,hidden=False):
    import contextlib
    backend=TrainBackend(shots=a.shots,noise=noise,seed=seed,device=str(ids.device),
        block=128,integer_block=a.integer_block,integer_bits=a.integer_bits,
        moment_shots=a.moment_shots)
    ctx=capture(model,ALL_LAYERS) if hidden else contextlib.nullcontext({})
    with ctx as h,scoped_qfull(model,bank,cal,backend,ALL_LAYERS):
        z=model(input_ids=ids,use_cache=False).logits[0].float()
    verify_scoped_routes(backend,ALL_LAYERS)
    return z,h

@torch.no_grad()
def native_stats(model,seqs,a):
    # Frozen reference calculated once per split. Store only scalar sums and
    # argmax IDs, not vocabulary-sized teacher distributions.
    rows=[]
    for w in seqs:
        ids=tensor_ids(w,a)
        z=model(input_ids=ids,use_cache=False).logits[0,:-1].float()
        y=ids[0,1:]
        nll=float(F.cross_entropy(z,y,reduction="sum"))
        top=z.argmax(-1)
        if not math.isfinite(nll): raise RuntimeError("Nonfinite native NLL")
        rows.append({"predictions":len(y),"nll_sum":nll,"top1":top.cpu().tolist(),
                     "correct":int((top==y).sum())})
    return rows

@torch.no_grad()
def nll_eval(model,bank,cal,seqs,refs,a,noise=0.,seed_offset=100000):
    if len(seqs)!=len(refs) or not seqs: raise RuntimeError("Invalid reference windows")
    tick=perf_counter(); rows=[]
    for j,(w,r) in enumerate(zip(seqs,refs,strict=True)):
        ids=tensor_ids(w,a)
        z,_=student_forward(model,ids,bank,cal,a,a.seed+seed_offset+j,noise)
        z=z[:-1]; y=ids[0,1:]; top=z.argmax(-1)
        val=float(F.cross_entropy(z,y,reduction="sum"))
        if not math.isfinite(val): raise RuntimeError("Nonfinite evaluation")
        rows.append({"predictions":len(y),"nll_sum":val,"native_nll_sum":r["nll_sum"],
            "correct":int((top==y).sum()),"native_correct":r["correct"],
            "agreement":int((top==torch.tensor(r["top1"],device=top.device)).sum())})
    n=sum(r["predictions"] for r in rows)
    nll=sum(r["nll_sum"] for r in rows)/n
    native_nll=sum(r["native_nll_sum"] for r in rows)/n
    s={"windows":len(rows),"predictions":n,"nll":nll,"native_nll":native_nll,
       "delta_nll_vs_native":nll-native_nll,"perplexity":math.exp(nll),
       "native_perplexity":math.exp(native_nll),
       "next_token_accuracy":sum(r["correct"] for r in rows)/n,
       "native_next_token_accuracy":sum(r["native_correct"] for r in rows)/n,
       "teacher_top1":sum(r["agreement"] for r in rows)/n,
       "noise_surrogate":noise,"wall_seconds":perf_counter()-tick}
    return s,rows

def validation(model,bank,cal,seqs,refs,a):
    clean,_=nll_eval(model,bank,cal,seqs,refs,a)
    noisy,_=nll_eval(model,bank,cal,seqs,refs,a,noise=a.noise,seed_offset=200000)
    return {"clean":clean,"noisy":noisy,"score":.5*(clean["nll"]+noisy["nll"]),
            "criterion":"mean clean/noisy validation NLL; teacher agreement diagnostic only"}

def functional_gate(test,margin=.05):
    return all(test[m]["predictions"]>=100 and
               test[m]["delta_nll_vs_native"]<=margin for m in ("clean","noisy"))

def compare_parent_nll(parent_test,candidate_test,margin=.01):
    deltas={m:candidate_test[m]["nll"]-parent_test[m]["nll"] for m in ("clean","noisy")}
    return {"deltas":deltas,
            "non_degradation_passed":all(v<=margin for v in deltas.values()),
            "improved":all(v<0. for v in deltas.values())}

def read(p):
    return json.loads(Path(p).read_text())

def schedule(step, steps, start=.0003, end=.000003):
    if not 1 <= step <= steps or steps < 2 or not 0 < end <= start:
        raise ValueError("Invalid LR schedule")
    if step == 1: return start
    if step == steps: return end
    return end + (start-end)*.5*(1+math.cos(math.pi*(step-1)/(steps-1)))

def rank(row):
    return row["score"]

def guard_reason(row,best):
    """Task loss guard only: never reject on teacher disagreement."""
    if not math.isfinite(row["score"]):
        return "nonfinite validation NLL"
    for m in ("clean","noisy"):
        x=row[m]["nll"]; old=best[m]["nll"]
        if not math.isfinite(x) or x>old+max(.25,.10*old):
            return m+" validation NLL deterioration"
    return None

def parent_info(root):
    """Resolve a verified V6.2.1 or V6.2.2 checkpoint and its immutable V6.1 contract."""
    root=Path(root)
    pipeline=read(root/"pipeline-report.json")
    version=pipeline.get("version")
    if pipeline.get("status")!="COMPLETE" or version not in ("6.2.1","6.2.2"):
        raise RuntimeError("Parent must be a COMPLETE V6.2.1 or V6.2.2 pipeline")
    selected=Path(pipeline.get("selected_dir") or root/"selected")
    conf=read(selected/"candidate.json")
    selection=pipeline.get("selection") or {}
    if (conf.get("converted_layers")!=list(range(24))
        or conf.get("v61_version")!=V61
        or conf.get("candidate_sha256")!=selection.get("candidate_sha256")
        or sha256(selected/"candidate.safetensors")!=conf.get("candidate_sha256")):
        raise RuntimeError("Selected parent checkpoint is missing or hash-invalid")
    if version=="6.2.1":
        if conf.get("v621_version")!="qcenn32-v6.2.1-guarded-lr-sweep":
            raise RuntimeError("V6.2.1 checkpoint metadata mismatch")
        parent_name="v621"
        base_root=Path(pipeline["parent"])
        base_sha=pipeline.get("parent_sha256")
        if conf.get("v621_parent_sha256")!=base_sha:
            raise RuntimeError("V6.2.1 lineage mismatch")
    else:
        if conf.get("v622_version")!="qcenn32-v6.2.2-warm-refine":
            raise RuntimeError("V6.2.2 checkpoint metadata mismatch")
        parent_name="v622"
        v621_root=Path(pipeline["parent"])
        v621_pipeline=read(v621_root/"pipeline-report.json")
        v621_selected=Path(v621_pipeline.get("selected_dir") or v621_root/"selected")
        v621_conf=read(v621_selected/"candidate.json")
        v621_sha=v621_conf.get("candidate_sha256")
        if (v621_pipeline.get("version")!="6.2.1" or v621_pipeline.get("status")!="COMPLETE"
            or v621_sha!=pipeline.get("parent_sha256")
            or v621_sha!=(v621_pipeline.get("selection") or {}).get("candidate_sha256")
            or sha256(v621_selected/"candidate.safetensors")!=v621_sha
            or conf.get("v622_parent_sha256")!=v621_sha):
            raise RuntimeError("V6.2.2 to V6.2.1 lineage mismatch")
        base_root=Path(v621_pipeline["parent"])
        base_sha=v621_pipeline.get("parent_sha256")
    base_report=read(base_root/"joint"/"report.json")
    base_conf=read(base_root/"joint"/"final"/"candidate.json")
    if (base_report.get("status")!="COMPLETE" or base_report.get("version")!=V61
        or base_report.get("candidate_sha256")!=base_sha
        or base_conf.get("candidate_sha256")!=base_sha
        or base_conf.get("v61_version")!=V61
        or set(base_report.get("layer_candidate_sha256",{}))!=set(map(str,range(24)))):
        raise RuntimeError("Verified V6.1 contract/lineage is missing")
    return base_report,conf,selected,parent_name

def configure(a,r):
    for k,v in r["contract"]["config"].items():
        setattr(a,k,v)
    # Pinned training/validation data and noise policy from V6.1.
    a.window_seed=r["joint_protocol"]["window_seed"]
    a.test_windows=r["joint_protocol"]["test_windows"]
    a.shards=1; a.shard_index=0; a.token_ids=None
    a.windows=a.test_windows

def load_parent(a):
    parent,conf,parent_dir,parent_name=parent_info(a.parent)
    configure(a,parent)
    tok,model=base(a)
    bank,cal,loaded=checked_state(model,parent_dir,a.device)
    if loaded["candidate_sha256"]!=conf["candidate_sha256"]:
        raise RuntimeError("Warm-start parent checkpoint changed")
    return parent,conf,parent_dir,parent_name,tok,model,bank,cal

def verified_windows(tok,a,parent):
    wins,manifest=calibration_windows(tok,a)
    h=hashlib.sha256(json.dumps(wins,separators=(",",":")).encode()).hexdigest()
    if h!=parent["contract"]["train_validation_token_sha256"] or manifest!=parent["contract"]["dataset"]:
        raise RuntimeError("Training/validation data differs from parent")
    return wins

def train(a):
    parent,conf,parent_dir,parent_name,tok,model,bank,cal=load_parent(a)
    wins=verified_windows(tok,a,parent)
    weights=PROFILES[a.profile]
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING","parent_sha256":conf["candidate_sha256"],
        "trial":a.trial,"profile":a.profile,"parent_model":parent_name,"objective_weights":dict(zip(("kl","hidden","nll"),weights)),
        "training_seed":a.trial_seed,"contract":parent["contract"],"native_training_forwards":0,
        "native_validation_forwards":0,"selection_metric":"mean clean/noisy validation NLL",
        "lr_start":a.lr_start,"lr_end":a.lr_end,"steps":a.steps,"eval_interval":a.eval_interval,
        "schedule":"cosine nominal LR; rollback halves effective LR",
        "rollback_events":[],"max_rollbacks":a.max_rollbacks,"lr_scale":1.0,
        "converted_layers":sorted(ALL_LAYERS),"physical_qpu":False,"measured_training":False,
        "history":[],**source()}
    tick=perf_counter()
    def save(row):
        h=save_joint(root/"final",bank,cal,a,{"stage":"v63-best","validation":row},
                     parent["layer_candidate_sha256"])
        path=root/"final"/"candidate.json"
        c=read(path); c.update(v63_version=VERSION,v63_parent_sha256=conf["candidate_sha256"],
            v63_trial=a.trial,v63_profile=a.profile,v63_objective_weights=report["objective_weights"],v63_best_step=row["step"])
        dump(path,c)
        return h
    try:
        params=freeze_except(model,bank,cal,ALL_LAYERS)
        if not params: raise RuntimeError("No replacement parameters")
        report["trainable_parameters"]=sum(p.numel() for p in params)
        refs=native_stats(model,wins["validation"],a)
        report["native_validation_forwards"]=len(refs)
        best=validation(model,bank,cal,wins["validation"],refs,a)
        best.update(step=0,lr=None)
        report["history"].append(best); report["best"]=best
        report["candidate_sha256"]=save(best)
        dump(root/"report.json",report)
        opt=torch.optim.AdamW(params,lr=a.lr_start,weight_decay=0.)
        best_params=[p.detach().clone() for p in params]
        scale=1.
        updates=0
        last_lr=None
        report["termination_reason"]="budget_completed"
        def rollback(step,reason,lr):
            nonlocal scale
            with torch.no_grad():
                for p,v in zip(params,best_params,strict=True): p.copy_(v)
            opt.state.clear()
            opt.zero_grad(set_to_none=True)
            scale *= .5
            report["lr_scale"]=scale
            report["rollback_events"].append({"step":step,"reason":reason,
                "rejected_lr":lr,"next_lr_scale":scale,"restored_best_step":best["step"]})
            report["attempted_steps"]=step
            report["optimizer_updates_attempted"]=updates
            dump(root/"report.json",report)
            print("ROLLBACK",a.trial,step,reason,"restored",best["step"],"lr_scale",scale,flush=True)
            if len(report["rollback_events"])>=a.max_rollbacks:
                report["termination_reason"]="rollback_limit"
                return True
            return False
        rng=random.Random(a.trial_seed)
        order=list(range(len(wins["train"])))
        for step in range(1,a.steps+1):
            report["attempted_steps"]=step
            if (step-1)%len(order)==0: rng.shuffle(order)
            ids=tensor_ids(wins["train"][order[(step-1)%len(order)]],a)
            ref=rh=None
            if weights[0] or weights[1]:
                with torch.no_grad():
                    if weights[1]:
                        ref,rh=native(model,ids,ALL_LAYERS)
                    else:
                        ref=model(input_ids=ids,use_cache=False).logits[0].float()
                report["native_training_forwards"]+=1
            nominal=schedule(step,a.steps,a.lr_start,a.lr_end)
            lr=nominal*scale
            for group in opt.param_groups: group["lr"]=lr
            opt.zero_grad(set_to_none=True)
            z,h=student_forward(model,ids,bank,cal,a,a.trial_seed+step,a.noise,hidden=bool(weights[1]))
            loss,nll=task_loss(z,ids,weights,ref,h,rh)
            if not torch.isfinite(loss) or float(loss.detach())>max(10.,10.*best["score"]):
                if rollback(step,"nonfinite or excessive training loss",lr): break
                continue
            loss.backward()
            grads=[p for p in params if p.grad is not None]
            if not grads: raise RuntimeError("Missing replacement gradients")
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Native backbone gradient leak")
            if any(not torch.isfinite(p.grad).all() for p in grads):
                if rollback(step,"nonfinite gradient",lr): break
                continue
            try:
                norm=torch.nn.utils.clip_grad_norm_(grads,1.,error_if_nonfinite=True)
            except RuntimeError as e:
                if "non-finite" not in str(e) and "nonfinite" not in str(e): raise
                if rollback(step,"nonfinite gradient norm",lr): break
                continue
            if float(norm)>1000.:
                if rollback(step,"excessive gradient norm",lr): break
                continue
            opt.step()
            updates+=1
            last_lr=lr
            report["optimizer_updates_attempted"]=updates
            if any(not torch.isfinite(p).all() for p in params):
                if rollback(step,"nonfinite updated parameters",lr): break
                continue
            if step==1 or step%10==0 or step==a.steps:
                print("TRAIN",a.profile,a.trial,step,"/",a.steps,"lr",lr,"loss",float(loss.detach()),"nll",float(nll.detach()),"grad",float(norm),flush=True)
            if step in (1,4,16) or step%a.eval_interval==0 or step==a.steps or (
                    report["rollback_events"] and step==report["rollback_events"][-1]["step"]+1):
                try:
                    row=validation(model,bank,cal,wins["validation"],refs,a)
                except (RuntimeError,OverflowError) as e:
                    if not isinstance(e,OverflowError) and "Nonfinite evaluation" not in str(e): raise
                    if rollback(step,"nonfinite validation",lr): break
                    continue
                row.update(step=step,lr=lr,nominal_lr=nominal,gradient_norm=float(norm),training_loss=float(loss.detach()))
                reason=guard_reason(row,best)
                row["rejected"]=reason is not None
                if reason: row["rejection_reason"]=reason
                report["history"].append(row)
                print("VALIDATION",a.profile,a.trial,step,"lr",lr,"score",row["score"],
                    "clean_nll",row["clean"]["nll"],"noisy_nll",row["noisy"]["nll"],
                    "clean_ppl",row["clean"]["perplexity"],"noisy_ppl",row["noisy"]["perplexity"],
                    "clean_agreement",row["clean"]["teacher_top1"],"noisy_agreement",row["noisy"]["teacher_top1"],
                    "rejected",row["rejected"],flush=True)
                if reason:
                    if rollback(step,reason,lr): break
                    continue
                if rank(row)<rank(best):
                    best=row; report["best"]=best; report["candidate_sha256"]=save(best)
                    best_params=[p.detach().clone() for p in params]
                report["last_validated_step"]=step
                dump(root/"report.json",report)
        report["status"]="COMPLETE"
        report["retained_parent"]=best["step"]==0
        report["completed_steps"]=report.get("attempted_steps",0)
        report["last_update_lr"]=last_lr
        report["nominal_final_lr"]=a.lr_end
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
    if m.get("v63_version")==VERSION:
        if m.get("v63_parent_sha256")!=conf["candidate_sha256"]:
            raise RuntimeError("Selected candidate parent mismatch")
    elif m["candidate_sha256"]!=conf["candidate_sha256"]:
        raise RuntimeError("Unrecognized winner")
    return b,c,m

def assign(items,n):
    if n<1: raise ValueError("Invalid worker count")
    return [items[i::n] for i in range(n)]

@torch.inference_mode()
def benchmark(a):
    parent,conf,parent_dir,parent_name,tok,model,b_parent,c_parent=load_parent(a)
    b_candidate,c_candidate,selected=load_winner(model,a,conf)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    payload=read(a.questions)
    items=[(task,item) for task in TASKS for item in payload["tasks"][task]["items"]]
    chunk=assign(items,a.workers)[a.worker]
    report={"version":VERSION,"status":"RUNNING","worker":a.worker,
        "parent_sha256":conf["candidate_sha256"],"parent_model":parent_name,"selected_sha256":selected["candidate_sha256"],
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
                for name,b,c in (("native",None,None),(parent_name,b_parent,c_parent),("v63",b_candidate,c_candidate)):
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
    parent,conf,parent_dir,parent_name,tok,model,b_parent,c_parent=load_parent(a)
    b_candidate,c_candidate,m=load_winner(model,a,conf)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=False)
    seqs,meta=test_windows(tok,a)
    sequences=[w for _,w in seqs]
    r={"version":VERSION,"status":"RUNNING","dataset":meta,"parent_sha256":conf["candidate_sha256"],
        "selected_sha256":m["candidate_sha256"],"parent_model":parent_name,"test":{},"measured_circuits":0}
    try:
        refs=native_stats(model,sequences,a)
        for name,b,c in ((parent_name,b_parent,c_parent),("v63",b_candidate,c_candidate)):
            clean,cr=nll_eval(model,b,c,sequences,refs,a)
            noisy,nr=nll_eval(model,b,c,sequences,refs,a,noise=a.noise,seed_offset=300000)
            r["test"][name]={"clean":clean,"noisy":noisy,"clean_rows":cr,"noisy_rows":nr}
            dump(root/"report.json",r)
        comparison=compare_parent_nll(r["test"][parent_name],r["test"]["v63"])
        for mode,delta in comparison["deltas"].items():
            r["test"]["v63"][mode]["delta_nll_vs_parent"]=delta
        r["parent_nll_deltas"]=comparison["deltas"]
        r["parent_non_degradation_gate_passed"]=comparison["non_degradation_passed"]
        r["improved_vs_parent"]=comparison["improved"]
        r["functional_nll_gate_passed"]=functional_gate(r["test"]["v63"]) and comparison["non_degradation_passed"]
        r["functional_nll_margin_vs_native"]=.05
        r["parent_non_degradation_margin"]=.01
        r["teacher_reconstruction_gate_evaluated"]=False
        r["measured_quality_gate_passed"]=False
        r["status"]="COMPLETE"
    except BaseException as e:
        r["status"]="FAILED"; r["error"]=str(e); raise
    finally: dump(root/"report.json",r)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("train","prepare","benchmark","final-test"),required=True)
    p.add_argument("--parent",default="results/qcenn32-v622-full")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--winner")
    p.add_argument("--questions")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=40)
    p.add_argument("--trial",type=int,default=0)
    p.add_argument("--trial-seed",type=int,default=20261230)
    p.add_argument("--steps",type=int,default=256)
    p.add_argument("--profile",choices=tuple(PROFILES),default="D")
    p.add_argument("--eval-interval",type=int,default=32)
    p.add_argument("--lr-start",type=float,default=.0005)
    p.add_argument("--lr-end",type=float,default=.000005)
    p.add_argument("--max-rollbacks",type=int,default=4)
    p.add_argument("--benchmark-seed",type=int,default=12345)
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--max-context",type=int,default=2048)
    a=p.parse_args()
    if (a.steps<2 or a.eval_interval<1 or a.max_rollbacks<1 or not 0<a.lr_end<=a.lr_start<=.01
        or not math.isfinite(a.lr_start) or not math.isfinite(a.lr_end)
        or not 0<=a.worker<a.workers or not 1<=a.threads<=len(os.sched_getaffinity(0))
        or a.max_context<2):
        p.error("Invalid resource or training configuration")
    if a.mode in ("benchmark","final-test") and not a.winner: p.error("--winner required")
    if a.mode=="benchmark" and not a.questions: p.error("--questions required")
    torch.backends.cuda.matmul.allow_tf32=False
    {"train":train,"prepare":prepare,"benchmark":benchmark,"final-test":final_test}[a.mode](a)

if __name__=="__main__": main()
