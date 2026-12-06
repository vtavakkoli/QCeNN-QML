#!/usr/bin/env python
"""Train V5.2 adapters using an ideal binomial shot surrogate, then test.

Teacher: pinned V3 clean inference. Backbone frozen. No real quantum
circuits during training. Actual finite-shot validation uses V5.1 runner
with --candidate-dir pointing at the selected checkpoint.
"""
import argparse
import json
import math
import random
from pathlib import Path
import zipfile
import torch
from qcenn_qml.qcenn32_v52 import VERSION,ShotAwareBackend
from qcenn_qml.qwen35_qmemory import MEMORY_VERSION
from qcenn_qml.qwen35_qfull import NEW,qfull
from qcenn_qml.qwen35_hybrid import module_map
from qcenn_qml.qwen35_fast_eval import calibration_windows,dataset_files,read_rows,WIKITEXT_REVISION,sha256
from run_qwen35_final import base,checked_state,save_candidate,dump,source
from run_qwen35_qfull import forward,chat_windows
from run_qcenn32_v51 import parse_indices

def run(model,ids,bank,cal,a,conf,mode,seed,shots):
    b=ShotAwareBackend(device=a.device,seed=seed,shots=shots,block=conf["block"],
                       layers=a.layers,heads=a.heads,mode=mode)
    with qfull(model,bank,cal,b):
        logits=model(input_ids=ids,use_cache=False).logits[0].float()
    if b.seen!=set(a.layers): raise RuntimeError("Incomplete selected memory coverage")
    return logits

def stats(z,t,y,margin):
    lp=z.log_softmax(-1); tp=t.log_softmax(-1)
    nll=-lp.gather(-1,y[:,None]).mean()
    teacher_nll=-tp.gather(-1,y[:,None]).mean()
    kl=(tp.exp()*(tp-lp)).sum(-1).mean().clamp_min(0.)
    target=t.argmax(-1,keepdim=True)
    # Margin against student's strongest non-teacher alternative.
    top=z.topk(2,-1)
    competitor=torch.where(top.indices[:,0]==target[:,0],top.values[:,1],top.values[:,0])
    diff=z.gather(-1,target)[:,0]-competitor
    teacher_margin=t.topk(2,-1).values
    desired=(teacher_margin[:,0]-teacher_margin[:,1]).clamp(0,margin)
    hinge=(desired-diff).clamp_min(0).mean()
    return nll,teacher_nll,kl,(z.argmax(-1)==target[:,0]).float().mean(),hinge

def heldout(tok,a):
    paths,meta=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
    text="\n\n".join(r["text"] for r in read_rows(paths) if r["text"] and r["text"].strip())
    tokens=tok.encode(text,add_special_tokens=False,verbose=False)
    offsets=list(range(0,len(tokens)-a.seq_len+1,a.seq_len))
    if len(offsets)<a.test_windows: raise RuntimeError("Insufficient test text")
    offsets=random.Random(a.seed+701).sample(offsets,a.test_windows)
    return [{"ids":tokens[o:o+a.seq_len],"start":0,"chat":False} for o in offsets],{"files":meta,"offsets":offsets}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--seed",type=int,default=20261211)
    p.add_argument("--layers",type=parse_indices,default=[0])
    p.add_argument("--heads",default="0")
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--train-windows",type=int,default=256)
    p.add_argument("--val-windows",type=int,default=16)
    p.add_argument("--test-windows",type=int,default=32)
    p.add_argument("--seq-len",type=int,default=64)
    p.add_argument("--chat-train-windows",type=int,default=128)
    p.add_argument("--chat-val-windows",type=int,default=8)
    p.add_argument("--chat-seq-len",type=int,default=128)
    p.add_argument("--chat-file")
    p.add_argument("--chat-revision",default="main")
    p.add_argument("--shots",type=int,default=65536)
    p.add_argument("--stress-shots",type=int,default=4096)
    p.add_argument("--validation-repeats",type=int,default=2)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--lr-end",type=float,default=1e-6)
    p.add_argument("--kl-weight",type=float,default=2.)
    p.add_argument("--margin-weight",type=float,default=.5)
    p.add_argument("--margin",type=float,default=.1)
    p.add_argument("--reg-weight",type=float,default=.01)
    p.add_argument("--max-clean-kl",type=float,default=.03)
    p.add_argument("--min-clean-agreement",type=float,default=.95)
    p.add_argument("--max-nll-increase",type=float,default=.05)
    a=p.parse_args()
    a.heads="all" if a.heads=="all" else parse_indices(a.heads)
    if min(a.steps,a.eval_every,a.train_windows,a.val_windows,a.test_windows,a.seq_len-1,
           a.threads,a.shots,a.stress_shots,a.validation_repeats)<1 or a.stress_shots>a.shots:
        p.error("Invalid training budget")
    if min(a.chat_train_windows,a.chat_val_windows)<0 or bool(a.chat_train_windows)!=bool(a.chat_val_windows):
        p.error("Enable both chat splits or neither")
    if not all(math.isfinite(x) and x>=0 for x in (a.lr,a.lr_end,a.kl_weight,a.margin_weight,a.margin,a.reg_weight,a.max_clean_kl,a.max_nll_increase)) or a.lr<=0 or not 0<=a.min_clean_agreement<=1:
        p.error("Invalid objective")
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING","configuration":vars(a),"history":[],
            "quantum_training":False,"training_backend":"classical ideal-binomial shot surrogate with straight-through affine gradient",
            "backbone_frozen":True,"test_used_for_selection":False,"actual_measured_circuits":0}
    dump(out/"report.json",report)
    try:
        tok,model=base(a)
        parent=Path(a.v3_dir)/"training"/"final"
        teacher_bank,teacher_cal,conf=checked_state(model,parent,a.device)
        if conf["candidate_sha256"]!=a.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("Wrong pinned V3")
        bank,cal,_=checked_state(model,parent,a.device)
        teacher_bank.requires_grad_(False); teacher_cal.requires_grad_(False)
        bank.requires_grad_(False); cal.requires_grad_(False)
        _,delta=module_map(model)
        if not set(a.layers)<=set(delta): raise ValueError("Invalid recurrent layers")
        for i in a.layers:
            if a.heads!="all" and max(a.heads)>=delta[i].num_v_heads: raise ValueError("Invalid selected head")
            bank.layers[str(i)].requires_grad_(True)
        params=[p for p in bank.parameters() if p.requires_grad]
        if not params: raise RuntimeError("No trainable parameters")
        initial=[p.detach().clone() for p in params]
        text,tm=calibration_windows(tok,a)
        text={k:[{"ids":v,"start":0,"chat":False} for v in rows] for k,rows in text.items()}
        chat,cm=chat_windows(tok,a) if a.chat_train_windows else ({"train":[],"validation":[]},None)
        test,test_meta=heldout(tok,a)
        report.update(configuration=vars(a),parent_sha=conf["candidate_sha256"],datasets={"text":tm,"chat":cm,"test":test_meta},
                      trainable_parameters=sum(p.numel() for p in params),**source())
        def teacher(ex):
            ids=torch.tensor([ex["ids"]],device=a.device,dtype=torch.long)
            with torch.no_grad():
                t=forward(model,ids,teacher_bank,teacher_cal,NEW,shots=conf["training_shots"],
                          seed=a.seed,block=conf["block"],persistent=True)
            j=ex["start"]
            return ids,t[j:-1],ids[0,j+1:]
        def student(ex,ids,t,y,mode,seed,shots):
            z=run(model,ids,bank,cal,a,conf,mode,seed,shots)[ex["start"]:-1]
            return stats(z,t,y,a.margin)
        @torch.no_grad()
        def evaluate(rows,seed):
            values={}
            for mode,reps,shots in (("clean",1,a.shots),("exact",1,a.shots),("sample",a.validation_repeats,a.shots),
                                    ("stress",a.validation_repeats,a.stress_shots)):
                acc=[0.]*5; count=0
                for j,ex in enumerate(rows):
                    ids,t,y=teacher(ex)
                    for r in range(reps):
                        x=student(ex,ids,t,y,"sample" if mode=="stress" else mode,seed+j*97+r,shots)
                        n=len(y); count+=n
                        for h,item in enumerate(x): acc[h]+=float(item)*n
                values[mode]=dict(zip(("nll","teacher_nll","kl","top1","margin_loss"),(x/count for x in acc)))
                values[mode]["tokens"]=count
            return values
        def validation(step):
            groups={"text":evaluate(text["validation"],a.seed+100000)}
            if chat["validation"]: groups["chat"]=evaluate(chat["validation"],a.seed+200000)
            failures=[]
            for name,g in groups.items():
                c=g["clean"]; n=g["sample"]
                if c["kl"]>a.max_clean_kl or c["top1"]<a.min_clean_agreement or c["nll"]-c["teacher_nll"]>a.max_nll_increase:
                    failures.append(name+" clean preservation")
                if n["nll"]-n["teacher_nll"]>a.max_nll_increase:
                    failures.append(name+" noisy NLL")
            score=sum(g["sample"]["kl"]+2*(1-g["sample"]["top1"])+.2*g["sample"]["nll"]
                      +.25*g["stress"]["kl"]+.1*(1-g["stress"]["top1"]) for g in groups.values())/len(groups)
            row={"step":step,"groups":groups,"score":score,"gate_passed":not failures,"failures":failures}
            if not math.isfinite(score): raise RuntimeError("Nonfinite validation")
            report["history"].append(row); dump(out/"report.json",report)
            print("VALIDATION",json.dumps(row),flush=True)
            return row
        def save(path,row):
            save_candidate(path,bank,cal,a.shots,row)
            cfg=json.loads((path/"candidate.json").read_text())
            cfg.update(qfull=True,qfull_families=list(NEW),block=conf["block"],memory_version=MEMORY_VERSION,
                v52_version=VERSION,v52_parent_sha=conf["candidate_sha256"],v52_layers=a.layers,v52_heads=a.heads,
                v52_training_shots=a.shots,v52_stress_shots=a.stress_shots,training_backend=report["training_backend"],
                fully_coherent_inference=False)
            dump(path/"candidate.json",cfg)
        best=validation(0)
        report["baseline"]=best
        report["baseline_test"]=evaluate(test,a.seed+300000)
        save(out/"best",best)
        opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.)
        rng=random.Random(a.seed)
        for step in range(1,a.steps+1):
            pool=chat["train"] if chat["train"] and step%4==0 else text["train"]
            ex=rng.choice(pool)
            ids,t,y=teacher(ex)
            # Fixed curriculum: 25% clean, 50% target shots, 25% stress.
            mode="clean" if step%4==0 else "sample"
            shots=a.stress_shots if step%4==3 else a.shots
            # Rotate mode independently of chat assignment.
            if chat["train"]:
                mode="clean" if step%5==0 else "sample"
                shots=a.stress_shots if step%5==4 else a.shots
            lr=a.lr_end+(a.lr-a.lr_end)*.5*(1+math.cos(math.pi*(step-1)/max(1,a.steps-1)))
            for group in opt.param_groups: group["lr"]=lr
            opt.zero_grad(set_to_none=True)
            nll,_,kl,agree,hinge=student(ex,ids,t,y,mode,a.seed+step,shots)
            reg=torch.stack([(p-x).square().mean() for p,x in zip(params,initial,strict=True)]).mean()
            objective=nll+a.kl_weight*kl+a.margin_weight*hinge+a.reg_weight*reg
            if not torch.isfinite(objective): raise RuntimeError("Nonfinite objective")
            objective.backward()
            grads=[p for p in params if p.grad is not None]
            if not grads or any(not torch.isfinite(p.grad).all() for p in grads): raise RuntimeError("Invalid gradients")
            torch.nn.utils.clip_grad_norm_(grads,1.)
            opt.step()
            if step==1 or step%10==0:
                print("TRAIN",step,"/",a.steps,mode,shots,"NLL",float(nll.detach()),"KL",float(kl.detach()),flush=True)
            if step%a.eval_every==0 or step==a.steps:
                row=validation(step)
                if (not row["gate_passed"],row["score"])<(not best["gate_passed"],best["score"]-1e-7):
                    best=row; save(out/"best",best)
                report["selected"]=best; dump(out/"report.json",report)
        b,c,_=checked_state(model,out/"best",a.device)
        bank.load_state_dict(b.state_dict()); cal.load_state_dict(c.state_dict())
        report["selected"]=best
        report["final_test"]=evaluate(test,a.seed+300000)
        save(out/"final",best)
        report["candidate_sha256"]=sha256(out/"final"/"candidate.safetensors")
        report["quality_gate_passed"]=best["gate_passed"]
        report["fine_tuned_checkpoint_selected"]=best["step"]>0
        report["status"]="COMPLETE" if best["gate_passed"] else "QUALITY_FAILED"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            z.write(out/"report.json","report.json")
            for f in (out/"final").glob("*"):
                if f.is_file(): z.write(f,"final/"+f.name)
        print("STATUS",report["status"],out,flush=True)
    if report["status"]=="QUALITY_FAILED": raise SystemExit(2)

if __name__=="__main__": main()
