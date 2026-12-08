#!/usr/bin/env python
"""V6.1 independently distill one QFull decoder block at a time, assemble,
jointly retrain, and evaluate against unmodified Qwen. No measured training
claim: gradients are through integer QAT and finite-shot surrogates.
"""
import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
import torch
from safetensors.torch import save_file, load_file
from qcenn_qml.qcenn32_v61 import (VERSION, ALL_LAYERS, checked_layers,
    scoped_qfull, verify_scoped_routes, TrainBackend)
from qcenn_qml.qwen35_hybrid import Bank, module_map
from qcenn_qml.qwen35_final import Calibration
from qcenn_qml.qwen35_extended import decoder_modules
from qcenn_qml.qwen35_fast_eval import calibration_windows, sha256
from run_qwen35_final import base, checked_state, dump, source, save_candidate
from run_qcenn32_v60 import windows as test_windows

V3_SHA="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451"

def parse_layers(s):
    out=[]
    for part in s.split(","):
        if "-" in part:
            a,b=map(int,part.split("-"))
            out.extend(range(a,b+1))
        else:
            out.append(int(part))
    return sorted(checked_layers(out))

@contextlib.contextmanager
def lock_stage(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

@contextlib.contextmanager
def capture(model,target):
    data={}
    def hook(i):
        def fn(m,inputs,out):
            x=out[0] if isinstance(out,(tuple,list)) else out
            if not torch.is_tensor(x): raise RuntimeError("Unexpected decoder output")
            data[i]=x.float()
        return fn
    handles=[decoder_modules(model)[i].register_forward_hook(hook(i)) for i in sorted(target)]
    try:
        yield data
    finally:
        for h in handles: h.remove()

def native(model,ids,target):
    with capture(model,target) as hidden:
        z=model(input_ids=ids,use_cache=False).logits[0].float()
    if set(hidden)!=set(target): raise RuntimeError("Missing native layer output")
    return z,hidden

def student(model,ids,bank,cal,target,a,seed,noise):
    backend=TrainBackend(shots=a.shots,noise=noise,seed=seed,device=str(ids.device),
        block=128,integer_block=a.integer_block,integer_bits=a.integer_bits,
        moment_shots=a.moment_shots)
    with capture(model,target) as hidden,scoped_qfull(model,bank,cal,backend,target):
        z=model(input_ids=ids,use_cache=False).logits[0].float()
    verify_scoped_routes(backend,target)
    if set(hidden)!=set(target): raise RuntimeError("Missing converted layer output")
    return z,hidden

def freeze_except(model,bank,cal,target):
    model.requires_grad_(False).eval()
    bank.requires_grad_(False); cal.requires_grad_(False)
    for i in target:
        bank.layers[str(i)].requires_grad_(True)
    for key,p in cal.gains.items():
        if key.split("_",1)[0].isdigit() and int(key.split("_",1)[0]) in target:
            p.requires_grad_(True)
    return [p for p in list(bank.parameters())+list(cal.parameters()) if p.requires_grad]

def initialize(model,a):
    # Every isolated experiment starts from the same immutable initialization.
    torch.manual_seed(a.seed)
    if a.init=="v3":
        bank,cal,c=checked_state(model,Path(a.v3_dir)/"training"/"final",a.device)
        if c["candidate_sha256"]!=V3_SHA:
            raise RuntimeError("Unexpected V3 initialization")
    else:
        bank=Bank(model,bits=4,rank=8,cap=16.,chunk=32).to(a.device)
        cal=Calibration(model).to(a.device)
    return bank,cal

def layer_state(bank,cal,i):
    return {**{"bank."+k:v for k,v in bank.state_dict().items() if k.startswith(f"layers.{i}.")},
        **{"cal."+k:v for k,v in cal.state_dict().items() if k.startswith(f"gains.{i}_")}}

def save_layer(root,bank,cal,i):
    state={k:v.detach().contiguous().cpu() for k,v in layer_state(bank,cal,i).items()}
    p=root/"candidate.safetensors"
    tmp=root/"candidate.tmp.safetensors"
    save_file(state,str(tmp)); tmp.replace(p)
    return sha256(p)

def load_layer(root,bank,cal,i,contract):
    r=json.loads((root/"report.json").read_text())
    p=root/"candidate.safetensors"
    if (r.get("status")!="COMPLETE" or r.get("version")!=VERSION or r.get("layer")!=i
            or r.get("contract")!=contract or sha256(p)!=r.get("candidate_sha256")):
        raise RuntimeError(f"Unverified/incompatible isolated layer {i}: {root}")
    state=load_file(str(p),device="cpu")
    expected=layer_state(bank,cal,i)
    if set(state)!=set(expected) or any(v.shape!=expected[k].shape or not torch.isfinite(v).all() for k,v in state.items()):
        raise RuntimeError(f"Invalid isolated tensor state {i}")
    with torch.no_grad():
        for k,v in state.items(): expected[k].copy_(v.to(expected[k]))
    return r

def tensor_ids(w,a):
    return torch.tensor([w],dtype=torch.long,device=a.device)

def objective(z,ref,h,rh,ids,a):
    lp=z[:-1].log_softmax(-1); tp=ref[:-1].log_softmax(-1)
    nll=-lp.gather(-1,ids[0,1:,None]).mean()
    kl=(tp.exp()*(tp-lp)).sum(-1).mean()
    hidden=torch.stack([(h[i]-rh[i]).square().sum()/rh[i].square().sum().clamp_min(1e-12) for i in h]).mean()
    return kl+a.hidden_weight*hidden+a.nll_weight*nll

def metrics(z,ref,h,rh,ids):
    z=z[:-1].float(); ref=ref[:-1].float()
    lp=z.log_softmax(-1); tp=ref.log_softmax(-1)
    y=ids[0,1:,None]; n=len(y)
    z1=z.argmax(-1); t1=ref.argmax(-1)
    top=z.topk(5,dim=-1).indices; rtop=ref.topk(5,dim=-1).indices
    tied=(ref.amax(-1)-ref.gather(-1,z1[:,None]).squeeze(-1)).abs()<=1e-6
    margins=ref.topk(2,dim=-1).values
    return {"predictions":n,"nll_sum":float(-lp.gather(-1,y).sum()),
        "native_nll_sum":float(-tp.gather(-1,y).sum()),
        "kl_sum":float((tp.exp()*(tp-lp)).sum()),
        "agreement":int((z1==t1).sum()),"tie_aware_agreement":int(tied.sum()),
        "native_exact_ties":int((margins[:,0]==margins[:,1]).sum()),
        "top5_overlap_sum":float((top[:,:,None]==rtop[:,None,:]).any(-1).float().sum()/5),
        "accuracy":int((z1==y[:,0]).sum()),"native_accuracy":int((t1==y[:,0]).sum()),
        "logit_sse":float((z-ref).square().sum()),"logit_energy":float(ref.square().sum()),
        "hidden":{str(i):{"sse":float((h[i]-rh[i]).square().sum()),
            "energy":float(rh[i].square().sum())} for i in h}}

def summarize(rows):
    n=sum(r["predictions"] for r in rows)
    def total(k): return sum(r[k] for r in rows)
    s={"windows":len(rows),"predictions":n,"nll":total("nll_sum")/n,
        "native_nll":total("native_nll_sum")/n,"teacher_kl":total("kl_sum")/n,
        "teacher_top1":total("agreement")/n,"tie_aware_teacher_top1":total("tie_aware_agreement")/n,
        "native_exact_ties":total("native_exact_ties"),"teacher_top5_overlap":total("top5_overlap_sum")/n,
        "next_token_accuracy":total("accuracy")/n,"native_next_token_accuracy":total("native_accuracy")/n,
        "teacher_logit_rmse":math.sqrt(total("logit_sse")/max(total("logit_energy"),1e-30))}
    s["delta_nll_vs_native"]=s["nll"]-s["native_nll"]
    s["perplexity"]=math.exp(s["nll"]); s["native_perplexity"]=math.exp(s["native_nll"])
    s["hidden_rmse_by_layer"]={i:math.sqrt(sum(r["hidden"][i]["sse"] for r in rows)/
        max(sum(r["hidden"][i]["energy"] for r in rows),1e-30)) for i in rows[0]["hidden"]}
    s["max_window_hidden_rmse"]=max(math.sqrt(v["sse"]/max(v["energy"],1e-30))
        for r in rows for v in r["hidden"].values())
    s["quality_failures"]=[k for k,bad in (
        ("teacher top1",s["teacher_top1"]<.95),
        ("teacher logit RMSE",s["teacher_logit_rmse"]>.05),
        ("native NLL increase",s["delta_nll_vs_native"]>.05),
        ("hidden-state RMSE",s["max_window_hidden_rmse"]>.05)) if bad]
    s["quality_gate_passed"]=not s["quality_failures"]
    if not all(math.isfinite(v) for v in s.values() if isinstance(v,float)):
        raise RuntimeError("Nonfinite evaluation")
    return s

@torch.no_grad()
def evaluate(model,bank,cal,target,seqs,a,noise=0.,seed_offset=100000):
    tick=perf_counter(); rows=[]
    for j,w in enumerate(seqs):
        ids=tensor_ids(w,a)
        ref,rh=native(model,ids,target)
        z,h=student(model,ids,bank,cal,target,a,a.seed+seed_offset+j,noise)
        rows.append(metrics(z,ref,h,rh,ids))
    s=summarize(rows); s["wall_seconds"]=perf_counter()-tick
    s["noise_surrogate"]=noise
    return s,rows

def validation(model,bank,cal,target,windows,a):
    clean,_=evaluate(model,bank,cal,target,windows,a)
    noisy,_=evaluate(model,bank,cal,target,windows,a,noise=a.noise,seed_offset=200000)
    def score(s):
        return s["teacher_kl"]+a.hidden_weight*sum(x*x for x in s["hidden_rmse_by_layer"].values())/len(target)+a.nll_weight*s["nll"]
    return {"clean":clean,"noisy":noisy,"score":.5*(score(clean)+score(noisy)),
        "both_gates_pass":clean["quality_gate_passed"] and noisy["quality_gate_passed"]}

def train(model,bank,cal,target,windows,a,steps,lr,root,report,save):
    params=freeze_except(model,bank,cal,target)
    if not params: raise RuntimeError("No replacement parameters")
    report["trainable_parameters"]=sum(p.numel() for p in params)
    best=validation(model,bank,cal,target,windows["validation"],a)
    best["step"]=0; report["history"]=[best]; report["best"]=best
    report["candidate_sha256"]=save()
    dump(root/"report.json",report)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    rng=random.Random(a.seed+min(target))
    order=list(range(len(windows["train"])))
    for step in range(1,steps+1):
        if (step-1)%len(order)==0: rng.shuffle(order)
        ids=tensor_ids(windows["train"][order[(step-1)%len(order)]],a)
        with torch.no_grad(): ref,rh=native(model,ids,target)
        opt.zero_grad(set_to_none=True)
        noise=a.noise*min(1.,step/max(1.,steps*.2))
        z,h=student(model,ids,bank,cal,target,a,a.seed+step,noise)
        loss=objective(z,ref,h,rh,ids,a)
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
        loss.backward()
        if not any(p.grad is not None for p in params) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
            raise RuntimeError("Invalid replacement gradients")
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Native backbone gradient leak")
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step==1 or step%10==0:
            print("TRAIN",sorted(target),step,"/",steps,"loss",float(loss.detach()),flush=True)
        if step%a.eval_every==0 or step==steps:
            row=validation(model,bank,cal,target,windows["validation"],a); row["step"]=step
            report["history"].append(row)
            if (not row["both_gates_pass"],row["score"])<(not best["both_gates_pass"],best["score"]):
                best=row; report["best"]=best; report["candidate_sha256"]=save()
            report["completed_steps"]=step
            dump(root/"report.json",report)
            print("VALIDATION",sorted(target),step,"score",row["score"],
                "clean top1",row["clean"]["teacher_top1"],"noisy top1",row["noisy"]["teacher_top1"],flush=True)
    report["completed_steps"]=steps
    return best

def common_contract(a,manifest,windows):
    import hashlib
    token_hash=hashlib.sha256(json.dumps(windows,separators=(",",":")).encode()).hexdigest()
    keys=("model","revision","seed","init","train_windows","val_windows","seq_len",
          "layer_steps","lr","eval_every","shots","moment_shots","integer_bits",
          "integer_block","noise","hidden_weight","nll_weight")
    import transformers
    repo=Path(__file__).resolve().parents[1]
    paths=[repo/"scripts"/n for n in ("train_qcenn32_v61.py","run_qwen35_final.py","run_qcenn32_v60.py")]
    paths += [repo/"src"/"qcenn_qml"/n for n in ("qcenn32_v61.py","qwen35_qfull.py","qwen35_hybrid.py","qwen35_final.py","qwen35_extended.py","qwen35_fast_eval.py")]
    return {"version":VERSION,"config":{k:getattr(a,k) for k in keys},
        "source_sha256":{str(p.relative_to(repo)):sha256(p) for p in paths},
        "runtime":{"torch":str(torch.__version__),"transformers":transformers.__version__},
        "init_sha256":V3_SHA if a.init=="v3" else None,
        "dataset":manifest,"train_validation_token_sha256":token_hash}

def layer_job(model,i,windows,contract,a,root):
    stage=root/f"layer-{i:02d}"
    with lock_stage(stage):
        bank,cal=initialize(model,a)
        if (stage/"report.json").exists():
            old=json.loads((stage/"report.json").read_text())
            if not a.resume: raise RuntimeError(f"Existing {stage}; use --resume")
            if old.get("contract")!=contract: raise RuntimeError("Cannot resume with changed contract")
            if old.get("status")=="COMPLETE":
                load_layer(stage,bank,cal,i,contract)
                print("SKIP verified completed layer",i,flush=True); return
        report={"version":VERSION,"status":"RUNNING","layer":i,"contract":contract,
            "native_other_layers":sorted(ALL_LAYERS-{i}),"converted_layers":[i],
            "native_backbone_frozen":True,"physical_qpu":False,"measured_training":False}
        tick=perf_counter()
        dump(stage/"report.json",report)
        try:
            train(model,bank,cal,{i},windows,a,a.layer_steps,a.lr,stage,report,
                  lambda:save_layer(stage,bank,cal,i))
            report["status"]="COMPLETE"
        except BaseException as e:
            report["status"]="FAILED"; report["error"]=str(e); raise
        finally:
            report["wall_seconds"]=perf_counter()-tick
            dump(stage/"report.json",report)
        print("LAYER_COMPLETE",i,report["best"]["clean"]["teacher_top1"],flush=True)

def save_joint(path,bank,cal,a,metrics,parents):
    save_candidate(path,bank,cal,a.shots,metrics)
    conf=json.loads((path/"candidate.json").read_text())
    conf.update(v61_version=VERSION,converted_layers=list(range(24)),
        native_embedding=True,native_final_norm=True,native_lm_head=True,
        integer_bits=a.integer_bits,integer_block=a.integer_block,
        layer_candidate_sha256=parents,training_semantics="classical QAT and finite-shot noise surrogate")
    dump(path/"candidate.json",conf)
    return conf["candidate_sha256"]

def joint_job(tok,model,windows,contract,a,root):
    stage=root/"joint"
    protocol={"steps":a.joint_steps,"lr":a.joint_lr,"test_windows":a.test_windows,"window_seed":a.window_seed}
    with lock_stage(stage):
        if (stage/"report.json").exists():
            old=json.loads((stage/"report.json").read_text())
            if not a.resume: raise RuntimeError("Existing joint run; use --resume")
            if old.get("contract")!=contract or old.get("joint_protocol")!=protocol:
                raise RuntimeError("Changed layer contract or joint protocol")
            if old.get("status")=="COMPLETE":
                _,_,conf=checked_state(model,stage/"final",a.device)
                if conf.get("candidate_sha256")!=old.get("candidate_sha256"):
                    raise RuntimeError("Final candidate mismatch")
                print("SKIP verified joint run",flush=True); return
        bank,cal=initialize(model,a)
        parents={}; isolated={}
        for i in sorted(ALL_LAYERS):
            r=load_layer(root/f"layer-{i:02d}",bank,cal,i,contract)
            parents[str(i)]=r["candidate_sha256"]
            isolated[str(i)]=r["best"]
        report={"version":VERSION,"status":"RUNNING","contract":contract,
            "isolated_layers":isolated,"layer_candidate_sha256":parents,"converted_layers":list(range(24)),
            "joint_steps":a.joint_steps,"joint_lr":a.joint_lr,"joint_protocol":protocol,
            "native_backbone_frozen":True,"native_embedding":True,"native_final_norm":True,"native_lm_head":True,
            "physical_qpu":False,"measured_training":False,"source":source()}
        tick=perf_counter()
        dump(stage/"report.json",report)
        try:
            report["assembled_sha256"]=save_joint(stage/"assembled",bank,cal,a,{"stage":"assembled"},parents)
            train(model,bank,cal,ALL_LAYERS,windows,a,a.joint_steps,a.joint_lr,stage,report,
                  lambda:save_joint(stage/"final",bank,cal,a,{"stage":"joint-best"},parents))
            # Only now open test data; never use test metrics for checkpoint choice.
            a.token_ids=None; a.windows=a.test_windows; a.shards=1; a.shard_index=0
            test,meta=test_windows(tok,a)
            seqs=[w for _,w in test]
            report["test_dataset"]=meta
            report["test"]={}
            for name in ("assembled","final"):
                b,c,conf=checked_state(model,stage/name,a.device)
                if conf.get("v61_version")!=VERSION: raise RuntimeError("Invalid V6.1 candidate")
                clean,rows=evaluate(model,b,c,ALL_LAYERS,seqs,a)
                noisy,noisy_rows=evaluate(model,b,c,ALL_LAYERS,seqs,a,noise=a.noise,seed_offset=300000)
                report["test"][name]={"candidate_sha256":conf["candidate_sha256"],
                    "clean":clean,"noisy":noisy,"clean_rows":rows,"noisy_rows":noisy_rows}
                dump(stage/"report.json",report)
            final=report["test"]["final"]
            report["candidate_sha256"]=final["candidate_sha256"]
            report["emulation_quality_gate_passed"]=final["clean"]["quality_gate_passed"] and final["noisy"]["quality_gate_passed"] and final["clean"]["predictions"]>=100
            report["measured_quality_gate_passed"]=False
            report["status"]="COMPLETE"
        except BaseException as e:
            report["status"]="FAILED"; report["error"]=str(e); raise
        finally:
            report["wall_seconds"]=perf_counter()-tick
            dump(stage/"report.json",report)
        print("JOINT_COMPLETE",json.dumps({k:v["clean"] for k,v in report["test"].items()}),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("layers","joint"),required=True)
    p.add_argument("--run-dir",required=True)
    p.add_argument("--layers",type=parse_layers,default=list(range(24)))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--init",choices=("fresh","v3"),default="fresh")
    p.add_argument("--v3-dir",default="results/qcenn24-qmemory-v3")
    p.add_argument("--train-windows",type=int,default=256)
    p.add_argument("--val-windows",type=int,default=16)
    p.add_argument("--test-windows",type=int,default=32)
    p.add_argument("--seq-len",type=int,default=32)
    p.add_argument("--layer-steps",type=int,default=128)
    p.add_argument("--joint-steps",type=int,default=256)
    p.add_argument("--eval-every",type=int,default=32)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--joint-lr",type=float,default=1e-4)
    p.add_argument("--hidden-weight",type=float,default=1.)
    p.add_argument("--nll-weight",type=float,default=.1)
    p.add_argument("--shots",type=int,default=65536)
    p.add_argument("--moment-shots",type=int,default=524288)
    p.add_argument("--integer-bits",type=int,choices=(4,5),default=5)
    p.add_argument("--integer-block",type=int,default=8)
    p.add_argument("--noise",type=float,default=.25)
    p.add_argument("--seed",type=int,default=20261220)
    p.add_argument("--window-seed",type=int,default=20261221)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if (min(a.threads,a.train_windows,a.val_windows,a.test_windows,a.layer_steps,a.joint_steps,
            a.eval_every,a.shots,a.moment_shots,a.integer_block)<1 or not 2<=a.seq_len<=128
            or a.threads>len(os.sched_getaffinity(0)) or min(a.lr,a.joint_lr)<=0
            or min(a.hidden_weight,a.nll_weight,a.noise)<0
            or not all(math.isfinite(x) for x in (a.lr,a.joint_lr,a.hidden_weight,a.nll_weight,a.noise))):
        p.error("Invalid training budget")
    torch.backends.cuda.matmul.allow_tf32=False
    tok,model=base(a)
    module_map(model)
    if any(p.requires_grad for p in model.parameters()): raise RuntimeError("Native model must be frozen")
    wins,manifest=calibration_windows(tok,a)
    contract=common_contract(a,manifest,wins)
    root=Path(a.run_dir)
    if a.mode=="layers":
        for i in a.layers:
            layer_job(model,i,wins,contract,a,root)
    else:
        joint_job(tok,model,wins,contract,a,root)

if __name__=="__main__": main()
