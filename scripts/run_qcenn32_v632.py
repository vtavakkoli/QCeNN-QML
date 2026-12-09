#!/usr/bin/env python
"""V6.3.2 training/distillation and frozen held-out evaluation.
The teacher and optimizer are offline classical tools, never inference fallbacks.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

from qcenn_qml.qcoherent_student import Config,Student,audit
from run_qcenn32_v63_coherent import dump

VERSION="qcenn32-v6.3.2-coherent-recurrent-student"
MODEL="Qwen/Qwen3.5-0.8B"
REV="2fc06364715b967f1860aea9cf38778875588b17"
def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fresh(path):
    path=Path(path); path.mkdir(parents=True,exist_ok=False); return path

def corpus(a,cfg):
    from transformers import AutoTokenizer
    from qcenn_qml.qwen35_fast_eval import dataset_files,read_rows,WIKITEXT_REVISION
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    freq=Counter(); splits={}; manifest={}
    n=2+cfg.steps
    for split,count in (("train",a.train_examples),("validation",a.val_examples),("test",a.test_examples)):
        paths,meta=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/"+split+"-",".parquet",WIKITEXT_REVISION)
        rows=[r["text"] for r in read_rows(paths) if r["text"] and r["text"].strip()]
        candidates=[]
        for start in range(0,len(rows),128):
            encoded=tok(rows[start:start+128],add_special_tokens=False)["input_ids"]
            for j,ids in enumerate(encoded):
                if split=="train": freq.update(ids)
                for i in range(0,len(ids)-n+1,n):
                    candidates.append((start+j,i,ids[i:i+n]))
        if len(candidates)<count: raise RuntimeError("Insufficient nonoverlapping corpus windows")
        rng=random.Random(str(a.seed)+":"+split)
        selected=rng.sample(candidates,count)
        splits[split]=[{"row":r,"offset":i,"ids":ids} for r,i,ids in selected]
        manifest[split]={**meta,"nonoverlapping_window_population":len(candidates),"selected_examples":count}
    for x in tok.all_special_ids: freq.pop(x,None)
    ids=[i for i,n in sorted(freq.items(),key=lambda z:(-z[1],z[0]))[:cfg.vocab-1]]
    if len(ids)!=cfg.vocab-1: raise RuntimeError("Insufficient training vocabulary")
    vocab=[None]+ids
    names=["<OTHER>"]+[tok.decode([x],clean_up_tokenization_spaces=False) for x in ids]
    mapping={x:j for j,x in enumerate(vocab) if x is not None}
    for rows in splits.values():
        for r in rows: r["codes"]=[mapping.get(x,0) for x in r["ids"]]
    return vocab,names,splits,manifest

def synthetic(a,cfg):
    # Explicitly labeled smoke data: predictable cyclic continuation.
    rng=random.Random(a.seed)
    splits={}
    for split,count in (("train",a.train_examples),("validation",a.val_examples),("test",a.test_examples)):
        rows=[]
        for i in range(count):
            x=rng.randrange(1,cfg.vocab); y=rng.randrange(1,cfg.vocab)
            z=[x,y]
            for _ in range(cfg.steps): z.append(1+(z[-1]+z[-2]-1)%(cfg.vocab-1))
            rows.append({"row":i,"offset":0,"ids":z,"codes":z})
        splits[split]=rows
    return [None]+list(range(1,cfg.vocab)),["<OTHER>"]+[str(i) for i in range(1,cfg.vocab)],splits,{"synthetic":True}

@torch.inference_mode()
def teacher(rows,vocab,a,parent):
    from run_qcenn32_v63 import load_parent,TrainBackend,scoped_qfull,verify_scoped_routes,ALL_LAYERS
    ns=SimpleNamespace(parent=str(parent),device=a.teacher_device,threads=a.threads,seed=a.seed)
    _,conf,_,name,tok,model,bank,cal=load_parent(ns)
    if name!="v622": raise RuntimeError("Expected verified V6.2.2 teacher")
    keep=torch.tensor(vocab[1:],dtype=torch.long,device=ns.device)
    probs=[]; tick=time.perf_counter()
    for i,r in enumerate(rows):
        ids=torch.tensor([r["ids"]],device=ns.device,dtype=torch.long)
        backend=TrainBackend(shots=ns.shots,noise=0.,seed=a.seed+i,device=ns.device,
            block=128,integer_block=ns.integer_block,integer_bits=ns.integer_bits,moment_shots=ns.moment_shots)
        with scoped_qfull(model,bank,cal,backend,ALL_LAYERS):
            z=model(input_ids=ids,use_cache=False,logits_to_keep=0).logits[0,1:-1].float()
        verify_scoped_routes(backend,ALL_LAYERS)
        p=z.softmax(-1).index_select(-1,keep)
        q=torch.cat([(1-p.sum(-1,keepdim=True)).clamp_min(0),p],dim=-1)
        probs.append((q/q.sum(-1,keepdim=True)).cpu().numpy())
        if (i+1)%32==0: print("TEACHER",i+1,"/",len(rows),flush=True)
    identity={"parent_model":name,"candidate_sha256":conf["candidate_sha256"],
        "base_revision":conf["base_revision"],"classical_emulated_teacher":True,
        "examples":len(rows),"seconds":time.perf_counter()-tick}
    del model,bank,cal,tok
    if str(ns.device).startswith("cuda"): torch.cuda.empty_cache()
    return np.stack(probs),identity

def prepare(a):
    out=fresh(a.output_dir); cfg=Config(a.bits,a.memory,2,a.rounds)
    vocab,names,splits,manifest=synthetic(a,cfg) if a.synthetic else corpus(a,cfg)
    info={"version":VERSION,"config":vars(cfg),"vocab_ids":vocab,"vocab_text":names,
          "splits":splits,"dataset":manifest,"seed":a.seed,"synthetic":a.synthetic,
          "vocabulary_policy":"top training-only tokenizer IDs plus OTHER; all split windows retained",
          "teacher":None,"tokenizer":{"model":MODEL,"revision":REV}}
    if a.teacher_examples:
        if a.synthetic or not a.parent: raise ValueError("Real teacher requires verified --parent")
        n=min(a.teacher_examples,len(splits["train"]))
        p,ident=teacher(splits["train"][:n],vocab,a,a.parent)
        np.savez(out/"teacher-train.npz",indices=np.arange(n),probabilities=p)
        info["teacher"]={**ident,"path":str(Path(a.parent).resolve()),
                         "sha256":sha(out/"teacher-train.npz"),"split":"train"}
    dump(out/"data.json",info)
    print("PREPARED",out,"data_sha256",sha(out/"data.json"),flush=True)

def load_data(root):
    root=Path(root); data=read(root/"data.json")
    if data["version"]!=VERSION: raise RuntimeError("Version mismatch")
    cfg=Config(**data["config"])
    if len(data["vocab_ids"])!=cfg.vocab or data["vocab_ids"][0] is not None:
        raise RuntimeError("Vocabulary contract")
    for rows in data["splits"].values():
        if not rows or any(len(r["codes"])!=2+cfg.steps or
                any(not 0<=x<cfg.vocab for x in r["codes"]) for r in rows):
            raise RuntimeError("Invalid corpus windows")
    return data,cfg,sha(root/"data.json")

def arrays(rows,device="cpu"):
    arr=torch.tensor([r["codes"] for r in rows],device=device,dtype=torch.long)
    return arr[:,:2],arr[:,2:]

def metrics(prob,targets):
    p=np.asarray(prob,dtype=np.float64); y=np.asarray(targets)
    if p.shape[:-1]!=y.shape or not np.isfinite(p).all() or np.max(np.abs(p.sum(-1)-1))>2e-4:
        raise RuntimeError("Invalid probability distribution")
    chosen=np.take_along_axis(p,y[...,None],axis=-1)[...,0]
    loss=-np.log(np.clip(chosen,1e-12,1))
    pred=p.argmax(-1); known=y!=0
    def subset(mask,values): return float(values[mask].mean()) if mask.any() else None
    nll=float(loss.mean())
    conditional=-np.log(np.clip(chosen/np.maximum(1-p[...,0],1e-12),1e-12,1))
    return {"examples":len(y),"predictions":int(y.size),"nll":nll,"perplexity":math.exp(nll),
            "accuracy":float((pred==y).mean()),"sequence_accuracy":float((pred==y).all(-1).mean()),
            "per_position_nll":loss.mean(0).tolist(),"known_target_fraction":float(known.mean()),
            "known_target_count":int(known.sum()),"known_target_nll":subset(known,loss),
            "known_target_accuracy":subset(known,pred==y),
            "conditional_known_nll":subset(known,conditional),
            "conditional_known_accuracy":subset(known,p[...,1:].argmax(-1)+1==y),
            "known_pair_fraction":float(known.all(-1).mean()),
            "predicted_other_fraction":float((pred==0).mean())}

@torch.no_grad()
def predict(m,rows,batch,device):
    x,y=arrays(rows,device); out=[]
    for i in range(0,len(x),batch):
        out.append(m(x[i:i+batch],y[i:i+batch]).cpu().numpy())
    return np.concatenate(out),y.cpu().numpy()

def baselines(train,rows,vocab):
    uni=np.full(vocab,.5)
    big=np.zeros((vocab,vocab)); tri=np.zeros((vocab,vocab,vocab))
    for r in train:
        z=r["codes"]
        for t in range(2,len(z)):
            a,b,c=z[t-2:t+1]; uni[c]+=1; big[b,c]+=1; tri[a,b,c]+=1
    uni/=uni.sum()
    big=(big+8*uni)/(big.sum(-1,keepdims=True)+8)
    tri=(tri+8*big[None,:,:])/(tri.sum(-1,keepdims=True)+8)
    x,y=arrays(rows)
    z=np.concatenate((x.numpy(),y.numpy()),axis=1)
    return {name:np.asarray([[fn(r[t-2],r[t-1]) for t in range(2,len(r))] for r in z])
            for name,fn in (("unigram",lambda a,b:uni),("bigram",lambda a,b:big[b]),
                           ("trigram",lambda a,b:tri[a,b]))}

def save_angles(path,m):
    np.savez(path,**{n:p.detach().cpu().numpy() for n,p in m.named_parameters()})

def restore(path,cfg,device):
    m=Student(cfg).to(device)
    with np.load(path,allow_pickle=False) as f:
        state={k:torch.from_numpy(f[k]).to(device) for k in f.files}
    m.load_state_dict(state,strict=True)
    return m

def train(a):
    out=fresh(a.output_dir); data,cfg,h=load_data(a.data)
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    m=Student(cfg).to(a.device); opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    rows=data["splits"]["train"]; val=data["splits"]["validation"]
    x,y=arrays(rows,a.device)
    _,val_y=arrays(val)
    val_unigram=metrics(baselines(rows,val,cfg.vocab)["unigram"],val_y.numpy())
    teachers=None; mask=None
    if data["teacher"] is not None:
        f=Path(a.data)/"teacher-train.npz"
        if sha(f)!=data["teacher"]["sha256"]: raise RuntimeError("Teacher hash mismatch")
        with np.load(f,allow_pickle=False) as z:
            p,ix=z["probabilities"],z["indices"]
        if p.shape!=(len(ix),cfg.steps,cfg.vocab) or not np.isfinite(p).all() or (p<0).any() or np.max(abs(p.sum(-1)-1))>1e-5 or len(set(ix.tolist()))!=len(ix) or min(ix)<0 or max(ix)>=len(x):
            raise RuntimeError("Invalid training-only distillation targets")
        teachers=torch.zeros(len(x),cfg.steps,cfg.vocab,device=a.device)
        mask=torch.zeros(len(x),dtype=torch.bool,device=a.device)
        teachers[ix]=torch.from_numpy(p).to(a.device); mask[ix]=True
    report={"version":VERSION,"status":"RUNNING","data_sha256":h,"config":vars(cfg),
            "seed":a.seed,"lr":a.lr,"steps":a.steps,"batch":a.batch,
            "teacher_weight":a.teacher_weight,"known_weight":a.known_weight,"training_semantics":"classical gradient optimization of exact unitary branch probabilities",
            "parameters":sum(p.numel() for p in m.parameters()),"history":[],"best":None,
            "validation_unigram":val_unigram,"selection_metric":"validation quality gates then bucket NLL + 0.25 conditional known NLL"}
    tick=time.perf_counter()
    def validate(step):
        p,t=predict(m,val,a.batch,a.device); q=metrics(p,t); q["step"]=step
        known=q["conditional_known_nll"]
        u=val_unigram["conditional_known_nll"]
        q["score"]=q["nll"]+.25*(known if known is not None else math.log(cfg.vocab))
        q["validation_gates_pass"]=q["nll"]+.01<=val_unigram["nll"] and known is not None and u is not None and known+.01<=u
        report["history"].append(q)
        rank=lambda row:(not row["validation_gates_pass"],row["score"])
        if report["best"] is None or rank(q)<rank(report["best"]):
            report["best"]=q; save_angles(out/"angles.npz",m)
            report["angles_sha256"]=sha(out/"angles.npz")
        dump(out/"report.json",report)
        print("VALIDATION",step,"NLL",q["nll"],"best",report["best"]["nll"],flush=True)
    try:
        validate(0)
        for step in range(1,a.steps+1):
            ix=torch.tensor(rng.integers(len(x),size=a.batch),device=a.device)
            prob=m(x[ix],y[ix])
            logp=prob.clamp_min(1e-12).log()
            loss=-logp.gather(-1,y[ix].unsqueeze(-1)).mean()
            # Preserve predictive discrimination among actual retained tokens;
            # OTHER still participates in the ordinary full bucket NLL.
            known=y[ix]!=0
            if known.any() and a.known_weight:
                conditional=logp-logp[...,1:].logsumexp(-1,keepdim=True)
                loss=loss-a.known_weight*conditional.gather(-1,y[ix].unsqueeze(-1)).squeeze(-1)[known].mean()
            if teachers is not None and mask[ix].any():
                sel=mask[ix]
                loss=loss-a.teacher_weight*(teachers[ix][sel]*logp[sel]).sum(-1).mean()
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
            if not torch.isfinite(norm): raise RuntimeError("Nonfinite gradient")
            opt.step()
            if step%a.eval_interval==0 or step==a.steps: validate(step)
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick; dump(out/"report.json",report)
        print("STATUS",report["status"],out,flush=True)

def measured(m,rows,vocab,root,a):
    from qiskit_aer import AerSimulator
    from qiskit import qpy
    c=m.cfg; V=c.vocab
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=a.threads,
                     max_parallel_experiments=1,max_parallel_shots=1,
                     matrix_product_state_truncation_threshold=1e-16,
                     mps_sample_measure_algorithm="mps_apply_measure")
    pairs=Counter(); totals=Counter(); raw=[]; tv=[]; timing=[]
    exact_repeat=[]; exact_entropy=[]; sampled_nll=[]; sampled_correct=[]
    context_conditioned_second_shots=0; observed_known_pairs=observed_repeat=0
    saved=set()
    for j,r in enumerate(rows):
        x=r["codes"][:2]; y=r["codes"][2:]
        qc=m.circuit(x); resources=audit(qc,c.steps*c.bits)
        if j==0:
            with (root/"representative.qpy").open("wb") as stream: qpy.dump(qc,stream)
        tick=time.perf_counter()
        res=sim.run(qc,shots=a.shots,seed_simulator=a.seed+j).result()
        elapsed=time.perf_counter()-tick; timing.append(elapsed)
        if not res.success: raise RuntimeError(str(res.status))
        counts=res.get_counts(); joint=np.zeros((V,V),dtype=np.int64)
        for key,n in counts.items():
            code=int(key.replace(" ",""),2); f=code&(V-1); s=code>>c.bits
            if s>=V: raise RuntimeError("Invalid measured code")
            joint[f,s]+=n; pairs[(f,s)]+=n
            totals[f]+=n; totals[s]+=n
        if joint.sum()!=a.shots: raise RuntimeError("Shot total mismatch")
        expected=m.joint_two(torch.tensor(x,device=a.device)).cpu().numpy()
        expected=expected/expected.sum()
        empirical=joint/a.shots
        tv.append([float(np.abs(empirical.sum(1)-expected.sum(1)).sum()/2),
                   float(np.abs(empirical.sum(0)-expected.sum(0)).sum()/2)])
        exact_repeat.append(float(np.trace(expected)))
        exact_entropy.append(float(-(expected*np.log2(np.clip(expected,1e-30,1))).sum()))
        fcounts=joint.sum(1); scounts=joint[y[0]]
        context_conditioned_second_shots+=int(scounts.sum()>0)
        for cnt,correct in ((fcounts,y[0]),(scounts,y[1])):
            # Explicit Laplace-smoothed measurement estimator, including
            # zero-shot conditional contexts (not an exact-probability fallback).
            sampled_nll.append(-math.log((int(cnt[correct])+.5)/(int(cnt.sum())+.5*V)))
            sampled_correct.append(int(cnt.argmax()==correct) if cnt.sum() else 0)
        observed_known_pairs+=int(all(y))
        observed_repeat+=int(all(y) and y[0]==y[1])
        entry={"example":j,"row":r["row"],"offset":r["offset"],"context_codes":x,
               "gold_codes":y,"counts":counts,"shots":a.shots,"seconds":elapsed,
               "marginal_tv":tv[-1],"resources":resources}
        raw.append(entry)
        with (root/"measured-counts.jsonl").open("a") as stream: stream.write(json.dumps(entry)+"\n")
        if (j+1)%8==0 or j+1==len(rows): print("AER",j+1,"/",len(rows),flush=True)
    n=len(rows)*a.shots; known_pairs=sum(k for (f,s),k in pairs.items() if f and s)
    distinct_known=sum(1 for (f,s) in pairs if f and s)
    rep=sum(k for (f,s),k in pairs.items() if f==s)
    known_rep=sum(k for (f,s),k in pairs.items() if f and f==s)
    observed_rate=observed_repeat/max(1,observed_known_pairs)
    mean_tv=float(np.mean(tv))
    gate={"distinct_known_tokens":len([k for k in totals if k])>=min(8,V-1),
          "distinct_known_pairs":distinct_known>=min(16,(V-1)**2),
          "known_pair_coverage":known_pairs/n>=.5*observed_known_pairs/len(rows) and known_pairs>0,
          "known_pair_repetition":known_pairs>0 and known_rep/known_pairs<=max(.20,observed_rate+.10),
          "marginal_sampling_agreement":mean_tv<=min(.5,2*math.sqrt(V/a.shots)),
          "measured_context_count":len(rows)>=32}
    return {"examples":len(rows),"shots_per_example":a.shots,"total_shots":n,
            "logical_qubits":c.width,"sampled_nll_laplace_half":float(np.mean(sampled_nll)),
            "sampled_perplexity_laplace_half":math.exp(float(np.mean(sampled_nll))),
            "sampled_teacher_forced_accuracy":float(np.mean(sampled_correct)),
            "second_token_conditioning_coverage":context_conditioned_second_shots/len(rows),
            "distinct_sequences":len(pairs),"distinct_known_sequences":distinct_known,
            "distinct_known_tokens":len([k for k in totals if k]),
            "known_pair_fraction":known_pairs/n,"observed_known_pair_fraction":observed_known_pairs/len(rows),
            "repetition_rate":rep/n,"known_pair_repetition":known_rep/max(1,known_pairs),
            "observed_known_pair_repetition":observed_rate,
            "aggregate_sequence_entropy_bits":-sum(k/n*math.log2(k/n) for k in pairs.values()),
            "mean_exact_joint_entropy_bits":float(np.mean(exact_entropy)),
            "mean_exact_repetition_probability":float(np.mean(exact_repeat)),
            "mean_marginal_total_variation":mean_tv,
            "mean_circuit_seconds":float(np.mean(timing)),"total_simulator_seconds":sum(timing),
            "example_sequences":[{"codes":[f,s],"text":[vocab[f],vocab[s]],"count":k} for (f,s),k in pairs.most_common(24)],
            "gates":gate,"gate_passed":all(gate.values()),"physical_qpu":False,
            "quantum_circuit_simulation":True,"intermediate_readouts":0}

def test(a):
    out=fresh(a.output_dir); data,cfg,h=load_data(a.data)
    trials=[]
    for path in a.trials:
        root=Path(path); r=read(root/"report.json")
        if r["status"]!="COMPLETE" or r["data_sha256"]!=h or r["config"]!=vars(cfg) or sha(root/"angles.npz")!=r["angles_sha256"]:
            raise RuntimeError("Incomplete or mismatched trial: "+str(root))
        trials.append(((not r["best"]["validation_gates_pass"],r["best"]["score"]),str(root),r))
    _,name,winner=min(trials,key=lambda t:(t[0],t[1]))
    m=restore(Path(name)/"angles.npz",cfg,a.device); m.eval()
    save_angles(out/"selected-angles.npz",m)
    # Freeze validation-only selection before reading/evaluating test labels.
    report={"version":VERSION,"status":"RUNNING","config":vars(cfg),"data_sha256":h,
            "selection":"validation quality gates then bucket NLL + 0.25 conditional known NLL; no test selection",
            "selected_trial":name,"selected_angles_sha256":sha(out/"selected-angles.npz"),
            "validation_trials":[{"path":n,"best":r["best"]} for _,n,r in trials],
            "teacher":data["teacher"],"synthetic":data["synthetic"],"physical_qpu":False,
            "full_qwen_model":False,"training":"classical gradient descent; offline teacher only",
            "inference":"unitary circuit with terminal generated-token measurement",
            "metric_scope":"restricted bucketed language modeling; OTHER is not a token; not comparable to full-vocab Qwen perplexity"}
    dump(out/"report.json",report)
    try:
        rows=data["splits"]["test"]; prob,y=predict(m,rows,a.batch,a.device)
        base=baselines(data["splits"]["train"],rows,cfg.vocab)
        report["test"]={"student_exact":metrics(prob,y),**{n:metrics(p,y) for n,p in base.items()}}
        report["quality_gates"]={"test_predictions":y.size>=100,
            "known_predictions":report["test"]["student_exact"]["known_target_count"]>=100,
            "beats_unigram_nll":report["test"]["student_exact"]["nll"]+.01<=report["test"]["unigram"]["nll"],
            "beats_unigram_known_conditional_nll":(
                report["test"]["student_exact"]["conditional_known_nll"] is not None and
                report["test"]["unigram"]["conditional_known_nll"] is not None and
                report["test"]["student_exact"]["conditional_known_nll"]+.01<=report["test"]["unigram"]["conditional_known_nll"])}
        n=min(a.aer_examples,len(rows)); subset=rows[:n]
        if n:
            report["matched_measured_subset_exact"]={n:metrics(p[:len(subset)],y[:len(subset)]) for n,p in {"student":prob,**base}.items()}
            report["measured"]=measured(m,subset,data["vocab_text"],out,a)
        else:
            report["measured"]=None
        if a.teacher_test_examples:
            if not data["teacher"]: raise RuntimeError("Teacher evaluation requested without trained teacher")
            n=min(a.teacher_test_examples,len(rows))
            p,identity=teacher(rows[:n],data["vocab_ids"],a,data["teacher"]["path"])
            if identity["candidate_sha256"]!=data["teacher"]["candidate_sha256"]: raise RuntimeError("Teacher checkpoint changed")
            report["matched_teacher_subset"]={"teacher":metrics(p,y[:n]),"student":metrics(prob[:n],y[:n]),
                **{k:metrics(v[:n],y[:n]) for k,v in base.items()},"identity":identity}
        report["quality_gate_passed"]=not data["synthetic"] and all(report["quality_gates"].values()) and bool(report["measured"] and report["measured"]["gate_passed"])
        report["status"]="SMOKE_COMPLETE" if data["synthetic"] else ("QUALITY_PASS" if report["quality_gate_passed"] else "QUALITY_FAILED")
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        print("STATUS",report["status"],out,flush=True)
    return 0 if data["synthetic"] or report["quality_gate_passed"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--bits",type=int,default=6); q.add_argument("--memory",type=int,default=6)
    q.add_argument("--rounds",type=int,default=2); q.add_argument("--synthetic",action="store_true")
    q.add_argument("--train-examples",type=int,default=4096); q.add_argument("--val-examples",type=int,default=512)
    q.add_argument("--test-examples",type=int,default=1024); q.add_argument("--teacher-examples",type=int,default=0)
    q.add_argument("--parent"); q.add_argument("--teacher-device",default="cuda:0")
    q=sub.add_parser("train")
    q.add_argument("--data",required=True); q.add_argument("--device",default="cuda:0")
    q.add_argument("--steps",type=int,default=1024); q.add_argument("--eval-interval",type=int,default=128)
    q.add_argument("--batch",type=int,default=32); q.add_argument("--lr",type=float,default=.003)
    q.add_argument("--teacher-weight",type=float,default=.25)
    q.add_argument("--known-weight",type=float,default=.5)
    q=sub.add_parser("test")
    q.add_argument("--data",required=True); q.add_argument("--trials",nargs="+",required=True)
    q.add_argument("--device",default="cuda:0"); q.add_argument("--batch",type=int,default=32)
    q.add_argument("--aer-examples",type=int,default=64); q.add_argument("--shots",type=int,default=2048)
    q.add_argument("--teacher-test-examples",type=int,default=0); q.add_argument("--teacher-device",default="cuda:0")
    for q in sub.choices.values():
        q.add_argument("--output-dir",required=True); q.add_argument("--threads",type=int,default=8)
        q.add_argument("--seed",type=int,default=20261209)
    a=p.parse_args()
    if a.threads<1: p.error("Positive thread count")
    torch.set_num_threads(a.threads)
    if a.action=="prepare":
        if min(a.train_examples,a.val_examples,a.test_examples)<1 or a.teacher_examples<0: p.error("Invalid split sizes")
        prepare(a)
    elif a.action=="train":
        if min(a.steps,a.eval_interval,a.batch)<1 or not 0<a.lr<1 or min(a.teacher_weight,a.known_weight)<0: p.error("Invalid optimizer configuration")
        train(a)
    else:
        if min(a.batch,a.shots)<1 or min(a.aer_examples,a.teacher_test_examples)<0: p.error("Invalid test configuration")
        return test(a)
    return 0
if __name__=="__main__": raise SystemExit(main())
