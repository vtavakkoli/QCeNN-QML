#!/usr/bin/env python
"""Train, evaluate, measure and export the complete QCeNN-Qwen research candidate.

All training/evaluation uses the expectation emulator or a Gaussian finite-shot
surrogate; only the measure subcommand executes Qiskit circuits. Stages never
silently downgrade to another backend. Base weights remain frozen.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

import torch
from safetensors.torch import save_file
from qcenn_qml.qwen35_attention import save_report
from qcenn_qml.qwen35_fast_eval import (
    load_model, calibration_windows, dataset_files, read_rows, WIKITEXT_REVISION, sha256,
)
from qcenn_qml.qwen35_hybrid import load_bank, hybrid_kernel
from qcenn_qml.qwen35_final import Calibration, ExpectationBackend, converted, load_state, FAMILIES
from qcenn_qml.qwen35_measured import REFERENCE_SHA,REFERENCE_REV,required_circuits

ROOT=Path(__file__).resolve().parents[1]
MODEL="Qwen/Qwen3.5-0.8B"
STAGES=tuple((name,FAMILIES[:i+1]) for i,name in enumerate(FAMILIES))+(("joint",FAMILIES),)


def dump(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fresh(path):
    path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()): raise FileExistsError(f"Use a fresh directory: {path}")
    return path


def source():
    from qcenn_qml.recurrent_mnist import provenance
    import transformers
    return {"source":provenance(),"runtime":{"python":sys.version,"torch":torch.__version__,
        "transformers":transformers.__version__}}


def base(args):
    args.model=MODEL; args.revision=REFERENCE_REV
    return load_model(args)[:2]


def reference(model,args):
    path=Path(args.checkpoint).resolve()
    if not path.is_file() or sha256(path)!=REFERENCE_SHA:
        raise RuntimeError("Expected original trained.pt and exact SHA256")
    return load_bank(model,path,MODEL,REFERENCE_REV,args.device)


def save_candidate(path,bank,cal,shots,metrics):
    path.mkdir(parents=True,exist_ok=True)
    state={**{"bank."+k:v.detach().contiguous().cpu() for k,v in bank.state_dict().items()},
           **{"cal."+k:v.detach().contiguous().cpu() for k,v in cal.state_dict().items()}}
    tmp=path/"candidate.tmp.safetensors"
    save_file(state,str(tmp))
    tmp.replace(path/"candidate.safetensors")
    dump(path/"candidate.json",{"format":1,"base_model":MODEL,"base_revision":REFERENCE_REV,
        "reference_checkpoint_sha256":REFERENCE_SHA,"bank_options":bank.options(),"training_shots":shots,
        "candidate_sha256":sha256(path/"candidate.safetensors"),"metrics":metrics,
        "families":list(FAMILIES),"parameters":sum(x.numel() for x in state.values()),
        "classical_expectation_emulator":True,"quantum_training":False})


def checked_state(model,path,device):
    config=read(path/"candidate.json")
    if config["base_revision"]!=REFERENCE_REV or config["reference_checkpoint_sha256"]!=REFERENCE_SHA or sha256(path/"candidate.safetensors")!=config["candidate_sha256"]:
        raise RuntimeError("Candidate manifest mismatch")
    bank,cal,config=load_state(model,path,device)
    return bank,cal,config


def forward(model,ids,bank=None,cal=None,families=None,shots=1048576,noise=0.,seed=42,keep=0):
    if bank is None: ctx=contextlib.nullcontext()
    elif families is None: ctx=hybrid_kernel(model,bank,sorted(bank.full+bank.delta),{})
    else:
        ctx=converted(model,bank,cal,ExpectationBackend(shots,noise,seed,str(ids.device)),families)
    with ctx:
        return model(input_ids=ids,use_cache=False,logits_to_keep=keep).logits[0].float()


def metrics(student,teacher,targets):
    lp=student.log_softmax(-1); tp=teacher.log_softmax(-1)
    nll=-lp.gather(-1,targets).mean()
    kl=(tp.exp()*(tp-lp)).sum(-1).mean()
    agree=(tp.argmax(-1)==lp.argmax(-1)).float().mean()
    return nll,kl,agree


def training(args):
    out=fresh(Path(args.run_dir)/"training")
    tok,model=base(args); bank=reference(model,args)
    cal=Calibration(model).to(args.device)
    windows,manifest=calibration_windows(tok,args)
    steps=[int(x) for x in args.steps.split(",")]
    if len(steps)!=len(STAGES) or min(steps)<1: raise ValueError("Provide six positive stage step counts")
    report={"status":"RUNNING",**source(),"base_model":MODEL,"base_revision":REFERENCE_REV,
        "configuration":{k:v for k,v in vars(args).items() if k not in ("func","checkpoint")},
        "dataset_manifest":manifest,"trainable_parameters":sum(p.numel() for p in list(bank.parameters())+list(cal.parameters())),
        "backbone_frozen":True,"measured_circuits":0,"history":[],"stage_best":{},
        "objective":"NLL + KL_weight * native_teacher_KL + gain_regularization; validation NLL selection",
        "noise":"Gaussian surrogate using signed-overlap/Bernoulli variance; not physical QPU noise"}
    save_report(out,report)
    save_candidate(out/"initial",bank,cal,args.shots,{"stage":"initial"})
    rng=random.Random(args.seed)
    params=list(bank.parameters())+list(cal.parameters())
    bank.requires_grad_(True); cal.requires_grad_(True)
    @torch.no_grad()
    def validate(stage,step,families):
        sums={"mean_nll":0.,"noisy_nll":0.,"mean_kl":0.,"noisy_kl":0.,"noisy_agreement":0.}
        for j,w in enumerate(windows["validation"]):
            ids=torch.tensor([w],device=args.device)
            targets=ids[0,1:,None]
            native=forward(model,ids)[:-1]
            for mode,noise in (("mean",0.),("noisy",1.)):
                z=forward(model,ids,bank,cal,families,args.shots,noise,args.seed+90000+j)[:-1]
                nll,kl,agree=metrics(z,native,targets)
                sums[mode+"_nll"]+=float(nll); sums[mode+"_kl"]+=float(kl)
                if noise: sums["noisy_agreement"]+=float(agree)
        row={k:v/len(windows["validation"]) for k,v in sums.items()}
        row.update(stage=stage,step=step,families=list(families))
        row["selection_nll"]=(row["mean_nll"]+row["noisy_nll"])/2
        if not all(math.isfinite(v) for v in row.values() if isinstance(v,float)): raise RuntimeError("Nonfinite validation")
        report["history"].append(row); save_report(out,report)
        print("VALIDATION",json.dumps(row),flush=True)
        return row
    try:
        for index,((stage,families),count) in enumerate(zip(STAGES,steps,strict=True)):
            # Every stage starts from the best preceding stage; the current
            # stage can retain step zero if training worsens validation.
            best=validate(stage,0,families); target=out/stage
            save_candidate(target,bank,cal,args.shots,best)
            opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
            order=list(range(len(windows["train"])))
            stale=0
            for step in range(1,count+1):
                if (step-1)%len(order)==0: rng.shuffle(order)
                ids=torch.tensor([windows["train"][order[(step-1)%len(order)]]],device=args.device)
                targets=ids[0,1:,None]
                with torch.no_grad(): teacher=forward(model,ids)[:-1]
                # Ramp to target finite-shot variance in the first 20%.
                ramp=min(1.,step/max(1,count*.2))
                lr=args.lr_end+(args.lr-args.lr_end)*.5*(1+math.cos(math.pi*(step-1)/max(1,count-1)))
                for group in opt.param_groups: group["lr"]=lr
                opt.zero_grad(set_to_none=True)
                z=forward(model,ids,bank,cal,families,args.shots,ramp,args.seed+index*1000000+step)[:-1]
                nll,kl,agree=metrics(z,teacher,targets)
                penalty=torch.stack([p.square().mean() for p in cal.parameters()]).mean()
                objective=nll+args.kl_weight*kl+args.gain_reg*penalty
                if not torch.isfinite(objective): raise RuntimeError("Nonfinite objective")
                objective.backward()
                grads=[p for p in params if p.grad is not None]
                if not grads or any(not torch.isfinite(p.grad).all() for p in grads): raise RuntimeError("Invalid gradients")
                torch.nn.utils.clip_grad_norm_(grads,1.)
                opt.step()
                if step==1 or step%args.log_every==0:
                    print("TRAIN",stage,step,"/",count,"NLL",float(nll.detach()),"KL",float(kl.detach()),"noise",ramp,flush=True)
                if step%args.eval_every==0 or step==count:
                    row=validate(stage,step,families)
                    if row["selection_nll"]<best["selection_nll"]-1e-6:
                        best=row; save_candidate(target,bank,cal,args.shots,best); stale=0
                    else: stale+=1
                    report["stage_best"][stage]=best
                    if args.patience and stale>=args.patience: break
            b,c,_=checked_state(model,target,args.device)
            bank.load_state_dict(b.state_dict()); cal.load_state_dict(c.state_dict())
            del b,c,opt
            report["stage_best"][stage]=best
            report.setdefault("completed_steps",{})[stage]=step
            save_report(out,report)
        save_candidate(out/"final",bank,cal,args.shots,report["stage_best"]["joint"])
        report["candidate_sha256"]=sha256(out/"final"/"candidate.safetensors")
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        save_report(out,report)
    print("STATUS COMPLETE TRAINING",out,flush=True)


def paired(a,b):
    wins=sum(y and not x for x,y in zip(a,b)); losses=sum(x and not y for x,y in zip(a,b))
    n=wins+losses
    # Stable exact binomial p-value (large n avoids integer -> float overflow).
    from math import lgamma,exp,log
    p=min(1.,2*sum(exp(lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)-n*log(2)) for k in range(min(wins,losses)+1))) if n else 1.
    return {"wins":wins,"losses":losses,"exact_mcnemar_p_unadjusted":p}


def bootstrap(values,seed=42,draws=1000):
    import numpy as np
    v=np.asarray(values,dtype=float); rng=np.random.default_rng(seed)
    means=np.array([v[rng.integers(0,len(v),len(v))].mean() for _ in range(draws)])
    return [float(x) for x in np.quantile(means,[.025,.975])]


def evaluate(args):
    import evaluate_qwen35_reference as bench
    root=Path(args.run_dir); out=fresh(root/"evaluation")
    tr=read(root/"training"/"report.json")
    if tr["status"]!="COMPLETE": raise RuntimeError("Training must complete first")
    tok,model=base(args); ref=reference(model,args)
    final,cal,conf=checked_state(model,root/"training"/"final",args.device)
    init,ic,_=checked_state(model,root/"training"/"initial",args.device)
    shots=conf["training_shots"]
    report={"status":"RUNNING",**source(),"candidate_sha256":conf["candidate_sha256"],
        "base_revision":REFERENCE_REV,"configuration":{k:v for k,v in vars(args).items() if k not in ("func","checkpoint","gpqa_csv","ifeval_root")},
        "measured_circuits":0,"wiki":{},"tasks":{},"prompts":[],
        "scope":"classical expectation emulator; noise variants are Gaussian finite-shot surrogates"}
    save_report(out,report)
    def f(name,seq,keep=0,seed=42):
        ids=torch.tensor([seq],device=args.device)
        if name=="native": return forward(model,ids,keep=keep)
        if name=="reference": return forward(model,ids,ref,keep=keep)
        if name=="initial": return forward(model,ids,init,ic,FAMILIES,shots,0.,seed,keep)
        if name.startswith("stage:"):
            b,c,fam=staged[name]
            return forward(model,ids,b,c,fam,shots,0.,seed,keep)
        if name.startswith("only:"):
            return forward(model,ids,init,ic,[name[5:]],shots,0.,seed,keep)
        if name.startswith("without:"):
            return forward(model,ids,final,cal,[x for x in FAMILIES if x!=name[8:]],shots,0.,seed,keep)
        if name=="final-noisy":
            return forward(model,ids,final,cal,FAMILIES,shots,1.,seed,keep)
        if name=="final":
            return forward(model,ids,final,cal,FAMILIES,shots,0.,seed,keep)
        raise ValueError(name)
    staged={}
    for name,fam in STAGES[:-1]:
        b,c,_=checked_state(model,root/"training"/name,args.device)
        staged["stage:"+name]=(b,c,fam)
    variants=["native","reference","initial"]+list(staged)+["final"]+["only:"+x for x in FAMILIES]+["without:"+x for x in FAMILIES]
    def score_cont(name,prefix,continuation):
        end=tok.encode(continuation,add_special_tokens=False)
        if not end or len(prefix)+len(end)>args.max_context: raise ValueError("Invalid option context")
        lp=f(name,prefix+end,len(end)+1)[:-1].log_softmax(-1)
        return float(lp.gather(-1,torch.tensor(end,device=args.device)[:,None]).mean())
    def generate(name,prompt,thinking=False):
        seq=tok.encode(bench.chat(tok,prompt,thinking),add_special_tokens=False)
        start=len(seq)
        if start>=args.max_context: raise ValueError("Prompt exceeds context")
        eos=model.generation_config.eos_token_id
        stop=set(eos if isinstance(eos,list) else [eos]); stop.add(tok.eos_token_id)
        finish="length"
        for _ in range(min(args.generate,args.max_context-start)):
            token=int(f(name,seq,1)[-1].argmax())
            if token in stop: finish="eos"; break
            seq.append(token)
        raw=tok.decode(seq[start:],skip_special_tokens=False)
        text=tok.decode(seq[start:],skip_special_tokens=True)
        final_text=text.strip()
        if thinking:
            if "</think>" in raw: final_text=raw.rsplit("</think>",1)[1].replace("<|im_end|>","").strip()
            else: final_text=""; finish="unfinished-thinking"
        return {"text":text,"final":final_text,"finish":finish,"generated_tokens":len(seq)-start}
    try:
        with torch.inference_mode():
            paths,manifest=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
            tokens=tok.encode("\n\n".join(x["text"] for x in read_rows(paths) if x["text"].strip()),add_special_tokens=False)
            # Held-out official test only; exclude the previous 8192-token prefix.
            n=args.wiki_seq_len
            offsets=random.Random(args.seed).sample(list(range(8192,len(tokens)-n+1,n)),args.wiki_windows)
            rows=[]; sums={name:[] for name in variants+["final-noisy"]}
            timing={name:0. for name in sums}
            for j,start in enumerate(offsets):
                seq=tokens[start:start+n]; target=torch.tensor(seq[1:],device=args.device)[:,None]
                row={"offset":start,"tokens":n-1,"nll":{}}
                for name in variants+["final-noisy"]:
                    tick=time.perf_counter()
                    seeds=[args.seed+j*1000+k for k in range(args.noise_seeds)] if name=="final-noisy" else [args.seed]
                    losses=[]
                    for seed in seeds:
                        lp=f(name,seq,seed=seed)[:-1].log_softmax(-1)
                        losses.append(float(-lp.gather(-1,target).mean()))
                    loss=sum(losses)/len(losses)
                    row["nll"][name]=loss
                    if name=="final-noisy": row["noise_nll_by_seed"]=losses
                    sums[name].append(loss); timing[name]+=time.perf_counter()-tick
                rows.append(row)
                print("WIKI",j+1,"/",len(offsets),flush=True)
            summary={}
            for name,vals in sums.items():
                avg=sum(vals)/len(vals)
                delta=[a-b for a,b in zip(vals,sums["reference"])]
                summary[name]={"nll":avg,"perplexity":math.exp(avg),"seconds":timing[name],
                    "delta_nll_vs_reference":sum(delta)/len(delta),"paired_window_bootstrap_95ci":bootstrap(delta,args.seed)}
            report["wiki"]={"manifest":manifest,"rows":rows,"tokens":len(rows)*(n-1),"summary":summary,
                "noise_seeds_per_window":args.noise_seeds,"selection":"test only, never training selection"}
            save_report(out,report)
            benchmark_names=["native","reference","final"]
            for task in args.tasks.split(","):
                if not task: continue
                section={"status":"RUNNING","rows":[]}
                report["tasks"][task]=section
                try:
                    if task=="ifeval":
                        if args.ifeval_root: sys.path.insert(0,str(Path(args.ifeval_root).resolve()))
                        from instruction_following_eval import evaluation_lib as evaluator
                    questions,meta=bench.get_task(task,args); section["manifest"]=meta
                    for j,item in enumerate(questions):
                        row={"id":item["id"],"models":{}}
                        for name in benchmark_names:
                            tick=time.perf_counter()
                            if task=="ifeval":
                                gen=generate(name,item["prompt"])
                                inp=evaluator.InputExample(key=item["key"],prompt=item["prompt"],instruction_id_list=item["instruction_id_list"],kwargs=item["kwargs"])
                                result=evaluator.test_instruction_following_strict(inp,{item["prompt"]:gen["final"]})
                                pred={"correct":bool(result.follow_all_instructions),"finish":gen["finish"]}
                            elif task.startswith("hmmt"):
                                gen=generate(name,item["question"]+"\nSolve the problem. End with a line Final answer: <answer>.",True)
                                pred={"correct":bool(bench.math_answer(gen["final"]) and bench.math_answer(gen["final"])==bench.norm_math(item["answer"])),"finish":gen["finish"]}
                            else:
                                prompt=bench.mc_prompt(item,letters=task!="piqa")
                                prefix=tok.encode(bench.chat(tok,prompt,False),add_special_tokens=False)
                                scores=[score_cont(name,prefix,c) for c in item["choices"]]
                                choice=max(range(len(scores)),key=scores.__getitem__)
                                pred={"correct":choice==item["gold"],"choice":choice,"scores":scores}
                            pred["seconds"]=time.perf_counter()-tick
                            row["models"][name]=pred
                        section["rows"].append(row)
                        if (j+1)%10==0 or j+1==len(questions):
                            print("BENCHMARK",task,j+1,"/",len(questions),flush=True); save_report(out,report)
                    section["summary"]={name:{"correct":sum(r["models"][name]["correct"] for r in section["rows"]),
                        "n":len(section["rows"]),"accuracy":sum(r["models"][name]["correct"] for r in section["rows"])/len(section["rows"]),
                        "seconds":sum(r["models"][name]["seconds"] for r in section["rows"])} for name in benchmark_names}
                    section["paired_vs_native"]=paired([r["models"]["native"]["correct"] for r in section["rows"]],[r["models"]["final"]["correct"] for r in section["rows"]])
                    section["paired_vs_reference"]=paired([r["models"]["reference"]["correct"] for r in section["rows"]],[r["models"]["final"]["correct"] for r in section["rows"]])
                    section["status"]="COMPLETE"
                except Exception as e:
                    section["status"]="FAILED" if section["rows"] else "UNAVAILABLE"; section["error"]=str(e)
                    if isinstance(e,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
                save_report(out,report)
            for i,prompt in enumerate(bench.PROMPTS[:args.prompt_count]):
                row={"index":i,"prompt":prompt,"models":{name:generate(name,prompt) for name in benchmark_names}}
                report["prompts"].append(row); save_report(out,report)
        report["status"]="COMPLETE" if all(s["status"]=="COMPLETE" for s in report["tasks"].values()) else "PARTIAL"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        save_report(out,report)
    print("STATUS",report["status"],"EVALUATION",out,flush=True)


def parse_ids(value,valid):
    if value=="all": return list(valid)
    ids=[int(x) for x in value.split(",") if x]
    if len(set(ids))!=len(ids) or not set(ids)<=set(valid): raise ValueError("Invalid layer list: "+value)
    return ids


def measure(args):
    from qcenn_qml.qwen35_extended import ExtendedBackend,decoder_modules
    from qcenn_qml.qwen35_hybrid import module_map
    from qcenn_qml.qwen35_attention import DEMO
    import qiskit,qiskit_aer
    root=Path(args.run_dir); out=fresh(root/args.measure_name)
    if args.bundle:
        from transformers import AutoModelForImageTextToText,AutoTokenizer
        bundle=Path(args.bundle)
        torch.set_num_threads(args.threads)
        tok=AutoTokenizer.from_pretrained(bundle/"backbone",local_files_only=True)
        dtype=torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        model=AutoModelForImageTextToText.from_pretrained(bundle/"backbone",local_files_only=True,
            attn_implementation="eager",dtype=dtype).to(args.device).eval().requires_grad_(False)
        candidate=bundle/"candidate"
        if not (args.token_ids or args.text_file): raise ValueError("Offline bundle measurement requires --token-ids or --text-file")
    else:
        tok,model=base(args)
        candidate=root/"training"/"final"
    bank,cal,conf=checked_state(model,candidate,args.device)
    bank.requires_grad_(False); cal.requires_grad_(False)
    full=parse_ids(args.full_layers,bank.full); delta=parse_ids(args.delta_layers,bank.delta)
    ops=parse_ids(args.operator_layers,range(24)); n=args.measure_seq_len
    cfg=model.config.text_config; _,dm=module_map(model)
    layers=decoder_modules(model)
    head=model.get_output_embeddings(); vocab=head.weight.shape[0]
    if not 0<=args.head_size<=vocab: raise ValueError("Invalid head size")
    head_ids=sorted(random.Random(args.seed+1).sample(range(vocab),args.head_size)) if args.head_size else None
    families=(["attention"] if full else [])+(["delta"] if delta else [])+(["norm"] if args.norm else [])+(["mlp"] if args.mlp else [])+(["head"] if head_ids is not None else [])
    if not families: raise ValueError("Select measured operators")
    if args.final_norm and not args.norm: raise ValueError("--final-norm requires --norm")
    args.value_group=8; args.softmax_bits=8; args.softmax_fraction_bits=4; args.max_softmax_qubits=args.max_qubits
    planned={}
    if full: planned["qsv"]=required_circuits(model,full,n,True,args.value_group)
    for i in delta:
        d=dm[i]; planned[f"delta:{i}"]=d.num_v_heads*(n*n+2*n*d.head_v_dim)
    if args.norm: planned["norm"]=2*n*len(ops)+(n if args.final_norm else 0)
    if args.mlp: planned["mlp"]=n*sum(sum(getattr(layers[i].mlp,name).out_features for name in ("gate_proj","up_proj","down_proj"))+layers[i].mlp.gate_proj.out_features for i in ops)
    if head_ids is not None: planned["head"]=n*len(head_ids)
    need=sum(planned.values())*args.measure_samples
    if not 0<need<=args.max_circuits: raise RuntimeError(f"Need {need} circuits; explicit budget {args.max_circuits}")
    print("PLANNED",json.dumps(planned),"TOTAL",need,"SHOTS",need*args.shots,flush=True)
    widths=[max(1,(n-1).bit_length())+9] if full else []
    widths.extend(max(1,(int(dm[i].head_k_dim)-1).bit_length())+1 for i in delta)
    if delta: widths.append(max(1,(n-1).bit_length())+1)
    if args.norm or head_ids is not None: widths.append(max(1,(int(cfg.hidden_size)-1).bit_length())+1)
    if args.mlp: widths.extend([11,max(1,(int(cfg.intermediate_size)-1).bit_length())+1,max(1,(int(cfg.hidden_size)-1).bit_length())+1])
    if max(widths,default=0)>args.max_qubits or not 2<=args.max_qubits<=14: raise RuntimeError("Explicit width budget exceeded")
    # Use held-out WikiText independent nonoverlapping windows by default.
    if args.token_ids:
        tokens=[int(x) for x in args.token_ids.split(",")]
        if len(tokens)!=n or args.measure_samples!=1 or any(not 0<=i<vocab for i in tokens):
            raise ValueError("Explicit token IDs must match one declared sequence and vocabulary")
        manifest={"source":"explicit token IDs; diagnostic, not benchmark"}; offsets=[0]
    elif args.text_file:
        path=Path(args.text_file)
        tokens=tok.encode(path.read_text(encoding="utf-8"),add_special_tokens=False)
        manifest={"source":"local text","sha256":sha256(path)}
        offsets=random.Random(args.seed+733).sample(list(range(0,len(tokens)-n+1,n)),args.measure_samples)
    else:
        paths,manifest=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
        tokens=tok.encode("\n\n".join(x["text"] for x in read_rows(paths) if x["text"].strip()),add_special_tokens=False)
        offsets=random.Random(args.seed+733).sample(list(range(8192,len(tokens)-n+1,n)),args.measure_samples)
    backend=ExtendedBackend(args,out)
    class Dispatch:
        """All unmeasured operators keep final candidate emulation and gains."""
        def __init__(self):
            self.mean=ExpectationBackend(args.shots,0.,args.seed,args.device)
        def attention(self,i,*a):
            return (backend if i in full else self.mean).attention(i,*a)
        def quantum_values(self,i,*a):
            return (backend if i in full else self.mean).quantum_values(i,*a)
        def delta_state(self,i,*a):
            return (backend if i in delta else self.mean).delta_state(i,*a)
        def norm(self,i,name,*a):
            enabled=args.norm and (i in ops or (i==-1 and args.final_norm))
            return (backend if enabled else self.mean).norm(i,name,*a)
        def linear(self,i,name,*a):
            enabled=(i in ops and args.mlp) or (i==-1 and head_ids is not None)
            return (backend if enabled else self.mean).linear(i,name,*a)
        def swiglu(self,i,*a):
            return (backend if args.mlp and i in ops else self.mean).swiglu(i,*a)
    dispatch=Dispatch()
    report={"status":"RUNNING",**source(),"candidate_sha256":conf["candidate_sha256"],"training_shots":conf["training_shots"],
        "shots":args.shots,"qiskit":qiskit.__version__,"aer":qiskit_aer.__version__,"planned":planned,"planned_circuits":need,
        "scope":{"full_attention":full,"delta":delta,"operator_layers":ops,"families":families,"final_norm":args.final_norm,
                 "head_ids":head_ids,"full_vocabulary":head_ids is None or len(head_ids)==vocab},
        "dataset":manifest,"offsets":offsets,"physical_qpu":False,"persistent_coherent_state":False,
        "classical_fallback":False,"untargeted_operators":"final-candidate expectation emulation (same calibrated weights)",
        "all_families_active":True,"rows":[],"resources":backend.stats}
    save_report(out,report)
    try:
        with torch.inference_mode():
            for sample,off in enumerate(offsets):
                backend.sample=sample
                ids=torch.tensor([tokens[off:off+n]],device=args.device)
                # Same candidate weights, scope and calibrations, only backend differs.
                kwargs=dict(head_ids=head_ids)
                with converted(model,bank,cal,ExpectationBackend(args.shots,0.,args.seed,str(ids.device)),FAMILIES,**kwargs):
                    mean=model(input_ids=ids,use_cache=False).logits[0].float()
                tick=time.perf_counter(); before=backend.stats["circuits"]
                with converted(model,bank,cal,dispatch,FAMILIES,**kwargs):
                    got=model(input_ids=ids,use_cache=False).logits[0].float()
                elapsed=time.perf_counter()-tick
                if backend.stats["circuits"]-before!=need//args.measure_samples or got.shape!=mean.shape or not torch.isfinite(got).all(): raise RuntimeError("Incomplete measured candidate")
                diff=got-mean
                row={"sample":sample,"input_ids":ids[0].tolist(),"seconds":elapsed,
                     "logit_rmse":float(diff.square().mean().sqrt()),
                     "relative_logit_rmse":float((diff.square().sum()/mean.square().sum().clamp_min(1e-20)).sqrt()),
                     "top1_agreement":float((got.argmax(-1)==mean.argmax(-1)).float().mean())}
                if report["scope"]["full_vocabulary"]:
                    targets=ids[0,1:,None]
                    row["nll"]={k:float(-z[:-1].log_softmax(-1).gather(-1,targets).mean()) for k,z in (("mean",mean),("measured",got))}
                else: row["metric_scope"]="fixed subset; no full-vocabulary perplexity"
                report["rows"].append(row); save_report(out,report)
        if backend.stats["circuits"]!=need or backend.stats["shots"]!=need*args.shots: raise RuntimeError("Measurement coverage mismatch")
        for r in backend.stats["local_operator_errors"].values():
            r["rmse"]=math.sqrt(r["sse"]/r["elements"]); r["mae"]=r["sae"]/r["elements"]
            r["relative_rmse"]=math.sqrt(r["sse"]/r["reference_energy"]) if r["reference_energy"] else None
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        save_report(out,report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in ("report.json","measurements.jsonl"):
                if (out/name).exists(): z.write(out/name,name)
        with zipfile.ZipFile(out/"research-results.zip") as z:
            if z.testzip() is not None: raise RuntimeError("Archive CRC mismatch")
    print("STATUS COMPLETE MEASURED",out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="command",required=True)
    for cmd in ("train","evaluate","measure","export","upload"):
        s=subs.add_parser(cmd)
        s.add_argument("--run-dir",required=True)
        if cmd!="upload":
            s.add_argument("--device",default="cuda")
            s.add_argument("--threads",type=int,default=32)
            s.add_argument("--seed",type=int,default=20261204)
        if cmd in ("train","evaluate"):
            s.add_argument("--checkpoint",required=True)
        if cmd=="train":
            s.add_argument("--steps",default="500,500,500,1000,500,1500")
            s.add_argument("--shots",type=int,default=1048576)
            s.add_argument("--seq-len",type=int,default=32)
            s.add_argument("--train-windows",type=int,default=4096)
            s.add_argument("--val-windows",type=int,default=32)
            s.add_argument("--lr",type=float,default=.001)
            s.add_argument("--lr-end",type=float,default=.0001)
            s.add_argument("--kl-weight",type=float,default=.1)
            s.add_argument("--gain-reg",type=float,default=.001)
            s.add_argument("--eval-every",type=int,default=100)
            s.add_argument("--log-every",type=int,default=10)
            s.add_argument("--patience",type=int,default=5)
        elif cmd=="evaluate":
            s.add_argument("--wiki-windows",type=int,default=64)
            s.add_argument("--wiki-seq-len",type=int,default=128)
            s.add_argument("--noise-seeds",type=int,default=3)
            s.add_argument("--tasks",default="mmlu-pro,piqa,mmmlu-de,mmlu-redux-ok,ceval,supergpqa,mmlu-prox-de,mmlu-prox-fr,mmlu-prox-zh,include-de,include-fa,include-fr,global-piqa-de,global-piqa-zh,mmmlu-fr,mmmlu-es,gpqa,hmmt-feb25,hmmt-nov25,ifeval")
            s.add_argument("--limit",type=int,default=100)
            s.add_argument("--gpqa-csv")
            s.add_argument("--ifeval-root")
            s.add_argument("--max-context",type=int,default=2048)
            s.add_argument("--generate",type=int,default=256)
            s.add_argument("--prompt-count",type=int,default=10)
        elif cmd=="measure":
            s.add_argument("--measure-name",default="measured")
            s.add_argument("--bundle",help="Offline standalone model directory")
            s.add_argument("--token-ids",help="One explicit comma-separated input sequence")
            s.add_argument("--text-file",help="Local diagnostic text")
            s.add_argument("--full-layers",default="3")
            s.add_argument("--delta-layers",default="0")
            s.add_argument("--operator-layers",default="3")
            s.add_argument("--norm",action="store_true")
            s.add_argument("--final-norm",action="store_true")
            s.add_argument("--mlp",action="store_true")
            s.add_argument("--head-size",type=int,default=128)
            s.add_argument("--measure-seq-len",type=int,default=2)
            s.add_argument("--measure-samples",type=int,default=1)
            s.add_argument("--shots",type=int,default=1048576)
            s.add_argument("--max-qubits",type=int,default=14)
            s.add_argument("--max-circuits",type=int,default=40000)
            s.add_argument("--batch-circuits",type=int,default=32)
        elif cmd=="upload":
            s.add_argument("--hf-repo")
            s.add_argument("--public",action="store_true")
            s.add_argument("--allow-partial-evaluation",action="store_true")
            s.add_argument("--allow-unmeasured-release",action="store_true")
    args=p.parse_args()
    if args.command=="train":
        if min(args.shots,args.seq_len,args.train_windows,args.val_windows,args.eval_every,args.log_every,args.threads)<1 or args.seq_len<2 or not 0<args.lr_end<=args.lr or args.kl_weight<0 or args.gain_reg<0: p.error("Invalid training budget")
        training(args)
    elif args.command=="evaluate":
        if min(args.wiki_windows,args.noise_seeds,args.limit,args.generate,args.threads)<1 or args.wiki_seq_len<2: p.error("Invalid evaluation budget")
        evaluate(args)
    elif args.command=="measure":
        if min(args.measure_samples,args.shots,args.batch_circuits,args.threads,args.max_circuits)<1 or args.measure_seq_len<2: p.error("Invalid measurement budget")
        if Path(args.measure_name).name!=args.measure_name or args.measure_name in (".",".."): p.error("Invalid measure name")
        measure(args)
    else:
        from export_qwen35_final import export,upload
        (export if args.command=="export" else upload)(args)


if __name__=="__main__":
    main()
