#!/usr/bin/env python
"""QFull training/evaluation/measurement for the actual pretrained Qwen model."""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile

import torch
from qcenn_qml.qwen35_attention import save_report
from qcenn_qml.qwen35_fast_eval import calibration_windows, dataset_files, read_rows, WIKITEXT_REVISION, sha256
from qcenn_qml.qwen35_final import converted, ExpectationBackend, FAMILIES, Calibration
from qcenn_qml.qwen35_qfull import QFullBackend, NarrowMeasured, qfull, NEW, ALL
from qcenn_qml.qwen35_qmemory import QMemoryBackend, MEMORY_VERSION
from run_qwen35_final import base, reference, checked_state, save_candidate, fresh, dump, read, source, paired, bootstrap, REFERENCE_REV

PARENT_SHA="282c707da4bdc0d2aa4dc771c25a5b6dda2c28601edcb782bc05da78e6779b13"
V2_SHA="1286d8f48c6966b84bf01981c0a3e77cf43293f2620db7a27f637bc23022e75f"
STAGES=tuple((name,NEW[:i+1]) for i,name in enumerate(NEW))+(("joint",NEW),)


def parent_v2(model,args):
    path=Path(args.v2_dir)/"training"/"final"
    bank,cal,conf=checked_state(model,path,args.device)
    if not conf.get("qfull") or conf.get("memory_version") or conf["candidate_sha256"]!=args.v2_sha or conf["block"]!=args.block or tuple(conf["qfull_families"])!=NEW or conf["parent_candidate_sha256"]!=args.v1_sha:
        raise RuntimeError("Unexpected V2 checkpoint or operator configuration")
    return bank,cal,conf
ACTIVE=tuple(x for x in ALL if x not in ("norm","delta"))


def parent(model,args):
    root=Path(args.v1_dir)/"training"/"final"
    bank,cal,conf=checked_state(model,root,args.device)
    if conf["candidate_sha256"]!=args.v1_sha: raise RuntimeError("Unexpected V1 identity")
    return bank,cal,conf


def save_qfull(path,bank,cal,args,families,metrics):
    save_candidate(path,bank,cal,args.shots,metrics)
    conf=read(path/"candidate.json")
    conf.update(qfull=True,qfull_families=list(families),block=args.block,
                parent_candidate_sha256=args.v1_sha,embedding_lookup_classical=True,
                persistent_coherent_state=False,training_backend="classical expectation and finite-shot surrogate")
    if getattr(args,"persistent_memory",False):
        conf.update(memory_version=MEMORY_VERSION,parent_v2_candidate_sha256=args.v2_sha,
                    memory_scope="persistent heralded register within each measured prefix",
                    memory_training_backend="exact classical affine expectation",
                    memory_noise_surrogate=False,fully_coherent_inference=False)
    dump(path/"candidate.json",conf)


def load_qfull(model,path,args):
    bank,cal,conf=checked_state(model,path,args.device)
    if not conf.get("qfull") or conf["parent_candidate_sha256"]!=args.v1_sha:
        raise RuntimeError("Unexpected QFull checkpoint")
    if conf["block"]!=args.block: raise RuntimeError("Block configuration mismatch")
    if getattr(args,"persistent_memory",False):
        if conf.get("memory_version")!=MEMORY_VERSION or conf.get("parent_v2_candidate_sha256")!=args.v2_sha:
            raise RuntimeError("Unexpected V3 memory architecture or V2 parent")
    elif conf.get("memory_version"):
        raise RuntimeError("V3 requires --persistent-memory")
    return bank,cal,conf


def forward(model,ids,bank=None,cal=None,families=None,*,shots=1048576,noise=0.,seed=42,block=128,keep=0,persistent=False):
    if bank is None: ctx=contextlib.nullcontext()
    elif families is None: ctx=converted(model,bank,cal,ExpectationBackend(shots,noise,seed,str(ids.device)),FAMILIES)
    else:
        backend=QMemoryBackend if persistent else QFullBackend
        ctx=qfull(model,bank,cal,backend(shots,noise,seed,str(ids.device),families=families,block=block))
    with ctx:
        return model(input_ids=ids,use_cache=False,logits_to_keep=keep).logits[0].float()


def chat_windows(tok,args):
    """Pinned Dolly instruction corpus, split by canonical prompt hash.

    Short, complete responses only; assistant mask includes explicit EOS.
    No truncation, no evaluation benchmark data. Local authorized JSONL is
    also supported; document corpus identity/hash in the report.
    """
    if args.chat_file:
        path=Path(args.chat_file)
        manifest={"local_authorized_file_sha256":sha256(path)}
    else:
        from huggingface_hub import HfApi,hf_hub_download
        repo="databricks/databricks-dolly-15k"
        info=HfApi().dataset_info(repo,revision=args.chat_revision)
        name="databricks-dolly-15k.jsonl"
        if name not in {x.rfilename for x in info.siblings}: raise RuntimeError("Expected Dolly JSONL missing")
        path=Path(hf_hub_download(repo,name,repo_type="dataset",revision=info.sha))
        manifest={"repo":repo,"revision":info.sha,"file":name,"sha256":sha256(path)}
    eos=tok.eos_token_id
    if eos is None: raise RuntimeError("Tokenizer EOS unavailable")
    entries=[]
    with path.open(encoding="utf-8") as f:
        for i,line in enumerate(f):
            if not line.strip(): continue
            row=json.loads(line)
            instruction=str(row["instruction"]).strip()
            context=str(row.get("context") or "").strip()
            response=str(row["response"]).strip()
            if instruction and response:
                prompt=instruction+("\n\nContext:\n"+context if context else "")
                key=hashlib.sha256(" ".join(prompt.casefold().split()).encode()).hexdigest()
                entries.append((key,i,prompt,response))
    random.Random(args.seed).shuffle(entries)
    wanted={"train":args.chat_train_windows,"validation":args.chat_val_windows}
    found={k:[] for k in wanted}; used=set(); ids={k:[] for k in wanted}
    for key,index,prompt,response in entries:
        split="validation" if int(key[:8],16)%10==0 else "train"
        if len(found[split])>=wanted[split] or key in used: continue
        text=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prefix=tok.encode(text,add_special_tokens=False)
        answer=tok.encode(response,add_special_tokens=False)
        if not prefix or not answer or len(prefix)+len(answer)+1>args.chat_seq_len: continue
        if eos in answer: continue
        seq=prefix+answer+[eos]
        found[split].append({"ids":seq,"start":len(prefix)-1,"chat":True})
        ids[split].append({"row":index,"prompt_sha256":key,"length":len(seq)})
        used.add(key)
        if all(len(found[k])==wanted[k] for k in wanted): break
    if any(len(found[k])<wanted[k] for k in wanted): raise RuntimeError(f"Insufficient complete short chat examples: { {k:len(v) for k,v in found.items()} }; adjust --chat-seq-len or window counts")
    manifest.update(split="SHA256 normalized prompt modulo 10; validation=0",samples=ids,eos_token_id=eos,
                    assistant_only_nll=True,truncation=False)
    return found,manifest


def loss(student,teacher,targets,chat):
    lp=student.log_softmax(-1); tp=teacher.log_softmax(-1)
    nll=-lp.gather(-1,targets).mean()
    native=-tp.gather(-1,targets).mean()
    kl=(tp.exp()*(tp-lp)).sum(-1).mean()
    agree=(tp.argmax(-1)==lp.argmax(-1)).float().mean()
    eos=-lp[-1,targets[-1,0]] if chat else lp.new_zeros(())
    eos_ok=(lp[-1].argmax()==targets[-1,0]).float() if chat else lp.new_zeros(())
    return nll,native,kl,agree,eos,eos_ok


def training(args):
    out=fresh(Path(args.run_dir)/"training")
    tok,model=base(args)
    persistent=getattr(args,"persistent_memory",False)
    bank,cal,parent_conf=parent_v2(model,args) if persistent else parent(model,args)
    stages=(("joint",NEW),) if persistent else STAGES
    if args.start_from=="reference":
        bank=reference(model,args); cal=Calibration(model).to(args.device)
    text,tm=calibration_windows(tok,args)
    chat,cm=chat_windows(tok,args)
    text={k:[{"ids":v,"start":0,"chat":False} for v in rows] for k,rows in text.items()}
    params=list(bank.parameters())+list(cal.parameters())
    initial={k:p.detach().clone() for k,p in enumerate(params)}
    bank.requires_grad_(True); cal.requires_grad_(True)
    steps=[int(x) for x in args.steps.split(",")]
    if len(steps)!=len(stages) or min(steps)<1: raise ValueError(f"{len(stages)} positive stage budgets required")
    report={"status":"RUNNING",**source(),"parent_candidate_sha256":args.v1_sha,"base_revision":REFERENCE_REV,
        "configuration":{k:v for k,v in vars(args).items() if k not in ("checkpoint","chat_file")},
        "datasets":{"text":tm,"chat":cm},"trainable_parameters":sum(p.numel() for p in params),
        "measured_circuits":0,"backbone_frozen":True,"history":[],"stage_best":{},
        "selection":"validation-only; gate chat agreement/KL/NLL then minimize balanced NLL+KL+EOS objective"}
    if persistent:
        report.update(memory_version=MEMORY_VERSION,parent_v2_candidate_sha256=args.v2_sha,
                      scope="Classical exact affine memory expectation; noise surrogate on non-memory operators only",
                      memory_noise_surrogate=False)
    save_report(out,report)
    save_qfull(out/"initial",bank,cal,args,NEW,{"stage":"initial"})
    rng=random.Random(args.seed)
    def calculate(example,families,noise,seed):
        x=torch.tensor([example["ids"]],device=args.device)
        start=example["start"]; targets=x[0,start+1:,None]
        keep=x.shape[1]-start
        with torch.no_grad(): teacher=forward(model,x,keep=keep)[:-1]
        z=forward(model,x,bank,cal,families,shots=args.shots,noise=noise,seed=seed,block=args.block,keep=keep,persistent=persistent)[:-1]
        return loss(z,teacher,targets,example["chat"])
    @torch.no_grad()
    def validate(stage,step,families):
        result={"stage":stage,"step":step,"families":list(families)}
        for name,rows in (("text",text["validation"]),("chat",chat["validation"])):
            accum=[0.]*6; total=0; eos_ok=0.; eos_loss=0.
            for j,example in enumerate(rows):
                v=calculate(example,families,0.,args.seed+1000+j)
                count=len(example["ids"])-example["start"]-1
                for k in range(4): accum[k]+=float(v[k])*count
                total+=count; eos_loss+=float(v[4]); eos_ok+=float(v[5])
            result[name]={"nll":accum[0]/total,"native_nll":accum[1]/total,"kl":accum[2]/total,"agreement":accum[3]/total,
                          "tokens":total,"eos_accuracy":eos_ok/len(rows) if name=="chat" else None,
                          "eos_nll":eos_loss/len(rows) if name=="chat" else None}
        # Fixed, separate short noise validation subset. Keep it independent
        # of optimizer seeds; don't use test results for checkpoint selection.
        noisy=[]
        for j,example in enumerate(text["validation"][:args.noise_val_windows]):
            v=calculate(example,families,1.,args.seed+90000+j)
            noisy.append(float(v[0]))
        result["noisy_text_nll"]=sum(noisy)/len(noisy)
        a,b=result["text"],result["chat"]
        result["gate_passed"]=b["agreement"]>=args.min_chat_agreement and b["kl"]<=args.max_chat_kl and b["nll"]-b["native_nll"]<=args.max_chat_nll_delta
        result["score"]=.5*(a["nll"]+b["nll"])+args.kl_weight*.5*(a["kl"]+b["kl"])+args.eos_weight*b["eos_nll"]+.1*result["noisy_text_nll"]
        if not math.isfinite(result["score"]): raise RuntimeError("Nonfinite validation")
        report["history"].append(result); save_report(out,report)
        print("VALIDATION",json.dumps(result),flush=True)
        return result
    def better(a,b):
        return (not a["gate_passed"],a["score"])<(not b["gate_passed"],b["score"]-1e-6)
    try:
        # V1 held-out comparison is kept for interpretation; all decisions use
        # the independent text/chat validation split, never the existing test.
        report["initial_full"]=validate("initial-full",0,NEW)
        for index,((stage,families),count) in enumerate(zip(stages,steps,strict=True)):
            best=validate(stage,0,families); target=out/stage
            save_qfull(target,bank,cal,args,families,best)
            opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
            stale=0
            for step in range(1,count+1):
                # Alternating corpus ensures chat/EOS supervision cannot
                # disappear inside a long run of domain-only text training.
                pool=chat["train"] if step%2==0 else text["train"]
                example=rng.choice(pool)
                # Alternate the noisy-step parity across cumulative stages
                # so an even noise interval does not always select chat.
                noise=float((step+index%2)%args.noise_every==0)*min(1.,step/max(1,count*.2))
                lr=args.lr_end+(args.lr-args.lr_end)*.5*(1+math.cos(math.pi*(step-1)/max(1,count-1)))
                for group in opt.param_groups: group["lr"]=lr
                opt.zero_grad(set_to_none=True)
                nll,_,kl,agree,eos,_=calculate(example,families,noise,args.seed+index*1000000+step)
                reg=torch.stack([(p-initial[k]).square().mean() for k,p in enumerate(params)]).mean()
                objective=nll+args.kl_weight*kl+args.eos_weight*eos+args.reg_weight*reg
                if not torch.isfinite(objective): raise RuntimeError("Nonfinite QFull objective")
                objective.backward()
                grads=[p for p in params if p.grad is not None]
                if not grads or any(not torch.isfinite(p.grad).all() for p in grads): raise RuntimeError("Invalid gradients")
                torch.nn.utils.clip_grad_norm_(grads,1.)
                opt.step()
                if step==1 or step%args.log_every==0:
                    print("TRAIN",stage,step,"/",count,"CHAT",example["chat"],"NOISE",noise,
                          "NLL",float(nll.detach()),"KL",float(kl.detach()),flush=True)
                if step%args.eval_every==0 or step==count:
                    row=validate(stage,step,families)
                    if better(row,best):
                        best=row; save_qfull(target,bank,cal,args,families,best); stale=0
                    else: stale+=1
                    report["stage_best"][stage]=best; save_report(out,report)
                    if args.patience and stale>=args.patience: break
            b,c,_=load_qfull(model,target,args)
            bank.load_state_dict(b.state_dict()); cal.load_state_dict(c.state_dict())
            del b,c,opt
            report["stage_best"][stage]=best
            report.setdefault("completed_steps",{})[stage]=step
            save_report(out,report)
        save_qfull(out/"final",bank,cal,args,NEW,report["stage_best"]["joint"])
        report["candidate_sha256"]=sha256(out/"final"/"candidate.safetensors")
        report["quality_gate_passed"]=report["stage_best"]["joint"]["gate_passed"]
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally: save_report(out,report)
    print("STATUS COMPLETE QFULL_TRAINING",out,"QUALITY_GATE",report["quality_gate_passed"],flush=True)


def evaluate(args):
    import evaluate_qwen35_reference as bench
    root=Path(args.run_dir); out=fresh(root/"evaluation")
    tr=read(root/"training"/"report.json")
    if tr["status"]!="COMPLETE": raise RuntimeError("Training must complete")
    tok,model=base(args); v1,vc,vconf=parent(model,args)
    persistent=getattr(args,"persistent_memory",False)
    if persistent:
        v2,v2c,v2conf=parent_v2(model,args)
    bank,cal,conf=load_qfull(model,root/"training"/"final",args)
    init,ic,_=load_qfull(model,root/"training"/"initial",args)
    if conf["candidate_sha256"]!=tr["candidate_sha256"]: raise RuntimeError("Training checkpoint mismatch")
    shots=conf["training_shots"]
    report={"status":"RUNNING",**source(),"candidate_sha256":conf["candidate_sha256"],
        "parent_candidate_sha256":args.v1_sha,"base_revision":REFERENCE_REV,
        "configuration":{k:v for k,v in vars(args).items() if k not in ("checkpoint","gpqa_csv","ifeval_root")},
        "quality_gate_passed":tr["quality_gate_passed"],"measured_circuits":0,
        "scope":"Actual pinned Qwen weights; QFull expectation/noise emulation, no measured circuits",
        "wiki":{},"tasks":{},"prompts":[]}
    if persistent:
        report.update(memory_version=MEMORY_VERSION,parent_v2_candidate_sha256=args.v2_sha,
                      scope="Classical expectation of persistent affine memory; noise surrogate on non-memory operators only",
                      memory_noise_surrogate=False)
    save_report(out,report)
    staged={}
    if args.include_stages:
        try:
            for name,families in STAGES[:-1]:
                b,c,sc=load_qfull(model,root/"training"/name,args)
                if tuple(sc["qfull_families"])!=tuple(families):
                    raise RuntimeError("Stage operator configuration mismatch: "+name)
                staged["stage:"+name]=(b,c,families)
        except Exception as e:
            report["status"]="FAILED"
            report["error"]=str(e)
            save_report(out,report)
            raise
    def f(name,seq,keep=0,seed=42):
        ids=torch.tensor([seq],device=args.device)
        kw=dict(shots=shots,seed=seed,block=args.block,keep=keep)
        if name=="native": return forward(model,ids,keep=keep)
        if name=="v1": return forward(model,ids,v1,vc,**kw)
        if name=="v2" and persistent: return forward(model,ids,v2,v2c,NEW,**kw)
        if name=="without:persistent-memory" and persistent: return forward(model,ids,bank,cal,NEW,**kw)
        if name=="initial": return forward(model,ids,init,ic,NEW,persistent=persistent,**kw)
        if name=="final": return forward(model,ids,bank,cal,NEW,persistent=persistent,**kw)
        if name=="final-noisy": return forward(model,ids,bank,cal,NEW,noise=1.,persistent=persistent,**kw)
        if name.startswith("without:"): return forward(model,ids,bank,cal,[x for x in NEW if x!=name[8:]],**kw)
        if name.startswith("only:"): return forward(model,ids,init,ic,[name[5:]],**kw)
        if name in staged:
            b,c,fam=staged[name]; return forward(model,ids,b,c,fam,**kw)
        raise ValueError(name)
    variants=(["native","v1","v2","initial","final","without:persistent-memory"] if persistent else
              ["native","v1","initial","final"]+list(staged)+["without:"+x for x in NEW]+["only:"+x for x in NEW])
    if args.noise_seeds: variants.append("final-noisy")
    names=["native","v1","v2","final"] if persistent else ["native","v1","final"]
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
        finish="length"; tick=time.perf_counter()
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
        generated=seq[start:]
        grams=[tuple(generated[i:i+4]) for i in range(max(0,len(generated)-3))]
        return {"text":text,"final":final_text,"finish":finish,"generated_tokens":len(generated),
                "repeated_4gram_fraction":1-len(set(grams))/len(grams) if grams else 0.,
                "seconds":time.perf_counter()-tick}
    try:
        with torch.inference_mode():
            paths,manifest=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
            tokens=tok.encode("\n\n".join(x["text"] for x in read_rows(paths) if x["text"].strip()),add_special_tokens=False)
            n=args.wiki_seq_len
            if args.match_v1:
                previous=read(Path(args.v1_dir)/"evaluation"/"report.json")
                if previous["candidate_sha256"]!=args.v1_sha or previous["wiki"]["manifest"]!=manifest:
                    raise RuntimeError("V1 evaluation identity/data mismatch")
                offsets=[r["offset"] for r in previous["wiki"]["rows"]]
                if len(offsets)!=args.wiki_windows or any(r["tokens"]!=n-1 for r in previous["wiki"]["rows"]):
                    raise RuntimeError("Matched evaluation requires same windows/length")
            else:
                offsets=random.Random(args.seed).sample(list(range(8192,len(tokens)-n+1,n)),args.wiki_windows)
            if persistent and args.match_v1:
                previous_v2=read(Path(args.v2_dir)/"evaluation"/"report.json")
                if previous_v2["candidate_sha256"]!=args.v2_sha or previous_v2["wiki"]["manifest"]!=manifest or [r["offset"] for r in previous_v2["wiki"]["rows"]]!=offsets or any(r["tokens"]!=n-1 for r in previous_v2["wiki"]["rows"]):
                    raise RuntimeError("V2 evaluation identity/data mismatch")
            rows=[]; sums={name:[] for name in variants}; timing={name:0. for name in variants}
            for j,start in enumerate(offsets):
                seq=tokens[start:start+n]; target=torch.tensor(seq[1:],device=args.device)[:,None]
                row={"offset":start,"tokens":n-1,"nll":{}}
                for name in variants:
                    tick=time.perf_counter()
                    seeds=[args.seed+j*1000+k for k in range(args.noise_seeds)] if name=="final-noisy" else [args.seed]
                    values=[]
                    for seed in seeds:
                        lp=f(name,seq,seed=seed)[:-1].log_softmax(-1)
                        values.append(float(-lp.gather(-1,target).mean()))
                    val=sum(values)/len(values)
                    row["nll"][name]=val; sums[name].append(val); timing[name]+=time.perf_counter()-tick
                    if name=="final-noisy": row["noise_nll_by_seed"]=values
                rows.append(row); print("WIKI",j+1,"/",len(offsets),flush=True)
            summary={}
            for name,vals in sums.items():
                avg=sum(vals)/len(vals)
                dv=[a-b for a,b in zip(vals,sums["v1"])]
                dn=[a-b for a,b in zip(vals,sums["native"])]
                summary[name]={"nll":avg,"perplexity":math.exp(avg),"seconds":timing[name],
                    "delta_nll_vs_v1":sum(dv)/len(dv),"delta_nll_vs_native":sum(dn)/len(dn),
                    "paired_vs_v1_bootstrap_95ci":bootstrap(dv,args.seed),"paired_vs_native_bootstrap_95ci":bootstrap(dn,args.seed)}
                if persistent:
                    d2=[a-b for a,b in zip(vals,sums["v2"],strict=True)]
                    summary[name].update(delta_nll_vs_v2=sum(d2)/len(d2),paired_vs_v2_bootstrap_95ci=bootstrap(d2,args.seed))
            report["wiki"]={"manifest":manifest,"rows":rows,"tokens":len(rows)*(n-1),"summary":summary,
                "matched_v1":args.match_v1,"noise_seeds_per_window":args.noise_seeds}
            save_report(out,report)
            for task in args.tasks.split(","):
                if not task: continue
                section={"status":"RUNNING","rows":[]}
                report["tasks"][task]=section
                try:
                    if task=="ifeval":
                        if args.ifeval_root: sys.path.insert(0,str(Path(args.ifeval_root).resolve()))
                        from instruction_following_eval import evaluation_lib as evaluator
                    questions,meta=bench.get_task(task,args); section["manifest"]=meta
                    if args.match_v1:
                        previous_section=previous["tasks"].get(task,{})
                        if previous_section.get("status")=="COMPLETE" and meta!=previous_section.get("manifest"):
                            raise RuntimeError("V1 benchmark manifest mismatch; do not compare mismatched samples")
                        if persistent:
                            previous_section=previous_v2["tasks"].get(task,{})
                            if previous_section.get("status")=="COMPLETE" and meta!=previous_section.get("manifest"):
                                raise RuntimeError("V2 benchmark manifest mismatch")
                    for j,item in enumerate(questions):
                        row={"id":item["id"],"models":{}}
                        for name in names:
                            tick=time.perf_counter()
                            if task=="ifeval":
                                gen=generate(name,item["prompt"])
                                inp=evaluator.InputExample(key=item["key"],prompt=item["prompt"],instruction_id_list=item["instruction_id_list"],kwargs=item["kwargs"])
                                r=evaluator.test_instruction_following_strict(inp,{item["prompt"]:gen["final"]})
                                pred={"correct":bool(r.follow_all_instructions),"finish":gen["finish"]}
                            elif task.startswith("hmmt"):
                                gen=generate(name,item["question"]+"\nSolve the problem. End with a line Final answer: <answer>.",True)
                                ans=bench.math_answer(gen["final"])
                                pred={"correct":bool(ans and ans==bench.norm_math(item["answer"])),"finish":gen["finish"]}
                            else:
                                prefix=tok.encode(bench.chat(tok,bench.mc_prompt(item,letters=task!="piqa"),False),add_special_tokens=False)
                                scores=[score_cont(name,prefix,c) for c in item["choices"]]
                                if not all(math.isfinite(x) for x in scores): raise RuntimeError("Nonfinite option score")
                                choice=max(range(len(scores)),key=scores.__getitem__)
                                pred={"correct":choice==item["gold"],"choice":choice,"scores":scores}
                            pred["seconds"]=time.perf_counter()-tick; row["models"][name]=pred
                        section["rows"].append(row)
                        if (j+1)%10==0 or j+1==len(questions):
                            print("BENCHMARK",task,j+1,"/",len(questions),flush=True); save_report(out,report)
                    section["summary"]={name:{"correct":sum(r["models"][name]["correct"] for r in section["rows"]),
                        "n":len(section["rows"]),"accuracy":sum(r["models"][name]["correct"] for r in section["rows"])/len(section["rows"]),
                        "seconds":sum(r["models"][name]["seconds"] for r in section["rows"])} for name in names}
                    for baseline in (("native","v1","v2") if persistent else ("native","v1")):
                        section["paired_vs_"+baseline]=paired([r["models"][baseline]["correct"] for r in section["rows"]],
                            [r["models"]["final"]["correct"] for r in section["rows"]])
                    section["status"]="COMPLETE"
                except Exception as e:
                    section["status"]="FAILED" if section["rows"] else "UNAVAILABLE"; section["error"]=str(e)
                    print("BENCHMARK",task,section["status"],str(e),flush=True)
                    if isinstance(e,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
                save_report(out,report)
            for i,prompt in enumerate(bench.PROMPTS[:args.prompt_count]):
                row={"index":i,"prompt":prompt,"models":{name:generate(name,prompt) for name in names}}
                report["prompts"].append(row); print("PROMPT",i+1,flush=True); save_report(out,report)
        report["status"]="COMPLETE" if all(s["status"]=="COMPLETE" for s in report["tasks"].values()) else "PARTIAL"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally: save_report(out,report)
    archive(root)
    print("STATUS",report["status"],"QFULL_EVALUATION",out,flush=True)


def measure(args):
    import qiskit,qiskit_aer
    root=Path(args.run_dir)
    if args.bundle:
        from transformers import AutoModelForImageTextToText,AutoTokenizer
        bundle=Path(args.bundle)
        if not args.token_ids: raise ValueError("Offline bundle measurement requires explicit --token-ids")
        torch.set_num_threads(args.threads)
        tok=AutoTokenizer.from_pretrained(bundle/"backbone",local_files_only=True)
        dtype=torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        model=AutoModelForImageTextToText.from_pretrained(bundle/"backbone",local_files_only=True,
            attn_implementation="eager",dtype=dtype).to(args.device).eval().requires_grad_(False)
        candidate=bundle/"candidate"
    else:
        tok,model=base(args); candidate=root/"training"/"final"
    bank,cal,conf=load_qfull(model,candidate,args)
    shots=args.shots
    families=ACTIVE if args.measure_families=="all" else tuple(x for x in args.measure_families.split(",") if x)
    if not families or not set(families)<=set(ACTIVE): raise ValueError("Select active QFull measured families: "+",".join(ACTIVE))
    layers=list(range(-1,24)) if args.measure_layers=="all" else [int(x) for x in args.measure_layers.split(",")]
    if not layers or len(set(layers))!=len(layers) or not set(layers)<=set(range(-1,24)): raise ValueError("Invalid layers")
    kinds=[x for x in args.measure_kinds.split(",") if x]
    cfg=model.config.text_config; vocab=model.get_output_embeddings().weight.shape[0]
    if not 0<=args.head_size<=vocab: raise ValueError("Invalid vocabulary sample")
    head_ids=sorted(random.Random(args.seed+1).sample(range(vocab),args.head_size)) if args.head_size else None
    if args.token_ids:
        seqs=[[int(x) for x in args.token_ids.split(",")]]
        if len(seqs[0])!=args.measure_seq_len or args.measure_samples!=1 or any(not 0<=i<vocab for i in seqs[0]):
            raise ValueError("Explicit token IDs require one matching sequence")
        meta={"source":"explicit diagnostic token IDs"}
    else:
        paths,meta=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
        tokens=tok.encode("\n\n".join(x["text"] for x in read_rows(paths) if x["text"].strip()),add_special_tokens=False)
        n=args.measure_seq_len
        starts=random.Random(args.seed+733).sample(list(range(8192,len(tokens)-n+1,n)),args.measure_samples)
        seqs=[tokens[x:x+n] for x in starts]; meta["offsets"]=starts
    kwargs=dict(families=NEW,block=args.block,measure_families=families,measure_layers=layers,measure_kinds=kinds)
    plans=[]; means=[]; optimized_means=[]
    with torch.inference_mode():
        for j,seq in enumerate(seqs):
            ids=torch.tensor([seq],device=args.device)
            opt=QFullBackend(shots,0.,args.seed+j,str(ids.device),families=NEW,block=args.block)
            with qfull(model,bank,cal,opt,head_ids=head_ids):
                optimized_means.append(model(input_ids=ids,use_cache=False).logits[0].float().cpu())
            plan=QFullBackend(shots,0.,args.seed+j,str(ids.device),planning=True,**kwargs)
            with qfull(model,bank,cal,plan,head_ids=head_ids):
                means.append(model(input_ids=ids,use_cache=False).logits[0].float().cpu())
            plans.append(plan.planned)
    needed=sum(sum(p.values()) for p in plans)
    detail={}
    for p in plans:
        for k,v in p.items(): detail[k]=detail.get(k,0)+v
    print("PLAN",json.dumps({"total":needed,"shots":needed*shots,"by_operator":detail},indent=2),flush=True)
    if not needed: raise RuntimeError("Requested scope has no operator calls")
    seen_families={key.split(":",2)[1] for key in detail}
    seen_kinds={key.split(":",2)[2] for key in detail}
    if set(families)-seen_families or set(kinds)-seen_kinds:
        raise RuntimeError(f"Unmatched measured scope: families={set(families)-seen_families}, kinds={set(kinds)-seen_kinds}")
    parity=[float(((a-b).square().sum()/b.square().sum().clamp_min(1e-20)).sqrt()) for a,b in zip(optimized_means,means,strict=True)]
    print("PREFLIGHT_PARITY",parity,flush=True)
    if max(parity)>args.max_parity_rmse: raise RuntimeError("Optimized and explicit emulators differ; inspect before measuring")
    if args.plan_only: return
    if needed>args.max_circuits: raise RuntimeError(f"Requires {needed} circuits; budget {args.max_circuits}. Narrow scope or explicitly increase.")
    if args.max_qubits<max(11,1+args.block.bit_length()-1): raise RuntimeError("Width budget too small")
    out=fresh(root/args.measure_name)
    args.value_group=8; args.softmax_bits=8; args.softmax_fraction_bits=4; args.max_softmax_qubits=args.max_qubits
    measured=NarrowMeasured(args,out)
    report={"status":"RUNNING",**source(),"candidate_sha256":conf["candidate_sha256"],"parent_candidate_sha256":args.v1_sha,
        "qiskit":qiskit.__version__,"aer":qiskit_aer.__version__,"physical_qpu":False,"persistent_coherent_state":False,
        "scope":{"families":families,"layers":layers,"kinds":kinds,"head_ids":head_ids,
                 "full_vocabulary":head_ids is None or len(head_ids)==vocab},
        "classical_untargeted_operators":"same trained QFull expectation emulator",
        "classical_boundary":["embedding lookup","input amplitude/range/code encoding","fixed parameter/position coefficients",
            "structural masks and reshapes","quantization round/clip","block reduction and readout rescaling",
            "measured innovation history storage","logits/metric processing"],
        "no_classical_target_fallback":True,"dataset":meta,"shots_per_circuit":shots,
        "planned_circuits":needed,"planned_by_operator":detail,"preflight_relative_logit_rmse":parity,
        "rows":[],"resources":measured.stats}
    save_report(out,report)
    try:
        with torch.inference_mode():
            for j,seq in enumerate(seqs):
                measured.sample=j
                ids=torch.tensor([seq],device=args.device)
                b=QFullBackend(shots,0.,args.seed+j,str(ids.device),measured=measured,**kwargs)
                tick=time.perf_counter(); before=measured.stats["circuits"]
                with qfull(model,bank,cal,b,head_ids=head_ids):
                    z=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
                expected=means[j]; opt=optimized_means[j]
                if b.planned!=plans[j] or measured.stats["circuits"]-before!=sum(plans[j].values()):
                    raise RuntimeError("Measured coverage differs from preflight")
                if z.shape!=expected.shape or not torch.isfinite(z).all(): raise RuntimeError("Invalid measured logits")
                diff=z-expected; parity=opt-expected
                row={"sample":j,"input_ids":seq,"seconds":time.perf_counter()-tick,
                    "relative_logit_rmse":float((diff.square().sum()/expected.square().sum().clamp_min(1e-20)).sqrt()),
                    "optimized_emulator_vs_explicit_relative_rmse":float((parity.square().sum()/expected.square().sum().clamp_min(1e-20)).sqrt()),
                    "top1_agreement":float((z.argmax(-1)==expected.argmax(-1)).float().mean()),"clipping":b.clipping}
                if report["scope"]["full_vocabulary"]:
                    targets=ids[0,1:,None].cpu()
                    row["nll"]={name:float(-p[:-1].log_softmax(-1).gather(-1,targets).mean()) for name,p in (("measured",z),("explicit_mean",expected),("optimized_mean",opt))}
                else: row["metric_scope"]="fixed uniform vocabulary subset only; no full-vocabulary perplexity"
                report["rows"].append(row); save_report(out,report)
        if measured.stats["circuits"]!=needed or measured.stats["shots"]!=needed*shots: raise RuntimeError("Final shot/coverage mismatch")
        for r in measured.stats["local_operator_errors"].values():
            r["rmse"]=math.sqrt(r["sse"]/r["elements"])
            r["mae"]=r["sae"]/r["elements"]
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
            if z.testzip() is not None: raise RuntimeError("CRC failure")
        archive(root)
    print("STATUS COMPLETE QFULL_MEASURE",out,flush=True)


def archive(root):
    import os
    target=root/"research-results.zip"
    tmp=root/f"research-results-{os.getpid()}.tmp"
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.glob("*/report.json")):
            z.write(path,str(path.relative_to(root)))
        for path in (root/"training").glob("*/candidate.json"):
            z.write(path,str(path.relative_to(root)))
        for name in ("export-status.json","hf-upload.json"):
            if (root/name).exists(): z.write(root/name,name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None: raise RuntimeError("CRC failure")
    tmp.replace(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="command",required=True)
    for cmd in ("train","evaluate","measure","export","upload"):
        s=subs.add_parser(cmd)
        s.add_argument("--run-dir",required=True)
        s.add_argument("--v1-dir",default="results/qcenn24-final-v1")
        s.add_argument("--v1-sha",default=PARENT_SHA)
        s.add_argument("--persistent-memory",action="store_true")
        s.add_argument("--v2-dir",default="results/qcenn24-qfull-v2")
        s.add_argument("--v2-sha",default=V2_SHA)
        s.add_argument("--device",default="cuda")
        s.add_argument("--threads",type=int,default=32)
        s.add_argument("--seed",type=int,default=20261204)
        s.add_argument("--block",type=int,default=128)
        s.add_argument("--shots",type=int,default=1048576)
        if cmd=="upload":
            s.add_argument("--hf-repo")
            s.add_argument("--public",action="store_true")
            s.add_argument("--allow-partial-evaluation",action="store_true")
            s.add_argument("--allow-unmeasured-release",action="store_true")
            s.add_argument("--allow-failed-quality-gate",action="store_true")
        elif cmd=="export":
            pass
        elif cmd=="train":
            s.add_argument("--checkpoint",default="results/qwen35-hybrid-20261203-211247/training/trained.pt")
            s.add_argument("--start-from",choices=["v1","v2","reference"],default="v1")
            s.add_argument("--steps",default="150,150,200,100,150,200,100,200,400")
            s.add_argument("--seq-len",type=int,default=64)
            s.add_argument("--train-windows",type=int,default=2048)
            s.add_argument("--val-windows",type=int,default=16)
            s.add_argument("--chat-seq-len",type=int,default=192)
            s.add_argument("--chat-train-windows",type=int,default=512)
            s.add_argument("--chat-val-windows",type=int,default=16)
            s.add_argument("--chat-file")
            s.add_argument("--chat-revision")
            s.add_argument("--lr",type=float,default=.0001)
            s.add_argument("--lr-end",type=float,default=.00001)
            s.add_argument("--kl-weight",type=float,default=2.)
            s.add_argument("--eos-weight",type=float,default=.25)
            s.add_argument("--reg-weight",type=float,default=.01)
            s.add_argument("--min-chat-agreement",type=float,default=.75)
            s.add_argument("--max-chat-kl",type=float,default=.35)
            s.add_argument("--max-chat-nll-delta",type=float,default=.3)
            s.add_argument("--noise-every",type=int,default=8)
            s.add_argument("--noise-val-windows",type=int,default=2)
            s.add_argument("--eval-every",type=int,default=50)
            s.add_argument("--log-every",type=int,default=10)
            s.add_argument("--patience",type=int,default=4)
        elif cmd=="evaluate":
            s.add_argument("--wiki-windows",type=int,default=64)
            s.add_argument("--wiki-seq-len",type=int,default=128)
            s.add_argument("--noise-seeds",type=int,default=3)
            s.add_argument("--match-v1",action="store_true")
            s.add_argument("--include-stages",action="store_true")
            s.add_argument("--tasks",default="mmlu-pro,piqa,mmmlu-de,mmlu-redux-ok,ceval,supergpqa,mmlu-prox-de,mmlu-prox-fr,mmlu-prox-zh,include-de,include-fa,include-fr,global-piqa-de,global-piqa-zh,mmmlu-fr,mmmlu-es,gpqa,hmmt-feb25,hmmt-nov25,ifeval")
            s.add_argument("--limit",type=int,default=100)
            s.add_argument("--gpqa-csv")
            s.add_argument("--ifeval-root")
            s.add_argument("--max-context",type=int,default=2048)
            s.add_argument("--generate",type=int,default=256)
            s.add_argument("--prompt-count",type=int,default=10)
        else:
            s.add_argument("--measure-name",default="measured-qfull")
            s.add_argument("--bundle")
            s.add_argument("--measure-families",default="rope")
            s.add_argument("--measure-layers",default="3")
            s.add_argument("--measure-kinds",default="")
            s.add_argument("--measure-seq-len",type=int,default=2)
            s.add_argument("--measure-samples",type=int,default=1)
            s.add_argument("--head-size",type=int,default=0)
            s.add_argument("--token-ids")
            s.add_argument("--max-qubits",type=int,default=14)
            s.add_argument("--max-circuits",type=int,default=30000)
            s.add_argument("--batch-circuits",type=int,default=32)
            s.add_argument("--plan-only",action="store_true")
            s.add_argument("--max-parity-rmse",type=float,default=.02)
    args=p.parse_args()
    if args.threads<1 or args.shots<1 or args.block<2 or args.block>256 or args.block&(args.block-1): p.error("Invalid common settings")
    if args.persistent_memory and args.command=="measure":
        p.error("Use scripts/run_qwen35_qmemory.py measure for V3 circuit validation")
    if args.persistent_memory and args.command=="evaluate" and args.include_stages:
        p.error("V3 uses a single joint stage; omit --include-stages")
    if args.command=="train":
        if args.persistent_memory != (args.start_from=="v2"):
            p.error("V3 requires --persistent-memory --start-from v2; V2 uses v1/reference")
        if min(args.seq_len,args.train_windows,args.val_windows,args.chat_seq_len,args.chat_train_windows,args.chat_val_windows,args.noise_every,args.noise_val_windows,args.eval_every,args.log_every)<1 or args.seq_len<2 or args.chat_seq_len<3 or not 0<args.lr_end<=args.lr or args.patience<0: p.error("Invalid training settings")
        training(args)
    elif args.command=="evaluate":
        if min(args.wiki_windows,args.limit,args.generate,args.max_context)<1 or args.wiki_seq_len<2 or args.noise_seeds<0 or args.prompt_count<0: p.error("Invalid evaluation settings")
        evaluate(args)
    elif args.command=="measure":
        if min(args.measure_samples,args.max_circuits,args.batch_circuits)<1 or args.measure_seq_len<2 or not 11<=args.max_qubits<=14: p.error("Invalid measurement settings")
        if Path(args.measure_name).name!=args.measure_name or args.measure_name in (".",".."): p.error("Invalid measure name")
        measure(args)
    else:
        from export_qwen35_qfull import export,upload
        (export if args.command=="export" else upload)(args)


if __name__=="__main__":
    main()
