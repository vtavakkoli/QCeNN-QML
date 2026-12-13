#!/usr/bin/env python3
"""V8.9 quantum-first teacher-only distillation, quantum language generation and evaluation."""
import argparse, hashlib, json, math, os, random, shutil, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from qcenn_qml.quantum_diffusion_v890 import QuantumFirst89,VERSION
from qcenn_qml.quantum_diffusion_v810 import MASK,PAD
from qcenn_qml.diffusion_data_v810 import split_rows,prompt_key,prompt_ids,make_blocks,target_index,corrupt,fixed_inputs
from run_qcenn_v700 import sha
from run_qcenn_v800 import input_weights

TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
MODEL="HuggingFaceTB/SmolLM2-135M-Instruct"
REV="12fd25f77366fa6b3b4b768ec3050bf629380bac"
DOLLY_REV="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"

def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(x,indent=2,default=str,allow_nan=False)+"\n"); t.replace(p)
def save(p,x):
    p=Path(p); t=p.with_suffix(".tmp"); torch.save(x,t); t.replace(p)
def generator(device,seed): return torch.Generator(device=device).manual_seed(seed)
def files_hash(root): return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
def check_files(root,hashes):
    if any(not (root/p).is_file() or sha(root/p)!=v for p,v in hashes.items()): raise RuntimeError("Artifact integrity mismatch")

def prepare(a):
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    out=a.cache; out.mkdir(parents=True,exist_ok=False)
    if a.chat_file: source=a.chat_file
    else: source=Path(hf_hub_download("databricks/databricks-dolly-15k","databricks-dolly-15k.jsonl",repo_type="dataset",revision=DOLLY_REV))
    embedding,weight_path=input_weights(a)
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    if len(tok)!=len(embedding) or tok.eos_token_id is None: raise RuntimeError("Tokenizer/embedding mismatch")
    if getattr(a, "grouped_composition", False):
        from run_qcenn_v820 import grouped_composition_split
        rows = grouped_composition_split(source, a.examples, a.validation, a.test_examples)
    else:
        rows = split_rows(source,a.examples,a.validation,a.test_examples,a.seed)
    data={name:make_blocks(part,tok,a.context,a.block,a.max_answer,answer_space=getattr(a,"answer_space",False)) for name,part in rows.items()}
    for name,d in data.items():
        valid=d["answer"]>=0
        if not bool(valid.any()) or bool((d["answer"][valid]>=len(embedding)).any()) or bool((d["prompt"]>=len(embedding)).any()): raise RuntimeError("Invalid prepared tokens")
        print("PREPARED",name,len(d["answer"]),"blocks",int(valid.sum()),"targets",flush=True)
    tok.save_pretrained(out/"tokenizer")
    save(out/"data.pt",data); save(out/"embedding.pt",embedding)
    # Test texts are stored separately and never opened by training workers.
    write(out/"test-prompts.json",rows["test"])
    split={name:[prompt_key(p) for p,_ in part] for name,part in rows.items()}
    if len(set(sum(split.values(),[])))!=sum(map(len,split.values())): raise RuntimeError("Split leakage")
    report={"version":VERSION,"model":a.model,"revision":a.revision,"source_file_sha256":sha(weight_path),
      "dataset_sha256":sha(source),"dataset_revision":None if a.chat_file else DOLLY_REV,"seed":a.seed,
      "context":a.context,"block":a.block,"max_answer":a.max_answer,"eos":tok.eos_token_id,"vocab":len(embedding),
      "split":split,"statistics":{k:{"blocks":len(d["answer"]),"targets":int((d["answer"]>=0).sum()),
         "eos_targets":int((d["answer"]==tok.eos_token_id).sum()),"truncated_answers":d["truncated_answers"]} for k,d in data.items()},
      "files":files_hash(out)}
    if getattr(a, "grouped_composition", False):
        report["grouped_composition"] = True
    if getattr(a, "answer_space", False):
        report["answer_space"] = True
        report["version"] = VERSION
    write(out/"cache.json",report)

def cache_load(root,include_test=False):
    meta=read(root/"cache.json")
    if meta["version"] not in (VERSION,"qcenn-v8.1.0","qcenn-v8.2.0","qcenn-v8.3.0","qcenn-v8.4.0","qcenn-v8.5.0","qcenn-v8.6.0"): raise RuntimeError("Wrong cache version")
    check_files(root,meta["files"])
    data=torch.load(root/"data.pt",map_location="cpu",weights_only=True)
    embedding=torch.load(root/"embedding.pt",map_location="cpu",weights_only=True)
    if not include_test: data.pop("test",None)
    return meta,data,embedding

def move(d,device): return {k:v.to(device) if torch.is_tensor(v) else v for k,v in d.items()}

def subset_index(d,limit,seed):
    ix=target_index(d)
    if len(ix)>limit:
        g=generator(ix.device,seed); ix=ix[torch.randperm(len(ix),device=ix.device,generator=g)[:limit]]
    return ix

@torch.no_grad()
def validation(model,d,ix,batch,seed):
    values={}
    for mode in ("ar","diffusion","full_mask"):
        g=generator(ix.device,seed)
        total=0.
        for part in ix.split(batch):
            x,p,y=corrupt(d,part,"diffusion" if mode=="full_mask" else mode,g,full_mask_fraction=1. if mode=="full_mask" else .2,causal_fraction=0. if mode=="full_mask" else .2)
            total-=model(x,p,y).sum().item()
        values[mode+"_nll"]=total/len(ix)
    if not all(map(math.isfinite,values.values())): raise RuntimeError("Nonfinite validation")
    values["selection_nll"]=.5*values["ar_nll"]+.25*values["diffusion_nll"]+.25*values["full_mask_nll"]
    values["targets"]=len(ix)
    return values

def architecture(version):
    if version!=VERSION: raise ValueError("Expected V8.9 quantum-first checkpoint")
    return QuantumFirst89

@torch.no_grad()
def distill(a):
    """Cache only causal teacher outputs on TRAIN targets, never validation/test."""
    from transformers import AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    meta,data,_=cache_load(a.cache)
    if a.teacher_cache is None: raise ValueError("--teacher-cache required")
    root=a.teacher_cache; root.mkdir(parents=True,exist_ok=False)
    source=Path(meta["model"])/"model.safetensors"
    if not source.is_file():
        source=Path(hf_hub_download(meta["model"],"model.safetensors",revision=meta["revision"]))
    if sha(source)!=meta["source_file_sha256"]: raise RuntimeError("Teacher weight SHA mismatch")
    dtype=torch.bfloat16 if a.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    teacher=AutoModelForCausalLM.from_pretrained(meta["model"],revision=meta["revision"],torch_dtype=dtype,
        use_safetensors=True,trust_remote_code=False).eval().to(a.device)
    if teacher.config.vocab_size!=meta["vocab"] or a.kd_topk>=meta["vocab"]: raise RuntimeError("Teacher vocabulary mismatch")
    d=move(data["train"],a.device); index=subset_index(d,a.kd_targets,meta["seed"]+890)
    rng=generator(a.device,meta["seed"]+891); parts=[]; probs=[]; masses=[]; gold_loss=0.
    start=time.monotonic()
    for part in index.split(a.batch):
        x,pos,gold=corrupt(d,part,"ar",rng)
        # Causal input has right-aligned prompt and only the visible answer prefix.
        valid=x>=0; input_ids=x.clamp_min(0); positions=(valid.long().cumsum(1)-1).clamp_min(0)
        hidden=teacher.model(input_ids=input_ids,attention_mask=valid.long(),position_ids=positions,
            use_cache=False,return_dict=True).last_hidden_state
        h=hidden[torch.arange(len(x),device=x.device),meta["context"]+pos-1]
        logits=teacher.get_output_embeddings()(h).float()
        lp=logits.log_softmax(-1)
        if not torch.isfinite(lp).all(): raise RuntimeError("Nonfinite teacher logits")
        top,ids=lp.topk(a.kd_topk,dim=-1)
        gold_loss-=float(lp.gather(1,gold[:,None]).sum())
        parts.append(ids.cpu()); probs.append(top.exp().cpu()); masses.append(top.exp().sum(-1).cpu())
        if len(parts)%32==0: print("V89_TEACHER",min(len(parts)*a.batch,len(index)),len(index),flush=True)
    data_out={"indices":index.cpu(),"ids":torch.cat(parts),"prob":torch.cat(probs)}
    save(root/"targets.pt",data_out)
    report={"version":VERSION,"scope":"train-only causal targets","cache_sha256":sha(a.cache/"cache.json"),
        "teacher_weights_sha256":sha(source),"teacher_model":meta["model"],"teacher_revision":meta["revision"],
        "n":len(index),"topk":a.kd_topk,"mean_topk_mass":float(torch.cat(masses).mean()),
        "teacher_train_subset_nll":gold_loss/len(index),"sha256":sha(root/"targets.pt"),"seconds":time.monotonic()-start}
    write(root/"teacher.json",report); print("V89_TEACHER_COMPLETE",report,flush=True)

def load_teacher(a,meta,d):
    if not a.kd_weight: return None,None
    if a.teacher_cache is None: raise ValueError("KD needs --teacher-cache")
    r=read(a.teacher_cache/"teacher.json")
    if r["version"] not in (VERSION,"qcenn-v8.4.0","qcenn-v8.6.0") or r["scope"]!="train-only causal targets" or r["cache_sha256"]!=sha(a.cache/"cache.json") or r["teacher_weights_sha256"]!=meta["source_file_sha256"] or sha(a.teacher_cache/"targets.pt")!=r["sha256"]:
        raise RuntimeError("Teacher cache identity mismatch")
    t=torch.load(a.teacher_cache/"targets.pt",map_location="cpu",weights_only=True)
    ix,y,p=t["indices"],t["ids"],t["prob"]
    if ix.shape!=(r["n"],2) or y.shape!=p.shape or y.shape!=(r["n"],r["topk"]) or len(ix)==0:
        raise RuntimeError("Invalid teacher cache shape")
    if bool(((ix[:,0]<0)|(ix[:,0]>=len(d["answer"]))|(ix[:,1]<0)|(ix[:,1]>=meta["block"])).any()) or bool(((y<0)|(y>=meta["vocab"])).any()) or not torch.isfinite(p).all() or bool((p<0).any()) or bool((p.sum(-1)>1.00001).any()):
        raise RuntimeError("Invalid teacher cache values")
    ix=ix.to(a.device)
    if bool((d["answer"][ix[:,0],ix[:,1]]<0).any()): raise RuntimeError("Teacher target is padding")
    ordered=y.sort(dim=-1).values
    if bool((ordered[:,1:]==ordered[:,:-1]).any()): raise RuntimeError("Duplicate teacher candidate")
    if len(torch.unique(ix,dim=0))!=len(ix): raise RuntimeError("Duplicate teacher position")
    return move(t,a.device),r

def replace_visible(ids,context,rate,vocab,rng):
    """Corrupt only revealed answer slots, never prompt or masked target."""
    answer=ids[:,context:]
    choose=(torch.rand(answer.shape,device=ids.device,generator=rng)<rate)&(answer>=0)
    replacement=torch.randint(vocab,answer.shape,device=ids.device,generator=rng)
    return torch.cat((ids[:,:context],torch.where(choose,replacement,answer)),dim=1)

def grouped_distillation_loss(student_logp,teacher_prob):
    """Cross entropy over distinct teacher top-K outcomes plus 'other' bin.

    Preserves absolute teacher mass; does not renormalize away the tail.
    """
    sp=student_logp.exp().sum(-1).clamp(max=1.-1e-7)
    tp=teacher_prob.sum(-1).clamp(max=1.)
    return (-(teacher_prob*student_logp).sum(-1)-(1-tp)*torch.log1p(-sp)).mean()

def sequence_batch(data,blocks,rng):
    """Complete gold blocks, causal joint log probability factorization."""
    n=len(data["answer"]); device=data["answer"].device
    selected=torch.randint(n,(blocks,),device=device,generator=rng)
    valid=(data["answer"][selected]>=0).nonzero(as_tuple=False)
    ix=torch.stack((selected[valid[:,0]],valid[:,1]),dim=1)
    return corrupt(data,ix,"ar",rng)

def first_blocks(data):
    src=data["source"]
    first=torch.ones_like(src,dtype=torch.bool)
    first[1:]=src[1:]!=src[:-1]
    result=first.nonzero(as_tuple=True)[0]
    if len(result)!=len(torch.unique(src)): raise ValueError("Noncontiguous source blocks")
    return result

def contrast_batch(data,first,blocks,rng):
    """Same answer targets, different original prompt; no answer in history."""
    device=first.device; n=len(first)
    if n<2: raise ValueError("Contrast training needs two distinct source prompts")
    a=torch.randint(n,(blocks,),device=device,generator=rng)
    b=(a+torch.randint(1,n,(blocks,),device=device,generator=rng))%n
    true,wrong=first[a],first[b]
    valid=(data["answer"][true]>=0).nonzero(as_tuple=False)
    group,pos=valid[:,0],valid[:,1]
    gold=data["answer"][true[group],pos]
    masked=torch.full((len(pos),data["answer"].shape[1]),MASK,device=device,dtype=torch.long)
    x=torch.cat((data["prompt"][true[group]],masked),1)
    z=torch.cat((data["prompt"][wrong[group]],masked),1)
    return torch.cat((x,z)),torch.cat((pos,pos)),torch.cat((gold,gold)),group

def contrast_loss(lp,group,blocks,margin):
    n=len(group)
    delta=lp[:n]-lp[n:]
    total=lp.new_zeros(blocks).scatter_add(0,group,delta)
    count=lp.new_zeros(blocks).scatter_add(0,group,torch.ones_like(delta))
    return torch.relu(margin-total/count.clamp_min(1)).mean()

@torch.no_grad()
def model_rollin(model,x,target,context,rate,rng):
    """One model-sampled visible slot per selected row; no future target leak."""
    visible=x[:,context:]>=0
    use=(torch.rand(len(x),device=x.device,generator=rng)<rate)&visible.any(1)
    rows=use.nonzero(as_tuple=True)[0]
    if not len(rows): return x,0
    # Draw a visible slot uniformly. The supervised target remains masked.
    p=torch.multinomial(visible[rows].float(),1,generator=rng)[:,0]
    query=x[rows].clone()
    query[torch.arange(len(rows),device=x.device),context+p]=MASK
    sampled,_=model.sample(model.encode(query,p),rng)
    out=x.clone(); out[rows,context+p]=sampled
    return out,len(rows)

def short_targets(data,eos,max_tokens):
    src=data["source"]
    n=int(src.max())+1
    lengths=torch.zeros(n,dtype=torch.long,device=src.device).scatter_add(0,src,(data["answer"]>=0).sum(1))
    ends=torch.zeros_like(lengths).scatter_add(0,src,(data["answer"]==eos).sum(1))
    ok=(lengths<=max_tokens)&(ends==1)
    return ((data["answer"]>=0)&ok[src,None]).nonzero(as_tuple=False)

def curriculum_draw(all_targets,short,batch,step,steps,enabled,rng):
    # First quarter 75% short, second quarter 40%, then uniform full corpus.
    ratio=(.75 if step<=steps/4 else .40 if step<=steps/2 else 0.) if enabled else 0.
    n=int(batch*ratio)
    device=all_targets.device
    x=all_targets[torch.randint(len(all_targets),(batch-n,),device=device,generator=rng)]
    if not n: return x
    y=short[torch.randint(len(short),(n,),device=device,generator=rng)]
    return torch.cat((x,y))[torch.randperm(batch,device=device,generator=rng)]

def train(a,rank=0,world=1):
    if rank==0: a.run.mkdir(parents=True,exist_ok=False)
    if world>1: dist.barrier()
    start=time.monotonic(); meta,data,embedding=cache_load(a.cache)
    config=dict(context=meta["context"],block=meta["block"],entangle=not a.no_ring,chunk=a.chunk,passes=a.passes,linked=a.readout=="linked")
    version=VERSION
    model=architecture(version)(embedding,**config)
    if a.prior_alpha>0: model.initialize_prior(data["train"]["answer"],a.prior_alpha)
    model=model.to(a.device)
    wrapped=DistributedDataParallel(model,device_ids=[torch.cuda.current_device()] if a.device.startswith("cuda") else None,broadcast_buffers=False) if world>1 else model
    train_data=move(data["train"],a.device); index=target_index(train_data)
    short=short_targets(train_data,meta["eos"],a.short_tokens)
    if a.curriculum and len(short)==0: raise RuntimeError("No complete short answers; use --no-curriculum or a larger --short-tokens")
    kd,kd_report=load_teacher(a,meta,train_data)
    first=first_blocks(train_data) if a.contrast_weight else None
    if rank==0:
        vd=move(data["validation"],a.device); vi=subset_index(vd,a.validation_targets,meta["seed"]+9000)
        shutil.copytree(a.cache/"tokenizer",a.run/"tokenizer")
        report=dict(version=version,status="RUNNING",config=config,mode=a.mode,args=vars(a),
          cache_sha256=sha(a.cache/"cache.json"),dataset_sha256=meta["dataset_sha256"],world_size=world,
          logical_qubits=model.qubits,global_batch=a.batch*world,parameters=sum(p.numel() for p in model.parameters()),
          parameter_groups={k:v.numel() for k,v in model.named_parameters()},train_targets=len(index),
          tokenizer_sha256=files_hash(a.run/"tokenizer"),history=[],validation_seed=meta["seed"]+9000,training_engine="classical exact differentiable quantum contraction")
        report["answer_space"]=meta.get("answer_space",False)
        report["split_statistics"]=meta["statistics"]
        report["teacher_distillation"]=kd_report
        report["kd_weight"]=a.kd_weight
        report["vocabulary_encoding"]="native token IDs"
        report["sequence_weight"]=a.seq_weight
        report["rollin_rate"]=a.rollin_rate
        report["contrast_weight"]=a.contrast_weight
        report["contrast_margin"]=a.contrast_margin
        report["readout_wires"]=list(model.read_wires)
        report["curriculum"]={"enabled":a.curriculum,"short_tokens":a.short_tokens,"short_targets":len(short),"all_targets":len(index),"prior_alpha":a.prior_alpha}
        report["quantum_boundary"]="No classical learned contextual model or output head; classical token-local input gate preparation and scheduling"
        report["source_sha256"]={str(p.relative_to(Path(__file__).resolve().parents[1])):sha(p) for p in (Path(__file__).resolve(),
          Path(__file__).resolve().parents[1]/"src/qcenn_qml/quantum_diffusion_v890.py",
          Path(__file__).resolve().parents[1]/"src/qcenn_qml/quantum_diffusion_v810.py",
          Path(__file__).resolve().parents[1]/"src/qcenn_qml/diffusion_data_v810.py")}
        best=math.inf
        def check(step):
            nonlocal best
            model.eval()
            v=validation(model,vd,vi,a.batch,meta["seed"]+9001); v.update(step=step,seconds=time.monotonic()-start)
            if v["selection_nll"]<best:
                best=v["selection_nll"]; report["best_step"]=step; report["best_validation"]=v
                save(a.run/"candidate.pt",model.state_dict()); report["checkpoint_sha256"]=sha(a.run/"candidate.pt")
            report["history"].append(v); write(a.run/"training.json",report); model.train()
            print("V89_VALIDATION",a.mode,a.readout,step,v,flush=True)
        check(0)
    if world>1: dist.barrier()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=a.lr*.1)
    rng=generator(a.device,a.seed+rank*100003+1)
    model.train()
    for step in range(1,a.steps+1):
        chosen=curriculum_draw(index,short,a.batch,step,a.steps,a.curriculum,rng)
        x,pos,gold=corrupt(train_data,chosen,a.mode,rng)
        if a.mode=="diffusion" and a.visible_noise:
            x=replace_visible(x,meta["context"],a.visible_noise,meta["vocab"],rng)
        roll_count=0
        if a.mode=="diffusion" and step>a.rollin_warmup and a.rollin_rate:
            x,roll_count=model_rollin(model,x,pos,meta["context"],a.rollin_rate,rng)
        opt.zero_grad(set_to_none=True)
        kx=kp=kg=sx=sp=sg=None
        if kd is not None:
            ki=torch.randint(len(kd["indices"]),(a.kd_batch,),device=a.device,generator=rng)
            kx,kp,_=corrupt(train_data,kd["indices"][ki],"ar",rng)
            kg=kd["ids"][ki]
        if a.seq_weight:
            sx,sp,sg=sequence_batch(train_data,a.seq_blocks,rng)
        seq_n=len(sg) if sg is not None else 0
        if a.contrast_weight:
            cx,cp,cg,group=contrast_batch(train_data,first,a.contrast_blocks,rng)
            sx,sp,sg=(cx,cp,cg) if sx is None else (torch.cat((sx,cx)),torch.cat((sp,cp)),torch.cat((sg,cg)))
        output=wrapped(x,pos,gold,kx,kp,kg,sx,sp,sg)
        if isinstance(output,tuple): hard,lp,seq=output
        else: hard=output; lp=seq=hard[:0]
        hard_loss=-hard.mean()
        soft=grouped_distillation_loss(lp,kd["prob"][ki]) if kd is not None else hard_loss.new_zeros(())
        seq_loss=-seq[:seq_n].mean() if a.seq_weight else hard_loss.new_zeros(())
        contrast=contrast_loss(seq[seq_n:],group,a.contrast_blocks,a.contrast_margin) if a.contrast_weight else hard_loss.new_zeros(())
        loss=(1-a.kd_weight-a.seq_weight-a.contrast_weight)*hard_loss+a.kd_weight*soft+a.seq_weight*seq_loss+a.contrast_weight*contrast
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step(); sched.step()
        if rank==0 and (step==1 or step%a.log_every==0):
            print("V89_STEP",a.mode,a.readout,step,float(loss.detach()),"hard",float(hard_loss.detach()),"kd",float(soft.detach()),"sequence",float(seq_loss.detach()),"contrast",float(contrast.detach()),"rollin_rows",roll_count,"seconds",time.monotonic()-start,flush=True)
        if step%a.eval_interval==0 or step==a.steps:
            if rank==0: check(step)
            if world>1: dist.barrier()
    if rank==0:
        report.update(status="COMPLETE_CANDIDATE",validation_improved=best<report["history"][0]["selection_nll"],
            training_seconds=time.monotonic()-start,steps_completed=a.steps)
        write(a.run/"training.json",report)
        print("V89_FINISH",a.mode,a.readout,best,flush=True)

def restore(run,device):
    from transformers import AutoTokenizer
    r=read(run/"training.json")
    if r["status"]!="COMPLETE_CANDIDATE" or sha(run/"candidate.pt")!=r["checkpoint_sha256"]: raise RuntimeError("Incomplete/wrong checkpoint")
    check_files(run/"tokenizer",r["tokenizer_sha256"])
    ck=torch.load(run/"candidate.pt",map_location="cpu",weights_only=True)
    m=architecture(r["version"])(ck["embedding"],**r["config"])
    m.load_state_dict(ck,strict=True)
    if r["vocabulary_encoding"]!="native token IDs" or list(m.read_wires)!=r["readout_wires"]: raise RuntimeError("Invalid readout manifest")
    m=m.to(device).bind()
    m.answer_space = r.get("answer_space", False)
    tok=AutoTokenizer.from_pretrained(run/"tokenizer",local_files_only=True,trust_remote_code=False)
    if len(tok)!=m.vocab: raise RuntimeError("Tokenizer mismatch")
    return m,tok,r

def measured_batch(m,x,p,a,seed):
    """Independent position circuits in one Aer batch; no learned host decoder."""
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    if len(x)!=len(p) or len(x)<1: raise ValueError("Empty measurement batch")
    start=time.monotonic()
    circuits=[m.circuit(x[i:i+1],p[i:i+1]) for i in range(len(p))]
    device=getattr(a,"aer_device","CPU")
    method=getattr(a,"aer_method","statevector")
    if method=="matrix_product_state" and device!="CPU": raise ValueError("MPS requires CPU")
    parallel=min(len(circuits),a.threads) if device=="CPU" else 1
    options=dict(method=method,device=device,max_parallel_threads=a.threads,max_parallel_experiments=parallel,
        max_memory_mb=getattr(a,"aer_memory_mb",4096))
    if method=="statevector": options.update(precision="single",statevector_parallel_threshold=14)
    else: options.update(matrix_product_state_truncation_threshold=0.,mps_sample_measure_algorithm="mps_apply_measure")
    sim=AerSimulator(**options)
    print("V89_TRANSPILE_START",len(circuits),m.qubits,flush=True)
    qcs=transpile(circuits,sim,optimization_level=0)
    compiled=time.monotonic()
    print("V89_AER_START",len(qcs),a.shots,flush=True)
    result=sim.run(qcs,shots=a.shots,seed_simulator=seed).result()
    if not result.success: raise RuntimeError(str(result.status))
    elapsed=time.monotonic()-compiled; tokens=[]; records=[]
    print("V89_AER_COMPLETE",elapsed,flush=True)
    for i,qc in enumerate(qcs):
        raw=result.get_counts(i).int_outcomes()
        if sum(raw.values())!=a.shots or any(not 0<=t<m.vocab for t in raw): raise RuntimeError("Invalid measured code")
        counts=raw
        token=min(counts,key=lambda t:(-counts[t],t))
        tokens.append(token)
        records.append({"counts":counts,"raw_code_counts":raw,"shots":a.shots,"logical_qubits":qc.num_qubits,"gates":len(qc.data),
            "depth":qc.depth(),"compile_seconds":(compiled-start)/len(qcs),"simulation_seconds":elapsed/len(qcs),
            "batch_size":len(qcs),"batch_seed":seed,"batch_experiment":i,"parallel_experiments_requested":parallel,
            "aer_device":device,"aer_method":method,"timing_scope":"amortized batch wall time"})
    return tokens,records

def measured(m,x,p,a,seed):
    if len(x)!=1: raise ValueError("Single circuit required")
    y,r=measured_batch(m,x,p,a,seed)
    return y[0],r[0]

@torch.no_grad()
def predict(m,history,answer,positions,a,rng,seed):
    x,p=fixed_inputs(history,answer,positions,m.context)
    x,p=x.to(m.embedding.device),p.to(m.embedding.device)
    if a.engine=="aer":
        return measured_batch(m,x,p,a,seed)
    s=m.encode(x,p)
    y,lp=m.beam(s,a.beam) if a.engine=="beam" else m.mode(s) if a.engine=="mode" else m.sample(s,rng)
    return y.tolist(),[{"log_probability":float(v)} for v in lp]

@torch.no_grad()
def generate(m,tok,prompt,a,mode):
    history=prompt_ids(tok,prompt); initial=len(history); out=[]; trace=[]
    rng=generator(m.embedding.device,a.seed); control=random.Random(a.seed)
    finish="length"; calls=0
    schedule=getattr(a,"schedule","random")
    if schedule=="confidence" and a.engine not in ("beam","mode"): raise ValueError("Confidence reveal requires exact-probability diagnostics")
    while len(out)<a.new_tokens:
        b=[MASK]*m.block
        if mode=="ar":
            groups=[[j] for j in range(m.block)]
        else:
            order=list(range(m.block)); control.shuffle(order)
            # Fixed random reveal schedule independent of model likelihood.
            # Same number of quantum calls as AR when remask=0.
            steps=min(a.rounds,m.block)
            groups=[order[i*m.block//steps:(i+1)*m.block//steps] for i in range(steps)]
        for step,positions in enumerate(groups):
            if mode=="diffusion" and schedule=="confidence":
                remaining=[j for j in range(m.block) if b[j]==MASK]
                ys,details=predict(m,history,b,remaining,a,rng,a.seed+calls); calls+=len(remaining)
                chosen=sorted(range(len(remaining)),key=lambda i:(-details[i]["log_probability"],remaining[i]))[:len(positions)]
                positions=[remaining[i] for i in chosen]; tokens=[ys[i] for i in chosen]; records=[details[i] for i in chosen]
            else:
                tokens,records=predict(m,history,b,positions,a,rng,a.seed+calls); calls+=len(positions)
            for pos,y,r in zip(positions,tokens,records,strict=True):
                b[pos]=y; trace.append(dict(block=len(out)//m.block,round=step,position=pos,token=y,**r))
        # Optional refinement: random remasking; no teacher, no retrieval.
        if mode=="diffusion" and a.refine:
            for rstep in range(a.refine):
                count=max(1,m.block//4)
                if schedule=="confidence":
                    # Evaluate the CURRENT tokens, not the best alternatives.
                    from qcenn_qml.diffusion_data_v810 import fixed_inputs
                    allpos=list(range(m.block)); rx,rp=fixed_inputs(history,b,allpos,m.context)
                    dev=m.embedding.device
                    old=torch.tensor(b,device=dev,dtype=torch.long)
                    lp=m.logprob(m.encode(rx.to(dev),rp.to(dev)),old).tolist(); calls+=len(allpos)
                    positions=sorted(sorted(allpos,key=lambda j:(lp[j],j))[:count])
                else: positions=sorted(control.sample(range(m.block),count))
                for pos in positions: b[pos]=MASK
                tokens,records=predict(m,history,b,positions,a,rng,a.seed+calls); calls+=len(positions)
                for pos,y,r in zip(positions,tokens,records,strict=True):
                    b[pos]=y; trace.append(dict(block=len(out)//m.block,round=len(groups)+rstep,position=pos,token=y,remasked=True,**r))
        for y in b:
            if len(out)==a.new_tokens: break
            if y==tok.eos_token_id: finish="eos"; break
            out.append(y); history.append(y)
        if finish=="eos": break
    return dict(prompt=prompt,text=tok.decode(out,skip_special_tokens=True),raw_text=tok.decode(out,skip_special_tokens=False),
       output_ids=out,finish=finish,quantum_calls=calls,prompt_tokens=initial,trace=trace,engine=a.engine,mode=mode,schedule=schedule)

@torch.no_grad()
def score(m,tok,prefix,answer,batch,bidirectional=False):
    tokens=tok.encode((" " if getattr(m,"answer_space",False) else "")+answer,add_special_tokens=False)
    if not tokens: raise ValueError("Empty option")
    rows=[]; pos=[]; gold=[]
    for offset in range(0,len(tokens),m.block):
        history=prefix+tokens[:offset]; block=tokens[offset:offset+m.block]
        visible=block+[MASK]*(m.block-len(block))
        for j,y in enumerate(block):
            a=visible if bidirectional else block[:j]+[MASK]*(m.block-j)
            x,p=fixed_inputs(history,a,[j],m.context)
            rows.append(x[0]); pos.append(j); gold.append(y)
    device=m.embedding.device
    x=torch.stack(rows).to(device); p=torch.tensor(pos,device=device); y=torch.tensor(gold,device=device)
    return sum(m(a,b,c).sum().item() for a,b,c in zip(x.split(batch),p.split(batch),y.split(batch),strict=True))/len(y)

def fast50(a):
    from evaluate_qwen35_reference import get_task,mc_prompt
    from run_qcenn_v650 import item_hash
    m,tok,r=restore(a.run,a.device); a.gpqa_csv=None
    items,manifest=get_task(a.task,a)
    if len(items)!=a.limit or len({str(x["id"]) for x in items})!=len(items): raise RuntimeError("Incomplete benchmark")
    rows=[]
    for i,item in enumerate(items):
        prompt=mc_prompt(item,letters=a.task!="piqa"); prefix=prompt_ids(tok,prompt)
        neutral=prompt_ids(tok,"Choose the correct answer.")
        other=next((items[(i+j)%len(items)] for j in range(1,len(items)) if items[(i+j)%len(items)]["question"]!=item["question"]),None)
        if other is None: raise RuntimeError("Need distinct questions for shuffled control")
        wrong=dict(item,question=other["question"])
        wrong_prefix=prompt_ids(tok,mc_prompt(wrong,letters=a.task!="piqa"))
        causal=[score(m,tok,prefix,c,a.batch) for c in item["choices"]]
        denoise=[score(m,tok,prefix,c,a.batch,True) for c in item["choices"]]
        blind=[score(m,tok,neutral,c,a.batch) for c in item["choices"]]
        shuffled=[score(m,tok,wrong_prefix,c,a.batch) for c in item["choices"]]
        if not all(map(math.isfinite,causal+denoise+blind+shuffled)): raise RuntimeError("Nonfinite benchmark")
        row={"id":str(item["id"]),"item_sha256":item_hash(item),"gold":int(item["gold"]),"scores":causal,
             "denoise_scores":denoise,"blind_scores":blind,"shuffled_scores":shuffled,"shuffled_question_id":str(other["id"]),"prompt_tokens":len(prefix),"prefix_truncated":len(prefix)>m.context}
        for key,vals in (("prediction",causal),("denoise_prediction",denoise),("blind_prediction",blind),("shuffled_prediction",shuffled)):
            row[key]=max(range(len(vals)),key=vals.__getitem__)
        rows.append(row)
        if (i+1)%10==0: print("FAST_EVAL",a.task,i+1,len(items),flush=True)
    n=len(rows)
    def acc(k): return sum(x[k]==x["gold"] for x in rows)/n
    write(a.output or a.run/("fast50-"+a.task+".json"),dict(version=r["version"],status="COMPLETE_DIAGNOSTIC",task=a.task,manifest=manifest,
        checkpoint_sha256=r["checkpoint_sha256"],n=n,accuracy=acc("prediction"),denoise_accuracy=acc("denoise_prediction"),
        blind_accuracy=acc("blind_prediction"),shuffled_accuracy=acc("shuffled_prediction"),random_choice_baseline=sum(1/len(x["scores"]) for x in rows)/n,
        truncated=sum(x["prefix_truncated"] for x in rows),score="mean causal answer token log probability (primary); bidirectional pseudo-log likelihood (secondary)",rows=rows))
    print("FAST_EVAL_DONE",a.task,acc("prediction"),acc("denoise_prediction"),acc("blind_prediction"),acc("shuffled_prediction"),flush=True)

def probe(a):
    from v680_definitions import DEFINITIONS
    m,tok,r=restore(a.run,a.device); mode=a.decode_mode or r["mode"]
    unseen={"a neutrino":"A neutrino is a nearly massless electrically neutral particle.","a positron":"A positron is the antiparticle of an electron.",
      "a muon":"A muon is a heavier charged lepton related to the electron.","a gluon":"A gluon mediates the strong interaction between quarks.",
      "an isotope":"An isotope is a form of an element with a different neutron count.","an ion":"An ion is an atom or molecule with a net electric charge.",
      "a boson":"A boson is a particle with integer spin.","a fermion":"A fermion is a particle with half-integer spin."}
    rows=[]
    for k,ref in {**DEFINITIONS,**unseen}.items():
        v=generate(m,tok,f"Explain {k} in one short sentence.",a,mode)
        v.update(topic=k,reference=ref,known=k in DEFINITIONS,exact=v["text"].strip()==ref and v["finish"]=="eos",
           repeats_known=k in unseen and v["text"].strip() in DEFINITIONS.values())
        rows.append(v); print(k,repr(v["text"]),flush=True)
    write(a.output or a.run/"probe.json",dict(version=r["version"],checkpoint_sha256=r["checkpoint_sha256"],rows=rows,
       known_exact=sum(x["exact"] for x in rows if x["known"]),unseen_exact=sum(x["exact"] for x in rows if not x["known"]),
       unseen_repeating_known=sum(x["repeats_known"] for x in rows),note="Unseen facts are not inferable from definitions training; exact text is not semantic grading."))
    print("PROBE_DONE",sum(x["exact"] for x in rows if x["known"]),sum(x["repeats_known"] for x in rows),flush=True)

def heldout(a):
    m,tok,r=restore(a.run,a.device); meta,data,_=cache_load(a.cache,True)
    if sha(a.cache/"cache.json")!=r["cache_sha256"]: raise RuntimeError("Test cache mismatch")
    d=move(data["test"],a.device)
    ix=subset_index(d,a.validation_targets,a.seed+9000)
    v=validation(m,d,ix,a.batch,a.seed+9001)
    rows=[]
    for prompt,ref in read(a.cache/"test-prompts.json")[:a.test_generations]:
        x=generate(m,tok,prompt,a,a.decode_mode or r["mode"])
        x.update(reference=ref,exact=x["text"].strip()==ref.strip() and x["finish"]=="eos")
        expected=tok.encode((" " if r.get("answer_space") else "")+ref,add_special_tokens=False)
        x["token_exact"]=x["output_ids"]==expected and x["finish"]=="eos"
        x["reference_token_f1"]=reference_f1(x["output_ids"],expected)
        x["reference_tokens"]=len(expected)
        x.update(sentence_metrics(x["text"],x["output_ids"],prompt_ids(tok,prompt)))
        rows.append(x); print("HELDOUT",repr(x["text"]),flush=True)
    extra=dict(engine=a.engine,seed=a.seed,rounds=a.rounds,refine=a.refine,
        answer_space=r.get("answer_space",False),token_exact_matches=sum(x["token_exact"] for x in rows),
        average_words=sum(x["words"] for x in rows)/max(1,len(rows)),
        eos_count=sum(x["finish"]=="eos" for x in rows),
        sentence_like_count=sum(x["sentence_like"] for x in rows),
        mean_reference_token_f1=sum(x["reference_token_f1"] for x in rows)/max(1,len(rows)))
    extra["length_panels"]={}
    for key,panel in (("short",[x for x in rows if x["reference_tokens"]<=32]),("long",[x for x in rows if x["reference_tokens"]>32])):
        extra["length_panels"][key]={"n":len(panel),"exact":sum(x["token_exact"] for x in panel),"mean_reference_token_f1":sum(x["reference_token_f1"] for x in panel)/max(1,len(panel))}
    if meta.get("grouped_composition"):
        extra["by_instruction"]={}
        for name in ("order","reverse"):
            part=[x for x in rows if ("in reverse order:" in x["prompt"])==(name=="reverse")]
            extra["by_instruction"][name]=dict(n=len(part),correct=sum(x["token_exact"] for x in part))
    write(a.output or a.run/"heldout.json",dict(version=r["version"],checkpoint_sha256=r["checkpoint_sha256"],metrics=v,**extra,
      exact_matches=sum(x["exact"] for x in rows),generation_count=len(rows),rows=rows))

def verify(a):
    from qiskit import qpy
    m,tok,r=restore(a.run,"cpu")
    history=prompt_ids(tok,a.prompt); x,p=fixed_inputs(history,[MASK]*m.block,[0],m.context)
    path=a.output or a.run/"circuit-report.json"; qpath=path.with_suffix(".qpy")
    qpath.parent.mkdir(parents=True,exist_ok=True)
    with qpath.open("wb") as f: qpy.dump(m.circuit(x,p),f)
    print("V89_QPY",qpath,m.qubits,flush=True)
    if a.export_only:
        qc=m.circuit(x,p)
        write(path,dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],status="EXPORTED_ONLY",logical_qubits=m.qubits,
            logical_operations=len(qc.data),qpy_sha256=sha(qpath),full_circuit_executed=False,agreement=None,physical_qpu=False))
        return
    a.engine="aer"; token,record=measured(m,x,p,a,a.seed)
    # Independent reference exact quantum sample, compared with actual
    # terminal measurement marginals (not exhaustive joint parity).
    with torch.no_grad():
        state=m.encode(x,p)
        rng=generator("cpu",a.seed+123456)
        ys=torch.cat([m.sample(state.expand(n,-1),rng)[0] for n in [min(512,a.reference_shots-i) for i in range(0,a.reference_shots,512)]])
    counts=record["raw_code_counts"]; k=min(4,m.bits)
    def tv(shift):
        n=1<<k; ref=torch.bincount((ys>>shift)&(n-1),minlength=n).double()/len(ys)
        obs=torch.zeros(n,dtype=torch.double)
        for t,c in counts.items(): obs[(t>>shift)&(n-1)]+=c/a.shots
        return float((ref-obs).abs().sum()/2)
    bit_error=max(abs(sum(c for t,c in counts.items() if (t>>j)&1)/a.shots-float(((ys>>j)&1).float().mean())) for j in range(m.bits))
    threshold=max(.03,4*math.sqrt(.25*(1/a.shots+1/len(ys))))
    tv_threshold=2*math.sqrt((1<<k)*(1/a.shots+1/len(ys)))
    prefix,suffix=tv(m.bits-k),tv(0)
    nibble_tv=[tv(j) for j in (12,8,4,0)]
    agreement=max(nibble_tv)<=tv_threshold and bit_error<=threshold
    full=None
    if a.full_marginal:
        # Independent Aer MPS contraction, all 65,536 bit patterns.
        from run_qcenn_v870 import mps_output
        from qcenn_qml.quantum_diffusion_v870 import QuantumDiffusion87
        import numpy as np
        print("V89_FULL_MARGINAL_START",flush=True)
        qc=QuantumDiffusion87.compile(m.circuit(x,p,False))
        observed=mps_output(qc,QuantumDiffusion87.simulator(a.threads))
        m.double()
        expected=m.full(m.encode(x,p)).cpu().numpy()
        full={"tv":float(np.abs(observed[:m.vocab]-expected).sum()/2),
              "invalid_mass":float(np.abs(observed[m.vocab:]).sum()),
              "normalization_error":float(abs(observed.sum()-1))}
        agreement=agreement and full["tv"]<1e-5 and full["invalid_mass"]<1e-8 and full["normalization_error"]<1e-6
        print("V89_FULL_MARGINAL_COMPLETE",full,flush=True)
    write(path,dict(version=r["version"],checkpoint_sha256=r["checkpoint_sha256"],status="COMPLETE",prompt=a.prompt,
       full_circuit_executed=True,agreement=agreement,nibble_tv=nibble_tv,full_marginal=full,
       prefix_tv=prefix,suffix_tv=suffix,max_bit_error=bit_error,bit_threshold=threshold,tv_threshold=tv_threshold,
       reference_shots=len(ys),qpy_sha256=sha(qpath),invalid_shots=0,physical_qpu=False,token=token,
       marginal_scope="measured native vocabulary bits",**record))
    print("V89_VERIFY",m.qubits,nibble_tv,bit_error,agreement,flush=True)
    if not agreement: raise RuntimeError("Circuit agreement failed")

SENTENCE_PROMPTS=(
    "What is artificial intelligence?",
    "Explain quantum computing in simple words.",
    "What is a photon?",
    "Write a short sentence about a cat.",
    "What is the capital of Austria?",
    "Why do plants need sunlight?",
    "Explain why water freezes.",
    "Write two sentences about a rainy day.",
    "What is the difference between a proton and an electron?",
    "A train travels 120 kilometers in 90 minutes. What is its average speed in kilometers per hour?",
)
def reference_f1(ids,reference):
    from collections import Counter
    if not ids or not reference: return float(not ids and not reference)
    overlap=sum((Counter(ids)&Counter(reference)).values())
    return 2*overlap/(len(ids)+len(reference))


def sentence_metrics(text,ids,prompt_ids_list):
    import re
    words=re.findall(r"[^\W_]+",text.casefold(),flags=re.UNICODE)
    grams=list(zip(words,words[1:],words[2:]))
    return {"words":len(words),"tokens":len(ids),"distinct_word_ratio":len(set(words))/max(1,len(words)),
        "repeated_trigram_fraction":1-len(set(grams))/len(grams) if grams else 0.,
        "novel_token_fraction":sum(t not in set(prompt_ids_list) for t in ids)/max(1,len(ids)),
        "sentence_like":len(words)>=5 and bool(re.search(r"[.!?][\s\"]*$",text))}
def sentences(a):
    m,tok,r=restore(a.run,a.device); rows=[]
    for i,prompt in enumerate(SENTENCE_PROMPTS):
        cfg=argparse.Namespace(**vars(a)); cfg.seed=a.seed+i
        result=generate(m,tok,prompt,cfg,a.decode_mode or r["mode"])
        result.update(sentence_metrics(result["text"],result["output_ids"],prompt_ids(tok,prompt)))
        rows.append(result); print("V89_SENTENCE",i,repr(result["text"]),flush=True)
    write(a.output or a.run/("sentences-"+a.engine+".json"),dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],
        engine=a.engine,n=len(rows),sentence_like=sum(x["sentence_like"] for x in rows),eos=sum(x["finish"]=="eos" for x in rows),
        average_words=sum(x["words"] for x in rows)/len(rows),average_novel_token_fraction=sum(x["novel_token_fraction"] for x in rows)/len(rows),
        average_repeated_trigram_fraction=sum(x["repeated_trigram_fraction"] for x in rows)/len(rows),
        note="Surface-form diagnostics only; not semantic correctness. Prompts are development probes.",rows=rows))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",choices=("prepare","distill","train","generate","probe","heldout","fast50","verify","sentences"))
    p.add_argument("--chunk",type=int,default=16); p.add_argument("--readout",choices=("linked","independent"),default="linked")
    p.add_argument("--prior-alpha",type=float,default=.1); p.add_argument("--short-tokens",type=int,default=32)
    p.add_argument("--no-curriculum",dest="curriculum",action="store_false"); p.set_defaults(curriculum=True)
    p.add_argument("--seq-weight",type=float,default=.2); p.add_argument("--seq-blocks",type=int,default=2)
    p.add_argument("--contrast-weight",type=float,default=.05); p.add_argument("--contrast-blocks",type=int,default=1); p.add_argument("--contrast-margin",type=float,default=.15)
    p.add_argument("--rollin-rate",type=float,default=.25); p.add_argument("--rollin-warmup",type=int,default=256)
    p.add_argument("--teacher-cache",type=Path); p.add_argument("--kd-weight",type=float,default=0.)
    p.add_argument("--kd-batch",type=int,default=16); p.add_argument("--kd-targets",type=int,default=32768); p.add_argument("--kd-topk",type=int,default=16)
    p.add_argument("--visible-noise",type=float,default=.05,help="Random replacements in revealed answer tokens during diffusion training")
    p.add_argument("--grouped-composition", action="store_true")
    p.add_argument("--answer-space", action="store_true", help="Prepare a separate cache with a space before each answer")

    p.add_argument("--cache",type=Path); p.add_argument("--run",type=Path); p.add_argument("--chat-file",type=Path)
    p.add_argument("--model",default=MODEL); p.add_argument("--revision",default=REV); p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=4); p.add_argument("--seed",type=int,default=810); p.add_argument("--mode",choices=("ar","diffusion"),default="diffusion")
    p.add_argument("--decode-mode",choices=("ar","diffusion")); p.add_argument("--no-ring",action="store_true")
    for name,value in (("examples",4096),("validation",128),("test-examples",128),("context",96),("block",8),("max-answer",128),
      ("passes",1),("steps",4096),("batch",32),("eval-interval",256),("log-every",50),
      ("validation-targets",512),("rounds",4),("beam",16),("new-tokens",32),("shots",1),("reference-shots",8192),("limit",50),("test-generations",8)):
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--refine",type=int,default=0); p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--schedule",choices=("random","confidence"),default="random"); p.add_argument("--engine",choices=("beam","mode","sample","aer"),default="beam"); p.add_argument("--output",type=Path)
    p.add_argument("--full-marginal",action="store_true"); p.add_argument("--export-only",action="store_true"); p.add_argument("--aer-method",choices=("statevector","matrix_product_state"),default="matrix_product_state")
    p.add_argument("--aer-device",choices=("CPU","GPU"),default="CPU"); p.add_argument("--aer-memory-mb",type=int,default=4096)
    p.add_argument("--task",choices=TASKS,default="piqa"); p.add_argument("--prompt",default="Explain quantum computing in simple words.")
    a=p.parse_args()
    if a.grouped_composition and (a.action!="prepare" or not a.chat_file):
        p.error("Grouped composition requires prepare with a grouped JSONL file")
    if a.answer_space and a.action!="prepare": p.error("--answer-space is a cache preparation option")
    if not 0<=a.kd_weight<1 or not 0<=a.seq_weight<1 or not 0<=a.contrast_weight<1 or a.kd_weight+a.seq_weight+a.contrast_weight>=1 or not 0<=a.visible_noise<=.25 or not 0<=a.rollin_rate<=1 or a.rollin_warmup<0 or a.kd_topk>64: p.error("Invalid loss or corruption budget")
    if a.passes not in (1,2) or not 4<=a.chunk<=64 or not 0<=a.prior_alpha<=100 or a.short_tokens<2: p.error("Invalid cellular configuration")
    if a.schedule=="confidence" and a.engine not in ("beam","mode"): p.error("Confidence schedule requires beam or mode")
    if a.aer_method=="statevector" and a.action in ("verify","generate") and not a.export_only and (a.action=="verify" or a.engine=="aer") and a.aer_memory_mb<65536: p.error("32-qubit statevector needs at least 65536 MiB budget for conservative headroom; use CPU MPS")
    if a.action=="distill" and not a.teacher_cache: p.error("--teacher-cache required")
    if a.seed<0 or a.refine<0 or any(not 0<v<math.inf for k,v in vars(a).items() if k not in ("seed","refine","kd_weight","visible_noise","seq_weight","rollin_rate","rollin_warmup","contrast_weight","prior_alpha") and type(v) in (int,float)): p.error("Invalid sizes")
    if a.action in ("prepare","distill","train","heldout") and not a.cache: p.error("--cache required")
    if a.action not in ("prepare","distill") and not a.run: p.error("--run required")
    if a.aer_memory_mb<256: p.error("Aer memory budget too small")
    if a.action=="verify" and not a.export_only and a.shots<256: p.error("Verify requires at least 256 shots")
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    if a.action=="prepare": return prepare(a)
    if a.action=="distill": return distill(a)
    if a.action=="train":
        world=int(os.environ.get("WORLD_SIZE","1"))
        if world==1: return train(a)
        gpu=a.device.startswith("cuda")
        if gpu:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); a.device=f"cuda:{torch.cuda.current_device()}"
        dist.init_process_group("nccl" if gpu else "gloo")
        try: return train(a,dist.get_rank(),world)
        finally: dist.destroy_process_group()
    if a.action=="generate":
        m,tok,r=restore(a.run,a.device); result=generate(m,tok,a.prompt,a,a.decode_mode or r["mode"])
        write(a.output or a.run/("generate-"+a.engine+".json"),dict(checkpoint_sha256=r["checkpoint_sha256"],**result))
        print(result["text"],flush=True); print("FINISH",result["finish"],"calls",result["quantum_calls"],flush=True); return
    {"probe":probe,"heldout":heldout,"fast50":fast50,"verify":verify,"sentences":sentences}[a.action](a)
if __name__=="__main__": main()
