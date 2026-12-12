#!/usr/bin/env python3
"""Train, sample, and evaluate V8.2 without a classical language model."""
import argparse, hashlib, json, math, os, random, shutil, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from qcenn_qml.quantum_diffusion_v820 import QuantumPointerDenoiser,VERSION,MASK,PAD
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

def grouped_composition_split(path,train,validation,test):
    """Use a predeclared group-disjoint composition split, not row shuffle."""
    rows={k:[] for k in ("train","validation","test")}; groups={}; keys=set()
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line); p=r["instruction"].strip(); y=r["response"].strip()
            split=r["split"]; group=r["group"]
            if split not in rows or not p or not y or not group: raise ValueError("Invalid grouped row")
            if group in groups and groups[group]!=split: raise ValueError("Composition group leakage")
            groups[group]=split
            key=prompt_key(p)
            if key in keys: raise ValueError("Duplicate prompt")
            keys.add(key); rows[split].append((p,y))
    if [len(rows[k]) for k in rows]!=[train,validation,test]: raise ValueError("Unexpected grouped split counts")
    return rows

def prepare(a):
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    out=a.cache; out.mkdir(parents=True,exist_ok=False)
    if a.chat_file: source=a.chat_file
    else: source=Path(hf_hub_download("databricks/databricks-dolly-15k","databricks-dolly-15k.jsonl",repo_type="dataset",revision=DOLLY_REV))
    embedding,weight_path=input_weights(a)
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    if len(tok)!=len(embedding) or tok.eos_token_id is None: raise RuntimeError("Tokenizer/embedding mismatch")
    rows=grouped_composition_split(source,a.examples,a.validation,a.test_examples) if a.grouped_composition else split_rows(source,a.examples,a.validation,a.test_examples,a.seed)
    data={name:make_blocks(part,tok,a.context,a.block,a.max_answer) for name,part in rows.items()}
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
      "split":split,"split_policy":"predeclared unordered-pair groups" if a.grouped_composition else "normalized prompt disjoint","statistics":{k:{"blocks":len(d["answer"]),"targets":int((d["answer"]>=0).sum()),
         "eos_targets":int((d["answer"]==tok.eos_token_id).sum()),"truncated_answers":d["truncated_answers"]} for k,d in data.items()},
      "files":files_hash(out)}
    write(out/"cache.json",report)

def cache_load(root,include_test=False):
    meta=read(root/"cache.json")
    if meta["version"] not in (VERSION,"qcenn-v8.1.0"): raise RuntimeError("Wrong cache version")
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
    values["selection_nll"]=.5*(values["ar_nll"]+values["diffusion_nll"])
    values["targets"]=len(ix)
    return values

def train(a,rank=0,world=1):
    if rank==0: a.run.mkdir(parents=True,exist_ok=False)
    if world>1: dist.barrier()
    start=time.monotonic(); meta,data,embedding=cache_load(a.cache)
    config=dict(context=meta["context"],block=meta["block"],memory=a.memory,layers=a.layers,controls=a.controls,passes=a.passes,entangle=not a.no_ring,recent=a.recent,pointer_bits=a.pointer_bits)
    model=QuantumPointerDenoiser(embedding,**config).to(a.device)
    wrapped=DistributedDataParallel(model,device_ids=[torch.cuda.current_device()] if a.device.startswith("cuda") else None,broadcast_buffers=False) if world>1 else model
    train_data=move(data["train"],a.device); index=target_index(train_data)
    if rank==0:
        vd=move(data["validation"],a.device); vi=subset_index(vd,a.validation_targets,meta["seed"]+9000)
        shutil.copytree(a.cache/"tokenizer",a.run/"tokenizer")
        report=dict(version=VERSION,status="RUNNING",config=config,mode=a.mode,args=vars(a),
          cache_sha256=sha(a.cache/"cache.json"),dataset_sha256=meta["dataset_sha256"],world_size=world,
          logical_qubits=model.qubits,global_batch=a.batch*world,parameters=sum(p.numel() for p in model.parameters()),
          parameter_groups={k:v.numel() for k,v in model.named_parameters()},train_targets=len(index),
          tokenizer_sha256=files_hash(a.run/"tokenizer"),history=[],validation_seed=meta["seed"]+9000,
          source_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])):sha(p) for p in (Path(__file__).resolve(),
              Path(__file__).resolve().parents[1]/"src/qcenn_qml/quantum_diffusion_v820.py",
              Path(__file__).resolve().parents[1]/"src/qcenn_qml/quantum_diffusion_v810.py",
              Path(__file__).resolve().parents[1]/"src/qcenn_qml/diffusion_data_v810.py")},
          training_engine="classical exact differentiable quantum contraction")
        best=math.inf
        def check(step):
            nonlocal best
            model.eval()
            v=validation(model,vd,vi,a.batch,meta["seed"]+9001); v.update(step=step,seconds=time.monotonic()-start)
            if v["selection_nll"]<best:
                best=v["selection_nll"]; report["best_step"]=step; report["best_validation"]=v
                save(a.run/"candidate.pt",model.state_dict()); report["checkpoint_sha256"]=sha(a.run/"candidate.pt")
            report["history"].append(v); write(a.run/"training.json",report); model.train()
            print("V82_VALIDATION",a.mode,a.memory,step,v,flush=True)
        check(0)
    if world>1: dist.barrier()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=a.lr*.1)
    rng=generator(a.device,a.seed+rank*100003+1)
    model.train()
    for step in range(1,a.steps+1):
        chosen=index[torch.randint(len(index),(a.batch,),device=a.device,generator=rng)]
        x,pos,gold=corrupt(train_data,chosen,a.mode,rng)
        opt.zero_grad(set_to_none=True)
        loss=-wrapped(x,pos,gold).mean()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step(); sched.step()
        if rank==0 and (step==1 or step%a.log_every==0):
            print("V82_STEP",a.mode,a.memory,step,float(loss.detach()),"seconds",time.monotonic()-start,flush=True)
        if step%a.eval_interval==0 or step==a.steps:
            if rank==0: check(step)
            if world>1: dist.barrier()
    if rank==0:
        report.update(status="COMPLETE_CANDIDATE",validation_improved=best<report["history"][0]["selection_nll"],
            training_seconds=time.monotonic()-start,steps_completed=a.steps)
        write(a.run/"training.json",report)
        print("V82_FINISH",a.mode,a.memory,best,flush=True)

def restore(run,device):
    from transformers import AutoTokenizer
    r=read(run/"training.json")
    if r["version"]!=VERSION or r["status"]!="COMPLETE_CANDIDATE" or sha(run/"candidate.pt")!=r["checkpoint_sha256"]: raise RuntimeError("Incomplete/wrong checkpoint")
    check_files(run/"tokenizer",r["tokenizer_sha256"])
    ck=torch.load(run/"candidate.pt",map_location="cpu",weights_only=True)
    m=QuantumPointerDenoiser(ck["embedding"],**r["config"])
    m.load_state_dict(ck,strict=True); m=m.to(device).bind()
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
    parallel=min(len(circuits),a.threads) if device=="CPU" else 1
    if method=="matrix_product_state" and device!="CPU": raise ValueError("MPS requires CPU")
    options=dict(method=method,device=device,max_parallel_threads=a.threads,max_parallel_experiments=parallel,
        max_memory_mb=getattr(a,"aer_memory_mb",4096))
    if method=="statevector": options.update(precision="single",statevector_parallel_threshold=14)
    else: options.update(matrix_product_state_truncation_threshold=0.)
    sim=AerSimulator(**options)
    print("V82_TRANSPILE_START",len(circuits),m.qubits,flush=True)
    qcs=transpile(circuits,sim,optimization_level=0)
    compiled=time.monotonic()
    print("V82_AER_START",len(qcs),a.shots,flush=True)
    result=sim.run(qcs,shots=a.shots,seed_simulator=seed).result()
    print("V82_AER_COMPLETE",time.monotonic()-compiled,flush=True)
    if not result.success: raise RuntimeError(str(result.status))
    elapsed=time.monotonic()-compiled; tokens=[]; records=[]
    for i,qc in enumerate(qcs):
        counts=result.get_counts(i).int_outcomes()
        if sum(counts.values())!=a.shots or any(not 0<=t<m.vocab for t in counts): raise RuntimeError("Invalid measurement")
        token=min(counts,key=lambda t:(-counts[t],t))
        tokens.append(token)
        records.append({"counts":counts,"shots":a.shots,"logical_qubits":qc.num_qubits,"gates":len(qc.data),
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
    y,lp=m.beam(s,a.beam) if a.engine=="beam" else m.sample(s,rng)
    return y.tolist(),[{"log_probability":float(v)} for v in lp]

@torch.no_grad()
def generate(m,tok,prompt,a,mode):
    history=prompt_ids(tok,prompt); initial=len(history); out=[]; trace=[]
    rng=generator(m.embedding.device,a.seed); control=random.Random(a.seed)
    finish="length"; calls=0
    schedule=getattr(a,"schedule","random")
    if schedule=="confidence" and a.engine!="beam": raise ValueError("Confidence scheduler requires beam diagnostics")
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
                candidates,details=predict(m,history,b,remaining,a,rng,a.seed+calls); calls+=len(remaining)
                chosen=sorted(range(len(remaining)),key=lambda i:(-details[i]["log_probability"],remaining[i]))[:len(positions)]
                positions=[remaining[i] for i in chosen]; tokens=[candidates[i] for i in chosen]; records=[details[i] for i in chosen]
            else:
                tokens,records=predict(m,history,b,positions,a,rng,a.seed+calls); calls+=len(positions)
            for pos,y,r in zip(positions,tokens,records,strict=True):
                b[pos]=y; trace.append(dict(block=len(out)//m.block,round=step,position=pos,token=y,**r))
        # Optional refinement: random remasking; no teacher, no retrieval.
        if mode=="diffusion" and a.refine:
            for rstep in range(a.refine):
                positions=sorted(control.sample(range(m.block),max(1,m.block//4)))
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
    tokens=tok.encode(answer,add_special_tokens=False)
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
        causal=[score(m,tok,prefix,c,a.batch) for c in item["choices"]]
        denoise=[score(m,tok,prefix,c,a.batch,True) for c in item["choices"]]
        blind=[score(m,tok,neutral,c,a.batch) for c in item["choices"]]
        if not all(map(math.isfinite,causal+denoise+blind)): raise RuntimeError("Nonfinite benchmark")
        row={"id":str(item["id"]),"item_sha256":item_hash(item),"gold":int(item["gold"]),"scores":causal,
             "denoise_scores":denoise,"blind_scores":blind,"prompt_tokens":len(prefix),"prefix_truncated":len(prefix)>m.context}
        for key,vals in (("prediction",causal),("denoise_prediction",denoise),("blind_prediction",blind)):
            row[key]=max(range(len(vals)),key=vals.__getitem__)
        rows.append(row)
        if (i+1)%10==0: print("FAST_EVAL",a.task,i+1,len(items),flush=True)
    n=len(rows)
    def acc(k): return sum(x[k]==x["gold"] for x in rows)/n
    write(a.output or a.run/("fast50-"+a.task+".json"),dict(version=VERSION,status="COMPLETE_DIAGNOSTIC",task=a.task,manifest=manifest,
        checkpoint_sha256=r["checkpoint_sha256"],n=n,accuracy=acc("prediction"),denoise_accuracy=acc("denoise_prediction"),
        blind_accuracy=acc("blind_prediction"),random_choice_baseline=sum(1/len(x["scores"]) for x in rows)/n,
        truncated=sum(x["prefix_truncated"] for x in rows),score="mean causal answer token log probability (primary); bidirectional pseudo-log likelihood (secondary)",rows=rows))
    print("FAST_EVAL_DONE",a.task,acc("prediction"),acc("denoise_prediction"),acc("blind_prediction"),flush=True)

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
    write(a.output or a.run/"probe.json",dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],rows=rows,
       known_exact=sum(x["exact"] for x in rows if x["known"]),unseen_exact=sum(x["exact"] for x in rows if not x["known"]),
       unseen_repeating_known=sum(x["repeats_known"] for x in rows),note="Unseen facts are not inferable from definitions training; exact text is not semantic grading."))
    print("PROBE_DONE",sum(x["exact"] for x in rows if x["known"]),sum(x["repeats_known"] for x in rows),flush=True)

def heldout(a):
    m,tok,r=restore(a.run,a.device); meta,data,_=cache_load(a.cache,True)
    if sha(a.cache/"cache.json")!=r["cache_sha256"]: raise RuntimeError("Test cache mismatch")
    d=move(data["test"],a.device)
    ix=subset_index(d,a.validation_targets,a.seed+9000)
    v=validation(m,d,ix,a.batch,a.seed+9001)
    # Copyability is a diagnostic only, never provided as a training label.
    with torch.no_grad():
        copy_count=0; losses=[0.,0.]; totals=[0,0]
        g=generator(a.device,a.seed+9010)
        for part in ix.split(a.batch):
            x,pos,y=corrupt(d,part,"diffusion",g)
            recent=x[:,:m.context][:,-15:]
            copyable=(recent==y[:,None]).any(1)
            lp=-m(x,pos,y)
            for j,mask in enumerate((~copyable,copyable)):
                totals[j]+=int(mask.sum()); losses[j]+=float(lp[mask].sum())
        v["copyable_targets_last15"]=totals[1]
        v["noncopyable_targets_last15"]=totals[0]
        v["copyable_nll"]=losses[1]/totals[1] if totals[1] else None
        v["noncopyable_nll"]=losses[0]/totals[0] if totals[0] else None
    rows=[]
    for prompt,ref in read(a.cache/"test-prompts.json")[:a.test_generations]:
        x=generate(m,tok,prompt,a,a.decode_mode or r["mode"])
        x.update(reference=ref,exact=x["text"].strip()==ref.strip() and x["finish"]=="eos",
            token_exact=x["output_ids"]==tok.encode(ref,add_special_tokens=False) and x["finish"]=="eos")
        rows.append(x); print("HELDOUT",repr(x["text"]),flush=True)
    samples=[]
    if a.sample_generations:
        from copy import copy
        cfg=copy(a); cfg.engine="sample"; cfg.schedule="random"; cfg.refine=0
        for prompt,ref in read(a.cache/"test-prompts.json")[:a.sample_generations]:
            x=generate(m,tok,prompt,cfg,a.decode_mode or r["mode"])
            x.update(reference=ref,exact=x["text"].strip()==ref.strip() and x["finish"]=="eos",
                token_exact=x["output_ids"]==tok.encode(ref,add_special_tokens=False) and x["finish"]=="eos")
            samples.append(x)
            cfg.seed+=1
    breakdown={}
    for label,needle in (("reverse","in reverse order:"),("ordered","in order:")):
        subset=[x for x in rows if needle in x["prompt"]]
        if subset: breakdown[label]={"n":len(subset),"exact":sum(x["exact"] for x in subset)}
    write(a.output or a.run/"heldout.json",dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],metrics=v,
      exact_matches=sum(x["exact"] for x in rows),token_exact_matches=sum(x["token_exact"] for x in rows),generation_count=len(rows),rows=rows,
      generation_engine=a.engine,schedule=a.schedule,refine=a.refine,composition_breakdown=breakdown,
      born_sample_count=len(samples),born_sample_exact=sum(x["exact"] for x in samples),born_sample_token_exact=sum(x["token_exact"] for x in samples),born_sample_rows=samples))

def verify(a):
    from qiskit import qpy
    m,tok,r=restore(a.run,"cpu")
    history=prompt_ids(tok,a.prompt); x,p=fixed_inputs(history,[MASK]*m.block,[0],m.context)
    # Export the circuit before the potentially long simulation.
    path=a.output or a.run/"circuit-report.json"
    qpath=path.with_suffix(".qpy"); qpath.parent.mkdir(parents=True,exist_ok=True)
    with qpath.open("wb") as f: qpy.dump(m.circuit(x,p),f)
    print("V82_QPY",qpath,m.qubits,flush=True)
    a.engine="aer"; token,record=measured(m,x,p,a,a.seed)
    # Independent reference exact quantum sample, compared with actual
    # terminal measurement marginals (not exhaustive joint parity).
    with torch.no_grad():
        state=m.encode(x,p)
        ys,_=m.sample(m.expand_state(state,a.reference_shots),generator("cpu",a.seed+123456))
    counts=record["counts"]; k=min(4,m.bits)
    def tv(shift):
        n=1<<k; ref=torch.bincount((ys>>shift)&(n-1),minlength=n).double()/len(ys)
        obs=torch.zeros(n,dtype=torch.double)
        for t,c in counts.items(): obs[(t>>shift)&(n-1)]+=c/a.shots
        return float((ref-obs).abs().sum()/2)
    bit_error=max(abs(sum(c for t,c in counts.items() if (t>>j)&1)/a.shots-float(((ys>>j)&1).float().mean())) for j in range(m.bits))
    threshold=max(.03,4*math.sqrt(.25*(1/a.shots+1/len(ys))))
    tv_threshold=2*math.sqrt((1<<k)*(1/a.shots+1/len(ys)))
    prefix,suffix=tv(m.bits-k),tv(0)
    write(path,dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],status="COMPLETE",
       full_circuit_executed=True,agreement=prefix<=tv_threshold and suffix<=tv_threshold and bit_error<=threshold,
       prefix_tv=prefix,suffix_tv=suffix,max_bit_error=bit_error,bit_threshold=threshold,tv_threshold=tv_threshold,
       reference_shots=len(ys),qpy_sha256=sha(qpath),invalid_shots=0,physical_qpu=False,token=token,**record))
    print("V82_VERIFY",m.qubits,prefix,suffix,bit_error,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",choices=("prepare","train","generate","probe","heldout","fast50","verify"))
    p.add_argument("--cache",type=Path); p.add_argument("--run",type=Path); p.add_argument("--chat-file",type=Path)
    p.add_argument("--grouped-composition",action="store_true")
    p.add_argument("--model",default=MODEL); p.add_argument("--revision",default=REV); p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=4); p.add_argument("--seed",type=int,default=810); p.add_argument("--mode",choices=("ar","diffusion"),default="diffusion")
    p.add_argument("--decode-mode",choices=("ar","diffusion")); p.add_argument("--no-ring",action="store_true")
    for name,value in (("examples",4096),("validation",128),("test-examples",128),("context",96),("block",8),("max-answer",128),
      ("memory",6),("layers",4),("controls",3),("passes",1),("recent",8),("steps",2048),("batch",32),("eval-interval",256),("log-every",50),
      ("validation-targets",512),("rounds",4),("beam",16),("new-tokens",32),("shots",1),("reference-shots",8192),("limit",50),("test-generations",8)):
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--refine",type=int,default=0); p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--sample-generations",type=int,default=0,help="Additional exact Born-sampled held-out prompts")
    p.add_argument("--pointer-bits",type=int,choices=(0,2,3,4,5),default=4)
    p.add_argument("--schedule",choices=("random","confidence"),default="random")
    p.add_argument("--engine",choices=("beam","sample","aer"),default="beam"); p.add_argument("--output",type=Path)
    p.add_argument("--aer-method",choices=("statevector","matrix_product_state"),default="statevector")
    p.add_argument("--aer-device",choices=("CPU","GPU"),default="CPU"); p.add_argument("--aer-memory-mb",type=int,default=4096)
    p.add_argument("--task",choices=TASKS,default="piqa"); p.add_argument("--prompt",default="Explain quantum computing in simple words.")
    a=p.parse_args()
    if a.seed<0 or a.refine<0 or a.sample_generations<0 or any(not 0<v<math.inf for k,v in vars(a).items() if k not in ("seed","refine","no_ring","pointer_bits","grouped_composition","sample_generations") and isinstance(v,(int,float))): p.error("Invalid sizes")
    if a.action in ("prepare","train","heldout") and not a.cache: p.error("--cache required")
    if a.action!="prepare" and not a.run: p.error("--run required")
    if a.aer_memory_mb<256: p.error("Aer memory budget too small")
    if a.schedule=="confidence" and a.engine!="beam": p.error("Confidence schedule is beam diagnostic only; measured inference uses random schedule")
    if a.action=="verify" and a.shots<256: p.error("Verify requires at least 256 shots")
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    if a.action=="prepare": return prepare(a)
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
    {"probe":probe,"heldout":heldout,"fast50":fast50,"verify":verify}[a.action](a)
if __name__=="__main__": main()
