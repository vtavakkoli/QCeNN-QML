#!/usr/bin/env python3
"""V6.5 teacher-cache preparation, progressive decoder removal and quantum-only evaluation."""
import argparse, hashlib, json, math, os, random, shutil, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from qcenn_qml.quantum_decoder_v650 import QuantumDecoder

VERSION="qcenn-v6.5.0-progressive"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
MODEL="Qwen/Qwen3.5-0.8B"
REVISION="2fc06364715b967f1860aea9cf38778875588b17"
REFERENCE_SHA="5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f"

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n"); t.replace(p)
def save(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); torch.save(v,t); t.replace(p)
def item_hash(item):
    return hashlib.sha256(json.dumps([item["question"],item["choices"],int(item["gold"])],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def chat(tok,prompt):
    text=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return tok.encode(text,add_special_tokens=False)
def tokenizer(root):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(Path(root)/"tokenizer",local_files_only=True,trust_remote_code=False)
def load_cache(root):
    root=Path(root); meta=read(root/"cache.json")
    if meta["version"]!=VERSION or sha(root/"cache.pt")!=meta["cache_sha256"]: raise RuntimeError("Cache provenance")
    data=torch.load(root/"cache.pt",map_location="cpu",weights_only=True)
    for k in ("train","validation"):
        d=data[k]; n=len(d["gold"])
        if d["ids"].shape!=(n,meta["context"]) or d["bridge"].shape!=(n,25,meta["context"],meta["max_memory"]) or d["teacher"].shape!=(n,meta["topk"]) or d["weights"].shape!=(n,meta["topk"]): raise RuntimeError("Cache shape")
    return meta,data

def sampled_target_positions(eligible,rng,limit,all_targets=False):
    """Uniform assistant-token sampling, without artificial EOS oversampling."""
    return list(eligible) if all_targets else sorted(rng.sample(eligible,min(len(eligible),limit)))

@torch.no_grad()
def prepare(a):
    # Existing verified hybrid checkpoint, not a random/new teacher.
    from qcenn_qml.qwen35_fast_eval import load_model,check_calls
    from qcenn_qml.qwen35_hybrid import load_bank,hybrid_kernel
    from qcenn_qml.qwen35_extended import decoder_modules
    from run_qwen35_qfull import chat_windows
    root=Path(a.root); root.mkdir(parents=True,exist_ok=True)
    ck=Path(a.teacher_checkpoint).resolve()
    if sha(ck)!=a.teacher_sha: raise RuntimeError("Hybrid teacher checkpoint SHA mismatch")
    tok,m,rev,_,_=load_model(SimpleNamespace(model=MODEL,revision=REVISION,seed=a.seed,threads=a.threads,device=a.device))
    bank=load_bank(m,ck,MODEL,rev,a.device); layers=decoder_modules(m)
    if len(layers)!=24: raise RuntimeError("Expected 24 text layers")
    V=max(tok.get_vocab().values())+1
    if V>m.config.text_config.vocab_size or (V-1).bit_length()+a.max_memory+int(V&(V-1)!=0)>32: raise RuntimeError("Vocabulary/width")
    tok.save_pretrained(root/"tokenizer")
    opts=SimpleNamespace(chat_file=a.chat_file,chat_revision=a.chat_revision,chat_train_windows=a.examples,
         chat_val_windows=a.validation,chat_seq_len=a.max_length,seed=a.seed)
    conversations,manifest=chat_windows(tok,opts)
    # Fixed projections are training-only compression targets; not exported.
    g=torch.Generator().manual_seed(a.seed)
    h=m.config.text_config.hidden_size
    # Identical projection across boundaries reduces arbitrary coordinate
    # changes when inserting the next near-identity quantum block.
    projection=(torch.randn(h,a.max_memory,generator=g)/math.sqrt(h)).to(a.device)
    proj=[projection]*25
    output={}
    for split,rows in conversations.items():
        dest={k:[] for k in ("ids","bridge","gold","teacher","weights","teacher_nll","teacher_top_mass")}
        for i,row in enumerate(rows):
            seq=row["ids"]; first=max(row["start"],a.context-1)
            eligible=list(range(first,len(seq)-1))
            if not eligible: continue
            rng=random.Random(a.seed+i+(100000 if split=="validation" else 0))
            positions=sampled_target_positions(eligible,rng,a.targets_per_example,getattr(a,"all_targets",False))
            if any(not 0<=seq[p+1]<V for p in positions): raise RuntimeError("Token outside vocabulary")
            indices=torch.tensor([list(range(p-a.context+1,p+1)) for p in positions],device=a.device)
            capture={}; hooks=[]
            def collect(index,value):
                if isinstance(value,(tuple,list)): value=value[0]
                z=value[0,indices].float()
                if z.shape[-1]!=h: raise RuntimeError("Teacher hidden shape")
                z=z/(z.square().mean(-1,keepdim=True)+1e-6).sqrt()
                capture[index]=(math.pi*torch.tanh(z@proj[index])).cpu()
            def pre(module,args,kwargs):
                collect(0,args[0] if args else kwargs["hidden_states"])
            hooks.append(layers[0].register_forward_pre_hook(pre,with_kwargs=True))
            for j,layer in enumerate(layers):
                hooks.append(layer.register_forward_hook(lambda mod,inp,out,j=j:collect(j+1,out)))
            x=torch.tensor([seq],device=a.device)
            calls={}
            try:
                with hybrid_kernel(m,bank,list(range(24)),calls):
                    logits=m(input_ids=x,use_cache=False).logits[0,positions,:V].float()
                check_calls(list(range(24)),calls)
            finally:
                for hook in hooks: hook.remove()
            if set(capture)!=set(range(25)): raise RuntimeError("Incomplete layer capture")
            lp=logits.log_softmax(-1); top,idx=lp.topk(a.topk,-1)
            gold=torch.tensor([seq[p+1] for p in positions],device=a.device)
            dest["ids"].append(x[0,indices].cpu()); dest["bridge"].append(torch.stack([capture[j] for j in range(25)],1))
            dest["gold"].append(gold.cpu()); dest["teacher"].append(idx.cpu()); dest["weights"].append(top.softmax(-1).cpu())
            dest["teacher_nll"].append((-lp.gather(1,gold[:,None])[:,0]).cpu()); dest["teacher_top_mass"].append(top.exp().sum(-1).cpu())
            if (i+1)%16==0: print("CACHE",split,i+1,len(rows),flush=True)
        output[split]={k:torch.cat(v) for k,v in dest.items()}
        print("CACHE_COMPLETE",split,len(output[split]["gold"]),flush=True)
    save(root/"cache.pt",output)
    dump(root/"cache.json",{"version":VERSION,"model":MODEL,"revision":rev,"teacher_sha256":sha(ck),"vocab":V,
        "context":a.context,"max_memory":a.max_memory,"topk":a.topk,"dataset":manifest,
        "target_sampling":"all eligible assistant tokens" if getattr(a,"all_targets",False) else "uniform assistant positions per conversation without forced EOS",
        "eos_id":tok.eos_token_id,"eos_target_fraction":{k:float((v["gold"]==tok.eos_token_id).float().mean()) for k,v in output.items()},
        "cache_sha256":sha(root/"cache.pt"),"counts":{k:len(v["gold"]) for k,v in output.items()},
        "teacher_validation_nll":float(output["validation"]["teacher_nll"].mean()),
        "teacher_topk_mass":float(output["validation"]["teacher_top_mass"].mean())})

def model_from(meta,q):
    return QuantumDecoder(meta["vocab"],q,layers=24,depth=4)

def batch(d,idx,device,q,stage):
    x=d["ids"][idx].to(device); y=d["gold"][idx].to(device)
    teacher=d["teacher"][idx].to(device); w=d["weights"][idx].to(device)
    bridge=None if stage==25 else d["bridge"][idx,24-stage,:,:q].to(device)
    return x,y,teacher,w,bridge

def objective(m,d,ix,a,stage):
    x,y,t,w,b=batch(d,ix,a.device,m.qubits,stage)
    lp=m(x,torch.cat((y[:,None],t),1),bridge=b,replaced=min(stage,24))
    nll=-lp[:,0].mean(); kd=-(lp[:,1:]*w).sum(1).mean()
    return nll,kd

@torch.no_grad()
def validate(m,d,a,stage):
    ns=[]; ds=[]; n=0
    for i in range(0,len(d["gold"]),a.batch):
        ix=slice(i,i+a.batch); k=len(d["gold"][ix]); l,t=objective(m,d,ix,a,stage)
        ns.append(float(l)*k); ds.append(float(t)*k); n+=k
    return {"nll":sum(ns)/n,"teacher_topk_ce":sum(ds)/n}

def train(a):
    root=Path(a.root); meta,data=load_cache(root); out=root/a.name; out.mkdir(exist_ok=False)
    if a.qubits>meta["max_memory"]: raise ValueError("Cache bridge width")
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    m=model_from(meta,a.qubits).to(a.device)
    # Transfer static token gate initialization from the teacher embedding
    # bridge on TRAIN tokens only; no teacher is consulted at inference.
    with torch.no_grad():
        tr=data["train"]; token_ids=tr["ids"].reshape(-1); angles=tr["bridge"][:,0,:,:a.qubits].reshape(-1,a.qubits)
        sums=torch.zeros(meta["vocab"],a.qubits); counts=torch.zeros(meta["vocab"])
        sums.index_add_(0,token_ids,angles); counts.index_add_(0,token_ids,torch.ones_like(token_ids,dtype=torch.float32))
        seen=counts>0; initial=(sums[seen]/counts[seen,None]/math.pi).clamp(-.999,.999).atanh()
        m.token_angles[seen.to(a.device)]=initial.to(a.device)
        # Unconditional train-only bit frequency initializes trainable gate
        # coefficients; no context-dependent classical prior remains.
        gold=tr["gold"]; prefix=torch.zeros_like(gold)
        for j in range(m.bits):
            bit=(gold>>(m.bits-j-1))&1; idx=prefix&((1<<m.depth)-1)
            count=torch.bincount(idx*2+bit,minlength=2*(1<<m.depth)).reshape(-1,2).float()+.5
            p=count[:,1]/count.sum(1); m.bias[j].copy_((2*p.sqrt().asin()).to(a.device)); prefix=prefix*2+bit
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    report={"version":VERSION,"status":"RUNNING","qubits":a.qubits,"full_token_qubits":m.qubits+m.bits+m.flag,"seed":a.seed,
        "cache_sha256":meta["cache_sha256"],"stages":[],"parameters":sum(p.numel() for p in m.parameters())}
    tick=time.monotonic(); previous=None
    # Stage 0 learns the quantum readout of the teacher's final hidden state.
    # Stages 1..24 remove exactly one actual frozen teacher decoder layer
    # from the boundary. Stage 25 removes the embedding bridge as well.
    for stage in range(26):
        steps=a.final_steps if stage==25 else a.stage_steps
        best=float("inf"); best_path=out/("stage-%02d.pt"%stage)
        hist=[]
        def check(step):
            nonlocal best
            v=validate(m,data["validation"],a,stage); v["step"]=step; hist.append(v)
            if v["nll"]<best:
                best=v["nll"]; save(best_path,m.state_dict())
            print("VALIDATION",a.name,stage,step,v["nll"],flush=True)
        check(0)
        for i in range(1,steps+1):
            ix=rng.integers(len(data["train"]["gold"]),size=a.batch)
            nll,kd=objective(m,data["train"],ix,a,stage)
            loss=(1-a.distill_weight)*nll+a.distill_weight*kd
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True); loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),2.)): raise RuntimeError("Nonfinite gradients")
            opt.step()
            if i==steps or i%a.eval_interval==0: check(i)
        m.load_state_dict(torch.load(best_path,map_location=a.device,weights_only=True))
        # Reset optimizer moments when teacher boundary changes.
        opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
        gate=previous is None or best<=previous+a.max_stage_delta
        record={"stage":stage,"replaced_decoder_layers":min(stage,24),"remaining_teacher_decoder_layers":max(0,24-stage),
           "teacher_bridge":stage<25,"best_nll":best,"delta_vs_previous":None if previous is None else best-previous,
           "quality_gate":gate,"checkpoint_sha256":sha(best_path),"history":hist}
        report["stages"].append(record); dump(out/"report.json",report)
        print("STAGE",a.name,stage,"PASS" if gate else "QUALITY_FAILED",best,flush=True)
        if not gate and a.strict_stages: raise RuntimeError("Stage quality gate failed; previous checkpoint preserved")
        previous=best
    shutil.copyfile(best_path,out/"quantum-only.pt")
    final=report["stages"][-1]["best_nll"]
    report.update(status="COMPLETE_CANDIDATE",final_nll=final,teacher_nll=meta["teacher_validation_nll"],
       final_delta=final-meta["teacher_validation_nll"],all_stage_gates=all(s["quality_gate"] for s in report["stages"]),
       final_quality_gate=final<=meta["teacher_validation_nll"]+a.max_teacher_delta,
       checkpoint_sha256=sha(out/"quantum-only.pt"),seconds=time.monotonic()-tick)
    dump(out/"report.json",report)

def restore(root,device):
    root=Path(root); meta=read(root/"cache.json"); sel=read(root/"selection.json")
    if (root/"manifest.json").is_file():
        manifest=read(root/"manifest.json")
        for name,digest in manifest["files"].items():
            if sha(root/name)!=digest: raise RuntimeError("Standalone artifact hash: "+name)
    p=root/sel["name"]/"quantum-only.pt"
    if sel["cache_sha256"]!=meta["cache_sha256"] or sha(p)!=sel["checkpoint_sha256"]: raise RuntimeError("Checkpoint provenance")
    if "rotation_bank_size" in sel:
        from qcenn_qml.quantum_decoder_v680 import ResponseDecoder
        m = ResponseDecoder(meta["vocab"], sel["qubits"], sel["rotation_bank_size"]).to(device)
    else:
        m=model_from(meta,sel["qubits"]).to(device)
    m.load_state_dict(torch.load(p,map_location=device,weights_only=True),strict=True); return m.eval().freeze_gate_table(),meta

def export_student(root):
    root=Path(root); sel=read(root/"selection.json"); meta=read(root/"cache.json")
    src=root/sel["name"]/"quantum-only.pt"
    seeded = sel.get("initialization") == "seeded-circuit" and "rotation_bank_size" in sel and sel["stages"] == []
    if sha(src) != sel["checkpoint_sha256"] or (not seeded and sel["stages"][-1]["teacher_bridge"]):
        raise RuntimeError("Expected an independent student")
    out=root/"standalone"; out.mkdir(exist_ok=False); weights=out/"weights"; weights.mkdir()
    shutil.copyfile(src,weights/"quantum-only.pt")
    if sha(weights/"quantum-only.pt")!=sel["checkpoint_sha256"]: raise RuntimeError("Export weight hash")
    shutil.copytree(root/"tokenizer",out/"tokenizer")
    # No teacher weights, cached activations or training dataset included.
    dump(out/"cache.json",{k:meta[k] for k in ("version","vocab","context","cache_sha256")})
    dump(out/"selection.json",{k:v for k,v in sel.items() if k not in ("all_trials","name")}|{"name":"weights"})
    source=Path(__file__).resolve().parents[1]
    (out/"src"/"qcenn_qml").mkdir(parents=True); (out/"scripts").mkdir()
    shutil.copyfile(source/"src/qcenn_qml/quantum_decoder_v650.py",out/"src/qcenn_qml/quantum_decoder_v650.py")
    if "rotation_bank_size" in sel:
        shutil.copyfile(source/"src/qcenn_qml/quantum_decoder_v680.py",out/"src/qcenn_qml/quantum_decoder_v680.py")
        shutil.copyfile(source/"scripts/run_qcenn_v660.py",out/"scripts/run_qcenn_v660.py")
    shutil.copyfile(Path(__file__),out/"scripts/run_qcenn_v650.py")
    dump(out/"manifest.json",{"version":VERSION,"scope":"research candidate; no pretrained teacher required","files":{str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}})
    print("EXPORTED",out,flush=True)

@torch.no_grad()
def score(m,prefix,answer,context,device,batch):
    if not prefix or not answer: raise ValueError("Empty continuation")
    history=list(prefix); rows=[]; gold=[]
    for token in answer:
        tail=history[-context:]; rows.append(tail); gold.append(token); history.append(token)
    # Equal-length groups avoid padding tokens changing the quantum encoding.
    total=0.
    for length in sorted(set(map(len,rows))):
        indices=[i for i,r in enumerate(rows) if len(r)==length]
        for j in range(0,len(indices),batch):
            ix=indices[j:j+batch]
            x=torch.tensor([rows[i] for i in ix],device=device); y=torch.tensor([[gold[i]] for i in ix],device=device)
            total+=float(m(x,y).sum())
    return total/len(answer)

@torch.no_grad()
def evaluate(a):
    from evaluate_qwen35_reference import get_task,mc_prompt
    root=Path(a.root); m,meta=restore(root,a.device); tok=tokenizer(root)
    items,manifest=get_task(a.task,SimpleNamespace(limit=a.limit,seed=a.benchmark_seed,gpqa_csv=None))
    if len(items)!=a.limit or len({str(x["id"]) for x in items})!=len(items): raise RuntimeError("Question coverage")
    out=root/("eval-"+a.task); out.mkdir(exist_ok=False); rows=[]
    for i,item in enumerate(items):
        p=chat(tok,mc_prompt(item,letters=a.task!="piqa"))
        l=chat(tok,mc_prompt(item,True)+" Reply with only the letter.")
        scores=[score(m,p,tok.encode(c,add_special_tokens=False),a.eval_context,a.device,a.batch) for c in item["choices"]]
        labels=[score(m,l,tok.encode(chr(65+j),add_special_tokens=False),a.eval_context,a.device,a.batch) for j in range(len(scores))]
        rows.append({"id":str(item["id"]),"gold":int(item["gold"]),"item_sha256":item_hash(item),"scores":scores,"label_scores":labels,
          "correct":int(np.argmax(scores))==item["gold"],"label_correct":int(np.argmax(labels))==item["gold"],
          "prompt_tokens":len(p),"rolling_context":a.eval_context,"prefix_truncated":len(p)>a.eval_context})
        if (i+1)%5==0: print("EVAL",a.task,i+1,len(items),flush=True)
        dump(out/"partial.json",{"rows":rows})
    dump(out/"report.json",{"version":VERSION,"status":"COMPLETE_DIAGNOSTIC","task":a.task,"manifest":manifest,
       "selection_sha256":sha(root/"selection.json"),"n":len(rows),"accuracy":sum(r["correct"] for r in rows)/len(rows),
       "label_accuracy":sum(r["label_correct"] for r in rows)/len(rows),"rows":rows})

@torch.no_grad()
def teacher_eval(a):
    """Separate teacher-only comparison; never called by student inference."""
    from qcenn_qml.qwen35_fast_eval import load_model,check_calls
    from qcenn_qml.qwen35_hybrid import load_bank,hybrid_kernel
    from evaluate_qwen35_reference import get_task,mc_prompt
    root=Path(a.root); meta=read(root/"cache.json"); ck=Path(a.teacher_checkpoint)
    if sha(ck)!=meta["teacher_sha256"]: raise RuntimeError("Wrong teacher checkpoint")
    student=read(root/("eval-"+a.task)/"report.json")
    if student["selection_sha256"]!=sha(root/"selection.json"): raise RuntimeError("Student benchmark provenance")
    items,manifest=get_task(a.task,SimpleNamespace(limit=a.limit,seed=a.benchmark_seed,gpqa_csv=None))
    if manifest!=student["manifest"] or len(items)!=len(student["rows"]): raise RuntimeError("Benchmark manifest changed")
    tok,model,rev,_,_=load_model(SimpleNamespace(model=MODEL,revision=meta["revision"],seed=a.seed,threads=a.threads,device=a.device))
    bank=load_bank(model,ck,MODEL,rev,a.device)
    V=meta["vocab"]; rows=[]; calls={}
    out=root/("teacher-"+a.task); out.mkdir(exist_ok=False)
    with hybrid_kernel(model,bank,list(range(24)),calls):
        for i,(item,sr) in enumerate(zip(items,student["rows"],strict=True)):
            if str(item["id"])!=sr["id"] or item_hash(item)!=sr["item_sha256"] or int(item["gold"])!=sr["gold"] or sr["rolling_context"]!=a.eval_context:
                raise RuntimeError("Paired question or context mismatch")
            cache={}
            def continuation(prefix,answer):
                history=list(prefix); values=[]
                for token in answer:
                    tail=tuple(history[-a.eval_context:])
                    if tail not in cache:
                        x=torch.tensor([tail],device=a.device)
                        z=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1,:V].float()
                        cache[tail]=z.log_softmax(-1)
                    values.append(float(cache[tail][token]))
                    history.append(token)
                if not values: raise RuntimeError("Empty option")
                return float(np.mean(values))
            p=chat(tok,mc_prompt(item,letters=a.task!="piqa"))
            l=chat(tok,mc_prompt(item,True)+" Reply with only the letter.")
            scores=[continuation(p,tok.encode(c,add_special_tokens=False)) for c in item["choices"]]
            labels=[continuation(l,tok.encode(chr(65+j),add_special_tokens=False)) for j in range(len(scores))]
            correct=int(np.argmax(scores))==item["gold"]; label=int(np.argmax(labels))==item["gold"]
            rows.append({"id":sr["id"],"teacher_correct":bool(correct),"student_correct":sr["correct"],
                "teacher_label_correct":bool(label),"student_label_correct":sr["label_correct"]})
            if (i+1)%5==0: print("TEACHER_EVAL",a.task,i+1,len(items),flush=True)
            dump(out/"partial.json",{"rows":rows})
    check_calls(list(range(24)),calls)
    n=len(rows); wins=sum(r["student_correct"] and not r["teacher_correct"] for r in rows); losses=sum(r["teacher_correct"] and not r["student_correct"] for r in rows)
    d=wins+losses; p=min(1.,2*sum(math.comb(d,j) for j in range(min(wins,losses)+1))/2**d) if d else 1.
    dump(out/"report.json",{"version":VERSION,"status":"COMPLETE_DIAGNOSTIC","task":a.task,"n":n,
        "teacher_accuracy":sum(r["teacher_correct"] for r in rows)/n,"student_accuracy":sum(r["student_correct"] for r in rows)/n,
        "teacher_label_accuracy":sum(r["teacher_label_correct"] for r in rows)/n,"student_label_accuracy":sum(r["student_label_correct"] for r in rows)/n,
        "student_wins":wins,"teacher_wins":losses,"mcnemar_exact_p_unadjusted":p,
        "teacher_checkpoint_sha256":meta["teacher_sha256"],"student_report_sha256":sha(root/("eval-"+a.task)/"report.json"),"rows":rows})

@torch.no_grad()
def generate(a):
    root=Path(a.root); m,meta=restore(root,a.device); tok=tokenizer(root); x=chat(tok,a.prompt); output=[]
    context=getattr(a,"eval_context",None) or meta["context"]
    if not 1<=context<=4096: raise ValueError("Invalid generation context")
    trace_path=getattr(a,"trace_output",None)
    trace=[]; finish="length"; eos=tok.eos_token_id
    if context!=meta["context"]: print("WARNING: generation context differs from training context",file=__import__("sys").stderr,flush=True)
    if a.engine=="aer":
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        sim=AerSimulator(method="statevector",precision="single",max_parallel_threads=a.threads,max_memory_mb=4096)
    for i in range(a.new_tokens):
        tail=x[-context:]
        if a.engine=="aer":
            qc=transpile(m.circuit(tail),sim,optimization_level=0)
            result=sim.run(qc,shots=1,seed_simulator=a.seed+i).result()
            if not result.success: raise RuntimeError(str(result.status))
            counts=result.get_counts()
            if sum(counts.values())!=1: raise RuntimeError("Shot accounting")
            y=int(next(iter(counts)).replace(" ",""),2)
            if y>=m.vocab: raise RuntimeError("Invalid circuit token")
        else:
            ids=torch.tensor([tail],device=a.device); s=m.decode_state(m.encode(ids))
            if hasattr(m, "history_rotations"):
                y = int(m.sample(s, a.seed + i, m.history_rotations(ids))[0])
            else:
                y = int(m.sample(s, a.seed + i)[0])
        if trace_path:
            # Diagnostics use the same exact quantum probability evaluator;
            # they do not alter the sampled output or suppress EOS.
            ids=torch.tensor([tail],device=a.device)
            targets=torch.tensor([[y,eos]],device=a.device) if eos is not None and 0<=eos<m.vocab else torch.tensor([[y]],device=a.device)
            probabilities=m(ids,targets).exp()[0].tolist()
            trace.append({"step":i+1,"token_id":y,"raw_token":tok.decode([y],skip_special_tokens=False),
                          "sampled_probability":probabilities[0],"eos_probability":probabilities[1] if len(probabilities)>1 else None})
        if y==eos:
            finish="eos"; break
        output.append(y); x.append(y)
    text=tok.decode(output,skip_special_tokens=True)
    if trace_path:
        dump(Path(trace_path),{"finish":finish,"training_context":meta["context"],"generation_context":context,
              "engine":a.engine,"seed":a.seed,"prompt":a.prompt,"generated_tokens":len(output),"output_ids":output,
              "raw_text":tok.decode(output,skip_special_tokens=False),"text":text,"trace":trace})
    print(text,flush=True)
    print("GENERATION_FINISH",finish,"tokens",len(output),"context",context,file=__import__("sys").stderr,flush=True)

@torch.no_grad()
def verify(a):
    from qiskit_aer import AerSimulator
    from qiskit import qpy
    from qiskit.quantum_info import Statevector
    root=Path(a.root); m,_=restore(root,"cpu")
    # Keep direct Python calls compatible with the original verifier API.
    verify_output=getattr(a,"verify_output",None)
    aer_method=getattr(a,"aer_method","statevector")
    aer_device=getattr(a,"aer_device","CPU")
    aer_memory_mb=getattr(a,"aer_memory_mb",4096)
    if a.threads<1 or a.shots<1 or aer_memory_mb<256: raise ValueError("Invalid verifier budget")
    if aer_method not in ("statevector","matrix_product_state") or aer_device not in ("CPU","GPU"):
        raise ValueError("Invalid Aer method/device")
    if aer_method=="matrix_product_state" and aer_device!="CPU": raise ValueError("MPS requires CPU")
    selection_digest=sha(root/"selection.json")
    out=Path(verify_output).resolve() if verify_output else root
    if verify_output: out.mkdir(parents=True,exist_ok=False)
    print("VERIFY_START",m.qubits,m.bits,"threads",a.threads,"method",aer_method,"device",aer_device,flush=True)
    data=load_cache(root)[1]["validation"]; ids=data["ids"][0].tolist(); gold=int(data["gold"][0])
    state=m.decode_state(m.encode(torch.tensor([ids])))[0].double().numpy()
    independent=np.asarray(Statevector.from_instruction(m.memory_circuit(ids)).data)
    memory_error=float(np.max(abs(independent-state)))
    print("VERIFY_MEMORY",memory_error,flush=True)
    sim=AerSimulator(method="statevector",max_parallel_threads=a.threads,max_memory_mb=256)
    prefix=0; errors=[]; joint=1.
    for j in range(m.bits):
        qc=m.bit_circuit(j,prefix,independent)
        res=sim.run(qc,shots=1).result()
        if not res.success: raise RuntimeError("Aer segment failure")
        v=np.asarray(res.data(0)["statevector"]).reshape(2,-1)
        p=np.sum(abs(v)**2,axis=1); bit=(gold>>(m.bits-j-1))&1
        theta=m.bit_angle(j,torch.tensor([prefix]))[0].double().numpy()/2
        expected=np.array([np.sum(abs(independent*np.cos(theta))**2),np.sum(abs(independent*np.sin(theta))**2)])
        errors.append(float(np.max(abs(p-expected))))
        probability=float(p[bit])
        if probability<=0: raise RuntimeError("Impossible observed bit")
        joint*=probability; independent=v[bit]/math.sqrt(probability); prefix=prefix*2+bit
        print("VERIFY_BIT",j+1,m.bits,errors[-1],flush=True)
    ref=float(m(torch.tensor([ids]),torch.tensor([[gold]]))[0,0].exp())
    circuit=m.circuit(ids); width=circuit.num_qubits
    if width>32 or circuit.num_clbits!=m.bits or any(ins.operation.name in ("reset","initialize") for ins in circuit.data): raise RuntimeError("Circuit boundary")
    measured=False
    for ins in circuit.data:
        if ins.operation.name=="measure": measured=True
        elif measured: raise RuntimeError("Nonterminal gate")
    with (out/"quantum-next-token.qpy").open("wb") as f: qpy.dump(circuit,f)
    print("VERIFY_QPY",width,len(circuit.data),flush=True)
    segment_pass=memory_error<2e-5 and max(errors)<2e-5 and abs(joint-ref)<2e-5
    dump(out/"segment-report.json",{"status":"COMPLETE","selection_sha256":selection_digest,"logical_qubits":width,"logical_operations":len(circuit.data),"memory_state_max_error":memory_error,"max_bit_probability_error":max(errors),"target_probability_error":abs(joint-ref),"segment_agreement":segment_pass,"qpy_sha256":sha(out/"quantum-next-token.qpy"),"full_circuit_executed":False})
    full={"executed":False,"reason":"Optional expensive full-width Aer execution; exact bit segments verified separately"}
    if a.full_aer:
        from qiskit import transpile
        options={"method":aer_method,"device":aer_device,"max_parallel_threads":a.threads,"max_memory_mb":aer_memory_mb}
        if aer_method=="statevector": options.update(precision="single",statevector_parallel_threshold=14)
        else: options.update(matrix_product_state_truncation_threshold=0.0)
        simfull=AerSimulator(**options)
        tick=time.monotonic(); print("VERIFY_TRANSPILE_START",flush=True)
        compiled=transpile(circuit,simfull,optimization_level=0)
        print("VERIFY_TRANSPILE_COMPLETE",len(compiled.data),time.monotonic()-tick,flush=True)
        tick=time.monotonic(); print("VERIFY_AER_START",a.shots,flush=True)
        result=simfull.run(compiled,shots=a.shots,seed_simulator=a.seed).result()
        print("VERIFY_AER_COMPLETE",time.monotonic()-tick,flush=True)
        if not result.success: raise RuntimeError(str(result.status))
        counts=result.get_counts(); values={int(k.replace(" ",""),2):v for k,v in counts.items()}
        if sum(values.values())!=a.shots: raise RuntimeError("Shot accounting")
        # Compare an actual measured full-circuit prefix distribution to
        # exact marginal probabilities from the separately implemented model.
        k=min(4,m.bits); probs=[]
        for code in range(1<<k):
            s=state.copy(); pfx=0
            for j in range(k):
                bit=(code>>(k-j-1))&1; angle=m.bit_angle(j,torch.tensor([pfx]))[0].double().numpy()/2
                s=s*(np.sin(angle) if bit else np.cos(angle)); pfx=pfx*2+bit
            probs.append(float(np.sum(abs(s)**2)))
        empirical=np.zeros(1<<k)
        for v,n in values.items(): empirical[v>>(m.bits-k)]+=n/a.shots
        tv=float(np.sum(abs(empirical-np.array(probs)))/2)
        # Also compare every bit and trailing nibble. A leading-prefix-only
        # comparison would miss errors in later controlled rotations.
        reference_shots=8192
        initial=torch.tensor(state,dtype=m.bias.dtype)[None,:]
        ref_samples=[]
        for i in range(0,reference_shots,256):
            ref_samples.extend(m.sample(initial.expand(256,-1),a.seed+1000+i).tolist())
        samples=np.array(ref_samples,dtype=np.int64)
        bit_err=[]
        for j in range(m.bits):
            empirical_bit=sum(n for v,n in values.items() if (v>>j)&1)/a.shots
            bit_err.append(abs(empirical_bit-float(((samples>>j)&1).mean())))
        tail_ref=np.bincount(samples&((1<<k)-1),minlength=1<<k)/reference_shots
        tail_emp=np.zeros(1<<k)
        for v,n in values.items(): tail_emp[v&((1<<k)-1)]+=n/a.shots
        tail_tv=float(abs(tail_ref-tail_emp).sum()/2)
        bit_threshold=min(.5,max(.03,4*math.sqrt(.25*(1/a.shots+1/reference_shots))))
        tv_threshold=min(.5,2*math.sqrt((1<<k)*(1/a.shots+1/reference_shots)))
        full={"executed":True,"shots":a.shots,"prefix_bits":k,"prefix_tv":tv,"suffix_tv":tail_tv,
              "reference_trajectory_samples":reference_shots,"max_bit_marginal_error":max(bit_err),"bit_error_threshold":bit_threshold,
              "coarse_tv_threshold":tv_threshold,"invalid_shots":sum(n for v,n in values.items() if v>=m.vocab),
              "agreement":tv<=tv_threshold and tail_tv<=tv_threshold and max(bit_err)<=bit_threshold and all(v<m.vocab for v in values),
              "transpiled_gates":len(compiled.data),"method":aer_method,"device":aer_device,"threads_requested":a.threads}
    segment_pass=memory_error<2e-5 and max(errors)<2e-5 and abs(joint-ref)<2e-5
    if sha(root/"selection.json")!=selection_digest: raise RuntimeError("Selection changed during verification")
    dump(out/"circuit-report.json",{"status":"COMPLETE","selection_sha256":selection_digest,"logical_qubits":width,"logical_operations":len(circuit.data),
       "memory_state_max_error":memory_error,"max_bit_probability_error":max(errors),"target_probability_error":abs(joint-ref),
       "segment_agreement":segment_pass,"full_circuit":full,"qpy_sha256":sha(out/"quantum-next-token.qpy"),
       "scope":"Real RY/CX and controlled RY gates, full next-token circuit terminal measurements; conditional segment injection simulator only; no physical QPU"})

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",choices=("prepare","train","eval","teacher-eval","generate","verify","export"))
    p.add_argument("--root",required=True); p.add_argument("--teacher-checkpoint"); p.add_argument("--teacher-sha",default=REFERENCE_SHA)
    p.add_argument("--chat-file"); p.add_argument("--chat-revision"); p.add_argument("--examples",type=int,default=128); p.add_argument("--validation",type=int,default=32)
    p.add_argument("--max-length",type=int,default=256); p.add_argument("--context",type=int,default=16); p.add_argument("--max-memory",type=int,default=8)
    p.add_argument("--targets-per-example",type=int,default=3); p.add_argument("--all-targets",action="store_true"); p.add_argument("--topk",type=int,default=4)
    p.add_argument("--name",default="q6-s0"); p.add_argument("--qubits",type=int,default=6); p.add_argument("--seed",type=int,default=650)
    p.add_argument("--stage-steps",type=int,default=16); p.add_argument("--final-steps",type=int,default=128); p.add_argument("--eval-interval",type=int,default=32)
    p.add_argument("--batch",type=int,default=32); p.add_argument("--lr",type=float,default=.003); p.add_argument("--distill-weight",type=float,default=.5)
    p.add_argument("--max-stage-delta",type=float,default=.15); p.add_argument("--max-teacher-delta",type=float,default=.3); p.add_argument("--strict-stages",action="store_true")
    p.add_argument("--task",choices=TASKS,default="piqa"); p.add_argument("--limit",type=int,default=50); p.add_argument("--benchmark-seed",type=int,default=12345)
    p.add_argument("--eval-context",type=int); p.add_argument("--device",default="cuda:0"); p.add_argument("--threads",type=int,default=4)
    p.add_argument("--prompt",default="Explain quantum computing in simple words."); p.add_argument("--new-tokens",type=int,default=64); p.add_argument("--trace-output")
    p.add_argument("--full-aer",action="store_true"); p.add_argument("--shots",type=int,default=1024); p.add_argument("--engine",choices=("exact","aer"),default="exact")
    p.add_argument("--verify-output"); p.add_argument("--aer-method",choices=("statevector","matrix_product_state"),default="statevector")
    p.add_argument("--aer-device",choices=("CPU","GPU"),default="CPU"); p.add_argument("--aer-memory-mb",type=int,default=4096)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    if a.aer_memory_mb<256: p.error("Aer memory budget too small")
    if a.action!="generate" and a.eval_context is None: a.eval_context=64
    if (a.eval_context is not None and not 1<=a.eval_context<=4096) or a.new_tokens<1: p.error("Invalid generation/context budget")
    if min(a.examples,a.validation,a.context,a.max_length,a.topk,a.targets_per_example,a.stage_steps,a.final_steps,a.batch,a.eval_interval,a.limit,a.threads,a.shots)<1 or not 0<=a.distill_weight<=1 or not 3<=a.max_memory<=10 or a.lr<=0: p.error("Invalid budget")
    if a.action in ("prepare","teacher-eval") and not a.teacher_checkpoint: p.error("--teacher-checkpoint required")
    if a.action=="export": export_student(a.root)
    else: {"prepare":prepare,"train":train,"eval":evaluate,"teacher-eval":teacher_eval,"generate":generate,"verify":verify}[a.action](a)
if __name__=="__main__": main()
