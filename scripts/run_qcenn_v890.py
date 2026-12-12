#!/usr/bin/env python3
"""V8.9 quality-preserving hybrid conversion and paired evaluation."""
import argparse, math, time, random
from pathlib import Path
import torch
from torch.nn import functional as F
from qcenn_qml.hybrid_v890 import VERSION,install,mode,export,restore
from qcenn_qml.diffusion_data_v810 import prompt_ids
from run_qcenn_v840 import read,write,save,sha,cache_load,files_hash,check_files,TASKS

def load_base(cache,device):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import hf_hub_download
    meta=read(cache/"cache.json")
    path=Path(meta["model"])/"model.safetensors"
    if not path.is_file():
        path=Path(hf_hub_download(meta["model"],"model.safetensors",revision=meta["revision"]))
    if sha(path)!=meta["source_file_sha256"]: raise RuntimeError("Pretrained weight identity mismatch")
    dtype=torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    model=AutoModelForCausalLM.from_pretrained(meta["model"],revision=meta["revision"],use_safetensors=True,
        trust_remote_code=False,torch_dtype=dtype).to(device).eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(cache/"tokenizer",local_files_only=True,trust_remote_code=False)
    if len(tok)!=model.config.vocab_size or tok.eos_token_id is None: raise RuntimeError("Tokenizer mismatch")
    check_files(cache/"tokenizer",{k.removeprefix("tokenizer/"):v for k,v in meta["files"].items() if k.startswith("tokenizer/")})
    return model,tok,meta

def make_batch(d,index,device):
    p=d["prompt"][index]; a=d["answer"][index]
    ids=torch.cat((p,a),1).to(device); valid=ids>=0
    x=ids.clamp_min(0); positions=(valid.long().cumsum(1)-1).clamp_min(0)
    y=a.to(device); mask=y>=0
    rows,pos=mask.nonzero(as_tuple=True)
    if not len(rows): raise ValueError("No targets")
    return x,valid,positions,rows,p.shape[1]+pos-1,y[mask]

def logits(m,b):
    x,mask,positions,rows,cols,_=b
    h=m.model(input_ids=x,attention_mask=mask.long(),position_ids=positions,use_cache=False,return_dict=True).last_hidden_state
    return m.get_output_embeddings()(h[rows,cols]).float()

def pick(d,limit,seed):
    return torch.randperm(len(d["answer"]),generator=torch.Generator().manual_seed(seed))[:limit]

@torch.no_grad()
def assess(m,w,d,ix,a,variants=("base","hybrid","removed")):
    accum={k:0. for k in variants}; n=0
    for part in ix.split(a.batch):
        b=make_batch(d,part,a.device); y=b[-1]; n+=len(y)
        for k in variants:
            with mode(w,k):
                accum[k]+=float(F.cross_entropy(logits(m,b),y,reduction="sum"))
    return {"targets":n,**{k+"_nll":v/n for k,v in accum.items()}}

def train(a):
    a.run.mkdir(parents=True,exist_ok=False)
    meta,d,_=cache_load(a.cache)
    del _
    m,tok,_=load_base(a.cache,a.device)
    torch.manual_seed(a.seed)
    layers=a.layers or [len(m.model.layers)//3,2*len(m.model.layers)//3]
    w=install(m,layers,a.qubits,a.rounds,a.kind,a.alpha)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=a.lr)
    val=pick(d["validation"],a.validation_blocks,meta["seed"]+890)
    rng=torch.Generator().manual_seed(a.seed+1)
    report=dict(version=VERSION,status="RUNNING",config=dict(indices=layers,qubits=a.qubits,rounds=a.rounds,kind=a.kind,alpha=a.alpha),
        seed=a.seed,cache_sha256=sha(a.cache/"cache.json"),model=meta["model"],revision=meta["revision"],
        weights_sha256=meta["source_file_sha256"],trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
        base_parameters=sum(p.numel() for p in m.parameters() if not p.requires_grad),
        classical_backbone=True,history=[],source_sha256={str(Path(__file__).name):sha(Path(__file__)),
            "hybrid_v890.py":sha(Path(__file__).resolve().parents[1]/"src/qcenn_qml/hybrid_v890.py")})
    best=math.inf; start=time.monotonic()
    def check(step):
        nonlocal best
        v=assess(m,w,d["validation"],val,a); v["step"]=step
        v["delta_nll"]=v["hybrid_nll"]-v["base_nll"]
        v["branch_benefit_nll"]=v["removed_nll"]-v["hybrid_nll"]
        report["history"].append(v)
        if step>0 and v["hybrid_nll"]<best:
            best=v["hybrid_nll"]; save(a.run/"candidate.pt",export(w))
            report["best_validation"]=v; report["checkpoint_sha256"]=sha(a.run/"candidate.pt")
        write(a.run/"training.json",report); print("V89_VALIDATION",v,flush=True)
    check(0)
    for step in range(1,a.steps+1):
        ix=torch.randint(len(d["train"]["answer"]),(a.batch,),generator=rng)
        b=make_batch(d["train"],ix,a.device)
        with torch.no_grad(),mode(w,"base"):
            teacher=logits(m,b).log_softmax(-1)
        for t in w: t.capture=True; t.capture_mask=b[1]
        opt.zero_grad(set_to_none=True)
        student=logits(m,b)
        ce=F.cross_entropy(student,b[-1])
        kl=F.kl_div(student.log_softmax(-1),teacher,reduction="batchmean",log_target=True)
        fit=torch.stack([t.fit for t in w]).mean()
        loss=.3*ce+.5*kl+.2*fit
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        opt.step()
        for t in w: t.capture=False; t.fit=None; t.capture_mask=None
        if step==1 or step%25==0: print("V89_STEP",step,"ce",float(ce.detach()),"kl",float(kl.detach()),"fit",float(fit.detach()),"seconds",time.monotonic()-start,flush=True)
        if step%a.eval_interval==0 or step==a.steps: check(step)
    report.update(status="COMPLETE_CANDIDATE",training_seconds=time.monotonic()-start)
    write(a.run/"training.json",report)

def loaded(a):
    r=read(a.run/"training.json")
    if r["version"]!=VERSION or r["status"]!="COMPLETE_CANDIDATE" or r["cache_sha256"]!=sha(a.cache/"cache.json") or r["checkpoint_sha256"]!=sha(a.run/"candidate.pt"):
        raise RuntimeError("Checkpoint or cache mismatch")
    m,tok,meta=load_base(a.cache,a.device)
    if (r["model"],r["revision"],r["weights_sha256"])!=(meta["model"],meta["revision"],meta["source_file_sha256"]): raise RuntimeError("Base identity mismatch")
    w=install(m,**r["config"])
    restore(w,torch.load(a.run/"candidate.pt",map_location="cpu",weights_only=True))
    m.eval(); return m,tok,w,r

@torch.no_grad()
def generate(m,tok,w,prompt,a,variant):
    p=prompt_ids(tok,prompt)
    if len(p)+a.new_tokens>m.config.max_position_embeddings: raise ValueError("Prompt exceeds model context")
    x=torch.tensor([p],device=a.device)
    for t in w:
        t.branch.engine=a.engine if variant=="hybrid" else "exact"
        t.branch.shots=a.shots; t.branch.aer_threads=a.threads; t.branch.seed=a.seed; t.branch.calls=0
    try:
        with mode(w,variant):
            out=m.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=a.new_tokens,do_sample=False,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,use_cache=True)
        y=out[0,len(p):].tolist()
        eos=m.generation_config.eos_token_id
        stop={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
        return dict(text=tok.decode(y,skip_special_tokens=True),output_ids=y,finish="eos" if y and y[-1] in stop else "length",
            branch_circuits=sum(t.branch.calls for t in w),shots=a.shots if a.engine=="aer" and variant=="hybrid" else None)
    finally:
        for t in w: t.branch.engine="exact"

PROMPTS=("What is artificial intelligence?","Explain quantum computing in simple words.","What is a photon?",
 "Write a short sentence about a cat near a river.","What is the capital of Austria?","Why do plants need sunlight?",
 "Write two sentences about a rainy day.","A train travels 120 kilometers in 90 minutes. What is its average speed in kilometers per hour?",
 "Explain the difference between a proton and an electron.","Write a Python function to add two numbers.")

def surface(text):
    import re
    words=re.findall(r"[^\W_]+",text.casefold(),flags=re.UNICODE)
    grams=list(zip(words,words[1:],words[2:]))
    return {"words":len(words),"repeat_trigram":1-len(set(grams))/len(grams) if grams else 0.}

def simple_checks(prompt,text):
    # Narrow deterministic diagnostics, not semantic grading.
    import re
    t=text.casefold()
    if prompt=="What is the capital of Austria?": return bool(re.search(r"\b(vienna|wien)\b",t))
    if prompt=="What is a photon?": return bool(re.search(r"\b(light|electromagnetic)\b",t))
    if prompt.startswith("A train travels"): return bool(re.search(r"(?<!\d)80(?:\.0+)?(?!\d)",t))
    return None

def sentences(a):
    m,tok,w,r=loaded(a); rows=[]
    for p in PROMPTS:
        row={"prompt":p,"base":generate(m,tok,w,p,a,"base"),"hybrid":generate(m,tok,w,p,a,"hybrid"),"removed":generate(m,tok,w,p,a,"removed")}
        for k in ("base","hybrid","removed"):
            row[k].update(surface(row[k]["text"]))
            row[k]["simple_check"]=simple_checks(p,row[k]["text"])
        rows.append(row); print("V89_SENTENCE",p,repr(row["hybrid"]["text"]),flush=True)
    lost=[x["prompt"] for x in rows if x["base"]["simple_check"] is True and x["hybrid"]["simple_check"] is not True]
    empty=[x["prompt"] for x in rows if x["base"]["text"].strip() and not x["hybrid"]["text"].strip()]
    repetitive=[x["prompt"] for x in rows if x["hybrid"]["repeat_trigram"]>max(.25,x["base"]["repeat_trigram"]+.1)]
    write(a.output or a.run/"sentences.json",dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],rows=rows,
        exact_same_as_base=sum(x["base"]["output_ids"]==x["hybrid"]["output_ids"] for x in rows),n=len(rows),
        lost_simple_checks=lost,new_empty_answers=empty,new_repetition=repetitive,
        surface_guard=not(lost or empty or repetitive),
        note="Narrow lexical and repetition diagnostics; not semantic correctness. Inspect actual sentences."))

def heldout(a):
    m,tok,w,r=loaded(a); meta,d,_=cache_load(a.cache,True); del _
    ix=pick(d["test"],a.validation_blocks,meta["seed"]+891)
    scores=assess(m,w,d["test"],ix,a)
    scores["delta_nll"]=scores["hybrid_nll"]-scores["base_nll"]
    scores["branch_benefit_nll"]=scores["removed_nll"]-scores["hybrid_nll"]
    write(a.run/"heldout.json",dict(checkpoint_sha256=r["checkpoint_sha256"],**scores))

@torch.no_grad()
def score(m,tok,w,prefix,answers,a):
    rows=[]
    max_context=min(a.max_context,m.config.max_position_embeddings)
    for c in answers:
        y=tok.encode(" "+c,add_special_tokens=False)
        if not y or len(prefix)+len(y)>max_context: raise ValueError("Benchmark exceeds context budget")
        rows.append((prefix+y,len(prefix),y))
    out={k:[] for k in ("base","hybrid","removed")}
    for offset in range(0,len(rows),a.batch):
        part=rows[offset:offset+a.batch]; width=max(len(seq) for seq,_,_ in part)
        x=torch.tensor([seq+[0]*(width-len(seq)) for seq,_,_ in part],device=a.device)
        mask=torch.tensor([[1]*len(seq)+[0]*(width-len(seq)) for seq,_,_ in part],device=a.device)
        rr=torch.tensor([i for i,(_,_,y) in enumerate(part) for _ in y],device=a.device)
        cc=torch.tensor([j for seq,start,y in part for j in range(start-1,len(seq)-1)],device=a.device)
        yy=torch.tensor([v for _,_,y in part for v in y],device=a.device)
        b=(x,mask,torch.arange(width,device=a.device)[None].expand(len(part),-1),rr,cc,yy)
        lengths=[len(y) for _,_,y in part]
        for k in out:
            with mode(w,k):
                loss=F.cross_entropy(logits(m,b),yy,reduction="none")
                out[k].extend(-float(v.mean()) for v in loss.split(lengths))
    return out

def fast50(a):
    from evaluate_qwen35_reference import get_task,mc_prompt
    from run_qcenn_v650 import item_hash
    m,tok,w,r=loaded(a); a.gpqa_csv=None
    items,manifest=get_task(a.task,a)
    if len(items)!=a.limit or len({str(x["id"]) for x in items})!=len(items): raise RuntimeError("Incomplete benchmark")
    rows=[]
    for i,it in enumerate(items):
        p=prompt_ids(tok,mc_prompt(it,letters=a.task!="piqa"))
        blind=prompt_ids(tok,"Choose the correct answer.")
        normal=score(m,tok,w,p,it["choices"],a); neutral=score(m,tok,w,blind,it["choices"],a)
        row=dict(id=str(it["id"]),item_sha256=item_hash(it),gold=int(it["gold"]),models={})
        for k,s in normal.items():
            row["models"][k]={"scores":s,"prediction":max(range(len(s)),key=s.__getitem__),
                "blind_prediction":max(range(len(s)),key=neutral[k].__getitem__)}
        rows.append(row)
        if (i+1)%10==0: print("FAST_EVAL",a.task,i+1,len(items),flush=True)
    summary={k:{field:sum(x["models"][k][pred]==x["gold"] for x in rows)/len(rows) for field,pred in (("accuracy","prediction"),("blind_accuracy","blind_prediction"))} for k in ("base","hybrid","removed")}
    write(a.run/("fast50-"+a.task+".json"),dict(version=VERSION,checkpoint_sha256=r["checkpoint_sha256"],task=a.task,n=len(rows),manifest=manifest,summary=summary,rows=rows))

@torch.no_grad()
def verify(a):
    from qiskit import qpy
    from qiskit.quantum_info import Statevector
    m,tok,w,r=loaded(a)
    if r["config"]["kind"]!="quantum": raise ValueError("Quantum checkpoint required")
    x=torch.tensor([prompt_ids(tok,a.prompt)],device=a.device)
    angles=[]; hooks=[]
    for t in w:
        hooks.append(t.branch.register_forward_pre_hook(lambda module,args: angles.append((module,module.angles(args[0])[-1:].detach()))))
    try:
        m(input_ids=x,use_cache=False)
    finally:
        for hook in hooks: hook.remove()
    records=[]
    for i,(branch,ang) in enumerate(angles):
        qc=branch.circuit(ang[0]); sv=Statevector.from_instruction(qc).probabilities()
        ref=branch.exact(ang)[0]
        independent=torch.tensor(sv,device=ref.device,dtype=ref.dtype)@branch.features_z
        branch.shots=a.shots; branch.aer_threads=a.threads
        measured=branch.measured(ang)[0]
        path=a.run/f"layer-{r['config']['indices'][i]}.qpy"
        with path.open("wb") as f: qpy.dump(branch.circuit(ang[0],True),f)
        records.append(dict(layer=r["config"]["indices"][i],qubits=qc.num_qubits,gates=dict(qc.count_ops()),
            exact_error=float((ref-independent).abs().max()),sample_error=float((ref-measured).abs().max()),
            shots=a.shots,qpy_sha256=sha(path)))
    ok=bool(records) and all(t["exact_error"]<2e-5 and t["sample_error"]<=5/math.sqrt(a.shots) for t in records)
    write(a.run/"circuit-report.json",dict(checkpoint_sha256=r["checkpoint_sha256"],agreement=ok,records=records,physical_qpu=False,scope="internal branch feature parity only"))
    if not ok: raise RuntimeError("Circuit agreement failed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","heldout","sentences","fast50","generate","verify","base-generate"))
    p.add_argument("--cache",type=Path,required=True); p.add_argument("--run",type=Path,required=True)
    p.add_argument("--device",default="cuda:0"); p.add_argument("--kind",choices=("quantum","classical"),default="quantum")
    p.add_argument("--alpha",type=float,default=.2); p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--layers",type=int,nargs="+"); p.add_argument("--task",choices=TASKS,default="piqa")
    p.add_argument("--engine",choices=("exact","aer"),default="exact"); p.add_argument("--variant",choices=("base","hybrid","removed"),default="hybrid")
    p.add_argument("--prompt",default="What is artificial intelligence?"); p.add_argument("--output",type=Path)
    for name,value in (("qubits",6),("rounds",2),("seed",890),("steps",256),("batch",8),("eval-interval",64),("validation-blocks",128),("threads",4),("new-tokens",96),("limit",50),("max-context",2048),("shots",4096)):
        p.add_argument("--"+name,type=int,default=value)
    a=p.parse_args()
    if not 0<a.alpha<=1 or not 0<a.lr<1 or a.seed<0 or min(a.steps,a.batch,a.eval_interval,a.validation_blocks,a.threads,a.new_tokens,a.limit,a.max_context,a.shots)<1: p.error("Invalid budget")
    if a.action=="verify" and a.shots<256: p.error("At least 256 shots")
    if a.action not in ("generate","sentences") and a.engine!="exact": p.error("Measured generation only")
    torch.set_num_threads(a.threads)
    if a.action=="base-generate":
        m,tok,_=load_base(a.cache,a.device)
        result=generate(m,tok,[],a.prompt,a,"base")
        if a.output: write(a.output,result)
        print(result["text"],flush=True); print("FINISH",result["finish"],flush=True); return
    if a.action=="generate":
        m,tok,w,r=loaded(a)
        result=generate(m,tok,w,a.prompt,a,a.variant)
        write(a.output or a.run/("generate-"+a.variant+"-"+a.engine+".json"),dict(checkpoint_sha256=r["checkpoint_sha256"],prompt=a.prompt,engine=a.engine,variant=a.variant,**result))
        print(result["text"],flush=True); print("FINISH",result["finish"],"branch circuits",result["branch_circuits"],flush=True)
    else: {"train":train,"heldout":heldout,"sentences":sentences,"fast50":fast50,"verify":verify}[a.action](a)
if __name__=="__main__": main()
