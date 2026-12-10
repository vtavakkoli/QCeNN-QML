#!/usr/bin/env python3
"""V6.4.0 instruction tuning and frozen-model FastEval-50."""
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from qcenn_qml.instruct_v640 import Adapter

VERSION="qcenn-instruct-v6.4.0"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
MODEL="HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET="HuggingFaceH4/ultrachat_200k"

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n"); t.replace(p)
def tokenizer(meta):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(meta["model"],revision=meta["model_revision"],trust_remote_code=False)
    if t.pad_token_id is None: t.pad_token=t.eos_token
    if t.pad_token_id is None or t.chat_template is None: raise RuntimeError("Need pad token and chat template")
    return t
def ids(t,msg,gen=False):
    result=t.apply_chat_template(msg,tokenize=True,add_generation_prompt=gen)
    if hasattr(result,"keys"): result=result["input_ids"]
    if hasattr(result,"tolist"): result=result.tolist()
    if result and isinstance(result[0],list): result=result[0]
    return list(result)
def prepare(a):
    from huggingface_hub import HfApi
    from datasets import load_dataset
    api=HfApi()
    meta={"version":VERSION,"model":a.model,"model_revision":api.model_info(a.model,revision=a.model_revision).sha,
          "dataset":DATASET,"dataset_revision":api.dataset_info(DATASET,revision=a.dataset_revision).sha,
          "max_length":a.max_length,"seed":a.seed}
    t=tokenizer(meta); out=Path(a.root); seen=set()
    for split,n in (("train_sft",a.examples),("test_sft",a.validation)):
        ds=load_dataset(DATASET,split=split,revision=meta["dataset_revision"],streaming=True)
        ds=ds.shuffle(seed=a.seed,buffer_size=1024); rows=[]
        for r in ds:
            msg=r["messages"]
            # Use only the first complete user/assistant turn, never benchmarks.
            u=next((i for i,v in enumerate(msg) if v["role"]=="user"),None)
            if u is None or u+1>=len(msg) or msg[u+1]["role"]!="assistant": continue
            pair=msg[:u+2]; p=ids(t,pair[:-1],True); full=ids(t,pair,False)
            if full[:len(p)]!=p or len(full)<=len(p) or len(p)>=a.max_length-4: continue
            key=hashlib.sha256(msg[u]["content"].strip().encode()).hexdigest()
            if key in seen: continue
            seen.add(key); full=full[:a.max_length]
            if len(full)-len(p)<4: continue
            rows.append({"ids":full,"start":len(p),"prompt_sha256":key})
            if len(rows)>=n: break
        if len(rows)!=n: raise RuntimeError("Insufficient "+split)
        path=out/(split+".json"); dump(path,rows); meta[split+"_sha256"]=sha(path)
        print("PREPARED",split,len(rows),flush=True)
    dump(out/"data.json",meta)
def base_model(meta,device):
    from transformers import AutoModelForCausalLM
    dtype=torch.float16 if device.startswith("cuda") else torch.float32
    m=AutoModelForCausalLM.from_pretrained(meta["model"],revision=meta["model_revision"],
         torch_dtype=dtype,trust_remote_code=False).to(device).eval()
    if not hasattr(m,"model") or not hasattr(m,"lm_head"): raise RuntimeError("Require Llama/Qwen-compatible decoder")
    m.requires_grad_(False); return m
def hidden(m,x,mask=None):
    with torch.no_grad(): return m.model(input_ids=x,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
def logits(m,adapter,h):
    return m.lm_head(h if adapter is None else adapter(h)).float()
def batch(rows,pad,device):
    width=max(len(r["ids"]) for r in rows); x=[]; mask=[]; y=[]
    for r in rows:
        seq=r["ids"]; k=width-len(seq); x.append(seq+[pad]*k); mask.append([1]*len(seq)+[0]*k)
        y.append([-100]*r["start"]+seq[r["start"]:]+[-100]*k)
    return tuple(torch.tensor(v,device=device,dtype=torch.long) for v in (x,mask,y))
def loss(m,adapter,rows,pad,device):
    x,mask,y=batch(rows,pad,device); h=hidden(m,x,mask)[:,:-1]; y=y[:,1:]; valid=y!=-100
    return F.cross_entropy(logits(m,adapter,h[valid]),y[valid],reduction="sum"),int(valid.sum())
@torch.no_grad()
def val(m,ad,rows,pad,a):
    total=n=0
    for i in range(0,len(rows),a.batch):
        l,k=loss(m,ad,rows[i:i+a.batch],pad,a.device); total+=float(l); n+=k
    return total/n
def train(a):
    root=Path(a.root); out=root/a.name; out.mkdir(exist_ok=False); meta=read(root/"data.json")
    for s in ("train_sft","test_sft"):
        if sha(root/(s+".json"))!=meta[s+"_sha256"]: raise RuntimeError("Data hash")
    train_rows=read(root/"train_sft.json"); valid=read(root/"test_sft.json")
    torch.manual_seed(a.seed); rng=random.Random(a.seed)
    m=base_model(meta,a.device); t=tokenizer(meta); ad=Adapter(m.config.hidden_size,a.qubits,a.kind).to(a.device)
    opt=torch.optim.AdamW(ad.parameters(),lr=a.lr); best=float("inf"); tick=time.monotonic()
    report={"status":"RUNNING","kind":a.kind,"qubits":a.qubits,"seed":a.seed,"lr":a.lr,
            "trainable_parameters":sum(p.numel() for p in ad.parameters()),"data_sha256":sha(root/"data.json"),"history":[]}
    def validate(step):
        nonlocal best
        v=val(m,ad,valid,t.pad_token_id,a)
        if not np.isfinite(v): raise RuntimeError("Nonfinite validation")
        report["history"].append({"step":step,"nll":v})
        if v<best:
            best=v; tmp=out/"adapter.tmp"; torch.save(ad.state_dict(),tmp); tmp.replace(out/"adapter.pt")
            report.update(best_nll=v,checkpoint_sha256=sha(out/"adapter.pt"))
        dump(out/"report.json",report); print("VALIDATION",a.name,step,v,flush=True)
    validate(0)
    for i in range(1,a.steps+1):
        rows=rng.sample(train_rows,min(a.batch,len(train_rows))); l,k=loss(m,ad,rows,t.pad_token_id,a.device); l=l/k
        opt.zero_grad(set_to_none=True); l.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(ad.parameters(),1.)): raise RuntimeError("Nonfinite gradient")
        opt.step()
        if i%16==0: print("TRAIN",a.name,i,float(l),flush=True)
        if i%a.eval_interval==0 or i==a.steps: validate(i)
    report.update(status="COMPLETE",seconds=time.monotonic()-tick); dump(out/"report.json",report)
def selected(root):
    root=Path(root); path=root/"selection.json"
    if not path.is_file(): raise RuntimeError("No selected adapter yet. Finish instruction training first; inspect "+str(root/"pipeline-report.json"))
    sel=read(path)
    if sel["data_sha256"]!=sha(root/"data.json"): raise RuntimeError("Selection data hash")
    return sel
def restore(root,m,kind,device):
    r=selected(root)[kind]; p=Path(root)/r["name"]/"adapter.pt"
    if sha(p)!=r["checkpoint_sha256"]: raise RuntimeError("Adapter hash")
    ad=Adapter(m.config.hidden_size,r["qubits"],kind).to(device)
    ad.load_state_dict(torch.load(p,map_location=device,weights_only=True)); return ad.eval()
@torch.no_grad()
def score_candidates(m,adapters,t,question,choices,device,max_context,batch_size):
    # Score the answer text with a fixed shared chat prefix, without
    # inserting a gold answer into the prompt. Label score is separate.
    prompt=question+"\n"+"\n".join(f"{chr(65+i)}. {c}" for i,c in enumerate(choices))+"\nGive the correct answer."
    prefix=ids(t,[{"role":"user","content":prompt}],True)
    result={name:[] for name in adapters}
    for variants in (choices,[chr(65+i) for i in range(len(choices))]):
        rows=[]
        for c in variants:
            ans=t.encode(" "+c,add_special_tokens=False)
            if not ans or len(prefix)+len(ans)>max_context: return None
            rows.append({"ids":prefix+ans,"start":len(prefix)})
        scores={name:[] for name in adapters}
        for i in range(0,len(rows),batch_size):
            x,mask,y=batch(rows[i:i+batch_size],t.pad_token_id,device); y=y[:,1:]
            h=hidden(m,x,mask)[:,:-1]; valid=y!=-100; features=h[valid]; target=y[valid]
            lengths=valid.sum(1).tolist()
            for name,ad in adapters.items():
                l=F.cross_entropy(logits(m,ad,features),target,reduction="none")
                scores[name].extend([-float(chunk.mean()) for chunk in l.split(lengths)])
        for name in adapters: result[name].append(scores[name])
    return result
def evaluate(a):
    from types import SimpleNamespace
    from evaluate_qwen35_reference import get_task
    root=Path(a.root); meta=read(root/"data.json"); out=root/("eval-"+a.task); out.mkdir(exist_ok=False)
    args=SimpleNamespace(limit=a.limit,seed=a.benchmark_seed,gpqa_csv=None)
    items,manifest=get_task(a.task,args)
    if len(items)!=a.limit or len({str(r["id"]) for r in items})!=len(items): raise RuntimeError("Benchmark coverage")
    m=base_model(meta,a.device); t=tokenizer(meta)
    adapters={"base":None,"quantum":restore(root,m,"quantum",a.device),"classical":restore(root,m,"classical",a.device)}
    rows=[]
    for j,item in enumerate(items):
        r={"id":str(item["id"]),"gold":int(item["gold"]),"choices":len(item["choices"]),"models":{}}
        scores=score_candidates(m,adapters,t,item["question"],item["choices"],a.device,a.max_context,a.batch)
        for name in adapters:
            if scores is None: r["models"][name]={"eligible":False}; continue
            s=scores[name]
            r["models"][name]={"eligible":True,"text_correct":int(np.argmax(s[0]))==r["gold"],
               "label_correct":int(np.argmax(s[1]))==r["gold"],"text_scores":s[0],"label_scores":s[1]}
        rows.append(r)
        if (j+1)%10==0: print("EVAL",a.task,j+1,len(items),flush=True)
    summary={}
    for name in adapters:
        eligible=[r["models"][name] for r in rows if r["models"][name]["eligible"]]
        summary[name]={"n":len(rows),"eligible":len(eligible),"accuracy":sum(r["text_correct"] for r in eligible)/len(rows),
                        "label_accuracy":sum(r["label_correct"] for r in eligible)/len(rows)}
    dump(out/"report.json",{"status":"COMPLETE","task":a.task,"version":VERSION,"manifest":manifest,
          "selection_sha256":sha(root/"selection.json"),"summary":summary,"rows":rows})
@torch.no_grad()
def chat_generate(m,ad,t,prompt,device,new_tokens):
    x=torch.tensor([ids(t,[{"role":"user","content":prompt}],True)],device=device)
    past=None; y=[]
    with torch.no_grad():
        for _ in range(new_tokens):
            r=m.model(input_ids=x,past_key_values=past,use_cache=True,return_dict=True); past=r.past_key_values
            x=logits(m,ad,r.last_hidden_state[:,-1]).argmax(-1)[:,None]; v=int(x.item())
            if v==t.eos_token_id or v in t.all_special_ids: break
            y.append(v)
    return t.decode(y,skip_special_tokens=True)
def generate(a):
    root=Path(a.root); meta=read(root/"data.json")
    if a.kind!="base": selected(root)
    m=base_model(meta,a.device); t=tokenizer(meta)
    ad=None if a.kind=="base" else restore(root,m,a.kind,a.device)
    print(chat_generate(m,ad,t,a.prompt,a.device,a.new_tokens),flush=True)
def verify(a):
    from qiskit_aer import AerSimulator
    root=Path(a.root); meta=read(root/"data.json"); m=base_model(meta,a.device); t=tokenizer(meta)
    ad=restore(root,m,"quantum",a.device); rows=read(root/"test_sft.json")[:4]
    x,mask,_=batch(rows,t.pad_token_id,a.device); h=hidden(m,x,mask)
    angles=ad.angles(h[torch.arange(len(rows),device=a.device),torch.tensor([r["start"]-1 for r in rows],device=a.device)])
    sim=AerSimulator(method="statevector",max_parallel_threads=2); records=[]
    for i,ang in enumerate(angles):
        qc=ad.circuit(ang); qc.measure_all()
        result=sim.run(qc,shots=4096,seed_simulator=a.seed+i).result()
        if not result.success: raise RuntimeError("Aer execution")
        counts=result.get_counts(); ref=ad.features(ang[None])[0].detach().cpu().numpy()
        got=np.zeros(ad.qubits)
        for key,n in counts.items():
            v=int(key.replace(" ",""),2)
            got+=n*np.array([1-2*((v>>j)&1) for j in range(ad.qubits)])
        if sum(counts.values())!=4096: raise RuntimeError("Shot accounting")
        records.append({"qubits":ad.qubits,"shots":4096,"max_z_error":float(abs(got/4096-ref).max()),"gates":dict(qc.count_ops())})
    dump(root/"aer.json",{"status":"COMPLETE","records":records,"physical_qpu":False,"max_z_error":max(r["max_z_error"] for r in records),"sampling_agreement":all(r["max_z_error"]<=.08 for r in records)})
    adapters={"base":None,"quantum":ad,"classical":restore(root,m,"classical",a.device)}
    a.batch=4; valid=read(root/"test_sft.json")
    heldout={name:val(m,adapter,valid,t.pad_token_id,a) for name,adapter in adapters.items()}
    prompts=["Explain photosynthesis in three sentences.","Write a Python function that returns the larger of two numbers.","Nenne drei Vorteile des öffentlichen Verkehrs auf Deutsch."]
    chats=[]
    for prompt in prompts:
        chats.append({"prompt":prompt,"outputs":{name:chat_generate(m,adapter,t,prompt,a.device,64) for name,adapter in adapters.items()}})
    dump(root/"instruction-eval.json",{"status":"COMPLETE","assistant_token_validation_nll":heldout,"generation_examples":chats,"scope":"selection validation split, not independent test; qualitative examples are not scored instruction-following benchmarks"})
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",choices=("prepare","train","eval","generate","verify"))
    p.add_argument("--root",required=True); p.add_argument("--model",default=MODEL); p.add_argument("--model-revision",default="main"); p.add_argument("--dataset-revision",default="main")
    p.add_argument("--examples",type=int,default=1024); p.add_argument("--validation",type=int,default=64); p.add_argument("--max-length",type=int,default=256)
    p.add_argument("--name",default="q6-s0"); p.add_argument("--kind",choices=("quantum","classical","base"),default="quantum"); p.add_argument("--qubits",type=int,default=6)
    p.add_argument("--steps",type=int,default=128); p.add_argument("--batch",type=int,default=4); p.add_argument("--lr",type=float,default=.001); p.add_argument("--eval-interval",type=int,default=32)
    p.add_argument("--seed",type=int,default=640); p.add_argument("--benchmark-seed",type=int,default=12345); p.add_argument("--limit",type=int,default=50)
    p.add_argument("--task",choices=TASKS,default="piqa"); p.add_argument("--max-context",type=int,default=2048)
    p.add_argument("--device",default="cuda:0"); p.add_argument("--threads",type=int,default=4); p.add_argument("--prompt",default="Explain why the sky is blue."); p.add_argument("--new-tokens",type=int,default=64)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    if min(a.steps,a.batch,a.eval_interval,a.examples,a.validation,a.max_length,a.limit,a.threads)<1: p.error("Positive budget")
    {"prepare":prepare,"train":train,"eval":evaluate,"generate":generate,"verify":verify}[a.action](a)
if __name__=="__main__": main()
