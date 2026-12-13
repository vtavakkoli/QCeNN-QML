"""V8.1 fixed-block data, uniform supervision, matched causal/diffusion noise."""
import hashlib
import json
import random
import torch
from .quantum_diffusion_v810 import MASK,PAD

def canonical(s): return " ".join(s.casefold().split())
def prompt_key(s): return hashlib.sha256(canonical(s).encode()).hexdigest()

def split_rows(path,train,validation,test,seed):
    rows={}
    with open(path,encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line); p=str(r["instruction"]).strip(); c=str(r.get("context") or "").strip()
            if c: p+="\n"+c
            y=str(r["response"]).strip()
            if not p or not y: raise ValueError("Empty example")
            rows.setdefault(prompt_key(p),(p,y))
    rows=list(rows.values()); random.Random(seed).shuffle(rows)
    if len(rows)<train+validation+test: raise ValueError("Not enough distinct prompts")
    # Same split convention as V8.0, so 48/8/8 pairs remain comparable.
    return {"train":rows[validation:validation+train],"validation":rows[:validation],
            "test":rows[validation+train:validation+train+test]}

def prompt_ids(tok,prompt):
    text=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    return tok.encode(text,add_special_tokens=False)

def make_blocks(rows,tok,context,block,max_answer,*,answer_space=False):
    """Fixed-length windows, one EOS only for complete responses; no forced EOS."""
    x=[]; gold=[]; source=[]; truncated=0
    for i,(prompt,answer) in enumerate(rows):
        p=prompt_ids(tok,prompt)
        tokens=tok.encode((" " if answer_space else "")+answer,add_special_tokens=False)
        if tok.eos_token_id in tokens: raise ValueError("Embedded EOS in answer")
        complete=len(tokens)+1<=max_answer
        if complete: tokens=tokens+[tok.eos_token_id]
        else: tokens=tokens[:max_answer]; truncated+=1
        for offset in range(0,len(tokens),block):
            history=(p+tokens[:offset])[-context:]; tail=tokens[offset:offset+block]
            x.append([PAD]*(context-len(history))+history)
            gold.append(tail+[PAD]*(block-len(tail))); source.append(i)
    if not x: raise ValueError("No blocks")
    return {"prompt":torch.tensor(x),"answer":torch.tensor(gold),"source":torch.tensor(source),
            "truncated_answers":truncated}

def target_index(data):
    return (data["answer"]>=0).nonzero(as_tuple=False)

def corrupt(data,indices,mode,generator,*,full_mask_fraction=.2,causal_fraction=.2):
    """Sample one target uniformly from all eligible answer positions.

    Mask target unconditionally. Other eligible tokens masked at a sampled
    noise level. This is a practical conditional masked objective, not an
    exact diffusion ELBO. Padding beyond EOS is always masked, so the model
    does not receive an explicit ground-truth answer length.
    """
    ix,pos=indices[:,0],indices[:,1]
    p=data["prompt"][ix]; a=data["answer"][ix]; n,b=a.shape
    valid=a>=0; order=torch.arange(b,device=a.device)[None]
    gold=a.gather(1,pos[:,None])[:,0]
    if bool((gold<0).any()): raise ValueError("Padding target")
    if mode=="ar":
        mask=order>=pos[:,None]
    elif mode=="diffusion":
        t=torch.rand(n,1,device=a.device,generator=generator)
        mask=torch.rand(n,b,device=a.device,generator=generator)<t
        policy=torch.rand(n,1,device=a.device,generator=generator)
        mask=torch.where(policy<full_mask_fraction,torch.ones_like(mask),mask)
        mask=torch.where((policy>=full_mask_fraction)&(policy<full_mask_fraction+causal_fraction),order>=pos[:,None],mask)
    else: raise ValueError("Unknown corruption")
    mask=mask|(~valid)|(order==pos[:,None])
    return torch.cat((p,a.masked_fill(mask,MASK)),1),pos,gold

def fixed_inputs(prompt,answer,positions,context):
    p=list(prompt)[-context:]; p=[PAD]*(context-len(p))+p
    if isinstance(answer,torch.Tensor): answer=answer.tolist()
    rows=[]
    for j in positions:
        a=list(answer); a[j]=MASK; rows.append(p+a)
    return torch.tensor(rows,dtype=torch.long),torch.tensor(positions,dtype=torch.long)
