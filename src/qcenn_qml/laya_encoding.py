"""Shared typed question schema, lexical encoding and rotation synthesis."""
import hashlib
import json
import re

import numpy as np

def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def schema(q):
    typ=q["type"]
    if typ=="noul": return ["false","true"]
    if typ=="choice":
        c=q["criteria"]
        labels=sorted(c) if isinstance(c,dict) else list(c)
    elif typ=="score": labels=[str(i) for i in range(len(q["criteria"]))]
    else: raise ValueError("Unsupported primitive: "+str(typ))
    if len(labels)<2 or len(set(labels))!=len(labels) or not all(isinstance(v,str) for v in labels):
        raise ValueError("Invalid labels")
    return labels

def encode(state,q,cfg):
    """Fixed signed lexical/byte hashing, no fitted tokenizer or label leakage.
    All UTF-8 bytes participate; longer input is rejected, never truncated.
    """
    raw=canonical({"state":state,"question":q}).encode("utf-8")
    if len(raw)>cfg.max_bytes: raise ValueError(f"Input {len(raw)} exceeds {cfg.max_bytes} bytes")
    blocks=np.zeros((cfg.blocks,cfg.features),np.float32)
    def add(i,t,w):
        d=hashlib.blake2b(t,digest_size=8,person=b"QCLaya40").digest()
        v=int.from_bytes(d,"little")
        blocks[i,v%cfg.features]+=w if v>>63 else -w
    # Position-specific byte trigrams span block boundaries.
    for i in range(len(raw)):
        b=min(cfg.blocks-1,i*cfg.blocks//len(raw))
        add(b,b"b:"+raw[i:i+3],.25)
    words=list(re.finditer(rb"[A-Za-z0-9_]+|[^\x00-\x7f]+",raw))
    for j,m in enumerate(words):
        b=min(cfg.blocks-1,m.start()*cfg.blocks//len(raw))
        w=m.group().lower()
        add(b,b"w:"+w,1.)
        if j: add(b,b"p:"+words[j-1].group().lower()+b":"+w,.7)
    whole=blocks.sum(0)
    whole/=max(1.,float(np.linalg.norm(whole)))
    blocks/=np.maximum(1.,np.linalg.norm(blocks,axis=1,keepdims=True))
    return blocks,whole,len(raw)

def ucry(qc,table,controls,target):
    """Exact real uniformly controlled RY, little-endian control order."""
    v=np.asarray(table,dtype=np.float64).copy().reshape(-1); n=len(v)
    if n!=1<<len(controls): raise ValueError("Rotation table")
    if n==1: qc.ry(float(v[0]),target); return
    size=1
    while size<n:
        a=v.reshape(-1,2*size); lo=a[:,:size].copy(); hi=a[:,size:].copy()
        a[:,:size]=lo+hi; a[:,size:]=lo-hi; size*=2
    v/=n
    for j in range(n):
        g=j^(j>>1); qc.ry(float(v[g]),target)
        nxt=((j+1)%n)^(((j+1)%n)>>1)
        qc.cx(controls[(g^nxt).bit_length()-1],target)
