"""QCeNN-Laya V0.50: terminal-only decision circuits, independent of byte LM.

Classical deterministic lexical hashing and learned angle binding precede
execution. Hybrid training uses differentiable exact Born probabilities.
No classical learned probability head is used in the quantum path.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn

from .laya_encoding import canonical, encode, schema, ucry

VERSION="qcenn-laya-v0.50"
@dataclass(frozen=True)
class Config:
    memory:int=8
    output_bits:int=4
    features:int=256
    blocks:int=8
    rounds:int=2
    kind:str="quantum"
    entangle:bool=True
    max_bytes:int=4096
    def __post_init__(self):
        if not (2<=self.memory<=16 and 1<=self.output_bits<=8 and self.width<=32
                and 16<=self.features<=2048 and 1<=self.blocks<=32 and 1<=self.rounds<=4
                and self.kind in ("quantum","classical") and 2<=self.max_bytes<=65536):
            raise ValueError("Invalid V0.50 configuration")
    @property
    def width(self): return self.memory+self.output_bits
    @property
    def vocab(self): return 1<<self.output_bits

class DecisionModel(nn.Module):
    def __init__(self,cfg=Config()):
        super().__init__(); self.cfg=cfg
        h,d,r,n=cfg.memory,cfg.features,cfg.rounds,cfg.vocab-1
        self.enc_w=nn.Parameter(torch.randn(r,d,h)*.15)
        self.enc_b=nn.Parameter(torch.zeros(r,h))
        self.pos=nn.Parameter(torch.randn(cfg.blocks,r,h)*.03)
        self.head_w=nn.Parameter(torch.randn(d,n)*.10)
        self.head_b=nn.Parameter(torch.zeros(n))
        self.head_m=nn.Parameter(torch.randn(n,h)*.12)
        basis=torch.arange(1<<h); bits=((basis[:,None]>>torch.arange(h))&1)
        self.register_buffer("latent",bits.float(),persistent=False)
        self.register_buffer("sign",(2*bits-1).T.float(),persistent=False)
        self.register_buffer("flip",torch.stack([basis^(1<<j) for j in range(h)]),persistent=False)
        perm=basis.clone()
        # Inverse of the ordered CX ring.
        for j in reversed(range(h)): perm=perm^(((perm>>j)&1)<<((j+1)%h))
        self.register_buffer("perm",perm,persistent=False)
        self.register_buffer("codes",torch.arange(cfg.vocab),persistent=False)

    def initial(self,blocks):
        c=self.cfg; n=len(blocks)
        state=blocks.new_zeros(n,(1<<c.memory) if c.kind=="quantum" else c.memory)
        if c.kind=="quantum": state[:,0]=1.
        for i in range(c.blocks):
            for d in range(c.rounds):
                angle=blocks[:,i]@self.enc_w[d]+self.enc_b[d]+self.pos[i,d]
                if c.kind=="quantum":
                    cs=torch.cos(angle/2); sn=torch.sin(angle/2)
                    for j in range(c.memory):
                        state=state*cs[:,j,None]+state[:,self.flip[j]]*self.sign[j]*sn[:,j,None]
                    if c.entangle: state=state[:,self.perm]
                else:
                    state=torch.tanh(state+angle)
                    if c.entangle: state=torch.tanh(state+torch.roll(state,1,-1))
        return state

    def forward(self,blocks,whole,counts):
        c=self.cfg; state=self.initial(blocks); offset=whole@self.head_w+self.head_b
        # The output is a bit tree, constrained to labels 0..count-1.
        # Forced branches are exact zeros/ones, not postselection.
        branch=state.square()[:,None,:] if c.kind=="quantum" else whole.new_ones((len(whole),1))
        for j in range(c.output_bits):
            shift=c.output_bits-j; prefix=self.codes>>shift; bit=(self.codes>>(shift-1))&1
            base=prefix*(1<<shift); half=1<<(shift-1)
            lo=(counts[:,None]-base[None,:]).clamp(0,half)
            hi=(counts[:,None]-base[None,:]-half).clamp(0,half)
            p0=hi.to(whole.dtype)/(lo+hi).clamp_min(1).to(whole.dtype); free=(lo>0)&(hi>0)
            node=(1<<j)-1+prefix
            if c.kind=="quantum":
                # Compute each tree node once; repeated prefixes share the same angle.
                first=(1<<j)-1; last=(1<<(j+1))-1
                mem=(self.latent@self.head_m[first:last].T)[:,prefix]
                angle=2*p0.sqrt().asin()+offset[:,node]
                p1=torch.sin((angle[:,:,None]+mem.T[None,:,:])/2).square()
                p1=torch.where(free[:,:,None],p1,p0[:,:,None])
                f=torch.where(bit[None,:,None].bool(),p1,1-p1)
            else:
                logits=torch.logit(p0.clamp(1e-6,1-1e-6))+offset[:,node]+state@self.head_m[node].T
                p1=torch.where(free,torch.sigmoid(logits),p0)
                f=torch.where(bit[None,:].bool(),p1,1-p1)
            branch=branch*f
        return branch.sum(-1) if c.kind=="quantum" else branch

    @torch.no_grad()
    def circuit(self,blocks,whole,count,measure=True):
        from qiskit import QuantumCircuit
        c=self.cfg
        if c.kind!="quantum" or not 2<=count<=c.vocab: raise ValueError("Invalid circuit request")
        # Fixed width, with forced zero branches for smaller label sets.
        qc=QuantumCircuit(c.width,c.output_bits if measure else 0)
        mem=list(range(c.memory)); out=list(range(c.memory,c.width))
        w={k:v.detach().cpu().double().numpy() for k,v in self.named_parameters()}
        blocks=np.asarray(blocks,dtype=np.float64); whole=np.asarray(whole,dtype=np.float64)
        for i in range(c.blocks):
            for d in range(c.rounds):
                angle=blocks[i]@w["enc_w"][d]+w["enc_b"][d]+w["pos"][i,d]
                for j,q in enumerate(mem): qc.ry(float(angle[j]),q)
                if c.entangle:
                    for j,q in enumerate(mem): qc.cx(q,mem[(j+1)%c.memory])
        offset=whole@w["head_w"]+w["head_b"]
        for j,target in enumerate(out):
            n=1<<j; shift=c.output_bits-j; half=1<<(shift-1)
            prefix=np.arange(n); lo=np.clip(count-prefix*(1<<shift),0,half); hi=np.clip(count-prefix*(1<<shift)-half,0,half)
            free=(lo>0)&(hi>0); p=hi/np.maximum(1,lo+hi)
            sl=slice(n-1,2*n-1); ctr=out[:j][::-1]
            theta=2*np.arcsin(np.sqrt(p))+offset[sl]*free
            ucry(qc,theta,ctr,target)
            for k,q in enumerate(mem):
                ucry(qc,np.concatenate((np.zeros(n),w["head_m"][sl,k]*free)),ctr+[q],target)
        if measure:
            qc.measure(out,list(reversed(range(c.output_bits))))
        return qc

def audit(qc,cfg):
    if qc.num_qubits!=cfg.width or qc.num_qubits>32: raise RuntimeError("Width")
    measured=set(); terminal=False
    for ins in qc.data:
        name=ins.operation.name; qs=[qc.find_bit(q).index for q in ins.qubits]
        if getattr(ins.operation,"condition",None) is not None: raise RuntimeError("Classical feedback")
        if name=="measure":
            terminal=True
            if qs[0]<cfg.memory or qs[0] in measured: raise RuntimeError("Unexpected measurement")
            measured.add(qs[0])
        elif terminal or name not in ("ry","cx") or ins.clbits: raise RuntimeError("Nonunitary operation")
    if measured!=set(range(cfg.memory,cfg.width)): raise RuntimeError("Output measurement accounting")
    return {"logical_qubits":qc.num_qubits,"logical_gates":len(qc.data)-len(measured),"depth":qc.depth(),
            "gate_counts":dict(qc.count_ops()),"intermediate_measurements":0,"resets":0,
            "classically_conditioned_operations":0,"terminal_output_qubits":len(measured)}
def save(path,m):
    from pathlib import Path
    import os
    path=Path(path); tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**{n:p.detach().cpu().numpy() for n,p in m.named_parameters()})
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def restore(path,cfg,device="cpu"):
    m=DecisionModel(cfg).to(device)
    with np.load(path,allow_pickle=False) as z:
        m.load_state_dict({k:torch.from_numpy(z[k]).to(device) for k in z.files},strict=True)
    return m.eval()
