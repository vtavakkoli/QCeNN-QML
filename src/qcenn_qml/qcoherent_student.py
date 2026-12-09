"""V6.3.2: bounded-width unitary autoregressive latent-state student.

Classical differentiable branch contractions are used ONLY in training and
exact diagnostic scoring. The circuit uses the same angles, retains all
prefix, generated and latent qubits, and measures only the final outputs.
No host feedback, reset, classical head, or sequence lookup at inference.
"""
import math
from dataclasses import dataclass, asdict
import torch
from torch import nn

@dataclass(frozen=True)
class Config:
    bits: int = 6
    memory: int = 6
    steps: int = 2
    rounds: int = 2
    def __post_init__(self):
        if not (2 <= self.bits <= 6 and 2 <= self.memory <= 8 and
                2 <= self.steps <= 3 and 1 <= self.rounds <= 4 and self.width <= 32):
            raise ValueError("Invalid architecture or 32-qubit limit exceeded")
    @property
    def vocab(self): return 1 << self.bits
    @property
    def width(self): return (2+self.steps)*self.bits+self.memory
    @property
    def prefix_width(self): return 2*self.bits

def bit_values(codes,n):
    return ((codes.unsqueeze(-1) >> torch.arange(n,device=codes.device)) & 1)

class Student(nn.Module):
    def __init__(self,cfg=Config()):
        super().__init__()
        self.cfg=cfg
        k,h,s,d=cfg.bits,cfg.memory,cfg.steps,cfg.rounds
        def weight(*shape): return nn.Parameter(torch.randn(*shape)*.12)
        def bias(*shape): return nn.Parameter(torch.full(shape,math.pi/2)+torch.randn(*shape)*.12)
        self.enc_b=bias(d,h); self.enc_w=weight(d,h,2*k)
        self.rec_b=weight(d,h); self.rec_w=weight(d,h,k)
        self.head_b=bias(s,k); self.head_p=weight(s,k,2*k)
        self.head_prev=weight(s,k,k); self.head_intra=weight(s,k,k)
        self.head_h=weight(s,k,h)
        basis=torch.arange(1<<h)
        self.register_buffer("latent_bits",bit_values(basis,h).float(),persistent=False)
        self.register_buffer("code_bits",bit_values(torch.arange(1<<k),k).float(),persistent=False)
        self.register_buffer("basis",basis,persistent=False)

    def ry(self,state,angle,j):
        flip=self.basis^(1<<j)
        sign=2*self.latent_bits[:,j]-1
        return state*torch.cos(angle[:,None]/2)+state[:,flip]*sign*torch.sin(angle[:,None]/2)

    def mix(self,state,control,bias,weights):
        h=self.cfg.memory
        for d in range(self.cfg.rounds):
            angles=bias[d]+control@weights[d].T
            for j in range(h): state=self.ry(state,angles[:,j],j)
            # Ordered local ring. Each permutation is its own inverse.
            for j in range(h):
                flip=self.basis^(((self.basis>>j)&1)<<((j+1)%h))
                state=state[:,flip]
        return state

    def prefix(self,contexts):
        return bit_values(contexts,self.cfg.bits).reshape(len(contexts),-1).to(self.enc_b.dtype)

    def initial(self,prefix):
        state=torch.zeros(len(prefix),1<<self.cfg.memory,device=prefix.device,dtype=prefix.dtype)
        state[:,0]=1
        return self.mix(state,prefix,self.enc_b,self.enc_w)

    def conditional(self,state,prefix,previous,t):
        """Exact projected latent vectors for every possible next code.
        Each column is a branch of the SAME unmeasured circuit.
        """
        branch=state[:,None,:].expand(-1,self.cfg.vocab,-1)
        for j in range(self.cfg.bits):
            base=self.head_b[t,j]+prefix@self.head_p[t,j]
            if t: base=base+previous@self.head_prev[t,j]
            angle=base[:,None,None]+(self.latent_bits@self.head_h[t,j])[None,None,:]
            if j:
                angle=angle+(self.code_bits[:,:j]@self.head_intra[t,j,:j])[None,:,None]
            factors=torch.where(self.code_bits[None,:,j,None].bool(),
                                torch.sin(angle/2),torch.cos(angle/2))
            branch=branch*factors
        prob=branch.square().sum(-1)
        return prob,branch

    def advance(self,branch,prob,code):
        ix=torch.arange(len(code),device=code.device)
        state=branch[ix,code]/prob[ix,code].clamp_min(1e-20).sqrt()[:,None]
        prev=self.code_bits[code]
        return self.mix(state,prev,self.rec_b,self.rec_w),prev

    def forward(self,contexts,targets):
        """Teacher-forced exact token probabilities; NEVER a measured inference fallback."""
        p=self.prefix(contexts); state=self.initial(p)
        previous=torch.zeros(len(p),self.cfg.bits,device=p.device,dtype=p.dtype)
        result=[]
        for t in range(self.cfg.steps):
            prob,branch=self.conditional(state,p,previous,t)
            result.append(prob)
            if t+1<self.cfg.steps: state,previous=self.advance(branch,prob,targets[:,t])
        return torch.stack(result,dim=1)

    @torch.no_grad()
    def joint_two(self,context):
        if self.cfg.steps!=2: raise ValueError("Joint diagnostic restricted to two tokens")
        p=self.prefix(context.reshape(1,2))
        state=self.initial(p)
        q,b=self.conditional(state,p,torch.zeros(1,self.cfg.bits,device=p.device,dtype=p.dtype),0)
        code=torch.arange(self.cfg.vocab,device=p.device)
        states=b[0]/q[0].clamp_min(1e-20).sqrt()[:,None]
        prev=self.code_bits[code]
        states=self.mix(states,prev,self.rec_b,self.rec_w)
        r,_=self.conditional(states,p.expand(self.cfg.vocab,-1),prev,1)
        return q[0,:,None]*r

    def circuit(self,context,measure=True):
        from qiskit import QuantumCircuit
        c=self.cfg; k,h=c.bits,c.memory
        if len(context)!=2 or any(not 0<=int(x)<c.vocab for x in context):
            raise ValueError("Invalid context code")
        qc=QuantumCircuit(c.width,c.steps*k if measure else 0)
        prefix=list(range(2*k)); latent=list(range(2*k,2*k+h))
        out=[list(range(2*k+h+t*k,2*k+h+(t+1)*k)) for t in range(c.steps)]
        a={n:x.detach().cpu().double().numpy() for n,x in self.named_parameters()}
        for i,token in enumerate(context):
            for j in range(k):
                if int(token)>>j&1: qc.x(prefix[i*k+j])
        def cry(theta,control,target):
            # Aer MPS has no native CRY instruction. Exact decomposition:
            # control=0 -> identity; control=1 -> RY(theta).
            qc.ry(theta/2,target)
            qc.cx(control,target)
            qc.ry(-theta/2,target)
            qc.cx(control,target)
        def rotation(target,theta,controls,weights):
            qc.ry(float(theta),target)
            for x,w in zip(controls,weights,strict=True):
                cry(float(w),x,target)
        def mix(controls,bias,weights):
            for d in range(c.rounds):
                for j,q in enumerate(latent): rotation(q,bias[d,j],controls,weights[d,j])
                for j,q in enumerate(latent): qc.cx(q,latent[(j+1)%h])
        mix(prefix,a["enc_b"],a["enc_w"])
        for t in range(c.steps):
            for j,target in enumerate(out[t]):
                rotation(target,a["head_b"][t,j],prefix,a["head_p"][t,j])
                # All rotations have the same target/axis and commute.
                if t:
                    for q,w in zip(out[t-1],a["head_prev"][t,j],strict=True): cry(float(w),q,target)
                for q,w in zip(out[t][:j],a["head_intra"][t,j,:j],strict=True): cry(float(w),q,target)
                for q,w in zip(latent,a["head_h"][t,j],strict=True): cry(float(w),q,target)
            if t+1<c.steps: mix(out[t],a["rec_b"],a["rec_w"])
        if measure: qc.measure([q for row in out for q in row],list(range(c.steps*k)))
        return qc

def audit(qc,expected_outputs):
    terminal=False; measured=set(); allowed={"x","ry","cx"}
    for ins in qc.data:
        op=ins.operation
        if getattr(op,"condition",None) is not None: raise RuntimeError("Classical feedback")
        if op.name=="measure":
            terminal=True
            for q in ins.qubits:
                if q in measured: raise RuntimeError("Duplicate measurement")
                measured.add(q)
        elif terminal or ins.clbits or op.name not in allowed:
            raise RuntimeError("Intermediate or nonunitary instruction "+op.name)
    if qc.num_qubits>32 or len(measured)!=expected_outputs:
        raise RuntimeError("Circuit width/output contract")
    return {"logical_qubits":qc.num_qubits,"terminal_measured_qubits":len(measured),
            "intermediate_measurements":0,"intermediate_resets":0,
            "classically_conditioned_operations":0,"state_reencodings":0,
            "depth":qc.depth(),"logical_gates":len(qc.data)-len(measured),
            "gate_counts":dict(qc.count_ops()),
            "latent_workspace_clean_required":False}
