"""V8.9 quality-first hybrid internal MLP conversion.

Original pretrained decoder remains in inference. The candidate substitutes
a fixed fraction of selected MLP outputs with a quantum feature branch.
This is explicitly NOT a fully quantum or diffusion language model.
"""
import math
from contextlib import contextmanager
import torch
from torch import nn

VERSION="qcenn-v8.9.0"

class QuantumBranch(nn.Module):
    def __init__(self,width,qubits=6,rounds=2,kind="quantum"):
        super().__init__()
        if not 3<=qubits<=8 or not 1<=rounds<=4 or kind not in ("quantum","classical"):
            raise ValueError("Invalid branch")
        self.qubits,self.rounds,self.kind=qubits,rounds,kind
        self.down=nn.Linear(width,rounds*qubits)
        self.theta=nn.Parameter(torch.randn(rounds,qubits)*.1)
        self.up=nn.Linear(2*qubits,width)
        nn.init.normal_(self.up.weight,std=.01)
        nn.init.zeros_(self.up.bias)
        i=torch.arange(1<<qubits); b=((i[:,None]>>torch.arange(qubits))&1).float()
        self.register_buffer("z",1-2*b,persistent=False)
        self.register_buffer("features_z",torch.cat((1-2*b,(1-2*b)*(1-2*b.roll(-1,1))),1),persistent=False)
        self.register_buffer("flip",i^(1<<torch.arange(qubits)[:,None]),persistent=False)
        perm=i.clone()
        for j in reversed(range(qubits)): perm=perm^(((perm>>j)&1)<<((j+1)%qubits))
        self.register_buffer("perm",perm,persistent=False)
        self.engine="exact"; self.shots=1024; self.seed=890; self.calls=0; self.aer_threads=4
    def angles(self,x):
        return math.pi*torch.tanh(self.down(x.float()).reshape(-1,self.rounds,self.qubits))+self.theta
    def exact(self,a):
        if self.kind=="classical":
            z=a.new_zeros(len(a),self.qubits)
            for r in range(self.rounds):
                z=torch.tanh(z+a[:,r]); z=torch.tanh(z+z.roll(1,1))
            return torch.cat((z,z*z.roll(-1,1)),1)
        s=a.new_zeros(len(a),1<<self.qubits); s[:,0]=1
        for r in range(self.rounds):
            c,t=(a[:,r]/2).cos(),(a[:,r]/2).sin()
            for j in range(self.qubits):
                s=s*c[:,j,None]-s.index_select(1,self.flip[j])*self.z[:,j]*t[:,j,None]
            s=s.index_select(1,self.perm)
        return s.square()@self.features_z
    @torch.no_grad()
    def circuit(self,a,measure=False):
        from qiskit import QuantumCircuit
        if self.kind!="quantum": raise ValueError("No classical circuit")
        qc=QuantumCircuit(self.qubits)
        for row in a.detach().cpu().tolist():
            for j,v in enumerate(row): qc.ry(v,j)
            for j in range(self.qubits): qc.cx(j,(j+1)%self.qubits)
        if measure: qc.measure_all()
        return qc
    @torch.no_grad()
    def measured(self,a):
        from qiskit_aer import AerSimulator
        if self.kind!="quantum": raise ValueError("Aer only supports quantum branch")
        sim=AerSimulator(method="statevector",max_parallel_threads=self.aer_threads)
        result=[]
        for part in a.split(64):
            circuits=[self.circuit(row,True) for row in part]
            run=sim.run(circuits,shots=self.shots,seed_simulator=self.seed+self.calls).result()
            if not run.success: raise RuntimeError("Aer simulation failed")
            for j in range(len(part)):
                count=run.get_counts(j).int_outcomes()
                if sum(count.values())!=self.shots: raise RuntimeError("Shot accounting")
                p=a.new_zeros(1<<self.qubits)
                for k,v in count.items(): p[k]=v/self.shots
                result.append(p@self.features_z)
            self.calls+=len(part)
        return torch.stack(result)
    def forward(self,x):
        a=self.angles(x)
        z=self.measured(a) if self.engine=="aer" else self.exact(a)
        return self.up(z).reshape(x.shape).to(x.dtype)

class MixedMLP(nn.Module):
    def __init__(self,original,width,qubits,rounds,kind,alpha):
        super().__init__()
        if not 0<alpha<=1: raise ValueError("Nonzero conversion fraction required")
        self.original=original
        self.original.requires_grad_(False)
        self.branch=QuantumBranch(width,qubits,rounds,kind)
        self.alpha=float(alpha); self.mode="hybrid"; self.capture=False; self.capture_mask=None; self.fit=None; self.effect=None
    def forward(self,x):
        if self.mode=="hybrid" and self.alpha==1. and not self.capture:
            return self.branch(x)
        y=self.original(x)
        if self.mode=="base": return y
        if self.mode=="removed": return (1-self.alpha)*y
        z=self.branch(x)
        if self.capture:
            zy=z.float(); yy=y.detach().float()
            if self.capture_mask is not None:
                zy=zy[self.capture_mask]; yy=yy[self.capture_mask]
            self.fit=(zy-yy).square().mean()/(yy.square().mean()+1e-6)
            self.effect=(self.alpha*zy.detach()).square().mean().sqrt()/(yy.square().mean().sqrt()+1e-8)
        return (1-self.alpha)*y+self.alpha*z

def install(model,indices,qubits=6,rounds=2,kind="quantum",alpha=.1):
    layers=model.model.layers
    if not indices or len(set(indices))!=len(indices) or any(i<0 or i>=len(layers) for i in indices):
        raise ValueError("Invalid selected layers")
    model.requires_grad_(False)
    device=next(model.parameters()).device
    wrappers=[]
    for i in indices:
        layer=layers[i]
        if isinstance(layer.mlp,MixedMLP): raise ValueError("Already converted")
        layer.mlp=MixedMLP(layer.mlp,model.config.hidden_size,qubits,rounds,kind,alpha)
        layer.mlp.branch.to(device=device,dtype=torch.float32)
        wrappers.append(layer.mlp)
    return wrappers

@contextmanager
def mode(wrappers,value):
    before=[w.mode for w in wrappers]
    try:
        for w in wrappers: w.mode=value
        yield
    finally:
        for w,v in zip(wrappers,before): w.mode=v

def export(wrappers):
    return [w.branch.state_dict() for w in wrappers]

def restore(wrappers,states):
    if len(wrappers)!=len(states): raise ValueError("Branch count")
    for w,s in zip(wrappers,states,strict=True): w.branch.load_state_dict(s,strict=True)
