"""V8.2: quantum pointer-generator extension of the V8.1 block denoiser.

A coherent selector chooses a source position or the ordinary generative
branch. The source tokens are public circuit input constants, not classical
predictions. No token is selected on the host in the measured circuit.
"""
import math
import numpy as np
import torch
from torch import nn
from .quantum_diffusion_v810 import QuantumDenoiser,MASK,PAD

VERSION="qcenn-v8.2.0"

class QuantumPointerDenoiser(QuantumDenoiser):
    def __init__(self,embedding,*,pointer_bits=4,**kwargs):
        super().__init__(embedding,**kwargs)
        if pointer_bits not in (0,2,3,4,5): raise ValueError("Pointer width must be 0 or 2..5")
        if pointer_bits and self.bits+self.memory+pointer_bits+1>32: raise ValueError("32-qubit limit")
        self.pointer_bits=pointer_bits
        self.sources=(1<<pointer_bits)-1
        if not pointer_bits: return
        n=1<<(pointer_bits-1)
        # Uniform source prior with half of initial probability reserved
        # for the generative branch. Position offsets are learned, not rules.
        mass=torch.full((1<<pointer_bits,),.5/self.sources); mass[0]=.5
        initial=torch.zeros(pointer_bits,n)
        for j in range(pointer_bits):
            pair=mass.reshape(1<<j,2,-1).sum(-1)
            initial[j,:1<<j]=2*(pair[:,1]/pair.sum(-1)).sqrt().asin()
        self.pointer_bias=nn.Parameter(initial)
        self.pointer_position=nn.Parameter(torch.zeros(self.block,pointer_bits,n))
        self.pointer_head=nn.Parameter(torch.randn(pointer_bits,n,self.memory)*.05)

    @property
    def qubits(self):
        return self.bits+self.memory+(self.pointer_bits+1 if self.pointer_bits else 0)

    def source_ids(self,ids):
        """Fixed most-recent history positions; pad duplicates last valid token.

        No lexical retrieval, ranking, answer matching or target-dependent
        candidate selection. Prompt includes prior completed answer blocks.
        """
        p=ids[:,:self.context]
        if bool((p[:,-1]<0).any()): raise ValueError("Expected right-aligned nonempty history")
        p=p[:,-self.sources:].flip(1)
        if p.shape[1]<self.sources:
            p=torch.nn.functional.pad(p,(0,self.sources-p.shape[1]),value=PAD)
        return torch.where(p>=0,p,ids[:,self.context-1,None])

    def encode(self,ids,target):
        s=super().encode(ids,target)
        if not self.pointer_bits: return s
        return s,self.source_ids(ids),target

    def pointer_angle(self,j,target):
        n=1<<j
        return self.pointer_bias[j,:n]+self.pointer_position[target,j,:n]

    def routes(self,state):
        """Unnormalized quantum memory for each orthogonal selector outcome."""
        s,source,target=state; s=s[:,None,:]
        for j in range(self.pointer_bits):
            n=1<<j
            theta=(self.pointer_angle(j,target)[...,None]+self.pointer_head[j,:n]@self.basis_bits.T)/2
            s=torch.stack((s*theta.cos(),s*theta.sin()),2).reshape(len(s),2*n,-1)
        return s

    def logprob(self,state,targets):
        if not self.pointer_bits: return super().logprob(state,targets)
        if targets.ndim!=1 or len(targets)!=len(state[0]) or bool(((targets<0)|(targets>=self.vocab)).any()):
            raise ValueError("Target shape or vocabulary")
        routes=self.routes(state)
        generated=super().logprob(routes[:,0],targets)
        copied=(routes[:,1:].square().sum(-1)*(state[1]==targets[:,None])).sum(1)
        # Distinct unobserved pointer outcomes remain orthogonal. Their
        # probabilities, not amplitudes, add for repeated vocabulary IDs.
        return torch.logaddexp(generated,copied.clamp_min(1e-30).log())

    def forward(self,ids,target,gold):
        return self.logprob(self.encode(ids,target),gold)

    def expand_state(self,state,n):
        if not self.pointer_bits: return state.expand(n,-1)
        return tuple(v.expand((n,)+v.shape[1:]) for v in state)

    @torch.no_grad()
    def sample(self,state,generator):
        if not self.pointer_bits: return super().sample(state,generator)
        routes=self.routes(state)
        probs=routes.square().sum(-1)
        choice=torch.multinomial(probs,1,generator=generator)[:,0]
        gen=routes[:,0]/probs[:,0,None].clamp_min(1e-30).sqrt()
        blank=torch.zeros_like(gen); blank[:,0]=1.
        gen=torch.where((probs[:,0]>1e-30)[:,None],gen,blank)
        token,_=super().sample(gen,generator)
        copied=state[1].gather(1,(choice-1).clamp_min(0)[:,None])[:,0]
        token=torch.where(choice==0,token,copied)
        return token,self.logprob(state,token)

    @torch.no_grad()
    def beam(self,state,width=16):
        if not self.pointer_bits: return super().beam(state,width)
        routes=self.routes(state); n=len(routes)
        gen,_=super().beam(routes[:,0],width)
        # Approximate generator mode plus ALL source IDs; exact mixture
        # scores over this candidate set, including duplicated copy mass.
        candidates=torch.cat((gen[:,None],state[1]),1)
        k=candidates.shape[1]
        repeated=routes[:,0,None,:].expand(-1,k,-1).reshape(n*k,-1)
        gp=super().logprob(repeated,candidates.reshape(-1)).reshape(n,k)
        cp=(routes[:,None,1:].square().sum(-1)*(candidates[:,:,None]==state[1][:,None,:])).sum(-1)
        lp=torch.logaddexp(gp,cp.clamp_min(1e-30).log())
        best=lp.argmax(1,keepdim=True)
        return candidates.gather(1,best)[:,0],lp.gather(1,best)[:,0]

    @torch.no_grad()
    def circuit(self,ids,target,measure=True):
        if not self.pointer_bits: return super().circuit(ids,target,measure)
        from qiskit import QuantumCircuit
        base=super().circuit(ids,target,measure=False)
        m,k,p=self.memory,self.bits,self.pointer_bits
        qc=QuantumCircuit(self.qubits,k if measure else 0)
        selector=list(range(m+k,m+k+p)); flag=m+k+p
        source=self.source_ids(ids)[0].tolist()
        # Copy the exact V8.1 memory encoding, then coherently branch.
        boundary=next(i for i,ins in enumerate(base.data) if any(base.find_bit(q).index>=m for q in ins.qubits))
        def wires(ins): return [base.find_bit(q).index for q in ins.qubits]
        for ins in base.data[:boundary]: qc.append(ins.operation,wires(ins))
        def ucry(table,ctrl,out):
            v=np.asarray(table,dtype=np.float64).copy().reshape(-1); n=len(v)
            if n!=1<<len(ctrl): raise ValueError("Rotation table")
            if n==1: qc.ry(float(v[0]),out); return
            size=1
            while size<n:
                blocks=v.reshape(-1,2*size); lo=blocks[:,:size].copy(); hi=blocks[:,size:].copy()
                blocks[:,:size]=lo+hi; blocks[:,size:]=lo-hi; size*=2
            v/=n
            for i in range(n):
                g=i^(i>>1); qc.ry(float(v[g]),out)
                nxt=((i+1)%n)^(((i+1)%n)>>1)
                qc.cx(ctrl[(g^nxt).bit_length()-1],out)
        for j,out in enumerate(selector):
            n=1<<j; ctrl=list(reversed(selector[:j]))
            ucry(self.pointer_angle(j,target)[0].cpu().numpy(),ctrl,out)
            w=self.pointer_head[j,:n].cpu().numpy()
            for u in range(m): ucry(np.concatenate((np.zeros(n),w[:,u])),ctrl+[u],out)
        def equality(code):
            zeros=[q for j,q in enumerate(selector) if not ((code>>(p-1-j))&1)]
            for q in zeros: qc.x(q)
            qc.mcx(selector,flag)
            for q in zeros: qc.x(q)
        equality(0)
        # Every generation gate is conditional on the zero selector.
        # The selector and flag are never measured or used on the host.
        for ins in base.data[boundary:]:
            w=wires(ins); op=ins.operation
            if op.name=="ry": qc.cry(float(op.params[0]),flag,w[0])
            elif op.name=="cx": qc.ccx(flag,*w)
            else: raise RuntimeError("Unexpected base gate "+op.name)
        equality(0)
        # Reversible load of a fixed input token for each nonzero route.
        for code,token in enumerate(source,1):
            equality(code)
            for j in range(k):
                if (token>>(k-1-j))&1: qc.cx(flag,m+j)
            equality(code)
        if measure: qc.measure(list(range(m,m+k)),list(reversed(range(k))))
        return qc
