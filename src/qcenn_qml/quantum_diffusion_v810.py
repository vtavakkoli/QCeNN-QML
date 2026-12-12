"""V8.1 block-masked quantum language denoiser.

Token-local classical input embedding only. Every contextual operation and
vocabulary readout has an explicit quantum circuit. The exact PyTorch
contraction is a classical simulator, not a second neural prediction path.
"""
import math
import numpy as np
import torch
from torch import nn

VERSION="qcenn-v8.1.0"
MASK=-1
PAD=-2

class QuantumDenoiser(nn.Module):
    def __init__(self,embedding,context=64,block=8,memory=6,layers=4,controls=3,passes=1,entangle=True,recent=8):
        super().__init__()
        vocab,width=embedding.shape
        self.bits=(vocab-1).bit_length()
        if vocab!=3<<(self.bits-2) or not 2<=self.bits<=16 or not 3<=memory<=8 or self.bits+memory>24:
            raise ValueError("Expected 3*2**k vocabulary and <=24 logical qubits")
        if not 1<=controls<=min(4,self.bits-1) or not 1<=block<=32 or not 1<=context<=512 or not 1<=layers<=16 or passes not in (1,2) or not 1<=recent<=16:
            raise ValueError("Invalid circuit dimensions")
        self.vocab,self.context,self.block,self.memory,self.layers,self.controls,self.passes,self.entangle=vocab,context,block,memory,layers,controls,passes,entangle
        self.recent=recent; self.banks=2*(recent+1)
        self.length=context+block
        self.padded=math.ceil(self.length/memory)*memory
        self.register_buffer("embedding",embedding.detach().float())
        # Relative-distance and prompt/answer-specific token-local maps.
        self.encoder=nn.Parameter(torch.randn(self.banks,width,2*memory)*.35)
        self.mask_angles=nn.Parameter(torch.randn(2,memory)*.3)
        self.relative=nn.Parameter(torch.randn(2*self.padded+1,2)*.08)
        self.target_angles=nn.Parameter(torch.randn(block,2,memory)*.12)
        self.time_angles=nn.Parameter(torch.randn(block+1,2,memory)*.12)
        self.chunk_angles=nn.Parameter(torch.randn(passes,self.padded//memory,2,memory)*.12)
        self.core=nn.Parameter(torch.randn(layers,2,memory)*.2)
        self.interaction=nn.Parameter(torch.randn(layers,2,memory)*.12)
        n=1<<controls
        self.bias=nn.Parameter(torch.full((self.bits,n),math.pi/2))
        self.head=nn.Parameter(torch.randn(self.bits,n,2*memory)*.10)
        self.update=nn.Parameter(torch.randn(self.bits,2,memory)*.12)
        i=torch.arange(1<<memory); b=((i[:,None]>>torch.arange(memory))&1).float()
        self.register_buffer("basis_bits",b,persistent=False)
        self.register_buffer("features",torch.cat((b,b*b.roll(-1,1)),1),persistent=False)
        self.register_buffer("sign",(2*b-1).T,persistent=False)
        self.register_buffer("flip",torch.stack([i^(1<<j) for j in range(memory)]),persistent=False)
        perm=i.clone()
        for j in reversed(range(memory)): perm=perm^(((perm>>j)&1)<<((j+1)%memory))
        self.register_buffer("perm",perm,persistent=False)
        self.register_buffer("inverse",torch.argsort(perm),persistent=False)
        self.register_buffer("lookup",None,persistent=False)

    @property
    def qubits(self): return self.bits+self.memory

    @torch.no_grad()
    def bind(self):
        self.eval()
        self.lookup=torch.stack([self.embedding@w for w in self.encoder])
        return self

    def train(self,mode=True):
        if mode: self.lookup=None
        return super().train(mode)

    def inputs(self,ids,target):
        """Classical token-local gate encoding; no context-dependent projection."""
        if ids.ndim!=2 or ids.shape[1]!=self.length or target.shape!=(len(ids),):
            raise ValueError("Expected fixed prompt+answer block and one target per row")
        if not torch.jit.is_tracing():
            if bool(((ids<PAD)|(ids>=self.vocab)).any()) or bool(((target<0)|(target>=self.block)).any()):
                raise ValueError("Invalid token or target")
            if bool((ids[:,self.context:].gather(1,target[:,None])!=MASK).any()):
                raise ValueError("Target must be masked")
        safe=ids.clamp_min(0)
        positions=torch.arange(self.length,device=ids.device)
        offset=positions[None]-(self.context+target[:,None])
        bank=offset.abs().clamp_max(self.recent)+(positions>=self.context).long()[None]*(self.recent+1)
        if self.lookup is None:
            e=self.embedding[safe]
            # One batched GEMM for static token-local projections; select
            # only the bank for each token position. No contextual mixing.
            weight=self.encoder.permute(1,0,2).reshape(e.shape[-1],-1)
            rows=(e@weight).reshape(len(ids),self.length,self.banks,2*self.memory)
            rows=rows.gather(2,bank[...,None,None].expand(-1,-1,1,2*self.memory)).squeeze(2)
        else:
            rows=self.lookup[bank,safe]
        wire=positions%self.memory
        ix=torch.stack((wire,wire+self.memory),-1)
        angles=rows.gather(-1,ix[None].expand(len(ids),-1,-1))
        mask=self.mask_angles[:,wire].T
        angles=torch.where((ids==MASK)[...,None],mask[None],angles)
        rel=offset+self.padded
        angles=angles+self.relative[rel]
        angles=angles.masked_fill((ids==PAD)[...,None],0.)
        if self.padded>self.length:
            angles=torch.nn.functional.pad(angles,(0,0,0,self.padded-self.length))
        # Count of masked answer slots is classical diffusion metadata, not
        # a learned context representation. Includes masked padding after EOS.
        timestep=(ids[:,self.context:]==MASK).sum(1)
        initial=self.target_angles[target]+self.time_angles[timestep]
        return angles.reshape(len(ids),-1,self.memory,2).transpose(-1,-2),initial

    def ry(self,s,a):
        c=(a/2).cos(); t=(a/2).sin()
        for j in range(self.memory):
            s=s*c[...,j,None]+s.index_select(-1,self.flip[j])*self.sign[j]*t[...,j,None]
        return s

    def interactions(self,s,angles):
        # Trainable controlled RY on short- and long-range memory edges.
        # The ring-off ablation uses the same parameter count and gates
        # without the memory control; output readout remains conditional.
        c=(angles/2).cos(); t=(angles/2).sin()
        for r,stride in enumerate((1,self.memory//2)):
            for u in range(self.memory):
                j=(u+stride)%self.memory
                active=self.basis_bits[:,u]
                if self.entangle:
                    cos=1+active*(c[r,u]-1); sin=active*t[r,u]
                else: cos=c[r,u]; sin=t[r,u]
                s=s*cos+s.index_select(-1,self.flip[j])*self.sign[j]*sin
        return s

    def ring(self,s,reverse=False):
        if not self.entangle: return s
        return s[...,self.inverse if reverse else self.perm]

    def encode(self,ids,target):
        angles,initial=self.inputs(ids,target)
        s=angles.new_zeros(len(ids),1<<self.memory); s[:,0]=1
        s=self.ring(self.ry(s,initial[:,0])); s=self.ry(s,initial[:,1])
        for p in range(self.passes):
            indices=range(angles.shape[1]) if p==0 else reversed(range(angles.shape[1]))
            for k in indices:
                z=angles[:,k]+self.chunk_angles[p,k]
                s=self.ring(self.ry(s,z[:,0]),reverse=bool(p))
                s=self.ring(self.ry(s,z[:,1]),reverse=not bool(p))
        for i,layer in enumerate(self.core):
            s=self.ring(self.ry(s,layer[0])); s=self.interactions(s,self.interaction[i]); s=self.ring(self.ry(s,layer[1]),reverse=True)
        return s

    def bit_angle(self,j,prefix):
        ix=prefix&((1<<self.controls)-1)
        a=self.bias[j,ix,None]+self.head[j,ix]@self.features.T
        # The vocabulary is exactly 3/4 of 2**bits. Forbid prefix 11.
        if j==1: a=torch.where((prefix==1)[...,None],torch.zeros_like(a),a)
        return a

    def branch(self,s,j,prefix,bit):
        theta=self.bit_angle(j,prefix)/2
        child=s*torch.where(bit[...,None].bool(),theta.sin(),theta.cos())
        if j==self.bits-1: return child
        return self.ring(self.ry(child,self.update[j,bit]),reverse=bool(j%2))

    def logprob(self,s,targets):
        if targets.ndim!=1 or len(targets)!=len(s) or bool(((targets<0)|(targets>=self.vocab)).any()):
            raise ValueError("Target shape or vocabulary")
        prefix=torch.zeros_like(targets)
        for j in range(self.bits):
            bit=(targets>>(self.bits-j-1))&1
            s=self.branch(s,j,prefix,bit)
            prefix=prefix*2+bit
        return s.square().sum(-1).clamp_min(1e-30).log()

    def forward(self,ids,target,gold):
        return self.logprob(self.encode(ids,target),gold)

    @torch.no_grad()
    def sample(self,state,generator):
        prefix=torch.zeros(len(state),dtype=torch.long,device=state.device)
        lp=state.new_zeros(len(state))
        for j in range(self.bits):
            a=self.bit_angle(j,prefix)/2
            zero=state*a.cos(); one=state*a.sin()
            p0=zero.square().sum(-1); p1=one.square().sum(-1)
            bit=(torch.rand(len(state),generator=generator,device=state.device)<p1/(p0+p1).clamp_min(1e-30)).long()
            p=torch.where(bit.bool(),p1,p0)
            lp+=p.clamp_min(1e-30).log()
            state=torch.where(bit[:,None].bool(),one,zero)/p.clamp_min(1e-30).sqrt()[:,None]
            if j<self.bits-1: state=self.ring(self.ry(state,self.update[j,bit]),reverse=bool(j%2))
            prefix=prefix*2+bit
        if bool((prefix>=self.vocab).any()): raise RuntimeError("Invalid measured token")
        return prefix,lp

    @torch.no_grad()
    def beam(self,state,width=16):
        """Approximate joint mode, explicitly a classical diagnostic."""
        if not 1<=width<=256: raise ValueError("Beam width")
        n=len(state); state=state[:,None]; prefix=torch.zeros(n,1,dtype=torch.long,device=state.device)
        for j in range(self.bits):
            b=state.shape[1]
            parents=state[:,:,None,:].expand(-1,-1,2,-1).reshape(n,2*b,-1)
            codes=prefix[:,:,None].expand(-1,-1,2).reshape(n,2*b)
            bit=torch.arange(2,device=state.device).repeat(b)[None].expand(n,-1)
            child=self.branch(parents,j,codes,bit)
            codes=codes*2+bit; mass=child.square().sum(-1)
            mass=mass.masked_fill(codes>=((self.vocab-1)>>(self.bits-j-1))+1,-1.)
            keep=mass.topk(min(width,2*b),dim=1).indices
            prefix=codes.gather(1,keep); state=child.gather(1,keep[...,None].expand(-1,-1,child.shape[-1]))
        probs=state.square().sum(-1)
        best=probs.argmax(1,keepdim=True)
        token=prefix.gather(1,best)[:,0]
        if bool((token>=self.vocab).any()): raise RuntimeError("Invalid beam token")
        return token,probs.gather(1,best)[:,0].clamp_min(1e-30).log()

    @torch.no_grad()
    def circuit(self,ids,target,measure=True):
        """Entire coherent single-position denoising circuit. Terminal readout."""
        from qiskit import QuantumCircuit
        m,k=self.memory,self.bits
        if len(ids)!=1: raise ValueError("One denoising input per circuit")
        qc=QuantumCircuit(m+k,k if measure else 0)
        angles,initial=self.inputs(ids,target)
        def ry(a):
            for j,v in enumerate(a): qc.ry(float(v),j)
        def ring(reverse=False):
            if self.entangle:
                for j in (reversed(range(m)) if reverse else range(m)): qc.cx(j,(j+1)%m)
        def ucry(table,ctrl,out):
            v=np.asarray(table,dtype=np.float64).copy().reshape(-1); n=len(v)
            if n!=1<<len(ctrl): raise ValueError("Control table")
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
        initial=initial[0].cpu().numpy(); ry(initial[0]); ring(); ry(initial[1])
        angles=angles[0].cpu().numpy(); chunk=self.chunk_angles.cpu().numpy()
        for p in range(self.passes):
            indices=range(len(angles)) if p==0 else reversed(range(len(angles)))
            for i in indices:
                z=angles[i]+chunk[p,i]; ry(z[0]); ring(bool(p)); ry(z[1]); ring(not bool(p))
        for i,layer in enumerate(self.core.cpu().numpy()):
            ry(layer[0]); ring()
            for r,stride in enumerate((1,m//2)):
                for u,v in enumerate(self.interaction[i,r].cpu().numpy()):
                    j=(u+stride)%m
                    if self.entangle: ucry([0.,float(v)],[u],j)
                    else: qc.ry(float(v),j)
            ry(layer[1]); ring(True)
        bias=self.bias.cpu().numpy(); head=self.head.cpu().numpy(); update=self.update.cpu().numpy()
        for j in range(k):
            out=m+j; d=min(j,self.controls); n=1<<d; ctrl=list(range(m+j-1,m+j-d-1,-1))
            b=bias[j,:n].copy(); w=head[j,:n].copy()
            if j==1: b[1]=0.; w[1]=0.
            ucry(b,ctrl,out)
            for u in range(m):
                ucry(np.concatenate((np.zeros(n),w[:,u])),ctrl+[u],out)
                ucry(np.concatenate((np.zeros(3*n),w[:,m+u])),ctrl+[u,(u+1)%m],out)
            if j<k-1:
                for u in range(m): ucry(update[j,:,u],[out],u)
                ring(bool(j%2))
        if measure: qc.measure(list(range(m,m+k)),list(reversed(range(k))))
        return qc
