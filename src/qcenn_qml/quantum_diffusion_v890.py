"""V8.9 quantum-first: 32-wire conditional masked language model.

Four coherent cells, all sixteen hidden wires participate in the
readout, and successive native-ID nibbles are coherently conditional on
earlier output bits. Torch contracts exactly the same circuit marginal.
No classical neural contextual model or classical learned output head.
"""
import math
import torch
from torch import nn
from .quantum_diffusion_v810 import MASK,PAD

VERSION="qcenn-v8.9.0-quantum-first"
REGISTERS={name:[8*i+j for i in range(4) for j in indices] for name,indices in
    [("memory",(0,1)),("context",(2,)),("diffusion",(3,)),("output",range(4,8))]}
LINKS=((0,1),(2,3),(1,2))
VOCAB=49152

class QuantumFirst89(nn.Module):
    memory=8
    qubits=32
    read_wires=tuple(sorted(REGISTERS["memory"]+REGISTERS["context"]+REGISTERS["diffusion"]))
    def __init__(self,embedding,*,context=192,block=8,chunk=16,passes=1,linked=True,entangle=True):
        super().__init__()
        self.vocab,width=embedding.shape
        self.bits=(self.vocab-1).bit_length()
        if self.vocab!=3<<(self.bits-2) or self.bits!=16 or not 1<=context<=512 or not 1<=block<=32 or not 4<=chunk<=64 or passes not in (1,2):
            raise ValueError("Requires native 49152 vocabulary and valid context/block/chunks")
        self.context,self.block,self.chunk,self.passes,self.linked,self.entangle=context,block,chunk,passes,linked,entangle
        self.length=context+block; self.chunks=math.ceil(self.length/chunk); self.padded=self.chunks*chunk
        self.register_buffer("embedding",embedding.detach().float())
        self.projection=nn.Parameter(torch.randn(2,width,16)*.12)
        self.slot=nn.Parameter(torch.ones(chunk,16)+torch.randn(chunk,16)*.15)
        self.pos=nn.Parameter(torch.randn(self.padded,16)*.03)
        self.mask_angle=nn.Parameter(torch.randn(16)*.25)
        self.initial=nn.Parameter(torch.randn(block,4,2)*.3)
        self.noise=nn.Parameter(torch.randn(block+1,4,2)*.2)
        self.chunk_bias=nn.Parameter(torch.randn(passes,self.chunks,4,4)*.1)
        self.recurrent=nn.Parameter(torch.randn(passes,4,4)*.15)
        self.context_gate=nn.Parameter(torch.randn(block,4,4)*.7+math.pi/2)
        self.context_noise=nn.Parameter(torch.randn(block+1,4,4)*.15)
        self.context_gain=nn.Parameter(torch.randn(block,4,4)*.35)
        self.diffusion_gain=nn.Parameter(torch.randn(block,4,2)*.35)
        self.diffusion_gate=nn.Parameter(torch.randn(block,4,2)*.7+math.pi/2)
        self.diffusion_noise=nn.Parameter(torch.randn(block+1,4,2)*.15)
        # Factorized controlled rotations: previous-nibble tree and
        # local four-wire route add RY angles on the same target wire.
        # This is exact and avoids an exponential joint control table.
        self.tree=nn.Parameter(torch.randn(4,16 if linked else 1,15)*.12)
        self.route_tree=nn.Parameter(torch.randn(4,16,15)*.10)
        self.slot_tree=nn.Parameter(torch.zeros(block,4,15))
        self.time_tree=nn.Parameter(torch.zeros(block+1,4,15))
        self.register_buffer("lookup",None,persistent=False)
        z=torch.arange(16)
        raw=(z[:,None]>>torch.arange(4))&1
        routes=raw.clone()
        if entangle:
            for u,v in LINKS: routes[:,v]^=routes[:,u]
        self.register_buffer("raw_routes",raw,persistent=False)
        self.register_buffer("routes",routes,persistent=False)
        self.register_buffer("local_index",(routes[:,:,None]*8+torch.arange(8)).permute(1,0,2).reshape(4,128),persistent=False)
        legal=torch.ones(4,15); legal[0,2]=0
        self.register_buffer("legal",legal,persistent=False)

    def train(self,mode=True):
        if mode: self.lookup=None
        return super().train(mode)

    @torch.no_grad()
    def bind(self):
        self.eval()
        self.lookup=self.embedding @ self.projection
        return self

    @torch.no_grad()
    def initialize_prior(self,targets,alpha=1.):
        """Train-only smoothed native ID transition prior as static RY gates."""
        y=targets[targets>=0].long().cpu()
        if not len(y) or bool((y>=self.vocab).any()): raise ValueError("Invalid training targets")
        counts=torch.bincount(y,minlength=self.vocab).double()
        # Smooth each full token, then derive conditional tree node odds.
        counts=(counts+alpha).reshape(12,16,16,16)
        for g in range(4):
            if g==0:
                row=torch.nn.functional.pad(counts.sum((1,2,3)),(0,4))[None].expand(self.tree.shape[1],-1)
            else:
                axes=tuple(i for i in range(4) if i not in (g-1,g))
                row=counts.sum(axes)
                if g==1: row=torch.cat((row, row.sum(0,keepdim=True).expand(4,-1)),0)
                if not self.linked: row=row.sum(0,keepdim=True)
            parts=[]
            for j in range(4):
                pair=row.reshape(len(row),1<<j,2,-1).sum(-1)
                parts.append((pair[...,1].clamp_min(1e-8)/pair[...,0].clamp_min(1e-8)).log())
            logits=torch.cat(parts,-1).clamp(-12,12).to(self.tree)
            self.tree[g].add_(logits)
        return self

    def angles(self,ids,target):
        if ids.ndim!=2 or ids.shape[1]!=self.length or target.shape!=(len(ids),): raise ValueError("Invalid input shape")
        if bool(((ids<PAD)|(ids>=self.vocab)).any()) or bool(((target<0)|(target>=self.block)).any()): raise ValueError("Invalid token/position")
        if bool((ids[:,self.context:].gather(1,target[:,None])!=MASK).any()): raise ValueError("Target not masked")
        safe=ids.clamp_min(0)
        if self.lookup is None:
            e=self.embedding[safe]
            v=torch.cat((e[:,:self.context]@self.projection[0],e[:,self.context:]@self.projection[1]),1)
        else:
            v=torch.cat((self.lookup[0,safe[:,:self.context]],self.lookup[1,safe[:,self.context:]]),1)
        v=torch.where((ids==MASK)[...,None],self.mask_angle,v)
        pos=torch.arange(self.length,device=ids.device)
        v=(v*self.slot[pos%self.chunk]+self.pos[:self.length]).masked_fill((ids==PAD)[...,None],0)
        v=torch.nn.functional.pad(v,(0,0,0,self.padded-self.length))
        upload=v.reshape(len(ids),self.chunks,self.chunk,4,4).sum(2)/math.sqrt(self.chunk)
        noise=(ids[:,self.context:]==MASK).sum(1)
        init=self.initial[target]+self.noise[noise]
        # Additional token-local data encoding into the controlled context
        # and diffusion rotations; no classical route or token prediction.
        recent=v[:,max(0,self.context-16):self.length].sum(1).reshape(len(ids),4,4)/math.sqrt(min(self.context,16)+self.block)
        c=self.context_gate[target]+self.context_noise[noise]+recent*self.context_gain[target]
        d=self.diffusion_gate[target]+self.diffusion_noise[noise]+recent[...,:2]*self.diffusion_gain[target]
        shift=self.slot_tree[target]+self.time_tree[noise]
        return upload,init,c,d,shift

    def rotate(self,s,theta):
        c,t=(theta/2).cos(),(theta/2).sin()
        a,b,d,e=s.unbind(-1)
        ca,sa=c[...,0],t[...,0]
        s=torch.stack((ca*a-sa*b,sa*a+ca*b,ca*d-sa*e,sa*d+ca*e),-1)
        a,b,d,e=s.unbind(-1); cb,sb=c[...,1],t[...,1]
        return torch.stack((cb*a-sb*d,cb*b-sb*e,sb*a+cb*d,sb*b+cb*e),-1)

    def cx(self,s):
        return s[..., [0,3,2,1]] if self.entangle else s

    def encode(self,ids,target):
        upload,init,c,d,shift=self.angles(ids,target)
        state=upload.new_zeros(len(ids),4,4); state[...,0]=1.
        state=self.cx(self.rotate(state,init))
        for p in range(self.passes):
            indices=range(self.chunks) if p==0 else reversed(range(self.chunks))
            for k in indices:
                u=upload[:,k]+self.chunk_bias[p,k]+self.recurrent[p]
                state=self.cx(self.rotate(state,u[...,:2]))
                state=self.cx(self.rotate(state,u[...,2:]))
        # Local hidden outcomes are orthogonal: retain their joint
        # probabilities, including both recurrent memory bits.
        mp=state.square()
        cp=(c/2).sin().square()
        cp=torch.stack((mp*(1-cp),mp*cp),-2) # B, cell, context, memory
        dp=(d/2).sin().square()
        joint=torch.stack((cp*(1-dp[...,None]),cp*dp[...,None]),2)
        joint=joint.reshape(len(ids),4,2,8) # before link diffusion, local ctx+mem
        diff=joint.sum(-1)
        cond=joint/diff[...,None].clamp_min(1e-30)
        mass=diff[:,0,self.raw_routes[:,0]]
        for j in range(1,4): mass=mass*diff[:,j,self.raw_routes[:,j]]
        return torch.cat((mass,cond.flatten(1),shift.flatten(1)),1)

    def components(self,encoded):
        return encoded[:,:16],encoded[:,16:80].reshape(len(encoded),4,2,8),encoded[:,80:].reshape(len(encoded),4,15)

    def bank(self,g,previous,shift):
        """B x prefix candidates x 16 local hidden routes x 16 outcomes."""
        index=previous if self.linked and g else torch.zeros_like(previous)
        base=2*torch.atan(torch.exp(self.tree[g,index].clamp(-14,14)/2))
        theta=(base[...,None,:]+self.route_tree[g]+shift[:,None,g,None,:])*self.legal[g]
        p=(theta/2).sin().square()
        mass=p.new_ones(*p.shape[:-1],1)
        for j in range(4):
            q=p[...,2**j-1:2**(j+1)-1]
            mass=torch.stack((mass*(1-q),mass*q),-1).flatten(-2)
        return mass

    def factors(self,g,previous,cond,shift):
        # For each of 16 global pre-link diffusion patterns, sum the
        # eight local (memory, context) possibilities. Cross-cell links
        # only permute diffusion bits, so this is exact variable elimination.
        b,k=previous.shape
        bank=self.bank(g,previous,shift)
        bank=bank.index_select(-2,self.local_index[g]).reshape(b,k,16,8,16)
        weights=cond[:,g,self.raw_routes[:,g],:]
        return (bank*weights[:,None,:,:,None]).sum(-2)

    def many(self,encoded,gold):
        if gold.ndim!=2 or len(gold)!=len(encoded) or bool(((gold<0)|(gold>=self.vocab)).any()): raise ValueError("Invalid target matrix")
        mass,cond,shift=self.components(encoded)
        results=[]
        for ys in gold.split(16,1):
            b,k=ys.shape
            path=mass[:,None,:].expand(-1,k,-1)
            prev=torch.zeros_like(ys)
            for g in range(4):
                nib=(ys>>(12-4*g))&15
                bank=self.factors(g,prev,cond,shift)
                values=bank.gather(-1,nib[...,None,None].expand(-1,-1,16,1)).squeeze(-1)
                path=path*values
                prev=nib
            results.append(path.sum(-1).clamp_min(1e-30).log())
        return torch.cat(results,1)

    def logprob(self,encoded,gold):
        return self.many(encoded,gold[:,None])[:,0]

    def forward(self,ids,target,gold,kd_ids=None,kd_target=None,kd_gold=None,seq_ids=None,seq_target=None,seq_gold=None):
        hard=self.logprob(self.encode(ids,target),gold)
        if kd_ids is None and seq_ids is None: return hard
        soft=self.many(self.encode(kd_ids,kd_target),kd_gold) if kd_ids is not None else hard[:0]
        seq=self.logprob(self.encode(seq_ids,seq_target),seq_gold) if seq_ids is not None else hard[:0]
        return hard,soft,seq

    @torch.no_grad()
    def sample(self,encoded,generator):
        mass,cond,shift=self.components(encoded); prefix=torch.zeros(len(mass),1,dtype=torch.long,device=mass.device)
        path=mass[:,None,:]
        for g in range(4):
            bank=self.factors(g,prefix&15,cond,shift)
            joint=path[...,None]*bank
            probs=joint.sum(-2)[:,0]
            y=torch.multinomial(probs,1,generator=generator)
            path=joint.gather(-1,y[:,None,None].expand(-1,1,16,1)).squeeze(-1)
            path=path/path.sum(-1,keepdim=True).clamp_min(1e-30)
            prefix=prefix*16+y
        token=prefix[:,0]
        return token,self.logprob(encoded,token)

    @torch.no_grad()
    def beam(self,encoded,width=16):
        if not 1<=width<=128: raise ValueError("Beam width")
        mass,cond,shift=self.components(encoded); n=len(mass)
        prefix=torch.zeros(n,1,dtype=torch.long,device=mass.device); path=mass[:,None,:]
        for g in range(4):
            bank=self.factors(g,prefix&15,cond,shift)
            joint=path[...,None]*bank
            score=joint.sum(-2).flatten(1)
            # Only legal 12 first nibbles; zero branches never reappear.
            if g==0: score[:,12:]=-1
            keep=score.topk(min(width,12 if g==0 else score.shape[1]),1).indices
            parent=keep//16; nib=keep%16
            joint=joint.permute(0,1,3,2).reshape(n,-1,16)
            path=joint.gather(1,keep[...,None].expand(-1,-1,16))
            prefix=prefix.gather(1,parent)*16+nib
        best=path.sum(-1).argmax(1,keepdim=True)
        token=prefix.gather(1,best)[:,0]
        return token,self.logprob(encoded,token)

    @torch.no_grad()
    def full(self,encoded):
        """Exact 49,152-way marginal; retain only sixteen diffusion paths."""
        if len(encoded)!=1: raise ValueError("One query for exhaustive verification")
        mass,cond,shift=self.components(encoded)
        p0=self.factors(0,torch.zeros(1,1,dtype=torch.long,device=mass.device),cond,shift)[0,0,:,:12]
        prev=torch.arange(16,device=mass.device)[None]
        p1,p2,p3=[self.factors(g,prev,cond,shift)[0].transpose(0,1) for g in (1,2,3)]
        left=mass[0,:,None,None]*p0[...,None]*p1[:,:12,:]
        mid=left[...,None]*p2[:,None,:,:]
        return (mid[...,None]*p3[:,None,None,:,:]).sum(0).flatten()

    @torch.no_grad()
    def mode(self,encoded):
        probs=[self.full(row[None]) for row in encoded]
        token=torch.stack([p.argmax() for p in probs])
        return token,self.logprob(encoded,token)

    @torch.no_grad()
    def circuit(self,ids,target,measure=True):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate
        if len(ids)!=1: raise ValueError("One input per circuit")
        upload,init,c,d,shift=self.angles(ids,target)
        qc=QuantumCircuit(32,16 if measure else 0)
        for i in range(4):
            q=8*i
            def pair(v):
                qc.ry(float(v[0]),q); qc.ry(float(v[1]),q+1)
                if self.entangle: qc.cx(q,q+1)
            pair(init[0,i])
            for p in range(self.passes):
                indices=range(self.chunks) if p==0 else reversed(range(self.chunks))
                for k in indices:
                    u=upload[0,k,i]+self.chunk_bias[p,k,i]+self.recurrent[p,i]
                    pair(u[:2]); pair(u[2:])
            qc.append(UCRYGate(c[0,i].tolist()),[q+2,q,q+1])
            qc.append(UCRYGate(d[0,i].tolist()),[q+3,q+2])
        if self.entangle:
            for u,v in LINKS: qc.cx(8*u+3,8*v+3)
        for g in range(4):
            q=8*g+4
            prev=16 if self.linked and g else 1
            base=(2*torch.atan(torch.exp(self.tree[g,:prev].clamp(-14,14)/2))+shift[0,g])*self.legal[g]
            local=self.route_tree[g]*self.legal[g]
            for j in range(4):
                nodes=slice(2**j-1,2**(j+1)-1)
                prefix=list(reversed(range(q,q+j)))
                previous=list(reversed(range(q-8,q-4))) if prev>1 else []
                # Both controlled rotations act on the same target and
                # commute. Their angles add without any host prediction.
                angles=base[...,nodes].flatten().tolist()
                if prefix or previous: qc.append(UCRYGate(angles),[q+j,*prefix,*previous])
                else: qc.ry(angles[0],q+j)
                qc.append(UCRYGate(local[...,nodes].flatten().tolist()),[q+j,*prefix,q-4,q-3,q-2,q-1])
        if measure: qc.measure(REGISTERS["output"],list(reversed(range(16))))
        return qc
