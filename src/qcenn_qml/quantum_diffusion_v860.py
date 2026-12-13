"""V8.6: recurrent cellular quantum denoiser, native vocabulary.

All context interaction is a sequence of quantum gates. Token-local
classical projections and static within-chunk sums set commuting RY
angles. No classical contextual neural backbone or learned output head.
"""
import math
import torch
from torch import nn
from .quantum_diffusion_v810 import MASK,PAD
from .quantum_diffusion_v830 import PositionDenoiser

VERSION="qcenn-v8.6.0"

class CellularDenoiser(PositionDenoiser):
    def __init__(self,embedding,*,context=128,block=8,memory=8,layers=2,
                 controls=3,chunk=16,passes=1,entangle=True,direct=True):
        nn.Module.__init__(self)
        self.vocab,width=embedding.shape
        self.bits=(self.vocab-1).bit_length()
        if not 2<=self.bits<=16 or self.vocab!=3<<(self.bits-2):
            raise ValueError("Invalid vocabulary")
        if memory not in (4,8,12) or not 1<=controls<=min(4,self.bits-1) or not 1<=layers<=8 or not 1<=context<=512 or not 1<=block<=32 or not 4<=chunk<=32 or passes not in (1,2):
            raise ValueError("Invalid cellular configuration")
        self.memory,self.context,self.block=memory,context,block
        self.layers,self.controls,self.chunk,self.passes,self.entangle=layers,controls,chunk,passes,entangle
        self.qubits=memory+self.bits
        self.direct=direct; self.recent=min(context,16)
        self.length=context+block
        self.chunks=math.ceil(self.length/chunk)
        self.padded=self.chunks*chunk
        self.register_buffer("embedding",embedding.detach().float())
        # Prompt and answer maps are token-local; relative position is
        # static. No learned classical content-dependent token mixing.
        self.projection=nn.Parameter(torch.randn(2,width,2*memory)*.08)
        self.slot=nn.Parameter(torch.randn(chunk,2*memory)*.2)
        self.position=nn.Parameter(torch.randn(self.padded,2*memory)*.015)
        self.mask_angle=nn.Parameter(torch.randn(2*memory)*.2)
        self.initial=nn.Parameter(torch.randn(block,2*memory)*.1)
        self.noise=nn.Parameter(torch.randn(block+1,2*memory)*.1)
        self.chunk_bias=nn.Parameter(torch.randn(passes,self.chunks,2*memory)*.1)
        self.cell=nn.Parameter(torch.randn(passes,2,memory)*.12)
        self.core=nn.Parameter(torch.randn(layers,2,memory)*.2)
        self.bridge=nn.Parameter(torch.randn(layers,memory)*.15)
        # Read four wires distributed across cells. Other memory wires
        # remain coherent until terminal measurement; trace them out
        # exactly in the simulator, not by inserting measurements.
        read=tuple(i*memory//4 for i in range(4))
        self.read_wires=read
        self.prefix=nn.Parameter(torch.full((self.bits,1<<controls),math.pi/2))
        self.readout=nn.Parameter(torch.randn(self.bits,4)*.12)
        self.read_pair=nn.Parameter(torch.randn(self.bits,4)*.08)
        self.output_bias=nn.Parameter(torch.zeros(block,4,self.bits))
        # Optional token-local gate-angle residual; the recurrent circuit
        # still executes, though learned readout may ignore its memory.
        if direct:
            self.direct_projection=nn.Parameter(torch.randn(2,width,4*self.bits)*.08)
            self.direct_slot=nn.Parameter(torch.randn(self.recent+block,4*self.bits)*.2)
        self.register_buffer("lookup",None,persistent=False)
        z=torch.arange(1<<memory); b=((z[:,None]>>torch.arange(memory))&1).float()
        self.register_buffer("basis",b,persistent=False)
        self.register_buffer("flip",z^(1<<torch.arange(memory)[:,None]),persistent=False)
        r=torch.arange(16); rb=((r[:,None]>>torch.arange(4))&1).float()
        self.register_buffer("read_basis",rb,persistent=False)
        self.register_buffer("read_features",torch.cat((rb,rb*rb.roll(-1,1)),1),persistent=False)
        self.register_buffer("read_index",sum(((z>>w)&1)<<i for i,w in enumerate(read)),persistent=False)
        self.register_buffer("read_route",r&3,persistent=False)
        local=[(u,(u//4)*4+(u+1)%4) for u in range(memory)]
        cross=[(u,(u+4)%memory) for u in range(memory)] if memory>4 else []
        self.edges=tuple(local+cross)
        perm=z.clone()
        for u,v in reversed(self.edges): perm=perm^(((perm>>u)&1)<<v)
        self.register_buffer("ring",perm,persistent=False)
        self.register_buffer("inverse_ring",torch.argsort(perm),persistent=False)

    @torch.no_grad()
    def bind(self):
        self.eval()
        self.lookup=self.embedding @ self.projection
        return self

    def angles(self,ids,target):
        if ids.ndim!=2 or ids.shape[1]!=self.length or target.shape!=(len(ids),):
            raise ValueError("Fixed history and one target slot required")
        if bool(((ids<PAD)|(ids>=self.vocab)).any()) or bool(((target<0)|(target>=self.block)).any()):
            raise ValueError("Invalid input")
        if bool((ids[:,self.context:].gather(1,target[:,None])!=MASK).any()):
            raise ValueError("Target must be masked")
        safe=ids.clamp_min(0)
        if self.lookup is None:
            e=self.embedding[safe]
            local=torch.cat((e[:,:self.context]@self.projection[0],e[:,self.context:]@self.projection[1]),1)
        else:
            local=torch.cat((self.lookup[0,safe[:,:self.context]],self.lookup[1,safe[:,self.context:]]),1)
        local=torch.where((ids==MASK)[...,None],self.mask_angle,local)
        pos=torch.arange(self.length,device=ids.device)
        local=(local*self.slot[pos%self.chunk]+self.position[:self.length]).masked_fill((ids==PAD)[...,None],0.)
        local=torch.nn.functional.pad(local,(0,0,0,self.padded-self.length))
        chunks=local.reshape(len(ids),self.chunks,self.chunk,2*self.memory).sum(2)/math.sqrt(self.chunk)
        noise=(ids[:,self.context:]==MASK).sum(1)
        initial=self.initial[target]+self.noise[noise]
        bias=self.output_bias[target]
        if self.direct:
            near=ids[:,self.context-self.recent:]
            e=self.embedding[near.clamp_min(0)]
            d=torch.cat((e[:,:self.recent]@self.direct_projection[0],e[:,self.recent:]@self.direct_projection[1]),1)
            d=(d*self.direct_slot).masked_fill((near<0)[...,None],0.)
            bias=bias+d.sum(1).reshape(len(ids),4,self.bits)/math.sqrt(self.recent+self.block)
        return chunks,initial,bias

    def ry(self,s,a):
        c,t=(a/2).cos(),(a/2).sin()
        for j in range(self.memory):
            s=s*c[...,j,None]+s.index_select(-1,self.flip[j])*(2*self.basis[:,j]-1)*t[...,j,None]
        return s

    def entangler(self,s,reverse=False):
        if not self.entangle: return s
        return s.index_select(-1,self.inverse_ring if reverse else self.ring)

    def controlled(self,s,angles):
        for u in range(self.memory):
            j=(u+(4 if self.memory>4 else 2))%self.memory
            active=self.basis[:,u] if self.entangle else torch.ones_like(self.basis[:,u])
            c=1+active*((angles[u]/2).cos()-1)
            t=active*(angles[u]/2).sin()
            s=s*c+s.index_select(-1,self.flip[j])*(2*self.basis[:,j]-1)*t
        return s

    def encode(self,ids,target):
        chunks,initial,bias=self.angles(ids,target)
        s=chunks.new_zeros(len(ids),1<<self.memory); s[:,0]=1.
        s=self.entangler(self.ry(s,initial[:,:self.memory]))
        s=self.ry(s,initial[:,self.memory:])
        for p in range(self.passes):
            indices=range(self.chunks) if p==0 else reversed(range(self.chunks))
            for k in indices:
                theta=chunks[:,k]+self.chunk_bias[p,k]
                s=self.entangler(self.ry(s,theta[:,:self.memory]+self.cell[p,0]),bool(p))
                s=self.entangler(self.ry(s,theta[:,self.memory:]+self.cell[p,1]),not bool(p))
        for layer in range(self.layers):
            s=self.entangler(self.ry(s,self.core[layer,0]))
            s=self.controlled(s,self.bridge[layer])
            s=self.entangler(self.ry(s,self.core[layer,1]),True)
        mass=s.new_zeros(len(s),16).scatter_add(1,self.read_index[None].expand(len(s),-1),s.square())
        return torch.cat((mass,bias.flatten(1)),1)

    def components(self,encoded):
        mass,bias=encoded.split([16,4*self.bits],dim=1)
        bank=bias.reshape(len(encoded),4,self.bits)
        base=bank[:,self.read_route,:].transpose(1,2)+torch.cat((self.readout,self.read_pair),1)@self.read_features.T
        return mass,base

    def many(self,encoded,gold):
        if gold.ndim!=2 or len(gold)!=len(encoded): raise ValueError("B x K target required")
        b,k=gold.shape
        rows=[]
        for part in gold.split(16,dim=1):
            n=part.shape[1]
            rows.append(self.logprob(encoded[:,None,:].expand(-1,n,-1).reshape(b*n,-1),part.reshape(-1)).reshape(b,n))
        return torch.cat(rows,1)

    def forward(self,ids,target,gold,kd_ids=None,kd_target=None,kd_gold=None,seq_ids=None,seq_target=None,seq_gold=None):
        hard=self.logprob(self.encode(ids,target),gold)
        if kd_ids is None and seq_ids is None: return hard
        soft=self.many(self.encode(kd_ids,kd_target),kd_gold) if kd_ids is not None else hard[:0]
        seq=self.logprob(self.encode(seq_ids,seq_target),seq_gold) if seq_ids is not None else hard[:0]
        return hard,soft,seq

    @torch.no_grad()
    def circuit(self,ids,target,measure=True):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate
        if len(ids)!=1: raise ValueError("One query per circuit")
        chunks,initial,bias=self.angles(ids,target)
        qc=QuantumCircuit(self.qubits,self.bits if measure else 0)
        def ry(a):
            for j,v in enumerate(a.tolist()): qc.ry(v,j)
        def ring(reverse=False):
            if self.entangle:
                for u,v in (reversed(self.edges) if reverse else self.edges): qc.cx(u,v)
        m=self.memory
        ry(initial[0,:m]); ring(); ry(initial[0,m:])
        for p in range(self.passes):
            indices=range(self.chunks) if p==0 else reversed(range(self.chunks))
            for k in indices:
                theta=chunks[0,k]+self.chunk_bias[p,k]
                ry(theta[:m]+self.cell[p,0]); ring(bool(p))
                ry(theta[m:]+self.cell[p,1]); ring(not bool(p))
        for layer in range(self.layers):
            ry(self.core[layer,0]); ring()
            for u,v in enumerate(self.bridge[layer].tolist()):
                j=(u+(4 if m>4 else 2))%m
                if self.entangle: qc.cry(v,u,j)
                else: qc.ry(v,j)
            ry(self.core[layer,1]); ring(True)
        bank=bias[0,self.read_route,:]+self.read_features@torch.cat((self.readout,self.read_pair),1).T
        for j in range(self.bits):
            out=m+j; k=min(j,self.controls); n=1<<k
            ctrl=list(range(out-1,out-k-1,-1))+list(self.read_wires)
            table=(bank[:,j,None]+self.prefix[j,:n]).clone()
            if j==1: table[:,1]=0.
            qc.append(UCRYGate(table.flatten().tolist()),[out,*ctrl])
        if measure: qc.measure(range(m,self.qubits),list(reversed(range(self.bits))))
        return qc
