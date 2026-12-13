"""V8.4: multiroute quantum denoiser with a fixed embedding-derived codebook.

Teacher supervision is optional and training-only. Context gates and output
probabilities are represented by an explicit circuit. Code decoding is a
static vocabulary permutation, not a learned classical output head.
"""
import math
import numpy as np
import torch
from torch import nn
from .quantum_diffusion_v830 import PositionDenoiser

VERSION="qcenn-v8.4.0"

def vocabulary_codes(embedding,kind="semantic",seed=840):
    """Balanced random-projection tree over frozen input embeddings.

    Each successive bit partitions the preceding embedding subset. This
    heuristic induces geometric neighborhoods, not a guaranteed semantic
    taxonomy. Exactly 3*2**k leaves, no rejected vocabulary tokens.
    """
    vocab,width=embedding.shape
    bits=(vocab-1).bit_length()
    if vocab!=3<<(bits-2): raise ValueError("Invalid vocabulary")
    if kind=="native": return torch.arange(vocab)
    if kind!="semantic": raise ValueError("Unknown codebook")
    rng=np.random.default_rng(seed)
    e=embedding.detach().cpu().float().numpy()
    axes=rng.standard_normal((width,bits)).astype(np.float32)
    axes/=np.maximum(np.linalg.norm(axes,axis=0),1e-8)
    scores=e@axes
    # Code prefix 0 spans two quarters; prefix 10 spans the third.
    order=np.argsort(scores[:,0],kind="stable")
    q=vocab//3
    left=order[:2*q]
    left=left[np.argsort(scores[left,1],kind="stable")]
    groups=np.concatenate((left,order[2*q:])).reshape(3,q)
    for j in range(2,bits):
        order=np.argsort(scores[groups,j],axis=1,kind="stable")
        groups=np.take_along_axis(groups,order,axis=1).reshape(-1,groups.shape[1]//2)
    return torch.from_numpy(groups.reshape(-1).copy()).long()

class HierarchicalDenoiser(PositionDenoiser):
    def __init__(self,embedding,*,codebook="semantic",code_seed=840,route_bits=2,context=128,block=8,memory=4,layers=4,controls=4,entangle=True):
        super().__init__(embedding,context=context,block=block,memory=memory,layers=layers,controls=controls,entangle=entangle,direct=True,routed=False)
        if not 1<=route_bits<=min(2,memory): raise ValueError("Route width")
        self.route_bits=route_bits; self.codebook=codebook; self.route_count=1<<route_bits
        self.direct_width=self.bits*self.route_count
        channels=layers*memory+self.direct_width
        width=embedding.shape[1]
        self.projection=nn.Parameter(torch.randn(block,width,channels)*.08)
        self.route=nn.Parameter(torch.randn(block,context+block,channels)*.075)
        self.offset=nn.Parameter(torch.zeros(block,channels))
        self.noise=nn.Parameter(torch.zeros(block+1,channels))
        self.interaction=nn.Parameter(torch.randn(layers,memory)*.12)
        with torch.no_grad(): self.offset[:, (layers-1)*memory:(layers-1)*memory+route_bits]=math.pi/2
        codes=vocabulary_codes(embedding,codebook,code_seed)
        self.register_buffer("code_to_token",codes)
        self.register_buffer("token_to_code",torch.argsort(codes))
        self.register_buffer("route_index",torch.arange(1<<memory)%self.route_count,persistent=False)

    def encode(self,ids,target):
        mem,skip=self.angles(ids,target)
        state=mem.new_zeros(len(ids),1<<self.memory); state[:,0]=1.
        c,s=(mem/2).cos(),(mem/2).sin()
        ic,isn=(self.interaction/2).cos(),(self.interaction/2).sin()
        for layer in range(self.layers):
            for j in range(self.memory):
                flipped=state.index_select(1,self.flip[j])*(2*self.basis[:,j]-1)
                state=state*c[:,layer,j,None]+flipped*s[:,layer,j,None]
            if self.entangle: state=state[:,self.ring]
            for u in range(self.memory):
                j=(u+max(1,self.memory//2))%self.memory
                active=self.basis[:,u] if self.entangle else torch.ones_like(self.basis[:,u])
                cc=1+active*(ic[layer,u]-1); ss=active*isn[layer,u]
                state=state*cc+state.index_select(1,self.flip[j])*(2*self.basis[:,j]-1)*ss
        return torch.cat((state.square(),skip),dim=-1)

    def components(self,encoded):
        mass,skip=encoded.split([1<<self.memory,self.direct_width],dim=-1)
        bank=skip.reshape(len(encoded),self.route_count,self.bits)
        base=bank[:,self.route_index,:].transpose(1,2)+self.readout@self.basis.T
        return mass,base

    def logprob(self,encoded,gold):
        if gold.ndim!=1 or len(gold)!=len(encoded) or bool(((gold<0)|(gold>=self.vocab)).any()):
            raise ValueError("Invalid token IDs")
        return super().logprob(encoded,self.token_to_code[gold])

    def many(self,encoded,gold):
        """One encoding, many requested vocabulary probabilities for KD."""
        if gold.ndim!=2 or len(gold)!=len(encoded): raise ValueError("Expected B x K targets")
        b,k=gold.shape
        # Chunk over candidates to avoid huge expanded state allocations.
        results=[]
        for part in gold.split(8,dim=1):
            n=part.shape[1]
            repeated=encoded[:,None,:].expand(-1,n,-1).reshape(b*n,-1)
            results.append(self.logprob(repeated,part.reshape(-1)).reshape(b,n))
        return torch.cat(results,1)

    def forward(self,ids,target,gold,kd_ids=None,kd_target=None,kd_gold=None):
        hard=self.logprob(self.encode(ids,target),gold)
        if kd_ids is None: return hard
        return hard,self.many(self.encode(kd_ids,kd_target),kd_gold)

    @torch.no_grad()
    def beam(self,encoded,width=16):
        code,lp=super().beam(encoded,width)
        return self.code_to_token[code],lp

    @torch.no_grad()
    def sample(self,encoded,generator):
        mass,base=self.components(encoded)
        prefix=torch.zeros(len(mass),1,dtype=torch.long,device=mass.device)
        for j in range(self.bits):
            children=self.branches(mass[:,None],base,j,prefix)
            bit=torch.multinomial(children.sum(-1),1,generator=generator)
            mass=children[torch.arange(len(mass),device=mass.device),bit[:,0]]
            mass=mass/mass.sum(-1,keepdim=True)
            prefix=2*prefix+bit
        token=self.code_to_token[prefix[:,0]]
        return token,self.logprob(encoded,token)

    @torch.no_grad()
    def circuit(self,ids,target,measure=True):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate
        if len(ids)!=1: raise ValueError("One query per circuit")
        mem,skip=self.angles(ids,target)
        qc=QuantumCircuit(self.qubits,self.bits if measure else 0)
        for layer,angles in enumerate(mem[0].tolist()):
            for j,angle in enumerate(angles): qc.ry(angle,j)
            if self.entangle:
                for j in range(self.memory): qc.cx(j,(j+1)%self.memory)
            for u,angle in enumerate(self.interaction[layer].tolist()):
                j=(u+max(1,self.memory//2))%self.memory
                if self.entangle: qc.cry(angle,u,j)
                else: qc.ry(angle,j)
        bank=skip[0].reshape(self.route_count,self.bits)
        for j in range(self.bits):
            out=self.memory+j
            k=min(j,self.controls); n=1<<k
            ctrl=list(range(out-1,out-k-1,-1))+list(range(self.route_bits))
            table=(bank[:,j,None]+self.prefix[j,:n]).clone()
            if j==1: table[:,1]=0.
            qc.append(UCRYGate(table.reshape(-1).tolist()),[out,*ctrl])
            for u,angle in enumerate(self.readout[j].tolist()):
                if j==1: qc.append(UCRYGate([0.,0.,angle,0.]),[out,out-1,u])
                else: qc.cry(angle,u,out)
        if measure: qc.measure(range(self.memory,self.qubits),list(reversed(range(self.bits))))
        return qc
