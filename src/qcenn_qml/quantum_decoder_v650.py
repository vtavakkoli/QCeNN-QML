"""V6.5: compressed progressive quantum decoder, no learned classical final forward.

Real-amplitude RY/CX circuits. A token-conditioned static gate table is the
input embedding. No transformer, classical projection, neural readout, or
context-dependent probability prior is present in the exported student.
Each next-token circuit is freshly prepared; this is not a single coherent
multi-token program. The optional teacher bridge exists only in training.
"""
import math
import torch
from torch import nn

class QuantumDecoder(nn.Module):
    def __init__(self,vocab,qubits=6,layers=24,depth=4):
        super().__init__()
        if not 2<=vocab<=2**20 or not 3<=qubits<=10 or not 1<=layers<=24 or not 1<=depth<=5:
            raise ValueError("Invalid quantum decoder dimensions")
        self.vocab,self.qubits,self.layers,self.depth=vocab,qubits,layers,depth
        self.bits=(vocab-1).bit_length()
        self.flag=int(vocab!=(1<<self.bits))
        if self.bits+qubits+self.flag>32: raise ValueError("32 logical-qubit budget")
        self.token_angles=nn.Parameter(torch.randn(vocab,qubits)*.12)
        self.layer_angles=nn.Parameter(torch.randn(layers,2,qubits)*.005)
        self.bias=nn.Parameter(torch.zeros(self.bits,1<<depth))
        self.head=nn.Parameter(torch.randn(self.bits,1<<depth,qubits)*.025)
        i=torch.arange(1<<qubits); b=(i[:,None]>>torch.arange(qubits))&1
        self.register_buffer("basis_bits",b.float(),persistent=False)
        self.register_buffer("sign",(2*b-1).float().T,persistent=False)
        self.register_buffer("flip",torch.stack([i^(1<<j) for j in range(qubits)]),persistent=False)
        perm=i.clone()
        for j in reversed(range(qubits)): perm=perm^(((perm>>j)&1)<<((j+1)%qubits))
        self.register_buffer("perm",perm,persistent=False)
        self.register_buffer("inverse_perm",torch.argsort(perm),persistent=False)
        self.register_buffer("bound_token_angles",None,persistent=False)

    def ry(self,s,a):
        for j in range(self.qubits):
            t=a[...,j,None]/2
            s=s*t.cos()+s[...,self.flip[j]]*self.sign[j]*t.sin()
        return s

    def blank(self,n):
        s=self.bias.new_zeros(n,1<<self.qubits); s[:,0]=1
        return s

    def angles(self,ids):
        if self.bound_token_angles is not None: return self.bound_token_angles[ids]
        return math.pi*torch.tanh(self.token_angles[ids])

    @torch.no_grad()
    def freeze_gate_table(self):
        """Bind static token rotation coefficients once, not a neural forward."""
        self.bound_token_angles=math.pi*torch.tanh(self.token_angles.detach())
        return self

    def encode(self,ids=None,bridge=None):
        if (ids is None)==(bridge is None): raise ValueError("Exactly one encoding input")
        a=self.angles(ids) if ids is not None else bridge
        if a.ndim!=3 or not 1<=a.shape[1]<=4096 or a.shape[-1]!=self.qubits:
            raise ValueError("Context or angle shape")
        s=self.blank(len(a))
        for t in range(a.shape[1]): s=self.ry(s,a[:,t])[:,self.perm]
        return s

    def decode_state(self,s,replaced=None):
        n=self.layers if replaced is None else replaced
        if not 0<=n<=self.layers: raise ValueError("Replacement depth")
        for i in range(self.layers-n,self.layers):
            # Near-identity insertion: entangler and inverse cancel when
            # both trainable angle rows are zero.
            s=self.ry(s,self.layer_angles[i,0])[:,self.perm]
            s=self.ry(s,self.layer_angles[i,1])[:,self.inverse_perm]
        return s

    def bit_angle(self,j,prefix):
        idx=prefix&((1<<self.depth)-1)
        a=self.bias[j,idx,None]+self.head[j,idx]@self.basis_bits.T
        # MSB-first tree: only the zero child can be forced at the upper
        # vocabulary boundary. No rejection, padding token, or output remap.
        allowed=((prefix*2+1)<<(self.bits-j-1))<self.vocab
        return torch.where(allowed[...,None],a,torch.zeros_like(a))

    def logprob(self,s,targets):
        if targets.ndim!=2 or len(targets)!=len(s) or bool(((targets<0)|(targets>=self.vocab)).any()):
            raise ValueError("Target IDs")
        branch=s[:,None,:].expand(-1,targets.shape[1],-1)
        prefix=torch.zeros_like(targets)
        for j in range(self.bits):
            bit=(targets>>(self.bits-j-1))&1
            a=self.bit_angle(j,prefix)/2
            branch=branch*torch.where(bit[...,None].bool(),a.sin(),a.cos())
            prefix=prefix*2+bit
        return branch.square().sum(-1).clamp_min(1e-30).log()

    def forward(self,ids,targets,*,bridge=None,replaced=None):
        s=self.decode_state(self.encode(ids if bridge is None else None,bridge),replaced)
        return self.logprob(s,targets)

    @torch.no_grad()
    def sample(self,s,seed):
        gen=torch.Generator(device=s.device).manual_seed(seed)
        prefix=torch.zeros(len(s),device=s.device,dtype=torch.long)
        for j in range(self.bits):
            a=self.bit_angle(j,prefix)/2; zero=s*a.cos(); one=s*a.sin()
            p0=zero.square().sum(-1); p1=one.square().sum(-1)
            bit=torch.rand(len(s),generator=gen,device=s.device)<p1/(p0+p1).clamp_min(1e-30)
            s=torch.where(bit[:,None],one,zero)/torch.where(bit,p1,p0).clamp_min(1e-30).sqrt()[:,None]
            prefix=prefix*2+bit.long()
        if bool((prefix>=self.vocab).any()): raise RuntimeError("Invalid sampled token")
        return prefix

    @torch.no_grad()
    def memory_circuit(self,ids):
        from qiskit import QuantumCircuit
        q=QuantumCircuit(self.qubits)
        def block(angles,inverse=False):
            for j,a in enumerate(angles): q.ry(float(a),j)
            for j in (reversed(range(self.qubits)) if inverse else range(self.qubits)): q.cx(j,(j+1)%self.qubits)
        for a in self.angles(torch.as_tensor(ids,device=self.bias.device)).cpu().tolist(): block(a)
        for layer in self.layer_angles.cpu().tolist():
            for r,a in enumerate(layer): block(a,inverse=r==1)
        return q

    @torch.no_grad()
    def circuit(self,ids,measure=True):
        """One entire next-token circuit, terminal readout, no host ML.
        Gate count before decomposition is not physical gate count.
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import RYGate,MCXGate
        h,k=self.qubits,self.bits
        qc=QuantumCircuit(h+k+self.flag,k if measure else 0)
        qc.compose(self.memory_circuit(ids),qubits=list(range(h)),inplace=True)
        bias=self.bias.detach().cpu().numpy(); weights=self.head.detach().cpu().numpy()
        def add(theta,controls,target,state):
            if abs(float(theta))<1e-14: return
            if controls: qc.append(RYGate(float(theta)).control(len(controls),ctrl_state=int(state)),controls+[target])
            else: qc.ry(float(theta),target)
        for j in range(k):
            target=h+j; d=min(j,self.depth); ctrl=list(range(h+j-1,h+j-d-1,-1))
            for p in range(1<<d):
                add(bias[j,p],ctrl,target,p)
                for u in range(h): add(weights[j,p,u],ctrl+[u],target,p+(1<<d))
            # There is at most one live prefix with an invalid one-child.
            remaining=k-j-1
            boundary=(self.vocab-1)>>(remaining+1)
            if ((2*boundary+1)<<remaining)>=self.vocab:
                allctrl=list(range(h+j-1,h-1,-1)); p=boundary&((1<<d)-1)
                # Compute the equality flag once, then use at most two
                # controls for correction and uncompute. Avoid synthesizing
                # a separate exponentially large multi-controlled RY for each
                # memory wire. The clean flag is never measured or retained.
                flag=h+k
                match=MCXGate(j,ctrl_state=boundary)
                qc.append(match,allctrl+[flag])
                add(-bias[j,p],[flag],target,1)
                for u in range(h): add(-weights[j,p,u],[flag,u],target,3)
                qc.append(match,allctrl+[flag])
        # MSB-first wire order -> ordinary integer in measured classical bits.
        if measure: qc.measure(list(range(h,h+k)),list(reversed(range(k))))
        return qc

    @torch.no_grad()
    def bit_circuit(self,j,prefix,memory):
        """Independent simulator-only conditional projection check, h+1 qubits."""
        import numpy as np
        import qiskit_aer
        from qiskit import QuantumCircuit
        h=self.qubits; v=np.asarray(memory,dtype=np.complex128)
        if v.shape!=(1<<h,) or abs(np.linalg.norm(v)-1)>1e-7: raise ValueError("Memory norm")
        qc=QuantumCircuit(h+1); state=np.zeros(1<<(h+1),complex); state[:1<<h]=v
        qc.set_statevector(state)
        p=prefix&((1<<self.depth)-1)
        if ((2*prefix+1)<<(self.bits-j-1))<self.vocab:
            qc.ry(float(self.bias[j,p]),h)
            for u in range(h): qc.cry(float(self.head[j,p,u]),u,h)
        qc.save_statevector()
        return qc
