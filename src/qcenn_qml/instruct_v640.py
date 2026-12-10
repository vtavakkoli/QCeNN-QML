"""V6.4.0: differentiable low-width quantum residual adapter for token LMs."""
import torch
from torch import nn

class Adapter(nn.Module):
    def __init__(self,hidden,qubits=6,kind="quantum",rounds=2):
        super().__init__()
        if not 3<=qubits<=8 or kind not in ("quantum","classical") or rounds<1:
            raise ValueError("Adapter configuration")
        self.hidden,self.qubits,self.kind,self.rounds=hidden,qubits,kind,rounds
        self.down=nn.Linear(hidden,qubits*rounds)
        self.bias=nn.Parameter(torch.zeros(rounds,qubits))
        self.up=nn.Linear(qubits,hidden,bias=False)
        nn.init.normal_(self.up.weight,std=.001)
        i=torch.arange(1<<qubits); bits=(i[:,None]>>torch.arange(qubits))&1
        self.register_buffer("sign",(2*bits-1).float().T,persistent=False)
        self.register_buffer("flip",torch.stack([i^(1<<j) for j in range(qubits)]),persistent=False)
        perm=i.clone()
        for j in reversed(range(qubits)):
            perm=perm^(((perm>>j)&1)<<((j+1)%qubits))
        self.register_buffer("perm",perm,persistent=False)

    def angles(self,x):
        return torch.pi*torch.tanh(self.down(x.float()).reshape(-1,self.rounds,self.qubits))+self.bias

    def features(self,angles):
        if self.kind=="classical":
            z=angles.new_zeros((len(angles),self.qubits))
            for r in range(self.rounds):
                z=torch.tanh(z+angles[:,r]); z=torch.tanh(z+torch.roll(z,1,-1))
            return z
        s=angles.new_zeros((len(angles),1<<self.qubits)); s[:,0]=1
        for r in range(self.rounds):
            for j in range(self.qubits):
                a=angles[:,r,j,None]/2
                s=s*a.cos()+s[:,self.flip[j]]*self.sign[j]*a.sin()
            s=s[:,self.perm]
        return s.square()@(-self.sign.T)

    def forward(self,x):
        z=self.features(self.angles(x))
        return x+self.up(z).reshape(x.shape).to(x.dtype)

    @torch.no_grad()
    def circuit(self,angles):
        from qiskit import QuantumCircuit
        if self.kind!="quantum": raise ValueError("Quantum adapter required")
        q=QuantumCircuit(self.qubits)
        for row in angles.detach().cpu().tolist():
            for j,v in enumerate(row): q.ry(v,j)
            for j in range(self.qubits): q.cx(j,(j+1)%self.qubits)
        return q
