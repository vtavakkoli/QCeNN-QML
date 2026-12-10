"""V6.3.7: fixed-width long-context quantum byte recurrence and conditional segments.

Two modes: strictly unitary multi-byte output (terminal measurement only),
and streaming output instruments (measure/reset output registers only).
Classical training and exact trajectory simulation are explicitly separate
from actual gate-circuit execution. No classical neural inference fallback.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn

@dataclass(frozen=True)
class Config:
    bits:int=8
    memory:int=8
    context:int=128
    tree_depth:int=2
    kind:str="quantum"
    entangle:bool=True
    def __post_init__(self):
        if self.bits not in (2,4,8) or not 3<=self.memory<=8 or not 2<=self.context<=4096 or not 1<=self.tree_depth<=3 or self.kind not in ("quantum","classical") or self.width>32:
            raise ValueError("Invalid streaming configuration")
    @property
    def vocab(self): return 1<<self.bits
    @property
    def half(self): return self.bits//2
    @property
    def nibble(self): return 1<<self.half
    @property
    def width(self): return self.memory+3*self.bits
    @property
    def offsets(self): return tuple(sum(1<<min(i,self.tree_depth) for i in range(j)) for j in range(self.bits))
    @property
    def nodes(self): return sum(1<<min(j,self.tree_depth) for j in range(self.bits))

class StreamModel(nn.Module):
    def __init__(self,cfg=Config()):
        super().__init__(); self.cfg=cfg
        h,k,N,M=cfg.memory,cfg.bits,cfg.nibble,cfg.nodes
        self.enc_bias=nn.Parameter(torch.randn(h,4)*.1)
        self.enc_table=nn.Parameter(torch.randn(h,2,N,4)*.2)
        self.tree=nn.Parameter(torch.full((cfg.vocab-1,),math.pi/2 if cfg.kind=="quantum" else 0.))
        # Two recent bytes, both nibbles, and a conditional readout tree.
        self.recent=nn.Parameter(torch.randn(2,2,N,M)*.04)
        self.cross=nn.Parameter(torch.randn(min(4,cfg.vocab),min(4,cfg.vocab),M)*.04)
        self.head_memory=nn.Parameter(torch.randn(k,h)*.15)
        basis=torch.arange(1<<h); bits=((basis[:,None]>>torch.arange(h))&1)
        self.register_buffer("latent_bits",bits.float(),persistent=False)
        self.register_buffer("codes",torch.arange(cfg.vocab),persistent=False)
        self.register_buffer("flips",torch.stack([basis^(1<<j) for j in range(h)]),persistent=False)
        self.register_buffer("controls",torch.stack([bits[:,(j+1)%h]+2*bits[:,(j+2)%h] for j in range(h)]),persistent=False)
        self.register_buffer("signs",(2*bits-1).T.float(),persistent=False)

    @torch.no_grad()
    def init_prior(self,y):
        counts=torch.bincount(y.reshape(-1),minlength=self.cfg.vocab).double()+.5
        for j in range(self.cfg.bits):
            for prefix in range(1<<j):
                mask=(self.codes&((1<<j)-1))==prefix
                ids=self.codes[mask]; c=counts[mask]
                p=(c[((ids>>j)&1)==1].sum()/c.sum()).clamp(1e-5,1-1e-5)
                self.tree[(1<<j)-1+prefix]=2*p.sqrt().asin() if self.cfg.kind=="quantum" else torch.logit(p)

    def enc(self):
        c=self.cfg; v=self.codes
        theta=self.enc_bias[:,None,:]+self.enc_table[:,0,v&(c.nibble-1)]+self.enc_table[:,1,v>>c.half]
        if not c.entangle: theta=theta[:,:,:1].expand_as(theta)
        return torch.cos(theta/2),torch.sin(theta/2),theta

    def blank(self,n,device):
        c=self.cfg
        state=torch.zeros(n,1<<c.memory if c.kind=="quantum" else c.memory,device=device,dtype=self.tree.dtype)
        if c.kind=="quantum": state[:,0]=1
        return state

    def mix(self,state,code,position,enc):
        c=self.cfg; j=position%c.memory; cs,sn,theta=enc
        if c.kind=="quantum":
            co=self.controls[j]; flip=self.flips[j]; sign=self.signs[j]
            return state*cs[j,code][:,co]+state[:,flip]*sign*sn[j,code][:,co]
        # Parameter-matched nonunitary classical recurrent control.
        a=torch.sigmoid(state[:,(j+1)%c.memory]); b=torch.sigmoid(state[:,(j+2)%c.memory])
        w=torch.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),-1)
        val=(theta[j,code]*w).sum(-1)
        out=torch.tanh(state[:,j]+val)
        return torch.cat((state[:,:j],out[:,None],state[:,j+1:]),-1)

    def initial(self,x,enc=None):
        # No implicit truncation. Caller selects explicit training windows.
        if x.ndim!=2 or not 2<=x.shape[1]<=4096: raise ValueError("Require 2..4096 input bytes")
        enc=self.enc() if enc is None else enc
        state=self.blank(len(x),x.device)
        # Gradient checkpointing limits memory for long training contexts.
        from torch.utils.checkpoint import checkpoint
        for start in range(0,x.shape[1],64):
            block=x[:,start:start+64]
            def advance(s,cs,sn,theta,block=block,start=start):
                for i in range(block.shape[1]): s=self.mix(s,block[:,i],start+i,(cs,sn,theta))
                return s
            state=checkpoint(advance,state,*enc,use_reentrant=False) if torch.is_grad_enabled() and x.shape[1]>64 else advance(state,*enc)
        return state

    def offsets(self,a,b):
        c=self.cfg; N=c.nibble
        return (self.recent[0,0,a&(N-1)]+self.recent[0,1,a>>c.half]+
                self.recent[1,0,b&(N-1)]+self.recent[1,1,b>>c.half]+
                self.cross[a&3,b&3])

    def conditional(self,state,a,b,targets=None):
        c=self.cfg; codes=self.codes[None,:].expand(len(state),-1) if targets is None else targets[:,None]
        quantum=c.kind=="quantum"
        off=self.offsets(a,b)
        latent=self.latent_bits@self.head_memory.T if quantum else state@self.head_memory.T
        branch=state[:,None,:] if quantum else torch.ones(len(state),1,device=state.device,dtype=state.dtype)
        for j in range(c.bits):
            node=(1<<j)-1+(codes&((1<<j)-1))
            idx=c.offsets[j]+(codes&((1<<min(j,c.tree_depth))-1))
            angle=self.tree[node]+off.gather(1,idx)
            bit=((codes>>j)&1).bool()
            if quantum:
                angle=angle[...,None]+latent[None,None,:,j]
                f=torch.where(bit[...,None],torch.sin(angle/2),torch.cos(angle/2))
            else:
                angle=angle+latent[:,j,None]
                f=torch.sigmoid(torch.where(bit,angle,-angle))
            branch=branch*f
        return (branch.square().sum(-1) if quantum else branch),branch

    def first(self,x,targets=None):
        return self.conditional(self.initial(x),x[:,-1],x[:,-2],targets)[0]

    def forward(self,x,y,all_probs=False):
        enc=self.enc(); state=self.initial(x,enc); a,b=x[:,-1],x[:,-2]; out=[]
        for t in range(y.shape[1]):
            p,branch=self.conditional(state,a,b,None if all_probs else y[:,t])
            out.append(p)
            if t+1==y.shape[1]: break
            if self.cfg.kind=="quantum":
                if all_probs:
                    i=torch.arange(len(y),device=y.device)
                    branch=branch[i,y[:,t]][:,None]; p=p[i,y[:,t]][:,None]
                state=branch[:,0,:]/p[:,0,None].clamp_min(1e-30).sqrt()
            state=self.mix(state,y[:,t],x.shape[1]+t,enc); b,a=a,y[:,t]
        return torch.stack(out,1)

    @torch.no_grad()
    def generate(self,x,steps,seed=42):
        """Exact trajectory sampler of the streaming measurement instrument.

        Sequential sampling of commuting output-bit readouts is equivalent
        to measuring a whole output byte after all its controlled gates.
        Memory amplitudes are the conditional quantum state, not a learned
        classical hidden state. No model substitution or prefix replay.
        """
        c=self.cfg
        if c.kind!="quantum" or not 1<=steps<=4096: raise ValueError("Quantum generation budget")
        enc=self.enc(); state=self.initial(x,enc); a,b=x[:,-1],x[:,-2]
        latent=self.latent_bits@self.head_memory.T
        gen=torch.Generator(device=x.device).manual_seed(seed)
        out=[]
        for t in range(steps):
            code=torch.zeros(len(x),device=x.device,dtype=torch.long)
            off=self.offsets(a,b)
            for j in range(c.bits):
                idx=c.offsets[j]+(code&((1<<min(j,c.tree_depth))-1))
                angle=self.tree[(1<<j)-1+code]+off.gather(1,idx[:,None])[:,0]
                angle=angle[:,None]+latent[None,:,j]
                zero=state*torch.cos(angle/2); one=state*torch.sin(angle/2)
                p0=zero.square().sum(-1); p1=one.square().sum(-1)
                total=p0+p1
                if not torch.isfinite(total).all() or (total<1e-25).any(): raise RuntimeError("Invalid trajectory")
                bit=torch.rand(len(x),device=x.device,generator=gen)<p1/total
                state=torch.where(bit[:,None],one,zero)/torch.where(bit,p1,p0)[:,None].clamp_min(1e-30).sqrt()
                code=code+(bit.long()<<j)
            out.append(code)
            if t+1<steps: state=self.mix(state,code,x.shape[1]+t,enc); b,a=a,code
        return torch.stack(out,1)

    def circuit(self,x,steps,mode="stream",measure=True,max_gates=4000000,resume_position=None):
        """Explicit RY/CX circuit. Streaming has output-only readout/reset."""
        from qiskit import QuantumCircuit
        c=self.cfg; h,k=c.memory,c.bits; x=list(map(int,x))
        if c.kind!="quantum" or not 2<=len(x)<=4096 or not 1<=steps<=4096 or any(v<0 or v>=c.vocab for v in x):
            raise ValueError("Invalid circuit")
        if mode not in ("strict","stream") or (mode=="stream" and not measure): raise ValueError("Invalid execution mode")
        if resume_position is not None and (steps!=1 or mode!="strict" or len(x)!=2 or resume_position<0):
            raise ValueError("Conditional segment requires last two observed bytes and one strict output")
        n=steps if mode=="strict" else min(3,steps)
        if h+n*k>32: raise ValueError("Strict terminal-only output exceeds 32 qubits")
        qc=QuantumCircuit(h+n*k,steps*k if measure else 0)
        mem=list(range(h)); out=[list(range(h+i*k,h+(i+1)*k)) for i in range(n)]
        a={n:p.detach().cpu().double().numpy() for n,p in self.named_parameters()}
        def ucry(table,controls,target):
            v=np.asarray(table,dtype=np.float64).copy().reshape(-1); n=len(v)
            if n!=1<<len(controls) or len(set(controls))!=len(controls) or target in controls: raise ValueError("Rotation controls")
            if len(qc.data)+2*n>max_gates: raise RuntimeError("Circuit gate budget exceeded")
            if n==1: qc.ry(float(v[0]),target); return
            size=1
            while size<n:
                blocks=v.reshape(-1,2*size); lo=blocks[:,:size].copy(); hi=blocks[:,size:].copy()
                blocks[:,:size]=lo+hi; blocks[:,size:]=lo-hi; size*=2
            v/=n
            for j in range(n):
                g=j^(j>>1); qc.ry(float(v[g]),target)
                nxt=((j+1)%n)^(((j+1)%n)>>1)
                qc.cx(controls[(g^nxt).bit_length()-1],target)
        def rotation(table,ctrl,target):
            if isinstance(ctrl,int): qc.ry(float(np.asarray(table).reshape(-1)[ctrl]),target)
            else: ucry(table,ctrl,target)
        def mix(code,pos):
            j=pos%h; mctrl=[mem[(j+1)%h],mem[(j+2)%h]]; target=mem[j]
            table=a["enc_table"][j]; bias=a["enc_bias"][j]
            if not c.entangle:
                table=np.repeat(table[:,:,:1],4,axis=2); bias=np.repeat(bias[:1],4)
            if isinstance(code,int):
                ucry(bias+table[0,code&(c.nibble-1)]+table[1,code>>c.half],mctrl,target)
            else:
                ucry(bias,mctrl,target)
                for nib in range(2):
                    # Low-order memory controls, followed by nibble.
                    ucry(table[nib].reshape(-1),mctrl+code[nib*c.half:(nib+1)*c.half],target)
        if resume_position is None:
            for j,v in enumerate(x): mix(v,j)
        else:
            # Caller supplies the normalized postmeasurement memory state;
            # encode only the last observed byte at its original position.
            mix(x[-1],resume_position)
        recent=[x[-1],x[-2]]
        for t in range(steps):
            reg=out[t%n]
            if mode=="stream" and t>=n: qc.reset(reg)
            for j,target in enumerate(reg):
                depth=min(j,c.tree_depth); nodes=1<<depth; start=c.offsets[j]; ctr=reg[:depth]
                ucry(a["tree"][(1<<j)-1:(1<<(j+1))-1],reg[:j],target)
                for p,code in enumerate(recent):
                    for nib in range(2):
                        table=a["recent"][p,nib,:,start:start+nodes]
                        if isinstance(code,int):
                            v=(code&(c.nibble-1)) if nib==0 else code>>c.half
                            ucry(table[v],ctr,target)
                        else:
                            ucry(table.reshape(-1),ctr+code[nib*c.half:(nib+1)*c.half],target)
                table=a["cross"][:,:,start:start+nodes]
                v0,v1=recent
                if isinstance(v0,int) and isinstance(v1,int): ucry(table[v0&3,v1&3],ctr,target)
                elif isinstance(v0,int): ucry(table[v0&3].reshape(-1),ctr+v1[:2],target)
                elif isinstance(v1,int): ucry(table[:,v1&3].reshape(-1),ctr+v0[:2],target)
                else: ucry(table.transpose(1,0,2).reshape(-1),ctr+v0[:2]+v1[:2],target)
                for q,w in zip(mem,a["head_memory"][j],strict=True):
                    ucry([0.,float(w)],[q],target)
            if mode=="stream": qc.measure(reg,list(range(t*k,(t+1)*k)))
            if t+1<steps: mix(reg,len(x)+t)
            recent=[reg,recent[0]]
        if mode=="strict" and measure: qc.measure([q for reg in out for q in reg],list(range(steps*k)))
        if len(qc.data)>max_gates: raise RuntimeError("Circuit gate budget exceeded")
        return qc

def audit(qc,cfg,steps,mode):
    measured=set(); live=set(); resets=0; intermediate=0; terminal=False
    for ins in qc.data:
        name=ins.operation.name; qs=[qc.find_bit(q).index for q in ins.qubits]
        if getattr(ins.operation,"condition",None) is not None: raise RuntimeError("Classical feedback")
        if name=="measure":
            q=qs[0]; b=qc.find_bit(ins.clbits[0]).index
            if q<cfg.memory or q in live or b in measured: raise RuntimeError("Invalid measurement")
            live.add(q); measured.add(b); terminal=True
            if mode=="stream" and b<(steps-1)*cfg.bits: intermediate+=1
        elif name=="reset":
            if mode!="stream" or qs[0]<cfg.memory or qs[0] not in live: raise RuntimeError("Invalid reset")
            live.remove(qs[0]); resets+=1
        elif name not in ("ry","cx") or ins.clbits or (mode=="strict" and terminal):
            raise RuntimeError("Nonunitary operation")
        elif name=="ry" and qs[0] in live or name=="cx" and qs[-1] in live:
            raise RuntimeError("Measured output modified before reuse")
    expected_resets=max(0,steps-3)*cfg.bits if mode=="stream" else 0
    if qc.num_qubits>32 or measured!=set(range(steps*cfg.bits)) or resets!=expected_resets: raise RuntimeError("Circuit accounting")
    return {"mode":mode,"logical_qubits":qc.num_qubits,"logical_gates":len(qc.data)-len(measured)-resets,
            "depth":qc.depth(),"output_measurements":len(measured),"intermediate_output_measurements":intermediate,
            "output_resets":resets,"memory_resets":0,"memory_measurements":0,"classical_feedback":0,
            "gate_counts":dict(qc.count_ops())}

def save(path,m):
    np.savez(path,**{n:p.detach().cpu().numpy() for n,p in m.named_parameters()})

def restore(path,cfg,device="cpu"):
    m=StreamModel(cfg).to(device)
    with np.load(path,allow_pickle=False) as f:
        m.load_state_dict({k:torch.from_numpy(f[k]).to(device) for k in f.files},strict=True)
    return m.eval()


def segment(model,x,memory=None,position=None,max_gates=1000000):
    """16-qubit independent circuit segment; state injection is simulator-only.

    memory is the conditional amplitude vector obtained from the previous
    independent Aer output projection, never from the trained Torch recurrence.
    """
    from qiskit import QuantumCircuit
    import qiskit_aer
    h=model.cfg.memory; k=model.cfg.bits
    if memory is None and position is not None or memory is not None and position is None:
        raise ValueError("Memory and position must be supplied together")
    gate=model.circuit(x,1,"strict",max_gates=max_gates,resume_position=position)
    resources=audit(gate,model.cfg,1,"strict")
    if gate.num_qubits!=h+k or gate.num_qubits>16: raise RuntimeError("Segment width")
    unitary=gate.remove_final_measurements(inplace=False)
    qc=QuantumCircuit(h+k)
    if memory is not None:
        v=np.asarray(memory,dtype=np.complex128)
        if v.shape!=(1<<h,) or not np.isfinite(v).all() or abs(np.linalg.norm(v)-1)>1e-8:
            raise ValueError("Invalid conditional memory")
        state=np.zeros(1<<(h+k),dtype=np.complex128); state[:1<<h]=v
        qc.set_statevector(state)
    qc.compose(unitary,inplace=True)
    qc.save_statevector()
    return qc,gate,resources

def project_output(state,h,k,code):
    """Output projection in Qiskit little-endian register ordering."""
    state=np.asarray(state,dtype=np.complex128).reshape(1<<k,1<<h)
    p=np.sum(abs(state)**2,axis=1)
    if not np.isfinite(p).all() or abs(p.sum()-1)>1e-8: raise RuntimeError("Invalid state norm")
    if not 0<=code<len(p) or p[code]<=0: raise ValueError("Impossible output")
    return p,state[code]/np.sqrt(p[code])
