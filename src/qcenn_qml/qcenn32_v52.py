"""V5.2 differentiable query-dual finite-shot surrogate.

Host-side training, not quantum training. Exact overlap binomial noise
matches ideal V5.1 shot statistics; a straight-through gradient uses the
exact affine reference. No noise on unselected heads.
"""
import torch
from .qwen35_qmemory import QMemoryBackend
from .qwen35_qfull import NEW

VERSION="qcenn32-v5.2-shot-aware-distillation"

def dual_matrix(q,k,g,beta):
    """C[B,H,T,T] maps value history to each causal query output.

    L u = diag(beta) v, y = R u, hence C = R L^-1 diag(beta).
    One triangular solve gives the coefficients for every prefix.
    Compute in float64 to avoid cancellation in shot variance.
    """
    q,k,g,beta=[x.double() for x in (q,k,g,beta)]
    if q.shape!=k.shape or q.shape[:3]!=g.shape or g.shape!=beta.shape:
        raise ValueError("Invalid grouped shapes")
    t=q.shape[-2]
    c=g.cumsum(-1)
    lower=torch.ones(t,t,device=q.device,dtype=torch.bool).tril()
    decay=torch.where(lower,c[..., :,None]-c[...,None,:],-torch.inf).exp()
    L=(k@k.transpose(-1,-2)*decay*beta[..., :,None]).tril(-1)
    L=L+torch.eye(t,device=q.device,dtype=q.dtype)
    R=q@k.transpose(-1,-2)*decay
    return torch.linalg.solve_triangular(L.transpose(-1,-2),R.transpose(-1,-2),
        upper=True,unitriangular=True).transpose(-1,-2)*beta[...,None,:]

def sample_dual(q,k,v,g,beta,shots,generator,mode="sample"):
    """Actual binomial random variates, not quantum circuit execution.

    Each coordinate has scale ||c_t|| ||v_<=t,column||, signed mean
    c_t @ v, and variance (scale^2-mean^2)/shots.
    The separate value norm uses only causal history.
    """
    if shots<1 or mode not in ("sample","exact"): raise ValueError("Invalid mode")
    C=dual_matrix(q,k,g,beta)
    vd=v.double()
    mean=C@vd
    scale=C.square().sum(-1,keepdim=True).sqrt()*vd.square().cumsum(-2).sqrt()
    p=(.5*(1+torch.where(scale>0,mean/scale.clamp_min(1e-300),0.))).clamp(0,1)
    if mode=="exact": return mean.float()
    count=torch.binomial(torch.full_like(p,float(shots)),p,generator=generator)
    return (scale*(2*count/shots-1)).float()

class ShotAwareBackend(QMemoryBackend):
    def __init__(self,*,device,seed,shots,block,layers,heads,mode):
        super().__init__(shots,0.,seed,device,families=NEW,block=block)
        self.shot_count=shots; self.selected_layers=set(layers); self.selected_heads=heads
        self.mode=mode; self.gen=torch.Generator(device=device).manual_seed(seed)
        self.seen=set()
    def delta_state(self,i,q,k,v,g,beta):
        clean=super().delta_state(i,q,k,v,g,beta)
        if i not in self.selected_layers: return clean
        self.seen.add(i)
        if self.mode=="clean": return clean
        hs=list(range(q.shape[1])) if self.selected_heads=="all" else self.selected_heads
        if not hs or max(hs)>=q.shape[1]: raise ValueError("Invalid head scope")
        # Forward is exactly the surrogate sample, gradient is clean affine
        # recurrence. Noise is detached; no gradient through discrete shots.
        with torch.no_grad():
            y=sample_dual(q[:,hs],k[:,hs],v[:,hs],g[:,hs],beta[:,hs],
                          self.shot_count,self.gen,self.mode)
        z=clean[:,hs]
        out=clean.clone()
        out[:,hs]=y+(z-z.detach())
        return out
