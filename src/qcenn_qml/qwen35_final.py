"""Trainable QCeNN-Qwen final candidate.

Deterministic expectation emulator and finite-shot Gaussian variance
surrogate, NOT quantum circuit execution. The measured backend can use the
same learned parameters. No cache; text-only, unpadded batch of sequences.
"""
import contextlib
import math
from types import MethodType
import torch
from torch import nn
import torch.nn.functional as F

from .qwen35_hybrid import Bank, hybrid_kernel, delta_scan
from .qwen35_extended import decoder_modules

FAMILIES=("attention","delta","norm","mlp","head")


class Calibration(nn.Module):
    """Bounded learned output gains; original backbone weights remain frozen."""
    def __init__(self,model):
        super().__init__()
        self.gains=nn.ParameterDict()
        for i,layer in enumerate(decoder_modules(model)):
            for name in ("input_layernorm","post_attention_layernorm"):
                self.gains[f"{i}_{name}"]=nn.Parameter(torch.zeros_like(getattr(layer,name).weight,dtype=torch.float32))
            for name in ("gate_proj","up_proj","down_proj"):
                self.gains[f"{i}_{name}"]=nn.Parameter(torch.zeros(getattr(layer.mlp,name).out_features))
            self.gains[f"{i}_swiglu"]=nn.Parameter(torch.zeros(layer.mlp.gate_proj.out_features))
        self.gains["final_norm"]=nn.Parameter(torch.zeros(model.config.text_config.hidden_size))
        # One scalar for LM head avoids fitting an independent gain to every
        # vocabulary token on a small training corpus.
        self.gains["lm_head"]=nn.Parameter(torch.zeros(1))

    def apply(self,key,y):
        return (y.float()*self.gains[key].clamp(-1.,1.).exp()).to(y.dtype)


class ExpectationBackend:
    def __init__(self,shots=1048576,noise=0.,seed=42,device="cpu"):
        if shots<1 or noise<0: raise ValueError("Invalid emulation budget")
        self.shots=shots; self.noise=noise
        self.generator=torch.Generator(device=device).manual_seed(seed)
        self.calls={}

    def hit(self,name):
        self.calls[name]=self.calls.get(name,0)+1

    def perturb(self,mean,variance,lo=None,hi=None):
        if not self.noise: return mean
        std=variance.detach().clamp_min(0).sqrt()/math.sqrt(self.shots)
        y=mean+std*torch.randn(mean.shape,device=mean.device,dtype=mean.dtype,generator=self.generator)*self.noise
        if lo is not None: y=torch.maximum(y,lo)
        if hi is not None: y=torch.minimum(y,hi)
        return y

    def overlap(self,a,b):
        a,b=a.float(),b.float()
        dot=a@b.transpose(-1,-2)
        if not self.noise: return dot
        energy=a.square().sum(-1,keepdim=True)*b.square().sum(-1).unsqueeze(-2)
        limit=energy.detach().clamp_min(0).sqrt()
        return self.perturb(dot,energy-dot.square(),-limit,limit)

    def attention(self,layer,q,k,allowed):
        return self.overlap(q,k).masked_fill(~allowed,0.)

    def weights(self,scores,allowed):
        s=scores.float().masked_fill(~allowed,-torch.inf)
        gaps=(s.amax(-1,keepdim=True)-s).masked_fill(~allowed,0.)
        # 8-bit gap register, 4 fraction bits; STE for the derivative.
        hard=(gaps*16).round().clamp(0,255)/16
        encoded=gaps+(hard-gaps).detach()
        mass=(-encoded).masked_fill(~allowed,-torch.inf).exp()
        p=mass/mass.sum(-1,keepdim=True)
        acceptance=mass.sum(-1,keepdim=True)/allowed.sum(-1,keepdim=True)
        return p,acceptance

    def quantum_values(self,layer,scores,values,allowed):
        p,accept=self.weights(scores,allowed)
        v=values.float()
        mean=p@v
        if self.noise:
            # Fused circuit Z expectations: Var = scale^2 - mean^2, divided
            # by expected accepted shots. Gaussian surrogate, not exact
            # multinomial correlations or physical device noise.
            # Causal rows normally contain the full prefix. cummax avoids
            # allocating B*H*T*T*D in long-context noisy evaluation.
            t=v.shape[-2]
            causal=torch.ones(t,t,dtype=torch.bool,device=v.device).tril()
            if torch.equal(allowed,causal.expand_as(allowed)):
                scale=v.abs().cummax(-2).values
            else:
                scale=v.abs().unsqueeze(-3).masked_fill(~allowed[...,None],0.).amax(-2)
            mean=self.perturb(mean,(scale.square()-mean.square())/accept.clamp_min(1/self.shots),-scale,scale)
        return mean,p

    def delta_state(self,layer,q,k,v,g,beta):
        if not self.noise:
            return delta_scan(q,k,v,g,beta)[0]
        qk=self.overlap(q,k); kk=self.overlap(k,k)
        c=g.float().cumsum(-1); u=[]; y=[]
        for i in range(v.shape[-2]):
            decay=(c[...,i,None]-c[...,:i]).exp()
            a=torch.cat((beta[...,i,None],-beta[...,i,None]*decay*kk[...,i,:i]),-1)
            values=torch.cat((v[...,i:i+1,:].float(),torch.stack(u,-2)),dim=-2) if i else v[...,i:i+1,:].float()
            mean=(a[...,None]*values).sum(-2)
            energy=a.square().sum(-1,keepdim=True)*values.square().sum(-2)
            limit=energy.detach().clamp_min(0).sqrt()
            u.append(self.perturb(mean,energy-mean.square(),-limit,limit))
            past=torch.stack(u,-2)
            a=(c[...,i,None]-c[...,:i+1]).exp()*qk[...,i,:i+1]
            mean=(a[...,None]*past).sum(-2)
            energy=a.square().sum(-1,keepdim=True)*past.square().sum(-2)
            limit=energy.detach().clamp_min(0).sqrt()
            y.append(self.perturb(mean,energy-mean.square(),-limit,limit))
        return torch.stack(y,-2)

    def linear(self,layer,kind,x,weight,bias=None):
        # Deterministic expectation is ordinary linear algebra, not a
        # measured circuit. Use the optimized native GEMM at inference.
        if not self.noise:
            return F.linear(x,weight,bias)
        shape=x.shape
        a=x.reshape(-1,shape[-1])
        chunks=[]
        ae=a.float().square().sum(-1,keepdim=True)
        for w in weight.split(8192,dim=0):
            dot=F.linear(a,w).float()
            energy=ae*w.detach().float().square().sum(-1)[None,:]
            limit=energy.detach().clamp_min(0).sqrt()
            chunks.append(self.perturb(dot,energy-dot.square(),-limit,limit))
        y=torch.cat(chunks,-1).reshape(*shape[:-1],weight.shape[0])
        if bias is not None: y=y+bias.float()
        return y.to(x.dtype)

    def norm(self,layer,name,x,weight,eps):
        x32=x.float(); ms=x32.square().mean(-1,keepdim=True)
        scale=x32.abs().amax(-1,keepdim=True).square()
        if self.noise:
            # Actual circuit estimates scale^2 times a Bernoulli probability.
            ms=self.perturb(ms,ms*(scale-ms),torch.zeros_like(ms),scale)
            # One-count floor approximates rare zero-hit failures in the
            # differentiable surrogate only. Actual measured backend fails.
            ms=torch.maximum(ms,scale/self.shots)
        return (x32*torch.rsqrt(ms+eps)*(1.+weight.float())).to(x.dtype)

    def swiglu(self,layer,gate,up):
        g,u=gate.float(),up.float()
        hard=(g*16).round().clamp(-128,127)/16
        code=g+(hard-g).detach()
        p=code.sigmoid(); mean=g*u*p
        if self.noise:
            scale=g.abs().amax(-1,keepdim=True)*u.abs().amax(-1,keepdim=True)
            mean=self.perturb(mean,scale.square()*p-mean.square(),-scale,scale)
        return mean.to(gate.dtype)


@contextlib.contextmanager
def converted(model,bank,cal,backend,families=FAMILIES,*,full_layers=None,delta_layers=None,
              operator_layers=None,head_ids=None,final_norm=True,reference=False,arithmetic=None):
    """Same component wiring for emulation and measured inference.

    Untargeted mixers use the trained classical QCeNN bank, not native
    Qwen. Selection limits circuit execution only; all selected outputs
    use the calibrated weights. This context is not thread safe.
    """
    families=set(families)
    if not families<=set(FAMILIES): raise ValueError("Unknown operator family")
    full=list(bank.full if full_layers is None else full_layers) if "attention" in families else []
    delta=list(bank.delta if delta_layers is None else delta_layers) if "delta" in families else []
    ops=list(range(24) if operator_layers is None else operator_layers)
    if not set(full)<=set(bank.full) or not set(delta)<=set(bank.delta) or not set(ops)<=set(range(24)):
        raise ValueError("Invalid selected layer")
    layers=decoder_modules(model)
    saved=[]; calls={}; hits={}
    def hit(key): hits[key]=hits.get(key,0)+1
    def patch(module,fn):
        saved.append((module,module.forward)); module.forward=MethodType(fn,module)
    def norm_patch(module,i,name,key):
        if type(module).__name__!="Qwen3_5RMSNorm": raise RuntimeError("Unexpected norm semantics")
        def fn(m,x):
            hit(key)
            return cal.apply(key,backend.norm(i,name,x,m.weight,float(m.eps)))
        patch(module,fn)
    try:
        for i in ops:
            layer=layers[i]
            if "norm" in families:
                for name in ("input_layernorm","post_attention_layernorm"):
                    norm_patch(getattr(layer,name),i,name,f"{i}_{name}")
            if "mlp" in families:
                for name in ("gate_proj","up_proj","down_proj"):
                    module=getattr(layer.mlp,name)
                    if not isinstance(module,nn.Linear): raise RuntimeError("Unexpected projection type")
                    def linear(m,x,_i=i,_name=name):
                        key=f"{_i}_{_name}"; hit(key)
                        return cal.apply(key,backend.linear(_i,"mlp-"+_name,x,m.weight,m.bias))
                    patch(module,linear)
                def mlp(m,x,_i=i):
                    key=f"{_i}_swiglu"; hit(key)
                    return m.down_proj(cal.apply(key,backend.swiglu(_i,m.gate_proj(x),m.up_proj(x))))
                patch(layer.mlp,mlp)
        if "norm" in families and final_norm:
            norm_patch(model.model.language_model.norm,-1,"final-norm","final_norm")
        if "head" in families:
            head=model.get_output_embeddings()
            if not isinstance(head,nn.Linear): raise RuntimeError("Unexpected LM head")
            def head_forward(m,x):
                hit("lm_head")
                w,b=m.weight,m.bias
                if head_ids is not None:
                    ix=torch.as_tensor(head_ids,device=w.device)
                    w=w.index_select(0,ix); b=b.index_select(0,ix) if b is not None else None
                return cal.apply("lm_head",backend.linear(-1,"lm-head",x,w,b))
            patch(head,head_forward)
        with hybrid_kernel(model,bank,sorted(bank.full+bank.delta),calls,quantum_layers=full+delta,
                           attention_backend=backend.attention if full else None,
                           delta_backend=backend.delta_state if delta else None,
                           value_backend=backend.quantum_values if full else None,arithmetic=arithmetic):
            yield
        if any(calls.get(str(i),0)<1 for i in bank.full+bank.delta):
            raise RuntimeError("Missing mixer hook")
        expected=[]
        if "norm" in families:
            expected.extend(f"{i}_{name}" for i in ops for name in ("input_layernorm","post_attention_layernorm"))
            if final_norm: expected.append("final_norm")
        if "mlp" in families:
            expected.extend(f"{i}_{name}" for i in ops for name in ("gate_proj","up_proj","down_proj","swiglu"))
        if "head" in families: expected.append("lm_head")
        if any(hits.get(k,0)<1 for k in expected): raise RuntimeError("Missing operator hook")
    finally:
        for module,forward in reversed(saved): module.forward=forward


def load_state(model,root,device):
    from pathlib import Path
    import json
    from safetensors.torch import load_file
    root=Path(root)
    config=json.loads((root/"candidate.json").read_text())
    from .qwen35_fast_eval import sha256
    if config.get("format")!=1 or sha256(root/"candidate.safetensors")!=config["candidate_sha256"]:
        raise RuntimeError("Candidate tensor hash mismatch")
    bank=Bank(model,**config["bank_options"]).to(device)
    cal=Calibration(model).to(device)
    state=load_file(str(root/"candidate.safetensors"),device="cpu")
    bank.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("bank.")},strict=True)
    cal.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith("cal.")},strict=True)
    return bank,cal,config
