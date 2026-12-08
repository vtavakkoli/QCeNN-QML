"""V6.1 independent block conversion and differentiable integer QAT.

The scoped dispatch is derived from the existing QFull wiring, deliberately
leaving every unselected decoder block native. Training is classical
backpropagation through a quantized expectation/finite-shot surrogate.
Actual circuit sampling is a separate backend, not a training claim.
"""
import contextlib
import math
from types import MethodType
import torch
from torch import nn
import torch.nn.functional as F
from .qwen35_final import FAMILIES
from .qwen35_hybrid import module_map, hybrid_kernel
from .qwen35_extended import decoder_modules
from .qwen35_qfull import QFullBackend, NEW

VERSION="qcenn32-v6.1-independent-layer-distillation"
ALL_LAYERS=frozenset(range(24))

def checked_layers(layers):
    values=list(layers)
    target=set(values)
    if not target or len(target)!=len(values) or not target<=ALL_LAYERS:
        raise ValueError("Select unique decoder layers in 0..23")
    return target

def verify_scoped_routes(backend,target):
    target=checked_layers(target)
    keys=set(getattr(backend,"coverage",{})) | set(getattr(backend,"planned",{})) | set(getattr(backend,"integer_planned",{}))
    observed={int(k.split(":",1)[0]) for k in keys}
    if observed!=target:
        raise RuntimeError(f"Unexpected converted scope: {observed}; expected {target}")
    for i in target:
        for family in ("projection","mlp","normalization","residual"):
            if not any(k.startswith(f"{i}:{family}:") for k in keys):
                raise RuntimeError(f"Missing routed family {i}:{family}")
    return sorted(observed)

def block_quantize(x,block=8,bits=5):
    """STE matching V6.0 two-limb operand quantization, before digit lookup.
    For 5 bits the effective signed integer range is -480..480.
    Matrix multiplication of reconstructed operands is a classical proxy.
    """
    if block<1 or bits not in (4,5): raise ValueError("Invalid integer QAT policy")
    m=(1<<(bits-1))-1
    bound=m*(2*m+2)
    d=x.shape[-1]
    y=F.pad(x.float(),(0,(-d)%block)).reshape(*x.shape[:-1],-1,block)
    scale=y.detach().abs().amax(-1,keepdim=True)/bound
    safe=torch.where(scale>0,scale,torch.ones_like(scale))
    hard=(y/safe).round().clamp(-bound,bound)*safe
    return (y+(hard-y).detach()).flatten(-2)[...,:d]

class TrainBackend(QFullBackend):
    """V6.0-compatible integer quantization; classical sampled-noise proxy."""
    def __init__(self,*,integer_block=8,integer_bits=5,moment_shots=524288,**kwargs):
        super().__init__(families=NEW,**kwargs)
        self.integer_block=integer_block
        self.integer_bits=integer_bits
        self.moment_shots=moment_shots

    def linear(self,i,kind,x,weight,bias=None):
        family=("projection" if kind.startswith("projection-") else
                "adapter" if kind.startswith("adapter-") else
                "head" if kind=="lm-head" else "mlp")
        width=x.shape[-1]+int(bias is not None)
        self.route(i,family,kind,(x.numel()//x.shape[-1])*len(weight)*math.ceil(width/self.integer_block))
        a=x.float(); w=weight.float()
        if bias is not None:
            a=torch.cat((a,torch.ones_like(a[...,:1])),-1)
            w=torch.cat((w,bias.float()[:,None]),-1)
        return F.linear(block_quantize(a,self.integer_block,self.integer_bits),
                        block_quantize(w,self.integer_block,self.integer_bits)).to(x.dtype)

    def pair(self,i,family,kind,a,b):
        if family=="recurrence" and a.shape[-1]>1 and b.shape[-1]>1:
            a,b=torch.broadcast_tensors(a.float(),b.float())
            self.route(i,family,kind,a.numel()//a.shape[-1])
            return (block_quantize(a,self.integer_block,self.integer_bits)*
                    block_quantize(b,self.integer_block,self.integer_bits)).sum(-1)
        return super().pair(i,family,kind,a,b)

    def moments(self,i,family,kind,x):
        shots=self.shots
        try:
            self.shots=self.moment_shots
            return super().moments(i,family,kind,x)
        finally: self.shots=shots

    def delta_state(self,i,q,k,v,g,beta):
        # Even at zero noise, use explicit recurrence rather than the
        # triangular solve shortcut so integer recurrence QAT is active.
        planning=self.planning
        try:
            self.planning=True
            return super().delta_state(i,q,k,v,g,beta)
        finally: self.planning=planning


@contextlib.contextmanager
def scoped_converted(model,bank,cal,backend,target,*,arithmetic=None):
    """Native non-target mixers, MLPs and norms; no converted head or final norm."""
    target=checked_layers(target)
    families=set(FAMILIES)-{"head"}
    full=sorted(set(bank.full)&target)
    delta=sorted(set(bank.delta)&target)
    ops=sorted(target)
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
        with hybrid_kernel(model,bank,sorted(target),calls,quantum_layers=full+delta,
                           attention_backend=backend.attention if full else None,
                           delta_backend=backend.delta_state if delta else None,
                           value_backend=backend.quantum_values if full else None,arithmetic=arithmetic):
            yield
        if set(calls)!=set(map(str,target)) or any(calls.get(str(i),0)<1 for i in target):
            raise RuntimeError("Missing mixer hook")
        expected=[]
        if "norm" in families:
            expected.extend(f"{i}_{name}" for i in ops for name in ("input_layernorm","post_attention_layernorm"))
        if "mlp" in families:
            expected.extend(f"{i}_{name}" for i in ops for name in ("gate_proj","up_proj","down_proj","swiglu"))
        if any(hits.get(k,0)<1 for k in expected): raise RuntimeError("Missing operator hook")
    finally:
        for module,forward in reversed(saved): module.forward=forward



@contextlib.contextmanager
def scoped_qfull(model,bank,cal,backend,target):
    """Only the selected decoder blocks are converted. The rest remain native."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    target=checked_layers(target)
    full,delta=module_map(model); layers=decoder_modules(model)
    full={i:m for i,m in full.items() if i in target}
    delta={i:m for i,m in delta.items() if i in target}
    saved=[]
    def patch(module,name,fn):
        saved.append((module,name,getattr(module,name))); setattr(module,name,MethodType(fn,module))
    def linear(module,i,name):
        if not isinstance(module,nn.Linear): raise RuntimeError("Unexpected projection "+name)
        def fn(m,x): return backend.linear(i,"projection-"+name,x,m.weight,m.bias)
        patch(module,"forward",fn)
    def adapter(module,i,name):
        def fn(m,x):
            x=x.float()
            g=m.gain.clamp(-2,2).exp()[None,:,None,:]
            y=backend.mul(i,"adapter",name+"-gain",x,g)
            a=backend.linear(i,"adapter-"+name+"-a",x,m.a.T)
            b=backend.linear(i,"adapter-"+name+"-b",a,m.b.T)
            return backend.add(i,"adapter",name+"-sum",y,b)
        patch(module,"forward",fn)
    def quantizer(module,i,name):
        def fn(m,x):
            x=m.adapt(x)
            ms=backend.moments(i,"adapter",name+"-moment",x)
            den=backend.add(i,"adapter",name+"-epsilon",ms,torch.full_like(ms,1e-8)).clamp_min(1e-8)
            scale=m.log_clip.clamp(math.log(.5),math.log(8.)).exp()[None,:,None,None]/m.levels
            inv=backend.function(i,"adapter",name+"-inverse-root","rsqrt",den)
            u=backend.mul(i,"adapter",name+"-normalize",x,inv)
            u=backend.mul(i,"adapter",name+"-divide-step",u,1./scale).clamp(-m.levels,m.levels)
            hard=u.round(); hard=hard+(u-u.detach()) if torch.is_grad_enabled() else hard
            rms=backend.function(i,"adapter",name+"-sqrt","sqrt",den)
            step=backend.mul(i,"adapter",name+"-step",rms,scale)
            return backend.mul(i,"adapter",name+"-dequantize",hard,step)
        patch(module,"forward",fn)
    try:
        if backend.enabled("projection"):
            for i,m in full.items():
                for name in ("q_proj","k_proj","v_proj","o_proj"): linear(getattr(m,name),i,name)
            for i,m in delta.items():
                for name in ("in_proj_qkv","in_proj_z","in_proj_b","in_proj_a","out_proj"): linear(getattr(m,name),i,name)
        if backend.enabled("adapter"):
            for i,m in bank.layers.items():
                if int(i) not in target: continue
                for name in ("q","k"):
                    quantizer(getattr(m,name),int(i),name)
                    adapter(getattr(m,name).adapt,int(i),name+"-adapt")
                adapter(m.out,int(i),"out-adapt")
            def apply(m,key,y):
                idx=-1 if key in ("final_norm","lm_head") else int(key.split("_")[0])
                return backend.mul(idx,"adapter","calibration-"+key,y,m.gains[key].clamp(-1.,1.).exp()).to(y.dtype)
            patch(cal,"apply",apply)
        if backend.enabled("normalization"):
            for i,m in full.items():
                for name in ("q_norm","k_norm"):
                    def fn(n,x,_i=i,_name=name):
                        return backend.normalized(_i,_name,x,float(n.eps),1.+n.weight.float()).to(x.dtype)
                    patch(getattr(m,name),"forward",fn)
        if backend.enabled("normalization") or backend.enabled("gates"):
            for i,m in delta.items():
                def gated(n,x,z,_i=i):
                    dtype=x.dtype
                    if backend.enabled("normalization"):
                        # Native gated RMSNorm weight is one-centered directly,
                        # and the cast to input dtype precedes gate multiplication.
                        ms=backend.moments(_i,"normalization","delta-gated-moment",x)
                        den=backend.add(_i,"normalization","delta-gated-eps",ms,torch.full_like(ms,float(n.variance_epsilon))).clamp_min(float(n.variance_epsilon))
                        inv=backend.function(_i,"normalization","delta-gated-inverse-root","rsqrt",den)
                        x=backend.mul(_i,"normalization","delta-gated-rescale",x,inv).to(dtype)
                        x=backend.mul(_i,"normalization","delta-gated-weight",x,n.weight).to(dtype)
                    else:
                        x=n.weight*(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+n.variance_epsilon)).to(dtype)
                    if backend.enabled("gates"):
                        s=backend.function(_i,"gates","delta-output-sigmoid","sigmoid",z)
                        gate=backend.mul(_i,"gates","delta-output-silu",z,s)
                        return backend.mul(_i,"gates","delta-output-gate",x,gate).to(dtype)
                    return (x*F.silu(z.float())).to(dtype)
                patch(m.norm,"forward",gated)
        if backend.enabled("rope") or backend.enabled("gates"):
            for i,m in full.items():
                def attention(m,hidden_states,position_embeddings,attention_mask,cache=None,_i=i,**kw):
                    if cache is not None or kw.get("past_key_values") is not None: raise ValueError("QFull cache unsupported")
                    shape=hidden_states.shape[:-1]; hs=(*shape,-1,m.head_dim)
                    q,gate=torch.chunk(m.q_proj(hidden_states).view(*shape,-1,m.head_dim*2),2,dim=-1)
                    gate=gate.reshape(*shape,-1)
                    q=m.q_norm(q.reshape(hs)).transpose(1,2)
                    k=m.k_norm(m.k_proj(hidden_states).view(hs)).transpose(1,2)
                    v=m.v_proj(hidden_states).view(hs).transpose(1,2)
                    cos,sin=position_embeddings
                    if backend.enabled("rope"):
                        def rotate(x,name):
                            d=cos.shape[-1]; rot=x[...,:d]
                            a=torch.stack((rot,native.rotate_half(rot)),-1)
                            w=torch.stack((cos[:,None],sin[:,None]),-1)
                            y=backend.pair(_i,"rope","rope-"+name,a,w).to(x.dtype)
                            return torch.cat((y,x[...,d:]),-1)
                        q,k=rotate(q,"query"),rotate(k,"key")
                    else: q,k=native.apply_rotary_pos_emb(q,k,cos,sin)
                    out,weights=native.eager_attention_forward(m,q,k,v,attention_mask,
                        scaling=m.scaling,dropout=0.,**kw)
                    out=out.reshape(*shape,-1).contiguous()
                    if backend.enabled("gates"):
                        p=backend.function(_i,"gates","attention-gate-sigmoid","sigmoid",gate)
                        out=backend.mul(_i,"gates","attention-output-gate",out,p).to(out.dtype)
                    else: out=out*torch.sigmoid(gate)
                    return m.o_proj(out),weights
                patch(m,"forward",attention)
        if backend.enabled("residual"):
            for i,m in enumerate(layers):
                if i not in target: continue
                def decoder(m,hidden_states,position_embeddings,attention_mask=None,position_ids=None,cache=None,_i=i,**kw):
                    x=hidden_states
                    h=m.input_layernorm(x)
                    if m.block_type=="linear_attention":
                        h=m.linear_attn(hidden_states=h,cache=cache,attention_mask=attention_mask,**kw)
                    else:
                        h,_=m.self_attn(hidden_states=h,position_embeddings=position_embeddings,attention_mask=attention_mask,
                                        position_ids=position_ids,cache=cache,**kw)
                    x=backend.add(_i,"residual","mixer-residual",x,h).to(x.dtype)
                    h=m.mlp(m.post_attention_layernorm(x))
                    return backend.add(_i,"residual","mlp-residual",x,h).to(x.dtype)
                patch(m,"forward",decoder)
        with scoped_converted(model,bank,cal,backend,target,arithmetic=backend if backend.families else None):
            yield
    finally:
        for module,name,fn in reversed(saved): setattr(module,name,fn)

