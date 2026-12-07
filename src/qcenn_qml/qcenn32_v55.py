"""V5.5 precision diagnostics and alternative sampled arithmetic.

Full coverage remains a separate goal: partial scopes are explicitly labelled.
Block overlap sums are classical readout aggregation, not coherent quantum MACs.
"""
import math
import contextlib
import numpy as np
import torch
import torch.nn.functional as F

from .qcenn32_v54 import ParallelMeasured,V54Backend
from .qwen35_extended import decoder_modules

VERSION="qcenn32-v5.5-precision-study"

def shots_for(kind,args):
    dense=(kind=="lm-head" or kind.startswith("projection-") or
           (kind.startswith("mlp-") and kind.endswith("_proj")) or kind.startswith("adapter-"))
    critical=(kind in ("delta-output-gate","mlp-swiglu-product","attention-output-gate",
                       "recurrent-qk","recurrent-kk","recurrent-read-coeff","recurrent-write-decay",
                       "recurrent-write-beta") or kind.endswith(("-moment","-inverse-root","-epsilon","-eps","-sqrt")))
    if dense and args.dense_shots: return args.dense_shots
    if critical and args.critical_shots: return args.critical_shots
    return args.shots

def pow2_scale(x):
    """Independent dyadic bounds, without computing the target product."""
    a=x.detach().to(device='cpu', dtype=torch.float32).contiguous().abs()
    m,e=torch.frexp(a)
    return torch.where(a==0,torch.zeros_like(a),torch.ldexp(torch.ones_like(a),e-(m==.5).int()))

class PrecisionMeasured(ParallelMeasured):
    def _parallel(self,layer,kind,op,jobs):
        orig=self.args.shots
        self.args.shots=shots_for(kind,self.args)
        try:
            return super()._parallel(layer,kind,op,jobs)
        finally:
            self.args.shots=orig

    def full_linear(self,layer,kind,x,weight,bias,call):
        block=self.args.dense_block
        if not block or block>=x.shape[-1]+int(bias is not None):
            return super().full_linear(layer,kind,x,weight,bias,call)
        a=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        w=weight.detach().float().cpu().numpy()
        if bias is not None:
            a=np.concatenate((a,np.ones((len(a),1),np.float32)),axis=-1)
            w=np.concatenate((w,bias.detach().float().cpu().numpy()[:,None]),axis=-1)
        n=len(a)*len(w)
        out=np.zeros(n,np.float64)
        for off in range(0,a.shape[-1],block):
            for start in range(0,n,self.args.batch_circuits):
                jobs=[]
                for idx in range(start,min(n,start+self.args.batch_circuits)):
                    i,j=divmod(idx,len(w))
                    jobs.append(((call,i,j,off),a[i,off:off+block],w[j,off:off+block]))
                out[start:start+len(jobs)]+=np.asarray(self.measure(layer,kind,jobs))
        y=torch.from_numpy(out.astype(np.float32).reshape(*x.shape[:-1],len(w))).to(x.device).to(x.dtype)
        self.compare(layer,kind,y,F.linear(x,weight,bias))
        return y

class V55Backend(V54Backend):
    def __init__(self,*,precision,**kwargs):
        super().__init__(**kwargs)
        self.precision=precision
        if precision.experiment=="full" and precision.prefix_layers<24:
            self.measure_layers=set(range(precision.prefix_layers))

    def linear(self,i,kind,x,weight,bias=None):
        if self.mode!="full": return super().linear(i,kind,x,weight,bias)
        family="projection" if kind.startswith("projection-") else "adapter" if kind.startswith("adapter-") else "head" if kind=="lm-head" else "mlp"
        width=x.shape[-1]+int(bias is not None)
        block=self.precision.dense_block
        n=(x.numel()//x.shape[-1])*len(weight)*(math.ceil(width/block) if block else 1)
        if self.route(i,family,kind,n):
            return self.measured.full_linear(i,kind,x,weight,bias,self.call_id)
        return F.linear(x,weight,bias)

    def mul(self,i,family,kind,a,b):
        if self.precision.product_scale=="row":
            return super().mul(i,family,kind,a,b)
        a,b=torch.broadcast_tensors(a.float(),b.float())
        if self.route(i,family,kind,a.numel()):
            y=self.measured.products(i,kind,a,b,pow2_scale(a),pow2_scale(b),self.call_id).to(a.device)
            self.measured.compare(i,kind,y,a*b)
            return y
        return a*b

@contextlib.contextmanager
def capture_layers(model):
    data={}
    def hook(i):
        def fn(m,inputs,out):
            x=out[0] if isinstance(out,(tuple,list)) else out
            if not torch.is_tensor(x): raise RuntimeError("Unexpected decoder output")
            data[str(i)]=x.detach().float().cpu().clone()
        return fn
    handles=[m.register_forward_hook(hook(i)) for i,m in enumerate(decoder_modules(model))]
    try: yield data
    finally:
        for h in handles: h.remove()

def hidden_errors(actual,ref):
    if actual.keys()!=ref.keys(): raise RuntimeError("Missing layer output")
    return {i:float((x.double()-ref[i].double()).norm()/ref[i].double().norm().clamp_min(1e-30))
            for i,x in actual.items()}
