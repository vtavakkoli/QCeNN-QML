"""Quantization-aware QCeNN hybrid token mixers for Qwen3.5.

Replaces all six softmax attention kernels and all eighteen gated delta cores.
Original Q/K/V projections, conv, RoPE, output gates, residuals and MLPs are
frozen. The new delta core is an independent chunked matrix-state recurrence.
This is differentiable classical emulation; no measured quantum circuits.
"""
import argparse
import contextlib
import json
import math
import random
from pathlib import Path
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

from .qwen35_attention import MODEL, allowed_mask, save_report
from .qwen35_fast_eval import load_model, calibration_windows, logits, check_calls


def unit(x):
    return x * (x.square().sum(-1, keepdim=True)+1e-6).rsqrt()


def delta_scan(q,k,v,g,beta,chunk=32,initial_state=None):
    """Independent causal delta recurrence, vectorized within bounded chunks.

    Layout B,H,T,D; g,beta B,H,T. Each chunk solves for beta-weighted
    innovations in a unit-lower-triangular system, then reads/updates state.
    No native delta kernel is called. State and solve are float32.
    """
    q,k,v,g,beta=[x.float() for x in (q,k,v,g,beta)]
    if q.shape!=k.shape or q.shape[:3]!=v.shape[:3] or g.shape!=q.shape[:3] or beta.shape!=g.shape:
        raise ValueError("Invalid grouped delta dimensions")
    if chunk<1:
        raise ValueError("chunk must be positive")
    b,h,t,d=q.shape
    state=q.new_zeros(b,h,d,v.shape[-1]) if initial_state is None else initial_state.float()
    outputs=[]
    for start in range(0,t,chunk):
        sl=slice(start,min(start+chunk,t))
        qc,kc,vc=q[:,:,sl],k[:,:,sl],v[:,:,sl]
        bc=beta[:,:,sl,None]
        c=g[:,:,sl].cumsum(-1)
        n=qc.shape[-2]
        lower=torch.ones(n,n,device=q.device,dtype=torch.bool).tril()
        diff=c[..., :,None]-c[...,None,:]
        decay=torch.where(lower,diff,-torch.inf).exp()
        base=c.exp()[...,None]
        system=(kc@kc.transpose(-1,-2)*decay*bc).tril(-1)
        system=system+torch.eye(n,device=q.device,dtype=q.dtype)
        rhs=bc*(vc-(kc@state)*base)
        u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True)
        outputs.append((qc@state)*base+(qc@kc.transpose(-1,-2)*decay)@u)
        state=state*base[:,:,-1:,:]+kc.transpose(-1,-2)@(u*decay[...,-1,:,None])
    return torch.cat(outputs,dim=-2),state


class Adapter(nn.Module):
    """Per-head diagonal gain plus layer-shared low rank feature correction."""
    def __init__(self,heads,dim,rank):
        super().__init__()
        self.gain=nn.Parameter(torch.zeros(heads,dim))
        self.a=nn.Parameter(torch.randn(dim,rank)*.02)
        self.b=nn.Parameter(torch.zeros(rank,dim))

    def forward(self,x):
        x=x.float()
        gain=self.gain.clamp(-2,2).exp()[None,:,None,:]
        return x*gain+(x@self.a)@self.b


class Quantizer(nn.Module):
    """Signed integer fake quantization with RMS scaling and learned clipping.

    The exact forward uses integer levels times a per-vector scale. The
    straight-through surrogate is used only for the backward pass.
    """
    def __init__(self,heads,dim,rank,bits):
        super().__init__()
        self.adapt=Adapter(heads,dim,rank)
        self.log_clip=nn.Parameter(torch.full((heads,),math.log(1.5 if bits==2 else 3.)))
        self.levels=2**(bits-1)-1

    def forward(self,x):
        x=self.adapt(x)
        rms=(x.square().mean(-1,keepdim=True)+1e-8).sqrt()
        step=rms*self.log_clip.clamp(math.log(.5),math.log(8.)).exp()[None,:,None,None]/self.levels
        u=(x/step).clamp(-self.levels,self.levels)
        hard=u.round()
        return (hard+(u-u.detach()) if torch.is_grad_enabled() else hard)*step


class Mixer(nn.Module):
    def __init__(self,heads,kdim,vdim,rank,bits,kind):
        super().__init__()
        self.kind=kind
        self.q=Quantizer(heads,kdim,rank,bits)
        self.k=Quantizer(heads,kdim,rank,bits)
        self.out=Adapter(heads,vdim,rank)
        if kind=="full":
            self.log_temp=nn.Parameter(torch.zeros(heads))
        else:
            self.beta_bias=nn.Parameter(torch.zeros(heads))
            self.log_decay=nn.Parameter(torch.zeros(heads))


def module_map(model):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    full={m.layer_idx:m for m in model.modules() if isinstance(m,native.Qwen3_5Attention)}
    delta={m.layer_idx:m for m in model.modules() if isinstance(m,native.Qwen3_5GatedDeltaNet)}
    if len(full)!=6 or len(delta)!=18 or set(full)&set(delta) or set(full)|set(delta)!=set(range(24)):
        raise ValueError(f"Expected 6 full and 18 delta token mixers, got {sorted(full)}, {sorted(delta)}")
    return full,delta


class Bank(nn.Module):
    def __init__(self,model,bits=4,rank=8,cap=16.,chunk=32):
        super().__init__()
        self.bits,self.rank,self.cap,self.chunk=bits,rank,cap,chunk
        full,delta=module_map(model)
        cfg=model.config.text_config
        self.full=sorted(full); self.delta=sorted(delta)
        self.layers=nn.ModuleDict()
        for i in self.full:
            self.layers[str(i)]=Mixer(cfg.num_attention_heads,cfg.head_dim,cfg.head_dim,rank,bits,"full")
        for i in self.delta:
            m=delta[i]
            self.layers[str(i)]=Mixer(m.num_v_heads,m.head_k_dim,m.head_v_dim,rank,bits,"delta")

    def options(self):
        return dict(bits=self.bits,rank=self.rank,cap=self.cap,chunk=self.chunk)


@contextlib.contextmanager
def hybrid_kernel(model,bank,layers,calls,control=False,*,quantum_layers=(),attention_backend=None,delta_backend=None,softmax_backend=None,value_backend=None,arithmetic=None):
    """Patch the targeted token mixers, with no native fallback for them.

    Control bypasses quantization and adapters but uses the independent delta
    recurrence. Cache and padded batches deliberately unsupported.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    full,delta=module_map(model)
    target=set(layers)
    if not target<=set(full)|set(delta):
        raise ValueError("Unknown token mixer")
    measured=set(quantum_layers)
    if not measured<=target or (measured and control):
        raise ValueError("Measured layers must be active quantized layers")
    if measured & set(full) and attention_backend is None:
        raise ValueError("Missing measured attention backend")
    if measured & set(delta) and delta_backend is None:
        raise ValueError("Missing measured delta backend")
    original=native.eager_attention_forward
    saved={}
    def hit(i):
        calls[str(i)]=calls.get(str(i),0)+1

    def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        i=module.layer_idx
        if i not in target:
            return original(module,query,key,value,attention_mask,scaling=scaling,dropout=dropout,**kwargs)
        if module.training or dropout:
            raise RuntimeError("Frozen backbone required")
        hit(i)
        m=bank.layers[str(i)]
        k=native.repeat_kv(key,module.num_key_value_groups)
        v=native.repeat_kv(value,module.num_key_value_groups)
        allowed=allowed_mask(query,k,attention_mask)
        if control:
            scores=(query@k.transpose(-1,-2)*scaling).float()
        else:
            q,k=m.q(query),m.k(k)
            dots=attention_backend(i,q,k,allowed) if i in measured else q@k.transpose(-1,-2)
            factor=scaling/m.log_temp.clamp(-3,3).exp()[None,:,None,None]
            scores=((dots*scaling/m.log_temp.clamp(-3,3).exp()[None,:,None,None]) if arithmetic is None else arithmetic.score_scale(i,dots,factor)).clamp(max=bank.cap)
        if i in measured and value_backend is not None:
            out,w=value_backend(i,scores,v,allowed)
            out,w=out.to(v.dtype),w.to(v.dtype)
        else:
            if i in measured and softmax_backend is not None:
                w=softmax_backend(i,scores,allowed).to(v.dtype)
            else:
                w=scores.masked_fill(~allowed,-torch.inf).softmax(-1).to(v.dtype)
            out=w@v
        if not control:
            out=m.out(out).to(v.dtype)
        return out.transpose(1,2).contiguous(),w.to(query.dtype)

    def delta_forward(module,hidden_states,cache=None,attention_mask=None,**kwargs):
        if cache is not None or kwargs.get("cache_params") is not None or kwargs.get("past_key_values") is not None:
            raise ValueError("Hybrid delta cache is not implemented")
        if attention_mask is not None and not bool(torch.all(attention_mask==1)):
            raise ValueError("Only unpadded sequences are supported")
        if module.activation!="silu":
            raise ValueError("Expected SiLU delta convolution")
        i=module.layer_idx
        hit(i)
        m=bank.layers[str(i)]
        b,t,_=hidden_states.shape
        # Keep pretrained input projections, causal convolution, and gates.
        qkv=module.in_proj_qkv(hidden_states).transpose(1,2)
        qkv=(F.silu(module.conv1d(qkv)[...,:t]) if arithmetic is None else arithmetic.delta_conv(i,module.conv1d,qkv,t)).transpose(1,2)
        q,k,v=torch.split(qkv,[module.key_dim,module.key_dim,module.value_dim],dim=-1)
        q=q.reshape(b,t,module.num_k_heads,module.head_k_dim).transpose(1,2)
        k=k.reshape(b,t,module.num_k_heads,module.head_k_dim).transpose(1,2)
        v=v.reshape(b,t,module.num_v_heads,module.head_v_dim).transpose(1,2)
        groups=module.num_v_heads//module.num_k_heads
        if module.num_k_heads*groups!=module.num_v_heads:
            raise ValueError("Unsupported grouped delta heads")
        q,k=q.repeat_interleave(groups,dim=1),k.repeat_interleave(groups,dim=1)
        beta=module.in_proj_b(hidden_states).float().transpose(1,2)
        a=module.in_proj_a(hidden_states).float()
        g=((-module.A_log.float().exp()*F.softplus(a+module.dt_bias.float())) if arithmetic is None else arithmetic.delta_decay(i,a,module.A_log,module.dt_bias)).transpose(1,2)
        if not control:
            q,k=m.q(q),m.k(k)
            if arithmetic is None:
                beta=beta+m.beta_bias[None,:,None]
                g=g*m.log_decay.clamp(-3,3).exp()[None,:,None]
            else:
                beta=arithmetic.delta_beta_bias(i,beta,m.beta_bias[None,:,None])
                g=arithmetic.delta_decay_scale(i,g,m.log_decay.clamp(-3,3).exp()[None,:,None])
        # Normalize the quantized direction; keeps rank-one update contractive
        # for beta in [0,1] and decay <=1, avoiding uncontrolled state growth.
        if arithmetic is None:
            q=unit(q.float())/math.sqrt(module.head_k_dim)
            k=unit(k.float())
            beta=beta.sigmoid()
        else:
            q=arithmetic.unit(i,"query",q.float(),1/math.sqrt(module.head_k_dim))
            k=arithmetic.unit(i,"key",k.float(),1.)
            beta=arithmetic.delta_beta(i,beta)
        if i in measured:
            out=delta_backend(i,q,k,v,g,beta)
        else:
            out,_=delta_scan(q,k,v,g,beta,bank.chunk)
        if not control:
            out=m.out(out)
        out=out.to(hidden_states.dtype).transpose(1,2).contiguous()
        z=module.in_proj_z(hidden_states).reshape(-1,module.head_v_dim)
        out=module.norm(out.reshape(-1,module.head_v_dim),z)
        return module.out_proj(out.reshape(b,t,-1))

    native.eager_attention_forward=attention
    try:
        for i,module in delta.items():
            if i in target:
                saved[i]=module.forward
                module.forward=MethodType(delta_forward,module)
        yield
    finally:
        native.eager_attention_forward=original
        for i,forward in saved.items():
            delta[i].forward=forward


def save_bank(path,bank,model_name,revision,metrics):
    tmp=path.with_suffix(".tmp")
    torch.save({"format":1,"model":model_name,"revision":revision,"options":bank.options(),
                "metrics":metrics,"state":{k:v.detach().cpu() for k,v in bank.state_dict().items()}},tmp)
    tmp.replace(path)


def load_bank(model,path,model_name,revision,device):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["format"]!=1 or ck["model"]!=model_name or ck["revision"]!=revision:
        raise ValueError("Hybrid checkpoint/model mismatch")
    bank=Bank(model,**ck["options"]).to(device)
    bank.load_state_dict(ck["state"],strict=True)
    bank.requires_grad_(False)
    return bank.eval()


def schedule(step,steps,high,low,power=1.):
    """Cosine decay; power > 1 delays the decay without changing endpoints."""
    if steps==1:
        return high
    progress=((step-1)/(steps-1))**power
    return low+(high-low)*.5*(1+math.cos(math.pi*progress))


def phase_rates(args):
    return {"full":(args.lr_start,args.lr_end,1.),
            "delta":(args.delta_lr_start,args.delta_lr_end,args.delta_lr_power),
            "joint":(args.lr_end,args.lr_end,1.)}


def train(args):
    from .recurrent_mnist import provenance
    directory=Path(args.output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    tok,model,rev,_,_=load_model(args)
    windows,manifest=calibration_windows(tok,args)
    bank=Bank(model,args.bits,args.rank,args.cap,args.chunk).to(args.device)
    all_layers=sorted(bank.full+bank.delta)
    report={"experiment":"qwen35_qcenn_hybrid_distillation","status":"RUNNING",
            "model":args.model,"revision":rev,"source":provenance(),"configuration":vars(args),
            "dataset_manifest":manifest,"full_layers":bank.full,"delta_layers":bank.delta,
            "trainable_parameters":sum(p.numel() for p in bank.parameters()),
            "pretrained_weights_frozen":True,"classical_probability_emulation":True,
            "measured_quantum_circuits":0,"history":[],"stage_best":{},
            "phase_learning_rates":{name:{"start":high,"end":low,"cosine_power":power}
                                    for name,(high,low,power) in phase_rates(args).items()}}
    save_report(directory,report)
    def forward(ids,layers,control=False):
        calls={}
        with hybrid_kernel(model,bank,layers,calls,control=control):
            out=logits(model,ids)[:-1].log_softmax(-1)
        check_calls(layers,calls)
        return out
    def loss(window,layers,control=False):
        ids=torch.tensor([window],device=args.device)
        with torch.no_grad():
            teacher=logits(model,ids)[:-1].log_softmax(-1)
        student=forward(ids,layers,control)
        kl=(teacher.exp()*(teacher-student)).sum(-1).mean()
        targets=ids[0,1:,None]
        nll=-student.gather(-1,targets).mean()
        bnll=-teacher.gather(-1,targets).mean()
        agree=(teacher.argmax(-1)==student.argmax(-1)).float().mean()
        return kl+args.nll_weight*nll,kl,nll-bnll,agree
    @torch.no_grad()
    def validate(stage,step,layers,control=False):
        vals=[loss(w,layers,control)[1:] for w in windows["validation"]]
        means=[sum(float(v[j]) for v in vals)/len(vals) for j in range(3)]
        if not all(math.isfinite(x) for x in means):
            raise RuntimeError("Nonfinite validation")
        row={"stage":stage,"step":step,"layers":list(layers),"validation_kl":means[0],
             "validation_delta_nll":means[1],"validation_agreement":means[2]}
        report["history"].append(row)
        print("VALIDATION",json.dumps(row),flush=True)
        save_report(directory,report)
        return row
    try:
        parity=validate("float-control",0,all_layers,True)
        report["float_control"]=parity
        if abs(parity["validation_delta_nll"])>.02 or parity["validation_kl"]>.02 or parity["validation_agreement"]<.95:
            raise RuntimeError("Independent floating-point recurrence failed parity gate; inspect before quantized training")
        initial=validate("initial-all",0,all_layers)
        save_bank(directory/"initial.pt",bank,args.model,rev,initial)
        global_best=initial
        save_bank(directory/"trained.pt",bank,args.model,rev,initial)
        # Each phase selects the lowest KL on the validation split. The final
        # phase starts from the best preceding checkpoint, not the last step.
        phases=[("full",bank.full,bank.full,args.full_steps),
                ("delta",all_layers,bank.delta,args.delta_steps),
                ("joint",all_layers,all_layers,args.joint_steps)]
        rates=phase_rates(args)
        rng=random.Random(args.seed)
        order=list(range(args.train_windows))
        for stage,layers,trainable,steps in phases:
            high,low,power=rates[stage]
            for i,m in bank.layers.items():
                m.requires_grad_(int(i) in trainable)
            params=[p for p in bank.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=high,weight_decay=0.)
            best=validate(stage,0,layers)
            path=directory/(stage+"-best.pt")
            save_bank(path,bank,args.model,rev,best)
            report["stage_best"][stage]=best
            stale=0
            for step in range(1,steps+1):
                lr=schedule(step,steps,high,low,power)
                for group in opt.param_groups:
                    group["lr"]=lr
                if (step-1)%len(order)==0:
                    rng.shuffle(order)
                window=windows["train"][order[(step-1)%len(order)]]
                opt.zero_grad(set_to_none=True)
                objective,kl,dnll,agree=loss(window,layers)
                if not torch.isfinite(objective):
                    raise RuntimeError("Nonfinite hybrid objective")
                objective.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                    raise RuntimeError("Missing or nonfinite hybrid gradient")
                torch.nn.utils.clip_grad_norm_(params,1.)
                opt.step()
                if step%args.log_every==0 or step==1:
                    print("TRAIN",stage,step,"lr",lr,"KL",float(kl.detach()),
                          "delta_nll",float(dnll.detach()),flush=True)
                if step%args.eval_every==0 or step==steps:
                    row=validate(stage,step,layers)
                    if row["validation_kl"]<best["validation_kl"]-1e-6:
                        best=row
                        save_bank(path,bank,args.model,rev,best)
                        report["stage_best"][stage]=best
                        stale=0
                    else:
                        stale+=1
                    save_report(directory,report)
                    if args.patience and stale>=args.patience:
                        print("EARLY_STOP",stage,step,flush=True)
                        break
            bank.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
            report.setdefault("completed_steps",{})[stage]=step
            combined=validate(stage+"-all",best["step"],all_layers)
            if combined["validation_kl"]<global_best["validation_kl"]:
                global_best=combined
                save_bank(directory/"trained.pt",bank,args.model,rev,combined)
        bank.load_state_dict(torch.load(directory/"trained.pt",map_location="cpu",weights_only=True)["state"])
        final=validate("final-all",0,all_layers)
        report["selected_checkpoint"]=global_best
        report["final_validation"]=final
        save_bank(directory/"trained.pt",bank,args.model,rev,final)
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"
        report["error"]=str(e)
        raise
    finally:
        save_report(directory,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--revision")
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bits",type=int,choices=[2,3,4,8],default=4)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--cap",type=float,default=16.)
    p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--full-steps",type=int,default=2000)
    p.add_argument("--delta-steps",type=int,default=3000)
    p.add_argument("--joint-steps",type=int,default=5000)
    p.add_argument("--train-windows",type=int,default=4096)
    p.add_argument("--val-windows",type=int,default=64)
    p.add_argument("--seq-len",type=int,default=128)
    p.add_argument("--lr-start",type=float,default=.01)
    p.add_argument("--lr-end",type=float,default=.0005)
    p.add_argument("--delta-lr-start",type=float,default=.1)
    p.add_argument("--delta-lr-end",type=float,default=.005)
    p.add_argument("--delta-lr-power",type=float,default=1.5,
                   help="Cosine progress exponent; >1 delays DeltaNet LR decay")
    p.add_argument("--eval-every",type=int,default=250)
    p.add_argument("--log-every",type=int,default=25)
    p.add_argument("--patience",type=int,default=5,help="Nonimproving validation checkpoints; 0 disables")
    p.add_argument("--nll-weight",type=float,default=.1)
    p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    if min(a.threads,a.rank,a.chunk,a.full_steps,a.delta_steps,a.joint_steps,a.train_windows,
           a.val_windows,a.eval_every,a.log_every)<1 or a.seq_len<2 or a.patience<0 or not 0<a.lr_end<=a.lr_start or not 0<a.delta_lr_end<=a.delta_lr_start<math.inf or not 0<a.delta_lr_power<math.inf or a.cap<=0 or a.nll_weight<0:
        p.error("Invalid training settings")
    train(a)


if __name__=="__main__":
    main()
