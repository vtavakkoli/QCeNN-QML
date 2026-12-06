"""V4.2 full-width streaming numerical target for reversible synthesis.

This is NOT a quantum simulator. Tensor operations are explicit deterministic
macro functions on classical tensors; lowering the complete macro graph into
a coherent circuit is not implemented. No native model/mixer forward is used.
The only native helper is the static RoPE coefficient generator.
"""
import math
from collections import Counter
import torch
import torch.nn.functional as F

from .qwen35_hybrid import module_map
from .qwen35_extended import decoder_modules

VERSION="qcoherent-full-width-target-v4.3"


class StaticArithmetic:
    """Immutable offline register scales, optionally channel/head resolved.

    Classical FP32 macro evaluation, not a quantum backend. Mixed bit widths
    control rounding only. Wide accumulator/nonlinear gate lowering remains
    a separate task; no runtime re-estimation of activation scales.
    """
    def __init__(self,bits=16,mode="calibrate",scales=None,headroom=1.1,*,
                 scale_mode="tensor",critical_bits=None,scale_format="linear",
                 diagnostics=True):
        if not 8<=bits<=24 or mode not in ("calibrate","fixed","float"):
            raise ValueError("Invalid arithmetic format")
        if not math.isfinite(headroom) or headroom<1: raise ValueError("Headroom")
        if scale_mode not in ("tensor","channel") or scale_format not in ("linear","pow2"):
            raise ValueError("Invalid scale mode/format")
        if critical_bits is not None and not bits<=critical_bits<=24:
            raise ValueError("Critical width must be >= default and <=24")
        self.bits=bits; self.mode=mode; self.headroom=headroom
        self.scale_mode=scale_mode; self.scale_format=scale_format
        self.critical_bits=bits if critical_bits is None else critical_bits
        self.diagnostics=diagnostics
        self.limit=(1<<(bits-1))-1
        self.scales=dict(scales or {}); self.peaks={}; self.calls=Counter(); self.words=Counter()
        self.saturated={}; self.rounded={}; self.shapes={}; self.widths={}; self._device_scales={}
        if mode=="fixed" and not self.scales: raise ValueError("Frozen scales required")

    def width(self,name):
        # Higher precision on cancellation, denominator, normalization,
        # recurrence and probability operations. No float bypass.
        critical=(".square",".moment",".epsilon",".inverse_root",".sqrt",
                  ".normalize",".rescale",".sum",".step",".divide",".dequantize",
                  ".softmax_gap",".score_scale",".softmax",".exp",".state",
                  ".aged",".predict",".innovation",".beta_write",".outer",
                  ".read",".residual1",".residual2",".conv_product",".conv_sum")
        return self.critical_bits if name.endswith(critical) else self.bits

    def _peak(self,name,x):
        if self.scale_mode=="tensor" or x.ndim==0 or name.startswith("lm_head"):
            return x.detach().abs().amax()
        # Context positions and convolution history are variable-length axes.
        # Reduce them instead of tying the calibrated scale to one prefix.
        varying=(name.startswith(tuple(str(i)+".attention." for i in range(24))) and
                 name.endswith((".score",".score_scale",".softmax_gap",".exp",".sum",".softmax")))
        if varying or name.endswith(".conv_product"):
            return x.detach().abs().amax(-1,keepdim=True) if x.ndim>=2 else x.detach().abs().amax()
        if x.ndim<=2:
            return x.detach().abs()
        # Delta state is [head,key,value]; retain head/value, reduce key.
        return x.detach().abs().amax(dim=tuple(range(1,x.ndim-1)),keepdim=True)

    def __call__(self,name,x):
        x=x.float()
        self.calls[name]+=1; self.words[name]+=x.numel()
        shape=tuple(x.shape); old=self.shapes.get(name)
        if old is None or math.prod(shape)>math.prod(old): self.shapes[name]=shape
        bits=self.width(name); self.widths[name]=bits; limit=(1<<(bits-1))-1
        if self.mode=="float": return x
        if self.mode=="calibrate":
            p=self._peak(name,x)
            if name in self.peaks and self.peaks[name].shape!=p.shape:
                raise RuntimeError("Calibration scale shape changed: "+name)
            self.peaks[name]=p if name not in self.peaks else torch.maximum(self.peaks[name],p)
            return x
        if name not in self.scales: raise RuntimeError("Missing frozen scale: "+name)
        key=(name,str(x.device))
        if key not in self._device_scales:
            s=torch.as_tensor(self.scales[name],device=x.device,dtype=torch.float32)
            if not bool(torch.isfinite(s).all() and (s>0).all()):
                raise ValueError("Invalid frozen scale: "+name)
            self._device_scales[key]=s
        s=self._device_scales[key]
        if torch.broadcast_shapes(s.shape,x.shape)!=x.shape:
            raise RuntimeError("Frozen scale does not match register: "+name)
        raw=(x/s).round()
        c=raw.clamp(-limit-1,limit)
        if self.diagnostics:
            sat=((raw<-limit-1)|(raw>limit)).sum()
            zero=((c==0)&(x!=0)).sum()
            self.saturated[name]=sat if name not in self.saturated else self.saturated[name]+sat
            self.rounded[name]=zero if name not in self.rounded else self.rounded[name]+zero
        return c*s

    def freeze(self):
        if self.mode!="calibrate" or not self.peaks: raise RuntimeError("Calibration not run")
        result={}
        for name,value in self.peaks.items():
            p=value.detach().cpu()
            if not bool(torch.isfinite(p).all()): raise RuntimeError("Nonfinite calibration: "+name)
            # Unseen zero coordinates get the enclosing register range rather
            # than a near-zero scale that immediately saturates on new input.
            p=torch.where(p>0,p,p.amax().clamp_min(1e-12))
            s=(p*self.headroom/((1<<(self.width(name)-1))-1)).clamp_min(1e-20)
            if self.scale_format=="pow2": s=torch.exp2(torch.ceil(torch.log2(s)))
            result[name]=s.tolist()
        return result

    def report(self):
        saturated={k:int(v) for k,v in self.saturated.items()}
        rounded={k:int(v) for k,v in self.rounded.items()}
        total=sum(self.words.values())
        worst=sorted(self.words,key=lambda k:saturated.get(k,0)/max(self.words[k],1),reverse=True)[:30]
        return {"mode":self.mode,"bits":self.bits,"critical_bits":self.critical_bits,
                "scale_mode":self.scale_mode,"scale_format":self.scale_format,
                "named_registers":len(self.calls),"operation_calls":sum(self.calls.values()),
                "quantized_values":total if self.mode=="fixed" else 0,
                "diagnostics_enabled":self.diagnostics,
                "saturated_values":sum(saturated.values()) if self.diagnostics else None,
                "rounded_to_zero":sum(rounded.values()) if self.diagnostics else None,
                "saturation_fraction":sum(saturated.values())/max(total,1) if self.diagnostics else None,
                "rounding_fraction":sum(rounded.values())/max(total,1) if self.diagnostics else None,
                "calls":dict(self.calls),"maximum_shapes":self.shapes,"register_bits":self.widths,
                "words_by_register":dict(self.words),"saturation_by_register":saturated,
                "rounded_to_zero_by_register":rounded,
                "most_saturated_registers":[{"register":k,"bits":self.widths[k],"words":self.words[k],
                    "saturated":saturated.get(k,0),"fraction":saturated.get(k,0)/max(self.words[k],1),
                    "rounded_to_zero":rounded.get(k,0)} for k in worst] if self.diagnostics and self.mode=="fixed" else []}


def affine_update(state,q,k,v,decay,beta,op=lambda name,x:x):
    """S: [heads,key,value]; q,k: [heads,key]; v: [heads,value]."""
    aged=op("aged",state*decay[:,None,None])
    predicted=op("predict",torch.einsum("hk,hkv->hv",k,aged))
    innovation=op("innovation",v-predicted)
    innovation=op("beta_write",beta[:,None]*innovation)
    write=op("outer",k[:,:,None]*innovation[:,None,:])
    updated=op("state",aged+write)
    out=op("read",torch.einsum("hk,hkv->hv",q,updated))
    return updated,out


class FullDecoder:
    """All 24 text layers, original hidden/MLP widths, heads and vocabulary.

    State and KV are carried across tokens, without prefix replay.
    FP32 tensor math and optional static register rounding emulate the
    proposed arithmetic semantics. No intermediate quantum execution occurs.
    """
    def __init__(self,model,bank,cal,arithmetic,*,weight_cache=False):
        self.model=model; self.bank=bank; self.cal=cal; self.a=arithmetic
        self.full,self.delta=module_map(model); self.layers=decoder_modules(model)
        self.cfg=model.config.text_config
        if len(self.layers)!=24 or set(self.full)|set(self.delta)!=set(range(24)):
            raise ValueError("Expected complete Qwen3.5 text decoder")
        if set(map(int,bank.layers.keys()))!=set(range(24)): raise ValueError("Incomplete adapter bank")
        self.device=model.get_input_embeddings().weight.device
        self.head=model.get_output_embeddings()
        self.embed=model.get_input_embeddings().weight
        self.weight_cache=weight_cache; self.weights={}
        self.rotary=model.model.language_model.rotary_emb
        self.positions={}
        self.reset()

    def reset(self):
        self.cache=[{} for _ in self.layers]; self.position=0
        self.layer_visits=Counter()

    def c(self,key,tensor):
        # Offline constant conversion only; static frozen pretrained weights.
        if not self.weight_cache: return tensor.float()
        if key not in self.weights: self.weights[key]=tensor.detach().float()
        return self.weights[key]

    def gain(self,key):
        return self.c("cal."+key,self.cal.gains[key]).clamp(-1.,1.).exp()

    def linear(self,name,x,m):
        w=self.c(name+".weight",m.weight)
        b=None if m.bias is None else self.c(name+".bias",m.bias)
        return self.a(name,F.linear(x,w,b))

    def rms(self,name,x,weight,eps,*,offset=1.,gain=None):
        a=self.a
        sq=a(name+".square",x*x)
        ms=a(name+".moment",sq.mean(-1,keepdim=True))
        den=a(name+".epsilon",ms+eps).clamp_min(eps)
        inv=a(name+".inverse_root",torch.rsqrt(den))
        y=a(name+".normalize",x*inv)
        y=a(name+".weight",y*(offset+weight.float()))
        return y if gain is None else a(name+".calibration",y*gain)

    def sigmoid(self,name,x): return self.a(name,torch.sigmoid(x)).clamp(0,1)

    def silu(self,name,x):
        return self.a(name+".product",x*self.sigmoid(name+".sigmoid",x))

    def adapter(self,name,x,m):
        g=m.gain.float().clamp(-2,2).exp()
        y=self.a(name+".gain",x*g)
        low=self.a(name+".lowrank_a",x@m.a.float())
        low=self.a(name+".lowrank_b",low@m.b.float())
        return self.a(name+".sum",y+low)

    def qk_quant(self,name,x,m):
        a=self.a; x=self.adapter(name+".adapter",x,m.adapt)
        sq=a(name+".square",x*x)
        ms=a(name+".moment",sq.mean(-1,keepdim=True))
        den=a(name+".epsilon",ms+1e-8).clamp_min(1e-8)
        rms=a(name+".sqrt",torch.sqrt(den))
        coeff=m.log_clip.float().clamp(math.log(.5),math.log(8.)).exp()[:,None]/m.levels
        step=a(name+".step",rms*coeff).clamp_min(1e-12)
        raw=a(name+".divide",x/step)
        code=raw.round().clamp(-m.levels,m.levels)
        return a(name+".dequantize",code*step)

    def unit(self,name,x,scale):
        a=self.a
        sq=a(name+".square",x*x)
        s=a(name+".sum",sq.sum(-1,keepdim=True))
        den=a(name+".epsilon",s+1e-6).clamp_min(1e-6)
        inv=a(name+".inverse_root",torch.rsqrt(den))
        return a(name+".rescale",x*inv*scale)

    def rope(self,name,x,pos):
        if pos not in self.positions:
            # This input is independent of every token value/activation.
            dummy=torch.zeros(1,1,self.cfg.hidden_size,device=self.device,dtype=torch.float32)
            p=torch.tensor([[pos]],device=self.device,dtype=torch.long)
            cos,sin=self.rotary(dummy,p)
            self.positions[pos]=(cos.reshape(-1,cos.shape[-1])[0].float(),
                                 sin.reshape(-1,sin.shape[-1])[0].float())
        cos,sin=self.positions[pos]; d=cos.numel()
        if d%2 or d>x.shape[-1]: raise RuntimeError("Invalid RoPE shape")
        r=x[...,:d]; half=d//2
        rotated=torch.cat((-r[...,half:],r[...,:half]),-1)
        y=self.a(name+".cos",r*cos)
        z=self.a(name+".sin",rotated*sin)
        return torch.cat((self.a(name+".sum",y+z),x[...,d:]),-1)

    def attention(self,i,x):
        a=self.a; m=self.full[i]; b=self.bank.layers[str(i)]
        p=f"{i}.attention"; cache=self.cache[i]; d=m.head_dim
        qz=self.linear(p+".q_proj",x,m.q_proj).reshape(-1,2*d)
        q,z=qz.split(d,-1)
        k=self.linear(p+".k_proj",x,m.k_proj).reshape(-1,d)
        v=self.linear(p+".v_proj",x,m.v_proj).reshape(-1,d)
        q=self.rms(p+".q_norm",q,m.q_norm.weight,m.q_norm.eps)
        k=self.rms(p+".k_norm",k,m.k_norm.weight,m.k_norm.eps)
        q=self.rope(p+".q_rope",q,self.position)
        k=self.rope(p+".k_rope",k,self.position)
        groups=m.num_key_value_groups
        k=k.repeat_interleave(groups,dim=0); v=v.repeat_interleave(groups,dim=0)
        q=self.qk_quant(p+".q_quant",q,b.q)
        k=self.qk_quant(p+".k_quant",k,b.k)
        cache.setdefault("keys",[]).append(k)
        cache.setdefault("values",[]).append(v)
        keys=torch.stack(cache["keys"],dim=1); values=torch.stack(cache["values"],dim=1)
        dots=a(p+".score",torch.einsum("hd,htd->ht",q,keys))
        scale=m.scaling/b.log_temp.float().clamp(-3,3).exp()[:,None]
        scores=a(p+".score_scale",dots*scale).clamp(max=self.bank.cap)
        gaps=a(p+".softmax_gap",scores.amax(-1,keepdim=True)-scores).clamp_min(0)
        # Match the V3 softmax gap code family (8 bits, 4 fraction bits).
        gaps=(gaps*16).round().clamp(0,255)/16
        mass=a(p+".exp",torch.exp(-gaps)).clamp_min(0)
        total=a(p+".sum",mass.sum(-1,keepdim=True)).clamp_min(1e-12)
        weights=a(p+".softmax",mass/total)
        out=a(p+".value",torch.einsum("ht,htd->hd",weights,values))
        out=self.adapter(p+".out_adapter",out,b.out)
        out=a(p+".output_gate",out*self.sigmoid(p+".gate",z))
        return self.linear(p+".o_proj",out.reshape(-1),m.o_proj)

    def delta_step(self,i,x):
        a=self.a; m=self.delta[i]; b=self.bank.layers[str(i)]
        p=f"{i}.delta"; cache=self.cache[i]
        projected=self.linear(p+".qkv",x,m.in_proj_qkv)
        kernel=m.conv1d.weight.float()[:,0,:]; width=kernel.shape[-1]
        if m.conv1d.groups!=projected.numel() or m.conv1d.stride!=(1,) or m.conv1d.dilation!=(1,):
            raise RuntimeError("Unsupported convolution")
        hist=cache.setdefault("conv",[]); hist.append(projected)
        if len(hist)>width: del hist[:-width]
        h=torch.stack(hist,-1)
        conv=a(p+".conv_product",h*kernel[:,-len(hist):])
        conv=a(p+".conv_sum",conv.sum(-1))
        # Only the preceding width-1 samples are required at the next step.
        if width==1: hist.clear()
        elif len(hist)>=width: del hist[:-width+1]
        if m.conv1d.bias is not None: conv=a(p+".conv_bias",conv+m.conv1d.bias.float())
        qkv=self.silu(p+".conv_silu",conv)
        q,k,v=qkv.split((m.key_dim,m.key_dim,m.value_dim))
        q=q.reshape(m.num_k_heads,m.head_k_dim)
        k=k.reshape(m.num_k_heads,m.head_k_dim)
        v=v.reshape(m.num_v_heads,m.head_v_dim)
        groups=m.num_v_heads//m.num_k_heads
        if groups*m.num_k_heads!=m.num_v_heads: raise RuntimeError("Invalid delta grouping")
        q=q.repeat_interleave(groups,0); k=k.repeat_interleave(groups,0)
        q=self.unit(p+".q_unit",self.qk_quant(p+".q_quant",q,b.q),1/math.sqrt(m.head_k_dim))
        k=self.unit(p+".k_unit",self.qk_quant(p+".k_quant",k,b.k),1.)
        beta=self.linear(p+".beta_proj",x,m.in_proj_b)
        beta=self.sigmoid(p+".beta",a(p+".beta_bias",beta+b.beta_bias.float()))
        dt=self.linear(p+".dt_proj",x,m.in_proj_a)
        dt=a(p+".dt_bias",dt+m.dt_bias.float())
        dt=a(p+".softplus",F.softplus(dt)).clamp_min(0)
        g=a(p+".decay_coefficient",dt*m.A_log.float().exp())
        g=a(p+".decay_scale",g*b.log_decay.float().clamp(-3,3).exp()).clamp_min(0)
        decay=a(p+".exp",torch.exp(-g)).clamp(0,1)
        if "state" not in cache:
            cache["state"]=torch.zeros(m.num_v_heads,m.head_k_dim,m.head_v_dim,device=x.device)
        cache["state"],out=affine_update(cache["state"],q,k,v,decay,beta,
                                        lambda name,y:a(p+"."+name,y))
        out=self.adapter(p+".out_adapter",out,b.out)
        z=self.linear(p+".z_proj",x,m.in_proj_z).reshape(m.num_v_heads,m.head_v_dim)
        out=self.rms(p+".out_norm",out,m.norm.weight,m.norm.variance_epsilon,offset=0.)
        out=a(p+".gate_product",out*self.silu(p+".z_silu",z))
        return self.linear(p+".out_proj",out.reshape(-1),m.out_proj)

    @torch.inference_mode()
    def step(self,token):
        if not 0<=int(token)<self.embed.shape[0]: raise ValueError("Token outside full vocabulary")
        x=self.a("embedding",self.embed[int(token)])
        for i,l in enumerate(self.layers):
            p=f"{i}"; a=self.a
            h=self.rms(p+".norm1",x,l.input_layernorm.weight,l.input_layernorm.eps,
                       gain=self.gain(p+"_input_layernorm"))
            out=self.attention(i,h) if i in self.full else self.delta_step(i,h)
            x=a(p+".residual1",x+out)
            z=self.rms(p+".norm2",x,l.post_attention_layernorm.weight,l.post_attention_layernorm.eps,
                       gain=self.gain(p+"_post_attention_layernorm"))
            gate=self.linear(p+".mlp.gate",z,l.mlp.gate_proj)
            gate=a(p+".mlp.gate_gain",gate*self.gain(p+"_gate_proj"))
            up=self.linear(p+".mlp.up",z,l.mlp.up_proj)
            up=a(p+".mlp.up_gain",up*self.gain(p+"_up_proj"))
            mid=a(p+".mlp.swiglu",self.silu(p+".mlp.silu",gate)*up)
            mid=a(p+".mlp.swiglu_gain",mid*self.gain(p+"_swiglu"))
            down=self.linear(p+".mlp.down",mid,l.mlp.down_proj)
            down=a(p+".mlp.down_gain",down*self.gain(p+"_down_proj"))
            x=a(p+".residual2",x+down)
            self.layer_visits[i]+=1
        norm=self.model.model.language_model.norm
        x=self.rms("final_norm",x,norm.weight,norm.eps,gain=self.gain("final_norm"))
        logits=self.linear("lm_head",x,self.head)
        logits=a("lm_head.calibration",logits*self.gain("lm_head"))
        if logits.numel()!=self.embed.shape[0]: raise RuntimeError("Vocabulary was restricted")
        self.position+=1
        return logits

    def sequence(self,ids):
        self.reset()
        return torch.stack([self.step(int(token)) for token in ids])

    def generate(self,ids,n,eos=()):
        if not ids or n<1: raise ValueError("Empty prompt or invalid generation length")
        self.reset()
        for token in ids: logits=self.step(int(token))
        out=[]
        for j in range(n):
            # Host greedy selection is a boundary of this numerical target.
            # Full coherent lowering must replace it with a reversible argmax.
            token=int(logits.argmax())
            out.append(token)
            if token in eos: break
            if j+1<n: logits=self.step(token)
        return out

    def resource_inventory(self,context,bits):
        if context<1: raise ValueError("Context")
        state=sum(m.num_v_heads*m.head_k_dim*m.head_v_dim for m in self.delta.values())
        conv=sum(m.in_proj_qkv.out_features*(m.conv1d.weight.shape[-1]-1) for m in self.delta.values())
        # This runtime retains repeated, quantized keys (all query heads).
        kv=sum(2*context*(m.q_proj.out_features//(2*m.head_dim))*m.head_dim for m in self.full.values())
        vocab=int(self.embed.shape[0]); d=int(self.cfg.hidden_size)
        return {"layers":24,"delta_layers":len(self.delta),"attention_layers":len(self.full),
                "hidden_size":d,"mlp_intermediate_sizes":[l.mlp.gate_proj.out_features for l in self.layers],
                "delta_head_counts":[m.num_v_heads for m in self.delta.values()],
                "attention_head_counts":[m.q_proj.out_features//(2*m.head_dim) for m in self.full.values()],
                "vocabulary":vocab,"context":context,"word_bits":bits,
                "recurrent_state_words":state,"convolution_history_words":conv,"attention_kv_words":kv,
                "basis_recurrent_qubits_if_all_resident":bits*state,
                "basis_persistent_qubits_if_all_resident":bits*(state+conv+kv),
                "basis_input_embedding_qubits":bits*d,"basis_logits_qubits":bits*vocab,
                "token_index_qubits":(vocab-1).bit_length(),
                "estimate_excludes":["reversible arithmetic ancillas","history for uncomputation",
                                      "static coefficient loading","error correction"],
                "full_quantum_gate_lowering":False}
