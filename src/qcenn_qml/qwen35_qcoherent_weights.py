"""Static extraction of a narrow, explicitly non-equivalent V3 weight slice.

The actual pinned base and V3 candidate hashes are verified. No native
decoder forward is invoked. All data-dependent arithmetic after input
embedding lookup is in the V4 graph. Selected weight folding is offline.
"""
import math
import torch

from .qwen35_hybrid import module_map
from .qwen35_extended import decoder_modules


def slice_spec(model,bank,cal,*,hidden=2,hidden_coordinates=None,layer_ids=(0,3),vocab_ids=(198,264,3177,248046)):
    d=hidden
    h=list(range(d)) if hidden_coordinates is None else list(hidden_coordinates)
    r=list(range(d))
    width=model.get_input_embeddings().weight.shape[1]
    if len(h)!=d or len(set(h))!=d or any(not 0<=i<width for i in h):
        raise ValueError("Hidden coordinate selection")
    full,delta=module_map(model); layers=decoder_modules(model)
    if len(set(layer_ids))!=len(layer_ids) or not set(layer_ids)<=set(full)|set(delta):
        raise ValueError("Invalid slice layers")
    if list(layer_ids)!=sorted(layer_ids) or not set(layer_ids)&set(full) or not set(layer_ids)&set(delta):
        raise ValueError("Include both mixer types in original order")
    def vec(x): return x.detach().float().cpu().tolist()
    def gain(key): return cal.gains[key].detach().float().clamp(-1,1).exp()
    def project(p,name,m,rows,cols,scale=None):
        w=m.weight.detach().float()[rows,:][:,cols]
        b=m.bias.detach().float()[rows] if m.bias is not None else torch.zeros(w.shape[0],device=w.device)
        if scale is not None: w=w*scale[:,None]; b=b*scale
        p[name]=vec(w); p[name+"_bias"]=vec(b)
    def adapt(m):
        a,b=m.a.detach().float(),m.b.detach().float()
        gain=m.gain.detach().float()[0,:d].clamp(-2,2).exp()
        return vec(torch.diag(gain)+(a[:d]@b[:,:d]).T)
    def quant(p,name,m):
        p[name+"_adapter"]=adapt(m.adapt)
        p[name+"_clip"]=float(m.log_clip.detach().float()[0].clamp(math.log(.5),math.log(8.)).exp())
        p["levels"]=int(m.levels)
    ps=[]
    for i in layer_ids:
        layer=layers[i]; mixer=bank.layers[str(i)]
        p={"source_layer":i,"kind":"delta" if i in delta else "attention",
           "norm1":vec((1+layer.input_layernorm.weight.detach().float()[h])*gain(f"{i}_input_layernorm")[h]),
           "norm2":vec((1+layer.post_attention_layernorm.weight.detach().float()[h])*gain(f"{i}_post_attention_layernorm")[h]),
           "swiglu_gain":vec(gain(f"{i}_swiglu")[:d]),"out_adapter":adapt(mixer.out)}
        quant(p,"q",mixer.q); quant(p,"k",mixer.k)
        for name in ("gate","up","down"):
            rows,cols=(h,r) if name=="down" else (r,h)
            project(p,name,getattr(layer.mlp,name+"_proj"),rows,cols,gain(f"{i}_{name}_proj")[rows])
        if i in delta:
            m=delta[i]; offsets={"q":0,"k":m.key_dim,"v":2*m.key_dim}
            p["conv"]={}
            for name,offset in offsets.items():
                rows=list(range(offset,offset+d))
                project(p,name,m.in_proj_qkv,rows,h)
                p["conv"][name]=vec(m.conv1d.weight.detach().float()[rows,0,:].flip(-1))
            if m.conv1d.bias is not None and bool(m.conv1d.bias.detach().abs().max()>0):
                raise ValueError("Nonzero convolution bias not implemented in slice")
            project(p,"z",m.in_proj_z,r,h); project(p,"o",m.out_proj,h,r)
            for name,mod in (("beta",m.in_proj_b),("a",m.in_proj_a)):
                p[name]=vec(mod.weight.detach().float()[0,h])
            p["beta_bias"]=float(mixer.beta_bias.detach().float()[0])+(float(m.in_proj_b.bias.detach()[0]) if m.in_proj_b.bias is not None else 0.)
            p["dt_bias"]=float(m.dt_bias.detach()[0])+(float(m.in_proj_a.bias.detach()[0]) if m.in_proj_a.bias is not None else 0.)
            p["decay_scale"]=float(m.A_log.detach().float()[0].exp()*mixer.log_decay.detach().float()[0].clamp(-3,3).exp())
            p["gate_norm"]=vec(m.norm.weight.detach().float()[:d])
        else:
            m=full[i]
            project(p,"q",m.q_proj,r,h)
            project(p,"z",m.q_proj,list(range(m.head_dim,m.head_dim+d)),h)
            project(p,"k",m.k_proj,r,h); project(p,"v",m.v_proj,r,h); project(p,"o",m.o_proj,h,r)
            p["q_norm"]=vec(1+m.q_norm.weight.detach().float()[:d])
            p["k_norm"]=vec(1+m.k_norm.weight.detach().float()[:d])
            p["temperature"]=float(mixer.log_temp.detach().float()[0].clamp(-3,3).exp())
            rp=model.config.text_config.rope_parameters
            p["theta"]=float(rp.get("rope_theta",10000.))
        ps.append(p)
    final=model.model.language_model.norm
    spec={"hidden":d,"tokens":2,"layers":ps,
          "final_norm":vec((1+final.weight.detach().float()[h])*gain("final_norm")[h]),
          "vocab_ids":list(vocab_ids),"weight_origin":"pinned Qwen backbone and V3 learned parameter slices",
          "generation_embeddings":vec(model.get_input_embeddings().weight.detach()[list(vocab_ids)][:,h].float()),
          "hidden_coordinates":h}
    project(spec,"head",model.get_output_embeddings(),list(vocab_ids),h,gain("lm_head").expand(len(vocab_ids)))
    return spec


def embeddings(model,token_ids,hidden,hidden_coordinates=None):
    """The only input-dependent host model operation."""
    if len(token_ids)!=2: raise ValueError("Exactly two input token IDs")
    w=model.get_input_embeddings().weight.detach()
    if any(not 0<=i<w.shape[0] for i in token_ids): raise ValueError("Token outside vocabulary")
    h=list(range(hidden)) if hidden_coordinates is None else list(hidden_coordinates)
    if len(h)!=hidden: raise ValueError("Embedding coordinate width")
    return w[list(token_ids)][:,h].float().cpu().reshape(-1).tolist()
