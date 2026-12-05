"""Independent fixed-point numerical reference for the V4 small decoder.

No gate compiler, graph, truth tables, output registers or quantum execution.
Used only to validate circuit results, never to supply circuit activations.
"""
import math
from collections import Counter


def reference_decoder(spec,fmt,inputs,generation_steps=1,token_only=False,*,real=False):
    d=spec["hidden"]; caches=[{} for _ in spec["layers"]]; stats=Counter()
    epsilon=1e-8 if real else 1/fmt.unit**2
    floor=1e-10 if real else 1/fmt.unit
    def quant(x):
        if real: return float(x)
        stats["quantized_values"]+=1
        raw=round(x*fmt.unit)
        if raw<-(1<<(fmt.bits-1)) or raw>(1<<(fmt.bits-1))-1: stats["saturated_values"]+=1
        return fmt.decode(fmt.encode(x))
    def add(a,b): return quant(a+b)
    def sub(a,b): return quant(a-b)
    def mul(a,b): return quant(a*b)
    def scale(a,w): return quant(a*w)
    def total(xs):
        xs=list(xs)
        if not xs: return 0.
        v=xs[0]
        for x in xs[1:]: v=add(v,x)
        return v
    def dot(a,b): return total(mul(x,y) for x,y in zip(a,b,strict=True))
    def linear(x,w,bias=None):
        if bias is None: bias=[0.]*len(w)
        return [add(total(scale(a,b) for a,b in zip(x,r,strict=True)),quant(c))
                for r,c in zip(w,bias,strict=True)]
    def proj(x,p,name): return linear(x,p[name],p.get(name+"_bias"))
    def sigmoid(x): return quant(1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x)))
    def silu(x): return mul(x,sigmoid(x))
    def norm(x,gains=None,rms=True):
        if gains is None: gains=[1.]*len(x)
        ms=total(scale(mul(a,a),1/len(x) if rms else 1.) for a in x)
        inv=quant(1/math.sqrt(max(ms,0.)+epsilon))
        return [scale(mul(a,inv),w) for a,w in zip(x,gains,strict=True)]
    def adapt(x,p,name,quantize=False):
        if name+"_adapter" in p: x=linear(x,p[name+"_adapter"])
        if not quantize or name+"_clip" not in p: return x
        ms=total(scale(mul(a,a),1/len(x)) for a in x)
        step=quant(max(floor,math.sqrt(max(ms,0.)+epsilon)*p[name+"_clip"]/p["levels"]))
        step=max(step,floor); L=p["levels"]
        return [quant(max(-L,min(L,round(a/step)))*step) for a in x]
    def rope(x,t,theta):
        out=[0.]*d
        for j in range(d//2):
            angle=t*theta**(-2*j/d); c,s=math.cos(angle),math.sin(angle)
            a,b=x[j],x[j+d//2]
            out[j]=sub(scale(a,c),scale(b,s)); out[j+d//2]=add(scale(a,s),scale(b,c))
        return out
    def delta_step(x,p,c):
        if "state" not in c:
            c["state"]=[[0.]*d for _ in range(d)]
            c["conv"]={name:[] for name in ("q","k","v")}
        conv={}
        for name in ("q","k","v"):
            history=c["conv"][name]
            history.append(proj(x,p,name))
            conv[name]=[silu(total(scale(history[-1-j][i],w) for j,w in enumerate(p["conv"][name][i])
                                    if len(history)>j)) for i in range(d)]
            c["conv"][name]=history[-max(map(len,p["conv"][name])):]
        q=[scale(v,1/math.sqrt(d)) for v in norm(adapt(conv["q"],p,"q",True),rms=False)]
        k=norm(adapt(conv["k"],p,"k",True),rms=False)
        v=conv["v"]
        beta=sigmoid(linear(x,[p["beta"]],[p["beta_bias"]])[0])
        pre=linear(x,[p["a"]],[p["dt_bias"]])[0]
        a=quant(max(pre,0.)+math.log1p(math.exp(-abs(pre))))
        decay=quant(math.exp(-max(scale(a,p["decay_scale"]),0.)))
        # Reference stores rows rather than compiler's value columns.
        aged=[[mul(decay,c["state"][i][j]) for j in range(d)] for i in range(d)]
        u=[mul(beta,sub(v[j],dot(k,[aged[i][j] for i in range(d)]))) for j in range(d)]
        c["state"]=[[add(aged[i][j],mul(k[i],u[j])) for j in range(d)] for i in range(d)]
        y=[dot(q,[c["state"][i][j] for i in range(d)]) for j in range(d)]
        y=norm(adapt(y,p,"out"),p["gate_norm"])
        return proj([mul(a,silu(b)) for a,b in zip(y,proj(x,p,"z"),strict=True)],p,"o")
    def attention_step(x,p,c,t):
        q=adapt(rope(norm(proj(x,p,"q"),p["q_norm"]),t,p["theta"]),p,"q",True)
        c.setdefault("keys",[]).append(adapt(rope(norm(proj(x,p,"k"),p["k_norm"]),t,p["theta"]),p,"k",True))
        c.setdefault("values",[]).append(proj(x,p,"v"))
        scores=[scale(dot(q,k),1/(math.sqrt(d)*p.get("temperature",1.))) for k in c["keys"]]
        lse=scores[0]; y=c["values"][0]
        for score,v in zip(scores[1:],c["values"][1:],strict=True):
            prob=sigmoid(sub(score,lse)); prev=sub(quant(1.),prob)
            y=[add(mul(prev,a),mul(prob,b)) for a,b in zip(y,v,strict=True)]
            lse=quant(max(lse,score)+math.log1p(math.exp(-abs(lse-score))))
        return proj([mul(a,sigmoid(b)) for a,b in zip(adapt(y,p,"out"),proj(x,p,"z"),strict=True)],p,"o")
    def step(h,t):
        for p,c in zip(spec["layers"],caches,strict=True):
            x=norm(h,p["norm1"])
            z=delta_step(x,p,c) if p["kind"]=="delta" else attention_step(x,p,c,t)
            h=[add(a,b) for a,b in zip(h,z,strict=True)]
            x=norm(h,p["norm2"])
            z=[mul(silu(a),b) for a,b in zip(proj(x,p,"gate"),proj(x,p,"up"),strict=True)]
            if "swiglu_gain" in p: z=[scale(a,w) for a,w in zip(z,p["swiglu_gain"],strict=True)]
            h=[add(a,b) for a,b in zip(h,proj(z,p,"down"),strict=True)]
        return h
    if len(inputs)!=spec["tokens"]*d: raise ValueError("Input width")
    for t in range(spec["tokens"]): h=step([quant(x) for x in inputs[t*d:(t+1)*d]],t)
    output=[]
    for j in range(generation_steps):
        logits=linear(norm(h,spec["final_norm"]),spec["head"],spec.get("head_bias"))
        best=max(range(len(logits)),key=lambda i:logits[i]); output.append(best)
        if j+1<generation_steps:
            h=step([quant(x) for x in spec["generation_embeddings"][best]],spec["tokens"]+j)
    if not token_only: output.extend(logits if real else (fmt.encode(x) for x in logits))
    return output,dict(stats)
