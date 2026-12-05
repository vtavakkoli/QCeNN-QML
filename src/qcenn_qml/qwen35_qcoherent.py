"""V4 coherent hybrid decoder research compiler (small, explicit basis registers).

The circuit implements a quantized Qwen-inspired DeltaNet + causal attention
network, not the original 0.8B model. Static scalar truth tables are compiled
to reversible gates; no input-dependent activation or predicted token is
computed during compilation. All activation and recurrent-state registers
remain quantum wires until the final output-copy/uncompute/measurement.
"""
from dataclasses import dataclass
import math
import random
from collections import Counter

VERSION="qcoherent-fixed-point-v1"


@dataclass(frozen=True)
class Format:
    bits: int = 3
    frac: int = 1

    def __post_init__(self):
        if not 3 <= self.bits <= 5 or not 1 <= self.frac <= self.bits-2:
            raise ValueError("Prototype supports 3..5 bits and 1..bits-2 fractional bits")

    @property
    def mask(self): return (1 << self.bits)-1
    @property
    def unit(self): return 1 << self.frac

    def signed(self, code):
        return code if code < 1 << (self.bits-1) else code-(1 << self.bits)

    def decode(self, code): return self.signed(code)/self.unit

    def encode(self, value):
        if not math.isfinite(value): raise ValueError("Nonfinite coefficient")
        v=round(value*self.unit)
        return min((1 << (self.bits-1))-1,max(-(1 << (self.bits-1)),v)) & self.mask


@dataclass
class Node:
    kind: str
    args: tuple
    fn: object


class Graph:
    """Static SSA graph of scalar functions; each result has a new register."""
    def __init__(self,fmt,ninputs):
        self.f=fmt; self.ninputs=ninputs
        self.nodes=[Node("input",(),None) for _ in range(ninputs)]
        self.constants={}

    def node(self,kind,args,fn):
        i=len(self.nodes)
        if any(not 0<=a<i for a in args): raise ValueError("Noncausal graph")
        self.nodes.append(Node(kind,tuple(args),fn)); return i

    def raw(self,code):
        if not 0<=code<=self.f.mask: raise ValueError("Constant overflow")
        if code not in self.constants:
            self.constants[code]=self.node("constant",(),lambda:code)
        return self.constants[code]

    def const(self,x): return self.raw(self.f.encode(x))

    def unary(self,name,a,fn):
        f=self.f
        return self.node(name,(a,),lambda x:f.encode(fn(f.decode(x))))

    def binary(self,name,a,b,fn):
        f=self.f
        return self.node(name,(a,b),lambda x,y:f.encode(fn(f.decode(x),f.decode(y))))

    def add(self,a,b): return self.binary("add",a,b,lambda x,y:x+y)
    def sub(self,a,b): return self.binary("sub",a,b,lambda x,y:x-y)
    def mul(self,a,b): return self.binary("mul",a,b,lambda x,y:x*y)

    def scale(self,a,w):
        w=float(w)
        if not math.isfinite(w): raise ValueError("Nonfinite weight")
        if w==0: return self.const(0.)
        if w==1: return a
        return self.unary("weight_multiply",a,lambda x:x*w)

    def sigmoid(self,a): return self.unary("sigmoid",a,lambda x:1/(1+math.exp(-x)))
    def silu(self,a): return self.mul(a,self.sigmoid(a))
    def softplus(self,a): return self.unary("softplus",a,lambda x:math.log1p(math.exp(x)))
    def expneg(self,a): return self.unary("decay_exp",a,lambda x:math.exp(-max(x,0.)))

    def sum(self,seq):
        seq=list(seq)
        if not seq: return self.const(0.)
        x=seq[0]
        for y in seq[1:]: x=self.add(x,y)
        return x

    def dot(self,a,b):
        return self.sum(self.mul(x,y) for x,y in zip(a,b,strict=True))

    def linear(self,x,w,bias=None):
        if not w or any(len(row)!=len(x) for row in w): raise ValueError("Projection shape")
        if bias is None: bias=[0.]*len(w)
        return [self.add(self.sum(self.scale(a,b) for a,b in zip(x,row,strict=True)),self.const(c))
                for row,c in zip(w,bias,strict=True)]

    def norm(self,x,gains=None,*,rms=True):
        # Epsilon floor is explicit: a sub-LSB epsilon is not representable.
        eps=1/self.f.unit**2
        n=len(x)
        square=self.sum(self.scale(self.mul(a,a),1/n if rms else 1.) for a in x)
        inv=self.unary("inverse_root",square,lambda a:1/math.sqrt(max(a,0.)+eps))
        if gains is None: gains=[1.]*n
        return [self.scale(self.mul(a,inv),gain) for a,gain in zip(x,gains,strict=True)]

    def choose(self,flag,a,b):
        return self.node("select",(flag,a,b),lambda c,x,y:y if c&1 else x)

    def argmax(self,words):
        if not words or len(words)>self.f.mask+1: raise ValueError("Vocabulary exceeds index word")
        best=words[0]; index=self.raw(0)
        for i,w in enumerate(words[1:],1):
            gt=self.node("signed_gt",(w,best),lambda a,b:int(self.f.signed(a)>self.f.signed(b)))
            index=self.choose(gt,index,self.raw(i)); best=self.choose(gt,best,w)
        return index

    def reference(self,inputs,outputs):
        """Independent scalar interpreter; used only after gate construction."""
        if len(inputs)!=self.ninputs: raise ValueError("Input width")
        vals=[self.f.encode(float(x)) for x in inputs]
        for node in self.nodes[self.ninputs:]:
            vals.append(int(node.fn(*(vals[a] for a in node.args))))
        return [vals[i] for i in outputs]

    def table(self,node):
        """Only local scalar truth tables, never whole-model input/output maps."""
        unique=tuple(dict.fromkeys(node.args))
        if len(unique)>2: raise ValueError("Scalar table has more than two words")
        bits=self.f.bits; mask=self.f.mask
        positions=[unique.index(a) for a in node.args]
        for code in range(1 << (bits*len(unique))):
            vals=[(code>>(bits*i))&mask for i in positions]
            y=int(node.fn(*vals))
            if not 0<=y<=mask: raise ValueError("Scalar function outside format")
            if y: yield unique,code,y


def _residual(g,a,b): return [g.add(x,y) for x,y in zip(a,b,strict=True)]


def _rotary(g,x,pos,theta):
    d=len(x)
    if d%2: raise ValueError("RoPE requires even width")
    out=[None]*d
    for j in range(d//2):
        angle=pos*theta**(-2*j/d); c,s=math.cos(angle),math.sin(angle)
        a,b=x[j],x[j+d//2]
        out[j]=g.sub(g.scale(a,c),g.scale(b,s))
        out[j+d//2]=g.add(g.scale(a,s),g.scale(b,c))
    return out


def _linear(g,x,p,name):
    return g.linear(x,p[name],p.get(name+"_bias"))


def _adapt(g,x,p,name,quantize=False):
    if name+"_adapter" in p:
        x=g.linear(x,p[name+"_adapter"])
    if not quantize or name+"_clip" not in p: return x
    # V3-inspired fake quantizer with an explicit representable RMS/step
    # floor. This is intentionally not numerical parity with V3.
    eps=getattr(g,"epsilon",1/g.f.unit**2)
    floor=getattr(g,"step_floor",1/g.f.unit)
    ms=g.sum(g.scale(g.mul(a,a),1/len(x)) for a in x)
    step=g.unary("quantizer_step",ms,lambda a:max(floor,
                 math.sqrt(max(a,0.)+eps)*p[name+"_clip"]/p["levels"]))
    levels=p["levels"]
    return [g.binary("fake_quantize",a,step,
                lambda x,s:max(-levels,min(levels,round(x/max(s,floor))))*max(s,floor)) for a in x]


def _delta_step(g,row,p,cache):
    """Single-head recurrent state; state words remain wires across tokens."""
    d=len(row)
    if "state" not in cache:
        zero=g.const(0.); cache["state"]=[[zero]*d for _ in range(d)]
        cache["conv"]={name:[] for name in ("q","k","v")}
    conv={}
    for name in ("q","k","v"):
        hist=cache["conv"][name]
        hist.append(_linear(g,row,p,name))
        conv[name]=[g.silu(g.sum(g.scale(hist[-1-j][i],w)
                    for j,w in enumerate(p["conv"][name][i]) if len(hist)>j)) for i in range(d)]
        # Keep only the history required by the actual causal convolution.
        keep=max(map(len,p["conv"][name]))
        cache["conv"][name]=hist[-keep:]
    q=g.norm(_adapt(g,conv["q"],p,"q",True),rms=False)
    q=[g.scale(a,1/math.sqrt(d)) for a in q]
    k=g.norm(_adapt(g,conv["k"],p,"k",True),rms=False); v=conv["v"]
    beta=g.sigmoid(g.linear(row,[p["beta"]],[p["beta_bias"]])[0])
    a=g.softplus(g.linear(row,[p["a"]],[p["dt_bias"]])[0])
    decay=g.expneg(g.scale(a,p["decay_scale"]))
    aged=[[g.mul(decay,w) for w in col] for col in cache["state"]]
    innovation=[g.mul(beta,g.sub(v[j],g.dot(k,aged[j]))) for j in range(d)]
    cache["state"]=[[g.add(w,g.mul(k[i],innovation[j])) for i,w in enumerate(col)]
                    for j,col in enumerate(aged)]
    y=_adapt(g,[g.dot(q,col) for col in cache["state"]],p,"out")
    y=g.norm(y,p["gate_norm"])
    z=[g.silu(w) for w in _linear(g,row,p,"z")]
    return _linear(g,[g.mul(a,b) for a,b in zip(y,z,strict=True)],p,"o")


def _attention_step(g,row,p,cache,t):
    """Streaming causal attention with coherent KV history.

    Online log-sum-exp aggregation avoids a wide joint lookup. Each scalar
    operation is rounded/saturated in the declared fixed-point format.
    """
    d=len(row)
    q=_adapt(g,_rotary(g,g.norm(_linear(g,row,p,"q"),p["q_norm"]),t,p["theta"]),p,"q",True)
    k=_adapt(g,_rotary(g,g.norm(_linear(g,row,p,"k"),p["k_norm"]),t,p["theta"]),p,"k",True)
    cache.setdefault("keys",[]).append(k)
    cache.setdefault("values",[]).append(_linear(g,row,p,"v"))
    score=[g.scale(g.dot(q,k),1/(math.sqrt(d)*p.get("temperature",1.))) for k in cache["keys"]]
    total=score[0]; attended=cache["values"][0]
    for s,v in zip(score[1:],cache["values"][1:],strict=True):
        w=g.sigmoid(g.sub(s,total)); old=g.sub(g.const(1.),w)
        attended=[g.add(g.mul(old,a),g.mul(w,b)) for a,b in zip(attended,v,strict=True)]
        total=g.binary("logaddexp",total,s,lambda a,b:max(a,b)+math.log1p(math.exp(-abs(a-b))))
    attended=_adapt(g,attended,p,"out")
    return _linear(g,[g.mul(a,g.sigmoid(b)) for a,b in zip(attended,_linear(g,row,p,"z"),strict=True)],p,"o")


def decoder_graph(spec,fmt,generation_steps=1,token_only=False,graph_factory=Graph):
    """Two-token prefix, bounded coherent autoregressive generation.

    The output token index controls a static vocabulary embedding lookup.
    Cached delta state, convolution and attention KV wires feed subsequent
    steps, never a host tensor or prefix replay. SSA history is retained
    until final uncomputation; this is not constant-space quantum memory.
    """
    d=int(spec["hidden"]); tokens=int(spec["tokens"])
    if tokens!=2 or d<2 or d%2 or d>4 or len(spec["layers"])<2 or len(spec["layers"])>4:
        raise ValueError("V4 prototype: two tokens, even hidden 2..4, two to four layers")
    if set(x["kind"] for x in spec["layers"])!={"delta","attention"}:
        raise ValueError("Both mixer types required")
    if not 1<=generation_steps<=3: raise ValueError("Prototype supports 1..3 generated tokens")
    if generation_steps>1 and (len(spec.get("generation_embeddings",[]))!=len(spec["head"]) or
            any(len(row)!=d for row in spec["generation_embeddings"])):
        raise ValueError("Static vocabulary embedding table required for generation")
    g=graph_factory(fmt,d*tokens)
    caches=[{} for _ in spec["layers"]]
    def step(h,t):
        for p,cache in zip(spec["layers"],caches,strict=True):
            x=g.norm(h,p["norm1"])
            m=_delta_step(g,x,p,cache) if p["kind"]=="delta" else _attention_step(g,x,p,cache,t)
            h=_residual(g,h,m)
            z=g.norm(h,p["norm2"])
            gated=[g.mul(g.silu(a),b) for a,b in zip(_linear(g,z,p,"gate"),_linear(g,z,p,"up"),strict=True)]
            if "swiglu_gain" in p: gated=[g.scale(a,w) for a,w in zip(gated,p["swiglu_gain"],strict=True)]
            h=_residual(g,h,_linear(g,gated,p,"down"))
        return h
    for t in range(tokens): h=step(list(range(t*d,(t+1)*d)),t)
    generated=[]
    for j in range(generation_steps):
        logits=g.linear(g.norm(h,spec["final_norm"]),spec["head"],spec.get("head_bias"))
        token=g.argmax(logits); generated.append(token)
        if j+1<generation_steps:
            # Raw index codes, not fixed-point reals. Invalid index branches
            # map to a fixed zero word; argmax can only produce valid codes.
            table=spec["generation_embeddings"]
            if hasattr(g,"embedding_lookup"):
                row=g.embedding_lookup(token,table)
            else:
                row=[g.node("token_embedding_lookup",(token,),
                       lambda code,i=i:fmt.encode(table[code][i]) if code<len(table) else 0)
                       for i in range(d)]
            h=step(row,tokens+j)
    return g,generated if token_only else [*generated,*logits]


def demo_spec(hidden=2,vocab=4,layers=2,seed=42):
    """Static synthetic weights, selected before any input is supplied."""
    rng=random.Random(seed)
    def mat(rows,cols): return [[rng.choice([-1.,-.5,0.,.5,1.]) for _ in range(cols)] for _ in range(rows)]
    def eye(): return [[float(i==j) for j in range(hidden)] for i in range(hidden)]
    ps=[]
    for i in range(layers):
        p={"kind":"delta" if i%2==0 else "attention","q":mat(hidden,hidden),
           "k":mat(hidden,hidden),"v":eye(),"o":eye(),"z":eye(),
           "norm1":[1.]*hidden,"norm2":[1.]*hidden,"gate":mat(hidden,hidden),
           "up":eye(),"down":mat(hidden,hidden)}
        if p["kind"]=="delta":
            p.update(beta=[.5]*hidden,a=[-.5]*hidden,beta_bias=0.,dt_bias=0.,
                     decay_scale=.5,gate_norm=[1.]*hidden,
                     conv={k:[[1.,.5] for _ in range(hidden)] for k in ("q","k","v")})
        else: p.update(q_norm=[1.]*hidden,k_norm=[1.]*hidden,theta=10000.)
        ps.append(p)
    return {"hidden":hidden,"tokens":2,"layers":ps,"final_norm":[1.]*hidden,"head":mat(vocab,hidden),
            "generation_embeddings":mat(vocab,hidden),"weight_origin":"synthetic fixed demonstration weights"}


@dataclass
class Program:
    nqubits: int
    input_bits: int
    output_wires: list
    work_wires: list
    gates: list
    counts: dict


def _wire(index,bits): return list(range(index*bits,(index+1)*bits))


def resources(g,outputs,*,max_gates=None):
    """Exact logical gate count for this implementation before allocation."""
    b=g.f.bits; n=0
    for node in g.nodes[g.ninputs:]:
        if node.kind=="select":
            # 1 CX + 2 CCX per bit; duplicate alternatives are handled below.
            n+=b if node.args[1]==node.args[2] else 3*b
        else:
            for unique,code,y in g.table(node):
                width=len(unique)*b
                if width==0: n+=y.bit_count()
                else:
                    n+=2*(width-code.bit_count())+2*(width-1)+y.bit_count()
        if max_gates is not None and 2*n+len(outputs)*b>max_gates:
            raise RuntimeError("Logical gate budget exceeded during exact preflight")
    scratch=2*b-1
    return {"logical_qubits":len(g.nodes)*b+scratch+len(outputs)*b,
            "input_qubits":g.ninputs*b,"output_qubits":len(outputs)*b,
            "workspace_qubits":(len(g.nodes)-g.ninputs)*b+scratch,
            "logical_gates":2*n+len(outputs)*b,
            "graph_nodes":len(g.nodes),"scalar_table_max_input_bits":2*b,
            "intermediate_measurements":0,"intermediate_resets":0,
            "state_reencodings":0,"circuit_model":"X/CX/CCX reversible permutation"}


def compile_graph(g,outputs,*,max_qubits=3000,max_gates=2000000):
    plan=resources(g,outputs,max_gates=max_gates)
    if plan["logical_qubits"]>max_qubits: raise RuntimeError("Logical qubit budget exceeded")
    b=g.f.bits
    end=len(g.nodes)*b
    scratch=list(range(end,end+2*b-1))
    gates=[]
    def emit(op,*w):
        if len(w)!=len(set(w)): raise RuntimeError("Aliased gate wires")
        gates.append((op,*w))
    for i,node in enumerate(g.nodes[g.ninputs:],g.ninputs):
        out=_wire(i,b)
        if node.kind=="select":
            flag=_wire(node.args[0],b)[0]
            a,c=(_wire(j,b) for j in node.args[1:])
            if flag in a or flag in c: raise RuntimeError("Unsupported aliased selector")
            for x,y,z in zip(a,c,out,strict=True):
                emit("cx",x,z)
                if x!=y: emit("ccx",flag,x,z); emit("ccx",flag,y,z)
            continue
        for unique,code,value in g.table(node):
            controls=[w for j in unique for w in _wire(j,b)]
            flips=[w for j,w in enumerate(controls) if not (code>>j)&1]
            for w in flips: emit("x",w)
            # Compute match flag once, then fan out to target bits and uncompute.
            ladder=[]
            if len(controls)>=2:
                ladder.append((controls[0],controls[1],scratch[0]))
                for j in range(2,len(controls)):
                    ladder.append((scratch[j-2],controls[j],scratch[j-1]))
                for w in ladder: emit("ccx",*w)
            for bit,z in enumerate(out):
                if value>>bit&1:
                    if not controls: emit("x",z)
                    else: emit("cx",scratch[len(controls)-2] if ladder else controls[0],z)
            for w in reversed(ladder): emit("ccx",*w)
            for w in reversed(flips): emit("x",w)
    compute=tuple(gates)
    output_wires=list(range(end+len(scratch),plan["logical_qubits"]))
    source=[w for j in outputs for w in _wire(j,b)]
    for a,z in zip(source,output_wires,strict=True): emit("cx",a,z)
    # All gates are involutions. No intermediate readout, reset or reload.
    gates.extend(reversed(compute))
    if len(gates)!=plan["logical_gates"]: raise RuntimeError("Preflight gate-count mismatch")
    return Program(plan["logical_qubits"],g.ninputs*b,output_wires,
                   list(range(g.ninputs*b,end+len(scratch))),gates,dict(Counter(x[0] for x in gates)))


def pack_input(fmt,inputs):
    return sum(fmt.encode(float(x))<<(i*fmt.bits) for i,x in enumerate(inputs))


def run_basis(program,packed):
    """Exact classical simulation of reversible gates, not a sampled QPU result."""
    if not 0<=packed<(1<<program.input_bits): raise ValueError("Invalid input basis state")
    state=packed
    for op,*w in program.gates:
        if op=="x" or (op=="cx" and (state>>w[0])&1) or (
                op=="ccx" and (state>>w[0])&1 and (state>>w[1])&1):
            state^=1<<w[-1]
    result=sum(((state>>w)&1)<<i for i,w in enumerate(program.output_wires))
    clean=not any((state>>w)&1 for w in program.work_wires)
    if state&((1<<program.input_bits)-1)!=packed: raise RuntimeError("Input preservation failed")
    return result,clean


def circuit(program,packed,*,second=None,phase_probe=None):
    """Single Qiskit circuit, optional two-branch coherence witness.

    Normal mode reads only copied output + branch bit; audit workspace is
    checked independently by exact reversible simulation. Phase probe uses
    U, Z on a chosen output bit, U^-1 and H on the branch selector.
    """
    from qiskit import QuantumCircuit
    if not 0<=packed<1<<program.input_bits: raise ValueError("Packed input")
    if second is not None and not 0<=second<1<<program.input_bits: raise ValueError("Second input")
    if phase_probe is not None and (second is None or not 0<=phase_probe<len(program.output_wires)):
        raise ValueError("Phase witness requires two inputs and output bit")
    branch=program.nqubits
    n=program.nqubits+int(second is not None)
    width=1 if phase_probe is not None else len(program.output_wires)+int(second is not None)
    qc=QuantumCircuit(n,width)
    for i in range(program.input_bits):
        if packed>>i&1: qc.x(i)
    if second is not None:
        qc.h(branch)
        for i in range(program.input_bits):
            if (packed^second)>>i&1: qc.cx(branch,i)
    def apply(gates):
        for op,*w in gates: getattr(qc,op)(*w)
    apply(program.gates)
    if phase_probe is not None:
        qc.z(program.output_wires[phase_probe]); apply(reversed(program.gates))
        for i in range(program.input_bits):
            if (packed^second)>>i&1: qc.cx(branch,i)
        qc.h(branch); qc.measure(branch,0)
    else:
        qc.measure(program.output_wires,list(range(len(program.output_wires))))
        if second is not None: qc.measure(branch,width-1)
    return qc


def full_register_estimate(*,bits=8,delta_layers=18,heads=16,key=128,value=128):
    """Representation-specific count, NOT a universal lower bound."""
    n=delta_layers*heads*key*value
    return {"basis_state_words":n,"basis_memory_qubits_if_all_resident":n*bits,
            "word_bits":bits,"excludes":["activations","attention KV","work ancillas","token selector","error correction"],
            "full_pretrained_circuit_compiled":False}
