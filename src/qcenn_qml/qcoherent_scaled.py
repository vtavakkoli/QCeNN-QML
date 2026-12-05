"""V4.1 static scale-aware reversible scalar graph.

Calibration is offline on a disjoint fixed input bank. A scale is an
immutable compilation constant, never a runtime activation readout.
Raw token indices/flags are exact unsigned codes. Every arithmetic word
has a physical scale, while a shared logit scale preserves argmax order.
"""
import math
from collections import Counter
from .qwen35_qcoherent import Graph,Node


class ScaledGraph(Graph):
    epsilon=1e-8
    step_floor=1e-10

    def __init__(self,fmt,ninputs):
        super().__init__(fmt,ninputs)
        self.raw_nodes=set()
        self.physical_constants={}
        self.groups=[]
        self.embedding_domains={}
        self.logit_groups=[]
        self.scales=None

    def raw(self,code):
        if not 0<=code<=self.f.mask: raise ValueError("Raw code overflow")
        if code not in self.constants:
            i=self.node("constant",(),lambda:code)
            self.constants[code]=i; self.raw_nodes.add(i)
        return self.constants[code]

    def const(self,x):
        x=float(x)
        if not math.isfinite(x): raise ValueError("Nonfinite coefficient")
        if x not in self.physical_constants:
            self.physical_constants[x]=self.node("constant",(),lambda:x)
        return self.physical_constants[x]

    def unary(self,name,a,fn): return self.node(name,(a,),fn)
    def binary(self,name,a,b,fn): return self.node(name,(a,b),fn)

    def sigmoid(self,a):
        return self.unary("sigmoid",a,lambda x:1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x)))

    def softplus(self,a):
        return self.unary("softplus",a,lambda x:max(x,0.)+math.log1p(math.exp(-abs(x))))

    def norm(self,x,gains=None,*,rms=True):
        n=len(x)
        square=self.sum(self.scale(self.mul(a,a),1/n if rms else 1.) for a in x)
        inv=self.unary("inverse_root",square,lambda a:1/math.sqrt(max(a,0.)+self.epsilon))
        if gains is None: gains=[1.]*n
        return [self.scale(self.mul(a,inv),gain) for a,gain in zip(x,gains,strict=True)]

    def choose(self,flag,a,b):
        if (a in self.raw_nodes)!=(b in self.raw_nodes):
            raise ValueError("Cannot select between raw and physical words")
        i=self.node("select",(flag,a,b),lambda c,x,y:y if int(c)&1 else x)
        if a in self.raw_nodes: self.raw_nodes.add(i)
        else: self.groups.append((a,b,i))
        return i

    def argmax(self,words):
        if not words or len(words)>self.f.mask+1: raise ValueError("Vocabulary exceeds index word")
        self.logit_groups.append(tuple(words))
        self.groups.append(tuple(words))
        best=words[0]; index=self.raw(0)
        for i,w in enumerate(words[1:],1):
            gt=self.node("signed_gt",(w,best),lambda a,b:int(a>b))
            self.raw_nodes.add(gt)
            index=self.choose(gt,index,self.raw(i)); best=self.choose(gt,best,w)
        return index

    def embedding_lookup(self,token,table):
        if token not in self.raw_nodes: raise ValueError("Expected raw token index")
        out=[]
        for i in range(len(table[0])):
            values=tuple(float(row[i]) for row in table)
            j=self.node("token_embedding_lookup",(token,),lambda code,v=values:v[int(code)] if 0<=int(code)<len(v) else 0.)
            self.embedding_domains[j]=values
            out.append(j)
        return out

    def floating(self,inputs):
        if len(inputs)!=self.ninputs: raise ValueError("Input width")
        vals=list(map(float,inputs))
        for node in self.nodes[self.ninputs:]:
            vals.append(node.fn(*(vals[a] for a in node.args)))
        if not all(math.isfinite(x) for x in vals): raise ValueError("Nonfinite float trace")
        return vals

    def calibrate(self,inputs,*,headroom=1.15,percentile=.98):
        if self.scales is not None: raise RuntimeError("Scales already frozen")
        if len(inputs)<2 or headroom<1 or not math.isfinite(headroom) or not 0<percentile<=1:
            raise ValueError("Calibration bank/headroom/percentile")
        traces=[self.floating(row) for row in inputs]
        def robust(values):
            vals=sorted(abs(x) for x in values if x!=0)
            return vals[max(0,math.ceil(percentile*len(vals))-1)] if vals else 0.
        peaks=[robust(row[i] for row in traces) for i in range(len(self.nodes))]
        for i,domain in self.embedding_domains.items():
            peaks[i]=max(peaks[i],*(abs(x) for x in domain))
        # Conservative nonzero floor for nodes unseen during calibration.
        # Constants may be zero; a zero step is never permitted.
        for i,node in enumerate(self.nodes):
            if i in self.raw_nodes: continue
            if peaks[i]==0 and node.args and node.kind!="constant":
                p=[peaks[a] for a in node.args if a not in self.raw_nodes]
                if node.kind=="mul" and len(p)==2: peaks[i]=p[0]*p[1]
                elif p: peaks[i]=max(p)
        parents=list(range(len(peaks)))
        def root(i):
            while parents[i]!=i:
                parents[i]=parents[parents[i]]; i=parents[i]
            return i
        for group in self.groups:
            for i in group[1:]: parents[root(i)]=root(group[0])
        group_peaks={}
        for i,p in enumerate(peaks):
            k=root(i); group_peaks[k]=max(group_peaks.get(k,0.),p)
        maxcode=(1<<(self.f.bits-1))-1
        self.scales=[]
        for i,node in enumerate(self.nodes):
            if i in self.raw_nodes: scale=1.
            elif node.kind=="constant":
                # Encode a physical constant at its own exact scale.
                scale=abs(node.fn())/maxcode if node.fn() else 1.
            else: scale=max(1e-15,group_peaks[root(i)]*headroom/maxcode)
            self.scales.append(scale)
        # Shared-scale groups may include a constant in a generic graph.
        for group in self.groups:
            if any(i in self.raw_nodes for i in group): raise ValueError("Physical group contains index")
            k=root(group[0])
            scale=max(1e-15,group_peaks[k]*headroom/maxcode)
            for i in group: self.scales[i]=scale
        return self.scales

    def encode_node(self,i,x):
        if self.scales is None: raise RuntimeError("Calibrate first")
        if i in self.raw_nodes:
            if int(x)!=x or not 0<=x<=self.f.mask: raise ValueError("Invalid raw code")
            return int(x),False
        n=round(x/self.scales[i])
        lo=-(1<<(self.f.bits-1)); hi=(1<<(self.f.bits-1))-1
        return min(hi,max(lo,n))&self.f.mask,not lo<=n<=hi

    def decode_node(self,i,code):
        return code if i in self.raw_nodes else self.f.signed(code)*self.scales[i]

    def evaluate_codes(self,inputs,outputs):
        if len(inputs)!=self.ninputs: raise ValueError("Input width")
        codes=[]; stats=Counter(); kinds=Counter()
        def add(i,x):
            c,sat=self.encode_node(i,x)
            codes.append(c)
            if i not in self.raw_nodes:
                stats["quantized_values"]+=1
                stats["saturated_values"]+=int(sat)
                stats["rounded_to_zero"]+=int(c==0 and x!=0)
                if sat: kinds[self.nodes[i].kind]+=1
        for i,x in enumerate(inputs): add(i,float(x))
        for i,node in enumerate(self.nodes[self.ninputs:],self.ninputs):
            add(i,node.fn(*(self.decode_node(a,codes[a]) for a in node.args)))
        stats["saturation_by_operator"]=dict(kinds)
        return [codes[i] for i in outputs],dict(stats),codes

    def reference(self,inputs,outputs): return self.evaluate_codes(inputs,outputs)[0]

    def packed(self,inputs):
        if len(inputs)!=self.ninputs: raise ValueError("Input width")
        return sum(self.encode_node(i,x)[0]<<(i*self.f.bits) for i,x in enumerate(inputs))

    def local_table(self,i):
        node=self.nodes[i]
        unique=tuple(dict.fromkeys(node.args))
        if len(unique)>2: raise ValueError("Only scalar tables; select handled separately")
        b=self.f.bits; mask=self.f.mask
        positions=[unique.index(a) for a in node.args]
        values=[]
        for code in range(1<<(b*len(unique))):
            args=[self.decode_node(a,(code>>(b*p))&mask) for a,p in zip(node.args,positions,strict=True)]
            values.append(self.encode_node(i,node.fn(*args))[0])
        return unique,values

    def decode_outputs(self,outputs,codes):
        return [self.decode_node(i,c) for i,c in zip(outputs,codes,strict=True)]
