"""QFull: extend QCeNN-Qwen inference to the remaining text decoder arithmetic.

All original pretrained text weights and embeddings are retained. The default
path is a differentiable expectation emulator; selected circuit calls can
instead be measured. No claim of coherent memory or quantum speedup.
"""
import contextlib
import json
import math
from functools import lru_cache
from time import perf_counter
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .qwen35_final import ExpectationBackend, converted, FAMILIES
from .qwen35_hybrid import module_map, unit, delta_scan
from .qwen35_extended import ExtendedBackend, decoder_modules, rms_circuit, decode_rms

NEW=("projection","conv","gates","rope","normalization","adapter","residual","recurrence")
ALL=("attention","delta","norm","mlp","head")+NEW
FUNCTIONS={"sigmoid":(-16.,16.,1.),"softplus":(-16.,16.,17.),
           "expneg":(0.,32.,1.),"rsqrt":(.5,1.,math.sqrt(2.)),
           "sqrt":(.5,1.,1.)}
BITS=10
LEVELS=(1<<BITS)-1


def table_value(name,x):
    if name=="sigmoid": return torch.sigmoid(x)
    if name=="softplus": return F.softplus(x)
    if name=="expneg": return torch.exp(-x)
    if name=="rsqrt": return torch.rsqrt(x)
    if name=="sqrt": return torch.sqrt(x)
    raise ValueError(name)


@lru_cache(maxsize=8)
def angles(name):
    lo,hi,scale=FUNCTIONS[name]
    values=table_value(name,torch.linspace(lo,hi,LEVELS+1,dtype=torch.float64)).numpy()
    return tuple(2*np.arcsin(np.sqrt(np.clip(values/scale,0.,1.))))


def real_overlap(a,b,max_qubits):
    """Signed real amplitude preparation by explicit uniformly controlled RY.

    No StatePreparation/HLS synthesis, including zero-padded tail blocks.
    Higher nodes split positive subtree norms; last-level signed atan2
    preserves the signs of both leaf amplitudes. Address is little endian.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid overlap inputs")
    n=max(1,(len(a)-1).bit_length()); width=n+1
    if width>max_qubits: raise RuntimeError("Overlap width budget")
    vectors=[]; norms=[]
    for x in (a,b):
        norm=float(np.linalg.norm(x)); p=np.zeros(1<<n)
        if norm: p[:len(x)]=x/norm
        else: p[0]=1.
        vectors.append(p); norms.append(norm)
    v=np.concatenate(vectors)/math.sqrt(2.)
    qc=QuantumCircuit(width,1)
    for target in range(width-1,-1,-1):
        groups=v.reshape(-1,2,1<<target)
        if target:
            left=np.linalg.norm(groups[:,0,:],axis=-1); right=np.linalg.norm(groups[:,1,:],axis=-1)
        else:
            left=groups[:,0,0]; right=groups[:,1,0]
        theta=(2*np.arctan2(right,left)).tolist()
        if target==width-1: qc.ry(theta[0],target)
        else: qc.append(UCRYGate(theta),[target,*range(target+1,width)])
    qc.h(n); qc.measure(n,0)
    return qc,norms[0]*norms[1]


def decode_signed(counts,shots,scale):
    if sum(counts.values())!=shots or set(counts)-{"0","1"}:
        raise RuntimeError("Invalid overlap counts")
    return scale*(counts.get("0",0)-counts.get("1",0))/shots


class NarrowMeasured(ExtendedBackend):
    """Audited measured primitive runner, replacing fragile wide HLS loading."""
    def run_jobs(self,layer,kind,jobs,build,decode):
        from qiskit import transpile
        if self.stats["circuits"]+len(jobs)>self.args.max_circuits:
            raise RuntimeError("Circuit budget exhausted; no fallback")
        values=[]
        for start in range(0,len(jobs),self.args.batch_circuits):
            batch=jobs[start:start+self.args.batch_circuits]
            seed=int(np.random.SeedSequence([self.args.seed,self.sample,self.stats["circuits"],0x5146]).generate_state(1)[0])&0x7fffffff
            tick=perf_counter(); built=[build(job) for job in batch]
            circuits=transpile([p[0] for p in built],basis_gates=["u","cx"],optimization_level=0,seed_transpiler=seed,num_processes=1)
            self.stats["compile_seconds"]+=perf_counter()-tick
            if any(q.num_qubits>self.args.max_qubits for q in circuits): raise RuntimeError("Width budget")
            tick=perf_counter(); result=self.sim.run(circuits,shots=self.args.shots,seed_simulator=seed).result()
            self.stats["simulation_seconds"]+=perf_counter()-tick
            if not result.success: raise RuntimeError(str(result.status))
            record=self.stats["layers"].setdefault(str(layer),{"circuits":0,"shots":0,"kinds":{}})
            kr=record["kinds"].setdefault(kind,{"circuits":0,"shots":0})
            with self.audit.open("a",encoding="utf-8") as log:
                for i,(job,qc,(_,metadata)) in enumerate(zip(batch,circuits,built,strict=True)):
                    counts=result.get_counts(i)
                    if sum(counts.values())!=self.args.shots: raise RuntimeError("Shot count mismatch")
                    val=float(decode(counts,metadata))
                    if not math.isfinite(val): raise RuntimeError("Nonfinite measured output")
                    cx=int(qc.count_ops().get("cx",0)); depth=qc.depth()
                    for obj in (self.stats,record,kr):
                        obj["circuits"]+=1; obj["shots"]+=self.args.shots
                    self.stats["max_qubits"]=max(self.stats["max_qubits"],qc.num_qubits)
                    self.stats["max_depth"]=max(self.stats["max_depth"],depth)
                    self.stats["cx_total"]+=cx; self.stats["cx_shot_weighted"]+=cx*self.args.shots
                    log.write(json.dumps({"sample":self.sample,"layer":layer,"kind":kind,"tag":job[0],
                        "counts":counts,"value":val,"encoding":metadata,"seed":seed,"qubits":qc.num_qubits,
                        "depth":depth,"cx":cx},allow_nan=False)+"\n")
                    values.append(val)
            print("MEASURED",layer,kind,self.stats["circuits"],"/",self.args.max_circuits,flush=True)
        return values

    def measure(self,layer,kind,pairs):
        def build(job):
            qc,scale=real_overlap(job[1],job[2],self.args.max_qubits)
            return qc,{"norm_product":scale}
        return self.run_jobs(layer,kind,pairs,build,lambda c,m:decode_signed(c,self.args.shots,m["norm_product"]))

    def products(self,layer,kind,a,b,sa,sb,call):
        from qiskit import QuantumCircuit
        shape=a.shape; device=a.device
        a,b,sa,sb=[x.detach().float().reshape(-1).cpu().numpy() for x in (a,b,sa,sb)]
        def build(job):
            _,i=job; x=float(a[i]); y=float(b[i]); sx=float(sa[i]); sy=float(sb[i])
            qc=QuantumCircuit(2,2)
            qc.ry(math.acos(float(np.clip(x/sx if sx else 0.,-1.,1.))),0)
            qc.ry(math.acos(float(np.clip(y/sy if sy else 0.,-1.,1.))),1)
            qc.measure([0,1],[0,1])
            return qc,{"scale_a":sx,"scale_b":sy,"a":x,"b":y}
        def decode(c,m):
            if set(c)-{"00","01","10","11"}: raise RuntimeError("Invalid product counts")
            return m["scale_a"]*m["scale_b"]*(c.get("00",0)+c.get("11",0)-c.get("01",0)-c.get("10",0))/self.args.shots
        jobs=[((call,i),i) for i in range(len(a))]
        return torch.tensor(self.run_jobs(layer,kind,jobs,build,decode),device=device,dtype=torch.float32).reshape(shape)

    def function(self,layer,kind,name,codes,call):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate
        shape=codes.shape; device=codes.device
        codes=codes.detach().reshape(-1).cpu().tolist()
        scale=FUNCTIONS[name][2]
        def build(job):
            _,code=job
            qc=QuantumCircuit(BITS+1,1)
            for i in range(BITS):
                if (code>>i)&1: qc.x(i)
            qc.append(UCRYGate(list(angles(name))),[BITS,*range(BITS)])
            qc.measure(BITS,0)
            return qc,{"function":name,"code":code,"scale":scale,"bits":BITS}
        def decode(c,m):
            if set(c)-{"0","1"}: raise RuntimeError("Invalid function counts")
            return m["scale"]*c.get("1",0)/self.args.shots
        jobs=[((call,i),int(code)) for i,code in enumerate(codes)]
        return torch.tensor(self.run_jobs(layer,kind,jobs,build,decode),device=device,dtype=torch.float32).reshape(shape)

    def moments(self,layer,kind,x,call):
        shape=x.shape; rows=x.detach().float().reshape(-1,shape[-1]).cpu().numpy()
        def build(job):
            qc,scale=rms_circuit(job[1],self.args.max_qubits)
            return qc,{"scale":scale}
        means=self.run_jobs(layer,kind,[((call,i),row) for i,row in enumerate(rows)],build,
                            lambda c,m:decode_rms(c,self.args.shots,m["scale"]))
        if any(np.any(row) and m<=0 for row,m in zip(rows,means,strict=True)):
            raise RuntimeError("Nonzero norm with zero measured mass; raise shots")
        return torch.tensor(means,device=x.device,dtype=torch.float32).reshape(*shape[:-1],1)


class QFullBackend(ExpectationBackend):
    def __init__(self,shots=1048576,noise=0.,seed=42,device="cpu",*,families=NEW,block=128,
                 measured=None,measure_families=(),measure_layers=(),measure_kinds=(),planning=False):
        super().__init__(shots,noise,seed,device)
        if block<2 or block>256 or block&(block-1): raise ValueError("Block must be a power of two in 2..256")
        self.families=set(families); self.block=block
        self.measured=measured; self.measure_families=set(measure_families)
        self.measure_layers=set(measure_layers); self.measure_kinds=set(measure_kinds); self.planning=planning
        if not self.families<=set(NEW) or not self.measure_families<=set(ALL):
            raise ValueError("Unknown operator family")
        self.coverage={}; self.planned={}; self.clipping={}; self.call_id=0

    def enabled(self,family): return family in self.families

    def route(self,i,family,kind,n):
        self.call_id+=1
        key=f"{i}:{family}:{kind}"
        r=self.coverage.setdefault(key,{"calls":0,"logical_circuits":0})
        r["calls"]+=1; r["logical_circuits"]+=int(n)
        selected=family in self.measure_families and i in self.measure_layers and (not self.measure_kinds or kind in self.measure_kinds)
        if selected: self.planned[key]=self.planned.get(key,0)+int(n)
        return selected and self.measured is not None and not self.planning

    def pair(self,i,family,kind,a,b):
        a,b=torch.broadcast_tensors(a.float(),b.float())
        shape=a.shape[:-1]; d=a.shape[-1]
        rows=a.numel()//d
        blocks=math.ceil(d/self.block)
        actual=self.route(i,family,kind,rows*blocks); call=self.call_id
        if actual:
            an=a.detach().reshape(rows,d).cpu().numpy(); bn=b.detach().reshape(rows,d).cpu().numpy()
            result=np.zeros(rows,np.float32)
            for off in range(0,d,self.block):
                for start in range(0,rows,self.measured.args.batch_circuits):
                    jobs=[((call,r,off),an[r,off:off+self.block],bn[r,off:off+self.block])
                          for r in range(start,min(rows,start+self.measured.args.batch_circuits))]
                    result[start:start+len(jobs)]+=np.asarray(self.measured.measure(i,kind,jobs),np.float32)
            y=torch.from_numpy(result).to(a.device).reshape(shape)
            self.measured.compare(i,kind,y,(a*b).sum(-1))
            return y
        if not self.noise: return (a*b).sum(-1)
        y=0.
        for aa,bb in zip(a.split(self.block,-1),b.split(self.block,-1),strict=True):
            m=(aa*bb).sum(-1); energy=aa.square().sum(-1)*bb.square().sum(-1)
            limit=energy.detach().clamp_min(0).sqrt()
            y=y+self.perturb(m,energy-m.square(),-limit,limit)
        return y

    def add(self,i,family,kind,a,b):
        a,b=torch.broadcast_tensors(a.float(),b.float())
        return self.pair(i,family,kind,torch.stack((a,b),-1),torch.ones_like(a[...,None]).expand(*a.shape,2))

    def mul(self,i,family,kind,a,b):
        a,b=torch.broadcast_tensors(a.float(),b.float())
        actual=self.route(i,family,kind,a.numel())
        if not actual and not self.noise: return a*b
        # Scale the entire last-axis row, never use |a_j*b_j| as per-element
        # encoding scale. This preserves a nontrivial measured Z parity.
        def scale(x):
            s=x.detach().abs().amax(-1,keepdim=True)
            # If a row has only one coordinate, use a power-of-two bound
            # instead of classically computing the exact scalar magnitude
            # product in the readout scaling.
            if x.shape[-1]==1:
                _,exponent=torch.frexp(s)
                s=torch.where(s>0,torch.exp2(exponent.float()),s)
            return s.expand_as(x)
        sa=scale(a); sb=scale(b)
        if actual:
            y=self.measured.products(i,kind,a,b,sa,sb,self.call_id).to(a.device)
            self.measured.compare(i,kind,y,a*b)
            return y
        mean=a*b; limit=sa*sb
        return self.perturb(mean,limit.square()-mean.square(),-limit,limit)

    def function(self,i,family,kind,name,x):
        x=x.float(); multiplier=None
        if name in ("rsqrt","sqrt"):
            if not bool(torch.all(x>0)): raise RuntimeError("Positive norm argument required")
            mantissa,exponent=torch.frexp(x)
            multiplier=torch.exp2(exponent.float()*(-.5 if name=="rsqrt" else .5))
            # frexp exponent is discrete; STE below differentiates full function.
            z=mantissa
        else: z=x
        lo,hi,scale=FUNCTIONS[name]
        codes=((z-lo)*(LEVELS/(hi-lo))).round().clamp(0,LEVELS).to(torch.int64)
        # Record clipping in evaluation/planning, without GPU synchronization
        # on every differentiable training operator.
        if self.planning or self.measured is not None:
            self.clipping[kind]=self.clipping.get(kind,0)+int(((z<lo)|(z>hi)).sum())
        actual=self.route(i,family,kind,x.numel())
        if actual:
            y=self.measured.function(i,kind,name,codes,self.call_id)
            if multiplier is not None: y=y*multiplier
            hard=table_value(name,lo+codes.float()*((hi-lo)/LEVELS))
            if multiplier is not None: hard=hard*multiplier
            self.measured.compare(i,kind+"-vs-encoded",y,hard)
            self.measured.compare(i,kind+"-vs-native",y,table_value(name,x))
            return y
        encoded=lo+codes.float()*((hi-lo)/LEVELS)
        hard=table_value(name,encoded)
        if multiplier is not None: hard=hard*multiplier
        exact=table_value(name,x)
        y=exact+(hard-exact).detach()
        if self.noise:
            # Bernoulli variance in table output units, then range rescale.
            raw=hard if multiplier is None else hard/multiplier
            variance=raw*(scale-raw)
            if multiplier is not None: variance=variance*multiplier.square()
            y=self.perturb(y,variance)
            limit=scale if multiplier is None else scale*multiplier
            y=torch.minimum(y.clamp_min(0.),torch.as_tensor(limit,device=y.device))
        return y

    def moments(self,i,family,kind,x):
        x=x.float(); actual=self.route(i,family,kind,x.numel()//x.shape[-1])
        if actual:
            y=self.measured.moments(i,kind,x,self.call_id)
            self.measured.compare(i,kind,y,x.square().mean(-1,keepdim=True))
            return y
        ms=x.square().mean(-1,keepdim=True)
        if not self.noise: return ms
        scale=x.detach().abs().amax(-1,keepdim=True).square()
        return torch.maximum(self.perturb(ms,ms*(scale-ms),torch.zeros_like(ms),scale),scale/self.shots)

    def normalized(self,i,kind,x,eps,gain,extra=1.):
        ms=self.moments(i,"normalization",kind+"-moment",x)
        denom=self.add(i,"normalization",kind+"-epsilon",ms,torch.full_like(ms,eps)).clamp_min(eps)
        inv=self.function(i,"normalization",kind+"-inverse-root","rsqrt",denom)
        y=self.mul(i,"normalization",kind+"-rescale",x,inv)
        return self.mul(i,"normalization",kind+"-weight",y,gain*extra)

    def linear(self,i,kind,x,weight,bias=None):
        family="projection" if kind.startswith("projection-") else "adapter" if kind.startswith("adapter-") else "head" if kind=="lm-head" else "mlp"
        a=x.reshape(-1,x.shape[-1]); d=a.shape[-1]; rows=len(a); cols=len(weight)
        # Bias is included as one extra overlap coordinate in the measured path.
        width=d+int(bias is not None); blocks=math.ceil(width/self.block)
        actual=self.route(i,family,kind,rows*cols*blocks); call=self.call_id
        if actual:
            an=a.detach().float().cpu().numpy(); wn=weight.detach().float().cpu().numpy()
            if bias is not None:
                an=np.concatenate((an,np.ones((rows,1),np.float32)),axis=-1)
                wn=np.concatenate((wn,bias.detach().float().cpu().numpy()[:,None]),axis=-1)
            out=np.zeros((rows,cols),np.float32)
            for off in range(0,width,self.block):
                flat=out.reshape(-1)
                for start in range(0,rows*cols,self.measured.args.batch_circuits):
                    jobs=[]
                    for index in range(start,min(rows*cols,start+self.measured.args.batch_circuits)):
                        r,c=divmod(index,cols)
                        jobs.append(((call,r,c,off),an[r,off:off+self.block],wn[c,off:off+self.block]))
                    flat[start:start+len(jobs)]+=np.asarray(self.measured.measure(i,kind,jobs),np.float32)
            y=torch.from_numpy(out).to(x.device).reshape(*x.shape[:-1],cols).to(x.dtype)
            exact=F.linear(x.float(),weight.float(),None if bias is None else bias.float()).to(x.dtype)
            self.measured.compare(i,kind,y,exact)
            return y
        if not self.noise: return F.linear(x,weight,bias)
        # Keep GEMMs in native dtype; approximate independent block variance.
        # Chunk output vocab to cap memory. No full FP32 weight copy.
        if bias is not None:
            a=torch.cat((a,torch.ones_like(a[:,:1])),-1)
            weight=torch.cat((weight,bias[:,None]),-1)
        out=[]
        for w in weight.split(8192,0):
            mean=0.; var=0.; cap=0.
            for aa,ww in zip(a.split(self.block,-1),w.split(self.block,-1),strict=True):
                dot=F.linear(aa,ww).float()
                energy=aa.float().square().sum(-1,keepdim=True)*ww.detach().float().square().sum(-1)[None,:]
                mean=mean+dot; var=var+(energy-dot.square()).clamp_min(0.); cap=cap+energy.detach().sqrt()
            out.append(self.perturb(mean,var,-cap,cap))
        return torch.cat(out,-1).reshape(*x.shape[:-1],cols).to(x.dtype)

    def norm(self,i,name,x,weight,eps):
        if self.enabled("normalization"):
            return self.normalized(i,name,x,eps,1.+weight.float()).to(x.dtype)
        if self.route(i,"norm",name,x.numel()//x.shape[-1]):
            return self.measured.norm(i,name,x,weight,eps)
        return super().norm(i,name,x,weight,eps)

    def swiglu(self,i,gate,up):
        if self.enabled("gates"):
            s=self.function(i,"gates","mlp-sigmoid","sigmoid",gate)
            g=self.mul(i,"gates","mlp-silu",gate,s)
            return self.mul(i,"gates","mlp-swiglu-product",g,up).to(gate.dtype)
        if self.route(i,"mlp","mlp-swiglu",gate.numel()):
            return self.measured.swiglu(i,gate,up)
        return super().swiglu(i,gate,up)

    def attention(self,i,q,k,allowed):
        n=int(allowed.sum()) if self.planning or self.measured is not None else math.prod(allowed.shape[:-2])*q.shape[-2]*(q.shape[-2]+1)//2
        if self.route(i,"attention","attention-qk",n):
            y=self.measured.attention(i,q,k,allowed)
            self.measured.compare(i,"attention-qk",y[allowed],super().attention(i,q,k,allowed)[allowed])
            return y
        return super().attention(i,q,k,allowed)

    def quantum_values(self,i,scores,values,allowed):
        n=math.prod(allowed.shape[:-1])*math.ceil(values.shape[-1]/8)
        if self.route(i,"attention","attention-softmax-value",n):
            y,w=self.measured.quantum_values(i,scores,values,allowed)
            ref,p=super().quantum_values(i,scores,values,allowed)
            self.measured.compare(i,"attention-softmax-value",y,ref)
            self.measured.compare(i,"attention-softmax-weights",w[allowed],p[allowed])
            return y,w
        return super().quantum_values(i,scores,values,allowed)

    def score_scale(self,i,dots,scaling,temp):
        if not self.enabled("gates"): return dots*scaling/temp
        return self.mul(i,"gates","attention-score-scale",dots,scaling/temp)

    def delta_conv(self,i,module,qkv,t):
        if self.enabled("conv"):
            if module.groups!=qkv.shape[1] or module.weight.shape[1]!=1 or module.stride!=(1,) or module.dilation!=(1,):
                raise RuntimeError("Expected depthwise stride-one causal convolution")
            k=module.weight.shape[-1]
            windows=F.pad(qkv,(k-1,0)).unfold(-1,k,1)
            w=module.weight[:,0,:][None,:,None,:]
            y=self.pair(i,"conv","causal-conv",windows,w)
            if module.bias is not None: y=self.add(i,"conv","conv-bias",y,module.bias[None,:,None])
            y=y[...,:t].to(qkv.dtype)
        else: y=module(qkv)[...,:t]
        if self.enabled("gates"):
            s=self.function(i,"gates","conv-sigmoid","sigmoid",y)
            return self.mul(i,"gates","conv-silu",y,s).to(y.dtype)
        return F.silu(y)

    def delta_decay(self,i,a,alog,bias):
        if not self.enabled("gates"): return -alog.float().exp()*F.softplus(a+bias.float())
        z=self.add(i,"gates","delta-decay-bias",a,bias.float())
        z=self.function(i,"gates","delta-softplus","softplus",z)
        return -self.mul(i,"gates","delta-decay-product",z,alog.float().exp()).clamp_min(0.)

    def delta_beta_bias(self,i,beta,bias):
        return self.add(i,"gates","delta-beta-bias",beta,bias) if self.enabled("gates") else beta+bias

    def delta_decay_scale(self,i,g,scale):
        return self.mul(i,"gates","delta-decay-scale",g,scale).clamp_max(0.) if self.enabled("gates") else g*scale

    def delta_beta(self,i,beta):
        return self.function(i,"gates","delta-beta","sigmoid",beta).clamp(0.,1.) if self.enabled("gates") else beta.sigmoid()

    def unit(self,i,kind,x,scale):
        if not self.enabled("normalization"): return unit(x)*scale
        return self.normalized(i,"delta-"+kind,x,1e-6/x.shape[-1],
                               torch.full_like(x,scale/math.sqrt(x.shape[-1])))

    def delta_state(self,i,q,k,v,g,beta):
        if not self.enabled("recurrence"):
            n=q.shape[0]*q.shape[1]*(q.shape[-2]**2+2*q.shape[-2]*v.shape[-1])
            if self.route(i,"delta","delta-state",n): return self.measured.delta_state(i,q,k,v,g,beta)
            return super().delta_state(i,q,k,v,g,beta)
        b,h,t,d=q.shape
        # Fast deterministic expectation path: same fixed-point decay table,
        # batched triangular algebra, not measured execution. Planning and
        # measured/noisy mode use the explicit causal recurrence below.
        if not self.noise and self.measured is None and not self.planning:
            qf,kf,vf=q.float(),k.float(),v.float()
            c=g.float().cumsum(-1)
            lower=torch.ones(t,t,dtype=torch.bool,device=q.device).tril()
            gaps=(c[...,None,:]-c[..., :,None]).clamp_min(0.)
            decay=self.function(i,"recurrence","recurrent-exponential","expneg",gaps).masked_fill(~lower,0.)
            qk=qf@kf.transpose(-1,-2); kk=kf@kf.transpose(-1,-2)
            system=(kk*decay*beta[..., :,None]).tril(-1)+torch.eye(t,device=q.device,dtype=torch.float32)
            rhs=vf*beta[..., :,None]
            u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True)
            self.route(i,"recurrence","recurrent-qk",b*h*t*(t+1)//2*math.ceil(d/self.block))
            self.route(i,"recurrence","recurrent-kk",b*h*t*(t-1)//2*math.ceil(d/self.block))
            return (qk*decay)@u
        # Causal qk and strictly causal kk: one aligned dot per needed pair.
        qk=[]; kk=[]; u=[]; y=[]
        for j in range(t):
            qk.append(self.pair(i,"recurrence","recurrent-qk",q[...,j:j+1,:],k[...,:j+1,:]))
            if j: kk.append(self.pair(i,"recurrence","recurrent-kk",k[...,j:j+1,:],k[...,:j,:]))
            else: kk.append(g[...,:0])
        # Direct interval sums avoid subtracting two large noisy prefixes.
        # The structural diagonal exp(0)=1 is exact, with no dynamic input.
        for j in range(t):
            if j:
                mask=torch.ones(j,j,device=g.device,dtype=torch.float32).triu()
                dif=self.pair(i,"recurrence","recurrent-decay-gap",-g[...,None,1:j+1],mask).clamp_min(0.)
                past=self.function(i,"recurrence","recurrent-exponential","expneg",dif)
                decay=torch.cat((past,torch.ones_like(g[...,j:j+1])),-1)
            else: decay=torch.ones_like(g[...,j:j+1])
            if j:
                coef=self.mul(i,"recurrence","recurrent-write-decay",decay[...,:j],kk[j])
                coef=-self.mul(i,"recurrence","recurrent-write-beta",coef,beta[...,j,None])
                a=torch.cat((beta[...,j,None],coef),-1)
                vals=torch.cat((v[...,j:j+1,:].float(),torch.stack(u,-2)),-2)
            else:
                a=beta[...,j,None]; vals=v[...,j:j+1,:].float()
            u.append(self.pair(i,"recurrence","recurrent-innovation",a[...,None,:],vals.transpose(-1,-2)))
            coef=self.mul(i,"recurrence","recurrent-read-coeff",decay,qk[j])
            y.append(self.pair(i,"recurrence","recurrent-readout",coef[...,None,:],torch.stack(u,-1)))
        return torch.stack(y,-2)


@contextlib.contextmanager
def qfull(model,bank,cal,backend,*,head_ids=None):
    """Run the actual 24-layer Qwen text decoder with QFull operator dispatch."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    full,delta=module_map(model); layers=decoder_modules(model)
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
        with converted(model,bank,cal,backend,FAMILIES,head_ids=head_ids,arithmetic=backend if backend.families else None):
            yield
    finally:
        for module,name,fn in reversed(saved): setattr(module,name,fn)
