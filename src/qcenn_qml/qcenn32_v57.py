"""V5.7: measured variance-bound partitions, fused gates and isolation.

Selected operators always return sampled outputs. Isolation deliberately
keeps other families deterministic; it is not a full-prefix conversion.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from .qcenn32_v53 import ARITHMETIC
from .qcenn32_v55 import pow2_scale
from .qcenn32_v56 import (
    PrecisionMeasured as V56Measured, V56Backend,
    block_for, blocks, positive_map, shots_for, quality_failures,
    capture_layers, hidden_errors, validate_prior as validate_v56_prior,
    VERSION as V56_VERSION,
)
from .qcenn32_v57_kernels import partition, partition_bound
from .qwen35_qfull import FUNCTIONS, LEVELS, table_value

VERSION="qcenn32-v5.7-variance-fusion"
FAMILIES=tuple(sorted(set(ARITHMETIC)|{"recurrence"}))


def families(raw):
    if raw=="all":
        return []
    value=raw.split(",")
    if len(set(value))!=len(value) or any(x not in FAMILIES for x in value):
        raise ValueError("Invalid sampled operator families")
    return sorted(value)


def validate_prior(prior,args):
    if prior.get("version")!=VERSION or args.sample_families or prior.get("configuration",{}).get("sample_families")!=[]:
        raise ValueError("Full-scope V5.7 predecessor required")
    for k in ("partition_policy","fused_swiglu","sample_families"):
        if prior["configuration"].get(k)!=getattr(args,k):
            raise ValueError("Prerequisite policy mismatch: "+k)
    validate_v56_prior({**prior,"version":V56_VERSION},args)


class PrecisionMeasured(V56Measured):
    def full_linear(self,layer,kind,x,weight,bias,call):
        size=block_for(kind,self.args)
        width=x.shape[-1]+int(bias is not None)
        if self.args.partition_policy=="contiguous" or not size or size>=width:
            return super().full_linear(layer,kind,x,weight,bias,call)
        a=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        w=weight.detach().float().cpu().numpy()
        if bias is not None:
            a=np.concatenate((a,np.ones((len(a),1),np.float32)),axis=-1)
            w=np.concatenate((w,bias.detach().float().cpu().numpy()[:,None]),axis=-1)
        n=len(a)*len(w)
        out=np.zeros(n,np.float64)
        # Keep the working set bounded. All coordinates appear once per dot.
        # Audit records preserve the actual selected block operands via
        # the checkpoint digest; record aggregate variance bounds separately.
        rec=self.stats.setdefault("partition_bounds",{}).setdefault(f"{layer}:{kind}",
            {"dots":0,"contiguous":0.0,"selected":0.0})
        base_order=np.arange(width)
        for start in range(0,n,self.args.batch_circuits):
            stop=min(start+self.args.batch_circuits,n)
            orders=[]
            for idx in range(start,stop):
                i,j=divmod(idx,len(w))
                order=partition(a[i],w[j],size)
                rec["dots"]+=1
                rec["contiguous"]+=partition_bound(a[i],w[j],base_order,size)
                rec["selected"]+=partition_bound(a[i],w[j],order,size)
                orders.append(order)
            for off in range(0,width,size):
                jobs=[]
                for idx,order in zip(range(start,stop),orders,strict=True):
                    i,j=divmod(idx,len(w))
                    ind=order[off:off+size]
                    jobs.append(((call,i,j,off),a[i,ind],w[j,ind]))
                out[start:stop]+=np.asarray(self.measure(layer,kind,jobs),np.float64)
        y=torch.from_numpy(out.astype(np.float32).reshape(*x.shape[:-1],len(w))).to(x.device).to(x.dtype)
        self.compare(layer,kind,y,F.linear(x,weight,bias))
        return y

    def fused(self,layer,gate,up,call):
        if gate.shape!=up.shape:
            raise ValueError("Fused activation shape mismatch")
        arrays=[x.detach().float().reshape(-1).cpu().numpy()
                for x in (gate,up,pow2_scale(gate),pow2_scale(up))]
        jobs=[((call,i),*(float(a[i]) for a in arrays)) for i in range(len(arrays[0]))]
        records=self._parallel(layer,"mlp-fused-swiglu","fused_swiglu_v57",jobs)
        result=np.asarray([r["value"] for r in records],dtype=np.float32)
        self.stats["fused_clipped"]=self.stats.get("fused_clipped",0)+sum(
            bool(r["encoding"]["clipped"]) for r in records)
        return torch.from_numpy(result).reshape(gate.shape).to(gate.device,non_blocking=False)


class V57Backend(V56Backend):
    def __init__(self,*,precision,**kwargs):
        super().__init__(precision=precision,**kwargs)
        if precision.sample_families:
            self.measure_families.intersection_update(precision.sample_families)

    def linear(self,i,kind,x,weight,bias=None):
        tiles=getattr(self,"probe_tiles",None)
        targets={"projection-in_proj_qkv","projection-out_proj",
                 "mlp-up_proj","mlp-down_proj","adapter-q-adapt-a",
                 "adapter-k-adapt-a","adapter-out-adapt-a"}
        if tiles is not None and i==0 and kind in targets and not any(
                t["operator"]==kind for t in tiles):
            # One deterministic, seeded 32-coordinate tile per selected operator.
            # These are actual layer-0 operands; the probe is not a full dot.
            rng=np.random.default_rng(self.precision.seed+sum(map(ord,kind)))
            width=x.shape[-1]
            row=int(rng.integers(len(weight)))
            start=int(rng.integers(max(1,width-32+1)))
            stop=min(start+32,width)
            tiles.append({"operator":kind,"row":row,"start":start,
                "a":x.detach().reshape(-1,width)[0,start:stop].float().cpu().numpy().copy(),
                "b":weight.detach()[row,start:stop].float().cpu().numpy().copy()})
        return super().linear(i,kind,x,weight,bias)

    def swiglu(self,i,gate,up):
        if not self.precision.fused_swiglu:
            return super().swiglu(i,gate,up)
        g=gate.float()
        lo,hi,_=FUNCTIONS["sigmoid"]
        code=((g-lo)*(LEVELS/(hi-lo))).round().clamp(0,LEVELS)
        encoded=lo+code*((hi-lo)/LEVELS)
        reference=g*table_value("sigmoid",encoded)*up.float()
        if self.route(i,"gates","mlp-fused-swiglu",gate.numel()):
            y=self.measured.fused(i,gate,up,self.call_id)
            self.measured.compare(i,"mlp-fused-swiglu",y,reference)
            return y.to(gate.dtype)
        return reference.to(gate.dtype)
