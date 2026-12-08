"""V6.0 hybrid measured integer-table decoder integration.

Integer routes reuse measured digit readouts; all remaining selected routes
execute V5.8 sampled circuits. Unselected scopes are diagnostic classical
controls. Neither route is a fully coherent quantum LLM.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .qcenn32_v58 import (V58Backend, PrecisionMeasured as V58Measured,
    VERSION as V58_VERSION, validate_prior as validate_v58_prior,
    families, shots_for, block_for, positive_map, quality_failures,
    capture_layers, hidden_errors)
from .qcenn32_v60_integer import IntegerEngine, IntegerSimulator, table_cost

VERSION="qcenn32-v6.0-reversible-integer-hybrid"
INTEGER_FAMILIES={"projection","mlp","adapter","head","recurrence"}


def integer_families(raw):
    names=raw.split(",")
    if len(set(names))!=len(names) or not set(names)<=INTEGER_FAMILIES:
        raise ValueError("Invalid integer families")
    return sorted(names)


def validate_prior(prior,args):
    if prior.get("version")!=VERSION:
        raise ValueError("V6.0 prerequisite required")
    for k in ("integer_families","integer_bits","integer_block","integer_shots",
              "integer_tolerance"):
        if prior.get("configuration",{}).get(k)!=getattr(args,k):
            raise ValueError("Prerequisite integer policy mismatch: "+k)
    validate_v58_prior({**prior,"version":V58_VERSION},args)


class PrecisionMeasured(V58Measured):
    def prepare_integer(self):
        a=self.args
        sim=IntegerSimulator(a.integer_shots,a.seed,threads=min(a.threads,8))
        bits=[4,5] if a.integer_bits=="adaptive" else [int(a.integer_bits)]
        tables={}
        for b in bits:
            table=sim.table(b)
            # Validate the measured truth table, never replace its entries.
            m=(1<<(b-1))-1
            digits=np.arange(-m,m+1,dtype=np.int64)
            if not np.array_equal(table,digits[:,None]*digits[None,:]):
                raise RuntimeError("Measured reversible digit table failed verification")
            tables[b]=table
        if sim.stats["circuits"]!=table_cost(a.integer_bits):
            raise RuntimeError("Integer table resource mismatch")
        self.integer_engine=IntegerEngine(a.integer_bits,tables,a.integer_block,
                                          a.integer_tolerance)
        return sim


class V60Backend(V58Backend):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.integer_planned={}
        self.integer_outputs={}

    def integer_selected(self,i,family,kind):
        return (family in self.precision.integer_families and family in self.measure_families
                and i in self.measure_layers and
                (not self.measure_kinds or kind in self.measure_kinds))

    def integer_route(self,i,family,kind,outputs,width):
        self.call_id+=1
        key=f"{i}:{family}:{kind}"
        self.integer_planned[key]=self.integer_planned.get(key,0)+int(outputs*width*4)
        self.integer_outputs[key]=self.integer_outputs.get(key,0)+int(outputs)
        return key

    def linear(self,i,kind,x,weight,bias=None):
        family=("projection" if kind.startswith("projection-") else
                "adapter" if kind.startswith("adapter-") else
                "head" if kind=="lm-head" else "mlp")
        if not self.integer_selected(i,family,kind):
            return super().linear(i,kind,x,weight,bias)
        width=x.shape[-1]+int(bias is not None)
        outputs=(x.numel()//x.shape[-1])*len(weight)
        key=self.integer_route(i,family,kind,outputs,width)
        if self.planning or self.measured is None:
            return F.linear(x,weight,bias)
        a=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        w=weight.detach().float().cpu().numpy()
        if bias is not None:
            a=np.concatenate((a,np.ones((len(a),1),np.float32)),axis=-1)
            w=np.concatenate((w,bias.detach().float().cpu().numpy()[:,None]),axis=-1)
        out=self.measured.integer_engine.contract(a,w,key)
        y=torch.from_numpy(out.astype(np.float32)).reshape(
            *x.shape[:-1],len(w)).to(x.device,non_blocking=False).to(x.dtype)
        self.measured.compare(i,kind,y,F.linear(x,weight,bias))
        return y

    def pair(self,i,family,kind,a,b):
        # Only recurrent dot products, not arbitrary scalar add/mul routes.
        if family!="recurrence" or not self.integer_selected(i,family,kind):
            return super().pair(i,family,kind,a,b)
        a,b=torch.broadcast_tensors(a.float(),b.float())
        width=a.shape[-1]; outputs=a.numel()//width
        if width<2:
            return super().pair(i,family,kind,a,b)
        key=self.integer_route(i,family,kind,outputs,width)
        if self.planning or self.measured is None:
            return (a*b).sum(-1)
        an=a.detach().reshape(-1,width).cpu().numpy()
        bn=b.detach().reshape(-1,width).cpu().numpy()
        out=self.measured.integer_engine.contract(an,bn,key,paired=True)
        y=torch.from_numpy(out.astype(np.float32)).reshape(
            a.shape[:-1]).to(a.device,non_blocking=False)
        self.measured.compare(i,kind,y,(a*b).sum(-1))
        return y
