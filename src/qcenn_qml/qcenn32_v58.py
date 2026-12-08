"""V5.8 fixed-budget variance-allocated measured overlaps.

For each dot, allocate the same total shots as the V5.7 uniform policy
among its blocks in proportion to independent norm products. Planning
and execution retain exact per-operator circuit and total-shot counts.
No teacher values or exact dot products enter shot allocation.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from .qcenn32_v54 import ParallelMeasured
from .qcenn32_v57 import (PrecisionMeasured as V57Measured, V57Backend,
    validate_prior as validate_v57_prior, VERSION as V57_VERSION,
    families, shots_for, block_for, positive_map, quality_failures,
    capture_layers, hidden_errors)
from .qcenn32_v57_kernels import partition

VERSION = "qcenn32-v5.8-variance-allocation"


def allocate_shots(weights, average, quantum=1024, floor_fraction=0.25):
    """Integer largest-remainder allocation, fixed total, positive floor.

    Minimize the proxy sum of squared norm products divided by shots.
    Weights are norm products (square roots of variance upper bounds).
    Quantum-sized buckets allow efficient batching of equal-shot circuits.
    """
    w = np.asarray(weights, dtype=np.float64)
    if (w.ndim != 1 or not len(w) or not np.isfinite(w).all() or
            np.any(w < 0) or average < 1 or quantum < 1 or
            not 0 < floor_fraction <= 1):
        raise ValueError("Invalid allocation parameters")
    unit = math.gcd(int(average), int(quantum))
    units = int(average) // unit
    floor = max(1, math.ceil(units * floor_fraction))
    if units <= floor or not w.any():
        return np.full(len(w), average, dtype=np.int64)
    # Reserve the floor, then solve the continuous constrained optimum
    # (water filling), followed by deterministic largest-remainder rounding.
    n = len(w)
    total = units * n
    active = np.ones(n, dtype=bool)
    ideal = np.full(n, float(floor))
    remaining = total
    while active.any():
        mass = w[active].sum()
        if mass == 0:
            ideal[active] = remaining / active.sum()
            break
        proposal = remaining * w[active] / mass
        idx = np.flatnonzero(active)
        small = idx[proposal < floor]
        if not len(small):
            ideal[idx] = proposal
            break
        active[small] = False
        remaining -= floor * len(small)
    result = np.floor(ideal).astype(np.int64)
    left = total - int(result.sum())
    if not 0 <= left <= n:
        raise RuntimeError("Shot allocation rounding mismatch")
    order = np.argsort(-(ideal-result), kind="stable")
    result[order[:left]] += 1
    # Rounding can rarely make the proxy worse than uniform. In that case
    # retain uniform shots, using only input norm metadata for the decision.
    if np.sum(w*w/result) > np.sum(w*w/units):
        result.fill(units)
    result *= unit
    if np.any(result < 1) or int(result.sum()) != average*n:
        raise RuntimeError("Shot conservation failure")
    return result


def block_weights(a,b,order,size):
    aa=np.asarray(a,dtype=np.float64)[order]
    bb=np.asarray(b,dtype=np.float64)[order]
    starts=np.arange(0,len(order),size)
    return np.sqrt(np.add.reduceat(aa*aa,starts)*np.add.reduceat(bb*bb,starts))


def validate_prior(prior,args):
    if prior.get("version")!=VERSION:
        raise ValueError("V5.8 predecessor required")
    for k in ("shot_allocation","allocation_quantum","allocation_floor",
              "allocation_kinds"):
        if prior.get("configuration",{}).get(k)!=getattr(args,k):
            raise ValueError("Prerequisite policy mismatch: "+k)
    validate_v57_prior({**prior,"version":V57_VERSION},args)


class PrecisionMeasured(V57Measured):
    def full_linear(self,layer,kind,x,weight,bias,call):
        size=block_for(kind,self.args)
        width=x.shape[-1]+int(bias is not None)
        if (self.args.shot_allocation!="norm" or
                (self.args.allocation_kinds and kind not in self.args.allocation_kinds) or
                not size or size>=width):
            return super().full_linear(layer,kind,x,weight,bias,call)
        a=x.detach().float().reshape(-1,x.shape[-1]).cpu().numpy()
        w=weight.detach().float().cpu().numpy()
        if bias is not None:
            a=np.concatenate((a,np.ones((len(a),1),np.float32)),axis=-1)
            w=np.concatenate((w,bias.detach().float().cpu().numpy()[:,None]),axis=-1)
        n=len(a)*len(w)
        out=np.zeros(n,np.float64)
        avg=shots_for(kind,self.args)
        rec=self.stats.setdefault("shot_allocation",{}).setdefault(f"{layer}:{kind}",
            {"dots":0,"circuits":0,"shots":0,"min_shots":None,"max_shots":0,
             "uniform_variance_bound":0.0,"allocated_variance_bound":0.0})
        base_order=np.arange(width)
        # Group a bounded number of dots by shot count. Tags retain original
        # row/column and block positions; audit/checkpoint order is deterministic.
        # Larger bounded dot groups amortize worker dispatch across buckets;
        # the worker itself retains its original circuit batch limit.
        dot_batch=8*self.args.batch_circuits
        for start in range(0,n,dot_batch):
            stop=min(start+dot_batch,n)
            buckets={}
            for idx in range(start,stop):
                i,j=divmod(idx,len(w))
                order=(partition(a[i],w[j],size) if self.args.partition_policy=="min-bound"
                       else base_order)
                weights=block_weights(a[i],w[j],order,size)
                counts=allocate_shots(weights,avg,self.args.allocation_quantum,
                                      self.args.allocation_floor)
                rec["dots"]+=1
                rec["circuits"]+=len(counts)
                rec["shots"]+=int(counts.sum())
                low,high=int(counts.min()),int(counts.max())
                rec["min_shots"]=low if rec["min_shots"] is None else min(rec["min_shots"],low)
                rec["max_shots"]=max(rec["max_shots"],high)
                rec["uniform_variance_bound"]+=float(np.sum(weights**2/avg))
                rec["allocated_variance_bound"]+=float(np.sum(weights**2/counts))
                for off,shots in zip(range(0,width,size),counts,strict=True):
                    ind=order[off:off+size]
                    buckets.setdefault(int(shots),[]).append(
                        (idx,((call,i,j,off),a[i,ind],w[j,ind])))
            for shots,jobs in sorted(buckets.items()):
                original=self.args.shots
                self.args.shots=shots
                try:
                    records=ParallelMeasured._parallel(self,layer,kind,"overlap",
                                                       [job for _,job in jobs])
                finally:
                    self.args.shots=original
                for (idx,_),record in zip(jobs,records,strict=True):
                    out[idx]+=float(record["value"])
        y=torch.from_numpy(out.astype(np.float32).reshape(*x.shape[:-1],len(w))).to(
            x.device,non_blocking=False).to(x.dtype)
        self.compare(layer,kind,y,F.linear(x,weight,bias))
        return y


class V58Backend(V57Backend):
    """Same planned circuit counts; allocation conserves shots per dot."""
