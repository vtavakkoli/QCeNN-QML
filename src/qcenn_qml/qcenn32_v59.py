"""V5.9: evidence-guided precision policies and progressive validation.

Keep V5.8 measured arithmetic unchanged for controlled replication.
The new experimental policies redistribute shots between operators;
no native arithmetic is substituted for selected measured outputs.
"""
import math
from .qcenn32_v58 import (V58Backend, PrecisionMeasured, VERSION as V58_VERSION,
    validate_prior as validate_v58_prior, shots_for, capture_layers,
    hidden_errors, positive_map, families, quality_failures)

VERSION="qcenn32-v5.9-progressive"

TARGETS=("projection-out_proj","mlp-down_proj","adapter-out-adapt-a")
FRONT=("projection-in_proj_qkv","projection-in_proj_z","projection-in_proj_a",
       "projection-in_proj_b","mlp-gate_proj","mlp-up_proj")
BLOCKS={k:128 for k in TARGETS}
SMALL={"adapter-q-adapt-a":524288,"adapter-k-adapt-a":524288,
       "recurrent-qk":262144,"recurrent-kk":262144}
OUTPUT={k:524288 for k in TARGETS}
G_OVERRIDES={**OUTPUT,**SMALL,**{k:131072 for k in FRONT}}
F_POLICY=(131072,65536,131072,128,32,524288,{**OUTPUT,**SMALL},BLOCKS)
G_POLICY=(65536,65536,65536,128,32,524288,G_OVERRIDES,BLOCKS)
STATE_TARGETS={k:131072 for k in (
    "q-normalize","k-normalize","q-divide-step","k-divide-step",
    "delta-query-rescale","delta-key-rescale","delta-gated-rescale",
    "delta-gated-weight","input_layernorm-rescale","input_layernorm-weight",
    "post_attention_layernorm-rescale","post_attention_layernorm-weight",
    "delta-output-gate","mlp-swiglu-product","mixer-residual","mlp-residual")}
STATE_TARGETS.update({"delta-gated-inverse-root":524288,"adapter-out-adapt-a":1048576})
TARGETED=(*G_POLICY[:6],{**G_OVERRIDES,**STATE_TARGETS},BLOCKS)
ECONOMY=(*G_POLICY[:6],{**G_OVERRIDES,**STATE_TARGETS,
          "mlp-down_proj":393216,"projection-out_proj":393216},BLOCKS)

CASES={
    "F59-state-replica":(F_POLICY,"all","min-bound",False,"norm",()),
    "G59-combined-replica":(G_POLICY,"all","min-bound",False,"norm",()),
    "H59-targeted-state":(TARGETED,"all","min-bound",False,"norm",()),
    "I59-economy":(ECONOMY,"all","min-bound",False,"norm",()),
}


def hidden_gate(expectation,teacher,threshold):
    return all(isinstance(v,(int,float)) and not isinstance(v,bool)
               and math.isfinite(v) and 0<=v<=threshold
               for v in (expectation,teacher))


def finite_summary(summary):
    keys=("candidate_top1","teacher_top1","candidate_logit_rmse",
          "teacher_logit_rmse","delta_nll_vs_teacher")
    return (all(isinstance(summary.get(k),(float,int)) and
               not isinstance(summary[k],bool) and math.isfinite(summary[k])
               for k in keys) and
            all(0<=summary[k]<=1 for k in ("candidate_top1","teacher_top1")) and
            all(summary[k]>=0 for k in ("candidate_logit_rmse","teacher_logit_rmse")))


def validate_prior(prior,args):
    """Require a compatible V5.9 result with both hidden-state gates passed."""
    if prior.get("version")!=VERSION:
        raise ValueError("Replicate the selected policy in V5.9 before expansion")
    if prior.get("isolation_diagnostic") or prior.get("configuration",{}).get("integer_probe_only"):
        raise ValueError("Isolation/probe is not a full-prefix predecessor")
    if not hidden_gate(prior.get("prefix_max_hidden_rmse"),
                       prior.get("prefix_max_hidden_rmse_vs_teacher"),args.max_logit_rmse):
        raise ValueError("Predecessor failed hidden-state gates")
    if not finite_summary(prior.get("summary",{})):
        raise ValueError("Predecessor missing finite output metrics")
    s=prior["summary"]
    if (min(s["candidate_top1"],s["teacher_top1"])<args.min_top1 or
        max(s["candidate_logit_rmse"],s["teacher_logit_rmse"])>args.max_logit_rmse or
        s["delta_nll_vs_teacher"]>args.max_nll_increase):
        raise ValueError("Predecessor output metrics failed")
    plan=prior.get("plan",{}); resources=prior.get("resources",{})
    for k in ("circuits","shots"):
        if not isinstance(plan.get(k),int) or plan[k]<=0 or plan[k]!=resources.get(k):
            raise ValueError("Predecessor resource accounting incomplete: "+k)
    validate_v58_prior({**prior,"version":V58_VERSION},args)
    if prior.get("configuration",{}).get("shards",1)!=1:
        raise ValueError("Individual shard cannot authorize prefix expansion")


class V59Backend(V58Backend):
    """Identical measured kernels; policy changes only."""
