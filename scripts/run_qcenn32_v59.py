#!/usr/bin/env python
"""V5.9 variance-aware precision and scoped decoder experiments (classical embedding).

One immutable candidate, full vocabulary, independent test windows, no
classical fallback for selected operators. Full is a hybrid arithmetic
experiment, not a fully coherent quantum LLM.
"""
import argparse
import os
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter
import zipfile
import numpy as np
import torch

from qcenn_qml.qcenn32_v54 import ARITHMETIC,classical_embedding
from qcenn_qml.qcenn32_v59 import (VERSION, PrecisionMeasured, V59Backend, shots_for,
    capture_layers, hidden_errors, positive_map, validate_prior, quality_failures, families,
    hidden_gate, finite_summary)
from qcenn_qml.qcenn32_v53 import summarize_metrics,bootstrap_windows
from qcenn_qml.qcenn32_v52 import VERSION as V52
from qcenn_qml.qwen35_qmemory import MEMORY_VERSION
from qcenn_qml.qwen35_qfull import NEW,qfull
from qcenn_qml.qwen35_hybrid import module_map
from qcenn_qml.qwen35_fast_eval import dataset_files,read_rows,WIKITEXT_REVISION
from run_qwen35_final import base,checked_state,dump,source
from run_qwen35_qfull import forward

def windows(tok,a):
    if a.token_ids:
        seq=[int(x) for x in a.token_ids.split(",")]
        if a.windows!=1 or a.shards!=1 or len(seq)!=a.seq_len:
            raise ValueError("Explicit token IDs require one unsharded window of matching length")
        return [(0,seq)],{"source":"explicit diagnostic","independent_test_windows":False}
    paths,meta=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
    text="\n\n".join(r["text"] for r in read_rows(paths) if r["text"] and r["text"].strip())
    tokens=tok.encode(text,add_special_tokens=False,verbose=False)
    # Avoid overlap with V5.2's default 32 held-out 64-token windows.
    old=random.Random(20261211+701).sample(list(range(0,len(tokens)-64+1,64)),32)
    starts=[i for i in range(8192,len(tokens)-a.seq_len+1,a.seq_len)
            if all(i+a.seq_len<=o or i>=o+64 for o in old)]
    if len(starts)<a.windows: raise RuntimeError("Insufficient independent windows")
    selected=random.Random(a.window_seed).sample(starts,a.windows)
    rows=[(j,tokens[o:o+a.seq_len]) for j,o in enumerate(selected) if j%a.shards==a.shard_index]
    return rows,{"source":"official WikiText-2 test split; prior project runs used this corpus",
        "files":meta,"all_offsets":selected,"excluded_v52_offsets":old,
        "independent_test_windows":True,"window_seed":a.window_seed}

def metrics(z,ref,teacher,ids,index):
    # All real next-token predictions, not the unlabelled final position.
    z,ref,teacher=[x[:-1].float() for x in (z,ref,teacher)]
    y=ids[0,1:].cpu()
    row={"window":index,"predictions":len(y)}
    for name,p in (("measured",z),("candidate",ref),("teacher",teacher)):
        row[name+"_nll_sum"]=float(-p.log_softmax(-1).gather(-1,y[:,None]).sum())
        row[name+"_target_matches"]=int((p.argmax(-1)==y).sum())
    for name,p in (("candidate",ref),("teacher",teacher)):
        row[name+"_matches"]=int((p.argmax(-1)==z.argmax(-1)).sum())
        row[name+"_sse"]=float((p.double()-z.double()).square().sum())
        row[name+"_energy"]=float(p.double().square().sum())
    row["clean_teacher_matches"]=int((ref.argmax(-1)==teacher.argmax(-1)).sum())
    row["token_predictions"]=[{"position":j,"target":int(y[j]),
        "measured_top1":int(z[j].argmax()),"candidate_top1":int(ref[j].argmax()),
        "teacher_top1":int(teacher[j].argmax()),
        "candidate_margin":float(ref[j].topk(2).values.diff().abs().item())}
        for j in range(len(y))]
    return row

def evaluation_metrics(actual,teacher,native,ids):
    # Compare the real next-token positions with BOTH the pinned V3 teacher
    # and the unmodified pretrained checkpoint. Native is diagnostic only.
    z,t,n=[x[:-1].double() for x in (actual,teacher,native)]
    target=ids[0,1:].cpu()
    zp,tp,np_=z.log_softmax(-1),t.log_softmax(-1),n.log_softmax(-1)
    top=z.topk(5,dim=-1).indices
    def overlap(ref):
        return int((top[:,:,None]==ref.topk(5,dim=-1).indices[:,None,:]).any(-1).sum())
    return {
        "teacher_kl_sum":float((tp.exp()*(tp-zp)).sum()),
        "native_kl_sum":float((np_.exp()*(np_-zp)).sum()),
        "teacher_top5_overlap_sum":overlap(t),
        "native_top5_overlap_sum":overlap(n),
        "native_matches":int((n.argmax(-1)==z.argmax(-1)).sum()),
        "native_target_matches":int((n.argmax(-1)==target).sum()),
        "native_nll_sum":float(-np_.gather(-1,target[:,None]).sum()),
        "native_sse":float((n-z).square().sum()),
        "native_energy":float(n.square().sum()),
    }


def summary(rows,seed):
    s=summarize_metrics(rows)
    for k in ("measured","candidate","teacher"):
        s[k+"_next_token_accuracy"]=sum(r[k+"_target_matches"] for r in rows)/s["predictions"]
    s["clean_teacher_top1"]=sum(r["clean_teacher_matches"] for r in rows)/s["predictions"]
    s["bootstrap"]=bootstrap_windows(rows,seed)
    n=s["predictions"]
    for k in ("teacher","native"):
        s[k+"_mean_kl_to_measured"]=sum(r[k+"_kl_sum"] for r in rows)/n
        s[k+"_top5_overlap"]=sum(r[k+"_top5_overlap_sum"] for r in rows)/(5*n)
    s["native_top1"]=sum(r["native_matches"] for r in rows)/n
    s["native_next_token_accuracy"]=sum(r["native_target_matches"] for r in rows)/n
    s["native_nll"]=sum(r["native_nll_sum"] for r in rows)/n
    s["native_perplexity"]=math.exp(s["native_nll"])
    s["delta_nll_vs_native"]=s["measured_nll"]-s["native_nll"]
    s["native_logit_rmse"]=math.sqrt(sum(r["native_sse"] for r in rows)/
        max(sum(r["native_energy"] for r in rows),1e-30))
    s["evaluation_wall_seconds"]=sum(r["seconds"] for r in rows)
    s["predictions_per_second"]=n/max(s["evaluation_wall_seconds"],1e-30)
    return s

def gates(s,a):
    return [k for k,failed in (
        ("candidate top1",s["candidate_top1"]<a.min_top1),
        ("teacher top1",s["teacher_top1"]<a.min_top1),
        ("candidate logit RMSE",s["candidate_logit_rmse"]>a.max_logit_rmse),
        ("teacher logit RMSE",s["teacher_logit_rmse"]>a.max_logit_rmse),
        ("teacher NLL increase",s["delta_nll_vs_teacher"]>a.max_nll_increase)) if failed]

def verify_scope(b,full,delta):
    if b.mode in ("generalization","joint","full") and b.recurrent_layers!=set(delta):
        raise RuntimeError("Missing recurrent layer")
    if b.mode in ("attention","joint","full") and b.attention_layers!=set(full):
        raise RuntimeError("Missing full-attention layer")
    if b.mode=="full":
        fam={k.split(":",2)[1] for k in b.planned}
        if fam!=set(ARITHMETIC)|{"recurrence"} or b.embedding_calls!=0:
            raise RuntimeError("Incomplete full-model arithmetic scope: "+str(fam))
        for i in range(24):
            if not any(k.startswith(f"{i}:mlp:") for k in b.planned):
                raise RuntimeError("Missing MLP layer")
        if "-1:head:lm-head" not in b.planned: raise RuntimeError("Missing LM head")

def verify_route_coverage(b):
    # Every selected call must be accounted for. The explicit planning and
    # measured paths share route() but independent resource counters.
    selected={}
    for key,v in b.coverage.items():
        layer,family,kind=key.split(":",2)
        if (int(layer) in b.measure_layers and family in b.measure_families
                and (not b.measure_kinds or kind in b.measure_kinds)):
            selected[key]=v["logical_circuits"]
    if selected!=b.planned:
        raise RuntimeError("Selected route coverage differs from circuit plan")


def actual_counts(m,field="circuits"):
    return {(int(layer),kind):v[field] for layer,rec in m.stats["layers"].items()
            for kind,v in rec["kinds"].items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",choices=["full"],required=True)
    p.add_argument("--v3-dir",required=True)
    p.add_argument("--candidate-dir",default="results/qcenn32-v52-snapshot")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--expected-candidate-sha",default="3c1170854aa804c86945067b39bf53deed13637b41776cbfa8abae7fb1a68afd")
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--compile-workers",type=int,default=8)
    p.add_argument("--worker-threads",type=int,default=1)
    p.add_argument("--worker-chunk",type=int,default=16)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--prefix-layers",type=int,choices=[1,2,4,8,12,16,24],default=1)
    p.add_argument("--dense-block",type=int,default=256)
    p.add_argument("--operator-blocks",type=positive_map,default={})
    p.add_argument("--operator-shots",type=positive_map,default={})
    p.add_argument("--moment-block",type=int,default=0)
    p.add_argument("--moment-shots",type=int,default=0)
    p.add_argument("--prefix-prerequisite",type=Path)
    p.add_argument("--sample-families",type=families,default=[])
    p.add_argument("--partition-policy",choices=["contiguous","min-bound"],default="contiguous")
    p.add_argument("--shot-allocation",choices=["uniform","norm"],default="norm")
    p.add_argument("--allocation-quantum",type=int,default=16384)
    p.add_argument("--allocation-floor",type=float,default=.25)
    p.add_argument("--allocation-kinds",default="",help="Comma-separated dense kinds; empty means all")
    p.add_argument("--fused-swiglu",action="store_true")
    p.add_argument("--integer-probe-only",action="store_true")
    p.add_argument("--integer-probe-shots",type=int,default=16)
    p.add_argument("--dense-shots",type=int,default=0)
    p.add_argument("--critical-shots",type=int,default=0)
    p.add_argument("--product-scale",choices=["row","dyadic"],default="dyadic")
    p.add_argument("--checkpoint",choices=["v3","v52"],default="v3")
    p.add_argument("--batch-circuits",type=int,default=128)
    p.add_argument("--shots",type=int,default=16384)
    p.add_argument("--max-qubits",type=int,default=16)
    p.add_argument("--max-circuits",type=int,default=1000000)
    p.add_argument("--max-total-shots",type=int,default=5000000000)
    p.add_argument("--windows",type=int,default=16)
    p.add_argument("--seq-len",type=int,default=8)
    p.add_argument("--token-ids")
    p.add_argument("--window-seed",type=int,default=20261213)
    p.add_argument("--seed",type=int,default=20261214)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard-index",type=int,default=0)
    p.add_argument("--min-top1",type=float,default=.95)
    p.add_argument("--max-logit-rmse",type=float,default=.05)
    p.add_argument("--max-nll-increase",type=float,default=.05)
    p.add_argument("--min-predictions",type=int,default=100)
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--execute-full",action="store_true")
    p.add_argument("--save-logits",action="store_true")
    p.add_argument("--archive-raw",action="store_true",help="Include the potentially very large measurement audit in the ZIP")
    a=p.parse_args()
    a.allocation_kinds=sorted(a.allocation_kinds.split(",")) if a.allocation_kinds else []
    if (len(set(a.allocation_kinds))!=len(a.allocation_kinds) or
        any(not k or ":" in k for k in a.allocation_kinds) or
        a.allocation_quantum<1 or not 0<a.allocation_floor<=1):
        p.error("Invalid shot allocation policy")
    if a.shot_allocation=="uniform" and a.allocation_kinds:
        p.error("Allocation kinds require norm shot allocation")
    if a.integer_probe_shots<1 or (a.integer_probe_only and
            (a.prefix_layers!=1 or a.resume or a.shards!=1 or a.windows!=1 or not a.token_ids)):
        p.error("Integer tile probe requires one explicit token window and no resume")
    if a.prefix_layers==24 and not a.token_ids and not a.plan_only and (a.windows*(a.seq_len-1)<a.min_predictions or a.windows<2):
        p.error("Full held-out evaluation requires at least 100 predictions across distinct windows")
    if a.sample_families and (a.prefix_layers!=1 or a.execute_full):
        p.error("Family isolation is restricted to prefix-one diagnostics")
    if a.fused_swiglu and a.max_qubits<13:
        p.error("Ten-bit fused activation requires 13 qubits")
    if a.min_top1 < .95 or a.max_logit_rmse > .05 or a.max_nll_increase > .05 or a.min_predictions < 100:
        p.error("V5.9 quality gates may not be relaxed")
    if min(a.moment_block,a.moment_shots)<0:
        p.error("Negative moment block/shot budget")
    if a.prefix_layers>1 and not a.plan_only:
        if not a.prefix_prerequisite:
            p.error("A passed V5.9 predecessor report is required for prefix expansion")
        try:
            validate_prior(json.loads(a.prefix_prerequisite.read_text()),a)
        except (OSError,ValueError) as exc:
            p.error(str(exc))
    # Configuration and checkpoint manifests must be JSON serializable.
    a.prefix_prerequisite=str(a.prefix_prerequisite) if a.prefix_prerequisite else None
    if not 1<=a.prefix_layers<=24 or min(a.dense_block,a.dense_shots,a.critical_shots)<0 or (a.experiment!="full" and a.prefix_layers!=24):
        p.error("Invalid precision/scope configuration")
    if not 2<=a.seq_len<=128 or not 1<=a.max_qubits<=32 or min(a.threads,a.compile_workers,a.batch_circuits,a.shots,a.windows,a.shards,a.max_circuits,a.max_total_shots,a.min_predictions)<1:
        p.error("Invalid resource limits")
    if not 0<=a.shard_index<a.shards<=a.windows or min(a.worker_threads,a.worker_chunk)<1 or a.compile_workers*a.worker_threads>a.threads or a.threads>len(os.sched_getaffinity(0)):
        p.error("Worker CPU budget exceeds requested/available cores")
    if a.resume and a.plan_only: p.error("Cannot resume a plan-only run")
    if a.checkpoint=="v52" and not a.candidate_dir: p.error("V5.2 candidate required")
    if not 0<=a.shard_index<a.shards<=a.windows:
        p.error("Invalid shard or compile allocation")
    if not 0<=a.min_top1<=1 or not all(math.isfinite(x) and x>=0 for x in (a.max_logit_rmse,a.max_nll_increase)):
        p.error("Invalid quality gates")
    if a.experiment=="full" and a.prefix_layers==24 and not a.plan_only and not a.execute_full:
        p.error("Full model is expensive; run --plan-only first, then explicitly --execute-full")
    if a.experiment in ("attention","joint","full") and a.max_qubits<max(1,(a.seq_len-1).bit_length())+9:
        p.error("Insufficient full-attention width (address + 8 score bits + flag)")
    a.value_group=8; a.softmax_bits=8; a.softmax_fraction_bits=4; a.max_softmax_qubits=a.max_qubits
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=a.resume)
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.resume and not (out/"batch-checkpoint.sqlite").is_file():
        p.error("No compatible V5.9 checkpoint exists")
    if a.resume:
        old=json.loads((out/"report.json").read_text())
        previous={k:v for k,v in old["configuration"].items() if k not in ("resume","model","revision","planned_circuits")}
        current={k:v for k,v in vars(a).items() if k not in ("resume","model","revision","planned_circuits")}
        if previous!=current: p.error("Resume requires identical configuration")
    m=None
    report={"version":VERSION,"status":"RUNNING","configuration":vars(a),"rows":[],
        "physical_qpu":False,"fully_coherent_model":False,"full_model_quantum_compiled":False,
        "no_classical_target_fallback":True,"full_vocabulary":True,
        "isolation_diagnostic":bool(a.sample_families),"sampled_families":a.sample_families or "all",
        "classical_partition_bound_selection":a.partition_policy=="min-bound",
        "classical_norm_based_shot_allocation":a.shot_allocation=="norm",
        "fused_swiglu":a.fused_swiglu,
        "classical_boundaries":["host prepares signed amplitude vectors and norm/range scales",
          "classical pretrained embedding lookup (excluded)",
          "score gap encoding and fixed nonlinear lookup tables","fixed RoPE/parameter coefficients",
          "masking, clipping, quantization rounding, reshaping and readout rescaling",
          "classical model orchestration and logits processing"],
        "classical_embedding":True,"host_query_dual_solve":False,"parallel_backend":"spawned CPU circuit workers",
        "classical_block_readout_sum":bool(a.dense_block or a.operator_blocks),"classical_stratified_moment_readout_sum":bool(a.moment_block),"sampled_prefix_layers":a.prefix_layers if a.experiment=="full" else None}
    dump(out/"report.json",report)
    try:
        import qiskit,qiskit_aer
        report.update(qiskit_version=qiskit.__version__,aer_version=qiskit_aer.__version__,**source())
        tok,model=base(a)
        tb,tc,conf=checked_state(model,Path(a.v3_dir)/"training"/"final",a.device)
        if conf["candidate_sha256"]!=a.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("Invalid V3 teacher")
        if a.checkpoint=="v3":
            bank,cal,trained=tb,tc,conf
        else:
            bank,cal,trained=checked_state(model,Path(a.candidate_dir),a.device)
            if trained.get("v52_version")!=V52 or trained.get("v52_parent_sha")!=a.expected_v3_sha or trained.get("candidate_sha256")!=a.expected_candidate_sha or trained.get("block")!=conf["block"]:
                raise RuntimeError("Invalid pinned V5.2 candidate")
        full,delta=module_map(model)
        if len(full)!=6 or len(delta)!=18 or sum(m.num_v_heads for m in delta.values())!=288:
            raise RuntimeError("Unexpected model architecture")
        report["identity"]={"model":a.model,"revision":a.revision,"v3_sha":conf["candidate_sha256"],
            "candidate_sha":trained["candidate_sha256"],"full_layers":sorted(full),"recurrent_layers":sorted(delta)}
        seqs,meta=windows(tok,a); report["dataset"]=meta
        report["window_ids"]=[i for i,_ in seqs]
        vocab=model.get_output_embeddings().weight.shape[0]
        if any(not 0<=x<vocab for _,seq in seqs for x in seq):
            raise ValueError("Invalid token ID")
        kwargs=dict(mode=a.experiment,shots=a.shots,seed=a.seed,device=a.device,block=conf["block"],precision=a)
        ids=torch.tensor([seqs[0][1]],device=a.device,dtype=torch.long)
        with torch.inference_mode():
            plan=V59Backend(**kwargs,planning=True)
            if a.integer_probe_only:
                plan.probe_tiles=[]
            with classical_embedding(model,plan),qfull(model,bank,cal,plan):
                z=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
            verify_route_coverage(plan)
            if a.prefix_layers==24: verify_scope(plan,full,delta)
            elif any(not 0<=int(k.split(":",1)[0])<a.prefix_layers for k in plan.planned): raise RuntimeError("Unexpected sampled layer")
            if z.shape!=(a.seq_len,vocab): raise RuntimeError("Unexpected planned logit shape")
            clean=forward(model,ids,bank,cal,NEW,shots=conf["training_shots"],seed=a.seed,block=conf["block"],persistent=True).cpu()
        per=sum(plan.planned.values()); total=per*len(seqs)
        if per<=0: raise RuntimeError("Empty sampled scope")
        shot_plan={k:n*shots_for(k.split(":",2)[2],a) for k,n in plan.planned.items()}
        total_shots=sum(shot_plan.values())*len(seqs)
        report["plan"]={"circuits_per_window":per,"circuits":total,"shots":total_shots,"shots_by_operator_per_window":shot_plan,
            "by_operator_per_window":plan.planned,"routed_call_coverage":plan.coverage,"vocabulary":int(vocab),
            "preflight_relative_logit_rmse":float((z-clean).norm()/clean.norm().clamp_min(1e-30))}
        planned_kinds={k.split(":",2)[2] for k in plan.planned}
        report["precision_policy"]={"operator_shots":a.operator_shots,
            "operator_blocks":a.operator_blocks,"moment_block":a.moment_block,
            "moment_shots":a.moment_shots,"partition_policy":a.partition_policy,
            "fused_swiglu":a.fused_swiglu,"sample_families":a.sample_families,
            "shot_allocation":a.shot_allocation,"allocation_quantum":a.allocation_quantum,
            "allocation_floor":a.allocation_floor,"allocation_kinds":a.allocation_kinds,
            "unmatched_allocation_kinds":sorted(set(a.allocation_kinds)-planned_kinds),
            "unmatched_shot_overrides":sorted(set(a.operator_shots)-planned_kinds),
            "unmatched_block_overrides":sorted(set(a.operator_blocks)-planned_kinds)}
        if a.integer_probe_only:
            from qcenn_qml.qcenn32_v57_integer import run_tiles
            planned=sum(10*len(t["a"]) for t in plan.probe_tiles)
            if not planned: raise RuntimeError("No real operand tiles captured")
            report["model_plan"]=report["plan"]
            report["plan"]={"circuits":planned,"shots":planned*a.integer_probe_shots,
                            "tiles":len(plan.probe_tiles),"max_qubits":32}
            report["isolation_diagnostic"]=True
            report["quality_gate_passed"]=False
            report["prefix_hidden_gate_passed"]=False
            report["generalization_sample_size_gate"]=False
            report["sampled_prefix_layers"]=0
            report["all_routed_nonembedding_arithmetic_measured"]=False
            report["all_routed_arithmetic_measured"]=False
            report["no_classical_target_fallback"]=True
            if a.plan_only:
                report["status"]="PLANNED"; return
            if a.max_qubits<32:
                raise RuntimeError("Both integer widths require a 32-qubit cap")
            report["integer_probe"]=run_tiles(plan.probe_tiles,a.integer_probe_shots,
                a.seed,a.max_circuits,a.max_total_shots)
            report["status"]="INTEGER_PROBE_COMPLETE"
            return
        print("PLAN",json.dumps(report["plan"]),flush=True); dump(out/"report.json",report)
        if a.plan_only:
            report["status"]="PLANNED"; return
        if total>a.max_circuits or total_shots>a.max_total_shots:
            raise RuntimeError("Preflight circuit/shot budget exceeded; no sampled execution")
        a.planned_circuits=total
        m=PrecisionMeasured(a,out)
        report["resources"]=m.stats
        for index,seq in seqs:
            m.sample=index
            tick=perf_counter()
            ids=torch.tensor([seq],device=a.device,dtype=torch.long)
            with torch.inference_mode():
                native=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
                ref=forward(model,ids,bank,cal,NEW,shots=conf["training_shots"],seed=a.seed,block=conf["block"],persistent=True).cpu()
                with capture_layers(model) as teacher_hidden:
                    teacher=forward(model,ids,tb,tc,NEW,shots=conf["training_shots"],seed=a.seed,block=conf["block"],persistent=True).cpu()
                exact=V59Backend(**kwargs,planning=True)
                with capture_layers(model) as exact_hidden,qfull(model,bank,cal,exact):
                    exact_logits=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
                before=actual_counts(m)
                before_shots=actual_counts(m,"shots")
                measured_tick=perf_counter()
                b=V59Backend(**kwargs,measured=m)
                with capture_layers(model) as actual_hidden,classical_embedding(model,b),qfull(model,bank,cal,b):
                    actual=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
                measured_seconds=perf_counter()-measured_tick
                verify_route_coverage(b)
                if a.prefix_layers==24: verify_scope(b,full,delta)
                after=actual_counts(m)
                expected={}
                for key,n in plan.planned.items():
                    layer,_,kind=key.split(":",2)
                    tag=(int(layer),kind)
                    expected[tag]=expected.get(tag,0)+n
                observed={k:after[k]-before.get(k,0) for k in after if after[k]!=before.get(k,0)}
                after_shots=actual_counts(m,"shots")
                observed_shots={k:after_shots[k]-before_shots.get(k,0) for k in after_shots if after_shots[k]!=before_shots.get(k,0)}
                expected_shots={k:n*shots_for(k[1],a) for k,n in expected.items()}
                if b.planned!=plan.planned or observed!=expected or observed_shots!=expected_shots:
                    raise RuntimeError("Per-operator measured circuit/shot coverage mismatch")
                if actual.shape!=ref.shape or actual.shape!=(a.seq_len,vocab) or not torch.isfinite(actual).all():
                    raise RuntimeError("Invalid full-vocabulary logits")
            row=metrics(actual,ref,teacher,ids,index)
            if native.shape!=actual.shape or not torch.isfinite(native).all():
                raise RuntimeError("Invalid native baseline logits")
            row.update(evaluation_metrics(actual,teacher,native,ids))
            row.update(input_ids=seq,seconds=perf_counter()-tick,measured_seconds=measured_seconds,
                hidden_rmse_vs_teacher=hidden_errors(actual_hidden,teacher_hidden),
                hidden_rmse_vs_expectation=hidden_errors(actual_hidden,exact_hidden),
                expectation_logit_rmse=float((actual-exact_logits).norm()/exact_logits.norm().clamp_min(1e-30)))
            if a.experiment=="full":
                row["prefix_max_hidden_rmse"]=max(row["hidden_rmse_vs_expectation"][str(i)] for i in range(a.prefix_layers))
            if a.save_logits:
                path=out/f"logits-{index}.npz"
                np.savez_compressed(path,measured=actual.numpy(),candidate=ref.numpy(),teacher=teacher.numpy(),native=native.numpy(),
                    input_ids=np.asarray(seq,np.int64))
                with path.open("rb") as f: row["logits_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
                path=out/f"hidden-{index}.npz"
                hidden={f"{kind}_{i}":tensor.numpy() for kind,states in (
                    ("measured",actual_hidden),("teacher",teacher_hidden),("expectation",exact_hidden))
                    for i,tensor in states.items()}
                np.savez_compressed(path,**hidden)
                with path.open("rb") as f: row["hidden_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
            report["rows"].append(row)
            report["summary"]=summary(report["rows"],a.seed)
            dump(out/"report.json",report)
            print("WINDOW",index,json.dumps(report["summary"]),flush=True)
        if m.stats["circuits"]!=total or m.stats["shots"]!=total_shots or m.stats["max_qubits"]>a.max_qubits:
            raise RuntimeError("Final resource accounting mismatch")
        for r in m.stats["local_operator_errors"].values():
            r["rmse"]=math.sqrt(r["sse"]/r["elements"])
            r["relative_rmse"]=math.sqrt(r["sse"]/r["reference_energy"]) if r["reference_energy"] else None
        output_failures=gates(report["summary"],a) if finite_summary(report["summary"]) else ["Nonfinite or missing output metrics"]
        report["output_quality_gate_passed"]=not output_failures
        report["prefix_max_hidden_rmse"]=max(row["prefix_max_hidden_rmse"] for row in report["rows"])
        report["prefix_hidden_gate_passed"]=math.isfinite(report["prefix_max_hidden_rmse"]) and report["prefix_max_hidden_rmse"]<=a.max_logit_rmse
        report["prefix_max_hidden_rmse_vs_teacher"]=max(
            row["hidden_rmse_vs_teacher"][str(i)] for row in report["rows"] for i in range(a.prefix_layers))
        report["variance_allocation_summary"]={
            "dots":sum(v["dots"] for v in m.stats.get("shot_allocation",{}).values()),
            "uniform_variance_bound":sum(v["uniform_variance_bound"] for v in m.stats.get("shot_allocation",{}).values()),
            "allocated_variance_bound":sum(v["allocated_variance_bound"] for v in m.stats.get("shot_allocation",{}).values())}
        # Verify every dynamically allocated operator conserved its plan.
        for key,rec in m.stats.get("shot_allocation",{}).items():
            layer,kind=key.split(":",1)
            counted=m.stats["layers"][layer]["kinds"][kind]
            if rec["circuits"]!=counted["circuits"] or rec["shots"]!=counted["shots"]:
                raise RuntimeError("Allocation resource accounting mismatch: "+key)

        report["quality_failures"]=quality_failures(output_failures,report["prefix_max_hidden_rmse"],a.max_logit_rmse)
        report["prefix_hidden_gate_passed"]=all(
            hidden_gate(row["hidden_rmse_vs_expectation"][str(i)],
                        row["hidden_rmse_vs_teacher"][str(i)],a.max_logit_rmse)
            for row in report["rows"] for i in range(a.prefix_layers))
        if not report["prefix_hidden_gate_passed"] and "prefix hidden-state RMSE" not in report["quality_failures"]:
            report["quality_failures"].append("Individual layer hidden-state gate")
        if not hidden_gate(report["prefix_max_hidden_rmse_vs_teacher"],
                           report["prefix_max_hidden_rmse_vs_teacher"],a.max_logit_rmse):
            report["quality_failures"].append("Teacher hidden-state RMSE")
        report["replication_diagnostic"]=bool(a.token_ids)
        report["all_routed_nonembedding_arithmetic_measured"]=False
        report["window_quality"]=[{
            "window":row["window"],
            "prefix_hidden_rmse_vs_expectation":row["prefix_max_hidden_rmse"],
            "prefix_hidden_rmse_vs_teacher":max(
                row["hidden_rmse_vs_teacher"][str(i)] for i in range(a.prefix_layers)),
            "hidden_gate_passed":hidden_gate(row["prefix_max_hidden_rmse"],
                max(row["hidden_rmse_vs_teacher"][str(i)] for i in range(a.prefix_layers)),a.max_logit_rmse),
            "teacher_top1":row["teacher_matches"]/row["predictions"],
            "teacher_logit_rmse":math.sqrt(row["teacher_sse"]/max(row["teacher_energy"],1e-30)),
            "delta_nll_vs_teacher":(row["measured_nll_sum"]-row["teacher_nll_sum"])/row["predictions"]
        } for row in report["rows"]]
        report["summary"]["measured_forward_seconds"]=sum(row["measured_seconds"] for row in report["rows"])
        report["summary"]["measured_predictions_per_second"]=report["summary"]["predictions"]/max(report["summary"]["measured_forward_seconds"],1e-30)
        report["raw_audit_archived"]=bool(a.archive_raw)
        ss=m.stats.get("softmax",{})
        report["attention_acceptance_fraction"]=ss["accepted_shots"]/ss["shots"] if ss.get("shots") else None
        enough=bool(meta["independent_test_windows"] and report["summary"]["predictions"]>=a.min_predictions and len(report["rows"])>=2)
        report["generalization_sample_size_gate"]=enough
        report["full_model_generalization_passed"]=bool(enough and a.prefix_layers==24 and not a.sample_families and not report["quality_failures"] and a.shards==1)
        report["diagnostic_quality_passed"]=not report["quality_failures"]
        report["quality_gate_passed"]=not report["quality_failures"] and not a.sample_families
        report["status"]="ISOLATION_COMPLETE" if a.sample_families else (
            "QUALITY_FAILED" if report["quality_failures"] else ("SHARD_PASS" if a.shards>1 else
            "SIMULATION_PASS" if enough and a.prefix_layers==24 else "DIAGNOSTIC_PASS"))
        # Even full arithmetic sampling is not a coherent end-to-end QPU.
        report["all_routed_nonembedding_arithmetic_measured"]=a.experiment=="full" and a.prefix_layers==24 and not a.sample_families
        report["all_routed_arithmetic_measured"]=False
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        if m is not None: m.close()
        dump(out/"report.json",report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            files=[out/"report.json",out/"progress.json",*sorted(out.glob("logits-*.npz")),*sorted(out.glob("hidden-*.npz"))]
            if a.archive_raw: files.append(out/"measurements.jsonl")
            for path in files:
                if path.exists(): z.write(path,path.name)
        print("STATUS",report["status"],out,flush=True)
    if report["status"]=="QUALITY_FAILED": raise SystemExit(2)

if __name__=="__main__": main()
