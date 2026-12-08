#!/usr/bin/env python
"""Budget-gated actual circuit evaluation of V6.1 isolated or assembled blocks.

Every unselected decoder block, embedding, final norm and LM head stays
native. Integer products use the verified V6.0 measured digit table and
classical radix accumulation. All remaining selected routes use actual
Aer counts. No physical QPU, coherent full model or quantum training claim.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import torch

from qcenn_qml.qcenn32_v61 import VERSION, ALL_LAYERS, scoped_qfull, verify_scoped_routes, TrainBackend
from qcenn_qml.qcenn32_v60 import (V60Backend, PrecisionMeasured, table_cost,
    shots_for, capture_layers, hidden_errors)
from qcenn_qml.qwen35_hybrid import module_map
from run_qwen35_final import base, checked_state, dump, source
from run_qcenn32_v60 import windows, metrics, summary, gates, actual_counts
from train_qcenn32_v61 import parse_layers, initialize, load_layer

def make_backend(a,target,measured=None,planning=False):
    b=V60Backend(mode="full",shots=a.shots,seed=a.seed,device=a.device,
        block=128,precision=a,measured=measured,planning=planning)
    b.measure_layers=set(target)
    return b

def verify(b,target,full,delta):
    verify_scoped_routes(b,target)
    if b.attention_layers!=set(full)&set(target) or b.recurrent_layers!=set(delta)&set(target):
        raise RuntimeError("Missing or unexpected attention/recurrent layer")
    for key in set(b.planned)|set(b.integer_planned):
        if int(key.split(":",1)[0]) not in target: raise RuntimeError("Non-target measured route")
    if not b.planned or not b.integer_planned: raise RuntimeError("Missing sampled or integer routes")

def predict(model,ids,bank,cal,target,b):
    with capture_layers(model) as hidden,scoped_qfull(model,bank,cal,b,target):
        logits=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
    return logits,hidden

def load(a,model,target):
    if a.isolated_dir:
        if len(target)!=1: raise ValueError("Isolated measurement requires exactly one layer")
        i=next(iter(target)); p=Path(a.isolated_dir)/f"layer-{i:02d}"
        r=json.loads((p/"report.json").read_text())
        contract=r["contract"]; c=contract["config"]
        if c["model"]!=a.model or c["revision"]!=a.revision:
            raise RuntimeError("Isolated base identity mismatch")
        if int(c["integer_bits"])!=int(a.integer_bits) or c["integer_block"]!=a.integer_block:
            raise RuntimeError("Isolated integer policy mismatch")
        init=SimpleNamespace(**c,device=a.device,v3_dir=a.v3_dir)
        bank,cal=initialize(model,init)
        load_layer(p,bank,cal,i,contract)
        return bank,cal,r["candidate_sha256"],"isolated"
    bank,cal,conf=checked_state(model,Path(a.candidate_dir),a.device)
    if (conf.get("v61_version")!=VERSION or conf.get("converted_layers")!=list(range(24))
            or not conf.get("native_lm_head") or not conf.get("native_final_norm")
            or int(conf["integer_bits"])!=int(a.integer_bits) or conf["integer_block"]!=a.integer_block):
        raise RuntimeError("Incompatible V6.1 assembled/joint checkpoint")
    return bank,cal,conf["candidate_sha256"],"assembled_or_joint"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    checkpoint=p.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--candidate-dir")
    checkpoint.add_argument("--isolated-dir")
    p.add_argument("--v3-dir",default="results/qcenn24-qmemory-v3")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--layers",type=parse_layers,default=[0])
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--threads",type=int,default=75)
    p.add_argument("--compile-workers",type=int,default=74)
    p.add_argument("--batch-circuits",type=int,default=296)
    p.add_argument("--worker-chunk",type=int,default=4)
    p.add_argument("--shots",type=int,default=65536)
    p.add_argument("--critical-shots",type=int,default=65536)
    p.add_argument("--moment-shots",type=int,default=524288)
    p.add_argument("--integer-bits",choices=("4","5"),default="5")
    p.add_argument("--integer-block",type=int,default=8)
    p.add_argument("--integer-shots",type=int,default=4)
    p.add_argument("--seed",type=int,default=20261222)
    p.add_argument("--window-seed",type=int,default=20261223)
    p.add_argument("--windows",type=int,default=1)
    p.add_argument("--seq-len",type=int,default=2)
    p.add_argument("--token-ids")
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard-index",type=int,default=0)
    p.add_argument("--max-circuits",type=int,default=5_000_000)
    p.add_argument("--max-total-shots",type=int,default=700_000_000_000)
    p.add_argument("--max-integer-lookups",type=int,default=7_000_000_000)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--save-logits",action="store_true")
    a=p.parse_args()
    target=set(a.layers)
    if (not 2<=a.seq_len<=128 or not 0<=a.shard_index<a.shards<=a.windows
        or min(a.threads,a.compile_workers,a.batch_circuits,a.worker_chunk,a.shots,a.critical_shots,
            a.moment_shots,a.integer_block,a.integer_shots,a.max_circuits,a.max_total_shots,
            a.max_integer_lookups)<1 or a.compile_workers>a.threads
        or a.threads>len(os.sched_getaffinity(0))):
        p.error("Invalid scope or resource budget")
    # Same audited precision machinery as V6.0, with arbitrary selected blocks.
    a.experiment="full"; a.prefix_layers=len(target); a.resume=False
    a.worker_threads=1; a.max_qubits=32; a.dense_block=128; a.dense_shots=65536
    a.moment_block=32; a.operator_blocks={}; a.operator_shots={}
    a.partition_policy="min-bound"; a.shot_allocation="norm"
    a.allocation_quantum=16384; a.allocation_floor=.25; a.allocation_kinds=[]
    a.product_scale="dyadic"; a.fused_swiglu=False; a.sample_families=[]
    a.integer_families=["adapter","mlp","projection","recurrence"]; a.integer_tolerance=.005
    a.value_group=8; a.softmax_bits=8; a.softmax_fraction_bits=4; a.max_softmax_qubits=32
    a.min_top1=.95; a.max_logit_rmse=.05; a.max_nll_increase=.05; a.min_predictions=100
    a.plan_only=not a.execute
    torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    lock=(out/"run.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r={"version":VERSION,"status":"RUNNING","configuration":vars(a),"rows":[],
        "selected_layers":sorted(target),"native_other_layers":sorted(ALL_LAYERS-target),
        "native_embedding":True,"native_final_norm":True,"native_lm_head":True,
        "teacher":"unmodified pinned native Qwen","candidate":"V6.1 deterministic integer QAT proxy",
        "execution_semantics":"actual simulated counts for sampled routes and measured integer digit table; classical readout/radix accumulation",
        "physical_qpu":False,"fully_coherent_model":False,"measured_training":False}
    dump(out/"report.json",r); m=None
    try:
        tok,model=base(a); bank,cal,sha,kind=load(a,model,target)
        a.loaded_candidate_sha256=sha
        r["identity"]={"model":a.model,"revision":a.revision,"candidate_sha256":sha,"checkpoint_kind":kind}
        r.update(source())
        full,delta=module_map(model)
        seqs,meta=windows(tok,a); r["dataset"]=meta; r["window_ids"]=[i for i,_ in seqs]
        vocab=model.get_output_embeddings().weight.shape[0]
        if any(not 0<=x<vocab for _,seq in seqs for x in seq): raise ValueError("Invalid token ID")
        ids=torch.tensor([seqs[0][1]],device=a.device,dtype=torch.long)
        with torch.inference_mode():
            plan=make_backend(a,target,planning=True)
            z,_=predict(model,ids,bank,cal,target,plan)
            verify(plan,target,full,delta)
        per=sum(plan.planned.values()); total=per*len(seqs)
        per_shots={k:n*shots_for(k.split(":",2)[2],a) for k,n in plan.planned.items()}
        shots=sum(per_shots.values())*len(seqs)
        tc=table_cost(a.integer_bits); ts=tc*a.integer_shots
        lookups=sum(plan.integer_planned.values())*len(seqs)
        if z.shape!=(a.seq_len,vocab): raise RuntimeError("Wrong planned logit shape")
        r["plan"]={"circuits":total+tc,"shots":shots+ts,"sampled_circuits":total,
            "sampled_shots":shots,"integer_table_circuits":tc,"integer_table_shots":ts,
            "integer_digit_lookups":lookups,"by_operator_per_window":plan.planned,
            "shots_by_operator_per_window":per_shots,"integer_lookups_by_operator_per_window":plan.integer_planned,
            "integer_outputs_by_operator_per_window":plan.integer_outputs,"vocabulary":int(vocab)}
        r["budget_ok"]=total+tc<=a.max_circuits and shots+ts<=a.max_total_shots and lookups<=a.max_integer_lookups
        dump(out/"report.json",r)
        print("PLAN",json.dumps({k:v for k,v in r["plan"].items() if isinstance(v,int)}),
            "budget_ok",r["budget_ok"],flush=True)
        if not a.execute:
            r["status"]="PLANNED"; return
        if not r["budget_ok"]: raise RuntimeError("Plan exceeds budget; no measured execution")
        a.planned_circuits=total
        m=PrecisionMeasured(a,out); r["resources"]=m.stats
        sim=m.prepare_integer()
        r["integer_table_resources"]=sim.stats; r["integer_operator_resources"]=m.integer_engine.stats
        dump(out/"integer-table-audit.json",sim.audit)
        expected={}
        for key,n in plan.planned.items():
            layer,_,op=key.split(":",2); tag=(int(layer),op)
            expected[tag]=expected.get(tag,0)+n
        expected_shots={k:n*shots_for(k[1],a) for k,n in expected.items()}
        for i,seq in seqs:
            m.sample=i; tick=perf_counter()
            ids=torch.tensor([seq],device=a.device,dtype=torch.long)
            with torch.inference_mode():
                with capture_layers(model) as th:
                    teacher=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
                proxy=TrainBackend(shots=a.shots,noise=0.,seed=a.seed,device=a.device,block=128,
                    integer_block=a.integer_block,integer_bits=int(a.integer_bits),moment_shots=a.moment_shots)
                ref,rh=predict(model,ids,bank,cal,target,proxy)
                verify_scoped_routes(proxy,target)
                before=actual_counts(m); bs=actual_counts(m,"shots")
                b=make_backend(a,target,measured=m)
                actual,ah=predict(model,ids,bank,cal,target,b)
                verify(b,target,full,delta)
                after=actual_counts(m); ss=actual_counts(m,"shots")
                observed={k:after[k]-before.get(k,0) for k in after if after[k]!=before.get(k,0)}
                observed_shots={k:ss[k]-bs.get(k,0) for k in ss if ss[k]!=bs.get(k,0)}
                if (b.planned!=plan.planned or b.integer_planned!=plan.integer_planned
                    or b.integer_outputs!=plan.integer_outputs or observed!=expected or observed_shots!=expected_shots):
                    raise RuntimeError("Per-operator circuit/shot/lookup mismatch")
                if actual.shape!=ref.shape or actual.shape!=teacher.shape or not torch.isfinite(actual).all():
                    raise RuntimeError("Invalid full-vocabulary logits")
            row=metrics(actual,ref,teacher,ids,i)
            row.update(input_ids=seq,seconds=perf_counter()-tick,
                hidden_rmse_vs_teacher=hidden_errors(ah,th),hidden_rmse_vs_expectation=hidden_errors(ah,rh))
            if a.save_logits:
                path=out/f"logits-{i}.npz"
                np.savez_compressed(path,measured=actual.numpy(),candidate=ref.numpy(),
                    teacher=teacher.numpy(),input_ids=np.asarray(seq,np.int64))
            r["rows"].append(row); r["summary"]=summary(r["rows"],a.seed)
            dump(out/"report.json",r); print("WINDOW",i,json.dumps(r["summary"]),flush=True)
        if (m.stats["circuits"]!=total or m.stats["shots"]!=shots or m.stats["max_qubits"]>32
            or sim.stats["circuits"]!=tc or sim.stats["shots"]!=ts or sim.stats["max_qubits"]>32):
            raise RuntimeError("Total resource mismatch")
        if set(m.integer_engine.stats)!=set(plan.integer_planned): raise RuntimeError("Integer scope mismatch")
        for key,rec in m.integer_engine.stats.items():
            if rec["digit_lookups"]!=plan.integer_planned[key]*len(seqs) or rec["outputs"]!=plan.integer_outputs[key]*len(seqs):
                raise RuntimeError("Integer resource mismatch: "+key)
        for key,rec in m.stats.get("shot_allocation",{}).items():
            layer,op=key.split(":",1); observed=m.stats["layers"][layer]["kinds"][op]
            if rec["circuits"]!=observed["circuits"] or rec["shots"]!=observed["shots"]:
                raise RuntimeError("Allocation resource mismatch: "+key)
        for rec in m.stats["local_operator_errors"].values():
            rec["relative_rmse"]=math.sqrt(rec["sse"]/rec["reference_energy"]) if rec["reference_energy"] else None
        r["total_resources"]={"circuits":total+tc,"shots":shots+ts,"max_qubits":max(m.stats["max_qubits"],sim.stats["max_qubits"]),
            "integer_digit_lookups":lookups}
        fail=gates(r["summary"],a)
        for key in ("hidden_rmse_vs_expectation","hidden_rmse_vs_teacher"):
            v=max(row[key][str(i)] for i in target for row in r["rows"])
            r["max_"+key]=v
            if not math.isfinite(v) or v>.05: fail.append(key)
        r["quality_failures"]=fail; r["quality_gate_passed"]=not fail
        r["all_decoder_layers_hybrid_covered"]=target==ALL_LAYERS
        r["generalization_sample_size_gate"]=bool(meta["independent_test_windows"] and r["summary"]["predictions"]>=100)
        r["status"]="QUALITY_FAILED" if fail else ("SHARD_PASS" if a.shards>1 else
            "SIMULATION_PASS" if target==ALL_LAYERS and r["generalization_sample_size_gate"] else "DIAGNOSTIC_PASS")
    except BaseException as e:
        r["status"]="FAILED"; r["error"]=str(e); raise
    finally:
        if m is not None: m.close()
        dump(out/"report.json",r); lock.close()
        print("STATUS",r["status"],out,flush=True)
    if r["status"]=="QUALITY_FAILED": raise SystemExit(2)

if __name__=="__main__": main()
