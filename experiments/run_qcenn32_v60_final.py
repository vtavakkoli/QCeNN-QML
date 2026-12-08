#!/usr/bin/env python3
"""Complete staged V6.0 research-model qualification.

Uses the already measured H60-State (quality) or H60-B8 (efficient) policy.
Planning is the default; explicit budgets and --execute enable sampling.
Existing V6.0 kernels and running V5.9 experiments are not modified.
"""
import argparse
import json
from pathlib import Path
import math
import subprocess
import sys

CASES={"quality":("state",32,20261214),
       "efficient":("combined",8,20261214)}
VERSION="qcenn32-v6.0-reversible-integer-hybrid"
FAMILIES=["adapter","head","mlp","projection","recurrence"]


def read(path):
    return json.loads(Path(path).read_text())


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def validate_report(r,profile,prefix,final=False):
    precision,block,_=CASES[profile]
    c=r["configuration"]; p=r["plan"]; t=r["total_resources"]
    s=r["summary"]
    require(r["version"]==VERSION and r["status"] in ("DIAGNOSTIC_PASS","SIMULATION_PASS"),
            "No successful V6.0 measurement")
    require(r["quality_gate_passed"] is True and r["prefix_hidden_gate_passed"] is True
            and not r["quality_failures"],"Failed quality gate")
    require(c["prefix_layers"]==prefix and not c["sample_families"] and c["shards"]==1,
            "Incorrect measurement scope")
    require(c["integer_bits"]=="5" and c["integer_block"]==block and c["integer_shots"]==4
            and c["integer_families"]==FAMILIES and c["integer_tolerance"]==.005,
            "Integer policy mismatch")
    require(c["shots"]==(131072 if precision=="state" else 65536)
            and c["critical_shots"]==c["shots"] and c["dense_shots"]==65536
            and c["moment_block"]==32 and c["moment_shots"]==524288
            and c["dense_block"]==128 and not c["operator_blocks"]
            and c["partition_policy"]=="min-bound" and c["shot_allocation"]=="norm"
            and c["allocation_quantum"]==16384 and c["allocation_floor"]==.25
            and not c["allocation_kinds"] and c["product_scale"]=="dyadic"
            and not c["fused_swiglu"],"Sampled policy mismatch")
    from launch_qcenn32_v60 import SAMPLED_PRESETS
    require(c["operator_shots"]==SAMPLED_PRESETS[precision][3],"Operator precision mismatch")
    require(c["checkpoint"]=="v3" and r["identity"]["candidate_sha"]==
            r["identity"]["v3_sha"]==c["expected_v3_sha"]==
            "f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451",
            "Checkpoint identity mismatch")
    require(r["identity"]["model"]=="Qwen/Qwen3.5-0.8B" and
            r["identity"]["revision"]=="2fc06364715b967f1860aea9cf38778875588b17",
            "Base model identity mismatch")
    require(c["min_top1"]>=.95 and c["max_logit_rmse"]<=.05 and
            c["max_nll_increase"]<=.05 and c["min_predictions"]>=100,
            "Relaxed thresholds")
    require(r["physical_qpu"] is False and r["fully_coherent_model"] is False
            and r["integer_table_reuse"] is True and r["no_classical_target_fallback"] is True,
            "Execution semantics mismatch")
    for k in ("circuits","shots","integer_digit_lookups"):
        require(type(p[k]) is int and p[k]==t[k]>0,"Resource accounting mismatch: "+k)
    require(0<t["max_qubits"]<=32 and p["vocabulary"]==248320,"Width or vocabulary mismatch")
    require(r["integer_table_resources"]["circuits"]==961 and
            r["integer_table_resources"]["shots"]==3844,"Integer table not fully measured")
    require(r["resources"]["circuits"]==p["sampled_circuits"] and
            r["resources"]["shots"]==p["sampled_shots"],"Sampled resource accounting")
    rows=r["rows"]; n=sum(x["predictions"] for x in rows)
    require(len(rows)==c["windows"] and n==s["predictions"]==c["windows"]*(c["seq_len"]-1)
            and len({x["window"] for x in rows})==len(rows),"Window coverage mismatch")
    for kind in ("teacher","expectation"):
        require(all(math.isfinite(x["hidden_rmse_vs_"+kind][str(i)]) and
                    0<=x["hidden_rmse_vs_"+kind][str(i)]<=c["max_logit_rmse"]
                    for x in rows for i in range(prefix)),"Hidden gate failed: "+kind)
    for k in ("teacher","candidate"):
        require(c["min_top1"]<=s[k+"_top1"]<=1 and
                0<=s[k+"_logit_rmse"]<=c["max_logit_rmse"],"Output gate failed")
    require(math.isfinite(s["delta_nll_vs_teacher"]) and
            s["delta_nll_vs_teacher"]<=c["max_nll_increase"],"NLL gate failed")
    if prefix==24:
        covered=set(p["by_operator_per_window"])|set(p["integer_lookups_by_operator_per_window"])
        require(r["all_routed_nonembedding_arithmetic_hybrid_covered"] is True and
                "-1:head:lm-head" in covered and all(
                    any(k.startswith(f"{i}:mlp:") for k in covered) for i in range(24)),
                "Missing full-model arithmetic coverage")
    if final:
        require(prefix==24 and r["status"]=="SIMULATION_PASS" and
                r["generalization_sample_size_gate"] is True and n>=max(100,c["min_predictions"])
                and len(rows)>=2 and not c["token_ids"],"Held-out gate not passed")
        d=r["dataset"]; offsets=d["all_offsets"]
        require(d["independent_test_windows"] is True and len(offsets)==len(rows)
                and all(b-a>=c["seq_len"] for a,b in zip(sorted(offsets),sorted(offsets)[1:]))
                and all(o+c["seq_len"]<=v or o>=v+64 for o in offsets for v in d["excluded_v52_offsets"]),
                "Overlapping or invalid held-out offsets")
    return {"prefix":prefix,"predictions":n,"summary":s,"resources":t,
            "prefix_hidden_rmse":r["prefix_max_hidden_rmse"],
            "prefix_teacher_hidden_rmse":r["prefix_max_hidden_rmse_vs_teacher"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--profile",choices=CASES,default="quality")
    p.add_argument("--prior-root",type=Path,required=True,help="Existing successful H60 layer-0 suite root")
    p.add_argument("--v3-dir",type=Path,default=Path("results/qcenn24-qmemory-v3"))
    p.add_argument("--gpu",required=True)
    p.add_argument("--cpus",type=int,default=32)
    p.add_argument("--batch-circuits",type=int,default=124,help="Sampled circuits per dispatch (multiple of 4)")
    p.add_argument("--cpu-offset",type=int,default=0)
    p.add_argument("--windows",type=int,default=16)
    p.add_argument("--seq-len",type=int,default=8)
    p.add_argument("--shot-cap",type=int,required=True)
    p.add_argument("--circuit-cap",type=int,required=True)
    p.add_argument("--lookup-cap",type=int,required=True)
    p.add_argument("--total-shot-cap",type=int,required=True)
    p.add_argument("--total-circuit-cap",type=int,required=True)
    p.add_argument("--total-lookup-cap",type=int,required=True)
    p.add_argument("--stop-at",type=int,choices=[2,4,8,12,16,24],default=24)
    p.add_argument("--diagnostic-only",action="store_true",help="Stop before held-out evaluation")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    require(a.batch_circuits>=4 and a.batch_circuits%4==0,"Invalid dispatch batch size")
    require(a.cpus>=2 and a.cpu_offset>=0 and a.windows>=2 and
            2<=a.seq_len<=128 and a.windows*(a.seq_len-1)>=100 and
            min(a.shot_cap,a.circuit_cap,a.lookup_cap,a.total_shot_cap,
                a.total_circuit_cap,a.total_lookup_cap)>0,"Invalid limits")
    precision,block,seed=CASES[a.profile]
    initial=a.prior_root/"H60-full-layer"/"report.json"
    initial_data=read(initial)
    initial_result=validate_report(initial_data,a.profile,1)
    require(initial_data["configuration"]["seed"]==seed and initial_data["configuration"]["token_ids"]=="264,3177",
            "Initial measurement seed/token identity mismatch")
    a.root.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"profile":a.profile,"status":"RUNNING",
            "mode":"execute" if a.execute else "plan","initial_report":str(initial.resolve()),
            "initial_validation":initial_result,"stages":[],"totals":{"shots":0,"circuits":0,"integer_digit_lookups":0},
            "full_model_generalization_verified":False}
    def save():
        dest=a.root/"pipeline-report.json"; tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)); tmp.replace(dest)
    save()
    stages=[("replica",1,False)]+[(f"prefix{n}",n,False) for n in (2,4,8,12,16,24) if n<=a.stop_at]
    if a.stop_at==24 and not a.diagnostic_only:
        stages.append(("heldout",24,True))
    prior=a.prior_root
    for name,prefix,heldout in stages:
        limits={"shots":min(a.shot_cap,a.total_shot_cap-report["totals"]["shots"]),
                "circuits":min(a.circuit_cap,a.total_circuit_cap-report["totals"]["circuits"]),
                "integer_digit_lookups":min(a.lookup_cap,a.total_lookup_cap-report["totals"]["integer_digit_lookups"])}
        if not a.execute:
            limits={"shots":a.shot_cap,"circuits":a.circuit_cap,"integer_digit_lookups":a.lookup_cap}
        if min(limits.values())<1:
            report["status"]="BUDGET_EXHAUSTED"; save(); return 2
        root=a.root/name
        cmd=[sys.executable,"-u","experiments/launch_qcenn32_v60.py","--root",str(root),
             "--cases","H60-full-layer","--gpus",a.gpu,"--cpus",str(a.cpus),
             "--threads-per-job",str(a.cpus),"--cpu-offset",str(a.cpu_offset),
             "--batch-circuits",str(a.batch_circuits),
             "--sampled-precision",precision,"--integer-bits","5","--integer-block",str(block),
             "--integer-shots","4","--seed",str(seed+1+int(heldout)),"--v3-dir",str(a.v3_dir),
             "--prefix-layers",str(prefix),"--shot-cap",str(limits["shots"]),
             "--circuit-cap",str(limits["circuits"]),"--lookup-cap",str(limits["integer_digit_lookups"])]
        if a.execute and prefix>1:
            cmd+=["--prior-root",str(prior)]
        elif not a.execute:
            cmd+=["--plan-only"]
        if heldout:
            cmd+=["--heldout","--windows",str(a.windows),"--seq-len",str(a.seq_len)]
        print("FINAL_STAGE",name,flush=True)
        code=subprocess.call(cmd)
        entry={"stage":name,"prefix_layers":prefix,"heldout":heldout,"exit_code":code}
        report["stages"].append(entry)
        path=root/("H60-full-layer" if a.execute else "plans/H60-full-layer")/"report.json"
        if path.is_file():
            r=read(path); entry["status"]=r.get("status")
            entry["report"]=str(path.resolve()); entry["plan"]=r.get("plan")
            resources=r.get("total_resources") if a.execute else r.get("plan")
            if resources:
                for k in report["totals"]: report["totals"][k]+=resources[k]
        if code:
            report["status"]="STAGE_FAILED_OR_OVER_BUDGET"; save(); return 2
        if a.execute:
            try: entry["validation"]=validate_report(read(path),a.profile,prefix,heldout)
            except Exception as exc:
                entry["verification_error"]=str(exc)
                report["status"]="VERIFICATION_FAILED"; save(); return 2
        prior=root
        save()
    if a.execute:
        report["full_model_generalization_verified"]=bool(stages[-1][2])
        report["status"]="FULL_MODEL_EVALUATION_VERIFIED" if stages[-1][2] else "DIAGNOSTIC_STAGES_VERIFIED"
    else:
        fits=(report["totals"]["shots"]<=a.total_shot_cap and
              report["totals"]["circuits"]<=a.total_circuit_cap and
              report["totals"]["integer_digit_lookups"]<=a.total_lookup_cap)
        report["status"]="PLAN_COMPLETE" if fits else "PLAN_OVER_TOTAL_BUDGET"
    save()
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    return 0 if report["status"] in ("PLAN_COMPLETE","FULL_MODEL_EVALUATION_VERIFIED","DIAGNOSTIC_STAGES_VERIFIED") else 2


if __name__=="__main__":
    raise SystemExit(main())
