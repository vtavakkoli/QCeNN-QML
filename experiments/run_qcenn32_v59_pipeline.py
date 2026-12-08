#!/usr/bin/env python3
"""V5.9 complete staged sampled-model evaluation.

Default is PLAN ONLY. --execute runs two independent measurement seeds,
then progressively samples 2/4/8/12/16/24 layers, followed by held-out
full-model evaluation. Stop on any failed gate, audit, or budget.
No V6.0 imports, digit tables, or integer readout reuse.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from verify_qcenn32_v59 import verify_report

CASES=("F59-state-replica","G59-combined-replica",
       "H59-targeted-state","I59-economy")


def stages(seed):
    return [("01-replica",1,seed,False),
            ("02-replica",1,seed+1,False)]+[
            (f"{i:02d}-prefix{n}",n,seed+1,False)
            for i,n in enumerate((2,4,8,12,16,24),start=3)]+[
            ("09-heldout",24,seed+2,True)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--case",choices=CASES,default="G59-combined-replica")
    p.add_argument("--gpu",required=True,help="One free authorized GPU index or UUID")
    p.add_argument("--cpus",type=int,default=32)
    p.add_argument("--cpu-offset",type=int,default=0)
    p.add_argument("--seed",type=int,default=20261215)
    p.add_argument("--window-seed",type=int,default=20261216)
    p.add_argument("--windows",type=int,default=16)
    p.add_argument("--seq-len",type=int,default=8)
    p.add_argument("--shot-cap",type=int,required=True,help="Maximum shots per stage")
    p.add_argument("--circuit-cap",type=int,required=True,help="Maximum circuits per stage")
    p.add_argument("--total-shot-cap",type=int,required=True,help="Maximum cumulative shots")
    p.add_argument("--total-circuit-cap",type=int,required=True,help="Maximum cumulative circuits")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--audit",action="store_true",help="Stream raw JSONL verification after every completed stage")
    a=p.parse_args()
    if (a.cpus<2 or a.cpu_offset<0 or a.windows<2 or not 2<=a.seq_len<=128
            or a.windows*(a.seq_len-1)<100 or min(a.shot_cap,a.circuit_cap,
                a.total_shot_cap,a.total_circuit_cap)<1 or "," in a.gpu):
        p.error("Invalid resource limits or held-out prediction count")
    a.root.mkdir(parents=True,exist_ok=False)
    report={"version":"qcenn32-v5.9-progressive","case":a.case,"mode":"execute" if a.execute else "plan",
            "status":"RUNNING","stages":[],"total_circuits":0,"total_shots":0,
            "full_model_generalization_verified":False}
    def save():
        dest=a.root/"pipeline-report.json"; tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)); tmp.replace(dest)
    save()
    prior=None
    for name,prefix,seed,heldout in stages(a.seed):
        root=a.root/name
        # The launcher checks actual GPU occupancy and CPU allocation and
        # runs preflight before any measured circuit. No over-budget sampling.
        remaining_s=a.total_shot_cap-report["total_shots"]
        remaining_c=a.total_circuit_cap-report["total_circuits"]
        if a.execute and min(remaining_s,remaining_c)<1:
            report["status"]="BUDGET_EXHAUSTED"; save(); return 2
        shot_cap=min(a.shot_cap,remaining_s) if a.execute else a.shot_cap
        circ_cap=min(a.circuit_cap,remaining_c) if a.execute else a.circuit_cap
        cmd=[sys.executable,"-u","experiments/launch_qcenn32_v59.py",
             "--root",str(root),"--cases",a.case,"--gpus",a.gpu,
             "--cpus",str(a.cpus),"--threads-per-gpu",str(a.cpus),
             "--cpu-offset",str(a.cpu_offset),"--prefix-layers",str(prefix),
             "--seed",str(seed),"--window-seed",str(a.window_seed),
             "--shot-cap",str(shot_cap),"--circuit-cap",str(circ_cap)]
        if heldout:
            cmd+=["--heldout","--windows",str(a.windows),"--seq-len",str(a.seq_len)]
        if prior and a.execute and prefix>1:
            cmd+=["--prior-root",str(prior)]
        if not a.execute:
            cmd+=["--plan-only"]
        print("PIPELINE_STAGE",name,flush=True)
        code=subprocess.call(cmd)
        plan_path=root/"plans"/a.case/"report.json"
        entry={"stage":name,"prefix_layers":prefix,"seed":seed,"heldout":heldout,
               "exit_code":code}
        if plan_path.is_file():
            plan=json.loads(plan_path.read_text()).get("plan",{})
            entry["planned_circuits"]=plan.get("circuits")
            entry["planned_shots"]=plan.get("shots")
        report["stages"].append(entry)
        if not a.execute:
            if isinstance(entry.get("planned_circuits"),int) and isinstance(entry.get("planned_shots"),int):
                report["total_circuits"]+=entry["planned_circuits"]
                report["total_shots"]+=entry["planned_shots"]
            entry["status"]="PLANNED" if code==0 else "PLAN_FAILED_OR_OVER_BUDGET"
            save()
            continue
        result_path=root/a.case/"report.json"
        # Include costs even when a run fails its quality gate.
        if result_path.is_file():
            result=json.loads(result_path.read_text())
            report["total_circuits"]+=result.get("resources",{}).get("circuits",0)
            report["total_shots"]+=result.get("resources",{}).get("shots",0)
            entry["status"]=result.get("status")
            entry["quality_failures"]=result.get("quality_failures")
        if code:
            report["status"]="STAGE_FAILED_OR_BLOCKED"; save(); return 2
        try:
            verified=verify_report(result_path,final=heldout,audit=a.audit)
        except Exception as exc:
            entry["verification_error"]=str(exc)
            report["status"]="VERIFICATION_FAILED"; save(); return 2
        entry["verification"]=verified
        entry["status"]="VERIFIED"
        prior=root
        save()
    if a.execute:
        report["status"]="FULL_MODEL_EVALUATION_VERIFIED"
        report["full_model_generalization_verified"]=True
    else:
        fits=(all(x["status"]=="PLANNED" for x in report["stages"])
              and report["total_shots"]<=a.total_shot_cap
              and report["total_circuits"]<=a.total_circuit_cap)
        report["status"]="PLAN_COMPLETE" if fits else "PLAN_INCOMPLETE_OR_OVER_BUDGET"
    save()
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    return 0 if report["status"] in ("PLAN_COMPLETE","FULL_MODEL_EVALUATION_VERIFIED") else 2


if __name__=="__main__":
    raise SystemExit(main())
