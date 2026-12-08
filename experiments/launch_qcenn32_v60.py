#!/usr/bin/env python3
"""V6.0 independent kernel and hybrid decoder experiment suite.

CPU matrix experiments do not reserve GPUs. Model experiments can use
explicitly allocated free GPUs or the CPU. All jobs use disjoint CPU
affinity subsets within the caller's allocation and separate directories.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

KERNELS={"A60-integer4":"integer4","B60-integer5":"integer5",
         "C60-adaptive":"adaptive","D60-accumulator":"accumulator"}
MODELS={"E60-projection":("projection","projection"),
        "F60-mlp":("mlp,gates","mlp"),
        "G60-recurrence":("recurrence","recurrence"),
        "H60-full-layer":("all","projection,mlp,adapter,head,recurrence")}
CASES=[*KERNELS,*MODELS]

# Independent V6.0 sampled-route precision presets. Integer routes remain
# V6.0 measured digit-table contractions; no V5.9 model dependency.
FRONT=("projection-in_proj_qkv","projection-in_proj_z","projection-in_proj_a",
       "projection-in_proj_b","mlp-gate_proj","mlp-up_proj")
OUTPUT={k:524288 for k in ("projection-out_proj","mlp-down_proj","adapter-out-adapt-a")}
SMALL={"adapter-q-adapt-a":524288,"adapter-k-adapt-a":524288,
       "recurrent-qk":262144,"recurrent-kk":262144}
SAMPLED_PRESETS={
    "legacy":(65536,65536,131072,{}),
    "state":(131072,65536,131072,{**OUTPUT,**SMALL}),
    "combined":(65536,65536,65536,{**OUTPUT,**SMALL,**{k:131072 for k in FRONT}}),
}

def validate_kernel_reports(root,bits):
    """Check measured matrix and direct accumulator reports before model runs."""
    required=["D60-accumulator"]+({"4":["A60-integer4"],"5":["B60-integer5"],
                                "adaptive":["A60-integer4","B60-integer5","C60-adaptive"]}[bits])
    for name in required:
        r=read(root/name/"report.json")
        if (r.get("version")!="qcenn32-v6.0-reversible-integer-hybrid"
                or r.get("status")!="INTEGER_MATRIX_COMPLETE"
                or r.get("kernel_quality_passed") is not True):
            raise ValueError("Missing or failed kernel prerequisite: "+name)
        p=r.get("plan",{}); actual=r.get("resources",{})
        if any(not isinstance(p.get(k),int) or p[k]<=0 or actual.get(k)!=p[k]
               for k in ("circuits","shots")) or not 0<actual.get("max_qubits",0)<=32:
            raise ValueError("Kernel resource accounting failed: "+name)



def command(name,args,output,plan=False,prior=None):
    if name in KERNELS:
        cmd=[sys.executable,"-u","scripts/run_qcenn32_v60_matrix.py",
             "--case",KERNELS[name],"--output-dir",str(output),
             "--threads",str(args.threads_per_job),"--seed",str(args.seed)]
    else:
        scope,fam=MODELS[name]
        base,dense,critical,overrides=SAMPLED_PRESETS[args.sampled_precision]
        cmd=[sys.executable,"-u","scripts/run_qcenn32_v60.py",
             "--experiment","full","--output-dir",str(output),
             "--v3-dir",str(args.v3_dir),"--checkpoint","v3",
             "--prefix-layers",str(args.prefix_layers),
             "--device","cuda:0" if args.model_device=="cuda" else "cpu",
             "--threads",str(args.threads_per_job),
             "--compile-workers",str(max(1,args.threads_per_job-1)),
             "--worker-threads","1","--worker-chunk","4","--batch-circuits",str(getattr(args,"batch_circuits",124)),
             "--seed",str(args.seed),"--sample-families",scope,
             "--integer-families",fam,"--integer-bits",args.integer_bits,
             "--integer-block",str(args.integer_block),"--integer-tolerance","0.005",
             "--max-integer-lookups",str(args.lookup_cap),
             "--shots",str(base),"--dense-shots",str(dense),"--critical-shots",str(critical),
             "--operator-shots",json.dumps(overrides,sort_keys=True),
             "--dense-block","128","--moment-block","32","--moment-shots","524288",
             "--product-scale","dyadic","--partition-policy","min-bound",
             "--shot-allocation","norm","--allocation-quantum","16384",
             "--allocation-floor","0.25",
             "--min-top1","0.95","--max-logit-rmse","0.05",
             "--max-nll-increase","0.05","--min-predictions","100","--save-logits"]
        if args.heldout:
            cmd+=["--windows",str(args.windows),"--seq-len",str(args.seq_len),
                  "--window-seed",str(getattr(args,"window_seed",20261213))]
        else:
            cmd+=["--windows","1","--seq-len","2","--token-ids","264,3177"]
        if prior:
            cmd+=["--prefix-prerequisite",str(prior)]
        if args.prefix_layers==24 and not plan:
            cmd+=["--execute-full"]
    cmd+=["--max-qubits","32","--integer-shots",str(args.integer_shots),
          "--max-circuits",str(args.circuit_cap),"--max-total-shots",str(args.shot_cap)]
    return cmd+(["--plan-only"] if plan else [])


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError,ValueError):
        return {}


def summarize(root):
    for p in sorted(root.glob("*/report.json")):
        r=read(p)
        if not r: continue
        print(json.dumps({"case":p.parent.name,"status":r.get("status"),
            "kernel_quality_passed":r.get("kernel_quality_passed"),
            "diagnostic_quality_passed":r.get("diagnostic_quality_passed"),
            "quality_gate_passed":r.get("quality_gate_passed"),
            "prefix_hidden_gate_passed":r.get("prefix_hidden_gate_passed"),
            "prefix_max_hidden_rmse":r.get("prefix_max_hidden_rmse"),
            "prefix_max_hidden_rmse_vs_teacher":r.get("prefix_max_hidden_rmse_vs_teacher"),
            "quality_failures":r.get("quality_failures"),"summary":r.get("summary"),
            "matrix_rows":r.get("rows") if p.parent.name in KERNELS else None,
            "plan":{k:v for k,v in r.get("plan",{}).items() if k in
                ("circuits","shots","sampled_circuits","sampled_shots","integer_table_circuits",
                 "integer_table_shots","integer_digit_lookups","max_qubits")},
            "total_resources":r.get("total_resources"),
            "integer_table_resources":r.get("integer_table_resources"),
            "integer_operator_resources":r.get("integer_operator_resources"),
            "precision_policy":r.get("precision_policy"),
            "integer_lookup_plan":r.get("plan",{}).get("integer_lookups_by_operator_per_window"),
            "worst_local_operators":sorted(((k,v.get("relative_rmse")) for k,v in r.get("resources",{}).get("local_operator_errors",{}).items() if v.get("relative_rmse") is not None),key=lambda x:x[1],reverse=True)[:15],
            "error":r.get("error")},allow_nan=False),flush=True)


def gpu_tokens(raw):
    tokens=[x.strip() for x in raw.split(",") if x.strip()]
    if not tokens: raise ValueError("CUDA model jobs require authorized --gpus")
    listing=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid",
                                    "--format=csv,noheader"],text=True)
    by_index=dict(tuple(x.strip() for x in line.split(",",1)) for line in listing.splitlines() if line.strip())
    uuids=[by_index.get(t,t) for t in tokens]
    busy=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
                                    "--format=csv,noheader"],text=True).split())
    if not set(uuids)<=set(by_index.values()) or len(set(uuids))!=len(uuids) or set(uuids)&busy:
        raise ValueError("Invalid, duplicate or busy GPUs; use free allocated UUIDs")
    return uuids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=CASES,default=None)
    p.add_argument("--model-suite",action="store_true",help="Run E60 through H60 only")
    p.add_argument("--kernel-root",type=Path,help="Verify prior A60–D60 kernel reports before model runs")
    p.add_argument("--sampled-precision",choices=tuple(SAMPLED_PRESETS),default="legacy")
    p.add_argument("--gpus",default="")
    p.add_argument("--model-device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--cpus",type=int,default=64)
    p.add_argument("--threads-per-job",type=int,default=8)
    p.add_argument("--batch-circuits",type=int,default=124,help="Sampled circuits per worker dispatch; choose 4*(threads-per-job-1) for one chunk per worker")
    p.add_argument("--cpu-offset",type=int,default=0)
    p.add_argument("--seed",type=int,default=20261214)
    p.add_argument("--integer-bits",choices=["4","5","adaptive"],default="5")
    p.add_argument("--integer-block",type=int,default=128)
    p.add_argument("--integer-shots",type=int,default=4)
    p.add_argument("--circuit-cap",type=int,default=15000000)
    p.add_argument("--shot-cap",type=int,default=100000000000)
    p.add_argument("--lookup-cap",type=int,default=2000000000)
    p.add_argument("--v3-dir",type=Path,default=Path("results/qcenn24-qmemory-v3"))
    p.add_argument("--prefix-layers",type=int,choices=[1,2,4,8,12,16,24],default=1)
    p.add_argument("--prior-root",type=Path)
    p.add_argument("--heldout",action="store_true")
    p.add_argument("--windows",type=int,default=16)
    p.add_argument("--window-seed",type=int,default=20261213)
    p.add_argument("--seq-len",type=int,default=8)
    p.add_argument("--report-only",action="store_true")
    p.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    if a.report_only:
        summarize(a.root); return
    if a.model_suite and a.cases is not None:
        p.error("Select --model-suite or --cases, not both")
    a.cases=list(MODELS) if a.model_suite else (a.cases or CASES)
    if a.batch_circuits<4 or a.batch_circuits%4:
        p.error("--batch-circuits must be a positive multiple of worker chunk 4")
    if len(set(a.cases))!=len(a.cases):
        p.error("Duplicate cases")
    if min(a.cpus,a.threads_per_job,a.integer_block,a.integer_shots,a.circuit_cap,
           a.shot_cap,a.lookup_cap,a.windows)<1 or not 2<=a.seq_len<=128 or a.cpu_offset<0:
        p.error("Invalid resource limits")
    if a.prefix_layers>1 and (a.cases!=["H60-full-layer"] or
            (not a.plan_only and not a.prior_root)):
        p.error("Deeper prefixes require H60-full-layer and a passed predecessor")
    allowed=sorted(os.sched_getaffinity(0))[a.cpu_offset:]
    if a.cpus>len(allowed) or a.threads_per_job>a.cpus:
        p.error("CPU budget exceeds allocated affinity")
    kernels=[x for x in a.cases if x in KERNELS]
    models=[x for x in a.cases if x in MODELS]
    if models and a.kernel_root:
        try:
            validate_kernel_reports(a.kernel_root,a.integer_bits)
        except ValueError as exc:
            p.error(str(exc))
    try:
        gpus=gpu_tokens(a.gpus) if models and a.model_device=="cuda" else []
    except (ValueError,subprocess.CalledProcessError) as e:
        p.error(str(e))
    slots=min(len(a.cases),a.cpus//a.threads_per_job)
    model_slots=min(len(models),len(gpus) if gpus else slots,slots)
    if kernels and models and slots>1:
        model_slots=min(model_slots,slots-1)
    kernel_slots=min(len(kernels),slots-model_slots)
    queues=[(models[i::model_slots],gpus[i] if gpus else "") for i in range(model_slots)]
    if kernels and kernel_slots==0:
        queues[0]=(kernels+queues[0][0],queues[0][1])
    else:
        queues += [(kernels[i::kernel_slots],"") for i in range(kernel_slots)]
    a.root.mkdir(parents=True,exist_ok=False)
    (a.root/"logs").mkdir(); (a.root/"plans").mkdir()

    def run_slot(i):
        names,gpu=queues[i]
        ids=allowed[i*a.threads_per_job:(i+1)*a.threads_per_job]
        prefix=["taskset","-c",",".join(map(str,ids))]
        results=[]
        for name in names:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu if name in MODELS else "",
                     CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_LAUNCH_BLOCKING="1",
                     PYTHONFAULTHANDLER="1",OMP_NUM_THREADS="1",
                     MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            prior=a.prior_root/name/"report.json" if a.prior_root and name in MODELS else None
            if a.prefix_layers>1 and not a.plan_only:
                r=read(prior)
                if r.get("quality_gate_passed") is not True or r.get("prefix_hidden_gate_passed") is not True:
                    results.append((name,"BLOCKED_PREREQUISITE",2)); continue
            plan=a.root/"plans"/name
            with (a.root/"logs"/(name+".plan.log")).open("w") as log:
                code=subprocess.call(prefix+command(name,a,plan,True,prior),env=env,stdout=log,stderr=subprocess.STDOUT)
            r=read(plan/"report.json"); budget=r.get("plan",{})
            if (code or r.get("status")!="PLANNED" or not 0<budget.get("circuits",0)<=a.circuit_cap
                    or not 0<budget.get("shots",0)<=a.shot_cap
                    or budget.get("integer_digit_lookups",0)>a.lookup_cap):
                print("PLAN_FAILED_OR_OVER_BUDGET",name,budget,flush=True)
                results.append((name,"PLAN_FAILED_OR_OVER_BUDGET",code or 2)); continue
            print("PLAN_OK",name,"circuits",budget["circuits"],"shots",budget["shots"],
                  "integer_lookups",budget.get("integer_digit_lookups",0),flush=True)
            if a.plan_only:
                results.append((name,"PLANNED",0)); continue
            with (a.root/"logs"/(name+".log")).open("w") as log:
                code=subprocess.call(prefix+command(name,a,a.root/name,False,prior),
                    env=env,stdout=log,stderr=subprocess.STDOUT)
            status=read(a.root/name/"report.json").get("status","NO_REPORT")
            print("END",name,status,code,flush=True); results.append((name,status,code))
        return results

    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        results=[r for group in pool.map(run_slot,range(len(queues))) for r in group]
    (a.root/"suite-status.json").write_text(json.dumps(results,indent=2))
    summarize(a.root)
    if any(code or status not in ("PLANNED","INTEGER_MATRIX_COMPLETE","ISOLATION_COMPLETE",
                                  "DIAGNOSTIC_PASS","SIMULATION_PASS","SHARD_PASS")
           for _,status,code in results):
        raise SystemExit(2)


if __name__=="__main__":
    main()
