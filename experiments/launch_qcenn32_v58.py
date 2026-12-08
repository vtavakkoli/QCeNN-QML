#!/usr/bin/env python3
"""V5.8 staged precision recovery suite; run from the repository root.

No thresholds are relaxed. Each case is planned before sampling. The same
V3 checkpoint, token pair, seed and batch layout are used for every case.
Default scope is one sampled layer. Deeper stages require passed predecessors.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys

# F57-U-bound: best full-scope baseline, 70.894 billion shots.
TARGETS=("projection-out_proj","mlp-down_proj","adapter-out-adapt-a")
FRONT=("projection-in_proj_qkv","projection-in_proj_z","projection-in_proj_a",
       "projection-in_proj_b","mlp-gate_proj","mlp-up_proj")
U=(32768,65536,32768,128,32,262144,
   {k:524288 for k in TARGETS},{k:128 for k in TARGETS})
SMALL={"adapter-q-adapt-a":524288,"adapter-k-adapt-a":524288,
       "recurrent-qk":262144,"recurrent-kk":262144}
FRONT_HIGH={k:131072 for k in FRONT}
FRONT_POLICY=(*U[:6],{**U[6],**SMALL,**FRONT_HIGH},U[7])
STATE_POLICY=(131072,65536,131072,128,32,524288,{**U[6],**SMALL},U[7])
COMBINED=(65536,65536,65536,128,32,524288,
          {**U[6],**SMALL,**FRONT_HIGH},U[7])
# policy, scope, partition, fused, allocation, eligible dense kinds
CASES={
    "A58-F-control":(U,"all","min-bound",False,"uniform",()),
    "B58-norm-bound":(U,"all","min-bound",False,"norm",()),
    "C58-norm-contiguous":(U,"all","contiguous",False,"norm",()),
    "D58-norm-targets":(U,"all","min-bound",False,"norm",TARGETS),
    "E58-front-precision":(FRONT_POLICY,"all","min-bound",False,"norm",()),
    "F58-state-precision":(STATE_POLICY,"all","min-bound",False,"norm",()),
    "G58-combined":(COMBINED,"all","min-bound",False,"norm",()),
}
FULL_CASES=[k for k,v in CASES.items() if v[1]=="all"]

def command(policy, threads, root, budget, plan=False, *, prefix=1,
            prior=None, seed=20261214, heldout=False, windows=16, seq_len=8,
            circuit_cap=15_000_000):
    precision,scope,partition_policy,fused,allocation,kinds=policy
    integer_probe=scope=="integer-probe"
    if integer_probe:
        scope="all"
    base,dense,critical,block,moment_block,moment_shots,overrides,block_overrides=precision
    overrides={k:v for k,v in overrides.items() if fused or k!="mlp-fused-swiglu"}
    args = [
        sys.executable, "-u", "scripts/run_qcenn32_v58.py",
        "--experiment", "full", "--prefix-layers", str(prefix),
        "--v3-dir", "results/qcenn24-qmemory-v3", "--checkpoint", "v3",
        "--device", "cuda:0", "--threads", str(threads),
        "--compile-workers", str(threads-1), "--worker-threads", "1",
        "--worker-chunk", "4", "--batch-circuits", "124",
        "--seed", str(seed), "--product-scale", "dyadic",
        "--shots", str(base), "--dense-shots", str(dense),
        "--critical-shots", str(critical), "--dense-block", str(block),
        "--moment-block", str(moment_block), "--moment-shots", str(moment_shots),
        "--operator-shots", json.dumps(overrides,sort_keys=True),
        "--operator-blocks", json.dumps(block_overrides,sort_keys=True),
        "--sample-families",scope,"--partition-policy",partition_policy,
        "--shot-allocation",allocation,"--allocation-quantum","16384",
        "--allocation-floor","0.25","--allocation-kinds",",".join(kinds),
        "--max-qubits", "32", "--max-circuits", str(circuit_cap),
        "--max-total-shots", str(budget), "--save-logits",
        "--min-top1", "0.95", "--max-logit-rmse", "0.05",
        "--max-nll-increase", "0.05", "--min-predictions", "100",
        "--output-dir", str(root),
    ]
    if fused:
        args += ["--fused-swiglu"]
    if integer_probe:
        args += ["--integer-probe-only","--integer-probe-shots","16"]
    if heldout:
        args += ["--windows",str(windows),"--seq-len",str(seq_len)]
    else:
        args += ["--windows","1","--seq-len","2","--token-ids","264,3177"]
    if prior:
        args += ["--prefix-prerequisite",str(prior)]
    if prefix==24 and not plan:
        args += ["--execute-full"]
    return args + (["--plan-only"] if plan else [])

def read_report(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def summarize(root):
    for p in sorted(root.glob("*/report.json")):
        r = read_report(p)
        if not r:
            continue
        s = r.get("summary", {})
        ops = r.get("resources", {}).get("local_operator_errors", {})
        errors = []
        for key, value in ops.items():
            score = value.get("relative_rmse")
            if score is not None and math.isfinite(score):
                errors.append((key, score))
        result = {
            "case": p.parent.name, "status": r.get("status"),
            "prefix_hidden_gate_passed": r.get("prefix_hidden_gate_passed"),
            "prefix_max_hidden_rmse": r.get("prefix_max_hidden_rmse"),
            "quality_gate_passed": r.get("quality_gate_passed"),
            "isolation_diagnostic":r.get("isolation_diagnostic"),
            "diagnostic_quality_passed":r.get("diagnostic_quality_passed"),
            "partition_bounds":r.get("resources",{}).get("partition_bounds"),
            "variance_allocation_summary":r.get("variance_allocation_summary"),
            "shot_allocation":r.get("resources",{}).get("shot_allocation"),
            "prefix_max_hidden_rmse_vs_teacher":r.get("prefix_max_hidden_rmse_vs_teacher"),
            "integer_probe":r.get("integer_probe",{}).get("aggregate"),
            "eligible_for_next_prefix": (r.get("prefix_hidden_gate_passed") is True
                                    and r.get("quality_gate_passed") is True),
            "preflight_relative_logit_rmse": r.get("plan", {}).get("preflight_relative_logit_rmse"),
            "expectation_logit_rmse": [row.get("expectation_logit_rmse") for row in r.get("rows", [])],
            "quality_failures": r.get("quality_failures"),
            "candidate_top1": s.get("candidate_top1"),
            "teacher_top1": s.get("teacher_top1"),
            "candidate_logit_rmse": s.get("candidate_logit_rmse"),
            "teacher_logit_rmse": s.get("teacher_logit_rmse"),
            "delta_nll_vs_teacher": s.get("delta_nll_vs_teacher"),
            "worst_local_operators": sorted(errors, key=lambda x:x[1], reverse=True)[:10],
            "planned_circuits": r.get("plan", {}).get("circuits"),
            "planned_shots": r.get("plan", {}).get("shots"),
            "error": r.get("error"),
        }
        print(json.dumps(result), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--gpus", default="", help="Authorized FREE GPU UUIDs or PCI-ordered indices")
    p.add_argument("--cpus", type=int, default=96, help="Additional available logical CPUs")
    p.add_argument("--threads-per-gpu", type=int, default=32)
    p.add_argument("--shot-cap", type=int, default=100_000_000_000)
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--prefix-layers",type=int,choices=[1,2,4,8,12,16,24],default=1)
    p.add_argument("--prior-root",type=Path)
    p.add_argument("--seed",type=int,default=20261214)
    p.add_argument("--heldout",action="store_true")
    p.add_argument("--windows",type=int,default=16)
    p.add_argument("--seq-len",type=int,default=8)
    p.add_argument("--circuit-cap",type=int,default=15_000_000)
    p.add_argument("--cpu-offset",type=int,default=0,help="Skip this many allowed logical CPUs")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    if a.report_only:
        summarize(a.root)
        return
    if a.prefix_layers>1 and any(x not in FULL_CASES for x in a.cases):
        p.error("Deeper prefixes require full-scope cases; select --cases")
    if a.prefix_layers>1 and not a.plan_only and not a.prior_root:
        p.error("Provide --prior-root containing successful reports for this policy")
    if a.heldout and (a.windows<1 or a.seq_len<2 or a.seq_len>128):
        p.error("Invalid held-out window configuration")
    if a.circuit_cap<1 or a.cpu_offset<0:
        p.error("Invalid circuit cap or CPU offset")
    if not Path("scripts/run_qcenn32_v58.py").is_file():
        p.error("Run from the QCeNN-QML repository root")
    if len(set(a.cases)) != len(a.cases):
        p.error("Duplicate cases")
    gpus = [x.strip() for x in a.gpus.split(",") if x.strip()]
    allowed = sorted(os.sched_getaffinity(0))[a.cpu_offset:]
    if not gpus or len(set(gpus)) != len(gpus):
        p.error("Specify distinct authorized free GPU tokens")
    if not 2 <= a.threads_per_gpu <= a.cpus <= len(allowed) or a.shot_cap < 1:
        p.error("Invalid CPU or shot budget")
    slots = min(len(gpus), len(a.cases), a.cpus // a.threads_per_gpu)
    if a.root.exists():
        p.error("Use a fresh output root; previous results are never overwritten")
    # Avoid accidentally sharing an already occupied GPU; the administrator's
    # allocation is still authoritative. UUIDs are recommended.
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True)
    by_index = dict(tuple(x.strip() for x in line.split(",", 1))
                    for line in listing.splitlines() if line.strip())
    visible = set(by_index.values())
    uuids = [by_index.get(x, x) for x in gpus[:slots]]
    if any(x not in visible for x in uuids) or len(set(uuids)) != len(uuids):
        p.error("GPU tokens do not resolve to distinct visible GPU UUIDs")
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True)
    if set(uuids) & set(x.strip() for x in busy.splitlines()):
        p.error("Selected GPU already has a compute process; choose free GPUs")
    a.root.mkdir(parents=True)
    (a.root / "logs").mkdir()
    (a.root / "plans").mkdir()
    # Disjoint affinity for this suite; other jobs' CPU reservations must
    # already be excluded from the caller's additional CPU budget.
    cpus = allowed[:slots*a.threads_per_gpu]
    queues = [a.cases[i::slots] for i in range(slots)]

    def run_slot(i):
        gpu = uuids[i]
        ids = cpus[i*a.threads_per_gpu:(i+1)*a.threads_per_gpu]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu,
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_LAUNCH_BLOCKING="1",
                   PYTHONFAULTHANDLER="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        prefix = ["taskset", "-c", ",".join(map(str, ids))]
        results = []
        for name in queues[i]:
            prior = a.prior_root/name/"report.json" if a.prior_root else None
            if a.prefix_layers>1 and not a.plan_only:
                # Runner performs the full compatibility and gate validation.
                r=read_report(prior)
                if r.get("quality_gate_passed") is not True or r.get("prefix_hidden_gate_passed") is not True:
                    print("BLOCKED_PREREQUISITE",name,flush=True)
                    results.append((name,"BLOCKED_PREREQUISITE",2))
                    continue
            kwargs=dict(prefix=a.prefix_layers,prior=prior,seed=a.seed,heldout=a.heldout,
                        windows=a.windows,seq_len=a.seq_len,circuit_cap=a.circuit_cap)
            plan_dir = a.root / "plans" / name
            with (a.root / "logs" / (name+".plan.log")).open("w") as log:
                code = subprocess.call(prefix + command(
                    CASES[name], len(ids), plan_dir, a.shot_cap, True, **kwargs),
                    env=env, stdout=log, stderr=subprocess.STDOUT)
            r = read_report(plan_dir / "report.json")
            plan = r.get("plan", {})
            circuits, shots = plan.get("circuits"), plan.get("shots")
            if (code or r.get("status") != "PLANNED"
                or not isinstance(circuits, int) or not isinstance(shots, int)
                or not 0 < circuits <= a.circuit_cap
                or not 0 < shots <= a.shot_cap):
                print("PLAN_FAILED_OR_OVER_BUDGET", name, circuits, shots, flush=True)
                results.append((name, "PLAN_FAILED_OR_OVER_BUDGET", code))
                continue
            print("PLAN_OK", name, "circuits", circuits, "shots", shots, flush=True)
            if a.plan_only:
                results.append((name, "PLANNED", 0))
                continue
            print("START", name, gpu, flush=True)
            with (a.root / "logs" / (name+".log")).open("w") as log:
                code = subprocess.call(prefix + command(
                    CASES[name], len(ids), a.root/name, a.shot_cap, **kwargs),
                    env=env, stdout=log, stderr=subprocess.STDOUT)
            r = read_report(a.root/name/"report.json")
            status = r.get("status", "NO_REPORT")
            if status in ("DIAGNOSTIC_PASS", "SIMULATION_PASS") and not (
                r.get("prefix_hidden_gate_passed") is True
                and r.get("quality_gate_passed") is True
            ):
                status = "PREFIX_OR_QUALITY_GATE_FAILED"
            print("END", name, status, code, flush=True)
            results.append((name, status, code))
        return results

    with ThreadPoolExecutor(max_workers=slots) as pool:
        results = [r for batch in pool.map(run_slot, range(slots)) for r in batch]
    (a.root/"suite-status.json").write_text(json.dumps(results, indent=2))
    summarize(a.root)
    # A diagnostic quality failure is not a successful model run.
    if any(code or status not in ("PLANNED", "DIAGNOSTIC_PASS", "SIMULATION_PASS", "ISOLATION_COMPLETE", "INTEGER_PROBE_COMPLETE")
           for _, status, code in results):
        raise SystemExit(2)

if __name__ == "__main__":
    main()
