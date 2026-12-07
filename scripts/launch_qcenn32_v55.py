#!/usr/bin/env python
"""Bounded concurrent V5.5 suite. Explicit resource allocation required.

Use CPU affinity partitions to prevent nested process pools from oversubscribing.
Each model job occupies one user-authorized GPU; queued jobs reuse a slot.
Full-model follow-up is opt-in and gated on the earlier diagnostic reports.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def cases(deep):
    kernel=[("A-exact","exact",4,False),("B-dense","dense",16,False),
            ("C-scalar","scalar",32,False),("C-integer","integer",12,False),
            ("I-scaling","scaling",64,True)]
    models=[
        ("D-layer0-baseline",["--prefix-layers","1","--product-scale","row"]),
        ("D-layer0-local-only",["--prefix-layers","1","--product-scale","dyadic"]),
        ("D-layer0-shots-only",["--prefix-layers","1","--product-scale","row","--dense-shots","16384","--critical-shots","16384"]),
        ("D-layer0-dyadic",["--prefix-layers","1","--product-scale","dyadic","--dense-shots","16384","--critical-shots","16384"]),
        ("E-prefix4-dyadic",["--prefix-layers","4","--product-scale","dyadic","--dense-shots","16384","--critical-shots","16384"]),
        ("H-joint",["--experiment","joint","--windows","16" if deep else "4","--seq-len","8" if deep else "4",
                    "--product-scale","dyadic","--critical-shots","16384"])]
    return kernel,models

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpus",type=int,required=True,help="Authorized logical CPUs available to this suite, excluding other jobs")
    p.add_argument("--gpus",default="",help="Comma-separated authorized visible GPU indices; empty uses CPU for model jobs")
    p.add_argument("--root",required=True)
    p.add_argument("--v3-dir",default="results/qcenn24-qmemory-v3")
    p.add_argument("--deep",action="store_true")
    p.add_argument("--stage",choices=["diagnostics","full"],default="diagnostics")
    p.add_argument("--max-workers-per-slot",type=int,default=64)
    p.add_argument("--full-shot-cap",type=int,default=100000000000)
    p.add_argument("--full-dense-shots",type=int,default=16384)
    p.add_argument("--full-critical-shots",type=int,default=16384)
    a=p.parse_args()
    cpus=sorted(os.sched_getaffinity(0))
    if not 4<=a.cpus<=len(cpus) or a.max_workers_per_slot<1: p.error("Invalid CPU allocation")
    cpus=cpus[:a.cpus]
    gpu=[int(i) for i in a.gpus.split(",") if i!=""]
    if len(set(gpu))!=len(gpu) or any(i<0 for i in gpu): p.error("Invalid GPU list")
    if gpu:
        import torch
        if max(gpu)>=torch.cuda.device_count(): p.error("GPU not visible")
    root=Path(a.root); root.mkdir(parents=True,exist_ok=True)
    logs=root/"logs"; logs.mkdir(exist_ok=True)
    kernel,models=cases(a.deep)
    if a.stage=="full":
        for name in ("A-exact","D-layer0-dyadic","E-prefix4-dyadic"):
            path=root/name/"report.json"
            if not path.exists(): p.error("Missing prerequisite "+name)
            r=json.loads(path.read_text())
            if name=="A-exact" and not r.get("pass"): p.error("Exact control did not pass")
            if name!="A-exact" and not r.get("prefix_hidden_gate_passed"): p.error("Prefix quality did not pass: "+name)
        kernel=[]; models=[("F-G-full",["--product-scale","dyadic","--dense-shots",str(a.full_dense_shots),
             "--critical-shots",str(a.full_critical_shots),"--execute-full"])]
    # Separate slots for CPU-only kernels and GPU-bound model processes.
    # If CPU-only, reserve one model slot. Reserve a GPU for I only if >1.
    gpu_bench=bool(kernel and len(gpu)>1)
    model_gpu=gpu[:-1] if gpu_bench else gpu
    mslots=min(len(models),max(1,len(model_gpu)))
    kslots=min(len(kernel),max(1,a.cpus//2-mslots)) if kernel else 0
    slots=mslots+kslots
    if slots>a.cpus//2: p.error("Not enough CPUs for concurrent slots")
    groups=[cpus[i::slots] for i in range(slots)]
    queues=[list(models[i::mslots]) for i in range(mslots)] if mslots else []
    # CPU kernel queue order includes the GPU scaling test; only its own slot uses that GPU.
    kqueues=[list(kernel[i::kslots]) for i in range(kslots)] if kslots else []
    procs={}
    results={}
    scriptdir=Path(__file__).resolve().parent
    def launch(slot):
        model=slot<mslots
        queue=queues[slot] if model else kqueues[slot-mslots]
        if not queue: return
        spec=queue.pop(0); name=spec[0]; out=root/name
        if out.exists(): raise RuntimeError("Refusing to overwrite "+str(out))
        ids=groups[slot]; workers=min(a.max_workers_per_slot,max(1,len(ids)-1))
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        if model:
            device=f"cuda:{model_gpu[slot]}" if model_gpu else "cpu"
            extra=spec[1]
            args=["--experiment","full","--v3-dir",a.v3_dir,"--checkpoint","v3","--device",device,
                  "--threads",str(len(ids)),"--compile-workers",str(workers),"--worker-threads","1",
                  "--worker-chunk","4","--batch-circuits",str(workers*4),"--shots","4096",
                  "--max-qubits","32","--max-circuits","15000000","--max-total-shots",str(a.full_shot_cap),
                  "--save-logits"]
            if name!="H-joint": args+=["--windows","1","--seq-len","2","--token-ids","264,3177"]
            args+=extra
            cmd=[sys.executable,"-u",str(scriptdir/"run_qcenn32_v55.py"),*args,"--output-dir",str(out)]
            if a.stage=="full":
                # V5.5 runner performs a full resource plan before sampling.
                pass
        else:
            _,kind,n,wants_gpu=spec
            cmd=[sys.executable,"-u",str(scriptdir/"run_qcenn32_v55_kernels.py"),"--experiment",kind,
                 "--workers",str(workers),"--samples",str(n),"--output-dir",str(out)]
            if wants_gpu and gpu_bench:
                # Translate visible index to original CUDA_VISIBLE_DEVICES token, if set.
                visible=env.get("CUDA_VISIBLE_DEVICES")
                env["CUDA_VISIBLE_DEVICES"]=visible.split(",")[gpu[-1]] if visible else str(gpu[-1])
                cmd+=["--gpu"]
        f=(logs/(name+".log")).open("w")
        proc=subprocess.Popen(["taskset","-c",",".join(map(str,ids)),*cmd],env=env,stdout=f,stderr=subprocess.STDOUT)
        procs[slot]=(name,proc,f); print("START",name,proc.pid,"cpus",len(ids),"workers",workers,flush=True)
    def save():
        tmp=root/"suite-status.tmp"; tmp.write_text(json.dumps({"completed":results,
            "running":{n:p.pid for n,p,_ in procs.values()}},indent=2)); tmp.replace(root/"suite-status.json")
    pending=[s[0] for q in queues+kqueues for s in q]
    if len(set(pending))!=len(pending) or any((root/n).exists() for n in pending):
        p.error("Suite output already exists; choose a fresh root for diagnostics")
    for i in range(slots): launch(i)
    try:
        while procs:
            save()
            for slot,(name,proc,f) in list(procs.items()):
                code=proc.poll()
                if code is None: continue
                f.close(); del procs[slot]
                path=root/name/"report.json"
                r=json.loads(path.read_text()) if path.exists() else {}
                results[name]={"exit_code":code,"status":r.get("status","NO_REPORT"),
                    **{k:r[k] for k in ("pass","prefix_hidden_gate_passed","prefix_max_hidden_rmse","quality_gate_passed","summary") if k in r}}
                print("END",name,results[name],flush=True); launch(slot)
            time.sleep(2)
    finally:
        save()
    if any(v["exit_code"]!=0 for v in results.values()): raise SystemExit(2)

if __name__=="__main__": main()
