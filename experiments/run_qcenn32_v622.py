#!/usr/bin/env python
"""Warm-refine the verified V6.2.1 checkpoint, then run paired tests."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts"/"run_qcenn32_v622.py"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval")
SWEEP=(5e-5,1e-4,1.5e-4,2e-4,3e-4,4e-4,5e-4,7.5e-4)

def read(p): return json.loads(Path(p).read_text())
def dump(p,r):
    p=Path(p); tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def gpu_slots(raw):
    rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True)
    aliases={}
    for line in rows.splitlines():
        i,u=map(str.strip,line.split(",",1)); aliases[i]=u; aliases[u]=u
    requested=raw.split(",")
    if any(x not in aliases for x in requested): raise ValueError("Unknown allocated GPU")
    ids=[aliases[x] for x in requested]
    if len(set(ids))!=len(ids) or len(ids)>8 or not ids: raise ValueError("Distinct GPUs required")
    inherited=os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        allowed={aliases.get(x.strip()) for x in inherited.split(",")}
        if not set(ids)<=allowed: raise ValueError("Requested GPUs outside CUDA_VISIBLE_DEVICES")
    busy=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader,nounits"],text=True)
    if set(ids)&set(x.strip() for x in busy.splitlines()): raise RuntimeError("Requested GPU is busy")
    return ids

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",default="results/qcenn32-v621-full")
    p.add_argument("--root",default="results/qcenn32-v622-full")
    p.add_argument("--gpus",required=True)
    p.add_argument("--cpus",type=int,default=320)
    p.add_argument("--steps",type=int,default=256)
    p.add_argument("--eval-interval",type=int,default=16)
    p.add_argument("--lr-sweep",default=",".join(map(str,SWEEP)))
    p.add_argument("--lr-end-ratio",type=float,default=.01)
    p.add_argument("--max-rollbacks",type=int,default=4)
    p.add_argument("--trial-seed",type=int,default=20261230)
    p.add_argument("--benchmark-seed",type=int,default=12345)
    p.add_argument("--max-context",type=int,default=2048)
    a=p.parse_args()
    parent=Path(a.parent).resolve()
    parent_pipeline=read(parent/"pipeline-report.json")
    if parent_pipeline.get("version")!="6.2.1" or parent_pipeline.get("status")!="COMPLETE":
        p.error("V6.2.1 pipeline must be COMPLETE before V6.2.2")
    parent_dir=Path(parent_pipeline.get("selected_dir") or parent/"selected")
    parent_conf=read(parent_dir/"candidate.json")
    parent_sha=parent_conf.get("candidate_sha256")
    import hashlib
    if (parent_conf.get("v621_version")!="qcenn32-v6.2.1-guarded-lr-sweep"
        or parent_sha!=(parent_pipeline.get("selection") or {}).get("candidate_sha256")
        or hashlib.sha256((parent_dir/"candidate.safetensors").read_bytes()).hexdigest()!=parent_sha):
        p.error("V6.2.1 selected checkpoint is missing or hash-invalid")
    base_root=Path(parent_pipeline["parent"])
    prior=read(base_root/"joint"/"report.json")
    if prior.get("status")!="COMPLETE" or prior.get("candidate_sha256")!=parent_pipeline.get("parent_sha256"):
        p.error("V6.2.1 base V6.1 lineage is invalid")
    gpu=gpu_slots(a.gpus)
    cpus=sorted(os.sched_getaffinity(0))
    n=len(gpu)
    import math
    rates=[float(x) for x in a.lr_sweep.split(",")]
    if len(rates)!=n or len(set(rates))!=n or any(not math.isfinite(x) or not 0<x<=.01 for x in rates) or not 0<a.lr_end_ratio<=1 or a.max_rollbacks<1 or a.steps<2 or a.eval_interval<1:
        p.error("Provide one distinct LR in (0,0.01] per GPU and a valid decay ratio")
    if not n<=a.cpus<=len(cpus) or a.cpus%n: p.error("CPU count must fit allocation and divide by GPUs")
    per=a.cpus//n
    slots=[cpus[i*per:(i+1)*per] for i in range(n)]
    root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=False)
    state={"version":"6.2.2","status":"RUNNING","parent":str(parent),"parent_sha256":parent_sha,"parent_model":"v621",
        "configuration":vars(a),"gpu_slots":gpu,"cpu_slots":slots,"trials":[],"benchmark_workers":[]}
    tick=time.monotonic()
    def update(): dump(root/"pipeline-report.json",state)
    def launch(mode,out,i,extra):
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu[i],OMP_NUM_THREADS=str(per),MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
            PYTHONPATH=str(ROOT/"src")+os.pathsep+str(ROOT/"scripts")+os.pathsep+env.get("PYTHONPATH",""))
        cmd=["taskset","-c",",".join(map(str,slots[i])),sys.executable,"-u",str(SCRIPT),
            "--mode",mode,"--parent",str(parent),"--output-dir",str(out),"--threads",str(per),
            "--device","cuda:0"]+extra
        with (root/(out.name+".log")).open("w") as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        print("START",mode,i,proc.pid,out,flush=True)
        return proc
    active=[]
    def interrupted(signum,frame): raise KeyboardInterrupt("Termination requested")
    signal.signal(signal.SIGTERM,interrupted)
    def stage(specs,key):
        jobs=[]
        for mode,out,i,extra in specs:
            proc=launch(mode,out,i,extra); active.append(proc)
            row={"worker":i,"pid":proc.pid,"path":str(out),"status":"RUNNING"}
            state[key].append(row); jobs.append((proc,row)); update()
        while any(row["status"]=="RUNNING" for _,row in jobs):
            for proc,row in jobs:
                if row["status"]=="RUNNING" and proc.poll() is not None:
                    row.update(status="EXITED",exit_code=proc.returncode)
                    print("END",row["path"],proc.returncode,flush=True); update()
            if any(row["status"]=="RUNNING" for _,row in jobs): time.sleep(2)
    try:
        update()
        trainargs=["--steps",str(a.steps),"--eval-interval",str(a.eval_interval),
                   "--max-rollbacks",str(a.max_rollbacks),"--trial-seed",str(a.trial_seed)]
        state["lr_sweep"]=[{"worker":i,"lr_start":lr,"lr_end":lr*a.lr_end_ratio} for i,lr in enumerate(rates)]
        stage([("train",root/f"trial-{i:02d}",i,trainargs+["--trial",str(i),
                "--lr-start",str(rates[i]),"--lr-end",str(rates[i]*a.lr_end_ratio)])
               for i in range(n)],"trials")
        eligible=[]
        for row in state["trials"]:
            path=Path(row["path"])
            if not (path/"report.json").is_file(): continue
            r=read(path/"report.json")
            row["report_status"]=r.get("status"); row["best"]=r.get("best")
            for k in ("lr_start","lr_end","last_update_lr","rollback_events","termination_reason","attempted_steps","optimizer_updates_attempted","retained_parent"):
                row[k]=r.get(k)
            if (row["exit_code"]==0 and r.get("status")=="COMPLETE" and r["parent_sha256"]==parent_sha
                and r.get("version")=="qcenn32-v6.2.2-warm-refine"
                and r.get("training_seed")==a.trial_seed and r.get("best") is not None):
                import hashlib
                candidate=path/"final"/"candidate.safetensors"
                if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest()!=r["candidate_sha256"]:
                    row["report_status"]="INVALID_CHECKPOINT"
                    continue
                eligible.append((not r["best"]["both_gates_pass"],r["best"]["score"],row["worker"],r,path/"final"))
        if eligible:
            _,_,i,r,winning=min(eligible,key=lambda x:x[:3])
            state["selection"]={"trial":i,"best":r["best"],"candidate_sha256":r["candidate_sha256"],
                "retained_parent":r["retained_parent"],"criterion":"validation gates then score; no test selection"}
        else:
            winning=parent_dir
            state["selection"]={"trial":None,"candidate_sha256":parent_sha,
                "retained_parent":True,"criterion":"all trials failed; parent fallback, no v621 improvement claim"}
        shutil.copytree(winning,root/"selected")
        state["selected_dir"]=str(root/"selected")
        update()
        common=["--winner",str(root/"selected")]
        # Independent paired test runs separately from the five MC tasks.
        stage([("final-test",root/"final-test",0,common),
               ("prepare",root/"benchmark-data",1 if n>1 else 0,
                ["--benchmark-seed",str(a.benchmark_seed)])] if n>1 else
              [("prepare",root/"benchmark-data",0,["--benchmark-seed",str(a.benchmark_seed)])],
              "benchmark_workers")
        if n==1: stage([("final-test",root/"final-test",0,common)],"benchmark_workers")
        q=root/"benchmark-data"/"questions.json"
        if not q.is_file(): raise RuntimeError("Benchmark dataset preparation failed")
        stage([("benchmark",root/f"benchmark-{i:02d}",i,common+
                ["--questions",str(q),"--worker",str(i),"--workers",str(n),"--max-context",str(a.max_context)])
               for i in range(n)],"benchmark_workers")
        payload=read(q)
        allrows=[]
        import hashlib
        qhash=hashlib.sha256(q.read_bytes()).hexdigest()
        for i in range(n):
            path=root/f"benchmark-{i:02d}"/"report.json"
            if not path.is_file(): continue
            r=read(path)
            if (r["worker"]!=i or r["question_manifest_sha256"]!=qhash or
                r["parent_sha256"]!=parent_sha or
                r["selected_sha256"]!=state["selection"]["candidate_sha256"]):
                raise RuntimeError("Worker provenance mismatch")
            allrows.extend(r["rows"])
        seen={(r["task"],str(r["id"])) for r in allrows}
        if len(seen)!=len(allrows): raise RuntimeError("Duplicate benchmark rows")
        expected={(task,str(x["id"])) for task in TASKS for x in payload["tasks"][task]["items"]}
        if not seen<=expected: raise RuntimeError("Unexpected benchmark rows")
        benchmarks={}
        for task in TASKS:
            d=payload["tasks"][task]
            rows=[r for r in allrows if r["task"]==task]
            ok=[r for r in rows if r["status"]=="COMPLETE" and set(r["models"])=={"native","v621","v622"}]
            s={"status":"COMPLETE" if len(ok)==50 else "UNAVAILABLE" if d["status"]!="READY" else "PARTIAL",
               "requested":50,"completed":len(ok),"manifest":d.get("manifest"),"error":d.get("error"),
               "rows":rows,"accuracy":{m:sum(r["models"][m]["correct"] for r in ok)/len(ok)
                                      for m in ("native","v621","v622")} if ok else {}}
            benchmarks[task]=s
        state["benchmarks"]=benchmarks
        state["benchmark_protocol"]="shuffled answer-letter likelihood, 50 sampled questions per task; no measured circuits"
        state["final_test"]=read(root/"final-test"/"report.json") if (root/"final-test"/"report.json").is_file() else {"status":"MISSING"}
        state["status"]="COMPLETE" if eligible and state["final_test"]["status"]=="COMPLETE" and all(x["status"]=="COMPLETE" for x in benchmarks.values()) else "PARTIAL"
        state["quality_gate_passed"]=state["final_test"].get("emulation_quality_gate_passed",False)
        state["measured_quality_gate_passed"]=False
        print("SELECTED",state["selection"]["trial"],state["selection"]["candidate_sha256"],flush=True)
        for t,s in benchmarks.items(): print(t,s["status"],s["completed"],s["accuracy"],flush=True)
    except BaseException as e:
        state["status"]="INTERRUPTED" if isinstance(e,KeyboardInterrupt) else "FAILED"; state["error"]=str(e)
        for proc in active:
            if proc.poll() is None: proc.terminate()
        for proc in active:
            if proc.poll() is None:
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        raise
    finally:
        state["wall_seconds"]=time.monotonic()-tick; update()
        print("STATUS",state["status"],root/"pipeline-report.json",flush=True)
    return 0 if state["status"]=="COMPLETE" else 2

if __name__=="__main__": sys.exit(main())
