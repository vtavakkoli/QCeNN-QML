#!/usr/bin/env python3
"""Independent per-GPU evaluation replicas; one combined report and Hub upload."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from evaluate_qwen35_reference import (
    DEFAULT, PROMPTS, GEN_TASKS, REFERENCE_SHA, REFERENCE_REV,
    sha256, package, upload, save,
)


def plan(tasks, ngpu, prompt_count, wiki=True):
    """Deterministic longest-estimated-job-first packing; costs are heuristics."""
    jobs=[(8 if t in GEN_TASKS else 3,"task",t) for t in tasks]
    jobs += [(2,"prompt",i) for i in range(prompt_count)]
    if wiki:
        jobs.append((2,"wiki",None))
    bins=[{"tasks":[],"prompts":[],"wiki":False,"estimated_cost":0} for _ in range(ngpu)]
    for cost,kind,key in sorted(jobs,key=lambda x:-x[0]):
        b=min(bins,key=lambda x:x["estimated_cost"])
        b["estimated_cost"]+=cost
        if kind=="task": b["tasks"].append(key)
        elif kind=="prompt": b["prompts"].append(key)
        else: b["wiki"]=True
    return [b for b in bins if b["estimated_cost"]]


def merge_reports(rows, tasks, prompt_count, checkpoint_sha, revision):
    """No silent loss, duplicate tasks or mismatched checkpoints/source."""
    if not rows:
        raise RuntimeError("No readable worker reports")
    first=rows[0]
    out={k:v for k,v in first.items() if k not in ("tasks","prompts","wiki","status","configuration","error")}
    out.update(tasks={},prompts=[],status="RUNNING")
    fatal=False
    for report in rows:
        for key in ("model","revision","checkpoint_sha256","source_commit","source_sha256"):
            if report.get(key)!=first.get(key):
                raise RuntimeError("Worker provenance mismatch: "+key)
        if report.get("checkpoint_sha256")!=checkpoint_sha or report.get("revision")!=revision:
            raise RuntimeError("Wrong reference checkpoint or model revision")
        fatal |= report.get("status") not in ("COMPLETE","PARTIAL")
        for task,section in report["tasks"].items():
            if task not in tasks or task in out["tasks"]:
                raise RuntimeError("Unexpected/duplicate task "+task)
            out["tasks"][task]=section
        out["prompts"].extend(report.get("prompts",[]))
        if "wiki" in report:
            if "wiki" in out: raise RuntimeError("Duplicate WikiText results")
            out["wiki"]=report["wiki"]
    indices=[p["index"] for p in out["prompts"]]
    if len(set(indices))!=len(indices) or any(i<0 or i>=prompt_count for i in indices):
        raise RuntimeError("Duplicate/unexpected prompt")
    missing=[t for t in tasks if t not in out["tasks"]]
    for t in missing:
        out["tasks"][t]={"status":"FAILED","error":"No worker result","rows":[]}
    out["tasks"]={t:out["tasks"][t] for t in tasks}
    out["prompts"].sort(key=lambda p:p["index"])
    fatal |= bool(missing) or len(indices)!=prompt_count or "wiki" not in out
    out["status"]="FAILED" if fatal else "COMPLETE" if all(t["status"]=="COMPLETE" for t in out["tasks"].values()) else "PARTIAL"
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",required=True,help="Comma-separated allocated GPU IDs; no auto-selection")
    p.add_argument("--run-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--checkpoint-sha",default=REFERENCE_SHA)
    p.add_argument("--threads-per-gpu",type=int,default=8)
    p.add_argument("--seed",type=int,default=12345)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--tasks",default=",".join(DEFAULT))
    p.add_argument("--max-context",type=int,default=4096)
    p.add_argument("--generate",type=int,default=512)
    p.add_argument("--thinking-limit",type=int,default=5)
    p.add_argument("--thinking-tokens",type=int,default=256)
    p.add_argument("--wiki-windows",type=int,default=64)
    p.add_argument("--gpqa-csv")
    p.add_argument("--ifeval-root")
    p.add_argument("--upload",action="store_true")
    p.add_argument("--hf-repo")
    p.add_argument("--public",action="store_true")
    a=p.parse_args()
    gpus=[g.strip() for g in a.gpus.split(",")]
    if not all(gpus) or len(set(gpus))!=len(gpus):
        p.error("Specify distinct allocated GPU IDs")
    inherited=os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None and not set(gpus)<=set(x.strip() for x in inherited.split(",")):
        p.error("Requested GPUs must be a subset of inherited CUDA_VISIBLE_DEVICES; use allocated physical IDs/UUIDs")
    tasks=a.tasks.split(",")
    if not tasks or len(set(tasks))!=len(tasks) or any(t not in DEFAULT for t in tasks):
        p.error("Unknown/duplicate tasks")
    if min(a.threads_per_gpu,a.limit,a.max_context,a.generate,a.thinking_tokens,a.wiki_windows)<1 or a.thinking_limit<0:
        p.error("Invalid budgets")
    run=Path(a.run_dir).resolve()
    checkpoint=run/"training"/"trained.pt"
    prior=json.loads((run/"evaluation"/"report.json").read_text())
    if sha256(checkpoint)!=a.checkpoint_sha or prior.get("hybrid_checkpoint_sha256")!=a.checkpoint_sha or prior.get("revision")!=REFERENCE_REV:
        raise RuntimeError("Reference checkpoint mismatch")
    root=Path(a.output_dir).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):
        p.error("Output directory must be empty")
    bins=plan(tasks,len(gpus),len(PROMPTS))
    workers=[]
    start=time.monotonic()
    state={"status":"RUNNING","workers":[]}
    def update():
        tmp=root/"parallel-status.tmp"
        tmp.write_text(json.dumps(state,indent=2)+"\n")
        tmp.replace(root/"parallel-status.json")
    update()
    try:
        for idx,(gpu,b) in enumerate(zip(gpus,bins)):
            target=root/f"worker-{idx:02d}"
            command=[sys.executable,"-u",str(ROOT/"scripts"/"evaluate_qwen35_reference.py"),
                "--worker-only","--run-dir",str(run),"--output-dir",str(target),
                "--checkpoint-sha",a.checkpoint_sha,"--device","cuda","--threads",str(a.threads_per_gpu),
                "--tasks",",".join(b["tasks"]),"--prompt-indices",",".join(map(str,b["prompts"]))]
            for k in ("seed","limit","max_context","generate","thinking_limit","thinking_tokens","wiki_windows"):
                command+=["--"+k.replace("_","-"),str(getattr(a,k))]
            if not b["wiki"]: command.append("--skip-wiki")
            for k in ("gpqa_csv","ifeval_root"):
                if getattr(a,k): command+=["--"+k.replace("_","-"),str(Path(getattr(a,k)).resolve())]
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS=str(a.threads_per_gpu),
                MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
                QCENN_THREADS=str(a.threads_per_gpu),PYTHONUNBUFFERED="1",
                PYTHONPATH=str(ROOT/"src")+os.pathsep+env.get("PYTHONPATH",""))
            with (root/f"worker-{idx:02d}.log").open("w") as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            row={"gpu":gpu,"pid":proc.pid,"directory":target.name,**b,"status":"RUNNING"}
            workers.append((proc,target,row))
            state["workers"].append(row)
            update()
            print("START",gpu,proc.pid,b,flush=True)
        while any(row["status"]=="RUNNING" for _,_,row in workers):
            for proc,target,row in workers:
                if row["status"]!="RUNNING": continue
                rc=proc.poll()
                if rc is None: continue
                row.update(exit_code=rc,status="COMPLETE" if rc==0 else "PARTIAL" if rc==2 else "FAILED")
                print("END",row["gpu"],row["status"],flush=True)
                update()
            if any(row["status"]=="RUNNING" for _,_,row in workers):
                time.sleep(2)
        reports=[]
        for _,target,row in workers:
            path=target/"report.json"
            if path.exists():
                reports.append(json.loads(path.read_text()))
        combined=merge_reports(reports,tasks,len(PROMPTS),a.checkpoint_sha,REFERENCE_REV)
        if any(row["status"]=="FAILED" for _,_,row in workers):
            combined["status"]="FAILED"
        combined["configuration"]={k:v for k,v in vars(a).items() if k not in ("run_dir","output_dir","gpqa_csv","ifeval_root")}
        combined["parallel_execution"]={"workers":state["workers"],"wall_seconds":time.monotonic()-start,
            "launcher_sha256":sha256(Path(__file__))}
        save(root,combined)
        if sha256(checkpoint)!=a.checkpoint_sha:
            raise RuntimeError("Original checkpoint changed")
        bundle=package(root,run,checkpoint,combined)
        # One parent upload, not one upload per GPU. Only aggregate benchmark
        # metrics and allowed item-level results are included by package().
        upload_failed=False
        if a.upload:
            try:
                result=upload(bundle,a.hf_repo,a.public)
                (root/"hf-upload.json").write_text(json.dumps(result,indent=2)+"\n")
                print("HF_UPLOAD",result,flush=True)
            except Exception as exc:
                upload_failed=True
                (root/"hf-upload.json").write_text(json.dumps({"status":"FAILED","error":str(exc)},indent=2)+"\n")
                print("HF_UPLOAD_FAILED",str(exc),flush=True)
        state["status"]=combined["status"]
        if upload_failed: state["upload_status"]="FAILED"
        return 3 if upload_failed else 0 if combined["status"]=="COMPLETE" else 2 if combined["status"]=="PARTIAL" else 1
    except BaseException as exc:
        # Only terminate this launcher’s direct child processes.
        for proc,_,row in workers:
            if proc.poll() is None: proc.terminate()
        for proc,_,row in workers:
            if proc.poll() is None:
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            if row["status"]=="RUNNING": row.update(status="INTERRUPTED",exit_code=proc.returncode)
        state["status"]="INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED"
        state["error"]=str(exc)
        print("ERROR",str(exc),flush=True)
        return 1
    finally:
        state["wall_seconds"]=time.monotonic()-start
        update()
        with zipfile.ZipFile(root/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in ("report.json","summary.json","REPORT.md","hf-upload.json","parallel-status.json"):
                if (root/name).is_file(): z.write(root/name,name)
            for _,target,row in workers:
                path=target/"report.json"
                if path.is_file(): z.write(path,str(path.relative_to(root)))
        print("STATUS",state["status"],"OUTPUT",root,flush=True)


if __name__=="__main__":
    sys.exit(main())
