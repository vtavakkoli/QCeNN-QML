#!/usr/bin/env python3
"""V6.5 bounded progressive conversion launcher. No native fallback."""
import argparse, fcntl, hashlib, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/run_qcenn_v650.py"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2)+"\n"); t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--root",default="results/qcenn-v650")
    p.add_argument("--teacher-checkpoint"); p.add_argument("--teacher-sha",default="5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f")
    p.add_argument("--prepared-from"); p.add_argument("--chat-file")
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=1000)
    p.add_argument("--qubits",type=int,nargs="+",default=[6,8]); p.add_argument("--replicates",type=int,default=4)
    p.add_argument("--examples",type=int,default=128); p.add_argument("--validation",type=int,default=32); p.add_argument("--context",type=int,default=16)
    p.add_argument("--max-length",type=int,default=256); p.add_argument("--targets-per-example",type=int,default=3); p.add_argument("--topk",type=int,default=4)
    p.add_argument("--stage-steps",type=int,default=16); p.add_argument("--final-steps",type=int,default=128); p.add_argument("--batch",type=int,default=32)
    p.add_argument("--lr",type=float,default=.003); p.add_argument("--distill-weight",type=float,default=.5)
    p.add_argument("--max-stage-delta",type=float,default=.15); p.add_argument("--max-teacher-delta",type=float,default=.3); p.add_argument("--strict-stages",action="store_true")
    p.add_argument("--eval-context",type=int,default=64); p.add_argument("--limit",type=int,default=50); p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--skip-teacher-eval",action="store_true"); p.add_argument("--max-benchmark-drop",type=float,default=.02)
    p.add_argument("--timeout",type=int,default=3600); p.add_argument("--total-timeout",type=int,default=10800); p.add_argument("--full-aer",action="store_true")
    a=p.parse_args()
    if not a.prepared_from and not a.teacher_checkpoint: p.error("Provide verified hybrid teacher checkpoint or prepared cache")
    if not 1<=a.gpus<=8 or not a.qubits or len(set(a.qubits))!=len(a.qubits) or any(not 3<=q<=10 for q in a.qubits) or min(a.replicates,a.cpus,a.timeout,a.total_timeout)<1: p.error("Invalid allocation")
    cpus=sorted(os.sched_getaffinity(0))[:a.cpus]
    if len(cpus)<a.gpus: p.error("CPU affinity")
    devices=json.loads(subprocess.check_output([sys.executable,"-c",'import torch,json; print(json.dumps([str(getattr(torch.cuda.get_device_properties(i),"uuid","")) for i in range(torch.cuda.device_count())]))'],text=True,timeout=60))
    if len(devices)<a.gpus: raise RuntimeError("Allocated GPUs unavailable")
    uuids=devices[:a.gpus]
    if any(not u.startswith("GPU-") for u in uuids):
        table=dict(tuple(v.strip() for v in l.split(",")) for l in subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True,timeout=15).splitlines())
        visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        uuids=[table.get(x,x) for x in (visible.split(",") if visible else list(table))[:a.gpus]]
    if len(set(uuids))!=a.gpus or any(not u.startswith("GPU-") for u in uuids): raise RuntimeError("GPU mapping")
    leases=[]
    for u in sorted(uuids):
        f=(Path("/tmp")/("qcenn-v633-"+u+".lock")).open("a"); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); leases.append(f)
    active=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True,timeout=15)
    if any(l.split(",")[0].strip() in uuids for l in active.splitlines()): raise RuntimeError("GPU occupied")
    root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=False)
    report={"status":"RUNNING","stages":{},"configuration":vars(a),"allocated_cpu_slots":len(cpus)}
    dump(root/"pipeline-report.json",report); running=[]; start=time.monotonic(); deadline=start+a.total_timeout
    def interrupt(sig,frame): raise KeyboardInterrupt("Signal "+str(sig))
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,interrupt)
    def spawn(name,args,slot):
        env=dict(os.environ,PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts"),TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        mask=cpus[slot*len(cpus)//a.gpus:(slot+1)*len(cpus)//a.gpus]
        env["CUDA_VISIBLE_DEVICES"]=uuids[slot] if name!="verify" else ""
        cmd=["taskset","-c",",".join(map(str,mask)),sys.executable,"-u",str(SCRIPT),*map(str,args),"--root",str(root),"--threads",str(min(8,len(mask)))]
        with (root/(name+".log")).open("w") as f: proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        row=(name,proc,min(deadline,time.monotonic()+a.timeout)); running.append(row)
        print("START",name,proc.pid,slot,flush=True); return row
    def stage(name,jobs,partial=False):
        tick=time.monotonic(); queue=list(jobs); slots={}; beat=tick; failed={}
        while queue or slots:
            now=time.monotonic()
            if now>=deadline: raise TimeoutError("Pipeline deadline")
            for i,(n,proc,stop) in list(slots.items()):
                rc=proc.poll()
                if rc is None:
                    if now<stop: continue
                    if not partial: raise TimeoutError(n)
                    # Preserve other completed diagnostics if a single
                    # evaluation exceeds its worker budget.
                    for sig in (signal.SIGTERM,signal.SIGKILL):
                        if proc.poll() is not None: break
                        try: os.killpg(proc.pid,sig)
                        except ProcessLookupError: pass
                        try: proc.wait(timeout=5)
                        except subprocess.TimeoutExpired: pass
                    if proc.poll() is None: raise TimeoutError("Unreaped "+n)
                    failed[n]="TIMEOUT"; del slots[i]
                    print("TIMEOUT",n,flush=True); continue
                print("EXIT",n,rc,flush=True); del slots[i]
                if rc:
                    failed[n]=rc
                    if not partial: raise RuntimeError(n+" failed; see log")
            for i in range(a.gpus):
                if i not in slots and queue:
                    n,args=queue.pop(0); slots[i]=spawn(n,args,i)
            if now>=beat: print("HEARTBEAT",name,"running",len(slots),"queued",len(queue),flush=True); beat=now+15
            if queue or slots: time.sleep(.5)
        report["stages"][name]=time.monotonic()-tick; dump(root/"pipeline-report.json",report); return failed
    try:
        if a.prepared_from:
            src=Path(a.prepared_from); meta=read(src/"cache.json")
            if sha(src/"cache.pt")!=meta["cache_sha256"] or meta["teacher_sha256"]!=a.teacher_sha or meta["context"]!=a.context or meta["max_memory"]<max(a.qubits): raise RuntimeError("Prepared cache mismatch")
            for n in ("cache.json","cache.pt"): shutil.copyfile(src/n,root/n)
            shutil.copytree(src/"tokenizer",root/"tokenizer"); report["stages"]["prepare"]=0.
        else:
            args=["prepare","--teacher-checkpoint",str(Path(a.teacher_checkpoint).resolve()),"--teacher-sha",a.teacher_sha,
                  "--examples",a.examples,"--validation",a.validation,"--context",a.context,"--max-memory",max(a.qubits),
                  "--max-length",a.max_length,"--targets-per-example",a.targets_per_example,"--topk",a.topk]
            if a.chat_file: args+=["--chat-file",str(Path(a.chat_file).resolve())]
            stage("prepare",[("prepare",args)])
        jobs=[]; names=[]
        for q in a.qubits:
            for i in range(a.replicates):
                n=f"q{q}-s{i}"; names.append(n)
                args=["train","--name",n,"--qubits",q,"--seed",650+i,"--stage-steps",a.stage_steps,"--final-steps",a.final_steps,"--batch",a.batch,
                      "--lr",a.lr,"--distill-weight",a.distill_weight,"--max-stage-delta",a.max_stage_delta,"--max-teacher-delta",a.max_teacher_delta]
                if a.strict_stages: args.append("--strict-stages")
                jobs.append((n,args))
        stage("training",jobs)
        rows=[dict(read(root/n/"report.json"),name=n) for n in names]
        meta=read(root/"cache.json")
        if any(r["status"]!="COMPLETE_CANDIDATE" or len(r["stages"])!=26 or r["stages"][-1]["teacher_bridge"] or r["cache_sha256"]!=meta["cache_sha256"] for r in rows): raise RuntimeError("Incomplete conversion")
        q=min(a.qubits,key=lambda q:sum(r["final_nll"] for r in rows if r["qubits"]==q)/a.replicates)
        best=min((r for r in rows if r["qubits"]==q),key=lambda r:r["final_nll"])
        dump(root/"selection.json",{**best,"selection_rule":"minimum mean final validation NLL by width, best validation seed","all_trials":rows})
        stage("export",[("export",["export","--device","cpu"])])
        v=["verify","--device","cpu"]
        if a.full_aer: v.append("--full-aer")
        failed=stage("evaluation",[("eval-"+t,["eval","--task",t,"--limit",a.limit,"--eval-context",a.eval_context,"--batch",a.batch]) for t in a.tasks]+[("verify",v)],partial=True)
        tasks={}
        for t in a.tasks:
            path=root/("eval-"+t)/"report.json"
            if path.exists() and "eval-"+t not in failed:
                r=read(path)
                if r["selection_sha256"]!=sha(root/"selection.json"): raise RuntimeError("Benchmark provenance")
                tasks[t]={k:v for k,v in r.items() if k!="rows"}
            else: tasks[t]={"status":"FAILED","exit_code":failed.get("eval-"+t)}
        paired={}
        if a.teacher_checkpoint and not a.skip_teacher_eval:
            jobs=[("teacher-"+t,["teacher-eval","--task",t,"--teacher-checkpoint",str(Path(a.teacher_checkpoint).resolve()),"--limit",a.limit,"--eval-context",a.eval_context]) for t in a.tasks if tasks[t].get("status")=="COMPLETE_DIAGNOSTIC"]
            failed.update(stage("teacher-comparison",jobs,partial=True))
            for t in a.tasks:
                path=root/("teacher-"+t)/"report.json"
                if path.exists() and "teacher-"+t not in failed:
                    r=read(path)
                    if r["teacher_checkpoint_sha256"]!=meta["teacher_sha256"] or r["student_report_sha256"]!=sha(root/("eval-"+t)/"report.json"): raise RuntimeError("Teacher comparison provenance")
                    paired[t]={k:v for k,v in r.items() if k!="rows"}
        benchmark_delta=(sum((r["student_accuracy"]-r["teacher_accuracy"])*r["n"] for r in paired.values())/sum(r["n"] for r in paired.values())) if paired else None
        benchmark_ok=len(paired)==len(a.tasks) and benchmark_delta>=-a.max_benchmark_drop
        c=read(root/"circuit-report.json") if (root/"circuit-report.json").exists() else {}
        quality=best["all_stage_gates"] and best["final_quality_gate"]
        circuit_ok=c.get("segment_agreement",False) and c.get("full_circuit",{}).get("agreement",False)
        # A trained architecture is not a capability-preserving conversion
        # unless all preregistered gates AND actual full-width sampling pass.
        status="QUALITY_PASS" if quality and circuit_ok and benchmark_ok and not failed else "PARTIAL" if failed or not circuit_ok or len(paired)!=len(a.tasks) else "QUALITY_FAILED"
        dump(root/"report.json",{"status":status,"selected":best["name"],"quantum_only_architecture":True,"teacher_required_for_inference":False,
          "quality_gate":quality,"full_circuit_gate":circuit_ok,"benchmark_gate":benchmark_ok,"matched_accuracy_delta":benchmark_delta,"teacher_comparison":paired,"capability_preserving_release":False,
          "release_blocker":"An untouched confirmatory test and broader capability evaluation are still required; report is a development diagnostic",
          "tasks":tasks,"circuit":c,"failed_workers":failed,"selection_sha256":sha(root/"selection.json")})
        report["status"]=status
    except BaseException as e:
        report.update(status="FAILED",error=str(e)); raise
    finally:
        for sig in (signal.SIGTERM,signal.SIGKILL):
            live=[p for _,p,_ in running if p.poll() is None]
            for p in live:
                try: os.killpg(p.pid,sig)
                except ProcessLookupError: pass
            until=time.monotonic()+5
            while any(p.poll() is None for p in live) and time.monotonic()<until: time.sleep(.1)
        report["unreaped_workers"]=[p.pid for _,p,_ in running if p.poll() is None]
        for f in leases: f.close()
        report["wall_seconds"]=time.monotonic()-start; dump(root/"pipeline-report.json",report)
        print("STATUS",report["status"],flush=True)
if __name__=="__main__": main()
