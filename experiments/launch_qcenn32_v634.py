#!/usr/bin/env python
"""Detached, process-sharded V6.3.4 study; independent CPU and GPU stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts"/"run_qcenn32_v634.py"
def read(p): return json.loads(Path(p).read_text())
def dump(p,r):
    p=Path(p); tmp=p.with_suffix(".tmp"); tmp.write_text(json.dumps(r,indent=2)+"\n"); tmp.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="results/qcenn32-v634-full")
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=320)
    p.add_argument("--parent",default="results/qcenn32-v633-full")
    p.add_argument("--steps",type=int,default=8192); p.add_argument("--batch",type=int,default=512)
    p.add_argument("--lr",type=float,default=.004)
    p.add_argument("--gpu-contexts",type=int,default=512); p.add_argument("--gpu-shots",type=int,default=4096)
    p.add_argument("--aer-contexts",type=int,default=64); p.add_argument("--aer-shots",type=int,default=512)
    p.add_argument("--aer-workers",type=int,default=32); p.add_argument("--gpu-eval-threads",type=int,default=4)
    p.add_argument("--joint-batch",type=int,default=4)
    p.add_argument("--aer-method",choices=("statevector","matrix_product_state"),default="statevector")
    p.add_argument("--aer-memory-mb",type=int,default=2048)
    p.add_argument("--replicates",type=int,choices=(1,2,3),default=2)
    a=p.parse_args()
    if a.gpus!=8 or min(a.steps,a.batch,a.gpu_contexts,a.gpu_shots,a.aer_contexts,a.aer_shots,a.aer_workers,a.gpu_eval_threads,a.joint_batch,a.aer_memory_mb)<1 or a.aer_contexts>a.gpu_contexts or a.lr<=0:
        p.error("This matched study requires eight allocated GPUs and positive budgets")
    # Inspect CUDA in a short-lived subprocess, not the orchestrator.
    # This avoids retaining a CUDA context on GPU 0 during CPU work.
    devices=json.loads(subprocess.check_output([sys.executable,"-c",
        'import torch,json; print(json.dumps([str(getattr(torch.cuda.get_device_properties(i),"uuid","")) for i in range(torch.cuda.device_count())]))'],text=True))
    if len(devices)<a.gpus: raise RuntimeError("Eight visible allocated GPUs required")
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)<a.cpus or a.cpus<a.gpus+a.aer_workers: raise RuntimeError("Insufficient allocated CPU affinity")
    cpus=cpus[:a.cpus]
    if a.gpu_eval_threads*a.gpus+a.aer_workers>a.cpus: raise RuntimeError("Evaluation CPU budget")
    # Check GPU UUIDs against active compute processes. Do not start a
    # second experiment on occupied GPUs; never terminate other processes.
    uuids=devices[:a.gpus]
    if any(not x.startswith("GPU-") for x in uuids):
        # Resolve logical visible IDs through nvidia-smi, respecting
        # CUDA_VISIBLE_DEVICES. Fail closed if unable to map.
        table=[tuple(x.strip() for x in line.split(",")) for line in subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True).splitlines()]
        lookup=dict(table); visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        ids=visible.split(",") if visible else [i for i,u in table]
        uuids=[lookup.get(x,x) for x in ids[:a.gpus]]
    if len(set(uuids))!=a.gpus or any(not x.startswith("GPU-") for x in uuids): raise RuntimeError("Cannot verify GPU allocation mapping")
    active=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True)
    occupied=[line for line in active.splitlines() if line.split(",")[0].strip() in uuids]
    if occupied: raise RuntimeError("Selected GPU already in use: "+str(occupied))
    # Advisory GPU lease across V6.3.4 invocations on this host. External
    # programs still require exclusive scheduler ownership.
    import fcntl
    leases=[]
    for u in sorted(uuids):
        path=Path("/tmp")/("qcenn-v633-"+u+".lock")
        lease=path.open("a")
        try: fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError("Another V6.3.4 job holds "+u)
        leases.append(lease)
    root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy(); env["PYTHONPATH"]=str(ROOT/"src")+":"+str(ROOT/"scripts")
    env["TOKENIZERS_PARALLELISM"]="false"
    report={"status":"RUNNING","configuration":vars(a),"gpu_uuids":uuids,"cpus":cpus,"stages":{},
            "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()}
    dump(root/"pipeline-report.json",report)
    running=[]; tick=time.perf_counter(); stage="prepare"; last_sample=0.; prev_cpu=None
    def launch(name,args,mask,device=None):
        log=root/(name+".log"); f=log.open("w")
        e=env.copy(); e["OMP_NUM_THREADS"]=str(len(mask)); e["MKL_NUM_THREADS"]=str(len(mask)); e["OPENBLAS_NUM_THREADS"]=str(len(mask))
        if device is not None: e["CUDA_VISIBLE_DEVICES"]=uuids[device]
        else: e["CUDA_VISIBLE_DEVICES"]=""
        cmd=["taskset","-c",",".join(map(str,mask)),sys.executable,"-u",str(SCRIPT),*map(str,args),"--threads",str(len(mask))]
        proc=subprocess.Popen(cmd,cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT); f.close()
        running.append((name,proc))
        print("START",name,proc.pid,"CPU",len(mask),"GPU",device,flush=True)
        return proc
    def monitor():
        nonlocal last_sample,prev_cpu
        now=time.monotonic()
        if now-last_sample<5: return
        last_sample=now
        try:
            active=idle=0
            wanted=set(cpus)
            for line in Path("/proc/stat").read_text().splitlines():
                p=line.split()
                if not p or not p[0].startswith("cpu") or not p[0][3:].isdigit() or int(p[0][3:]) not in wanted: continue
                v=list(map(int,p[1:9])); active+=sum(v); idle+=v[3]+v[4]
            busy=None
            if prev_cpu and active>prev_cpu[0]:
                busy=100*(1-(idle-prev_cpu[1])/(active-prev_cpu[0]))
            prev_cpu=(active,idle)
            smi=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,utilization.gpu,memory.used,power.draw",
                     "--format=csv,noheader,nounits"],text=True,timeout=10)
            g=[]
            for line in smi.splitlines():
                u,util,mem,power=[x.strip() for x in line.split(",")]
                if u in uuids: g.append({"uuid":u,"utilization_percent":util,"memory_mib":mem,"power_w":power})
            with (root/"resource-telemetry.jsonl").open("a") as f:
                f.write(json.dumps({"utc_epoch":time.time(),"stage":stage,"allocated_cpu_busy_percent":busy,"gpus":g})+"\n")
        except Exception as e:
            print("TELEMETRY WARNING",str(e),flush=True)
    def wait_all(jobs,ok=(0,)):
        pending=dict(jobs)
        while pending:
            monitor()
            for name,proc in list(pending.items()):
                code=proc.poll()
                if code is None: continue
                print("EXIT",name,code,flush=True)
                if code not in ok: raise RuntimeError("Worker failed: "+name+" "+str(code)+"; see "+str(root/(name+".log")))
                del pending[name]
            if pending: time.sleep(.5)
    try:
        start=time.perf_counter()
        parent=Path(a.parent).resolve()
        proc=launch("prepare",["reuse","--output-dir",root/"data","--parent",parent],cpus[:min(16,a.cpus)])
        wait_all([("prepare",proc)]); report["stages"]["prepare_seconds"]=time.perf_counter()-start; dump(root/"pipeline-report.json",report)
        # Equal train samples and optimizer budget, paired seeds and
        # learning rates for primary quantum/classical models. Controls
        # cover both memory widths. Dispatch dynamically as GPUs free.
        specs=[]
        for seed in range(a.replicates):
            for h in (6,8):
                for c in (2,4,8):
                    for kind,prefix in (("quantum","q"),("classical","c")):
                        specs.append((f"{prefix}{h}-ctx{c}-s{seed}",h,2,c,a.lr,kind,True,20261209+seed,True))
            # Matched ablations at width 8, context 8, paired seeds.
            specs.extend([(f"additive-s{seed}",8,2,8,a.lr,"quantum",True,20261209+seed,False),
                          (f"noent-s{seed}",8,2,8,a.lr,"quantum",False,20261209+seed,True)])
        masks=[cpus[i*a.cpus//8:(i+1)*a.cpus//8] for i in range(8)]
        stage="training"; pending=list(specs); slots={}; start=time.perf_counter()
        report["training_trials"]=[x[0] for x in specs]
        dump(root/"pipeline-report.json",report)
        while pending or slots:
            monitor()
            for i in range(8):
                if i in slots:
                    name,proc=slots[i]
                    code=proc.poll()
                    if code is None: continue
                    print("EXIT",name,code,flush=True)
                    if code: raise RuntimeError("Training worker failed: "+name+"; see "+str(root/(name+".log")))
                    del slots[i]
                if not pending: continue
                name,h,d,c,lr,kind,ent,seed,adaptive=pending.pop(0)
                args=["train","--data",root/"data","--output-dir",root/name,"--device","cuda:0","--memory",h,
                      "--rounds",d,"--context",c,"--kind",kind,"--lr",lr,"--steps",a.steps,"--batch",a.batch,
                      "--seed",seed]
                if not ent: args+=["--no-entangle"]
                if not adaptive: args+=["--additive-only"]
                slots[i]=(name,launch(name,args,masks[i],i))
            if slots: time.sleep(.5)
        report["stages"]["train_seconds"]=time.perf_counter()-start
        rows={name:read(root/name/"report.json") for name,*_ in specs}
        for name,r in rows.items():
            if r["status"]!="COMPLETE" or r["angles_sha256"]!=sha(root/name/"angles.npz"): raise RuntimeError("Trial artifact mismatch")
        def group(prefix,h,c):
            return [f"{prefix}{h}-ctx{c}-s{s}" for s in range(a.replicates)]
        def group_nll(names): return sum(rows[k]["best"]["nll"] for k in names)/len(names)
        def best(names): return min(names,key=lambda k:(rows[k]["best"]["nll"],k))
        # Select across contexts and widths using validation only.
        qgroup=min((group("q",h,c) for h in (6,8) for c in (2,4,8)),key=lambda n:(group_nll(n),n))
        winner=best(qgroup); h=rows[winner]["config"]["memory"]; c=rows[winner]["config"]["context"]
        # Primary comparison: identical width/context/seed budget.
        cgroup=group("c",h,c); classical=best(cgroup)
        cbest=min((group("c",h,c) for h in (6,8) for c in (2,4,8)),key=lambda n:(group_nll(n),n))
        if rows[classical]["parameters"]!=rows[winner]["parameters"]: raise RuntimeError("Classical parameter match failed")
        models={"quantum":str(root/winner),"classical":str(root/classical),
                "classical_best":str(root/best(cbest)),
                "context2":str(root/best(group("q",h,2))),
                "context4":str(root/best(group("q",h,4))),
                "context8":str(root/best(group("q",h,8))),
                "adaptive8":str(root/best(group("q",8,8))),
                "additive8":str(root/best([f"additive-s{s}" for s in range(a.replicates)])),
                "noent8":str(root/best([f"noent-s{s}" for s in range(a.replicates)]))}
        for i,k in enumerate(qgroup):
            if k!=winner: models[f"quantum_seed_{i}"]=str(root/k)
        for i,k in enumerate(cgroup):
            if k!=classical: models[f"classical_seed_{i}"]=str(root/k)
        hashes={name:rows[Path(path).name]["angles_sha256"] for name,path in models.items()}
        previous=read(parent/"selection.json")
        for name in ("quantum","classical","short_context"):
            path=Path(previous["models"][name]).resolve()
            if not path.is_dir(): raise RuntimeError("Parent model missing: "+str(path))
            digest=sha(path/"angles.npz")
            if digest!=previous["model_hashes"][name]: raise RuntimeError("Parent checkpoint changed")
            models["v633_"+name]=str(path); hashes["v633_"+name]=digest
        sel={"selected":winner,"models":models,"model_hashes":hashes,"quantum_group":qgroup,"classical_group":cgroup,
             "quantum_group_mean_validation_nll":group_nll(qgroup),"classical_group_mean_validation_nll":group_nll(cgroup),
             "trial_validation":{k:{"best":r["best"],"frozen_validation":r["frozen_validation"],
                                     "config":r["config"],"parameters":r["parameters"],"angles_sha256":r["angles_sha256"]} for k,r in rows.items()},
             "selection":"minimum mean primary validation NLL across seeds; matched classical width/context; report best classical and fixed ablations independently",
             "parent":str(parent),"parent_final_sha256":sha(parent/"final/report.json"),
             "test_scope":"reused V6.3.3 test windows, development comparison only"}
        dump(root/"selection.json",sel); report["selection"]=sel; dump(root/"pipeline-report.json",report)
        # Disjoint CPU affinity: eight GPU workers plus independently
        # running Aer MPS workers. No serial final teacher stage.
        gthreads=a.gpu_eval_threads; gcpus=cpus[:8*gthreads]; acpus=cpus[8*gthreads:]
        nw=min(a.aer_workers,a.aer_contexts,len(acpus))
        gm=[gcpus[i*gthreads:(i+1)*gthreads] for i in range(8)]
        am=[acpus[i*len(acpus)//nw:(i+1)*len(acpus)//nw] for i in range(nw)]
        stage="evaluation"; jobs=[]; groots=[]; aroots=[]; start=time.perf_counter()
        common=["--data",root/"data","--selection",root/"selection.json"]
        for i in range(8):
            name="gpu-eval-"+str(i); groots.append(root/name)
            args=["eval-shard",*common,"--output-dir",root/name,"--device","cuda:0","--worker",i,"--workers",8,
                  "--sample-contexts",a.gpu_contexts,"--shots",a.gpu_shots,"--joint-batch",a.joint_batch]
            jobs.append((name,launch(name,args,gm[i],i)))
        for i in range(nw):
            name="aer-eval-"+str(i); aroots.append(root/name)
            args=["aer-shard",*common,"--output-dir",root/name,"--device","cpu","--worker",i,"--workers",nw,
                  "--sample-contexts",a.aer_contexts,"--shots",a.aer_shots,"--aer-method",a.aer_method,"--aer-memory-mb",a.aer_memory_mb]
            jobs.append((name,launch(name,args,am[i])))
        report["evaluation_allocation"]={"gpu_workers":8,"gpu_cpu_threads":8*gthreads,
                                         "aer_workers":nw,"aer_cpu_threads":len(acpus)}
        dump(root/"pipeline-report.json",report)
        wait_all(jobs); report["stages"]["parallel_eval_seconds"]=time.perf_counter()-start
        args=["aggregate",*common,"--output-dir",root/"final","--gpu-roots",*groots,"--aer-roots",*aroots,
              "--gpu-contexts",a.gpu_contexts,"--gpu-shots",a.gpu_shots,"--aer-contexts",a.aer_contexts,"--aer-shots",a.aer_shots]
        stage="aggregate"; proc=launch("aggregate",args,cpus[:min(8,a.cpus)])
        wait_all([("aggregate",proc)],ok=(0,2))
        report["status"]=read(root/"final"/"report.json")["status"]
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e)
        # Only terminate this invocation's child Popen handles, never
        # global process names or unrelated jobs.
        for _,proc in running:
            if proc.poll() is None: proc.terminate()
        for _,proc in running:
            if proc.poll() is None:
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        raise
    finally:
        report["wall_seconds"]=time.perf_counter()-tick
        dump(root/"pipeline-report.json",report)
        print("STATUS",report["status"],flush=True)
    return 0 if report["status"]=="QUALITY_PASS" else 2
if __name__=="__main__": raise SystemExit(main())
