#!/usr/bin/env python
"""Detached, process-sharded V6.3.9 study; independent CPU and GPU stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib
import signal

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts"/"run_qcenn32_v639.py"
def read(p): return json.loads(Path(p).read_text())
def dump(p,r):
    p=Path(p); tmp=p.with_suffix(".tmp"); tmp.write_text(json.dumps(r,indent=2)+"\n"); tmp.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="results/qcenn32-v639-full")
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=1000,help="Requested CPU budget, capped to allocated affinity")
    p.add_argument("--steps",type=int,default=512); p.add_argument("--batch",type=int,default=128)
    p.add_argument("--max-encoding-steps",type=int,default=524288,help="Cap context length times optimizer steps per trial; 0 disables")
    p.add_argument("--lr",type=float,default=.001); p.add_argument("--replicates",type=int,choices=(1,2,3),default=2)
    p.add_argument("--contexts",type=int,nargs="+",default=[8,32])
    p.add_argument("--train-examples",type=int,default=16384); p.add_argument("--val-examples",type=int,default=512); p.add_argument("--test-examples",type=int,default=1024)
    p.add_argument("--targets",type=int,default=16)
    p.add_argument("--probe-contexts",type=int,default=32); p.add_argument("--generation-contexts",type=int,default=16); p.add_argument("--generate-bytes",type=int,default=512)
    p.add_argument("--aer-contexts",type=int,default=320); p.add_argument("--aer-workers",type=int,default=1000)
    p.add_argument("--aer-prefix",type=int,default=32); p.add_argument("--aer-bytes",type=int,default=4); p.add_argument("--aer-shots",type=int,default=16384)
    p.add_argument("--gpu-eval-threads",type=int,default=4)
    p.add_argument("--tree-depth",type=int,choices=(2,3,4),default=3)
    p.add_argument("--prior-examples",type=int,default=524288)
    p.add_argument("--residual-reg",type=float,default=.02)
    p.add_argument("--patience",type=int,default=2)
    p.add_argument("--aer-threads",type=int,default=4)
    p.add_argument("--prepare-timeout",type=int,default=900)
    p.add_argument("--train-timeout",type=int,default=3600)
    p.add_argument("--eval-timeout",type=int,default=3600)
    p.add_argument("--aer-timeout",type=int,default=600)
    p.add_argument("--total-timeout",type=int,default=14400)
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--data-context",type=int,default=4096)
    a=p.parse_args()
    if not 1<=a.gpus<=8 or min(a.cpus,a.aer_threads,a.prepare_timeout,a.train_timeout,a.eval_timeout,a.aer_timeout,a.total_timeout,a.steps,a.batch,a.train_examples,a.val_examples,a.test_examples,a.targets,a.probe_contexts,a.generation_contexts,a.generate_bytes,a.aer_contexts,a.aer_workers,a.aer_prefix,a.aer_bytes,a.aer_shots,a.gpu_eval_threads)<1 or a.lr<=0 or a.max_encoding_steps<0 or a.targets<2 or a.targets%2 or min(a.contexts)<3 or max(a.contexts)>4096 or len(set(a.contexts))!=len(a.contexts) or a.test_examples<8 or not max(a.contexts)<=a.data_context<=4096:
        p.error("1..8 allocated GPUs and valid positive budgets required")
    # Inspect CUDA in a short-lived subprocess, not the orchestrator.
    # This avoids retaining a CUDA context on GPU 0 during CPU work.
    devices=json.loads(subprocess.check_output([sys.executable,"-c",
        'import torch,json; print(json.dumps([str(getattr(torch.cuda.get_device_properties(i),"uuid","")) for i in range(torch.cuda.device_count())]))'],text=True,timeout=60))
    if len(devices)<a.gpus: raise RuntimeError("Requested allocated GPUs not visible")
    cpus=sorted(os.sched_getaffinity(0))
    requested_cpus=a.cpus; a.cpus=min(a.cpus,len(cpus)); cpus=cpus[:a.cpus]
    if a.cpus<max(a.gpu_eval_threads*a.gpus,a.aer_threads): raise RuntimeError("Insufficient allocated CPU affinity")
    print("CPU_BUDGET requested",requested_cpus,"allocated",a.cpus,"Aer threads",a.aer_threads,flush=True)
    # Check GPU UUIDs against active compute processes. Do not start a
    # second experiment on occupied GPUs; never terminate other processes.
    uuids=devices[:a.gpus]
    if any(not x.startswith("GPU-") for x in uuids):
        # Resolve logical visible IDs through nvidia-smi, respecting
        # CUDA_VISIBLE_DEVICES. Fail closed if unable to map.
        table=[tuple(x.strip() for x in line.split(",")) for line in subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True,timeout=15).splitlines()]
        lookup=dict(table); visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        ids=visible.split(",") if visible else [i for i,u in table]
        uuids=[lookup.get(x,x) for x in ids[:a.gpus]]
    if len(set(uuids))!=a.gpus or any(not x.startswith("GPU-") for x in uuids): raise RuntimeError("Cannot verify GPU allocation mapping")
    active=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True,timeout=15)
    occupied=[line for line in active.splitlines() if line.split(",")[0].strip() in uuids]
    if occupied: raise RuntimeError("Selected GPU already in use: "+str(occupied))
    # Advisory GPU lease across V6.3.9 invocations on this host. External
    # programs still require exclusive scheduler ownership.
    import fcntl
    leases=[]
    for u in sorted(uuids):
        path=Path("/tmp")/("qcenn-v633-"+u+".lock")
        lease=path.open("a")
        try: fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError("Another V6.3.9 job holds "+u)
        leases.append(lease)
    root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy(); env["PYTHONPATH"]=str(ROOT/"src")+":"+str(ROOT/"scripts")
    env["TOKENIZERS_PARALLELISM"]="false"
    report={"status":"RUNNING","requested_cpus":requested_cpus,"configuration":vars(a),"gpu_uuids":uuids,"cpus":cpus,"stages":{},
            "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()}
    dump(root/"pipeline-report.json",report)
    running=[]; tick=time.perf_counter(); stage="prepare"; last_sample=0.; prev_cpu=None
    deadlines={}; global_deadline=time.monotonic()+a.total_timeout
    def interrupted(sig,frame): raise KeyboardInterrupt("Signal "+str(sig))
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,interrupted)
    def release_gpu_leases():
        for lease in leases: lease.close()
        leases.clear()
    def check_deadlines():
        now=time.monotonic()
        if now>=global_deadline: raise TimeoutError("Global pipeline deadline")
        for name,proc in running:
            if proc.poll() is None and now>=deadlines[proc.pid]: raise TimeoutError("Worker deadline: "+name)
    def terminate_owned():
        for sig,grace in ((signal.SIGTERM,5),(signal.SIGKILL,5)):
            active=[p for _,p in running if p.poll() is None]
            for proc in active:
                try: os.killpg(proc.pid,sig)
                except ProcessLookupError: pass
            until=time.monotonic()+grace
            while any(p.poll() is None for p in active) and time.monotonic()<until: time.sleep(.1)
        return [p.pid for _,p in running if p.poll() is None]
    def launch(name,args,mask,device=None):
        log=root/(name+".log"); f=log.open("w")
        e=env.copy(); e["OMP_NUM_THREADS"]=str(len(mask)); e["MKL_NUM_THREADS"]=str(len(mask)); e["OPENBLAS_NUM_THREADS"]=str(len(mask))
        if device is not None: e["CUDA_VISIBLE_DEVICES"]=uuids[device]
        else: e["CUDA_VISIBLE_DEVICES"]=""
        cmd=["taskset","-c",",".join(map(str,mask)),sys.executable,"-u",str(SCRIPT),*map(str,args),"--threads",str(len(mask))]
        try:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        finally: f.close()
        running.append((name,proc))
        limit={"prepare":a.prepare_timeout,"train":a.train_timeout,"aer-shard":a.aer_timeout}.get(args[0],a.eval_timeout)
        deadlines[proc.pid]=min(global_deadline,time.monotonic()+limit)
        print("START",name,proc.pid,"CPU",len(mask),"GPU",device,flush=True)
        return proc
    def monitor():
        nonlocal last_sample,prev_cpu
        check_deadlines()
        now=time.monotonic()
        if now-last_sample<30: return
        last_sample=now
        live=[name for name,proc in running if proc.poll() is None]
        print("HEARTBEAT",stage,"active",len(live),"remaining_seconds",int(global_deadline-now),flush=True)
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
        args=["prepare","--output-dir",root/"data","--context",a.data_context,
                    "--targets",a.targets,"--train-examples",a.train_examples,"--val-examples",a.val_examples,"--test-examples",a.test_examples,"--prior-examples",a.prior_examples]
        if a.synthetic: args+=["--synthetic"]
        proc=launch("prepare",args,cpus[:min(16,a.cpus)])
        wait_all([("prepare",proc)]); report["stages"]["prepare_seconds"]=time.perf_counter()-start; dump(root/"pipeline-report.json",report)
        specs=[]
        for seed in range(a.replicates):
            for c in a.contexts:
                for kind,prefix in (("quantum","q"),("classical","c")):
                    specs.append((f"{prefix}8-ctx{c}-s{seed}",8,a.tree_depth,c,a.lr,kind,True,20261209+seed,True))
            specs.append((f"noent-ctx{max(a.contexts)}-s{seed}",8,a.tree_depth,max(a.contexts),a.lr,"quantum",False,20261209+seed,True))
        masks=[cpus[i*a.cpus//a.gpus:(i+1)*a.cpus//a.gpus] for i in range(a.gpus)]
        stage="training"; pending=list(specs); slots={}; start=time.perf_counter()
        report["training_trials"]=[x[0] for x in specs]
        dump(root/"pipeline-report.json",report)
        while pending or slots:
            monitor()
            for i in range(a.gpus):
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
                      "--tree-depth",d,"--context",c,"--kind",kind,"--lr",lr,"--steps",a.steps,"--batch",a.batch,
                      "--seed",seed,"--residual-reg",a.residual_reg,"--patience",a.patience]
                if not ent: args+=["--no-entangle"]
                if c>=1024: args+=["--batch",min(a.batch,32)]
                if a.max_encoding_steps: args+=["--steps",min(a.steps,max(1,a.max_encoding_steps//c))]
                slots[i]=(name,launch(name,args,masks[i],i))
            if slots: time.sleep(.5)
        report["stages"]["train_seconds"]=time.perf_counter()-start
        proc=launch("select",["select","--data",root/"data","--output-dir",root/"selection","--trials",*[root/s[0] for s in specs]],cpus[:min(8,a.cpus)])
        wait_all([("select",proc)]); report["selection"]=read(root/"selection"/"selection.json")
        dump(root/"pipeline-report.json",report)
        gthreads=a.gpu_eval_threads; gcpus=cpus[:a.gpus*gthreads]
        nw=min(a.aer_workers,a.aer_contexts,len(cpus)//a.aer_threads,a.test_examples)
        gm=[gcpus[i*gthreads:(i+1)*gthreads] for i in range(a.gpus)]
        am=[cpus[i*a.aer_threads:(i+1)*a.aer_threads] for i in range(nw)]
        stage="gpu_evaluation"; jobs=[]; groots=[]; aroots=[]; start=time.perf_counter()
        common=["--data",root/"data","--selection",root/"selection"/"selection.json"]
        for i in range(a.gpus):
            name="gpu-eval-"+str(i); groots.append(root/name)
            args=["eval-shard",*common,"--output-dir",root/name,"--device","cuda:0","--worker",i,"--workers",a.gpus,
                  "--probe-contexts",a.probe_contexts,"--generation-contexts",a.generation_contexts,"--generate-bytes",a.generate_bytes]
            jobs.append((name,launch(name,args,gm[i],i)))
        wait_all(jobs); report["stages"]["gpu_eval_seconds"]=time.perf_counter()-start
        release_gpu_leases(); print("GPU_LEASES_RELEASED",flush=True)
        dump(root/"pipeline-report.json",report)
        stage="aer_evaluation"; jobs=[]; start=time.perf_counter()
        print("AER_POOL",nw,"workers",nw*a.aer_threads,"CPU slots",flush=True)
        for i in range(nw):
            check_deadlines()
            name="aer-eval-"+str(i); aroots.append(root/name)
            args=["aer-shard",*common,"--output-dir",root/name,"--device","cpu","--worker",i,"--workers",nw,
                  "--aer-contexts",a.aer_contexts,"--aer-prefix",a.aer_prefix,"--aer-bytes",a.aer_bytes,"--shots",a.aer_shots]
            jobs.append((name,launch(name,args,am[i])))
        report["evaluation_allocation"]={"gpu_workers":a.gpus,"gpu_cpu_threads":a.gpus*gthreads,"aer_workers":nw,"aer_cpu_threads":nw*a.aer_threads}
        dump(root/"pipeline-report.json",report)
        wait_all(jobs); report["stages"]["aer_eval_seconds"]=time.perf_counter()-start
        args=["aggregate",*common,"--output-dir",root/"final","--gpu-roots",*groots,"--aer-roots",*aroots,
              "--probe-contexts",a.probe_contexts,"--generation-contexts",a.generation_contexts,"--generate-bytes",a.generate_bytes,"--aer-contexts",a.aer_contexts,"--aer-shots",a.aer_shots,"--aer-bytes",a.aer_bytes]
        stage="aggregate"; proc=launch("aggregate",args,cpus[:min(8,a.cpus)])
        wait_all([("aggregate",proc)],ok=(0,2))
        report["status"]=read(root/"final"/"report.json")["status"]
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e)
        report["unreaped_workers"]=terminate_owned()
        raise
    finally:
        if not any(proc.poll() is None for _,proc in running): release_gpu_leases()
        report["wall_seconds"]=time.perf_counter()-tick
        dump(root/"pipeline-report.json",report)
        print("STATUS",report["status"],flush=True)
    return 0 if report["status"] in ("QUALITY_PASS","SMOKE_COMPLETE") else 2
if __name__=="__main__": raise SystemExit(main())
