#!/usr/bin/env python3
"""Bounded instruction training and independent per-GPU FastEval workers."""
import argparse, fcntl, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/run_qcenn_instruct_v640.py"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2)+"\n"); t.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="results/qcenn-instruct-v640")
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=1000)
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--examples",type=int,default=1024); p.add_argument("--validation",type=int,default=64)
    p.add_argument("--steps",type=int,default=128); p.add_argument("--batch",type=int,default=4)
    p.add_argument("--max-length",type=int,default=256); p.add_argument("--limit",type=int,default=50)
    p.add_argument("--max-context",type=int,default=2048); p.add_argument("--replicates",type=int,default=2)
    p.add_argument("--qubits",type=int,nargs="+",default=[4,6]); p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--total-timeout",type=int,default=5400); p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--benchmark-seed",type=int,default=12345)
    a=p.parse_args()
    if not 1<=a.gpus<=8 or min(a.cpus,a.steps,a.batch,a.replicates,a.timeout,a.total_timeout,a.limit)<1 or len(set(a.qubits))!=len(a.qubits) or any(not 3<=q<=8 for q in a.qubits) or len(set(a.tasks))!=len(a.tasks): p.error("Invalid budget")
    cpus=sorted(os.sched_getaffinity(0))[:a.cpus]
    if len(cpus)<a.gpus: p.error("Insufficient CPU affinity")
    devices=json.loads(subprocess.check_output([sys.executable,"-c",'import torch,json; print(json.dumps([str(getattr(torch.cuda.get_device_properties(i),"uuid","")) for i in range(torch.cuda.device_count())]))'],text=True,timeout=60))
    if len(devices)<a.gpus: raise RuntimeError("Allocated GPUs not visible")
    uuids=devices[:a.gpus]
    if any(not x.startswith("GPU-") for x in uuids):
        table=dict(tuple(v.strip() for v in l.split(",")) for l in subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True,timeout=15).splitlines())
        visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        uuids=[table.get(x,x) for x in (visible.split(",") if visible else list(table))[:a.gpus]]
    if len(set(uuids))!=a.gpus or any(not x.startswith("GPU-") for x in uuids): raise RuntimeError("GPU mapping")
    leases=[]
    for u in sorted(uuids):
        f=(Path("/tmp")/("qcenn-v633-"+u+".lock")).open("a"); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); leases.append(f)
    active=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True,timeout=15)
    if any(l.split(",")[0].strip() in uuids for l in active.splitlines()): raise RuntimeError("GPU occupied")
    root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=False)
    report={"status":"RUNNING","configuration":vars(a),"allocated_cpu_slots":len(cpus),"stages":{},
            "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()}
    dump(root/"pipeline-report.json",report)
    running=[]; start=time.monotonic(); deadline=start+a.total_timeout
    def interrupt(sig,frame): raise KeyboardInterrupt("Signal "+str(sig))
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,interrupt)
    def spawn(name,args,slot):
        env=dict(os.environ,PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts"),TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        mask=cpus[slot*len(cpus)//a.gpus:(slot+1)*len(cpus)//a.gpus]
        env["CUDA_VISIBLE_DEVICES"]=uuids[slot]
        cmd=["taskset","-c",",".join(map(str,mask)),sys.executable,"-u",str(SCRIPT),*map(str,args),"--root",str(root),"--threads",str(min(4,len(mask)))]
        with (root/(name+".log")).open("w") as f: proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        row=(name,proc,min(deadline,time.monotonic()+a.timeout)); running.append(row)
        print("START",name,proc.pid,slot,flush=True); return row
    def stage(name,jobs):
        tick=time.monotonic(); queue=list(jobs); slots={}; beat=tick
        while queue or slots:
            now=time.monotonic()
            if now>=deadline: raise TimeoutError("Pipeline deadline")
            for i,r in list(slots.items()):
                n,proc,stop=r; rc=proc.poll()
                if rc is None:
                    if now>=stop: raise TimeoutError(n)
                    continue
                print("EXIT",n,rc,flush=True); del slots[i]
                if rc: raise RuntimeError(n+" failed; see log")
            for i in range(a.gpus):
                if i not in slots and queue:
                    n,args=queue.pop(0); slots[i]=spawn(n,args,i)
            if now>=beat: print("HEARTBEAT",name,"running",len(slots),"queued",len(queue),flush=True); beat=now+15
            if queue or slots: time.sleep(.5)
        report["stages"][name]=time.monotonic()-tick; dump(root/"pipeline-report.json",report)
    try:
        stage("prepare",[("prepare",["prepare","--model",a.model,"--examples",a.examples,"--validation",a.validation,"--max-length",a.max_length])])
        specs=[]; jobs=[]
        for q in a.qubits:
            for seed in range(a.replicates):
                for kind in ("quantum","classical"):
                    n=f"{kind}-{q}-s{seed}"; specs.append((q,kind,n))
                    jobs.append((n,["train","--name",n,"--qubits",q,"--kind",kind,"--seed",640+seed,"--steps",a.steps,"--batch",a.batch]))
        stage("training",jobs)
        rows=[dict(read(root/n/"report.json"),name=n) for q,k,n in specs]
        if any(r["status"]!="COMPLETE" or r["data_sha256"]!=sha(root/"data.json") for r in rows): raise RuntimeError("Training provenance")
        q=min(a.qubits,key=lambda q:sum(r["best_nll"] for r in rows if r["qubits"]==q and r["kind"]=="quantum")/a.replicates)
        chosen={k:min((r for r in rows if r["qubits"]==q and r["kind"]==k),key=lambda r:r["best_nll"]) for k in ("quantum","classical")}
        if chosen["quantum"]["trainable_parameters"]!=chosen["classical"]["trainable_parameters"]: raise RuntimeError("Parameter match")
        dump(root/"selection.json",{"data_sha256":sha(root/"data.json"),"selection_rule":"minimum quantum group-mean validation NLL; matched width; best validation seed for each kind","trials":rows,**chosen})
        stage("evaluation",[("eval-"+t,["eval","--task",t,"--limit",a.limit,"--benchmark-seed",a.benchmark_seed,"--max-context",a.max_context,"--batch",4]) for t in a.tasks]+[("aer",["verify"])])
        tasks={}
        for t in a.tasks:
            r=read(root/("eval-"+t)/"report.json")
            if r["status"]!="COMPLETE" or r["selection_sha256"]!=sha(root/"selection.json"): raise RuntimeError("Benchmark provenance")
            tasks[t]=r["summary"]
        dump(root/"report.json",{"status":"COMPLETE_DIAGNOSTIC","selection":read(root/"selection.json"),"tasks":tasks,"aer":read(root/"aer.json"),"instruction_evaluation":read(root/"instruction-eval.json"),
             "protocol":"Frozen instruction LM; mean token answer-text continuation likelihood, secondary letter likelihood; skipped prompts count as wrong; not official leaderboard. Benchmarks not used for adapter training; pretrained-model contamination unknown. Exact statevector adapter inference, not physical QPU."})
        report["status"]="COMPLETE"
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
