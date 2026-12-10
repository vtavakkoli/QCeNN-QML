#!/usr/bin/env python3
"""Bounded instruction training and independent per-GPU FastEval workers."""
import argparse, fcntl, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/run_qcenn_instruct_v640.py"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2)+"\n"); t.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reuse_prepared(source,root,a):
    source=Path(source).resolve(); root=Path(root).resolve()
    if source==root: raise ValueError("Recovery requires a fresh destination")
    manifest=source/"data.json"; digest=sha(manifest); meta=read(manifest)
    if meta["version"]!="qcenn-instruct-v6.4.0" or meta["model"]!=a.model or meta["dataset"]!="HuggingFaceH4/ultrachat_200k" or meta["max_length"]!=a.max_length:
        raise RuntimeError("Prepared dataset configuration mismatch")
    for key in ("model_revision","dataset_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}",meta[key]): raise RuntimeError("Unpinned "+key)
    seen=set()
    for split,count in (("train_sft",a.examples),("test_sft",a.validation)):
        filename=split+".json"; path=source/filename
        if sha(path)!=meta[split+"_sha256"]: raise RuntimeError("Prepared file hash mismatch: "+filename)
        rows=read(path)
        if not isinstance(rows,list) or len(rows)!=count: raise RuntimeError("Prepared row count: "+split)
        for row in rows:
            ids=row["ids"]; start=row["start"]; key=row["prompt_sha256"]
            if not isinstance(ids,list) or not all(type(v) is int and v>=0 for v in ids) or type(start) is not int or not 1<=start<=len(ids)-4 or len(ids)>a.max_length:
                raise RuntimeError("Invalid prepared tokens: "+split)
            if not re.fullmatch(r"[0-9a-f]{64}",key) or key in seen: raise RuntimeError("Duplicate or invalid prompt hash")
            seen.add(key)
        shutil.copyfile(path,root/filename)
        if sha(root/filename)!=meta[split+"_sha256"]: raise RuntimeError("Copied file hash mismatch")
    shutil.copyfile(manifest,root/"data.json")
    if sha(root/"data.json")!=digest: raise RuntimeError("Prepared manifest changed")
    print("PREPARED_REUSED",str(source),"train",a.examples,"validation",a.validation,flush=True)
    return {"source":str(source),"manifest_sha256":digest,"model_revision":meta["model_revision"],"dataset_revision":meta["dataset_revision"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="results/qcenn-instruct-v640")
    p.add_argument("--prepared-from",help="Reuse hash-verified tokenized V6.4.0 train/validation files from another run")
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
        if a.prepared_from:
            tick=time.monotonic(); report["prepared_recovery"]=reuse_prepared(a.prepared_from,root,a)
            report["stages"]["prepare"]=time.monotonic()-tick; dump(root/"pipeline-report.json",report)
        else:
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
