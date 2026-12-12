#!/usr/bin/env python3
"""V8.9 independent matched training trials; quality gates against frozen base."""
import argparse, json, math, os, signal, subprocess, sys, time
from pathlib import Path
from launch_qcenn_v650 import allocate_gpus
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/run_qcenn_v890.py"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n"); t.replace(p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True); p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=320)
    p.add_argument("--qubits",type=int,nargs="+",default=[4,6]); p.add_argument("--seeds",type=int,nargs="+",default=[890,891])
    p.add_argument("--alpha",type=float,default=.1); p.add_argument("--layers",type=int,nargs="+")
    p.add_argument("--rounds",type=int,default=2); p.add_argument("--steps",type=int,default=512)
    p.add_argument("--batch",type=int,default=8); p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--eval-interval",type=int,default=64); p.add_argument("--validation-blocks",type=int,default=256)
    p.add_argument("--new-tokens",type=int,default=96); p.add_argument("--limit",type=int,default=50)
    p.add_argument("--max-context",type=int,default=4096); p.add_argument("--max-nll-delta",type=float,default=.15)
    p.add_argument("--max-accuracy-drop",type=float,default=.03); p.add_argument("--min-branch-benefit",type=float,default=.001)
    p.add_argument("--timeout",type=int,default=7200); p.add_argument("--total-timeout",type=int,default=21600)
    p.add_argument("--skip-fast",action="store_true"); p.add_argument("--skip-verify",action="store_true")
    a=p.parse_args()
    if not 1<=a.gpus<=8 or any(q<3 or q>8 for q in a.qubits) or len(set(a.qubits))!=len(a.qubits) or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not 1<=a.rounds<=4 or not 0<a.alpha<=1 or not 0<a.lr<1 or min(a.cpus,a.steps,a.batch,a.eval_interval,a.validation_blocks,a.new_tokens,a.limit,a.max_context,a.timeout,a.total_timeout)<1 or not 0<=a.max_accuracy_drop<=1 or not 0<=a.max_nll_delta or not 0<a.min_branch_benefit:
        p.error("Invalid experiment budget")
    root=a.root.resolve(); cache=a.cache.resolve()
    if not (cache/"cache.json").is_file(): raise RuntimeError("Missing V8.4 Dolly cache")
    cpus=sorted(os.sched_getaffinity(0))[:a.cpus]
    if len(cpus)<a.gpus: raise RuntimeError("Insufficient allocated CPU slots")
    leases=[]; running=[]; report=None; start=time.monotonic(); deadline=start+a.total_timeout
    def interrupt(sig,frame): raise KeyboardInterrupt("Signal "+str(sig))
    for sig in (signal.SIGTERM,signal.SIGINT): signal.signal(sig,interrupt)
    def stop(proc):
        for sig in (signal.SIGTERM,signal.SIGKILL):
            if proc.poll() is not None: return
            try: os.killpg(proc.pid,sig)
            except ProcessLookupError: pass
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: pass
    try:
        uuids=allocate_gpus(a.gpus,leases)
        root.mkdir(parents=True,exist_ok=False)
        report={"version":"qcenn-v8.9.0","status":"RUNNING","args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
          "allocation":{"gpus":uuids,"cpu_slots":len(cpus)},"stages":{},"failures":{}}
        write(root/"pipeline-report.json",report)
        def spawn(name,args,slot):
            mask=cpus[slot*len(cpus)//a.gpus:(slot+1)*len(cpus)//a.gpus]
            threads=min(4,len(mask))
            env=dict(os.environ,PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts")+":"+str(ROOT/"examples"),
                CUDA_VISIBLE_DEVICES=uuids[slot],TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            cmd=["taskset","-c",",".join(map(str,mask)),sys.executable,"-u",str(SCRIPT),*map(str,args),
                "--cache",str(cache),"--device","cuda:0","--threads",str(threads)]
            with (root/(name+".log")).open("w") as f: proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            running.append(proc); print("START",name,proc.pid,"gpu",slot,flush=True)
            return name,proc,min(deadline,time.monotonic()+a.timeout)
        def stage(name,jobs,required=False):
            tick=time.monotonic(); queue=list(jobs); slots={}; failures={}; beat=tick
            while slots or queue:
                now=time.monotonic()
                if now>=deadline: raise TimeoutError("Pipeline deadline")
                for i,(job,proc,end) in list(slots.items()):
                    rc=proc.poll()
                    if rc is None and now>=end: stop(proc); rc="TIMEOUT"
                    if rc is None: continue
                    del slots[i]; print("EXIT",job,rc,flush=True)
                    if rc!=0: failures[job]=rc
                for i in range(a.gpus):
                    if i not in slots and queue:
                        job,args=queue.pop(0); slots[i]=spawn(job,args,i)
                if now>=beat: print("HEARTBEAT",name,"running",len(slots),"queued",len(queue),flush=True); beat=now+15
                if slots or queue: time.sleep(.5)
            report["stages"][name]=time.monotonic()-tick; report["failures"].update(failures); write(root/"pipeline-report.json",report)
            if required and failures: raise RuntimeError("Training failed; inspect individual logs")
        common=["--alpha",a.alpha,"--rounds",a.rounds,"--steps",a.steps,"--batch",a.batch,"--lr",a.lr,
            "--eval-interval",a.eval_interval,"--validation-blocks",a.validation_blocks]
        if a.layers: common+=["--layers",*a.layers]
        names=[]; jobs=[]
        for q in a.qubits:
            for seed in a.seeds:
                for kind in ("quantum","classical"):
                    n=f"{kind}-q{q}-s{seed}"; names.append(n)
                    jobs.append((n,["train","--run",root/n,"--kind",kind,"--qubits",q,"--seed",seed,*common]))
        stage("training",jobs,True)
        rows=[dict(read(root/n/"training.json"),name=n) for n in names]
        if any(r["status"]!="COMPLETE_CANDIDATE" for r in rows): raise RuntimeError("Incomplete checkpoint")
        # Select width and seeds on validation only, before any heldout or benchmark.
        q=min(a.qubits,key=lambda q:sum(r["best_validation"]["hybrid_nll"] for r in rows if r["config"]["qubits"]==q and r["config"]["kind"]=="quantum")/len(a.seeds))
        selected={k:min((r for r in rows if r["config"]["qubits"]==q and r["config"]["kind"]==k),
            key=lambda r:r["best_validation"]["hybrid_nll"])["name"] for k in ("quantum","classical")}
        write(root/"selection.json",{"selected":selected,"qubits":q,"alpha":a.alpha,"rule":"quantum mean validation NLL by width; best validation seed for each matched-width kind","trials":rows})
        stage("heldout",[(f"{n}-heldout",["heldout","--run",root/n,"--batch",a.batch,"--validation-blocks",a.validation_blocks]) for n in names])
        stage("sentences",[(f"{n}-sentences",["sentences","--run",root/n,"--new-tokens",a.new_tokens]) for n in selected.values()])
        if not a.skip_fast:
            stage("fast50",[(f"{n}-{task}",["fast50","--run",root/n,"--task",task,"--limit",a.limit,"--seed",12345,"--max-context",a.max_context]) for n in selected.values() for task in TASKS])
        if not a.skip_verify:
            n=selected["quantum"]; stage("circuit",[(n+"-verify",["verify","--run",root/n,"--shots",4096])])
        result={}
        for t in rows:
            n=t["name"]; r={"config":t["config"],"best_validation":t["best_validation"],"checkpoint_sha256":t["checkpoint_sha256"],"tasks":{}}
            for label,file in (("heldout","heldout.json"),("sentences","sentences.json"),("circuit","circuit-report.json")):
                path=root/n/file
                if path.exists():
                    d=read(path)
                    if d["checkpoint_sha256"]!=r["checkpoint_sha256"]: raise RuntimeError("Mismatched evidence")
                    r[label]={k:v for k,v in d.items() if k!="rows"}
            for task in TASKS:
                path=root/n/("fast50-"+task+".json")
                if path.exists():
                    d=read(path)
                    if d["checkpoint_sha256"]!=r["checkpoint_sha256"]: raise RuntimeError("Mismatched benchmark")
                    r["tasks"][task]={"n":d["n"],"summary":d["summary"]}
            tasks=list(r["tasks"].values())
            if tasks:
                count=sum(t["n"] for t in tasks)
                r["fast_summary"]={"n":count,"tasks":len(tasks),"models":{k:{field:sum(t["n"]*t["summary"][k][field] for t in tasks)/count for field in ("accuracy","blind_accuracy")} for k in ("base","hybrid","removed")}}
            result[n]=r
        # Identical questions and reference outputs are required for matched comparison.
        for task in TASKS:
            paths=[root/n/("fast50-"+task+".json") for n in selected.values()]
            if all(p.is_file() for p in paths):
                x,y=map(read,paths)
                if x["manifest"]!=y["manifest"] or len(x["rows"])!=len(y["rows"]) or any((a["id"],a["item_sha256"],a["gold"])!=(b["id"],b["item_sha256"],b["gold"]) for a,b in zip(x["rows"],y["rows"],strict=True)):
                    raise RuntimeError("Benchmark item mismatch")
        candidate=result[selected["quantum"]]
        classical=result[selected["classical"]]
        held=candidate.get("heldout",{}); fast=candidate.get("fast_summary",{}); circuit=candidate.get("circuit",{})
        gates={"heldout_nll":held.get("delta_nll",math.inf)<=a.max_nll_delta,
            "branch_benefit":held.get("branch_benefit_nll",-math.inf)>=a.min_branch_benefit,
            "full_fast50":fast.get("tasks")==len(TASKS) and fast.get("n")==len(TASKS)*a.limit,
            "circuit_agreement":circuit.get("agreement") is True,
            "sentence_suite_completed":candidate.get("sentences",{}).get("n")==10,
            "sentence_surface_guard":candidate.get("sentences",{}).get("surface_guard") is True}
        gates["accuracy_preserved"]=gates["full_fast50"] and fast["models"]["hybrid"]["accuracy"]>=fast["models"]["base"]["accuracy"]-a.max_accuracy_drop
        status="PARTIAL" if report["failures"] or a.skip_fast or a.skip_verify else "PRESERVATION_PASS_DIAGNOSTIC" if all(gates.values()) else "QUALITY_FAILED"
        comparison={}
        if "heldout" in classical and "heldout" in candidate:
            comparison["quantum_minus_classical_nll"]=candidate["heldout"]["hybrid_nll"]-classical["heldout"]["hybrid_nll"]
        if gates["full_fast50"] and classical.get("fast_summary",{}).get("n")==fast["n"]:
            comparison["quantum_minus_classical_accuracy"]=fast["models"]["hybrid"]["accuracy"]-classical["fast_summary"]["models"]["hybrid"]["accuracy"]
        write(root/"report.json",{"version":"qcenn-v8.9.0","status":status,"selected":selected,"trials":result,"quality_gates":gates,"matched_comparison":comparison,
            "classical_backbone":True,"full_quantum":False,"diffusion":False,"physical_qpu":False,
            "note":"Preservation gates compare to the pretrained base, not proof of semantic correctness, interference advantage or a full-quantum model. Sentence texts require inspection."})
        report["status"]=status
    except BaseException as e:
        if report is not None: report.update(status="FAILED",error=str(e))
        raise
    finally:
        for proc in running:
            if proc.poll() is None: stop(proc)
        for lease in leases: lease.close()
        if report is not None:
            report["wall_seconds"]=time.monotonic()-start; write(root/"pipeline-report.json",report); print("STATUS",report["status"],flush=True)
if __name__=="__main__": main()
