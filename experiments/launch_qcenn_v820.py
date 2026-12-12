#!/usr/bin/env python3
"""LRZ V8.2: matched AR/diffusion experiments on leased GPUs, then frozen evaluation."""
import argparse, json, math, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
from launch_qcenn_v650 import allocate_gpus
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
SCRIPT=ROOT/"scripts/run_qcenn_v820.py"
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n"); t.replace(p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True); p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=320)
    p.add_argument("--memory",type=int,nargs="+",default=[4]); p.add_argument("--seeds",type=int,nargs="+",default=[820,821])
    p.add_argument("--pointer-bits",type=int,nargs="+",choices=(0,2,3,4,5),default=[0,4])
    p.add_argument("--scale",action="store_true",help="One diffusion model with DDP across all allocated GPUs")
    p.add_argument("--steps",type=int,default=2048); p.add_argument("--batch",type=int,default=32)
    p.add_argument("--layers",type=int,default=4); p.add_argument("--controls",type=int,default=3); p.add_argument("--passes",type=int,default=1); p.add_argument("--recent",type=int,default=8)
    p.add_argument("--lr",type=float,default=.003); p.add_argument("--eval-interval",type=int,default=256)
    p.add_argument("--validation-targets",type=int,default=512); p.add_argument("--test-generations",type=int,default=8)
    p.add_argument("--limit",type=int,default=50); p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--skip-fast",action="store_true"); p.add_argument("--skip-verify",action="store_true")
    p.add_argument("--all-trials-eval",action="store_true",help="Evaluate all seeds, not just validation-selected candidates")
    p.add_argument("--timeout",type=int,default=7200); p.add_argument("--total-timeout",type=int,default=21600)
    p.add_argument("--verify-timeout",type=int,default=900); p.add_argument("--verify-threads",type=int,default=32)
    p.add_argument("--new-tokens",type=int,default=32); p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--schedule",choices=("random","confidence"),default="random"); p.add_argument("--refine",type=int,default=0)
    p.add_argument("--sample-generations",type=int,default=0)
    p.add_argument("--min-heldout-exact",type=float,help="Optional post-selection composition gate; not for open-ended chat")
    a=p.parse_args()
    if not 1<=a.gpus<=8 or not a.memory or any(not 3<=q<=8 for q in a.memory) or len(set(a.memory))!=len(a.memory) or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:
        p.error("Invalid resource or trial grid")
    if min(a.cpus,a.steps,a.batch,a.layers,a.controls,a.passes,a.recent,a.eval_interval,a.validation_targets,a.test_generations,a.timeout,a.total_timeout,a.verify_timeout,a.verify_threads,a.limit,a.new_tokens,a.rounds)<1 or not 0<a.lr<1:
        p.error("Invalid budgets")
    if a.refine<0 or a.sample_generations<0: p.error("Invalid refinement or sampling count")
    if a.min_heldout_exact is not None and not 0<=a.min_heldout_exact<=1: p.error("Invalid quality threshold")
    if len(set(a.pointer_bits))!=len(a.pointer_bits) or any(16+q+b+bool(b)>32 for q in a.memory for b in a.pointer_bits): p.error("Invalid pointer grid")
    if a.scale and (len(a.memory)!=1 or len(a.seeds)!=1 or len(a.pointer_bits)!=1): p.error("--scale requires one memory, seed and pointer width")
    root=a.root.resolve(); cache=a.cache.resolve(); meta=read(cache/"cache.json")
    if meta["version"] not in ("qcenn-v8.1.0","qcenn-v8.2.0"): raise RuntimeError("Wrong prepared cache")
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
        if proc.poll() is None: raise RuntimeError("Unreaped process")
    try:
        uuids=allocate_gpus(a.gpus,leases)
        root.mkdir(parents=True,exist_ok=False)
        report={"version":"qcenn-v8.2.0","status":"RUNNING","args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
          "allocation":{"gpus":uuids,"cpu_slots":len(cpus)},"stages":{},"failures":{}}
        write(root/"pipeline-report.json",report)
        def spawn(name,args,slot,kind):
            env=dict(os.environ,PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts")+":"+str(ROOT/"examples"),
                TOKENIZERS_PARALLELISM="false",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            if kind=="ddp":
                mask=cpus; env["CUDA_VISIBLE_DEVICES"]=",".join(uuids); threads=min(4,len(mask)//a.gpus)
                prefix=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc-per-node",str(a.gpus)]
                device="cuda"
            elif kind=="verify":
                # Verification jobs run serially; all allocated CPU slots
                # available, no GPU context and no conflict with training.
                mask=cpus; env["CUDA_VISIBLE_DEVICES"]=""; threads=min(a.verify_threads,len(mask))
                prefix=[sys.executable,"-u"]; device="cpu"
            else:
                mask=cpus[slot*len(cpus)//a.gpus:(slot+1)*len(cpus)//a.gpus]
                env["CUDA_VISIBLE_DEVICES"]=uuids[slot]; threads=min(4,len(mask))
                prefix=[sys.executable,"-u"]; device="cuda:0"
            env["OMP_NUM_THREADS"]=str(max(1,threads))
            cmd=["taskset","-c",",".join(map(str,mask)),*prefix,str(SCRIPT),*map(str,args),"--device",device,"--threads",str(max(1,threads))]
            with (root/(name+".log")).open("w") as f: proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            running.append(proc); print("START",name,proc.pid,kind,slot,flush=True)
            return name,proc,min(deadline,time.monotonic()+(a.verify_timeout if kind=="verify" else a.timeout))
        def stage(name,jobs,kind="gpu",required=False):
            tick=time.monotonic(); slots={}; queue=list(jobs); failures={}; heartbeat=0.
            width=1 if kind in ("ddp","verify") else a.gpus
            while slots or queue:
                now=time.monotonic()
                if now>=deadline: raise TimeoutError("Pipeline deadline")
                for i,(job,proc,end) in list(slots.items()):
                    rc=proc.poll()
                    if rc is None and now>=end:
                        stop(proc); rc="TIMEOUT"
                    if rc is None: continue
                    del slots[i]; print("EXIT",job,rc,flush=True)
                    if rc!=0: failures[job]=rc
                for i in range(width):
                    if i not in slots and queue:
                        job,args=queue.pop(0); slots[i]=spawn(job,args,i,kind)
                if now>=heartbeat:
                    print("HEARTBEAT",name,"running",len(slots),"queued",len(queue),flush=True); heartbeat=now+15
                if slots or queue: time.sleep(.5)
            report["stages"][name]=time.monotonic()-tick; report["failures"].update(failures); write(root/"pipeline-report.json",report)
            if required and failures: raise RuntimeError("Training failed; inspect individual logs; completed candidates preserved")
        common=["--cache",cache,"--steps",a.steps,"--batch",a.batch,"--layers",a.layers,"--controls",a.controls,"--passes",a.passes,"--recent",a.recent,
          "--lr",a.lr,"--eval-interval",a.eval_interval,"--validation-targets",a.validation_targets]
        grid=[("diffusion",a.memory[0],a.pointer_bits[0],a.seeds[0])] if a.scale else [(mode,q,b,seed) for q in a.memory for b in a.pointer_bits for seed in a.seeds for mode in ("ar","diffusion")]
        trials=[]; jobs=[]
        for mode,q,b,seed in grid:
            n=f"{mode}-q{q}-p{b}-s{seed}"; trials.append(n)
            jobs.append((n,["train","--run",root/n,"--mode",mode,"--memory",q,"--pointer-bits",b,"--seed",seed,*common]))
        stage("training",jobs,"ddp" if a.scale else "gpu",required=True)
        rows=[dict(read(root/n/"training.json"),name=n) for n in trials]
        if any(r["status"]!="COMPLETE_CANDIDATE" for r in rows): raise RuntimeError("Incomplete trial")
        # Freeze choices before opening held-out test results. Select best
        # validation seed for each width and objective; never select on PIQA.
        selected=[]
        for mode,q,b in sorted({(r["mode"],r["config"]["memory"],r["config"]["pointer_bits"]) for r in rows}):
            arm=[r for r in rows if (r["mode"],r["config"]["memory"],r["config"]["pointer_bits"])==(mode,q,b)]
            best=min(arm,key=lambda r:r["best_validation"]["selection_nll"])
            selected.append(best["name"])
        # Keep every seed's held-out score for uncertainty; optional broader
        # FastEval coverage for all independent trials.
        write(root/"selection.json",{"rule":"minimum fixed validation mean causal+denoising NLL per mode/memory/pointer width","selected":selected,
            "trials":[{k:r[k] for k in ("name","mode","config","logical_qubits","parameters","best_validation","checkpoint_sha256","validation_improved")} for r in rows]})
        stage("heldout",[(f"heldout-{n}",["heldout","--run",root/n,"--cache",cache,"--batch",a.batch,"--seed",12345,
          "--validation-targets",a.validation_targets,"--test-generations",a.test_generations,"--new-tokens",a.new_tokens,"--rounds",a.rounds,"--schedule",a.schedule,"--refine",a.refine,"--sample-generations",a.sample_generations]) for n in trials])
        eval_names=trials if a.all_trials_eval else selected
        if not a.skip_fast:
            stage("fast50",[(f"{n}-{task}",["fast50","--run",root/n,"--task",task,"--seed",12345,"--limit",a.limit,"--batch",a.batch]) for n in eval_names for task in a.tasks])
        if not a.skip_verify:
            stage("circuit",[(f"verify-{n}",["verify","--run",root/n,"--shots",1024,"--seed",12345]) for n in selected],"verify")
        result={}
        for n in trials:
            t=read(root/n/"training.json")
            r={"mode":t["mode"],"memory":t["config"]["memory"],"pointer_bits":t["config"]["pointer_bits"],"logical_qubits":t["logical_qubits"],"parameters":t["parameters"],
               "best_validation":t["best_validation"],"checkpoint_sha256":t["checkpoint_sha256"],"tasks":{}}
            for label,file in (("heldout","heldout.json"),("circuit","circuit-report.json")):
                path=root/n/file
                if path.exists():
                    d=read(path)
                    if d["checkpoint_sha256"]!=r["checkpoint_sha256"]: raise RuntimeError("Result identity")
                    r[label]={k:v for k,v in d.items() if k not in ("rows","counts","born_sample_rows")}
            for task in a.tasks:
                path=root/n/("fast50-"+task+".json")
                if path.exists():
                    d=read(path)
                    if d["checkpoint_sha256"]!=r["checkpoint_sha256"]: raise RuntimeError("Benchmark identity")
                    r["tasks"][task]={k:v for k,v in d.items() if k not in ("rows","manifest")}
            result[n]=r
        comparisons=[]
        def compare(ar,df,kind,q,b,seed):
            if ar not in result or df not in result: return
            x,y=result[ar],result[df]
            pair={"kind":kind,"memory":q,"pointer_bits":b,"seed":seed,"baseline":ar,"candidate":df,
                "validation_causal_delta":y["best_validation"]["ar_nll"]-x["best_validation"]["ar_nll"],
                "validation_denoising_delta":y["best_validation"]["diffusion_nll"]-x["best_validation"]["diffusion_nll"]}
            if "heldout" in x and "heldout" in y:
                pair["heldout_causal_delta"]=y["heldout"]["metrics"]["ar_nll"]-x["heldout"]["metrics"]["ar_nll"]
                pair["heldout_denoising_delta"]=y["heldout"]["metrics"]["diffusion_nll"]-x["heldout"]["metrics"]["diffusion_nll"]
                pair["heldout_exact_delta"]=y["heldout"]["exact_matches"]/y["heldout"]["generation_count"]-x["heldout"]["exact_matches"]/x["heldout"]["generation_count"]
            comparisons.append(pair)
        for q in a.memory:
            for b in a.pointer_bits:
                for seed in a.seeds:
                    compare(f"ar-q{q}-p{b}-s{seed}",f"diffusion-q{q}-p{b}-s{seed}","diffusion_vs_ar",q,b,seed)
                    if b:
                        for mode in ("ar","diffusion"):
                            compare(f"{mode}-q{q}-p0-s{seed}",f"{mode}-q{q}-p{b}-s{seed}","pointer_vs_no_pointer_"+mode,q,b,seed)
        paired_benchmarks=[]
        def selected_name(mode,q,b):
            return next((n for n in selected if (result[n]["mode"],result[n]["memory"],result[n]["pointer_bits"])==(mode,q,b)),None)
        def pair_bench(ar,df,kind,q,b):
            if ar is None or df is None: return
            for task in a.tasks:
                pa,pd=(root/n/("fast50-"+task+".json") for n in (ar,df))
                if not pa.exists() or not pd.exists(): continue
                ra,rd=read(pa),read(pd); xa,xd=ra["rows"],rd["rows"]
                if ra["manifest"]!=rd["manifest"] or len(xa)!=len(xd) or any((x["item_sha256"],x["gold"],x["id"])!=(y["item_sha256"],y["gold"],y["id"]) for x,y in zip(xa,xd,strict=True)):
                    raise RuntimeError("Unmatched benchmark manifest")
                wins=sum(y["prediction"]==y["gold"] and x["prediction"]!=x["gold"] for x,y in zip(xa,xd))
                losses=sum(x["prediction"]==x["gold"] and y["prediction"]!=y["gold"] for x,y in zip(xa,xd))
                discordant=wins+losses
                pvalue=min(1.,2*sum(math.comb(discordant,j) for j in range(min(wins,losses)+1))/2**discordant) if discordant else 1.
                paired_benchmarks.append({"kind":kind,"task":task,"memory":q,"pointer_bits":b,"baseline":ar,"candidate":df,"n":len(xa),
                    "baseline_accuracy":ra["accuracy"],"candidate_accuracy":rd["accuracy"],"delta":rd["accuracy"]-ra["accuracy"],
                    "baseline_blind_accuracy":ra["blind_accuracy"],"candidate_blind_accuracy":rd["blind_accuracy"],
                    "candidate_question_gain":rd["accuracy"]-rd["blind_accuracy"],"wins":wins,"losses":losses,"mcnemar_exact_p_unadjusted":pvalue})
        for q in a.memory:
            for b in a.pointer_bits:
                pair_bench(selected_name("ar",q,b),selected_name("diffusion",q,b),"diffusion_vs_ar",q,b)
                if b:
                    for mode in ("ar","diffusion"):
                        pair_bench(selected_name(mode,q,0),selected_name(mode,q,b),"pointer_vs_no_pointer_"+mode,q,b)
        quality={}
        if a.min_heldout_exact is not None:
            for n in selected:
                h=result[n].get("heldout",{})
                count=h.get("generation_count",0)
                rate=h.get("token_exact_matches",0)/count if count>0 else None
                text=h.get("exact_matches",0)/count if count>0 else None
                quality[n]={"exact_rate":rate,"text_exact_rate":text,"metric":"exact token sequence plus EOS",
                    "threshold":a.min_heldout_exact,"passed":rate is not None and rate>=a.min_heldout_exact}
        status="PARTIAL" if report["failures"] else "QUALITY_FAILED" if quality and not any(v["passed"] for n,v in quality.items() if result[n]["mode"]=="diffusion" and result[n]["pointer_bits"]>0) else "COMPLETE_DIAGNOSTIC"
        write(root/"report.json",{"version":"qcenn-v8.2.0","status":status,"selected":selected,"trials":result,"paired_objective_comparisons":comparisons,"paired_benchmarks":paired_benchmarks,"heldout_exact_gate":quality,
          "release_status":"RESEARCH_ONLY","full_answer_joint_quantum_circuit":False,"physical_qpu":False,
          "note":"No capability or quantum advantage claim; held-out generation, question-blind baseline and sampled circuit agreement must be assessed separately."})
        report["status"]=status
    except BaseException as e:
        if report is not None: report.update(status="FAILED",error=str(e))
        raise
    finally:
        for proc in running:
            if proc.poll() is None: stop(proc)
        for lease in leases: lease.close()
        if report is not None:
            report["wall_seconds"]=time.monotonic()-start; write(root/"pipeline-report.json",report)
            print("STATUS",report["status"],flush=True)
if __name__=="__main__": main()
