#!/usr/bin/env python3
"""LRZ V8.9 quantum-first: matched AR/diffusion experiments on leased GPUs, then frozen evaluation."""
import argparse, json, math, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
from launch_qcenn_v650 import allocate_gpus
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
SCRIPT=ROOT/"scripts/run_qcenn_v890_quantum.py"
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n"); t.replace(p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunk",type=int,default=16); p.add_argument("--readouts",nargs="+",choices=("linked","independent"),default=["linked","independent"])
    p.add_argument("--prior-alpha",type=float,default=.1); p.add_argument("--short-tokens",type=int,default=32); p.add_argument("--no-curriculum",action="store_true")
    p.add_argument("--seq-weight",type=float,default=.2); p.add_argument("--seq-blocks",type=int,default=2)
    p.add_argument("--contrast-weight",type=float,default=.05); p.add_argument("--contrast-blocks",type=int,default=1); p.add_argument("--contrast-margin",type=float,default=.15)
    p.add_argument("--rollin-rate",type=float,default=.25); p.add_argument("--rollin-warmup",type=int,default=256)
    p.add_argument("--verify-method",choices=("matrix_product_state","statevector"),default="matrix_product_state")
    p.add_argument("--full-marginal",action="store_true"); p.add_argument("--verify-shots",type=int,default=256)
    p.add_argument("--kd-weight",type=float,default=.35); p.add_argument("--kd-batch",type=int,default=16)
    p.add_argument("--kd-targets",type=int,default=32768); p.add_argument("--kd-topk",type=int,default=16)
    p.add_argument("--teacher-cache",type=Path); p.add_argument("--teacher-batch",type=int,default=64)
    p.add_argument("--skip-sentences",action="store_true")
    p.add_argument("--visible-noise",type=float,default=.05); p.add_argument("--refine",type=int,default=1)
    p.add_argument("--cpu-workers", type=int, default=0, help="CPU trials instead of GPU allocation")
    p.set_defaults(architecture="qcenn-v8.9.0-quantum-first")
    p.add_argument("--root",type=Path,required=True); p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=320)
    p.add_argument("--seeds",type=int,nargs="+",default=[890,891])
    p.add_argument("--scale",action="store_true",help="One diffusion model with DDP across all allocated GPUs")
    p.add_argument("--steps",type=int,default=2048); p.add_argument("--batch",type=int,default=32)
    p.add_argument("--passes",type=int,default=1)
    p.add_argument("--lr",type=float,default=.003); p.add_argument("--eval-interval",type=int,default=256)
    p.add_argument("--validation-targets",type=int,default=512); p.add_argument("--test-generations",type=int,default=8)
    p.add_argument("--limit",type=int,default=50); p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--skip-fast",action="store_true"); p.add_argument("--skip-verify",action="store_true")
    p.add_argument("--all-trials-eval",action="store_true",help="Evaluate all seeds, not just validation-selected candidates")
    p.add_argument("--timeout",type=int,default=7200); p.add_argument("--total-timeout",type=int,default=21600)
    p.add_argument("--verify-timeout",type=int,default=900); p.add_argument("--verify-threads",type=int,default=32)
    p.add_argument("--new-tokens",type=int,default=32); p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--min-heldout-exact",type=float,help="Optional post-selection composition gate; not for open-ended chat")
    a=p.parse_args()
    if not 0 <= a.cpu_workers <= 8 or (a.cpu_workers and a.scale):
        p.error("CPU comparison takes 1-8 workers and does not run DDP")
    workers = a.cpu_workers or a.gpus
    if not 1<=a.gpus<=8 or len(set(a.readouts))!=len(a.readouts) or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:
        p.error("Invalid resource or trial grid")
    if min(a.cpus,a.steps,a.batch,a.passes,a.eval_interval,a.validation_targets,a.test_generations,a.timeout,a.total_timeout,a.verify_timeout,a.verify_threads,a.verify_shots,a.limit,a.new_tokens,a.rounds)<1 or not 0<a.lr<1:
        p.error("Invalid budgets")
    if a.verify_shots<256: p.error("Verification requires at least 256 shots")
    if a.verify_method!="matrix_product_state" and not a.skip_verify: p.error("Automatic 32-wire verification uses CPU MPS; run explicit statevector separately")
    if a.min_heldout_exact is not None and not 0<=a.min_heldout_exact<=1: p.error("Invalid quality threshold")
    if a.refine<0 or not 0<=a.visible_noise<=.25: p.error("Invalid noise or refinement")
    if not 0<=a.kd_weight<1 or not 0<=a.seq_weight<1 or not 0<=a.contrast_weight<1 or a.kd_weight+a.seq_weight+a.contrast_weight>=1 or a.contrast_blocks<1 or a.contrast_margin<=0 or not 0<=a.rollin_rate<=1 or a.rollin_warmup<0 or min(a.kd_batch,a.kd_targets,a.kd_topk,a.teacher_batch,a.seq_blocks)<1 or a.kd_topk>64 or not 4<=a.chunk<=64 or a.passes not in (1,2) or not 0<=a.prior_alpha<=100 or a.short_tokens<2:
        p.error("Invalid training budget")
    if a.scale and (len(a.readouts)!=1 or len(a.seeds)!=1): p.error("--scale requires one readout and seed")
    root=a.root.resolve(); cache=a.cache.resolve(); meta=read(cache/"cache.json")
    if meta["version"] not in ("qcenn-v8.1.0","qcenn-v8.2.0","qcenn-v8.3.0","qcenn-v8.4.0","qcenn-v8.5.0","qcenn-v8.6.0","qcenn-v8.9.0-quantum-first"):
        raise RuntimeError("Wrong prepared cache")
    if a.min_heldout_exact is not None and a.test_generations<len(meta["split"]["test"]):
        p.error("Exact gate requires full test coverage")
    if a.cpu_workers and a.kd_weight and not a.teacher_cache: p.error("Precompute teacher cache on GPU or disable KD for CPU tests")
    cpus=sorted(os.sched_getaffinity(0))[:a.cpus]
    if len(cpus)<workers: raise RuntimeError("Insufficient allocated CPU slots")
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
        uuids=[] if a.cpu_workers else allocate_gpus(a.gpus,leases)
        root.mkdir(parents=True,exist_ok=False)
        report={"version":a.architecture,"answer_space":meta.get("answer_space",False),"status":"RUNNING","args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
          "allocation":{"gpus":uuids,"cpu_slots":len(cpus)},"stages":{},"failures":{}}
        write(root/"pipeline-report.json",report)
        def spawn(name,args,slot,kind):
            env=dict(os.environ,PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts")+":"+str(ROOT/"examples")+(":"+os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
                TOKENIZERS_PARALLELISM="false",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            if kind=="ddp":
                mask=cpus; env["CUDA_VISIBLE_DEVICES"]=",".join(uuids); threads=min(4,len(mask)//a.gpus)
                prefix=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc-per-node",str(a.gpus)]
                device="cuda"
            elif a.cpu_workers and kind!="verify":
                mask=cpus[slot*len(cpus)//workers:(slot+1)*len(cpus)//workers]
                env["CUDA_VISIBLE_DEVICES"]=""
                threads=1
                prefix=[sys.executable,"-u"]
                device="cpu"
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
            running.append(proc); print("START",name,proc.pid,"cpu" if kind=="gpu" and a.cpu_workers else kind,slot,flush=True)
            return name,proc,min(deadline,time.monotonic()+(a.verify_timeout if kind=="verify" else a.timeout))
        def stage(name,jobs,kind="gpu",required=False):
            tick=time.monotonic(); slots={}; queue=list(jobs); failures={}; heartbeat=0.
            width=1 if kind in ("ddp","verify") else workers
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
        teacher_cache=a.teacher_cache.resolve() if a.teacher_cache else root/"teacher"
        if a.kd_weight:
            if not a.teacher_cache:
                stage("teacher",[("teacher",["distill","--cache",cache,"--teacher-cache",teacher_cache,
                    "--batch",a.teacher_batch,"--kd-targets",a.kd_targets,"--kd-topk",a.kd_topk])],required=True)
            if not (teacher_cache/"teacher.json").is_file(): raise RuntimeError("Missing teacher manifest")
            report["teacher"]=read(teacher_cache/"teacher.json")
            write(root/"pipeline-report.json",report)
        common=["--cache",cache,"--steps",a.steps,"--batch",a.batch,"--prior-alpha",a.prior_alpha,"--short-tokens",a.short_tokens,
          "--chunk",a.chunk,"--passes",a.passes,"--kd-weight",a.kd_weight,"--kd-batch",a.kd_batch,"--visible-noise",a.visible_noise,
          "--seq-weight",a.seq_weight,"--seq-blocks",a.seq_blocks,"--contrast-weight",a.contrast_weight,"--contrast-blocks",a.contrast_blocks,"--contrast-margin",a.contrast_margin,"--rollin-rate",a.rollin_rate,"--rollin-warmup",a.rollin_warmup,
          "--lr",a.lr,"--eval-interval",a.eval_interval,"--validation-targets",a.validation_targets]
        if a.no_curriculum: common.append("--no-curriculum")
        if a.kd_weight: common+=["--teacher-cache",teacher_cache]
        grid=[("diffusion",a.readouts[0],a.seeds[0])] if a.scale else [(mode,q,seed) for q in a.readouts for seed in a.seeds for mode in ("ar","diffusion")]
        trials=[]; jobs=[]
        for mode,q,seed in grid:
            n=f"{mode}-{q}-s{seed}"; trials.append(n)
            jobs.append((n,["train","--run",root/n,"--mode",mode,"--readout",q,"--seed",seed,*common]))
        stage("training",jobs,"ddp" if a.scale else "gpu",required=True)
        rows=[dict(read(root/n/"training.json"),name=n) for n in trials]
        if any(r["version"]!=a.architecture or r["status"]!="COMPLETE_CANDIDATE" for r in rows): raise RuntimeError("Incomplete trial")
        # Freeze choices before opening held-out test results. Select best
        # validation seed for each width and objective; never select on PIQA.
        selected=[]
        for mode,q in sorted({(r["mode"],r["config"]["linked"]) for r in rows}):
            arm=[r for r in rows if (r["mode"],r["config"]["linked"])==(mode,q)]
            selected.append(min(arm,key=lambda r:r["best_validation"]["selection_nll"])["name"])
        # Keep every seed's held-out score for uncertainty; optional broader
        # FastEval coverage for all independent trials.
        write(root/"selection.json",{"rule":"minimum fixed validation weighted causal/denoising/full-mask NLL per mode/readout","selected":selected,
            "trials":[{k:r[k] for k in ("name","mode","config","logical_qubits","parameters","best_validation","checkpoint_sha256","validation_improved")} for r in rows]})
        stage("heldout",[(f"heldout-{n}",["heldout","--run",root/n,"--cache",cache,"--batch",a.batch,"--seed",12345,
          "--validation-targets",a.validation_targets,"--test-generations",a.test_generations,"--new-tokens",a.new_tokens,"--rounds",a.rounds]) for n in trials])
        # Sentence diagnostics may include optional refinement; primary heldout stays matched-call.
        if not a.skip_sentences:
            stage("sentences",[(f"{n}-sentences-{engine}",["sentences","--run",root/n,"--engine",engine,"--seed",12345,
                "--new-tokens",a.new_tokens,"--rounds",a.rounds,"--refine",a.refine]) for n in selected for engine in ("beam","sample")])
        eval_names=trials if a.all_trials_eval else selected
        if not a.skip_fast:
            stage("fast50",[(f"{n}-{task}",["fast50","--run",root/n,"--task",task,"--seed",12345,"--limit",a.limit,"--batch",a.batch]) for n in eval_names for task in a.tasks])
        if not a.skip_verify:
            stage("circuit",[(f"verify-{n}",["verify","--run",root/n,"--shots",a.verify_shots,"--seed",12345,
                "--aer-method",a.verify_method]+(["--full-marginal"] if a.full_marginal else [])) for n in selected],"verify")
        result={}
        for n in trials:
            t=read(root/n/"training.json")
            r={"mode":t["mode"],"readout":"linked" if t["config"]["linked"] else "independent","vocabulary_encoding":"native","logical_qubits":t["logical_qubits"],"parameters":t["parameters"],
               "best_validation":t["best_validation"],"checkpoint_sha256":t["checkpoint_sha256"],"tasks":{}}
            for label,file in (("heldout","heldout.json"),("circuit","circuit-report.json"),("sentences_beam","sentences-beam.json"),("sentences_sample","sentences-sample.json")):
                path=root/n/file
                if path.exists():
                    d=read(path)
                    if d["checkpoint_sha256"]!=r["checkpoint_sha256"]: raise RuntimeError("Result identity")
                    if label=="circuit" and d.get("full_circuit_executed") and not d.get("agreement"):
                        report["failures"]["agreement-"+n]="MARGINAL_DISAGREEMENT"
                    r[label]={k:v for k,v in d.items() if k not in ("rows","counts","raw_code_counts")}
            for task in a.tasks:
                path=root/n/("fast50-"+task+".json")
                if path.exists():
                    d=read(path)
                    if d["checkpoint_sha256"]!=r["checkpoint_sha256"]: raise RuntimeError("Benchmark identity")
                    r["tasks"][task]={k:v for k,v in d.items() if k not in ("rows","manifest")}
            result[n]=r
        comparisons=[]
        def compare(xn,yn,kind,seed):
            if xn not in result or yn not in result: return
            x,y=result[xn],result[yn]
            pair={"kind":kind,"seed":seed,"baseline":xn,"candidate":yn,
                "validation_causal_delta":y["best_validation"]["ar_nll"]-x["best_validation"]["ar_nll"],
                "validation_denoising_delta":y["best_validation"]["diffusion_nll"]-x["best_validation"]["diffusion_nll"],
                "validation_full_mask_delta":y["best_validation"]["full_mask_nll"]-x["best_validation"]["full_mask_nll"]}
            if "heldout" in x and "heldout" in y:
                for m in ("ar_nll","diffusion_nll","full_mask_nll"):
                    pair["heldout_"+m+"_delta"]=y["heldout"]["metrics"][m]-x["heldout"]["metrics"][m]
            comparisons.append(pair)
        for seed in a.seeds:
            for q in a.readouts:
                compare(f"ar-{q}-s{seed}",f"diffusion-{q}-s{seed}","diffusion_vs_ar_"+q,seed)
            for mode in ("ar","diffusion"):
                compare(f"{mode}-independent-s{seed}",f"{mode}-linked-s{seed}","linked_vs_independent_"+mode,seed)
        paired_benchmarks=[]
        def picked(mode,q):
            return next((n for n in selected if result[n]["mode"]==mode and result[n]["readout"]==q),None)
        def pair_bench(xn,yn,kind):
            if xn is None or yn is None: return
            for task in a.tasks:
                pa,pd=(root/n/("fast50-"+task+".json") for n in (xn,yn))
                if not pa.exists() or not pd.exists(): continue
                ra,rd=read(pa),read(pd); xa,xd=ra["rows"],rd["rows"]
                if ra["manifest"]!=rd["manifest"] or len(xa)!=len(xd) or any((x["item_sha256"],x["gold"],x["id"])!=(y["item_sha256"],y["gold"],y["id"]) for x,y in zip(xa,xd,strict=True)):
                    raise RuntimeError("Unmatched benchmark manifest")
                wins=sum(y["prediction"]==y["gold"] and x["prediction"]!=x["gold"] for x,y in zip(xa,xd))
                losses=sum(x["prediction"]==x["gold"] and y["prediction"]!=y["gold"] for x,y in zip(xa,xd))
                n=wins+losses
                pvalue=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
                paired_benchmarks.append({"kind":kind,"task":task,"baseline":xn,"candidate":yn,"n":len(xa),
                    "baseline_accuracy":ra["accuracy"],"candidate_accuracy":rd["accuracy"],"delta":rd["accuracy"]-ra["accuracy"],
                    "baseline_blind_accuracy":ra["blind_accuracy"],"candidate_blind_accuracy":rd["blind_accuracy"],
                    "candidate_question_gain":rd["accuracy"]-rd["blind_accuracy"],"candidate_shuffled_accuracy":rd["shuffled_accuracy"],
                    "wins":wins,"losses":losses,"mcnemar_exact_p_unadjusted":pvalue})
        for q in a.readouts: pair_bench(picked("ar",q),picked("diffusion",q),"diffusion_vs_ar_"+q)
        for mode in ("ar","diffusion"): pair_bench(picked(mode,"independent"),picked(mode,"linked"),"linked_vs_independent_"+mode)
        for n,r in result.items():
            tasks=list(r["tasks"].values())
            if tasks:
                count=sum(t["n"] for t in tasks)
                r["fast_summary"]={"n":count,"tasks":len(tasks),
                    **{k:sum(t[k]*t["n"] for t in tasks)/count for k in ("accuracy","denoise_accuracy","blind_accuracy","shuffled_accuracy","random_choice_baseline")}}
                r["fast_summary"]["question_gain"]=r["fast_summary"]["accuracy"]-r["fast_summary"]["blind_accuracy"]
                r["fast_summary"]["shuffled_gain"]=r["fast_summary"]["accuracy"]-r["fast_summary"]["shuffled_accuracy"]
                r["fast_summary"]["question_gain_target_met"]=r["fast_summary"]["question_gain"]>=.05 and r["fast_summary"]["shuffled_gain"]>=.05
        quality={}
        if a.min_heldout_exact is not None:
            for n in selected:
                h=result[n].get("heldout",{})
                metric="token_exact_matches"
                total=h.get("generation_count",0)
                rate=h[metric]/total if total>0 and metric in h else None
                quality[n]={"exact_rate":rate,"metric":metric,"threshold":a.min_heldout_exact,
                            "passed":rate is not None and rate>=a.min_heldout_exact}
        generation_diagnostics={}
        for n in selected:
            r=result[n]; h=r.get("heldout",{}); b=r.get("sentences_beam",{}); z=r.get("sentences_sample",{}); f=r.get("fast_summary",{})
            generation_diagnostics[n]={"heldout_causal_nll":h.get("metrics",{}).get("ar_nll"),"reference_token_f1":h.get("mean_reference_token_f1"),
                "beam_sentence_like":b.get("sentence_like"),"beam_eos":b.get("eos"),"born_sentence_like":z.get("sentence_like"),"born_eos":z.get("eos"),
                "question_gain":f.get("question_gain"),"shuffled_gain":f.get("shuffled_gain"),"circuit_agreement":r.get("circuit",{}).get("agreement"),
                "semantic_quality":"REQUIRES_INSPECTION"}
        status="PARTIAL" if report["failures"] else "QUALITY_FAILED" if quality and not any(v["passed"] for n,v in quality.items() if result[n]["mode"]=="diffusion") else "COMPLETE_DIAGNOSTIC"
        write(root/"report.json",{"version":a.architecture,"answer_space":meta.get("answer_space",False),"status":status,"selected":selected,"trials":result,"paired_objective_comparisons":comparisons,"paired_benchmarks":paired_benchmarks,"heldout_exact_gate":quality,"generation_diagnostics":generation_diagnostics,
          "release_status":"RESEARCH_ONLY","quantum_first":True,"classical_neural_inference":False,"full_answer_joint_quantum_circuit":False,"physical_qpu":False,"teacher":report.get("teacher"),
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
