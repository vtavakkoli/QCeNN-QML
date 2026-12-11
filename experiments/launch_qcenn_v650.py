#!/usr/bin/env python3
"""V6.5 bounded progressive conversion launcher. No native fallback."""
import argparse, fcntl, hashlib, json, math, os, shutil, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/run_qcenn_v650.py"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval","supergpqa","mmlu-prox-de")
REFERENCE_SHA = "5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f"
REFERENCE_RUN = "qwen35-hybrid-20261203-211247/training/trained.pt"
CACHE_VERSION = "qcenn-v6.5.0-progressive"
MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p); t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2)+"\n"); t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()


def discover_teacher(results_dirs, expected_sha):
    results_dirs = tuple(dict.fromkeys(directory.resolve() for directory in results_dirs))
    candidates = [directory / REFERENCE_RUN for directory in results_dirs]
    for directory in results_dirs:
        candidates.extend(sorted(directory.glob("*/training/trained.pt")))
        candidates.extend(sorted(directory.glob("*/model/trained.pt")))
    checked = set()
    for candidate in candidates:
        path = candidate.resolve()
        if path in checked or not path.is_file():
            continue
        checked.add(path)
        if sha(path) == expected_sha:
            return path
    searched = ", ".join(map(str, results_dirs))
    raise RuntimeError(
        f"No hybrid teacher checkpoint with SHA-256 {expected_sha} found under {searched}. "
        "Pass --teacher-checkpoint /path/to/trained.pt or --prepared-from /path/to/cache."
    )


def resolve_inputs(args, root):
    teacher = Path(args.teacher_checkpoint).resolve() if args.teacher_checkpoint else None
    cache = Path(args.prepared_from).resolve() if args.prepared_from else None
    if teacher is not None:
        if not teacher.is_file():
            raise RuntimeError(f"Hybrid teacher checkpoint is missing: {teacher}")
        if sha(teacher) != args.teacher_sha:
            raise RuntimeError(f"Hybrid teacher checkpoint SHA-256 mismatch: {teacher}")
    elif cache is None:
        teacher = discover_teacher((Path.cwd() / "results", ROOT / "results", root.parent), args.teacher_sha)
    if cache is None and args.chat_file and not Path(args.chat_file).is_file():
        raise RuntimeError(f"Chat data file is missing: {Path(args.chat_file).resolve()}")
    if cache is not None:
        meta = read(cache / "cache.json")
        if not isinstance(meta, dict):
            raise RuntimeError(f"Prepared cache metadata must be a JSON object: {cache}")
        for key, expected in {
            "version": CACHE_VERSION,
            "model": MODEL,
            "revision": REVISION,
            "teacher_sha256": args.teacher_sha,
            "context": args.context,
        }.items():
            if meta.get(key) != expected:
                raise RuntimeError(f"Prepared cache {key} mismatch: {cache}")
        if not isinstance(meta.get("max_memory"), int) or meta["max_memory"] < max(args.qubits):
            raise RuntimeError(f"Prepared cache does not support requested memory width: {cache}")
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if not (cache / "tokenizer" / name).is_file():
                raise RuntimeError(f"Prepared cache is missing tokenizer/{name}: {cache}")
        if sha(cache / "cache.pt") != meta.get("cache_sha256"):
            raise RuntimeError(f"Prepared cache SHA-256 mismatch: {cache}")
    return {
        "teacher_checkpoint": str(teacher) if teacher else None,
        "teacher_sha256": args.teacher_sha,
        "prepared_from": str(cache) if cache else None,
    }


def allocate_gpus(count, leases):
    probe = (
        "import torch,json; print(json.dumps("
        '[str(getattr(torch.cuda.get_device_properties(i),"uuid","")) '
        "for i in range(torch.cuda.device_count())]))"
    )
    devices = json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True, timeout=60))
    if len(devices) < count:
        raise RuntimeError(f"Requested {count} GPUs, but PyTorch sees {len(devices)}")
    uuids = devices[:count]
    if any(not uuid.startswith("GPU-") for uuid in uuids):
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True, timeout=15,
        )
        table = dict(tuple(value.strip() for value in line.split(",")) for line in rows.splitlines())
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        indices = visible.split(",") if visible is not None else list(table)
        uuids = [table.get(index.strip(), index.strip()) for index in indices[:count]]
    if len(set(uuids)) != count or any(not uuid.startswith("GPU-") for uuid in uuids):
        raise RuntimeError("Could not map allocated CUDA devices to distinct GPU UUIDs")
    for uuid in sorted(uuids):
        lease = (Path("/tmp") / f"qcenn-v633-{uuid}.lock").open("a")
        leases.append(lease)
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"GPU lease is already held: {uuid}") from exc
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    busy = {line.split(",")[0].strip() for line in active.splitlines()}.intersection(uuids)
    if busy:
        raise RuntimeError("GPUs already running compute processes: " + ", ".join(sorted(busy)))
    return uuids


def complete_conversion(row, cache_sha):
    stages = row["stages"]
    return (
        row["status"] == "COMPLETE_CANDIDATE"
        and row["cache_sha256"] == cache_sha
        and len(stages) == 26
        and all(
            stage["stage"] == index
            and stage["replaced_decoder_layers"] == min(index, 24)
            and stage["remaining_teacher_decoder_layers"] == max(0, 24 - index)
            and stage["teacher_bridge"] is (index < 25)
            for index, stage in enumerate(stages)
        )
    )


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--root",default="results/qcenn-v650")
    p.add_argument("--teacher-checkpoint", help="Hybrid checkpoint path. If omitted, search local results by SHA-256.")
    p.add_argument("--teacher-sha",default=REFERENCE_SHA)
    p.add_argument("--prepared-from"); p.add_argument("--chat-file")
    p.add_argument("--preflight", action="store_true", help="Verify inputs and exit without allocating GPUs or writing a run.")
    p.add_argument("--gpus",type=int,default=8); p.add_argument("--cpus",type=int,default=1000)
    p.add_argument("--qubits",type=int,nargs="+",default=[6,8]); p.add_argument("--replicates",type=int,default=4)
    p.add_argument("--examples",type=int,default=128); p.add_argument("--validation",type=int,default=32); p.add_argument("--context",type=int,default=16)
    p.add_argument("--max-length",type=int,default=256); p.add_argument("--targets-per-example",type=int,default=3); p.add_argument("--all-targets",action="store_true"); p.add_argument("--topk",type=int,default=4)
    p.add_argument("--stage-steps",type=int,default=16); p.add_argument("--final-steps",type=int,default=128); p.add_argument("--batch",type=int,default=32)
    p.add_argument("--lr",type=float,default=.003); p.add_argument("--distill-weight",type=float,default=.5)
    p.add_argument("--max-stage-delta",type=float,default=.15); p.add_argument("--max-teacher-delta",type=float,default=.3); p.add_argument("--strict-stages",action="store_true")
    p.add_argument("--eval-context",type=int,default=64); p.add_argument("--limit",type=int,default=50); p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--skip-teacher-eval",action="store_true"); p.add_argument("--max-benchmark-drop",type=float,default=.02)
    p.add_argument("--verify-threads",type=int,default=32); p.add_argument("--aer-method",choices=("statevector","matrix_product_state"),default="statevector")
    p.add_argument("--timeout",type=int,default=3600); p.add_argument("--total-timeout",type=int,default=10800); p.add_argument("--full-aer",action="store_true")
    a=p.parse_args()
    a.teacher_sha = a.teacher_sha.lower()
    if len(a.teacher_sha) != 64 or any(c not in "0123456789abcdef" for c in a.teacher_sha):
        p.error("--teacher-sha must be a SHA-256 hex digest")
    if not 1<=a.gpus<=8 or len(set(a.qubits))!=len(a.qubits) or any(not 3<=q<=10 for q in a.qubits):
        p.error("Request 1–8 GPUs and distinct widths of 3–10 memory qubits")
    if min(a.replicates, a.cpus, a.timeout, a.total_timeout, a.examples, a.validation,
           a.context, a.max_length, a.targets_per_example, a.topk, a.stage_steps,
           a.final_steps, a.batch, a.eval_context, a.limit) < 1:
        p.error("Resource, data and training budgets must be positive")
    if not 0 <= a.distill_weight <= 1 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Invalid learning rate or distillation weight")
    if len(set(a.tasks)) != len(a.tasks):
        p.error("--tasks must list each benchmark once")
    root = Path(a.root).resolve()
    if a.preflight:
        try:
            inputs = resolve_inputs(a, root)
        except (OSError, ValueError, RuntimeError) as exc:
            p.exit(1, f"Preflight failed: {exc}\n")
        print(json.dumps({"status": "READY", **inputs}, indent=2))
        return
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.exit(1, f"Run path already exists: {root}. Choose a fresh --root.\n")
    report_path = root / "pipeline-report.json"
    report = {"status": "STARTING", "phase": "preflight", "stages": {}, "configuration": vars(a)}
    dump(report_path, report)
    running = []
    leases = []
    start = time.monotonic()
    deadline = start + a.total_timeout
    def interrupt(sig,frame): raise KeyboardInterrupt("Signal "+str(sig))
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,interrupt)
    def spawn(name,args,slot):
        env=dict(os.environ,PYTHONPATH=str(ROOT/"src")+":"+str(ROOT/"scripts"),TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        mask=cpus[slot*len(cpus)//a.gpus:(slot+1)*len(cpus)//a.gpus]
        env["CUDA_VISIBLE_DEVICES"]=uuids[slot] if name!="verify" else ""
        threads=min(a.verify_threads,len(mask)) if name=="verify" else min(8,len(mask))
        if name=="verify": env["OMP_NUM_THREADS"]=str(threads)
        cmd=["taskset","-c",",".join(map(str,mask)),sys.executable,"-u",str(SCRIPT),*map(str,args),"--root",str(root),"--threads",str(threads)]
        with (root/(name+".log")).open("w") as f: proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        row=(name,proc,min(deadline,time.monotonic()+a.timeout)); running.append(row)
        print("START",name,proc.pid,slot,flush=True); return row
    def stage(name,jobs,partial=False):
        report["phase"] = name
        dump(report_path, report)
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
        report["stages"][name]=time.monotonic()-tick; dump(report_path,report); return failed
    try:
        inputs = resolve_inputs(a, root)
        report.update(inputs=inputs, phase="allocation")
        dump(report_path, report)
        cpus = sorted(os.sched_getaffinity(0))[:a.cpus]
        if len(cpus) < a.gpus:
            raise RuntimeError(f"Need at least one CPU per GPU; got {len(cpus)} CPUs for {a.gpus} GPUs")
        uuids = allocate_gpus(a.gpus, leases)
        report.update(status="RUNNING", allocated_cpu_slots=len(cpus), allocated_gpu_uuids=uuids)
        dump(report_path, report)
        teacher = inputs["teacher_checkpoint"]
        if inputs["prepared_from"]:
            report["phase"] = "prepare"
            dump(report_path, report)
            src = Path(inputs["prepared_from"])
            for n in ("cache.json","cache.pt"): shutil.copyfile(src/n,root/n)
            shutil.copytree(src/"tokenizer",root/"tokenizer"); report["stages"]["prepare"]=0.
        else:
            args=["prepare","--teacher-checkpoint",teacher,"--teacher-sha",a.teacher_sha,
                  "--examples",a.examples,"--validation",a.validation,"--context",a.context,"--max-memory",max(a.qubits),
                  "--max-length",a.max_length,"--targets-per-example",a.targets_per_example,"--topk",a.topk]
            if a.chat_file: args+=["--chat-file",str(Path(a.chat_file).resolve())]
            if a.all_targets: args.append("--all-targets")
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
        if any(not complete_conversion(r, meta["cache_sha256"]) for r in rows): raise RuntimeError("Incomplete conversion")
        q=min(a.qubits,key=lambda q:sum(r["final_nll"] for r in rows if r["qubits"]==q)/a.replicates)
        best=min((r for r in rows if r["qubits"]==q),key=lambda r:r["final_nll"])
        dump(root/"selection.json",{**best,"selection_rule":"minimum mean final validation NLL by width, best validation seed","all_trials":rows})
        stage("export",[("export",["export","--device","cpu"])])
        v=["verify","--device","cpu","--aer-method",a.aer_method]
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
        if teacher and not a.skip_teacher_eval:
            jobs=[("teacher-"+t,["teacher-eval","--task",t,"--teacher-checkpoint",teacher,"--limit",a.limit,"--eval-context",a.eval_context]) for t in a.tasks if tasks[t].get("status")=="COMPLETE_DIAGNOSTIC"]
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
        report.update(status=status, phase="complete")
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
        report["wall_seconds"]=time.monotonic()-start; dump(report_path,report)
        print("STATUS",report["status"],flush=True)
if __name__=="__main__": main()
