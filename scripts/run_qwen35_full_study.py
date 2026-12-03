#!/usr/bin/env python3
"""Sequential Qwen3.5 research study; run with the existing CUDA environment."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
TASKS=("mmlu-pro","piqa","mmmlu-de","gpqa")
CONFIGS=("baseline","qcenn-1","qcenn-4","qcenn-5","qcenn-6","trained-6")


def read(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def pct(v):
    return "—" if v is None else f"{100*v:.2f}%"


def num(v):
    return "—" if v is None else f"{v:.5f}"


def summarize(root,state):
    before=read(root/"before"/"report.json")
    train=read(root/"training"/"report.json")
    after=read(root/"after"/"report.json")
    summary={"status":state["status"],"stages":state["stages"],
        "model_revision":before.get("revision") or train.get("revision"),
        "benchmarks":{},"language_model":{"before":before.get("language_model",{}),"after":after.get("language_model",{})},
        "training":{"history":train.get("history",[]),"best_validation":train.get("best_validation"),
                    "trainable_parameters":train.get("trainable_parameters")},
        "prompt_responses":{"before":before.get("generation",{}),"after":after.get("generation",{})},
        "classical_probability_emulation":True,"measured_quantum_circuits":0}
    lines=["# Integrated Qwen3.5 QCeNN study","",f"Status: **{state['status']}**",
        f"Model revision: {summary['model_revision']}",
        f"Diagnostic smoke only: {state['configuration']['smoke']}",
        f"Error: {state.get('error','none')}","",
        "Classical circuit-probability emulation; frozen Qwen weights; no measured quantum circuits.","",
        "## Stages","","| Stage | Status | Exit code | Seconds |","|---|---|---:|---:|"]
    for name,r in state["stages"].items():
        lines.append(f"| {name} | {r['status']} | {r.get('exit_code','—')} | {r.get('seconds',0):.1f} |")
    lines+=["","## Paired benchmark accuracy","","| Dataset | Before/after | Baseline | QCeNN-1 | QCeNN-4 | QCeNN-5 | QCeNN-6 | Trained-6 | Gain (pp) |","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        b=before.get("datasets",{}).get(task,{})
        a=after.get("datasets",{}).get(task,{})
        bs,ass=b.get("summary",{}),a.get("summary",{})
        scores=ass if a.get("status")=="COMPLETE" else bs
        t=ass.get("trained-6",{}).get("accuracy")
        u=ass.get("qcenn-6",{}).get("accuracy")
        delta=(t-u)*100 if t is not None and u is not None else None
        matched=bool(b.get("manifest")) and b.get("manifest")==a.get("manifest") and before.get("revision")==after.get("revision")
        summary["benchmarks"][task]={"before_status":b.get("status"),"after_status":a.get("status"),
            "before_after_manifest_match":matched,"before":bs,"after":ass,"trained_vs_untrained_pp":delta,
            "before_error":b.get("error"),"after_error":a.get("error")}
        status=f"{b.get('status','MISSING')}/{a.get('status','MISSING')}"
        acc=[pct(scores.get(c,{}).get("accuracy")) for c in CONFIGS]
        lines.append("| "+" | ".join([task,status,*acc,"—" if delta is None else f"{delta:+.2f}"])+" |")
    lines+=["","Gain compares trained and untrained six-layer candidates within the same after run.",
        "Missing datasets are not scored as zero. See summary.json for errors and manifest checks.",
        "Small zero-shot answer-letter samples, not official full leaderboard scores.","",
        "## Held-out WikiText-2 test","","| Configuration | NLL | Perplexity | Delta NLL | Agreement | KL |","|---|---:|---:|---:|---:|---:|"]
    lm=after.get("language_model",{}).get("summary") or before.get("language_model",{}).get("summary",{})
    for name,r in lm.items():
        lines.append("| "+" | ".join([name,num(r.get("nll")),num(r.get("perplexity")),num(r.get("delta_nll")),pct(r.get("top1_agreement")),num(r.get("mean_kl_teacher_to_candidate"))])+" |")
    lines+=["","## Training convergence","","| Step | Validation KL | Delta NLL | Agreement |","|---:|---:|---:|---:|"]
    for r in train.get("history",[]):
        lines.append("| "+" | ".join([str(r["step"]),num(r.get("validation_kl")),num(r.get("validation_delta_nll")),pct(r.get("validation_agreement"))])+" |")
    best=train.get("best_validation") or {}
    lines+=["",f"Best validation step: {best.get('step','—')}. Selected by validation KL.","",
        "## Prompt generation",""]
    for name,r in (after.get("generation") or before.get("generation",{})).items():
        lines.extend([f"### {name}","",r.get("prompt",""),"",r.get("response",""),""])
    lines+=["## Limitations","","Training calibrates head temperatures, not full model weights.",
        "No physical QPU, measured circuit sampling, or speedup claim. Shot-mode calibration transfer is not included.",
        "Only six full-attention kernels are targeted; 18 Gated DeltaNet layers remain native.",
        "Use fresh independent examples for final scientific claims."]
    write(root/"summary.json",summary)
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",default="0")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--steps",type=int,default=256)
    p.add_argument("--train-windows",type=int,default=128)
    p.add_argument("--val-windows",type=int,default=16)
    p.add_argument("--seq-len",type=int,default=128)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--lm-test-windows",type=int,default=64)
    p.add_argument("--generate",type=int,default=128)
    p.add_argument("--eval-every",type=int,default=16)
    p.add_argument("--lr",type=float,default=.02)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--revision")
    p.add_argument("--gpqa-csv")
    p.add_argument("--prompt",default="A robot must move a fragile glass across a table without breaking it. Explain three steps and why each is necessary.")
    p.add_argument("--output-dir")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if min(a.threads,a.steps,a.train_windows,a.val_windows,a.limit,a.lm_test_windows,a.eval_every,a.generate)<1 or a.seq_len<2 or a.lr<=0:
        p.error("Invalid experiment budget")
    if a.smoke:
        a.steps=a.train_windows=a.val_windows=a.limit=a.lm_test_windows=2
        a.seq_len=16; a.generate=8; a.eval_every=1
    root=Path(a.output_dir or ROOT/"results"/("qwen35-study-"+datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):
        p.error("Output directory must be empty")
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=a.gpu,PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",QCENN_THREADS=str(a.threads),
        PYTHONPATH=str(ROOT/"src")+os.pathsep+env.get("PYTHONPATH",""))
    if not env.get("TMPDIR"):
        tmp=ROOT/".cache"/"tmp"; tmp.mkdir(parents=True,exist_ok=True)
        env["TMPDIR"]=str(tmp)
    env.setdefault("HF_HOME",str(Path.home()/".cache"/"huggingface"))
    state={"status":"RUNNING","started":datetime.now().isoformat(),"configuration":vars(a),"stages":{}}
    def update():
        write(root/"status.json",state)
        summarize(root,state)
    def stage(name,command):
        row={"status":"RUNNING","command":command,"started":datetime.now().isoformat()}
        state["stages"][name]=row
        update()
        start=time.monotonic()
        print("START",name,flush=True)
        try:
            with (root/f"{name}.log").open("w",encoding="utf-8") as log:
                with subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,text=True,errors="replace",bufsize=1) as proc:
                    try:
                        for line in proc.stdout:
                            log.write(line); log.flush()
                            print(f"[{name}] {line}",end="",flush=True)
                    except BaseException:
                        proc.terminate()
                        raise
                    rc=proc.wait()
            row.update(status="COMPLETE" if rc==0 else "FAILED",exit_code=rc)
            if rc==0 and name in {"before","training","after"}:
                row["status"]=read(root/name/"report.json").get("status","MISSING_REPORT")
            return rc==0 and row["status"] in {"COMPLETE","PARTIAL"}
        finally:
            row["seconds"]=time.monotonic()-start
            update()
            print("END",name,row["status"],flush=True)
    py=sys.executable
    base=[py,"-u","-m","qcenn_qml.qwen35_fast_eval"]
    common=["--device","cuda","--threads",str(a.threads),"--seed",str(a.seed)]
    opts=["--limit",str(a.limit),"--tasks",",".join(TASKS),"--generate",str(a.generate),
          "--prompt",a.prompt,"--lm-test-windows",str(a.lm_test_windows),"--lm-seq-len",str(a.seq_len)]
    if a.gpqa_csv:
        opts+=["--gpqa-csv",str(Path(a.gpqa_csv).resolve())]
    print("Study directory:",root,flush=True)
    update()
    try:
        preflight="import torch,transformers,huggingface_hub,pyarrow,qiskit,qiskit_aer; import qcenn_qml.qwen35_fast_eval; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__,transformers.__version__,huggingface_hub.__version__,torch.cuda.get_device_name(0)); x=torch.ones((8,8),device='cuda'); print((x@x).sum().item())"
        if not stage("preflight",[py,"-c",preflight]):
            raise RuntimeError("Preflight failed")
        if not stage("unit-tests",[py,"-m","pytest","-q","tests/test_qwen35_fast_eval.py"]):
            raise RuntimeError("Unit tests failed; inspect log")
        rev=["--revision",a.revision] if a.revision else []
        ok=stage("before",base+["eval"]+common+rev+opts+["--output-dir",str(root/"before")])
        b=read(root/"before"/"report.json")
        if not ok or not b.get("revision"):
            raise RuntimeError("Initial evaluation failed or missing revision")
        rev=["--revision",b["revision"]]
        ok=stage("training",base+["train"]+common+rev+[
            "--steps",str(a.steps),"--train-windows",str(a.train_windows),"--val-windows",str(a.val_windows),
            "--seq-len",str(a.seq_len),"--eval-every",str(a.eval_every),"--lr",str(a.lr),
            "--output-dir",str(root/"training")])
        if not ok or not (root/"training"/"calibration.json").is_file():
            raise RuntimeError("Calibration did not complete")
        ok=stage("after",base+["eval"]+common+rev+opts+[
            "--calibration",str(root/"training"/"calibration.json"),
            "--benchmark-manifest",str(root/"before"/"report.json"),
            "--output-dir",str(root/"after")])
        if not ok:
            raise RuntimeError("Post-training evaluation failed")
        state["status"]="COMPLETE" if all(r["status"]=="COMPLETE" for r in state["stages"].values()) else "PARTIAL"
    except BaseException as e:
        state["status"]="INTERRUPTED" if isinstance(e,KeyboardInterrupt) else "FAILED"
        state["error"]=str(e)
        print("STUDY",state["status"],str(e),flush=True)
    finally:
        state["finished"]=datetime.now().isoformat()
        update()
        target=root/"research-results.zip"
        with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix in {".json",".md",".log"}:
                    z.write(path,path.relative_to(root))
        print("STATUS",state["status"],"REPORT",root/"REPORT.md","ARCHIVE",target,flush=True)
    return 0 if state["status"]=="COMPLETE" else 2 if state["status"]=="PARTIAL" else 1


if __name__=="__main__":
    sys.exit(main())
