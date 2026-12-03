#!/usr/bin/env python3
"""Train and evaluate the full 24-mixer QCeNN hybrid in one isolated run."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CONFIGS=["baseline","qcenn-6","hybrid-initial-all","hybrid-trained-full","hybrid-trained-delta","hybrid-trained-all"]
TASKS=["mmlu-pro","piqa","mmmlu-de","gpqa"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def pct(v):
    return "—" if v is None else f"{100*v:.2f}%"


def num(v):
    return "—" if v is None else f"{v:.5f}"


def summarize(root,state):
    t=read(root/"training"/"report.json")
    e=read(root/"evaluation"/"report.json")
    summary={"run":state,"model_revision":t.get("revision"),"training":t,
             "evaluation":e,"measured_quantum_circuits":0}
    write(root/"summary.json",summary)
    lines=["# Qwen3.5 QCeNN-24 hybrid study","",f"Status: **{state['status']}**",
        f"Error: {state.get('error','none')}",f"Model revision: {t.get('revision','—')}",
        f"Trainable adapter parameters: {t.get('trainable_parameters','—')}",
        "All six full-attention and eighteen gated-delta cores are replaced in hybrid-all.",
        "Classical differentiable emulation; frozen backbone; no measured quantum circuits.","",
        "## Stages","","| Stage | Status | Seconds |","|---|---|---:|"]
    for name,r in state["stages"].items():
        lines.append(f"| {name} | {r['status']} | {r.get('seconds',0):.1f} |")
    lines+=["","## Validation and training",
        f"Selected checkpoint: {t.get('selected_checkpoint',{}).get('stage','—')}",
        f"Completed optimizer steps: {t.get('completed_steps',{})}",
        f"Phase learning rates: {t.get('phase_learning_rates',{})}","",
        "| Phase | Step | KL | Delta NLL | Agreement |","|---|---:|---:|---:|---:|"]
    for row in t.get("history",[]):
        lines.append("| "+" | ".join([row["stage"],str(row["step"]),num(row["validation_kl"]),
            num(row["validation_delta_nll"]),pct(row["validation_agreement"])])+" |")
    lines+=["","Compare full-only phase with full-only phase, and all-mixer phases with all-mixer phases.",
        "Best checkpoint selected using WikiText validation, not test or benchmark answers.","",
        "## Held-out WikiText-2","","| Configuration | NLL | PPL | Delta NLL | Agreement | KL |","|---|---:|---:|---:|---:|---:|"]
    for name,r in e.get("language_model",{}).get("summary",{}).items():
        lines.append("| "+" | ".join([name,num(r["nll"]),num(r["perplexity"]),num(r["delta_nll"]),
            pct(r["top1_agreement"]),num(r["mean_kl_teacher_to_candidate"])])+" |")
    lines+=["","## FastEval accuracy","","| Dataset | Status | "+" | ".join(CONFIGS)+" |",
        "|---|---|"+ "|".join(["---:"]*len(CONFIGS))+"|"]
    for task in TASKS:
        d=e.get("datasets",{}).get(task,{})
        scores=d.get("summary",{})
        lines.append("| "+" | ".join([task,d.get("status","MISSING"),*[pct(scores.get(c,{}).get("accuracy")) for c in CONFIGS]])+" |")
    lines+=["","Scores use zero-shot answer-letter likelihood; 50 questions/task by default.",
        "GPQA requires authorized access. Missing tasks are not scored zero.","","## Prompt generation",""]
    for name,r in e.get("generation",{}).items():
        lines.extend([f"### {name}","",r["prompt"],"",r["response"],""])
    lines+=["## Limitations","","The new signed multi-bit attention and independent delta recurrence are classical algorithms",
        "designed for quantum-compatible research. Per-vector scales, dense adapters, matrix state,",
        "triangular solve, value aggregation and all other pretrained blocks remain classical.",
        "No circuit mapping or QPU validation for these new kernels is implemented.",
        "No KV/recurrent cache support in the new kernel. A short benchmark is exploratory.",
        "Convergence and quality recovery are measured outcomes, not guaranteed."]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",default="0")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--revision",default="2fc06364715b967f1860aea9cf38778875588b17")
    p.add_argument("--bits",type=int,choices=[2,3,4,8],default=4)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--full-steps",type=int,default=2000)
    p.add_argument("--delta-steps",type=int,default=3000)
    p.add_argument("--joint-steps",type=int,default=5000)
    p.add_argument("--train-windows",type=int,default=4096)
    p.add_argument("--val-windows",type=int,default=64)
    p.add_argument("--seq-len",type=int,default=128)
    p.add_argument("--lr-start",type=float,default=.01)
    p.add_argument("--lr-end",type=float,default=.0005)
    p.add_argument("--delta-lr-start",type=float,default=.1)
    p.add_argument("--delta-lr-end",type=float,default=.005)
    p.add_argument("--delta-lr-power",type=float,default=1.5,
                   help="Cosine progress exponent; >1 delays DeltaNet LR decay")
    p.add_argument("--eval-every",type=int,default=250)
    p.add_argument("--patience",type=int,default=5)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--lm-test-windows",type=int,default=64)
    p.add_argument("--generate",type=int,default=512)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--gpqa-csv")
    p.add_argument("--benchmark-manifest")
    p.add_argument("--output-dir")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--include-checkpoint",action="store_true")
    a=p.parse_args()
    if a.smoke:
        a.full_steps=a.delta_steps=a.joint_steps=2
        a.train_windows=a.val_windows=a.limit=a.lm_test_windows=2
        a.seq_len=16; a.generate=8; a.eval_every=1; a.patience=0
    if min(a.threads,a.rank,a.full_steps,a.delta_steps,a.joint_steps,a.train_windows,
           a.val_windows,a.eval_every,a.limit,a.lm_test_windows)<1 or a.seq_len<2 or a.generate<0 or a.patience<0 or not 0<a.lr_end<=a.lr_start or not 0<a.delta_lr_end<=a.delta_lr_start<math.inf or not 0<a.delta_lr_power<math.inf:
        p.error("Invalid experiment budget")
    root=Path(a.output_dir or ROOT/"results"/("qwen35-hybrid-"+datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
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
    state={"status":"RUNNING","configuration":vars(a),"stages":{},"started":datetime.now().isoformat()}
    def update():
        write(root/"status.json",state)
        summarize(root,state)
    def stage(name,command):
        row={"status":"RUNNING","command":command}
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
            if rc==0 and name in {"training","evaluation"}:
                row["status"]=read(root/name/"report.json").get("status","MISSING_REPORT")
            if rc or row["status"] not in {"COMPLETE","PARTIAL"}:
                raise RuntimeError(f"{name} failed; see stage log")
        except BaseException:
            row["status"]="FAILED"
            raise
        finally:
            row["seconds"]=time.monotonic()-start
            update()
            print("END",name,row["status"],flush=True)
    print("Study directory:",root,flush=True)
    update()
    py=sys.executable
    common=["--device","cuda","--threads",str(a.threads),"--revision",a.revision,"--seed",str(a.seed)]
    try:
        stage("preflight",[py,"-c","import torch,transformers,huggingface_hub,pyarrow; import qcenn_qml.qwen35_hybrid; assert torch.cuda.is_available(); print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(0))"])
        stage("unit-tests",[py,"-m","pytest","-q","tests/test_qwen35_hybrid.py","tests/test_qwen35_fast_eval.py"])
        train=[py,"-u","-m","qcenn_qml.qwen35_hybrid"]+common
        for key in ("bits","rank","full_steps","delta_steps","joint_steps","train_windows","val_windows","seq_len","lr_start","lr_end","delta_lr_start","delta_lr_end","delta_lr_power","eval_every","patience"):
            train+=["--"+key.replace("_","-"),str(getattr(a,key))]
        stage("training",train+["--output-dir",str(root/"training")])
        ev=[py,"-u","-m","qcenn_qml.qwen35_fast_eval","eval"]+common+[
            "--hybrid-only","--hybrid-initial",str(root/"training"/"initial.pt"),
            "--hybrid-checkpoint",str(root/"training"/"trained.pt"),"--limit",str(a.limit),
            "--tasks",",".join(TASKS),"--lm-test-windows",str(a.lm_test_windows),
            "--lm-seq-len",str(a.seq_len),"--generate",str(a.generate),
            "--generation-configs",",".join(CONFIGS),"--output-dir",str(root/"evaluation")]
        if a.gpqa_csv:
            ev+=["--gpqa-csv",str(Path(a.gpqa_csv).resolve())]
        if a.benchmark_manifest:
            ev+=["--benchmark-manifest",str(Path(a.benchmark_manifest).resolve())]
        stage("evaluation",ev)
        state["status"]="COMPLETE" if all(r["status"]=="COMPLETE" for r in state["stages"].values()) else "PARTIAL"
    except BaseException as e:
        state["status"]="INTERRUPTED" if isinstance(e,KeyboardInterrupt) else "FAILED"
        state["error"]=str(e)
        print("ERROR",str(e),flush=True)
    finally:
        state["finished"]=datetime.now().isoformat()
        update()
        target=root/"research-results.zip"
        with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob("*")):
                if path.is_file() and (path.suffix in {".json",".md",".log"} or (a.include_checkpoint and path.name=="trained.pt")):
                    z.write(path,path.relative_to(root))
        print("STATUS",state["status"],"REPORT",root/"REPORT.md","ARCHIVE",target,flush=True)
    return 0 if state["status"]=="COMPLETE" else 2 if state["status"]=="PARTIAL" else 1


if __name__=="__main__":
    sys.exit(main())
