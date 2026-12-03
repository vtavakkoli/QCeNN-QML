"""Evaluation-only QCeNN-24 reference checkpoint and optional Hugging Face upload.

No optimizer, backward pass, training or checkpoint modification.
Run using the existing working Qwen CUDA environment.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
import zipfile

from qcenn_qml.qwen35_attention import save_report
from qcenn_qml.qwen35_fast_eval import (
    LETTERS, load_model, logits, check_calls, sampled_questions, sha256,
    dataset_files, read_rows, WIKITEXT_REVISION,
)
from qcenn_qml.qwen35_hybrid import load_bank, hybrid_kernel

ROOT=Path(__file__).resolve().parent
if not (ROOT/"src"/"qcenn_qml").is_dir():
    ROOT=ROOT.parent
REFERENCE_SHA="5be475f4739af8279fa0aa5d34766fe3493f68b70a1616b01491749d18940b0f"
REFERENCE_REV="2fc06364715b967f1860aea9cf38778875588b17"
CONFIGS=("native-qwen","qcenn24-reference")
# Official author repositories. Regexes match only the declared split/config.
SOURCES={
    "mmlu-redux-ok":("edinburgh-dawg/mmlu-redux-2.0",r"[^/]+/data-.*\.arrow","test; error_type=ok only"),
    "ceval":("ceval/ceval-exam",r"[^/]+/val-.*\.parquet","labelled validation"),
    "supergpqa":("m-a-p/SuperGPQA",r"SuperGPQA-all\.jsonl","published evaluation corpus (train-named split)"),
    "mmlu-prox-de":("li-lab/MMLU-ProX",r"de/test-.*\.parquet","German test"),
    "mmlu-prox-fr":("li-lab/MMLU-ProX",r"fr/test-.*\.parquet","French test"),
    "mmlu-prox-zh":("li-lab/MMLU-ProX",r"zh/test-.*\.parquet","Chinese test"),
    "include-de":("CohereLabs/include-lite-44",r"German/test-.*\.parquet","German test, lite"),
    "include-fa":("CohereLabs/include-lite-44",r"Persian/test-.*\.parquet","Persian test, lite"),
    "include-fr":("CohereLabs/include-lite-44",r"French/test-.*\.parquet","French test, lite"),
    "global-piqa-de":("mrlbenchmarks/global-piqa-parallel",r"data/parallel_deu_latn\.tsv","German parallel"),
    "global-piqa-zh":("mrlbenchmarks/global-piqa-parallel",r"data/parallel_cmn_hans\.tsv","Chinese parallel"),
    "hmmt-feb25":("MathArena/hmmt_feb_2025",r"data/train-.*\.parquet","published contest"),
    "hmmt-nov25":("MathArena/hmmt_nov_2025",r"data/train-.*\.parquet","published contest"),
    "ifeval":("google/IFEval",r"ifeval_input_data\.jsonl","published prompts"),
    "mmmlu-fr":("openai/MMMLU",r"test/mmlu_FR-FR\.csv","French test"),
    "mmmlu-es":("openai/MMMLU",r"test/mmlu_ES-LA\.csv","Spanish test"),
}
OLD=("mmlu-pro","piqa","mmmlu-de","gpqa")
DEFAULT=OLD+tuple(SOURCES)
GEN_TASKS={"hmmt-feb25","hmmt-nov25","ifeval"}
PROMPTS=[
    "A robot must move a fragile glass across a table without breaking it. Explain three steps and why each is necessary.",
    "A train travels 120 km in 90 minutes. Calculate its average speed in km/h and explain.",
    "Write a Python function that returns the first duplicate in a list, or None if no duplicate exists.",
    "Explain why the sky appears blue during the day in simple language.",
    "Erkläre in drei kurzen Sätzen den Unterschied zwischen einem klassischen und einem Quantencomputer.",
    "Explique en français pourquoi les saisons changent.",
    "Write exactly three bullet points explaining how to protect a database from unauthorized access.",
    "All A are B; no B are C. Can any A be C? Explain.",
    "What is the difference between precision and recall in machine learning?",
    "Summarize in one sentence why a battery powers a circuit.",
]


def raw_rows(repo,pattern,split):
    from huggingface_hub import HfApi,hf_hub_download
    info=HfApi().dataset_info(repo)
    revision=info.sha
    if not revision:
        raise RuntimeError("Dataset revision unresolved")
    names=sorted(x.rfilename for x in info.siblings if re.fullmatch(pattern,x.rfilename))
    if not names:
        raise RuntimeError(f"No files match {pattern} in {repo}@{revision}")
    rows=[]; files=[]
    for name in names:
        path=Path(hf_hub_download(repo,name,repo_type="dataset",revision=revision))
        files.append({"name":name,"sha256":sha256(path)})
        if path.suffix==".arrow":
            import pyarrow as pa
            import pyarrow.ipc as ipc
            with pa.memory_map(str(path),"r") as f:
                try:
                    data=ipc.open_stream(f).read_all().to_pylist()
                except pa.ArrowInvalid:
                    f.seek(0)
                    data=ipc.open_file(f).read_all().to_pylist()
        elif path.suffix==".jsonl":
            data=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        elif path.suffix==".tsv":
            with path.open(encoding="utf-8-sig",newline="") as f:
                data=list(csv.DictReader(f,delimiter="\t"))
        else:
            data=read_rows([path])
        for i,row in enumerate(data):
            rows.append((f"{name}:{i}",row))
    return rows,{"repo":repo,"revision":revision,"split":split,"files":files}


def new_mc(task,row,key):
    if task=="mmlu-redux-ok":
        if row["error_type"]!="ok":
            return None
        q,choices,gold=row["question"],row["choices"],int(row["answer"])
    elif task=="ceval":
        q,choices,gold=row["question"],[row[x] for x in "ABCD"],LETTERS.index(row["answer"].strip().upper())
    elif task=="supergpqa":
        q,choices,gold=row["question"],row["options"],LETTERS.index(row["answer_letter"].strip().upper())
    elif task.startswith("mmlu-prox"):
        q,choices,gold=row["question"],[row[f"option_{i}"] for i in range(10)],int(row["answer_index"])
        # Some questions have fewer than ten choices; preserve original index.
        keep=[i for i,c in enumerate(choices) if isinstance(c,str) and c.strip() and c.strip().upper()!="N/A"]
        if gold not in keep:
            raise ValueError(f"Gold missing from choices: {key}")
        choices,gold=[choices[i] for i in keep],keep.index(gold)
    elif task.startswith("include"):
        q,choices,gold=row["question"],row["choices"],int(row["answer"])
    elif task.startswith("global-piqa"):
        q,choices,gold=row["prompt"],[row[f"solution{i}"] for i in range(4)],int(row["label"])
    elif task.startswith("mmmlu"):
        q,choices,gold=row["Question"],[row[x] for x in "ABCD"],LETTERS.index(row["Answer"].strip().upper())
    else:
        raise ValueError(task)
    if not isinstance(q,str) or not q.strip() or not 2<=len(choices)<=26 or not 0<=gold<len(choices):
        raise ValueError(f"Invalid MC item {task}/{key}")
    if any(not isinstance(c,str) or not c.strip() for c in choices):
        raise ValueError(f"Invalid choice {task}/{key}")
    return {"id":key,"question":q,"choices":list(choices),"gold":gold}


def shuffle_item(item,seed,task):
    order=list(range(len(item["choices"])))
    random.Random(f"{seed}:{task}:{item['id']}:shuffle").shuffle(order)
    return dict(item,choices=[item["choices"][i] for i in order],gold=order.index(item["gold"]))


def get_task(task,args):
    if task in OLD:
        qs,manifest=sampled_questions(task,args.limit,args.seed,args.gpqa_csv)
        return [shuffle_item(x,args.seed,task) for x in qs],manifest
    rows,manifest=raw_rows(*SOURCES[task])
    if task=="ifeval":
        pool=[{"id":k,"prompt":r["prompt"],"key":r["key"],"instruction_id_list":r["instruction_id_list"],
               "kwargs":r["kwargs"]} for k,r in rows]
    elif task.startswith("hmmt"):
        pool=[{"id":k,"question":r["problem"],"answer":str(r["answer"])} for k,r in rows]
    else:
        pool=[x for k,r in rows if (x:=new_mc(task,r,k)) is not None]
    n=min(args.limit,len(pool))
    if n==0:
        raise ValueError("No eligible questions")
    selected=random.Random(f"{args.seed}:{task}").sample(pool,n)
    manifest.update(population=len(pool),sampled_ids=[x["id"] for x in selected])
    return selected if task in GEN_TASKS else [shuffle_item(x,args.seed,task) for x in selected],manifest


def chat(tok,prompt,thinking=False):
    return tok.apply_chat_template([{"role":"user","content":prompt}],
        tokenize=False,add_generation_prompt=True,enable_thinking=thinking)


def mc_prompt(item,letters=True):
    q=item["question"]
    if not letters:
        # Continuation-likelihood scoring for physical commonsense, no label bias.
        return q.rstrip()+"\nAnswer:"
    options="\n".join(f"{LETTERS[i]}. {c}" for i,c in enumerate(item["choices"]))
    return q+"\n"+options+"\nGive the correct answer."


def mcnemar(rows,field="correct"):
    b=[r["models"][CONFIGS[0]][field] for r in rows]
    c=[r["models"][CONFIGS[1]][field] for r in rows]
    wins=sum(y and not x for x,y in zip(b,c)); losses=sum(x and not y for x,y in zip(b,c))
    d=wins+losses
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(wins,losses)+1))/2**d) if d else 1.
    return {"wins":wins,"losses":losses,"exact_p_unadjusted":p}


def norm_math(s):
    s=s.strip().replace("$","").replace(r"\left","").replace(r"\right","")
    return re.sub(r"\s+","",s).strip(".").lower()


def math_answer(text):
    # Conservative final answer extraction. No LLM judge or symbolic claim.
    match=re.findall(r"(?im)^\s*(?:final answer|answer)\s*:\s*(.+?)\s*$",text)
    if match:
        s=match[-1].strip()
    else:
        s=text.strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s=s[7:-1]
    return norm_math(s)


def make_summary(report):
    result={k:v for k,v in report.items() if k not in ("tasks","prompts")}
    result["tasks"]={task:{k:v for k,v in section.items() if k!="rows"} for task,section in report["tasks"].items()}
    # Avoid publishing source questions, generated benchmark text, or restricted answers.
    return result


def report_md(report):
    lines=["# QCeNN-24 frozen reference evaluation","",
           f"Status: **{report['status']}**",f"Checkpoint SHA256: {report['checkpoint_sha256']}",
           f"Base model: {report['model']} @ {report['revision']}",
           "No additional training or optimizer steps; classical differentiable token mixers, no measured circuits.",
           "", "## Paired evaluations","","| Task | Status | N | Native Qwen | QCeNN-24 | Gain (pp) |",
           "|---|---|---:|---:|---:|---:|"]
    for task,s in report["tasks"].items():
        a=s.get("summary",{}).get("native-qwen",{}).get("accuracy")
        b=s.get("summary",{}).get("qcenn24-reference",{}).get("accuracy")
        n=s.get("n",0)
        if a is None or b is None:
            lines.append(f"| {task} | {s['status']} | {n} | — | — | — |")
        else:
            lines.append(f"| {task} | {s['status']} | {n} | {a:.2%} | {b:.2%} | {(b-a)*100:+.2f} |")
    lines+=["","MC primary = mean token log-likelihood of answer text; shuffled letter score is secondary.",
        "IFEval uses official strict prompt-level accuracy when the official checker is available.",
        "HMMT uses conservative normalized final-answer exact match, not MathArena's full grader.",
        "Thinking MC subsets are separate bounded greedy generation diagnostics, not leaderboard scores.",
        "Tasks/splits differ in protocol, language and sampling. Do not compare directly with full published thinking scores.",
        "", "## Held-out WikiText-2","","| Model | NLL | Perplexity |","|---|---:|---:|"]
    for name,r in report.get("wiki",{}).get("summary",{}).items():
        lines.append(f"| {name} | {r['nll']:.5f} | {r['perplexity']:.5f} |")
    lines+=["","## Qualitative prompts",""]
    for p in report.get("prompts",[]):
        lines+=[p["prompt"],""]
        for name,value in p["models"].items():
            lines+=[f"**{name}**",value["text"],""]
    lines+=["## Limitations","","No long-context leaderboard, tool/agent execution, IFBench, MultiChallenge, NOVA-63, PolyMATH, WMT24++ or MAXIFE score is claimed.",
        "Long context requires cache support and independent memory/resource qualification. Agent benchmarks require their own tool environments.",
        "This is a fixed checkpoint comparison; do not use these results to select a new checkpoint."]
    return "\n".join(lines)+"\n"


def save(root,report):
    save_report(root,report)
    (root/"summary.json").write_text(json.dumps(make_summary(report),indent=2,allow_nan=False)+"\n")
    (root/"REPORT.md").write_text(report_md(report),encoding="utf-8")


def package(root,run,checkpoint,report):
    """Preserve exact bytes, code, base revision, evaluation and prior aggregate metrics."""
    import torch
    from safetensors.torch import save_file
    bundle=root/"hf-reference"
    bundle.mkdir(exist_ok=True)
    modeldir=bundle/"model"
    modeldir.mkdir(exist_ok=True)
    copied=modeldir/"trained.pt"
    shutil.copyfile(checkpoint,copied)
    if sha256(copied)!=report["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint copy mismatch")
    ck=torch.load(copied,map_location="cpu",weights_only=True)
    save_file({k:v.detach().contiguous().cpu() for k,v in ck["state"].items()},str(modeldir/"adapter.safetensors"))
    # Bundle exact inference source, not a second copy of the frozen base model.
    shutil.copytree(ROOT/"src"/"qcenn_qml",bundle/"src"/"qcenn_qml",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for name in ("LICENSE","NOTICE.md","CITATION.cff","pyproject.toml"):
        shutil.copyfile(ROOT/name,bundle/name)
    shutil.copyfile(Path(__file__),bundle/"evaluate_reference.py")
    prior=json.loads((run/"evaluation"/"report.json").read_text())
    train=json.loads((run/"training"/"report.json").read_text())
    prior_summary={"model":prior.get("model"),"revision":prior.get("revision"),
        "hybrid_checkpoint_sha256":prior.get("hybrid_checkpoint_sha256"),
        "language_model":prior.get("language_model",{}),
        "benchmarks":{k:{"status":v.get("status"),"summary":v.get("summary",{})} for k,v in prior.get("datasets",{}).items()},
        "training":{"configuration":{k:v for k,v in train.get("configuration",{}).items() if k!="output_dir"},
                    "history":train.get("history",[]),"selected_checkpoint":train.get("selected_checkpoint"),
                    "final_validation":train.get("final_validation")}}
    (bundle/"previous-results.json").write_text(json.dumps(prior_summary,indent=2)+"\n")
    (bundle/"evaluation-summary.json").write_text(json.dumps(make_summary(report),indent=2,allow_nan=False)+"\n")
    # Keep paired metrics, but omit gated GPQA item-level data and all dataset text.
    metrics={task:section.get("rows",[]) for task,section in report["tasks"].items() if task!="gpqa"}
    (bundle/"evaluation-item-metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    (bundle/"REPORT.md").write_text(report_md({**report,"prompts":[]}),encoding="utf-8")
    (bundle/"prompt-responses.json").write_text(json.dumps(report.get("prompts",[]),indent=2,ensure_ascii=False)+"\n")
    manifest={"base_model":report["model"],"base_revision":report["revision"],"checkpoint_sha256":report["checkpoint_sha256"],
        "adapter_sha256":sha256(modeldir/"adapter.safetensors"),"options":ck["options"],
        "trainable_parameters":sum(v.numel() for v in ck["state"].values()),"additional_training_steps":0,
        "source_commit":report["source_commit"],"source_sha256":report["source_sha256"],
        "runtime":report["runtime"],"classical_emulation":True}
    (bundle/"reference-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Use the exact same checkpoint and explicit patched forward; ordinary AutoModel loads native Qwen only.
    loader='''"""Use: python inference.py --prompt "Explain gravity." --device cuda"""
import argparse, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from types import SimpleNamespace
import torch
from qcenn_qml.qwen35_fast_eval import load_model, check_calls
from qcenn_qml.qwen35_hybrid import load_bank, hybrid_kernel
from qcenn_qml.qwen35_fast_eval import sha256
p=argparse.ArgumentParser()
p.add_argument("--prompt",required=True)
p.add_argument("--device",default="cuda")
p.add_argument("--max-new-tokens",type=int,default=128)
a=p.parse_args()
m=json.loads((ROOT/"reference-manifest.json").read_text())
path=ROOT/"model"/"trained.pt"
if sha256(path)!=m["checkpoint_sha256"]:
    raise RuntimeError("Checkpoint hash mismatch")
tok,model,rev,_,_=load_model(SimpleNamespace(model=m["base_model"],revision=m["base_revision"],device=a.device,seed=42,threads=8))
bank=load_bank(model,path,m["base_model"],rev,a.device)
ids=tok.apply_chat_template([{"role":"user","content":a.prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
ids=torch.tensor([tok.encode(ids,add_special_tokens=False)],device=a.device)
prefix=ids.shape[1]; layers=sorted(bank.full+bank.delta); calls={}
eos=model.generation_config.eos_token_id
stop=set(eos if isinstance(eos,list) else [eos]); stop.add(tok.eos_token_id)
with torch.inference_mode(),hybrid_kernel(model,bank,layers,calls):
    for _ in range(a.max_new_tokens):
        token=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].argmax().view(1,1)
        if int(token) in stop: break
        ids=torch.cat((ids,token),dim=1)
check_calls(layers,calls)
print(tok.decode(ids[0,prefix:],skip_special_tokens=True))
'''
    (bundle/"inference.py").write_text(loader,encoding="utf-8")
    card=f"""---
base_model: {report['model']}
library_name: transformers
license: other
license_name: qcenn-qml-noncommercial-research
license_link: LICENSE
tags:
- qwen3.5
- qcenn
- gated-deltanet
- quantization
- research
---
# QCeNN-24 Qwen3.5-0.8B reference

Vahid Tavakkoli and Kabeh Mohsenzadegan. QCeNN-QML research checkpoint.
Exact frozen base revision: {report['revision']}. Adapter SHA256 (original PT): {report['checkpoint_sha256']}.
This is an adapter-and-code bundle, NOT a standalone Transformers checkpoint.
No extra training was performed for this release. The original base is fetched
from its upstream repository under its own license; the custom source-available
QCeNN license remains applicable. All 24 token-mixing cores are patched at
inference time. No measured quantum circuits or QPU execution for QCeNN-24.

## Usage
Download the repository using huggingface_hub.snapshot_download; install the
compatible torch/Transformers/huggingface_hub/PyArrow/Qiskit environment from
the source project. Run `python inference.py --prompt "Explain gravity."`.
The original PT checkpoint is loaded with weights_only=True after SHA256
verification. The safetensors copy is provided for inspection/portability;
it is not a PEFT LoRA adapter and cannot be loaded with AutoModel alone.
No KV/recurrent cache support. Read REPORT.md and evaluation-summary.json.
Benchmark subsets and generation budgets are exploratory and not directly
comparable to official full leaderboard scores. No benchmark inputs or
restricted answer text are included in the upload.
"""
    (bundle/"README.md").write_text(card,encoding="utf-8")
    return bundle


def upload(bundle,repo_id,public):
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi() # HF_TOKEN or existing hf auth login; never print/store the token
    manifest=json.loads((bundle/"reference-manifest.json").read_text())
    if sha256(bundle/"model"/"trained.pt")!=manifest["checkpoint_sha256"] or sha256(bundle/"model"/"adapter.safetensors")!=manifest["adapter_sha256"]:
        raise RuntimeError("Reference bundle integrity check failed")
    if not repo_id:
        repo_id=api.whoami()["name"]+"/QCeNN-24-Qwen3.5-0.8B-reference-"+manifest["checkpoint_sha256"][:12]
    api.create_repo(repo_id,repo_type="model",private=not public,exist_ok=True)
    info=api.model_info(repo_id)
    if not public and not info.private:
        raise RuntimeError("Existing repository is public; use --public explicitly or another repo id")
    names={x.rfilename for x in info.siblings}
    if "reference-manifest.json" in names:
        old=json.loads(Path(hf_hub_download(repo_id,"reference-manifest.json",repo_type="model")).read_text())
        if old["checkpoint_sha256"]!=manifest["checkpoint_sha256"]:
            raise RuntimeError("Refusing to overwrite a different reference checkpoint")
    elif names- {".gitattributes","README.md"}:
        raise RuntimeError("Refusing to overwrite an unrelated repository")
    # Hub commit history preserves previous evaluations of this identical checkpoint.
    result=api.upload_folder(repo_id=repo_id,repo_type="model",folder_path=str(bundle),
        commit_message="Archive frozen QCeNN-24 reference and paired evaluation")
    return {"repo_id":repo_id,"url":"https://huggingface.co/"+repo_id,"commit":str(result.oid)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=False)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--checkpoint-sha",default=REFERENCE_SHA)
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=32)
    p.add_argument("--seed",type=int,default=12345)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--tasks",default=",".join(DEFAULT))
    p.add_argument("--max-context",type=int,default=4096)
    p.add_argument("--generate",type=int,default=512)
    p.add_argument("--thinking-limit",type=int,default=5)
    p.add_argument("--thinking-tokens",type=int,default=256)
    p.add_argument("--wiki-windows",type=int,default=64)
    p.add_argument("--gpqa-csv")
    p.add_argument("--ifeval-root",help="Root of checked-out google-research repo with instruction_following_eval and dependencies")
    p.add_argument("--worker-only",action="store_true",help="Internal shard: no packaging or upload")
    p.add_argument("--skip-wiki",action="store_true")
    p.add_argument("--prompt-indices",help="Comma-separated prompt indices; empty string skips prompts")
    p.add_argument("--upload",action="store_true")
    p.add_argument("--upload-only",action="store_true")
    p.add_argument("--hf-repo")
    p.add_argument("--public",action="store_true")
    a=p.parse_args()
    root=Path(a.output_dir).resolve()
    if a.upload_only:
        result=upload(root/"hf-reference",a.hf_repo,a.public)
        (root/"hf-upload.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)
        return 0
    if not a.run_dir or min(a.limit,a.threads,a.max_context,a.generate,a.thinking_tokens,a.wiki_windows)<1 or a.thinking_limit<0:
        p.error("Required run directory and positive budgets")
    tasks=a.tasks.split(",") if a.tasks else []
    prompt_indices=list(range(len(PROMPTS))) if a.prompt_indices is None else [int(i) for i in a.prompt_indices.split(",") if i]
    if len(set(prompt_indices))!=len(prompt_indices) or any(i<0 or i>=len(PROMPTS) for i in prompt_indices):
        p.error("Invalid prompt indices")
    if a.worker_only and a.upload:
        p.error("Workers may not upload")
    if not tasks and not prompt_indices and a.skip_wiki:
        p.error("Empty evaluation shard")
    if len(set(tasks))!=len(tasks) or any(t not in DEFAULT for t in tasks):
        p.error("Unknown/duplicate tasks")
    run=Path(a.run_dir).resolve()
    checkpoint=run/"training"/"trained.pt"
    prior=json.loads((run/"evaluation"/"report.json").read_text())
    if sha256(checkpoint)!=a.checkpoint_sha or prior.get("hybrid_checkpoint_sha256")!=a.checkpoint_sha:
        raise RuntimeError("Not the requested reference checkpoint; refusing substitution")
    if prior.get("revision")!=REFERENCE_REV:
        raise RuntimeError("Unexpected base revision")
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):
        p.error("Use a fresh output directory")
    import torch
    import transformers
    a.model=prior["model"]; a.revision=prior["revision"]
    tok,model,rev,_,_=load_model(a)
    bank=load_bank(model,checkpoint,a.model,rev,a.device)
    layers=sorted(bank.full+bank.delta)
    source=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip() if (ROOT/".git").exists() else "bundled-source"
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"src"/"qcenn_qml").rglob("*.py"))}
    hashes[str(Path(__file__).relative_to(ROOT))]=sha256(Path(__file__))
    report={"status":"RUNNING","model":a.model,"revision":rev,"checkpoint_sha256":a.checkpoint_sha,
        "source_commit":source,"source_sha256":hashes,"runtime":{"torch":torch.__version__,"transformers":transformers.__version__,"python":sys.version},
        "configuration":{k:v for k,v in vars(a).items() if k not in ("run_dir","output_dir","gpqa_csv","ifeval_root")},
        "additional_training_steps":0,"trainable_parameters":0,"measured_quantum_circuits":0,
        "tasks":{},"prompts":[]}
    save(root,report)
    # Preserve the exact checkpoint locally before long generation/evaluation.
    if not a.worker_only:
        package(root,run,checkpoint,report)

    @contextlib.contextmanager
    def variant(name):
        calls={}
        with (hybrid_kernel(model,bank,layers,calls) if name==CONFIGS[1] else contextlib.nullcontext()):
            yield
        if name==CONFIGS[1]:
            check_calls(layers,calls)

    def ids(text):
        return tok.encode(text,add_special_tokens=False)

    def last_logits(sequence,keep):
        if len(sequence)>a.max_context:
            raise ValueError("Context limit exceeded; no truncation")
        x=torch.tensor([sequence],device=a.device)
        return model(input_ids=x,use_cache=False,logits_to_keep=keep).logits[0].float()

    def score_cont(prefix,continuation):
        # Explicit concatenation of separately tokenized prefix/continuation.
        # This avoids accidental removal of a BPE boundary at the answer.
        end=ids(continuation)
        if not end:
            raise ValueError("Empty continuation")
        # Last N+1 positions contain prediction of each continuation token.
        lp=last_logits(prefix+end,len(end)+1)[:-1].log_softmax(-1)
        targets=torch.tensor(end,device=a.device)[:,None]
        return float(lp.gather(-1,targets).mean())

    def generate(prompt,thinking,budget):
        prefix=ids(chat(tok,prompt,thinking))
        if len(prefix)>=a.max_context:
            raise ValueError("Prompt exceeds context budget")
        seq=list(prefix); eos=model.generation_config.eos_token_id
        stop=set(eos if isinstance(eos,list) else [eos]); stop.add(tok.eos_token_id)
        finish="length"
        for _ in range(min(budget,a.max_context-len(prefix))):
            token=int(last_logits(seq,1)[-1].argmax())
            if token in stop:
                finish="eos"; break
            seq.append(token)
        generated=seq[len(prefix):]
        raw=tok.decode(generated,skip_special_tokens=False)
        text=tok.decode(generated,skip_special_tokens=True)
        # Decode raw special markers before stripping them; never score unfinished thinking.
        close=tok.encode("</think>",add_special_tokens=False)
        ends=[i+len(close) for i in range(len(generated)-len(close)+1)
              if close and generated[i:i+len(close)]==close]
        if thinking:
            if ends:
                final=tok.decode(generated[ends[-1]:],skip_special_tokens=True).strip()
            elif "</think>" in raw:
                final=raw.rsplit("</think>",1)[1].replace("<|im_end|>","").strip()
            else:
                final=""
                finish="unfinished-thinking"
        else:
            final=text.strip()
        return {"text":text,"final":final,"generated_tokens":len(generated),"finish":finish}

    def letter_answer(text,n):
        matches=re.findall(r"(?im)^\s*(?:final answer|answer)\s*:\s*([A-Z])(?:[.)\s]|$)",text)
        if not matches and re.fullmatch(r"[A-Z][.)]?",text.strip()):
            matches=[text.strip()[0]]
        return LETTERS.index(matches[-1]) if matches and matches[-1] in LETTERS[:n] else -1

    def aggregate(section,fields):
        rows=section["rows"]; n=len(rows)
        section["n"]=n; section["summary"]={}
        for name in CONFIGS:
            entries=[r["models"][name] for r in rows]
            section["summary"][name]={"accuracy":sum(x["correct"] for x in entries)/n,
                "correct":sum(x["correct"] for x in entries),
                "seconds":sum(x["seconds"] for x in entries)}
            for field in fields:
                section["summary"][name][field+"_accuracy"]=sum(x[field] for x in entries)/n
            think=[x for x in entries if "thinking_correct" in x]
            if think:
                section["summary"][name]["thinking_n"]=len(think)
                section["summary"][name]["thinking_accuracy"]=sum(x["thinking_correct"] for x in think)/len(think)
            if entries and "instructions_total" in entries[0]:
                section["summary"][name]["strict_instruction_accuracy"]=sum(x["instructions_passed"] for x in entries)/sum(x["instructions_total"] for x in entries)
        section["paired"]=mcnemar(rows)
        section["status"]="COMPLETE"

    try:
        with torch.inference_mode():
            for task in tasks:
                section={"status":"RUNNING","rows":[]}
                report["tasks"][task]=section
                try:
                    if task=="ifeval":
                        if a.ifeval_root:
                            sys.path.insert(0,str(Path(a.ifeval_root).resolve()))
                        from instruction_following_eval import evaluation_lib as evaluator
                    questions,manifest=get_task(task,a)
                    section["manifest"]=manifest
                    for j,item in enumerate(questions):
                        row={"id":item["id"],"models":{}}
                        for name in CONFIGS:
                            start=time.perf_counter()
                            with variant(name):
                                if task=="ifeval":
                                    gen=generate(item["prompt"],False,a.generate)
                                    inp=evaluator.InputExample(key=item["key"],prompt=item["prompt"],
                                        instruction_id_list=item["instruction_id_list"],kwargs=item["kwargs"])
                                    out=evaluator.test_instruction_following_strict(inp,{item["prompt"]:gen["final"]})
                                    loose=evaluator.test_instruction_following_loose(inp,{item["prompt"]:gen["final"]})
                                    pred={"correct":bool(out.follow_all_instructions),"loose_correct":bool(loose.follow_all_instructions),
                                          "instructions_passed":sum(out.follow_instruction_list),"instructions_total":len(out.follow_instruction_list),
                                          "generated_tokens":gen["generated_tokens"],"finish":gen["finish"]}
                                elif task.startswith("hmmt"):
                                    gen=generate(item["question"]+"\nSolve the problem. End with a line Final answer: <answer>.",True,a.generate)
                                    ans=math_answer(gen["final"])
                                    pred={"correct":bool(ans and ans==norm_math(item["answer"])),
                                          "generated_tokens":gen["generated_tokens"],"finish":gen["finish"]}
                                else:
                                    prompt=mc_prompt(item,letters=task!="piqa")
                                    prefix=ids(chat(tok,prompt,False))
                                    scores=[score_cont(prefix,c) for c in item["choices"]]
                                    if not all(math.isfinite(x) for x in scores):
                                        raise RuntimeError("Nonfinite option score")
                                    choice=max(range(len(scores)),key=scores.__getitem__)
                                    lp=ids(chat(tok,mc_prompt(item,True)+" Reply with only the letter.",False))
                                    labels=[score_cont(lp,letter) for letter in LETTERS[:len(scores)]]
                                    label=max(range(len(labels)),key=labels.__getitem__)
                                    pred={"choice":choice,"correct":choice==item["gold"],"label_choice":label,
                                          "label_correct":label==item["gold"],"option_scores":scores}
                                    if j<a.thinking_limit:
                                        gen=generate(mc_prompt(item,True)+" End with a line Final answer: LETTER.",True,a.thinking_tokens)
                                        ans=letter_answer(gen["final"],len(scores))
                                        pred.update(thinking_choice=ans,thinking_correct=ans==item["gold"],
                                                    thinking_finish=gen["finish"])
                            pred["seconds"]=time.perf_counter()-start
                            row["models"][name]=pred
                        section["rows"].append(row)
                        print(task,j+1,"/",len(questions),flush=True)
                        save(root,report)
                    aggregate(section,["loose_correct"] if task=="ifeval" else [] if task in GEN_TASKS else ["label_correct"])
                except Exception as exc:
                    section["status"]="FAILED" if section["rows"] else "UNAVAILABLE"
                    section["error"]=str(exc)
                    print(task,section["status"],str(exc),flush=True)
                    if isinstance(exc,torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
                save(root,report)
            if not a.skip_wiki:
                paths,manifest=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
                tokens=ids("\n\n".join(x["text"] for x in read_rows(paths) if x["text"].strip()))
                n=a.wiki_windows*128
                if len(tokens)<n: raise RuntimeError("WikiText too small")
                # Sample fresh non-overlapping windows after the previous first 64 windows.
                starts=list(range(64*128,len(tokens)-127,128))
                offsets=random.Random(a.seed).sample(starts,a.wiki_windows)
                sums={name:0. for name in CONFIGS}
                for start in offsets:
                    seq=tokens[start:start+128]; targets=torch.tensor(seq[1:],device=a.device)[:,None]
                    for name in CONFIGS:
                        with variant(name):
                            lp=last_logits(seq,128)[:-1].log_softmax(-1)
                            sums[name]-=float(lp.gather(-1,targets).sum())
                total=a.wiki_windows*127
                report["wiki"]={"manifest":manifest,"offsets":offsets,"tokens":total,
                    "summary":{name:{"nll":v/total,"perplexity":math.exp(v/total)} for name,v in sums.items()}}
                save(root,report)
            for index in prompt_indices:
                prompt=PROMPTS[index]
                row={"index":index,"prompt":prompt,"models":{}}
                for name in CONFIGS:
                    with variant(name):
                        row["models"][name]=generate(prompt,False,a.generate)
                report["prompts"].append(row)
                save(root,report)
            report["status"]="COMPLETE" if all(s["status"]=="COMPLETE" for s in report["tasks"].values()) else "PARTIAL"
    except BaseException as exc:
        report["status"]="INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED"
        report["error"]=str(exc)
        print(report["status"],str(exc),flush=True)
    finally:
        save(root,report)
    # Verify original remains untouched and archive it independently of evaluation success.
    if sha256(checkpoint)!=a.checkpoint_sha:
        raise RuntimeError("Original checkpoint changed")
    if a.worker_only:
        print("SHARD_STATUS",report["status"],flush=True)
        return 0 if report["status"]=="COMPLETE" else 2 if report["status"]=="PARTIAL" else 1
    bundle=package(root,run,checkpoint,report)
    upload_failed=False
    if a.upload:
        try:
            result=upload(bundle,a.hf_repo,a.public)
            (root/"hf-upload.json").write_text(json.dumps(result,indent=2)+"\n")
            print("HF_UPLOAD",result,flush=True)
        except Exception as exc:
            upload_failed=True
            (root/"hf-upload.json").write_text(json.dumps({"status":"FAILED","error":str(exc)},indent=2)+"\n")
            print("HF_UPLOAD_FAILED",str(exc),flush=True)
    with zipfile.ZipFile(root/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("report.json","summary.json","REPORT.md","hf-upload.json"):
            if (root/name).exists(): z.write(root/name,name)
    print("STATUS",report["status"],"REPORT",root/"REPORT.md","BUNDLE",bundle,flush=True)
    return 3 if upload_failed else 0 if report["status"]=="COMPLETE" else 2 if report["status"]=="PARTIAL" else 1


if __name__=="__main__":
    sys.exit(main())
