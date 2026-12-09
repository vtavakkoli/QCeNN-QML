#!/usr/bin/env python
"""Frozen V6.3.2 diagnostics and source-available Hugging Face model export.

No training, no inference fallback, no claims of full-context or full-vocab
benchmark accuracy. Standard label scoring is unsupported when labels map
to OTHER. Numeric and option-continuation diagnostics are reported separately.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch

from qcenn_qml.qcoherent_student import Config, Student

ROOT=Path(__file__).resolve().parents[1]
MODEL="Qwen/Qwen3.5-0.8B"
REV="2fc06364715b967f1860aea9cf38778875588b17"
VERSION="qcenn32-v6.3.2-coherent-recurrent-student"
TASKS=("mmlu-pro","piqa","mmmlu-de","mmlu-redux-ok","ceval")

def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj): Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def fresh(path):
    path=Path(path); path.mkdir(parents=True,exist_ok=False); return path

def frozen(root):
    root=Path(root); r=read(root/"final/report.json"); d=read(root/"data/data.json")
    weights=root/"final/selected-angles.npz"
    if (r["version"]!=VERSION or d["version"]!=VERSION or r["status"] not in ("QUALITY_PASS","QUALITY_FAILED")
        or r.get("synthetic") or d.get("synthetic")
        or sha(weights)!=r["selected_angles_sha256"] or sha(root/"data/data.json")!=r["data_sha256"]
        or r["config"]!=d["config"]):
        raise RuntimeError("Require completed, hash-verified real V6.3.2 run")
    cfg=Config(**r["config"])
    vocab=d["vocab_ids"]
    if cfg.steps!=2 or len(vocab)!=cfg.vocab or vocab[0] is not None or len(set(vocab))!=len(vocab):
        raise RuntimeError("Invalid frozen vocabulary/config")
    m=Student(cfg)
    with np.load(weights,allow_pickle=False) as f:
        m.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
    if any(not torch.isfinite(p).all() for p in m.parameters()): raise RuntimeError("Nonfinite angles")
    return m.eval(),r,d,weights

@torch.inference_mode()
def first_marginals(m,device,batch=128):
    # Offline exhaustive contraction for benchmark scoring only. The
    # published inference path executes the actual coherent circuit.
    V=m.cfg.vocab; m=m.to(device); values=[]
    codes=torch.arange(V*V,device=device)
    for start in range(0,len(codes),batch):
        z=codes[start:start+batch]
        x=torch.stack((z//V,z%V),dim=-1)
        p=m.prefix(x); state=m.initial(p)
        q,_=m.conditional(state,p,torch.zeros(len(x),m.cfg.bits,device=device,dtype=p.dtype),0)
        if not torch.isfinite(q).all() or torch.max(abs(q.sum(-1)-1))>2e-4:
            raise RuntimeError("Invalid circuit marginal")
        values.append(q.cpu().numpy())
    return np.concatenate(values).reshape(V,V,V).astype(np.float64)

def label_codes(tok,labels,mapping):
    tokens=[tok.encode(x,add_special_tokens=False) for x in labels]
    if any(len(x)!=1 or x[0] not in mapping for x in tokens):
        return None
    ids=[mapping[x[0]] for x in tokens]
    return ids if len(set(ids))==len(ids) else None

def rank(scores,gold):
    scores=np.asarray(scores,dtype=np.float64)
    tied=np.flatnonzero(np.isclose(scores,scores.max(),rtol=0,atol=1e-10)).tolist()
    return {"prediction":tied[0] if len(tied)==1 else None,
            "ties":tied,"correct":len(tied)==1 and tied[0]==gold,
            "tie_adjusted_credit":float(gold in tied)/len(tied),
            "scores":scores.tolist()}

def summarize(rows,key):
    scored=[r for r in rows if r[key] is not None]
    n=len(rows)
    contexts=Counter(tuple(r[key]["context_codes"]) for r in scored if "context_codes" in r[key])
    return {"questions":n,"eligible":len(scored),"coverage":len(scored)/n,
            "correct":sum(r[key]["correct"] for r in scored),
            "accuracy_all":sum(r[key]["correct"] for r in scored)/n if scored else None,
            "accuracy_eligible":sum(r[key]["correct"] for r in scored)/len(scored) if scored else None,
            "tie_adjusted_accuracy":sum(r[key]["tie_adjusted_credit"] for r in scored)/len(scored) if scored else None,
            "chance_accuracy":sum(1/r["choices"] for r in rows)/n,
            "abstentions":n-sum(r[key]["prediction"] is not None for r in scored),
            "unique_encoded_prompt_contexts":len(contexts) if contexts else None,
            "largest_context_fraction":max(contexts.values())/len(scored) if contexts else None,
            "constant_context":len(contexts)==1 if contexts else None,
            "mean_option_token_coverage":float(np.mean([r[key]["known_fraction"] for r in scored])) if scored and "known_fraction" in scored[0][key] else None}

def evaluate(a):
    from transformers import AutoTokenizer
    from evaluate_qwen35_reference import chat,mc_prompt
    m,r,d,weights=frozen(a.run); out=fresh(a.output_dir)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    mapping={x:i for i,x in enumerate(d["vocab_ids"]) if x is not None}
    if d["tokenizer"]!={"model":MODEL,"revision":REV}: raise RuntimeError("Tokenizer provenance mismatch")
    source=read(a.questions); report={"version":VERSION,"status":"RUNNING",
        "checkpoint_sha256":sha(weights),"question_manifest_sha256":sha(a.questions),
        "tokenizer_revision":REV,"physical_qpu":False,"measured_circuits":0,
        "inference":"exact offline first-output Born marginal of frozen unitary; no actual benchmark Aer circuits",
        "context_limit_tokens":2,"other_is_not_token":True,
        "protocols":{"standard_letters":"same shuffled letter chat prompt as V6.2.2; abstain if any label not distinct/retained",
                     "numeric":"same question and shuffled options, zero-based digit labels; exact marginal; last two token codes only; not standard benchmark",
                     "option_continuation":"mean bucket log probability of each option's separately encoded text after question-only prefix; teacher-forced rolling two-code windows; OTHER cannot identify original token; not coherent long generation or standard benchmark"},
        "tasks":{}}
    tick=time.perf_counter()
    p=first_marginals(m,a.device,a.batch)
    def encode(text): return tok.encode(text,add_special_tokens=False)
    def context(ids):
        if len(ids)<2: raise RuntimeError("Insufficient prefix")
        return [mapping.get(i,0) for i in ids[-2:]]
    def score_labels(prompt,labels,gold):
        codes=label_codes(tok,labels,mapping)
        if codes is None: return None
        ctx=context(encode(chat(tok,prompt,False)))
        row=rank(p[ctx[0],ctx[1],codes],gold)
        row.update(context_codes=ctx,label_codes=codes,answer_probability_mass=float(p[ctx[0],ctx[1],codes].sum()),
                   other_probability=float(p[ctx[0],ctx[1],0]))
        return row
    try:
        for task in TASKS:
            items=source["tasks"][task]["items"]
            if len(items)!=50 or len({str(x["id"]) for x in items})!=50:
                raise RuntimeError("Require the original 50 distinct questions for "+task)
            rows=[]
            for item in items:
                choices=item["choices"]; n=len(choices); gold=int(item["gold"])
                if not 2<=n<=10 or not 0<=gold<n: raise RuntimeError("Invalid question")
                letters=[chr(65+i) for i in range(n)]
                standard=score_labels(mc_prompt(item,True)+" Reply with only the letter.",letters,gold)
                digits=[str(i) for i in range(n)]
                prompt=item["question"]+"\n"+"\n".join(f"{i}. {choice}" for i,choice in enumerate(choices))+"\nGive the correct answer. Reply with only the digit."
                numeric=score_labels(prompt,digits,gold)
                prefix=encode(item["question"].rstrip()+"\nAnswer:")
                scores=[]; known=total=0; sequences=[]
                for choice in choices:
                    target=encode(" "+choice)
                    if not target: raise RuntimeError("Empty option")
                    codes=[mapping.get(i,0) for i in target]; sequences.append(tuple(codes))
                    c=context(prefix); logp=[]
                    for v in codes:
                        logp.append(math.log(max(p[c[0],c[1],v],1e-30)))
                        c=[c[1],v]
                    scores.append(float(np.mean(logp))); known+=sum(v!=0 for v in codes); total+=len(codes)
                cont=rank(scores,gold); cont.update(known_fraction=known/total,distinct_bucketed_options=len(set(sequences)),
                                                    fully_representable=known==total)
                rows.append({"id":item["id"],"gold":gold,"choices":n,"standard_letters":standard,
                             "numeric":numeric,"option_continuation":cont})
            section={"summary":{k:summarize(rows,k) for k in ("standard_letters","numeric","option_continuation")},
                     "rows":rows}
            report["tasks"][task]=section
            dump(out/"report.json",report)
            print("FAST50",task,json.dumps(section["summary"]),flush=True)
        allrows=[r for section in report["tasks"].values() for r in section["rows"]]
        report["overall"]={k:summarize(allrows,k) for k in ("standard_letters","numeric","option_continuation")}
        report["status"]="COMPLETE_DIAGNOSTIC"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        report["seconds"]=time.perf_counter()-tick
        dump(out/"report.json",report)
        summary={k:v for k,v in report.items() if k!="tasks"}
        summary["tasks"]={task:sec["summary"] for task,sec in report["tasks"].items()}
        dump(out/"summary.json",summary)
        print("STATUS",report["status"],out,flush=True)

def export(a):
    m,r,d,weights=frozen(a.run); out=fresh(a.output_dir)
    # Copy the published model only, not corpus windows, teacher
    # distributions, benchmark source questions or original Qwen weights.
    shutil.copyfile(weights,out/"selected-angles.npz")
    for f in ("LICENSE","NOTICE.md","CITATION.cff"):
        shutil.copyfile(ROOT/f,out/f)
    shutil.copyfile(ROOT/"src/qcenn_qml/qcoherent_student.py",out/"qcoherent_student.py")
    shutil.copyfile(ROOT/"scripts/infer_qcenn32_v632_release.py",out/"infer.py")
    (out/"requirements.txt").write_text("torch>=2.2\nnumpy>=1.26,<3\nqiskit>=1.2,<3\nqiskit-aer>=0.15,<1\ntransformers>=4.45,<6\n")
    model={"version":VERSION,"architecture":"Student","config":r["config"],"vocab_ids":d["vocab_ids"],
           "vocab_text":d["vocab_text"],"tokenizer":d["tokenizer"],
           "weights_sha256":sha(weights),"logical_qubits":m.cfg.width,
           "trainable_parameters":sum(p.numel() for p in m.parameters()),
           "source_repository":"https://github.com/vtavakkoli/QCeNN-QML",
           "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
           "training":"classical gradient optimization of exact circuit branch probabilities; offline V6.2.2 distillation",
           "physical_qpu":False,"full_qwen_model":False,"other_is_not_token":True}
    dump(out/"config.json",model)
    measured={k:v for k,v in r["measured"].items() if k!="example_sequences"}
    e={"status":r["status"],"weights_sha256":sha(weights),"test":r["test"],
       "measured":measured,"quality_gates":r["quality_gates"],
       "matched_teacher_subset":{k:v for k,v in r["matched_teacher_subset"].items() if k!="identity"},
       "metric_scope":r["metric_scope"],"teacher_checkpoint_sha256":r["teacher"]["candidate_sha256"],
       "dataset":d["dataset"]}
    if a.fast_eval:
        fast=read(a.fast_eval)
        if fast["checkpoint_sha256"]!=sha(weights) or fast["status"]!="COMPLETE_DIAGNOSTIC" or any("rows" in v for v in fast["tasks"].values()):
            raise RuntimeError("FastEval summary mismatch or raw questions")
        dump(out/"fast-eval.json",fast)
    dump(out/"evaluation.json",e)
    student=e["test"]["student_exact"]
    card=f"""---
license: other
license_name: qcenn-qml-noncommercial-research
license_link: LICENSE
tags:
- quantum-machine-learning
- quantum-circuit
- language-modeling
- research
language:
- en
library_name: pytorch
---
# QCeNN-LM V6.3.2

Research checkpoint by Vahid Tavakkoli and Kabeh Mohsenzadegan.
Source: [QCeNN-QML](https://github.com/vtavakkoli/QCeNN-QML).
This is a {model['trainable_parameters']}-parameter, {m.cfg.width}-logical-qubit
coherent recurrent student, not a full Qwen3.5-0.8B model.
Training uses a classical optimizer and offline V6.2.2 teacher distributions.
The circuit has a two-token prefix, six latent qubits, and two six-bit output
registers measured only at the end. No physical QPU or quantum advantage claim.

## Evaluation

- WikiText-2: {student['predictions']} held-out bucket predictions;
  NLL {student['nll']:.4f}, perplexity {student['perplexity']:.4f}.
- Greedy known-token accuracy {100*student['known_target_accuracy']:.2f}%;
  OTHER prediction rate {100*student['predicted_other_fraction']:.2f}%.
- Actual Aer MPS: {measured['total_shots']:,} terminal shots;
  {measured['distinct_known_sequences']:,} distinct known-token pairs.
- Beats unigram under the original gate, but is worse than bigram and trigram.
- Vocabulary contains only 63 Qwen tokenizer IDs plus OTHER, which is not a
  recoverable token. Bucket perplexity is not full-vocabulary perplexity.
- Standard letter FastEval is unsupported when answer letters map to OTHER.
  Numeric/option-continuation diagnostics, if included, are not standard scores.

See evaluation.json for the complete aggregate metrics. No raw corpus windows,
teacher distributions, benchmark questions or Qwen weights are distributed.

## Usage

Install requirements, then run:

```bash
python infer.py --prompt "the history of" --shots 128
```

This builds and executes a terminal-only Aer circuit. OTHER is reported
explicitly, never replaced with a generated word. No Transformers AutoModel
integration is claimed. The exact original NPZ is loaded with allow_pickle=False.

## License and citation

Original QCeNN-QML material uses the custom non-commercial research / paid
commercial license in LICENSE. Mandatory attribution and citation apply.
Commercial use requires a separate paid written agreement. Third-party
tokenizer/data licenses remain separate; no third-party weights included.
See NOTICE.md and CITATION.cff.

V. Tavakkoli, *QCeNN-QML: Quantum-Circuit Inference Prototypes for MNIST
and Quantum Language Experiments*, software, 2026,
https://github.com/vtavakkoli/QCeNN-QML.
"""
    (out/"README.md").write_text(card)
    dump(out/"sha256.json",{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    print("EXPORTED",out,flush=True)
    if a.upload:
        from huggingface_hub import HfApi
        api=HfApi()
        user=api.whoami()["name"]
        if a.repo_id.split("/")[0]!=user:
            raise RuntimeError("Authenticated Hugging Face account does not own destination")
        # No overwrite of an existing release without explicit opt-in.
        exists=api.repo_exists(a.repo_id,repo_type="model")
        if exists and not a.update_existing:
            raise RuntimeError("Destination exists; verify it and explicitly use --update-existing")
        if not exists: api.create_repo(a.repo_id,repo_type="model",private=False,exist_ok=False)
        url=api.upload_folder(repo_id=a.repo_id,repo_type="model",folder_path=str(out),
                              commit_message="Publish verified V6.3.2 coherent research checkpoint")
        print("PUBLISHED",str(url),"https://huggingface.co/"+a.repo_id,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("fast-eval")
    q.add_argument("--questions",required=True); q.add_argument("--device",default="cpu"); q.add_argument("--batch",type=int,default=128)
    q=sub.add_parser("export")
    q.add_argument("--fast-eval"); q.add_argument("--repo-id",default="vtava/QCeNN-LM-v6.3.2")
    q.add_argument("--upload",action="store_true"); q.add_argument("--update-existing",action="store_true")
    for q in sub.choices.values():
        q.add_argument("--run",default="results/qcenn32-v632-full"); q.add_argument("--output-dir",required=True)
        q.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.threads<1: p.error("Positive thread count")
    torch.set_num_threads(a.threads)
    if a.action=="fast-eval": evaluate(a)
    else: export(a)
if __name__=="__main__": main()
