#!/usr/bin/env python3
"""Build a verified, reproducible adapter/runtime bundle for Hugging Face.

No base weights are redistributed. Publication requires an explicit --publish
flag, a verified full-model evaluation, local pinned adapter weights, and a
write-authorized Hugging Face credential. This is not a native AutoModel.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
from run_qcenn32_v60_final import validate_report, require, read, VERSION


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def close(a,b):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(
        float(a),float(b),rel_tol=3e-5,abs_tol=3e-5)


def verify_artifacts(path,r):
    """Recompute saved-logit metrics and audit recorded circuit counts."""
    root=path.parent; c=r["configuration"]; p=r["plan"]; n=0
    sums=Counter(); hashes={}
    for row in r["rows"]:
        f=root/f'logits-{row["window"]}.npz'
        digest=sha(f); require(digest==row["logits_sha256"],"Logit digest mismatch")
        hashes[f.name]=digest
        with np.load(f,allow_pickle=False) as data:
            ids=data["input_ids"]; require(ids.tolist()==row["input_ids"],"Token identity mismatch")
            arrays={k:data[k].astype(np.float64) for k in ("measured","candidate","teacher")}
        require(ids.shape==(c["seq_len"],) and all(
            x.shape==(c["seq_len"],p["vocabulary"]) and np.isfinite(x).all()
            for x in arrays.values()),"Invalid full-vocabulary logits")
        y=ids[1:]; z=arrays["measured"][:-1]; nn=len(y); n+=nn
        require(np.all((y>=0)&(y<p["vocabulary"])),"Invalid target IDs")
        for k,a in arrays.items():
            x=a[:-1]; m=x.max(-1)
            nll=float((m+np.log(np.exp(x-m[:,None]).sum(-1))-x[np.arange(nn),y]).sum())
            correct=int((x.argmax(-1)==y).sum())
            require(close(nll,row[k+"_nll_sum"]) and correct==row[k+"_target_matches"],
                    "Logit NLL/accuracy mismatch: "+k)
            sums[k+"_nll"]+=nll; sums[k+"_correct"]+=correct
            if k!="measured":
                agree=int((x.argmax(-1)==z.argmax(-1)).sum())
                sse=float(np.square(x-z).sum()); energy=float(np.square(x).sum())
                require(agree==row[k+"_matches"] and close(sse,row[k+"_sse"]) and
                        close(energy,row[k+"_energy"]),"Logit agreement/RMSE mismatch: "+k)
                sums[k+"_agree"]+=agree; sums[k+"_sse"]+=sse; sums[k+"_energy"]+=energy
    s=r["summary"]
    require(n==s["predictions"],"Prediction count mismatch")
    for k in ("measured","candidate","teacher"):
        require(close(sums[k+"_nll"]/n,s[k+"_nll"]) and
                close(math.exp(sums[k+"_nll"]/n),s[k+"_perplexity"]) and
                close(sums[k+"_correct"]/n,s[k+"_next_token_accuracy"]),"Summary mismatch")
        if k!="measured":
            require(close(sums[k+"_agree"]/n,s[k+"_top1"]) and
                    close(math.sqrt(sums[k+"_sse"]/max(sums[k+"_energy"],1e-30)),s[k+"_logit_rmse"]),
                    "Summary agreement/RMSE mismatch")
    require(close(s["measured_nll"]-s["teacher_nll"],s["delta_nll_vs_teacher"]),"NLL delta mismatch")
    # Verify measured table covers each signed digit pair and agrees with raw decoding.
    from qcenn_qml.qcenn32_v60_integer import decode_accumulator
    f=root/"integer-table-audit.json"; audit=read(f); seen=set()
    for rec in audit:
        require(rec["bits"]==5 and rec["width"]==10 and rec["qubits"]==32 and
                len(rec["a"])==len(rec["b"])==1,"Invalid integer circuit metadata")
        a,b=rec["a"][0],rec["b"][0]
        require(-15<=a<=15 and -15<=b<=15 and (a,b) not in seen,"Invalid table coordinates")
        require(decode_accumulator(rec["counts"],5,10,4)==rec["value"]==a*b,
                "Invalid reversible table readout")
        seen.add((a,b))
    require(len(seen)==961,"Incomplete measured table")
    hashes[f.name]=sha(f)
    # Stream raw sample audit, checking index, exact per-kind counts and shots.
    expected=Counter(); expected_shots=Counter()
    for key,count in p["by_operator_per_window"].items():
        layer,_,kind=key.split(":",2); tag=(layer,kind)
        expected[tag]+=count*len(r["rows"])
        expected_shots[tag]+=p["shots_by_operator_per_window"][key]*len(r["rows"])
    counts=Counter(); shots=Counter(); index=0
    raw=root/"measurements.jsonl"; digest=hashlib.sha256()
    with raw.open("rb") as stream:
        for line in stream:
            digest.update(line); rec=json.loads(line)
            require(rec["circuit_index"]==index and 0<rec["qubits"]<=32,"Invalid sampled audit sequence")
            require(all(type(x) is int and x>0 for x in rec["counts"].values()),"Invalid raw counts")
            tag=(str(rec["layer"]),rec["kind"]); counts[tag]+=1
            shots[tag]+=sum(rec["counts"].values()); index+=1
    require(counts==expected and shots==expected_shots,"Sampled audit accounting mismatch")
    hashes[raw.name]=digest.hexdigest()
    for k,rec in r["integer_operator_resources"].items():
        require(rec["digit_lookups"]==p["integer_lookups_by_operator_per_window"][k]*len(r["rows"])
                and rec["outputs"]==p["integer_outputs_by_operator_per_window"][k]*len(r["rows"]),
                "Integer lookup accounting mismatch")
    require(set(r["integer_operator_resources"])==set(p["integer_lookups_by_operator_per_window"]),
            "Incomplete integer coverage")
    return hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline",type=Path,required=True)
    p.add_argument("--v3-dir",type=Path,default=Path("results/qcenn24-qmemory-v3"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--repo-id",default="vtava/QCeNN-Qwen3.5-0.8B-V6")
    p.add_argument("--publish",action="store_true")
    a=p.parse_args()
    pipe=read(a.pipeline)
    require(pipe["status"]=="FULL_MODEL_EVALUATION_VERIFIED" and
            pipe["full_model_generalization_verified"] is True,"Full-model evaluation not verified")
    profile=pipe["profile"]; stages=pipe["stages"]
    require([(x["prefix_layers"],x["heldout"]) for x in stages]==
            [(1,False),(2,False),(4,False),(8,False),(12,False),(16,False),(24,False),(24,True)],
            "Complete staged sequence required")
    evidence=[("prefix1",Path(pipe["initial_report"]),1,False)]+[
        (x["stage"],Path(x["report"]),x["prefix_layers"],x["heldout"]) for x in stages]
    results={}; source_hashes=None
    for name,path,prefix,final in evidence:
        print("VERIFY",name,flush=True)
        r=read(path); result=validate_report(r,profile,prefix,final)
        result["artifact_sha256"]=verify_artifacts(path,r)
        result["report_sha256"]=sha(path)
        result["source"]=r.get("source")
        hashes=r.get("source",{}).get("source_sha256")
        require(isinstance(hashes,dict) and hashes,"Missing source provenance")
        if source_hashes is None: source_hashes=hashes
        require(hashes==source_hashes,"Execution source changed between stages")
        results[name]=result
    final=read(evidence[-1][1])
    checkpoint=a.v3_dir/"training"/"final"
    manifest=read(checkpoint/"candidate.json")
    weights=checkpoint/"candidate.safetensors"
    require(sha(weights)==manifest["candidate_sha256"]==final["identity"]["candidate_sha"],
            "Adapter weights differ from tested checkpoint")
    require(manifest["base_revision"]==final["identity"]["revision"],"Base revision mismatch")
    root=Path(__file__).resolve().parents[1]
    require(Path.cwd().resolve()==root,"Run from repository root")
    # Archive only committed source. Check exact evaluated source bytes after extraction.
    tracked=subprocess.check_output(["git","archive","--format=zip","HEAD","src","scripts",
        "experiments","pyproject.toml","LICENSE","NOTICE.md","CITATION.cff"],cwd=root)
    a.output.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(tracked)) as z:
        z.extractall(a.output)
    for name,digest in source_hashes.items():
        require(sha(a.output/name)==digest,"Packaged source differs from measured source: "+name)
    dest=a.output/"checkpoint"/"training"/"final"
    dest.mkdir(parents=True)
    for name in ("candidate.json","candidate.safetensors"):
        shutil.copy2(checkpoint/name,dest/name)
    # Preserve evaluation summaries and digests rather than huge raw audit files.
    (a.output/"evaluation").mkdir()
    (a.output/"evaluation"/"verified-results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    (a.output/"evaluation"/"final-report.json").write_text(json.dumps(final,indent=2,allow_nan=False))
    (a.output/"release-config.json").write_text(json.dumps({
        "version":VERSION,"profile":profile,"base_model":final["identity"]["model"],
        "base_revision":final["identity"]["revision"],"candidate_sha256":sha(weights),
        "full_model_generalization_verified":True,"configuration":final["configuration"],
        "source_sha256":source_hashes},indent=2,allow_nan=False))
    s=final["summary"]; t=final["total_resources"]
    card=f"""---
license: other
license_name: qcenn-qml-nc-commercial
license_link: LICENSE
base_model: Qwen/Qwen3.5-0.8B
tags:
- quantum-machine-learning
- hybrid-quantum-classical
- qiskit
- safetensors
---

# QCeNN-Qwen3.5-0.8B V6 — {profile}

Research implementation by Vahid Tavakkoli and Kabeh Mohsenzadegan.
Full 24-layer measured-hybrid evaluation passed for this precision profile.

## Architecture and execution
The original base weights are downloaded from the pinned Qwen revision
`{final["identity"]["revision"]}`. This repository contains the evaluated
QCeNN bank/calibration safetensors and Python runtime, not a standalone
Transformers AutoModel checkpoint. The base model is Apache-2.0; original
QCeNN material retains the included custom non-commercial research license.
Third-party rights remain separate. Only text inference was evaluated.

The runtime generates a 32-qubit reversible digit table with 961 circuits;
dense contractions reuse measured values via classical lookups and radix
accumulation. Other selected arithmetic uses sampled quantum circuits.
Classical embedding, range encoding and orchestration remain explicit.
This is simulator-based hybrid inference, not a coherent end-to-end QPU,
quantum training, or proof of quantum speedup.

## Verified full-model evaluation
- Predictions: {s["predictions"]}; distinct windows: {s["windows"]}
- Teacher top-1 agreement: {s["teacher_top1"]:.6f}
- Teacher relative logit RMSE: {s["teacher_logit_rmse"]:.6f}
- Maximum hidden relative RMSE vs teacher: {final["prefix_max_hidden_rmse_vs_teacher"]:.6f}
- Teacher NLL increase: {s["delta_nll_vs_teacher"]:.6f}
- Measured perplexity: {s["measured_perplexity"]:.6f}
- Teacher perplexity: {s["teacher_perplexity"]:.6f}
- Sampled/total circuits: {final["plan"]["sampled_circuits"]:,} / {t["circuits"]:,}
- Total shots: {t["shots"]:,}
- Classical integer digit lookups: {t["integer_digit_lookups"]:,}

Evaluation summaries, source hashes and raw evidence digests are included.
The original QLM2 raw audits and saved logits were checked before packaging;
their large files are not included. Held-out WikiText-2 offsets are disjoint
from the excluded V5.2 test offsets, not guaranteed unseen pretraining text.

## Run locally
Clone/download the entire model repository, enter its root and install
the evaluated dependencies. Use the custom predictor; it defaults to
resource planning and requires explicit budgets and --execute to sample.

```bash
python -m pip install -e '.[accelerated,teacher]' 'transformers==5.25.1'
export PYTHONPATH="$PWD/src:$PWD/scripts"
python experiments/predict_qcenn32_v60.py --bundle . --prompt "The future of quantum computing" --output results/predict-plan --device cuda --threads 32 --shot-cap 10000000000000 --circuit-cap 100000000 --lookup-cap 1000000000000
```

The example caps are illustrative planning limits, not recommended compute
budgets. The predictor returns the next-token distribution's top entries,
not an interactive chat service. Actual latency may be substantial.

## Citation and license
QCeNN-QML — Vahid Tavakkoli (2026).
https://github.com/vtavakkoli/QCeNN-QML

See LICENSE, NOTICE.md and CITATION.cff. Commercial use of original
QCeNN material requires a separate written paid license.
"""
    (a.output/"README.md").write_text(card)
    print("BUNDLE_READY",a.output,flush=True)
    if a.publish:
        from huggingface_hub import HfApi
        api=HfApi()
        api.create_repo(a.repo_id,repo_type="model",private=False,exist_ok=False)
        api.upload_folder(repo_id=a.repo_id,repo_type="model",folder_path=str(a.output),
                          commit_message="Publish verified QCeNN V6 hybrid research model")
        print("PUBLISHED https://huggingface.co/"+a.repo_id,flush=True)


if __name__=="__main__":
    main()
