#!/usr/bin/env python3
"""Independent post-run V5.9 artifact verification (no model or QPU loading).

Checks saved full-vocabulary logits, SHA256, metrics, all selected operator
circuit/shot totals, hidden gates, and final held-out window identity.
The optional JSONL pass streams raw audit records without loading the file.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np

VERSION="qcenn32-v5.9-progressive"


def require(condition,message):
    if not condition:
        raise ValueError(message)


def close(x,y):
    return math.isfinite(float(x)) and math.isfinite(float(y)) and math.isclose(
        float(x),float(y),rel_tol=3e-5,abs_tol=3e-5)


def verify_report(path,final=False,audit=False):
    path=Path(path); r=json.loads(path.read_text())
    c=r["configuration"]; p=r["plan"]; resources=r["resources"]; s=r["summary"]
    rows=r["rows"]; prefix=c["prefix_layers"]
    require(r["version"]==VERSION,"Wrong report version")
    require(r["status"] in ("DIAGNOSTIC_PASS","SIMULATION_PASS"),"Run not successful")
    require(r.get("quality_gate_passed") is True and r.get("prefix_hidden_gate_passed") is True,
            "Quality or hidden gate failed")
    require(not c["sample_families"] and not c.get("integer_probe_only") and c["shards"]==1,
            "Not an unsharded sampled full-prefix experiment")
    require(c["min_top1"]>=.95 and c["max_logit_rmse"]<=.05 and c["max_nll_increase"]<=.05,
            "Relaxed thresholds")
    require(r.get("physical_qpu") is False and r.get("fully_coherent_model") is False
            and r.get("no_classical_target_fallback") is True,"Incorrect execution semantics")
    require(r["identity"]["v3_sha"]==c["expected_v3_sha"],"Teacher identity mismatch")
    expected=c["expected_v3_sha"] if c["checkpoint"]=="v3" else c["expected_candidate_sha"]
    require(r["identity"]["candidate_sha"]==expected,"Candidate identity mismatch")
    require(len(rows)==c["windows"] and len({row["window"] for row in rows})==len(rows)
            and set(r["window_ids"])=={row["window"] for row in rows},"Window coverage mismatch")
    n=sum(row["predictions"] for row in rows)
    require(n==s["predictions"]==c["windows"]*(c["seq_len"]-1),"Prediction count mismatch")
    require(p["circuits"]==resources["circuits"]>0 and p["shots"]==resources["shots"]>0,
            "Resource totals mismatch")
    require(0<resources["max_qubits"]<=c["max_qubits"]<=32,"Qubit limit")
    expected_counts=Counter(); expected_shots=Counter()
    for key,count in p["by_operator_per_window"].items():
        layer,family,kind=key.split(":",2)
        expected_counts[(layer,kind)]+=count*len(rows)
        expected_shots[(layer,kind)]+=p["shots_by_operator_per_window"][key]*len(rows)
    actual_counts={(layer,k):v["circuits"] for layer,rec in resources["layers"].items()
                   for k,v in rec["kinds"].items()}
    actual_shots={(layer,k):v["shots"] for layer,rec in resources["layers"].items()
                  for k,v in rec["kinds"].items()}
    require(dict(expected_counts)==actual_counts and dict(expected_shots)==actual_shots,
            "Operator resource mismatch")
    require(sum(actual_counts.values())==p["circuits"] and sum(actual_shots.values())==p["shots"],
            "Operator totals do not reconcile")
    for i in range(prefix):
        require(any(k.startswith(f"{i}:mlp:") for k in p["by_operator_per_window"]),
                "Missing sampled MLP layer "+str(i))
    if prefix==24:
        require("-1:head:lm-head" in p["by_operator_per_window"]
                and r.get("all_routed_nonembedding_arithmetic_measured") is True,
                "Missing full-vocabulary head/full arithmetic coverage")
    for key in ("hidden_rmse_vs_teacher","hidden_rmse_vs_expectation"):
        values=[row[key][str(i)] for row in rows for i in range(prefix)]
        require(all(math.isfinite(v) and 0<=v<=c["max_logit_rmse"] for v in values),
                "Hidden gate failed: "+key)
        field="prefix_max_hidden_rmse_vs_teacher" if key.endswith("teacher") else "prefix_max_hidden_rmse"
        require(close(max(values),r[field]),"Hidden summary mismatch")
    sums=Counter()
    for row in rows:
        file=path.parent/f'logits-{row["window"]}.npz'
        with file.open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==row["logits_sha256"],
                    "Logit file digest mismatch")
        with np.load(file,allow_pickle=False) as data:
            ids=data["input_ids"]
            require(ids.shape==(c["seq_len"],) and ids.tolist()==row["input_ids"],"Token identity mismatch")
            arrays={k:data[k].astype(np.float64) for k in ("measured","candidate","teacher","native")}
        for arr in arrays.values():
            require(arr.shape==(c["seq_len"],p["vocabulary"]) and np.isfinite(arr).all(),
                    "Invalid full-vocabulary logits")
        hidden=path.parent/f'hidden-{row["window"]}.npz'
        with hidden.open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==row["hidden_sha256"],
                    "Hidden file digest mismatch")
        with np.load(hidden,allow_pickle=False) as data:
            for i in range(24):
                z=data[f"measured_{i}"].astype(np.float64)
                require(np.isfinite(z).all() and z.ndim>=2 and z.shape[-2]==c["seq_len"],
                        "Invalid measured hidden tensor")
                for kind in ("teacher","expectation"):
                    ref=data[f"{kind}_{i}"].astype(np.float64)
                    require(z.shape==ref.shape and np.isfinite(ref).all(),"Invalid reference hidden tensor")
                    value=float(np.linalg.norm(z-ref)/max(np.linalg.norm(ref),1e-30))
                    require(close(value,row[f"hidden_rmse_vs_{kind}"][str(i)]),
                            f"Hidden tensor metric mismatch: {kind}, layer {i}")
        target=ids[1:]; require(np.all((target>=0)&(target<p["vocabulary"])),"Target out of vocabulary")
        z=arrays["measured"][:-1]; nn=len(target)
        zmax=z.max(-1,keepdims=True)
        zp=z-zmax-np.log(np.exp(z-zmax).sum(-1,keepdims=True))
        require(row["predictions"]==nn,"Invalid row prediction count")
        for key,arr in arrays.items():
            x=arr[:-1]; maximum=x.max(-1)
            logz=maximum+np.log(np.exp(x-maximum[:,None]).sum(-1))
            nll=float((logz-x[np.arange(nn),target]).sum())
            match=int((x.argmax(-1)==target).sum())
            require(close(nll,row[key+"_nll_sum"]) and match==row[key+"_target_matches"],
                    "NLL/accuracy mismatch: "+key)
            sums[key+"_nll_sum"]+=nll; sums[key+"_target_matches"]+=match
            if key in ("teacher","native"):
                xm=x.max(-1,keepdims=True)
                lp=x-xm-np.log(np.exp(x-xm).sum(-1,keepdims=True))
                kl=float(np.sum(np.exp(lp)*(lp-zp)))
                require(close(kl,row[key+"_kl_sum"]),"KL mismatch: "+key)
                sums[key+"_kl_sum"]+=kl
            if key!="measured":
                agree=int((x.argmax(-1)==z.argmax(-1)).sum())
                sse=float(np.square(x-z).sum()); energy=float(np.square(x).sum())
                require(agree==row[key+"_matches"] and close(sse,row[key+"_sse"])
                        and close(energy,row[key+"_energy"]),"Logit metric mismatch: "+key)
                sums[key+"_matches"]+=agree; sums[key+"_sse"]+=sse; sums[key+"_energy"]+=energy
    for key in ("measured","candidate","teacher","native"):
        require(close(sums[key+"_nll_sum"]/n,s[key+"_nll"])
                and close(math.exp(sums[key+"_nll_sum"]/n),s[key+"_perplexity"])
                and close(sums[key+"_target_matches"]/n,s[key+"_next_token_accuracy"]),
                "Aggregate NLL/accuracy mismatch: "+key)
        if key!="measured":
            require(close(sums[key+"_matches"]/n,s[key+"_top1"])
                    and close(math.sqrt(sums[key+"_sse"]/max(sums[key+"_energy"],1e-30)),s[key+"_logit_rmse"]),
                    "Aggregate logit metric mismatch: "+key)
    for k in ("teacher","native"):
        require(close(sums[k+"_kl_sum"]/n,s[k+"_mean_kl_to_measured"]),"Aggregate KL mismatch: "+k)
    for k in ("candidate","teacher"):
        require(s[k+"_top1"]>=c["min_top1"] and s[k+"_logit_rmse"]<=c["max_logit_rmse"],
                "Output agreement/relative RMSE gate failed")
    require(close(s["measured_nll"]-s["teacher_nll"],s["delta_nll_vs_teacher"])
            and s["delta_nll_vs_teacher"]<=c["max_nll_increase"],"NLL gate failed")
    if final:
        require(prefix==24 and r["status"]=="SIMULATION_PASS"
                and r.get("full_model_generalization_passed") is True
                and r.get("generalization_sample_size_gate") is True
                and n>=max(100,c["min_predictions"]) and len(rows)>=2,
                "Final held-out gate not passed")
        dataset=r["dataset"]; offsets=dataset["all_offsets"]
        require(dataset["independent_test_windows"] is True and len(offsets)==len(rows)
                and not c.get("token_ids"),"Not independent held-out windows")
        require(all(b-a>=c["seq_len"] for a,b in zip(sorted(offsets),sorted(offsets)[1:])),
                "Overlapping held-out windows")
        require(all(o+c["seq_len"]<=v or o>=v+64 for o in offsets for v in dataset["excluded_v52_offsets"]),
                "Held-out windows overlap excluded V5.2 data")
    if audit:
        counts=Counter(); shots=Counter(); index=0
        with (path.parent/"measurements.jsonl").open() as f:
            for line in f:
                rec=json.loads(line); key=(str(rec["layer"]),rec["kind"])
                require(rec["circuit_index"]==index,"Audit circuit index mismatch")
                require(0<rec["qubits"]<=c["max_qubits"],"Audit qubit width mismatch")
                require(all(type(v) is int and v>0 for v in rec["counts"].values()),"Invalid raw counts")
                counts[key]+=1; shots[key]+=sum(rec["counts"].values()); index+=1
        require(dict(counts)==actual_counts and dict(shots)==actual_shots,"Raw audit totals mismatch")
    return {"status":"VERIFIED","report":str(path),"prefix_layers":prefix,
            "full_model_generalization_verified":bool(final),"predictions":n,
            "circuits":p["circuits"],"shots":p["shots"],"raw_audit_verified":audit,
            "summary":s,"prefix_max_hidden_rmse":r["prefix_max_hidden_rmse"],
            "prefix_max_hidden_rmse_vs_teacher":r["prefix_max_hidden_rmse_vs_teacher"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--final",action="store_true")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=verify_report(a.report,a.final,a.audit)
    value=json.dumps(result,indent=2,allow_nan=False)
    if a.output: a.output.write_text(value)
    print(value)


if __name__=="__main__":
    main()
