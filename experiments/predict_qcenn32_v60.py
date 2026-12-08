#!/usr/bin/env python3
"""Budget-gated next-token inference with the qualified V6.0 hybrid runtime.

No native fallback and no claim of interactive generation speed. Default
mode is planning. Every real inference regenerates the measured digit table
and measures the selected sampled routes. Only full 24-layer scope allowed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import os

from run_qcenn32_v60_final import validate_report, require, read, VERSION
from export_qcenn32_v60_hf import sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=32)
    p.add_argument("--shot-cap",type=int,required=True)
    p.add_argument("--circuit-cap",type=int,required=True)
    p.add_argument("--lookup-cap",type=int,required=True)
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--seed",type=int,default=20261218)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    require(2<=args.threads<=len(os.sched_getaffinity(0)) and
            min(args.shot_cap,args.circuit_cap,args.lookup_cap,args.top_k)>0
            and args.top_k<=100,"Invalid resource or top-k limits")
    bundle=args.bundle.resolve()
    require(bundle==Path(__file__).resolve().parents[1],"Run the predictor from the qualified bundle")
    manifest=read(bundle/"release-config.json")
    final=read(bundle/"evaluation/final-report.json")
    require(manifest["version"]==VERSION and manifest["full_model_generalization_verified"] is True,
            "Unqualified release")
    validate_report(final,manifest["profile"],24,True)
    require(manifest["configuration"]==final["configuration"],"Release policy mismatch")
    for name,digest in manifest["source_sha256"].items():
        require(sha(bundle/name)==digest,"Runtime source integrity failed: "+name)
    state=bundle/"checkpoint/training/final"
    require(sha(state/"candidate.safetensors")==manifest["candidate_sha256"]==
            final["identity"]["candidate_sha"],"Checkpoint hash mismatch")

    import torch
    from qcenn_qml.qcenn32_v60 import V60Backend,PrecisionMeasured,shots_for,table_cost
    from qcenn_qml.qcenn32_v54 import classical_embedding
    from qcenn_qml.qwen35_qfull import qfull
    from qcenn_qml.qwen35_hybrid import module_map
    from run_qcenn32_v60 import verify_scope,actual_counts
    from run_qwen35_final import base,checked_state,dump

    c=dict(final["configuration"])
    c.update(device=args.device,threads=args.threads,compile_workers=args.threads-1,
             worker_threads=1,seed=args.seed,windows=1,shards=1,shard_index=0,
             output_dir=str(args.output),v3_dir=str(bundle/"checkpoint"),
             max_circuits=args.circuit_cap,max_total_shots=args.shot_cap,
             max_integer_lookups=args.lookup_cap,prefix_prerequisite=None,
             resume=False,plan_only=not args.execute,execute_full=args.execute)
    a=SimpleNamespace(**c)
    tok,model=base(a)
    bank,cal,conf=checked_state(model,state,a.device)
    ids=tok(args.prompt,return_tensors="pt",add_special_tokens=False)["input_ids"].to(a.device)
    require(ids.ndim==2 and ids.shape[0]==1 and 2<=ids.shape[1]<=128,
            "Prompt must tokenize to 2–128 tokens")
    a.seq_len=int(ids.shape[1])
    a.token_ids=",".join(map(str,ids[0].tolist()))
    full,delta=module_map(model)
    kwargs=dict(mode="full",shots=a.shots,seed=a.seed,device=a.device,block=conf["block"],precision=a)
    args.output.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING","profile":manifest["profile"],
            "configuration":vars(a),"identity":final["identity"],"physical_qpu":False,
            "fully_coherent_model":False,"integer_table_reuse":True}
    dump(args.output/"report.json",report)
    m=None
    try:
        with torch.inference_mode():
            plan=V60Backend(**kwargs,planning=True)
            with classical_embedding(model,plan),qfull(model,bank,cal,plan):
                shape=model(input_ids=ids,use_cache=False).logits.shape
            verify_scope(plan,full,delta)
        require(tuple(shape)==(1,a.seq_len,248320),"Invalid planned vocabulary shape")
        sampled=sum(plan.planned.values()); table=table_cost(a.integer_bits)
        shots=sum(n*shots_for(k.split(":",2)[2],a) for k,n in plan.planned.items())
        lookups=sum(plan.integer_planned.values())
        report["plan"]={"circuits":sampled+table,"shots":shots+table*a.integer_shots,
                        "integer_digit_lookups":lookups,"sampled_circuits":sampled,
                        "sampled_shots":shots,"integer_table_circuits":table,
                        "by_operator":plan.planned,"integer_by_operator":plan.integer_planned}
        dump(args.output/"report.json",report)
        if not args.execute:
            report["status"]="PLANNED"
            return
        require(sampled+table<=a.max_circuits and shots+table*a.integer_shots<=a.max_total_shots
                and lookups<=a.max_integer_lookups,"Inference budget exceeded")
        a.planned_circuits=sampled
        m=PrecisionMeasured(a,args.output); m.sample=0
        sim=m.prepare_integer()
        dump(args.output/"integer-table-audit.json",sim.audit)
        with torch.inference_mode():
            b=V60Backend(**kwargs,measured=m)
            with classical_embedding(model,b),qfull(model,bank,cal,b):
                logits=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
            verify_scope(b,full,delta)
        require(b.planned==plan.planned and b.integer_planned==plan.integer_planned
                and b.integer_outputs==plan.integer_outputs,"Route coverage differs from preflight")
        expected=Counter(); expected_shots=Counter()
        for key,n in plan.planned.items():
            layer,_,kind=key.split(":",2); tag=(int(layer),kind)
            expected[tag]+=n; expected_shots[tag]+=n*shots_for(kind,a)
        require(actual_counts(m)==dict(expected) and actual_counts(m,"shots")==dict(expected_shots),
                "Sampled operator accounting mismatch")
        require(m.stats["circuits"]==sampled and m.stats["shots"]==shots
                and sim.stats["circuits"]==table and sim.stats["shots"]==table*a.integer_shots
                and max(m.stats["max_qubits"],sim.stats["max_qubits"])<=32,
                "Resource accounting mismatch")
        require(set(m.integer_engine.stats)==set(plan.integer_planned),"Integer coverage mismatch")
        for key,rec in m.integer_engine.stats.items():
            require(rec["digit_lookups"]==plan.integer_planned[key]
                    and rec["outputs"]==plan.integer_outputs[key],"Integer lookup count mismatch")
        require(tuple(logits.shape)==(a.seq_len,248320) and torch.isfinite(logits).all(),
                "Invalid measured logits")
        values,indices=logits[-1].softmax(-1).topk(args.top_k)
        report["next_tokens"]=[{"token_id":int(i),"text":tok.decode([int(i)]),"probability":float(v)}
                               for v,i in zip(values,indices)]
        report["total_resources"]={"circuits":sampled+table,"shots":shots+table*a.integer_shots,
            "integer_digit_lookups":lookups,"max_qubits":max(m.stats["max_qubits"],sim.stats["max_qubits"])}
        report["status"]="MEASURED_INFERENCE_COMPLETE"
    except BaseException as exc:
        report["status"]="FAILED"; report["error"]=str(exc); raise
    finally:
        if m is not None: m.close()
        dump(args.output/"report.json",report)
        print(json.dumps({k:v for k,v in report.items() if k not in ("configuration","plan")},indent=2),flush=True)


if __name__=="__main__":
    main()
