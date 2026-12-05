#!/usr/bin/env python
"""V3 bounded actual-model circuit measurement, with optional V2 operators.

Training/evaluation/export use run_qwen35_qfull.py --persistent-memory.
This script tests the persistent memory circuit on real DeltaNet tensors.
"""
import argparse
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import torch

from qcenn_qml.qwen35_attention import save_report
from qcenn_qml.qwen35_hybrid import module_map
from qcenn_qml.qwen35_qfull import NarrowMeasured, NEW, qfull
from qcenn_qml.qwen35_qmemory import QMemoryBackend, PersistentMemoryRunner, MEMORY_VERSION
from run_qwen35_final import base, read, fresh, source
from run_qwen35_qfull import PARENT_SHA,V2_SHA,parent_v2,load_qfull,archive

OPS=("attention","mlp","head","projection","conv","gates","rope","normalization","adapter","residual")

def indices(value,valid):
    result=list(valid) if value=="all" else [int(x) for x in value.split(",") if x]
    if not result or len(result)!=len(set(result)) or not set(result)<=set(valid):
        raise ValueError("Invalid scope: "+value)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["measure"])
    p.add_argument("--run-dir",required=True)
    p.add_argument("--v2-dir",default="results/qcenn24-qfull-v2")
    p.add_argument("--v2-sha",default=V2_SHA)
    p.add_argument("--v1-sha",default=PARENT_SHA)
    p.add_argument("--candidate",choices=["v2","initial","final"],default="final")
    p.add_argument("--bundle",help="Local V3 standalone bundle; no upstream download")
    p.add_argument("--measure-name",default="measured-memory")
    p.add_argument("--memory-layers",default="0")
    p.add_argument("--memory-heads",default="0")
    p.add_argument("--memory-columns",default="0,1,2,3")
    p.add_argument("--memory-scale",type=float,default=1.)
    p.add_argument("--flag-mode",choices=["deferred","reset"],default="deferred")
    p.add_argument("--operator-families",default="")
    p.add_argument("--operator-layers",default="0,3")
    p.add_argument("--operator-kinds",default="")
    p.add_argument("--head-size",type=int,default=0)
    p.add_argument("--token-ids",default="264,3177,198")
    p.add_argument("--shots",type=int,default=65536)
    p.add_argument("--min-reference-hits",type=int,default=64)
    p.add_argument("--max-qubits",type=int,default=20)
    p.add_argument("--max-circuits",type=int,default=10000)
    p.add_argument("--batch-circuits",type=int,default=16)
    p.add_argument("--block",type=int,default=128)
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--plan-only",action="store_true")
    args=p.parse_args()
    args.persistent_memory=True
    if min(args.shots,args.threads,args.max_circuits,args.batch_circuits,args.min_reference_hits)<1 or not 1<=args.max_qubits<=24 or not math.isfinite(args.memory_scale) or args.memory_scale<=0 or args.block<2 or args.block>256 or args.block&(args.block-1):
        p.error("Invalid resource settings")
    if Path(args.measure_name).name!=args.measure_name or args.measure_name in (".",".."):
        p.error("Invalid output name")
    root=Path(args.run_dir)
    if args.bundle:
        from transformers import AutoModelForImageTextToText,AutoTokenizer
        bundle=Path(args.bundle)
        if args.candidate!="final": raise ValueError("Bundle contains only final V3 candidate")
        torch.set_num_threads(args.threads)
        tok=AutoTokenizer.from_pretrained(bundle/"backbone",local_files_only=True)
        dtype=torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        model=AutoModelForImageTextToText.from_pretrained(bundle/"backbone",local_files_only=True,
            attn_implementation="eager",dtype=dtype).to(args.device).eval().requires_grad_(False)
        bank,cal,conf=load_qfull(model,bundle/"candidate",args)
    else:
        tok,model=base(args)
        if args.candidate=="v2": bank,cal,conf=parent_v2(model,args)
        else: bank,cal,conf=load_qfull(model,root/"training"/args.candidate,args)
    full,delta=module_map(model)
    layers=indices(args.memory_layers,sorted(delta))
    heads=indices(args.memory_heads,range(min(delta[i].num_v_heads for i in layers)))
    cols=indices(args.memory_columns,range(min(delta[i].head_v_dim for i in layers)))
    op_layers=indices(args.operator_layers,[-1,*sorted(set(full)|set(delta))])
    op_fams=OPS if args.operator_families=="all" else tuple(x for x in args.operator_families.split(",") if x)
    if not set(op_fams)<=set(OPS) or len(op_fams)!=len(set(op_fams)): raise ValueError("Invalid operator scope")
    op_kinds=tuple(x for x in args.operator_kinds.split(",") if x)
    vocab=model.get_output_embeddings().weight.shape[0]
    seq=[int(x) for x in args.token_ids.split(",")]
    if len(seq)<2 or any(not 0<=i<vocab for i in seq) or not 0<=args.head_size<=vocab:
        raise ValueError("Invalid input or head subset")
    head_ids=sorted(random.Random(args.seed+1).sample(range(vocab),args.head_size)) if args.head_size else None
    ids=torch.tensor([seq],device=args.device)
    kwargs=dict(families=NEW,block=args.block,memory_layers=layers,memory_heads=heads,memory_columns=cols,
                memory_scale=args.memory_scale,flag_mode=args.flag_mode,
                measure_families=op_fams,measure_layers=op_layers,measure_kinds=op_kinds)
    plan={}
    with torch.inference_mode():
        b=QMemoryBackend(args.shots,0.,args.seed,args.device,memory_plan=plan,planning=True,**kwargs)
        with qfull(model,bank,cal,b,head_ids=head_ids):
            expected=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
    if set(plan)!=set(map(str,layers)): raise RuntimeError("Requested memory layer not called")
    if not torch.isfinite(expected).all(): raise RuntimeError("Nonfinite mean logits")
    if op_fams and (set(op_fams)-{k.split(":",2)[1] for k in b.planned} or set(op_kinds)-{k.split(":",2)[2] for k in b.planned}):
        raise RuntimeError("Requested operator family/kind not called")
    mem_n=sum(x["circuits"] for x in plan.values()); op_n=sum(b.planned.values()); n=mem_n+op_n
    info={"memory":plan,"operators":b.planned,"memory_circuits":mem_n,"operator_circuits":op_n,
          "total_circuits":n,"total_shots":n*args.shots,"min_expected_anchor_hits":args.shots*min(x["minimum_reference_probability"] for x in plan.values()),
          "scope":"Actual model tensors; selected memory coordinates and optional selected V2 operators only"}
    print("PLAN",json.dumps(info,indent=2),flush=True)
    if args.plan_only: return
    if n>args.max_circuits: raise RuntimeError("Circuit budget too low; inspect --plan-only")
    if max(x["max_qubits"] for x in plan.values())>args.max_qubits or info["min_expected_anchor_hits"]<args.min_reference_hits:
        raise RuntimeError("Width or reference-shot budget too low")
    out=fresh(root/args.measure_name)
    mem_dir=out/"memory"; mem_dir.mkdir()
    mem=PersistentMemoryRunner(SimpleNamespace(**{**vars(args),"max_circuits":mem_n}),mem_dir)
    op=None
    if op_n:
        op_dir=out/"operators"; op_dir.mkdir()
        op_args=SimpleNamespace(**{**vars(args),"max_circuits":op_n,"value_group":8,"softmax_bits":8,
                                  "softmax_fraction_bits":4,"max_softmax_qubits":args.max_qubits})
        op=NarrowMeasured(op_args,op_dir); op.sample=0
    import qiskit,qiskit_aer
    report={"status":"RUNNING",**source(),"candidate_sha256":conf["candidate_sha256"],
            "memory_version":MEMORY_VERSION,"candidate_origin":args.candidate,
            "parent_v2_candidate_sha256":args.v2_sha,"qiskit":qiskit.__version__,"aer":qiskit_aer.__version__,
            "physical_qpu":False,"fully_coherent_inference":False,"plan":info,
            "scope":{"input_ids":seq,"memory_layers":layers,"memory_heads":heads,"memory_columns":cols,
                     "operator_families":op_fams,"operator_layers":op_layers,"operator_kinds":op_kinds,
                     "head_ids":head_ids,"flag_mode":args.flag_mode,"memory_scale":args.memory_scale},
            "classical_boundary":["embedding lookup","input coefficient encoding and 2x2 SVD",
                 "unselected operators/coordinates use classical expectation","prefix replay for separate output readouts",
                 "intermediate cross-operator classical communication","host readout and token selection"],
            "no_classical_target_fallback":True,"shots_per_circuit":args.shots,
            "memory_resources":mem.stats,"operator_resources":op.stats if op else {},
            "resources":{"circuits":0,"shots":0}}
    save_report(out,report)
    try:
        actual_plan={}
        with torch.inference_mode():
            actual=QMemoryBackend(args.shots,0.,args.seed,args.device,memory_runner=mem,memory_plan=actual_plan,
                                  measured=op,**kwargs)
            with qfull(model,bank,cal,actual,head_ids=head_ids):
                z=model(input_ids=ids,use_cache=False).logits[0].float().cpu()
        if mem.stats["circuits"]!=mem_n or (op.stats["circuits"] if op else 0)!=op_n:
            raise RuntimeError("Measured count differs from preflight")
        if set(actual_plan)!=set(plan) or actual.planned!=b.planned:
            raise RuntimeError("Measured operator scope differs from preflight")
        if not torch.isfinite(z).all(): raise RuntimeError("Nonfinite measured logits")
        report["actual_memory_plan"]=actual_plan
        report["local_memory_errors"]=actual.memory_errors
        err=np.array([r["measured"]-r["expected"] for r in actual.memory_errors])
        ref=np.array([r["expected"] for r in actual.memory_errors])
        report["memory_metrics"]={"readouts":len(err),"rmse":float(np.sqrt(np.mean(err**2))),
                "mae":float(np.mean(np.abs(err))),"relative_rmse":float(np.linalg.norm(err)/np.linalg.norm(ref)) if np.linalg.norm(ref) else None}
        report["logits"]={"relative_rmse":float(((z-expected).square().sum()/expected.square().sum().clamp_min(1e-20)).sqrt()),
                          "top1_agreement":float((z.argmax(-1)==expected.argmax(-1)).float().mean())}
        if head_ids is None or len(head_ids)==vocab:
            target=ids[0,1:,None].cpu()
            report["logits"]["nll"]={name:float(-x[:-1].log_softmax(-1).gather(-1,target).mean()) for name,x in (("mean",expected),("measured",z))}
        else: report["logits"]["metric_scope"]="Fixed vocabulary subset; no full-vocabulary NLL"
        if op:
            for r in op.stats["local_operator_errors"].values():
                r["rmse"]=math.sqrt(r["sse"]/r["elements"])
                r["mae"]=r["sae"]/r["elements"]
                r["relative_rmse"]=math.sqrt(r["sse"]/r["reference_energy"]) if r["reference_energy"] else None
        report["status"]="COMPLETE"
    except BaseException as exc:
        report["status"]="FAILED"; report["error"]=str(exc); raise
    finally:
        report["resources"]={k:mem.stats[k]+(op.stats.get(k,0) if op else 0) for k in ("circuits","shots","compile_seconds","simulation_seconds","cx_total","cx_shot_weighted")}
        report["resources"].update(max_qubits=max(mem.stats["max_qubits"],op.stats["max_qubits"] if op else 0),
                                   max_depth=max(mem.stats["max_depth"],op.stats["max_depth"] if op else 0))
        save_report(out,report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for path in out.rglob("*"):
                if path.is_file() and path.suffix in (".json",".jsonl"): z.write(path,str(path.relative_to(out)))
        with zipfile.ZipFile(out/"research-results.zip") as z:
            if z.testzip() is not None: raise RuntimeError("CRC failure")
        archive(root)
    print("STATUS COMPLETE QMEMORY_MEASURE",out,flush=True)

if __name__=="__main__":
    main()
