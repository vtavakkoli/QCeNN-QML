#!/usr/bin/env python
"""V4.1 calibrated scale-aware coherent decoder; bounded research prototype."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter
import zipfile

from qcenn_qml.qwen35_qcoherent import (
    Format,decoder_graph,demo_spec,run_basis,circuit,full_register_estimate,
)
from qcenn_qml.qwen35_qcoherent_reference import reference_decoder
from qcenn_qml.qcoherent_scaled import ScaledGraph
from qcenn_qml.qcoherent_compile import compile_optimized,plan_optimized

VERSION="qcoherent-scale-aware-v4.1"


def dump(path,report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def ints(s): return tuple(int(i) for i in s.split(",") if i.strip())


def float_reference(g,outs,spec,fmt,values,steps):
    rows=[]
    for x in values:
        expected,_=reference_decoder(spec,fmt,x,steps,False,real=True)
        trace=g.floating(x)
        actual=[trace[i] for i in outs]
        if actual[:steps]!=expected[:steps] or any(not math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-7)
                                                for a,b in zip(actual[steps:],expected[steps:],strict=True)):
            raise RuntimeError("Independent floating reference differs from graph")
        rows.append(expected)
    return rows


def metrics(g,outs,values,expected,steps,labels=None):
    rows=[]; errors=energy=0.; correct=0
    for j,(x,ref) in enumerate(zip(values,expected,strict=True)):
        codes,stats,trace=g.evaluate_codes(x,outs)
        actual=g.decode_outputs(outs,codes)
        packed=g.packed(x)
        seq=list(map(int,actual[:steps])); target=list(map(int,ref[:steps]))
        logits=actual[steps:]; expected_logits=ref[steps:]
        errors+=sum((a-b)**2 for a,b in zip(logits,expected_logits,strict=True))
        energy+=sum(v*v for v in expected_logits)
        correct+=sum(a==b for a,b in zip(seq,target,strict=True))
        rows.append({"input":labels[j] if labels is not None else j,"input_integer_code":packed,
                     "input_nonzero_words":sum(c!=0 for c in trace[:g.ninputs]),
                     "token_indices":seq,"reference_token_indices":target,
                     "last_logits":logits,"reference_last_logits":expected_logits,
                     "logit_spread":max(logits)-min(logits),"precision_diagnostics":stats,
                     "expected_gate_output":sum(c<<(g.f.bits*i) for i,c in enumerate(codes))})
    n=len(rows)
    total=sum(r["precision_diagnostics"]["quantized_values"] for r in rows)
    saturated=sum(r["precision_diagnostics"].get("saturated_values",0) for r in rows)
    rounded=sum(r["precision_diagnostics"].get("rounded_to_zero",0) for r in rows)
    result={"cases":n,"token_agreement":correct/(n*steps),
            "exact_sequence_agreement":sum(r["token_indices"]==r["reference_token_indices"] for r in rows)/n,
            "relative_logit_rmse":math.sqrt(errors/energy) if energy>1e-30 else None,
            "distinct_input_codes":len({r["input_integer_code"] for r in rows}),
            "zero_input_cases":sum(r["input_integer_code"]==0 for r in rows),
            "zero_logit_cases":sum(not any(r["last_logits"]) for r in rows),
            "tied_logit_cases":sum(r["logit_spread"]==0 for r in rows),
            "distinct_output_sequences":len({tuple(r["token_indices"]) for r in rows}),
            "distinct_reference_sequences":len({tuple(r["reference_token_indices"]) for r in rows}),
            "distinct_logit_vectors":len({tuple(r["last_logits"]) for r in rows}),
            "saturation_fraction":saturated/max(total,1),"rounded_to_zero_fraction":rounded/max(total,1)}
    return result,rows


def quality(m,args):
    reasons=[]
    if m["zero_input_cases"]: reasons.append("zero-valued input encoding")
    if m["distinct_input_codes"]<2: reasons.append("input collision")
    if m["zero_logit_cases"]: reasons.append("zero logit vector")
    if m["distinct_logit_vectors"]<2: reasons.append("constant logits")
    if m["distinct_reference_sequences"]<2: reasons.append("floating slice itself has constant generated sequences")
    if m["distinct_output_sequences"]<2: reasons.append("constant generated sequences")
    if m["token_agreement"]<args.min_agreement: reasons.append("insufficient token agreement with floating slice")
    if m["relative_logit_rmse"] is None or m["relative_logit_rmse"]>args.max_logit_rmse:
        reasons.append("excessive or undefined logit error")
    return reasons


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=["synthetic","v3-slice"],default="v3-slice")
    p.add_argument("--engine",choices=["numerical","plan","basis","aer"],default="numerical")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--v3-dir",default="results/qcenn24-qmemory-v3")
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--layer-ids",default="0,3")
    p.add_argument("--vocab-ids",default="198,264,3177,248046")
    p.add_argument("--hidden",type=int,choices=[2,4],default=2)
    p.add_argument("--coordinate-mode",choices=["first","variance"],default="first")
    p.add_argument("--bits",type=int,choices=[3,4,5],default=4)
    p.add_argument("--generate",type=int,choices=[1,2,3],default=2)
    p.add_argument("--calibration-cases",type=int,default=128)
    p.add_argument("--validation-cases",type=int,default=64)
    p.add_argument("--evaluation-cases",type=int,default=64)
    p.add_argument("--gate-cases",type=int,default=8)
    p.add_argument("--segment-nodes",type=int,default=32)
    p.add_argument("--max-qubits",type=int,default=10000)
    p.add_argument("--max-gates",type=int,default=20000000)
    p.add_argument("--min-agreement",type=float,default=.75)
    p.add_argument("--max-logit-rmse",type=float,default=.5)
    p.add_argument("--headroom",type=float,default=1.15)
    p.add_argument("--percentile",type=float,default=.98)
    p.add_argument("--tune",action="store_true",help="Choose scales on validation only, before evaluating test")
    p.add_argument("--verify-even-if-quality-fails",action="store_true",help="Diagnostic only; does not change quality status")
    p.add_argument("--shots",type=int,default=16)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=20261206)
    p.add_argument("--save-qpy",action="store_true")
    args=p.parse_args()
    if min(args.calibration_cases,args.validation_cases,args.evaluation_cases)<2 or min(args.gate_cases,args.shots,args.threads,args.max_qubits,args.max_gates)<1:
        p.error("Positive budgets and at least two cases per split required")
    if not 0<=args.min_agreement<=1 or not 0<args.max_logit_rmse or args.segment_nodes<0:
        p.error("Invalid gate/segment settings")
    fmt=Format(args.bits,args.bits-2); ids=ints(args.vocab_ids)
    if len(ids)<2 or len(set(ids))!=len(ids) or len(ids)>1<<args.bits: p.error("Vocabulary/index width")
    rng=random.Random(args.seed)
    sizes=(args.calibration_cases,args.validation_cases,args.evaluation_cases)
    identity={}; labels=[None]*3
    if args.source=="synthetic":
        spec=demo_spec(args.hidden,len(ids),len(ints(args.layer_ids)),args.seed)
        spec["vocab_ids"]=list(range(len(ids)))
        vals=[[[rng.uniform(-.05,.05) for _ in range(2*args.hidden)] for _ in range(n)] for n in sizes]
        labels=[[f"synthetic-{k}-{j}" for j in range(n)] for k,n in enumerate(sizes)]
        full=full_register_estimate(bits=args.bits)
    else:
        import torch
        from run_qwen35_final import base,checked_state
        from qcenn_qml.qwen35_qmemory import MEMORY_VERSION
        from qcenn_qml.qwen35_hybrid import module_map
        from qcenn_qml.qwen35_qcoherent_weights import slice_spec,embeddings
        tok,model=base(args)
        bank,cal,conf=checked_state(model,Path(args.v3_dir)/"training"/"final",args.device)
        if conf["candidate_sha256"]!=args.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("V3 checkpoint/architecture identity mismatch")
        w=model.get_input_embeddings().weight.detach()
        if any(not 0<=i<w.shape[0] for i in ids): raise ValueError("Invalid vocabulary slice")
        # Use tokenizer-defined IDs only; exclude special and fixed diagnostic IDs.
        fixed=[[264,3177],[198,264]]
        exclude=set(tok.all_special_ids)|set(ids)|{x for row in fixed for x in row}
        population=sorted({v for v in tok.get_vocab().values() if 0<=v<w.shape[0]}-exclude)
        chosen=rng.sample(population,2*sum(sizes))
        offset=0
        for k,n in enumerate(sizes):
            a=chosen[offset:offset+2*n]; labels[k]=[a[j:j+2] for j in range(0,len(a),2)]; offset+=2*n
        # Always include the two original failure cases in the held-out test.
        labels[2]=fixed+labels[2]
        h=list(range(args.hidden))
        if args.coordinate_mode=="variance":
            cal_ids=[v for row in labels[0] for v in row]
            std=w[cal_ids].float().std(0,unbiased=False).cpu().tolist()
            h=sorted(range(len(std)),key=lambda i:(-std[i],i))[:args.hidden]
        spec=slice_spec(model,bank,cal,hidden=args.hidden,hidden_coordinates=h,layer_ids=ints(args.layer_ids),vocab_ids=ids)
        vals=[[embeddings(model,row,args.hidden,h) for row in seqs] for seqs in labels]
        _,delta=module_map(model); m=next(iter(delta.values()))
        full=full_register_estimate(bits=args.bits,delta_layers=len(delta),heads=m.num_v_heads,key=m.head_k_dim,value=m.head_v_dim)
        identity={"base_model":args.model,"base_revision":args.revision,"parent_v3_candidate_sha256":conf["candidate_sha256"],
                  "selected_hidden_coordinates":h,"selected_layers":ints(args.layer_ids),
                  "selected_head":0,"selected_mlp_coordinates":list(range(args.hidden)),
                  "selected_vocab_ids":ids,"full_pretrained_model":False}
        del model,bank,cal,tok,w
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=False)
    report={"status":"RUNNING","version":VERSION,"configuration":vars(args),"identity":identity,
            "scope":"Narrow Qwen-derived or synthetic hybrid decoder, fixed vocabulary, not full 0.8B",
            "full_model_representation_estimate":full,"physical_qpu":False,"quantum_speedup_claim":False,
            "quality_reference":"Independent floating-point version of the SAME sliced architecture (not native/full V3)",
            "split_policy":"Disjoint calibration, validation and evaluation token IDs; fixed diagnostic cases evaluation only; synthetic inputs generated independently",
            "limitations":["No LLM capability claim; random token-pair diagnostics rather than natural-language benchmarks",
                           "Static per-node scales, local finite-domain scalar Boolean circuits, not amplitude-encoded compression",
                           "Selected hidden/MLP dimensions, one head, restricted vocabulary and two to four layers",
                           "Workspace checkpointing retains boundary words and trades gate count for width",
                           "No intermediate quantum measurements; fixed-length generation; final workspace uncomputation"]}
    dump(out/"spec.json",spec); report["spec_sha256"]=digest(out/"spec.json")
    dump(out/"report.json",report)
    try:
        g,outs=decoder_graph(spec,fmt,args.generate,False,graph_factory=ScaledGraph)
        vref=float_reference(g,outs,spec,fmt,vals[1],args.generate)
        options=[(args.headroom,args.percentile)]
        if args.tune:
            options=list(dict.fromkeys(options+[(h,q) for h in (1.,1.15,1.4) for q in (.9,.95,.98,1.)]))
        trials=[]; best=None; best_g=None
        for headroom,percentile in options:
            trial,trial_out=decoder_graph(spec,fmt,args.generate,False,graph_factory=ScaledGraph)
            trial.calibrate(vals[0],headroom=headroom,percentile=percentile)
            m,_=metrics(trial,trial_out,vals[1],vref,args.generate)
            fail=quality(m,args)
            key=(bool(fail),m["zero_input_cases"],m["zero_logit_cases"],m["distinct_output_sequences"]<2,
                 -m["token_agreement"],float("inf") if m["relative_logit_rmse"] is None else m["relative_logit_rmse"],
                 m["saturation_fraction"])
            trials.append({"headroom":headroom,"percentile":percentile,"validation":m,"quality_failures":fail})
            print("VALIDATION",headroom,percentile,json.dumps(m),flush=True)
            if best is None or key<best:
                best=key; best_g=trial; best_out=trial_out; selected=trials[-1]
        g,outs=best_g,best_out
        report["validation_trials"]=trials; report["selected_calibration"]=selected
        dump(out/"calibration.json",{"version":VERSION,"spec_sha256":report["spec_sha256"],
                                      "scales":g.scales,"raw_nodes":sorted(g.raw_nodes),
                                      "calibration_labels":labels[0],"validation_labels":labels[1],
                                      "evaluation_labels":labels[2],"selected":selected})
        report["calibration_sha256"]=digest(out/"calibration.json")
        # The evaluation set is first used for scoring AFTER scales are frozen.
        testref=float_reference(g,outs,spec,fmt,vals[2],args.generate)
        m,rows=metrics(g,outs,vals[2],testref,args.generate,labels[2])
        for r in rows:
            r["token_ids"]=[spec["vocab_ids"][i] for i in r["token_indices"]]
            r["reference_token_ids"]=[spec["vocab_ids"][i] for i in r["reference_token_indices"]]
        fail=quality(m,args)
        report.update(test=m,cases=rows,quality_gate_passed=not fail,quality_failures=fail,
                      independent_floating_reference="PASS")
        print("TEST",json.dumps(m,indent=2),flush=True)
        print("QUALITY_GATE","PASS" if not fail else "FAIL",fail,flush=True)
        dump(out/"report.json",report)
        if args.engine!="numerical":
            plan=plan_optimized(g,outs,segment_nodes=args.segment_nodes)
            report["resources"]=plan
            print("PLAN",json.dumps(plan,indent=2),flush=True)
            dump(out/"report.json",report)
        if args.engine in ("basis","aer") and (not fail or args.verify_even_if_quality_fails):
            tick=perf_counter()
            prog=compile_optimized(g,outs,segment_nodes=args.segment_nodes,max_qubits=args.max_qubits,max_gates=args.max_gates)
            report["resources"].update(compile_seconds=perf_counter()-tick,gate_counts=prog.counts)
            # Verify predetermined prefix of evaluation cases (includes original two).
            for row in rows[:args.gate_cases]:
                tick=perf_counter(); got,clean=run_basis(prog,row["input_integer_code"])
                row.update(gate_output=got,workspace_clean=clean,gate_parity=got==row["expected_gate_output"],
                           basis_gate_sim_seconds=perf_counter()-tick)
                if not clean or not row["gate_parity"]: raise RuntimeError("Reversible gate/reference mismatch")
                print("GATE",row["input"],"PASS",flush=True); dump(out/"report.json",report)
            report["basis_verification"]="PASS"
            report["basis_verified_cases"]=min(args.gate_cases,len(rows))
            if args.engine=="aer":
                from qiskit_aer import AerSimulator
                from qiskit import qpy
                # A nontrivial output witness requires two different input/output codes.
                pair=next(((a,b) for i,a in enumerate(rows) for b in rows[i+1:]
                           if a["input_integer_code"]!=b["input_integer_code"] and
                              a["expected_gate_output"]!=b["expected_gate_output"]),None)
                if not pair: raise RuntimeError("No distinguishable output pair for phase witness")
                a,b=pair; diff=a["expected_gate_output"]^b["expected_gate_output"]
                qc=circuit(prog,a["input_integer_code"],second=b["input_integer_code"],
                           phase_probe=(diff&-diff).bit_length()-1)
                if qc.num_qubits>args.max_qubits or len(qc.data)>args.max_gates:
                    raise RuntimeError("Full phase witness exceeds explicit resource budget")
                if qc.count_ops().get("measure",0)!=1 or qc.data[-1].operation.name!="measure" or qc.count_ops().get("reset",0):
                    raise RuntimeError("Unexpected intermediate measurement/reset")
                if args.save_qpy:
                    with (out/"phase-witness.qpy").open("wb") as stream: qpy.dump(qc,stream)
                sim=AerSimulator(method="matrix_product_state",max_parallel_threads=args.threads,
                                 max_parallel_experiments=1,max_parallel_shots=1,
                                 matrix_product_state_truncation_threshold=1e-20,
                                 mps_sample_measure_algorithm="mps_apply_measure")
                tick=perf_counter()
                print("AER PHASE WITNESS",qc.num_qubits,len(qc.data),flush=True)
                res=sim.run(qc,shots=args.shots,seed_simulator=args.seed).result()
                if not res.success: raise RuntimeError(str(res.status))
                counts=res.get_counts()
                report["phase_witness"]={"counts":counts,"shots":args.shots,"expected":"1",
                                         "qubits":qc.num_qubits,"gates":len(qc.data),"seconds":perf_counter()-tick,
                                         "pair":[a["input"],b["input"]]}
                if counts!={"1":args.shots}: raise RuntimeError("Phase witness failed")
                report["aer_verification"]="PASS"
        elif args.engine in ("basis","aer"): report["basis_verification"]="SKIPPED_QUALITY_FAILURE"
        report["status"]="QUALITY_FAILED" if fail else ("NUMERICAL_PASS" if args.engine=="numerical" else
                              "PLANNED" if args.engine=="plan" else "COMPLETE")
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.glob("*.json")): z.write(path,path.name)
        with zipfile.ZipFile(out/"research-results.zip") as z:
            if z.testzip() is not None: raise RuntimeError("Archive CRC failure")
        print("STATUS",report["status"],out,flush=True)
    if report["status"]=="QUALITY_FAILED": raise SystemExit(2)


if __name__=="__main__":
    main()
