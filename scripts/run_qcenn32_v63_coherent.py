#!/usr/bin/env python
"""V6.3: terminal-readout-only coherent inference; full model fails closed.

Reuse the audited V4 reversible compiler, not V6.1's measured digit table.
The executable model is a restricted static weight slice, NOT the 0.8B model.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

from qcenn_qml.qwen35_qcoherent import (
    Format, decoder_graph, demo_spec, full_register_estimate, run_basis, circuit,
)
from qcenn_qml.qcoherent_scaled import ScaledGraph
from qcenn_qml.qcoherent_compile import plan_optimized, compile_optimized

VERSION="qcenn32-v6.3-coherent-terminal-only"

def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def ints(s):
    return tuple(int(x) for x in s.split(","))

def audit(qc):
    """Reject resets, mid-circuit measurement, control flow, host instructions.
    The circuit builder uses only explicit elementary reversible gates,
    plus H/Z in the optional separate interference diagnostic.
    """
    allowed={"x","cx","ccx","h","z"}
    seen=False; measured=set()
    for ins in qc.data:
        op=ins.operation
        if getattr(op,"condition",None) is not None:
            raise RuntimeError("Classically conditioned operation")
        if op.name=="measure":
            seen=True
            for q in ins.qubits:
                if q in measured: raise RuntimeError("Duplicate measurement")
                measured.add(q)
        elif seen or op.name not in allowed or ins.clbits:
            raise RuntimeError("Nonunitary or intermediate operation: "+op.name)
    if not seen: raise RuntimeError("No terminal output measurement")
    return {"intermediate_measurements":0,"intermediate_resets":0,
            "terminal_measured_qubits":len(measured),"unitary_gate_whitelist":sorted(allowed),
            "classically_conditioned_operations":0}

def parent(a):
    # Reuse the V6.2.x lineage and SHA256 checks, without calling a model forward.
    from run_qcenn32_v63 import parent_info
    base,conf,path,name=parent_info(a.parent)
    return conf,path,name

def full_plan(a,report):
    conf,path,name=parent(a)
    report["identity"]={"parent_model":name,"candidate_sha256":conf["candidate_sha256"],
        "base_revision":conf["base_revision"],"candidate_dir":str(path)}
    # Pinned Qwen text topology (18 delta layers, 16 value heads, 128x128 state).
    report["direct_basis_inventory"]=full_register_estimate(bits=a.bits)
    report["status"]="BLOCKED_FULL_COHERENT_COMPILER"
    report["blockers"]=[
        "No full-width, 24-layer, full-vocabulary coherent compiler exists.",
        "Direct basis-state representation exceeds a 32-qubit register by orders of magnitude.",
        "Need compressed coherent memory/encoding and reversible scheduling, including full vocabulary selection.",
        "No measured-digit lookup, host tensor intermediate, or classical emulator fallback is permitted."
    ]
    report["full_model_compiled"]=False
    return 2

def make_slice(a,report):
    rng=random.Random(a.seed)
    ids=ints(a.vocab_ids); layers=ints(a.layer_ids)
    if len(ids)<2 or len(set(ids))!=len(ids) or len(ids)>1<<a.bits:
        raise ValueError("Invalid restricted vocabulary")
    if a.source=="synthetic":
        spec=demo_spec(a.hidden,len(ids),len(layers),a.seed)
        spec["vocab_ids"]=list(range(len(ids)))
        vals=[[rng.uniform(-.05,.05) for _ in range(2*a.hidden)]
              for _ in range(a.calibration_cases+a.eval_cases)]
        report["identity"]={"source":"synthetic","trained_weights_used":False}
    else:
        import torch
        from run_qwen35_final import base,checked_state
        from qcenn_qml.qwen35_qcoherent_weights import slice_spec,embeddings
        conf,path,name=parent(a)
        tok,model=base(a)
        bank,cal,loaded=checked_state(model,path,a.device)
        if loaded["candidate_sha256"]!=conf["candidate_sha256"]:
            raise RuntimeError("Selected parent changed")
        w=model.get_input_embeddings().weight.detach()
        if any(not 0<=i<w.shape[0] for i in ids): raise ValueError("Invalid vocabulary ID")
        # Initial inputs and calibration are static offline compilation inputs.
        pop=sorted({v for v in tok.get_vocab().values() if 0<=v<w.shape[0]}
                   -set(tok.all_special_ids)-set(ids))
        tokens=rng.sample(pop,2*(a.calibration_cases+a.eval_cases))
        seqs=[tokens[i:i+2] for i in range(0,len(tokens),2)]
        spec=slice_spec(model,bank,cal,hidden=a.hidden,layer_ids=layers,vocab_ids=ids)
        h=spec["hidden_coordinates"]
        # V6.2.x leaves the final norm and head native; do not fold legacy
        # V3 final/head calibration gains into the coherent slice.
        spec["final_norm"]=(1+model.model.language_model.norm.weight.detach().float()[h]).cpu().tolist()
        head=model.get_output_embeddings()
        spec["head"]=head.weight.detach().float()[list(ids)][:,h].cpu().tolist()
        spec["head_bias"]=(head.bias.detach().float()[list(ids)].cpu().tolist()
                            if head.bias is not None else [0.]*len(ids))
        spec["weight_origin"]="pinned Qwen and selected V6.2.x static parameter slice"
        vals=[embeddings(model,x,a.hidden,h) for x in seqs]
        report["identity"]={"parent_model":name,"candidate_sha256":conf["candidate_sha256"],
            "base_revision":conf["base_revision"],"selected_layers":layers,
            "selected_hidden_coordinates":h,"selected_head":0,"selected_vocab_ids":ids,
            "calibration_token_pairs":seqs[:a.calibration_cases],
            "evaluation_token_pairs":seqs[a.calibration_cases:],
            "trained_weights_used":True,"all_weights_preserved":False}
        del model,bank,cal,tok,w,head
    return spec,vals[:a.calibration_cases],vals[a.calibration_cases:]

def run_slice(a,report,out):
    spec,calibration,inputs=make_slice(a,report)
    fmt=Format(a.bits,a.bits-2)
    g,outs=decoder_graph(spec,fmt,a.generate,True,graph_factory=ScaledGraph)
    g.calibrate(calibration,headroom=1.15,percentile=.98)
    dump(out/"spec.json",spec)
    dump(out/"scales.json",{"scales":g.scales,"raw_nodes":sorted(g.raw_nodes)})
    report["spec_sha256"]=hashlib.sha256((out/"spec.json").read_bytes()).hexdigest()
    report["scales_sha256"]=hashlib.sha256((out/"scales.json").read_bytes()).hexdigest()
    report["resources"]=plan_optimized(g,outs,segment_nodes=a.segment_nodes)
    plan=report["resources"]
    print("PLAN",json.dumps(plan),flush=True)
    if plan["logical_qubits"]+int(a.phase_witness)>a.max_qubits or plan["logical_gates"]>a.max_gates:
        report["status"]="BLOCKED_RESOURCE_BUDGET"
        return 2
    if a.engine=="plan":
        report["status"]="SLICE_PLANNED"
        return 0
    prog=compile_optimized(g,outs,segment_nodes=a.segment_nodes,
                          max_qubits=a.max_qubits,max_gates=a.max_gates)
    cases=[]
    for x in inputs:
        codes,stats,_=g.evaluate_codes(x,outs)
        expected=sum(v<<(fmt.bits*i) for i,v in enumerate(codes))
        packed=g.packed(x)
        actual,clean=run_basis(prog,packed)
        if actual!=expected or not clean:
            raise RuntimeError("Reversible basis parity or workspace cleanup failed")
        cases.append({"packed":packed,"expected":expected,"workspace_clean":clean,
                      "basis_parity":True,"precision_diagnostics":stats})
    report["basis_cases"]=cases
    report["basis_verification"]="PASS"
    report["distinct_expected_sequences"]=len({r["expected"] for r in cases})
    if a.engine=="basis":
        report["status"]="SLICE_BASIS_PASS"
        return 0
    from qiskit_aer import AerSimulator
    from qiskit import qpy
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=a.threads,
        max_parallel_experiments=1,max_parallel_shots=1,
        matrix_product_state_truncation_threshold=1e-20,
        mps_sample_measure_algorithm="mps_apply_measure")
    report["aer_runs"]=[]
    def execute(name,qc,expected,decode=False):
        audit_result=audit(qc)
        if qc.num_qubits>a.max_qubits or len(qc.data)>a.max_gates:
            raise RuntimeError("Actual circuit exceeds budget")
        if a.save_qpy:
            with (out/(name+".qpy")).open("wb") as stream: qpy.dump(qc,stream)
        tick=perf_counter()
        res=sim.run(qc,shots=a.shots,seed_simulator=a.seed+len(report["aer_runs"])).result()
        if not res.success: raise RuntimeError(str(res.status))
        counts=res.get_counts()
        parsed={int(k.replace(" ",""),2):v for k,v in counts.items()}
        row={"name":name,"counts":counts,"shots":a.shots,"expected_code":expected,
             "qubits":qc.num_qubits,"depth":qc.depth(),"gate_counts":dict(qc.count_ops()),
             "seconds":perf_counter()-tick,**audit_result}
        if decode:
            # Generated IDs come only from the actual terminal count outcomes.
            row["measured_sequences"]=[]
            for code,count in parsed.items():
                indices=[(code>>(fmt.bits*j))&fmt.mask for j in range(a.generate)]
                if any(i>=len(spec["vocab_ids"]) for i in indices):
                    raise RuntimeError("Invalid measured token index")
                row["measured_sequences"].append({"token_ids":[spec["vocab_ids"][i] for i in indices],"count":count})
        report["aer_runs"].append(row)
        dump(out/"report.json",report)
        if parsed!={expected:a.shots}: raise RuntimeError("Terminal counts differ from numerical slice")
    for j,row in enumerate(cases):
        execute("generation-"+str(j),circuit(prog,row["packed"]),row["expected"],decode=True)
    report["terminal_generation_measurement_passed"]=True
    if a.phase_witness:
        pair=next(((x,y) for i,x in enumerate(cases) for y in cases[i+1:]
                   if x["packed"]!=y["packed"] and x["expected"]!=y["expected"]),None)
        if pair:
            x,y=pair; diff=x["expected"]^y["expected"]
            execute("phase-witness",circuit(prog,x["packed"],second=y["packed"],
                      phase_probe=(diff&-diff).bit_length()-1),1)
            report["phase_witness"]="PASS"
        else:
            report["phase_witness"]="UNAVAILABLE_CONSTANT_OUTPUT"
    report["status"]="SLICE_AER_PASS"
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=("full","slice"),default="full")
    p.add_argument("--parent",default="results/qcenn32-v621-full")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--source",choices=("trained-slice","synthetic"),default="trained-slice")
    p.add_argument("--engine",choices=("plan","basis","aer"),default="plan")
    p.add_argument("--bits",type=int,choices=(3,4,5),default=3)
    p.add_argument("--hidden",type=int,choices=(2,4),default=2)
    p.add_argument("--layer-ids",default="0,3")
    p.add_argument("--vocab-ids",default="198,264,3177,248046")
    p.add_argument("--generate",type=int,choices=(2,3),default=2)
    p.add_argument("--calibration-cases",type=int,default=16)
    p.add_argument("--eval-cases",type=int,default=2)
    p.add_argument("--segment-nodes",type=int,default=32)
    p.add_argument("--max-qubits",type=int,default=32)
    p.add_argument("--max-gates",type=int,default=20000000)
    p.add_argument("--shots",type=int,default=4)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=20261208)
    p.add_argument("--phase-witness",action="store_true")
    p.add_argument("--save-qpy",action="store_true")
    a=p.parse_args()
    if min(a.calibration_cases,a.eval_cases)<2 or min(a.max_qubits,a.max_gates,a.shots,a.threads)<1 or a.segment_nodes<0:
        p.error("Invalid resource or split configuration")
    if a.phase_witness and a.engine!="aer": p.error("Phase witness requires Aer")
    if a.scope=="full" and a.source!="trained-slice": p.error("Full plan requires verified trained parent")
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    report={"status":"RUNNING","version":VERSION,"configuration":vars(a),
        "full_model_compiled":False,"full_model_quantum_inference":False,
        "physical_qpu":False,"classical_fallback_allowed":False,"quantum_training":False,
        "intermediate_readout_allowed":False,"scope_limit":"Restricted slice, not Qwen equivalence",
        "classical_boundaries":["initial embedding/input encoding","offline weight extraction and scale calibration",
            "compilation and simulator orchestration","terminal token decoding"],
        "arithmetic":"V4 fixed-point graph, not exact V6.2.x QAT arithmetic",
        "generation":"fixed length; output token controls in-circuit embedding for subsequent token",
        "quality_claim":"none; slice parity only, not full-model NLL or benchmark accuracy"}
    try:
        code=full_plan(a,report) if a.scope=="full" else run_slice(a,report,out)
        return code
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        print("STATUS",report["status"],out,flush=True)

if __name__=="__main__":
    raise SystemExit(main())
