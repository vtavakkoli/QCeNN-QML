#!/usr/bin/env python
"""V4 coherent small decoder experiment and full-width representation plan."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter
import zipfile

from qcenn_qml.qwen35_qcoherent_reference import reference_decoder
from qcenn_qml.qwen35_qcoherent import (
    VERSION,Format,decoder_graph,demo_spec,resources,compile_graph,pack_input,run_basis,circuit,full_register_estimate,
)


def dump(path,report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def ints(s): return tuple(int(i) for i in s.split(",") if i.strip())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=["synthetic","v3-slice"],default="synthetic")
    p.add_argument("--engine",choices=["plan","basis","aer"],default="basis")
    p.add_argument("--output-dir")
    p.add_argument("--v3-dir",default="results/qcenn24-qmemory-v3")
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--layer-ids",default="0,3")
    p.add_argument("--vocab-ids",default="198,264,3177,248046")
    p.add_argument("--token-ids",default="264,3177")
    p.add_argument("--second-token-ids",default="198,264")
    p.add_argument("--hidden",type=int,choices=[2,4],default=2)
    p.add_argument("--bits",type=int,default=3)
    p.add_argument("--fraction",type=int,default=1)
    p.add_argument("--generate",type=int,default=2)
    p.add_argument("--token-only",action="store_true")
    p.add_argument("--shots",type=int,default=128)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-qubits",type=int,default=3000)
    p.add_argument("--max-gates",type=int,default=2000000)
    p.add_argument("--phase-witness",action="store_true")
    p.add_argument("--save-qpy",action="store_true")
    args=p.parse_args()
    if min(args.shots,args.threads,args.max_qubits,args.max_gates)<1:
        p.error("Positive resource budgets required")
    if args.phase_witness and args.engine!="aer": p.error("Phase witness requires Aer")
    fmt=Format(args.bits,args.fraction); ids=ints(args.vocab_ids)
    if len(ids)<2 or len(ids)!=len(set(ids)) or len(ids)>1<<args.bits: p.error("Vocabulary/index width")
    identity={}
    if args.source=="synthetic":
        spec=demo_spec(args.hidden,len(ids),len(ints(args.layer_ids)),args.seed)
        spec["vocab_ids"]=list(range(len(ids)))
        rng=random.Random(args.seed)
        vals=[[(rng.randrange(1<<fmt.bits)-(1<<(fmt.bits-1)))/fmt.unit for _ in range(2*args.hidden)] for _ in range(4)]
        labels=["synthetic-"+str(i) for i in range(len(vals))]
        large=full_register_estimate(bits=args.bits)
    else:
        from run_qwen35_final import base,checked_state
        from qcenn_qml.qwen35_qmemory import MEMORY_VERSION
        from qcenn_qml.qwen35_hybrid import module_map
        from qcenn_qml.qwen35_qcoherent_weights import slice_spec,embeddings
        tok,model=base(args)
        bank,cal,conf=checked_state(model,Path(args.v3_dir)/"training"/"final",args.device)
        if conf["candidate_sha256"]!=args.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("Unexpected V3 candidate identity")
        if any(not 0<=i<model.get_input_embeddings().weight.shape[0] for i in ids):
            raise ValueError("Vocabulary slice outside base model")
        spec=slice_spec(model,bank,cal,hidden=args.hidden,layer_ids=ints(args.layer_ids),vocab_ids=ids)
        seqs=[ints(args.token_ids),ints(args.second_token_ids)]
        vals=[embeddings(model,x,args.hidden) for x in seqs]; labels=[list(x) for x in seqs]
        _,delta=module_map(model); m=next(iter(delta.values()))
        large=full_register_estimate(bits=args.bits,delta_layers=len(delta),heads=m.num_v_heads,key=m.head_k_dim,value=m.head_v_dim)
        identity={"base_model":args.model,"base_revision":args.revision,"parent_v3_candidate_sha256":conf["candidate_sha256"],
                  "selected_layers":ints(args.layer_ids),"selected_hidden_coordinates":list(range(args.hidden)),
                  "selected_head":0,"selected_mlp_coordinates":list(range(args.hidden)),"selected_vocab_ids":ids,
                  "all_v3_weights_preserved":False,"actual_full_model_inference":False}
        del model,bank,cal,tok
    g,outs=decoder_graph(spec,fmt,args.generate,args.token_only)
    plan=resources(g,outs)
    report={"status":"PLANNED","version":VERSION,"configuration":vars(args),"identity":identity,
            "resources":plan,"full_model_representation_estimate":large,"cases":[],
            "physical_qpu":False,"full_0_8b_conversion":False,"quantum_speedup_claim":False,
            "scope":"Two-token input, small weight-sliced or synthetic hybrid decoder, fixed vocabulary, one to three generated tokens",
            "arithmetic":"Signed saturating fixed-point; each scalar result rounded to nearest; epsilon and quantizer-step floors",
            "state":"SSA wires for retained delta state, convolution and KV history; no prefix replay; uncomputed at final output",
            "classical_boundary":["input embedding lookup or supplied inputs","static coefficient compilation","final output decoding"],
            "limitations":["One head, selected dimensions/layers/vocabulary; no equivalence to V3",
                "Scalar truth tables scale exponentially with precision",
                "Finite precision and saturation can collapse model outputs; no LLM quality claim",
                "Autoregression fixed-length; no EOS early termination, no persistent state after final uncomputation",
                "Basis-state reversible arithmetic is not evidence of quantum advantage"]}
    print("PLAN",json.dumps(plan,indent=2),flush=True)
    print("FULL REPRESENTATION",json.dumps(large,indent=2),flush=True)
    if args.engine=="plan":
        if args.output_dir:
            out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=False); dump(out/"report.json",report)
        return
    if not args.output_dir: p.error("--output-dir required for execution")
    if plan["logical_gates"]>args.max_gates or plan["logical_qubits"]+(1 if args.engine=="aer" else 0)>args.max_qubits:
        raise RuntimeError("Resource budget exceeded; run --engine plan")
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=False)
    dump(out/"spec.json",spec); report["spec_sha256"]=hashlib.sha256((out/"spec.json").read_bytes()).hexdigest()
    report["status"]="RUNNING"; dump(out/"report.json",report)
    try:
        tick=perf_counter(); prog=compile_graph(g,outs,max_qubits=args.max_qubits,max_gates=args.max_gates)
        report["resources"].update(compile_seconds=perf_counter()-tick,gate_counts=prog.counts)
        packed=[]; expected=[]
        for label,x in zip(labels,vals,strict=True):
            code=pack_input(fmt,x)
            ref,precision=reference_decoder(spec,fmt,x,args.generate,args.token_only)
            if ref!=g.reference(x,outs): raise RuntimeError("Independent numerical reference/graph mismatch")
            want=sum(v<<(fmt.bits*j) for j,v in enumerate(ref))
            tick=perf_counter(); got,clean=run_basis(prog,code)
            row={"input":label,"input_integer_code":code,"output_integer_code":got,
                 "reference_integer_code":want,"workspace_clean":clean,"parity":got==want,
                 "token_indices":ref[:args.generate],"token_ids":[spec["vocab_ids"][i] for i in ref[:args.generate]],
                 "basis_gate_sim_seconds":perf_counter()-tick,
                 "input_nonzero_words":sum(fmt.encode(v)!=0 for v in x),
                 "precision_diagnostics":precision}
            if not args.token_only: row["last_logits"]=[fmt.decode(v) for v in ref[args.generate:]]
            report["cases"].append(row); dump(out/"report.json",report)
            if not clean or got!=want: raise RuntimeError("Reversible gate/reference mismatch")
            packed.append(code); expected.append(want)
        report["basis_verification"]="PASS"
        report["distinct_output_sequences"]=len({tuple(r["token_indices"]) for r in report["cases"]})
        report["independent_numerical_reference"]="PASS"
        report["degenerate_output_warning"]=report["distinct_output_sequences"]==1
        if args.engine=="aer":
            import qiskit
            from qiskit import qpy
            from qiskit_aer import AerSimulator
            import qiskit_aer
            sim=AerSimulator(method="matrix_product_state",max_parallel_threads=args.threads,
                             max_parallel_experiments=1,max_parallel_shots=1,
                             matrix_product_state_truncation_threshold=1e-20,
                             mps_sample_measure_algorithm="mps_apply_measure")
            report["qiskit"]=qiskit.__version__; report["aer"]=qiskit_aer.__version__
            report["aer_runs"]=[]
            def run(name,q,wanted):
                if q.num_qubits>args.max_qubits or len(q.data)>args.max_gates: raise RuntimeError("Actual circuit exceeds budget")
                counts_ops=dict(q.count_ops())
                first=next((i for i,x in enumerate(q.data) if x.operation.name=="measure"),len(q.data))
                if any(x.operation.name!="measure" for x in q.data[first:]) or counts_ops.get("reset",0):
                    raise RuntimeError("Intermediate measurement/reset detected")
                if args.save_qpy:
                    with (out/(name+".qpy")).open("wb") as stream: qpy.dump(q,stream)
                tick=perf_counter()
                print("AER",name,"qubits",q.num_qubits,"gates",len(q.data),flush=True)
                result=sim.run(q,shots=args.shots,seed_simulator=args.seed+len(report["aer_runs"])).result()
                if not result.success: raise RuntimeError(str(result.status))
                counts=result.get_counts(); elapsed=perf_counter()-tick
                parsed={int(bits.replace(" ",""),2):n for bits,n in counts.items()}
                valid=sum(n for x,n in parsed.items() if x in wanted)
                row={"name":name,"counts":counts,"expected_codes":sorted(wanted),"shots":args.shots,
                     "valid_shots":valid,"qubits":q.num_qubits,"gate_counts":counts_ops,"depth":q.depth(),
                     "seconds":elapsed,"final_only_measurements":True}
                report["aer_runs"].append(row); dump(out/"report.json",report)
                if sum(parsed.values())!=args.shots or valid!=args.shots:
                    raise RuntimeError("Aer gate result differs from reference")
                return parsed
            run("basis-first",circuit(prog,packed[0]),{expected[0]})
            if len(packed)>1 and packed[0]!=packed[1]:
                n=len(prog.output_wires)
                branches=run("superposition",circuit(prog,packed[0],second=packed[1]),{expected[0],expected[1]|(1<<n)})
                left=branches.get(expected[0],0); right=branches.get(expected[1]|(1<<n),0)
                if abs(left-right)>6*math.sqrt(args.shots):
                    raise RuntimeError("Unexpected superposition branch balance")
                report["superposition_branch_counts"]=[left,right]
            if args.phase_witness:
                pair=next(((i,j) for i in range(len(packed)) for j in range(i+1,len(packed))
                           if expected[i]!=expected[j]),None)
                if pair:
                    i,j=pair; diff=expected[i]^expected[j]; bit=(diff&-diff).bit_length()-1
                    run("phase-witness",circuit(prog,packed[i],second=packed[j],phase_probe=bit),{1})
                    report["phase_witness"]="PASS"
                else:
                    report["phase_witness"]="UNAVAILABLE: all chosen outputs identical"
            report["aer_verification"]="PASS"
        report["status"]="COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.glob("*.json")): z.write(path,path.name)
        with zipfile.ZipFile(out/"research-results.zip") as z:
            if z.testzip() is not None: raise RuntimeError("Archive CRC failure")
        print("STATUS",report["status"],out,flush=True)


if __name__=="__main__":
    main()
