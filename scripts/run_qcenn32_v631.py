#!/usr/bin/env python
"""V6.3.1 exact reversible workspace compression; no intermediate readout."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

from qcenn_qml.qwen35_qcoherent import Format, decoder_graph, demo_spec, run_basis, circuit
from qcenn_qml.qcoherent_scaled import ScaledGraph
from qcenn_qml.qcoherent_compile import plan_optimized
from qcenn_qml.qcoherent_pebble import specialize, choose_schedule, compile_schedule
from run_qcenn32_v63_coherent import audit, dump

VERSION="qcenn32-v6.3.1-bit-pebbling"

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def graph_from_reference(root, report):
    root=Path(root)
    old=read(root/"report.json")
    if (old.get("version")!="qcenn32-v6.3-coherent-terminal-only" or
        old.get("status")!="SLICE_BASIS_PASS" or old.get("basis_verification")!="PASS"):
        raise RuntimeError("Require completed V6.3 basis reference")
    for f,k in (("spec.json","spec_sha256"),("scales.json","scales_sha256")):
        if sha(root/f)!=old.get(k):
            raise RuntimeError("Frozen reference hash mismatch: "+f)
    spec=read(root/"spec.json"); scales=read(root/"scales.json")
    cfg=old["configuration"]; bits=cfg["bits"]; generate=cfg["generate"]
    g,outs=decoder_graph(spec,Format(bits,bits-2),generate,True,graph_factory=ScaledGraph)
    if sorted(g.raw_nodes)!=scales["raw_nodes"] or len(g.nodes)!=len(scales["scales"]):
        raise RuntimeError("Frozen scale layout differs")
    g.scales=scales["scales"]
    cases=old["basis_cases"]
    if not cases or not all(c["basis_parity"] and c["workspace_clean"] for c in cases):
        raise RuntimeError("Invalid reference verification")
    # Independent recalculation from the saved packed input, no teacher
    # forward and no reference-output substitution in the compiler.
    for c in cases:
        x=[g.decode_node(i,(c["packed"]>>(bits*i))&g.f.mask) for i in range(g.ninputs)]
        expected=sum(v<<(bits*i) for i,v in enumerate(g.reference(x,outs)))
        if g.packed(x)!=c["packed"] or expected!=c["expected"]:
            raise RuntimeError("Frozen input/reference parity mismatch")
    report.update(identity=old["identity"],reference_report_sha256=sha(root/"report.json"),
        spec_sha256=old["spec_sha256"],scales_sha256=old["scales_sha256"],
        reference_resources=old["resources"],reference_configuration=cfg,
        reference_cases=len(cases),weights_reloaded=False)
    return g,outs,spec,generate,[{"packed":c["packed"],"expected":c["expected"]} for c in cases]

def synthetic(seed,report):
    rng=random.Random(seed)
    spec=demo_spec()
    spec["vocab_ids"]=list(range(4))
    g,outs=decoder_graph(spec,Format(3,1),2,True,graph_factory=ScaledGraph)
    cal=[[rng.uniform(-.05,.05) for _ in range(g.ninputs)] for _ in range(16)]
    g.calibrate(cal)
    cases=[]
    for _ in range(4):
        x=[rng.uniform(-.05,.05) for _ in range(g.ninputs)]
        cases.append({"packed":g.packed(x),"expected":sum(v<<(3*i) for i,v in enumerate(g.reference(x,outs)))})
    report["identity"]={"source":"synthetic","trained_weights_used":False}
    return g,outs,spec,2,cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-run",type=Path)
    source.add_argument("--synthetic",action="store_true")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--engine",choices=("plan","basis","aer"),default="plan")
    p.add_argument("--cleanup-budgets",default="0,2,8,32,128")
    p.add_argument("--max-qubits",type=int,default=32)
    p.add_argument("--max-gates",type=int,default=2_000_000)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--shots",type=int,default=4)
    p.add_argument("--seed",type=int,default=20261208)
    p.add_argument("--phase-witness",action="store_true")
    p.add_argument("--save-qpy",action="store_true")
    p.add_argument("--exhaustive-basis",action="store_true",help="All packed inputs; cap 12 input bits")
    a=p.parse_args()
    budgets=tuple(int(x) for x in a.cleanup_budgets.split(","))
    if not budgets or any(x<0 for x in budgets) or min(a.max_qubits,a.max_gates,a.threads,a.shots)<1:
        p.error("Invalid resource budgets")
    if a.phase_witness and a.engine!="aer":
        p.error("Phase witness requires Aer")
    out=a.output_dir; out.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING",
            "configuration":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            "physical_qpu":False,"full_model_compiled":False,"full_model_quantum_inference":False,
            "intermediate_readout_allowed":False,"classical_fallback_allowed":False,
            "scope":"Identical frozen restricted V6.3 graph; no full Qwen equivalence",
            "classical_boundaries":["initial encoded input","static Boolean compilation","simulator orchestration","terminal decoding"]}
    def update():
        dump(out/"report.json",report)
    try:
        g,outs,spec,generate,cases=(synthetic(a.seed,report) if a.synthetic else
                                  graph_from_reference(a.reference_run,report))
        # Archive the exact frozen graph/scale artifacts for replay.
        dump(out/"spec.json",spec)
        dump(out/"scales.json",{"scales":g.scales,"raw_nodes":sorted(g.raw_nodes)})
        report["replay_spec_sha256"]=sha(out/"spec.json")
        report["replay_scales_sha256"]=sha(out/"scales.json")
        if a.reference_run and (report["replay_spec_sha256"]!=report["spec_sha256"] or
                                report["replay_scales_sha256"]!=report["scales_sha256"]):
            raise RuntimeError("Frozen replay artifact serialization differs")
        report["baseline_segment80"]=plan_optimized(g,outs,segment_nodes=80)
        tick=perf_counter()
        bits=specialize(g,outs)
        report["specialization"]=bits.stats
        chosen,trials=choose_schedule(bits,budgets,a.max_gates)
        report["schedule_trials"]=trials
        report["planning_seconds"]=perf_counter()-tick
        for row in trials:
            print("SCHEDULE",json.dumps(row),flush=True)
        if chosen is None:
            report["status"]="BLOCKED_GATE_BUDGET"
            return 2
        plan=chosen[0]; report["resources"]=plan
        report["width_reduction_vs_segment80"]=1-plan["logical_qubits"]/report["baseline_segment80"]["logical_qubits"]
        print("PLAN",json.dumps(plan),flush=True)
        update()
        if plan["logical_qubits"]+int(a.phase_witness)>a.max_qubits:
            report["status"]="BLOCKED_RESOURCE_BUDGET"
            return 2
        if a.engine=="plan":
            report["status"]="SLICE_PLANNED"
            return 0
        tick=perf_counter()
        program=compile_schedule(bits,chosen,max_qubits=a.max_qubits,max_gates=a.max_gates)
        report["compile_seconds"]=perf_counter()-tick
        report["resources"]["gate_counts"]=program.counts
        for row in cases:
            got,clean=run_basis(program,row["packed"])
            if not clean or got!=row["expected"]:
                raise RuntimeError("Compressed circuit parity/cleanup failed")
            row.update(actual=got,basis_parity=True,workspace_clean=True)
        report["basis_cases"]=cases
        report["basis_verification"]="PASS"
        report["distinct_sequences"]=len({r["actual"] for r in cases})
        if a.exhaustive_basis:
            if bits.ninputs>12:
                raise RuntimeError("Exhaustive basis limited to 12 input bits")
            n=1<<bits.ninputs
            tick=perf_counter()
            for packed in range(n):
                x=[g.decode_node(i,(packed>>(g.f.bits*i))&g.f.mask) for i in range(g.ninputs)]
                want=sum(v<<(g.f.bits*i) for i,v in enumerate(g.reference(x,outs)))
                got,clean=run_basis(program,packed)
                if not clean or got!=want:
                    raise RuntimeError("Exhaustive parity failed at packed input "+str(packed))
                if packed%256==0:
                    print("EXHAUSTIVE",packed,"/",n,flush=True)
            report["exhaustive_basis"]={"cases":n,"status":"PASS","seconds":perf_counter()-tick}
        update()
        print("BASIS PASS",len(cases),"cases",flush=True)
        if a.engine=="basis":
            report["status"]="SLICE_BASIS_PASS"
            return 0

        import qiskit
        import qiskit_aer
        from qiskit_aer import AerSimulator
        from qiskit import qpy
        sim=AerSimulator(method="matrix_product_state",max_parallel_threads=a.threads,
            max_parallel_experiments=1,max_parallel_shots=1,
            matrix_product_state_truncation_threshold=1e-20,
            mps_sample_measure_algorithm="mps_apply_measure")
        report.update(qiskit_version=qiskit.__version__,aer_version=qiskit_aer.__version__,aer_runs=[])
        def execute(name,qc,expected,decode=False):
            contract=audit(qc)
            if qc.num_qubits>a.max_qubits or len(qc.data)>a.max_gates:
                raise RuntimeError("Actual circuit exceeds configured resource cap: "+name)
            if a.save_qpy:
                with (out/(name+".qpy")).open("wb") as stream:
                    qpy.dump(qc,stream)
            print("AER START",name,qc.num_qubits,len(qc.data),flush=True)
            tick=perf_counter()
            res=sim.run(qc,shots=a.shots,seed_simulator=a.seed+len(report["aer_runs"])).result()
            if not res.success:
                raise RuntimeError(str(res.status))
            counts=res.get_counts()
            parsed={int(k.replace(" ",""),2):int(v) for k,v in counts.items()}
            row={"name":name,"counts":counts,"shots":a.shots,"expected_code":expected,
                 "passed":parsed=={expected:a.shots},"qubits":qc.num_qubits,
                 "depth":qc.depth(),"gate_counts":dict(qc.count_ops()),
                 "seconds":perf_counter()-tick,**contract}
            if decode:
                seq=[]
                for code,count in parsed.items():
                    indices=[(code>>(g.f.bits*j))&g.f.mask for j in range(generate)]
                    if any(i>=len(spec["vocab_ids"]) for i in indices):
                        row["passed"]=False
                        seq.append({"invalid_indices":indices,"count":count})
                    else:
                        seq.append({"token_ids":[spec["vocab_ids"][i] for i in indices],"count":count})
                row["measured_sequences"]=seq
            report["aer_runs"].append(row)
            update()
            print("AER RESULT",name,counts,"expected",expected,"passed",row["passed"],flush=True)
            return row["passed"]

        for j,c in enumerate(cases):
            if not execute("generation-"+str(j),circuit(program,c["packed"]),c["expected"],decode=True):
                report["status"]="SLICE_AER_GENERATION_FAILED"
                report["terminal_generation_measurement_passed"]=False
                return 2
        report["terminal_generation_measurement_passed"]=True
        update()
        if a.phase_witness:
            pair=next(((x,y) for i,x in enumerate(cases) for y in cases[i+1:]
                       if x["packed"]!=y["packed"] and x["expected"]!=y["expected"]),None)
            if pair is None:
                report["phase_witness"]="UNAVAILABLE_CONSTANT_OUTPUT"
                report["status"]="SLICE_AER_GENERATION_PASS_PHASE_UNAVAILABLE"
                return 2
            x,y=pair; diff=x["expected"]^y["expected"]
            probe=(diff&-diff).bit_length()-1
            report["phase_probe_bit"]=probe
            report["phase_pair"]=[x["packed"],y["packed"]]
            qc=circuit(program,x["packed"],second=y["packed"],phase_probe=probe)
            # Same branch preparation and compute/uncompute, with the single
            # output Z removed. This separate echo must end in |0>.
            echo=qc.copy()
            z=[i for i,ins in enumerate(echo.data) if ins.operation.name=="z"]
            if len(z)!=1:
                raise RuntimeError("Unexpected phase witness structure")
            del echo.data[z[0]]
            control=execute("phase-echo-control",echo,0)
            phase=execute("phase-witness",qc,1)
            report["phase_echo_control"]="PASS" if control else "FAIL"
            report["phase_witness"]="PASS" if phase else "FAIL"
            if not control or not phase:
                report["status"]="SLICE_AER_GENERATION_PASS_PHASE_FAILED"
                return 2
        report["status"]="SLICE_AER_PASS" if a.phase_witness else "SLICE_AER_GENERATION_PASS"
        return 0
    except BaseException as e:
        report["status"]="FAILED"
        report["error"]=str(e)
        raise
    finally:
        update()
        print("STATUS",report["status"],out,flush=True)

if __name__=="__main__":
    raise SystemExit(main())
