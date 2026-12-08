#!/usr/bin/env python3
"""V6.0 matrix and direct reversible accumulator diagnostics.

Synthetic seeded matrices are deliberately modest; model-level diagnostics
are run by run_qcenn32_v60.py with the pinned pretrained checkpoint.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from qcenn_qml.qcenn32_v60_integer import (
    IntegerSimulator,IntegerEngine,direct_matrix,table_cost,limit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",choices=["integer4","integer5","adaptive","accumulator"],required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed",type=int,default=20261214)
    p.add_argument("--integer-shots",type=int,default=4)
    p.add_argument("--max-circuits",type=int,default=15000000)
    p.add_argument("--max-total-shots",type=int,default=100000000000)
    p.add_argument("--max-qubits",type=int,default=32)
    p.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    if min(a.threads,a.integer_shots,a.max_circuits,a.max_total_shots)<1 or not 1<=a.max_qubits<=32:
        p.error("Invalid resource limits")
    width=32 if a.case=="accumulator" else 128
    shapes=[(2,3,width)] if a.case=="accumulator" else [(8,16,width),(16,32,width)]
    policy={"integer4":"4","integer5":"5","adaptive":"adaptive"}.get(a.case)
    if a.case=="accumulator":
        required_qubits=32
        circuits=sum(r*c*4*math.ceil(d/(((1<<(w-1))-1)//limit(b)**2))
                     for r,c,d in shapes for b,w in [(4,11),(5,10)])
    else:
        required_qubits=26 if policy=="4" else 32
        circuits=table_cost(policy)
    shots=circuits*a.integer_shots
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=False)
    report={"version":"qcenn32-v6.0-reversible-integer-hybrid","status":"PLANNED",
        "case":a.case,"configuration":{**vars(a),"output_dir":str(out)},
        "plan":{"circuits":circuits,"shots":shots,"max_qubits":required_qubits},
        "quality_gate_passed":False,"model_quality_validated":False,"rows":[]}
    def save():
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    if a.plan_only:
        print("STATUS PLANNED",out,flush=True)
        return
    try:
        if circuits>a.max_circuits or shots>a.max_total_shots or required_qubits>a.max_qubits:
            raise RuntimeError("Preflight circuit/shot/qubit budget exceeded")
        sim=IntegerSimulator(a.integer_shots,a.seed,threads=min(a.threads,8))
        rng=np.random.default_rng(a.seed)
        if policy:
            tables={b:sim.table(b) for b in ([4,5] if policy=="adaptive" else [int(policy)])}
            for b,t in tables.items():
                d=np.arange(-limit(b),limit(b)+1)
                if not np.array_equal(t,d[:,None]*d[None,:]):
                    raise RuntimeError("Measured table verification failed")
            engine=IntegerEngine(policy,tables,block=32,tolerance=.005)
        for index,(r,c,d) in enumerate(shapes):
            x=rng.normal(size=(r,d))
            w=rng.normal(size=(c,d))
            if index:
                x[:,0]*=12; w[:,1]*=12
            ref=x@w.T # Diagnostic only, never used to generate measured result.
            for bits in ([4,5] if a.case=="accumulator" else [policy]):
                tick=perf_counter()
                y=direct_matrix(x,w,bits,sim) if a.case=="accumulator" else engine.contract(x,w,str(index))
                err=y-ref
                row={"rows":r,"columns":c,"width":d,"bits":bits,
                    "relative_rmse":float(np.linalg.norm(err)/max(np.linalg.norm(ref),1e-30)),
                    "max_abs_error":float(np.max(np.abs(err))),"seconds":perf_counter()-tick}
                report["rows"].append(row)
                print("MATRIX",json.dumps(row),flush=True)
        if sim.stats["circuits"]!=circuits or sim.stats["shots"]!=shots or sim.stats["max_qubits"]>a.max_qubits:
            raise RuntimeError("Measured resource mismatch")
        report["resources"]=sim.stats
        report["integer_operator_resources"]=engine.stats if policy else {}
        report["execution_semantics"]="measured table + classical readout reuse" if policy else "direct measured accumulator circuits + classical radix reconstruction"
        (out/"integer-audit.json").write_text(json.dumps(sim.audit,allow_nan=False))
        report["kernel_quality_passed"]=all(r["relative_rmse"]<=.05 for r in report["rows"])
        report["status"]="INTEGER_MATRIX_COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        save()
        print("STATUS",report["status"],out,flush=True)


if __name__=="__main__":
    main()
