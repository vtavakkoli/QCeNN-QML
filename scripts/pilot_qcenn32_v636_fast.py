#!/usr/bin/env python3
"""Fast, reduced-scope diagnostic of the frozen V6.3.5 quantum model.

Not a replacement for full strict/stream/long-prefix independent validation.
Run under an external wall-clock timeout (see example below).
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT/"results/qcenn32-v635-full")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--shots",type=int,default=32)
    p.add_argument("--prefixes",nargs="+",type=int,default=[8,32])
    p.add_argument("--seed",type=int,default=20261209)
    a=p.parse_args()
    if min(a.threads,a.shots,*a.prefixes)<1 or max(a.prefixes)>32:
        p.error("Positive threads/shots and prefix lengths <=32 required")
    print("FAST_PILOT_LOAD",flush=True)
    import numpy as np
    import torch
    from qiskit_aer import AerSimulator
    import run_qcenn32_v635 as old
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    meta,data=old.load(a.run/"data")
    sel=old.read(a.run/"selection"/"selection.json")
    if sel["data_sha256"]!=meta["data_sha256"]: raise RuntimeError("Data provenance")
    m,_=old.get_model(sel["models"]["quantum"],meta,"cpu",sel["hashes"]["quantum"])
    full=data["test"][0,:meta["context"]].tolist()
    sim=AerSimulator(method="statevector",device="CPU",precision="double",
                     max_parallel_threads=a.threads,max_parallel_experiments=1,
                     max_parallel_shots=1,max_memory_mb=2048,fusion_enable=True)
    for prefix in a.prefixes:
        x=full[-min(prefix,len(full)):]
        print("BUILD",len(x),flush=True)
        qc=m.circuit(x,1,"strict",max_gates=100000)
        resources=old.audit(qc,m.cfg,1,"strict")
        if qc.num_qubits>20: raise RuntimeError("Fast pilot width exceeds 20; not simulating")
        print("SIM_START",len(x),"qubits",qc.num_qubits,"gates",qc.size(),flush=True)
        t=time.monotonic()
        result=sim.run(qc,shots=a.shots,seed_simulator=a.seed).result()
        if not result.success: raise RuntimeError(str(result.status))
        counts=result.get_counts()
        if sum(counts.values())!=a.shots: raise RuntimeError("Shot accounting")
        elapsed=time.monotonic()-t
        with torch.no_grad(): ref=m.first(old.tensor([x],"cpu"))[0].numpy()
        raw=np.zeros(m.cfg.vocab)
        for key,n in counts.items(): raw[int(key.replace(" ",""),2)]+=n
        print(json.dumps(dict(status="DIAGNOSTIC_COMPLETE",prefix_bytes=len(x),output_bytes=1,
              shots=a.shots,seconds=elapsed,resources=resources,
              first_marginal_tv=float(abs(raw/a.shots-ref).sum()/2),
              measure_sampling=result.results[0].metadata.get("measure_sampling"))),flush=True)
    print("FAST_PILOT_COMPLETE (reduced scope; not full circuit validation)",flush=True)

if __name__=="__main__":
    main()
