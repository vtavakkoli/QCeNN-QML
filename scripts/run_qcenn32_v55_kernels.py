#!/usr/bin/env python
"""Independent real-circuit controls and arithmetic benchmarks for V5.5.

Synthetic inputs are explicitly labelled; model-scope runs are separate.
No ideal statevector probabilities are used as model inference outputs.
"""
import argparse
import json
import math
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from time import perf_counter
import numpy as np

from qcenn_qml.qcenn32_v54 import _worker,_init_worker,_build
from qcenn_qml.qwen35_extended import swiglu_circuit,decode_swiglu
from qcenn_qml.reversible_integer import compile_signed_mac,circuit
from qcenn_qml.qwen35_qfull import FUNCTIONS,table_value

def rmse(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

def bounds(x):
    x=np.abs(x)
    m,e=np.frexp(x)
    return np.where(x==0,0,np.ldexp(np.ones_like(x),e-(m==.5)))

def measured(pool,op,jobs,shots,seed,chunk=4):
    tasks=[(op,jobs[i:i+chunk],32,shots,int(np.random.SeedSequence([seed,i]).generate_state(1)[0])&0x7fffffff)
           for i in range(0,len(jobs),chunk)]
    records=[]; start=perf_counter()
    for part,_ in pool.map(_worker,tasks): records.extend(part)
    return records,perf_counter()-start

def exact_controls(rng):
    from qiskit.quantum_info import Statevector
    import torch
    rows=[]
    for d in (2,32,128,1024,3584):
        a,b=rng.normal(size=(2,d)); qc,m=_build("overlap",(0,a,b),32)
        z=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities([qc.num_qubits-1])
        got=float((z[0]-z[1])*m["norm_product"]); ref=float(a@b)
        rows.append({"kind":"overlap","dimension":d,"observed":got,"expected":ref,"error":abs(got-ref)})
    for name in FUNCTIONS:
        lo,hi,scale=FUNCTIONS[name]
        for code in (0,127,511,1023):
            qc,m=_build("function",(0,name,code),32)
            p=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities([10])[1]
            ref=float(table_value(name,torch.tensor(lo+code*(hi-lo)/1023,dtype=torch.float64)))
            rows.append({"kind":name,"code":code,"observed":float(p*scale),"expected":ref,"error":abs(p*scale-ref)})
    for d in (2,128,1024):
        a=rng.normal(size=d); qc,m=_build("moment",(0,a),32)
        p=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities([qc.num_qubits-1])[1]
        ref=float(np.mean(a*a))
        rows.append({"kind":"moment","dimension":d,"observed":float(p*m["scale"]**2),"expected":ref,"error":abs(p*m["scale"]**2-ref)})
    for x,y in [(.02,-.5),(-1.5,.7),(0.,1.)]:
        sx,sy=float(bounds(np.array(x))),float(bounds(np.array(y)))
        qc,m=_build("product",(0,x,y,sx,sy),32)
        p=Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).probabilities()
        got=float(sx*sy*(p[0]+p[3]-p[1]-p[2]))
        rows.append({"kind":"product","observed":got,"expected":x*y,"error":abs(got-x*y)})
    return {"rows":rows,"pass":all(r["error"]<=1e-8*max(1.,abs(r["expected"])) for r in rows),
            "mode":"ideal circuit expectation diagnostic"}

def dense(pool,rng,n,seed):
    rows=[]; audit=[]
    for d in (128,1024,3584):
        # Paired inputs across every configuration, two distributions.
        for distribution in ("normal","outlier"):
            a=rng.normal(size=(n,d)); b=rng.normal(size=(n,d))
            if distribution=="outlier": a[:,0]*=32; b[:,1]*=32
            ref=np.einsum("ij,ij->i",a,b)
            for block in (0,32,64,128,256):
                if block>d: continue
                size=block or d
                blocks=math.ceil(d/size)
                jobs=[((i,j),a[i,j:j+size],b[i,j:j+size]) for i in range(n) for j in range(0,d,size)]
                for budget in (4096,65536,262144):
                    # Compare matched total shots per dot product, not just per block.
                    shots=max(1,budget//blocks)
                    records,sec=measured(pool,"overlap",jobs,shots,seed+len(rows))
                    y=np.zeros(n)
                    for r in records: y[r["tag"][0]]+=r["value"]
                    for r in records: audit.append({"case":len(rows),**r})
                    rows.append({"dimension":d,"distribution":distribution,"block":block,"dots":n,
                        "circuits":len(jobs),"shots_per_circuit":shots,"shots_total":len(jobs)*shots,
                        "shots_per_dot":blocks*shots,"relative_rmse":rmse(y,ref),"seconds":sec})
    return {"rows":rows,"audit":audit,"synthetic":True,"target_rmse":.05}

def scalar(pool,rng,n,seed):
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    a=rng.normal(size=n); b=rng.normal(size=n)
    a[0]*=40; b[-1]*=40
    ref=a*b; rows=[]; audit=[]
    for policy in ("row","dyadic"):
        sa=np.full(n,np.max(np.abs(a))) if policy=="row" else bounds(a)
        sb=np.full(n,np.max(np.abs(b))) if policy=="row" else bounds(b)
        jobs=[(i,float(x),float(y),float(sx),float(sy)) for i,(x,y,sx,sy) in enumerate(zip(a,b,sa,sb,strict=True))]
        for shots in (1024,4096,16384):
            rec,sec=measured(pool,"product",jobs,shots,seed+len(rows))
            rows.append({"kind":"product","scale":policy,"shots":shots,"circuits":n,
                         "relative_rmse":rmse([r["value"] for r in rec],ref),"seconds":sec})
            audit.extend({"case":len(rows)-1,**r} for r in rec)
    # Fused quantum SwiGLU (existing 8-bit circuit); separate from full backend.
    g=rng.normal(size=n)*2; u=rng.normal(size=n); gs=bounds(g); us=bounds(u)
    expected=g*u/(1+np.exp(-g))
    sim=AerSimulator(method="statevector",device="CPU",max_parallel_threads=1)
    for shots in (4096,16384):
        tick=perf_counter(); circuits=[swiglu_circuit(float(x),float(y),float(sx),float(sy))[0]
                                      for x,y,sx,sy in zip(g,u,gs,us,strict=True)]
        native=transpile(circuits,basis_gates=["u","cx"],optimization_level=0,num_processes=1)
        result=sim.run(native,shots=shots,seed_simulator=seed+shots).result()
        if not result.success: raise RuntimeError(str(result.status))
        y=[]
        for i,q in enumerate(native):
            c=result.get_counts(i); val=decode_swiglu(c,shots,float(gs[i]),float(us[i])); y.append(val)
            audit.append({"case":len(rows),"tag":i,"counts":c,"value":val,"qubits":q.num_qubits,
                          "depth":q.depth(),"cx":int(q.count_ops().get("cx",0)),"gate":float(g[i]),"up":float(u[i]),"gate_scale":float(gs[i]),"up_scale":float(us[i])})
        rows.append({"kind":"fused-swiglu","shots":shots,"circuits":n,"relative_rmse":rmse(y,expected),
                     "seconds":perf_counter()-tick})
    return {"rows":rows,"audit":audit,"synthetic":True,"target_rmse":.02}

def integer(rng,n,seed):
    from qiskit import QuantumCircuit,transpile
    from qiskit_aer import AerSimulator
    sim=AerSimulator(method="matrix_product_state",device="CPU",max_parallel_threads=1)
    rows=[]; audit=[]
    for bits in (3,4,5):
        p=compile_signed_mac(bits)
        if p.wires>32: raise RuntimeError("Width")
        lo=-(1<<(bits-1)); hi=(1<<(bits-1))-1
        pairs=[(lo,lo),(hi,hi),(lo,hi),(0,hi),(-1,1)]
        pairs.extend(tuple(map(int,x)) for x in rng.integers(lo,hi+1,size=(max(0,n-5),2)))
        qcs=[]
        for a,b in pairs:
            qc=QuantumCircuit(p.wires,p.wires)
            initial=(a&((1<<bits)-1))|((b&((1<<bits)-1))<<bits)
            for j in range(2*bits):
                if initial>>j&1: qc.x(j)
            qc.compose(circuit(p),inplace=True)
            qc.measure(range(p.wires),range(p.wires)); qcs.append(qc)
        tick=perf_counter()
        native=transpile(qcs,basis_gates=["x","cx","ccx"],optimization_level=0,num_processes=1)
        result=sim.run(native,shots=16,seed_simulator=seed+bits).result()
        if not result.success: raise RuntimeError(str(result.status))
        ok=0
        for i,(a,b) in enumerate(pairs):
            c=result.get_counts(i)
            expect=(a&((1<<bits)-1))|((b&((1<<bits)-1))<<bits)|((a*b&((1<<p.accumulator_bits)-1))<<p.output_offset)
            good=c=={format(expect,f"0{p.wires}b"):16}
            ok+=good
            audit.append({"bits":bits,"a":a,"b":b,"counts":c,"expected_basis":expect,"pass":good})
        rows.append({"bits":bits,"qubits":p.wires,"cases":len(pairs),"passed":ok,"seconds":perf_counter()-tick,
                     **p.resources()})
    return {"rows":rows,"audit":audit,"pass":all(r["cases"]==r["passed"] for r in rows),
            "note":"Integer MAC exact on tested basis states; not end-to-end fixed-point decoder."}

def scaling(rng,n,seed,workers,gpu):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    jobs=[(i,rng.normal(size=1024),rng.normal(size=1024)) for i in range(max(n,32,workers*4))]
    rows=[]
    for w in sorted(set([1,min(4,workers),min(8,workers),workers])):
        tick=perf_counter()
        with ProcessPoolExecutor(max_workers=w,mp_context=mp.get_context("spawn"),initializer=_init_worker,initargs=(1,)) as pool:
            _,warm=measured(pool,"overlap",jobs,4096,seed)
            _,sec=measured(pool,"overlap",jobs,4096,seed+1)
        rows.append({"device":"CPU","workers":w,"circuits":len(jobs),"warmup_seconds":warm,
                     "measured_seconds":sec,"circuits_per_second":len(jobs)/sec,"including_startup_shutdown":perf_counter()-tick})
    avail=list(AerSimulator().available_devices())
    if gpu and "GPU" in avail:
        built=[_build("overlap",j,32)[0] for j in jobs]
        native=transpile(built,basis_gates=["u","cx"],optimization_level=0,num_processes=1)
        for device in ("CPU","GPU"):
            sim=AerSimulator(method="statevector",device=device,max_parallel_threads=workers if device=="CPU" else 1)
            warm=sim.run(native,shots=4096,seed_simulator=seed).result()
            if not warm.success: raise RuntimeError(str(warm.status))
            tick=perf_counter(); result=sim.run(native,shots=4096,seed_simulator=seed+1).result(); sec=perf_counter()-tick
            if not result.success or any(sum(result.get_counts(i).values())!=4096 for i in range(len(jobs))):
                raise RuntimeError("Invalid benchmark counts")
            rows.append({"device":device,"phase":"simulation-only","circuits":len(jobs),
                         "measured_seconds":sec,"circuits_per_second":len(jobs)/sec})
    return {"rows":rows,"aer_devices":avail,"gpu_requested":gpu,
            "gpu_tested":gpu and "GPU" in avail}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",choices=["exact","dense","scalar","integer","scaling"],required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--samples",type=int,default=16)
    p.add_argument("--seed",type=int,default=20261214)
    p.add_argument("--gpu",action="store_true")
    a=p.parse_args()
    if not 1<=a.workers<=len(os.sched_getaffinity(0)) or not 1<=a.samples<=256: p.error("Invalid resource limits")
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    report={"experiment":a.experiment,"configuration":vars(a),"status":"RUNNING"}
    def save():
        path=out/"report.tmp"; path.write_text(json.dumps(report,indent=2,allow_nan=False)); path.replace(out/"report.json")
    save(); tick=perf_counter(); rng=np.random.default_rng(a.seed)
    try:
        if a.experiment=="exact": result=exact_controls(rng)
        elif a.experiment=="integer": result=integer(rng,a.samples,a.seed)
        elif a.experiment=="scaling": result=scaling(rng,a.samples,a.seed,a.workers,a.gpu)
        else:
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn"),initializer=_init_worker,initargs=(1,)) as pool:
                result=(dense if a.experiment=="dense" else scalar)(pool,rng,a.samples,a.seed)
        audit=result.pop("audit",[])
        if audit:
            with (out/"measurements.jsonl").open("w") as f:
                for r in audit: f.write(json.dumps(r,allow_nan=False)+"\n")
        report.update(result); report["status"]="QUALITY_FAILED" if result.get("pass") is False else "COMPLETE"
    except BaseException as e:
        report.update(status="FAILED",error=str(e)); raise
    finally:
        report["seconds"]=perf_counter()-tick; save()
        print(report["status"],out,flush=True)
    if report["status"]=="QUALITY_FAILED": raise SystemExit(2)

if __name__=="__main__": main()
