#!/usr/bin/env python
"""V5 actual-model circuit probes and optional selected-head simulator injection.

The 32-qubit ceiling applies to EACH circuit, not an end-to-end LLM.
The host supplies coefficients and runs the unconverted operators.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import zipfile
import numpy as np
import torch

from qcenn_qml.qcenn32 import (VERSION, embedding_circuit, head_memory_circuit,
    decode_head_statevector, head_readout_circuit, decode_head_counts, classical_head_reference)
from qcenn_qml.qwen35_qmemory import QMemoryBackend,MEMORY_VERSION
from qcenn_qml.qwen35_qfull import NEW,qfull,real_overlap,decode_signed
from qcenn_qml.qwen35_hybrid import module_map
from run_qwen35_final import base,checked_state
from run_qwen35_qfull import forward

def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def relative_error(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

class Executor:
    def __init__(self,args,report,output):
        self.args=args; self.report=report; self.output=output
        self.calls=0
        if args.engine!="plan":
            from qiskit_aer import AerSimulator
            self.sim=AerSimulator(method="statevector",device=args.sim_device,
                                  max_parallel_threads=args.threads,max_parallel_experiments=1)
    def run(self,qc,label,shots=0):
        from qiskit import transpile
        a=self.args
        if not qc.num_qubits<=a.max_qubits<=32: raise RuntimeError("Logical width exceeds hard ceiling")
        if self.calls>=a.max_circuits: raise RuntimeError("Circuit budget exhausted")
        self.calls+=1
        row={"label":label,"logical_qubits":qc.num_qubits,"logical_instructions":len(qc.data),
             "shots":shots if a.engine!="plan" else 0,"executed":False}
        if a.engine=="plan":
            self.report["circuits"].append(row); return None
        if qc.num_qubits>a.sim_max_qubits:
            raise RuntimeError("Statevector simulation width budget exceeded; use plan or smaller prefix")
        tick=perf_counter()
        native=transpile(qc,basis_gates=["u","cx","reset"],optimization_level=0,
                         seed_transpiler=a.seed,num_processes=1)
        row["compile_seconds"]=perf_counter()-tick
        row["compiled_qubits"]=native.num_qubits
        row["compiled_depth"]=native.depth()
        row["compiled_cx"]=int(native.count_ops().get("cx",0))
        if native.num_qubits>a.max_qubits or native.num_qubits>a.sim_max_qubits or row["compiled_cx"]>a.max_cx:
            raise RuntimeError("Transpiled resource budget exceeded")
        if not shots: native.save_statevector()
        tick=perf_counter()
        result=self.sim.run(native,shots=shots or 1,seed_simulator=a.seed+self.calls).result()
        row["simulation_seconds"]=perf_counter()-tick
        if not result.success: raise RuntimeError(str(result.status))
        row["executed"]=True
        data=result.get_counts() if shots else np.asarray(result.get_statevector(),np.complex128)
        if shots: row["counts"]=dict(data)
        self.report["circuits"].append(row)
        dump(self.output/"report.json",self.report)
        print("CIRCUIT",label,qc.num_qubits,row["compiled_cx"],flush=True)
        return data

class ProbeBackend(QMemoryBackend):
    def __init__(self,args,executor,report,conf):
        super().__init__(conf["training_shots"],0.,args.seed,args.device,families=NEW,block=conf["block"])
        self.args=args; self.ex=executor; self.report=report
        self.memory_seen=set(); self.linear_seen=set()
    def delta_state(self,i,q,k,v,g,beta):
        # Expected values are used for unselected heads and diagnostics.
        # Selected injected values must come from the circuit; failures raise.
        ref=super().delta_state(i,q,k,v,g,beta)
        a=self.args
        if i not in a.layers: return ref
        if i in self.memory_seen: raise RuntimeError("Unexpected duplicate memory call")
        self.memory_seen.add(i)
        if q.shape[0]!=1: raise RuntimeError("One unpadded sequence required")
        out=ref.clone()
        for h in a.heads:
            if not 0<=h<q.shape[1]: raise ValueError("Invalid head")
            kn,vn,gn,bn,qn=[x[0,h].detach().float().cpu().numpy().astype(np.float64) for x in (k,v,g,beta,q)]
            decay=np.exp(np.minimum(gn,0.))
            prefixes=range(1,len(kn)+1) if a.inject_memory else [len(kn)]
            for t in prefixes:
                qc,meta=head_memory_circuit(kn[:t],vn[:t],decay[:t],bn[:t],
                    scale=a.memory_scale,max_qubits=a.max_qubits,flag_mode=a.flag_mode)
                label=f"layer{i}.head{h}.prefix{t}"
                record={"layer":i,"head":h,**meta,"shot_readouts":[]}
                self.report["memory"].append(record)
                if a.engine=="plan":
                    self.ex.run(qc,label)
                    continue
                expected=classical_head_reference(kn[:t],vn[:t],decay[:t],bn[:t])
                if a.flag_mode=="deferred":
                    psi=self.ex.run(qc,label+".statevector")
                    state,stats=decode_head_statevector(psi,meta)
                    predicted=qn[t-1]@state; wanted=qn[t-1]@expected
                    record.update(stats)
                    record["matrix_relative_rmse"]=relative_error(state,expected)
                    record["matrix_max_abs_error"]=float(np.max(np.abs(state-expected)))
                    record["readout_relative_rmse"]=relative_error(predicted,wanted)
                    record["statevector_exact_gate_pass"]=bool(np.allclose(state,expected,rtol=1e-7,atol=1e-9)
                         and math.isclose(stats["anchor_probability_observed"],meta["anchor_probability"],rel_tol=1e-7,abs_tol=1e-12))
                    if not record["statevector_exact_gate_pass"]: raise RuntimeError("Head matrix circuit parity failed")
                    if a.inject_memory:
                        out[0,h,t-1]=torch.from_numpy(predicted).to(out)
                if a.shots and t==len(kn):
                    if a.shots*meta["anchor_probability"]<a.min_reference_hits:
                        raise RuntimeError("Insufficient expected reference hits")
                    z=self.ex.run(head_readout_circuit(qc,meta,qn[t-1],0,"z"),label+".anchor",a.shots)
                    for col in a.columns:
                        if not 0<=col<vn.shape[1]: raise ValueError("Invalid readout column")
                        x=self.ex.run(head_readout_circuit(qc,meta,qn[t-1],col,"x"),label+f".column{col}",a.shots)
                        read=decode_head_counts(x,z,a.shots,meta,qn[t-1])
                        read.update(column=col,reference=float(qn[t-1]@expected[:,col]))
                        read["absolute_error"]=abs(read["value"]-read["reference"])
                        record["shot_readouts"].append(read)
                dump(self.ex.output/"report.json",self.report)
        return out if a.inject_memory else ref
    def linear(self,i,kind,x,weight,bias=None):
        out=super().linear(i,kind,x,weight,bias)
        key=(i,kind)
        # Actual full-width input projection and full-vocabulary head row.
        if key not in ((0,"projection-in_proj_qkv"),(-1,"lm-head")) or key in self.linear_seen:
            return out
        self.linear_seen.add(key)
        a=self.args
        vec=x.reshape(-1,x.shape[-1])[-1].detach().float().cpu().numpy().astype(np.float64)
        ids=[0] if kind!="lm-head" else a.embedding_ids[:1]
        for j in ids:
            row=weight[j].detach().float().cpu().numpy().astype(np.float64)
            aa,bb=vec,row
            if bias is not None:
                aa=np.append(aa,1.); bb=np.append(bb,float(bias[j]))
            qc,scale=real_overlap(aa,bb,a.max_qubits)
            rec={"layer":i,"operator":kind,"output_row":j,"input_width":len(aa),
                 "logical_qubits":qc.num_qubits,"scope":"selected output row, all input coordinates"}
            self.report["linear"].append(rec)
            if a.engine=="plan": self.ex.run(qc,kind); continue
            unitary=qc.remove_final_measurements(inplace=False)
            psi=self.ex.run(unitary,kind+".statevector")
            mid=len(psi)//2
            value=float(scale*(np.vdot(psi[:mid],psi[:mid]).real-np.vdot(psi[mid:],psi[mid:]).real))
            expected=float(aa@bb)
            rec.update(statevector_value=value,reference=expected,absolute_error=abs(value-expected),
                       statevector_exact_gate_pass=bool(math.isclose(value,expected,rel_tol=1e-7,abs_tol=1e-9)))
            if not rec["statevector_exact_gate_pass"]: raise RuntimeError("Linear circuit parity failed")
            if a.shots:
                counts=self.ex.run(qc,kind+".shots",a.shots)
                rec["shot_value"]=decode_signed(counts,a.shots,scale)
                rec["shot_absolute_error"]=abs(rec["shot_value"]-expected)
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3-dir",required=True)
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--engine",choices=["plan","simulate"],default="simulate")
    p.add_argument("--device",default="cuda")
    p.add_argument("--sim-device",choices=["CPU","GPU"],default="CPU")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--max-qubits",type=int,default=32)
    p.add_argument("--sim-max-qubits",type=int,default=20)
    p.add_argument("--max-circuits",type=int,default=64)
    p.add_argument("--max-cx",type=int,default=2000000)
    p.add_argument("--flag-mode",choices=["deferred","reset"],default="deferred")
    p.add_argument("--memory-scale",type=float,default=1.)
    p.add_argument("--shots",type=int,default=0,help="Optional actual sampled circuit readout")
    p.add_argument("--min-reference-hits",type=int,default=64)
    p.add_argument("--layers",default="0")
    p.add_argument("--heads",default="0")
    p.add_argument("--columns",default="0,1,2,3")
    p.add_argument("--token-ids",default="264,3177,198")
    p.add_argument("--embedding-ids",default="198,264,3177,248046")
    p.add_argument("--inject-memory",action="store_true",help="Replace selected heads with full-matrix statevector-derived readout, not physical measurement")
    p.add_argument("--seed",type=int,default=20261210)
    a=p.parse_args()
    for name in ("layers","heads","columns","token_ids","embedding_ids"):
        x=[int(v) for v in getattr(a,name).split(",")]; setattr(a,name,x)
        if not x or min(x)<0: p.error("Invalid indices")
        if name!="token_ids" and len(set(x))!=len(x): p.error("Repeated indices")
    if len(a.token_ids)<1 or not 1<=a.sim_max_qubits<=a.max_qubits<=32 or min(a.threads,a.max_circuits,a.max_cx,a.min_reference_hits)<1 or a.shots<0 or a.memory_scale<=0 or not math.isfinite(a.memory_scale):
        p.error("Invalid budget")
    if a.inject_memory and (a.engine!="simulate" or a.flag_mode!="deferred"): p.error("Injection requires deferred statevector simulation")
    if a.engine=="simulate" and a.flag_mode=="reset" and not a.shots: p.error("Reset mode requires sampled readout")
    if not 2<=len(a.embedding_ids)<=16 or len(a.embedding_ids)&(len(a.embedding_ids)-1): p.error("Embedding bank must contain 2,4,8 or 16 rows")
    output=Path(a.output_dir); output.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING","configuration":vars(a),"circuits":[],"memory":[],"linear":[],
            "physical_qpu":False,"fully_coherent_model":False,"full_model_quantum_compiled":False,
            "execution_scope":"Selected actual-model amplitude circuits; host coefficients and classical unselected operators",
            "statevector_extraction":"Simulator diagnostic, not physically available full-matrix readout",
            "hard_max_qubits_per_circuit":32,"quantum_speedup_claim":False}
    dump(output/"report.json",report)
    try:
        import qiskit,qiskit_aer
        report.update(qiskit_version=qiskit.__version__,aer_version=qiskit_aer.__version__)
        tok,model=base(a)
        bank,cal,conf=checked_state(model,Path(a.v3_dir)/"training"/"final",a.device)
        if conf["candidate_sha256"]!=a.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("Wrong pinned V3 checkpoint")
        report["identity"]={"model":a.model,"revision":a.revision,"v3_sha":conf["candidate_sha256"]}
        full,delta=module_map(model)
        if not set(a.layers)<=set(delta): raise ValueError("Select DeltaNet layers")
        embed=model.get_input_embeddings().weight
        if max(a.token_ids+a.embedding_ids)>=len(embed): raise ValueError("Token outside vocabulary")
        ex=Executor(a,report,output)
        w=embed[a.embedding_ids].detach().float().cpu().numpy().astype(np.float64)
        qc,meta=embedding_circuit(w,a.max_qubits)
        from qiskit import QuantumCircuit
        test=QuantumCircuit(qc.num_qubits)
        test.h(range(meta["data_qubits"],qc.num_qubits)); test.compose(qc,inplace=True)
        report["embedding"]={**meta,"token_ids":a.embedding_ids,"original_vocabulary_size":int(len(embed))}
        psi=ex.run(test,"embedding.superposition")
        if psi is not None:
            rows=psi.reshape(len(w),-1)
            desired=np.zeros_like(rows)
            norms=np.linalg.norm(w,axis=1)
            for i,n in enumerate(norms):
                if n: desired[i,:w.shape[1]]=w[i]/n/math.sqrt(len(w))
                else: desired[i,0]=1/math.sqrt(len(w))
            overlap=np.vdot(desired,rows)
            fidelity=float(abs(overlap)**2)
            report["embedding"].update(fidelity=fidelity,coherent_address_test_pass=bool(fidelity>=1-1e-9))
            if fidelity<1-1e-9: raise RuntimeError("Embedding superposition fidelity failed")
        backend=ProbeBackend(a,ex,report,conf)
        ids=torch.tensor([a.token_ids],device=a.device,dtype=torch.long)
        with torch.inference_mode():
            ref=forward(model,ids,bank,cal,NEW,shots=conf["training_shots"],noise=0.,
                        seed=a.seed,block=conf["block"],persistent=True)
            with qfull(model,bank,cal,backend):
                actual=model(input_ids=ids,use_cache=False).logits[0].float()
        if backend.memory_seen!=set(a.layers) or backend.linear_seen!={(0,"projection-in_proj_qkv"),(-1,"lm-head")}:
            raise RuntimeError("Missing selected actual-model operators")
        report["model_diagnostic"]={"tokens":len(a.token_ids),"vocabulary":actual.shape[-1],
            "selected_head_statevector_readout_injected":a.inject_memory,
            "relative_logit_rmse":float((actual-ref).norm()/ref.norm().clamp_min(1e-30)),
            "top1_agreement":float((actual.argmax(-1)==ref.argmax(-1)).float().mean()),
            "scope":"short prompt diagnostic, not held-out LLM evaluation"}
        report["executed_circuits"]=sum(int(x["executed"]) for x in report["circuits"])
        report["maximum_circuit_width"]=max(x.get("compiled_qubits",x["logical_qubits"]) for x in report["circuits"])
        report["status"]="PLANNED" if a.engine=="plan" else "SIMULATION_COMPLETE"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(output/"report.json",report)
        with zipfile.ZipFile(output/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            z.write(output/"report.json","report.json")
        print("STATUS",report["status"],output,flush=True)

if __name__=="__main__": main()
