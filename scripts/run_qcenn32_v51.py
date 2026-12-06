#!/usr/bin/env python
"""V5.1 actual-model sampled query-dual readout with optional injection."""
import argparse
import json
import math
from pathlib import Path
import zipfile
import numpy as np
import torch

from qcenn_qml.qcenn32_v51 import (VERSION,dual_coefficients,history_overlap_circuit,
    decode_history_counts,exact_overlap_from_statevector,summarize_readouts,worst_case_shots)
from qcenn_qml.qcenn32 import classical_head_reference
from qcenn_qml.qwen35_qmemory import QMemoryBackend,MEMORY_VERSION
from qcenn_qml.qwen35_qfull import NEW,qfull
from qcenn_qml.qwen35_hybrid import module_map
from run_qwen35_final import base,checked_state
from run_qwen35_qfull import forward
from run_qcenn32_v5 import Executor,dump

class DualBackend(QMemoryBackend):
    def __init__(self,args,executor,report,conf):
        super().__init__(conf["training_shots"],0.,args.seed,args.device,families=NEW,block=conf["block"])
        self.args=args; self.ex=executor; self.report=report
        self.seen=set()

    def delta_state(self,i,q,k,v,g,beta):
        reference=super().delta_state(i,q,k,v,g,beta)
        a=self.args
        if i not in a.layers: return reference
        if i in self.seen or q.shape[0]!=1: raise RuntimeError("Unexpected memory invocation")
        self.seen.add(i)
        out=reference.clone()
        for h in a.heads:
            if not 0<=h<q.shape[1]: raise ValueError("Invalid head")
            kn,vn,gn,bn,qn=[x[0,h].detach().float().cpu().numpy().astype(np.float64) for x in (k,v,g,beta,q)]
            decay=np.exp(np.minimum(gn,0.))
            cols=list(range(vn.shape[1])) if a.columns=="all" else a.columns
            if max(cols)>=vn.shape[1]: raise ValueError("Invalid value column")
            prefixes=range(1,len(kn)+1) if a.prefixes=="all" else [len(kn)]
            for t in prefixes:
                c=dual_coefficients(kn[:t],decay[:t],bn[:t],qn[t-1])
                # Independent full-matrix reference is diagnostic only.
                # It is never used to construct the circuit or select shots.
                expected=qn[t-1]@classical_head_reference(kn[:t],vn[:t],decay[:t],bn[:t])
                for col in cols:
                    qc,meta=history_overlap_circuit(c,vn[:t,col],a.max_qubits)
                    label=f"layer{i}.head{h}.prefix{t}.column{col}"
                    rec={"layer":i,"head":h,"prefix":t,"column":col,**meta}
                    self.report["readouts"].append(rec)
                    if a.engine=="plan":
                        self.ex.run(qc,label)
                        continue
                    if a.exact_check:
                        psi=self.ex.run(qc.remove_final_measurements(inplace=False),label+".exact")
                        exact=exact_overlap_from_statevector(psi,meta["scale"])
                        rec["exact_value"]=exact
                        rec["exact_gate_pass"]=bool(math.isclose(exact,float(expected[col]),rel_tol=1e-8,abs_tol=1e-12))
                        if not rec["exact_gate_pass"]: raise RuntimeError("Exact circuit mismatch")
                    # All selected outputs use sampled counts. No exact fallback,
                    # no selection of columns by their classical reference.
                    counts=self.ex.run(qc,label+".shots",a.shots)
                    read=decode_history_counts(counts,a.shots,meta["scale"])
                    rec.update(read,reference=float(expected[col]),
                               v3_reference=float(reference[0,h,t-1,col]),
                               absolute_error=abs(read["value"]-float(expected[col])))
                    rec["absolute_error_bound_shots"]=worst_case_shots(meta["scale"],a.absolute_target)
                    if a.inject: out[0,h,t-1,col]=read["value"]
                dump(self.ex.output/"report.json",self.report)
                print("READOUT",i,h,t,len(cols),flush=True)
        return out if a.inject else reference

def parse_indices(s):
    v=[int(x) for x in s.split(",")]
    if not v or min(v)<0 or len(set(v))!=len(v): raise ValueError("Invalid indices")
    return v

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--candidate-dir",help="Optional V5.2 final checkpoint; pinned V3 remains teacher")
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--engine",choices=["plan","simulate"],default="simulate")
    p.add_argument("--device",default="cuda")
    p.add_argument("--sim-device",choices=["CPU","GPU"],default="CPU")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--max-qubits",type=int,default=32)
    p.add_argument("--sim-max-qubits",type=int,default=20)
    p.add_argument("--max-circuits",type=int,default=1024)
    p.add_argument("--max-cx",type=int,default=2000000)
    p.add_argument("--max-total-shots",type=int,default=100000000)
    p.add_argument("--shots",type=int,default=65536)
    p.add_argument("--layers",type=parse_indices,default=[0])
    p.add_argument("--heads",type=parse_indices,default=[0])
    p.add_argument("--columns",default="0,1,2,3")
    p.add_argument("--prefixes",choices=["last","all"],default="last")
    p.add_argument("--token-ids",default="264,3177,198")
    p.add_argument("--inject",action="store_true")
    p.add_argument("--exact-check",action="store_true")
    p.add_argument("--absolute-target",type=float,default=1e-8)
    p.add_argument("--relative-floor",type=float,default=1e-12)
    p.add_argument("--max-relative-rmse",type=float,default=.1)
    p.add_argument("--max-logit-rmse",type=float,default=.05)
    p.add_argument("--min-top1",type=float,default=.95)
    p.add_argument("--seed",type=int,default=20261210)
    a=p.parse_args()
    a.columns="all" if a.columns=="all" else parse_indices(a.columns)
    a.token_ids=[int(x) for x in a.token_ids.split(",")]
    if not a.token_ids or min(a.token_ids)<0 or not 1<=a.sim_max_qubits<=a.max_qubits<=32 or min(a.shots,a.threads,a.max_circuits,a.max_cx,a.max_total_shots)<1:
        p.error("Invalid resource limits")
    if not all(math.isfinite(x) and x>0 for x in (a.absolute_target,a.relative_floor,a.max_relative_rmse,a.max_logit_rmse)) or not 0<=a.min_top1<=1:
        p.error("Invalid quality thresholds")
    if a.inject and a.engine!="simulate": p.error("Injection requires sampled simulation")
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    report={"version":VERSION,"status":"RUNNING","configuration":vars(a),"circuits":[],"readouts":[],
            "physical_qpu":False,"fully_coherent_model":False,"persistent_quantum_matrix_readout":False,
            "execution_scope":"Hybrid host query-dual recurrence and sampled quantum signed overlap; selected coordinates only",
            "host_dynamic_coefficients":True,"host_value_dependent_state_update_in_selected_readout":False,
            "selected_readout_exact_fallback":False}
    dump(out/"report.json",report)
    try:
        import qiskit,qiskit_aer
        report.update(qiskit_version=qiskit.__version__,aer_version=qiskit_aer.__version__)
        tok,model=base(a)
        bank,cal,conf=checked_state(model,Path(a.v3_dir)/"training"/"final",a.device)
        if conf["candidate_sha256"]!=a.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("Wrong pinned V3 checkpoint")
        report["identity"]={"model":a.model,"revision":a.revision,"v3_sha":conf["candidate_sha256"]}
        teacher_bank,teacher_cal=bank,cal
        if a.candidate_dir:
            from qcenn_qml.qcenn32_v52 import VERSION as V52
            bank,cal,trained=checked_state(model,Path(a.candidate_dir),a.device)
            if trained.get("v52_version")!=V52 or trained.get("v52_parent_sha")!=a.expected_v3_sha or trained.get("block")!=conf["block"]:
                raise RuntimeError("Invalid V5.2 candidate identity")
            report["identity"]["v52_sha"]=trained["candidate_sha256"]
        _,delta=module_map(model)
        if not set(a.layers)<=set(delta): raise ValueError("Only DeltaNet layers supported")
        if max(a.token_ids)>=model.get_input_embeddings().weight.shape[0]: raise ValueError("Invalid token ID")
        for i in a.layers:
            if max(a.heads)>=delta[i].num_v_heads or (a.columns!="all" and max(a.columns)>=delta[i].head_v_dim):
                raise ValueError("Invalid selected head/column")
        t=len(a.token_ids) if a.prefixes=="all" else 1
        n=sum((delta[i].head_v_dim if a.columns=="all" else len(a.columns))*len(a.heads)*t for i in a.layers)
        ncircuits=n*(2 if a.exact_check and a.engine=="simulate" else 1)
        report["plan"]={"selected_coordinates":n,"circuits":ncircuits,"sampled_shots":n*a.shots,
                         "maximum_history_width":max(1,(len(a.token_ids)-1).bit_length())+1}
        print("PLAN",json.dumps(report["plan"]),flush=True)
        if ncircuits>a.max_circuits or n*a.shots>a.max_total_shots:
            raise RuntimeError("Circuit or total-shot budget exceeded")
        ex=Executor(a,report,out)
        backend=DualBackend(a,ex,report,conf)
        ids=torch.tensor([a.token_ids],device=a.device,dtype=torch.long)
        with torch.inference_mode():
            ref=forward(model,ids,bank,cal,NEW,shots=conf["training_shots"],noise=0.,
                        seed=a.seed,block=conf["block"],persistent=True)
            teacher=forward(model,ids,teacher_bank,teacher_cal,NEW,shots=conf["training_shots"],noise=0.,seed=a.seed,block=conf["block"],persistent=True) if a.candidate_dir else ref
            if a.columns=="all" and a.prefixes=="all" and a.engine=="simulate":
                from qcenn_qml.qcenn32_v52 import ShotAwareBackend
                exact_backend=ShotAwareBackend(device=a.device,seed=a.seed,shots=a.shots,block=conf["block"],layers=a.layers,heads=a.heads,mode="exact")
                with qfull(model,bank,cal,exact_backend):
                    exact_logits=model(input_ids=ids,use_cache=False).logits[0].float()
                report["exact_injection_control"]={"top1_agreement":float((exact_logits.argmax(-1)==ref.argmax(-1)).float().mean()),"relative_logit_rmse":float((exact_logits-ref).norm()/ref.norm().clamp_min(1e-30))}
            with qfull(model,bank,cal,backend):
                actual=model(input_ids=ids,use_cache=False).logits[0].float()
        if backend.seen!=set(a.layers) or len(report["readouts"])!=n:
            raise RuntimeError("Selected readout coverage incomplete")
        if a.engine=="plan":
            report["status"]="PLANNED"; return
        report["readout_summary"]=summarize_readouts(report["readouts"],a.relative_floor)
        # Full-model comparison is meaningful only if selected samples
        # were actually injected. It is not a broad benchmark.
        logits={"injected_sampled_coordinates":n if a.inject else 0,
                "top1_agreement":float((actual.argmax(-1)==ref.argmax(-1)).float().mean()),
                "relative_logit_rmse":float((actual-ref).norm()/ref.norm().clamp_min(1e-30))}
        top=ref.topk(2,-1)
        logits.update(v3_teacher_top1_agreement=float((actual.argmax(-1)==teacher.argmax(-1)).float().mean()),
                      v3_teacher_relative_logit_rmse=float((actual-teacher).norm()/teacher.norm().clamp_min(1e-30)),
                      clean_candidate_vs_v3_top1=float((ref.argmax(-1)==teacher.argmax(-1)).float().mean()),
                      token_diagnostics=[{"position":j,"clean_top1":int(top.indices[j,0]),"sampled_top1":int(actual[j].argmax()),"clean_margin":float(top.values[j,0]-top.values[j,1])} for j in range(len(ref))])
        report["model_diagnostic"]=logits
        fails=[]
        s=report["readout_summary"]
        if s["relative_rmse"] is None:
            if s["absolute_rmse"]>a.absolute_target: fails.append("near-zero signal absolute RMSE")
        elif s["relative_rmse"]>a.max_relative_rmse: fails.append("readout relative RMSE")
        if a.inject:
            if logits["relative_logit_rmse"]>a.max_logit_rmse: fails.append("injected logit RMSE")
            if logits["top1_agreement"]<a.min_top1: fails.append("injected top1")
            if logits["v3_teacher_top1_agreement"]<a.min_top1: fails.append("V3 teacher top1")
            if logits["v3_teacher_relative_logit_rmse"]>a.max_logit_rmse: fails.append("V3 teacher logit RMSE")
        report["quality_failures"]=fails; report["quality_gate_passed"]=not fails
        report["executed_circuits"]=sum(int(x["executed"]) for x in report["circuits"])
        report["maximum_circuit_width"]=max(x.get("compiled_qubits",x["logical_qubits"]) for x in report["circuits"])
        report["status"]="QUALITY_FAILED" if fails else "SIMULATION_PASS"
        print("READOUT_SUMMARY",json.dumps(s,indent=2),flush=True)
        print("MODEL_DIAGNOSTIC",json.dumps(logits,indent=2),flush=True)
        print("QUALITY_GATE","FAIL" if fails else "PASS",fails,flush=True)
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            z.write(out/"report.json","report.json")
        print("STATUS",report["status"],out,flush=True)
    if report["status"]=="QUALITY_FAILED": raise SystemExit(2)

if __name__=="__main__": main()
