#!/usr/bin/env python
"""Standalone measured V6.3.2 inference. No full Qwen model is loaded."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from qcoherent_student import Config,Student,audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt"); source.add_argument("--codes",nargs=2,type=int)
    p.add_argument("--shots",type=int,default=128); p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if min(a.shots,a.threads)<1: p.error("Positive shots and threads required")
    root=Path(__file__).resolve().parent
    c=json.loads((root/"config.json").read_text())
    path=root/"selected-angles.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=c["weights_sha256"]: raise RuntimeError("Checkpoint hash mismatch")
    cfg=Config(**c["config"]); m=Student(cfg)
    with np.load(path,allow_pickle=False) as f:
        m.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
    if a.codes is not None: x=a.codes
    else:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(c["tokenizer"]["model"],revision=c["tokenizer"]["revision"])
        ids=tok.encode(a.prompt,add_special_tokens=False)
        if len(ids)<2: p.error("Prompt must encode to at least two tokens")
        mapping={x:i for i,x in enumerate(c["vocab_ids"]) if x is not None}
        x=[mapping.get(i,0) for i in ids[-2:]]
    from qiskit_aer import AerSimulator
    qc=m.eval().circuit(x)
    resources=audit(qc,2*cfg.bits)
    sim=AerSimulator(method="matrix_product_state",max_parallel_threads=a.threads,
         matrix_product_state_truncation_threshold=1e-16,mps_sample_measure_algorithm="mps_apply_measure")
    res=sim.run(qc,shots=a.shots,seed_simulator=a.seed).result()
    if not res.success: raise RuntimeError(str(res.status))
    counts=res.get_counts(); mask=cfg.vocab-1
    if sum(counts.values())!=a.shots: raise RuntimeError("Shot accounting")
    rows=[]
    for k,n in sorted(counts.items(),key=lambda z:-z[1]):
        code=int(k.replace(" ",""),2); pair=[code&mask,code>>cfg.bits]
        rows.append({"codes":pair,"token_ids":[c["vocab_ids"][i] for i in pair],
                     "tokens":[c["vocab_text"][i] for i in pair],"count":n})
    print(json.dumps({"input_codes":x,"resources":resources,"shots":a.shots,"outputs":rows,
                      "physical_qpu":False},indent=2,ensure_ascii=False))
if __name__=="__main__": main()
