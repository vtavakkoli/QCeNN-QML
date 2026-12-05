#!/usr/bin/env python
"""Offline standalone QFull QCeNN-Qwen text inference, no base-model download.

Usage: python inference.py --prompt "Explain gravity." --device auto
The fast path is expectation emulation, not measured Qiskit execution.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import torch
from transformers import AutoModelForImageTextToText,AutoTokenizer
from qcenn_qml.qwen35_final import load_state
from qcenn_qml.qwen35_qfull import QFullBackend,qfull,NEW
from qcenn_qml.qwen35_qmemory import QMemoryBackend,MEMORY_VERSION


def load(device="auto",threads=8):
    device="cuda" if device=="auto" and torch.cuda.is_available() else "cpu" if device=="auto" else device
    torch.set_num_threads(threads)
    manifest=json.loads((ROOT/"release-manifest.json").read_text())
    tok=AutoTokenizer.from_pretrained(ROOT/"backbone",local_files_only=True)
    dtype=torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    model=AutoModelForImageTextToText.from_pretrained(ROOT/"backbone",local_files_only=True,
        attn_implementation="eager",dtype=dtype).to(device).eval().requires_grad_(False)
    bank,cal,config=load_state(model,ROOT/"candidate",device)
    bank.requires_grad_(False); cal.requires_grad_(False)
    if manifest["candidate_sha256"]!=config["candidate_sha256"] or not config.get("qfull") or tuple(config["qfull_families"])!=NEW: raise RuntimeError("Release candidate mismatch")
    if manifest.get("memory_version")!=config.get("memory_version") or config.get("memory_version") not in (None,MEMORY_VERSION):
        raise RuntimeError("Memory architecture mismatch")
    return tok,model,bank,cal,config,device


@torch.inference_mode()
def next_logits(model,bank,cal,config,ids,noise=0.,seed=42):
    cls=QMemoryBackend if config.get("memory_version") else QFullBackend
    backend=cls(config["training_shots"],noise,seed,str(ids.device),families=NEW,block=config["block"])
    with qfull(model,bank,cal,backend):
        return model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()


def generate(tok,model,bank,cal,config,device,prompt,max_new_tokens=128,noise=0.,seed=42,max_context=2048):
    prefix=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    seq=tok.encode(prefix,add_special_tokens=False)
    start=len(seq)
    if start>=max_context: raise ValueError("Prompt exceeds context budget")
    eos=model.generation_config.eos_token_id
    stop=set(eos if isinstance(eos,list) else [eos]); stop.add(tok.eos_token_id)
    finish="length"
    for i in range(min(max_new_tokens,max_context-start)):
        ids=torch.tensor([seq],device=device)
        token=int(next_logits(model,bank,cal,config,ids,noise,seed+i).argmax())
        if token in stop:
            finish="eos"; break
        seq.append(token)
    return {"text":tok.decode(seq[start:],skip_special_tokens=True),"generated_tokens":len(seq)-start,"finish":finish}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt",default="Explain the difference between a bit and a qubit.")
    p.add_argument("--device",default="auto")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--max-new-tokens",type=int,default=128)
    p.add_argument("--max-context",type=int,default=2048)
    p.add_argument("--backend",choices=["mean","noisy"],default="mean")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if min(args.threads,args.max_new_tokens,args.max_context)<1: p.error("Invalid inference budget")
    tok,model,bank,cal,config,device=load(args.device,args.threads)
    if args.verify:
        from safetensors.torch import load_file
        ref=load_file(str(ROOT/"smoke-reference.safetensors"))
        ids=ref["input_ids"].to(device)
        got=next_logits(model,bank,cal,config,ids).cpu()
        want=ref["logits"]
        diff=got-want
        rel=float((diff.square().sum()/want.square().sum().clamp_min(1e-20)).sqrt())
        agree=int(got.argmax())==int(want.argmax())
        # Same-device/dtype export is checked tightly; CPU fallback can have
        # BF16/FP32 drift, so distinguish it from the official parity test.
        metadata=json.loads((ROOT/"smoke-reference.json").read_text())
        same_dtype=str(next(model.parameters()).dtype)==metadata["dtype"]
        threshold=.005 if same_dtype else .05
        if not torch.isfinite(got).all() or rel>threshold or (same_dtype and not agree):
            raise RuntimeError(f"Offline reload parity failed: {rel}, argmax={agree}")
        gen=generate(tok,model,bank,cal,config,device,args.prompt,8,0.,args.seed,args.max_context)
        print(json.dumps({"status":"COMPLETE","offline":True,"relative_logit_rmse":rel,
            "argmax_agreement":agree,"same_dtype":same_dtype,"generation":gen},ensure_ascii=False))
    else:
        tick=time.perf_counter()
        gen=generate(tok,model,bank,cal,config,device,args.prompt,args.max_new_tokens,
            float(args.backend=="noisy"),args.seed,args.max_context)
        print(gen["text"])
        print(json.dumps({"backend":args.backend,"measured_quantum_circuits":0,"seconds":time.perf_counter()-tick,
            "generated_tokens":gen["generated_tokens"],"finish":gen["finish"],
            "memory_version":config.get("memory_version"),"memory_noise_surrogate":False if config.get("memory_version") else None}),file=sys.stderr)


if __name__=="__main__":
    main()
