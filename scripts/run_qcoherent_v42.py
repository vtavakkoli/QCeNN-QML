#!/usr/bin/env python
"""Evaluate the full-width V4.2 numerical target; no quantum fallback."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter
import zipfile

import torch
from qcenn_qml.qcoherent_full import FullDecoder,StaticArithmetic,VERSION
from qcenn_qml.qwen35_fast_eval import dataset_files,read_rows,WIKITEXT_REVISION
from qcenn_qml.qwen35_qmemory import MEMORY_VERSION
from qcenn_qml.qwen35_qfull import NEW
from run_qwen35_final import base,checked_state
from run_qwen35_qfull import forward

def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def metrics(a,b,targets):
    a,b=a.float(),b.float()
    if a.shape!=b.shape or a.ndim!=2: raise RuntimeError("Reference shape mismatch")
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise RuntimeError("Nonfinite logits")
    n=targets.numel()
    x,y=a[:-1],b[:-1]
    lp=x.log_softmax(-1); ref=y.log_softmax(-1)
    return {"tokens":n,"agreement":int((x.argmax(-1)==y.argmax(-1)).sum()),
            "nll":float(-lp.gather(-1,targets[:,None]).sum()),
            "reference_nll":float(-ref.gather(-1,targets[:,None]).sum()),
            "squared_error":float((x-y).square().sum()),
            "reference_energy":float(y.square().sum()),
            "kl":float((ref.exp()*(ref-lp)).sum())}

def aggregate(rows):
    n=sum(x["tokens"] for x in rows)
    err=sum(x["squared_error"] for x in rows); energy=sum(x["reference_energy"] for x in rows)
    nll=sum(x["nll"] for x in rows)/n
    rnll=sum(x["reference_nll"] for x in rows)/n
    return {"tokens":n,"top1_agreement":sum(x["agreement"] for x in rows)/n,
            "nll":nll,"reference_nll":rnll,"delta_nll":nll-rnll,
            "perplexity":math.exp(nll),"reference_perplexity":math.exp(rnll),
            "relative_logit_rmse":math.sqrt(err/max(energy,1e-30)),
            "mean_kl_reference_to_candidate":sum(x["kl"] for x in rows)/n}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",choices=["numerical","inventory","quantum"],default="numerical")
    p.add_argument("--v3-dir",required=True)
    p.add_argument("--expected-v3-sha",default="f0ebdd5ce5e7bf042886a694ddf139949dd9cc3bc86d0bd0be3ce16c575b4451")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--bits",type=int,default=16)
    p.add_argument("--headroom",type=float,default=1.1)
    p.add_argument("--critical-bits",type=int,default=None)
    p.add_argument("--scale-mode",choices=["tensor","channel"],default="tensor")
    p.add_argument("--scale-format",choices=["linear","pow2"],default="linear")
    p.add_argument("--no-diagnostics",action="store_true",help="Disable saturation counts, not numerical quality checks")
    p.add_argument("--calibration-windows",type=int,default=4)
    p.add_argument("--test-windows",type=int,default=4)
    p.add_argument("--seq-len",type=int,default=32)
    p.add_argument("--context-inventory",type=int,default=128)
    p.add_argument("--device",default="cuda")
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--seed",type=int,default=20261208)
    p.add_argument("--weight-cache",action="store_true",help="Cache FP32 static weights; additional VRAM")
    p.add_argument("--min-agreement",type=float,default=.85)
    p.add_argument("--max-logit-rmse",type=float,default=.25)
    p.add_argument("--max-nll-increase",type=float,default=.1)
    p.add_argument("--generate",type=int,default=0)
    p.add_argument("--prompt",default="Explain the difference between a bit and a qubit in one sentence.")
    args=p.parse_args()
    if args.engine=="quantum":
        p.error("Full-model quantum gate lowering is NOT implemented. Refusing classical fallback. Use numerical or inventory.")
    if not 8<=args.bits<=24 or min(args.calibration_windows,args.test_windows,args.threads,args.context_inventory)<1 or args.seq_len<2 or args.generate<0:
        p.error("Invalid evaluation configuration")
    if args.critical_bits is not None and not args.bits<=args.critical_bits<=24:
        p.error("Critical width must be between default bits and 24")
    if not 0<=args.min_agreement<=1 or args.max_logit_rmse<=0 or args.max_nll_increase<0:
        p.error("Invalid quality thresholds")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=False)
    report={"status":"RUNNING","version":VERSION,"configuration":vars(args),
            "execution_backend":"classical_explicit_streaming_tensor_reference",
            "quantum_circuit_executed":False,"physical_qpu":False,"full_coherent_conversion":False,
            "native_decoder_forward_in_candidate":False,"prefix_replay_in_candidate":False,
            "input_boundary":"classical pretrained embedding lookup",
            "generation_boundary":"classical greedy selection and embedding lookup",
            "arithmetic":"FP32 tensor macro evaluation; optional fixed per-register quantization; original static coefficient precision; not bit-exact reversible gate synthesis",
            "reference_boundaries":"V3 classical expectation emulator uses native model orchestration with patched operators",
            "rows":[]}
    dump(out/"report.json",report)
    try:
        tok,model=base(args)
        bank,cal,conf=checked_state(model,Path(args.v3_dir)/"training"/"final",args.device)
        if conf["candidate_sha256"]!=args.expected_v3_sha or conf.get("memory_version")!=MEMORY_VERSION:
            raise RuntimeError("Wrong pinned V3 checkpoint")
        report["identity"]={"model":args.model,"revision":args.revision,"v3_sha":conf["candidate_sha256"],
                            "full_pretrained_text_dimensions":True,"all_original_text_weights_available":True,
                            "multimodal_vision_path":False}
        policy=dict(scale_mode=args.scale_mode,critical_bits=args.critical_bits,scale_format=args.scale_format,
                    diagnostics=not args.no_diagnostics)
        a=StaticArithmetic(args.bits,"calibrate",headroom=args.headroom,**policy)
        d=FullDecoder(model,bank,cal,a,weight_cache=args.weight_cache)
        report["resource_inventory"]=d.resource_inventory(args.context_inventory,args.bits)
        report["resource_inventory"]["uniform_width_only"]=True
        report["resource_inventory"]["maximum_register_bits"]=args.critical_bits or args.bits
        report["resource_inventory"]["mixed_precision_inventory_not_compiled"]=True
        print("INVENTORY",json.dumps(report["resource_inventory"]),flush=True)
        if args.engine=="inventory":
            report["status"]="INVENTORY_COMPLETE"; return
        paths,manifest=dataset_files("Salesforce/wikitext","wikitext-2-raw-v1/test-",".parquet",WIKITEXT_REVISION)
        tokens=tok.encode("\n\n".join(x["text"] for x in read_rows(paths) if x["text"].strip()),add_special_tokens=False,verbose=False)
        rng=random.Random(args.seed)
        n=args.seq_len
        offsets=rng.sample(list(range(8192,len(tokens)-n+1,n)),args.calibration_windows+args.test_windows)
        cals=offsets[:args.calibration_windows]; tests=offsets[args.calibration_windows:]
        report["data"]={"manifest":manifest,"calibration_offsets":cals,"test_offsets":tests,"sequence_length":n,
                        "split":"disjoint nonoverlapping held-out WikiText-2 test windows; no fitting on evaluation windows"}
        with torch.inference_mode():
            for j,off in enumerate(cals):
                d.reset()
                for token in tokens[off:off+n]: d.step(token)
                if set(d.layer_visits)!=set(range(24)) or set(d.layer_visits.values())!={n}:
                    raise RuntimeError("Incomplete decoder visit coverage")
                print("CALIBRATION",j+1,"/",len(cals),flush=True)
            scales=a.freeze()
            dump(out/"scales.json",{"bits":args.bits,"headroom":args.headroom,"policy":policy,"scales":scales,
                                   "base_revision":args.revision,"v3_sha":conf["candidate_sha256"],"data":report["data"]})
            report["scales_sha256"]=hashlib.sha256((out/"scales.json").read_bytes()).hexdigest()
            report["calibration"]=a.report()
            fixed=StaticArithmetic(args.bits,"fixed",scales=scales,**policy)
            floating=StaticArithmetic(args.bits,"float",**policy)
            for j,off in enumerate(tests):
                seq=tokens[off:off+n]; ids=torch.tensor([seq],device=args.device,dtype=torch.long)
                target=ids[0,1:]
                d.a=fixed; tick=perf_counter(); observed=d.sequence(seq)
                if args.device.startswith("cuda"): torch.cuda.synchronize()
                fixed_seconds=perf_counter()-tick
                visits=dict(d.layer_visits)
                if set(visits)!=set(range(24)) or set(visits.values())!={n}: raise RuntimeError("Missing full layer")
                d.a=floating; tick=perf_counter(); same=d.sequence(seq)
                if args.device.startswith("cuda"): torch.cuda.synchronize()
                float_seconds=perf_counter()-tick
                tick=perf_counter()
                ref=forward(model,ids,bank,cal,NEW,shots=conf["training_shots"],noise=0.,
                            seed=args.seed,block=conf["block"],persistent=True)
                if args.device.startswith("cuda"): torch.cuda.synchronize()
                row={"offset":off,"fixed_vs_float":metrics(observed,same,target),
                     "fixed_vs_v3":metrics(observed,ref,target),"float_vs_v3":metrics(same,ref,target),
                     "fixed_seconds":fixed_seconds,"float_seconds":float_seconds,
                     "v3_seconds":perf_counter()-tick,"layer_visits":visits}
                report["rows"].append(row)
                print("TEST_WINDOW",j+1,"/",len(tests),json.dumps(row),flush=True)
                dump(out/"report.json",report)
                del observed,same,ref
            report["evaluation"]={k:aggregate([row[k] for row in report["rows"]])
                                  for k in ("fixed_vs_float","fixed_vs_v3","float_vs_v3")}
            report["arithmetic_diagnostics"]=fixed.report()
            print("SATURATION",json.dumps(report["arithmetic_diagnostics"]["most_saturated_registers"],indent=2),flush=True)
            fail=[]
            for key in ("fixed_vs_float","fixed_vs_v3"):
                m=report["evaluation"][key]
                if m["top1_agreement"]<args.min_agreement: fail.append(key+": top1")
                if m["relative_logit_rmse"]>args.max_logit_rmse: fail.append(key+": logit RMSE")
                if m["delta_nll"]>args.max_nll_increase: fail.append(key+": NLL")
            report["quality_failures"]=fail; report["quality_gate_passed"]=not fail
            print("EVALUATION",json.dumps(report["evaluation"],indent=2),flush=True)
            print("QUALITY_GATE","PASS" if not fail else "FAIL",fail,flush=True)
            if args.generate:
                prompt=tok.apply_chat_template([{"role":"user","content":args.prompt}],tokenize=False,
                                                add_generation_prompt=True,enable_thinking=False)
                seq=tok.encode(prompt,add_special_tokens=False)
                eos=model.generation_config.eos_token_id
                eos=tuple(eos) if isinstance(eos,list) else (eos,)
                d.a=fixed; tick=perf_counter(); generated=d.generate(seq,args.generate,eos)
                report["generation"]={"prompt":args.prompt,"prompt_tokens":len(seq),
                    "generated_ids":generated,"text":tok.decode(generated,skip_special_tokens=True),
                    "seconds":perf_counter()-tick,"scope":"qualitative full-vocabulary greedy numerical generation"}
                print("GENERATION",json.dumps(report["generation"],ensure_ascii=False),flush=True)
        report["status"]="NUMERICAL_PASS" if report["quality_gate_passed"] else "QUALITY_FAILED"
    except BaseException as e:
        report["status"]="FAILED"; report["error"]=str(e); raise
    finally:
        dump(out/"report.json",report)
        with zipfile.ZipFile(out/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.glob("*.json")): z.write(path,path.name)
        print("STATUS",report["status"],out,flush=True)
    if report["status"]=="QUALITY_FAILED": raise SystemExit(2)

if __name__=="__main__":
    main()
