"""Standalone bundle, offline smoke test and guarded Hugging Face publication."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import torch
from safetensors.torch import save_file
from qcenn_qml.qwen35_fast_eval import sha256
from qcenn_qml.qwen35_qfull import NEW
from qcenn_qml.qwen35_qmemory import MEMORY_VERSION
from run_qwen35_final import ROOT,MODEL,REFERENCE_REV,base,dump,read,fresh
from run_qwen35_qfull import load_qfull,forward


def summary(report):
    result={k:v for k,v in report.items() if k not in ("tasks","prompts")}
    result["tasks"]={task:{k:v for k,v in section.items() if k!="rows"} for task,section in report["tasks"].items()}
    # Item-level benchmark questions/answers are not published; raw paired
    # scores are local. Prompts are our own independent qualitative probes.
    result["prompts"]=report.get("prompts",[])
    return result


def card(train,evaluation,measured,config):
    lines=["---",f"base_model: {MODEL}","library_name: transformers","license: other",
        "license_name: qcenn-qml-noncommercial-research","license_link: LICENSE",
        "tags:","- qwen3.5","- quantum-machine-learning","- qcenn","- text-generation","- research","---",
        "# QCeNN-24-QFull — Qwen3.5-0.8B",
        "", "Vahid Tavakkoli and Kabeh Mohsenzadegan.",
        "QCeNN-QML — Vahid Tavakkoli (2026), https://github.com/vtavakkoli/QCeNN-QML",
        "",f"Pinned upstream revision: {REFERENCE_REV}.",
        f"Candidate safetensors SHA256: {config['candidate_sha256']}.",
        f"Parent V1 candidate SHA256: {config['parent_candidate_sha256']}.",
        f"Validation capability gate: {train['quality_gate_passed']}.",
        "", "## Architecture and execution",
        "All 24 text decoder layers are patched. Input embedding lookup is retained unchanged.",
        "New operator families: native attention/DeltaNet projections, causal Conv1D, activations and gates, RoPE application, normalization arithmetic, adapter arithmetic, residual sums, and recurrent decay/write/read coefficients.",
        "Default inference is deterministic classical expectation emulation. Noisy mode is a differentiable finite-shot surrogate, not physical noise.",
        "Actual scoped Qiskit Aer circuit tests are separately reported; unmeasured operators use the same trained emulator. No physical QPU, coherent persistent memory, or quantum advantage is claimed.",
        "Classical boundaries include embedding lookup, amplitude and code encoding, fixed weight/position coefficient preparation, structural masks/indexing, hard clipping/rounding, block partial-sum accumulation and measurement rescaling, recurrent innovation history storage, and token selection.",
        "", "## Offline inference",
        "Download the full repository. Install requirements.txt, then run:",
        'python inference.py --prompt "Explain quantum interference." --device auto',
        "python inference.py --verify --device auto",
        "No original model download is needed. Loading backbone/ alone loads native Qwen, NOT QFull. Text only; no cache or padded batch support.",
        "", "## Measured diagnostic",
        "Install requirements-quantum.txt and use the explicit measured runner with local weights and token IDs:",
        "PYTHONPATH=src python scripts/run_qwen35_qfull.py measure --bundle . --run-dir local-measure --token-ids 100,200 --measure-layers 3 --measure-families rope --plan-only",
        "Remove --plan-only and supply an explicit sufficient --max-circuits budget to execute. Scope outside selection remains emulated.",
        "", "## Evaluation",
        f"Evaluation status: {evaluation['status']}; training status: {train['status']}.",
        f"Optimizer steps: {sum(train['completed_steps'].values()):,}.",
        f"WikiText predicted tokens per variant: {evaluation['wiki']['tokens']:,}.",
        "", "| Variant | NLL | Perplexity | Delta NLL vs V1 |",
        "|---|---:|---:|---:|"]
    for name,row in evaluation["wiki"]["summary"].items():
        lines.append(f"| {name} | {row['nll']:.5f} | {row['perplexity']:.4f} | {row['delta_nll_vs_v1']:+.5f} |")
    lines+=["","Paired held-out windows, bootstrap intervals and repeated noise seeds in evaluation-summary.json.",
        "", "| Task | Status | Native | V1 | QFull | N |","|---|---|---:|---:|---:|---:|"]
    for task,s in evaluation["tasks"].items():
        scores=s.get("summary",{})
        if scores:
            lines.append(f"| {task} | {s['status']} | {scores['native']['accuracy']:.2%} | {scores['v1']['accuracy']:.2%} | {scores['final']['accuracy']:.2%} | {scores['final']['n']} |")
        else: lines.append(f"| {task} | {s['status']} | — | — | — | — |")
    lines+=["","Exploratory benchmark subsets, not official full leaderboards.",
        "", "## Measured results on this checkpoint"]
    for name,r in measured.items():
        lines.append(f"- {name}: {r['status']}, {r['resources']['circuits']:,} executed circuits, {r['resources']['shots']:,} shots. Exact scope and errors in measured/{name}.json.")
    if not measured: lines.append("No completed measured report on this checkpoint.")
    lines+=["","## License and attribution",
        "Upstream weights remain under their upstream license; see UPSTREAM_LICENSE and UPSTREAM_README.md. QCeNN code/modifications retain LICENSE, NOTICE.md and CITATION.cff. Respect both licenses.",
        "Training and evaluation reports, offline parity and file hashes are included; no restricted training/benchmark text or secrets are published."]
    if config.get("memory_version"):
        lines=[s.replace("QCeNN-24-QFull — Qwen3.5-0.8B","QCeNN-24-QMemory V3 — Qwen3.5-0.8B")
                 .replace("No physical QPU, coherent persistent memory, or quantum advantage is claimed.",
                          "No physical QPU, end-to-end coherent generation, or quantum advantage is claimed.")
                 for s in lines]
        ix=lines.index("## Architecture and execution")+1
        lines[ix:ix]=[
            "V3 adds persistent heralded amplitude registers for Gated DeltaNet.",
            f"V2 parent SHA256: {config['parent_v2_candidate_sha256']}.",
            "The default loader uses classical exact affine recurrence expectations; noisy mode does not model memory postselection or shot noise.",
            "The measured V3 path implements each update through a 2x2 SVD-derived block dilation, retaining the memory register between steps within a circuit. Only herald ancillas may be reset; the memory is measured at final readout.",
            "Each output prefix/column requires separate X and Z readout circuits. Prefix replay and host communication remain; this is not persistent coherent generation across model calls or an entirely quantum LLM.",
            "V3 replaces the V2 clipped interval exponential with exact per-step exp(g) encoded in gate coefficients."]
        # Replace V2-only measured command and add direct comparison to V2.
        lines=[s if not s.startswith("PYTHONPATH=src python scripts/run_qwen35_qfull.py measure") else
            "PYTHONPATH=src python scripts/run_qwen35_qmemory.py measure --bundle . --run-dir local-measure --token-ids 264,3177,198 --plan-only" for s in lines]
        lines+=["","## V3 comparison with V2",
                "| Variant | NLL | Perplexity | Delta NLL vs V2 |","|---|---:|---:|---:|"]
        for name,r in evaluation["wiki"]["summary"].items():
            lines.append(f"| {name} | {r['nll']:.5f} | {r['perplexity']:.4f} | {r['delta_nll_vs_v2']:+.5f} |")
        lines+=["","| Task | V2 | V3 | N |","|---|---:|---:|---:|"]
        for task,r in evaluation["tasks"].items():
            s=r.get("summary",{})
            if s: lines.append(f"| {task} | {s['v2']['accuracy']:.2%} | {s['final']['accuracy']:.2%} | {s['final']['n']} |")
    return "\n".join(lines)+"\n"


def verify_manifest(bundle):
    m=read(bundle/"release-manifest.json")
    for name,digest in m["files"].items():
        p=bundle/name
        if not p.is_file() or sha256(p)!=digest: raise RuntimeError("Bundle file mismatch: "+name)
    if read(bundle/"candidate"/"candidate.json")["candidate_sha256"]!=m["candidate_sha256"]:
        raise RuntimeError("Candidate identity mismatch")
    return m


def export(args):
    from huggingface_hub import hf_hub_download
    import transformers
    root=Path(args.run_dir).resolve()
    tr=read(root/"training"/"report.json"); ev=read(root/"evaluation"/"report.json")
    if tr["status"]!="COMPLETE" or ev["status"] not in ("COMPLETE","PARTIAL"):
        raise RuntimeError("Training and evaluation must finish before export")
    tok,model=base(args)
    bank,cal,conf=load_qfull(model,root/"training"/"final",args)
    if tr["candidate_sha256"]!=conf["candidate_sha256"] or ev["candidate_sha256"]!=conf["candidate_sha256"]:
        raise RuntimeError("Training/evaluation checkpoint mismatch")
    if tr.get("memory_version")!=conf.get("memory_version") or ev.get("memory_version")!=conf.get("memory_version"):
        raise RuntimeError("Training/evaluation memory architecture mismatch")
    # Keep any earlier exports immutable. Explicitly delete or rename a failed
    # export locally before retrying; never overwrite another published model.
    bundle=fresh(root/"standalone")
    measured={}
    for path in root.glob("*/report.json"):
        if path.parent.name in ("training","evaluation"): continue
        r=read(path)
        if r.get("candidate_sha256")==conf["candidate_sha256"] and r.get("status")=="COMPLETE" and "resources" in r and r.get("memory_version")==conf.get("memory_version"):
            measured[path.parent.name]=r
    # Base frozen weights are really included, not an upstream adapter alias.
    model.save_pretrained(bundle/"backbone",safe_serialization=True,max_shard_size="2GB")
    tok.save_pretrained(bundle/"backbone")
    if not list((bundle/"backbone").glob("*.safetensors")): raise RuntimeError("Missing complete backbone weights")
    shutil.copytree(root/"training"/"final",bundle/"candidate")
    shutil.copytree(ROOT/"src"/"qcenn_qml",bundle/"src"/"qcenn_qml",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for name in ("LICENSE","NOTICE.md","CITATION.cff","pyproject.toml"):
        shutil.copyfile(ROOT/name,bundle/name)
    # Fetch exact upstream license and model card at the pinned revision;
    # if missing, fail rather than redistribute weights without notices.
    for remote,local in (("LICENSE","UPSTREAM_LICENSE"),("README.md","UPSTREAM_README.md")):
        path=hf_hub_download(MODEL,remote,revision=REFERENCE_REV)
        shutil.copyfile(path,bundle/local)
    shutil.copyfile(ROOT/"scripts"/"inference_qwen35_qfull.py",bundle/"inference.py")
    (bundle/"scripts").mkdir()
    for name in ("run_qwen35_final.py","run_qwen35_qfull.py","run_qwen35_qmemory.py"):
        shutil.copyfile(ROOT/"scripts"/name,bundle/"scripts"/name)
    dump(bundle/"training-report.json",tr); dump(bundle/"evaluation-summary.json",summary(ev))
    (bundle/"measured").mkdir()
    for name,r in measured.items(): dump(bundle/"measured"/(name+".json"),r)
    # Exact tested Transformers major/minor; torch can use platform-specific
    # CUDA wheels. Optional circuit tooling shipped separately.
    (bundle/"requirements.txt").write_text(f"torch>=2.2\ntransformers=={transformers.__version__}\nhuggingface_hub>=0.34\nnumpy>=1.26,<3\nsafetensors>=0.4\npillow>=10\n",encoding="utf-8")
    (bundle/"requirements-quantum.txt").write_text("-r requirements.txt\nqiskit>=2.0,<3\nqiskit-aer>=0.17,<1\npyarrow>=16\npillow>=10\n",encoding="utf-8")
    (bundle/"README.md").write_text(card(tr,ev,measured,conf),encoding="utf-8")
    # Recompute logits for a real prompt before freeing the original model;
    # then a new process loads ONLY local weights with network disabled.
    text=tok.apply_chat_template([{"role":"user","content":"Explain the difference between a bit and a qubit."}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=torch.tensor([tok.encode(text,add_special_tokens=False)],device=args.device)
    with torch.inference_mode():
        z=forward(model,ids,bank,cal,NEW,shots=conf["training_shots"],noise=0.,seed=args.seed,block=conf["block"],keep=1,persistent=bool(conf.get("memory_version")))[-1].cpu()
    save_file({"input_ids":ids.cpu().contiguous(),"logits":z.contiguous()},str(bundle/"smoke-reference.safetensors"))
    dump(bundle/"smoke-reference.json",{"dtype":str(next(model.parameters()).dtype),"device":args.device})
    manifest={"format":1,"base_model":MODEL,"base_revision":REFERENCE_REV,"candidate_sha256":conf["candidate_sha256"],
        "standalone":True,"qfull":True,"parent_candidate_sha256":conf["parent_candidate_sha256"],"quality_gate_passed":tr["quality_gate_passed"],"inference_backend":"classical_expectation_emulator","physical_qpu":False,
        "training_status":tr["status"],"evaluation_status":ev["status"],"measured_reports":list(measured),
        "files":{}}
    if conf.get("memory_version"):
        manifest.update(memory_version=MEMORY_VERSION,parent_v2_candidate_sha256=conf["parent_v2_candidate_sha256"],
                        fully_coherent_inference=False,memory_noise_surrogate=False)
    dump(bundle/"release-manifest.json",manifest)
    del model,bank,cal,ids,z
    import gc
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    proc=subprocess.run([sys.executable,str(bundle/"inference.py"),"--verify","--device",args.device,
        "--threads",str(args.threads)],cwd=bundle,env=env,capture_output=True,text=True)
    (root/"offline-smoke.log").write_text(proc.stdout+"\n"+proc.stderr,encoding="utf-8")
    if proc.returncode: raise RuntimeError("Offline reload failed; see offline-smoke.log")
    smoke=json.loads(proc.stdout.strip().splitlines()[-1])
    if smoke["status"]!="COMPLETE" or not smoke["offline"] or not smoke["same_dtype"]:
        raise RuntimeError("Official export smoke test did not pass same-dtype offline check")
    dump(bundle/"offline-smoke.json",smoke)
    manifest["files"]={str(p.relative_to(bundle)):sha256(p) for p in sorted(bundle.rglob("*"))
        if p.is_file() and p.name!="release-manifest.json" and "__pycache__" not in p.parts and p.suffix!=".pyc"}
    dump(bundle/"release-manifest.json",manifest)
    verify_manifest(bundle)
    dump(root/"export-status.json",{"status":"COMPLETE","bundle":str(bundle),"candidate_sha256":conf["candidate_sha256"],
        "files":len(manifest["files"]),"offline_smoke":smoke})
    archive(root)
    print("STATUS COMPLETE STANDALONE",bundle,flush=True)


def archive(root):
    bundle=root/"standalone"
    with zipfile.ZipFile(root/"research-results.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("training/report.json","evaluation/report.json","export-status.json","hf-upload.json"):
            if (root/name).exists(): z.write(root/name,name)
        for name in ("README.md","release-manifest.json","offline-smoke.json","candidate/candidate.json"):
            if (bundle/name).exists(): z.write(bundle/name,"standalone/"+name)
        if (bundle/"measured").exists():
            for p in (bundle/"measured").glob("*.json"): z.write(p,"standalone/measured/"+p.name)
    with zipfile.ZipFile(root/"research-results.zip") as z:
        if z.testzip() is not None: raise RuntimeError("Research archive CRC mismatch")


def upload(args):
    from huggingface_hub import HfApi,hf_hub_download
    root=Path(args.run_dir).resolve(); bundle=root/"standalone"
    status=read(root/"export-status.json")
    if status["status"]!="COMPLETE": raise RuntimeError("Standalone offline validation required")
    m=verify_manifest(bundle)
    if not m.get("qfull"): raise RuntimeError("Not a QFull export")
    if bool(m.get("memory_version"))!=bool(getattr(args,"persistent_memory",False)):
        raise RuntimeError("V3 requires --persistent-memory; do not mislabel model")
    if not m["quality_gate_passed"] and not args.allow_failed_quality_gate:
        raise RuntimeError("Validation capability gate failed; research-only release requires explicit override")
    if not m.get("measured_reports") and not args.allow_unmeasured_release:
        raise RuntimeError("No completed measured report on final checkpoint; measure first or explicitly allow an unmeasured release")
    if m["evaluation_status"]!="COMPLETE" and not args.allow_partial_evaluation:
        raise RuntimeError("Partial evaluation; inspect failures and explicitly allow partial release if appropriate")
    api=HfApi()
    prefix="QCeNN-24-QMemory-V3-Qwen3.5-0.8B-" if m.get("memory_version") else "QCeNN-24-QFull-Qwen3.5-0.8B-"
    repo=args.hf_repo or api.whoami()["name"]+"/"+prefix+m["candidate_sha256"][:12]
    api.create_repo(repo,repo_type="model",private=not args.public,exist_ok=True)
    info=api.model_info(repo)
    if not args.public and not info.private: raise RuntimeError("Existing repository public; explicit --public required")
    if args.public and info.private: raise RuntimeError("Existing repository is private; change visibility explicitly in HF settings or choose a new repo ID")
    names={x.rfilename for x in info.siblings}
    if "release-manifest.json" in names:
        old=read(Path(hf_hub_download(repo,"release-manifest.json",repo_type="model")))
        if old["candidate_sha256"]!=m["candidate_sha256"] or old.get("memory_version")!=m.get("memory_version"):
            raise RuntimeError("Refusing to overwrite different checkpoint or memory architecture")
    elif names- {".gitattributes","README.md"}:
        raise RuntimeError("Refusing to overwrite unrelated repository")
    try:
        result=api.upload_folder(repo_id=repo,repo_type="model",folder_path=str(bundle),
            ignore_patterns=["**/__pycache__/**","**/*.pyc"],commit_message="Publish standalone QFull QCeNN-Qwen model and evaluation")
        remote=api.model_info(repo,revision=result.oid)
        actual={x.rfilename for x in remote.siblings}
        missing=set(m["files"])-actual
        if missing or "release-manifest.json" not in actual: raise RuntimeError("Remote file coverage incomplete")
        dump(root/"hf-upload.json",{"status":"COMPLETE","repo_id":repo,"commit":str(result.oid),
            "url":"https://huggingface.co/"+repo,"private":remote.private,"candidate_sha256":m["candidate_sha256"]})
        archive(root)
        print("STATUS COMPLETE HF_UPLOAD",repo,result.oid,flush=True)
    except Exception as e:
        dump(root/"hf-upload.json",{"status":"FAILED","repo_id":repo,"error":str(e)})
        archive(root); raise
