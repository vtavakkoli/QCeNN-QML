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
from qcenn_qml.qwen35_final import FAMILIES
from run_qwen35_final import ROOT,MODEL,REFERENCE_REV,base,checked_state,dump,read,forward,fresh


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
        "# QCeNN-24-QSV-X — standalone Qwen3.5-0.8B",
        "", "Vahid Tavakkoli and Kabeh Mohsenzadegan.",
        "QCeNN-QML — Vahid Tavakkoli (2026), https://github.com/vtavakkoli/QCeNN-QML",
        "",f"Pinned upstream revision: \`{REFERENCE_REV}\`.",
        f"Candidate safetensors SHA256: \`{config['candidate_sha256']}\`.",
        f"Trainable calibration/adapter parameters: {config['parameters']:,}.",
        f"Training target shot budget: {config['training_shots']:,}.",
        "", "## What this model is",
        "Full locally runnable frozen Qwen backbone, tokenizer, QCeNN adapters, and learned operator gains.",
        "The default inference backend is a **classical differentiable expectation emulator** of the selected quantum operators.",
        "Optional noisy inference is a Gaussian finite-shot surrogate, not Qiskit, physical device noise or quantum training.",
        "Attention score encoding and SwiGLU sigmoid encoding use the same fixed-point precision as the measured circuits.",
        "The actual measured research tests are separately reported; do not infer full quantum execution or quantum advantage.",
        "DeltaNet innovation history, score/gate construction, RMS inverse-root and gain, projections outside MLP/LM head, embeddings, RoPE and other operations remain classical.",
        "", "## Quick start (offline after download)",
        "\`\`\`bash","python -m pip install -r requirements.txt",
        'python inference.py --prompt "Explain quantum interference." --device auto',
        "python inference.py --verify --device auto","\`\`\`",
        "Download the entire repository (including backbone/ and candidate/). No original Qwen model download, adapter merge, or remote code trust is required.",
        "Use the supplied inference.py: loading backbone/ alone with AutoModel runs original Qwen, NOT the QCeNN candidate.",
        "Text-only, one unpadded sequence at a time; cache disabled; bounded greedy generation. CPU uses FP32 and may be slow. CUDA BF16 recommended.",
        "", "### Offline measured diagnostic",
        "Install requirements-quantum.txt and use the explicit measured backend on a short token sequence:",
        "\x60\x60\x60bash","PYTHONPATH=src python scripts/run_qwen35_final.py measure --bundle . --run-dir local-measure --token-ids 100,200 --measure-seq-len 2 --full-layers '' --delta-layers '' --operator-layers 3 --norm --final-norm --head-size 0 --max-circuits 6","\x60\x60\x60",
        "This measures six RMS moments; all remaining final-model operators run in expectation emulation. Larger scopes require explicit resource budgets.",
        "", "## Evaluation",
        f"Training status: {train['status']}; evaluation status: {evaluation['status']}.",
        f"Completed training steps: {sum(train['completed_steps'].values()):,}.",
        f"WikiText held-out predicted tokens per variant: {evaluation['wiki']['tokens']:,}.",
        "", "| Variant | NLL | Perplexity | ΔNLL vs trained reference |",
        "|---|---:|---:|---:|"]
    for name,row in evaluation["wiki"]["summary"].items():
        lines.append(f"| {name} | {row['nll']:.5f} | {row['perplexity']:.4f} | {row['delta_nll_vs_reference']:+.5f} |")
    lines+=["","Paired held-out windows, window-bootstrap intervals and repeated noise seeds in evaluation-summary.json.",
        "only:* uses initial frozen reference parameters with one operator family enabled. without:* uses final weights with one family and its calibration disabled. Stage:* are cumulative validation-selected checkpoints.",
        "", "| Task | Status | Native | Reference | Final | N |","|---|---|---:|---:|---:|---:|"]
    for task,s in evaluation["tasks"].items():
        scores=s.get("summary",{})
        if scores:
            lines.append(f"| {task} | {s['status']} | {scores['native']['accuracy']:.2%} | {scores['reference']['accuracy']:.2%} | {scores['final']['accuracy']:.2%} | {scores['final']['n']} |")
        else: lines.append(f"| {task} | {s['status']} | — | — | — | — |")
    lines+=["","Multiple-choice primary metric is answer-text mean token likelihood. HMMT and IFEval use bounded generation and conservative final-answer/official instruction checks. These subsets are not full leaderboard protocols.",
        "", "## Actual measured quantum validation"]
    if measured:
        for name,r in measured.items():
            lines.append(f"- {name}: {r['status']}, {r['resources']['circuits']:,} executed circuits, {r['resources']['shots']:,} requested simulator shots, scope in measured/{name}.json.")
    else: lines.append("No actual measured-circuit test on this trained checkpoint has been attached yet.")
    lines+=["","Scope-limited measured runs keep the other operators in expectation emulation. A subset vocabulary diagnostic cannot establish full-vocabulary perplexity. No physical QPU results unless explicitly documented.",
        "", "## License and attribution",
        "The full upstream weights retain their upstream license; see UPSTREAM_LICENSE and UPSTREAM_README.md. QCeNN modifications and source retain LICENSE, NOTICE.md and CITATION.cff. Respect both licenses. This is a research release, not an unrestricted commercial license.",
        "See release-manifest.json, training-report.json, evaluation-summary.json and offline-smoke.json for provenance and validation. No access tokens are stored."]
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
    bank,cal,conf=checked_state(model,root/"training"/"final",args.device)
    if tr["candidate_sha256"]!=conf["candidate_sha256"] or ev["candidate_sha256"]!=conf["candidate_sha256"]:
        raise RuntimeError("Training/evaluation checkpoint mismatch")
    # Keep any earlier exports immutable. Explicitly delete or rename a failed
    # export locally before retrying; never overwrite another published model.
    bundle=fresh(root/"standalone")
    measured={}
    for path in root.glob("*/report.json"):
        if path.parent.name in ("training","evaluation"): continue
        r=read(path)
        if r.get("candidate_sha256")==conf["candidate_sha256"] and r.get("status")=="COMPLETE" and "resources" in r:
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
    shutil.copyfile(ROOT/"scripts"/"inference_qwen35_final.py",bundle/"inference.py")
    (bundle/"scripts").mkdir()
    shutil.copyfile(ROOT/"scripts"/"run_qwen35_final.py",bundle/"scripts"/"run_qwen35_final.py")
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
        z=forward(model,ids,bank,cal,FAMILIES,conf["training_shots"],0.,args.seed,1)[-1].cpu()
    save_file({"input_ids":ids.cpu().contiguous(),"logits":z.contiguous()},str(bundle/"smoke-reference.safetensors"))
    dump(bundle/"smoke-reference.json",{"dtype":str(next(model.parameters()).dtype),"device":args.device})
    manifest={"format":1,"base_model":MODEL,"base_revision":REFERENCE_REV,"candidate_sha256":conf["candidate_sha256"],
        "standalone":True,"inference_backend":"classical_expectation_emulator","physical_qpu":False,
        "training_status":tr["status"],"evaluation_status":ev["status"],"measured_reports":list(measured),
        "files":{}}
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
    if not m.get("measured_reports") and not args.allow_unmeasured_release:
        raise RuntimeError("No completed measured report on final checkpoint; measure first or explicitly allow an unmeasured release")
    if m["evaluation_status"]!="COMPLETE" and not args.allow_partial_evaluation:
        raise RuntimeError("Partial evaluation; inspect failures and explicitly allow partial release if appropriate")
    api=HfApi()
    repo=args.hf_repo or api.whoami()["name"]+"/QCeNN-24-QSV-X-Qwen3.5-0.8B-"+m["candidate_sha256"][:12]
    api.create_repo(repo,repo_type="model",private=not args.public,exist_ok=True)
    info=api.model_info(repo)
    if not args.public and not info.private: raise RuntimeError("Existing repository public; explicit --public required")
    if args.public and info.private: raise RuntimeError("Existing repository is private; change visibility explicitly in HF settings or choose a new repo ID")
    names={x.rfilename for x in info.siblings}
    if "release-manifest.json" in names:
        old=read(Path(hf_hub_download(repo,"release-manifest.json",repo_type="model")))
        if old["candidate_sha256"]!=m["candidate_sha256"]: raise RuntimeError("Refusing to overwrite different checkpoint")
    elif names- {".gitattributes","README.md"}:
        raise RuntimeError("Refusing to overwrite unrelated repository")
    try:
        result=api.upload_folder(repo_id=repo,repo_type="model",folder_path=str(bundle),
            ignore_patterns=["**/__pycache__/**","**/*.pyc"],commit_message="Publish standalone QCeNN-Qwen model and evaluation")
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
