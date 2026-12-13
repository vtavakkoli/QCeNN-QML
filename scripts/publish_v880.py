"""Export a checked local V8.8 run. Only the publish action accesses the Hub."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from run_qcenn_v880 import FILES, VERSION, audit, load, resolve_qwen
from v880_qwen import MODEL, REVISION, TASKS

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "LICENSE": "LICENSE",
    "NOTICE.md": "NOTICE.md",
    "CITATION.cff": "CITATION.cff",
    "v880_qwen.py": "scripts/v880_qwen.py",
    "run.py": "scripts/standalone_v880.py",
    "quantum_diffusion_v870.py": "src/qcenn_qml/quantum_diffusion_v870.py",
    "quantum_diffusion_v880.py": "src/qcenn_qml/quantum_diffusion_v880.py",
}
EXPORT = set(SOURCES) | {"qwen/" + name for name in FILES} | {
    "quantum.safetensors", "tokenizer.json", "qcenn.json", "scores.json",
    "requirements.txt", "README.md",
}
CARD = """---
license: other
license_name: qcenn-qml-noncommercial
license_link: LICENSE
base_model: Qwen/Qwen3.5-0.8B
---
# QCeNN V8.8

QCeNN-QML — Vahid Tavakkoli (2026)
https://github.com/vtavakkoli/QCeNN-QML

Standalone export with safetensors and a local runner. Qwen3.5-0.8B proposes text.
A simulated 32-qubit diffusion scorer reranks candidates. See scores.json for the
two FastEval-50 results. These scores alone cannot establish quantum advantage.

After downloading, run `python -m pip install -r requirements.txt` and
`python run.py "Why is the sky blue?"`. For 256-shot simulation also install
`qiskit` and `qiskit-aer` and add `--aer` to the prompt command.

QCeNN requires noncommercial use, attribution and research citation under LICENSE.
Commercial use requires a separate paid written license. See NOTICE.md and CITATION.cff.
Qwen (Copyright 2026 Alibaba Cloud) and the reserialized SmolLM2 Instruct tokenizer
retain Apache 2.0 terms. See Qwen-LICENSE.txt.
"""


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scores(run, checkpoint):
    result = {}
    for folder, mode in (("fast50", "continuation"), ("fast50-letter", "letter")):
        path = run / folder
        audit(path)
        data = json.loads((path / "report.json").read_text())
        identity = data["identity"]
        if (identity["checkpoint_sha256"] != checkpoint or identity["scoring"] != mode
                or identity["reference"] != MODEL or identity["revision"] != REVISION
                or identity["version"] != VERSION or data["limit"] != 50
                or set(data["requested"]) != set(TASKS) or data["overall"]["n"] != 350):
            raise ValueError(f"{folder} does not match the V8.8 checkpoint or FastEval-50 protocol")
        result[folder] = data["overall"]
    return result


def check(run, expected=None):
    from safetensors.torch import save_file

    cfg = json.loads((run / "config.json").read_text())
    if (cfg["version"], cfg["reference"], cfg["revision"]) != (VERSION, MODEL, REVISION):
        raise ValueError("Wrong V8.8 setup")
    quantum = Path(cfg["v870"])
    net, _, meta = load(quantum)
    checkpoint = meta["checkpoint_sha256"]
    if (net.mode != "quantum" or checkpoint != cfg["checkpoint_sha256"]
            or (expected is not None and checkpoint != expected)):
        raise ValueError("Unexpected checkpoint")
    totals = scores(run, checkpoint)
    base = resolve_qwen(SimpleNamespace(qwen_dir=Path(cfg["qwen_dir"])))
    with tempfile.TemporaryDirectory(dir=run.parent) as temp:
        dest = Path(temp) / "bundle"
        (dest / "qwen").mkdir(parents=True)
        for name in FILES:
            shutil.copyfile(base / name, dest / "qwen" / name)
        for name, source in SOURCES.items():
            shutil.copyfile(ROOT / source, dest / name)
        save_file(net.state_dict(), str(dest / "quantum.safetensors"))
        shutil.copyfile(quantum / "tokenizer.json", dest / "tokenizer.json")
        config = dict(tokens=meta["tokens"], block=meta["block"], sha256=checkpoint,
                      version=VERSION, reference=MODEL, revision=REVISION)
        (dest / "qcenn.json").write_text(json.dumps(config))
        (dest / "scores.json").write_text(json.dumps(totals, indent=2, allow_nan=False))
        (dest / "requirements.txt").write_text(
            "torch>=2.6,<3\ntransformers==5.25.1\ntokenizers\nsafetensors\n")
        (dest / "README.md").write_text(CARD, encoding="utf-8")
        hashes = {name: digest(dest / name) for name in sorted(EXPORT)}
        (dest / "sha256.json").write_text(json.dumps(hashes, indent=2))
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        subprocess.run([sys.executable, "-B", "run.py", "Why is the sky blue?"],
                       cwd=dest, env=env, check=True)
        (dest / ".passed").write_text(digest(dest / "sha256.json"))
        bundle = run.parent / ("hf-v880-" + Path(temp).name)
        dest.rename(bundle)
    print("LOCAL_TEST_PASSED", bundle, "checkpoint", checkpoint)
    print("To publish publicly, run bash scripts/v880.sh publish", shlex.quote(str(bundle)))
    return bundle


def verify_bundle(bundle):
    manifest = bundle / "sha256.json"
    if manifest.is_symlink() or digest(manifest) != (bundle / ".passed").read_text():
        raise ValueError("Missing or changed test receipt")
    files = json.loads(manifest.read_text())
    if set(files) != EXPORT:
        raise ValueError("Unexpected file list")
    for name, expected in files.items():
        path = bundle / name
        if path.is_symlink() or path.parent.is_symlink() or digest(path) != expected:
            raise ValueError(f"Changed file: {name}")


def publish(bundle):
    from huggingface_hub import HfApi, hf_hub_download

    verify_bundle(bundle)
    api = HfApi()
    repo = api.whoami()["name"] + "/QCeNN-V8.8"
    print("Public destination", repo, flush=True)
    license_file = hf_hub_download(MODEL, "LICENSE", token=False, revision=REVISION)
    target = bundle / "Qwen-LICENSE.txt"
    if target.is_symlink():
        raise ValueError("Unexpected license symlink")
    shutil.copyfile(license_file, target)
    names = sorted(EXPORT | {"sha256.json", "Qwen-LICENSE.txt"})
    api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=True)
    info = api.model_info(repo)
    if (info.private or info.gated or info.siblings is None
            or any(f.rfilename != ".gitattributes" for f in info.siblings)):
        raise ValueError("The target must be an empty public model repository")
    commit = api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(bundle),
                               parent_commit=info.sha, allow_patterns=names,
                               commit_message="Release V8.8 and FastEval-50 aggregate results")
    remote = api.model_info(repo, revision=commit.oid)
    missing = set(names) - {item.rfilename for item in remote.siblings}
    if missing:
        raise RuntimeError(f"Missing files after upload: {sorted(missing)}")
    print("PUBLISHED https://huggingface.co/" + repo)
    print("hf download", repo, "--revision", commit.oid, "--local-dir QCeNN-V8.8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    local = actions.add_parser("check", help="Audit reports and test a standalone bundle offline")
    local.add_argument("--run", type=Path, default=Path(os.getenv("V880_RUN", "results/v880-qwen")))
    local.add_argument("--expect-sha", help="Optional SHA-256 pin for the source checkpoint")
    actions.add_parser("publish", help="Upload a checked bundle publicly").add_argument(
        "bundle", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "check":
            check(args.run.resolve(), args.expect_sha)
        else:
            publish(args.bundle.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
