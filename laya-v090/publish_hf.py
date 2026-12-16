"""Validate the archived QCeNN-Laya release and publish the current combined model card."""

from pathlib import Path
import argparse
import json
import os
import hashlib
import shutil
import tempfile

base = Path(__file__).resolve().parent
repo = "vtava/QCeNN-Laya"
model_card = base.parent / "qcenn_laya_hf_update" / "README.md"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--publish", action="store_true")
args = parser.parse_args()
if not model_card.is_file():
    raise SystemExit(f"Combined Hugging Face model card not found: {model_card}")

with tempfile.TemporaryDirectory() as tmp:
    stage = Path(tmp)
    for name in ("NOTICE.md", "CITATION.cff", "LICENSE"):
        shutil.copyfile(base.parent / name, stage / name)
    shutil.copyfile(model_card, stage / "README.md")
    public_tools = base.parent / "qcenn_laya_hf_update"
    for name in ("predict_text.py", "requirements.txt", "pyproject.toml"):
        source = public_tools / name
        if not source.is_file():
            raise SystemExit(f"Public inference file not found: {source}")
        shutil.copyfile(source, stage / name)
    package = public_tools / "qcenn_laya"
    if not (package / "router.py").is_file():
        raise SystemExit(f"Public Router package not found: {package}")
    shutil.copytree(package, stage / "qcenn_laya")
    examples = public_tools / "examples"
    if not (examples / "router_quickstart.py").is_file():
        raise SystemExit(f"Public Router example not found: {examples}")
    shutil.copytree(examples, stage / "examples")
    dst = stage / "laya-v090"
    dst.mkdir()
    manifest = base / "SHA256SUMS"
    shutil.copyfile(manifest, dst / "SHA256SUMS")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        source = (base / name).resolve()
        if not source.is_relative_to(base):
            raise ValueError(name)
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")
        (dst / name).parent.mkdir(exist_ok=True, parents=True)
        (dst / name).write_bytes(data)
    latest = stage / "latest"
    latest.mkdir()
    for name in ("evaluation.html", "metrics.csv"):
        shutil.copyfile(dst / "reference" / name, latest / name)
    revision = os.environ.get("GITHUB_SHA", "local")
    (latest / "release.json").write_text(
        json.dumps(
            {
                "source": "vtavakkoli/QCeNN-QML",
                "commit": revision,
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "results": "laya-v090/verified",
                "backend": "Qiskit Aer CPU",
            },
            indent=2,
        )
        + "\n"
    )
    expected = {
        p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()
    }
    print(f"Validated {len(expected)} release files for {repo}")
    print(f"Model card: {model_card}")
    if args.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        if api.whoami()["name"] != "vtava":
            raise SystemExit("Sign in as vtava first.")
        api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=True)
        info = api.model_info(repo)
        existing = set(api.list_repo_files(repo, revision=info.sha)) - {
            ".gitattributes"
        }
        if info.private or (existing and "laya-v090/SHA256SUMS" not in existing):
            raise SystemExit("Destination is private or unrelated. Aborting.")
        result = api.upload_folder(
            repo_id=repo,
            folder_path=stage,
            parent_commit=info.sha,
            commit_message=f"Sync QCeNN-Laya and evaluation from {revision[:12]}",
            delete_patterns=["**/LRZ.md", "**/lrz.sh"],
        )
        published_files = set(api.list_repo_files(repo, revision=result.oid))
        missing = expected - published_files
        if missing:
            raise SystemExit(f"Missing files {sorted(missing)}")
        stale_cluster_files = sorted(
            name for name in published_files
            if name.lower().endswith(("/lrz.md", "/lrz.sh"))
        )
        if stale_cluster_files:
            raise SystemExit(f"Cluster-specific files remain on the Hub: {stale_cluster_files}")
        for name in (
            "latest/release.json",
            "latest/metrics.csv",
            "latest/evaluation.html",
            "laya-v090/SHA256SUMS",
            "README.md",
            "predict_text.py",
            "requirements.txt",
            "pyproject.toml",
            "qcenn_laya/router.py",
            "qcenn_laya/__init__.py",
            "examples/router_quickstart.py",
        ):
            remote = Path(
                api.hf_hub_download(repo_id=repo, filename=name, revision=result.oid)
            )
            if remote.read_bytes() != (stage / name).read_bytes():
                raise SystemExit(f"Content mismatch for {name}")
        print(result.commit_url)
