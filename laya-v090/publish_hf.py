"""Validate the release locally. Pass --publish to create the public vtava model repository."""

from pathlib import Path
import argparse
import hashlib
import shutil
import tempfile

base = Path(__file__).resolve().parent
repo = "vtava/QCeNN-Laya"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--publish", action="store_true")
args = parser.parse_args()
with tempfile.TemporaryDirectory() as tmp:
    stage = Path(tmp)
    for name in ("NOTICE.md", "CITATION.cff", "LICENSE"):
        shutil.copyfile(base.parent / name, stage / name)
    shutil.copyfile(base / "MODEL_CARD.md", stage / "README.md")
    dst = stage / "laya-v090"
    dst.mkdir()
    manifest = base / "SHA256SUMS"
    shutil.copyfile(manifest, dst / "SHA256SUMS")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        data = (base / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")
        (dst / name).parent.mkdir(exist_ok=True, parents=True)
        (dst / name).write_bytes(data)
    expected = {
        p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()
    }
    print(f"Validated {len(expected)} release files for {repo}")
    if args.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        if api.whoami()["name"] != "vtava":
            raise SystemExit("Sign in as vtava first.")
        api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=True)
        info = api.model_info(repo)
        if info.private or set(api.list_repo_files(repo)) - {".gitattributes"}:
            raise SystemExit(
                "Destination is private or contains files. Review it before publishing."
            )
        result = api.upload_folder(
            repo_id=repo,
            folder_path=stage,
            parent_commit=info.sha,
            commit_message="Publish QCeNN-Laya 0.9.0 with evaluation and replication data",
        )
        missing = expected - set(api.list_repo_files(repo, revision=result.oid))
        if missing:
            raise SystemExit(f"Missing files {sorted(missing)}")
        print(result.commit_url)
