#!/usr/bin/env python3
"""Validate and publish QCeNN-Laya text-classification checkpoints to Hugging Face.

Run from the QCeNN-QML checkout with your Python environment. Dry-run is the
default; pass --push to upload. Use --run-dir latest to select the newest
complete directory for the requested width when the shell variable OUT is unavailable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_REPO = "vtava/QCeNN-Laya"
DATASET_INFO = {
    "ag": {
        "repo_id": "fancyzhx/ag_news",
        "revision": "eb185aade064a813bc0b7f42de02595523103ca4",
    },
    "bank": {
        "repo_id": "PolyAI/banking77",
        "revision": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_names(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    return {p.name for p in directory.iterdir() if p.is_file() and not p.is_symlink()}


def matching_key(directory: Path, task: str) -> str | None:
    names = artifact_names(directory)
    matches = [
        key for key in (task, f"{task}-hash")
        if f"{key}.npz" in names and f"{key}-summary.json" in names
    ]
    return matches[0] if len(matches) == 1 else None


def is_complete(directory: Path, tasks: list[str]) -> bool:
    return directory.is_dir() and all(matching_key(directory, task) for task in tasks)


def resolve_run_dir(value: str, tasks: list[str], qubits: int = 8) -> Path:
    if value == "latest":
        results = Path("results")
        candidates = [
            p for p in results.glob(f"text{qubits}-*")
            if is_complete(p, tasks)
        ] if results.is_dir() else []
        if not candidates:
            raise SystemExit(
                f"No complete results/text{qubits}-* directory was found. "
                f"List your runs with: ls -ltd results/text{qubits}-*"
            )
        chosen = max(candidates, key=lambda p: p.stat().st_mtime)
        print(f"Auto-selected latest complete run: {chosen}")
        return chosen.resolve()

    directory = Path(value).expanduser().resolve()
    if is_complete(directory, tasks):
        return directory

    # If a parent folder was supplied accidentally, locate a unique complete
    # run one level below it (or below its results/ folder).
    search_roots = [directory]
    if (directory / "results").is_dir():
        search_roots.insert(0, directory / "results")
    candidates: list[Path] = []
    for root in search_roots:
        if root.is_dir():
            candidates.extend(
                p for p in root.iterdir()
                if p.is_dir() and is_complete(p, tasks)
            )
    # De-duplicate while preserving order.
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) == 1:
        print(f"Resolved run directory to: {candidates[0]}")
        return candidates[0].resolve()
    if len(candidates) > 1:
        options = "\n".join(f"  {p}" for p in sorted(candidates))
        raise SystemExit(
            "More than one complete run directory was found. Pass the exact "
            "one with --run-dir:\n" + options
        )

    visible = sorted(
        name for name in artifact_names(directory)
        if name.endswith(".npz") or name.endswith("-summary.json")
    )
    raise SystemExit(
        f"No complete AG News/Banking77 checkpoint-summary pair was found in: {directory}\n"
        f"Top-level model/summary files found: {visible or 'none'}\n"
        "The run directory must contain ag.npz + ag-summary.json (or the "
        "matching ag-hash pair) and bank-hash.npz + bank-hash-summary.json "
        "(or the matching bank pair). If OUT is no longer set in this shell, "
        "try --run-dir latest, or set OUT to the exact results directory."
    )


def selected_artifacts(run_dir: Path, tasks: list[str]) -> list[Path]:
    """Stage only the selected experiment files, even in a mixed output folder."""
    names = {"results.csv", "platform.json"}
    for task in tasks:
        key = matching_key(run_dir, task)
        if key is None:
            raise SystemExit(f"Expected one checkpoint and summary pair for {task}.")
        names.add(f"{task}-source.json")
        if key == task:
            names.add(f"{task}-encoder.npz")
        names.update(key + suffix for suffix in (
            ".npz", "-summary.json", "-original.json", "-fresh.json"
        ))
    return [run_dir / name for name in sorted(names & artifact_names(run_dir))]


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"Expected a JSON object in {path}")
    return value


def validate_run(run_dir: Path, tasks: list[str], artifacts: list[Path], qubits: int) -> dict[str, Any]:
    names = {path.name for path in artifacts}
    summaries: dict[str, Any] = {}
    for task in tasks:
        keys = [
            key for key in (task, f"{task}-hash")
            if f"{key}.npz" in names and f"{key}-summary.json" in names
        ]
        if len(keys) != 1:
            raise SystemExit(
                f"Expected exactly one {task} checkpoint/summary pair in {run_dir}; "
                f"found {keys or 'none'}. Check --run-dir or use --run-dir latest."
            )

        key = keys[0]
        summary = read_json(run_dir / f"{key}-summary.json")
        if summary.get("qubits") is not None and int(summary["qubits"]) != qubits:
            raise SystemExit(
                f"{key}-summary.json reports {summary['qubits']} qubits, "
                f"but --qubits {qubits} was supplied."
            )
        summaries[task] = {"artifact_key": key, **summary}

        checkpoint = run_dir / f"{key}.npz"
        with __import__("numpy").load(checkpoint, allow_pickle=False) as data:
            if "qubits" in data and int(data["qubits"]) != qubits:
                raise SystemExit(
                    f"{checkpoint.name} stores {int(data['qubits'])} qubits, "
                    f"but --qubits {qubits} was supplied."
                )
            if "amplitude_dimension" in data and int(data["amplitude_dimension"]) != 2 ** qubits:
                raise SystemExit(f"{checkpoint.name} has an unexpected amplitude dimension.")

        original = summary.get("original") or {}
        reported_bytes = original.get("checkpoint_bytes")
        if reported_bytes is not None and int(reported_bytes) != checkpoint.stat().st_size:
            raise SystemExit(
                f"{checkpoint.name} is {checkpoint.stat().st_size} bytes, "
                f"but its summary reports {reported_bytes}."
            )

        encoder_bytes = int(summary.get("encoder_bytes", 0) or 0)
        if encoder_bytes > 0:
            encoder = run_dir / f"{task}-encoder.npz"
            if encoder.name not in names:
                raise SystemExit(
                    f"{key}-summary.json requires {task}-encoder.npz "
                    f"(encoder_bytes={encoder_bytes}), but it is missing."
                )
            if encoder.stat().st_size != encoder_bytes:
                raise SystemExit(
                    f"{encoder.name} is {encoder.stat().st_size} bytes, "
                    f"but its summary reports {encoder_bytes}."
                )

        for split in ("original", "fresh"):
            record = f"{key}-{split}.json"
            if record not in names:
                print(f"WARNING: {record} is missing; the per-example audit will be incomplete.")

    if not any(path.suffix.lower() == ".npz" for path in artifacts):
        raise SystemExit("No .npz checkpoints or encoders were found.")
    return summaries


def detect_git_commit(start: Path) -> str | None:
    for directory in (start, *start.parents):
        if (directory / ".git").exists():
            try:
                return subprocess.check_output(
                    ["git", "-C", str(directory), "rev-parse", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                return None
    return None


def safe_run_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-_")
    if not cleaned:
        raise SystemExit("The run ID must contain letters or digits.")
    return cleaned[:100]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", help="Run directory, or 'latest' to select the newest complete run for the requested width.")
    parser.add_argument("--card-only", action="store_true", help="Update the public README, Router package, examples and inference dependencies without uploading experiment artifacts.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--readme", type=Path, default=Path(__file__).with_name("README.md"))
    parser.add_argument("--qubits", type=int, choices=(7, 8), default=8)
    parser.add_argument("--run-id", help="Remote run folder name; defaults to the local output directory name.")
    parser.add_argument("--remote-root", default="text-experiments")
    parser.add_argument("--tasks", nargs="+", choices=sorted(DATASET_INFO), default=["ag", "bank"])
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--split-seed", type=int, default=411)
    parser.add_argument("--fresh-seed", type=int, default=921)
    parser.add_argument("--source-commit", help="Exact source commit; auto-detected from the QCeNN-QML checkout when possible.")
    parser.add_argument("--expected-user", default="vtava")
    parser.add_argument("--overwrite-run", action="store_true")
    parser.add_argument("--push", action="store_true", help="Upload to Hugging Face. Without this flag only validate and stage.")
    args = parser.parse_args()

    readme = args.readme.expanduser().resolve()
    if not readme.is_file():
        raise SystemExit(f"Model card README not found: {readme}")
    public_tools = Path(__file__).resolve().parent
    for public_name in ("predict_text.py", "requirements.txt", "pyproject.toml"):
        if not (public_tools / public_name).is_file():
            raise SystemExit(f"Required public inference file not found: {public_tools / public_name}")
    if not (public_tools / "qcenn_laya" / "router.py").is_file():
        raise SystemExit("The qcenn_laya Router package is missing.")
    if not (public_tools / "examples" / "router_quickstart.py").is_file():
        raise SystemExit("The public Router quick-start example is missing.")

    run_dir = None
    artifacts: list[Path] = []
    summaries: dict[str, Any] = {}
    manifest = None
    remote_dir = None
    source_commit = None
    if not args.card_only:
        if not args.run_dir:
            parser.error("--run-dir is required unless --card-only is specified.")
        if args.shots < 1:
            raise SystemExit("--shots must be positive.")
        run_dir = resolve_run_dir(args.run_dir, args.tasks, args.qubits)
        artifacts = selected_artifacts(run_dir, args.tasks)
        summaries = validate_run(run_dir, args.tasks, artifacts, args.qubits)
        run_id = safe_run_id(args.run_id or run_dir.name)
        remote_root = args.remote_root.strip("/")
        if remote_root != "text-experiments":
            raise SystemExit(
                "The public Router resolves current.json under text-experiments/. "
                "Keep the default --remote-root text-experiments."
            )
        remote_dir = f"{remote_root}/{args.qubits}q/{run_id}"
        source_commit = args.source_commit or detect_git_commit(run_dir)
        manifest = {
            "model": "QCeNN-Laya",
            "repo_id": args.repo_id,
            "experiment": "task-specific text classification",
            "qubits": args.qubits,
            "amplitude_dimension": 2 ** args.qubits,
            "run_id": run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": source_commit,
            "shots_per_example": args.shots,
            "split_seed": args.split_seed,
            "fresh_sample_seed": args.fresh_seed,
            "datasets": {task: DATASET_INFO[task] for task in args.tasks},
            "summaries": summaries,
            "artifacts": [
                {"file": p.name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
                for p in artifacts
            ],
        }
        current_pointer = {
            "model": "QCeNN-Laya",
            "repo_id": args.repo_id,
            "qubits": args.qubits,
            "run_id": run_id,
            "run_dir": remote_dir,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": source_commit,
            "tasks": args.tasks,
            "manifest": f"{remote_dir}/manifest.json",
        }

    print(f"Repository   : {args.repo_id}")
    if args.card_only:
        print("Mode         : model-card and public inference files only")
    else:
        print(f"Run directory: {run_dir}")
        print(f"Destination  : {remote_dir}/")
        print(f"Source commit: {source_commit or 'not detected; use --source-commit'}")
    print("Files to publish:")
    print("  README.md")
    print("  predict_text.py")
    print("  requirements.txt")
    print("  pyproject.toml")
    print("  qcenn_laya/*.py")
    print("  examples/router_quickstart.py")
    for path in artifacts:
        print(f"  {path.name:32s} {path.stat().st_size:>12,d} bytes")
    if manifest is not None:
        print("  manifest.json (generated by this script)")

    with tempfile.TemporaryDirectory(prefix="qcenn-laya-hf-") as temp_dir:
        staging = Path(temp_dir)
        shutil.copy2(readme, staging / "README.md")
        for public_name in ("predict_text.py", "requirements.txt", "pyproject.toml"):
            shutil.copy2(public_tools / public_name, staging / public_name)
        for folder in ("qcenn_laya", "examples"):
            (staging / folder).mkdir()
            for source in sorted((public_tools / folder).glob("*.py")):
                if source.is_file() and not source.is_symlink():
                    shutil.copy2(source, staging / folder / source.name)
        if not args.card_only:
            remote_run_dir = staging / remote_dir
            remote_run_dir.mkdir(parents=True, exist_ok=True)
            for path in artifacts:
                shutil.copy2(path, remote_run_dir / path.name)
            (remote_run_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            pointer_path = (
                staging / args.remote_root.strip("/") / f"{args.qubits}q" / "current.json"
            )
            pointer_path.parent.mkdir(parents=True, exist_ok=True)
            pointer_path.write_text(
                json.dumps(current_pointer, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if not args.push:
            print("\nDRY RUN ONLY. No Hugging Face files were changed.")
            print("Review the validation output, then repeat with --push.")
            return 0

        if os.environ.get("HF_HUB_OFFLINE", "").strip() == "1":
            raise SystemExit("HF_HUB_OFFLINE=1 is set. Run: unset HF_HUB_OFFLINE")
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise SystemExit("Install dependencies with python -m pip install -U huggingface_hub hf_xet") from exc

        # Prefer an explicit environment token; otherwise HfApi() uses the
        # token saved by the Hugging Face CLI login in the user's HF_HOME.
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        api = HfApi(token=token) if token else HfApi()
        try:
            identity = api.whoami()
        except Exception as exc:
            raise SystemExit(
                "No usable Hugging Face login was found. Run "
                "hf auth login with the same HF_HOME, "
                "then retry. Alternatively set HF_TOKEN."
            ) from exc

        login = identity.get("name") or identity.get("fullname")
        print(f"Hugging Face account: {login}")
        if args.expected_user and login != args.expected_user:
            raise SystemExit(
                f"Logged-in account is {login!r}, not expected account {args.expected_user!r}. "
                "Log in as the repository owner or override --expected-user deliberately."
            )

        info = api.repo_info(repo_id=args.repo_id, repo_type="model", revision=args.revision)
        existing = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model", revision=args.revision))
        if not args.card_only:
            prefix = remote_dir.rstrip("/") + "/"
            collisions = sorted(name for name in existing if name.startswith(prefix))
            if collisions and not args.overwrite_run:
                raise SystemExit(
                    f"Remote folder {remote_dir}/ already exists. Choose a new --run-id "
                    "or pass --overwrite-run deliberately."
                )

        commit_message = (
            "Update QCeNN-Laya public model card and inference tools"
            if args.card_only
            else f"Add QCeNN-Laya {args.qubits}-qubit text experiment {run_id}"
        )
        commit_description = (
            "Publish the platform-neutral model card, Router API and standalone inference files."
            if args.card_only
            else "Publish a versioned text-classification experiment and update its current-run pointer. Existing releases are retained."
        )
        commit = api.upload_folder(
            folder_path=str(staging),
            repo_id=args.repo_id,
            repo_type="model",
            revision=args.revision,
            token=token,
            commit_message=commit_message,
            commit_description=commit_description,
            parent_commit=getattr(info, "sha", None),
            delete_patterns=["**/LRZ.md", "**/lrz.sh"],
        )
        published = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model", revision=getattr(commit, "oid", args.revision)))
        expected = {p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()}
        missing = expected - published
        if missing:
            raise SystemExit(f"Upload committed but files are missing: {sorted(missing)}")
        stale = sorted(
            name for name in published
            if name.lower() in {"lrz.md", "lrz.sh"} or name.lower().endswith(("/lrz.md", "/lrz.sh"))
        )
        if stale:
            raise SystemExit(f"Cluster-specific files remain on the Hub: {stale}")
        print("\nUpload completed.")
        print(f"Commit: {getattr(commit, 'oid', 'unknown')}")
        print(f"URL   : {getattr(commit, 'commit_url', 'https://huggingface.co/' + args.repo_id)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted.")
