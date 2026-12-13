#!/usr/bin/env python3
"""Package a frozen V6.5 development candidate and its recorded results."""
import argparse
from importlib.metadata import version
from pathlib import Path
import shutil
import tempfile

from export_laya_quantum_core import ROOT, digest, read

UPSTREAM = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TASKS = ("mmlu-pro", "piqa", "mmmlu-de", "mmlu-redux-ok", "ceval", "supergpqa", "mmlu-prox-de")


def checked_files(root, files):
    for name, checksum in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != checksum:
            raise ValueError(f"Standalone file failed verification: {name}")


def export(run, output):
    standalone = run / "standalone"
    manifest = read(standalone / "manifest.json")
    required = {"weights/quantum-only.pt", "cache.json", "selection.json",
                "tokenizer/tokenizer_config.json", "scripts/run_qcenn_v650.py",
                "src/qcenn_qml/quantum_decoder_v650.py"}
    if not required.issubset(manifest["files"]):
        raise ValueError("Incomplete standalone inference manifest")
    checked_files(standalone, manifest["files"])
    selection = read(run / "selection.json")
    frozen = read(standalone / "selection.json")
    if len(selection["stages"]) != 26 or selection["stages"][-1]["teacher_bridge"]:
        raise ValueError("Expected the independent stage-25 checkpoint")
    cp = standalone / "weights" / "quantum-only.pt"
    if frozen["name"] != "weights" or not (
            digest(cp) == selection["checkpoint_sha256"] == frozen["checkpoint_sha256"]):
        raise ValueError("Selected checkpoint and standalone bundle differ")
    meta = read(run / "cache.json")
    if not (meta["cache_sha256"] == selection["cache_sha256"] == frozen["cache_sha256"]):
        raise ValueError("Training cache provenance mismatch")
    if (meta["model"], meta["revision"]) != (UPSTREAM, REVISION):
        raise ValueError("Unexpected upstream tokenizer provenance")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for name in manifest["files"]:
            src, dst = standalone/name, bundle/name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        checked_files(bundle, manifest["files"])
        shutil.copyfile(standalone/"manifest.json", bundle/"manifest.json")
        for name in ("LICENSE", "NOTICE.md", "CITATION.cff"):
            shutil.copyfile(ROOT/name, bundle/name)
        shutil.copyfile(ROOT/"docs/QCeNN_V650.md", bundle/"RUNBOOK.md")
        from huggingface_hub import hf_hub_download
        upstream_license = hf_hub_download(UPSTREAM, "LICENSE", revision=REVISION)
        shutil.copyfile(upstream_license, bundle/"tokenizer/LICENSE.upstream")

        results = bundle/"results"
        results.mkdir()
        selection_sha = digest(run/"selection.json")
        shutil.copyfile(run/"selection.json", results/"selection.json")
        for name in ("report.json", "pipeline-report.json", "circuit-report.json"):
            src = run/name
            if src.is_file():
                report = read(src)
                if report.get("selection_sha256", selection_sha) != selection_sha:
                    raise ValueError(f"Stale {name}")
                shutil.copyfile(src, results/name)
        # Verification may have been rerun after the original summary.
        recorded = read(results/"report.json") if (results/"report.json").is_file() else {}
        table = ["| Task | Status | N | Circuit student | Hybrid teacher |",
                 "|---|---|---:|---:|---:|"]
        def pct(value):
            return "—" if value is None else f"{value:.2%}"
        for task in TASKS:
            reports = {}
            for prefix in ("eval", "teacher"):
                path = run/f"{prefix}-{task}"/"report.json"
                if not path.is_file():
                    continue
                row = read(path)
                if prefix == "eval" and row["selection_sha256"] != selection_sha:
                    raise ValueError(f"Stale student report for {task}")
                if prefix == "teacher" and (
                        "eval" not in reports
                        or row["student_report_sha256"] != digest(run/f"eval-{task}"/"report.json")
                        or row["teacher_checkpoint_sha256"] != meta["teacher_sha256"]):
                    raise ValueError(f"Unpaired teacher report for {task}")
                reports[prefix] = row
                shutil.copyfile(path, results/f"{prefix}-{task}.json")
            student, teacher = reports.get("eval", {}), reports.get("teacher", {})
            if student or task in recorded.get("tasks", {}):
                status = student.get("status", recorded.get("tasks", {}).get(task, {}).get("status", "MISSING"))
                table.append(f"| {task} | {status} | {student.get('n', '—')} | "
                             f"{pct(student.get('accuracy'))} | {pct(teacher.get('teacher_accuracy'))} |")
        qpy, circuit_file = run/"quantum-next-token.qpy", results/"circuit-report.json"
        if qpy.is_file() and circuit_file.is_file():
            if digest(qpy) != read(circuit_file)["qpy_sha256"]:
                raise ValueError("QPY circuit checksum mismatch")
            shutil.copyfile(qpy, results/qpy.name)
        card = (ROOT/"docs/qcenn_v650_model_card.md").read_text()
        card = card.replace("](../LICENSE)", "](LICENSE)").replace("](../CITATION.cff)", "](CITATION.cff)")
        card = card.replace("<!-- RESULTS -->", "\n".join(table))
        card = card.replace("<!-- STATUS -->", recorded.get("status", "NO_FINAL_REPORT"))
        (bundle/"README.md").write_text(card)
        (bundle/"requirements.txt").write_text("".join(
            f"{name}=={version(name).split('+', 1)[0]}\n"
            for name in ("numpy", "torch", "transformers", "qiskit", "qiskit-aer")))
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
    print(args.output.resolve())
