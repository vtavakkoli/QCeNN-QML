#!/usr/bin/env python3
"""Build a standalone Hugging Face model folder from the completed LRZ run."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("typed-decisions", "ag-news", "emotion", "banking77")
SOURCES = (
    "LICENSE", "NOTICE.md", "CITATION.cff",
    "experiments/launch_laya_quantum_core.py", "experiments/launch_qcenn_laya_v060.py",
    *(f"src/qcenn_qml/{name}.py" for name in (
        "__init__", "laya_quantum_core", "laya_v060", "laya_encoding", "laya_cases", "laya_pilot_data")),
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def export(run, output):
    report = read(run / "report.json")
    if report["status"] != "COMPLETE_DIAGNOSTIC" or set(report["tasks"]) != set(TASKS):
        raise ValueError("Expected a complete four-task quantum-core run")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table = ["| Task | Cases | Decisions | Quantum | Laya | Classical |",
             "|---|---:|---:|---:|---:|---:|"]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for task in TASKS:
            source = run / task
            task_report = read(source / "report.json")
            if task_report != report["tasks"][task] or task_report["status"] != "COMPLETE_DIAGNOSTIC":
                raise ValueError(f"{task}: inconsistent or incomplete report")
            dest = stage / task
            dest.mkdir()
            for filename, key in (("model.pt", "checkpoint_sha256"),
                                  ("predictions.json", "predictions_sha256")):
                shutil.copyfile(source / filename, dest / filename)
                if digest(dest / filename) != task_report[key]:
                    raise ValueError(f"{task}: checksum mismatch for {filename}")
            shutil.copyfile(source / "report.json", dest / "report.json")
            accuracy = [task_report.get(key) for key in ("accuracy", "teacher_accuracy", "classical_accuracy")]
            scores = " | ".join("—" if value is None else f"{value:.1%}" for value in accuracy)
            table.append(f"| {task} | {task_report['cases']} | {task_report['decisions']} | {scores} |")
        for filename in SOURCES:
            dest = stage / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / filename, dest)
        shutil.copyfile(run / "report.json", stage / "report.json")
        requirements = ("numpy", "torch", "qiskit", "qiskit-aer", "threadpoolctl")
        (stage / "requirements.txt").write_text("".join(
            f"{name}=={version(name).split('+', 1)[0]}\n" for name in requirements))
        card = (ROOT / "docs/laya_quantum_core_model_card.md").read_text()
        card = card.replace("](../LICENSE)", "](LICENSE)").replace("](../CITATION.cff)", "](CITATION.cff)")
        (stage / "README.md").write_text(card.replace("<!-- RESULTS -->", "\n".join(table)))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
    print(args.output.resolve())
