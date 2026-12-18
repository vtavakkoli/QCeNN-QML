"""Offline contracts for the released decision and text benchmarks."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
TYPED = ROOT / "laya-v090"
UPLOAD = ROOT / "qcenn_laya_hf_update" / "upload_hf.py"


def records(model_id):
    ledger = json.loads((ROOT / "results/summaries/experiments.json").read_bytes())
    return [r for r in ledger["experiments"] if r["model_id"] == model_id]


def test_typed_replay_summaries(tmp_path):
    subprocess.run([sys.executable, "dashboard.py", "verified", str(tmp_path / "report")],
                   cwd=TYPED, check=True)
    metrics = tmp_path / "report" / "metrics.csv"
    assert metrics.read_bytes() == (TYPED / "reference/metrics.csv").read_bytes()
    with metrics.open(newline="") as stream:
        measured = {r["Model"]: r for r in csv.DictReader(stream)}
    data = records("laya-typed-v0.9.0")
    assert {r["logical_qubits"] for r in data} == {6, 7, 8}
    for r in data:
        row = measured[r["member"]]
        path = TYPED / "verified" / f"w{r['logical_qubits']}" / "models/soft.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["checkpoint_sha256"]
        assert int(row["Correct"]) == r["metrics"]["correct"]
        assert float(row["Accuracy"]) == r["metrics"]["accuracy"]
        assert float(row["Mean CX"]) == r["metrics"]["mean_cx"]


def test_text_evidence():
    data = records("laya-text")
    assert len(data) == 8
    for r in data:
        m = r["metrics"]
        assert m["n"] == 400 and m["correct"] / m["n"] == m["accuracy"]
        source = ROOT / r["source"]
        if r["logical_qubits"] == 7:
            summary = json.loads(source.read_bytes())
            assert m["correct"] == summary[r["splits"]]["correct"]
            assert r["cnot_count"] == summary["resources"]["ops"]["cx"]
        else:
            assert r["classification"] == "historical"
            lines = source.read_text(encoding="utf-8").splitlines()
            row = next(line for line in lines if line.startswith(f"| {r['dataset']} | ") and "/400" in line)
            column = 3 if r["splits"] == "original" else 6
            assert row.split("|")[column].strip() == f"{m['accuracy']:.2%} ({m['correct']}/400)"


@pytest.mark.parametrize("width", [7, 8])
def test_text_latest_upload_is_width_specific_and_dry(tmp_path, width):
    for w in (7, 8):
        folder = tmp_path / "results" / f"text{w}-run"
        folder.mkdir(parents=True)
        (folder / "unrelated.npz").write_bytes(b"excluded")
        (folder / "unrelated-summary.json").write_text("{}")
        for key in ("ag", "bank-hash"):
            np.savez(folder / f"{key}.npz", qubits=w, amplitude_dimension=2**w)
            (folder / f"{key}-summary.json").write_text(json.dumps({"qubits": w}))
    (tmp_path / "results" / f"text{width}-incomplete").mkdir()
    result = subprocess.run(
        [sys.executable, str(UPLOAD), "--run-dir", "latest", "--qubits", str(width)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert f"text-experiments/{width}q/text{width}-run/" in result.stdout
    assert "DRY RUN ONLY" in result.stdout
    assert "unrelated" not in result.stdout
