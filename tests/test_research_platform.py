"""CPU contract checks, also collected by the existing unfiltered CI test step."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

import pytest

from qcenn_qml import cli
from qcenn_qml.evidence import inventory

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_evidence_and_links():
    subprocess.run([sys.executable, "tools/validate_research.py"], cwd=ROOT, check=True)


def test_discovery(capsys):
    assert cli.main(["list-models", "--family", "F"]) == 0
    listing = capsys.readouterr().out
    assert "qcenn-v8.9-quantum-first" in listing and "diffusion-channel" not in listing
    cli.main(["describe", "--model", "qcenn-v8.8"])
    assert json.loads(capsys.readouterr().out)["backbone"] == "Qwen3.5-0.8B"


@pytest.mark.parametrize("model,script", [
    ("qcenn-v8.6-sentences", "v860_sentence"), ("qcenn-v8.7", "v870"),
    ("qcenn-v8.8", "v880"), ("qcenn-v8.9-hybrid", "v890"),
    ("qcenn-v8.9-quantum-first", "v890_quantum"),
])
def test_legacy_dispatch(model, script, capsys):
    prompt = "a prompt $(ignored) & *"
    extra = ["--prompt", prompt, "--engine", "aer", "--shots", "256"]
    assert cli.main(["generate", "--model", model, "--dry-run", *extra]) == 0
    path = f"scripts/{script}.sh"
    assert shlex.split(capsys.readouterr().out) == ["bash", path, "generate", *extra]
    subprocess.run(["bash", "-n", path], cwd=ROOT, check=True)


@pytest.mark.parametrize("args", [
    ["generate", "--model", "unknown"], ["train", "--model", "qcenn-v8.8"],
    ["evaluate", "--model", "qcenn-v8.7", "--benchmark", "fast50"],
    ["verify", "--model", "diffusion-channel"], ["publish", "--model", "qcenn-v8.8"],
])
def test_reject_unsupported(args):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2


def test_fast50_and_export(capsys):
    cli.main(["evaluate", "--model", "qcenn-v8.8", "--benchmark", "fast50",
              "--dry-run", "--", "--scoring", "letter"])
    assert capsys.readouterr().out.strip() == "bash scripts/v880.sh fast50 --scoring letter"
    cli.main(["export", "--model", "qcenn-v8.8", "--dry-run"])
    assert capsys.readouterr().out.strip() == "bash scripts/v880.sh check"


def test_collect_no_paths_or_arbitrary_strings(tmp_path):
    root = tmp_path / "secret-account"
    root.mkdir()
    original = json.dumps({"seed": 42, "status": "QUALITY_FAILED", "prompt": "secret",
                           "checkpoint_sha256": "a"*64, "metrics": {"nll": 1.1, "secret": 99},
                           "engine": "secret", "accuracy": "secret"})
    (root / "report.json").write_text(original)
    (root / "summary.csv").write_text("nll,token\n2.5,secret\n")
    (root / "training.json").write_text("{")
    (root / "credential.log").write_text("secret")
    (root / "model.pt").write_bytes(b"secret")
    (root / "link-report.json").symlink_to(root / "report.json")
    (root / "cycle").symlink_to(root, target_is_directory=True)
    file = tmp_path / "audit.zip"
    args = ["collect-evidence", "--run-root", str(root), "--output", str(file)]
    assert cli.main(args) == 0
    with zipfile.ZipFile(file) as z:
        assert set(z.namelist()) == {"SHA256SUMS", "manifest.json"}
        body = z.read("manifest.json")
        assert hashlib.sha256(body).hexdigest() == z.read("SHA256SUMS").decode().split()[0]
        assert b"secret" not in body and str(root).encode() not in body
        entries = json.loads(body)["files"]
    assert len(entries) == 4
    assert {e["state"] for e in entries} == {"inventory-only", "summary", "unreadable-or-incomplete"}
    failed = next(e for e in entries if e.get("sha256") == hashlib.sha256(original.encode()).hexdigest())
    assert failed["rows"][0]["classification"] == "failed"
    assert failed["rows"][0]["metrics"]["metrics.nll"] == 1.1
    assert next(e for e in entries if e["kind"] == "csv")["rows"][0]["metrics"]["nll"] == 2.5
    with pytest.raises(FileExistsError):
        cli.main(args)
    with pytest.raises(SystemExit):
        cli.main(args[:-1]+[str(root / "audit.zip")])


def test_collect_oversize_and_nonfinite(tmp_path):
    with (tmp_path / "report.json").open("wb") as stream:
        stream.truncate(9 * 1024 * 1024)
    (tmp_path / "status.json").write_text('{"accuracy":NaN, "status":"RUNNING"}')
    a, b = inventory(tmp_path)["files"]
    assert a["state"] == "oversize" and "sha256" not in a
    assert b["rows"][0]["status"] == "RUNNING"
    assert not b["rows"][0]["metrics"]
