import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments import launch_qcenn_v650 as launcher


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "launch_qcenn_v650.py"
MONITOR = ROOT / "experiments" / "monitor_qcenn_v650.sh"


def launch(cwd, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
    )


def write_checkpoint(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


def test_preflight_finds_verified_checkpoint_when_shell_argument_is_empty(tmp_path):
    results = tmp_path / "results"
    write_checkpoint(results / launcher.REFERENCE_RUN, b"wrong bytes at the historical path")
    candidate = results / "copied-reference" / "training" / "trained.pt"
    digest = write_checkpoint(candidate, b"test checkpoint")
    root = results / "qcenn-v650-full"

    check = launch(tmp_path, "--root", root, "--preflight", "--teacher-checkpoint", "", "--teacher-sha", digest)

    assert check.returncode == 0, check.stderr
    assert json.loads(check.stdout) == {
        "status": "READY",
        "teacher_checkpoint": str(candidate),
        "teacher_sha256": digest,
        "prepared_from": None,
    }
    assert not root.exists()


def test_explicit_mismatched_checkpoint_fails_before_allocation_and_keeps_report(tmp_path):
    results = tmp_path / "results"
    valid_digest = write_checkpoint(results / launcher.REFERENCE_RUN, b"verified")
    wrong = tmp_path / "wrong.pt"
    write_checkpoint(wrong, b"unrelated")
    root = results / "failed"

    failed = launch(tmp_path, "--root", root, "--teacher-checkpoint", wrong, "--teacher-sha", valid_digest)

    assert failed.returncode != 0
    report_path = root / "pipeline-report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "FAILED"
    assert report["phase"] == "preflight"
    assert report["stages"] == {}
    assert "SHA-256 mismatch" in report["error"]
    assert str(wrong) in report["error"]
    retry = launch(tmp_path, "--root", root, "--teacher-sha", valid_digest)
    assert retry.returncode != 0
    assert json.loads(report_path.read_text()) == report


def test_allocation_failure_records_resolved_teacher(tmp_path):
    candidate = tmp_path / "results" / launcher.REFERENCE_RUN
    digest = write_checkpoint(candidate, b"test checkpoint")
    root = tmp_path / "results" / "allocation-failed"

    failed = launch(tmp_path, "--root", root, "--teacher-sha", digest, "--gpus", 2, "--cpus", 1)

    assert failed.returncode != 0
    report = json.loads((root / "pipeline-report.json").read_text())
    assert report["status"] == "FAILED"
    assert report["phase"] == "allocation"
    assert report["inputs"]["teacher_checkpoint"] == str(candidate)
    assert "one CPU per GPU" in report["error"]


def test_preflight_validates_prepared_cache_without_a_teacher_file(tmp_path):
    cache = tmp_path / "prepared"
    digest = write_checkpoint(cache / "cache.pt", b"test cache")
    (cache / "tokenizer").mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (cache / "tokenizer" / name).write_text("{}")
    (cache / "cache.json").write_text(json.dumps({
        "version": launcher.CACHE_VERSION,
        "model": launcher.MODEL,
        "revision": launcher.REVISION,
        "teacher_sha256": launcher.REFERENCE_SHA,
        "context": 16,
        "max_memory": 8,
        "cache_sha256": digest,
    }))
    argv = ("--preflight", "--prepared-from", cache)

    check = launch(tmp_path, *argv)
    assert check.returncode == 0, check.stderr
    assert json.loads(check.stdout)["teacher_checkpoint"] is None

    wrong_width = launch(tmp_path, *argv, "--qubits", 10)
    assert wrong_width.returncode != 0
    assert "memory width" in wrong_width.stderr

    (cache / "cache.pt").write_bytes(b"modified")
    corrupted = launch(tmp_path, *argv)
    assert corrupted.returncode != 0
    assert "cache SHA-256 mismatch" in corrupted.stderr


def test_incomplete_decoder_removal_is_rejected():
    stages = [
        {
            "stage": index,
            "replaced_decoder_layers": min(index, 24),
            "remaining_teacher_decoder_layers": max(0, 24 - index),
            "teacher_bridge": index < 25,
        }
        for index in range(26)
    ]
    report = {"status": "COMPLETE_CANDIDATE", "cache_sha256": "test-cache", "stages": stages}
    assert launcher.complete_conversion(report, "test-cache")
    stages[17]["replaced_decoder_layers"] = 16
    assert not launcher.complete_conversion(report, "test-cache")


def test_monitor_prints_launcher_log_before_pipeline_report_exists(tmp_path):
    log = tmp_path / "launcher.log"
    log.write_text("test launcher error\n")
    monitored = subprocess.run(
        ["bash", str(MONITOR), str(tmp_path / "missing-run"), str(log)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert monitored.returncode == 0, monitored.stderr
    assert "Waiting for pipeline report" in monitored.stdout
    assert "test launcher error" in monitored.stdout
    assert "jq: error" not in monitored.stderr
