"""Orchestration tests. No CUDA, data downloads, model or scientific measurements."""

import hashlib
import importlib.util
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / "qd-tests"
spec = importlib.util.spec_from_file_location("qd_parallel", HERE / "parallel.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def fitted(d, teacher, cache="data"):
    arm, seed = d.name.split("-")
    d.mkdir(exist_ok=True, parents=True)
    (d / "candidate.pt").write_bytes(b"test fixture")
    r = {
        "status": "COMPLETE_CANDIDATE",
        "history": [{"step": 8192}],
        "steps_completed": 8192,
        "args": {
            "seed": int(seed),
            "passes": 2,
            "prior_alpha": 0.1,
            "steps": 8192,
            "eval_interval": 512,
            "validation_targets": 1024,
            "lr": 0.003,
            "chunk": 16,
            "rollin_warmup": 512,
            "batch": 64,
            "kd_batch": 16,
        },
        "mode": "ar" if arm == "causal" else "diffusion",
        "config": {"linked": arm != "independent", "context": 192, "block": 8},
        "version": "v890-paper-dephased" if arm == "dephased" else p.VERSION,
        "teacher_distillation": teacher,
        "kd_weight": 0.35 if teacher else 0,
        "cache_sha256": cache,
        "checkpoint_sha256": p.digest(d / "candidate.pt"),
        "global_batch": 64,
        "world_size": 1,
    }
    write(d / "training.json", r)
    return r


def test_primary_reserved_and_mask(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1,7,5")
    env = dict(os.environ, DEVICE="cuda:1")
    assert p.worker_devices(env, 4, None) == [0, 2, 3]
    assert p.worker_env(2, 1)["CUDA_VISIBLE_DEVICES"] == "7"
    with pytest.raises(RuntimeError):
        p.worker_devices(env, 4, 8)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError):
        p.worker_devices(env, 2, None)


def test_manifest_and_teacher(tmp_path):
    r = tmp_path
    write(r / "cache/cache.json", {})
    manifest = (HERE / "SHA256SUMS").read_bytes()
    (r / "sources.sha256").write_bytes(manifest)
    (r / "plan.sha").write_text(
        hashlib.sha256(b"final cuda:0\n" + manifest).hexdigest()
    )
    (r / "teacher").mkdir()
    (r / "teacher/targets.pt").write_bytes(b"test")
    cache = p.digest(r / "cache/cache.json")
    t = {
        "cache_sha256": cache,
        "scope": "train-only causal targets",
        "topk": 64,
        "sha256": p.digest(r / "teacher/targets.pt"),
    }
    write(r / "teacher/teacher.json", t)
    assert p.verify_plan(r, "cuda:0") == (cache, t)
    with pytest.raises(RuntimeError):
        p.verify_plan(r, "cuda:1")
    (r / "teacher/targets.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        p.verify_plan(r, "cuda:0")


@pytest.mark.parametrize("arm", p.ARMS)
def test_settings_and_hash(arm, tmp_path):
    d = tmp_path / (arm + "-891")
    t = {"sha256": "target"}
    fitted(d, t)
    cmd = p.train_cmd(tmp_path, d)
    assert cmd[0].name == (
        "control.py" if arm == "dephased" else "run_qcenn_v890_quantum.py"
    )
    options = dict(zip(cmd[2::2], cmd[3::2], strict=True))
    assert (
        options["--seed"] == "891"
        and options["--steps"] == "8192"
        and options["--kd-weight"] == ".35"
    )
    assert options["--readout"] == ("independent" if arm == "independent" else "linked")
    assert options["--mode"] == ("ar" if arm == "causal" else "diffusion")
    p.validate(d, "data", t)
    with pytest.raises(RuntimeError):
        p.validate(d, "data", None)
    (d / "candidate.pt").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError):
        p.validate(d, "data", t)


def test_existing_and_catchup(tmp_path):
    root = tmp_path
    d = root / "kd35" / p.FITS[1]
    lead = d.parent / p.FITS[0]
    lead.mkdir(parents=True)
    stage = root / "stage"
    stage.mkdir()
    assert p.eligible(root, "train", d)
    (lead / "fit.done").touch()
    assert not p.publish_fit(root, stage, d)
    assert not d.exists()
    d.mkdir()
    (d / "candidate.pt").write_text("primary")
    assert not p.publish_fit(root, stage, d)
    assert (d / "candidate.pt").read_text() == "primary"


def test_seven_helpers_respect_primary_and_barrier(tmp_path, monkeypatch):
    root = tmp_path
    lead = root / "kd35" / p.FITS[0]
    lead.mkdir(parents=True)
    sentinel = lead / "training.json"
    sentinel.write_text("step 3300")
    seen = set()
    busy = set()
    mutex = threading.Lock()
    barrier = threading.Barrier(7, timeout=10)

    def job(ctx, phase, d, gpu):
        with mutex:
            assert gpu not in busy and gpu != 0 and d not in seen and d != lead
            busy.add(gpu)
            seen.add(d)
            first = len(seen) <= 7
        if first:
            barrier.wait()
        stage = root / "stage" / d.name
        stage.mkdir(parents=True)
        assert p.publish_fit(root, stage, d)
        with mutex:
            busy.remove(gpu)
            if len(seen) == 19 and not busy:
                assert sentinel.read_text() == "step 3300"
                (lead / "fit.done").touch()

    p.dispatch((root,), "train", range(1, 8), lambda: True, job)
    assert len(seen) == 19 and not p.unfinished(root, "train")


def test_failed_job_does_not_publish(tmp_path):
    (tmp_path / "kd35").mkdir()

    def fail(*args):
        raise RuntimeError("worker failed")

    with pytest.raises(RuntimeError, match="worker failed"):
        p.dispatch((tmp_path,), "train", [1], lambda: True, fail)
    assert len(p.unfinished(tmp_path, "train")) == 20
    with pytest.raises(RuntimeError, match="exited"):
        p.dispatch((tmp_path,), "train", [1], lambda: False, fail)


def test_locked_controller_identity(tmp_path, monkeypatch):
    here = tmp_path / "qd-tests"
    here.mkdir()
    monkeypatch.setattr(p, "HERE", here)
    (here / "run.sh").write_text(
        "exec 9>controller.lock\nflock -n 9 || exit 1\necho ready\nread -r end\n"
    )
    with subprocess.Popen(
        ["bash", "qd-tests/run.sh", "final"],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as runner:
        try:
            assert runner.stdout.readline() == b"ready\n"
            proc, _env = p.controller(tmp_path)
            assert int(proc.name) == runner.pid
            assert p.controller(tmp_path)[0] == proc
        finally:
            runner.communicate(b"end\n", timeout=5)
    with pytest.raises(RuntimeError, match="No live"):
        p.controller(tmp_path)


def test_score_and_fast_publish(tmp_path, monkeypatch):
    root = tmp_path
    d = root / p.SCORES[-1]
    r = fitted(d, {"sha256": "teacher"})
    sha = r["checkpoint_sha256"]
    (root / "controller.lock").touch()
    (root / "fd").mkdir()
    (root / "fd/9").symlink_to(root / "controller.lock")

    def simulate(cmd, *args):
        if cmd[0].name == "evaluate.py":
            stage = cmd[3]
            write(
                stage / "analysis.json",
                {
                    "sha": sha,
                    "gen": [{}] * 512,
                    "wiki_sha": p.WIKI,
                    "tokens": 64,
                    "refine": 1,
                },
            )
            write(stage / "predictions.json", [{}] * 512)
        elif cmd[0].name == "history_test.py":
            write(cmd[2] / "history.json", {"checkpoint": sha})
        else:
            assert cmd[0].name == "fast.py"
            for task, panel in p.PANELS.items():
                write(
                    cmd[3] / f"fast50-{task}.json",
                    {
                        "task": task,
                        "n": 50,
                        "checkpoint_sha256": sha,
                        "status": "COMPLETE_DIAGNOSTIC",
                        "rows": [{"item_sha256": i} for i in panel["ids"]],
                    },
                )

    monkeypatch.setattr(p, "run_job", simulate)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    ctx = (
        root,
        root / "session",
        "data",
        {},
        root / "wiki",
        None,
        SimpleNamespace(primary=root, threads=1, timeout=5),
    )
    for phase in ("score", "fast"):
        p.assist_one(ctx, phase, d, 1)
    assert p.scored(d) and p.fast_done(d)
    assert p.digest(d / "candidate.pt") == sha


def test_publication_never_replaces_empty_directory(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    dest = tmp_path / "kd35" / p.FITS[-1]
    dest.mkdir(parents=True)
    identity = dest.stat().st_ino
    monkeypatch.setattr(p, "eligible", lambda *args: True)
    assert not p.publish_fit(tmp_path, stage, dest)
    assert dest.stat().st_ino == identity and not p.complete(stage)


def test_integrated_assist(tmp_path, monkeypatch):
    """Model the 20/40 transition, keeping the controller's current file intact."""
    import sys

    root = tmp_path / "12345"
    folder = root / "kd35"
    folder.mkdir(parents=True)
    first = folder / p.FITS[0]
    write(first / "training.json", {"history": [{"step": 3072}]})
    teacher = {"sha256": "target"}
    for name in p.FITS:
        d = root / "kd0" / name
        fitted(d, None)
        (d / "fit.done").touch()
    write(root / "teacher/teacher.json", teacher)
    for task in p.PANELS:
        write(root / "panels" / f"{task}.json", {})
    (root / "plan.sha").write_text("plan")
    (root / "wiki.parquet").write_bytes(b"test")
    (root / "controller.lock").touch()
    (root / "fd").mkdir()
    (root / "fd/9").symlink_to(root / "controller.lock")
    monkeypatch.setattr(p, "controller", lambda _: (root, {}))
    monkeypatch.setattr(p, "verify_plan", lambda *a: ("data", teacher))
    monkeypatch.setattr(p, "WIKI", p.digest(root / "wiki.parquet"))
    monkeypatch.setattr(
        sys, "argv", ["parallel.py", "assist", "--out", str(root), "--gpus", "8"]
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="mock", cuda=SimpleNamespace(device_count=lambda: 8)
        ),
    )
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(320)))
    for k in (
        "SLURM_JOB_ID",
        "CUDA_DEVICE_ORDER",
        "CUDA_VISIBLE_DEVICES",
        "WORLD_SIZE",
    ):
        monkeypatch.delenv(k, raising=False)
    seen = set()
    mutex = threading.Lock()

    def run(cmd, env, logfile, lock, timeout):
        assert env["CUDA_VISIBLE_DEVICES"] in "1234567"
        assert cmd[1] == "train"
        d = cmd[cmd.index("--run") + 1]
        assert d.name != first.name
        fitted(d, teacher)
        with mutex:
            assert d.name not in seen
            seen.add(d.name)
            if len(seen) == 19:
                assert p.read(first / "training.json")["history"][0]["step"] == 3072
                fitted(first, teacher)
                (first / "fit.done").touch()

    monkeypatch.setattr(p, "run_job", run)
    # The mock primary finishing before the last helper publishes may cause
    # one helper to yield. Emulate the primary consuming its remaining slot.
    original = p.dispatch

    def drive(ctx, phase, devices, alive):
        if phase == "train":

            def finish(ctx, phase, d, gpu):
                p.assist_one(ctx, phase, d, gpu)
                with mutex:
                    if not d.exists():
                        fitted(d, teacher)
                        (d / "fit.done").touch()

            original(ctx, phase, devices, alive, finish)
        else:
            assert len(seen) == 19 and all(p.complete(root / key) for key in p.SCORES)

    monkeypatch.setattr(p, "dispatch", drive)
    p.main()
    assert len(seen) == 19 and all(p.complete(root / key) for key in p.SCORES)
