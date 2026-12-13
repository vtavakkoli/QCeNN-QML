"""Filesystem, offline export and simulated Hub checks. No external publication."""
import json
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch

import publish_v880 as release


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    config = dict(version=release.VERSION, reference=release.MODEL, revision=release.REVISION,
                  checkpoint_sha256="hash", v870=str(run), qwen_dir=str(qwen))
    (run / "config.json").write_text(json.dumps(config))
    (run / "tokenizer.json").write_text("{}")
    for mode, folder in (("continuation", "fast50"), ("letter", "fast50-letter")):
        (run / folder).mkdir()
        report = dict(identity=dict(config, scoring=mode), requested=release.TASKS,
                      limit=50, overall={"n": 350})
        (run / folder / "report.json").write_text(json.dumps(report))
    for name in release.FILES:
        (qwen / name).write_text("fixture")
    model = SimpleNamespace(mode="quantum", state_dict=lambda: {"x": torch.zeros(1)})
    meta = dict(checkpoint_sha256="hash", tokens=[1, 2], block=14)
    monkeypatch.setattr(release, "load", lambda path: (model, None, meta))
    monkeypatch.setattr(release, "resolve_qwen", lambda args: qwen)
    monkeypatch.setattr(release, "audit", lambda path: None)

    def simulate(command, *, cwd, env, check):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        assert "run.py" in command
        compile((cwd / "run.py").read_text(), "run.py", "exec")

    monkeypatch.setattr(release.subprocess, "run", simulate)
    return run


def test_reject_mixed_runs(local_run):
    with pytest.raises(ValueError, match="checkpoint"):
        release.check(local_run, "different")
    path = local_run / "fast50-letter/report.json"
    data = json.loads(path.read_text())
    data["identity"]["scoring"] = "continuation"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fast50-letter"):
        release.check(local_run)


def test_export_integrity(local_run):
    bundle = release.check(local_run, "hash")
    release.verify_bundle(bundle)
    assert str(local_run) not in (bundle / "qcenn.json").read_text()
    assert not (bundle / "config.json").exists()
    (bundle / "run.py").write_text("changed")
    with pytest.raises(ValueError, match="Changed file"):
        release.verify_bundle(bundle)


def test_public_upload_allowlist(local_run, monkeypatch):
    bundle = release.check(local_run)
    (bundle / "generation.json").write_text("private")
    license_file = local_run / "LICENSE"
    license_file.write_text("test")
    uploads = []
    info = SimpleNamespace(private=True, gated=False, siblings=[], sha="initial")

    def upload(**kwargs):
        uploads.append(kwargs)
        info.siblings = [SimpleNamespace(rfilename=f) for f in kwargs["allow_patterns"]]
        return SimpleNamespace(oid="published")

    api = SimpleNamespace(whoami=lambda: {"name": "example"}, create_repo=lambda **kw: None,
                          model_info=lambda *args, **kw: info, upload_folder=upload)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: license_file)
    with pytest.raises(ValueError, match="empty public"):
        release.publish(bundle)
    info.private = False
    release.publish(bundle)
    with pytest.raises(ValueError, match="empty public"):
        release.publish(bundle)
    assert len(uploads) == 1
    assert uploads[0]["parent_commit"] == "initial"
    names = set(uploads[0]["allow_patterns"])
    assert {"scores.json", "quantum.safetensors", "run.py", "Qwen-LICENSE.txt"} <= names
    assert not names.intersection({"generation.json", ".passed", "config.json"})
