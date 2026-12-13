"""Corpus, model, circuit and checkpoint tests for the sentence specialist."""
import json
from pathlib import Path
from collections import Counter

import pytest
import torch

import run_sentence_v860 as worker
from qcenn_qml.sentence_v860 import SentenceDenoiser, alphabet


def fixture():
    torch.manual_seed(12)
    model = SentenceDenoiser([1, 2, 3, 4, 5], [[1, 2, 3, 4, 5], [1, 2, 3], [1, 2]], 2)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=.6)
    return model.double()


def test_partitions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from v860_sentence_data import corpus
    rows = corpus()
    assert Counter(r["split"] for r in rows) == dict(train=1327, validation=69, test=93, transfer=48)
    assert len(set(r["prompt"].casefold() for r in rows)) == len(rows)
    def answers(part):
        return {r["answer"] for r in rows if r["split"] == part}
    novel = answers("test") - answers("train")
    assert novel == answers("transfer") and len(novel) == 48
    assert novel.isdisjoint(answers("validation"))


def test_padding_and_mass():
    model = fixture()
    x = torch.tensor([[2, 3], [1, 5]])
    y = torch.full((2, 3), -1)
    probs = model.probabilities(model.angles(x, y))
    padded = torch.nn.functional.pad(x, (0, 7), value=-1)
    torch.testing.assert_close(probs, model.probabilities(model.angles(padded, y)))
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
    assert not probs[:, model.leaves < 0].any()
    assert not torch.allclose(probs[0], probs[1])
    assert not torch.allclose(probs, model.probabilities(model.angles(x.flip(1), y)))


def test_masked_loss_and_gradients():
    model = fixture()
    x = torch.tensor([[1, 3]])
    y = torch.tensor([[3, 1, 2]])
    visible = torch.tensor([[3, -1, 2]])
    probs = model.probabilities(model.angles(x, visible))
    loss = model.loss(x, y, visible)
    torch.testing.assert_close(loss, -probs[0, 1, 0].log())
    loss.backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        model.loss(x, y, y)
    with pytest.raises(ValueError):
        model.loss(x, torch.tensor([[3, 12, 2]]), visible)


def test_sample_and_mode():
    model = fixture()
    x = torch.tensor([[3, 1]])
    for engine in ("mode", "sample"):
        y = model.generate(x, engine, seed=2)
        assert torch.equal(y, model.generate(x, engine, seed=2))
        assert (y.unsqueeze(-1) == model.leaves).any(-1).all()
    with pytest.raises(ValueError):
        model.generate(x, rounds=0)


def test_marginals():
    from qiskit.quantum_info import Statevector
    model = fixture()
    x = torch.tensor([[3, 1]])
    for slot in range(model.block):
        y = torch.tensor([[2, 3, 1]])
        y[0, slot] = -1
        qc = model.circuit(x, y, slot, measure=False)
        ps = Statevector.from_instruction(qc).probabilities([4, 3, 2])
        torch.testing.assert_close(torch.from_numpy(ps), model.probabilities(model.angles(x, y))[0, slot],
                                   atol=1e-12, rtol=0)


def test_native_and_aer():
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    model = SentenceDenoiser(**alphabet([[17]], [[49001, 2]], 2))
    x = torch.tensor([[17]])
    y = torch.tensor([[-1, -1]])
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.bias[0, 0] = torch.pi
    native = model.circuit(x, y, 0, native=True)
    sim = AerSimulator(method="statevector", max_parallel_threads=1)
    result = sim.run(transpile(native, sim, optimization_level=0), shots=8, seed_simulator=123).result()
    assert result.get_counts().int_outcomes() == {49001: 8}
    out, trace = model.aer_generate(x, shots=8)
    assert out.tolist() == [[49001, 2]]
    assert len(trace) == 2


def test_bad_checkpoint(tmp_path):
    (tmp_path / "training.json").write_text(json.dumps(
        dict(status="COMPLETE", version=worker.VERSION, checkpoint_sha256="bad")))
    (tmp_path / "candidate.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Checksum"):
        worker.load(tmp_path, "cpu")


def test_checkpoint_direct_nested_and_incomplete(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = worker.DEFAULT_ROOT
    assert worker.checkpoint_dir(root) is None
    model = root / "v860-sentences/model"
    model.mkdir(parents=True)
    (model / "training.json").touch()
    with pytest.raises(ValueError, match="candidate.pt"):
        worker.checkpoint_dir(root)
    for name in worker.REQUIRED:
        (model / name).touch()
    for path in [root, model.parent, model, Path("results/v860-sentences")]:
        assert worker.checkpoint_dir(path) == model
    assert worker.checkpoint_dir(Path("other-run")) is None


def test_setup_install_and_recheck(tmp_path, monkeypatch):
    from argparse import Namespace
    import zipfile
    monkeypatch.chdir(tmp_path)
    archive = Path(worker.ARCHIVE)
    with zipfile.ZipFile(archive, "w") as z:
        for name in worker.REQUIRED:
            z.writestr("v860-sentences/model/" + name, b"example")
    args = Namespace(run=worker.DEFAULT_ROOT, archive=None, train_if_missing=True)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        worker.setup(args)
    assert not (args.run / "model").exists()
    monkeypatch.setattr(worker, "ARCHIVE_SHA256", worker.sha(archive))
    def check_model(path, device):
        assert all((path / f).read_bytes() == b"example" for f in worker.REQUIRED)
    monkeypatch.setattr(worker, "load", check_model)
    worker.setup(args)
    archive.unlink()
    worker.setup(args)
    assert worker.checkpoint_dir(args.run) == args.run / "model"


def test_setup_offline_is_opt_in(tmp_path, monkeypatch):
    from argparse import Namespace
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("V850_CACHE", raising=False)
    monkeypatch.delenv("V850_RUN", raising=False)
    previous = Path("results/v850-composition/diffusion-q4-s821/tokenizer/tokenizer.json")
    previous.parent.mkdir(parents=True)
    previous.touch()
    assert worker.previous_tokenizer() == previous
    args = Namespace(run=worker.DEFAULT_ROOT, archive=None, train_if_missing=False)
    with pytest.raises(ValueError, match="train-if-missing"):
        worker.setup(args)
    assert not args.run.exists()
