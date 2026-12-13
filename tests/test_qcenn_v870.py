"""Regression tests for the 32-wire native V8.7 model."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from qcenn_qml.quantum_diffusion_v870 import MODES, REGISTERS, VOCAB, QuantumDiffusion87
import run_qcenn_v870 as worker


def fixture(mode="quantum"):
    torch.manual_seed(870)
    model = QuantumDiffusion87([0, 1, 2, 77], block=3, mode=mode).double()
    x = torch.tensor([[2, 77, 1, 0, 3, 5, 6, 9, 300, 10]])
    y = torch.tensor([[-1, 2, -1]])
    return model, x, y


def test_registers_and_native_codes():
    assert [len(v) for v in REGISTERS.values()] == [8, 4, 4, 16]
    assert sorted(sum(REGISTERS.values(), [])) == list(range(32))
    m, x, y = fixture()
    assert len(torch.unique(m.digits, dim=0)) == VOCAB
    changed = x.clone()
    changed[0, -1] = 49151
    assert not torch.equal(m.inputs(x, y)[0], m.inputs(changed, y)[0])
    padded = torch.nn.functional.pad(x, (0, 3), value=-1)
    torch.testing.assert_close(m.full(m(x, y)), m.full(m(padded, y)))
    with pytest.raises(ValueError):
        m(x.fill_(VOCAB), y)


@pytest.mark.parametrize("mode", MODES)
def test_all_legal_ids_and_likelihood(mode):
    m, x, y = fixture(mode)
    dist = m(x, y)
    full = m.full(dist)
    assert full.shape == (1, 3, VOCAB)
    assert torch.all(full > 0)
    torch.testing.assert_close(full.sum(-1), torch.ones_like(full[..., 0]))
    assert torch.count_nonzero(dist[1][..., 0, :, 12:]) == 0
    gold = torch.tensor([[0, 24001, 49151]])
    torch.testing.assert_close(m.likelihood(dist, gold), full.gather(-1, gold[..., None]).squeeze(-1))
    with pytest.raises(ValueError):
        m.likelihood(dist, gold.fill_(VOCAB))


def test_masked_gradients():
    m, x, y = fixture()
    gold = torch.tensor([[17, 2, 49151]])
    loss = m.loss(x, y, gold)
    torch.testing.assert_close(loss, m.loss(x, y, torch.tensor([[17, 905, 49151]])))
    loss.backward()
    for name, param in m.named_parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name
    with pytest.raises(ValueError):
        m.loss(x, gold, gold)
    with pytest.raises(ValueError):
        m.circuit(x, y, 1)


def test_control_models_and_sampling():
    m, x, y = fixture()
    dephased, _, _ = fixture("dephased")
    direct, _, _ = fixture("direct")
    assert not torch.allclose(m.full(m(x,y)), dephased.full(dephased(x,y)))
    torch.testing.assert_close(direct.full(direct(x,y)), direct.full(direct(x,y,"diffusion")))
    for name in ("memory", "links", "context", "diffusion"):
        assert not torch.allclose(m.full(m(x,y)), m.full(m(x,y,name)))
    for control in (dephased, direct):
        with pytest.raises(ValueError):
            control.circuit(x, y, 0)
    for engine in ("mode","sample"):
        result = m.generate(x, engine=engine)
        assert torch.equal(result, m.generate(x, engine=engine))
        assert torch.all((result >= 0) & (result < VOCAB))


def test_full_circuit_marginal():
    m, x, y = fixture()
    with torch.no_grad():
        for param in m.parameters():
            param.normal_(std=.6)
    backend = m.simulator(1)
    for slot in (0, 2):
        qc = m.compile(m.circuit(x, y, slot, measure=False))
        assert qc.num_qubits == 32
        marginal = worker.mps_output(qc, backend)
        expected = m.full(m(x, y))[0, slot].detach().numpy()
        assert marginal.shape == (65536,)
        assert np.abs(marginal[:VOCAB] - expected).sum() < 1e-6
        assert np.abs(marginal[VOCAB:]).sum() < 1e-9


def test_aer_bit_order():
    m, x, y = fixture()
    with torch.no_grad():
        for param in m.parameters():
            param.zero_()
        for slot, token in [(0, 49151), (2, 0x1234)]:
            for i in range(4):
                digit = (token >> (12-4*i)) & 15
                prefix = 0
                for j in range(4):
                    bit = (digit >> (3-j)) & 1
                    m.prior[slot, i, 2**j-1+prefix] = 24 if bit else -24
                    prefix = 2*prefix+bit
    assert m.measure(x, y, [0,2], shots=8, seed=870, threads=1) == [49151,0x1234]


def test_evaluation_splits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    rows = worker.dataset()
    panels = worker.panels(rows)
    assert {k:len(v) for k,v in panels.items()} == {"novel":48,"rephrased":45,"transfer":48}
    assert len(set(r["prompt"] for r in rows)) == len(rows)
    seen = {r["answer"] for r in rows if r["split"] in ("train", "validation")}
    assert seen.isdisjoint(r["answer"] for r in panels["novel"])


def test_missing_and_corrupt_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="setup"):
        worker.model_path(tmp_path)
    root = tmp_path / "model"
    root.mkdir()
    (root/"training.json").write_text(json.dumps(dict(version=worker.VERSION,
        status="COMPLETE", checkpoint_sha256="bad")))
    (root/"weights.pt").write_bytes(b"corrupted")
    assert worker.model_path(tmp_path) == root
    with pytest.raises(ValueError, match="Checksum"):
        worker.load(root)
