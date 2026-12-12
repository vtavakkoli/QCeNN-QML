"""V8.3 independent joint checks, masked objective and generation diagnostics."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qiskit.quantum_info import Statevector

from qcenn_qml.quantum_diffusion_v830 import PositionDenoiser, VERSION
from qcenn_qml.diffusion_data_v810 import MASK, PAD, make_blocks, corrupt, target_index
from run_qcenn_v810 import architecture, measured_batch


def model(**kwargs):
    torch.manual_seed(830)
    m = PositionDenoiser(torch.randn(12, 7), context=3, block=3, memory=3,
                         layers=2, controls=2, **kwargs)
    with torch.no_grad():
        for param in m.parameters():
            param.normal_(std=.55)
    return m


def inputs():
    return torch.tensor([[PAD, 0, 1, MASK, 2, MASK],
                         [0, 2, 3, 4, MASK, 1]]), torch.tensor([0, 1])


@pytest.mark.parametrize("direct,routed", [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize("entangle", [True, False])
def test_statevector_matches_every_token(direct, routed, entangle):
    m = model(direct=direct, entangle=entangle, routed=routed).double()
    for x, p in zip(*inputs()):
        x, p = x[None], p[None]
        qc = m.circuit(x, p, measure=False)
        sv = Statevector.from_instruction(qc)
        raw = sv.probabilities(list(reversed(range(m.memory, m.qubits))))
        y = torch.arange(m.vocab)
        prob = m.logprob(m.encode(x, p).expand(len(y), -1), y).exp().detach()
        np.testing.assert_allclose(raw[:m.vocab], prob.numpy(), atol=1e-10)
        assert raw[m.vocab:].sum() < 1e-12
        assert qc.num_qubits == m.qubits
        best, lp = m.beam(m.encode(x, p), 16)
        assert best.item() == prob.argmax().item()
        torch.testing.assert_close(lp.exp()[0], prob.max())


def test_gradients_sampling_masking_and_lookup():
    m = model()
    x, p = inputs()
    loss = -m(x, p, torch.tensor([2, 9])).mean()
    loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    encoded = m.encode(x, p)
    m.bind()
    torch.testing.assert_close(m.encode(x, p), encoded)
    y, logp = m.sample(encoded, torch.Generator().manual_seed(7))
    torch.testing.assert_close(logp, m(x, p, y))
    m.train()
    assert m.lookup is None
    with pytest.raises(ValueError, match="masked"):
        m.encode(x, 1 - p)
    with pytest.raises(ValueError):
        m(x, p, torch.tensor([0, 12]))
    assert architecture(VERSION) is PositionDenoiser
    with pytest.raises(ValueError):
        architecture("other")


def test_aer_and_terminal_measurements():
    m = model().bind()
    x, p = inputs()
    qc = m.circuit(x[:1], p[:1])
    assert [op.operation.name for op in qc.data[-m.bits:]] == ["measure"] * m.bits
    assert all(op.operation.name != "measure" for op in qc.data[:-m.bits])
    _, records = measured_batch(m, x, p, SimpleNamespace(threads=1, shots=4096), 13)
    for i, record in enumerate(records):
        counts = record["counts"]
        assert sum(counts.values()) == 4096 and max(counts) < m.vocab
        dist = torch.tensor([counts.get(j, 0) / 4096 for j in range(m.vocab)])
        state = m.encode(x[i:i+1], p[i:i+1]).expand(m.vocab, -1)
        expected = m.logprob(state, torch.arange(m.vocab)).exp()
        assert (expected - dist).abs().sum().item() < .12


def test_answer_format_is_opt_in_and_targets_never_visible():
    class Tokenizer:
        eos_token_id = 9

        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def encode(self, text, **kwargs):
            return [5] if text.startswith(" ") else [3, 4]

    args = ([("prompt", "word")], Tokenizer(), 3, 3, 3)
    assert make_blocks(*args)["answer"].tolist() == [[3, 4, 9]]
    data = make_blocks(*args, answer_space=True)
    assert data["answer"].tolist() == [[5, 9, PAD]]
    for mode in ("ar", "diffusion"):
        x, p, y = corrupt(data, target_index(data), mode, torch.Generator().manual_seed(7))
        assert (x[torch.arange(2), 3 + p] == MASK).all()
        assert (x[:, -1] == MASK).all()
        assert torch.isfinite(model()(x, p, y)).all()
