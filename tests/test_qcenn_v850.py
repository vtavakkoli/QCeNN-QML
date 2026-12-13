"""Independent Qiskit parity, denoising controls, and V8.5 scoring."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qiskit.quantum_info import Statevector

from qcenn_qml.quantum_diffusion_v850 import AddressDenoiser, MASK, PAD, VERSION
from run_qcenn_v810 import architecture, measured_batch
from audit_qcenn_v850 import batch_decode, transfer_rows


def fixture(copy=True, memory=3, controls=2):
    torch.manual_seed(850)
    m = AddressDenoiser(torch.randn(12, 8), context=5, block=3, memory=memory,
                        controls=controls, eos=2, copy=copy).double()
    with torch.no_grad():
        for p in m.parameters():
            p.uniform_(-1.3, 1.3)
    x = torch.tensor([[PAD, 4, 2, 4, 7, MASK, 5, MASK],
                      [10, 0, 5, 2, 6, 8, MASK, 0]])
    return m, x, torch.tensor([0, 1])


@pytest.mark.parametrize("copy, memory, controls", [(True,3,1), (False,3,2), (True,4,3), (True,8,1)])
def test_v850_full_output_distribution(copy, memory, controls):
    m, x, p = fixture(copy, memory, controls)
    for i in range(len(x)):
        y = torch.arange(m.vocab)
        state = m.encode(x[i:i+1], p[i:i+1])
        prob = m.logprob(state.expand(m.vocab, -1), y).exp().detach()
        qc = m.circuit(x[i:i+1], p[i:i+1], measure=False)
        sv = Statevector.from_instruction(qc)
        raw = sv.probabilities(list(reversed(range(m.memory, m.qubits))))
        assert abs(float(prob.sum()) - 1.) < 1e-10
        assert raw[m.vocab:].sum() < 1e-12
        np.testing.assert_allclose(raw[:m.vocab], prob.numpy(), atol=1e-10)
        winner, lp = m.beam(state, 16)
        assert winner.item() == prob.argmax().item()
        torch.testing.assert_close(lp.exp()[0], prob.max())


def test_v850_duplicate_sources_and_eos_generation():
    m, x, p = fixture()
    with torch.no_grad():
        for param in m.parameters():
            param.zero_()
        m.offset[:, :m.size-1] = math.pi / 2
    state = m.encode(x[:1], p[:1])
    free, _, source, _ = m.unpack(state)
    assert source.tolist() == [[PAD,7,4,PAD,4,PAD,PAD,PAD]]
    assert free.item() == pytest.approx(5/8)
    prob = m.logprob(state.expand(12,-1), torch.arange(12)).exp()
    assert prob[4].item() == pytest.approx(2/8)
    assert prob[7].item() == pytest.approx(1/8)
    assert prob[0].item() == pytest.approx(5/8)
    assert prob[2].item() < 1e-20


def test_v850_scoring_training_and_binding():
    m, x, p = fixture()
    assert architecture(VERSION) is AddressDenoiser
    loss = -m(x, p, torch.tensor([4, 2])).mean()
    loss.backward()
    for param in m.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    state = m.encode(x, p)
    m.bind()
    torch.testing.assert_close(m.encode(x, p), state)
    token, lp = m.sample(state, torch.Generator().manual_seed(7))
    torch.testing.assert_close(lp, m(x, p, token))
    m.train()
    assert m.lookup is None
    with pytest.raises(ValueError, match="masked"):
        m.encode(x, 1-p)
    with pytest.raises(ValueError):
        m(x, p, torch.tensor([12, 0]))


def test_v850_terminal_aer_and_sample_frequencies():
    m, x, p = fixture()
    qc = m.circuit(x[:1], p[:1])
    assert qc.num_qubits == m.qubits
    assert all(g.operation.name != "measure" for g in qc.data[:-m.bits])
    assert all(g.operation.name == "measure" for g in qc.data[-m.bits:])
    shots = 4096
    _, rows = measured_batch(m, x, p, SimpleNamespace(threads=1, shots=shots), 83)
    for i, r in enumerate(rows):
        state = m.encode(x[i:i+1], p[i:i+1])
        prob = m.logprob(state.expand(12,-1), torch.arange(12)).exp()
        sim = torch.tensor([r["counts"].get(j,0)/shots for j in range(12)])
        draws, _ = m.sample(state.expand(shots,-1), torch.Generator().manual_seed(85))
        assert torch.abs(prob - sim).sum().item() < .12
        assert torch.abs(prob - torch.bincount(draws, minlength=12)/shots).sum().item() < .12


def test_v850_schedule_and_transfer():
    m, x, _ = fixture()
    seeds = [100000,100032]
    def decode():
        return batch_decode(m, x[:,:5], "diffusion", "sample", seeds,
                            torch.Generator().manual_seed(7), 16, 5)
    assert decode() == decode()
    for kind in (True, False):
        rows = transfer_rows(kind)
        assert len(rows) == 32
        for first, second in zip(rows[::2], rows[1::2]):
            assert first[0].split(": ")[-1] == second[0].split(": ")[-1]
            assert first[1].split() == list(reversed(second[1].split()))
