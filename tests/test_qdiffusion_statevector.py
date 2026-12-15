"""Small CPU controls for the Linked checkpoint verifier. No training data required."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import UCRYGate

SCRIPT = Path(__file__).resolve().parents[1] / "qd-tests" / "verify_linked_statevector.py"
spec = importlib.util.spec_from_file_location("qd_statevector", SCRIPT)
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)


def test_smoke():
    sv.smoke(1)


def test_memory_guard_before_loading_checkpoint(tmp_path, monkeypatch, capsys):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/run_qcenn_v890_quantum.py").touch()
    run = tmp_path / "results/qdiffusion-final/kd0/linked-890"
    run.mkdir(parents=True)
    (run / "candidate.pt").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--threads", "1"])
    monkeypatch.setattr(sv, "memory_limits", lambda: {"host": 1024 * sv.GIB, "task": 95 * sv.GIB})
    # main configures these process variables before checking memory.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "TOKENIZERS_PARALLELISM", "HF_HUB_OFFLINE"):
        monkeypatch.setenv(name, "1")
    with pytest.raises(SystemExit) as exc:
        sv.main()
    assert exc.value.code == 2
    assert "Need 96 GiB" in capsys.readouterr().err
    assert not list((tmp_path / "results").glob("linked-statevector-*"))


def test_reject_invalid_mass_or_digit_disagreement():
    ref = np.zeros(65536)
    ref[0] = 1.0
    shots = {0: sv.SHOTS}
    bad = ref.copy()
    bad[0] -= 2e-6
    bad[49152] = 2e-6
    assert not sv.compare(bad, ref, shots)["agreement"]
    assert not sv.compare(ref, ref, {1: sv.SHOTS})["agreement"]
    assert not sv.compare(ref, ref, {0: sv.SHOTS - 1, 49152: 1})["agreement"]
    with pytest.raises(ValueError):
        sv.compare(ref, bad, shots)


def test_linked_trees_against_enumerated_hidden_law():
    """20 wires, one hidden bit per cell and the same 16-bit native output layout."""
    rng = np.random.default_rng(42)
    qc = QuantumCircuit(20)
    hidden = [i * 5 for i in range(4)]
    wires = [i * 5 + 1 + j for i in range(4) for j in range(4)]
    latent_probs = np.array([0.3, 0.7, 0.25, 0.6])
    for wire, p in zip(hidden, latent_probs):
        qc.ry(2 * np.arcsin(np.sqrt(p)), wire)
    for a, b in [(0, 1), (2, 3), (1, 2)]:
        qc.cx(hidden[a], hidden[b])

    ids = np.arange(65536)
    digits = [(ids >> shift) & 15 for shift in (12, 8, 4, 0)]
    banks = []
    for i in range(4):
        laws = np.ones((2, 65536))
        for j in range(4):
            q = wires[i * 4 + j]
            base = rng.uniform(0.25, 2.2, (16 if i else 1, 2**j))
            local = rng.uniform(-0.2, 0.2, (2, 2**j))
            if i == 0 and j == 1:  # no code may start with 11
                base[:, 1] = local[:, 1] = 0.0
            prefix = list(reversed(wires[4*i:4*i+j]))
            prev = list(reversed(wires[4*i-4:4*i])) if i else []
            if prev or prefix:
                qc.append(UCRYGate(base.ravel().tolist()), [q, *prefix, *prev])
            else:
                qc.ry(float(base[0, 0]), q)
            qc.append(UCRYGate(local.ravel().tolist()), [q, *prefix, hidden[i]])

            # Independent path probabilities for each code and hidden bit.
            node = digits[i] >> (4 - j)
            bit = (digits[i] >> (3 - j)) & 1
            ang = base[digits[i-1] if i else 0, node] + local[:, node]
            prob = np.sin(ang / 2)**2
            laws *= np.where(bit, prob, 1 - prob)
        banks.append(laws)

    ref = np.zeros(65536)
    for z in range(16):
        d = np.array([(z >> i) & 1 for i in range(4)])
        w = np.prod(np.where(d, latent_probs, 1 - latent_probs))
        u, v, t, k = d
        ref += w * banks[0][u] * banks[1][u ^ v] * banks[2][u ^ v ^ t] * banks[3][t ^ k]
    obs, raw, meta = sv.simulate(qc, wires, 1, sv.SEED)
    report = sv.compare(obs, ref, raw)
    assert meta["backend"]["method"] == "statevector"
    assert report["agreement"] and report["full"]["tv"] < 1e-10
    assert not sv.compare(obs[::-1], ref, raw)["agreement"]
