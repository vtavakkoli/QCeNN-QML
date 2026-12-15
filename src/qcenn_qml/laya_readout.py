"""Terminal Aer evaluation and paired sequential stopping for Laya."""

import math

import numpy as np

from .laya_encoding import ucry
from .laya_v060 import Layout, circuit, exact, visibility


class StudyLayout(Layout):
    """Allow smaller registers for this study without changing v0.6.0."""

    def __post_init__(self):
        if not (2 <= self.labels <= 16 and 8 <= self.width <= 32):
            raise ValueError("Expected 8..32 wires and 2..16 labels")


def configurations(widths):
    return [
        (name, w)
        for name in ("original", "normalized", "direct_kl", "normalized_kl", "learned")
        for w in widths
    ] + [("no_parity", min(widths))]


def emit_compact(qc, memory, angles, layout):
    # This control trades classical visibility computation for fewer wires.
    v = visibility(memory, layout)
    for level in range(layout.bits):
        n = 1 << level
        r = v[level] * np.cos(angles[n - 1 : 2 * n - 1])
        table = np.arccos(np.clip(r, -1, 1)) * layout.free(level)
        ucry(qc, table, list(reversed(range(level))), level)
    qc.measure(list(range(layout.bits)), list(reversed(range(layout.bits))))


def mode(p):
    return int(np.argmax(p)) if np.sum(p == np.max(p)) == 1 else None


def adaptive(stream, k):
    """Bonferroni-corrected exact one-sided binomial tests at doubling looks."""
    from scipy.special import bdtr

    cap = len(stream)
    looks = [2**i for i in range(6, cap.bit_length()) if 2**i < cap]
    for n in looks:
        counts = np.bincount(stream[:n], minlength=k)
        b, a = np.sort(counts)[-2:]
        if bdtr(b, int(a + b), 0.5) <= 0.05 / ((k - 1) * len(looks)):
            return counts
    return np.bincount(stream, minlength=k)


def readout(sim, job):
    from qiskit import QuantumCircuit

    width, memory, angles, reference, shots, seed, comparisons = job
    k = len(reference)
    layout = StudyLayout(width, k)
    np.testing.assert_allclose(exact(memory, angles, layout), reference, atol=1e-10, rtol=0)
    full = circuit(memory, angles, layout)
    small = QuantumCircuit(layout.bits, layout.bits)
    emit_compact(small, memory, angles, layout)
    report = {}
    for i, (name, qc) in enumerate((("original", full), ("compact", small))):
        result = sim.run(qc, shots=shots, seed_simulator=seed + i, memory=True).result()
        if not result.success:
            raise RuntimeError(result.status)
        stream = np.fromiter((int(key, 2) for key in result.get_memory()), dtype=int)
        if len(stream) != shots or np.max(stream) >= k:
            raise RuntimeError("Illegal code or incomplete Aer stream")
        counts = np.bincount(stream, minlength=k)
        early = adaptive(stream, k)
        tv = float(abs(counts / shots - reference).sum() / 2)
        bound = math.sqrt((k * math.log(2) + math.log(comparisons / 0.01)) / (2 * shots))
        report[name] = dict(
            width=qc.num_qubits,
            logical_depth=qc.depth(),
            ops=dict(qc.count_ops()),
            counts=counts.tolist(),
            adaptive_counts=early.tolist(),
            seed=seed + i,
            tv=tv,
            bound=bound,
            passed=tv <= bound,
        )
    return report
