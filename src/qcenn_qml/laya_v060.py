"""Small-register Laya specialist. Hybrid angle fitting, terminal quantum readout."""
from dataclasses import dataclass

import numpy as np

from .laya_encoding import ucry

VERSION = "qcenn-laya-v0.6.0"


@dataclass(frozen=True)
class Layout:
    width: int
    labels: int

    def __post_init__(self):
        if not 24 <= self.width <= 32 or not 2 <= self.labels <= 16:
            raise ValueError("Expected 24..32 logical qubits and 2..16 labels")

    @property
    def bits(self):
        return (self.labels - 1).bit_length()

    @property
    def cells(self):
        return np.array_split(np.arange(self.width - self.bits), self.bits)

    def free(self, level):
        # Contiguous, big-endian label codes. If the high child is empty
        # the answer bit stays zero, even when its memory parity is odd.
        half = 1 << (self.bits - level - 1)
        return (2 * np.arange(1 << level) + 1) * half < self.labels


def memory_angles(features, layout):
    # Fold all hashed input coordinates into the memory RY encoders.
    # A small offset keeps zero-valued input bins physically active.
    bins = np.array_split(np.arange(features.shape[-1]), layout.width - layout.bits)
    pooled = np.stack([features[..., b].sum(axis=-1) for b in bins], axis=-1)
    return 0.16 + 0.40 * np.tanh(pooled)


def visibility(memory, layout):
    # E[(-1)^parity] of independent RY preparations; each cell is used once.
    return np.stack([np.cos(memory[..., c]).prod(axis=-1) for c in layout.cells], axis=-1)


def tree_targets(target, layout, vis):
    padded = np.pad(target, ((0, 0), (0, (1 << layout.bits) - layout.labels)))
    angles = []
    masses = []
    for level in range(layout.bits):
        halves = padded.reshape(len(target), 1 << level, 2, -1).sum(axis=-1)
        mass = halves.sum(axis=-1)
        right = np.divide(halves[..., 1], mass, out=np.full_like(mass, .5), where=mass > 0)
        # Invert the cell's reachable Born probability; clipping projects
        # unreachable soft targets to the nearest physically possible angle.
        angles.append(np.arccos(np.clip((1 - 2 * right) / vis[:, level, None], -1, 1)))
        masses.append(mass * layout.free(level))
    return np.concatenate(angles, axis=1), np.concatenate(masses, axis=1)


def fit(features, target, layout, ridge, device):
    """Solve weighted ridge per live tree node, leaving its bias unpenalized."""
    vis = visibility(memory_angles(features, layout), layout)
    desired, masses = tree_targets(target, layout, vis)
    coef = np.zeros((features.shape[1] + 1, desired.shape[1]))
    for j in np.flatnonzero(masses.sum(axis=0) > 0):
        w = masses[:, j]
        center = np.average(features, axis=0, weights=w)
        bias = np.average(desired[:, j], weights=w)
        x = (features - center) * np.sqrt(w[:, None])
        y = (desired[:, j] - bias) * np.sqrt(w)
        # The dual system is smaller when pilot cases are few.
        dual = x.shape[0] < x.shape[1]
        if device == "cpu":
            a = x if dual else x.T
            mat = a @ a.T + ridge * np.eye(len(a))
            sol = np.linalg.solve(mat, y if dual else a @ y)
            slope = x.T @ sol if dual else sol
        else:
            import torch
            tx = torch.as_tensor(x, device=device)
            ty = torch.as_tensor(y, device=device)
            a = tx if dual else tx.T
            mat = a @ a.T + ridge * torch.eye(len(a), dtype=a.dtype, device=device)
            sol = torch.linalg.solve(mat, ty if dual else a @ ty)
            slope = (tx.T @ sol if dual else sol).cpu().numpy()
        coef[:-1, j] = slope
        coef[-1, j] = bias - center @ slope
    return coef


def bind(features, coef, layout):
    memory = memory_angles(features, layout)
    angles = np.clip(features @ coef[:-1] + coef[-1], 0, np.pi)
    return memory, angles


def exact(memory, angles, layout):
    vis = visibility(memory, layout)
    p = np.ones(angles.shape[:-1] + (1,))
    for level in range(layout.bits):
        n = 1 << level
        theta = angles[..., n-1:2*n-1]
        right = layout.free(level) * (1 - vis[..., level, None] * np.cos(theta)) / 2
        p = np.stack((p * (1-right), p * right), axis=-1).reshape(p.shape[:-1] + (2*n,))
    return p[..., :layout.labels]


def sample(memory, angles, layout, shots, rng):
    """Exact terminal-count simulation by sampling diagonal memory controls.

    The memory wires only control permutations/rotations after preparation.
    Distinct memory strings are orthogonal and traced out at final readout.
    Sampling them first is exact for this circuit family. Never allocate 2**width.
    """
    prefix = np.zeros(shots, dtype=np.int64)
    for level, cell in enumerate(layout.cells):
        measured = rng.random((shots, len(cell))) < np.sin(memory[cell] / 2)**2
        odd = np.logical_xor.reduce(measured, axis=1)
        right = rng.random(shots) < np.sin(angles[(1 << level) - 1 + prefix] / 2)**2
        bit = layout.free(level)[prefix] & (right ^ odd)
        prefix = 2 * prefix + bit
    return np.bincount(prefix, minlength=layout.labels)


def circuit(memory, angles, layout):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(layout.width, layout.bits)
    emit_gates(qc, memory, angles, layout)
    return qc


def emit_gates(qc, memory, angles, layout):
    # Interleave each cell and its answer bit to shorten the MPS bonds.
    offset = 0
    outputs = []
    for level, cell in enumerate(layout.cells):
        wires = list(range(offset, offset + len(cell)))
        out = wires[-1] + 1
        for wire, theta in zip(wires, memory[cell], strict=True):
            qc.ry(float(theta), wire)
        for left, right in zip(wires, wires[1:]):
            qc.cx(left, right)
        n = 1 << level
        free = layout.free(level)
        prefix = outputs[::-1]
        ucry(qc, angles[n-1:2*n-1] * free, prefix, out)
        # Add pi for an odd cell only on reachable two-child branches.
        ucry(qc, np.r_[np.zeros(n), np.pi * free], prefix + [wires[-1]], out)
        outputs.append(out)
        offset = out + 1
    qc.measure(outputs, list(reversed(range(layout.bits))))


def aer_counts(simulator, memory, angles, layout, shots, seed):
    qc = circuit(memory, angles, layout)
    result = simulator.run(qc, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    raw = np.zeros(1 << layout.bits, dtype=np.int64)
    for key, value in result.get_counts().items():
        raw[int(key, 2)] += value
    if raw.sum() != shots or raw[layout.labels:].any():
        raise RuntimeError("Aer shot accounting or illegal label")
    return raw[:layout.labels], {"width": qc.num_qubits, "depth": qc.depth(),
                               "operations": dict(qc.count_ops())}
