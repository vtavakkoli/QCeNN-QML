"""V7.0. Classical token embedding and vocabulary head around a unitary sequence circuit."""
import time

import torch
from torch import nn
from torch.nn import functional as F


VERSION = "qcenn-v7.0.0"


def edges(n):
    """Undirected ring, with no duplicate CZ for a pair."""
    return [(i, (i + 1) % n) for i in range(n if n > 2 else n - 1)]


class QuantumCore(nn.Module):
    """Independent cells until a coherent inter-cell CZ ring and terminal basis change."""

    def __init__(self, cells=4, width=6, layers=30):
        super().__init__()
        if not (2 <= cells and 2 <= width <= 8 and cells * width <= 24 and 1 <= layers <= 128):
            raise ValueError("Require at least two cells, 2..8 wires per cell, <=24 total, 1..128 layers")
        self.cells, self.width, self.layers = cells, width, layers
        self.qubits = cells * width
        self.features = cells * ((1 << width) - 1)
        self.theta = nn.Parameter(torch.randn(layers, cells, width) * 0.13)
        ids = torch.arange(1 << width)
        bits = ((ids[:, None] >> torch.arange(width)) & 1).float()
        self.register_buffer("perm", torch.stack([ids ^ (1 << j) for j in range(width)]),
                             persistent=False)
        self.register_buffer("sign", (2 * bits - 1).T.contiguous(), persistent=False)
        cz = sum(bits[:, j] * bits[:, k] for j, k in edges(width))
        self.register_buffer("phase", 1 - 2 * (cz % 2), persistent=False)
        # Parities of all nonempty subsets of a cell's measured bits.
        self.register_buffer("parity", 1 - 2 * ((bits @ bits[1:].T) % 2), persistent=False)

    def layer(self, s, angles):
        half = angles.unsqueeze(-1) * 0.5
        cos, sin = half.cos(), half.sin()
        for j in range(self.width):
            s = s * cos[..., j, :] + s.index_select(-1, self.perm[j]) * self.sign[j] * sin[..., j, :]
        return s * self.phase

    def forward(self, angles):
        """Exact terminal observables. No sampling or intermediate measurement.

        Input is left padded with all-zero rotations. The CZ ring fixes the
        vacuum. Before the last CZ ring the state factors over cells. Pulling
        a port Z back through H and CZ yields X times each neighbour's Z.
        """
        s = angles.new_zeros(len(angles), self.cells, 1 << self.width)
        s[..., 0] = 1
        for a in angles.unbind(1):
            s = self.layer(s, a)
        for a in self.theta.unbind(0):
            s = self.layer(s, a)
        z = s.square() @ self.parity
        # Masks 1,3,... include bit zero. Other selected bits contribute Z.
        x = (s * s.index_select(-1, self.perm[0])) @ (
            -self.sign[0, :, None] * self.parity[:, ::2])
        neighbours = z[..., :1].roll(1, dims=1)
        if self.cells > 2:
            neighbours = neighbours * z[..., :1].roll(-1, dims=1)
        out = z.clone()
        out[..., ::2] = x * neighbours
        return out.flatten(1)

    @torch.no_grad()
    def circuit(self, angles, measure=True):
        """Compile a single unpadded sequence to one circuit, little-endian wire order."""
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(self.qubits)
        for layer in torch.cat([angles, self.theta]).detach().cpu().tolist():
            for i, row in enumerate(layer):
                start = i * self.width
                for j, angle in enumerate(row):
                    qc.ry(angle, start + j)
                for j, k in edges(self.width):
                    qc.cz(start + j, start + k)
        for i, j in edges(self.cells):
            qc.cz(i * self.width, j * self.width)
        for i in range(self.cells):
            qc.h(i * self.width)
        if measure:
            qc.measure_all()
        return qc

    def from_counts(self, counts):
        """All cell parities from the same terminal bit strings, without postselection."""
        hist = torch.zeros(self.cells, 1 << self.width, dtype=torch.float64)
        total = sum(counts.values())
        if total <= 0:
            raise ValueError("Empty terminal readout")
        for key, n in counts.items():
            value = int(key, 2)
            for i in range(self.cells):
                hist[i, value & ((1 << self.width) - 1)] += n
                value >>= self.width
        return ((hist / total).to(self.parity) @ self.parity).reshape(1, -1)

    @torch.no_grad()
    def measured(self, angles, shots, seed, threads):
        from qiskit import transpile
        from qiskit_aer import AerSimulator

        start = time.perf_counter()
        qc = self.circuit(angles)
        # MPS supports a connected 24-wire circuit without forcing dense storage.
        backend = AerSimulator(method="matrix_product_state", max_parallel_threads=threads,
                               matrix_product_state_truncation_threshold=0.0)
        compiled = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1,
                             seed_transpiler=seed, num_processes=1)
        built = time.perf_counter()
        result = backend.run(compiled, shots=shots, seed_simulator=seed).result()
        if not result.success:
            raise RuntimeError(str(result.status))
        counts = result.get_counts()
        if sum(counts.values()) != shots:
            raise RuntimeError("Incomplete terminal readout")
        return self.from_counts(counts), dict(
            backend="Aer MPS", qubits=compiled.num_qubits, depth=compiled.depth(),
            operations=dict(compiled.count_ops()), seed=seed, shots=shots, accepted_fraction=1.0,
            build_seconds=built-start, execution_seconds=time.perf_counter()-built, counts=dict(counts))


class CircuitLM(nn.Module):
    """No transformer, classical sequence mixer, or embedding-to-output bypass."""

    def __init__(self, vocab, hidden, context=48, cells=4, width=6, layers=30, eps=1e-5):
        super().__init__()
        if not 1 <= context <= 8192:
            raise ValueError("Invalid context")
        self.context, self.eps = context, eps
        self.core = QuantumCore(cells, width, layers)
        self.embedding = nn.Embedding(vocab, hidden).requires_grad_(False)
        self.register_buffer("norm", torch.ones(hidden))
        # One token at a time. No context-dependent preprocessing.
        self.encoder = nn.Linear(hidden, self.core.qubits, bias=False)
        nn.init.normal_(self.encoder.weight, std=0.23 / hidden**0.5)
        self.readout = nn.Linear(self.core.features, hidden, bias=False)

    @torch.no_grad()
    def import_boundaries(self, teacher):
        if not torch.equal(teacher.get_input_embeddings().weight, teacher.get_output_embeddings().weight):
            raise ValueError("V7.0 expects tied SmolLM2 input/output weights")
        self.embedding.weight.copy_(teacher.get_input_embeddings().weight)
        self.norm.copy_(teacher.model.norm.weight)

    def angles(self, ids):
        # -1 is left padding only. Positions are relative to the predicted token.
        x = self.embedding(ids.clamp_min(0))
        x = F.normalize(x, dim=-1) * x.shape[-1]**0.5
        lag = torch.arange(ids.shape[1], 0, -1, device=x.device, dtype=x.dtype)
        a = self.encoder(x).tanh() * (ids >= 0).unsqueeze(-1) * lag.pow(-0.25)[None, :, None]
        return a.unflatten(-1, (self.core.cells, self.core.width))

    def logits(self, features):
        x = self.readout(features)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return F.linear(x * self.norm, self.embedding.weight)

    def forward(self, ids):
        return self.logits(self.core(self.angles(ids[:, -self.context:])))


VERSION_71 = "qcenn-v7.1.0"


class MultiScaleLM(CircuitLM):
    """One RY/CZ layer per lag band. Sum commuting RYs before circuit synthesis."""

    def angles(self, ids):
        # Keep recent tokens separate. Older bands double in width.
        # Right alignment makes padding and single-example decoding equivalent.
        end = ids.shape[1]
        rotations = super().angles(ids)
        groups = []
        lag = 0
        while lag < end:
            stop = min(end, lag + 1 if lag < 8 else lag * 2)
            band = rotations[:, end-stop:end-lag]
            # Additional scaling bounds variance for long bands.
            scale = 1.0 if lag < 8 else (lag / 8) ** -0.25
            groups.append(band.sum(dim=1) * scale)
            lag = stop
        return torch.stack(groups[::-1], dim=1)
