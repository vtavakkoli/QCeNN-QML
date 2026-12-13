"""V8.3 conditional masked LM with position-dependent token rotations.

Each token contributes independent RY gates to the memory layers and
directly to the output register. Commuting rotations are fused for speed.
The output distribution marginalizes the unobserved memory register.
"""
import math
import torch
from torch import nn
from .quantum_diffusion_v810 import MASK, PAD

VERSION = "qcenn-v8.3.0"


class PositionDenoiser(nn.Module):
    def __init__(self, embedding, context=48, block=4, memory=4, layers=3,
                 controls=3, entangle=True, direct=True, routed=False):
        super().__init__()
        self.vocab, width = embedding.shape
        self.bits = (self.vocab - 1).bit_length()
        if self.bits < 2 or self.vocab != 3 << (self.bits - 2) or self.bits > 16:
            raise ValueError("Expected 3 * 2**k token IDs")
        if not (3 <= memory <= 8 and 1 <= controls < self.bits and controls <= 4
                and 1 <= layers <= 16 and 1 <= context <= 512 and 1 <= block <= 32):
            raise ValueError("Invalid circuit dimensions")
        self.memory, self.context, self.block = memory, context, block
        self.layers, self.controls = layers, controls
        self.entangle, self.direct = entangle, direct
        self.qubits = memory + self.bits
        self.register_buffer("embedding", embedding.detach().float())
        # Fixed by target slot, never computed from another token's content.
        if routed and not direct:
            raise ValueError("Memory routing requires direct gates")
        self.routed = routed
        self.direct_width = self.bits * (2 if routed else 1)
        channels = layers * memory + self.direct_width
        self.projection = nn.Parameter(torch.randn(block, width, channels) * .10)
        self.route = nn.Parameter(torch.randn(block, context + block, channels) * .075)
        self.offset = nn.Parameter(torch.zeros(block, channels))
        if routed:
            # Balance the two initial routes. No source-word or task labels.
            with torch.no_grad():
                self.offset[:, (layers - 1) * memory] = math.pi / 2
        self.noise = nn.Parameter(torch.zeros(block + 1, channels))
        self.prefix = nn.Parameter(torch.full((self.bits, 1 << controls), math.pi / 2))
        self.readout = nn.Parameter(torch.randn(self.bits, memory) * .13)
        self.register_buffer("lookup", None, persistent=False)
        z = torch.arange(1 << memory)
        basis = ((z[:, None] >> torch.arange(memory)) & 1).float()
        self.register_buffer("basis", basis, persistent=False)
        self.register_buffer("flip", z ^ (1 << torch.arange(memory)[:, None]), persistent=False)
        perm = z.clone()
        for u in reversed(range(memory)):
            perm = perm ^ (((perm >> u) & 1) << ((u + 1) % memory))
        self.register_buffer("ring", perm, persistent=False)

    def train(self, mode=True):
        if mode:
            self.lookup = None
        return super().train(mode)

    @torch.no_grad()
    def bind(self):
        self.eval()
        # Avoid a large lookup table on long blocks.
        if self.block * self.vocab * self.projection.shape[-1] <= 32_000_000:
            self.lookup = self.embedding @ self.projection
        return self

    def angles(self, ids, target):
        if ids.ndim != 2 or ids.shape[1] != self.context + self.block or target.shape != (len(ids),):
            raise ValueError("Expected prompt, answer block and target position")
        if bool(((ids < PAD) | (ids >= self.vocab)).any()) or bool(((target < 0) | (target >= self.block)).any()):
            raise ValueError("Invalid token or target")
        answer = ids[:, self.context:]
        if bool((answer.gather(1, target[:, None]) != MASK).any()):
            raise ValueError("Target must be masked")
        safe = ids.clamp_min(0)
        local = (torch.bmm(self.embedding[safe], self.projection[target])
                 if self.lookup is None else self.lookup[target[:, None], safe])
        # Each summand is a token-local rotation with a static coefficient.
        contributions = (local * self.route[target]).masked_fill((ids < 0)[..., None], 0.)
        noise_level = (answer == MASK).sum(1)
        theta = self.offset[target] + self.noise[noise_level] + contributions.sum(1)
        mem, skip = theta.split([self.memory * self.layers, self.direct_width], dim=1)
        return mem.reshape(len(ids), self.layers, self.memory), skip if self.direct else skip * 0

    def encode(self, ids, target):
        mem, skip = self.angles(ids, target)
        state = mem.new_zeros(len(ids), 1 << self.memory)
        state[:, 0] = 1
        c, s = (mem / 2).cos(), (mem / 2).sin()
        for layer in range(self.layers):
            for j in range(self.memory):
                flipped = state.index_select(1, self.flip[j]) * (2 * self.basis[:, j] - 1)
                state = state * c[:, layer, j, None] + flipped * s[:, layer, j, None]
            if self.entangle:
                state = state[:, self.ring]
        # Sufficient statistics for the terminal output distribution.
        # Output gates never change the address, so memory coherences drop out.
        return torch.cat((state.square(), skip), dim=-1)

    def components(self, encoded):
        mass, skip = encoded.split([1 << self.memory, self.direct_width], dim=-1)
        shifts = self.readout @ self.basis.T
        if self.routed:
            # Branch on the low memory bit, without an intermediate measurement.
            a, b = skip.chunk(2, dim=-1)
            offset = torch.where(self.basis[:, 0].bool(), b[..., None], a[..., None])
        else:
            offset = skip[..., None]
        return mass, offset + shifts

    def logprob(self, encoded, gold):
        if gold.shape != (len(encoded),) or bool(((gold < 0) | (gold >= self.vocab)).any()):
            raise ValueError("Invalid target IDs")
        mass, base = self.components(encoded)
        shift = torch.arange(self.bits - 1, -1, -1, device=gold.device)
        bits = (gold[:, None] >> shift) & 1
        ix = (gold[:, None] >> (shift + 1)) & ((1 << self.controls) - 1)
        angle = base + self.prefix[torch.arange(self.bits, device=gold.device), ix][..., None]
        angle = angle.masked_fill(((shift == self.bits - 2) & (ix == 1))[..., None], 0.)
        amp = torch.where(bits[..., None].bool(), (angle / 2).sin(), (angle / 2).cos())
        return (mass * amp.square().prod(1)).sum(-1).clamp_min(1e-30).log()

    def forward(self, ids, target, gold):
        return self.logprob(self.encode(ids, target), gold)

    def branches(self, mass, base, j, prefix):
        ix = prefix & ((1 << self.controls) - 1)
        angle = base[:, None, j, :] + self.prefix[j, ix][..., None]
        if j == 1:
            angle = angle.masked_fill((prefix == 1)[..., None], 0.)
        c, s = (angle / 2).cos(), (angle / 2).sin()
        return torch.stack((mass * c.square(), mass * s.square()), 2).flatten(1, 2)

    @torch.no_grad()
    def beam(self, encoded, width=16):
        if not 1 <= width <= 256:
            raise ValueError("Invalid beam width")
        mass, base = self.components(encoded)
        mass = mass[:, None]
        prefix = torch.zeros(len(mass), 1, device=mass.device, dtype=torch.long)
        for j in range(self.bits):
            mass = self.branches(mass, base, j, prefix)
            codes = (prefix[..., None] * 2 + torch.arange(2, device=mass.device)).flatten(1)
            valid_max = (self.vocab - 1) >> (self.bits - 1 - j)
            score = mass.sum(-1).masked_fill(codes > valid_max, -1.)
            keep = score.topk(min(width, score.shape[1], valid_max + 1), dim=1).indices
            prefix = codes.gather(1, keep)
            mass = mass.gather(1, keep[..., None].expand(-1, -1, mass.shape[-1]))
        return prefix[:, 0], mass[:, 0].sum(-1).clamp_min(1e-30).log()

    @torch.no_grad()
    def sample(self, encoded, generator):
        mass, base = self.components(encoded)
        prefix = torch.zeros(len(mass), 1, device=mass.device, dtype=torch.long)
        for j in range(self.bits):
            children = self.branches(mass[:, None], base, j, prefix)
            bit = torch.multinomial(children.sum(-1), 1, generator=generator)
            mass = children[torch.arange(len(mass), device=mass.device), bit[:, 0]]
            mass = mass / mass.sum(-1, keepdim=True)
            prefix = 2 * prefix + bit
        return prefix[:, 0], self.logprob(encoded, prefix[:, 0])

    @torch.no_grad()
    def circuit(self, ids, target, measure=True):
        """One coherent position query, with output bit zero most significant."""
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate

        if len(ids) != 1:
            raise ValueError("One query per circuit")
        mem, skip = self.angles(ids, target)
        qc = QuantumCircuit(self.qubits, self.bits if measure else 0)
        for angles in mem[0].tolist():
            for j, angle in enumerate(angles):
                qc.ry(angle, j)
            if self.entangle:
                for j in range(self.memory):
                    qc.cx(j, (j + 1) % self.memory)
        for j in range(self.bits):
            out = self.memory + j
            k = min(j, self.controls)
            ctrl = list(range(out - 1, out - k - 1, -1))
            table = (self.prefix[j, :1 << k] + skip[0, j]).tolist()
            if j == 1:
                table[1] = 0.  # Prefix 11 lies outside the vocabulary.
            if k:
                qc.append(UCRYGate(table), [out, *ctrl])
            else:
                qc.ry(table[0], out)
            if self.routed:
                delta = float(skip[0, j + self.bits] - skip[0, j])
                if j == 1:
                    qc.append(UCRYGate([0., 0., delta, 0.]), [out, out - 1, 0])
                else:
                    qc.cry(delta, 0, out)
            for u, angle in enumerate(self.readout[j].tolist()):
                if j == 1:
                    qc.append(UCRYGate([0., 0., angle, 0.]), [out, out - 1, u])
                else:
                    qc.cry(angle, u, out)
        if measure:
            qc.measure(range(self.memory, self.qubits), list(reversed(range(self.bits))))
        return qc
