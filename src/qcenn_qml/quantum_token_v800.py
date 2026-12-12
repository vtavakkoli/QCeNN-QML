"""One coherent next-token circuit. Classical input embeddings, terminal token bits."""
import math

import torch
from torch import nn

VERSION = "qcenn-v8.0.0"


class QuantumToken(nn.Module):
    """Three quarters of a power-of-two vocabulary, including SmolLM2's 49152.

    The simulation contracts each conditional one-wire path. The Qiskit
    implementation emits the gates for *all* paths, with quantum controls.
    """

    def __init__(self, embedding, context=48, controls=4, recent=4):
        super().__init__()
        vocab, width = embedding.shape
        self.bits = (vocab - 1).bit_length()
        if not 2 <= self.bits <= 24 or vocab != 3 << (self.bits - 2):
            raise ValueError("Expected 3 * 2**k token IDs fitting in 24 wires")
        if not 1 <= controls <= min(8, self.bits - 1) or context < 1 or not 1 <= recent <= 32:
            raise ValueError("Invalid control width or context")
        self.vocab, self.context, self.controls = vocab, context, controls
        self.register_buffer("embedding", embedding.detach())
        # Only the input embedding depends on the token ID. Recent lags get
        # separate banks. Earlier tokens share one bank.
        self.recent = recent
        self.encoder = nn.Parameter(torch.zeros(recent + 1, width, self.bits * (1 << controls)))
        self.phase = nn.Parameter(torch.tensor([0.35]*recent + [0.025])[:, None].repeat(1, self.bits))
        self.register_buffer("lookup", None, persistent=False)
        self.final = nn.Parameter(torch.full((self.bits, 1 << controls), math.pi / 2))
        shift = torch.arange(self.bits - 1, -1, -1)
        self.register_buffer("shift", shift, persistent=False)

    @torch.no_grad()
    def bind(self):
        """Freeze a pure lookup table once before inference, independent of prompts."""
        self.eval()
        self.lookup = torch.stack([self.embedding @ bank for bank in self.encoder])
        return self

    def train(self, mode=True):
        if mode:
            self.lookup = None
        return super().train(mode)

    def inputs(self, ids):
        """Project tokens independently. No mixing between sequence positions."""
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.context:
            raise ValueError("Invalid history shape")
        lag = torch.arange(ids.size(1)-1, -1, -1, device=ids.device)
        if self.lookup is not None:
            rows = self.lookup[lag.clamp_max(self.recent), ids.clamp_min(0)]
        else:
            emb = self.embedding[ids.clamp_min(0)]
            banks = []
            if ids.size(1) > self.recent:
                banks.append(emb[:, :-self.recent] @ self.encoder[self.recent])
            n = min(self.recent, ids.size(1))
            recent = torch.bmm(emb[:, -n:].transpose(0, 1), self.encoder[:n].flip(0))
            banks.append(recent.transpose(0, 1))
            rows = torch.cat(banks, 1)
        angles = rows.reshape(*ids.shape, self.bits, -1)
        # A fixed positional scale keeps long contexts from over-rotating.
        scale = (1 + (lag - 3).clamp_min(0) / 8).rsqrt()
        valid = (ids >= 0).unsqueeze(-1)
        return angles * (valid * scale[:, None]).unsqueeze(-1), valid * self.phase[lag.clamp_max(self.recent)]

    def probabilities(self, ids, index=None):
        """Exact P(1 | quantum prefix) for selected or all control values."""
        angles, phase = self.inputs(ids)
        if index is not None:
            angles = angles.gather(-1, index[:, None, :, None].expand(-1, ids.size(1), -1, 1))
            final = self.final.expand(len(ids), -1, -1).gather(-1, index[..., None])
        else:
            final = self.final
        c, s = (angles / 2).cos(), (angles / 2).sin()
        z = torch.polar(torch.ones_like(phase), phase).unsqueeze(-1)
        # RZ up to global phase. Left padding acts as identity.
        a, b = 1., 0.
        for ct, st, zt in zip(c.unbind(1), s.unbind(1), z.unbind(1)):
            a, b = ct*a - st*b, zt*(st*a + ct*b)
        one = (final / 2).sin()*a + (final / 2).cos()*b
        return one.abs().square().clamp(max=1.)

    def forward(self, ids, targets):
        """Exact target log likelihood for classical optimization and diagnostics."""
        prefix = targets[:, None] >> (self.shift + 1)
        index = prefix % (1 << self.controls)
        p = self.probabilities(ids, index).squeeze(-1)
        # Wire 1 is held in zero when wire 0 is one. No invalid IDs.
        p = p.masked_fill((self.shift == self.bits-2) & (prefix == 1), 0.)
        choice = (targets[:, None] >> self.shift) & 1
        return torch.where(choice.bool(), p, 1-p).clamp_min(1e-30).log().sum(1)

    @torch.no_grad()
    def distribution(self, ids):
        """Exact diagnostic, enumerating all valid joint outcomes for one history."""
        if ids.size(0) != 1:
            raise ValueError("One history per distribution")
        tables = self.probabilities(ids)[0]
        mass = tables.new_ones(1)
        for j, table in enumerate(tables):
            p = table[torch.arange(len(mass), device=mass.device) % len(table)]
            if j == 1:
                p[1] = 0.
            mass = torch.stack((mass*(1-p), mass*p), -1).flatten()
            if j == 1:
                mass = mass[:3]
        return mass

    @torch.no_grad()
    def circuit(self, ids, measure=True):
        """Unroll every token gate, with no intermediate observation or reset."""
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate

        if ids.shape[0] != 1:
            raise ValueError("One history per circuit")
        theta, phi = self.inputs(ids)
        theta, phi = theta[0].cpu().tolist(), phi[0].cpu().tolist()
        final = self.final.cpu().tolist()
        qc = QuantumCircuit(self.bits, self.bits if measure else 0)
        for j in range(self.bits):
            controls = list(range(j-1, max(-1, j-self.controls-1), -1))

            def rotate(row):
                if not controls:
                    qc.ry(row[0], j)
                else:
                    angles = [row[0], 0.] if j == 1 else row[:1 << len(controls)]
                    qc.append(UCRYGate(angles), [j, *controls])

            for token, phase in zip(theta, phi):
                rotate(token[j])
                qc.rz(phase[j], j)
            rotate(final[j])
        if measure:
            qc.measure(range(self.bits), list(reversed(range(self.bits))))
        return qc
