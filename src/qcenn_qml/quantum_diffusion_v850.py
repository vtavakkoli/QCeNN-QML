"""V8.5 masked denoiser with a coherent source address and free generation.

Orthogonal address paths contribute probabilities, even when they emit the
same token. The training contraction never enumerates the vocabulary.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .quantum_diffusion_v810 import MASK, PAD

VERSION = "qcenn-v8.5.0"


class AddressDenoiser(nn.Module):
    def __init__(self, embedding, *, context=48, block=4, memory=4, controls=1,
                 eos=2, copy=True):
        super().__init__()
        self.vocab, width = embedding.shape
        self.bits = (self.vocab - 1).bit_length()
        if not 2 <= self.bits <= 16 or self.vocab != 3 << (self.bits - 2):
            raise ValueError("Expected 3 * 2**k token IDs")
        if not (3 <= memory <= 8 and 1 <= controls <= min(3, self.bits - 1)
                and 1 <= context <= 512 and 1 <= block <= 32 and 0 <= eos < self.vocab):
            raise ValueError("Invalid address, output or context dimensions")
        self.memory, self.context, self.block = memory, context, block
        self.controls, self.eos, self.copy = controls, eos, copy
        self.qubits = memory + self.bits
        self.size = 1 << memory
        # One RY per prefix node in the address tree, then one per output bit.
        channels = self.size - 1 + self.bits
        self.register_buffer("embedding", embedding.detach().float())
        self.projection = nn.Parameter(torch.randn(block, width, channels) * .04)
        self.route = nn.Parameter(torch.randn(block, context + block, channels) * .04)
        self.offset = nn.Parameter(torch.full((block, channels), math.pi / 2))
        self.noise = nn.Parameter(torch.zeros(block + 1, channels))
        self.prefix = nn.Parameter(torch.zeros(self.bits, 1 << controls))
        self.register_buffer("lookup", None, persistent=False)
        self.register_buffer("shifts", torch.arange(self.bits - 1, -1, -1), persistent=False)

    def train(self, mode=True):
        if mode:
            self.lookup = None
        return super().train(mode)

    @torch.no_grad()
    def bind(self):
        self.eval()
        if self.block * self.vocab * self.projection.shape[-1] <= 24_000_000:
            self.lookup = self.embedding @ self.projection
        return self

    def inputs(self, ids, target):
        if ids.ndim != 2 or ids.shape[1] != self.context + self.block or target.shape != (len(ids),):
            raise ValueError("Expected a fixed history and one target slot per row")
        if bool(((ids < PAD) | (ids >= self.vocab)).any()) or bool(((target < 0) | (target >= self.block)).any()):
            raise ValueError("Input outside vocabulary or block")
        answer = ids[:, self.context:]
        if bool((answer.gather(1, target[:, None]) != MASK).any()):
            raise ValueError("Target must be masked")
        safe = ids.clamp_min(0)
        if self.lookup is None:
            # One projection per target slot, shared across the batch.
            b, n = ids.shape
            w = self.projection.transpose(0, 1).flatten(1)
            local = (self.embedding[safe] @ w).reshape(b, n, self.block, -1)
            local = local.gather(2, target[:, None, None, None].expand(b, n, 1, local.size(-1))).squeeze(2)
        else:
            local = self.lookup[target[:, None], safe]
        rotation = (local * self.route[target]).masked_fill((ids < 0)[..., None], 0.)
        theta = self.offset[target] + self.noise[(answer == MASK).sum(1)] + rotation.sum(1)
        # Address zero generates. Positive d loads history[-d]. Padding,
        # missing addresses and EOS also generate, so stopping must be learned.
        recent = ids[:, :self.context].flip(1)[:, :self.size - 1]
        source = F.pad(recent, (1, self.size - 1 - recent.size(1)), value=PAD)
        source = source.masked_fill((source < 0) | (source == self.eos), PAD)
        if not self.copy:
            source = torch.full_like(source, PAD)
        return theta[:, :self.size - 1], theta[:, -self.bits:], source

    def encode(self, ids, target):
        tree, gen, source = self.inputs(ids, target)
        mass = tree.new_ones(len(ids), 1)
        for j in range(self.memory):
            half = tree[:, (1 << j) - 1:(2 << j) - 1] / 2
            mass = torch.stack((mass * half.cos().square(), mass * half.sin().square()), 2).flatten(1)
        # Token IDs are exactly representable in float32. Keeping a single
        # tensor permits expansion for independent reference shots.
        return torch.cat((mass, gen, source.to(mass.dtype)), 1)

    def unpack(self, encoded):
        mass, gen, source = encoded.split([self.size, self.bits, self.size], dim=1)
        source = source.long()
        return (mass * (source < 0)).sum(1), gen, source, mass.masked_fill(source < 0, 0.)

    def logprob(self, encoded, gold):
        if gold.shape != (len(encoded),) or bool(((gold < 0) | (gold >= self.vocab)).any()):
            raise ValueError("Invalid target IDs")
        free, gen, source, mass = self.unpack(encoded)
        ix = (gold[:, None] >> (self.shifts + 1)) & ((1 << self.controls) - 1)
        angle = gen + self.prefix[torch.arange(self.bits, device=gen.device), ix]
        angle = angle.masked_fill((self.shifts == self.bits - 2) & (ix == 1), 0.)
        bit = ((gold[:, None] >> self.shifts) & 1).bool()
        amp = torch.where(bit, (angle / 2).sin(), (angle / 2).cos())
        copied = (mass * (source == gold[:, None])).sum(1)
        return (copied + free * amp.square().prod(1)).clamp_min(1e-30).log()

    def forward(self, ids, target, gold):
        return self.logprob(self.encode(ids, target), gold)

    def split_free(self, free, gen, j, prefix):
        angle = gen[:, j, None] + self.prefix[j, prefix & ((1 << self.controls) - 1)]
        if j == 1:
            angle = angle.masked_fill(prefix == 1, 0.)
        return torch.stack((free * (angle / 2).cos().square(),
                            free * (angle / 2).sin().square()), 2).flatten(1)

    @torch.no_grad()
    def beam(self, encoded, width=16):
        if not 1 <= width <= 256:
            raise ValueError("Invalid beam width")
        free, gen, source, mass = self.unpack(encoded)
        free = free[:, None]
        prefix = torch.zeros_like(free, dtype=torch.long)
        for j in range(self.bits):
            free = self.split_free(free, gen, j, prefix)
            codes = (prefix[..., None] * 2 + torch.arange(2, device=gen.device)).flatten(1)
            shift = self.bits - j - 1
            same = (source[:, None] >> shift) == codes[..., None]
            prob = free + (same * mass[:, None]).sum(-1)
            limit = (self.vocab - 1) >> shift
            prob = prob.masked_fill(codes > limit, -1.)
            keep = prob.topk(min(width, prob.size(1), limit + 1), dim=1).indices
            prefix = codes.gather(1, keep)
            free = free.gather(1, keep)
        y = prefix[:, 0]
        return y, self.logprob(encoded, y)

    @torch.no_grad()
    def sample(self, encoded, generator):
        # Equivalent marginal to measuring only the output. The exported
        # circuit never measures an address or uses classical feed-forward.
        _, gen, source, _ = self.unpack(encoded)
        addr = torch.multinomial(encoded[:, :self.size], 1, generator=generator)
        selected = source.gather(1, addr)[:, 0]
        prefix = torch.zeros_like(addr)
        for j in range(self.bits):
            probs = self.split_free(torch.ones_like(gen[:, :1]), gen, j, prefix)
            prefix = 2 * prefix + torch.multinomial(probs, 1, generator=generator)
        y = torch.where(selected >= 0, selected, prefix[:, 0])
        return y, self.logprob(encoded, y)

    @torch.no_grad()
    def circuit(self, ids, target, measure=True):
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate
        if len(ids) != 1:
            raise ValueError("One query per circuit")
        tree, gen, source = self.inputs(ids, target)
        qc = QuantumCircuit(self.qubits, self.bits if measure else 0)
        qc.ry(float(tree[0, 0]), 0)
        for j in range(1, self.memory):
            table = tree[0, (1 << j) - 1:(2 << j) - 1]
            qc.append(UCRYGate(table.tolist()), [j, *reversed(range(j))])
        for j in range(self.bits):
            out = self.memory + j
            k = min(j, self.controls)
            ctrl = list(range(out - 1, out - k - 1, -1)) + list(reversed(range(self.memory)))
            gen_table = gen[0, j] + self.prefix[j, :1 << k]
            copied = ((source[0, :, None] >> (self.bits - j - 1)) & 1).to(gen.dtype) * math.pi
            table = torch.where(source[0, :, None] >= 0, copied, gen_table[None])
            if j == 1:
                table[:, 1] = 0.
            qc.append(UCRYGate(table.flatten().tolist()), [out, *ctrl])
        if measure:
            qc.measure(range(self.memory, self.qubits), list(reversed(range(self.bits))))
        return qc
