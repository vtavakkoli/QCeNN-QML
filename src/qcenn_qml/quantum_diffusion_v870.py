"""V8.7. Four coherent cells, a diffusion coupling layer and native ID readout.

Torch evaluates the same marginal as the 32-wire circuit without materializing
2**32 amplitudes. Both training controls reuse the identical token features.
"""
import math

import torch
from torch import nn

VERSION = "qcenn-v8.7.0"
VOCAB = 49152
MODES = ("quantum", "dephased", "direct")
# Physical order keeps each cell contiguous for the MPS simulation.
REGISTERS = {name: [8*i+j for i in range(4) for j in indices]
             for name, indices in [("memory", (0, 1)), ("context", (2,)),
                                   ("diffusion", (3,)), ("output", range(4, 8))]}
LINKS = ((0, 1), (2, 3), (1, 2))


def conditional_tree(theta):
    """Four most-significant-bit-first choices per nibble."""
    mass = theta.new_ones(*theta.shape[:-1], 1)
    for j in range(4):
        half = theta[..., 2**j-1:2**(j+1)-1] * .5
        mass = torch.stack((mass * half.cos().square(), mass * half.sin().square()), -1).flatten(-2)
    return mass


def bit_masses(one):
    return torch.stack((1-one, one), -1)


class QuantumDiffusion87(nn.Module):
    qubits = 32
    vocab = VOCAB

    def __init__(self, tokens, block=14, mode="quantum"):
        super().__init__()
        if mode not in MODES or not 1 <= block <= 64:
            raise ValueError("Invalid mode or block size")
        if not tokens or len(set(tokens)) != len(tokens) or min(tokens) < 0 or max(tokens) >= VOCAB:
            raise ValueError("Invalid training token IDs")
        self.block, self.mode = block, mode
        # All IDs carry a unique eight-digit base-4 code. Add a learned residual
        # only for IDs observed during training. Neither path masks the output.
        self.width = len(tokens) + 8
        digits = (torch.arange(VOCAB)[:, None] >> (2*torch.arange(8))) & 3
        self.register_buffer("digits", (digits.float()-1.5)*.05, persistent=False)
        remap = torch.zeros(VOCAB, dtype=torch.long)
        remap[tokens] = torch.arange(8, self.width)
        self.register_buffer("remap", remap, persistent=False)
        b, n = block, self.width
        self.word = nn.Parameter(torch.randn(n, b*60)*.015)
        self.visible = nn.Parameter(torch.randn(n, b*60)*.01)
        self.prior = nn.Parameter(torch.zeros(b, 4, 15))
        self.time = nn.Parameter(torch.zeros(b+1, 4, 15))
        self.upload = nn.Parameter(torch.randn(n, 8)*.21)
        self.initial = nn.Parameter(torch.randn(3, 4, 2)*.3)
        self.final = nn.Parameter(torch.randn(b, 4, 2)*.42)
        self.context = nn.Parameter(torch.randn(n, b*4)*.1)
        self.reveal = nn.Parameter(torch.randn(n, b*4)*.08)
        self.interaction = nn.Parameter(torch.randn(b, 4, 4)*.6 + math.pi/2)
        self.noise = nn.Parameter(torch.randn(b+1, 4)*.25)
        self.denoise = nn.Parameter(torch.tensor([.18, 2.92]).repeat(b, 4, 1))
        self.coupling = nn.Parameter(torch.randn(b, 4, 15)*1.25)
        # 1100..1111 as the first nibble would exceed 49151.
        mask = torch.ones(4, 15)
        mask[0, 2] = 0
        self.register_buffer("legal", mask, persistent=False)
        basis = (torch.arange(16)[:, None] >> torch.arange(4)) & 1
        coupled = basis.clone()
        for u, v in LINKS:
            coupled[:, v] ^= coupled[:, u]
        self.register_buffer("basis", basis, persistent=False)
        self.register_buffer("routes", coupled, persistent=False)

    def inputs(self, x, y):
        """x and y are right padded with -1. Every unobserved answer slot is -1."""
        if x.ndim != 2 or y.shape != (len(x), self.block) or x.size(1) == 0:
            raise ValueError("Invalid prompt or answer width")
        for t in (x, y):
            if t.dtype != torch.long or bool(((t < -1) | (t >= VOCAB)).any()):
                raise ValueError("Invalid token ID")
        dtype = self.word.dtype
        dist = (x >= 0).flip(1).cumsum(1).flip(1) - 1
        weight = (.99 ** dist.to(dtype)) * (x >= 0)
        # Upload the earlier prompt, the penultimate four and the final four tokens.
        group = (2 - dist.clamp_min(0)//4).clamp_min(0)
        prompt = self.word.new_zeros(len(x), 3*self.width)
        prompt.scatter_add_(1, group*self.width + self.remap[x.clamp_min(0)], weight)
        prompt = prompt.view(len(x), 3, -1)
        answer = self.word.new_zeros(len(x), self.width)
        pos = torch.linspace(.7, 1.3, self.block, device=x.device, dtype=dtype)
        answer.scatter_add_(1, self.remap[y.clamp_min(0)], pos * (y >= 0))
        # Index zero is temporary scratch space for scatter_add of unseen IDs.
        code = self.digits[x.clamp_min(0)] * weight.unsqueeze(-1)
        prompt[:, :, :8] = 0
        prompt[:, :, :8].scatter_add_(1, group.unsqueeze(-1).expand_as(code), code)
        answer[:, :8] = (self.digits[y.clamp_min(0)] * (pos * (y >= 0)).unsqueeze(-1)).sum(1)
        return prompt, answer, (y == -1).sum(1)

    def angles(self, x, y):
        prompt, answer, step = self.inputs(x, y)
        p = prompt.sum(1)
        m = (prompt @ self.upload).view(len(x), 3, 4, 2) + self.initial
        c = (p @ self.context + .2*(answer @ self.reveal)).view(len(x), self.block, 4, 1)
        d = self.denoise + self.noise[step, None, :, None]
        # Token-local affine contributions are classical gate preparation.
        logits = (p @ self.word + .15*(answer @ self.visible)).view(len(x), self.block, 4, 15)
        logits = logits + self.prior + self.time[step, None]
        offset = torch.stack((-self.coupling, self.coupling), -2)
        if self.mode == "direct":
            offset = offset * 0
        z = logits.unsqueeze(-2) + offset
        # Finite logits give strictly positive probabilities on the legal tree.
        tree = 2 * torch.atan(torch.exp(.5*z.clamp(-24, 24))) * self.legal[:, None, :]
        return m, c + self.interaction, d, tree

    def rotate(self, state, angles):
        """Pair basis index is 2*m1 + m0. Dephasing removes interference after each gate."""
        c, s = (angles/2).cos(), (angles/2).sin()
        if self.mode == "dephased":
            c, s = c.square(), s.square()
        for j in range(2):
            a, b = c[..., j, None], s[..., j, None]
            x0, x1, x2, x3 = state.split(1, -1)
            t = b if self.mode == "dephased" else -b
            if j == 0:
                state = torch.cat((a*x0+t*x1, b*x0+a*x1, a*x2+t*x3, b*x2+a*x3), -1)
            else:
                state = torch.cat((a*x0+t*x2, a*x1+t*x3, b*x0+a*x2, b*x1+a*x3), -1)
        return state

    def distribution(self, params, disable=None):
        m, c, d, tree = params
        if disable not in (None, "memory", "context", "links", "diffusion"):
            raise ValueError("Unknown intervention")
        state = m.new_zeros(len(m), 4, 4)
        state[..., 0] = 1
        if disable != "memory":
            for k in range(3):
                state = self.rotate(state, m[:, k])[..., [0, 3, 2, 1]]  # CX m0 -> m1
            state = self.rotate(state[:, None], self.final)
        else:
            state = state[:, None]
        memory = state if self.mode == "dephased" else state.square()
        context = (memory * (c/2).sin().square()).sum(-1)
        if disable == "context":
            context = context * 0
        one = (bit_masses(context) * (d/2).sin().square()).sum(-1)
        if disable == "diffusion":
            one = one * 0
        # Trace the memory and context wires. Only diagonal diffusion probabilities
        # enter the remaining CX permutation and controlled output gates.
        mass = torch.where(self.basis.bool(), one.unsqueeze(-2), (1-one).unsqueeze(-2)).prod(-1)
        routes = self.basis if disable == "links" else self.routes
        return mass, conditional_tree(tree), routes

    def forward(self, x, y, disable=None):
        return self.distribution(self.angles(x, y), disable)

    @staticmethod
    def likelihood(dist, gold):
        mass, bank, routes = dist
        if gold.shape != mass.shape[:-1] or bool(((gold < 0) | (gold >= VOCAB)).any()):
            raise ValueError("Invalid gold IDs")
        idx = (gold[..., None] >> torch.arange(12, -1, -4, device=gold.device)) & 15
        values = bank.gather(-1, idx[..., None, None].expand(*idx.shape, 2, 1)).squeeze(-1)
        prob = mass
        for j in range(4):
            prob = prob * values[..., j, :].index_select(-1, routes[:, j])
        return prob.sum(-1)

    def loss(self, x, y, gold, disable=None):
        mask = (gold >= 0) & (y == -1)
        if not bool(mask.any()) or bool((gold < -1).any()):
            raise ValueError("Need masked targets")
        p = self.likelihood(self(x, y, disable), gold.clamp_min(0))
        return -p[mask].clamp_min(1e-30).log().mean()

    @staticmethod
    def full(dist):
        """Exact 49,152-way marginal. Use small batches when enumerating."""
        mass, bank, routes = dist
        pieces = [bank[..., j, :, :].index_select(-2, routes[:, j]) for j in range(4)]
        left = (pieces[0][..., :12, None] * pieces[1].unsqueeze(-2)).flatten(-2)
        right = (pieces[2].unsqueeze(-1) * pieces[3].unsqueeze(-2)).flatten(-2)
        return ((left * mass.unsqueeze(-1)).transpose(-2, -1) @ right).flatten(-2)

    @torch.no_grad()
    def generate(self, x, rounds=4, seed=870, engine="mode", disable=None, shots=256, threads=1):
        if rounds < 1 or engine not in ("mode", "sample", "aer"):
            raise ValueError("Invalid decoder")
        if engine == "aer" and (len(x) != 1 or disable or self.mode != "quantum"):
            raise ValueError("Aer requires one quantum prompt without interventions")
        y = torch.full((len(x), self.block), -1, dtype=torch.long, device=x.device)
        rng = torch.Generator(device=x.device).manual_seed(seed)
        rounds = min(rounds, self.block)
        order = torch.rand(y.shape, generator=rng, device=y.device).argsort(1)*rounds//self.block
        for k in range(rounds):
            now = order == k
            if engine == "aer":
                slots = now[0].nonzero().flatten().tolist()
                measured = self.measure(x, y, slots, shots, seed+k, threads)
                y[now] = torch.tensor(measured, device=x.device)
                continue
            mass, bank, routes = self(x, y, disable)
            mass, bank = mass[now], bank[now]
            ids = []
            for a, b in zip(mass.split(64), bank.split(64)):
                p = self.full((a, b, routes))
                ids.append(p.argmax(-1) if engine == "mode" else
                           torch.multinomial(p, 1, generator=rng).squeeze(-1))
            y[now] = torch.cat(ids)
        return y

    @torch.no_grad()
    def circuit(self, x, y, slot, measure=True):
        """One masked position. Wire 4 of each cell emits its highest bit."""
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate
        if self.mode != "quantum" or len(x) != 1 or not 0 <= slot < self.block or y[0, slot] != -1:
            raise ValueError("Provide one quantum prompt and a masked position")
        m, c, d, tree = self.angles(x, y)
        qc = QuantumCircuit(32, 16 if measure else 0)
        for i in range(4):
            q = 8*i
            for k in range(3):
                qc.ry(m[0, k, i, 0].item(), q)
                qc.ry(m[0, k, i, 1].item(), q+1)
                qc.cx(q, q+1)
            qc.ry(self.final[slot, i, 0].item(), q)
            qc.ry(self.final[slot, i, 1].item(), q+1)
            qc.append(UCRYGate(c[0, slot, i].tolist()), [q+2, q, q+1])
            qc.append(UCRYGate(d[0, slot, i].tolist()), [q+3, q+2])
        for u, v in LINKS:
            qc.cx(8*u+3, 8*v+3)
        for i in range(4):
            q = 8*i + 4
            for j in range(4):
                t = tree[0, slot, i, :, 2**j-1:2**(j+1)-1].flatten().tolist()
                qc.append(UCRYGate(t), [q+j, *reversed(range(q, q+j)), q-1])
        if measure:
            qc.measure(REGISTERS["output"], list(reversed(range(16))))
        return qc

    @staticmethod
    def simulator(threads):
        from qiskit_aer import AerSimulator
        return AerSimulator(method="matrix_product_state", max_parallel_threads=threads,
                            matrix_product_state_truncation_threshold=0.0,
                            mps_sample_measure_algorithm="mps_apply_measure")

    @staticmethod
    def compile(qc):
        from qiskit import transpile
        return transpile(qc, basis_gates=["ry", "cx"], optimization_level=0, num_processes=1)

    def measure(self, x, y, slots, shots, seed, threads):
        if shots < 1 or threads < 1:
            raise ValueError("Positive shots and threads required")
        circuits = [self.circuit(x, y, j) for j in slots]
        result = self.simulator(threads).run(self.compile(circuits), shots=shots,
                                             seed_simulator=seed).result()
        out = []
        for i in range(len(slots)):
            counts = result.get_counts(i).int_outcomes()
            if sum(counts.values()) != shots or max(counts) >= VOCAB:
                raise RuntimeError("Invalid circuit output")
            out.append(min(counts, key=lambda token: (-counts[token], token)))
        return out
