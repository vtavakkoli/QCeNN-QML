"""Small V8.6 masked sentence generator with coherent token addressing.

The alphabet at each position is learned from training tokens. The model
never stores prompts or sequences. The only post-measurement operation is
a fixed address-to-token lookup, also available as a coherent ID load.
"""
import math
import torch
from torch import nn

VERSION = "qcenn-v8.6.0-sentence"


def alphabet(prompts, answers, eos):
    """Build both vocabularies from training rows alone. Reserve zero for unknown input."""
    if not answers or len(prompts) != len(answers) or any(not row or row[-1] != eos for row in answers):
        raise ValueError("Each prompt needs an answer ending in EOS")
    vocab = sorted(set(x for row in prompts + answers for x in row))
    n = max(map(len, answers))
    endings = {row[-2] for row in answers if len(row) > 1}
    slots = [sorted({row[i] for row in answers if i < len(row)} | endings | {eos}) for i in range(n)]
    return dict(vocab=vocab, slots=slots, eos=eos)


class SentenceDenoiser(nn.Module):
    def __init__(self, vocab, slots, eos):
        super().__init__()
        self.block = len(slots)
        self.eos = eos
        self.vocab = {token: i + 1 for i, token in enumerate(vocab)}
        if not vocab or len(self.vocab) != len(vocab) or min(vocab) < 0 or not slots:
            raise ValueError("Expected distinct non-negative token IDs and at least one slot")
        if any(eos not in s or len(s) != len(set(s)) or not set(s).issubset(self.vocab) for s in slots):
            raise ValueError("Empty or duplicate alphabet")
        self.bits = max(1, (max(map(len, slots))-1).bit_length())
        if self.bits > 10 or not 1 <= self.block <= 64:
            raise ValueError("Use the full V8.6 model for a larger alphabet or block")
        size = 1 << self.bits
        self.size = size
        # Unused leaves have exactly zero mass. A node with no right
        # descendant always performs the identity on the next qubit.
        leaves = torch.full((self.block, size), -1, dtype=torch.long)
        for i, row in enumerate(slots):
            leaves[i, :len(row)] = torch.tensor(row)
        self.register_buffer("leaves", leaves, persistent=False)
        valid = (leaves >= 0).float()
        mask, initial = [], []
        for j in range(self.bits):
            count = valid.reshape(self.block, 1 << j, 2, -1).sum(-1)
            mask.append(count[...,1] > 0)
            initial.append(2 * torch.atan2(count[...,1].sqrt(), count[...,0].sqrt()))
        self.register_buffer("active", torch.cat(mask, 1), persistent=False)
        self.bias = nn.Parameter(torch.cat(initial, 1))
        n = len(vocab) + 1
        self.routes = 4
        self.prompt = nn.Parameter(torch.randn(n, self.block*(size-1)*self.routes)*.025)
        self.router = nn.Parameter(torch.randn(n, self.block*(self.routes-1))*.12)
        self.routing_bias = nn.Parameter(torch.full((self.block,self.routes-1),math.pi/2))
        self.answer = nn.Parameter(torch.randn(n, self.block*(size-1))*.005)
        self.noise = nn.Parameter(torch.zeros(self.block+1, self.block, size-1))
        remap = torch.zeros(max(vocab)+1,dtype=torch.long)
        remap[vocab] = torch.arange(1,n)
        self.register_buffer("remap", remap, persistent=False)

    def features(self, ids, prompt=False):
        valid = (ids >= 0) & (ids < len(self.remap))
        ix = self.remap[ids.clamp(0, len(self.remap)-1)].masked_fill(~valid, 0)
        x = self.bias.new_zeros(len(ids),len(self.vocab)+1)
        # A fixed taper distinguishes order. Right padding never changes a prompt.
        weights = (ix > 0).to(x.dtype)
        if prompt:
            distance = (ids >= 0).to(x.dtype).flip(1).cumsum(1).flip(1) - 1
            weights = weights * (.99 ** distance)
        else:
            weights = weights * torch.linspace(.7, 1.3, self.block, device=x.device, dtype=x.dtype)
        x.scatter_add_(1, ix, weights)
        return x

    def angles(self, prompts, visible):
        if visible.shape != (len(prompts), self.block):
            raise ValueError("Wrong block width")
        # Only masked slots are scored. A known answer cannot supervise itself.
        x = self.features(prompts, prompt=True)
        p = (x @ self.prompt).reshape(len(x),self.block,self.routes,-1)
        route = (x @ self.router).reshape(len(x),self.block,-1) + self.routing_bias
        a = self.features(visible) @ self.answer
        noise = self.noise[(visible < 0).sum(1)]
        table = p + (.15*a.reshape(len(x),self.block,-1) + self.bias + noise).unsqueeze(2)
        return route, table*self.active[:,None,:]

    def probabilities(self, params):
        route, table = params
        return (self.tree(route, 2).unsqueeze(-1) * self.tree(table, self.bits)).sum(2)

    def tree(self, theta, bits):
        mass = theta.new_ones(*theta.shape[:-1], 1)
        for j in range(bits):
            half = theta[..., (1 << j)-1:(2 << j)-1] / 2
            mass = torch.stack((mass*half.cos().square(),mass*half.sin().square()),-1).flatten(-2)
        return mass

    def loss(self, prompts, answers, visible):
        supervised = (answers >= 0) & (visible < 0)
        valid = (answers[..., None] == self.leaves) & (answers[...,None] >= 0)
        if not bool(supervised.any()) or not bool(valid.any(-1)[supervised].all()):
            raise ValueError("Missing or unsupported targets")
        probs = self.probabilities(self.angles(prompts,visible))
        return -(probs * valid).sum(-1)[supervised].clamp_min(1e-30).log().mean()

    @torch.no_grad()
    def generate(self, prompts, engine="mode", rounds=4, seed=860):
        if engine not in ("mode","sample") or rounds < 1:
            raise ValueError("Invalid decoder")
        g = torch.Generator(device=prompts.device).manual_seed(seed)
        y = torch.full((len(prompts),self.block),-1,dtype=torch.long,device=prompts.device)
        ranks = torch.rand(y.shape,device=y.device,generator=g).argsort(1)
        for step in range(min(rounds,self.block)):
            probs = self.probabilities(self.angles(prompts, y))
            if engine == "mode":
                ix = probs.argmax(-1)
            else:
                ix = torch.multinomial(probs.flatten(0,1),1,generator=g).reshape(y.shape)
            chosen = self.leaves[torch.arange(self.block,device=y.device),ix]
            now = (ranks*min(rounds,self.block)//self.block == step)
            y = torch.where(now,chosen,y)
        return y

    @torch.no_grad()
    def circuit(self, prompts, visible, slot, measure=True, native=False):
        """One masked position, with the most significant tree decisions made first."""
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import UCRYGate

        if len(prompts) != 1 or not 0 <= slot < self.block or visible[0, slot] >= 0:
            raise ValueError("Provide one prompt and a masked position")
        route, table = self.angles(prompts, visible)
        r, bank = route[0, slot], table[0, slot]
        n = self.bits + 2
        width = 16 if native else self.bits
        qc = QuantumCircuit(n + (16 if native else 0), width if measure else 0)
        qc.ry(r[0].item(), 0)
        qc.append(UCRYGate(r[1:].tolist()), [1, 0])
        for j in range(self.bits):
            angles = bank[:, (1 << j)-1:(2 << j)-1].flatten().tolist()
            qc.append(UCRYGate(angles), [2+j, *reversed(range(2+j))])
        # Qiskit lists the least significant control first.
        outputs = list(reversed(range(2, n)))
        if native:
            tokens = self.leaves[slot].clamp_min(0)
            if tokens.max() >= (1 << 16):
                raise ValueError("Token outside the native register")
            for bit in range(16):
                values = ((tokens >> bit) & 1).tolist()
                qc.append(UCRYGate([math.pi*v for v in values]), [n+bit, *outputs])
            outputs = list(range(n, n+16))
        if measure:
            qc.measure(outputs, list(range(width)))
        return qc

    @torch.no_grad()
    def aer_generate(self, prompts, shots=256, rounds=4, seed=860, threads=1):
        """Recompute angles on the partially revealed block at every round."""
        from qiskit import transpile
        from qiskit_aer import AerSimulator

        if len(prompts) != 1 or min(shots, rounds, threads) < 1:
            raise ValueError("Aer requires one prompt and positive shots, rounds and threads")
        backend = AerSimulator(method="statevector", max_parallel_threads=threads)
        g = torch.Generator(device=prompts.device).manual_seed(seed)
        y = torch.full((1,self.block), -1, device=prompts.device, dtype=torch.long)
        ranks = torch.rand(y.shape, device=y.device, generator=g).argsort(1)
        schedule = ranks[0] * min(rounds, self.block) // self.block
        trace = []
        for step in range(min(rounds, self.block)):
            pos = (schedule == step).nonzero().flatten().tolist()
            circuits = [self.circuit(prompts, y, j) for j in pos]
            compiled = transpile(circuits, basis_gates=["ry","cx"], optimization_level=0, num_processes=1)
            result = backend.run(compiled, shots=shots, seed_simulator=seed+step).result()
            for i,j in enumerate(pos):
                counts = result.get_counts(i).int_outcomes()
                if sum(counts.values()) != shots or any(self.leaves[j,k] < 0 for k in counts):
                    raise RuntimeError("Invalid circuit measurement")
                ix = min(counts, key=lambda k: (-counts[k], k))
                y[0,j] = self.leaves[j,ix]
                trace.append(dict(step=step, slot=j, address=ix, counts=counts))
        return y, trace
