"""V6.8 full-prefix RY tree with token-conditioned, commuting gate banks."""
import torch
from torch import nn
from torch.nn import functional as F

from .quantum_decoder_v650 import QuantumDecoder


VERSION = "qcenn-v6.8.0"


class ResponseDecoder(QuantumDecoder):
    """Retain the 24-block memory circuit and re-encode history at readout."""

    def __init__(self, vocab, qubits, bank_size, *, layers=24, depth=4):
        super().__init__(vocab, qubits, layers, depth)
        if not 1 <= bank_size <= vocab:
            raise ValueError("Invalid rotation bank size")
        self.bank_size = bank_size
        self.register_buffer("token_index", torch.zeros(vocab, dtype=torch.long))
        self.tree = nn.Parameter(torch.zeros((1 << self.bits) - 1))
        # Row zero means that the token has no additional rotation.
        self.rotations = nn.Parameter(torch.zeros(5 * bank_size + 1, self.bits * (1 << depth)))

    @classmethod
    @torch.no_grad()
    def upgrade(cls, base, train, bank_size):
        """Transfer all memory gates. Use training targets alone to seed the new tree."""
        ids = train["ids"]
        lag = torch.arange(ids.shape[1] - 1, -1, -1)
        valid = lag < train["lengths"][:, None]
        frequency = torch.bincount(ids[valid], minlength=base.vocab)
        size = min(bank_size, int(frequency.count_nonzero()))
        model = cls(base.vocab, base.qubits, size, layers=base.layers, depth=base.depth)
        for name in ("token_angles", "layer_angles", "head"):
            getattr(model, name).copy_(getattr(base, name))
        common = torch.argsort(frequency, descending=True, stable=True)[:size]
        model.token_index[common] = torch.arange(1, size + 1)
        # Center the inherited memory controls about the new tree initialization.
        model.bias.copy_(-0.5 * model.head.sum(-1))
        counts = torch.bincount(train["gold"], minlength=1 << model.bits).double()
        counts[:base.vocab] += 0.02 * len(train["gold"]) / base.vocab
        for bit in reversed(range(model.bits)):
            children = counts.reshape(-1, 2)
            counts = children.sum(-1)
            angles = 2 * torch.atan2(children[:, 1].sqrt(), children[:, 0].sqrt())
            model.tree[(1 << bit) - 1:(2 << bit) - 1].copy_(angles)
        return model.to(base.bias.device)

    def history_rotations(self, ids, lengths=None):
        # RY gates on the same target with identical controls commute. Fuse
        # their coefficients for both simulation and full circuit synthesis.
        lag = torch.arange(ids.shape[1] - 1, -1, -1, device=ids.device)
        group = torch.where(lag >= 8, 4, lag.clamp_max(3))
        index = self.token_index[ids]
        active = index != 0
        if lengths is not None:
            active = active & (lag < lengths[:, None])
        rows = torch.where(active, index + group * self.bank_size, 0)
        scale = (lag + 1).to(self.rotations.dtype).rsqrt()
        summed = F.embedding_bag(rows, self.rotations, mode="sum", padding_idx=0,
                                 per_sample_weights=scale.expand_as(rows).contiguous())
        return summed.reshape(len(ids), self.bits, 1 << self.depth)

    def bit_angle(self, j, prefix, offsets=None):
        if offsets is None:
            raise ValueError("V6.8 readout requires the history rotations")
        idx = prefix & ((1 << self.depth) - 1)
        rows = offsets[:, j].expand(len(prefix), -1)
        extra = rows.gather(1, idx.reshape(len(prefix), -1)).reshape_as(prefix)
        angle = self.tree[(1 << j) - 1 + prefix] + self.bias[j, idx] + extra
        angle = angle[..., None] + self.head[j, idx] @ self.basis_bits.T
        allowed = ((prefix * 2 + 1) << (self.bits - j - 1)) < self.vocab
        return torch.where(allowed[..., None], angle, 0.0)

    def forward(self, ids, targets, *, history_lengths=None):
        state = self.decode_state(self.encode(ids, history_lengths=history_lengths))
        return self.logprob(state, targets, self.history_rotations(ids, history_lengths))

    def readout_tables(self, ids):
        history = torch.as_tensor(ids, device=self.bias.device)[None]
        offsets = self.history_rotations(history)[0] + self.bias
        tables = []
        for j in range(self.bits):
            prefix = torch.arange(1 << j, device=self.bias.device)
            table = self.tree[(1 << j) - 1 + prefix] + offsets[j, prefix % (1 << self.depth)]
            tables.append(table.detach().cpu().numpy())
        return tables, self.bits
