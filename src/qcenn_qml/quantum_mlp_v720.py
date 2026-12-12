"""One token-local feed-forward replacement with a 24-wire circuit and fitted boundaries."""
import torch
from torch import nn
from .quantum_core_v700 import QuantumCore


class Skip(nn.Module):
    def forward(self, hidden):
        return torch.zeros_like(hidden)


class QuantumMLP(nn.Module):
    def __init__(self, hidden, classical=False):
        super().__init__()
        self.classical = classical
        self.core = QuantumCore(4, 6, 2)
        self.register_buffer("center", torch.zeros(hidden))
        self.register_buffer("directions", torch.zeros(hidden, 24))
        self.register_buffer("weight", torch.zeros(self.core.features, hidden))
        self.register_buffer("bias", torch.zeros(hidden))
        self.measurement = None
        self.traces = []

    def angles(self, x):
        return ((x - self.center) @ self.directions).atan().reshape(-1, 1, 4, 6)

    def features(self, x):
        angles = self.angles(x)
        if self.classical:
            # Same fitted input directions and 252 output features. Independent
            # product-state parities with no entanglers or trainable gate layers.
            means = angles.flatten(1).reshape(-1, 4, 6).sin()
            parities = means.new_ones(*means.shape[:-1], 1)
            for column in means.unbind(-1):
                parities = torch.cat([parities, parities * column[..., None]], dim=-1)
            return parities[..., 1:].flatten(1)
        if self.measurement is None:
            return self.core(angles)
        shots, seed, threads = self.measurement
        rows = []
        for a in angles:
            obs, trace = self.core.measured(a, shots, seed + len(self.traces), threads)
            self.traces.append(trace)
            rows.append(obs)
        return torch.cat(rows)

    def forward(self, hidden):
        flat = hidden.reshape(-1, hidden.shape[-1]).float()
        y = torch.cat([self.features(x) @ self.weight + self.bias for x in flat.split(2048)])
        return y.reshape_as(hidden).to(hidden.dtype)

    @torch.no_grad()
    def fit(self, x, y, ridge):
        """Regularized reduced-rank regression identifies predictive input directions."""
        self.center.copy_(x.mean(0))
        mean_y = y.mean(0)
        if not self.classical:
            cov = x.T @ x / len(x) - self.center[:, None] * self.center
            cross = x.T @ y / len(x) - self.center[:, None] * mean_y
            cov.diagonal().add_(ridge * cov.diagonal().mean().clamp_min(1e-6))
            root = torch.linalg.cholesky(cov)
            whitened = torch.linalg.solve_triangular(root, cross, upper=False)
            left, _, _ = torch.svd_lowrank(whitened, q=32, niter=4)
            self.directions.copy_(torch.linalg.solve_triangular(root.T, left[:, :24], upper=True))
        z = torch.cat([self.features(part) for part in x.split(2048)])
        mean_z = z.mean(0)
        z -= mean_z
        gram = z.T @ z
        gram.diagonal().add_(ridge * gram.diagonal().mean().clamp_min(1e-6))
        self.weight.copy_(torch.linalg.solve(gram, z.T @ y))
        self.bias.copy_(mean_y - mean_z @ self.weight)
