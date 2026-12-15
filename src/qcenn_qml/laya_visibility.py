"""Hybrid typed distillation. Each batch dimension indexes a different circuit."""

import math
from functools import lru_cache

import numpy as np
import torch

from .laya_readout import StudyLayout


def tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float64, device=device)


@lru_cache(maxsize=256)
def free_mask(k, level, device):
    return torch.as_tensor(StudyLayout(8, k).free(level), device=device)


def branches(y):
    """Target upper-child fractions and free-node masses, breadth first."""
    k = y.shape[1]
    bits = (k - 1).bit_length()
    padded = torch.nn.functional.pad(y, (0, 2**bits - k))
    right, weight = [], []
    for level in range(bits):
        n = 2**level
        h = padded.reshape(len(y), n, 2, -1).sum(-1)
        m = h.sum(-1)
        right.append(torch.where(m > 0, h[..., 1] / m.clamp_min(1e-30), 0.5))
        weight.append(m * free_mask(k, level, y.device))
    return torch.cat(right, 1), torch.cat(weight, 1)


def fold(x, k, configs, device):
    # Pad only memory axes. Zero padding contributes cos(0) = 1.
    bits = (k - 1).bit_length()
    size = max(math.ceil((w - bits) / bits) for _, w in configs)
    folded = np.zeros((len(configs), len(x), bits, size))
    cache = {}
    for i, (name, w) in enumerate(configs):
        if name == "no_parity":
            continue
        if w not in cache:
            bins = np.array_split(np.arange(x.shape[1]), w - bits)
            cache[w] = np.tanh(np.stack([x[:, b].sum(1) for b in bins], 1))
        for level, cell in enumerate(StudyLayout(w, k).cells):
            vals = cache[w][:, cell]
            folded[i, :, level, : len(cell)] = (
                0.16 + 0.40 * vals if name in ("original", "direct_kl") else vals / math.sqrt(len(cell))
            )
    return tensor(folded, device)


def node_visibility(memory):
    levels = torch.cos(memory).prod(-1)
    return torch.cat(
        [levels[..., i : i + 1].expand(*levels.shape[:-1], 2**i) for i in range(levels.shape[-1])], -1
    )


def leaves(r, k):
    p = torch.ones_like(r[..., :1])
    for level in range((k - 1).bit_length()):
        n = 2**level
        free = free_mask(k, level, r.device)
        prob = r[..., n - 1 : 2 * n - 1] * free
        p = torch.stack([p * (1 - prob), p * prob], -1).flatten(-2)
    return p[..., :k]


def kl(target, prob):
    """Numerical reporting convention for tiny or zero model mass."""
    return (target * (target.clamp_min(1e-14).log() - prob.clamp_min(1e-14).log())).sum(-1)


def ridge(x, right, mass, vis, penalty):
    # One dual system per node with all widths/variants as simultaneous RHS.
    desired = torch.acos(((1 - 2 * right) / vis.clamp_min(1e-14)).clamp(-1, 1))
    w = mass.T
    weights = w / w.sum(-1, keepdim=True).clamp_min(1e-14)
    center = weights @ x
    bias = (weights.T * desired).sum(1)
    a = (x[None] - center[:, None]) * w.sqrt()[..., None]
    b = ((desired - bias[:, None]) * w.T.sqrt()).permute(2, 1, 0)
    eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
    sol = torch.linalg.solve(a @ a.transpose(1, 2) + penalty * eye, b)
    coef = (a.transpose(1, 2) @ sol).permute(2, 1, 0)
    intercept = bias - (center.T * coef).sum(1)
    return torch.cat([coef, intercept[:, None]], 1)


def predict(x, folded, coef, scale, k):
    memory = folded * scale[:, None, None, None]
    vis = node_visibility(memory)
    angles = (x @ coef[:, :-1] + coef[:, -1:]).clamp(0, math.pi)
    return leaves((1 - vis * angles.cos()) / 2, k), memory, angles, vis


def controls(x, k, params):
    return torch.stack(
        [
            leaves(torch.sigmoid(x @ params["tree"] + params["bias"]), k),
            (x @ params["linear"] + params["offset"]).softmax(-1),
            (torch.tanh(x @ params["hidden"] + params["hb"]) @ params["out"] + params["ob"]).softmax(-1),
        ]
    )


CLASSICAL = ("logistic_tree", "linear_softmax", "mlp", "prior")


def train(x, y, vx, vy, configs, steps, seed, device):
    """Choose ridge and optimization checkpoints strictly on validation cases."""
    torch.manual_seed(seed)
    k, d = y.shape[1], x.shape[1]
    f, vf = (fold(a, k, configs, device) for a in (x, vx))
    x, y, vx, vy = (tensor(t, device) for t in (x, y, vx, vy))
    right, mass = branches(y)
    scale = x.new_ones(len(configs))
    best = x.new_full((len(configs),), math.inf)
    coeff = x.new_zeros(len(configs), d + 1, right.shape[1])
    penalty = scale.clone()
    vis = node_visibility(f)
    for gamma in (0.01, 0.1, 1.0):
        candidate = ridge(x, right, mass, vis, gamma)
        loss = kl(vy, predict(vx, vf, candidate, scale, k)[0]).mean(-1)
        better = loss < best
        penalty = torch.where(better, gamma, penalty)
        coeff = torch.where(better[:, None, None], candidate, coeff)
        best = torch.minimum(loss, best)

    refine = [
        i
        for i, (name, _) in enumerate(configs)
        if name in ("learned", "direct_kl", "normalized_kl", "no_parity")
    ]
    varied = x.new_tensor([configs[i][0] == "learned" for i in refine])
    refine = torch.tensor(refine, dtype=torch.long, device=device)
    slope = coeff[refine].clone().requires_grad_()
    raw = x.new_zeros(len(refine), requires_grad=True)
    tf, tvf = f[refine], vf[refine]

    # Scale in (0, 2), initialized at one. Only the learned arm can change it.
    def alpha():
        return 1 + varied * raw.tanh()

    def init(a, b):
        return torch.nn.Parameter(torch.randn(a, b, dtype=x.dtype, device=device) / math.sqrt(a))

    def zero(b):
        return torch.nn.Parameter(x.new_zeros(b))

    nodes = right.shape[1]
    params = dict(
        tree=init(d, nodes),
        bias=zero(nodes),
        linear=init(d, k),
        offset=zero(k),
        hidden=init(d, 64),
        hb=zero(64),
        out=init(64, k),
        ob=zero(k),
    )
    owners = dict(tree=0, bias=0, linear=1, offset=1, hidden=2, hb=2, out=2, ob=2)
    saved = {key: v.detach().clone() for key, v in params.items()}
    cbest = x.new_full((3,), math.inf)
    opt = torch.optim.Adam([slope, raw, *params.values()], lr=0.015)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        p = predict(x, tf, slope, alpha(), k)[0]
        loss = kl(y, p).mean(-1).sum() + kl(y, controls(x, k, params)).mean(-1).sum()
        loss.backward()
        opt.step()
        if step % 8 and step != steps:
            continue
        with torch.no_grad():
            loss = kl(vy, predict(vx, tvf, slope, alpha(), k)[0]).mean(-1)
            better = loss < best[refine]
            coeff[refine] = torch.where(better[:, None, None], slope, coeff[refine])
            scale[refine] = torch.where(better, alpha(), scale[refine])
            best[refine] = torch.minimum(loss, best[refine])
            score = kl(vy, controls(vx, k, params)).mean(-1)
            for key, v in params.items():
                saved[key] = torch.where((score < cbest)[owners[key]], v, saved[key])
            cbest = torch.minimum(score, cbest)
    result = dict(
        coef=coeff,
        scale=scale,
        validation=best,
        ridge=penalty,
        classical_validation=cbest,
        prior=y.mean(0),
        **saved,
    )
    result = {key: t.detach().cpu().numpy() for key, t in result.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("Nonfinite student checkpoint")
    return result


@torch.no_grad()
def evaluate(x, teacher, configs, weights, device):
    """GPU evaluation of every frozen configuration, including its KL floor."""
    k = teacher.shape[1]
    f = fold(x, k, configs, device)
    x, y = tensor(x, device), tensor(teacher, device)
    model = {name: tensor(v, device) for name, v in weights.items()}
    p, memory, angles, vis = predict(x, f, model["coef"], model["scale"], k)
    target, _ = branches(y)
    projected = torch.maximum((1 - vis.abs()) / 2, torch.minimum(target, (1 + vis.abs()) / 2))
    floor = kl(y, leaves(projected, k))
    probs = torch.cat([p, controls(x, k, model), model["prior"].expand(1, len(x), k)])
    arrays = [v.cpu().numpy() for v in (probs, memory, angles, floor, kl(y, probs))]
    if not all(np.isfinite(a).all() for a in arrays) or not np.allclose(arrays[0].sum(-1), 1):
        raise FloatingPointError("Invalid frozen predictions")
    return arrays
