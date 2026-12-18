"""Schema-local angle distillation with a matched nonlinear parity ablation."""

import math

import numpy as np
import torch

from .laya_structured import views
from .laya_visibility import (
    branches,
    fold,
    kl,
    leaves,
    node_visibility,
    predict,
    tensor,
)

HEADS = ("nonlinear_parity", "nonlinear_no_parity", "nonlinear_logistic")


def inputs(old, packed, sizes):
    return {"cached": old, **dict(views(packed, sizes))}


def ridge(x, right, mass, vis, penalty):
    """Weighted dual ridge with a shared input Gram and node-specific centering."""
    desired = torch.acos(((1 - 2 * right) / vis.clamp_min(1.0e-14)).clamp(-1, 1))
    w = mass.T
    weights = w / w.sum(-1, keepdim=True).clamp_min(1.0e-14)
    mean = weights @ x
    bias = (weights.T * desired).sum(1)
    # Center K = XX^T algebraically. Avoid materializing nodes x rows x 5888.
    gram = x @ x.T
    inner = weights @ gram
    centered = gram[None] - inner[:, :, None] - inner[:, None, :] + (inner * weights).sum(1)[:, None, None]
    root = w.sqrt()
    mat = centered * root[:, :, None] * root[:, None, :]
    mat = mat + penalty * torch.eye(len(x), dtype=x.dtype, device=x.device)
    rhs = ((desired - bias[:, None]) * root.T).permute(2, 1, 0)
    dual = torch.cholesky_solve(rhs, torch.linalg.cholesky(mat)) * root[:, :, None]
    dual = dual - weights[:, :, None] * dual.sum(1, keepdim=True)
    coef = (x.T @ dual).permute(2, 1, 0)
    intercept = bias - (mean.T * coef).sum(1)
    return torch.cat((coef, intercept[:, None]), 1)


def linear_search(x, y, vx, vy, widths, device):
    """Select an angle map with the same penalty and width search for each feature family."""
    k = y.shape[1]
    configs = [("normalized", w) for w in widths]
    mem = fold(x, k, configs, device)
    val_mem = fold(vx, k, configs, device)
    x, vx = tensor(x, device), tensor(vx, device)
    right, mass = branches(y)
    vis = node_visibility(mem)
    scales = x.new_ones(len(widths))
    best = None
    for penalty in (0.01, 0.1, 1.0):
        coefs = ridge(x, right, mass, vis, penalty)
        probs = predict(vx, val_mem, coefs, scales, k)[0]
        losses = kl(vy, probs).mean(-1)
        j = int(losses.argmin())
        item = (float(losses[j]), widths[j], penalty, coefs[j].clone())
        if best is None or item[0] < best[0]:
            best = item
    return best


def heads(x, memory, params, k):
    hidden = torch.tanh(x @ params["hidden"] + params["bias"][:, None])
    raw = x @ params["skip"] + params["offset"][:, None] + hidden @ params["out"]
    theta = raw[:2].clamp(0, math.pi)
    parity = node_visibility(memory)
    vis = torch.cat((parity, torch.ones_like(parity)))
    r = torch.cat(((1 - vis * theta.cos()) / 2, raw[2:].sigmoid()))
    return leaves(r, k), theta[0], vis


def fit_heads(x, y, vx, vy, width, penalty, first, steps, seed, device):
    """Three separate residual networks, identical sizes and full-batch update budgets."""
    torch.manual_seed(seed)
    k, d = y.shape[1], x.shape[1]
    cfg = [("normalized", width)]
    mem, vmem = (fold(a, k, cfg, device) for a in (x, vx))
    x, vx = tensor(x, device), tensor(vx, device)
    right, mass = branches(y)
    plain = ridge(x, right, mass, torch.ones_like(right)[None], penalty)[0]
    # The logistic link has slope 1/4 at zero. Match the angle-link slope at pi/2.
    logistic = 2 * plain
    logistic[-1] -= math.pi
    initial = torch.stack([first, plain, logistic])
    hidden = torch.randn(d, 64, dtype=x.dtype, device=device) / math.sqrt(d)
    params = dict(
        skip=initial[:, :-1].clone(),
        offset=initial[:, -1].clone(),
        hidden=hidden.repeat(3, 1, 1),
        bias=x.new_zeros(3, 64),
        out=x.new_zeros(3, 64, first.shape[1]),
    )
    opt = torch.optim.Adam([p.requires_grad_() for p in params.values()], lr=0.003)
    saved = {key: p.detach().clone() for key, p in params.items()}
    best = x.new_full((3,), math.inf)
    epochs = torch.zeros(3, device=device, dtype=torch.long)
    for step in range(steps + 1):
        if step:
            opt.zero_grad(set_to_none=True)
            probs = heads(x, mem, params, k)[0]
            kl(y, probs).mean(1).sum().backward()
            opt.step()
        if step % 8 and step != steps:
            continue
        with torch.no_grad():
            loss = kl(vy, heads(vx, vmem, params, k)[0]).mean(1)
            improve = loss < best
            for key, p in params.items():
                saved[key] = torch.where(improve.view(3, *([1] * (p.ndim - 1))), p, saved[key])
            epochs = torch.where(improve, step, epochs)
            best = torch.minimum(best, loss)
    return dict(**saved, head_steps=epochs, head_validation=best)


def semantic_fit(x, y, vx, vy):
    # Frozen embedding + classical multi-output dual ridge on centered log probabilities.
    target = y.clamp_min(1e-6).log()
    centered = x - x.mean(0)
    best = None
    for gamma in (0.01, 0.1, 1.0):
        gram = centered @ centered.T + gamma * torch.eye(len(x), dtype=x.dtype, device=x.device)
        slope = centered.T @ torch.cholesky_solve(target - target.mean(0), torch.linalg.cholesky(gram))
        bias = target.mean(0) - x.mean(0) @ slope
        loss = float(kl(vy, (vx @ slope + bias).softmax(-1)).mean())
        if best is None or loss < best[0]:
            best = (loss, gamma, slope, bias)
    return best


def fit(features, target, validation, cfg, seed, device):
    train = ~validation
    y, vy = tensor(target[train], device), tensor(target[validation], device)
    xmap = inputs(features["old"], features["packed"], cfg["sizes"])
    model = {"prior": y.mean(0)}
    scores = {}
    for name, x in xmap.items():
        score, w, gamma, coef = linear_search(x[train], y, x[validation], vy, cfg["widths"], device)
        scores[name] = dict(kl=score, width=w, penalty=gamma, features=x.shape[1])
        model["coef_" + name] = coef
    chosen = min((n for n in scores if n.startswith("full_")), key=lambda n: scores[n]["kl"])
    x = xmap[chosen]
    best = scores[chosen]
    model.update(
        fit_heads(
            x[train],
            y,
            x[validation],
            vy,
            best["width"],
            best["penalty"],
            model["coef_" + chosen],
            cfg["steps"],
            seed,
            device,
        )
    )
    metadata = dict(
        views=scores,
        chosen=chosen,
        head_steps=model["head_steps"].tolist(),
        validation_kl=dict(zip(HEADS, model["head_validation"].tolist(), strict=True)),
        parameters_per_head=sum(model[k][0].numel() for k in ("skip", "offset", "hidden", "bias", "out")),
    )
    if "semantic" in features:
        e = features["semantic"]
        loss, gamma, model["semantic_w"], model["semantic_b"] = semantic_fit(
            tensor(e[train], device), y, tensor(e[validation], device), vy
        )
        metadata["semantic"] = dict(kl=loss, penalty=gamma)
    arrays = {key: t.detach().cpu().numpy() for key, t in model.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("Invalid training result")
    return arrays, metadata


@torch.no_grad()
def evaluate(features, teacher, cfg, arrays, metadata, device):
    k = teacher.shape[1]
    t = tensor(teacher, device)
    weights = {n: tensor(v, device) for n, v in arrays.items()}
    xmap = inputs(features["old"], features["packed"], cfg["sizes"])
    probs = {}
    for name, x in xmap.items():
        w = metadata["views"][name]["width"]
        mem = fold(x, k, [("normalized", w)], device)
        probs[name] = predict(tensor(x, device), mem, weights["coef_" + name][None], t.new_ones(1), k)[0][0]
    chosen = metadata["chosen"]
    probs["selected_linear"] = probs[chosen]
    width = metadata["views"][chosen]["width"]
    x = xmap[chosen]
    mem = fold(x, k, [("normalized", width)], device)
    p, angles, vis = heads(tensor(x, device), mem, weights, k)
    probs.update(zip(HEADS, p, strict=True))
    if "semantic" in features:
        e = tensor(features["semantic"], device)
        probs["minilm_classical"] = (e @ weights["semantic_w"] + weights["semantic_b"]).softmax(-1)
    probs["prior"] = weights["prior"].expand(len(t), k)
    right, _ = branches(t)
    projected = torch.clamp(right, min=(1 - vis[0].abs()) / 2, max=(1 + vis[0].abs()) / 2)
    floor = kl(t, leaves(projected, k))
    pred = torch.stack(list(probs.values()))
    values = dict(probabilities=pred, kl=kl(t, pred), floor=floor, angles=angles, memory=mem[0])
    out = {n: v.cpu().numpy() for n, v in values.items()}
    if not all(np.isfinite(v).all() for v in out.values()) or not np.allclose(
        out["probabilities"].sum(-1), 1
    ):
        raise FloatingPointError("Invalid frozen output")
    return dict(**out, names=np.array(list(probs)), width=width)
