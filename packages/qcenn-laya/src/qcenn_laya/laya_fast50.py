"""Laya multiple-choice distillation using the v0.6.0 terminal decision circuit."""
from dataclasses import dataclass
import hashlib
from types import SimpleNamespace
import unicodedata

import numpy as np

from .laya_encoding import canonical, encode
from .laya_v060 import Layout, exact, memory_angles, visibility

TASKS = ("mmlu-pro", "piqa", "mmmlu-de", "mmlu-redux-ok", "ceval", "supergpqa")
CONFIG = SimpleNamespace(features=256, blocks=1, max_bytes=131072)
TEACHER_REV = "4d97aac55f30519d9a992818523e81cd33eedc94"


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def question_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def teacher_input(row):
    letters = [chr(65+i) for i in range(len(row["choices"]))]
    state = row["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in zip(letters, row["choices"]))
    question = {"type": "choice", "instructions": "Select the letter of the correct answer.",
                "criteria": {k: "Option " + k for k in letters}}
    return state, {"answer": question}


def cohort(items, task, limit=50):
    if len(items) < limit:
        raise ValueError(f"{task}: need {limit} labelled questions, got {len(items)}")
    rows = []
    for item in items[:limit]:
        q, choices, gold = item["question"], item["choices"], item["gold"]
        if (not isinstance(q, str) or not q.strip() or not 2 <= len(choices) <= 16
                or any(not isinstance(c, str) or not c.strip() for c in choices)
                or type(gold) is not int or not 0 <= gold < len(choices)):
            raise ValueError(f"Invalid labelled multiple-choice item in {task}")
        rows.append(dict(task=task, id=str(item["id"]), question=q, choices=list(choices), gold=gold))
    if len({r["id"] for r in rows}) != limit or len({question_key(r["question"]) for r in rows}) != limit:
        raise ValueError(f"Duplicate ID or question in {task}")
    return rows


@dataclass
class Features:
    memory_input: np.ndarray
    nodes: np.ndarray
    count: int

    def cell(self, width):
        layout = Layout(width, self.count)
        memory = memory_angles(self.memory_input, layout)
        return layout, memory, visibility(memory, layout)


def features(row):
    def vector(text):
        return encode(text, {}, CONFIG)[1].astype(float)
    q = vector(row["question"])
    options = np.stack([vector(c) for c in row["choices"]])
    # Include question/option lexical interactions in both model families.
    opt = np.concatenate((options, options * q * 8), axis=1)
    n = len(opt)
    bits = (n-1).bit_length()
    nodes = []
    for level in range(bits):
        size = 1 << (bits-level)
        for prefix in range(1 << level):
            lo = prefix * size
            mid = lo + size//2
            if mid < n:
                nodes.append(opt[mid:lo+size].mean(0) - opt[lo:mid].mean(0))
            else:
                nodes.append(np.zeros(opt.shape[1]))
    return Features(q + options.mean(0), np.stack(nodes), n)


def branch_data(f, width):
    layout, memory, vis = f.cell(width)
    sizes = 1 << (layout.bits - np.arange(layout.bits))
    node_sizes = np.repeat(sizes, 1 << np.arange(layout.bits))
    begin = np.concatenate([np.arange(1 << j)*size for j, size in enumerate(sizes)])
    middle = begin + node_sizes//2
    end = np.minimum(begin + node_sizes, f.count)
    prior = np.clip((end-middle) / np.maximum(1, end-begin), 0, 1)
    visibility_by_node = np.repeat(vis, 1 << np.arange(layout.bits))
    return layout, memory, begin, middle, end, prior, visibility_by_node


def transform(prob, vis, quantum):
    if quantum:
        return np.arccos(np.clip((1-2*prob)/vis, -1, 1))
    p = np.clip(prob, 1e-5, 1-1e-5)
    return np.log(p/(1-p))


def design(fs, ys, width, quantum):
    xx, yy, ww = [], [], []
    for f, target in zip(fs, ys, strict=True):
        _, _, lo, mid, end, prior, vis = branch_data(f, width)
        free = mid < end
        cdf = np.r_[0., np.cumsum(target)]
        mass = cdf[end[free]] - cdf[lo[free]]
        right = (cdf[end[free]]-cdf[mid[free]]) / np.maximum(mass, 1e-14)
        xx.append(f.nodes[free])
        yy.append(transform(right, vis[free], quantum) - transform(prior[free], vis[free], quantum))
        ww.append(mass)
    x, y, w = np.concatenate(xx), np.concatenate(yy), np.concatenate(ww)
    center, bias = np.average(x, axis=0, weights=w), np.average(y, weights=w)
    xw = (x-center)*np.sqrt(w[:, None])
    return xw.T @ xw, xw.T @ ((y-bias)*np.sqrt(w)), center, bias


def predict(f, width, coef, quantum):
    layout, memory, _, middle, end, prior, vis = branch_data(f, width)
    offset = f.nodes @ coef[:-1] + coef[-1]
    theta = offset + transform(prior, vis, quantum)
    if quantum:
        angles = np.clip(theta, 0, np.pi)
        return exact(memory, angles, layout), (memory, angles, layout)
    splits = np.where(middle < end, 1/(1+np.exp(-np.clip(theta, -40, 40))), 0.)
    p = np.ones(1)
    for level in range(layout.bits):
        n = 1 << level
        r = splits[n-1:2*n-1]
        p = np.stack((p*(1-r), p*r), axis=-1).ravel()
    return p[:f.count], None


def fit_family(train, train_y, valid, valid_y, widths, quantum):
    best = None
    history = []
    for width in widths:
        gram, rhs, center, bias = design(train, train_y, width, quantum)
        for ridge in (.01, .1, 1.):
            slope = np.linalg.solve(gram + ridge*np.eye(len(rhs)), rhs)
            coef = np.r_[slope, bias-center@slope]
            preds = [predict(f, width, coef, quantum)[0] for f in valid]
            ce = float(np.mean([-y @ np.log(p.clip(1e-14)) for y, p in zip(valid_y, preds, strict=True)]))
            if not np.isfinite(ce):
                raise ValueError("Nonfinite validation cross-entropy")
            history.append(dict(width=width if quantum else None, ridge=ridge, validation_ce=ce))
            if best is None or ce < best[0]:
                best = (ce, width, coef)
    return best[1], best[2], history


def prediction(scores):
    a = np.asarray(scores)
    winners = np.flatnonzero(np.isclose(a, a.max(), rtol=0., atol=1e-12))
    return int(winners[0]) if len(winners) == 1 else None
