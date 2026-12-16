"""Eight-wire fixed-gate study. Use only the development split. No Laya model required."""

import json, hashlib, re
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

N = 8
S = 4096
sim = AerSimulator(method="statevector", max_parallel_threads=1)


def inputs(state, question, b):
    # Signed, normalized hash of canonical bytes and tokens. No fitted weights.
    s = json.dumps(
        dict(state=state, question=question),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    x = np.zeros(128)

    def add(key, scale):
        h = int.from_bytes(
            hashlib.blake2b(key, digest_size=8, person=b"QCLaya40").digest(), "little"
        )
        x[h % 128] += scale if h >> 63 else -scale

    for i in range(len(s)):
        add(b"b:" + s[i : i + 3], 0.25)
    words = [w.lower() for w in re.findall(rb"[A-Za-z0-9_]+|[^\x00-\x7f]+", s)]
    for i, w in enumerate(words):
        add(b"w:" + w, 1)
        if i:
            add(b"p:" + words[i - 1] + b":" + w, 0.7)
    x *= np.pi / max(1, np.linalg.norm(x))
    return np.array([a.sum() for a in np.array_split(x, N - b)])


def spec(k):
    b = (k - 1).bit_length()
    return [
        (g, 2**l - 1, np.arange(2**l) * 2 ** (b - l) + 2 ** (b - l - 1) < k)
        for l, g in enumerate(np.array_split(np.arange(N - b), b))
    ]


def law(x, p, k):
    b = (k - 1).bit_length()
    a = x + p[: N - b]
    prob = np.ones((len(a), 1))
    for g, j, mask in spec(k):
        v = np.cos(a[:, g]).prod(1, keepdims=True)
        theta = p[N - b + j : N - b + j + len(mask)]
        r = (1 - v * np.cos(theta)) * 0.5 * mask
        prob = np.stack([prob * (1 - r), prob * r], axis=-1).reshape(len(x), -1)
    return prob[:, :k]


def multiplex(c, controls, out, angles):
    # Explicit Gray-order synthesis of a real uniformly controlled rotation.
    n = len(angles)
    for i in range(n):
        g = i ^ (i >> 1)
        angle = sum(t * (-1) ** ((j & g).bit_count()) for j, t in enumerate(angles)) / n
        c.ry(float(angle), out)
        if n > 1:
            h = (i + 1) % n
            c.cx(controls[(g ^ h ^ (h >> 1)).bit_length() - 1], out)


def emit(x, p, k):
    # Test-time forward. Data and fixed rotations are physically separate gates.
    b = (k - 1).bit_length()
    c = QuantumCircuit(N, b)
    for j, val in enumerate(x):
        c.ry(float(val), j)
    for j, angle in enumerate(p[: N - b]):
        c.ry(float(angle), j)
    prefix = []
    for level, (g, j, mask) in enumerate(spec(k)):
        for u, v in zip(g, g[1:]):
            c.cx(int(u), int(v))
        out = N - b + level
        multiplex(c, prefix[::-1], out, p[N - b + j : N - b + j + len(mask)] * mask)
        multiplex(
            c,
            prefix[::-1] + [int(g[-1])],
            out,
            np.r_[np.zeros(len(mask)), np.pi * mask],
        )
        prefix.append(out)
    return c, prefix


def decision(q):
    return int(np.argmax(q)) if np.sum(q == np.max(q)) == 1 else -1
