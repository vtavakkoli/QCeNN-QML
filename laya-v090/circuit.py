"""Quantum inference. The circuit uses no trained host inference map or mid-circuit decisions."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from model import W, D, S, apply
from scipy.linalg import hadamard


def gray(i):
    return i ^ (i >> 1)


tables = {}
for l in range(W):
    n = 2**l
    mat = hadamard(n)[[gray(i) for i in range(n)]] / n
    tables[l] = mat, [(gray(i) ^ gray((i + 1) % n)).bit_length() - 1 for i in range(n)]


def loader(x):
    """Signed real amplitude preparation by uniformly controlled Y rotations."""
    assert x.shape == (D,) and np.isclose(x @ x, 1)
    qc = QuantumCircuit(W)
    for l in range(W):
        n = 1 << l
        v = x.reshape(n, 2, -1)
        if l < W - 1:
            v = np.linalg.norm(v, axis=-1)
        else:
            v = v[..., 0]
        a = 2 * np.arctan2(v[:, 1], v[:, 0])
        mat, flips = tables[l]
        tgt = W - 1 - l
        for value, f in zip(mat @ a, flips):
            qc.ry(float(value), tgt)
            if n > 1:
                qc.cx(tgt + 1 + f, tgt)
    return qc


def phase_zero():
    # A Walsh expansion of the sign flip on |0...0>, up to a global phase.
    qc = QuantumCircuit(W)
    for t in range(W):
        n = 1 << t
        for i in range(n):
            qc.rz(-2 * np.pi / D, t)
            if t:
                j = (gray(i) ^ gray((i + 1) % n)).bit_length() - 1
                qc.cx(j, t)
    return qc


def suffix(R):
    qc = QuantumCircuit(W)
    z = phase_zero()
    for u in R:
        a = loader(u)
        qc.compose(a.inverse(), inplace=True, copy=False)
        qc.compose(z, inplace=True, copy=False)
        qc.compose(a, inplace=True, copy=False)
    return qc


def model_circuit(x, fixed, audit=False):
    c = QuantumCircuit(W, W)
    c.compose(loader(x), inplace=True, copy=False)
    c.compose(fixed, inplace=True, copy=False)
    if audit:
        c.save_probabilities()
    c.measure(range(W), range(W))
    return c


def mode(x):
    return int(np.argmax(x)) if np.sum(x == np.max(x)) == 1 else -1


def decode(hist, k):
    counts = np.zeros(k, dtype=int)
    for s, n in hist.items():
        counts[int(s, 2) % k] += n
    assert sum(counts) == S
    return counts


def batch(X, R, seed):
    """Compile the suffix once, bind one set of data loading angles per decision."""
    from qiskit.circuit import ParameterVector

    k = len(R)
    params = ParameterVector("a", D - 1)
    qc = QuantumCircuit(W, W)
    i = 0
    values = []
    for l in range(W):
        v = X.reshape(len(X), 1 << l, 2, -1)
        if l < W - 1:
            v = np.linalg.norm(v, axis=-1)
        else:
            v = v[..., 0]
        a = 2 * np.arctan2(v[:, :, 1], v[:, :, 0])
        mat, flips = tables[l]
        values.extend((mat @ a.T).tolist())
        tgt = W - 1 - l
        for f in flips:
            qc.ry(params[i], tgt)
            i += 1
            if l:
                qc.cx(tgt + 1 + f, tgt)
    qc.compose(suffix(R), inplace=True, copy=False)
    assert i == len(params) == len(values)
    resources = dict(depth=qc.depth() + 1, ops={**dict(qc.count_ops()), "measure": W})
    assert set(resources["ops"]) == {"ry", "cx", "rz", "measure"}
    qc.save_probabilities()
    qc.measure(range(W), range(W))
    sim = AerSimulator(
        method="statevector",
        max_parallel_threads=1,
        fusion_enable=False,
        runtime_parameter_bind_enable=True,
    )
    job = sim.run(
        qc, parameter_binds=[dict(zip(params, values))], seed_simulator=seed, shots=S
    )
    result = job.result()
    assert result.success and len(result.results) == len(X)
    records = []
    for i, x in enumerate(X):
        z = decode(result.get_counts(i), k)
        probs = np.asarray(result.data(i)["probabilities"])
        theory = apply(x[None, :], R)[0] ** 2
        tv = np.abs(probs - theory).sum() / 2
        assert tv < 1e-10
        p = np.bincount(np.arange(D) % k, weights=probs)
        records.append(
            dict(
                seed=int(result.results[i].seed_simulator),
                counts=z.tolist(),
                mode=mode(z),
                ideal=mode(p),
                p=p.tolist(),
                check_tv=float(tv),
            )
        )
    return resources, records
