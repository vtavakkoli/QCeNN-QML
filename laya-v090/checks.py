"""Offline regression checks for the current LAYA_QUBITS width."""

import numpy as np
from model import W, D, S, objective, apply, encode, features, WORKFLOWS
from circuit import loader, phase_zero, suffix, model_circuit, batch, mode
from qiskit.quantum_info import Statevector
from pathlib import Path
import json

rng = np.random.default_rng(42)


def vectors(n):
    x = rng.normal(size=(n, D))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


for x in [vectors(1)[0], np.eye(D)[0], -np.eye(D)[-1]]:
    a = Statevector.from_instruction(loader(x)).data
    np.testing.assert_allclose(a, x, atol=1e-12, rtol=0)
x = vectors(1)[0]
z = Statevector(x).evolve(phase_zero()).data
x[0] *= -1
assert abs(abs(x @ z) - 1) < 1e-12
assert mode(np.array([1, 1])) == -1
models = json.loads(Path(f"verified/w{W}/models/soft.json").read_text())
assert len(models) == len({(m["workflow"], m["question"]) for m in models}) == 20
for m in models:
    assert not set(m["fit_ids"]) & set(m["validation_ids"])
    assert m["width"] == W and len(m["reflections"]) == len(m["labels"])
for k in (2, 4, 5):
    u = vectors(k)
    x = vectors(5)
    y = rng.dirichlet(np.ones(k), len(x))
    direction = vectors(k).ravel()
    params = u.ravel() + 0.004 * direction
    f = lambda p: objective(p, x, y, u, 0.05)
    eps = 1e-6
    numerical = (f(params + eps * direction)[0] - f(params - eps * direction)[0]) / (
        2 * eps
    )
    np.testing.assert_allclose(
        numerical, f(params)[1] @ direction, rtol=1e-5, atol=1e-7
    )
    qc = model_circuit(x[0], suffix(u))
    assert qc.num_qubits == W and qc.count_ops()["cx"] == (D - 2) * (1 + 3 * k)
    assert all(g.operation.name in ("ry", "rz", "cx") for g in qc.data[:-W])
    assert all(g.operation.name == "measure" for g in qc.data[-W:])
    _, rows = batch(x, u, 9341)
    assert all(sum(a["counts"]) == S for a in rows)
    assert max(a["check_tv"] for a in rows) < 1e-10
    q = Statevector.from_instruction(
        qc.remove_final_measurements(inplace=False)
    ).probabilities()
    np.testing.assert_allclose(q, apply(x[:1], u)[0] ** 2, atol=1e-11, rtol=0)
print(
    "PASS", W, "wires: loader, phase, gradient, gates, shots, statevectors, manifests"
)
