"""Rescore the original eight-wire fixed gate parameters on the official held-out rows."""

import json, sys
import numpy as np
from pathlib import Path
from legacy.old import emit, inputs, law, decision, S, sim
from study import load, gold

data = []
for m in json.loads(Path("legacy/gates.json").read_text()):
    w, key = m["workflow"], m["question"]
    rows = load(w, True)
    opts = m["labels"]
    k = len(opts)
    b = (k - 1).bit_length()
    y, _ = gold(rows, key, opts)
    x = np.stack(
        [
            inputs(json.loads(r["state"]), json.loads(r["questions"])[key], b)
            for r in rows
        ]
    )
    assert not set(m["case_order"]) & {r["id"] for r in rows}
    p = np.asarray(m["angles"])
    theory = law(x, p, k)
    for i, r in enumerate(rows):
        c, bits = emit(x[i], p, k)
        c.save_probabilities(bits[::-1])
        c.measure(bits, list(reversed(range(b))))
        seed = 180000 + len(data)
        res = sim.run(c, shots=S, seed_simulator=seed).result()
        np.testing.assert_allclose(
            res.data(0)["probabilities"],
            np.pad(theory[i], (0, 2**b - k)),
            atol=1e-12,
            rtol=0,
        )
        hist = res.get_counts()
        counts = np.array([hist.get(format(j, "0%db" % b), 0) for j in range(k)])
        assert counts.sum() == S
        data.append(
            dict(
                case=r["id"],
                workflow=w,
                question=key,
                measured=decision(counts),
                label=int(y[i]),
                observed=counts.tolist(),
                seed=seed,
            )
        )
assert len(data) == 2000
print("legacy official accuracy", np.mean([r["measured"] == r["label"] for r in data]))
with Path(sys.argv[1]).open("x") as h:
    json.dump(data, h)
