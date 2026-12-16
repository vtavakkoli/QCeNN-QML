"""Cross-width paired comparisons and repeated count simulation, conditional on frozen laws."""

from pathlib import Path
import numpy as np
import sys, json, csv

root = Path(sys.argv[1] if len(sys.argv) > 1 else "verified")


def save(key, rows):
    with (root / (key + ".csv")).open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def gap(x):
    means = x.reshape(4, 100, 5).mean(-1)
    rng = np.random.default_rng(8041)
    draws = sum(w[rng.integers(100, size=(10000, 100))].mean(1) for w in means) / 4
    return (x.mean(), *np.quantile(draws, [0.025, 0.975]))


def getmode(x):
    return np.where((x == x.max(-1, keepdims=True)).sum(-1) == 1, x.argmax(-1), -1)


def repeat(records):
    # Additional sampling experiment, not Aer shots.
    rng = np.random.default_rng(9401)
    hits = np.zeros(128)
    agrees = hits.copy()
    for k in (2, 4, 5):
        d = [r for r in records if len(r["p"]) == k]
        p = np.array([r["p"] for r in d])
        p = p / p.sum(1, keepdims=True)
        sampled = getmode(rng.multinomial(4096, p, size=(len(hits), len(d))))
        labels = np.array([r["label"] for r in d])
        teachers = getmode(np.array([r["teacher"] for r in d]))
        hits += (sampled == labels).sum(1)
        agrees += ((sampled == teachers) & (sampled >= 0)).sum(1)
    return dict(
        mean_accuracy=hits.mean() / 2000,
        sd_accuracy=hits.std(ddof=1) / 2000,
        mean_agreement=agrees.mean() / 2000,
        sd_agreement=agrees.std(ddof=1) / 2000,
    )


cost = []
rep = []
acc = {}
ids = None
for w, arm in [(6, "soft"), (7, "soft"), (8, "soft"), (8, "hard"), (8, "laya")]:
    key = f"{w}-{arm}"
    arr = json.loads((root / f"w{w}" / "results" / arm / "records.json").read_text())
    records = sorted(
        [r for r in arr if r["split"] == "official"],
        key=lambda r: (r["workflow"], r["id"], r["question"]),
    )
    keys = [(r["id"], r["question"], r["label"]) for r in records]
    if ids is None:
        ids = keys
    assert keys == ids and len(ids) == 2000
    acc[key] = np.asarray([r["mode"] == r["label"] for r in records], float)
    for k in [2, 4, 5]:
        rows = [r for r in records if len(r["p"]) == k]
        counts = rows[0]["resources"]["ops"]
        assert all(r["resources"] == rows[0]["resources"] for r in rows)
        assert counts["measure"] == w and counts["cx"] == (2**w - 2) * (1 + 3 * k)
        cost.append(
            dict(
                model=key,
                k=k,
                decisions=len(rows),
                depth=rows[0]["resources"]["depth"],
                **counts,
            )
        )
    rep.append(dict(model=key, **repeat(records)))
pairs = []
for a, b in [("7-soft", "8-soft"), ("6-soft", "8-soft"), ("8-soft", "8-hard")]:
    m, l, u = gap(acc[a] - acc[b])
    pairs.append(dict(first=a, second=b, delta=m, lo=l, hi=u))
save("resource_counts", cost)
save("repeated_sampling", rep)
save("paired", pairs)
