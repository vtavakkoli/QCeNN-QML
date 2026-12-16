"""Generate paired workflow-stratified intervals over cases, preserving all five questions."""

import json, sys, csv
from pathlib import Path
import numpy as np
from model import S, WORKFLOWS


def unique(v):
    x = np.asarray(v)
    return int(x.argmax()) if (x == x.max()).sum() == 1 else -1


def score(folder, arm, baseline):
    data = json.loads((folder / arm / "records.json").read_text())
    assert len(data) == 3200
    assert len({r["seed"] for r in data}) == 3200
    for r in data:
        assert (
            sum(r["counts"]) == S
            and unique(r["counts"]) == r["mode"]
            and r["check_tv"] < 1e-10
        )
        if r["split"] in ("development", "official"):
            old = baseline[r["id"], r["question"]]
            assert old["label"] == r["label"] and old["case"] == r["id"]
            r["old"] = old["measured"]
    summaries = []
    for split in ["development", "official"]:
        d = sorted(
            [r for r in data if r["split"] == split],
            key=lambda r: (r["workflow"], r["id"], r["question"]),
        )
        n = 60 if split == "development" else 100
        assert len(d) == 4 * n * 5
        assert len({(r["id"], r["question"]) for r in d}) == len(d)
        assert all(
            len({r["id"] for r in d[j : j + 5]}) == 1 for j in range(0, len(d), 5)
        )
        stats = {}
        for m in ["mode", "ideal", "initial", "prior", "linear"] + ["old"]:
            stats[m + "_accuracy"] = np.array([r[m] == r["label"] for r in d], float)
        for ctrl in ["linear", "prior", "initial"] + ["old"]:
            stats["delta_" + ctrl] = stats["mode_accuracy"] - stats[ctrl + "_accuracy"]
        stats["mode_recovery"] = np.array(
            [r["mode"] == r["ideal"] and r["mode"] >= 0 for r in d], float
        )
        stats["ties"] = np.array([r["mode"] == -1 for r in d], float)
        stats["sim_tv"] = np.array(
            [np.abs(np.array(r["counts"]) / S - r["p"]).sum() / 2 for r in d]
        )
        if split == "official":
            stats["teacher_agreement"] = np.array(
                [unique(r["teacher"]) == r["mode"] and r["mode"] >= 0 for r in d], float
            )
            stats["teacher_tv"] = np.array(
                [np.abs(np.array(r["counts"]) / S - r["teacher"]).sum() / 2 for r in d]
            )
            stats["teacher_accuracy"] = np.array(
                [unique(r["teacher"]) == r["label"] for r in d], float
            )
        for name, value in stats.items():
            case = value.reshape(4, n, 5).mean(-1)
            rng = np.random.default_rng(8041)
            draws = sum(w[rng.integers(n, size=(10000, n))].mean(1) for w in case) / 4
            l, h = np.quantile(draws, [0.025, 0.975])
            row = dict(
                arm=arm,
                split=split,
                metric=name,
                mean=value.mean(),
                lo=l,
                hi=h,
                **dict(zip(WORKFLOWS, case.mean(1))),
            )
            summaries.append(row)
            print(
                arm,
                split,
                name,
                *(round(x, 5) for x in [value.mean(), l, h, *case.mean(1)]),
            )
    return summaries


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    baseline = {
        (a["case"], a["question"]): a
        for a in json.loads(Path("baseline.json").read_text())
        + json.loads(Path("legacy/official.json").read_text())
    }
    rows = [row for arm in sys.argv[2:] for row in score(folder, arm, baseline)]
    with (folder / "summary.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
