from pathlib import Path
import json, sys
import numpy as np
import pyarrow.parquet as pq
from model import W, WORKFLOWS, features, select, predict, encode, fit_basis, refine


def load(w, test=False):
    a = Path("official" if test else "inputs") / (w + ".parquet")
    rows = pq.read_table(
        a, columns=["id", "split", "workflow", "state", "questions", "gold"]
    ).to_pylist()
    assert len(rows) == len(set(r["id"] for r in rows)) == (100 if test else 300)
    assert all(
        r["workflow"] == w and r["split"] == ("test" if test else "train") for r in rows
    )
    if not test:
        rows = [rows[i] for i in np.random.default_rng(411).permutation(300)]
    return rows


def labels(q):
    if q["type"] == "noul":
        return ["false", "true"]
    if q["type"] == "choice":
        return sorted(q["criteria"])
    return list(map(str, range(len(q["criteria"]))))


def target(a, opts):
    if "noul" in a:
        p = np.array([1 - a["noul"], a["noul"]])
    else:
        p = np.array([a["probabilities"][s] for s in opts])
    assert abs(p.sum() - 1) < 0.005 and p.min() >= 0
    return p / p.sum()


def gold(rows, q, opts):
    a = [json.loads(r["gold"])[q] for r in rows]
    return np.array([opts.index(str(d["label"]).lower()) for d in a]), np.stack(
        [target(d, opts) for d in a]
    )


def Xmatrix(rows, w):
    return np.stack([features(json.loads(r["state"]), w) for r in rows])


def training(arm):
    models = []
    for w in WORKFLOWS:
        rows = load(w)[:240]
        if arm == "laya":
            rows = rows[:32]
            teacher = json.loads((Path("small") / (w + ".json")).read_text())
        n = 24 if arm == "laya" else 192
        X = Xmatrix(rows, w)
        qs = json.loads(rows[0]["questions"])
        assert all(json.loads(r["questions"]) == qs for r in rows)
        for key in sorted(qs):
            opts = labels(qs[key])
            if arm == "laya":
                t = np.stack([target(teacher[r["id"]][key], opts) for r in rows])
            else:
                y, t = gold(rows, key, opts)
                if arm == "hard":
                    t = np.eye(len(opts))[y]
                elif arm != "soft":
                    raise ValueError(arm)
            model = select(X, t, n)
            initial = predict(X[n:], model)
            model["initial_hits"] = int((initial.argmax(1) == t[n:].argmax(1)).sum())
            x = encode(X, model["mix"], model["scale"])
            model = refine(x[:n], x[n:], t, n, model)
            p = predict(X[n:], model)
            model.update(
                width=W,
                arm=arm,
                workflow=w,
                question=key,
                labels=opts,
                n=n,
                fit_ids=[r["id"] for r in rows[:n]],
                validation_ids=[r["id"] for r in rows[n:]],
            )
            # Fit the linear diagnostic on the same features and offline targets.
            x = encode(X, model["mix"], model["scale"])
            _, L = fit_basis(
                x[:n], t[:n], x[n:], model["scale"], model["penalty"], model["exponent"]
            )
            model["prior"] = t[:n].mean(0).tolist()
            model["val_hits"] = int((p.argmax(1) == t[n:].argmax(1)).sum())
            model["val_linear"] = int((L.argmax(1) == t[n:].argmax(1)).sum())
            models.append(model)
            print(
                w,
                key,
                model["val_hits"],
                model["val_linear"],
                model["mix"],
                model["scale"],
                model["penalty"],
                round(model["validation_loss"], 4),
            )
    print(
        arm,
        "validation",
        np.mean([m["val_hits"] for m in models]) / (len(rows) - n),
        "linear",
        np.mean([m["val_linear"] for m in models]) / (len(rows) - n),
    )
    return models


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True, parents=True)
    for arm in sys.argv[2:]:
        data = training(arm)
        with (dst / (arm + ".json")).open("x") as h:
            json.dump(data, h)
