"""Frozen student evaluation with exact input/target joins and gate-level simulator execution."""

from pathlib import Path
import numpy as np
import sys, json, time, hashlib
from model import W, encode, apply, distribution, fit_basis, S
from study import load, Xmatrix, gold, labels, target
from circuit import batch, mode


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(folder, arm):
    paths = [Path(v) for v in ["model.py", "study.py", "circuit.py", "evaluate.py"]] + [
        folder / (arm + ".json")
    ]
    for d in ["inputs", "official"] + (["small"] if arm == "laya" else []):
        paths += sorted(Path(d).glob("*"))
    paths.append(Path("official-teacher.json"))
    return {str(p): sha(p) for p in paths}


def run(folder, arm, out):
    dst = out / arm
    dst.mkdir(parents=True, exist_ok=False)
    mfile = folder / (arm + ".json")
    receipt = freeze(folder, arm)
    (dst / "freeze.json").write_text(json.dumps(receipt, indent=2))
    models = json.loads(mfile.read_text())
    assert len(models) == 20
    teacher = json.loads(Path("official-teacher.json").read_text())
    records = []
    t0 = time.perf_counter()
    for i, model in enumerate(models):
        w, q = model["workflow"], model["question"]
        assert model["width"] == W and model["arm"] == arm
        opts = model["labels"]
        k = len(opts)
        raw = load(w)
        fit = raw[: model["n"]]
        assert [r["id"] for r in fit] == model["fit_ids"]
        assert [
            r["id"] for r in raw[len(fit) : len(fit) + len(model["validation_ids"])]
        ] == model["validation_ids"]
        held = raw[240:] + load(w, True)
        assert not set(model["fit_ids"] + model["validation_ids"]) & {
            r["id"] for r in held
        }
        assert all(labels(json.loads(r["questions"])[q]) == opts for r in held)
        X = Xmatrix(held, w)
        x = encode(X, model["mix"], model["scale"])
        R = np.array(model["reflections"])
        assert np.allclose(np.linalg.norm(R, axis=1), 1)
        seed = (
            (8 - W) * 100000000
            + 8700000
            + 1000000 * i
            + {"soft": 0, "hard": 30000000, "laya": 60000000}[arm]
        )
        resources, recs = batch(x, R, seed)
        # Exact classical control, separate from the sampled inference path.
        train = encode(Xmatrix(fit, w), model["mix"], model["scale"])
        if arm == "laya":
            tr = json.loads((Path("small") / (w + ".json")).read_text())
            t = np.stack([target(tr[r["id"]][q], opts) for r in fit])
        else:
            y, t = gold(fit, q, opts)
            if arm == "hard":
                t = np.eye(k)[y]
        initial, linear = fit_basis(
            train, t, x, model["scale"], model["penalty"], model["exponent"]
        )
        init = distribution(apply(x, initial), k)
        y, soft = gold(held, q, opts)
        for j, (r, a) in enumerate(zip(held, recs, strict=True)):
            T = teacher[r["id"]][q] if r["split"] == "test" else None
            a.update(
                id=r["id"],
                workflow=w,
                question=q,
                split="official" if T else "development",
                label=int(y[j]),
                target=soft[j].tolist(),
                teacher=T,
                linear=mode(linear[j]),
                initial=mode(init[j]),
                prior=mode(np.array(model["prior"])),
                resources=resources,
            )
            records.append(a)
        print(arm, w, q, len(records), round(time.perf_counter() - t0, 1), flush=True)
    assert len(records) == len({(r["id"], r["question"]) for r in records}) == 3200
    assert len({r["seed"] for r in records}) == len(records)
    assert receipt == freeze(folder, arm)
    (dst / "records.json").write_text(json.dumps(records))
    print(
        arm,
        "DONE",
        len(records) * S,
        "shots, max TV",
        max(r["check_tv"] for r in records),
    )


if __name__ == "__main__":
    for a in sys.argv[3:]:
        run(Path(sys.argv[1]), a, Path(sys.argv[2]))
