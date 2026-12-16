"""Generate offline Laya targets for development only."""

from pathlib import Path
import json, time, sys, hashlib
import pyarrow.parquet as pq
import laya, numpy as np

root = Path(sys.argv[1])
assert (
    hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest()
    == "4fa56de72383a9d3efa9cfa78955733c81b9fc8067a587ca4beb82c78107a24e"
)
t0 = time.time()
agent = laya.load(str(root.resolve()), device="cpu")
print("loaded", time.time() - t0)
dst = Path(sys.argv[2])
dst.mkdir(exist_ok=True)
for path in sorted(Path("inputs").glob("*.parquet")):
    rows = pq.read_table(
        path, columns=["id", "state", "questions", "split"]
    ).to_pylist()
    assert len(rows) == 300 and all(r["split"] == "train" for r in rows)
    # No holdout rows enter the fit/validation teacher cache.
    rows = [rows[i] for i in np.random.default_rng(411).permutation(300)[:32]]
    q = json.loads(rows[0]["questions"])
    assert all(json.loads(r["questions"]) == q for r in rows)
    p = dst / (path.stem + ".json")
    targets = json.loads(p.read_text()) if p.exists() else {}
    for i in range(0, len(rows), 8):
        batch = rows[i : i + 8]
        if all(r["id"] in targets for r in batch):
            continue
        preds = agent.predict_batch(
            [json.loads(r["state"]) for r in batch], q, batch_size=8
        )
        for r, v in zip(batch, preds, strict=True):
            targets[r["id"]] = {
                n: ({k: a[k] for k in ("noul", "probabilities") if k in a})
                for n, a in v["answers"].items()
            }
        p.with_suffix(".tmp").write_text(json.dumps(targets))
        p.with_suffix(".tmp").replace(p)
        print(path.stem, len(targets), round(time.time() - t0, 1))
