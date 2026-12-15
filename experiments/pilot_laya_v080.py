"""Reproduce the CPU development check. Only official training rows and benchmark targets are used."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qcenn_qml.laya_cases import DATASET, WORKFLOWS, obj, probs, schema
from qcenn_qml.laya_pilot_data import digest, write_json
from qcenn_qml.laya_structured import encode_one
from qcenn_qml.laya_v080 import evaluate, fit

REV = "fab1839aa329dab5429c3084a62b3e96ba2b3113"
CFG = dict(sizes=[1024, 2048, 4096], widths=[8, 16, 24, 32], steps=64)


def check(workflow, rows, key):
    old, packed, targets, labels = [], [], [], []
    for row in rows:
        q = obj(row["questions"])[key]
        gold = obj(row["gold"])[key]
        names = schema(q)
        a, b = encode_one(
            (workflow, obj(row["state"]), q, dict(features=256, blocks=8, max_bytes=65536), 4096)
        )
        old.append(a)
        packed.append(b)
        targets.append(probs(gold, q, names))
        label = str(gold["label"])
        labels.append(names.index(label.lower() if q["type"] == "noul" else label))
    x = dict(old=np.stack(old), packed=np.stack(packed))
    y = np.stack(targets)
    state, meta = fit({n: v[:240] for n, v in x.items()}, y[:240], np.arange(240) >= 192, CFG, 41, "cpu")
    result = evaluate({n: v[240:] for n, v in x.items()}, y[240:], CFG, state, meta, "cpu")
    scores = {}
    for name, p in zip(result["names"], result["probabilities"], strict=True):
        hits = (p.argmax(1) == labels[240:]) & ((p == p.max(1, keepdims=True)).sum(1) == 1)
        scores[str(name)] = dict(
            accuracy=float(hits.mean()),
            correct=int(hits.sum()),
            target_tv=float(abs(p - y[240:]).sum(1).mean() / 2),
        )
    return dict(question=key, selected=meta["chosen"], steps=meta["head_steps"], scores=scores)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parquet-dir", type=Path, help="Local copies of <workflow>.parquet from train")
    parser.add_argument("--workflows", nargs="+", choices=WORKFLOWS, default=WORKFLOWS)
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    a.root.mkdir(parents=True, exist_ok=False)
    for workflow in a.workflows:
        if a.parquet_dir:
            path = a.parquet_dir / (workflow + ".parquet")
        else:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    DATASET, f"{workflow}/train-00000-of-00001.parquet", revision=REV, repo_type="dataset"
                )
            )
        rows = pq.read_table(
            path, columns=["id", "workflow", "split", "state", "questions", "gold"]
        ).to_pylist()
        if (
            len(rows) != 300
            or len({r["id"] for r in rows}) != 300
            or any(r["split"] != "train" or r["workflow"] != workflow for r in rows)
        ):
            raise ValueError("Expected 300 unique training cases for " + workflow)
        rows = [rows[i] for i in np.random.default_rng(411).permutation(300)]
        questions = [check(workflow, rows, k) for k in sorted(obj(rows[0]["questions"]))]
        scores = {
            name: {
                field: float(np.mean([q["scores"][name][field] for q in questions]))
                for field in ("accuracy", "target_tv")
            }
            for name in questions[0]["scores"]
        }
        write_json(
            a.root / (workflow + ".json"),
            dict(
                status="TRAIN_ONLY_DIAGNOSTIC",
                data=DATASET,
                revision=REV if not a.parquet_dir else None,
                sha256=digest(path),
                workflow=workflow,
                cases=[r["id"] for r in rows],
                sizes=[192, 48, 60],
                config=CFG,
                questions=questions,
                scores=scores,
            ),
        )
        print(workflow, json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
