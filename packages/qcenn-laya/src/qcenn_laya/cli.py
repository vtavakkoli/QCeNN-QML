"""Frozen-checkpoint inference using terminal Aer measurements, not teacher logits."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import __version__
from .laya_encoding import canonical, encode, schema
from .laya_quantum_core import QuantumCore

TASKS = ("typed-decisions", "ag-news", "emotion", "banking77")
CONFIG = SimpleNamespace(blocks=1, features=128, max_bytes=65536)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def infer(root, task, request, shots=1024, seed=12345, threads=1):
    from qiskit_aer import AerSimulator

    report = json.loads((root / task / "report.json").read_text())
    path = root / task / "model.pt"
    if report["status"] != "COMPLETE_DIAGNOSTIC" or digest(path) != report["checkpoint_sha256"]:
        raise ValueError("Require a verified diagnostic checkpoint")
    checkpoints = torch.load(path, weights_only=True, map_location="cpu")
    if task == "typed-decisions":
        q = request["question"]
        key = canonical([request["workflow"], request["name"], schema(q)])
    else:
        key, q = "class", {}
    ck = checkpoints[key]
    model = QuantumCore(ck["width"], len(ck["labels"])).eval()
    model.load_state_dict(ck["weights"])
    x = encode(request["state"], q, CONFIG)[1]
    folded = np.pi * np.array([x[b].sum() for b in np.array_split(np.arange(len(x)), model.width-model.bits)])
    qc = model.circuit(torch.tensor(folded, dtype=torch.float32))
    sim = AerSimulator(method="matrix_product_state", max_parallel_threads=threads)
    result = sim.run(qc, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    raw = {int(k, 2): v for k, v in result.get_counts().items()}
    if any(k >= model.labels for k in raw) or sum(raw.values()) != shots:
        raise RuntimeError("Invalid measured outcomes")
    p = [raw.get(i, 0) / shots for i in range(model.labels)]
    best = [name for name, value in zip(ck["labels"], p) if value == max(p)]
    out = {"answer": best[0] if len(best) == 1 else None,
           "shots": shots, "probabilities": dict(zip(ck["labels"], p)),
           "counts": dict(zip(ck["labels"], [raw.get(i, 0) for i in range(model.labels)])),
           "width": model.width, "backend": "Aer matrix_product_state simulator"}
    if q.get("type") == "noul":
        out["noul"] = p[1]
    if q.get("type") == "score":
        out["score"] = float(np.arange(len(p)) @ p)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--root", type=Path, required=True, help="Verified LRZ run or exported bundle")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.shots, args.threads) < 1:
        parser.error("shots and threads must be positive")
    request = json.loads(args.request.read_text())
    print(json.dumps(infer(args.root, args.task, request, args.shots, args.seed, args.threads), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
