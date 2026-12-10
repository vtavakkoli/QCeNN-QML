#!/usr/bin/env python3
"""Train gate angles and evaluate terminal Aer counts on frozen 50-case cohorts."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

from launch_qcenn_laya_v060 import allocation, make_aer
from qcenn_qml.laya_cases import DATASET, TEACHER, collect_teacher, official_cases, probs, schema
from qcenn_qml.laya_encoding import canonical, encode
from qcenn_qml.laya_pilot_data import digest, selected, write_json
from qcenn_qml.laya_quantum_core import QuantumCore

SOURCES = {
    "ag-news": ("fancyzhx/ag_news", None),
    "emotion": ("dair-ai/emotion", "split"),
    "banking77": ("PolyAI/banking77", None),
}
TASKS = ("typed-decisions", *SOURCES)
CONFIG = SimpleNamespace(blocks=1, features=128, max_bytes=65536)


def load_rows(task, seed, limit):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    if task == "typed-decisions":
        rev = HfApi().dataset_info(DATASET).sha
        cases = official_cases(rev, seed)
        test = cases["test"]
        # Balanced across four workflows, exactly 50 cases.
        ids = set()
        for i, w in enumerate(sorted({r["workflow"] for r in test})):
            ids.update(selected(((w, r["id"]) for r in test if r["workflow"] == w), 13 if i < 2 else 12, seed+i))
        cases["test"] = [r for r in test if r["id"] in ids]
        return cases, {"repo": DATASET, "revision": rev}
    repo, config = SOURCES[task]
    rev = HfApi().dataset_info(repo).sha
    train, test = (load_dataset(repo, config, split=s, revision=rev) for s in ("train", "test"))
    names = train.features["label"].names
    if len(names) != {"ag-news":4, "emotion":6, "banking77":77}[task]:
        raise ValueError(f"{task}: unexpected label coverage")
    rng = np.random.default_rng(seed)
    train_labels = np.asarray(train["label"])
    test_labels = np.asarray(test["label"])
    train_ids = rng.permutation(len(train))[:limit+256]
    if len(train_ids) <= limit or len(set(train_labels[int(i)] for i in train_ids[:limit])) != len(names):
        raise ValueError(f"{task}: increase --train to cover all labels and leave validation examples")
    test_ids = []
    for index, label in enumerate(rng.permutation(len(names))):
        quota, extra = divmod(50, len(names))
        n = quota + (index < extra)
        options = np.flatnonzero(test_labels == label)
        test_ids.extend(rng.choice(options, n, replace=False).tolist())
    # One example per sampled intent when evaluating Banking77.
    def rows(ds, indices, split):
        return [{"id": f"{split}-{i}", "state": ds[int(i)]["text"],
                 "label": int(ds[int(i)]["label"])} for i in indices]
    return {"train":rows(train, train_ids[:limit], "train"),
            "validation":rows(train, train_ids[limit:], "train"),
            "test":rows(test, test_ids, "test")}, {"repo":repo, "revision":rev, "labels":names}


def decisions(cases, meta):
    result = {}
    for split, rows in cases.items():
        records = []
        for r in rows:
            if "label" in r:
                records.append((r["id"], "class", r["state"], {}, meta["labels"], r["label"]))
                continue
            for key, q in sorted(r["questions"].items()):
                labels = schema(q)
                raw = str(r["gold"][key]["label"])
                raw = raw.lower() if q["type"] == "noul" else raw
                signature = canonical([r["workflow"], key, labels])
                records.append((r["id"], signature, r["state"], q, labels, labels.index(raw)))
        result[split] = records
    if len({r[0] for r in result["test"]}) != 50:
        raise ValueError("Require 50 distinct test cases")
    return result


def embedding(state, question, wires):
    x = encode(state, question, CONFIG)[1]
    # Fixed projection by feature folding. No fitted classical projection.
    return np.pi * np.array([x[b].sum() for b in np.array_split(np.arange(len(x)), wires)])


def fit(train, validation, width, labels, args, classical=False):
    model = QuantumCore(width, labels).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    def data(rows):
        x = [embedding(r[2], r[3], width-model.bits) for r in rows]
        return (torch.tensor(np.stack(x), dtype=torch.float32, device=args.device),
                torch.tensor([r[5] for r in rows], device=args.device))
    x, y = data(train)
    vx, vy = data(validation)
    best = float("inf")
    state = None
    for _ in range(args.epochs):
        for ids in torch.randperm(len(x), device=x.device).split(args.batch):
            opt.zero_grad()
            loss = -model(x[ids], classical).gather(1, y[ids,None]).clamp_min(1e-8).log().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss = float(-model(vx, classical).gather(1, vy[:,None]).clamp_min(1e-8).log().mean())
        if loss < best:
            best, state = loss, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if state is None:
        raise RuntimeError("Gate training did not yield finite validation loss")
    return best, state


def measured(model, control, sim, rows, args):
    output = []
    for item, key, state, question, labels, gold in rows:
        x = torch.tensor(embedding(state, question, model.width-model.bits), dtype=torch.float32)
        qc = model.circuit(x)
        seed = int(hashlib.sha256(canonical([args.seed,item,key]).encode()).hexdigest()[:8],16)
        result = sim.run(qc, shots=args.shots, seed_simulator=seed).result()
        if not result.success:
            raise RuntimeError(result.status)
        counts = np.zeros(model.labels, dtype=np.int64)
        for label, count in result.get_counts().items():
            code = int(label, 2)
            if code >= model.labels:
                raise RuntimeError("Illegal output label")
            counts[code] = count
        if counts.sum() != args.shots:
            raise RuntimeError("Incomplete shot count")
        p = counts/args.shots
        with torch.no_grad():
            ref = model(x[None])[0].numpy()
            classical = control(x[None], classical=True)[0].numpy()
        tv = float(abs(ref-p).sum()/2)
        top = np.flatnonzero(counts == counts.max())
        pred = int(top[0]) if len(top) == 1 else None
        output.append(dict(id=item, schema=key, gold=gold, prediction=pred, counts=counts.tolist(),
                           classical_prediction=int(classical.argmax()), classical_probabilities=classical.tolist(),
                           exact_tv=tv, brier=float(np.square(p-np.eye(len(labels))[gold]).sum()),
                           qubits=qc.num_qubits, depth=qc.depth(), gates=dict(qc.count_ops()),
                           labels=labels))
    return output


def teacher_answers(task, rows, cases, args):
    import laya
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(TEACHER, revision=args.teacher_revision,
                                 allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
    agent = laya.load(snapshot, device=args.device)
    if task == "typed-decisions":
        values, _ = collect_teacher({"test":cases["test"]}, agent, args.batch_teacher)
        return [values[r[0]][json.loads(r[1])[1]] for r in rows]

    def classify(states, names):
        # The same bounded choice API handles Banking77. Grouping by label
        # index is fixed, and leaf probabilities include their group mass.
        if len(names) <= 8:
            q = {"type":"choice", "instructions":f"Classify the text for {task}.",
                 "criteria":{str(i):name.replace("_", " ") for i,name in enumerate(names)}}
            outputs = agent.predict_batch(states, {"answer":q}, batch_size=args.batch_teacher)
            return np.stack([probs(r["answers"]["answer"], q, schema(q)) for r in outputs])
        blocks = [names[i:i+8] for i in range(0,len(names),8)]
        if len(blocks[-1]) == 1:
            blocks[-1].insert(0, blocks[-2].pop())
        # Banking77 needs ten groups, so recursively score the groups as well.
        weights = classify(states, [" or ".join(block) for block in blocks])
        return np.concatenate([weights[:,j,None]*classify(states, block)
                               for j,block in enumerate(blocks)], axis=1)

    return classify([r[2] for r in rows], rows[0][4]).tolist()


def run_task(task, args):
    started = time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cases, meta = load_rows(task, args.seed, args.train)
    rows = decisions(cases, meta)
    groups = {}
    for split, values in rows.items():
        groups[split] = defaultdict(list)
        for r in values:
            groups[split][r[1]].append(r)
    results, checkpoints = [], {}
    sim = make_aer(args.threads)
    with allocation(args.device, args.threads):
        for key, train in groups["train"].items():
            labels = train[0][4]
            val = groups["validation"][key]
            if not train or not val:
                raise RuntimeError("Missing validation or training schema")
            candidates = [(fit(train, val, width, len(labels), args), width) for width in args.qubits]
            (loss, weights), width = min(candidates, key=lambda x:x[0][0])
            c_loss, c_weights = fit(train, val, width, len(labels), args, classical=True)
            checkpoints[key] = dict(width=width, labels=labels, weights=weights, validation_nll=loss,
                                    classical_weights=c_weights, classical_validation_nll=c_loss)
        test_rows = [r for group in groups["test"].values() for r in group]
        teacher = [] if args.skip_teacher else teacher_answers(task, test_rows, cases, args)
    for key, test in groups["test"].items():
        ck = checkpoints[key]
        model = QuantumCore(ck["width"], len(ck["labels"])).eval()
        model.load_state_dict(ck["weights"])
        control = QuantumCore(ck["width"], len(ck["labels"])).eval()
        control.load_state_dict(ck["classical_weights"])
        results.extend(measured(model, control, sim, test, args))
    for row, p in zip(results, teacher, strict=True) if teacher else ():
        row.update(teacher_probabilities=p, teacher_prediction=int(np.argmax(p)))
    # Family-wise multinomial check between the gate simulator and exact law.
    passed = all(r["exact_tv"] <= np.sqrt(
        (len(r["labels"])*np.log(2)+np.log(len(results)/.01))/(2*args.shots)) for r in results)
    out = args.root/task
    out.mkdir()
    torch.save(checkpoints, out/"model.pt")
    write_json(out/"predictions.json", results)
    metrics = dict(cases=50, decisions=len(results), status="COMPLETE_DIAGNOSTIC" if passed else "SIMULATION_CHECK_FAILED",
                   accuracy=sum(r["prediction"] == r["gold"] for r in results)/len(results),
                   classical_accuracy=sum(r["classical_prediction"] == r["gold"] for r in results)/len(results),
                   teacher_accuracy=(sum(r["teacher_prediction"] == r["gold"] for r in results)/len(results)
                                     if teacher else None),
                   teacher_revision=args.teacher_revision if teacher else None,
                   test_label_coverage=len({r["gold"] for r in results}) if task != "typed-decisions" else None,
                   brier=float(np.mean([r["brier"] for r in results])), source=meta,
                   test_ids=sorted({r["id"] for r in results}), checkpoint_sha256=digest(out/"model.pt"),
                   predictions_sha256=digest(out/"predictions.json"), seconds=time.monotonic()-started)
    write_json(out/"report.json", metrics)
    return metrics


def worker(task, args, mask, gpu):
    os.sched_setaffinity(0, mask)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu or ""
    args = SimpleNamespace(**vars(args))
    args.device = "cuda:0" if gpu is not None else "cpu"
    return run_task(task, args)


def infer(root, task, request, shots, seed, threads):
    report = json.loads((root/task/"report.json").read_text())
    path = root/task/"model.pt"
    if report["status"] != "COMPLETE_DIAGNOSTIC" or digest(path) != report["checkpoint_sha256"]:
        raise ValueError("Require a verified circuit checkpoint")
    checkpoints = torch.load(path, weights_only=True, map_location="cpu")
    query = json.loads(request.read_text())
    if task == "typed-decisions":
        q = query["question"]
        key = canonical([query["workflow"], query["name"], schema(q)])
    else:
        key, q = "class", {}
    ck = checkpoints[key]
    model = QuantumCore(ck["width"], len(ck["labels"])).eval()
    model.load_state_dict(ck["weights"])
    x = torch.tensor(embedding(query["state"], q, model.width-model.bits), dtype=torch.float32)
    result = make_aer(threads).run(model.circuit(x), shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(result.status)
    raw = {int(k,2):v for k,v in result.get_counts().items()}
    if any(k >= model.labels for k in raw) or sum(raw.values()) != shots:
        raise RuntimeError("Invalid measured outcomes")
    p = [raw.get(i,0)/shots for i in range(model.labels)]
    best = [name for name, value in zip(ck["labels"],p) if value == max(p)]
    out = {"answer":best[0] if len(best) == 1 else None, "shots":shots,
           "probabilities":dict(zip(ck["labels"],p)), "width":model.width}
    if q.get("type") == "noul":
        out["noul"] = p[1]
    if q.get("type") == "score":
        out["score"] = float(np.arange(len(p)) @ p)
    print(json.dumps(out, indent=2))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--qubits", type=int, nargs="+", choices=range(24,33), default=[24,28,32])
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--request", type=Path, help="Infer from a frozen checkpoint with one --tasks value")
    p.add_argument("--skip-teacher", action="store_true")
    p.add_argument("--teacher-revision", default="4d97aac55f30519d9a992818523e81cd33eedc94")
    p.add_argument("--batch-teacher", type=int, default=8)
    for name, value in (("train",1800),("epochs",30),("threads",8),("shots",1024),("seed",12345),("batch",128)):
        p.add_argument("--"+name, type=int, default=value)
    a = p.parse_args()
    if not 0 <= a.gpus <= 8 or min(a.train,a.epochs,a.threads,a.shots,a.batch,a.batch_teacher) < 1:
        p.error("Invalid resource or training budget")
    if a.request:
        if len(a.tasks) != 1:
            p.error("Inference requires exactly one --tasks value")
        return infer(a.root, a.tasks[0], a.request, a.shots, a.seed, a.threads)
    if len(set(a.tasks)) != len(a.tasks):
        p.error("Task names must be distinct")
    mask = sorted(os.sched_getaffinity(0))
    devices = [None]*len(a.tasks)
    if a.gpus:
        count = int(subprocess.check_output([sys.executable,"-c","import torch; print(torch.cuda.device_count())"], text=True, timeout=60))
        if count < a.gpus:
            raise RuntimeError(f"Requested {a.gpus} GPUs, CUDA sees {count}")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = visible.split(",") if visible else list(map(str, range(count)))
        devices = [ids[i%a.gpus] for i in range(len(a.tasks))]
    slots = min(a.gpus or len(a.tasks), len(a.tasks))
    if len(mask) < slots*a.threads:
        p.error("Insufficient CPU affinity for worker budgets")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = str(a.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    a.root.mkdir(parents=True)
    report = {"status":"RUNNING", "training":"classical gradient optimization of circuit gates",
              "inference":"fixed input embedding, terminal Aer counts, classical decoding", "tasks":{}}
    write_json(a.root/"report.json", report)
    try:
        # Run waves so a GPU is leased by at most one task at a time.
        with ProcessPoolExecutor(slots, mp_context=multiprocessing.get_context("spawn")) as pool:
            for start in range(0, len(a.tasks), slots):
                futures = {task:pool.submit(worker, task, a, mask[i*a.threads:(i+1)*a.threads], devices[start+i])
                           for i, task in enumerate(a.tasks[start:start+slots])}
                for task, future in futures.items():
                    report["tasks"][task] = future.result()
                    print(task, report["tasks"][task]["accuracy"], flush=True)
                    write_json(a.root/"report.json",report)
        report["status"] = "COMPLETE_DIAGNOSTIC" if all(
            t["status"] == "COMPLETE_DIAGNOSTIC" for t in report["tasks"].values()) else "SIMULATION_CHECK_FAILED"
    except BaseException as e:
        report.update(status="FAILED", error=str(e))
        raise
    finally:
        write_json(a.root/"report.json",report)
    return 0 if report["status"] == "COMPLETE_DIAGNOSTIC" else 2


if __name__ == "__main__":
    raise SystemExit(main())
