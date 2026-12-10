"""Case-level sampling, v0.50 import, and bounded checkpoint queries."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from types import SimpleNamespace
import time
from tempfile import NamedTemporaryFile

import numpy as np

from .laya_cases import DATASET, SPLITS, TEACHER, WORKFLOWS, collect_teacher, official_cases, probs, synthetic_cases
from .laya_encoding import canonical, encode, schema


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@dataclass
class Decision:
    case: str
    workflow: str
    key: str
    kind: str
    labels: list
    x: np.ndarray
    gold: np.ndarray
    label: int
    teacher: object = None

    @property
    def signature(self):
        return canonical([self.key, self.kind, self.labels])


def selected(rows, limit, seed):
    groups = defaultdict(set)
    for workflow, case in rows:
        groups[workflow].add(case)
    rng = np.random.default_rng(seed)
    ids = set()
    for workflow in sorted(groups):
        cases = sorted(groups[workflow])
        ids.update(rng.choice(cases, min(limit, len(cases)), replace=False).tolist())
    return ids


def split_ids(rows, split, limit, seed, exclude_pilot):
    rows = list(rows)
    excluded = set()
    if split == "test" and exclude_pilot:
        # Fixed selection used by the first real v0.6.0 pilot. Keep this
        # independent of the confirmation seed and requested sample size.
        excluded = selected(rows, 8, 20261210 + SPLITS.index("test"))
        rows = [(w, case) for w, case in rows if case not in excluded]
        if not rows:
            raise ValueError("No unseen test cases remain after the original pilot")
    return selected(rows, limit, seed), sorted(excluded)


def distribution(p, n):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (n,) or not np.isfinite(p).all() or p.min() < 0 or abs(p.sum() - 1) > 1e-5:
        raise ValueError("Invalid cached target distribution")
    return p / p.sum()


def cached(path, limits, seed, exclude_pilot=False):
    exclusions = []
    print("CACHE verifying completed v0.5.0 preparation", path, flush=True)
    m = json.loads((path / "manifest.json").read_text())
    if (m["version"] != "qcenn-laya-v0.50" or m["synthetic"] or m["dataset"] != DATASET
            or not m.get("dataset_revision") or (m.get("teacher") or {}).get("repo") != TEACHER
            or not m["teacher"].get("revision")):
        raise ValueError("Require completed, real v0.5.0 data with the typed-decisions teacher")
    for filename, key in [("records.json", "records_sha256"), ("data.npz", "data_sha256")]:
        if digest(path / filename) != m[key]:
            raise ValueError("v0.5.0 cache checksum mismatch: " + filename)
    records = json.loads((path / "records.json").read_text())
    sets = {}
    seen = set()
    with np.load(path / "data.npz", allow_pickle=False) as z:
        for i, split in enumerate(SPLITS):
            rec = records[split]
            if {r["workflow"] for r in rec} != set(WORKFLOWS):
                raise ValueError("Incomplete official workflow coverage in v0.5.0 cache")
            ids, removed = split_ids(((r["workflow"], r["case"]) for r in rec), split,
                                     limits[i], seed + i, exclude_pilot)
            exclusions.extend(removed)
            names = ("case", "whole", "gold", "labels", "teacher", "counts")
            case, x, gold, label, teacher, counts = [z[split + "_" + n] for n in names]
            if any(len(a) != len(rec) for a in (case, x, gold, label, teacher, counts)):
                raise ValueError("v0.5.0 row count mismatch")
            if seen.intersection(case):
                raise ValueError("v0.5.0 split leakage")
            seen.update(case)
            rows = []
            for j, r in enumerate(rec):
                if case[j] != r["case"] or counts[j] != len(r["labels"]):
                    raise ValueError("Misaligned v0.5.0 cache")
                if r["case"] in ids:
                    n = int(counts[j])
                    if not (2 <= n <= 16 and 0 <= label[j] < n and np.isfinite(x[j]).all()):
                        raise ValueError("Invalid cached feature or label")
                    rows.append(Decision(r["case"], r["workflow"], r["question"], r["type"], r["labels"],
                                         x[j].astype(float), distribution(gold[j, :n], n), int(label[j]),
                                         distribution(teacher[j, :n], n)))
            sets[split] = rows
    encoding = {k: m["encoding"][k] for k in ("features", "blocks", "max_bytes")}
    source = {k: m[k] for k in ("dataset", "dataset_revision", "data_sha256", "records_sha256", "teacher")}
    return sets, encoding, {**source, "mode": "v050_cache", "excluded_original_pilot_cases": exclusions}


def fresh_data(args, limits):
    encoding = {"features": 256, "blocks": 8, "max_bytes": 65536}
    source = {"mode": "fixture" if args.synthetic else "fresh", "teacher": None}
    if args.synthetic:
        cases = synthetic_cases()
    else:
        from huggingface_hub import HfApi
        print("DATA resolving dataset revision", flush=True)
        api = HfApi()
        revision = api.dataset_info(DATASET, revision=args.dataset_revision).sha
        if not revision:
            raise RuntimeError("Dataset revision missing")
        source.update(dataset=DATASET, dataset_revision=revision)
        cases = official_cases(revision, args.seed)
    seen_ids, seen_states = set(), set()
    for i, split in enumerate(SPLITS):
        all_rows = cases[split]
        ids = {r["id"] for r in all_rows}
        states = {hashlib.sha256(canonical(r["state"]).encode()).digest() for r in all_rows}
        if len(ids) != len(all_rows) or ids & seen_ids or states & seen_states:
            raise ValueError("Duplicate case ID or state leakage across splits")
        seen_ids.update(ids)
        seen_states.update(states)
        take, removed = split_ids(((r["workflow"], r["id"]) for r in all_rows), split, limits[i],
                                  args.seed + i, args.exclude_pilot_cases)
        if split == "test":
            source["excluded_original_pilot_cases"] = removed
        cases[split] = [r for r in all_rows if r["id"] in take]
        print("SELECT", split, len(cases[split]), "cases", flush=True)
    answers = {}
    if not args.synthetic:
        from huggingface_hub import snapshot_download
        import laya
        import torch
        torch.set_num_threads(args.threads)
        revision = api.model_info(TEACHER, revision=args.teacher_revision).sha
        if not revision:
            raise RuntimeError("Teacher revision missing")
        take = selected(((r["workflow"], r["id"]) for r in cases["train"]),
                        args.teacher_train_per_workflow, args.seed + 10)
        need = {"train": [r for r in cases["train"] if r["id"] in take], "test": cases["test"]}
        print("TEACHER loading", TEACHER, revision, "cases", sum(map(len, need.values())), flush=True)
        tick = time.perf_counter()
        sdk = version("laya")
        cache = Path(args.teacher_cache) / revision / source["dataset_revision"] / sdk
        cache.mkdir(parents=True, exist_ok=True)
        agent = None
        hits = 0
        for split, rows in need.items():
            groups = defaultdict(list)
            for row in rows:
                content = canonical([row["state"], row["questions"]]).encode()
                path = cache / (hashlib.sha256(content).hexdigest() + ".json")
                if path.exists():
                    item = json.loads(path.read_text())
                    if set(item) != set(row["questions"]):
                        raise ValueError(f"Incomplete teacher cache: {path}")
                    answers[row["id"]] = {k: distribution(item[k], len(schema(q))).tolist()
                                          for k, q in row["questions"].items()}
                    hits += 1
                else:
                    groups[canonical(row["questions"])].append((row, path))
            for group in groups.values():
                if agent is None:
                    snapshot = snapshot_download(TEACHER, revision=revision, allow_patterns=[
                        "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
                    agent = laya.load(str(Path(snapshot).resolve()), device=args.device)
                for start in range(0, len(group), args.teacher_batch):
                    batch = group[start:start + args.teacher_batch]
                    out, _ = collect_teacher({split: [r for r, _ in batch]}, agent, args.teacher_batch)
                    for r, path in batch:
                        with NamedTemporaryFile("w", dir=cache, delete=False) as f:
                            json.dump(out[r["id"]], f, allow_nan=False)
                        Path(f.name).replace(path)
                    answers.update(out)
                    print("TEACHER_DONE", len(answers), "cases", flush=True)
        del agent
        source["teacher"] = {"repo": TEACHER, "revision": revision, "sdk_version": sdk,
                             "cases": len(answers), "cache_hits": hits,
                             "load_and_predict_seconds": time.perf_counter() - tick}
    sets = {}
    cfg = SimpleNamespace(**encoding)
    for split, rows in cases.items():
        decisions = []
        for r in rows:
            if set(r["questions"]) != set(r["gold"]):
                raise ValueError("Question/gold mismatch")
            for key, q in sorted(r["questions"].items()):
                labels = schema(q)
                _, x, _ = encode(r["state"], q, cfg)
                gold = r["gold"][key]
                label = str(gold["label"])
                if q["type"] == "noul":
                    label = label.lower()
                t = answers.get(r["id"], {}).get(key)
                decisions.append(Decision(r["id"], r["workflow"], key, q["type"], labels,
                                          x.astype(float), probs(gold, q, labels), labels.index(label),
                                          distribution(t, len(labels)) if t is not None else None))
        sets[split] = decisions
        print("ENCODED", split, len(decisions), "decisions", flush=True)
    return sets, encoding, source
