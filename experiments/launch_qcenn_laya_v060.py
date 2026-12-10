#!/usr/bin/env python
"""LRZ pilot for supervised QCeNN-Laya typed answers on 24..32 logical qubits."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import UUID
from importlib.metadata import PackageNotFoundError, version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from qcenn_qml.laya_encoding import canonical, encode, schema
from qcenn_qml.laya_pilot_data import cached, digest, fresh_data, write_json
from qcenn_qml.laya_v060 import VERSION, Layout, aer_counts, bind, exact, fit, sample


@contextmanager
def allocation(device, threads):
    from threadpoolctl import threadpool_limits
    if hasattr(os, "sched_getaffinity") and threads > len(os.sched_getaffinity(0)):
        raise ValueError("CPU thread count exceeds process affinity")
    with threadpool_limits(limits=threads):
        if device == "cpu":
            yield
        else:
            import fcntl
            import torch
            index = torch.device(device).index or 0
            props = torch.cuda.get_device_properties(index)
            torch.set_num_threads(threads)
            uuid = str(getattr(props, "uuid", ""))
            if not uuid.startswith("GPU-"):
                try:
                    uuid = "GPU-" + str(UUID(uuid))
                except ValueError:
                    pass
            if not uuid.startswith("GPU-"):
                # Older CUDA builds omit UUID. Respect numeric and UUID
                # CUDA_VISIBLE_DEVICES mappings, as in the v0.5 launcher.
                table = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                    text=True, timeout=10)
                lookup = dict(tuple(part.strip() for part in line.split(",")) for line in table.splitlines())
                visible = os.environ.get("CUDA_VISIBLE_DEVICES")
                ids = visible.split(",") if visible else list(lookup)
                physical = ids[index].strip()
                uuid = lookup.get(physical, physical)
                if uuid not in lookup.values():
                    raise RuntimeError("Cannot map visible CUDA device to the LRZ GPU lease")
            with Path("/tmp", "qcenn-v633-" + uuid + ".lock").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield


def by_schema(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.signature].append(r)
    return groups


def target(row):
    return row.gold if row.teacher is None else (row.teacher + row.gold) / 2


def train(sets, width, device):
    groups = by_schema(sets["train"])
    val = by_schema(sets["validation"])
    if groups.keys() != val.keys():
        raise ValueError("Need train and validation coverage of all question schemas")
    models = {}
    history = {}
    for key in sorted(groups):
        rows = groups[key]
        layout = Layout(width, len(rows[0].labels))
        x = np.stack([r.x for r in rows])
        y = np.stack([target(r) for r in rows])
        vx = np.stack([r.x for r in val[key]])
        vy = np.stack([target(r) for r in val[key]])
        scores = []
        best = math.inf
        for ridge in (.01, .1, 1.):
            coef = fit(x, y, layout, ridge, device)
            prob = exact(*bind(vx, coef, layout), layout)
            loss = float(-(vy * np.log(prob.clip(1e-14))).sum(axis=1).mean())
            if not math.isfinite(loss):
                raise ValueError("Nonfinite validation loss")
            scores.append({"ridge": ridge, "validation_cross_entropy": loss})
            if loss < best:
                best = loss
                models[key] = (coef, y.mean(axis=0))
        history[key] = scores
        print("FIT", rows[0].key, len(rows), "cases", "best_validation_ce", round(best, 5), flush=True)
    return models, history


def checkpoint(root, models, width, encoding, synthetic):
    arrays = {}
    keys = sorted(models)
    for i, key in enumerate(keys):
        arrays["coef_" + str(i)], arrays["prior_" + str(i)] = models[key]
    np.savez(root / "model.npz", **arrays)
    manifest = {"version": VERSION, "width": width, "encoding": encoding, "schemas": keys,
                "synthetic": synthetic, "sha256": digest(root / "model.npz")}
    write_json(root / "model.json", manifest)


def restore(root):
    m = json.loads((root / "model.json").read_text())
    if m["version"] != VERSION or digest(root / "model.npz") != m["sha256"]:
        raise ValueError("Checkpoint version or checksum mismatch")
    with np.load(root / "model.npz", allow_pickle=False) as z:
        models = {k: (z[f"coef_{i}"], z[f"prior_{i}"]) for i, k in enumerate(m["schemas"])}
    return m, models


def make_aer(threads):
    from qiskit_aer import AerSimulator
    return AerSimulator(method="matrix_product_state", device="CPU", max_parallel_threads=threads,
                        max_parallel_experiments=1, max_parallel_shots=1)


def audit_indices(rows, count, rng):
    # Round-robin across workflow/type strata before taking second examples.
    strata = defaultdict(list)
    for i in rng.permutation(len(rows)):
        strata[(rows[i].workflow, rows[i].kind)].append(int(i))
    groups = list(strata.values())
    chosen = []
    while len(chosen) < min(count, len(rows)):
        for group in groups:
            if group:
                chosen.append(group.pop())
                if len(chosen) == min(count, len(rows)):
                    break
    return set(chosen)


def shot_bound(k, shots, comparisons):
    # Union of the finite-alphabet multinomial L1 bound over all comparisons.
    return min(1., math.sqrt((k * math.log(2) + math.log(comparisons / .01)) / (2 * shots)))


def summary(records):
    out = {"decisions": len(records), "cases": len({r["case"] for r in records})}
    for key in ("gold_accuracy", "teacher_agreement", "teacher_tv", "prior_teacher_tv",
                "prior_teacher_agreement", "exact_teacher_agreement", "gold_brier", "gold_soft_cross_entropy",
                "teacher_brier", "teacher_gold_accuracy", "score_expected_level_mae", "noul_probability_mae", "sampling_tv"):
        vals = [r[key] for r in records if key in r]
        if vals:
            out[key] = float(np.mean(vals))
    return out


def agreement_interval(records, seed):
    # Resample whole cases within each workflow, preserving the five answers.
    by_case = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_case[r["workflow"]][r["case"]].append(r["teacher_agreement"])
    rng = np.random.default_rng(seed)
    hit = np.zeros(2000)
    total = np.zeros(2000)
    for cases in by_case.values():
        sizes = np.array([len(v) for v in cases.values()])
        sums = np.array([sum(v) for v in cases.values()])
        draws = rng.integers(len(cases), size=(len(hit), len(cases)))
        hit += sums[draws].sum(axis=1)
        total += sizes[draws].sum(axis=1)
    return np.quantile(hit / total, [.025, .975]).tolist()


def evaluate(rows, models, args):
    rng = np.random.default_rng(args.seed + 20)
    audits = audit_indices(rows, args.aer_contexts, rng)
    sim = make_aer(args.threads) if audits else None
    records = []
    parity_ok = True
    sample_seconds = aer_seconds = 0.
    for i, row in enumerate(rows):
        if row.signature not in models:
            raise ValueError("Unseen test question schema: " + row.signature)
        coef, prior = models[row.signature]
        layout = Layout(args.qubits, len(row.labels))
        memory, angles = bind(row.x, coef, layout)
        p = exact(memory, angles, layout)
        began = time.perf_counter()
        counts = sample(memory, angles, layout, args.shots, rng)
        sample_seconds += time.perf_counter() - began
        if len(counts) != layout.labels or counts.sum() != args.shots:
            raise RuntimeError("Invalid sampled label or shot count")
        q = counts / args.shots
        pred = int(counts.argmax()) if (counts == counts.max()).sum() == 1 else None
        tv = float(abs(q - p).sum() / 2)
        bound = shot_bound(layout.labels, args.shots, len(rows) + len(audits))
        r = {"case": row.case, "workflow": row.workflow, "question": row.key, "type": row.kind,
             "labels": row.labels, "counts": counts.tolist(), "exact": p.tolist(),
             "gold_label": row.labels[row.label], "gold_accuracy": pred == row.label,
             "prediction": None if pred is None else row.labels[pred], "sampling_tv": tv}
        # Count smoothing only for log loss. Prediction, TV and Brier use raw shots.
        smooth = (counts + .5) / (args.shots + .5 * layout.labels)
        r.update(gold_brier=float(((q - row.gold)**2).sum()),
                 gold_soft_cross_entropy=float(-row.gold @ np.log(smooth)))
        parity_ok &= tv <= bound
        if row.teacher is not None:
            teacher = row.teacher
            r.update(teacher=teacher.tolist(), teacher_brier=float(((q - teacher)**2).sum()),
                     teacher_gold_accuracy=int(teacher.argmax()) == row.label, teacher_agreement=pred == int(teacher.argmax()),
                     exact_teacher_agreement=int(p.argmax()) == int(teacher.argmax()),
                     prior_teacher_agreement=int(prior.argmax()) == int(teacher.argmax()),
                     prior_teacher_tv=float(abs(prior - teacher).sum() / 2),
                     teacher_tv=float(abs(q - teacher).sum() / 2))
            if row.kind == "score":
                r["score_expected_level_mae"] = float(abs((q - teacher) @ np.arange(layout.labels)))
            elif row.kind == "noul":
                r["noul_probability_mae"] = float(abs(q[1] - teacher[1]))
        if i in audits:
            began = time.perf_counter()
            raw, resources = aer_counts(sim, memory, angles, layout, args.shots, args.seed + i)
            aer_seconds += time.perf_counter() - began
            aer_tv = float(abs(raw / args.shots - p).sum() / 2)
            r["aer"] = {"counts": raw.tolist(), "tv_to_exact": aer_tv, "bound": bound, **resources}
            parity_ok &= aer_tv <= bound
        records.append(r)
    result = summary(records)
    result["simulation"] = {"shots_per_decision": args.shots, "factorized_seconds": sample_seconds,
                            "factorized_shots": args.shots * len(rows), "aer_contexts": len(audits),
                            "aer_compile_and_run_seconds": aer_seconds, "aer_shots": args.shots * len(audits)}
    result["by_workflow"] = {w: summary([r for r in records if r["workflow"] == w])
                             for w in sorted({r["workflow"] for r in records})}
    result["by_type"] = {t: summary([r for r in records if r["type"] == t])
                         for t in sorted({r["type"] for r in records})}
    gates = {"sampled_simulators_match_exact": bool(parity_ok), "independent_aer_checked": bool(audits)}
    if not args.synthetic:
        if not all("teacher" in r for r in records):
            raise RuntimeError("Missing real held-out teacher predictions")
        ci = agreement_interval(records, args.seed + 21)
        result["teacher_agreement_case_bootstrap_95pct"] = ci
        gates.update(agreement_lower_95_at_least_080=ci[0] >= .8,
                     mean_teacher_tv_at_most_010=result["teacher_tv"] <= .1,
                     closer_to_teacher_than_train_prior=result["teacher_tv"] < result["prior_teacher_tv"],
                     at_least_eight_test_cases_per_workflow=all(
                         s["cases"] >= 8 for s in result["by_workflow"].values()))
    return records, result, gates


def infer(args):
    root = Path(args.run)
    m, models = restore(root)
    report = json.loads((root / "report.json").read_text())
    if (report.get("checkpoint_sha256") != m["sha256"]
            or report["settings"]["qubits"] != m["width"]
            or ("manifest_sha256" in report and report["manifest_sha256"] != digest(root / "model.json"))
            or report["status"] not in ("PILOT_PASS", "PILOT_QUALITY_FAILED", "SMOKE_COMPLETE")):
        raise ValueError("Require a frozen, verified checkpoint from a completed pilot")
    data = json.loads(Path(args.request).read_text())
    rng = np.random.default_rng(args.seed)
    answers = {}
    sim = make_aer(args.threads) if args.infer_aer else None
    for name, question in data["questions"].items():
        labels = schema(question)
        key = canonical([name, question["type"], labels])
        if key not in models:
            raise ValueError("Checkpoint has no trained typed question named " + name + " with these labels")
        layout = Layout(m["width"], len(labels))
        _, x, _ = encode(data["state"], question, SimpleNamespace(**m["encoding"]))
        memory, angles = bind(x.astype(float), models[key][0], layout)
        if sim is None:
            counts = sample(memory, angles, layout, args.shots, rng)
        else:
            counts, _ = aer_counts(sim, memory, angles, layout, args.shots, args.seed + len(answers))
        p = counts / args.shots
        pred = labels[int(p.argmax())] if (p == p.max()).sum() == 1 else None
        answer = {"type": question["type"], "prediction": pred, "answer_confidence": float(p.max()),
                  "probabilities": dict(zip(labels, p.tolist())), "counts": counts.tolist()}
        if question["type"] == "noul":
            answer["noul"] = float(p[1])
        elif question["type"] == "score":
            answer["score"] = float(np.arange(len(p)) @ p)
        else:
            answer["choice"] = pred
        answers[name] = answer
    print(json.dumps({"version": VERSION, "synthetic_checkpoint": m["synthetic"], "pilot_status": report["status"],
                      "shots": args.shots,
                      "engine": "Aer MPS" if sim else "factorized terminal sampler", "answers": answers}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/qcenn-laya-v060-fast"))
    parser.add_argument("--qubits", type=int, choices=range(24, 33), default=24)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--train-per-workflow", type=int, default=64)
    parser.add_argument("--validation-per-workflow", type=int, default=12)
    parser.add_argument("--test-per-workflow", type=int, default=8)
    parser.add_argument("--exclude-pilot-cases", action="store_true", help="Exclude the first real pilot's 32 test cases")
    parser.add_argument("--teacher-train-per-workflow", type=int, default=8)
    parser.add_argument("--teacher-batch", type=int, default=8)
    parser.add_argument("--aer-contexts", type=int, default=12)
    parser.add_argument("--teacher-cache", default="results/qcenn-laya-teacher-cache")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--teacher-revision", default="main")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--v050-data", type=Path, help="Verified completed real v0.5.0 data directory")
    modes.add_argument("--prefer-v050-data", type=Path, help="Reuse a finished cache, or start a bounded fresh pilot")
    modes.add_argument("--synthetic", action="store_true", help="Offline fixture for execution testing")
    parser.add_argument("--run", help="Frozen v0.6.0 checkpoint directory for inference")
    parser.add_argument("--request", help="JSON with state and questions; use with --run")
    parser.add_argument("--infer-aer", action="store_true")
    args = parser.parse_args()
    limits = (args.train_per_workflow, args.validation_per_workflow, args.test_per_workflow)
    if min(*limits, args.threads, args.shots, args.teacher_batch) < 1 or min(
            args.seed, args.aer_contexts, args.teacher_train_per_workflow) < 0:
        parser.error("Expected positive budgets and a nonnegative seed")
    if bool(args.run) != bool(args.request):
        parser.error("--run and --request must be supplied together")
    if args.synthetic and args.exclude_pilot_cases:
        parser.error("The original pilot exclusion applies to real cases only")
    if args.run:
        with allocation("cpu", args.threads):
            return infer(args)
    if not args.synthetic and args.aer_contexts < 1:
        parser.error("Real pilot requires an independent Aer check")
    root = args.root
    root.mkdir(parents=True, exist_ok=False)
    report = {"version": VERSION, "status": "RUNNING", "timing_seconds": {}, "hybrid_training": True,
              "physical_qpu": False, "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    start = time.perf_counter()
    write_json(root / "report.json", report)

    def stage(name, last):
        end = time.perf_counter()
        report["timing_seconds"][name] = end - last
        print("DONE", name, round(end-last, 3), "seconds", flush=True)
        write_json(root / "report.json", report)
        return end

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        report["source_commit"] = commit.stdout.strip() or None
        report["versions"] = {"python": sys.version.split()[0]}
        for package in ("numpy", "qiskit", "qiskit-aer", "torch", "laya", "datasets", "threadpoolctl"):
            try:
                report["versions"][package] = version(package)
            except PackageNotFoundError:
                continue
        with allocation(args.device, args.threads):
            if args.aer_contexts:
                make_aer(args.threads)  # Fail before paying for teacher calls.
            cache = args.v050_data
            if args.prefer_v050_data:
                if (args.prefer_v050_data / "manifest.json").is_file():
                    cache = args.prefer_v050_data
                else:
                    print("CACHE preparation incomplete; starting bounded fresh pilot", flush=True)
            if cache:
                sets, enc, report["source"] = cached(cache, limits, args.seed, args.exclude_pilot_cases)
            else:
                sets, enc, report["source"] = fresh_data(args, limits)
            report["splits"] = {s: {"case_ids": sorted({r.case for r in rows}), "decisions": len(rows),
                                    "teacher_decisions": sum(r.teacher is not None for r in rows)}
                                for s, rows in sets.items()}
            tick = stage("prepare", start)
            models, report["validation"] = train(sets, args.qubits, args.device)
            checkpoint(root, models, args.qubits, enc, args.synthetic)
            manifest, models = restore(root)
            report["checkpoint_sha256"] = manifest["sha256"]
            report["manifest_sha256"] = digest(root / "model.json")
            tick = stage("fit_and_freeze", tick)
        with allocation("cpu", args.threads):
            records, report["test"], gates = evaluate(sets["test"], models, args)
        write_json(root / "predictions.json", records)
        report["predictions_sha256"] = digest(root / "predictions.json")
        report["gates"] = gates
        if not gates["sampled_simulators_match_exact"]:
            report["status"] = "SIMULATION_CHECK_FAILED"
        elif args.synthetic:
            report["status"] = "SMOKE_COMPLETE"
        else:
            report["status"] = "PILOT_PASS" if all(gates.values()) else "PILOT_QUALITY_FAILED"
        stage("evaluate", tick)
    except BaseException as e:
        report.update(status="FAILED", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        report["timing_seconds"]["total"] = time.perf_counter() - start
        write_json(root / "report.json", report)
        print("STATUS", report["status"], flush=True)
    return 0 if report["status"] in ("SMOKE_COMPLETE", "PILOT_PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
