"""LRZ seven-qubit benchmarks. See README for the distinction between replay and new fits."""

import os, sys, json, time, platform, subprocess, csv, hashlib, random, re, zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["LAYA_QUBITS"] = "7"
core = Path(__file__).resolve().parents[1] / "laya-v090"
sys.path.insert(0, str(core))
import numpy as np
from model import encode, reflectors, apply, distribution, features, D, S
from circuit import batch, suffix, model_circuit, decode, mode, AerSimulator
from study import load
from scipy.optimize import minimize_scalar
from scipy.special import softmax


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


def score(task, rows, t, model_bytes):
    z = np.array([max(r["counts"]) / S for r in rows])
    y = np.array([r["label"] == r["mode"] for r in rows])

    def ece(c):
        return float(
            abs(np.bincount(np.minimum((c * 15).astype(int), 14), weights=c - y)).sum()
            / len(c)
        )

    scaled = [
        max(softmax(np.log(np.maximum(np.array(r["counts"]) / S, 1e-12)) / t))
        for r in rows
    ]
    return dict(
        task=task,
        n=len(y),
        correct=int(y.sum()),
        accuracy=float(y.mean()),
        raw_ece=ece(z),
        scaled_ece=ece(np.array(scaled)),
        temperature=t,
        ties=sum(r["mode"] == -1 for r in rows),
        checkpoint_bytes=model_bytes,
    )


def temperature(p, y):
    def loss(x):
        return -np.log(
            [
                max(softmax(np.log(np.maximum(v, 1e-12)) / x)[i], 1e-12)
                for v, i in zip(p, y)
            ]
        ).mean()

    return float(minimize_scalar(loss, bounds=(0.05, 10), method="bounded").x)


def typed(out):
    os.chdir(core)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], check=True)
    subprocess.run(
        [
            sys.executable,
            "evaluate.py",
            "verified/w7/models",
            str(out / "typed"),
            "soft",
        ],
        check=True,
    )
    rec = json.loads((out / "typed/soft/records.json").read_text())
    dev = [r for r in rec if r["split"] == "development"]
    test = [r for r in rec if r["split"] == "official"]
    assert (
        len(test) == 2000
        and len(dev) == 1200
        and len(set(r["id"] for r in dev) & set(r["id"] for r in test)) == 0
    )
    t = temperature([np.array(r["counts"]) / S for r in dev], [r["label"] for r in dev])
    ck = Path("verified/w7/models/soft.json")
    result = score("typed", test, t, ck.stat().st_size)
    result["teacher_match"] = (
        sum(r["mode"] >= 0 and r["mode"] == mode(np.array(r["teacher"])) for r in test)
        / 2000
    )
    ref = json.loads(Path("verified/w7/results/soft/records.json").read_text())
    result["replay_differences"] = sum(
        (a["id"], a["question"], a["counts"]) != (b["id"], b["question"], b["counts"])
        for a, b in zip(rec, ref, strict=True)
    )
    sim = AerSimulator(
        method="statevector", max_parallel_threads=1, fusion_enable=False
    )
    times = []
    for m in json.loads(ck.read_text()):
        fixed = suffix(np.array(m["reflections"]))
        cases = load(m["workflow"], True)
        for i, r in enumerate(cases[:6]):
            start = time.perf_counter_ns()
            x = features(json.loads(r["state"]), m["workflow"])
            a = encode(x[None], m["mix"], m["scale"])[0]
            c = model_circuit(a, fixed)
            h = (
                sim.run(c, shots=S, seed_simulator=81000 + len(times))
                .result()
                .get_counts()
            )
            mode(decode(h, len(m["labels"])))
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i:
                times.append(elapsed)
    assert len(times) == 100
    save(out / "latency-ms.json", times)
    result.update(
        p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95))
    )
    return result


def vector(text):
    words = re.findall(r"\w+", text.casefold())
    z = np.zeros(D)
    z[0] = 1
    for word in words:
        for token in ["w:" + word] + [
            "c:" + word[i : i + 3] for i in range(len(word) - 2)
        ]:
            h = zlib.crc32(token.encode())
            z[1 + h % (D - 1)] += (1 if h >> 31 else -1) * (
                1 if token.startswith("w:") else 0.35
            )
    return z / np.linalg.norm(z)


def fit(x, y, k):
    # Ridge directions followed by the nearest orthonormal row basis.
    b = np.linalg.solve(x.T @ x + np.eye(D), x.T @ np.eye(k)[y])
    u, _, v = np.linalg.svd(b.T, full_matrices=False)
    return reflectors(u @ v)


def task_run(task, src, out):
    rng = random.Random(411)
    train, test = src
    if task.startswith("massive-"):
        labels = list(range(20))
        n = 100
    else:
        labels = list(range({"ag": 4, "emotion": 6, "bank": 77}[task]))
        n = 400
    k = len(labels)
    assert set(y for _, y in train) == set(labels) and all(y in labels for _, y in test)
    rng.shuffle(train)
    # Reserve calibration examples only when the class remains represented.
    from collections import Counter

    left = Counter(y for _, y in train)
    cal = []
    fitset = []
    for item in train:
        if len(cal) < min(400, len(train) // 10) and left[item[1]] > 1:
            cal.append(item)
            left[item[1]] -= 1
        else:
            fitset.append(item)

    def matrix(d):
        return np.stack([vector(s) for s, y in d]), np.array([y for s, y in d])

    x, y = matrix(fitset)
    R = fit(x, y, k)
    a, b = matrix(cal)
    t = temperature(distribution(apply(a, R), k), b)
    ck = out / (task + ".npz")
    np.savez(ck, reflections=R, temperature=t)
    ids = rng.sample(range(len(test)), n)
    z, truth = matrix([test[j] for j in ids])
    cost, rows = batch(z, R, 20000000 + (zlib.crc32(task.encode()) % 1800) * 1000000)
    for r, j, v in zip(rows, ids, truth, strict=True):
        r.update(label=int(v), test_index=j)
    save(out / (task + ".json"), rows)
    result = score(task, rows, t, ck.stat().st_size)
    result.update(
        fit=len(y),
        calibration=len(b),
        classes=k,
        depth=cost["depth"],
        cx=cost["ops"]["cx"],
    )
    return result


def report(out, results):
    keys = [
        "task",
        "accuracy",
        "n",
        "correct",
        "raw_ece",
        "scaled_ece",
        "temperature",
        "ties",
        "checkpoint_bytes",
        "fit",
        "calibration",
        "classes",
        "depth",
        "cx",
        "teacher_match",
        "replay_differences",
        "p50_ms",
        "p95_ms",
    ]
    with (out / "results.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys)
        w.writeheader()
        for name in sorted(results):
            w.writerow(results[name])
    table = [
        "# QCeNN-Laya | Seven-qubit evaluation",
        "",
        "Only Typed Decisions uses the released checkpoint. Other rows are independently trained supervised circuits. Jev and Laya scores are published references with different protocols.",
        "",
        "|Task|Jev|Laya|7q accuracy|Raw ECE|Scaled ECE|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, j, l in [
        ("typed", 0.727, 0.766),
        ("ag", 0.910, 0.950),
        ("emotion", 0.480, 0.595),
        ("bank", 0.870, 0.425),
    ]:
        r = results.get(task)
        values = (
            " | ".join(f"{r[key]:.4f}" for key in ["accuracy", "raw_ece", "scaled_ece"])
            if r
            else "— | — | —"
        )
        table.append(f"|{task}|{j:.3f}|{l:.3f}|{values}|")
    if "typed" in results:
        r = results["typed"]
        table.extend(
            [
                "",
                f"Typed CPU p50 {r['p50_ms']:.2f} ms, p95 {r['p95_ms']:.2f} ms. Teacher agreement {r['teacher_match']:.2%}. Replay differences {r['replay_differences']}.",
            ]
        )
    langs = [r for k, r in results.items() if k.startswith("massive-")]
    table.extend(
        [
            "",
            f"MASSIVE · {sum(r['accuracy'] > 0.15 for r in langs)} above 15% among {len(langs)} completed locale-specific models. Target 51. Correct answers {sum(r['correct'] for r in langs)} of {100*len(langs)}.",
            "",
            "Banking uses 77 labels. Jev uses 72. Calibration, timings and multilingual results are not directly comparable. See README for methods. No cost or speedup claim.",
        ]
    )
    (out / "report.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=["typed", "ag", "emotion", "bank", "massive"],
        default=["typed", "ag", "emotion", "bank", "massive"],
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not __debug__ or args.workers < 1:
        raise ValueError("Enable assertions and select positive worker count")
    out = args.out.resolve()
    out.mkdir(parents=True)
    save(
        out / "platform.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            tasks=args.tasks,
            shots=S,
            workers=args.workers,
        ),
    )
    res = {}
    if "typed" in args.tasks:
        res["typed"] = typed(out)
        report(out, res)
        print(res, flush=True)
    if set(args.tasks) - {"typed"}:
        from data import datasets
        import multiprocessing as mp

        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn")
        ) as pool:
            futures = []
            for name, src in datasets(args.tasks, out):
                futures.append(pool.submit(task_run, name, src, out))
            for future in as_completed(futures):
                r = future.result()
                res[r["task"]] = r
                report(out, res)
                print(r, flush=True)
    if len(res) != sum(51 if k == "massive" else 1 for k in set(args.tasks)):
        raise RuntimeError("Missing results")
    if res.get("typed", {}).get("replay_differences"):
        raise RuntimeError("Typed replay differs from reference. Inspect outputs.")
    print("EVALUATION_COMPLETE", out, flush=True)
