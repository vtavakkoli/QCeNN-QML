"""Reproduce the 300-question FastEval-50 CPU archive diagnostics."""

import argparse
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import bdtr


def save(root, name, lines):
    with open(root / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)


def mode(p):
    return int(np.argmax(p)) if np.count_nonzero(p == p.max()) == 1 else -1


def mcnemar(first, second):
    a, b = int(sum(first & ~second)), int(sum(~first & second))
    return a, b, min(1, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))


def output_only(p):
    """Compile the supplied distribution into b answer wires and simulate gate by gate.
    Input is the archived exact probability vector, never the teacher or label.
    Each level uses a cyclic Gray-code decomposition with controls on the prefix.
    Prefixes and target bits are big-endian. No hardware or noisy simulation.
    """
    b = (len(p) - 1).bit_length()
    weights = np.pad(p, (0, 2**b - len(p)))
    amps = np.array([1.0])
    ry = cx = 0
    for level in range(b):
        n = 2**level
        masses = weights.reshape(n, 2, -1).sum(axis=2)
        theta = 2 * np.arctan2(np.sqrt(masses[:, 1]), np.sqrt(masses[:, 0]))
        gray = [i ^ (i >> 1) for i in range(n)]
        signs = np.array([[(-1) ** ((u & g).bit_count()) for g in gray] for u in range(n)])
        angles = signs.T @ theta / n
        state = np.column_stack([amps, np.zeros_like(amps)])
        for j, angle in enumerate(angles):
            c, s = np.cos(angle / 2), np.sin(angle / 2)
            state = state @ np.array([[c, s], [-s, c]])
            ry += 1
            if n > 1:
                toggle = gray[j] ^ gray[(j + 1) % n]
                mask = (np.arange(n) & toggle) != 0
                state[mask] = state[mask, ::-1]
                cx += 1
        amps = state.ravel()
    if not (ry == 2**b - 1 and cx == 2**b - 2):
        raise ValueError("FastEval validation failed: ry==2**b-1 and cx==2**b-2")
    return b, ry, cx, 0.5 * np.abs(amps**2 - weights).sum()


def adaptive(rows, cap, rng, R):
    looks = [n for n in (64, 128, 256, 512, 1024, 2048, 4096) if n < cap]
    sums = np.zeros((R, 8))
    by_question = []
    for d in rows:
        p = np.array(d["exact"])
        k = len(p)
        if not (np.count_nonzero(p == p.max()) == 1):
            raise ValueError("FastEval validation failed: np.count_nonzero(p==p.max())==1")
        counts = np.zeros((R, k), int)
        prediction = np.full(R, -1)
        cost = np.full(R, cap)
        prev = 0
        for n in looks + [cap]:
            counts += rng.multinomial(n - prev, p, size=R)
            prev = n
            if n == cap:
                break
            top2 = np.sort(counts, axis=1)[:, -2:]
            pval = bdtr(top2[:, 0], top2.sum(axis=1), 0.5)
            stop = (cost == cap) & (pval <= 0.05 / (len(looks) * (k - 1)))
            prediction[stop] = counts[stop].argmax(axis=1)
            cost[stop] = n
        full = counts.argmax(axis=1)
        full[(counts == counts.max(axis=1, keepdims=True)).sum(axis=1) > 1] = -1
        prediction[cost == cap] = full[cost == cap]
        data = np.column_stack(
            [
                cost,
                cost < cap,
                (cost < cap) & (prediction != p.argmax()),
                prediction == p.argmax(),
                full == p.argmax(),
                prediction == d["gold"],
                full == d["gold"],
                prediction != full,
            ]
        )
        sums += data
        by_question.append(
            dict(
                task=d["task"],
                id=d["id"],
                cap=cap,
                mean_shots=cost.mean(),
                early_fraction=(cost < cap).mean(),
                adaptive_mode_match=(prediction == p.argmax()).mean(),
                fixed_mode_match=(full == p.argmax()).mean(),
            )
        )
    cols = [
        "mean_shots",
        "early_fraction",
        "wrong_early_fraction_all",
        "adaptive_mode_match",
        "fixed_mode_match",
        "adaptive_accuracy",
        "fixed_accuracy",
        "fraction_changed",
    ]
    results = dict(cap=cap, repeats=R, **dict(zip(cols, sums.mean(axis=0) / len(rows))))
    results["shots_saved_fraction"] = 1 - results["mean_shots"] / cap
    return results, by_question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="FastEval-50 ZIP with predictions.json and report.json")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2000)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use positive repetitions")
    with zipfile.ZipFile(args.archive) as z:
        raw = z.read("predictions.json")
        report = json.loads(z.read("report.json"))
    if hashlib.sha256(raw).hexdigest() != report["predictions_sha256"]:
        raise ValueError("Prediction checksum mismatch")
    rows = json.loads(raw)
    N = len(rows)
    if len({d["item_sha256"] for d in rows}) != N or N != 300:
        raise ValueError("Expected 300 distinct items")
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    names = ["uniform", "teacher", "classical", "exact", "counts"]
    stats = {name: [] for name in names}
    resources = []
    for d in rows:
        k = d["choices"]
        if not (len(d["counts"]) == k and sum(d["counts"]) == 1024):
            raise ValueError("FastEval validation failed: len(d['counts'])==k and sum(d['counts'])==1024")
        for name in names:
            p = np.ones(k) / k if name == "uniform" else np.array(d[name], float)
            if name == "counts":
                p /= 1024
            if not (len(p) == k and min(p) >= 0 and abs(sum(p) - 1) < 1e-10):
                raise ValueError(
                    "FastEval validation failed: len(p)==k and min(p)>=0 and abs(sum(p)-1)<1e-10"
                )
            label = mode(p)
            key = {"teacher": "laya_teacher", "classical": "classical", "counts": "quantum"}.get(name)
            if key:
                if not (d["predictions"][key] == (None if label == -1 else label)):
                    raise ValueError(
                        "FastEval validation failed: d['predictions'][key]==(None if label==-1 else label)"
                    )
            gold = d["gold"]
            stats[name].append(
                [
                    label,
                    1 / k if name == "uniform" else float(label == gold),
                    -np.log(p[gold]),
                    sum((p - np.eye(k)[gold]) ** 2),
                    0.5 * sum(abs(p - d["teacher"])),
                ]
            )
        b, ry, cx, tv = output_only(np.array(d["exact"]))
        if not (tv < 1e-12):
            raise ValueError("FastEval validation failed: tv<1e-12")
        ops = d["circuit"]["operations"]
        resources.append(
            dict(
                task=d["task"],
                id=d["id"],
                K=k,
                original_wires=d["circuit"]["width"],
                original_Ry=ops["ry"],
                original_CX=ops["cx"],
                compiled_wires=b,
                compiled_Ry=ry,
                compiled_CX=cx,
                TV=tv,
            )
        )
    save(root, "compilation.csv", resources)
    stats = {k: np.array(v) for k, v in stats.items()}
    tasks = np.array([d["task"] for d in rows])
    metrics = []
    for group in ["all", *dict.fromkeys(tasks)]:
        sel = np.ones(N, bool) if group == "all" else tasks == group
        for name, table in stats.items():
            pred, hits, nll, brier, tv = table[sel].T
            metrics.append(
                dict(
                    group=group,
                    method=name,
                    n=len(pred),
                    correct=hits.sum(),
                    accuracy=hits.mean(),
                    gold_NLL_nats=nll.mean(),
                    gold_Brier=brier.mean(),
                    teacher_TV=tv.mean(),
                    teacher_matches=sum((pred >= 0) & (pred == stats["teacher"][sel, 0]))
                    if name not in ("teacher", "uniform")
                    else "",
                )
            )
    save(root, "metrics.csv", metrics)
    for r in metrics[:5]:
        print(r)
    print("max TV", max(r["TV"] for r in resources))
    print("CX total", sum(r["original_CX"] for r in resources), sum(r["compiled_CX"] for r in resources))
    pairs = []
    for i, j in [("counts", "classical"), ("exact", "classical"), ("counts", "exact")]:
        a, b, p = mcnemar(stats[i][:, 1].astype(bool), stats[j][:, 1].astype(bool))
        pairs.append(
            dict(
                first=i,
                second=j,
                first_only_correct=a,
                second_only_correct=b,
                McNemar_p=p,
                changed_top_answers=sum(stats[i][:, 0] != stats[j][:, 0]),
            )
        )
    save(root, "paired.csv", pairs)
    print(pairs)
    # Conditional resampling, no refitting. Each replicate covers all 300 questions.
    R = args.repeats
    rng = np.random.default_rng(20261215)
    out = []
    for budget in [64, 256, 1024, 4096, 16384, 793, 2352]:
        for model in ["exact", "classical"]:
            correct = np.zeros(R, int)
            same = np.zeros(R, int)
            ties = np.zeros(R, int)
            for d in rows:
                p = np.array(d[model])
                counts = rng.multinomial(budget, p, size=R)
                tie = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) > 1
                predictions = np.where(tie, -1, counts.argmax(axis=1))
                same += predictions == mode(p)
                correct += predictions == d["gold"]
                ties += tie
            lo, hi = np.quantile(correct / N, [0.025, 0.975])
            out.append(
                dict(
                    model=model,
                    shots=budget,
                    repeats=R,
                    mean_accuracy=correct.mean() / N,
                    accuracy_q025=lo,
                    accuracy_q975=hi,
                    mean_mode_agreement=same.mean() / N,
                    mean_tie_rate=ties.mean() / N,
                )
            )
    save(root, "shots.csv", out)
    print("NumPy", np.__version__)

    rng = np.random.default_rng(20261216)
    results = []
    items = []
    for cap in [1024, 4096]:
        result, questions = adaptive(rows, cap, rng, R)
        results.append(result)
        items.extend(questions)
        print(result)

    save(root, "adaptive.csv", results)
    save(root, "adaptive_items.csv", items)


if __name__ == "__main__":
    main()
