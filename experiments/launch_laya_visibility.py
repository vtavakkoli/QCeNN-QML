# ruff: noqa: E402
"""Train, freeze and evaluate visibility ablations on one LRZ node."""

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from launch_qcenn_laya_v060 import agreement_interval, allocation, make_aer

from qcenn_qml.laya_cases import SPLITS, WORKFLOWS
from qcenn_qml.laya_pilot_data import cached, digest, fresh_data, write_json
from qcenn_qml.laya_readout import StudyLayout, configurations, mode, readout


def read(path):
    return json.loads(path.read_text())


def sources():
    files = [
        Path(__file__).resolve(),
        ROOT / "experiments/launch_qcenn_laya_v060.py",
        ROOT / "scripts/run_qcenn_laya_v050.py",
    ]
    files += [
        ROOT / "src/qcenn_qml" / ("laya_" + s + ".py")
        for s in ("cases", "encoding", "pilot_data", "v060", "readout", "visibility", "v050")
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files if p.exists()}


def load_data(settings):
    if settings["synthetic"]:
        args = argparse.Namespace(synthetic=True, seed=0, exclude_pilot_cases=False)
        sets, enc, source = fresh_data(args, (24, 8, 8))
        for rows in sets.values():
            for r in rows:
                r.teacher = r.gold.copy()
    else:
        sets, enc, source = cached(Path(settings["data"]), (240, 60, 100), 0)
        for split, expected in zip(SPLITS, (240, 60, 100)):
            rows = sets[split]
            cases = Counter((r.workflow, r.case) for r in rows)
            if set(cases.values()) != {5} or Counter(w for w, _ in cases) != {w: expected for w in WORKFLOWS}:
                raise ValueError("Full typed cache required, unexpected cases in " + split)
    groups = defaultdict(list)
    test = defaultdict(list)
    seen = set()
    for split, rows in sets.items():
        for r in rows:
            key = (r.workflow, r.case, r.key)
            if key in seen:
                raise ValueError("Duplicate decision")
            seen.add(key)
            (test if split == "test" else groups)[(r.workflow, r.signature)].append(r)
    if groups.keys() != test.keys():
        raise ValueError("Train/test schema mismatch")
    return groups, test, dict(source=source, encoding=enc)


def partitions(groups, test, seeds):
    cases = defaultdict(set)
    for rows in groups.values():
        for row in rows:
            cases[row.workflow].add(row.case)
    splits = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        val = []
        for w in sorted(cases):
            n = len(cases[w])
            val.extend(rng.permutation(sorted(cases[w]))[: max(1, n // 5)].tolist())
        splits[str(seed)] = sorted(val)
    return dict(
        validation=splits,
        development=sorted(set.union(*cases.values())),
        test=sorted({r.case for rows in test.values() for r in rows}),
    )


def jobs(groups, settings):
    return [
        (f"s{seed}-q{i}", seed, key) for seed in settings["seeds"] for i, key in enumerate(sorted(groups))
    ]


def arrays(rows, mix):
    if not rows:
        raise ValueError("Empty training or validation schema")
    return (np.stack([r.x for r in rows]), np.stack([mix * r.teacher + (1 - mix) * r.gold for r in rows]))


def worker(payload):
    phase, rank, cpus, run, cfg, work = payload
    os.sched_setaffinity(0, cpus)
    device = f"cuda:{rank}" if cfg["gpus"] else "cpu"
    with allocation(device, min(4, len(cpus))):
        import torch

        from qcenn_qml.laya_visibility import CLASSICAL, evaluate, train

        if cfg["gpus"]:
            torch.cuda.set_device(rank)
        torch.set_num_threads(min(4, len(cpus)))
        configs = configurations(cfg["widths"])
        names = [name + ("-" + str(w) if name != "no_parity" else "") for name, w in configs]
        names += list(CLASSICAL)
        results = []
        for job, seed, rows, validation in work:
            tick = time.monotonic()
            path = run / "models" / (job + ".npz")
            if phase == "train":
                train_rows = [r for r in rows if r.case not in validation]
                val_rows = [r for r in rows if r.case in validation]
                args = [*arrays(train_rows, cfg["teacher_weight"]), *arrays(val_rows, cfg["teacher_weight"])]
                state = train(*args, configs, cfg["steps"], seed, device)
                np.savez(path, **state)
                results.append(
                    dict(
                        job=job,
                        sha256=digest(path),
                        device=device,
                        validation_kl=state["validation"].tolist(),
                        classical_validation_kl=state["classical_validation"].tolist(),
                        scale=state["scale"].tolist(),
                        ridge=state["ridge"].tolist(),
                    )
                )
            else:
                with np.load(path, allow_pickle=False) as archive:
                    state = dict(archive)
                x, teacher = arrays(rows, 1.0)
                p, mem, theta, floors, losses = evaluate(x, teacher, configs, state, device)
                selected = {}
                for i, (name, width) in enumerate(configs):
                    if name not in selected or state["validation"][i] < state["validation"][selected[name]]:
                        selected[name] = i
                chosen = selected["learned"]
                layout = StudyLayout(configs[chosen][1], p.shape[-1])
                memory = np.concatenate([mem[chosen, :, i, : len(c)] for i, c in enumerate(layout.cells)], 1)
                np.savez(
                    run / "test" / (job + ".npz"),
                    probabilities=p,
                    names=np.array(names),
                    floor=floors,
                    kl=losses,
                    memory=memory,
                    angles=theta[chosen],
                    chosen=chosen,
                    width=layout.width,
                    selected=np.array(list(selected.values())),
                )
                results.append(
                    dict(job=job, device=device, selected={k: names[i] for k, i in selected.items()})
                )
            results[-1]["seconds"] = time.monotonic() - tick
            print(phase, device, job, round(results[-1]["seconds"], 2), "s", flush=True)
        return results


@contextmanager
def pool(n, **kwargs):
    # No inherited CUDA context or forked BLAS threads.
    with mp.get_context("spawn").Pool(n, **kwargs) as workers:
        yield workers


def run_workers(phase, run, cfg, groups, splits, cpus, timeout):
    tasks = [
        (job, seed, groups[key], set(splits["validation"][str(seed)]) if phase == "train" else set())
        for job, seed, key in jobs(groups, cfg)
    ]
    n = cfg["gpus"] or min(len(tasks), len(cpus), 8)
    if n > min(len(tasks), len(cpus)):
        raise ValueError("Need at least one independent schema/seed and CPU per GPU")
    masks = [list(map(int, x)) for x in np.array_split(cpus, n)]
    payloads = [(phase, i, masks[i], run, cfg, tasks[i::n]) for i in range(n)]
    with pool(n) as workers:
        batches = workers.map_async(worker, payloads, chunksize=1).get(timeout)
    results = sorted([item for batch in batches for item in batch], key=lambda r: r["job"])
    if {r["job"] for r in results} != {t[0] for t in tasks}:
        raise RuntimeError("Missing worker result")
    return results


def init_aer(queue):
    global simulator
    mask = queue.get()
    os.sched_setaffinity(0, mask)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(len(mask))
    simulator = make_aer(len(mask))


def measure(job):
    return readout(simulator, job)


def exact_reports(run, cfg, test):
    by_model = defaultdict(list)
    targets, circuits = [], []
    labels = []
    deltas = defaultdict(list)
    for job, seed, key in jobs(test, cfg):
        rows = test[key]
        with np.load(run / "test" / (job + ".npz"), allow_pickle=False) as archive:
            z = dict(archive)
        labels.append(
            dict(
                job=job,
                workflow=key[0],
                schema=key[1],
                cases=[r.case for r in rows],
                teacher=[r.teacher.tolist() for r in rows],
                gold=[r.label for r in rows],
            )
        )
        p = z["probabilities"]
        truth = np.array([r.label for r in rows])
        soft = np.stack([r.teacher for r in rows])
        teach = np.array([mode(t) for t in soft])
        for i, name in enumerate(z["names"].tolist()):
            preds = np.array([mode(a) for a in p[i]])
            values = dict(
                gold_accuracy=(preds == truth).mean(),
                teacher_agreement=((preds == teach) & (np.array([a is not None for a in preds]))).mean(),
                teacher_tv=np.abs(p[i] - soft).sum(1).mean() / 2,
                teacher_kl=z["kl"][i].mean(),
                gold_brier=((p[i] - np.eye(p.shape[-1])[truth]) ** 2).sum(1).mean(),
            )
            if i < len(z["floor"]):
                values.update(kl_floor=z["floor"][i].mean(), excess_kl=(z["kl"][i] - z["floor"][i]).mean())
            for label in [name] + (["selected_" + name.split("-")[0]] if i in z["selected"] else []):
                by_model[(seed, label)].append((len(rows), values))
        selected_index = {z["names"][idx].split("-")[0]: idx for idx in z["selected"]}
        for label in ("original", "normalized_kl", "no_parity", "logistic_tree", "mlp"):
            other = selected_index[label] if label in selected_index else z["names"].tolist().index(label)
            diff = z["kl"][int(z["chosen"])] - z["kl"][other]
            deltas[(seed, label)].extend(
                dict(case=r.case, workflow=r.workflow, teacher_agreement=float(value))
                for r, value in zip(rows, diff, strict=True)
            )
        for i, r in enumerate(rows):
            ref = p[int(z["chosen"]), i]
            targets.append((seed, r, ref, p[-1, i]))
            circuits.append(
                (
                    int(z["width"]),
                    z["memory"][i],
                    z["angles"][i],
                    ref,
                    cfg["shots"],
                    100000 + 2 * len(circuits),
                    2 * len(cfg["seeds"]) * sum(map(len, test.values())),
                )
            )
    write_json(run / "test" / "cases.json", labels)
    exact = defaultdict(dict)
    for (seed, name), entries in by_model.items():
        exact[str(seed)][name] = {
            k: float(np.average([v[k] for _, v in entries], weights=[n for n, _ in entries]))
            for k in entries[0][1]
        }
    paired = defaultdict(dict)
    for (seed, label), entries in deltas.items():
        # Reuse the pilot stratified case bootstrap for a signed per-row statistic.
        paired[str(seed)][label] = dict(
            mean=float(np.mean([r["teacher_agreement"] for r in entries])),
            case_ci95=agreement_interval(entries, seed),
        )
    return dict(exact), targets, circuits, dict(paired)


def summarize(targets, measurements):
    records = defaultdict(list)
    for (seed, row, ref, prior), measurement in zip(targets, measurements, strict=True):
        records[seed].append(
            dict(
                case=row.case,
                workflow=row.workflow,
                question=row.key,
                label=row.label,
                teacher=row.teacher.tolist(),
                exact=ref.tolist(),
                prior=prior.tolist(),
                **measurement,
            )
        )
    metrics = {}
    for seed, rows in records.items():
        summary = {}
        for variant in ("original", "compact"):
            for field in ("counts", "adaptive_counts"):
                values = []
                for r in rows:
                    counts = np.asarray(r[variant][field])
                    p = counts / counts.sum()
                    teacher = np.asarray(r["teacher"])
                    answer = mode(counts)
                    values.append(
                        dict(
                            case=r["case"],
                            workflow=r["workflow"],
                            teacher_agreement=answer is not None and answer == mode(teacher),
                            gold_accuracy=answer == r["label"],
                            shots=int(counts.sum()),
                            mode_agreement=answer is not None and answer == mode(np.asarray(r["exact"])),
                            teacher_tv=float(abs(teacher - p).sum() / 2),
                            prior_tv=float(abs(teacher - r["prior"]).sum() / 2),
                        )
                    )
                result = {
                    k: float(np.mean([v[k] for v in values]))
                    for k in values[0]
                    if k not in ("case", "workflow")
                }
                result["agreement_case_ci95"] = agreement_interval(values, seed)
                result["shot_reduction"] = 1 - result["shots"] / sum(rows[0][variant]["counts"])
                result["by_workflow"] = {
                    w: {
                        k: float(np.mean([v[k] for v in values if v["workflow"] == w]))
                        for k in (
                            "teacher_agreement",
                            "gold_accuracy",
                            "teacher_tv",
                            "shots",
                            "mode_agreement",
                        )
                    }
                    for w in sorted({v["workflow"] for v in values})
                }
                summary[variant + "_" + field] = result
        metrics[str(seed)] = summary
    return metrics, dict(records)


def archive_results(run):
    files = [
        p
        for p in sorted(run.rglob("*"))
        if p.is_file()
        and (p.parent == run or "test" in p.relative_to(run).parts)
        and p.suffix in (".json", ".npz")
    ]
    path = run / "analysis.zip"
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(run))
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise RuntimeError("Archive verification failed")
    write_json(
        run / "receipt.json",
        dict(sha256=digest(path), crc_verified=True, files=len(files), omitted=["models/", "data/"]),
    )


def prepare(run, cfg, cpus, timeout):
    if cfg["synthetic"] or cfg["data"]:
        return
    path = run / "data"
    device = "cuda:0" if cfg["gpus"] else "cpu"
    threads = min(8, len(cpus))
    with allocation(device, threads):
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "scripts/run_qcenn_laya_v050.py"),
                "prepare",
                "--output-dir",
                str(path),
                "--max-bytes",
                "65536",
                "--teacher-revision",
                "4d97aac55f30519d9a992818523e81cd33eedc94",
                "--device",
                device,
                "--threads",
                str(threads),
            ],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            cwd=ROOT,
            check=True,
            timeout=timeout,
        )
    cfg["data"] = str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "test", "all"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpus", type=int, default=320)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--aer-workers", type=int, default=80)
    parser.add_argument("--timeout", type=int, default=14400, help="seconds per stage")
    parser.add_argument("--data", type=Path, help="verified full v0.50 cache")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 12, 16, 20, 24, 28, 32])
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43, 44, 45])
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    a = parser.parse_args()
    if a.phase == "test" and any(
        opt.split("=")[0]
        in {"--data", "--synthetic", "--widths", "--seeds", "--steps", "--shots", "--teacher-weight"}
        for opt in sys.argv[2:]
    ):
        parser.error("test uses frozen settings. Pass only --root and resource limits")
    run = a.root.resolve()
    available = sorted(os.sched_getaffinity(0))
    if not (
        1 <= a.cpus <= len(available)
        and 0 <= a.gpus <= min(8, a.cpus)
        and 1 <= a.aer_workers <= a.cpus
        and a.timeout > 0
    ):
        parser.error(f"Check resources, {len(available)} CPU slots visible, max 8 GPUs")
    if a.synthetic and a.data:
        parser.error("Choose synthetic or a real cache")
    if not (
        0 <= a.teacher_weight <= 1
        and 0 < a.steps
        and 128 <= a.shots <= 2**24
        and min(a.widths) >= 8
        and max(a.widths) <= 32
        and min(a.seeds) >= 0
        and all(len(set(seq)) == len(seq) for seq in (a.widths, a.seeds))
    ):
        parser.error("Check widths, unique seeds, teacher weight, steps and shots")
    cpus = available[: a.cpus]
    os.sched_setaffinity(0, cpus)
    devices = []
    if a.gpus:
        import torch

        if torch.cuda.device_count() < a.gpus:
            raise RuntimeError("Requested GPUs are not visible")
        for i in range(a.gpus):
            props = torch.cuda.get_device_properties(i)
            devices.append(dict(index=i, name=props.name, uuid=str(getattr(props, "uuid", ""))))
    resources = dict(
        devices=devices,
        cpus=cpus,
        gpus=a.gpus,
        aer_workers=a.aer_workers,
        versions={p: version(p) for p in ("torch", "numpy", "scipy", "qiskit", "qiskit-aer")},
    )
    # Reserve the chosen slots against other simultaneous visibility launches.
    # Linux advisory locks are released by the OS even on an interrupted job.
    import fcntl

    leases = []
    for cpu in cpus:
        lease = Path("/tmp", f"qcenn-laya-visibility-{os.getuid()}-cpu-{cpu}.lock").open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"CPU {cpu} is leased by another visibility job") from exc
        leases.append(lease)
    if a.phase != "test":
        run.mkdir(parents=True, exist_ok=False)
        (run / "models").mkdir()
        cfg = dict(
            synthetic=a.synthetic,
            data=str(a.data.resolve()) if a.data else None,
            widths=a.widths,
            seeds=a.seeds,
            shots=a.shots,
            steps=a.steps,
            teacher_weight=a.teacher_weight,
            gpus=a.gpus,
        )
        start = time.monotonic()
        prepare(run, cfg, cpus, a.timeout)
        groups, test, provenance = load_data(cfg)
        splits = partitions(groups, test, a.seeds)
        freeze = dict(
            settings=cfg,
            resources=resources,
            sources=sources(),
            splits=splits,
            schemas=sorted(groups),
            provenance=provenance,
            commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            preparation_seconds=time.monotonic() - start,
        )
        tick = time.monotonic()
        freeze["models"] = run_workers("train", run, cfg, groups, splits, cpus, a.timeout)
        freeze["training_seconds"] = time.monotonic() - tick
        write_json(run / "freeze.json", freeze)
        (run / "freeze.sha256").write_text(digest(run / "freeze.json"))
        print("FROZEN", run / "freeze.json", flush=True)
        if a.phase == "train":
            for lease in leases:
                lease.close()
            return 0
    start = time.monotonic()
    if digest(run / "freeze.json") != (run / "freeze.sha256").read_text():
        raise RuntimeError("Freeze checksum mismatch")
    frozen = read(run / "freeze.json")
    cfg = {**frozen["settings"], "gpus": a.gpus}
    if frozen["sources"] != sources() or frozen["resources"]["versions"] != resources["versions"]:
        raise RuntimeError("Source or runtime changed since training")
    groups, test, provenance = load_data(cfg)
    if (
        provenance != frozen["provenance"]
        or partitions(groups, test, cfg["seeds"]) != frozen["splits"]
        or [list(k) for k in sorted(groups)] != frozen["schemas"]
    ):
        raise RuntimeError("Data changed since training")
    for item in frozen["models"]:
        if digest(run / "models" / (item["job"] + ".npz")) != item["sha256"]:
            raise RuntimeError("Model checksum mismatch")
    (run / "test").mkdir()
    trials = run_workers("test", run, cfg, test, frozen["splits"], cpus, a.timeout)
    exact, targets, circuits, paired = exact_reports(run, cfg, test)
    tick = time.monotonic()
    n = min(len(circuits), a.aer_workers)
    masks = mp.get_context("spawn").Queue()
    for mask in np.array_split(cpus, n):
        masks.put(list(map(int, mask)))
    print("AER", len(circuits) * 2, "circuits", n, "workers", flush=True)
    with pool(n, initializer=init_aer, initargs=(masks,)) as workers:
        pending = workers.map_async(measure, circuits, chunksize=2)
        deadline = time.monotonic() + a.timeout
        while not pending.ready():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Aer stage timed out")
            pending.wait(min(30, remaining))
            if not pending.ready():
                print("AER running", round(time.monotonic() - tick), "s elapsed", flush=True)
        measured = pending.get()
    end = time.monotonic()
    metrics, raw = summarize(targets, measured)
    passed = all(m[v]["passed"] for m in measured for v in ("original", "compact"))
    eligible = all(
        v["original_counts"]["agreement_case_ci95"][0] >= 0.80
        and v["original_counts"]["teacher_tv"] <= 0.10
        and v["original_counts"]["teacher_tv"] < v["original_counts"]["prior_tv"]
        for v in metrics.values()
    )
    status = (
        "SIMULATION_CHECK_FAILED"
        if not passed
        else "SMOKE_ONLY"
        if cfg["synthetic"]
        else "QUALITY_PASS"
        if eligible
        else "QUALITY_FAILED"
    )
    write_json(run / "predictions.json", raw)
    write_json(
        run / "report.json",
        dict(
            status=status,
            synthetic=cfg["synthetic"],
            resources=resources,
            trials=trials,
            exact=exact,
            measured=metrics,
            learned_minus_control_kl=paired,
            evaluation_seconds=tick - start,
            aer_seconds=end - tick,
            aer_circuits=2 * len(measured),
            actual_shots=2 * len(measured) * cfg["shots"],
            logical_cx_per_pass={
                label: sum(m[label]["ops"].get("cx", 0) for m in measured)
                for label in ("original", "compact")
            },
            measured_arm="learned, selected by validation per schema",
            freeze_sha256=digest(run / "freeze.json"),
        ),
    )
    archive_results(run)
    print(status, run / "report.json", flush=True)
    for lease in leases:
        lease.close()
    return 0 if status in ("SMOKE_ONLY", "QUALITY_PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
