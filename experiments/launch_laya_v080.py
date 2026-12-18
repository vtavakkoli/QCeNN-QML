"""Laya V0.8 structured distillation and measurement study on a single Linux node."""

import argparse
import fcntl
import multiprocessing as mp
import os
import subprocess
import time
from collections import defaultdict
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

# Import the original runner first to set the CPU thread limits before NumPy.
import launch_laya_visibility as legacy
import numpy as np

from qcenn_qml.laya_cases import SPLITS, official_cases, synthetic_cases
from qcenn_qml.laya_encoding import canonical, schema
from qcenn_qml.laya_pilot_data import digest, write_json
from qcenn_qml.laya_readout import StudyLayout, mode
from qcenn_qml.laya_structured import MINILM, REVISION, encode_one, semantic

ROOT = legacy.ROOT
VERSION = "qcenn-laya-v0.8.0"


def sources():
    files = [
        Path(__file__).resolve(),
        ROOT / "src/qcenn_qml/laya_structured.py",
        ROOT / "src/qcenn_qml/laya_v080.py",
    ]
    return {**legacy.sources(), **{str(p.relative_to(ROOT)): digest(p) for p in files}}


def raw_inputs(groups, test, cases):
    """Align cache and raw data by identity, independently of the development split order."""
    seen, index = set(), {}
    for split in SPLITS:
        for record in cases[split]:
            key = record["id"]
            if key in seen:
                raise ValueError("Duplicate raw case")
            seen.add(key)
            for name, q in record["questions"].items():
                index[(record["workflow"], key, name)] = (record["state"], q, split == "test")
    aligned = []
    for is_test, data in enumerate((groups, test)):
        for group in sorted(data):
            for row in data[group]:
                key = (row.workflow, row.case, row.key)
                if key not in index:
                    raise ValueError("Missing or repeated question in input join")
                state, q, held_out = index.pop(key)
                if held_out != bool(is_test) or q["type"] != row.kind or schema(q) != row.labels:
                    raise ValueError("Split or schema mismatch")
                aligned.append((row, state, q))
    if index:
        raise ValueError("Unmatched input questions")
    return aligned


def prepare_features(run, cfg, groups, test, provenance, cpus, timeout):
    directory = run / "features"
    directory.mkdir()
    raw = (
        synthetic_cases() if cfg["synthetic"] else official_cases(provenance["source"]["dataset_revision"], 0)
    )
    ordered = raw_inputs(groups, test, raw)
    tasks = [(r.workflow, s, q, provenance["encoding"], max(cfg["sizes"])) for r, s, q in ordered]
    count = min(32, len(cpus), len(tasks))
    print("ENCODE", len(tasks), "questions", count, "workers", flush=True)
    with legacy.pool(count) as pool:
        vectors = pool.map_async(encode_one, tasks, chunksize=8).get(timeout)
    for (r, _, _), (old, _) in zip(ordered, vectors, strict=True):
        if not np.allclose(old, r.x, rtol=1.0e-6, atol=1.0e-7):
            raise ValueError("Input differs from original cached feature vector: " + r.case)
    info = dict(
        files={},
        lexical_sizes=cfg["sizes"],
        paths=1024,
        question=512,
        numeric=256,
        joined=len(ordered),
        input_fields=["state", "question"],
    )
    if cfg["minilm"]:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            MINILM,
            revision=REVISION,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
                "special_tokens_map.json",
            ],
        )
        device = "cuda:0" if cfg["gpus"] else "cpu"
        began = time.monotonic()
        with legacy.allocation(device, min(8, len(cpus))):
            texts = [canonical({"state": s, "question": q}) for _, s, q in ordered]
            embeddings = semantic(texts, snapshot, device)
        info["minilm"] = dict(
            model=MINILM,
            revision=REVISION,
            device=device,
            seconds=time.monotonic() - began,
            dimensions=embeddings.shape[1],
            transformers=version("transformers"),
        )
    offset = 0
    for part, data in (("dev", groups), ("test", test)):
        for i, key in enumerate(sorted(data)):
            rows = data[key]
            end = offset + len(rows)
            values = dict(
                packed=np.stack([new for _, new in vectors[offset:end]]),
                old=np.stack([old for old, _ in vectors[offset:end]]),
                cases=np.array([r.case for r in rows]),
            )
            if cfg["minilm"]:
                values["semantic"] = embeddings[offset:end]
            path = directory / f"{part}-q{i}.npz"
            np.savez(path, **values)
            info["files"][path.name] = digest(path)
            offset = end
    return info


def worker(payload):
    phase, rank, mask, run, cfg, work = payload
    os.sched_setaffinity(0, mask)
    device = f"cuda:{rank}" if cfg["gpus"] else "cpu"
    with legacy.allocation(device, min(4, len(mask))):
        import torch

        from qcenn_qml.laya_v080 import evaluate, fit

        if cfg["gpus"]:
            torch.cuda.set_device(rank)
        torch.set_num_threads(min(4, len(mask)))
        results = []
        for job, seed, rows, val, meta in work:
            tick = time.monotonic()
            part = "dev" if phase == "train" else "test"
            with np.load(
                run / "features" / (part + "-" + job.split("-")[1] + ".npz"), allow_pickle=False
            ) as data:
                inputs = dict(data)
            if inputs.pop("cases").tolist() != [r.case for r in rows]:
                raise ValueError("Feature alignment changed")
            model = run / "models" / (job + ".npz")
            if phase == "train":
                validation = np.array([r.case in val for r in rows])
                if validation.all() or not validation.any():
                    raise ValueError("Missing train/validation coverage")
                targets = legacy.arrays(rows, cfg["teacher_weight"])[1]
                state, meta = fit(inputs, targets, validation, cfg, seed, device)
                np.savez(model, **state)
                record = dict(model_sha256=digest(model), metadata=meta)
            else:
                teacher = np.stack([r.teacher for r in rows])
                with np.load(model, allow_pickle=False) as f:
                    values = evaluate(inputs, teacher, cfg, dict(f), meta, device)
                np.savez(run / "test" / (job + ".npz"), **values)
                record = dict(width=values["width"], selected=meta["chosen"])
            record.update(job=job, device=device, seconds=time.monotonic() - tick)
            results.append(record)
            print(phase, device, job, round(record["seconds"], 2), "s", flush=True)
    return results


def parallel(phase, run, cfg, groups, splits, cpus, timeout, frozen=None):
    tasks = [
        (
            job,
            seed,
            groups[key],
            set(splits["validation"][str(seed)]) if phase == "train" else None,
            frozen[job]["metadata"] if frozen else None,
        )
        for job, seed, key in legacy.jobs(groups, cfg)
    ]
    n = cfg["gpus"] or min(len(tasks), len(cpus), 8)
    if n > len(tasks):
        raise ValueError("Fewer training tasks than GPUs. Increase seeds or reduce GPUs.")
    masks = [list(map(int, a)) for a in np.array_split(cpus, n)]
    with legacy.pool(n) as pool:
        batches = pool.map_async(
            worker, [(phase, i, masks[i], run, cfg, tasks[i::n]) for i in range(n)], chunksize=1
        ).get(timeout)
    records = {r["job"]: r for batch in batches for r in batch}
    if set(records) != {t[0] for t in tasks}:
        raise RuntimeError("Missing worker result")
    return records


def collect(run, cfg, test):
    stats = defaultdict(list)
    deltas = defaultdict(list)
    targets, circuits, labels = [], [], []
    comparisons = 2 * len(cfg["seeds"]) * sum(map(len, test.values()))
    for job, seed, key in legacy.jobs(test, cfg):
        rows = test[key]
        with np.load(run / "test" / (job + ".npz"), allow_pickle=False) as archive:
            z = dict(archive)
        names = z["names"].tolist()
        idx = names.index("nonlinear_parity")
        y = np.array([r.label for r in rows])
        t = np.stack([r.teacher for r in rows])
        teacher = [mode(v) for v in t]
        layout = StudyLayout(int(z["width"]), t.shape[1])
        labels.append(
            dict(
                job=job,
                workflow=key[0],
                schema=key[1],
                cases=[r.case for r in rows],
                gold=y.tolist(),
                teacher=t.tolist(),
            )
        )
        for i, name in enumerate(names):
            p = z["probabilities"][i]
            pred = [mode(v) for v in p]
            scores = dict(
                gold_accuracy=np.array([a == b for a, b in zip(pred, y, strict=True)]),
                teacher_agreement=np.array(
                    [a is not None and a == b for a, b in zip(pred, teacher, strict=True)]
                ),
                teacher_kl=z["kl"][i],
                teacher_tv=abs(t - p).sum(1) / 2,
                gold_brier=((np.eye(layout.labels)[y] - p) ** 2).sum(1),
            )
            if i == idx:
                scores.update(kl_floor=z["floor"], excess_kl=z["kl"][i] - z["floor"])
            stats[(seed, name)].append(scores)
            if name in (
                "cached",
                "selected_linear",
                "nonlinear_no_parity",
                "nonlinear_logistic",
                "minilm_classical",
            ):
                diff = z["kl"][idx] - z["kl"][i]
                # The pilot bootstrap resamples whole cases and accepts signed values.
                deltas[(seed, name)].extend(
                    dict(case=r.case, workflow=r.workflow, teacher_agreement=float(v))
                    for r, v in zip(rows, diff, strict=True)
                )
        for i, r in enumerate(rows):
            ref = z["probabilities"][idx, i]
            memory = np.concatenate([z["memory"][i, j, : len(c)] for j, c in enumerate(layout.cells)])
            targets.append((seed, r, ref, z["probabilities"][names.index("prior"), i]))
            circuits.append(
                (
                    layout.width,
                    memory,
                    z["angles"][i],
                    ref,
                    cfg["shots"],
                    100000 + 2 * len(circuits),
                    comparisons,
                )
            )
    write_json(run / "test" / "cases.json", labels)
    exact, paired = defaultdict(dict), defaultdict(dict)
    for (seed, name), blocks in stats.items():
        exact[seed][name] = {k: float(np.concatenate([v[k] for v in blocks]).mean()) for k in blocks[0]}
    for (seed, name), rows in deltas.items():
        paired[seed][name] = dict(
            mean=float(np.mean([r["teacher_agreement"] for r in rows])),
            case_ci95=legacy.agreement_interval(rows, seed),
        )
    return exact, paired, targets, circuits


def execute(run, a, resources, cpus):
    if a.phase != "test":
        run.mkdir(parents=True, exist_ok=False)
        (run / "models").mkdir()
        cfg = dict(
            synthetic=a.synthetic,
            data=str(a.data.resolve()) if a.data else None,
            widths=a.widths,
            sizes=a.sizes,
            seeds=a.seeds,
            shots=a.shots,
            steps=a.steps,
            gpus=a.gpus,
            teacher_weight=a.teacher_weight,
            minilm=a.minilm,
        )
        start = time.monotonic()
        legacy.prepare(run, cfg, cpus, a.timeout)
        groups, test, provenance = legacy.load_data(cfg)
        splits = legacy.partitions(groups, test, cfg["seeds"])
        features = prepare_features(run, cfg, groups, test, provenance, cpus, a.timeout)
        freeze = dict(
            version=VERSION,
            settings=cfg,
            resources=resources,
            sources=sources(),
            splits=splits,
            schemas=sorted(groups),
            provenance=provenance,
            features=features,
            commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            preparation_seconds=time.monotonic() - start,
        )
        tick = time.monotonic()
        freeze["models"] = parallel("train", run, cfg, groups, splits, cpus, a.timeout)
        freeze["training_seconds"] = time.monotonic() - tick
        write_json(run / "freeze.json", freeze)
        (run / "freeze.sha256").write_text(digest(run / "freeze.json"))
        print("FROZEN", run / "freeze.json", flush=True)
        if a.phase == "train":
            return 0
    tick = time.monotonic()
    if digest(run / "freeze.json") != (run / "freeze.sha256").read_text():
        raise ValueError("Freeze checksum mismatch")
    frozen = legacy.read(run / "freeze.json")
    if (
        frozen["version"] != VERSION
        or frozen["sources"] != sources()
        or frozen["resources"]["versions"] != resources["versions"]
    ):
        raise ValueError("Frozen software or dependency mismatch")
    cfg = {**frozen["settings"], "gpus": a.gpus}
    groups, test, provenance = legacy.load_data(cfg)
    splits = legacy.partitions(groups, test, cfg["seeds"])
    if (
        provenance != frozen["provenance"]
        or splits != frozen["splits"]
        or [list(k) for k in sorted(groups)] != frozen["schemas"]
    ):
        raise ValueError("Dataset or splits changed")
    for name, sha in frozen["features"]["files"].items():
        if digest(run / "features" / name) != sha:
            raise ValueError("Feature checksum mismatch")
    for job, entry in frozen["models"].items():
        if digest(run / "models" / (job + ".npz")) != entry["model_sha256"]:
            raise ValueError("Model checksum mismatch")
    (run / "test").mkdir()
    trials = parallel("test", run, cfg, test, splits, cpus, a.timeout, frozen["models"])
    exact, paired, targets, circuits = collect(run, cfg, test)
    before = time.monotonic()
    n = min(len(circuits), a.aer_workers)
    masks = mp.get_context("spawn").Queue()
    for mask in np.array_split(cpus, n):
        masks.put(list(map(int, mask)))
    print("AER", 2 * len(circuits), "circuits", n, "workers", flush=True)
    with legacy.pool(n, initializer=legacy.init_aer, initargs=(masks,)) as pool:
        measured = pool.map_async(legacy.measure, circuits, chunksize=2).get(a.timeout)
    elapsed = time.monotonic() - before
    metrics, raw = legacy.summarize(targets, measured)
    gates = {}
    for seed, values in metrics.items():
        v = values["original_counts"]
        gates[seed] = dict(
            lower_agreement_ge_080=v["agreement_case_ci95"][0] >= 0.80,
            teacher_tv_le_010=v["teacher_tv"] <= 0.10,
            beats_prior=v["teacher_tv"] < v["prior_tv"],
        )
    passed = all(m[v]["passed"] for m in measured for v in ("original", "compact"))
    status = "QUALITY_PASS" if all(all(g.values()) for g in gates.values()) else "QUALITY_FAILED"
    if cfg["synthetic"]:
        status = "SMOKE_ONLY"
    if not passed:
        status = "SIMULATION_CHECK_FAILED"
    write_json(run / "predictions.json", raw)
    report = dict(
        version=VERSION,
        status=status,
        gates=gates,
        synthetic=cfg["synthetic"],
        resources=resources,
        trials=trials,
        exact=exact,
        measured=metrics,
        parity_minus_control_kl=paired,
        preparation_seconds=frozen["preparation_seconds"],
        training_seconds=frozen["training_seconds"],
        evaluation_seconds=before - tick,
        aer_seconds=elapsed,
        aer_circuits=2 * len(measured),
        actual_shots=2 * len(measured) * cfg["shots"],
        measured_arm="nonlinear_parity",
        logical_cx_per_pass={
            k: sum(m[k]["ops"].get("cx", 0) for m in measured) for k in ("original", "compact")
        },
        freeze_sha256=digest(run / "freeze.json"),
    )
    write_json(run / "report.json", report)
    legacy.archive_results(run)
    receipt = legacy.read(run / "receipt.json")
    receipt["omitted"].append("features/")
    write_json(run / "receipt.json", receipt)
    print(status, run / "report.json", flush=True)
    return 0 if status in ("QUALITY_PASS", "SMOKE_ONLY") else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    for phase in ("all", "train", "test"):
        sub = subs.add_parser(phase, allow_abbrev=False)
        sub.add_argument("--root", type=Path, required=True)
        sub.add_argument("--cpus", type=int, default=320)
        sub.add_argument("--gpus", type=int, default=8)
        sub.add_argument("--aer-workers", type=int, default=80)
        sub.add_argument("--timeout", type=int, default=28800)
        if phase == "test":
            continue
        inputs = sub.add_mutually_exclusive_group()
        inputs.add_argument("--synthetic", action="store_true")
        inputs.add_argument("--data", type=Path)
        sub.add_argument("--minilm", action="store_true", help="Additional frozen semantic control")
        sub.add_argument("--widths", type=int, nargs="+", default=[8, 12, 16, 20, 24, 28, 32])
        sub.add_argument(
            "--sizes", type=int, nargs="+", choices=(1024, 2048, 4096), default=[1024, 2048, 4096]
        )
        sub.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43, 44, 45])
        sub.add_argument("--steps", type=int, default=256)
        sub.add_argument("--shots", type=int, default=4096)
        sub.add_argument("--teacher-weight", type=float, default=1.0)
    a = parser.parse_args()
    available = sorted(os.sched_getaffinity(0))
    if not (
        1 <= a.cpus <= len(available)
        and 0 <= a.gpus <= min(a.cpus, 8)
        and 1 <= a.aer_workers <= a.cpus
        and a.timeout > 0
    ):
        parser.error(f"Check resources, {len(available)} CPU slots available")
    if a.phase != "test" and not (
        8 <= min(a.widths) <= max(a.widths) <= 32
        and 128 <= a.shots <= 2**24
        and min(a.seeds) >= 0
        and a.steps > 0
        and 0 <= a.teacher_weight <= 1
        and all(len(set(s)) == len(s) for s in (a.widths, a.sizes, a.seeds))
    ):
        parser.error("Check width, seeds, shots, steps, target mix and duplicate arguments")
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
        cpus=cpus,
        gpus=a.gpus,
        devices=devices,
        aer_workers=a.aer_workers,
        versions={k: version(k) for k in ("numpy", "torch", "qiskit", "qiskit-aer", "scipy")},
    )
    with ExitStack() as stack:
        for cpu in cpus:
            lock = stack.enter_context(
                Path("/tmp", f"qcenn-laya-visibility-{os.getuid()}-cpu-{cpu}.lock").open("a")
            )
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(a.root.resolve(), a, resources, cpus)


if __name__ == "__main__":
    raise SystemExit(main())
