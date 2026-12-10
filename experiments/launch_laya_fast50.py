#!/usr/bin/env python3
"""Train quantum/classical Laya MCQ students and run six paired FastEval-50 tasks."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts"), str(ROOT/"experiments")]
import numpy as np
from threadpoolctl import threadpool_limits

from launch_qcenn_laya_v060 import allocation, make_aer
from qcenn_qml.laya_cases import TEACHER, probs
from qcenn_qml.laya_fast50 import (TASKS, TEACHER_REV, cohort, features, fingerprint, fit_family,
                                   predict, prediction, question_key, teacher_input)
from qcenn_qml.laya_pilot_data import digest, distribution, write_json
from qcenn_qml.laya_v060 import aer_counts

CTX = mp.get_context("spawn")
MODELS = ("laya_teacher", "quantum", "classical")
SIM = None


def read(path):
    return json.loads(Path(path).read_text())


def manifest(args):
    if args.manifest:
        m = read(args.manifest)
    else:
        if args.questions:
            sections = read(args.questions)["tasks"]
            tasks = {t: cohort(sections[t]["items"], t) for t in TASKS}
            sources = {"file_sha256": digest(args.questions), "selection": "first 50 in supplied order"}
        else:
            from evaluate_qwen35_reference import get_task
            from types import SimpleNamespace
            tasks, sources = {}, {}
            for task in TASKS:
                items, sources[task] = get_task(task, SimpleNamespace(limit=50, seed=args.seed, gpqa_csv=None))
                tasks[task] = cohort(items, task)
                print("DATA", task, len(tasks[task]), flush=True)
        from datasets import load_dataset
        from huggingface_hub import HfApi
        repo = "allenai/ai2_arc"
        rev = HfApi().dataset_info(repo, revision=args.train_revision).sha
        if not rev:
            raise ValueError("Missing ARC revision")
        pool = []
        seen = {question_key(r["question"]) for rows in tasks.values() for r in rows}
        for config in ("ARC-Challenge", "ARC-Easy"):
            ds = load_dataset(repo, config, split="train", revision=rev)
            for raw in ds:
                q = raw["question"]
                key = question_key(q)
                if key in seen:
                    continue
                choices = raw["choices"]
                labels = list(choices["label"])
                if raw["answerKey"] not in labels:
                    raise ValueError("ARC answer missing from option labels")
                row_id = config + "/" + str(raw["id"])
                order = list(range(len(labels)))
                random.Random(f"{args.seed}/{row_id}").shuffle(order)
                pool.append(dict(id=row_id, question=q, choices=[choices["text"][i] for i in order],
                                 gold=order.index(labels.index(raw["answerKey"]))))
                seen.add(key)
        random.Random(args.seed).shuffle(pool)
        train = cohort(pool, "arc-train", args.train)
        valid = cohort(pool[args.train:], "arc-validation", args.validation)
        m = dict(train=train, validation=valid, tasks=tasks, test_sources=sources,
                 train_source=dict(repo=repo, revision=rev, split="train"), seed=args.seed)
    if set(m["tasks"]) != set(TASKS):
        raise ValueError("Six prescribed benchmark tasks required")
    sets = [cohort(m[s], "arc-"+s, len(m[s])) for s in ("train", "validation")]
    if not all(sets):
        raise ValueError("Empty fit or validation cohort")
    for t in TASKS:
        if len(m["tasks"][t]) != 50:
            raise ValueError(f"{t}: require exactly 50 frozen items")
        m["tasks"][t] = cohort(m["tasks"][t], t)
    tr, va = ({question_key(r["question"]) for r in rows} for rows in sets)
    te = {question_key(r["question"]) for t in TASKS for r in m["tasks"][t]}
    if tr & va or tr & te or va & te:
        raise ValueError("Train/validation/test question overlap")
    m["train"], m["validation"] = sets
    return m


def worker_env(mask, threads):
    os.sched_setaffinity(0, mask)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[k] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    threadpool_limits(limits=threads)


def teacher_batches(jobs, size, slots):
    groups = defaultdict(list)
    for job in jobs:
        groups[job[1]].append(job)
    batches = []
    for group in groups.values():
        group.sort(key=lambda j: len(j[2]))
        batches.extend(group[i:i+size] for i in range(0, len(group), size))
    cost = lambda batch: len(batch) * max(len(j[2]) for j in batch)
    shards = [[] for _ in range(min(slots, len(batches)))]
    loads = [0]*len(shards)
    for batch in sorted(batches, key=cost, reverse=True):
        i = min(range(len(shards)), key=loads.__getitem__)
        shards[i].append(batch)
        loads[i] += cost(batch)
    return shards


def teacher_worker(slot, gpu_id, mask, threads, batches, snapshot, cache):
    worker_env(mask, threads)
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import laya
    torch.set_num_threads(threads)
    device = "cuda:0" if gpu_id is not None else "cpu"
    tick = time.monotonic()
    with allocation(device, threads):
        agent = laya.load(snapshot, device=device)
        if gpu_id is not None:
            torch.cuda.reset_peak_memory_stats()
        batch_seconds = defaultdict(float)
        processed = defaultdict(int)
        count = retries = 0
        for batch in batches:
            pending = [batch]
            while pending:
                chunk = pending.pop()
                _, (split, _), _, questions = chunk[0]
                began = time.perf_counter()
                try:
                    with torch.inference_mode():
                        outputs = agent.predict_batch([j[2] for j in chunk], questions, batch_size=len(chunk))
                except torch.cuda.OutOfMemoryError:
                    if device == "cpu" or len(chunk) == 1:
                        raise
                    retries += 1
                    mid = len(chunk)//2
                    pending.extend([chunk[mid:], chunk[:mid]])
                    torch.cuda.empty_cache()
                    continue
                if gpu_id is not None:
                    torch.cuda.synchronize()
                batch_seconds[split] += time.perf_counter()-began
                processed[split] += len(chunk)
                for (key, _, _, _), res in zip(chunk, outputs, strict=True):
                    q = questions["answer"]
                    p = probs(res["answers"]["answer"], q, sorted(q["criteria"]))
                    with tempfile.NamedTemporaryFile("w", dir=cache, delete=False) as f:
                        json.dump(p.tolist(), f, allow_nan=False)
                    Path(f.name).replace(cache/(key+".json"))
                count += len(chunk)
            print("TEACHER", slot, count, flush=True)
        return dict(slot=slot, device=gpu_id or "cpu", cpu_threads=threads, questions=count,
                    hardware=torch.cuda.get_device_name(0) if gpu_id is not None else "CPU",
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if gpu_id is not None else 0,
                    predict_worker_seconds=dict(batch_seconds), predicted_per_split=dict(processed),
                    oom_batch_splits=retries, seconds=time.monotonic()-tick)


def teacher(rows, args, mask):
    from huggingface_hub import HfApi, snapshot_download
    revision = args.teacher_revision
    if len(revision) != 40:
        revision = HfApi().model_info(TEACHER, revision=revision).sha
    sdk = version("laya")
    cache = args.teacher_cache / revision / sdk
    cache.mkdir(parents=True, exist_ok=True)
    jobs, keys = {}, []
    for row in rows:
        state, q = teacher_input(row)
        key = fingerprint([state, q])
        keys.append(key)
        if not (cache/(key+".json")).is_file():
            split = row["task"] if row["task"] in ("arc-train", "arc-validation") else "test"
            jobs[key] = (key, (split, len(row["choices"])), state, q)
    stats = []
    if jobs:
        ids = [None]
        if args.gpus:
            # Query in a short-lived process: parent never acquires CUDA contexts.
            n = int(subprocess.check_output([sys.executable, "-c",
                    "import torch; print(torch.cuda.device_count())"], text=True, timeout=60))
            if n < args.gpus:
                raise ValueError(f"Requested {args.gpus} GPUs, CUDA sees {n}")
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            ids = (visible.split(",") if visible else list(map(str, range(n))))[:args.gpus]
            if len(set(ids)) != args.gpus:
                raise ValueError("Duplicate visible GPU identifiers")
        path = snapshot_download(TEACHER, revision=revision, allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        shards = teacher_batches(jobs.values(), args.teacher_batch, len(ids))
        masks = np.array_split(mask, len(shards))
        with ProcessPoolExecutor(len(shards), mp_context=CTX) as pool:
            futures = [pool.submit(teacher_worker, i, ids[i], list(map(int, masks[i])),
                                   min(args.host_threads, len(masks[i])), batches, str(Path(path).resolve()), cache)
                       for i, batches in enumerate(shards)]
            stats = [f.result() for f in futures]
    ys = [distribution(read(cache/(k+".json")), len(r["choices"])) for k, r in zip(keys, rows, strict=True)]
    return ys, dict(repo=TEACHER, revision=revision, sdk=sdk, cache_misses=len(jobs),
                    cache_hits=len(set(keys))-len(jobs), workers=stats)


def initialize_eval(mask, model, width, shots, seed):
    global SIM, QUANTUM, CLASSICAL, WIDTH, SHOTS, SEED
    worker_env(mask, 1)
    SIM = make_aer(1)
    with np.load(model, allow_pickle=False) as z:
        QUANTUM, CLASSICAL = z["quantum"], z["classical"]
    WIDTH, SHOTS, SEED = width, shots, seed


def eval_one(job):
    row, f, teacher_p = job
    tick = time.perf_counter()
    p, spec = predict(f, WIDTH, QUANTUM, True)
    bound = time.perf_counter()
    ref = predict(f, WIDTH, CLASSICAL, False)[0]
    classical_seconds = time.perf_counter()-bound
    h = fingerprint([row["question"], row["choices"]])
    seed = int(fingerprint([SEED, row["task"], row["id"], h])[:8], 16)
    began = time.perf_counter()
    counts, resources = aer_counts(SIM, *spec, SHOTS, seed)
    aer_seconds = time.perf_counter()-began
    measured = counts / SHOTS
    choices = dict(zip(MODELS, map(prediction, (teacher_p, counts, ref))))
    return dict(task=row["task"], id=row["id"], item_sha256=h, gold=row["gold"], choices=len(p),
                predictions=choices, teacher=teacher_p.tolist(), classical=ref.tolist(), exact=p.tolist(),
                counts=counts.tolist(), aer_tv=float(abs(p-measured).sum()/2), circuit=resources,
                classical_seconds=classical_seconds, quantum_binding_seconds=bound-tick,
                aer_seconds=aer_seconds, seconds=time.perf_counter()-tick)


def summarize(rows, shots):
    if len(rows) != 300:
        raise ValueError("Incomplete paired evaluation")
    tasks = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        if len(group) != 50 or len({r["id"] for r in group}) != 50:
            raise ValueError(f"Incomplete or duplicated {task} results")
        correct = {m: sum(r["predictions"][m] == r["gold"] for r in group) for m in MODELS}
        tasks[task] = dict(n=50, correct=correct, accuracy={m: c/50 for m, c in correct.items()},
                           student_teacher_agreement=sum(r["predictions"]["quantum"] is not None and
                           r["predictions"]["quantum"] == r["predictions"]["laya_teacher"] for r in group)/50)
    ok = all(sum(r["counts"]) == shots and r["aer_tv"] <= math.sqrt(
        (r["choices"]*math.log(2)+math.log(len(rows)/.01))/(2*shots)) for r in rows)
    return tasks, ok


def run(args, report):
    mask = sorted(os.sched_getaffinity(0))[:args.cpus]
    if len(mask) < max(1, args.gpus):
        raise ValueError("Insufficient allocated CPU slots for teacher workers")
    # Spawned processes import numerical libraries before their initializer.
    # Limit native pools at import time as well as inside each worker.
    worker_env(mask, 1)
    report["source_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                             capture_output=True, text=True).stdout.strip() or None
    report["versions"] = {p: version(p) for p in ("numpy", "qiskit-aer", "torch", "laya")}
    # Reserve CPU time for simultaneous feature encoding and teacher inference.
    reserve = max(args.gpus, min(max(1, len(mask)-1), max(1, args.gpus)*args.host_threads))
    tmask, fmask = mask[:reserve], mask[reserve:] or mask
    workers = min(args.cpu_workers, len(fmask))
    report["allocation"] = dict(allowed_cpus=len(mask), requested_gpus=args.gpus, feature_workers=workers,
                                eval_workers=min(args.cpu_workers, len(mask)), teacher_cpu_slots=len(tmask))
    tick = time.perf_counter()
    m = manifest(args)
    write_json(args.root/"manifest.json", m)
    report["manifest_sha256"] = digest(args.root/"manifest.json")
    report["data_sources"] = {k:m[k] for k in ("train_source", "test_sources") if k in m}
    report["cohort_seed"] = m.get("seed")

    report["timings"]["data"] = time.perf_counter()-tick
    train, valid = m["train"], m["validation"]
    test = [r for t in TASKS for r in m["tasks"][t]]
    rows = train+valid+test
    tick = time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=CTX, initializer=worker_env, initargs=(fmask, 1)) as pool:
        # Only model inputs cross this boundary; gold labels stay in the coordinator.
        xs = pool.map(features, ({"question": r["question"], "choices": r["choices"]} for r in rows), chunksize=8)
        ys, report["teacher"] = teacher(rows, args, tmask)
        fs = list(xs)
    report["timings"]["teacher_and_encoding"] = time.perf_counter()-tick
    write_json(args.root/"report.json", report)
    cut = len(train)+len(valid)
    targets = [.5*p + .5*np.eye(len(p))[r["gold"]] for r, p in zip(rows[:cut], ys[:cut], strict=True)]
    tick = time.perf_counter()
    with threadpool_limits(limits=min(8, len(mask))):
        fit_args = (fs[:len(train)], targets[:len(train)], fs[len(train):cut], targets[len(train):])
        width, qp, qhist = fit_family(*fit_args, args.qubits, True)
        _, cp, chist = fit_family(*fit_args, [width], False)
    print("FIT selected", width, "qubits on validation;", len(qp), "coefficients per student", flush=True)
    model = args.root/"model.npz"
    np.savez(model, quantum=qp, classical=cp, width=width)
    report.update(selected_qubits=width, coefficients_per_student=len(qp), checkpoint_sha256=digest(model),
                  validation={"quantum": qhist, "classical": chist}, train_questions=len(train),
                  validation_questions=len(valid))
    report["timings"]["fit_and_freeze"] = time.perf_counter()-tick
    write_json(args.root/"report.json", report)
    tick = time.perf_counter()
    workers = min(args.cpu_workers, len(mask), len(test))
    with ProcessPoolExecutor(workers, mp_context=CTX, initializer=initialize_eval,
                             initargs=(mask, model, width, args.shots, args.seed)) as pool:
        measured = []
        for result in pool.map(eval_one, zip(test, fs[cut:], ys[cut:], strict=True), chunksize=2):
            measured.append(result)
            if len(measured) % 50 == 0:
                print("EVAL", len(measured), "/", len(test), flush=True)
    report["timings"]["evaluation"] = time.perf_counter()-tick
    tasks, ok = summarize(measured, args.shots)
    write_json(args.root/"predictions.json", measured)
    report.update(tasks=tasks, predictions_sha256=digest(args.root/"predictions.json"),
                  measured_circuits=len(measured), total_shots=len(measured)*args.shots,
                  status="COMPLETE_DIAGNOSTIC" if ok else "SIMULATION_CHECK_FAILED")
    report["evaluation_worker_seconds"] = {k:sum(r[k] for r in measured)
                                           for k in ("quantum_binding_seconds", "aer_seconds", "classical_seconds")}
    print("task             Laya     quantum  classical   n")
    for t, s in tasks.items():
        print(f"{t:15}", *(f"{s['accuracy'][k]:8.1%}" for k in MODELS), s["n"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/laya-fast50"))
    p.add_argument("--gpus", type=int, default=8, help="0 uses a CPU teacher")
    p.add_argument("--cpus", type=int, default=320)
    p.add_argument("--cpu-workers", type=int, default=32)
    p.add_argument("--host-threads", type=int, default=8)
    p.add_argument("--teacher-batch", type=int, default=16)
    p.add_argument("--teacher-cache", type=Path, default=Path("results/laya-fast50-teacher-cache"))
    p.add_argument("--teacher-revision", default=TEACHER_REV)
    p.add_argument("--train-revision", default="main")
    p.add_argument("--qubits", nargs="+", type=int, choices=range(24,33), default=[24,28,32])
    p.add_argument("--train", type=int, default=384)
    p.add_argument("--validation", type=int, default=64)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--seed", type=int, default=12345)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Replay a previously saved full cohort")
    source.add_argument("--questions", type=Path, help="Use first 50 items per task from a supplied manifest")
    a = p.parse_args()
    if not 0 <= a.gpus <= 8 or min(a.cpus, a.cpu_workers, a.host_threads, a.teacher_batch,
                                    a.train, a.validation, a.shots) < 1:
        p.error("Expected 0..8 GPUs and positive budgets")
    a.root.mkdir(parents=True, exist_ok=False)
    report = dict(status="RUNNING", settings={k:str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
                  timings={})
    tick = time.perf_counter()
    write_json(a.root/"report.json", report)
    try:
        run(a, report)
    except BaseException as e:
        report.update(status="FAILED", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        report["timings"]["total"] = time.perf_counter()-tick
        write_json(a.root/"report.json", report)
        print("STATUS", report["status"], flush=True)
    return 0 if report["status"] == "COMPLETE_DIAGNOSTIC" else 2


if __name__ == "__main__":
    raise SystemExit(main())
