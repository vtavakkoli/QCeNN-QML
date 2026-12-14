"""V8.9.1: assist a live, pinned V8.9 final controller without signalling it."""

import argparse
import concurrent.futures
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
NATIVE = BASE / "scripts/run_qcenn_v890_quantum.py"
ARMS = ("linked", "independent", "dephased", "causal")
SEEDS = range(890, 895)
FITS = [f"{arm}-{seed}" for seed in SEEDS for arm in ARMS]
SCORES = [
    f"{kd}/{arm}-{seed}" for kd in ("kd0", "kd35") for arm in ARMS for seed in SEEDS
]
PANELS = json.loads((HERE / "panel_ids.json").read_text())
VERSION = "qcenn-v8.9.0-quantum-first"
WIKI = "3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925"


def require(ok, message):
    if not ok:
        raise RuntimeError(str(message))


def read(p):
    return json.loads(p.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log(*args):
    print(time.strftime("%FT%T"), *args, flush=True)


def complete(run):
    return (run / "fit.done").is_file()


def status(root):
    for kd in ("kd0", "kd35"):
        runs = [root / kd / name for name in FITS]
        log(kd, sum(map(complete, runs)), "/ 20 fits")
        for d in runs:
            if d.is_dir() and not complete(d):
                p = d / "training.json"
                hist = read(p)["history"] if p.exists() else []
                log(
                    "IN PROGRESS OR PARTIAL",
                    d.name,
                    "last validation",
                    hist[-1]["step"] if hist else "pending",
                )
    for logfile in sorted(
        (root / ".parallel").glob("workers-*/train/kd35/*/worker.log")
    ):
        name = logfile.parent.name
        if complete(root / "kd35" / name):
            continue
        with logfile.open("rb") as f:
            f.seek(max(0, logfile.stat().st_size - 4096))
            for line in reversed(f.read().decode(errors="replace").splitlines()):
                if line.startswith("V89_STEP "):
                    log("HELPER last logged step", name, line.split()[3], "/ 8192")
                    break
    log(
        "Analysis",
        sum(scored(root / k) for k in SCORES),
        "/ 40",
        "FastEval",
        sum(fast_done(root / k) for k in SCORES),
        "/ 40",
    )


def scored(d):
    return all(
        (d / k).is_file() for k in ("analysis.json", "history.json", "predictions.json")
    )


def fast_done(d):
    return all((d / f"fast50-{t}.json").is_file() for t in PANELS)


def controller(root):
    # The pinned run.sh keeps descriptor 9 open for its entire life. A lock
    # alone could belong to another node, an orphaned child or another plan.
    lock = root / "controller.lock"
    with lock.open("r+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError(
                "No live final controller. See qd-tests/README.md for recovery."
            )
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid() or not (proc / "fd/9").samefile(lock):
                continue
            args = (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")
            if (
                len(args) != 3
                or Path(args[0]).name != "bash"
                or args[2] != "final"
                or not (proc / "cwd" / args[1]).samefile(HERE / "run.sh")
            ):
                continue
            env = dict(
                s.split("=", 1)
                for s in os.fsdecode((proc / "environ").read_bytes()).split("\0")
                if "=" in s
            )
            return proc, {
                k: env[k]
                for k in (
                    "DEVICE",
                    "CUDA_VISIBLE_DEVICES",
                    "CUDA_DEVICE_ORDER",
                    "SLURM_JOB_ID",
                    "PY",
                    "WIKI_FILE",
                )
                if k in env
            }
        except (OSError, UnicodeError):
            continue
    raise RuntimeError(
        "Cannot identify the local final controller. Run in its original allocation."
    )


def worker_devices(env, visible, requested):
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "SLURM_JOB_ID"):
        require(
            env.get(key) == os.environ.get(key),
            f"{key} differs from running controller",
        )
    device = env.get("DEVICE") or "cuda:0"
    require(device.startswith("cuda:"), "Expected a CUDA final controller")
    primary = int(device.split(":")[1])
    require(0 <= primary < visible, "Primary device outside visible GPUs")
    count = min(visible, 8) if requested is None else requested
    require(
        2 <= count <= visible,
        f"Requested {count} GPUs including primary, {visible} visible",
    )
    mask = env.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        ids = [v.strip() for v in mask.split(",")][:visible]
        require(
            len(ids) == visible and all(ids) and len(set(ids)) == visible,
            "Ambiguous CUDA_VISIBLE_DEVICES",
        )
    return [i for i in range(visible) if i != primary][: count - 1]


def verify_plan(root, device):
    manifest = (HERE / "SHA256SUMS").read_bytes()
    require(
        manifest == (root / "sources.sha256").read_bytes(), "Source manifest changed"
    )
    plan = hashlib.sha256(f"final {device}\n".encode() + manifest).hexdigest()
    require(
        (root / "plan.sha").read_text().strip() == plan, "Wrong final plan or device"
    )
    subprocess.run(
        ["sha256sum", "--quiet", "-c", HERE / "SHA256SUMS"], cwd=BASE, check=True
    )
    cache = digest(root / "cache/cache.json")
    teacher = read(root / "teacher/teacher.json")
    require(
        teacher["cache_sha256"] == cache
        and teacher["scope"] == "train-only causal targets"
        and teacher["topk"] == 64
        and teacher["sha256"] == digest(root / "teacher/targets.pt"),
        "Teacher targets do not match this run",
    )
    return cache, teacher


def validate(d, cache, teacher):
    arm, seed = d.name.split("-")
    r = read(d / "training.json")
    a = r["args"]
    require(
        r["status"] == "COMPLETE_CANDIDATE"
        and r["steps_completed"] == 8192
        and r["history"][-1]["step"] == 8192
        and r["cache_sha256"] == cache
        and r["checkpoint_sha256"] == digest(d / "candidate.pt")
        and r["teacher_distillation"] == teacher
        and r["kd_weight"] == (0.35 if teacher else 0)
        and r["version"] == ("v890-paper-dephased" if arm == "dephased" else VERSION)
        and r["mode"] == ("ar" if arm == "causal" else "diffusion")
        and r["config"]["linked"] == (arm != "independent")
        and a["seed"] == int(seed)
        and a["passes"] == 2
        and a["prior_alpha"] == 0.1
        and r["global_batch"] == 64
        and r["world_size"] == 1,
        f"Invalid candidate {d}",
    )
    require(
        a["steps"] == 8192
        and a["eval_interval"] == 512
        and a["validation_targets"] == 1024
        and a["lr"] == 0.003
        and a["chunk"] == 16
        and a["rollin_warmup"] == 512
        and a["batch"] == 64
        and a["kd_batch"] == 16
        and r["config"]["context"] == 192
        and r["config"]["block"] == 8,
        f"Unexpected final settings {d}",
    )
    return r["checkpoint_sha256"]


def train_cmd(root, d):
    arm, seed = d.name.split("-")
    tool = HERE / "control.py" if arm == "dephased" else NATIVE
    return [
        tool,
        "train",
        "--cache",
        root / "cache",
        "--run",
        d,
        "--device",
        "cuda:0",
        "--threads",
        "1",
        "--mode",
        "ar" if arm == "causal" else "diffusion",
        "--readout",
        "independent" if arm == "independent" else "linked",
        "--prior-alpha",
        ".1",
        "--seed",
        seed,
        "--batch",
        "64",
        "--steps",
        "8192",
        "--eval-interval",
        "512",
        "--validation-targets",
        "1024",
        "--chunk",
        "16",
        "--passes",
        "2",
        "--lr",
        ".003",
        "--rollin-warmup",
        "512",
        "--kd-weight",
        ".35",
        "--teacher-cache",
        root / "teacher",
        "--kd-batch",
        "16",
    ]


def worker_env(gpu, threads):
    env = os.environ.copy()
    mask = env.get("CUDA_VISIBLE_DEVICES")
    # Preserve the physical ID or UUID at this logical index, including
    # reordered SLURM masks. Each child sees its assigned GPU as cuda:0.
    env["CUDA_VISIBLE_DEVICES"] = mask.split(",")[gpu].strip() if mask else str(gpu)
    env["PYTHONPATH"] = os.pathsep.join(
        map(
            str,
            (
                BASE / "src",
                BASE / "scripts",
                BASE / "examples",
                HERE,
                env.get("PYTHONPATH", ""),
            ),
        )
    )
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(threads)
    env.update(RAYON_NUM_THREADS="1", HF_HUB_DISABLE_TELEMETRY="1")
    return env


def run_job(cmd, env, logfile, lock, timeout):
    with logfile.open("a") as f:
        print(json.dumps(list(map(str, cmd))), file=f, flush=True)
        subprocess.run(
            [sys.executable, "-u", *cmd],
            cwd=BASE,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
            pass_fds=(lock.fileno(),),
        )


def unfinished(root, phase):
    if phase == "train":
        return [
            root / "kd35" / name for name in FITS if not complete(root / "kd35" / name)
        ]
    done = scored if phase == "score" else fast_done
    return [root / name for name in SCORES if not done(root / name)]


def eligible(root, phase, d):
    # The original shell always consumes the first unfinished job in order.
    # Leave that slot to it, even when its output directory does not yet exist.
    queue = unfinished(root, phase)
    return d in queue[1:] and (phase != "train" or not os.path.lexists(d))


def publish_fit(root, stage, d):
    if not eligible(root, "train", d):
        return False
    # The controller checks fit.done before entering the directory. Expose a
    # complete tree in one same-filesystem rename, never individual weights.
    (stage / "fit.done").touch(exist_ok=False)
    try:
        # RENAME_NOREPLACE also protects an empty primary directory between
        # mkdir and training.json. Some distributed filesystems lack this flag.
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        if rename(-100, os.fsencode(stage), -100, os.fsencode(d), 1) != 0:
            code = ctypes.get_errno()
            if code not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise OSError(code, os.strerror(code), str(d))
            # On these mounts leave the immutable staged fit in place and use
            # atomic, exclusive symlink creation. Never replace a directory.
            os.symlink(os.path.relpath(stage, d.parent), d, target_is_directory=True)
    except OSError:
        (stage / "fit.done").unlink()
        if os.path.lexists(d):
            return False
        raise
    return True


def publish_file(src, dest):
    # Hard link the final immutable JSON only. No overwrite of earlier work.
    try:
        os.link(src, dest)
    except FileExistsError:
        require(read(src) == read(dest), f"Conflicting output {dest}")


def assist_one(ctx, phase, d, gpu):
    root, session, cache, teacher, wiki, lock, args = ctx
    work = session / phase / d.parent.name / d.name
    work.mkdir(parents=True)
    env = worker_env(gpu, args.threads)
    stage = work / d.name
    log("START", phase, d.relative_to(root), "GPU", gpu)

    def run(*cmd):
        run_job(cmd, env, work / "worker.log", lock, args.timeout)

    if phase == "train":
        run(*train_cmd(root, stage))
        validate(stage, cache, teacher)
        require(
            (args.primary / "fd/9").samefile(root / "controller.lock"),
            "Controller exited",
        )
        if not publish_fit(root, stage, d):
            log("PRIMARY REACHED", d.name, "kept private result", stage)
            return
    else:
        stage.mkdir()
        for name in ("training.json", "tokenizer", "candidate.pt"):
            (stage / name).symlink_to(d / name)
        sha = read(d / "training.json")["checkpoint_sha256"]
        outputs = []
        if phase == "score":
            if not (d / "analysis.json").exists():
                run(
                    HERE / "evaluate.py",
                    root / "cache",
                    wiki,
                    stage,
                    "--windows",
                    "0",
                    "--prompts",
                    "512",
                    "--tokens",
                    "64",
                    "--refine",
                    "1",
                    "--device",
                    "cuda:0",
                )
                a = read(stage / "analysis.json")
                require(
                    a["sha"] == sha
                    and len(a["gen"]) == len(read(stage / "predictions.json")) == 512
                    and a["wiki_sha"] == WIKI
                    and a["tokens"] == 64
                    and a["refine"] == 1,
                    d,
                )
                outputs.extend(["predictions.json", "analysis.json"])
            if not (d / "history.json").exists():
                run(
                    HERE / "history_test.py",
                    root / "cache",
                    stage,
                    "--device",
                    "cuda:0",
                )
                require(read(stage / "history.json")["checkpoint"] == sha, d)
                outputs.append("history.json")
        else:
            run(HERE / "fast.py", root, "--one", stage, "--device", "cuda:0")
            for task, panel in PANELS.items():
                name = f"fast50-{task}.json"
                r = read(stage / name)
                require(
                    r["checkpoint_sha256"] == sha
                    and r["status"] == "COMPLETE_DIAGNOSTIC"
                    and r["task"] == task
                    and r["n"] == 50
                    and [i["item_sha256"] for i in r["rows"]] == panel["ids"],
                    name,
                )
                outputs.append(name)
        require(
            (args.primary / "fd/9").samefile(root / "controller.lock"),
            "Controller exited",
        )
        if not eligible(root, phase, d):
            log("PRIMARY REACHED", d.name, "kept private reports", work)
            return
        for name in outputs:
            publish_file(stage / name, d / name)
    log("PUBLISHED", phase, d.relative_to(root), "GPU", gpu)


def dispatch(ctx, phase, devices, alive, execute=assist_one):
    root = ctx[0]
    free = list(devices)
    active = {}
    attempted = set()
    with concurrent.futures.ThreadPoolExecutor(len(devices)) as pool:
        while True:
            require(
                alive(), "Original controller exited. Check its log before resuming."
            )
            pending = unfinished(root, phase)
            if not pending and not active:
                return
            for d in reversed(pending[1:]):
                if not free:
                    break
                if d in attempted or not eligible(root, phase, d):
                    continue
                gpu = free.pop()
                attempted.add(d)
                active[pool.submit(execute, ctx, phase, d, gpu)] = gpu
            if not active:
                if phase == "fast":
                    return  # primary finishes the remaining panel(s)
                time.sleep(5)
                continue
            finished, _ = concurrent.futures.wait(
                active, timeout=15, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in finished:
                free.append(active.pop(future))
                future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "check", "assist"])
    parser.add_argument("--out", type=Path, default=BASE / "results/qdiffusion-final")
    parser.add_argument(
        "--gpus",
        type=int,
        help="Total GPUs including original controller (default up to 8)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU library threads per evaluation worker",
    )
    parser.add_argument(
        "--timeout", type=int, default=43200, help="Seconds per helper subprocess"
    )
    args = parser.parse_args()
    root = args.out.resolve(strict=True)
    status(root)
    if args.action == "status":
        return
    require(os.getenv("WORLD_SIZE", "1") == "1", "Run once outside torchrun")
    require(args.timeout > 0 and args.threads > 0, "Invalid thread count or timeout")
    proc, env = controller(root)
    args.primary = proc
    require(all(complete(root / "kd0" / n) for n in FITS), "Wait for all 20 kd0 fits")
    require((root / "teacher/teacher.json").is_file(), "Wait for the teacher cache")
    import torch

    require(
        sys.platform.startswith("linux") and hasattr(ctypes.CDLL(None), "renameat2"),
        "Require Linux with renameat2 support",
    )
    visible = torch.cuda.device_count()
    devices = worker_devices(env, visible, args.gpus)
    cpus = len(os.sched_getaffinity(0))
    require(
        (len(devices) + 1) * args.threads <= cpus,
        f"Only {cpus} CPUs allowed by affinity",
    )
    cache, teacher = verify_plan(root, env.get("DEVICE") or "cuda:0")
    wiki = Path(env.get("WIKI_FILE") or root / "wiki.parquet")
    if not wiki.is_absolute():
        wiki = BASE / wiki
    require(digest(wiki) == WIKI, "Unexpected WikiText file")
    require(
        all((root / "panels" / f"{task}.json").is_file() for task in PANELS),
        "Missing FastEval inputs",
    )

    def alive():
        try:
            return (proc / "fd/9").samefile(root / "controller.lock")
        except OSError:
            return False

    require(
        os.path.samefile(sys.executable, BASE / (env.get("PY") or sys.executable)),
        "Use the same Python as the primary run",
    )
    log(
        "Primary PID",
        proc.name,
        "reserved",
        env.get("DEVICE") or "cuda:0",
        "helper GPUs",
        devices,
        "CPU affinity",
        cpus,
    )
    folder = root / ".parallel"
    folder.mkdir(exist_ok=True)
    with (folder / "assist.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A helper is already active for this campaign") from None
        verified = set()

        def verify_fits():
            for name in SCORES:
                d = root / name
                if d not in verified and complete(d):
                    validate(d, cache, teacher if d.parent.name == "kd35" else None)
                    verified.add(d)

        verify_fits()
        require(alive(), "Controller ended during preflight")
        for d in unfinished(root, "train")[1:]:
            require(
                not os.path.lexists(d),
                f"Unexpected partial directory {d}. Inspect before assisting.",
            )
        if args.action == "check":
            log("READY", len(verified), "verified checkpoints")
            return
        session = Path(tempfile.mkdtemp(prefix="workers-", dir=folder))
        info = {
            "pid": os.getpid(),
            "controller": int(proc.name),
            "gpus": devices,
            "cpus": cpus,
            "masks": [
                worker_env(g, args.threads)["CUDA_VISIBLE_DEVICES"] for g in devices
            ],
            "torch": torch.__version__,
            "python": sys.version,
            "launcher": digest(Path(__file__)),
            "plan": (root / "plan.sha").read_text().strip(),
            "cache": cache,
            "teacher": teacher["sha256"],
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
            ).strip(),
            "timeout": args.timeout,
            "threads": args.threads,
        }
        (session / "session.json").write_text(json.dumps(info, indent=2))
        log("SESSION", session)
        ctx = root, session, cache, teacher, wiki, lock, args
        dispatch(ctx, "train", devices, alive)
        verify_fits()
        require(len(verified) == 40, "Scoring requires every verified fit")
        log("All 40 checkpoints verified")
        for phase in ("score", "fast"):
            dispatch(ctx, phase, devices, alive)
        status(root)
        log(
            "Helper finished. The original controller owns remaining work, summary and Aer."
        )


if __name__ == "__main__":
    main()
