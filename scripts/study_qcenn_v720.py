"""One independent layer candidate per GPU, then paired evaluation of the selected model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from run_qcenn_v650 import TASKS
from run_qcenn_v700 import sha, write


def read(path):
    return json.loads(path.read_text())


def select(root, layers):
    candidates = []
    for layer in layers:
        run = root / f"layer-{layer}"
        report = read(run / "report.json")
        if report["checkpoint_sha256"] != sha(run/"student.pt"):
            raise ValueError(f"Incomplete layer {layer}")
        if report["eligible"]:
            candidates.append((report["validation"]["quantum"]["kl"], layer))
    if not candidates:
        raise RuntimeError("No replacement passed validation. Inspect layer reports.")
    kl, layer = min(candidates)
    write(root / "selection.json", dict(layer=layer, kl=kl, criterion="lowest eligible validation KL"))
    return root / f"layer-{layer}"


def benchmark(root, task, device, threads):
    from evaluate_qwen35_reference import get_task
    from fast_eval_qcenn_v720 import evaluate
    from run_qcenn_v720 import load, QuantumMLP, Skip

    torch.set_num_threads(threads)
    layer = read(root / "selection.json")["layer"]
    run = root / f"layer-{layer}"
    state = torch.load(run/"student.pt", map_location="cpu", weights_only=True)
    data = get_task(task, argparse.Namespace(limit=50, seed=12345, gpqa_csv=None))
    lm, tok = load(state["model"], state["revision"], device)
    block = lm.model.layers[layer]
    modules = {"native": block.mlp, "skip": Skip()}
    for name in ("classical", "quantum"):
        replacement = QuantumMLP(lm.config.hidden_size, classical=name=="classical")
        replacement.load_state_dict(state[name])
        modules[name] = replacement.to(device).eval()
    for name, module in modules.items():
        block.mlp = module
        evaluate(lm, tok, task, root/"fast50"/name/(task+".json"),
                 dict(control=name, checkpoint=sha(run/"student.pt")), items_manifest=data)


def summarize(root):
    totals = {}
    manifest = {}
    for control in ("native", "skip", "classical", "quantum"):
        counts = {}
        for task in TASKS:
            report = read(root/"fast50"/control/(task+".json"))
            items = [r["item_sha256"] for r in report["rows"]]
            if len(items) != 50 or manifest.setdefault(task, items) != items:
                raise RuntimeError(f"Unpaired {control} {task}")
            counts[task] = report["correct"]
        totals[control] = dict(by_task=counts, correct=sum(counts.values()), n=50*len(TASKS))
    selected = root / f"layer-{read(root/'selection.json')['layer']}"
    totals["generation_degenerate"] = read(selected/"quantum-exact.json")["degenerate"]
    write(root/"summary.json", totals)
    print(json.dumps(totals, indent=2))


def parallel(root, jobs, threads):
    workers = []
    try:
        for name, command in jobs:
            with (root/(name+".log")).open("w") as log:
                process = subprocess.Popen([sys.executable, "-u", *command], stdout=log,
                                           stderr=subprocess.STDOUT, env=dict(os.environ,
                                           OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                                           TOKENIZERS_PARALLELISM="false"))
            workers.append((name, process))
        while any(p.poll() is None for _, p in workers):
            failed = [name for name, p in workers if p.poll() not in (0, None)]
            if failed:
                raise RuntimeError(f"Check logs for {failed}")
            time.sleep(2)
        for name, process in workers:
            if process.returncode:
                raise RuntimeError(f"Check {root}/{name}.log")
    finally:
        for _, proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for _, proc in workers:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", choices=["smol", "qwen"], default="qwen")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--chat-file", type=Path)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.task:
        return benchmark(root, args.task, args.device, args.threads)
    if torch.cuda.device_count() < 8:
        parser.error("The full study requires eight visible GPUs. For a single layer use run_qcenn_v720.py")
    layers = [6, 9, 12, 15, 16, 19, 22, 25] if args.base=="smol" else [8, 12, 16, 18, 20, 23, 26, 30]
    runner = str(Path(__file__).with_name("run_qcenn_v720.py"))
    if not args.eval_only:
        from huggingface_hub import hf_hub_download, snapshot_download
        from run_qcenn_v720 import MODELS
        model, revision = MODELS[args.base]
        data = args.chat_file or Path(hf_hub_download("databricks/databricks-dolly-15k",
            "databricks-dolly-15k.jsonl", repo_type="dataset", revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"))
        snapshot_download(model, revision=revision, allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"])
        root.mkdir(parents=True, exist_ok=False)
        print("FITTING", model, layers, flush=True)
        parallel(root, [(f"fit-{layer}", [runner, "fit", "--run", str(root/f"layer-{layer}"),
                  "--base", args.base, "--layer", str(layer), "--chat-file", str(data),
                  "--device", f"cuda:{gpu}", "--threads", str(args.threads)])
                  for gpu, layer in enumerate(layers)], args.threads)
        run = select(root, layers)
    else:
        run = root / f"layer-{read(root/'selection.json')['layer']}"
    print("SELECTED", run, flush=True)
    jobs = [(task, [__file__, "--root", str(root), "--task", task, "--device", f"cuda:{gpu}",
                    "--threads", str(args.threads)]) for gpu, task in enumerate(TASKS)]
    jobs.append(("generation", [runner, "generate", "--run", str(run), "--device", "cuda:7",
                                "--threads", str(args.threads), "--new-tokens", "128"]))
    parallel(root, jobs, args.threads)
    summarize(root)


if __name__ == "__main__":
    main()
