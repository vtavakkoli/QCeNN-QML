#!/usr/bin/env python3
"""Warm-start the independent QCeNN decoder on unbiased assistant targets."""
import argparse
import math
from pathlib import Path
import shutil
import time

import torch

from run_qcenn_v650 import dump, load_cache, restore, save, sha
from run_qcenn_v660 import VERSION, independent_selection

TARGET_POLICIES = {
    "all eligible assistant tokens",
    "uniform assistant positions per conversation without forced EOS",
}


def check_cache(base, train, meta, data, base_meta):
    if meta.get("target_sampling") not in TARGET_POLICIES:
        raise ValueError("Prepare a cache with uniform assistant targets or --all-targets")
    for key in ("context", "vocab"):
        if meta[key] != base_meta[key]:
            raise ValueError(f"Training cache {key} differs from the base checkpoint")
    for key in ("teacher_sha256", "revision"):
        if key in base_meta and meta[key] != base_meta[key]:
            raise ValueError(f"Training cache {key} differs from the base checkpoint")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if sha(base / "tokenizer" / name) != sha(train / "tokenizer" / name):
            raise ValueError(f"Training tokenizer differs: {name}")
    eos = meta["eos_id"]
    if not isinstance(eos, int) or not 0 <= eos < meta["vocab"]:
        raise ValueError("Invalid cache EOS token")
    for split in ("train", "validation"):
        ids, gold = data[split]["ids"], data[split]["gold"]
        if len(gold) == 0 or bool(((ids < 0) | (ids >= meta["vocab"])).any()) or bool(
                ((gold < 0) | (gold >= meta["vocab"])).any()):
            raise ValueError(f"Invalid {split} tokens")
        observed_eos = int((gold == eos).sum())
        if observed_eos == 0 or observed_eos == len(gold):
            raise ValueError(f"Need EOS and non-EOS targets in {split}")
        if not math.isclose(observed_eos / len(gold), meta["eos_target_fraction"][split],
                            rel_tol=1e-6):
            raise ValueError(f"EOS target fraction disagrees with {split} metadata")
    return eos


def losses(model, batch, idx, eos, device):
    ids = batch["ids"][idx].to(device)
    gold = batch["gold"][idx].to(device)
    logp = model(ids, torch.stack((gold, torch.full_like(gold, eos)), dim=1))
    eos_target = gold == eos
    eos_probability = logp[:, 1].exp()
    eos_loss = torch.where(eos_target, -logp[:, 1],
                           -torch.log1p(-eos_probability.clamp(max=1 - 1e-6)))
    return -logp[:, 0], eos_loss, eos_probability, eos_target


@torch.no_grad()
def metrics(model, data, eos, device, batch_size):
    n = len(data["gold"])
    total_nll = eos_bce = non_eos_prob = eos_prob = 0.0
    n_eos = 0
    for start in range(0, n, batch_size):
        nll, bce, probability, target = losses(model, data, slice(start, start + batch_size), eos, device)
        total_nll += float(nll.sum())
        eos_bce += float(bce.sum())
        non_eos_prob += float(probability[~target].sum())
        eos_prob += float(probability[target].sum())
        n_eos += int(target.sum())
    return {
        "n": n, "eos_targets": n_eos, "nll": total_nll / n, "eos_bce": eos_bce / n,
        "mean_eos_probability_on_text": non_eos_prob / (n - n_eos),
        "mean_eos_probability_on_eos": eos_prob / n_eos,
    }


def eligible(candidate, baseline, min_gain):
    return (candidate["nll"] <= baseline["nll"] - min_gain
            and candidate["eos_bce"] <= baseline["eos_bce"]
            and candidate["mean_eos_probability_on_text"] <= baseline["mean_eos_probability_on_text"])


def refine(args):
    start = time.monotonic()
    selection = independent_selection(args.base)
    model, base_meta = restore(args.base, args.device)
    meta, data = load_cache(args.cache)
    eos = check_cache(args.base, args.cache, meta, data, base_meta)
    # restore() binds inference coefficients. Training needs live token angles.
    model.bound_token_angles = None
    model.train()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    best_path = output / "candidate.pt"
    validation = data["validation"]
    train = data["train"]
    print("REFINE_START", args.device, "train", len(train["gold"]),
          "validation", len(validation["gold"]), flush=True)
    baseline = metrics(model, validation, eos, args.device, args.batch)
    best = None
    report = {
        "version": VERSION, "status": "RUNNING", "base_checkpoint_sha256": selection["checkpoint_sha256"],
        "base_selection_sha256": sha(args.base / "selection.json"), "cache_sha256": meta["cache_sha256"],
        "dataset": meta["dataset"], "target_sampling": meta["target_sampling"],
        "eos_target_fraction": meta["eos_target_fraction"], "config": {
            k: getattr(args, k) for k in ("seed", "steps", "batch", "eval_interval", "lr", "eos_weight",
                                          "min_nll_gain", "device", "threads")
        },
        "baseline": baseline, "history": [],
    }
    report_path = output / "refinement-report.json"
    dump(report_path, report)
    print("REFINE_BASELINE", baseline, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    rng = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train["gold"]), (args.batch,), generator=rng)
        nll, bce, _, _ = losses(model, train, idx, eos, args.device)
        loss = nll.mean() + args.eos_weight * bce.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite refinement loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)):
            raise RuntimeError("Nonfinite refinement gradients")
        optimizer.step()
        if step % args.eval_interval == 0 or step == args.steps:
            row = metrics(model, validation, eos, args.device, args.batch)
            row.update(step=step, eligible=eligible(row, baseline, args.min_nll_gain))
            report["history"].append(row)
            if row["eligible"] and (best is None or row["nll"] < best["nll"]):
                best = row
                save(best_path, model.state_dict())
            dump(report_path, report)
            print("REFINE_VALIDATION", step, row["nll"], row["eos_bce"], row["eligible"], flush=True)
    report.update(best=best, seconds=time.monotonic() - start)
    if best is None:
        report["status"] = "QUALITY_FAILED"
    else:
        weights = output / "weights"
        weights.mkdir()
        checkpoint = weights / "quantum-only.pt"
        best_path.rename(checkpoint)
        shutil.copytree(args.base / "tokenizer", output / "tokenizer")
        dump(output / "cache.json", {k: meta[k] for k in ("version", "vocab", "context", "cache_sha256")})
        report["checkpoint_sha256"] = sha(checkpoint)
        report["status"] = "VALIDATION_PASSED"
        dump(output / "selection.json", {
            "name": "weights", "qubits": model.qubits, "stages": selection["stages"],
            "cache_sha256": meta["cache_sha256"], "checkpoint_sha256": report["checkpoint_sha256"],
            "refinement": {"base_checkpoint_sha256": selection["checkpoint_sha256"], "validation": best},
        })
    dump(report_path, report)
    print("REFINE_FINISH", report["status"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    for name, default in (("threads", 8), ("steps", 1024), ("batch", 32),
                          ("eval-interval", 64), ("seed", 661)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("lr", 0.0005), ("eos-weight", 0.25), ("min-nll-gain", 0.0001)):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_interval, args.threads) < 1 or args.seed < 0:
        parser.error("Invalid training budget")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.min_nll_gain)):
        parser.error("Learning rate and minimum NLL gain must be positive")
    if not 0 <= args.eos_weight <= 1:
        parser.error("EOS loss weight must be in [0, 1]")
    torch.set_num_threads(args.threads)
    if refine(args)["status"] == "QUALITY_FAILED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
