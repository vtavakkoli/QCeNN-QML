#!/usr/bin/env python3
"""Warm-start the independent QCeNN decoder on unbiased assistant targets."""
import argparse
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch

from qcenn_qml.quantum_decoder_v650 import QuantumDecoder
from qcenn_qml.quantum_decoder_v680 import ResponseDecoder, VERSION as V680
from run_qcenn_v650 import dump, load_cache, restore, save, sha, tokenizer
from run_qcenn_v660 import ExactDecoder, VERSION, independent_selection

TARGET_POLICIES = {
    "all eligible assistant tokens",
    "uniform assistant positions per conversation without forced EOS",
}
RESPONSE_VERSION = "qcenn-v6.6.3-response-training"


def response_targets(rows, context, vocab, opening_tokens):
    histories, lengths, gold, opening = [], [], [], []
    for row in rows:
        ids, start = row["ids"], row["start"]
        if not 0 <= start < len(ids) - 2 or any(not 0 <= t < vocab for t in ids):
            raise ValueError("Invalid assistant conversation")
        for i in range(start, len(ids) - 1):
            history = ids[max(0, i - context + 1):i + 1]
            histories.append([0] * (context - len(history)) + history)
            lengths.append(len(history))
            gold.append(ids[i + 1])
            opening.append(i - start < opening_tokens and i + 1 < len(ids) - 1)
    return {
        "ids": torch.tensor(histories), "lengths": torch.tensor(lengths),
        "gold": torch.tensor(gold), "opening": torch.tensor(opening),
    }


def load_response_data(args, base_meta):
    from run_qwen35_qfull import chat_windows

    tok = tokenizer(args.base)
    rows, manifest = chat_windows(tok, SimpleNamespace(
        chat_file=args.chat_file, chat_revision=args.chat_revision,
        chat_train_windows=args.examples, chat_val_windows=args.validation,
        chat_seq_len=args.max_length, seed=args.seed,
    ))
    vocab = base_meta["vocab"]
    eos = tok.eos_token_id
    if not isinstance(eos, int) or not 0 <= eos < vocab:
        raise ValueError("Invalid response tokenizer EOS")
    data = {split: response_targets(conversations, args.context, vocab, args.opening_tokens)
            for split, conversations in rows.items()}
    meta = dict(version=RESPONSE_VERSION, vocab=vocab, context=args.context, eos_id=eos,
                dataset=manifest, target_sampling="all assistant tokens including short-prefix openings",
                eos_target_fraction={k: float((v["gold"] == eos).float().mean()) for k, v in data.items()})
    return meta, data, eos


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
    lengths = batch["lengths"][idx].to(device) if "lengths" in batch else None
    logp = model(ids, torch.stack((gold, torch.full_like(gold, eos)), dim=1), history_lengths=lengths)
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
    opening_nll = 0.0
    n_opening = 0
    for start in range(0, n, batch_size):
        nll, bce, probability, target = losses(model, data, slice(start, start + batch_size), eos, device)
        total_nll += float(nll.sum())
        eos_bce += float(bce.sum())
        non_eos_prob += float(probability[~target].sum())
        eos_prob += float(probability[target].sum())
        n_eos += int(target.sum())
        if "opening" in data:
            opening = data["opening"][start:start + batch_size].to(device)
            opening_nll += float(nll[opening].sum())
            n_opening += int(opening.sum())
    result = {
        "n": n, "eos_targets": n_eos, "nll": total_nll / n, "eos_bce": eos_bce / n,
        "mean_eos_probability_on_text": non_eos_prob / (n - n_eos),
        "mean_eos_probability_on_eos": eos_prob / n_eos,
    }
    if n_opening:
        result.update(opening_nll=opening_nll / n_opening, opening_targets=n_opening)
    return result


def eligible(candidate, baseline, min_gain):
    if not (candidate["nll"] <= baseline["nll"] - min_gain
            and candidate["eos_bce"] <= baseline["eos_bce"]):
        return False
    if "opening_nll" in baseline:
        return candidate["opening_nll"] <= baseline["opening_nll"] - min_gain
    return candidate["mean_eos_probability_on_text"] <= baseline["mean_eos_probability_on_text"]


def generation_check(model, tok, validation, threads):
    """Check free-running outputs using held-out histories and a shared seed."""
    eos = tok.eos_token_id
    starts = [0] + (torch.where(validation["gold"][:-1] == eos)[0] + 1).tolist()
    context = validation["ids"].shape[1]
    decoder = ExactDecoder(model, threads)
    records = []
    for row in starts[:8]:
        length = int(validation["lengths"][row])
        history = validation["ids"][row, -length:].tolist()
        emitted = []
        finish = "length"
        for step in range(24):
            counts, _ = decoder.counts(history[-context:], 1024, 12345 + step)
            token = min(counts, key=lambda t: (-counts[t], t))
            if token == eos:
                finish = "eos"
                break
            history.append(token)
            emitted.append(token)
        text = tok.decode(emitted, skip_special_tokens=True).strip()
        records.append(dict(row=row, text=text, finish=finish, ids=emitted))
    unique = len({r["text"] for r in records})
    alphabetic = sum(any(c.isalpha() for c in r["text"]) for r in records)
    reason = None
    if not alphabetic:
        reason = "no alphabetic output"
    elif len(records) >= 4 and unique == 1:
        reason = "one identical response across validation prompts"
    return dict(method="free-running exact simulation, modal draw, no filters", draws_per_step=1024,
                seed=12345, max_tokens=24, unique=unique, alphabetic=alphabetic,
                collapse_reason=reason, samples=records)


def refine(args):
    start = time.monotonic()
    if getattr(args, "initialize", False):
        torch.manual_seed(args.seed)
        vocab = max(tokenizer(args.base).get_vocab().values()) + 1
        model = QuantumDecoder(vocab, qubits=args.qubits).to(args.device)
        with torch.no_grad():
            model.bias.fill_(1.5)
        base_meta = {"vocab": vocab, "context": args.context}
        selection = {"stages": [], "checkpoint_sha256": None, "initialization": "seeded-circuit"}
    else:
        selection = independent_selection(args.base)
        model, base_meta = restore(args.base, args.device)
    from_chat = args.cache is None
    upgrade = getattr(args, "v68", False)
    if isinstance(model, ResponseDecoder) and not upgrade:
        raise ValueError("Continue a V6.8 checkpoint with --v68 --from-chat")
    if from_chat:
        meta, data, eos = load_response_data(args, base_meta)
    else:
        meta, data = load_cache(args.cache)
        eos = check_cache(args.base, args.cache, meta, data, base_meta)
    # restore() binds inference coefficients. Training needs live token angles.
    model.bound_token_angles = None
    model.train()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    if from_chat:
        prepared = output / "response-targets.pt"
        save(prepared, data)
        meta["cache_sha256"] = sha(prepared)
    best_path = output / "candidate.pt"
    validation = data["validation"]
    train = data["train"]
    print("REFINE_START", args.device, "train", len(train["gold"]),
          "validation", len(validation["gold"]), flush=True)
    baseline = metrics(model, validation, eos, args.device, args.batch)
    if upgrade:
        torch.manual_seed(args.seed)
        if not isinstance(model, ResponseDecoder):
            model = ResponseDecoder.upgrade(model, train, args.bank_size)
        print("V6.8", "parameters", sum(p.numel() for p in model.parameters()),
              "bank_size", model.bank_size, flush=True)
    best = None
    rank_key = "opening_nll" if from_chat else "nll"
    report = {
        "version": meta["version"] if from_chat else VERSION, "status": "RUNNING",
        "base_checkpoint_sha256": selection["checkpoint_sha256"],
        "base_selection_sha256": sha(args.base / "selection.json") if selection["checkpoint_sha256"] else None,
        "cache_sha256": meta["cache_sha256"],
        "dataset": meta["dataset"], "target_sampling": meta["target_sampling"],
        "base_context": base_meta["context"], "training_context": meta["context"],
        "selection_metric": rank_key,
        "eos_target_fraction": meta["eos_target_fraction"], "config": {
            k: getattr(args, k) for k in ("seed", "steps", "batch", "eval_interval", "lr", "eos_weight",
                                          "min_nll_gain", "device", "threads")
        },
        "baseline": baseline, "history": [],
    }
    if from_chat:
        report["config"].update(opening_tokens=args.opening_tokens, opening_weight=args.opening_weight)
    report_path = output / "refinement-report.json"
    print("REFINE_BASELINE", baseline, flush=True)
    parameters = model.parameters()
    if upgrade:
        report["version"] = V680
        report["config"].update(bank_size=model.bank_size, rotation_lr=args.rotation_lr, qubits=model.qubits)
        report["initialization"] = selection.get("initialization", "stage-25")
        report["parameters"] = sum(p.numel() for p in model.parameters())
        report["logical_qubits"] = model.qubits + model.bits + model.flag
        meta["version"] = V680
        parameters = [
            {"params": [model.tree, model.rotations], "lr": args.rotation_lr},
            {"params": [model.bias, model.head, model.token_angles, model.layer_angles]},
        ]
    dump(report_path, report)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
    rng = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train["gold"]), (args.batch,), generator=rng)
        nll, bce, _, _ = losses(model, train, idx, eos, args.device)
        if from_chat:
            weights = 1 + (args.opening_weight - 1) * train["opening"][idx].to(args.device)
            nll = (nll * weights).sum() / weights.sum()
        else:
            nll = nll.mean()
        loss = nll + args.eos_weight * bce.mean()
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
            if row["eligible"] and (best is None or (row[rank_key], row["nll"]) < (best[rank_key], best["nll"])):
                best = row
                save(best_path, model.state_dict())
            dump(report_path, report)
            print("REFINE_VALIDATION", step, row["nll"], row["eos_bce"], row["eligible"],
                  *("opening_nll", row["opening_nll"]) if from_chat else (), flush=True)
    if upgrade and best is not None:
        model.load_state_dict(torch.load(best_path, map_location=args.device, weights_only=True))
        model.eval().freeze_gate_table()
        check = generation_check(model, tokenizer(args.base), validation, args.threads)
        report["generation_check"] = check
        print("FREE_GENERATION", check["unique"], "distinct", check["collapse_reason"], flush=True)
    report.update(best=best, seconds=time.monotonic() - start)
    if best is None:
        report["status"] = "QUALITY_FAILED"
    elif upgrade and check["collapse_reason"]:
        report["status"] = "GENERATION_COLLAPSED"
        report["candidate_sha256"] = sha(best_path)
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
            **({"rotation_bank_size": model.bank_size, "initialization": report["initialization"]}
               if isinstance(model, ResponseDecoder) else {}),
            "cache_sha256": meta["cache_sha256"], "checkpoint_sha256": report["checkpoint_sha256"],
            "refinement": {"base_checkpoint_sha256": selection["checkpoint_sha256"], "validation": best},
        })
    dump(report_path, report)
    print("REFINE_FINISH", report["status"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument("--from-chat", action="store_true", help="Build stage-25 targets from complete chat responses")
    parser.add_argument("--chat-file", type=Path, help="Local instruction/context/response JSONL in chat mode")
    parser.add_argument("--chat-revision", help="Dolly dataset revision in chat mode")
    for name, default in (("context", 48), ("examples", 1024), ("validation", 128),
                          ("max-length", 256), ("opening-tokens", 8)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--opening-weight", type=float, default=3.0)
    parser.add_argument("--v68", action="store_true", help="Train the V6.8 full-prefix circuit")
    parser.add_argument("--initialize", action="store_true",
                        help="V6.8 seeded control using only the tokenizer under --base")
    parser.add_argument("--qubits", type=int, default=6, help="Memory width for --initialize")
    parser.add_argument("--bank-size", type=int, default=16384)
    parser.add_argument("--rotation-lr", type=float, default=0.005)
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
    if args.from_chat and (
        not 1 <= args.context <= 4096 or not 2 <= args.max_length <= 4097
        or min(args.examples, args.validation, args.opening_tokens) < 1
        or not math.isfinite(args.opening_weight) or args.opening_weight < 1
    ):
        parser.error("Invalid chat training budget")
    if args.initialize and (not args.v68 or not 3 <= args.qubits <= 10):
        parser.error("--initialize requires --v68 and 3 to 10 memory qubits")
    if args.v68 and (not args.from_chat or args.bank_size < 1 or not 0 < args.rotation_lr <= 1):
        parser.error("V6.8 needs --from-chat, a positive bank size and a rotation rate in (0,1]")
    torch.set_num_threads(args.threads)
    if refine(args)["status"] != "VALIDATION_PASSED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
