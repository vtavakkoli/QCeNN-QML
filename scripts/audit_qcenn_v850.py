"""Audit every validation-selected V8.5 trial without selecting on test results."""
import argparse
from pathlib import Path
import random

import torch

from qcenn_qml.diffusion_data_v810 import MASK, PAD, prompt_ids
from qcenn_qml.quantum_diffusion_v850 import VERSION
from run_qcenn_v810 import read, restore, sha, write


def transfer_rows(paraphrase=False):
    """32 counterfactual prompts. Both instructions use the same pair."""
    words = "plane ship car tree stone water river lake moon star space light house door floor book".split()
    rows = []
    for i, x in enumerate(words):
        y = words[(i + 5) % len(words)]
        for reverse in [False, True]:
            if paraphrase:
                action = "Swap the two words" if reverse else "Keep the words in their original order"
            else:
                action = "Repeat these two words in " + ("reverse order" if reverse else "order")
            rows.append((f"{action}: {x} {y}", f"{y} {x}" if reverse else f"{x} {y}"))
    return rows


@torch.no_grad()
def batch_decode(model, history, mode, engine, seeds, rng, width, max_tokens):
    """One random permutation per item and block, one independent query per slot."""
    n = len(history)
    streams = [random.Random(seed) for seed in seeds]
    result = []
    row = torch.arange(n)
    for _ in range(0, max_tokens, model.block):
        order = [list(range(model.block)) for _ in range(n)]
        if mode == "diffusion":
            for rand, slots in zip(streams, order):
                rand.shuffle(slots)
        block = torch.full((n, model.block), MASK, dtype=torch.long)
        for pos in torch.tensor(order).T:
            state = model.encode(torch.cat([history, block], 1), pos)
            ids, _ = model.beam(state, width) if engine == "beam" else model.sample(state, rng)
            block[row, pos] = ids
        result.append(block)
        if torch.cat(result, 1).eq(model.eos).any(1).all():
            break
        history = torch.cat((history, block), 1)[:, -model.context:]
    return torch.cat(result, 1)[:, :max_tokens].tolist()


def evaluate(model, tok, mode, data, engine, repeats, args, *, transfer=False):
    if not data:
        raise ValueError("Empty evaluation split")
    rng = torch.Generator().manual_seed(args.seed)
    rows, inputs, seeds = [], [], []
    for i, (prompt, ref) in enumerate(data):
        prefix = prompt_ids(tok, prompt)[-model.context:]
        reverse = i % 2 == 1 if transfer else "in reverse order:" in prompt
        gold = tok.encode((" " if model.answer_space else "") + ref, add_special_tokens=False)
        rows.append(dict(prompt=prompt, reference=ref, reverse=reverse, gold=gold,
                         correct=[], schedule_seeds=[], first_ids=None))
        for r in range(repeats):
            inputs.append([PAD] * (model.context - len(prefix)) + prefix)
            seeds.append(100000 + 32 * i + r)
    for start in range(0, len(inputs), args.batch):
        part = slice(start, start + args.batch)
        outputs = batch_decode(model, torch.tensor(inputs[part]), mode, engine,
                               seeds[part], rng, args.beam, args.new_tokens)
        for idx, out in enumerate(outputs, start):
            entry = rows[idx // repeats]
            finished = model.eos in out
            ids = out[:out.index(model.eos)] if finished else out
            entry["correct"].append(finished and ids == entry["gold"])
            entry["schedule_seeds"].append(seeds[idx])
            if entry["first_ids"] is None:
                entry.update(first_ids=ids, first_text=tok.decode(ids), first_eos=finished)
    def score(subset):
        hits = sum(sum(x["correct"]) for x in subset)
        n = len(subset) * repeats
        return dict(correct=hits, total=n, rate=hits/n if n else None)
    return dict(**score(rows), order=score([x for x in rows if not x["reverse"]]),
                reverse=score([x for x in rows if x["reverse"]]), rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--beam-repeats", type=int, default=8)
    p.add_argument("--sample-repeats", type=int, default=32)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--beam", type=int, default=16)
    p.add_argument("--seed", type=int, default=850)
    p.add_argument("--new-tokens", type=int, default=12)
    p.add_argument("--threshold", type=float, default=.75)
    a = p.parse_args()
    if not (1 <= a.beam_repeats <= 32 and 1 <= a.sample_repeats <= 32
            and 0 <= a.threshold <= 1 and a.batch > 0 and a.new_tokens > 0):
        p.error("Invalid sizes or threshold")
    torch.set_num_threads(1)
    report = read(a.root / "report.json")
    selection = read(a.root / "selection.json")
    meta = read(a.cache / "cache.json")
    if report["version"] != VERSION or report["status"] not in ("COMPLETE_DIAGNOSTIC", "QUALITY_FAILED"):
        raise ValueError("Need a completed V8.5 comparison")
    if not meta.get("grouped_composition") or not report["selected"] or selection["selected"] != report["selected"]:
        raise ValueError("Expected grouped composition data and consistent validation selection")
    path = a.cache / "test-prompts.json"
    if sha(path) != meta["files"]["test-prompts.json"]:
        raise ValueError("Test prompt hash mismatch")
    data = read(path)
    if len(data) != len(meta["split"]["test"]):
        raise ValueError("Incomplete test prompts")
    result = dict(version=VERSION, args=vars(a), trials={}, selection=report["selected"],
                  metric="exact token sequence plus EOS", transfer_in_gate=False,
                  sample_engine="CPU Born contraction using seeded batched draws")
    for name in report["selected"]:
        root = a.root / name
        model, tok, info = restore(root, "cpu")
        if (info["version"] != VERSION or info["cache_sha256"] != sha(a.cache / "cache.json")
                or report["trials"][name]["checkpoint_sha256"] != info["checkpoint_sha256"]):
            raise ValueError("Wrong checkpoint or cache")
        out = dict(checkpoint_sha256=info["checkpoint_sha256"], mode=info["mode"],
                   logical_qubits=model.qubits)
        for label, rows, engine, n in (
            ("beam", data, "beam", a.beam_repeats),
            ("sample", data, "sample", a.sample_repeats),
            ("new_words", transfer_rows(), "beam", 1),
            ("paraphrase", transfer_rows(True), "beam", 1),
        ):
            scores = evaluate(model, tok, info["mode"], rows, engine, n, a,
                              transfer=label in ("new_words", "paraphrase"))
            write(root / ("audit-" + label + ".json"),
                  dict(**scores, checkpoint_sha256=info["checkpoint_sha256"], engine=engine))
            out[label] = {k:v for k,v in scores.items() if k != "rows"}
            print(name, label, scores["correct"], scores["total"], flush=True)
        out["passed"] = all(out[k][direction]["rate"] is not None and
                            out[k][direction]["rate"] >= a.threshold
                            for k in ("beam", "sample") for direction in ("order", "reverse"))
        result["trials"][name] = out
        del model
    flag = [v["passed"] for v in result["trials"].values() if v["mode"] == "diffusion"]
    result["status"] = "PASSED" if flag and all(flag) else "QUALITY_FAILED"
    write(a.root / "reliability.json", result)
    print("V85_RELIABILITY", result["status"])


if __name__ == "__main__":
    main()
