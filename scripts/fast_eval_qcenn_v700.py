"""Score FastEval-50 continuations with the frozen V7 or V8 student's ideal readout."""
import argparse
import math
from pathlib import Path

import torch

from evaluate_qwen35_reference import get_task, mc_prompt
from qcenn_qml.quantum_token_v800 import QuantumToken
from run_qcenn_v650 import TASKS, item_hash
from run_qcenn_v700 import prompt_ids, restore, sha, write


@torch.inference_mode()
def score(model, tok, prefix, answer, batch):
    tokens = tok.encode(answer, add_special_tokens=False)
    if not tokens:
        raise ValueError("Empty answer continuation")
    context = min(model.context, len(prefix) + len(tokens) - 1)
    stream = [-1] * max(0, context - len(prefix)) + prefix[-context:] + tokens[:-1]
    direct = isinstance(model, QuantumToken)
    device = model.embedding.device if direct else model.norm.device
    ids = torch.tensor(stream, device=device).unfold(0, context, 1)
    labels = torch.tensor(tokens, device=ids.device)
    total = sum(
        -model(x, y).sum().item() if direct
        else torch.nn.functional.cross_entropy(model(x), y, reduction="sum").item()
        for x, y in zip(ids.split(batch), labels.split(batch), strict=True)
    )
    return -total / len(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v800", action="store_true", help="Score direct quantum token probabilities")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, default="piqa")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.limit, args.batch, args.threads) < 1:
        parser.error("Sizes must be positive")
    args.gpqa_csv = None
    torch.set_num_threads(args.threads)
    if args.v800:
        from run_qcenn_v800 import restore as restore_v800
        model, tok = restore_v800(args.run, args.device)
    else:
        model, tok = restore(args.run, args.device)
    items, manifest = get_task(args.task, args)
    if len(items) != args.limit or len({str(i["id"]) for i in items}) != args.limit:
        raise RuntimeError("Incomplete question coverage")
    rows = []
    for item in items:
        prefix = prompt_ids(tok, mc_prompt(item, letters=args.task != "piqa"))
        scores = [score(model, tok, prefix, c, args.batch) for c in item["choices"]]
        if not all(map(math.isfinite, scores)):
            raise RuntimeError("Nonfinite continuation score")
        pred = max(range(len(scores)), key=scores.__getitem__)
        rows.append(dict(id=str(item["id"]), gold=int(item["gold"]), prediction=pred,
                         scores=scores, item_sha256=item_hash(item), prompt_tokens=len(prefix),
                         prefix_truncated=len(prefix) > model.context))
        if len(rows) % 10 == 0:
            print("FAST_EVAL", args.task, len(rows), len(items), flush=True)
    correct = sum(row["prediction"] == row["gold"] for row in rows)
    accuracy = correct / len(rows)
    chance = sum(1 / len(row["scores"]) for row in rows) / len(rows)
    write(args.output, dict(task=args.task, manifest=manifest, seed=args.seed, engine="exact",
                           direct_quantum_tokens=args.v800, score="mean answer token log likelihood",
                           rolling_context=model.context,
                           checkpoint_sha256=sha(args.run / "candidate.pt"), correct=correct,
                           n=len(rows), accuracy=accuracy, random_choice_baseline=chance,
                           truncated=sum(r["prefix_truncated"] for r in rows), rows=rows))
    print("FAST_EVAL_DONE", args.task, correct, len(rows), "chance", chance)


if __name__ == "__main__":
    main()
