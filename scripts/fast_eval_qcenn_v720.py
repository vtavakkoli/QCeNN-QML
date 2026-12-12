"""Matched V7.2 continuation scoring with one cached prefill per question."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from evaluate_qwen35_reference import get_task, mc_prompt
from run_qcenn_v650 import TASKS, item_hash
from run_qcenn_v700 import prompt_ids, write, sha


@torch.inference_mode()
def scores(model, prefix, choices):
    if not choices or not all(choices):
        raise ValueError("Missing or empty answer")
    device = model.device
    x = torch.tensor([prefix], device=device)
    first = model.model(x, use_cache=True)
    lengths = torch.tensor([len(c) for c in choices], device=device)
    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(c, device=device) for c in choices], batch_first=True, padding_value=-100)
    start = model.lm_head(first.last_hidden_state[:, -1]).float().log_softmax(-1)
    total = start[0, labels[:, 0]]
    if labels.shape[1] > 1:
        cache = first.past_key_values
        cache.batch_repeat_interleave(len(choices))
        extra = model.model(labels[:, :-1].clamp_min(0), past_key_values=cache,
                            use_cache=True, attention_mask=x.new_ones(
                                len(choices), len(prefix)+labels.shape[1]-1))
        logits = model.lm_head(extra.last_hidden_state).float()
        total -= F.cross_entropy(logits.transpose(1, 2), labels[:, 1:], reduction="none").sum(1)
    return (total / lengths).tolist()


def evaluate(model, tok, task, output, source, limit=50, seed=12345, items_manifest=None):
    if items_manifest is None:
        items_manifest = get_task(task, SimpleNamespace(seed=seed, limit=limit, gpqa_csv=None))
    items, manifest = items_manifest
    if len(items) != limit or len({str(i["id"]) for i in items}) != limit:
        raise ValueError("Incomplete benchmark")
    rows = []
    for item in items:
        prefix = prompt_ids(tok, mc_prompt(item, letters=task != "piqa"))
        choices = [tok.encode(c, add_special_tokens=False) for c in item["choices"]]
        values = scores(model, prefix, choices)
        if not all(map(math.isfinite, values)):
            raise ValueError("Invalid benchmark score")
        rows.append(dict(item_sha256=item_hash(item), id=str(item["id"]), gold=int(item["gold"]),
                         prediction=max(range(len(values)), key=values.__getitem__),
                         scores=values, prompt_tokens=len(prefix)))
    correct = sum(row["gold"] == row["prediction"] for row in rows)
    write(output, dict(task=task, source=source, manifest=manifest, seed=seed, n=len(rows),
                       correct=correct, accuracy=correct / len(rows), rows=rows,
                       score="mean answer token log likelihood, full prefix"))
    print("FAST50", task, correct, len(rows), flush=True)


if __name__ == "__main__":
    from run_qcenn_v720 import restore
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--control", choices=["native", "skip", "classical", "quantum"], default="quantum")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, tok = restore(args.run, args.device, args.control)
    evaluate(model, tok, args.task, args.run/"fast50"/args.control/(args.task+".json"),
             dict(control=args.control, checkpoint=sha(args.run/"student.pt")))
