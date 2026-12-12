"""Re-score a frozen V8.3 or V8.5 checkpoint using distinct seeds for every trial."""
import argparse
from pathlib import Path
import torch

from qcenn_qml.quantum_diffusion_v830 import VERSION
from run_qcenn_v810 import generate, read, restore, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--engine", choices=("sample", "beam", "aer"), default="sample")
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--shots", type=int, default=1)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    if not 1 <= a.repeats <= 32 or min(a.new_tokens, a.rounds, a.threads, a.shots) < 1:
        parser.error("Use 1-32 repeats and positive sizes")
    torch.set_num_threads(a.threads)
    model, tok, info = restore(a.run, "cpu")
    if info["version"] not in (VERSION,"qcenn-v8.5.0") or sha(a.cache / "cache.json") != info["cache_sha256"]:
        raise ValueError("Expected a V8.3 or V8.5 checkpoint and matching cache")
    data = read(a.cache / "test-prompts.json")
    meta = read(a.cache / "cache.json")
    if sha(a.cache / "test-prompts.json") != meta["files"]["test-prompts.json"]:
        raise ValueError("Test prompt hash mismatch")
    rows = []
    a.refine = 0
    for i, (prompt, ref) in enumerate(data):
        gold = tok.encode((" " if model.answer_space else "") + ref, add_special_tokens=False)
        seeds = list(range(100000 + i * 32, 100000 + i * 32 + a.repeats))
        correct = []
        for seed in seeds:
            a.seed = seed
            result = generate(model, tok, prompt, a, info["mode"])
            correct.append(result["finish"] == "eos" and result["output_ids"] == gold)
        rows.append(dict(prompt=prompt, reference=ref, seeds=seeds, correct=correct))
        print(i, sum(correct), len(correct), flush=True)
    count = sum(sum(x["correct"]) for x in rows)
    path = a.output or a.run / (a.engine + "-repeat.json")
    write(path, dict(engine=a.engine, correct=count, total=len(rows) * a.repeats,
                     rows=rows, checkpoint_sha256=info["checkpoint_sha256"],
                     repeats=a.repeats, rounds=a.rounds, shots=a.shots if a.engine=="aer" else None,
                     new_tokens=a.new_tokens, beam=a.beam if a.engine=="beam" else None))
    print("V83_REPEAT" if info["version"]==VERSION else "V85_REPEAT", a.engine, count, len(rows) * a.repeats)


if __name__ == "__main__":
    main()
