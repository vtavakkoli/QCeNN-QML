#!/usr/bin/env python3
"""V6.6 Qwen decision and generation using only terminal circuit counts."""
import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

from run_qcenn_v650 import chat, dump, item_hash, read, restore, sha, tokenizer

TASKS = ("mmlu-pro", "piqa", "mmmlu-de", "mmlu-redux-ok", "ceval", "supergpqa")
VERSION = "qcenn-v6.6.0-measured"


def verify_terminal(circuit, bits):
    if circuit.num_qubits > 32 or circuit.num_clbits != bits:
        raise ValueError("Invalid circuit width or output register")
    for entry in circuit.data[:-bits]:
        gate = entry.operation
        base = getattr(getattr(gate, "base_gate", None), "name", None)
        if gate.name not in {"ry", "cx"} and base not in {"ry", "x"}:
            raise ValueError(f"Unexpected operation before terminal readout: {gate.name}")
        if entry.clbits or getattr(gate, "condition", None) is not None:
            raise ValueError("Classical feedback before terminal readout")
    if len(circuit.data) < bits or any(g.operation.name != "measure" for g in circuit.data[-bits:]):
        raise ValueError("Expected terminal measurements")
    clbits = {circuit.find_bit(g.clbits[0]).index for g in circuit.data[-bits:]}
    wires = {circuit.find_bit(g.qubits[0]).index for g in circuit.data[-bits:]}
    if clbits != set(range(bits)) or len(wires) != bits:
        raise ValueError("Terminal register coverage")


class MeasuredDecoder:
    def __init__(self, model, threads, memory_mb):
        from qiskit_aer import AerSimulator

        self.model = model
        self.sim = AerSimulator(method="statevector", device="CPU", precision="single",
                                max_parallel_threads=threads, max_memory_mb=memory_mb)
        width = model.qubits + model.bits + model.flag
        if width > 32 or 8 * (1 << width) > memory_mb * (1 << 20):
            raise ValueError(f"Insufficient configured memory for a {width}-wire statevector")

    def counts(self, ids, shots, seed):
        from qiskit import transpile

        qc = self.model.circuit(ids)
        verify_terminal(qc, self.model.bits)
        compiled = transpile(qc, self.sim, optimization_level=0, seed_transpiler=seed)
        result = self.sim.run(compiled, shots=shots, seed_simulator=seed).result()
        if not result.success:
            raise RuntimeError(result.status)
        counts = {int(key.replace(" ", ""), 2): int(value)
                  for key, value in result.get_counts().items()}
        if sum(counts.values()) != shots or any(
                n <= 0 or not 0 <= t < self.model.vocab for t, n in counts.items()):
            raise RuntimeError("Invalid measured outcomes")
        return counts, {"qubits": qc.num_qubits, "depth": compiled.depth(),
                        "transpiled_gates": dict(compiled.count_ops())}


def letter_tokens(tok, prompt, n, vocab):
    ids = chat(tok, prompt)
    # Bind one declared answer token per option, scored on the same circuit.
    options = [tok.encode(letter, add_special_tokens=False) for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n]]
    if any(len(x) != 1 for x in options) or len({x[0] for x in options}) != n:
        raise ValueError("Answer letters require distinct single-token codes")
    tokens = [x[0] for x in options]
    if any(not 0 <= t < vocab for t in tokens):
        raise ValueError("Letter token outside the checkpoint vocabulary")
    return ids, tokens


def rank(counts, options):
    votes = [counts.get(t, 0) for t in options]
    winners = [i for i, count in enumerate(votes) if count == max(votes)]
    return (winners[0] if votes[winners[0]] and len(winners) == 1 else None), votes


def evaluate(args, decoder, tok, context):
    from evaluate_qwen35_reference import get_task, mc_prompt

    items, source = get_task(args.task, SimpleNamespace(limit=args.limit, seed=args.seed, gpqa_csv=None))
    if len(items) != args.limit or len({str(row["id"]) for row in items}) != args.limit:
        raise ValueError("Incomplete or duplicate benchmark cohort")
    output = args.output
    output.mkdir(parents=True)
    records = []
    tick = time.perf_counter()
    for i, item in enumerate(items):
        prompt = mc_prompt(item, letters=True) + " Reply with only the letter."
        ids, options = letter_tokens(tok, prompt, len(item["choices"]), decoder.model.vocab)
        counts, resources = decoder.counts(ids[-context:], args.shots, args.seed+i)
        prediction, votes = rank(counts, options)
        records.append(dict(id=str(item["id"]), item_sha256=item_hash(item), gold=int(item["gold"]),
                            prediction=prediction, option_tokens=options, option_votes=votes,
                            counts=counts, shots=args.shots, truncated=len(ids)>context, circuit=resources))
        dump(output/"partial.json", {"status": "RUNNING", "rows": records})
        print("MEASURED", args.task, i+1, len(items), flush=True)
    report = dict(version=VERSION, status="COMPLETE_DIAGNOSTIC", task=args.task, source=source,
                  selection_sha256=sha(args.run/"selection.json"), context=context, shots=args.shots,
                  rows=records, n=len(records), seconds=time.perf_counter()-tick,
                  accuracy=sum(r["prediction"] == r["gold"] for r in records)/len(records),
                  coverage=sum(r["prediction"] is not None for r in records)/len(records),
                  answer_shot_fraction=sum(sum(r["option_votes"]) for r in records)/(len(records)*args.shots),
                  protocol="Terminal measured letter counts; tied or absent letter votes abstain.")
    dump(output/"report.json", report)
    print("STATUS", report["status"], "accuracy", report["accuracy"], "coverage", report["coverage"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "eval"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--context", type=int, help="Defaults to the checkpoint training context")
    for key, default in (("threads", 8), ("memory-mb", 4096), ("new-tokens", 1),
                         ("shots", 1024), ("limit", 50), ("seed", 12345)):
        parser.add_argument("--"+key, type=int, default=default)
    a = parser.parse_args()
    if min(a.threads, a.memory_mb, a.new_tokens, a.shots, a.limit) < 1:
        parser.error("Budgets must be positive")
    if a.threads > len(os.sched_getaffinity(0)):
        parser.error("Thread budget exceeds available CPU affinity")
    if a.seed < 0 or a.seed + max(a.limit, a.new_tokens) > 2**31-1:
        parser.error("Seed outside simulator range")
    if a.action == "eval" and (a.task is None or a.output is None):
        parser.error("Evaluation needs --task and --output")
    if a.action == "generate" and a.prompt is None:
        parser.error("Generation needs --prompt")
    selection = read(a.run/"selection.json")
    stages = selection["stages"]
    if len(stages) != 26 or stages[-1]["teacher_bridge"]:
        raise ValueError("Expected the independent stage-25 checkpoint")
    model, meta = restore(a.run, "cpu")
    tok = tokenizer(a.run)
    decoder = MeasuredDecoder(model, a.threads, a.memory_mb)
    context = meta["context"] if a.context is None else a.context
    if context < 1:
        parser.error("Context must be positive")
    if a.action == "eval":
        evaluate(a, decoder, tok, context)
        return
    ids = chat(tok, a.prompt)
    generated = []
    for i in range(a.new_tokens):
        counts, _ = decoder.counts(ids[-context:], 1, a.seed+i)
        token = next(iter(counts))
        if token == tok.eos_token_id:
            break
        ids.append(token)
        generated.append(token)
    print(tok.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
