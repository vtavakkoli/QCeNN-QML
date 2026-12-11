#!/usr/bin/env python3
"""V6.6 Qwen terminal measurement and exact simulation diagnostics."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import torch

from qcenn_qml.quantum_decoder_v680 import ResponseDecoder, VERSION as V680

from run_qcenn_v650 import chat, dump, item_hash, read, restore, score, sha, tokenizer

TASKS = ("mmlu-pro", "piqa", "mmmlu-de", "mmlu-redux-ok", "ceval", "supergpqa")
VERSION = "qcenn-v6.6.1-measured"
EXACT_VERSION = "qcenn-v6.6.2-exact-diagnostic"


def verify_terminal(circuit, bits, *, first_output=None):
    if bits < 1 or circuit.num_clbits != bits or circuit.num_qubits > 32:
        raise ValueError("Invalid circuit width or output register")
    for entry in circuit.data[:-bits]:
        gate = entry.operation
        base = getattr(getattr(gate, "base_gate", None), "name", None)
        if gate.name not in {"ry", "x", "cx"} and base not in {"ry", "x"}:
            raise ValueError(f"Unexpected operation before terminal readout: {gate.name}")
        if entry.clbits or getattr(gate, "condition", None) is not None:
            raise ValueError("Classical feedback before terminal readout")
    if len(circuit.data) < bits or any(g.operation.name != "measure" for g in circuit.data[-bits:]):
        raise ValueError("Expected terminal measurements")
    readout = {circuit.find_bit(g.clbits[0]).index: circuit.find_bit(g.qubits[0]).index
               for g in circuit.data[-bits:]}
    clbits, wires = set(readout), set(readout.values())
    if clbits != set(range(bits)) or len(wires) != bits:
        raise ValueError("Terminal register coverage")
    if first_output is not None and readout != {j: first_output + bits - 1 - j for j in range(bits)}:
        raise ValueError("Terminal token register mapping")


class MeasuredDecoder:
    def __init__(self, model, threads, memory_mb, *, device="CPU", progress=False):
        import qiskit
        import qiskit_aer

        self.model = model
        self.progress = progress
        self.sim = qiskit_aer.AerSimulator(method="statevector", device=device, precision="single",
                                           max_parallel_threads=threads, max_memory_mb=memory_mb)
        if device not in self.sim.available_devices():
            raise RuntimeError(f"Aer {device} unavailable")
        self.backend = {"method": "statevector", "device": device, "precision": "single",
                        "qiskit": qiskit.__version__, "aer": qiskit_aer.__version__,
                        "threads": threads, "memory_mb": memory_mb}
        width = model.qubits + model.bits + model.flag
        if width > 32 or 8 * (1 << width) > memory_mb * (1 << 20):
            raise ValueError(f"Insufficient configured memory for a {width}-wire statevector")

    def counts(self, ids, shots, seed):
        from qiskit import transpile

        started = time.monotonic()
        if self.progress:
            print("CIRCUIT_BUILD", "context", len(ids), "seed", seed, file=sys.stderr, flush=True)
        qc = self.model.circuit(ids)
        verify_terminal(qc, self.model.bits, first_output=self.model.qubits)
        compiled = transpile(qc, self.sim, optimization_level=0, seed_transpiler=seed)
        compile_seconds = time.monotonic() - started
        if self.progress:
            print("AER_START", "qubits", qc.num_qubits, "shots", shots,
                  "build_seconds", round(compile_seconds, 3), file=sys.stderr, flush=True)
        started = time.monotonic()
        result = self.sim.run(compiled, shots=shots, seed_simulator=seed).result()
        if not result.success:
            raise RuntimeError(result.status)
        actual_device = result.results[0].metadata.get("device")
        if self.backend["device"] == "GPU" and actual_device != "GPU":
            raise RuntimeError(f"Aer reported device {actual_device!r} for a GPU request")
        counts = {int(key.replace(" ", ""), 2): int(value)
                  for key, value in result.get_counts().items()}
        if sum(counts.values()) != shots or any(
                n <= 0 or not 0 <= t < self.model.vocab for t, n in counts.items()):
            raise RuntimeError("Invalid measured outcomes")
        aer_seconds = time.monotonic() - started
        if self.progress:
            print("AER_DONE", "device", actual_device, "seconds", round(aer_seconds, 3),
                  file=sys.stderr, flush=True)
        return counts, {"qubits": qc.num_qubits, "depth": compiled.depth(),
                        "transpiled_gates": dict(compiled.count_ops()),
                        "aer_device_used": actual_device,
                        "build_seconds": compile_seconds, "aer_seconds": aer_seconds}


class ExactDecoder:
    """Evaluate the same ideal circuit distribution via conditional readout."""

    def __init__(self, model, threads):
        self.model = model
        self.device = model.bias.device
        self.backend = {"method": "conditional_amplitude_simulation",
                        "device": str(self.device), "torch": torch.__version__,
                        "threads": threads, "full_circuit_executed": False}

    @torch.no_grad()
    def counts(self, ids, draws, seed):
        started = time.monotonic()
        history = torch.tensor([ids], device=self.device)
        state = self.model.decode_state(self.model.encode(history))
        offsets = self.model.history_rotations(history) if isinstance(self.model, ResponseDecoder) else None
        samples = self.model.sample(state.expand(draws, -1), seed, offsets).cpu()
        tokens, counts = samples.unique(return_counts=True)
        return dict(zip(tokens.tolist(), counts.tolist())), {
            "memory_qubits": self.model.qubits, "output_bits": self.model.bits,
            "simulation_seconds": time.monotonic() - started,
        }

    @torch.no_grad()
    def continuation_scores(self, prefix, choices, context):
        return [score(self.model, prefix, tokens, context, self.device, 32) for tokens in choices]

    @torch.no_grad()
    def letter_probabilities(self, ids, tokens):
        return self.model(torch.tensor([ids], device=self.device),
                          torch.tensor([tokens], device=self.device)).exp()[0].tolist()


def report_version(model, exact):
    if isinstance(model, ResponseDecoder):
        return V680 + ("-exact-diagnostic" if exact else "-measured")
    return EXACT_VERSION if exact else VERSION


def independent_selection(root):
    selection = read(root / "selection.json")
    stages = selection["stages"]
    if (stages == [] and selection.get("initialization") == "seeded-circuit"
            and "rotation_bank_size" in selection):
        return selection
    if len(stages) != 26 or stages[-1]["teacher_bridge"] is not False:
        raise ValueError("Expected the independent stage-25 checkpoint")
    return selection


def choose_token(counts, blocked, rng, *, top_k=None, temperature=1.0):
    ranked = sorted((token for token in counts if token not in blocked),
                    key=lambda token: (-counts[token], token))[:top_k]
    if not ranked:
        return None
    scale = counts[ranked[0]]
    weights = [(counts[token] / scale) ** (1 / temperature) for token in ranked]
    return rng.choices(ranked, weights=weights, k=1)[0]


def generate(args, decoder, tok, context, training_context):
    ids = chat(tok, args.prompt)
    if not ids:
        raise ValueError("Empty tokenized chat prompt")
    eos = tok.eos_token_id
    exact = args.engine == "exact"
    chat_mode = args.decode == "chat"
    special = (set(tok.all_special_ids) - {eos}) if chat_mode else set()
    rng = random.Random(args.seed)
    generated = []
    trace = []
    if args.trace_output:
        args.trace_output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "version": report_version(decoder.model, exact),
        "selection_sha256": sha(args.run / "selection.json"),
        "engine": "exact conditional simulation" if exact else "Aer terminal measurements",
        "backend": decoder.backend,
        "training_context": training_context,
        "generation_context": context, "prompt_tokens": len(ids), "prompt": args.prompt,
        "seed": args.seed, "decode": args.decode,
        "min_new_tokens": args.min_new_tokens if chat_mode else 0,
        "top_k": args.top_k if chat_mode else None,
        "temperature": args.temperature if chat_mode else 1.0, "eos_id": eos,
        "blocked_special_ids": sorted(special), "trace": trace,
    }
    report["draws_per_step" if exact else "shots_per_step"] = args.shots

    def snapshot(finish):
        raw = tok.decode(generated, skip_special_tokens=False)
        visible = tok.decode(generated, skip_special_tokens=True)
        report.update(finish=finish, generated_tokens=len(generated), output_ids=generated,
                      raw_text=raw, text=visible, circuits=0 if exact else len(trace),
                      total_shots=0 if exact else len(trace) * args.shots)
        if exact:
            report["total_draws"] = len(trace) * args.shots
        if args.trace_output:
            dump(args.trace_output, report)
        return visible

    snapshot("running")
    finish = "length"
    for i in range(args.new_tokens):
        history = ids[-context:]
        blocked = special | ({eos} if chat_mode and len(generated) < args.min_new_tokens else set())
        counts, resources = decoder.counts(history, args.shots, args.seed + i)
        token = choose_token(counts, blocked, rng, top_k=args.top_k if chat_mode else None,
                             temperature=args.temperature if chat_mode else 1.0)
        trace.append({
            "step": i + 1, "token_id": token,
            "raw_token": tok.decode([token], skip_special_tokens=False) if token is not None else None,
            "sampled_probability": counts[token] / args.shots if token is not None else None,
            "eos_probability": counts.get(eos, 0) / args.shots if eos is not None else None,
            "eos_blocked": eos in blocked, "history_tokens": len(history),
        })
        if exact:
            trace[-1].update(draw_counts=counts, simulation=resources,
                             blocked_draws=sum(counts.get(t, 0) for t in blocked))
        else:
            trace[-1].update(counts=counts, circuit=resources,
                             blocked_shots=sum(counts.get(t, 0) for t in blocked))
        if token is None:
            finish = "no_eligible_token"
            break
        if token == eos:
            finish = "eos"
            break
        generated.append(token)
        ids.append(token)
        snapshot("running")
    print(snapshot(finish), flush=True)
    print("GENERATION_FINISH", finish, "tokens", len(generated), "context", context,
          file=sys.stderr, flush=True)
    return report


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


def exact_answer(decoder, tok, item, context, prompt, label_ids, options):
    prefix = chat(tok, prompt)
    choices = [tok.encode(c, add_special_tokens=False) for c in item["choices"]]
    scores = decoder.continuation_scores(prefix, choices, context)
    if not all(math.isfinite(s) for s in scores):
        raise RuntimeError("Nonfinite continuation score")
    winners = [i for i, value in enumerate(scores) if value == max(scores)]
    labels = decoder.letter_probabilities(label_ids[-context:], options)
    return dict(prediction=winners[0] if len(winners) == 1 else None,
                choice_mean_logprobs=scores, choice_tokens=[len(c) for c in choices],
                option_tokens=options, option_probabilities=labels,
                answer_probability=sum(labels), prompt_tokens=len(prefix),
                truncated=len(prefix) > context, label_prompt_truncated=len(label_ids) > context)


def evaluate(args, decoder, tok, context):
    from evaluate_qwen35_reference import get_task, mc_prompt

    items, source = get_task(args.task, SimpleNamespace(limit=args.limit, seed=args.seed, gpqa_csv=None))
    if len(items) != args.limit or len({str(row["id"]) for row in items}) != args.limit:
        raise ValueError("Incomplete or duplicate benchmark cohort")
    output = args.output
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is writing this evaluation") from exc
        evaluate_items(args, decoder, tok, context, items, source, mc_prompt)


def evaluate_items(args, decoder, tok, context, items, source, make_prompt):
    output = args.output
    exact = args.engine == "exact"
    config = dict(version=report_version(decoder.model, exact), task=args.task, source=source,
                  selection_sha256=sha(args.run/"selection.json"), context=context,
                  shots=0 if exact else args.shots, seed=args.seed, limit=args.limit, backend=decoder.backend)
    cohort = [[str(item["id"]), item_hash(item)] for item in items]
    receipt = {"config": config, "cohort": cohort}
    records = []
    partial = output / "partial.json"
    final = output / "report.json"
    if args.resume and final.exists():
        report = read(final)
        if report["receipt"] != receipt:
            raise ValueError("Completed evaluation does not match the requested run")
        print("STATUS", report["status"], "accuracy", report["accuracy"], "coverage", report["coverage"])
        return
    if args.resume and partial.exists():
        saved = read(partial)
        records = saved["rows"]
        if saved["receipt"] != receipt or [[r["id"], r["item_sha256"]] for r in records] != cohort[:len(records)]:
            raise ValueError("Partial evaluation does not match the requested run")
    tick = time.perf_counter()
    elapsed = records[-1]["elapsed_seconds"] if records else 0.0
    dump(partial, {"status": "RUNNING", "receipt": receipt, "rows": records})
    for i, item in enumerate(items[len(records):], start=len(records)):
        prompt = make_prompt(item, letters=True) + " Reply with only the letter."
        ids, options = letter_tokens(tok, prompt, len(item["choices"]), decoder.model.vocab)
        if exact:
            continuation_prompt = make_prompt(item, letters=args.task != "piqa")
            result = exact_answer(decoder, tok, item, context, continuation_prompt, ids, options)
        else:
            counts, resources = decoder.counts(ids[-context:], args.shots, args.seed+i)
            prediction, votes = rank(counts, options)
            result = dict(prediction=prediction, option_tokens=options, option_votes=votes,
                          counts=counts, shots=args.shots, truncated=len(ids)>context, circuit=resources)
        records.append(dict(id=str(item["id"]), item_sha256=item_hash(item), gold=int(item["gold"]),
                            **result, elapsed_seconds=elapsed + time.perf_counter() - tick))
        dump(partial, {"status": "RUNNING", "receipt": receipt, "rows": records})
        print("EXACT_SCORED" if exact else "MEASURED", args.task, i+1, len(items), flush=True)
    answered = sum(r["prediction"] is not None for r in records)
    correct = sum(r["prediction"] == r["gold"] for r in records)
    report = dict(**config, receipt=receipt, status="COMPLETE_DIAGNOSTIC",
                  rows=records, n=len(records), seconds=records[-1]["elapsed_seconds"],
                  accuracy=correct / len(records), coverage=answered / len(records),
                  abstentions=len(records) - answered,
                  accuracy_on_answered=correct / answered if answered else None)
    if exact:
        report.update(mean_answer_letter_probability=sum(r["answer_probability"] for r in records) / len(records),
                      protocol="Exact mean continuation token log probability. Ties abstain.")
    else:
        report.update(answer_shot_fraction=sum(sum(r["option_votes"]) for r in records)/(len(records)*args.shots),
                      protocol="Terminal measured letter counts; tied or absent letter votes abstain.")
    dump(final, report)
    print("STATUS", report["status"], "accuracy", report["accuracy"], "coverage", report["coverage"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "eval"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume a matching evaluation")
    parser.add_argument("--trace-output", type=Path, help="Write incremental terminal count evidence")
    parser.add_argument("--decode", choices=("chat", "raw"), default="chat")
    parser.add_argument("--min-new-tokens", type=int, help="Chat EOS floor, defaults to min(4, new tokens)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--shots", type=int, help="Aer shots or exact simulation draws for generation")
    parser.add_argument("--context", type=int, help="Defaults to the checkpoint training context")
    parser.add_argument("--aer-device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--engine", choices=("aer", "exact"), default="aer")
    parser.add_argument("--exact-device", default="cpu", help="Torch device for exact diagnostics")
    for key, default in (("threads", 8), ("memory-mb", 4096), ("new-tokens", 1),
                         ("limit", 50), ("seed", 12345)):
        parser.add_argument("--"+key, type=int, default=default)
    a = parser.parse_args()
    if a.engine == "exact" and a.action == "eval" and a.shots is not None:
        parser.error("Exact evaluation computes probabilities directly. Omit --shots.")
    if a.engine == "exact" and a.aer_device != "CPU":
        parser.error("Use --exact-device for exact diagnostics")
    if a.engine == "aer" and a.exact_device != "cpu":
        parser.error("Use --aer-device for full Aer simulation")
    if a.shots is None:
        a.shots = 1 if a.action == "generate" and a.decode == "raw" else 1024
    if a.min_new_tokens is None:
        a.min_new_tokens = min(4, a.new_tokens)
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
    if not (0 <= a.min_new_tokens <= a.new_tokens and a.top_k >= 1
            and math.isfinite(a.temperature) and a.temperature > 0):
        parser.error("Invalid chat decoding settings")
    if a.resume and a.action != "eval":
        parser.error("--resume is available for evaluation")
    independent_selection(a.run)
    torch.set_num_threads(a.threads)
    model, meta = restore(a.run, a.exact_device if a.engine == "exact" else "cpu")
    tok = tokenizer(a.run)
    decoder = (ExactDecoder(model, a.threads) if a.engine == "exact"
               else MeasuredDecoder(model, a.threads, a.memory_mb, device=a.aer_device, progress=True))
    context = meta["context"] if a.context is None else a.context
    if not 1 <= context <= 4096:
        parser.error("Context must be in [1, 4096]")
    if context != meta["context"]:
        print("WARNING: rolling context differs from training context", file=sys.stderr, flush=True)
    if a.action == "eval":
        evaluate(a, decoder, tok, context)
        return
    generate(a, decoder, tok, context, meta["context"])


if __name__ == "__main__":
    main()
