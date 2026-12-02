"""Pretrained Qwen3.5 full-attention replacement using QCeNN reversible ternary scores.

Exact mode is a classical probability emulator, NOT circuit execution. Shot mode
extends quantum_attention.add_power/QROM to stream all selected head dimensions
through a reusable signed score register; measured indices reconstruct the full
pretrained value vector on the host. No classical attention fallback.
"""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np


MODEL = "Qwen/Qwen3.5-0.8B"
DEMO = """The solar system contains eight planets. Earth orbits the Sun once per year.
A robot uses sensors to estimate its location and plan a safe route through a building.
Quantum circuits encode information in quantum states and manipulate them with gates.
The capital of Austria is Vienna, a city on the Danube river.
A neural network learns patterns from examples, and a language model predicts the next token.
Water freezes at zero degrees Celsius under standard atmospheric pressure.
A triangle has three sides, and the sum of its interior angles in Euclidean geometry is 180 degrees.
A small library contains books about mathematics, history, music, and the natural sciences.
When a computer executes a program, it follows a sequence of instructions.
The weather forecast predicts rain tomorrow, so the family brings an umbrella to the park.
The train arrived at the station early in the morning. Passengers waited on the platform.
A scientist compares the results of an experiment with a baseline to understand the difference.
The moon reflects sunlight and appears to change shape over the course of a month.
A teacher explained the relationship between energy and motion using a simple example.
A gardener planted flowers in spring and watered them throughout the summer.
A dictionary explains the meanings of words and gives examples of their use.
The children read a story about a curious cat who explored the garden.
A bridge connects the two sides of the river and allows people to travel across it."""
 

def streamed_index_circuit(query, keys, *, cap=4.0, temperature=1.0):
    """Reuse the existing reversible signed addition and raw QROM primitives.

    Each key block has <=8 records but every selected feature participates.
    Query signs control compilation of additions; no dot products or softmax
    are computed on the host. Postselection realizes exp(min(score,cap)-cap).
    The upper clipping makes high-dimensional postselection less pathological.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    from .coherent import qrom, uniform_records
    from .quantum_attention import add_power

    q, k = np.asarray(query), np.asarray(keys)
    if q.ndim != 1 or k.ndim != 2 or k.shape[1] != len(q) or not 1 <= len(k) <= 8 or not 1 <= len(q) <= 256:
        raise ValueError("Require 1..8 keys and 1..256 matching features")
    if not np.isin(q, [-1, 0, 1]).all() or not np.isin(k, [-1, 0, 1]).all():
        raise ValueError("Expected signed ternary inputs")
    if not math.isfinite(cap) or cap <= 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive finite cap and temperature required")
    d = len(q)
    ib = max(1, (len(k)-1).bit_length())
    sb = max(3, (2*d).bit_length())
    index = list(range(ib))
    key = [ib, ib+1]
    score = list(range(ib+2, ib+2+sb))
    flag = score[-1]+1
    width = flag+1
    compute = QuantumCircuit(width)
    for j, sign in enumerate(q):
        if not sign:
            continue
        loader = QuantumCircuit(ib+2)
        qrom(loader, index, key, [int(x) & 3 for x in k[:, j]])
        compute.compose(loader, [*index, *key], inplace=True)
        add_power(compute, key[0], score, 0, inverse=bool(sign < 0))
        add_power(compute, key[1], score, 1, inverse=bool(sign > 0))
        compute.compose(loader.inverse(), [*index, *key], inplace=True)
    circuit = QuantumCircuit(width, ib+1)
    circuit.compose(uniform_records(len(k)), index, inplace=True)
    circuit.compose(compute, inplace=True)
    angles = []
    for code in range(1 << sb):
        signed = code if code < 1 << (sb-1) else code-(1 << sb)
        z = signed / (math.sqrt(d)*temperature)
        angles.append(2*math.asin(math.sqrt(math.exp(min(z, cap)-cap))))
    circuit.append(UCRYGate(angles), [flag, *score])
    circuit.compose(compute.inverse(), inplace=True)
    circuit.measure(index, range(ib))
    circuit.measure(flag, ib)
    circuit.metadata = {"output_qubits": index, "index_bits": ib,
        "flag_qubit": flag, "score_bits": sb, "features": d,
        "classical_attention_scores": False, "classical_softmax": False,
        "score_register_uncomputed": True, "key_register_uncomputed": True}
    return circuit


def ternary(x, threshold):
    """Independent per-vector RMS threshold, no fitted weights."""
    import torch
    x = x.float()
    rms = x.square().mean(dim=-1, keepdim=True).sqrt()
    return torch.where(x.abs() > threshold*rms, x.sign(), 0.0)


def allowed_mask(q, k, mask):
    """Only unpadded, no-cache causal inference with zero/blocked additive masks."""
    import torch
    if q.shape[-2] != k.shape[-2]:
        raise ValueError("KV cache is deliberately disabled in this experiment")
    n = q.shape[-2]
    allowed = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
    allowed = allowed.expand(q.shape[0], q.shape[1], n, n)
    if mask is not None:
        if mask.ndim != 4 or mask.shape[-2:] != (n, n):
            raise ValueError("Unexpected attention-mask shape")
        if mask.dtype == torch.bool:
            allowed = allowed & mask
        else:
            if not torch.all((mask == 0) | (mask <= -1e4)):
                raise ValueError("Finite additive attention bias is unsupported")
            allowed = allowed & (mask == 0)
    if not allowed.any(dim=-1).all():
        raise ValueError("Empty attention row")
    return allowed


def exact_weights(q, k, allowed, cap, temperature):
    """Classical reference of the clipped circuit's conditional probabilities."""
    import torch
    z = torch.matmul(q, k.transpose(-2, -1)) / (math.sqrt(q.shape[-1])*temperature)
    return z.clamp(max=cap).masked_fill(~allowed, -torch.inf).softmax(dim=-1)


def decode_index_counts(counts, n, ib, shots):
    accepted = np.zeros(n, dtype=np.float64)
    if sum(counts.values()) != shots:
        raise RuntimeError("Unexpected number of measured shots")
    for bits, count in counts.items():
        code = int(bits.replace(" ", ""), 2)
        if code >> ib & 1:
            i = code & ((1 << ib)-1)
            if i >= n:
                raise RuntimeError("Invalid measured key address")
            accepted[i] += count
    return accepted


def sampled_weights(q, k, allowed, args, stats):
    """Every allowed key participates; globally merge unnormalized block masses.

    Each block has a uniform prior over its own keys. Multiplying counts by
    block size corrects this prior before global normalization. No block-local
    softmax or classical scores are used.
    """
    import torch
    from .coherent import execute

    qn = q.detach().cpu().numpy().astype(np.int8)
    kn = k.detach().cpu().numpy().astype(np.int8)
    mask = allowed.detach().cpu().numpy()
    weights = np.zeros(mask.shape, dtype=np.float32)
    for b in range(qn.shape[0]):
        for h in range(qn.shape[1]):
            for t in range(qn.shape[2]):
                indices = np.flatnonzero(mask[b, h, t])
                groups = [indices[i:i+args.key_block] for i in range(0, len(indices), args.key_block)]
                if stats["circuits"]+len(groups) > args.max_circuits:
                    raise RuntimeError("Circuit budget exhausted; no classical fallback")
                circuits = [streamed_index_circuit(qn[b,h,t], kn[b,h,g], cap=args.cap,
                            temperature=args.temperature) for g in groups]
                seed = int(np.random.SeedSequence([args.seed, stats["circuits"]]).generate_state(1)[0]) & 0x7fffffff
                stats["circuits"] += len(circuits)
                counts, _, resources = execute(circuits, args.shots, seed)
                stats["max_logical_qubits"] = max(stats["max_logical_qubits"], max(c.num_qubits for c in circuits))
                if len(counts) != len(groups):
                    raise RuntimeError("Missing circuit results")
                row = np.zeros(mask.shape[-1], dtype=np.float64)
                for g, c, count in zip(groups, circuits, counts):
                    accepted = decode_index_counts(count, len(g), c.metadata["index_bits"], args.shots)
                    stats["accepted_shots"] += int(accepted.sum())
                    stats["total_shots"] += args.shots
                    row[g] = accepted*len(g)
                if row.sum() == 0:
                    raise RuntimeError("Zero accepted shots; increase shots or lower cap; no fallback")
                weights[b,h,t] = row/row.sum()
    return torch.from_numpy(weights).to(q.device)


def fresh_stats():
    return {"circuits": 0, "accepted_shots": 0, "total_shots": 0,
            "max_logical_qubits": 0, "calls": {}, "local_sse": 0.0,
            "local_reference_energy": 0.0}


@contextlib.contextmanager
def replacement(layers, args, stats, global_stats):
    """Patch only the eager attention kernel, preserving pretrained wrapper."""
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    original = native.eager_attention_forward
    target = set(layers)

    def kernel(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        idx = module.layer_idx
        if idx not in target:
            return original(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
        if module.training or dropout:
            raise RuntimeError("Inference only")
        stats["calls"][str(idx)] = stats["calls"].get(str(idx), 0)+1
        k = native.repeat_kv(key, module.num_key_value_groups)
        v = native.repeat_kv(value, module.num_key_value_groups)
        allowed = allowed_mask(query, k, attention_mask)
        if args.mode == "float-control":
            weights = (torch.matmul(query, k.transpose(-2, -1))*scaling).float()
            weights = weights.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        else:
            d = query.shape[-1]
            if not 1 <= args.features <= d:
                raise ValueError("Feature count must fit Qwen head width")
            # Deterministic evenly spaced coordinates, full width by default.
            ix = torch.arange(args.features, device=query.device)*d//args.features
            q = ternary(query.index_select(-1, ix), args.threshold)
            k = ternary(k.index_select(-1, ix), args.threshold)
            if args.mode == "exact":
                weights = exact_weights(q, k, allowed, args.cap, args.temperature)
            else:
                # The global budget covers the entire experiment, not each layer/stage.
                before = dict(global_stats)
                weights = sampled_weights(q, k, allowed, args, global_stats)
                for name in ("circuits", "accepted_shots", "total_shots"):
                    stats[name] += global_stats[name]-before[name]
                stats["max_logical_qubits"] = max(stats["max_logical_qubits"], global_stats["max_logical_qubits"])
        out = torch.matmul(weights.to(v.dtype), v).transpose(1,2).contiguous()
        # Independent local native comparator, only AFTER replacement output.
        # It is never passed into the candidate forward or used as fallback.
        reference, _ = original(module, query, key, value, attention_mask,
                                scaling=scaling, dropout=dropout, **kwargs)
        stats["local_sse"] += (out.float()-reference.float()).square().sum().item()
        stats["local_reference_energy"] += reference.float().square().sum().item()
        return out, weights.to(query.dtype)

    native.eager_attention_forward = kernel
    try:
        yield
    finally:
        native.eager_attention_forward = original


def stage_plan(full, args):
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(full)
    if not layers or len(set(layers)) != len(layers) or not set(layers) <= set(full):
        raise ValueError(f"Select distinct native full-attention layers from {full}")
    counts = [int(x) for x in args.stage_counts.split(",")] if args.stage_counts else list(range(1, len(layers)+1))
    if not counts or len(set(counts)) != len(counts) or not all(1 <= n <= len(layers) for n in counts):
        raise ValueError("Invalid stage counts")
    plan = [("cumulative-"+str(n), layers[:n]) for n in counts]
    if args.individual:
        plan += [("individual-"+str(i), [i]) for i in layers if [i] not in [p[1] for p in plan]]
    return plan


def load_windows(tokenizer, args):
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
        source = str(args.text_file)
    elif args.dataset == "wikitext":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                          split="test", revision=args.dataset_revision)
        text = "\n\n".join(x for x in ds["text"] if x.strip())
        source = "Salesforce/wikitext:wikitext-2-raw-v1:test"
    else:
        text, source = DEMO, "embedded demonstration text (not a benchmark)"
    tokens = tokenizer(text, add_special_tokens=False, verbose=False).input_ids
    need = args.samples*args.seq_len
    if len(tokens) < need:
        raise ValueError(f"Need {need} tokens but source has {len(tokens)}")
    return [tokens[i:i+args.seq_len] for i in range(0, need, args.seq_len)], source


def save_report(directory, report):
    tmp = directory/"report.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(directory/"report.json")


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    from .recurrent_mnist import provenance
    if args.samples < 1 or args.seq_len < 2 or args.shots < 1 or args.threads < 1 or args.generate < 0:
        raise ValueError("Invalid evaluation budget")
    if not 1 <= args.key_block <= 8 or not 1 <= args.features <= 256 or args.max_circuits < 1:
        raise ValueError("Invalid circuit budget")
    if not all(math.isfinite(x) for x in (args.threshold,args.cap,args.temperature)) or args.threshold < 0 or args.cap <= 0 or args.temperature <= 0:
        raise ValueError("Invalid quantization/score parameters")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    os.environ.setdefault("QCENN_THREADS", str(args.threads))
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = torch.float32 if args.dtype == "float32" or (args.dtype == "auto" and (device != "cuda" or not torch.cuda.is_bf16_supported())) else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # Official conditional-generation checkpoint includes vision; only text is passed.
    model = AutoModelForImageTextToText.from_pretrained(args.model, revision=args.revision,
            attn_implementation="eager", torch_dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    config = model.config.text_config
    full = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
    if config.model_type != "qwen3_5_text" or not full:
        raise ValueError("Expected Qwen3.5 hybrid architecture")
    plan = stage_plan(full, args)
    windows, source = load_windows(tokenizer, args)
    if args.mode == "shot":
        n = args.seq_len
        per_layer = config.num_attention_heads*sum(math.ceil(t/args.key_block) for t in range(1,n+1))
        minimum = args.samples*per_layer*sum(len(layers) for _, layers in plan)
        if minimum > args.max_circuits:
            raise ValueError(f"Evaluation requires {minimum} circuits before generation; raise --max-circuits or reduce budget")
    total = fresh_stats()
    report = {"experiment": "qwen35_pretrained_qcenn_full_attention",
        "status": "RUNNING", "model": args.model, "model_revision": getattr(model.config, "_commit_hash", None),
        "transformers": transformers.__version__, "torch": torch.__version__, "device": device,
        "dtype": str(dtype), "configuration": vars(args), "source": provenance(),
        "dataset_source": source, "full_attention_layers": full,
        "linear_attention_layers": [i for i,t in enumerate(config.layer_types) if t == "linear_attention"],
        "num_heads": config.num_attention_heads, "kv_heads": config.num_key_value_heads,
        "head_dim": config.head_dim, "pretrained_weights_frozen": True,
        "full_decoder_block_replaced": False, "physical_qpu": False,
        "classical_value_aggregation": True, "kv_cache": False,
        "quantum_circuit_execution": args.mode == "shot",
        "classical_probability_emulation": args.mode == "exact",
        "native_reference_for_metrics_only": True, "classical_fallback": False,
        "timing_includes_native_local_reference": True, "baseline": [], "stages": {}}
    for name,layers in plan:
        report["stages"][name] = {"layers": layers, "rows": [], "stats": fresh_stats()}
    save_report(directory, report)

    def logits(ids):
        out = model(input_ids=ids, use_cache=False)
        return out.logits[0].float()

    def evaluate(ids, logp):
        targets = ids[0,1:]
        pred = logp[:-1]
        return float(-pred.gather(-1, targets[:,None]).sum()), pred.argmax(-1)

    try:
        with torch.inference_mode():
            for sample, window in enumerate(windows):
                ids = torch.tensor([window], device=device)
                start = perf_counter()
                base = logits(ids).log_softmax(-1)
                bnll, btop = evaluate(ids, base)
                report["baseline"].append({"sample": sample, "nll_sum": bnll,
                    "tokens": len(window)-1, "seconds": perf_counter()-start})
                for name, layers in plan:
                    stage = report["stages"][name]
                    stats = stage["stats"]
                    previous_calls = dict(stats["calls"])
                    start = perf_counter()
                    with replacement(layers, args, stats, total):
                        candidate = logits(ids).log_softmax(-1)
                    if any(stats["calls"].get(str(i),0) <= previous_calls.get(str(i),0) for i in layers):
                        raise RuntimeError("Replacement hook did not execute for every requested layer")
                    cnll, ctop = evaluate(ids, candidate)
                    kl = (base[:-1].exp()*(base[:-1]-candidate[:-1])).sum().item()
                    row = {"sample": sample, "tokens": len(window)-1, "nll_sum": cnll,
                        "delta_nll_sum": cnll-bnll, "kl_sum": kl,
                        "top1_matches": int((btop==ctop).sum()), "seconds": perf_counter()-start}
                    if not all(math.isfinite(row[x]) for x in ("nll_sum","delta_nll_sum","kl_sum")):
                        raise RuntimeError("Nonfinite language-model metric")
                    stage["rows"].append(row)
                    del candidate
                    print(name, sample, "delta_nll", row["delta_nll_sum"]/row["tokens"], flush=True)
                    save_report(directory, report)
                del base
            nt = sum(r["tokens"] for r in report["baseline"])
            baseline_nll = sum(r["nll_sum"] for r in report["baseline"])/nt
            report["baseline_summary"] = {"tokens": nt, "nll": baseline_nll,
                                           "perplexity": math.exp(baseline_nll)}
            for name,layers in plan:
                stage = report["stages"][name]
                rows, stats = stage["rows"], stage["stats"]
                nll = sum(r["nll_sum"] for r in rows)/nt
                agreement = sum(r["top1_matches"] for r in rows)/nt
                stage["summary"] = {"nll": nll, "perplexity": math.exp(nll),
                    "delta_nll": nll-baseline_nll, "top1_agreement": agreement,
                    "mean_kl_teacher_to_candidate": sum(r["kl_sum"] for r in rows)/nt,
                    "local_attention_nmse": stats["local_sse"]/max(stats["local_reference_energy"],1e-30),
                    "acceptance_fraction": stats["accepted_shots"]/stats["total_shots"] if stats["total_shots"] else None,
                    "evaluation_seconds": sum(r["seconds"] for r in rows),
                    "passes_exploratory_quality_gate": nll-baseline_nll <= args.max_delta_nll and agreement >= args.min_agreement}
            if args.generate:
                prompt_ids = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                for name,layers in [("baseline",[]),*plan]:
                    stats = fresh_stats()
                    ids = prompt_ids.clone()
                    with replacement(layers, args, stats, total):
                        for _ in range(args.generate):
                            token = logits(ids)[-1:].argmax(-1).view(1,1)
                            ids = torch.cat((ids,token),dim=1)
                            if token.item() == tokenizer.eos_token_id:
                                break
                    report.setdefault("generation", {})[name] = {
                        "prompt": args.prompt, "continuation": tokenizer.decode(ids[0,prompt_ids.shape[1]:],skip_special_tokens=True),
                        "stats": stats}
            report["status"] = "COMPLETE"
    except BaseException as exc:
        report["status"] = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
        report["error"] = str(exc)
        raise
    finally:
        report["total_circuit_stats"] = total
        save_report(directory, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision")
    p.add_argument("--mode", choices=["float-control","exact","shot"], default="exact")
    p.add_argument("--features", type=int, default=256)
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--cap", type=float, default=4.)
    p.add_argument("--layers", help="Ordered comma-separated zero-based native full-attention layers")
    p.add_argument("--stage-counts", help="Comma-separated cumulative replacement counts; default all")
    p.add_argument("--individual", action="store_true")
    p.add_argument("--dataset", choices=["demo","wikitext"], default="demo")
    p.add_argument("--dataset-revision")
    p.add_argument("--text-file")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--key-block", type=int, default=8)
    p.add_argument("--max-circuits", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto","float32","bfloat16"], default="auto")
    p.add_argument("--max-delta-nll", type=float, default=.1)
    p.add_argument("--min-agreement", type=float, default=.8)
    p.add_argument("--generate", type=int, default=0, help="Optional greedy continuation tokens for each stage")
    p.add_argument("--prompt", default="The capital of Austria is")
    p.add_argument("--output-dir", default="results/qwen35-qcenn-attention")
    return run(p.parse_args())


if __name__ == "__main__":
    main()
