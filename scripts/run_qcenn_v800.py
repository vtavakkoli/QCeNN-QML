"""Hybrid training, quantum next-token inference and diagnostics for V8.0."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from qcenn_qml.quantum_token_v800 import QuantumToken, VERSION
from run_qcenn_v700 import examples, prompt_ids, sha, split, write


def input_weights(a):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = Path(a.model) / "model.safetensors"
    if not path.is_file():
        path = Path(hf_hub_download(a.model, "model.safetensors", revision=a.revision))
    with safe_open(path, framework="pt") as f:
        embedding = f.get_tensor("model.embed_tokens.weight").float()
    if embedding.shape != (49152, 576):
        raise ValueError("Expected the SmolLM2-135M input embedding")
    return torch.nn.functional.normalize(embedding), path


@torch.no_grad()
def validation(model, data, batch):
    x, y = data
    total = sum(-model(ids, gold).sum().item()
                for ids, gold in zip(x.split(batch), y.split(batch), strict=True))
    nll = total / len(y)
    if not math.isfinite(nll):
        raise RuntimeError("Nonfinite validation loss")
    return nll


def train(a, rank, world):
    import transformers
    from transformers import AutoTokenizer

    start = time.perf_counter()
    if rank == 0:
        a.run.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    embedding, source = input_weights(a)
    if len(tok) != len(embedding) or tok.eos_token_id is None:
        raise ValueError("Tokenizer mismatch")
    config = dict(context=a.context, controls=a.controls, recent=a.recent)
    model = QuantumToken(embedding, **config).to(a.device)
    wrapped = model
    if world > 1:
        devices = [torch.cuda.current_device()] if a.device.startswith("cuda") else None
        wrapped = DistributedDataParallel(model, broadcast_buffers=False, device_ids=devices)
    rows = split(a.chat_file, a.examples, a.validation, a.seed)
    x, y, _ = examples(rows[0], tok, a.context, a.max_answer)
    x, y = x.to(a.device), y.to(a.device)
    if rank == 0:
        tok.save_pretrained(a.run / "tokenizer")
        valid = tuple(t.to(a.device) for t in examples(rows[1], tok, a.context, a.max_answer)[:2])
        initial = validation(model, valid, a.batch)
        sources = [Path(__file__), Path(__file__).with_name("run_qcenn_v700.py"),
                   Path(__file__).parents[1] / "src/qcenn_qml/quantum_token_v800.py"]
        report = dict(version=VERSION, training="classical AdamW, exact circuit contraction",
                      config=config, args=vars(a), world_size=world, global_batch=a.batch*world,
                      full_weights_file_sha256=sha(source), dataset_sha256=sha(a.chat_file),
                      prompt_sha256=[[hashlib.sha256(q.encode()).hexdigest() for q, _ in part]
                                     for part in rows], source_sha256={p.name: sha(p) for p in sources},
                      torch=torch.__version__, transformers=transformers.__version__,
                      tokenizer_sha256={p.name: sha(p) for p in (a.run / "tokenizer").iterdir()
                                        if p.is_file()},
                      qubits=model.bits, trainable=sum(p.numel() for p in model.parameters()),
                      train_targets=len(y), validation_targets=len(valid[1]),
                      initial_nll=initial, history=[])
        print("V8_START", world, "ranks", model.bits, "qubits", len(y), "targets", initial)
        best = math.inf
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps) if a.cosine else None
    rng = torch.Generator(device=a.device).manual_seed(a.seed + rank)
    for step in range(1, a.steps + 1):
        idx = torch.randint(len(y), (a.batch,), device=a.device, generator=rng)
        opt.zero_grad(set_to_none=True)
        loss = -wrapped(x[idx], y[idx]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if schedule is not None:
            schedule.step()
        if step % a.eval_interval and step != a.steps:
            continue
        if rank == 0:
            nll = validation(model, valid, a.batch)
            if nll < best:
                best = nll
                report["best_step"] = step
                temp = a.run / "candidate.tmp"
                torch.save(model.state_dict(), temp)
                temp.replace(a.run / "candidate.pt")
            report["history"].append(dict(step=step, nll=nll, seconds=time.perf_counter()-start))
            print("V8_VALIDATION", step, nll, "best", best, flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        status = "VALIDATION_NLL_IMPROVED_ONLY" if best < initial else "NO_IMPROVEMENT"
        report.update(status=status, best_nll=best, checkpoint_sha256=sha(a.run / "candidate.pt"))
        write(a.run / "training.json", report)
        print("V8_FINISH", status, best)


def restore(run, device):
    from transformers import AutoTokenizer

    report = json.loads((run / "training.json").read_text())
    path = run / "candidate.pt"
    if report["version"] != VERSION or sha(path) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint version or checksum mismatch")
    if any(sha(run / "tokenizer" / f) != digest for f, digest in report["tokenizer_sha256"].items()):
        raise ValueError("Tokenizer checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = QuantumToken(state["embedding"], **report["config"])
    model.load_state_dict(state)
    tok = AutoTokenizer.from_pretrained(run / "tokenizer", local_files_only=True)
    return model.to(device).bind(), tok


def measured(model, ids, shots, seed, threads):
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    start = time.perf_counter()
    qc = transpile(model.circuit(ids), basis_gates=["ry", "rz", "cx"], optimization_level=0)
    compiled = time.perf_counter()
    sim = AerSimulator(method="statevector", max_parallel_threads=threads, fusion_enable=False)
    counts = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts().int_outcomes()
    if sum(counts.values()) != shots or any(token >= model.vocab for token in counts):
        raise RuntimeError("Invalid measured token or lost shots")
    token = next(iter(counts)) if shots == 1 else min(counts, key=lambda k: (-counts[k], k))
    return token, dict(counts=counts, shots=shots, seed=seed, accepted_fraction=1.,
                       depth=qc.depth(), gates=dict(qc.count_ops()),
                       compile_seconds=compiled-start, simulation_seconds=time.perf_counter()-compiled)


@torch.inference_mode()
def generate(model, tok, prompt, a):
    history = prompt_ids(tok, prompt)
    reply, trace = [], []
    finish = "length"
    for step in range(a.new_tokens):
        ids = torch.tensor([history[-model.context:]], device=model.embedding.device)
        if a.engine == "aer":
            token, record = measured(model, ids, a.shots, a.seed+step, a.threads)
        else:
            mass = model.distribution(ids)
            token = int(mass.argmax())
            record = dict(probability=float(mass[token]))
        trace.append(dict(token=token, context=ids.size(1), **record))
        if token == tok.eos_token_id:
            finish = "eos"
            break
        history.append(token)
        reply.append(token)
    return dict(prompt=prompt, text=tok.decode(reply), finish=finish, trace=trace)


def inference(a):
    start = time.perf_counter()
    model, tok = restore(a.run, a.device)
    info = dict(version=VERSION, args=vars(a), qubits=model.bits, engine=a.engine,
                checkpoint_sha256=sha(a.run / "candidate.pt"), load_seconds=time.perf_counter()-start)
    info["decoder"] = "exact joint mode diagnostic"
    if a.engine == "aer":
        import qiskit
        import qiskit_aer
        info.update(qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
                    decoder="single measurement" if a.shots == 1 else "count mode, low ID breaks ties")
    if a.action == "probe":
        from v680_definitions import DEFINITIONS
        from v700_probe import UNSEEN
        samples = []
        for key in [*DEFINITIONS, *UNSEEN]:
            r = generate(model, tok, f"Explain {key} in one short sentence.", a)
            if key in DEFINITIONS:
                r["exact_match"] = r["text"] == DEFINITIONS[key] and r["finish"] == "eos"
                if a.engine == "exact":
                    x, y, _ = examples([(r["prompt"], DEFINITIONS[key])], tok, model.context, 128)
                    with torch.no_grad():
                        logp = model(x.to(a.device), y.to(a.device)).sum().item()
                    r["one_shot_reference_probability"] = math.exp(logp)
            else:
                r["repeated_known_definition"] = r["text"] in DEFINITIONS.values()
            samples.append(r)
            print(key, repr(r["text"]), flush=True)
        hits = sum(r.get("exact_match", False) for r in samples)
        repeats = sum(r.get("repeated_known_definition", False) for r in samples)
        info.update(samples=samples, known_matches=hits, unseen_repeating_known=repeats)
        print("KNOWN_EXACT", hits, len(DEFINITIONS), "UNSEEN_REPEATING_KNOWN", repeats, len(UNSEEN))
        if a.engine == "exact":
            mean = sum(r.get("one_shot_reference_probability", 0.) for r in samples) / len(DEFINITIONS)
            info["mean_one_shot_reference_probability"] = mean
            print("IDEAL_ONE_SHOT_MEAN", mean)
    else:
        info.update(generate(model, tok, a.prompt, a))
        print(info["text"])
        print("V8_GENERATION", a.engine, info["finish"], len(info["trace"]))
    write(a.output or a.run / f"{a.action}-{a.engine}.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train")
    gen = sub.add_parser("generate")
    probe = sub.add_parser("probe")
    for p in (tr, gen, probe):
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--device", default="cpu")
        p.add_argument("--seed", type=int, default=7)
    for p in (gen, probe):
        p.add_argument("--engine", choices=["aer", "exact"], default="aer")
        p.add_argument("--shots", type=int, default=1)
        p.add_argument("--new-tokens", type=int, default=24)
        p.add_argument("--output", "--trace-output", type=Path)
    gen.add_argument("--prompt", default="Explain a qubit in one short sentence.")
    tr.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    tr.add_argument("--revision", default="12fd25f77366fa6b3b4b768ec3050bf629380bac")
    tr.add_argument("--chat-file", type=Path, required=True)
    tr.add_argument("--cosine", action="store_true", help="Decay learning rate over the run")
    tr.add_argument("--lr", type=float, default=.005)
    for name, default in [("examples", 116), ("validation", 12), ("steps", 512),
                          ("batch", 64), ("context", 48), ("max-answer", 64),
                          ("eval-interval", 64), ("controls", 4), ("recent", 4)]:
        tr.add_argument("--" + name, type=int, default=default)
    a = parser.parse_args()
    if a.seed < 0 or any(not 0 < v < math.inf for k, v in vars(a).items()
                         if k != "seed" and isinstance(v, (int, float))):
        parser.error("Provide positive sizes and a nonnegative seed")
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    if a.action != "train":
        return inference(a)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return train(a, 0, 1)
    gpu = a.device.startswith("cuda")
    if gpu:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        a.device = f"cuda:{torch.cuda.current_device()}"
    dist.init_process_group("nccl" if gpu else "gloo")
    try:
        train(a, dist.get_rank(), world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
