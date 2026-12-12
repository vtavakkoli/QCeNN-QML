"""SmolLM2 boundaries, quantum sequence core. Train, generate and audit V7.0."""
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from qcenn_qml.quantum_core_v700 import CircuitLM, MultiScaleLM, VERSION, VERSION_71


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")


def prompt_ids(tok, prompt):
    return tok.apply_chat_template([dict(role="user", content=prompt)],
                                   tokenize=True, add_generation_prompt=True, return_dict=False)


def teacher_revision(cfg, model, requested):
    """Keep the resolved SHA when exposed, or a pinned Hub SHA on Transformers 5."""
    if Path(model).is_dir():
        return None
    resolved = getattr(cfg, "_commit_hash", None)
    if resolved:
        return resolved
    # Branch names and tags remain in args.revision, not the commit field.
    return requested if re.fullmatch(r"[0-9a-fA-F]{40}", requested) else None


def split(path, limit, validation, seed):
    """Deduplicate normalized questions before splitting, keeping related facts possible."""
    records = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row["instruction"].strip()
        if row.get("context", "").strip():
            prompt += "\n" + row["context"].strip()
        answer = row["response"].strip()
        if not prompt or not answer:
            raise ValueError("Empty prompt or answer")
        key = " ".join(prompt.casefold().split())
        records.setdefault(key, (prompt, answer))
    rows = list(records.values())
    random.Random(seed).shuffle(rows)
    if len(rows) < limit + validation:
        raise ValueError(f"Need {limit+validation} distinct questions, found {len(rows)}")
    return rows[validation:validation+limit], rows[:validation]


@torch.no_grad()
def examples(rows, tok, context, max_answer, teacher=None):
    """Shift by one. Predict answer tokens only, including EOS for complete replies."""
    windows, targets, hidden = [], [], []
    for i, (prompt, answer) in enumerate(rows):
        prefix = prompt_ids(tok, prompt)[-context:]
        reply = (tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])[:max_answer]
        stream = prefix + reply[:-1]
        if teacher is not None:
            ids = torch.tensor([stream], device=teacher.device)
            h = teacher.model(ids, use_cache=False).last_hidden_state[0, len(prefix)-1:]
            hidden.append(h.cpu().to(torch.float16))
        padded = [-1] * (context-len(prefix)) + stream
        windows.append(torch.tensor(padded).unfold(0, context, 1))
        targets.extend(reply)
        if (i+1) % 256 == 0:
            print("ENCODED", i+1, len(rows), flush=True)
    inputs = torch.cat(windows)
    # Trim columns consisting entirely of leading padding.
    used = int((inputs >= 0).sum(1).max())
    return inputs[:, -used:].contiguous(), torch.tensor(targets), torch.cat(hidden) if hidden else None


@torch.no_grad()
def validation_loss(model, data, batch):
    x, y, _ = data
    total = 0.
    for inputs, gold in zip(x.split(batch), y.split(batch)):
        total += F.cross_entropy(model(inputs), gold, reduction="sum").item()
    return total / len(y)


def train(a):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.perf_counter()
    train_rows, valid_rows = split(a.chat_file, a.examples, a.validation, a.seed)
    a.run.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    teacher = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision).eval()
    cfg = teacher.config
    if (cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers) != (49152, 576, 30):
        raise ValueError("Expected SmolLM2-135M-Instruct dimensions")
    config = dict(vocab=cfg.vocab_size, hidden=cfg.hidden_size, eps=cfg.rms_norm_eps,
                  cells=a.cells, width=a.width, layers=a.layers, context=a.context)
    version = VERSION_71 if a.v71 else VERSION
    model = (MultiScaleLM if a.v71 else CircuitLM)(**config)
    model.import_boundaries(teacher)
    tok.save_pretrained(a.run / "tokenizer")
    sources = [Path(__file__), Path(__file__).parents[1] / "src/qcenn_qml/quantum_core_v700.py"]
    report = dict(version=version, config=config, logical_qubits=model.core.qubits,
                  terminal_features=model.core.features,
                  teacher_revision=teacher_revision(cfg, a.model, a.revision),
                  training_engine="PyTorch exact observable simulation + AdamW",
                  torch=torch.__version__, transformers=transformers.__version__,
                  args=vars(a), dataset_sha256=sha(a.chat_file),
                  source_sha256={p.name: sha(p) for p in sources},
                  trainable={k: p.numel() for k, p in model.named_parameters() if p.requires_grad},
                  split={name: [hashlib.sha256(p.encode()).hexdigest() for p, _ in rows]
                         for name, rows in (("train", train_rows), ("validation", valid_rows))},
                  history=[])
    if a.kd:
        teacher.to(a.device)
    x, y, h = examples(train_rows, tok, a.context, a.max_answer, teacher if a.kd else None)
    del teacher
    vx, vy, _ = examples(valid_rows, tok, a.context, a.max_answer)
    valid = (vx.to(a.device), vy.to(a.device), None)
    model.to(a.device)
    report.update(train_tokens=len(y), validation_tokens=len(vy),
                  preparation_seconds=time.perf_counter()-start)
    opt = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=a.angle_lr),
                             dict(params=model.core.parameters(), lr=a.core_lr),
                             dict(params=model.readout.parameters(), lr=a.lr)])
    best = report["initial_validation_nll"] = validation_loss(model, valid, a.batch)
    print("V7_START", model.core.qubits, "qubits", len(y), "targets", "initial_nll", best, flush=True)
    if not math.isfinite(best):
        raise RuntimeError("Nonfinite initial validation")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps) if a.v71 else None
    for step in range(1, a.steps+1):
        idx = torch.randint(len(y), (a.batch,))
        logits = model(x[idx].to(a.device))
        loss = F.cross_entropy(logits, y[idx].to(a.device))
        if h is not None:
            teacher_logits = F.linear(h[idx].to(a.device, dtype=torch.float), model.embedding.weight)
            soft = F.kl_div(F.log_softmax(logits / 2, dim=-1),
                            F.softmax(teacher_logits / 2, dim=-1), reduction="batchmean")
            loss = (1-a.kd) * loss + a.kd * 4 * soft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if schedule is not None:
            schedule.step()
        if step % a.eval_interval and step != a.steps:
            continue
        nll = validation_loss(model, valid, a.batch)
        report["history"].append(dict(step=step, validation_nll=nll, loss=loss.item()))
        if nll < best:
            best = nll
            report["best_step"] = step
            torch.save(dict(version=version, config=config, weights=model.state_dict()),
                       a.run / "candidate.tmp")
            (a.run / "candidate.tmp").replace(a.run / "candidate.pt")
        print("V7_VALIDATION", step, nll, "best", best, flush=True)
        write(a.run / "training.json", report)
    report["training_seconds"] = time.perf_counter()-start
    if "best_step" not in report:
        report["status"] = "NO_VALIDATION_GAIN"
        write(a.run / "training.json", report)
        raise RuntimeError("No validation gain")
    report.update(status="VALIDATION_NLL_IMPROVED_ONLY", best_validation_nll=best,
                  checkpoint_sha256=sha(a.run / "candidate.pt"))
    write(a.run / "training.json", report)
    print("V7_FINISH", report["status"], best, flush=True)


def restore(run, device):
    from transformers import AutoTokenizer

    report = json.loads((run / "training.json").read_text())
    path = run / "candidate.pt"
    if sha(path) != report.get("checkpoint_sha256"):
        raise ValueError("Checkpoint incomplete or hash mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["version"] not in (VERSION, VERSION_71) or state["version"] != report["version"]:
        raise ValueError("Wrong student version")
    model = (MultiScaleLM if state["version"] == VERSION_71 else CircuitLM)(**state["config"])
    model.load_state_dict(state["weights"])
    tok = AutoTokenizer.from_pretrained(run / "tokenizer", local_files_only=True)
    return model.eval().to(device), tok


@torch.no_grad()
def generate(model, tok, prompt, a):
    ids = prompt_ids(tok, prompt)
    reply, trace = [], []
    finish = "length"
    for step in range(a.new_tokens):
        start = time.perf_counter()
        x = torch.tensor([ids[-model.context:]], device=a.device)
        angles = model.angles(x)
        record = dict(context=x.shape[1], embedding_seconds=time.perf_counter()-start)
        if a.engine == "aer":
            features, measured = model.core.measured(angles[0], a.shots, a.seed+step, a.threads)
            record.update(measured)
        else:
            features = model.core(angles)
        logits = model.logits(features)
        token = int(logits.argmax(dim=-1).item())
        record.update(token=token, seconds=time.perf_counter()-start)
        trace.append(record)
        if token == tok.eos_token_id:
            finish = "eos"
            break
        ids.append(token)
        reply.append(token)
    return dict(prompt=prompt, text=tok.decode(reply), finish=finish, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train")
    gen = sub.add_parser("generate")
    for p in (tr, gen):
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--seed", type=int, default=700)
    tr.add_argument("--v71", action="store_true", help="Use multiscale quantum lag bands")
    tr.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    tr.add_argument("--revision", default="main")
    tr.add_argument("--chat-file", type=Path, required=True)
    for name, default in [("examples", 116), ("validation", 12), ("steps", 512),
                          ("batch", 64), ("context", 48), ("max-answer", 64),
                          ("eval-interval", 128), ("cells", 4), ("width", 6), ("layers", 30)]:
        tr.add_argument("--" + name, type=int, default=default)
    tr.add_argument("--lr", type=float, default=0.003)
    tr.add_argument("--angle-lr", type=float, default=0.0004)
    tr.add_argument("--core-lr", type=float, default=0.003)
    tr.add_argument("--kd", type=float, default=0.15, help="Teacher KL weight, T=2")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--engine", choices=["aer", "exact"], default="aer")
    gen.add_argument("--shots", type=int, default=4096)
    gen.add_argument("--new-tokens", type=int, default=24)
    gen.add_argument("--trace-output", type=Path, required=True)
    a = parser.parse_args()
    if any(v <= 0 for k, v in vars(a).items() if isinstance(v, (int, float)) and k not in ("seed", "kd")):
        parser.error("Sizes, learning rates and shot counts must be positive")
    if a.seed < 0 or not 0 <= getattr(a, "kd", 0) <= 1:
        parser.error("Expected nonnegative seed and 0 <= kd <= 1")
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    if a.action == "train":
        train(a)
    else:
        model, tok = restore(a.run, a.device)
        result = generate(model, tok, a.prompt, a)
        write(a.trace_output, dict(version=VERSION_71 if isinstance(model, MultiScaleLM) else VERSION, engine=a.engine, args=vars(a),
                                   full_circuit=a.engine == "aer", qubits=model.core.qubits,
                                   checkpoint_sha256=sha(a.run / "candidate.pt"), **result))
        print(result["text"])
        print("V7_GENERATION", a.engine, result["finish"], len(result["trace"]))


if __name__ == "__main__":
    main()
