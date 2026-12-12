"""Train and check native 32-qubit masked diffusion with matched controls."""
import argparse
import hashlib
import json
from pathlib import Path
import math

import torch
from tokenizers import Tokenizer
from qcenn_qml.quantum_diffusion_v870 import MODES, REGISTERS, VERSION, VOCAB, QuantumDiffusion87
from run_sentence_v860 import save, sha, ids, pad, decode, previous_tokenizer


def tokenizer(path):
    t = Tokenizer.from_file(str(path))
    if t.get_vocab_size() != VOCAB or t.token_to_id("<|im_end|>") != 2:
        raise ValueError("Expected the SmolLM2 Instruct tokenizer")
    return t


def dataset():
    from v860_sentence_data import corpus
    return corpus()


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def batch(rows, tok, block, device):
    x = pad([ids(tok, r["prompt"]) for r in rows], device)
    gold = pad([ids(tok, r["answer"])+[2] for r in rows], device)
    if gold.size(1) > block:
        raise ValueError("Increase answer block length")
    return x, torch.nn.functional.pad(gold, (0, block-gold.size(1)), value=-1)


def train(a):
    rows = dataset()
    tok = tokenizer(a.tokenizer or local_tokenizer())
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "validation"]
    x, y = batch(tr, tok, a.block, a.device)
    vx, vy = batch(va, tok, a.block, a.device)
    tokens = sorted(set((x[x >= 0].tolist()+y[y >= 0].tolist())))
    torch.manual_seed(a.seed)
    model = QuantumDiffusion87(tokens, a.block, a.mode).to(a.device)
    a.run.mkdir(parents=True, exist_ok=False)
    tok.save(str(a.run/"tokenizer.json"))
    report = dict(version=VERSION, status="RUNNING", mode=a.mode, tokens=tokens, seed=a.seed,
                  steps=a.steps, batch=a.batch, interval=a.interval, lr=a.lr, device=a.device,
                  block=a.block, parameters=sum(p.numel() for p in model.parameters()),
                  training_rows=len(tr), validation_rows=len(va), corpus_sha256=fingerprint(rows),
                  tokenizer_sha256=sha(a.run/"tokenizer.json"), history=[],
                  selection="minimum fully masked validation token NLL")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr/10)
    best = math.inf
    for step in range(1, a.steps+1):
        ix = torch.randint(len(y), (a.batch,), device=a.device)
        gold = y[ix]
        prob = torch.rand(len(ix), 1, device=a.device)
        visible = gold.masked_fill(torch.rand(gold.shape, device=a.device) < prob, -1)
        visible[:max(1, a.batch//2)] = -1
        opt.zero_grad(set_to_none=True)
        loss = model.loss(x[ix], visible, gold)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % a.interval == 0 or step == a.steps:
            with torch.no_grad():
                val = float(model.loss(vx, torch.full_like(vy,-1), vy))
                if not math.isfinite(val):
                    raise ValueError("Non-finite validation loss")
                hits = int(((model.generate(vx) == vy) | (vy < 0)).all(1).sum())
            print("V870_VALIDATION", a.mode, a.seed, step, round(val, 6), hits, len(vy), flush=True)
            report["history"].append(dict(step=step, nll=val, exact=hits))
            if val < best:
                best = val
                report.update(best_step=step, validation_nll=val)
                torch.save(model.state_dict(), a.run/"weights.pt")
                report["checkpoint_sha256"] = sha(a.run/"weights.pt")
            save(a.run/"training.json", report)
    report["status"] = "COMPLETE"
    save(a.run/"training.json", report)


def load(run, device="cpu"):
    meta = json.loads((run/"training.json").read_text())
    if meta["version"] != VERSION or meta["status"] != "COMPLETE":
        raise ValueError(f"Incomplete or wrong version at {run}")
    for filename, key in [("weights.pt", "checkpoint_sha256"), ("tokenizer.json", "tokenizer_sha256")]:
        if sha(run/filename) != meta[key]:
            raise ValueError(f"Checksum mismatch for {run/filename}")
    model = QuantumDiffusion87(meta["tokens"], meta["block"], meta["mode"])
    model.load_state_dict(torch.load(run/"weights.pt", map_location="cpu", weights_only=True))
    return model.eval().to(device), tokenizer(run/"tokenizer.json"), meta


def select(root, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply unique seeds")
    signature = None
    trials, winners = {}, {}
    for mode in MODES:
        names = []
        for seed in seeds:
            name = f"{mode}-s{seed}"
            _, _, r = load(root/name)
            sig = [r[k] for k in ("corpus_sha256", "tokenizer_sha256", "block", "steps",
                                  "batch", "interval", "lr", "device", "tokens")]
            if signature is None:
                signature = sig
            if (sig != signature or r["seed"] != seed or r["mode"] != mode
                    or not math.isfinite(r["validation_nll"])):
                raise ValueError(f"Unmatched trial {name}")
            trials[name] = {k:r[k] for k in ("best_step", "validation_nll", "checkpoint_sha256")}
            names.append(name)
        winners[mode] = min(names, key=lambda n: trials[n]["validation_nll"])
    save(root/"selection.json", dict(selected=winners, trials=trials, seeds=seeds,
                                    metric="validation_nll"))
    print("SELECTED", winners)


def model_path(root):
    if (root/"training.json").is_file():
        return root
    if (root/"model/training.json").is_file():
        return root/"model"
    if (root/"selection.json").is_file():
        winner = json.loads((root/"selection.json").read_text())["selected"]["quantum"]
        return root/winner
    raise ValueError(f"No V8.7 model in {root}. Run 'bash scripts/v870.sh setup' first.")


def external(path, tok, block, rows):
    """Deterministic, disjoint, short context-free Dolly open QA stress test."""
    def norm(text):
        return " ".join(text.casefold().split())
    known = {norm(r["prompt"]) for r in rows}
    answers = {norm(r["answer"]) for r in rows}
    pool = {}
    with path.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            data = json.loads(line)
            if data.get("category") != "open_qa" or (data.get("context") or "").strip():
                continue
            p, a = data["instruction"].strip(), data["response"].strip()
            if norm(p) in known or norm(a) in answers:
                continue
            key = hashlib.sha256(norm(p).encode()).hexdigest()
            if 4 <= len(ids(tok, p)) <= 48 and 2 <= len(ids(tok, a)) < block:
                pool[key] = dict(prompt=p, answer=a, row=index, key=key)
    if len(pool) < 64:
        raise ValueError("Need 64 qualifying Dolly rows")
    return [pool[k] for k in sorted(pool)[:64]]


def panels(rows):
    train_answers = {r["answer"] for r in rows if r["split"] == "train"}
    groups = {"novel":[], "rephrased":[], "transfer":[]}
    for r in rows:
        if r["split"] == "test":
            groups["rephrased" if r["answer"] in train_answers else "novel"].append(r)
        elif r["split"] == "transfer":
            groups["transfer"].append(r)
    return groups


@torch.no_grad()
def score(model, tok, rows, device, rounds, intervention=None, private=False):
    x, y = batch(rows, tok, model.block, device)
    if intervention == "blind":
        x = torch.full_like(x, -1)
        intervention = None
    nll = float(model.loss(x, torch.full_like(y, -1), y, intervention))
    output = model.generate(x, rounds=rounds, disable=intervention)
    hits = ((output == y) | (y < 0)).all(1).tolist()
    records = []
    for r, prediction, hit in zip(rows, output, hits):
        item = decode(tok, prediction, 2)
        if private:
            item.update(row=r["row"], prompt_sha256=r["key"])
        else:
            item.update(prompt=r["prompt"], answer=r["answer"])
        records.append(dict(**item, exact=hit))
    return dict(correct=sum(hits), total=len(rows), exact_rate=sum(hits)/len(rows),
                eos=sum(r["finish"] == "eos" for r in records), full_mask_nll=nll, rows=records)


def evaluate(run, a, groups=None):
    model, tok, meta = load(run, a.device)
    rows = dataset()
    if meta["corpus_sha256"] != fingerprint(rows):
        raise ValueError("Corpus changed")
    if groups is None:
        groups = panels(rows)
        if a.dolly:
            groups["dolly"] = external(a.dolly, tok, model.block, rows)
    results, interventions = {}, {}
    for name, examples in groups.items():
        results[name] = score(model, tok, examples, a.device, a.rounds, private=name=="dolly")
    test = groups["novel"] + groups["rephrased"]
    for tag in (["blind", "memory", "context", "links", "diffusion"]
                if meta["mode"] == "quantum" else ["blind"]):
        s = score(model, tok, test, a.device, a.rounds, tag)
        interventions[tag] = {k:v for k,v in s.items() if k != "rows"}
    result = dict(version=VERSION, checkpoint_sha256=meta["checkpoint_sha256"],
                  mode=meta["mode"], seed=meta["seed"], rounds=a.rounds, reveal_seed=870,
                  dolly_sha256=sha(a.dolly) if a.dolly else None, engine="mode",
                  results=results, interventions=interventions)
    save(run/"evaluation.json", result)
    summary = {k:{key:v for key,v in s.items() if key != "rows"} for k,s in results.items()}
    correct = sum(summary[k]["correct"] for k in ("novel", "rephrased"))
    print("V870_TEST", run.name, correct, len(test), "transfer", summary["transfer"]["correct"],
          "Dolly", summary.get("dolly", {}).get("correct"), flush=True)
    return dict(test_correct=correct, test_total=len(test), panels=summary,
                interventions=interventions, checkpoint_sha256=meta["checkpoint_sha256"])


def benchmark(a):
    root = a.run
    if not (root/"selection.json").exists():
        raise ValueError("benchmark expects a multi-trial study with selection.json. "
                         "For a single checkpoint use evaluate.")
    selection = json.loads((root/"selection.json").read_text())
    trials = {}
    rows = dataset()
    groups = panels(rows)
    if a.dolly:
        _, tok, info = load(root/selection["selected"]["quantum"])
        groups["dolly"] = external(a.dolly, tok, info["block"], rows)
    for name, trial in selection["trials"].items():
        if sha(root/name/"weights.pt") != trial["checkpoint_sha256"]:
            raise ValueError(f"Selection changed for {name}")
        trials[name] = evaluate(root/name, a, groups)
    pairs = []
    for seed in selection["seeds"]:
        q = trials[f"quantum-s{seed}"]["test_correct"]
        for control in ("dephased", "direct"):
            baseline = trials[f"{control}-s{seed}"]["test_correct"]
            pairs.append(dict(seed=seed, control=control, correct_delta=q-baseline))
    save(root/"report.json", dict(status="COMPLETE_DIAGNOSTIC", version=VERSION,
         selected=selection["selected"], trials=trials, paired=pairs,
         dolly_sha256=sha(a.dolly) if a.dolly else None))


def mps_output(qc, simulator):
    """Trace non-output wires of Aer MPS, branching only on the 16 token bits."""
    import numpy as np
    qc.save_matrix_product_state()
    result = simulator.run(qc, shots=1).result()
    if not result.success:
        raise RuntimeError(result.status)
    gamma, bonds = result.data(0)["matrix_product_state"]
    rho = np.ones((1, 1, 1), dtype=complex)
    for i, matrices in enumerate(gamma):
        a = np.stack(matrices)
        if i < len(bonds):
            a = a * np.asarray(bonds[i])
        pair = a.conj().transpose(0, 2, 1) @ rho[:, None] @ a
        if i in REGISTERS["output"]:
            rho = pair.reshape(-1, a.shape[-1], a.shape[-1])
        else:
            rho = pair.sum(1)
    return rho[:, 0, 0].real


@torch.no_grad()
def verify(a):
    import numpy as np
    import qiskit
    import qiskit_aer
    from qiskit import qpy
    run = model_path(a.run)
    model, tok, meta = load(run)
    model.double()
    if not a.prompt.strip():
        raise ValueError("Provide a nonempty prompt")
    x = pad([ids(tok, a.prompt)], "cpu")
    full = model.generate(x, seed=a.seed, rounds=a.rounds)
    blank = torch.full_like(full, -1)
    partial = full.clone()
    partial[:, ::2] = -1
    backend = model.simulator(a.threads)
    checks = []
    for label, y, slots in [("masked", blank, range(model.block)),
                            ("partial", partial, range(0, model.block, 2))]:
        expected = model.full(model(x, y))[0].numpy()
        for slot in slots:
            circuit = model.compile(model.circuit(x, y, slot, False))
            if label == "masked" and slot == 0:
                with (run/"token.qpy").open("wb") as f:
                    qpy.dump(model.circuit(x, y, slot), f)
            observed = mps_output(circuit, backend)
            error = np.abs(observed[:VOCAB] - expected[slot])
            checks.append(dict(stage=label, slot=slot, width=circuit.num_qubits,
                               depth=circuit.depth(), gates=dict(circuit.count_ops()),
                               max_abs=float(error.max()), tv=float(error.sum()/2),
                               invalid_mass=float(abs(observed[VOCAB:]).sum()),
                               normalization_error=float(abs(observed.sum()-1)),
                               positive_ids=int((expected[slot] > 0).sum())))
    worst = max(r["tv"] for r in checks)
    ok = all(r["width"] == 32 and r["positive_ids"] == VOCAB and r["tv"] < 1e-5
             and r["invalid_mass"] < 1e-8 and r["normalization_error"] < 1e-7 for r in checks)
    save(run/"verify.json", dict(status="PASSED" if ok else "FAILED", registers=REGISTERS,
         checkpoint_sha256=meta["checkpoint_sha256"], prompt=a.prompt, torch=torch.__version__,
         qiskit=qiskit.__version__, aer=qiskit_aer.__version__, seed=a.seed, rounds=a.rounds,
         engine="Aer CPU matrix_product_state", worst_tv=worst, checks=checks))
    print("V870_VERIFY", "PASSED" if ok else "FAILED", len(checks), "worst TV", worst)
    if not ok:
        raise RuntimeError("32-qubit marginal check failed")


def generate(a):
    model, tok, meta = load(model_path(a.run), a.device)
    tokens = ids(tok, a.prompt)
    if not tokens:
        raise ValueError("Provide a nonempty prompt")
    x = pad([tokens], a.device)
    y = model.generate(x, a.rounds, a.seed, a.engine, shots=a.shots, threads=a.threads)
    result = decode(tok, y[0], 2)
    print(result["text"])
    print("FINISH", result["finish"], "engine", a.engine, "model", model.mode,
          "positions", model.block, "IDs without learned residual", int((model.remap[x]==0).sum()))
    if a.output:
        save(a.output, dict(**result, engine=a.engine, mode=model.mode, seed=a.seed,
             prompt=a.prompt, rounds=a.rounds, checkpoint_sha256=meta["checkpoint_sha256"],
             shots=a.shots if a.engine=="aer" else None))


def local_tokenizer():
    for path in ("results/v860-sentences/model/tokenizer.json",
                 "results/v860-sentences/tokenizer.json"):
        if Path(path).is_file():
            return Path(path)
    try:
        return previous_tokenizer()
    except ValueError:
        raise ValueError("Provide a local SmolLM2 Instruct tokenizer with --tokenizer PATH") from None


def setup(a):
    import tempfile
    import zipfile
    import io
    root = a.run
    if any((root/name).exists() for name in ("model/training.json", "training.json", "selection.json")):
        path = model_path(root)
        load(path)
        print("READY", path)
        return
    archive = a.archive or Path("QCeNN-V870-32Q.zip")
    if not archive.exists() and (a.archive or not a.train_if_missing):
        raise ValueError(f"Copy {archive} to the repository root or use setup --train-if-missing")
    root.mkdir(exist_ok=True, parents=True)
    target = root/"model"
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Refusing to overwrite {target}. Choose a fresh V870_RUN.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/"v870-32q/model"
        if archive.is_file():
            data = archive.read_bytes()
            if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
                raise ValueError("Unexpected ZIP checksum. Use the original QCeNN-V870-32Q.zip.")
            with zipfile.ZipFile(io.BytesIO(data)) as package:
                package.extractall(tmp)
        else:
            print("Training locally with the selected seed", SELECTED_SEED)
            train(argparse.Namespace(run=stage, tokenizer=a.tokenizer or local_tokenizer(),
                  device="cpu", mode="quantum", seed=SELECTED_SEED, **DEFAULTS))
        load(stage)
        stage.rename(target)
    print("READY", target)


def study(a):
    if a.run.exists():
        raise ValueError("Use a fresh V870_RUN for the matched study.")
    a.tokenizer = a.tokenizer or local_tokenizer()
    for seed in a.seeds:
        for mode in MODES:
            opts = vars(a).copy()
            opts.update(run=a.run/f"{mode}-s{seed}", mode=mode, seed=seed)
            train(argparse.Namespace(**opts))
    select(a.run, a.seeds)
    benchmark(a)
    verify(a)


DEFAULTS = dict(steps=2200, interval=200, lr=.045, batch=64, block=14)
SELECTED_SEED = 870
ARCHIVE_SHA256 = "a4b528e10a1bd90c5540c1d1e33356a02a7594529fc9c0d854f52505b089c85c"
PROMPT = "Write a short sentence about a cat near a river."


def positive(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("Positive integer required")
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("setup", "train", "study", "select", "generate", "evaluate", "benchmark", "verify"):
        p = actions.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--threads", type=positive, default=1)
        if name in ("setup", "train", "study"):
            p.add_argument("--tokenizer", type=Path)
        if name == "setup":
            p.add_argument("--train-if-missing", action="store_true")
            p.add_argument("--archive", type=Path)
        if name in ("study", "select"):
            p.add_argument("--seeds", nargs="+", type=int, default=[870, 871, 872])
        if name in ("train", "study"):
            for key, default in DEFAULTS.items():
                p.add_argument("--"+key, type=float if key=="lr" else positive, default=default)
        if name == "train":
            p.add_argument("--mode", choices=MODES, default="quantum")
        if name in ("benchmark", "evaluate", "study"):
            p.add_argument("--dolly", type=Path)
        if name in ("generate", "verify", "study"):
            p.add_argument("--prompt", required=name=="generate", default=PROMPT)
        if name in ("generate", "verify", "study", "train"):
            p.add_argument("--seed", type=int, default=870)
        if name in ("generate", "verify", "evaluate", "benchmark", "study"):
            p.add_argument("--rounds", type=positive, default=4)
        if name in ("generate", "train", "study", "evaluate", "benchmark"):
            p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name == "generate":
            p.add_argument("--engine", choices=("mode", "sample", "aer"), default="mode")
            p.add_argument("--shots", type=positive, default=256)
            p.add_argument("--output", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    try:
        if a.action in ("study", "select") and len(set(a.seeds)) != len(a.seeds):
            raise ValueError("Use distinct seeds")
        if a.action in ("train", "study") and (not math.isfinite(a.lr) or a.lr <= 0):
            raise ValueError("Invalid learning rate")
        if a.action == "select":
            return select(a.run, a.seeds)
        if a.action == "evaluate":
            return evaluate(model_path(a.run), a)
        return {"setup":setup, "train":train, "generate":generate, "study":study,
                "benchmark":benchmark, "verify":verify}[a.action](a)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
