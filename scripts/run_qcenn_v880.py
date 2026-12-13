"""V8.8 Qwen + 32-qubit masked diffusion reranking and paired FastEval-50."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import transformers
from evaluate_qwen35_reference import get_task, mc_prompt
from qcenn_qml.quantum_diffusion_v880 import (
    DEFAULT_WEIGHT, VERSION, Reranker, analytic, argmax, combine, windows,
)
from run_qcenn_v870 import load, model_path, setup as setup87, mps_output
from run_sentence_v860 import save
from v880_qwen import Reference, MODEL, REVISION, TASKS, digest, item_hash

# Identical files are accepted from an existing snapshot or an offline directory.
FILES = {
    "model.safetensors-00001-of-00001.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
}


def resolve_qwen(a):
    if a.qwen_dir:
        path = a.qwen_dir
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES),
                                      local_files_only=a.offline))
    for name, expected in FILES.items():
        with (path/name).open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"{name} does not match {MODEL}@{REVISION}")
    return path.resolve()


def setup(a):
    if a.run.resolve() == a.v870.resolve():
        raise ValueError("Keep V880_RUN separate from V870_RUN")
    path = resolve_qwen(a)
    setup87(argparse.Namespace(run=a.v870, archive=a.archive,
                              train_if_missing=a.train_if_missing, tokenizer=a.tokenizer))
    directory = model_path(a.v870).resolve()
    _, _, meta = load(directory)
    if meta["mode"] != "quantum":
        raise ValueError("Expected the V8.7 quantum model")
    a.run.mkdir(parents=True, exist_ok=True)
    save(a.run/"config.json", dict(version=VERSION, reference=MODEL, revision=REVISION,
         qwen_dir=str(path), v870=str(directory), checkpoint_sha256=meta["checkpoint_sha256"]))
    print("V880_READY", a.run, MODEL, "quantum", meta["checkpoint_sha256"])


def restore(a):
    config = json.loads((a.run/"config.json").read_text())
    if (config["version"], config["reference"], config["revision"]) != (VERSION, MODEL, REVISION):
        raise ValueError("Wrong reference or configuration version. Run setup again.")
    model, tokenizer, meta = load(Path(config["v870"]))
    if meta["checkpoint_sha256"] != config["checkpoint_sha256"]:
        raise ValueError("V8.7 checkpoint changed, rerun setup")
    return config, Reranker(model.double(), tokenizer, a.budget, a.weight)


def reference(a, config):
    return Reference(config["qwen_dir"], a.device, a.precision, a.max_context, not a.uncached)


def describe(a, config):
    return dict(version=VERSION, reference=MODEL, revision=REVISION, device=a.device,
                precision=a.precision, max_context=a.max_context, cached=not a.uncached,
                torch=str(torch.__version__), transformers=transformers.__version__,
                checkpoint_sha256=config["checkpoint_sha256"], weight=a.weight,
                budget=a.budget, seed=a.seed, scoring=getattr(a, "scoring", "continuation"))


def generate(a, config, scorer, teacher):
    request = a.prompt if a.raw else a.prompt+"\nPlease answer in one or two concise sentences."
    start = time.perf_counter()
    candidates, finish = teacher.propose(request, a.proposals, a.new_tokens, a.seed)
    scores = teacher.score(request, candidates)
    rerank_start = time.perf_counter()
    result = scorer.rank(a.prompt, candidates, scores, engine=a.engine, shots=a.shots,
                         seed=a.seed, threads=a.threads)
    text = candidates[result["predictions"][a.decision]]
    report = dict(**describe(a, config), prompt=a.prompt, request=request, candidates=candidates,
                  text=text, decision=a.decision, finish=finish, engine=a.engine,
                  shots=a.shots if a.engine=="aer" else None,
                  qwen_seconds=rerank_start-start, rerank_seconds=time.perf_counter()-rerank_start,
                  **result)
    save(a.output or a.run/"generation.json", report)
    print(text)
    print("FINISH", finish, "candidates", len(candidates), "engine", a.engine,
          "Qwen", result["predictions"]["qwen"], a.decision, result["predictions"][a.decision],
          "circuits", result["circuits"])


@torch.inference_mode()
def verify(a, config, scorer):
    """Audit the exact events used for reranking, for both sides of the contrast."""
    import numpy as np
    import qiskit
    import qiskit_aer
    from qiskit import qpy
    model = scorer.model
    backend = model.simulator(a.threads)
    if not a.prompt.strip() or not a.answer.strip():
        raise ValueError("Provide a nonempty prompt and proposed answer")
    checks = []
    for kind, question in (("conditional", a.prompt), ("blind", "")):
        for prefix, visible, slot, token in windows(scorer.ids(question), scorer.ids(a.answer),
                                                    model.block, scorer.budget):
            x = torch.tensor([prefix])
            y = torch.tensor([visible])
            p, _ = analytic(model, x, y, torch.tensor([slot]), torch.tensor([token]))
            expected = model.full(model(x, y))[0, slot].numpy()
            circuit = model.compile(model.circuit(x, y, slot, False))
            if not checks:
                with (a.run/"masked-token.qpy").open("wb") as stream:
                    qpy.dump(model.circuit(x, y, slot), stream)
            actual = mps_output(circuit, backend)
            bits = np.arange(len(actual)) ^ token
            observed = [actual[((bits >> shift) & 15) == 0].sum() for shift in (12,8,4,0)]
            checks.append(dict(kind=kind, target=token, slot=slot, width=circuit.num_qubits,
                               tv=float(np.abs(expected-actual[:model.vocab]).sum()/2),
                               invalid_mass=float(np.abs(actual[model.vocab:]).sum()),
                               event_error=float(np.max(np.abs(p[0].numpy()-observed)))))
    ok = bool(checks) and all(c["width"] == 32 and c["tv"] < 1e-5 and
                              c["event_error"] < 1e-5 and c["invalid_mass"] < 1e-8 for c in checks)
    report = dict(status="PASSED" if ok else "FAILED", version=VERSION, checks=checks,
                  qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
                  prompt=a.prompt, answer=a.answer, checkpoint_sha256=config["checkpoint_sha256"],
                  worst_tv=max(c["tv"] for c in checks),
                  worst_event_error=max(c["event_error"] for c in checks))
    save(a.run/"verify.json", report)
    print("V880_VERIFY", report["status"], len(checks), "worst event error", report["worst_event_error"])
    if not ok:
        raise RuntimeError("Aer marginal disagreement")


def summary(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    keys = list(rows[0]["predictions"])
    hits = {k:sum(r["predictions"][k] == r["gold"] for r in rows) for k in keys}
    def paired(name):
        flips = [r for r in rows if r["predictions"][name] != r["predictions"]["qwen"]]
        gains = sum(r["predictions"][name] == r["gold"] for r in flips)
        losses = sum(r["predictions"]["qwen"] == r["gold"] for r in flips)
        if hits[name] - hits["qwen"] != gains-losses:
            raise RuntimeError("Inconsistent paired scores")
        n = gains + losses
        exact_p = min(1., (2 * sum(math.comb(n,k) for k in range(min(gains,losses)+1))) / 2**n)
        return dict(changed=len(flips), gains=gains, losses=losses,
                    delta=(gains-losses)/len(rows), mcnemar_exact_p=exact_p)
    return dict(n=len(rows), correct=hits, accuracy={k:v/len(rows) for k,v in hits.items()},
                random_choice=sum(1/len(r["scores"]["qwen"]) for r in rows)/len(rows),
                centered_vs_qwen=paired("centered") if "centered" in hits else None,
                **paired("hybrid"))


def audit(outdir):
    """Recompute decisions and aggregate metrics without a model download."""
    report = json.loads((outdir/"report.json").read_text())
    if report["status"] != "COMPLETE" or report["failures"] or not report["requested"]:
        raise ValueError("Incomplete benchmark")
    if set(report["requested"]) != set(report["tasks"]) or not set(report["tasks"]) <= set(TASKS):
        raise ValueError("Unexpected task set")
    all_rows = []
    for task in report["requested"]:
        part = json.loads((outdir/(task+".json")).read_text())
        rows = part["rows"]
        identity = dict(report["identity"], task=task, limit=report["limit"],
                        source_sha256=digest(part["manifest"]),
                        item_set=digest([r["item_sha256"] for r in rows]))
        if part["status"] != "COMPLETE" or part["identity"] != identity:
            raise ValueError(f"{task} metadata mismatch")
        if len(rows) != report["limit"] or len(set(r["id"] for r in rows)) != len(rows):
            raise ValueError(f"{task} missing or duplicate rows")
        for r in rows:
            scores = r["scores"]
            n = len(scores["qwen"])
            if not (2 <= n <= 26 and 0 <= r["gold"] < n):
                raise ValueError("Invalid answer index")
            for vals in scores.values():
                if len(vals) != n or not all(map(math.isfinite, vals)):
                    raise ValueError("Invalid option scores")
            for variant, base in (("hybrid","quantum_only"), ("centered","quantum_only"),
                                  ("hybrid_shuffled_quantum","shuffled_quantum"),
                                  ("centered_shuffled_quantum","shuffled_quantum")):
                rebuilt = combine(scores["qwen"], scores[base], scores["blind"],
                                  identity["weight"], center=variant.startswith("centered"))
                if any(abs(x-y)>1e-10 for x,y in zip(rebuilt, scores[variant])):
                    raise ValueError(f"{task} fusion mismatch at {r['id']}")
            if r["predictions"] != {k:argmax(v) for k,v in scores.items()}:
                raise ValueError(f"{task} decision mismatch at {r['id']}")
        if part["summary"] != summary(rows) or part["summary"] != report["tasks"][task]:
            raise ValueError(f"{task} summary mismatch")
        all_rows.extend(rows)
    if report["overall"] != summary(all_rows):
        raise ValueError("Combined summary mismatch")
    with (outdir/"summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        names = list(report["overall"]["correct"])
        writer.writerow(["task","n",*names,"changed","gains","losses","delta","mcnemar_exact_p"])
        for key,s in [*report["tasks"].items(), ("overall",report["overall"])]:
            writer.writerow([key,s["n"],*[s["correct"][name] for name in names],
                             s["changed"],s["gains"],s["losses"],s["delta"],s["mcnemar_exact_p"]])
    print("V880_AUDIT_PASSED", len(all_rows), report["overall"]["correct"])


def validate(items, limit):
    if len(items) != limit or len({str(r["id"]) for r in items}) != limit:
        raise ValueError("Wrong number of unique question IDs")
    if len({r["question"] for r in items}) < 2:
        raise ValueError("Need distinct prompts for shuffled controls")
    for item in items:
        if not (2 <= len(item["choices"]) <= 26 and 0 <= item["gold"] < len(item["choices"])):
            raise ValueError("Bad choice set")


def teacher_choices(task, item, scoring):
    if scoring == "letter":
        prompt = mc_prompt(item, letters=True)+" Reply with only the letter."
        return prompt, list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(item["choices"])])
    return mc_prompt(item, letters=task!="piqa"), item["choices"]


def evaluate_task(task, items, manifest, a, config, scorer, score_reference, outdir):
    validate(items, a.limit)
    identity = describe(a, config)
    identity.update(task=task, limit=a.limit, item_set=digest([item_hash(r) for r in items]),
                    source_sha256=digest(manifest))
    path = outdir/(task+".json")
    rows = []
    if path.exists() and not a.restart:
        old = json.loads(path.read_text())
        if old["identity"] != identity:
            raise ValueError(f"{path} differs. Select a fresh output directory or pass --restart.")
        rows = old["rows"]
        if len(rows) > len(items) or any(row["item_sha256"] != item_hash(items[i])
                                         for i,row in enumerate(rows)):
            raise ValueError("Resume hash mismatch")
    for i in range(len(rows), len(items)):
        item = items[i]
        # All systems see the same question and shuffled options. Keep gold out
        # of every scoring call. The reference owns its own native chat template.
        prompt = mc_prompt(item, letters=task!="piqa")
        other = next(items[(i+k)%len(items)] for k in range(1,len(items))
                     if items[(i+k)%len(items)]["question"] != item["question"])
        wrong = mc_prompt(dict(other, choices=item["choices"]), letters=task!="piqa")
        q_prompt, q_options = teacher_choices(task, item, a.scoring)
        scores = score_reference(i, q_prompt, q_options)
        if len(scores) != len(item["choices"]) or not all(map(math.isfinite, scores)):
            raise ValueError("Missing or non-finite Qwen score")
        result = scorer.rank(prompt, item["choices"], scores, wrong_question=wrong)
        rows.append(dict(id=str(item["id"]), item_sha256=item_hash(item), gold=int(item["gold"]),
                         shuffled_question_id=str(other["id"]), **result))
        status = "COMPLETE" if len(rows) == a.limit else "RUNNING"
        save(path, dict(status=status, identity=identity, manifest=manifest, rows=rows,
                        summary=summary(rows)))
        if len(rows)%5 == 0 or len(rows) == a.limit:
            print("FAST_EVAL", task, len(rows), a.limit, summary(rows)["correct"], flush=True)
    return rows


def fast50(a, config, scorer, teacher):
    suffix = "-letter" if a.scoring == "letter" else ""
    outdir = a.output or a.run/("fast"+str(a.limit)+suffix)
    outdir.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",")
    if len(set(tasks)) != len(tasks) or any(t not in TASKS for t in tasks):
        raise ValueError("Specify a comma-separated subset of "+",".join(TASKS))
    if a.limit < 2:
        raise ValueError("Need at least two questions")
    start = time.perf_counter()
    report = dict(status="RUNNING", identity=describe(a,config), requested=tasks,
                  limit=a.limit, tasks={}, failures={})
    path = outdir/"report.json"
    if path.exists() and not a.restart:
        old = json.loads(path.read_text())
        if any(old[key] != report[key] for key in ("identity","requested","limit")):
            raise ValueError(f"{path} differs. Select a fresh --output directory or use --restart.")
    save(path, report)
    all_rows = []
    for task in tasks:
        try:
            a.gpqa_csv = None
            items, manifest = get_task(task, a)
            rows = evaluate_task(task, items, manifest, a, config, scorer,
                                 lambda i,p,c:teacher.score(p,c), outdir)
            report["tasks"][task] = summary(rows)
            all_rows.extend(rows)
        except Exception as exc:
            report["failures"][task] = f"{type(exc).__name__}: {exc}"
            print("FAILED", task, str(exc), flush=True)
        report["elapsed_this_invocation"] = time.perf_counter()-start
        save(path, report)
    if report["failures"]:
        report["status"] = "INCOMPLETE"
        save(path, report)
        raise RuntimeError(f"Incomplete benchmark. Inspect {path} before resuming.")
    report["overall"] = summary(all_rows)
    report["status"] = "COMPLETE"
    save(path, report)
    audit(outdir)
    print("V880_COMPLETE", report["overall"])


def positive(value):
    v = int(value)
    if v < 1:
        raise argparse.ArgumentTypeError("Positive integer required")
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("setup", "generate", "fast50", "verify", "audit"):
        p = subs.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--threads", type=positive, default=4)
        if name == "audit":
            p.add_argument("--output", type=Path)
            continue
        if name == "setup":
            p.add_argument("--v870", type=Path, default=Path(os.environ.get("V870_RUN","results/v870-32q")))
            p.add_argument("--qwen-dir", type=Path)
            p.add_argument("--offline", action="store_true")
            p.add_argument("--train-if-missing", action="store_true")
            p.add_argument("--archive", type=Path)
            p.add_argument("--tokenizer", type=Path)
            continue
        p.add_argument("--seed", type=int, default=12345)
        p.add_argument("--budget", type=positive, default=8)
        p.add_argument("--weight", type=float, default=DEFAULT_WEIGHT)
        if name == "verify":
            p.add_argument("--prompt", default="why sky is blue?")
            p.add_argument("--answer", default="Air molecules scatter blue light more strongly than red light.")
            continue
        p.add_argument("--max-context", type=positive, default=4096)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--precision", choices=("bf16","fp32"), default="bf16")
        p.add_argument("--uncached", action="store_true")
        p.add_argument("--output", type=Path)
        if name == "fast50":
            p.add_argument("--scoring", choices=("continuation", "letter"), default="continuation")
            p.add_argument("--tasks", "--task", default=",".join(TASKS))
            p.add_argument("--limit", type=positive, default=50)
            p.add_argument("--restart", action="store_true")
        else:
            p.add_argument("--engine", choices=("mode","aer"), default="mode")
            p.add_argument("--decision", choices=("hybrid","centered"), default="hybrid")
            p.add_argument("--shots", type=positive, default=256)
            p.add_argument("--prompt", required=True)
            p.add_argument("--new-tokens", type=positive, default=96)
            p.add_argument("--proposals", type=positive, default=3)
            p.add_argument("--raw", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    if a.action == "setup":
        return setup(a)
    if a.action == "audit":
        return audit(a.output or a.run/"fast50")
    if not (a.run/"config.json").exists():
        parser.error("Run bash scripts/v880.sh setup --train-if-missing first")
    if not 0 <= a.weight <= 1:
        parser.error("Specify weight in [0,1]")
    config, scorer = restore(a)
    if a.action == "verify":
        return verify(a, config, scorer)
    teacher = reference(a, config)
    return (generate if a.action == "generate" else fast50)(a, config, scorer, teacher)


if __name__ == "__main__":
    main()
