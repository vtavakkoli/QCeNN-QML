"""Offline inventory. Never load a checkpoint or copy untrusted strings to the export."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import zipfile

FIELDS = """model_id architecture_version git_commit dataset dataset_revision splits
checkpoint_sha256 seeds hardware backend execution_mode logical_qubits circuit_count
depth gate_count cnot_count shots accepted_shots acceptance training_seconds
inference_seconds peak_memory_bytes quality_gate""".split()
CLASSES = ("verified-raw", "archived-checksummed", "historical", "user-reported",
           "diagnostic", "theoretical", "pending", "failed")
NUMBERS = set(FIELDS[11:-1]) | set("""
accuracy correct total count n examples tokens rate score mean std loss nll ppl perplexity
delta_nll top1 top5 top1_agreement kl kl_divergence token_f1 exact exact_rate f1 seed
eos empty repetition token_exact_matches exact_match tokens_per_second latency_ms
qubits circuits measured_circuits worst_tv tv validation_loss heldout_causal_delta
heldout_denoising_delta steps step training_time inference_time cx gates postselection
accepted_shot_fraction num_qubits epochs batch_size""".split())
GROUPS = set("""results metrics summary heldout train validation test scores resources
configuration config identity native final baseline hybrid quantum classical teacher
qwen shuffled blind piqa gpqa gpqa_diamond mmlu_pro mmmlu_de ceval ifeval arc_easy
hellaswag openbookqa generation evaluation beam sample paraphrase new_words""".split())
STATUSES = set("""PASSED FAILED COMPLETE COMPLETE_DIAGNOSTIC DONE RUNNING PARTIAL
INCOMPLETE QUALITY_FAILED QUALITY_PASS QUALITY_PASSED ERROR BLOCKED PENDING
TRAINING CANCELLED READY SUCCESS SKIPPED""".split())
LIMIT = 8 * 1024 * 1024


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record(**values):
    return {**dict.fromkeys(FIELDS), "metrics": {}, "classification": "diagnostic", **values}


def extract(data, prefix="", level=0):
    out = {}
    if isinstance(data, dict) and level < 6:
        for key, value in data.items():
            if key in NUMBERS and type(value) in (float, int) and math.isfinite(value):
                out[prefix + key] = value
            elif key in GROUPS:
                out.update(extract(value, prefix + key + ".", level + 1))
    return out


def parse(raw, kind):
    if kind == "csv":
        rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        for index, row in enumerate(rows):
            if index >= 100:
                break
            yield {k: float(v) for k, v in row.items()
                   if k in NUMBERS and v and re.fullmatch(r"[-+0-9.eE]+", v)}
    else:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("unrecognized report")
        yield data


def summarize(data, model):
    status = data.get("status")
    status = status if isinstance(status, str) and status in STATUSES else "UNKNOWN"
    row = record(model_id=model, status=status, metrics=extract(data))
    if status in {"FAILED", "QUALITY_FAILED", "ERROR", "BLOCKED"}:
        row["classification"] = "failed"
    if status.startswith("QUALITY_"):
        row["quality_gate"] = status
    for key in FIELDS:
        if key in row["metrics"]:
            row[key] = row["metrics"][key]
    if "seed" in row["metrics"]:
        row["seeds"] = [row["metrics"]["seed"]]
    for key, length in (("git_commit", 40), ("checkpoint_sha256", 64), ("dataset_revision", 40)):
        value = data.get(key)
        if isinstance(value, str) and re.fullmatch("[a-f0-9]{%d}" % length, value):
            row[key] = value
    for key in ("engine", "backend"):
        if data.get(key) in ("aer", "exact", "cuda", "cpu", "mps", "statevector", "matrix_product_state"):
            row["backend"] = data[key]
    return row


def inventory(root, model=None):
    records = []
    errors = []

    def failed(_):
        errors.append("unreadable directory")

    for base, dirs, names in os.walk(root, onerror=failed, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and
                          not (Path(base) / d).is_symlink())
        for name in sorted(names):
            p = Path(base) / name
            kind = p.suffix.lower().lstrip(".")
            if name.startswith(".") or kind not in {"json", "csv", "md", "log", "zip", "gz"}:
                continue
            if kind == "json" and not re.search(
                    r"report|summary|status|selection|train|verify|evaluat|benchmark|score|"
                    r"reliability|fast50|analysis|result|heldout|generation|aer-|progress", name.lower()):
                continue
            source = hashlib.sha256(p.relative_to(root).as_posix().encode()).hexdigest()
            item = {"source": source, "kind": kind, "state": "inventory-only", "rows": []}
            try:
                before = p.lstat()
                if not stat.S_ISREG(before.st_mode):
                    continue
                item["bytes"] = before.st_size
                if before.st_size > LIMIT:
                    item["state"] = "oversize"
                else:
                    with p.open("rb") as stream:
                        raw = stream.read(LIMIT + 1)
                    if len(raw) != before.st_size or p.stat().st_mtime_ns != before.st_mtime_ns:
                        item["state"] = "changing"
                    else:
                        item["sha256"] = hashlib.sha256(raw).hexdigest()
                        if kind in {"csv", "json"}:
                            item["rows"] = [summarize(d, model) for d in parse(raw, kind)]
                            item["state"] = "summary" if item["rows"] else "empty"
            except (OSError, ValueError, RecursionError, OverflowError, csv.Error):
                item["state"] = "unreadable-or-incomplete"
            records.append(item)
    return {"schema_version": 1, "files": records, "errors": errors}


def arguments(parser):
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--model", help="Apply one registry ID only to a homogeneous run tree")
    parser.add_argument("--output", type=Path, default=Path("qcenn-evidence.zip"))


def collect(args):
    from .cli import registry

    if args.model and args.model not in {m["id"] for m in registry()["models"]}:
        raise SystemExit("unknown model")
    if args.run_root.is_symlink() or not args.run_root.is_dir():
        raise SystemExit("expected a local run directory")
    if args.output.resolve().is_relative_to(args.run_root.resolve()):
        raise SystemExit("choose an output outside the run tree")
    report = inventory(args.run_root, args.model)
    body = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", body)
        z.writestr("SHA256SUMS", hashlib.sha256(body).hexdigest() + "  manifest.json\n")
    print(len(report["files"]), "files indexed, SHA256", digest(args.output))
    return 0 if report["files"] and not report["errors"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    return collect(parser.parse_args())
