"""Build the research index, model sheets, result ledger and vector figures."""
import argparse
import json
from pathlib import Path
import shlex
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ['Executive Summary', 'Scientific Motivation', 'Research Hypothesis', 'Relationship to Previous Models', 'Mathematical Foundations', 'Architecture', 'Quantum Circuit Design', 'Classical and Quantum Component Boundaries', 'Training Methodology', 'Inference and Generation', 'Dataset and Experimental Configuration', 'Installation and Dependencies', 'Local Execution', 'LRZ and HPC Execution', 'Benchmark Commands', 'Experimental Results', 'Classical Baseline Comparison', 'Computational Complexity and Resource Requirements', 'Ablation Studies', 'Scientific Limitations and Failure Cases', 'Reproducibility', 'Checkpoint Export and Deployment', 'Hugging Face and Zenodo Availability', 'Future Research Directions', 'References']
TITLES = {
    "A": "Memory and classification",
    "B": "Attention and transformer replacement",
    "C": "QCeNN-32 and arithmetic",
    "D": "Laya and typed decisions",
    "E": "Language models",
    "F": "Generation and diffusion",
}
QUESTIONS = {
    "A": "Does the encoding preserve useful information after conditioning on accepted outcomes?",
    "B": "How much operator error survives composition into predictions at a fixed context?",
    "C": "Can the proposed representation reduce resource costs while retaining the reference outputs?",
    "D": "Do valid decisions still track the teacher and ground truth on unseen cases?",
    "E": "Can the converted component preserve token probabilities as the prefix grows?",
    "F": "Does prompt conditioning improve held-out generation beyond the simplest matched control?",
}
COSTS = {
    "A": "Charge data loading, each memory query and rejected shots. Retained memory and total allocated wires differ.",
    "B": "Report the number of substituted operations, context, host work and compilation costs separately.",
    "C": "Count scratch space, uncomputation and repeated block calls. A width limit applies only to its declared circuit.",
    "D": "Count shots per field and decisions per case. Include legal-label decoding and feature preparation.",
    "E": "Count circuit calls per prefix and emitted token, plus any remaining decoder passes.",
    "F": "Count candidates, positions, refinement rounds and shots separately. Contraction cost depends on factorization.",
}


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def table(head, rows):
    def line(items):
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in items) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)])


def summary(row):
    m = row["metrics"]
    if "observation" in m:
        return m["observation"]
    if "native" in m and isinstance(m.get("final"), dict) and "correct" in m["final"]:
        return " · ".join(f"{n} {m[n]['correct']}/{m[n]['n']}" for n in ("native", "final"))
    if "correct" in m and isinstance(m["correct"], dict):
        return " · ".join(f"{n} {m['correct'][n]}/{m['n']}" for n in ("qwen", "hybrid"))
    if "novel" in m:
        return ", ".join(f"{k} {v['correct']}/{v['total']}" for k, v in m.items() if "correct" in v)
    if "measured_nll" in m and "candidate_nll" in m:
        return f"ΔNLL {m['measured_nll']-m['candidate_nll']:+.5f} on {m['predictions']} predictions"
    if "final" in m and "tokens" in m:
        return f"NLL {m['final']['nll']:.4f} over {m['tokens']} tokens"
    if all(k in m for k in ("accuracy", "correct", "n")) and isinstance(m["correct"], int):
        return f"{m['accuracy']:.2%} ({m['correct']:,}/{m['n']:,})"
    if "accuracy" in m and "decisions" in m:
        return f"{m['accuracy']:.1%} on {m['decisions']} decisions"
    if "beam" in m:
        return " · ".join(f"{n} {m[n]['correct']}/{m[n]['total']}" for n in ("beam", "paraphrase"))
    if "worst_tv" in m:
        return f"max TV {m['worst_tv']:.3g} over {m['checks']} checks"
    if "recurrent" in m:
        return f"Mean accuracy {m['recurrent']['accuracy_mean']:.1%} across two seeds"
    if "test" in m and "accuracy" in m["test"]:
        return f"Test accuracy {m['test']['accuracy']:.1%}"
    if "student_exact" in m:
        return f"Bucket NLL {m['student_exact']['nll']:.4f}"
    if isinstance(m.get("piqa"), dict):
        return " · ".join(f"{n} {x['correct']['quantum']}/{x['n']}" for n, x in m.items())
    if "standard_letters" in m:
        return f"Letters eligible {m['standard_letters']['eligible']}/{m['standard_letters']['questions']}"
    if m and all(isinstance(v, dict) and 'exact_rate' in v for v in m.values()):
        return ", ".join(f"{k} {x['exact_rate']:.1%}" for k, x in m.items())
    scalars = [f"{k} {v:.5g}" for k, v in m.items() if type(v) in (float, int)]
    return ", ".join(scalars[:3]) or row.get("status") or "See record"


def card(m, models, rows):
    key, family = m["id"], m["family"]
    def peers(field):
        return ", ".join(f"[{i}](../../../{models[i]['documentation']})" for i in m[field]) or "none recorded"
    def refs(field):
        return ", ".join(f"[{Path(i).name}](../../../{i})" for i in m[field])
    protocol = f"[Original protocol](../../../{m['protocol']})"
    cmds = m["commands"]
    step = next((k for k in ("generate", "evaluate", "verify") if k in cmds), None)
    demo = (f"```bash\nqcenn describe --model {key}\nqcenn {step} --model {key} --dry-run\n```"
            if step else "Historical reference only. The active study driver rejects this track.")
    commands = table(["Action", "Original entry point · append protocol options"],
                     [(k, "`"+shlex.join(v)+"`") for k, v in cmds.items()]) if cmds else "No active launcher."
    data = table(["Record", "Panel", "Observed summary", "Evidence", "Gate or status"],
                 [(f"[{r['id']}](../../results/ledger.md#{r['id']})", r["protocol"], summary(r),
                   r["classification"], r.get("status") or str(r["quality_gate"] if r["quality_gate"] is not None else "—"))
                  for r in rows]) if rows else "No independent result attached here. Treat any protocol examples as historical until reconciled."
    host = m["backbone"] or "No pretrained runtime backbone specified"
    teacher = m["teacher"] or "No teacher specified"
    outlets = []
    if m["hugging_face"]:
        url = "https://huggingface.co/" + m["hugging_face"] + "/tree/" + m["hub_revision"]
        outlets.append(f"[{m['hugging_face']}]({url})")
    if m["zenodo_doi"]:
        outlets.append(f"[Archived release](https://doi.org/{m['zenodo_doi']})")
    contents = [
        f"{m['objective']}. **{m['implementation_status']}** · {m['validation_status']}.",
        QUESTIONS[family],
        f"Test whether this design can {m['objective'][0].lower()+m['objective'][1:]} under the [comparison protocol](../../benchmarks/references.md).",
        f"Predecessors — {peers('predecessors')}. Related successors — {peers('successors')}.",
        "$$\n" + m["equation"] + "\n$$\n\nRead this relation within the scope of the "+protocol+".",
        f"**{m['architecture']}** · {refs('implementation')}. [Architecture diagrams](../../architecture/atlas.md).",
        f"Logical qubits — {m['logical_qubits']}. Execution options — {m['circuit_execution']}. See the {protocol} for register and operator scope.",
        f"{m['classical_dependencies']}\n\nRuntime — {host}. Teacher — {teacher}.",
        m["training"],
        f"{m['generation']}. Encoding — {m['tokenizer'] or 'No text tokenizer required'}.",
        ", ".join(m["datasets"]) + ". Use the split and selection policy in the " + protocol + ".",
        "[Install the checkout](../../getting-started/setup.md). Check the original runner for optional dependencies.",
        demo,
        f"[Allocate a fresh run directory](../../infrastructure/lrz.md) for `{key}`. Preserve the runner’s seed and device options.",
        " · ".join(m["benchmarks"]) + ".\n\n" + commands + "\n\nUse the " + protocol + " for required paths and arguments. Pytest verifies code only.",
        data,
        m["baseline"] + " [Reference definitions](../../benchmarks/references.md).",
        COSTS[family],
        f"Control design — {m['baseline']} Use identical evaluation IDs and disclose budget differences. Only linked records count as completed comparisons.",
        m["limitations"],
        f"Regression coverage — {refs('tests')}. [Record hashes, split IDs and budgets](../../reproducibility/evidence.md).",
        f"{m['checkpoint']}. [Distribution and offline checks](../../deployment/distribution.md).",
        " · ".join(outlets) or "No independently identified release for this identifier.",
        "Retain the archived scope and trace any reuse to the original study." if not cmds else
        "Repeat the stated comparison on a fresh split with uncertainty and a full cost breakdown before extending the claim.",
        protocol + " · [Attribution and citation](../../../NOTICE.md) · [Research license](../../../LICENSE).",
    ]
    title = f"# {m['name']} · {key}\n\n[Model index](../../README.md) / {TITLES[family]} · [Registry](../../../configs/model-registry.json)"
    return title + "".join(f"\n\n## {i}. {label}\n\n{value}" for i, (label, value) in
                            enumerate(zip(SECTIONS, contents, strict=True), 1)) + "\n"

def figures(records):
    # Use the original report values. SVG text remains selectable.
    def plot(title, subtitle, series, unit, source):
        height = 145 + 38 * len(series)
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" role="img">',
               f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="#f3f7fa"/>',
               '<g font-family="DejaVu Sans, sans-serif" fill="#163048" font-size="15">',
               f'<text x="24" y="36" font-size="22" font-weight="bold">{escape(title)}</text>',
               f'<text x="24" y="65">{escape(subtitle)}</text>']
        for i, (label, a, b) in enumerate(series):
            y = 88 + 38*i
            out.append(f'<text x="24" y="{y+14}">{escape(label)}</text>')
            for x, val, scale, color in [(201, a, 1, "#126983"), (550, b, 2, "#a24a17")]:
                width = 224 * val / max(r[scale] for r in series)
                out.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="18" rx="3" fill="{color}"/>')
                out.append(f'<text x="{x+236}" y="{y+15}">{val:.5g}</text>')
        out.extend([f'<text x="24" y="{height-37}">{escape(unit)}</text>',
                    f'<text x="24" y="{height-13}" font-size="13">{escape(source)}</text>', '</g>', '</svg>'])
        return "\n".join(out) + "\n"
    panels = []
    for key in ("exp-149", "exp-150"):
        r = records[key]
        m = r["metrics"]
        panels.append((str(m["steps"])+" updates", m["validation_nll"], 100*m["mean_reference_probability"]))
    yield "definitions", plot("V8.0 · definition learning across two training budgets",
                              "Exact simulation · 116 training and 12 validation questions on eight familiar facts",
                              panels, "Left (blue) · validation NLL in nats           Right (rust) · whole-reference probability (%)",
                              "Separate scales from zero. Source · historical exp-149 and exp-150. No open-domain accuracy claim.")
    panels = []
    for i in range(18, 25):
        r = records[f"exp-{i:03d}"]
        m = r["metrics"]
        panels.append((r["protocol"], r["shots"]/1e9, abs(m["measured_nll"]-m["candidate_nll"])))
    yield "precision", plot("V5.6 · shot cost and absolute NLL error",
                           "Measured hybrid arithmetic · one prediction per configuration · all seven quality gates failed",
                           panels, "Left (blue) · billion shots                            Right (rust) · absolute NLL difference in nats",
                           "Individual scales from zero to column maximum. Source · experiments.json, exp-018 through exp-024.")
    panels = []
    for i in (13, 14, 87, 88):
        r = records[f"exp-{i:03d}"]
        c = r["metrics"]["correct"]
        panels.append((r["protocol"], c["qwen"], c["hybrid"]))
    yield "paired", plot("V8.8 · paired decisions in two checkpoint records",
                       "350 questions per row · Qwen proposals and exact simulator scoring · compare only within a row",
                       panels, "Left (blue) · Qwen correct                            Right (rust) · hybrid correct",
                       "Both axes start at zero. Source · experiments.json, exp-013, exp-014, exp-087 and exp-088.")


def render():
    registry = load("configs/model-registry.json")
    models = {m["id"]: m for m in registry["models"]}
    records = {r["id"]: r for r in load("results/summaries/experiments.json")["experiments"]}
    sources = load("evidence/manifests/sources.json")["sources"]
    index = ["# Research library",
             "[Overview](../README.md) · [Install](getting-started/setup.md) · [Architecture atlas](architecture/atlas.md) · [LRZ](infrastructure/lrz.md)",
             "[Model comparison](models/comparison.md) · [Benchmark protocols](benchmarks/protocols.md) · [Classical controls](benchmarks/references.md) · [Results](results/ledger.md)",
             "[Evidence](reproducibility/evidence.md) · [Distribution](deployment/distribution.md) · [Repository audit](development/repository-audit.md) · [Migration](development/migration-guide.md) · [Consolidation](development/consolidation-report.md)",
             "[QCeNN-Laya quick start](getting-started/laya.md) · [Typed Decisions](../laya-v090/README.md) · [Text benchmarks](../laya-bench/TEXT8.md) · [Structured pilot](benchmarks/laya-v0.8.md)",
             "Generated from the [registry](../configs/model-registry.json). Each model links to its original study instructions. An unlinked result means no record was reconciled in this ledger."]
    matrix = ["# Architecture comparison", "Width refers to the stated circuit or slice. The execution column lists supported methods. Only individual records establish what actually ran. A blank result is an evidence gap. See [protocol differences](../benchmarks/protocols.md)."]
    for f, name in TITLES.items():
        group, comparison = [], []
        for key, m in models.items():
            if m["family"] != f:
                continue
            rows = [records[e.split("#")[1]] for e in m["evidence"]]
            ref = m["documentation"].removeprefix("docs/")
            group.append([f"[{key}]({ref})", m["name"], m["implementation_status"], m["validation_status"]])
            comparison.append([f"[{key}]({ref.removeprefix('models/')})", m["architecture"] + " · " + m["objective"],
                               m["logical_qubits"], m["classical_dependencies"], m["circuit_execution"],
                               m["generation"], m["validation_status"], ", ".join(
                                   f"[{r['id']}](../results/ledger.md#{r['id']})" for r in rows) or "—"])
            yield m["documentation"], card(m, models, rows)
        index += [f"## {f} · {name}", table(["ID", "Scope", "Implementation", "Validation"], group)]
        matrix += [f"## {name}", table(["Study", "Architecture and scope", "Qubits", "Classical dependencies",
                                        "Execution", "Generation", "Evidence status", "Results"], comparison)]
    yield "docs/README.md", "\n\n".join(index)+"\n"
    yield "docs/models/comparison.md", "\n\n".join(matrix)+"\n"
    ledger = ["# Experimental ledger",
              "[Full numerical records](../../results/summaries/experiments.json) · [Source hashes](../../evidence/manifests/sources.json) · [Evidence rules](../reproducibility/evidence.md)",
              "Rows are individual observations, including interim snapshots and repeated studies. Do not count them as independent replications. Private archive names identify sources retained by their owner.",
              "![V5.6 cost and quality by configuration](precision.svg)", "![V8.8 paired scoring](paired.svg)"]
    for key, row in records.items():
        src = row["source"]
        url = sources.get(src, {}).get("url")
        if src.startswith("https://"):
            url = src
        elif src.startswith(("evidence/", "results/", "laya-bench/", "laya-v090/")):
            url = "../../"+src
        label = f"[{src}]({url})" if url else f"`{src}`"
        m = models[row["model_id"]]
        ledger.extend([f"## {key}", f"[{m['id']}](../../{m['documentation']}) · {row['protocol']} · {row['execution_mode']} · {row['classification']}",
                       f"{summary(row)} · {row.get('status') or 'status unavailable'}",
                       "Source — " + label + (" · `"+row["member"]+"`" if row["member"] else "")])
    yield "docs/results/ledger.md", "\n\n".join(ledger)+"\n"
    for name, body in figures(records):
        yield "docs/results/"+name+".svg", body


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    for path, body in render():
        output = ROOT / path
        if check:
            if not output.exists() or output.read_text(encoding="utf-8") != body:
                raise SystemExit("Stale generated file: " + path)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(body, encoding="utf-8")
