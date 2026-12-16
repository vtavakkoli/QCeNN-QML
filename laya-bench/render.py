"""Rebuild comparison and compact terminal reports without retraining."""

import csv, json, sys, tempfile
from pathlib import Path

tasks = {
    "typed": ("Typed Decisions", 0.727, 0.766),
    "ag": ("AG News", 0.910, 0.950),
    "emotion": ("DAIR Emotion", 0.480, 0.595),
    "bank": ("Banking77", 0.870, 0.425),
}


def write(path, lines):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write("\n".join(lines) + "\n")
    Path(f.name).replace(path)


def render(out):
    out = Path(out)
    with (out / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {r["task"]: r for r in rows}
    if len(data) != len(rows):
        raise ValueError("Duplicate task in CSV")
    langs = sorted(k for k in data if k.startswith("massive-"))
    meta = out / "platform.json"
    requested = set(
        json.loads(meta.read_text())["tasks"] if meta.exists() else [*tasks, "massive"]
    )
    expected = sum(51 if k == "massive" else 1 for k in requested)
    for name, r in data.items():
        n = int(r["n"])
        if (
            n != (100 if name in langs else 2000 if name == "typed" else 400)
            or abs(float(r["accuracy"]) - int(r["correct"]) / n) > 1e-8
        ):
            raise ValueError("Inconsistent decision counts for " + name)
    t = data.get("typed")
    status = "PARTIAL"
    if len(data) == expected and all(
        (len(langs) == 51 if k == "massive" else k in data) for k in requested
    ):
        status = "ALL ROWS PRESENT"
    if t and int(t["replay_differences"]):
        status = "REPLAY MISMATCH"
    title = f"QCeNN-Laya 7q | {status} | {len(data)}/{expected} rows"
    table = [("Metric", "Jev", "Laya", "7q")]
    for key, (label, j, l) in tasks.items():
        table.append(
            (
                label,
                f"{j:.3f}",
                f"{l:.3f}",
                f"{float(data[key]['accuracy']):.4f}" if key in data else "—",
            )
        )

    def fmt(key, spec=".4f"):
        return format(float(t[key]), spec) if t else "—"

    passed = sum(float(data[k]["accuracy"]) > 0.15 for k in langs)
    hits = sum(int(data[k]["correct"]) for k in langs)
    table.extend(
        [
            ("ECE scaled*", "0.246", "0.081", fmt("scaled_ece")),
            ("p50 ms*", "236–276", "32.8", fmt("p50_ms", ".2f")),
            ("Locales >15%*", "—", "45/51", f"{passed}/{len(langs)}" if langs else "—"),
            ("Weights", "Closed API", "Apache 2.0", "Custom"),
            ("Cost / 1M tokens", "$0.042", "Self-hosted", "Self-hosted"),
        ]
    )
    summary = [title, ""] + ["{:<18} {:>11} {:>12} {:>12}".format(*r) for r in table]
    md = [
        "# " + title,
        "",
        "Only Typed Decisions uses the released checkpoint. The other models were trained separately. Scores are fractions.",
        "",
    ]
    for i, r in enumerate(table):
        md.append("| " + " | ".join(r) + " |")
        if not i:
            md.append("|---|---:|---:|---:|")
    details = []
    if t:
        details.extend(
            [
                f"Typed ECE {fmt('raw_ece')} → {fmt('scaled_ece')}   |   p95 {fmt('p95_ms', '.2f')} ms",
                f"Teacher match {fmt('teacher_match', '.2%')}   |   Replay differences {t['replay_differences']}",
                f"Typed checkpoint {int(t['checkpoint_bytes']):,} bytes   |   Ties {t['ties']}",
            ]
        )
    if langs:
        details.append(
            f"MASSIVE {hits}/{100 * len(langs)} correct ({hits / (100 * len(langs)):.2%})"
        )
        details.append(
            f"Locales above 15%: {passed}   |   At or below: {len(langs) - passed}"
        )
    summary += [
        "",
        *details,
        "",
        "* Different protocols. One 7q model per locale.",
        "Costs exclude infrastructure. See report.md for details.",
    ]
    md += (
        [""]
        + ["- " + v for v in details]
        + [
            "",
            "## Measured task results",
            "",
            "|Task|Correct / total|Raw ECE|Scaled ECE|Temperature|Ties|Checkpoint bytes|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in tasks:
        if k in data:
            r = data[k]
            md.append(
                f"|{tasks[k][0]}|{r['correct']}/{r['n']}|{float(r['raw_ece']):.4f}|{float(r['scaled_ece']):.4f}|{float(r['temperature']):.4f}|{r['ties']}|{r['checkpoint_bytes']}|"
            )
    md += [
        "",
        "## Comparison limits",
        "",
        "Jev 1.13.0 and routed Laya are published references. The Jev Banking result uses 72 labels versus 77 for the other systems. ECE compares different calibration protocols. The 7q ECE row uses Typed Decisions after classical temperature scaling. Timing compares separate hardware and API setups. Self-hosting incurs compute costs. The Jev price is historical. No bill or energy use was measured. QCeNN requires a separate paid commercial license.",
        "",
        "The [earlier table](https://huggingface.co/app2610/laya) lists 45/51. The [Laya rerun](https://pypi.org/project/laya/0.4.14/) reports 48/51. QCeNN uses one trained classifier per locale. The threshold is strictly above three times uniform chance on 20 intents. Row completeness is separate from the launcher exit status.",
    ]
    if langs:
        md += [
            "",
            "## MASSIVE by locale",
            "",
            "|Locale|Accuracy|Above 15%|Raw ECE|Scaled ECE|",
            "|---|---:|---|---:|---:|",
        ]
        for k in sorted(langs, key=lambda k: (-float(data[k]["accuracy"]), k)):
            r = data[k]
            a = float(r["accuracy"])
            md.append(
                f"|{k[8:]}|{a:.0%}|{'Yes' if a > 0.15 else 'No'}|{float(r['raw_ece']):.4f}|{float(r['scaled_ece']):.4f}|"
            )
    write(out / "summary.txt", summary)
    write(out / "report.md", md)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    render(path)
    print((path / "summary.txt").read_text())
