"""Generate an offline HTML and CSV evaluation report from measured counts."""

import csv
import html
import io
import json
import sys
import time
from pathlib import Path

ARMS = [(6, "soft"), (7, "soft"), (8, "soft"), (8, "hard"), (8, "laya")]


def measured(root, w, arm):
    path = root / f"w{w}" / "results" / arm / "records.json"
    records = [r for r in json.loads(path.read_text()) if r["split"] == "official"]
    keys = {(r["workflow"], r["id"], r["question"]) for r in records}
    if len(keys) != 2000 or len(records) != 2000:
        raise ValueError(f"Incomplete official split in {path}")
    hits = ties = agree = cx = depth = 0
    bins = [[0, 0, 0] for _ in range(15)]
    for r in records:
        z = r["counts"]
        if sum(z) != 4096 or min(z) < 0 or r["resources"]["ops"]["measure"] != w:
            raise ValueError("Invalid shots or width")
        m = z.index(max(z)) if z.count(max(z)) == 1 else -1
        if m != r["mode"] or not 0 <= r["label"] < len(z):
            raise ValueError("Invalid mode or reference")
        t = r["teacher"]
        agree += int(m >= 0 and t.count(max(t)) == 1 and m == t.index(max(t)))
        hit = int(m == r["label"])
        hits += hit
        ties += m < 0
        conf = max(z) / 4096
        b = bins[min(14, int(conf * 15))]
        b[0] += 1
        b[1] += hit
        b[2] += conf
        cx += r["resources"]["ops"]["cx"]
        depth += r["resources"]["depth"]
    ece = sum(abs(h - c) for _, h, c in bins) / 2000
    return [
        f"{w}q {arm}",
        str(hits),
        f"{hits / 2000:.4f}",
        f"{agree / 2000:.4f}",
        f"{ece:.4f}",
        str(ties),
        f"{cx / 2000:.1f}",
        f"{depth / 2000:.2f}",
    ]


def table(rows):
    return (
        "<table>"
        + "".join(
            "<tr>" + "".join(f"<{tag}>{html.escape(v)}</{tag}>" for v in row) + "</tr>"
            for row, tag in [(r, "td" if i else "th") for i, r in enumerate(rows)]
        )
        + "</table>"
    )


def write(path, s):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(path)


def render(root, out, live=False):
    rows = [
        [
            "Model",
            "Correct",
            "Accuracy",
            "Laya match",
            "Raw ECE",
            "Ties",
            "Mean CX",
            "Depth",
        ]
    ]
    progress = []
    for w in (6, 7, 8):
        log = root / f"w{w}" / "test.log"
        lines = log.read_text().splitlines() if log.exists() else []
        progress.append(f"{w}q · " + (lines[-1] if lines else "Waiting for evaluation"))
    for w, arm in ARMS:
        if live and not (root / f"w{w}" / "results" / "summary.csv").is_file():
            continue
        rows.append(measured(root, w, arm))
    label = "RUNNING" if live else "EVALUATED"
    q = next((r for r in rows if r[0] == "7q soft"), None)
    acc, cal = (q[2], q[4]) if q else ("Pending", "Pending")
    refs = [
        ["Benchmark", "Jev 1.13.0", "Laya routed", "QCeNN 7q", "Interpretation"],
        [
            "Typed Decisions",
            "0.727",
            "0.766",
            acc,
            "2,000 decisions. Published scores rounded.",
        ],
        ["AG News · 4", "0.910", "0.950", "—", "Laya +4.0 percentage points"],
        ["DAIR Emotion · 6", "0.480", "0.595", "—", "Laya +11.5 percentage points"],
        ["Banking77", "0.870", "0.425", "—", "72 vs 77 labels. Different tasks."],
        [
            "ECE ↓",
            "0.246",
            "0.081",
            cal,
            "Laya calibrated. QCeNN raw. Protocols differ.",
        ],
        [
            "Median latency",
            "236–276 ms",
            "32.8 ms",
            "—",
            "API and T4 timings differ in setup.",
        ],
        [
            "Languages >3× chance",
            "Unreported",
            "45 / 51¹",
            "—",
            "Later multilingual rerun scored 48 of 51.",
        ],
        [
            "Access",
            "Closed API",
            "Apache 2.0",
            "Custom",
            "Commercial use of QCeNN requires a license.",
        ],
        [
            "Pricing",
            "$0.042 / 1M tokens",
            "Self-hosted",
            "Self-hosted",
            "Historical quote. Compute costs apply.",
        ],
    ]
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    write(out / "metrics.csv", buf.getvalue())
    refresh = '<meta http-equiv="refresh" content="5">' if live else ""
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QCeNN-Laya | Evaluation</title>
<style>body{{margin:3% auto;padding:0 3%;max-width:1060px;font:16px/1.5 system-ui;color:#162e46}}
b,a{{color:#006d65}}section{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{text-align:left;padding:9px;border-bottom:1px solid #d5e0e5;font-variant-numeric:tabular-nums}}
th{{background:#16334d;color:white}}section:first-of-type tr:nth-child(3){{background:#e2f5ef}}
p{{max-width:93ch}}small{{display:block;background:#edf5fa;padding:10px}}@media print{{body{{font-size:12px}}th,td{{font-size:10px;padding:5px}}}}</style>
<b>QCeNN-LAYA &nbsp; / &nbsp; 0.9.0 &nbsp; / &nbsp; {label}</b>
<h1>Low-qubit decision accuracy</h1>
<p>Each model answers five questions for each of 400 synthetic cases using 4,096 shots per question. Accuracy scores benchmark labels. Laya match scores agreement with cached teacher decisions.</p>
{("<small>" + html.escape(" | ".join(progress)) + "</small>") if live else ""}
<h2>Measured on Typed Decisions</h2><section>{table(rows)}</section>
<p>{("The seven-qubit accuracy differs from published Jev by " + format((float(acc) - 0.727) * 100, "+.2f") + " percentage points and from routed Laya by " + format((float(acc) - 0.766) * 100, "+.2f") + " points. These descriptive differences do not establish superiority.") if q else "Seven-qubit evaluation pending."}</p><p>Soft and hard use benchmark probabilities and labels respectively. The Laya pilot uses 24 teacher-labeled training cases per workflow versus 192 for the other models. Mean logical gate counts and depth include encoding. CX denotes controlled-X.</p>
<h2>Published benchmarks and the seven-qubit model</h2><section>{table(refs)}</section>
<p>¹ The <a href="https://huggingface.co/app2610/laya">earlier table</a> reports 45 of 51. The rerun and remaining published values come from the <a href="https://pypi.org/project/laya/0.4.14/">Laya 0.4.14 comparison</a>. Only the QCeNN column comes from this run. Dashes mark missing measurements. The published 0.735 describes teacher self-agreement. It is not an accuracy limit. No paired Jev predictions were available.</p>
<p>Raw expected calibration error uses 15 equal-width confidence bins and the largest sampled class fraction. Ties count as errors. Compare calibration only within this run. The published Laya score follows temperature fitting.</p>
<p>Classical fitting and input preparation precede fixed quantum gates and terminal measurements simulated on Aer CPU. The host pools counts. This experiment provides no hardware speed or quantum advantage claim. Evaluation and exact replay verification are separate checks.</p></html>"""
    write(out / "evaluation.html", body)
    if not live:
        print(buf.getvalue(), end="")
        print(out / "evaluation.html")


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=True, parents=True)
    if "--watch" in sys.argv:
        while not (out / "stop-monitor").exists():
            render(root, out, True)
            time.sleep(3)
    else:
        render(root, out)
