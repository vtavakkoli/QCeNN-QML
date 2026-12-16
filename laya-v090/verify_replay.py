"""Check the replay against all five saved runs, without assuming identical float serialization."""
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
mismatches = 0
for width in (6, 7, 8):
    results = Path(f"w{width}/results")
    with (root / results / "summary.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "official" and row["metric"] in ("mode_accuracy", "teacher_agreement"):
                print(width, row["arm"], row["metric"], f'{float(row["mean"]):.2%}')
    for arm in (("soft", "hard", "laya") if width == 8 else ("soft",)):
        relative = results / arm / "records.json"
        reference = json.loads((Path("verified") / relative).read_text())
        replay = json.loads((root / relative).read_text())
        if len(reference) != 3200 or len(replay) != 3200:
            raise SystemExit(f"Incomplete records in {relative}")
        fields = ("workflow", "id", "question", "split", "label", "counts", "mode", "seed")
        diff = sum(any(a[k] != b[k] for k in fields) for a, b in zip(reference, replay))
        print(relative, diff, "different records")
        mismatches += diff
if mismatches:
    raise SystemExit(f"{mismatches} mismatches. Inspect platform, numeric libraries and Aer version.")
print("REPLAY_MATCH: 16000 decisions. This checks reproducibility only.")
