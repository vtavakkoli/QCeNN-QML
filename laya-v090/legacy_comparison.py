"""Recompute the original model's agreement with the cached Laya modes."""
import json
from pathlib import Path
import numpy as np

def load(path):
    return json.loads(Path(path).read_text())

old = load("legacy/official.json")
teacher = load("official-teacher.json")
new = {(r["id"], r["question"]): r for r in load("verified/w7/results/soft/records.json")
       if r["split"] == "official"}
assert len(new) == len(old) == 2000
matched = 0
for row in old:
    key = row["case"], row["question"]
    assert row["label"] == new[key]["label"]
    target = np.asarray(teacher[key[0]][key[1]])
    assert len(target) == len(row["observed"])
    matched += int((target == target.max()).sum() == 1 and row["measured"] == target.argmax())
print(f"Legacy teacher agreement {matched}/2000 = {matched / 2000:.2%}")
