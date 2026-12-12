"""Generate 64 ordered pairs or evaluate the eight untouched test combinations."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random

from run_qcenn_v700 import sha, write
from run_qcenn_v800 import generate, restore

COLORS = "red blue green yellow black white pink orange".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--animals", action="store_true")
    args = parser.parse_args()
    words = "cat dog bird fish frog bear lion horse".split() if args.animals else COLORS
    pairs = [dict(instruction=f"Repeat these two words in order: {a} {b}", response=f"{a} {b}")
             for a, b in itertools.product(words, repeat=2)]
    if not args.run:
        for row in pairs:
            print(json.dumps(row))
        return
    report = json.loads((args.run / "training.json").read_text())
    digest = hashlib.sha256("".join(json.dumps(r)+"\n" for r in pairs).encode()).hexdigest()
    settings = report["args"]
    if report["dataset_sha256"] != digest or (settings["examples"], settings["validation"]) != (48, 8):
        raise ValueError("Expected the V8 pairs file and 48 train, 8 validation, 8 test")
    random.Random(settings["seed"]).shuffle(pairs)
    model, tok = restore(args.run, "cpu")
    args.engine, args.new_tokens = "exact", 8
    for row in pairs[56:]:
        r = generate(model, tok, row["instruction"], args)
        row.update(text=r["text"], eos=r["finish"] == "eos",
                   match=r["text"] == row["response"] and r["finish"] == "eos")
        print(row["response"], repr(r["text"]), row["match"])
    hits = sum(row["match"] for row in pairs[56:])
    write(args.run / "pairs-test.json", dict(engine="exact", correct=hits, total=8, rows=pairs[56:],
                                             checkpoint_sha256=sha(args.run / "candidate.pt")))
    print("ORDERED_PAIRS", hits, 8)


if __name__ == "__main__":
    main()
