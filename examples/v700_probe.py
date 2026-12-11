"""Controlled recall and failure probes for the V7.0 definitions experiment."""
import argparse
from pathlib import Path

import torch

from run_qcenn_v700 import generate, restore, sha, write
from v680_definitions import DEFINITIONS


UNSEEN = ["a neutrino", "a positron", "a muon", "a gluon", "an isotope", "an ion", "a boson", "a fermion"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=["aer", "exact"], default="aer")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument("--new-tokens", type=int, default=24)
    a = parser.parse_args()
    if min(a.threads, a.shots, a.new_tokens) < 1:
        parser.error("Provide positive sizes")
    torch.set_num_threads(a.threads)
    model, tok = restore(a.run, a.device)
    samples = []
    for key in [*DEFINITIONS, *UNSEEN]:
        prompt = f"Explain {key} in one short sentence."
        result = generate(model, tok, prompt, a)
        if key in DEFINITIONS:
            result["reference"] = DEFINITIONS[key]
            result["exact_match"] = result["text"] == DEFINITIONS[key]
        else:
            result["repeated_known_definition"] = result["text"] in DEFINITIONS.values()
        print(key, repr(result["text"]), flush=True)
        samples.append(result)
    matches = sum(s.get("exact_match", False) for s in samples)
    repeated = sum(s.get("repeated_known_definition", False) for s in samples)
    write(a.output, dict(args=vars(a), full_circuit=a.engine == "aer",
                         checkpoint_sha256=sha(a.run / "candidate.pt"),
                         known_matches=matches, known_total=len(DEFINITIONS),
                         unseen_repeating_known=repeated, unseen_total=len(UNSEEN), samples=samples))
    print("KNOWN_EXACT", matches, len(DEFINITIONS), "UNSEEN_REPEATING_KNOWN", repeated, len(UNSEEN))


if __name__ == "__main__":
    main()
