"""Synthetic wiring test only. Scores have no scientific meaning."""

from bench import *
import tempfile

with tempfile.TemporaryDirectory() as d:
    for i, (name, k) in enumerate(
        [("ag", 4), ("emotion", 6), ("bank", 77), ("massive-en-US", 20)]
    ):
        sample = [(f"example {j} word {j % k}", j % k) for j in range(500)]
        r = task_run(name, (sample.copy(), sample), Path(d))
        assert r["n"] == (100 if k == 20 else 400) and r["cx"] == 126 * (1 + 3 * k)
        print("PASS synthetic", name, k, flush=True)
