# V6.3.1 — exact bit-level reversible workspace compression

V6.3.1 keeps the frozen V6.3 restricted graph, local fixed-point arithmetic,
packed inputs, and output ordering. It does not retrain, re-slice or tune on
the evaluation cases. The new compiler folds static bits and identity aliases
in local scalar tables, prunes only dead output cones, allocates individual
bit slots, and applies inverse Boolean computations to release dead
intermediates. Missing ancestor controls may be coherently recomputed within
an explicit per-erase budget. Output copy followed by the reverse schedule
cleans every temporary register. The scheduler is heuristic, not optimal.
The 32-qubit cap remains strict; a blocked plan is a valid research result,
not evidence of full-model compilation.

Use the saved V6.3 basis-pass directory, including spec.json, scales.json and
report.json. The runner verifies the two artifact hashes, restores frozen
scales, recalculates packed input reference outputs and reports the old
segment-80 resource plan for a like-for-like comparison. It does not need
to reload the 0.8B backbone. The reference report is an experiment artifact,
not a new independent verification of the original V6.2.2 weight-file hash.
No whole-model output lookup is used in compilation.

## LRZ

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v631.py
    "$PY" experiments/run_qcenn32_v631.py \
      --reference-run results/qcenn32-v63-v622-basis \
      --engine plan --max-qubits 32 --max-gates 2000000 \
      --output-dir results/qcenn32-v631-plan32

The report contains all cleanup-budget trials and the narrowest plan within
the gate cap. If blocked by width, use the actual reported width as a
diagnostic cap in a NEW output directory, first with --engine basis.
For --engine aer --phase-witness, add one qubit for the branch selector,
and allow at least twice the planned gate count plus encoding/readout.
Actual Aer runtime remains unknown. The echo control (no output Z) must
yield 0 and the interference circuit must yield 1. Generation counts and
phase/echo counts are separate; an interference failure returns exit 2
without erasing the generation pass evidence. No unmeasured phase claim.
Optional --exhaustive-basis checks all inputs up to 12 bits; this may be slow.

The full-width 24-layer 32-qubit model remains unimplemented. This is exact
compression of a restricted two-layer trained-derived graph, not preservation
of all Qwen weights, actual physical QPU execution or a quality claim.
