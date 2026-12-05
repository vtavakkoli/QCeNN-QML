# V4.1 scale-aware coherent decoder

V4's first actual V3-slice runs returned zero encoded embeddings and
all-zero logits at both 3 and 4 bits. Gate verification passed, but the
network was degenerate. V4.1 separates correctness of reversible execution
from numerical fidelity and input/output discrimination.

## Changes

- Offline per-register signed scale calibrated on disjoint token pairs.
  Raw token IDs and selector flags use exact unsigned codes. All logits
  and comparisons in each argmax share a scale; generated token embeddings
  are loaded from a static in-circuit table.
- Independent floating reference to the same reduced architecture. It
  retains the V3-inspired Q/K quantizer; its other scalar operations are
  unrounded. This is **not the original full 0.8B model**.
- Optional selection of hidden coordinates by variance of calibration
  embeddings only; default retains the exact original first coordinates.
- Validation-only search over scale headroom and calibration percentiles.
  Test cases include the original failed inputs and disjoint random token
  pairs. Random token pairs are diagnostic, not language benchmarks.
- A quality gate checks nonzero encodings/logits, distinct output sequences,
  and numerical agreement with the floating slice. Default diagnostic
  thresholds: >=75% token agreement, <=50% relative logit RMSE. These
  are preliminary engineering thresholds, not a publication claim.
- Exact Boolean Möbius synthesis of local scalar truth tables; use ANF
  or minterms depending on gate count. Complexity still grows exponentially
  with bits; this is not yet a full arithmetic circuit synthesizer.
- Static checkpoint segments compute, copy live-outs, and uncompute local
  work; all boundary registers are retained until final reversal. This
  reduces workspace at additional gate cost, without intermediate
  measurement/reset or host activation reconstruction.
- Quality failure is reported separately (exit code 2). Basis verification
  never promotes a failed quality gate. Optional full phase witness is
  resource limited and may be expensive.

## LRZ

From the repository root with PY set to the existing venv Python:

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcoherent_v41.py

First use the inexpensive numerical engine, which performs no gate execution:

    "$PY" -u scripts/run_qcoherent_v41.py \
      --source v3-slice --engine numerical --v3-dir results/qcenn24-qmemory-v3 \
      --bits 4 --generate 2 --tune --device cpu --threads 16 \
      --output-dir results/qcoherent-v41-4bit-numerical

For an independent coordinate-selection experiment, repeat with
--coordinate-mode variance and a fresh output directory. For five bits,
repeat with --bits 5. Treat these as separate exploratory studies; do not
select the reported held-out result to claim confirmatory performance.
For confirmatory comparisons, freeze settings and use a new seed.

For the same settings, rerun with --engine basis and a fresh output
directory. The compiler builds only if the numerical gate passes unless
--verify-even-if-quality-fails is explicitly supplied. Exact plan and
budget checks precede gate allocation. Use --engine plan to inspect width
and gate count without allocation. --segment-nodes 0 disables workspace
checkpointing but retains optimized Boolean synthesis.

The results archive contains the spec, frozen scales, calibration/validation
and test identities, quality checks, and case-level results. Gate proof
uses the graph's scaled-code interpreter, independent floating graph parity
is checked separately. Neither proves equality to full V3. Aer MPS mode
adds a full-circuit phase witness only; no physical QPU result is claimed.

The full pretrained model's representation remains unsolved; direct
basis-register recurrent memory still requires millions of logical qubits.
No full-size pretrained conversion or HF release of V4 is justified yet.
