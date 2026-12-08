# QCeNN-32 V6.0 — reversible fixed-point integer hybrid

This research version is independent of V5.8. The V5.7 real-operand tile
probe motivated replacing high-shot overlap estimation with deterministic
encoded arithmetic. Its best five-bit, two-limb tile result was about
0.00828 relative RMSE. That result does not establish model-scale accuracy.

## Two different execution modes

1. **Direct measured accumulation (D60).** Reversible X/CX/CCX circuits
   accumulate signed digit products without measuring between terms. Input
   words are restored/unloaded and work ancillas must be clean at readout.
   The four-bit path uses an 11-bit accumulator (32 wires) and at most
   20 symmetric digit products per circuit; the five-bit path uses a
   10-bit accumulator (32 wires) and at most two products. These limits
   bound the worst-case signed sum, preventing modular wraparound.
2. **Measured integer table reuse (A/B/C and E/F/G/H).** Execute all
   225 four-bit or 961 five-bit symmetric signed digit pairs on the ideal
   Aer matrix-product-state simulator. Validate the entire measured table
   against the arithmetic truth table and fail on any discrepancy. Reuse
   the measured entries for quantized matrix contractions. The host
   performs table indexing, radix reconstruction and accumulation, which
   are classical operations, not fresh quantum circuits per coordinate.

Both use two balanced radix limbs with independent blockwise operand
scales. The effective signed integer ranges are [-112,112] (radix 15)
and [-480,480] (radix 31). Adaptive mode chooses four or five bits for
each operand-block pair using only the independently reconstructed
operand quantization errors, never teacher outputs or target dot values.
Selected model routes never substitute a native matrix product as their
output. Native arithmetic is used for explicitly labeled controls,
planning and error diagnostics. No physical QPU, speedup over BLAS,
fully coherent LLM or fully measured per-coordinate model is claimed.

## Eight experiments

| Case | Scope |
| --- | --- |
| A60-integer4 | Synthetic matrix, measured four-bit table, two limbs |
| B60-integer5 | Synthetic matrix, measured five-bit table, two limbs |
| C60-adaptive | Synthetic matrix, independent operand-based adaptive bits |
| D60-accumulator | Actual multi-product reversible circuits for both widths |
| E60-projection | Pinned Qwen3.5 layer-0 projection isolation |
| F60-mlp | Pinned Qwen3.5 layer-0 MLP integer routes, sampled gates |
| G60-recurrence | Pinned Qwen3.5 layer-0 recurrent integer dots, sampled remaining recurrent arithmetic |
| H60-full-layer | Every routed family in layer 0: integer dense/recurrence routes, V5.8 sampled remaining routes |

The kernel benchmarks use seeded synthetic matrices (including outliers).
E–H use the original pinned V3 pretrained-model checkpoint and token pair.
H uses five-bit two-limb encoding by default; change --integer-bits to
adaptive or 4 for explicit ablations in fresh directories. The table
is constructed per model run, not shared between processes or reused
from an unverified artifact. Default four shots per deterministic circuit
are for ideal simulator verification, not hardware noise tolerance.

## Resource accounting and gates

Plans distinguish sampled circuits/shots, measured integer table
circuits/shots and classical digit lookups. The total measured counts and
all integer operator lookup/output counts must match the plan. Direct
kernel circuits have a separate measured audit. Table reuse dramatically
reduces the number of fresh integer circuits but is **not** evidence of
quantum computational advantage. The remaining sampled routes may still
dominate runtime and shot cost.

The hidden RMSE gate is <=0.05 against both expectation and teacher,
output relative logit RMSE <=0.05, teacher top-1 agreement >=0.95 and
teacher NLL increase <=0.05. Isolation completions and kernel completions
do not establish full-scope model quality. A full-layer pass is only a
hybrid diagnostic pass. Independent held-out evaluation requires at least
100 predictions. Expansion 1 -> 2 -> 4 -> 8 -> 12 -> 16 -> 24 requires
compatible passing V6.0 predecessor reports. This version does not claim
that every multiplication was executed as an independent measured MAC.

## QLM2

Run in a clean main checkout using the existing working environment.
If V5.8 is running, create a separate worktree from origin/main instead
of modifying the active experiment's sources. Make the pinned results
checkpoint accessible in that worktree. V6.0 hybrid replay is intentionally
disabled; use a fresh output directory for each run.

    "$PY" -m pytest -v tests/test_qcenn32_v60.py

Four CPU-only kernel experiments (32 free allocated logical CPUs):

    "$PY" experiments/launch_qcenn32_v60.py --root results/qcenn32-v60-kernels --cases A60-integer4 B60-integer5 C60-adaptive D60-accumulator --cpus 32 --threads-per-job 8

All eight experiments (example only: four free allocated GPUs and 128
free allocated logical CPUs):

    "$PY" experiments/launch_qcenn32_v60.py --root results/qcenn32-v60-prefix1 --gpus 0,1,2,3 --cpus 128 --threads-per-job 16

The GPU assignments above are illustrative. Select actual authorized free
GPU UUIDs/indices. An outer taskset/cgroup or --cpu-offset is needed to
exclude other active jobs. The launcher can run model jobs on CPU with
--model-device cpu, subject to availability and runtime; it queues jobs
when fewer slots are available. Each case is planned before execution.
The matrix jobs do not reserve GPUs.

    "$PY" experiments/launch_qcenn32_v60.py --root results/qcenn32-v60-prefix1 --report-only

If H60 passes both hidden/output gates, replicate with another seed and
then use --cases H60-full-layer --prefix-layers 2 --prior-root
results/qcenn32-v60-prefix1, reviewing resource budgets first. Maintain
V5.8 as the measured-overlap comparison baseline. Direct matrix-scale
per-coordinate quantum execution and broader coherent arithmetic lowering
remain research tasks beyond this hybrid implementation.
