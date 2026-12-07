# V5.6 — targeted measured precision and gated expansion

V5.5 M-block256-uniform16k passed one final-output diagnostic (relative
logit RMSE 0.041989, one matching teacher prediction), but its layer-0
hidden-state relative RMSE was 0.240870 against a 0.05 gate. This is not a
successful layer replacement or a generalization result. V5.6 makes
both gates mandatory in the reported quality status.

The V5.5 local operator errors motivate the next ablations: output and
MLP-down projections, small adapter overlaps, QKV and MLP projections,
and normalization second moments. Local relative RMSE can be large
when the reference energy is small; it is not itself a causal attribution
of final hidden-state error. Synthetic dense sweeps did not establish
that smaller blocks are universally superior at matched total shots.

## Implemented

- Explicit per-operator shots and dense block sizes, with exact circuit
  and shot accounting in both planning and sampled execution.
- Stratified RMS second moments: each contiguous input stratum is
  independently measured using the existing signed RY circuit and its
  local range. The host combines length-weighted measured means; tail
  strata retain their actual length. No native square or exact dot
  product is substituted for a selected measured result.
- Existing V5.5 dyadic host-side scaling and synchronized CUDA transfers.
- Seven independent prefix-one experiments (O through U); O/P vary
  blocks, Q increases uniform shots, R isolates normalization refinement,
  S/T/U combine targeted precision. These are per-circuit budgets, not
  matched-total-shot or matched-runtime comparisons.
- Preserve the 0.05 hidden/logit RMSE, 0.95 top-1 and 0.05 NLL gates.
  A prefix failure now returns QUALITY_FAILED even if output gates pass.
- Source/parameter-pinned measured checkpoint replay. Use new result
  directories; never replay V5.5 checkpoints with V5.6.
- Existing ideal expectation references are diagnostics, not substitutes
  for selected quantum arithmetic. Block and stratum aggregation are
  explicit classical host operations, not coherent quantum MACs.

## Execution

Run from the repository root with the installed environment:

    export PY="$PWD/.venv-qcenn/bin/python"
    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -v tests/test_qcenn32_v56.py tests/test_qcenn32_v55.py tests/test_qcenn32_v54.py

Check allocation and active GPU/CPU processes. Example only if seven GPUs
and 224 logical CPUs are free and authorized (GPU 5 is excluded here):

    "$PY" experiments/launch_qcenn32_v56.py --root results/qcenn32-v56-prefix1 --gpus 0,1,2,3,4,6,7 --cpus 224 --threads-per-gpu 32 --shot-cap 100000000000

The launcher preflights each case and rejects over-budget plans. A smaller
GPU allocation queues cases. CPU partitions are disjoint within this suite;
the user must exclude CPU ranges allocated to other jobs, using --cpu-offset
or an outer taskset/cgroup as appropriate. Never treat node visibility as
authorization.

    "$PY" experiments/launch_qcenn32_v56.py --root results/qcenn32-v56-prefix1 --report-only

A passed one-layer case can be repeated under a different seed in a fresh
root before expansion. For illustration, if S-targeted passes:

    "$PY" experiments/launch_qcenn32_v56.py --root results/qcenn32-v56-prefix2 --gpus 0 --cpus 32 --cases S-targeted --prefix-layers 2 --prior-root results/qcenn32-v56-prefix1

The runner requires successful, compatible predecessor reports for
2/4/8/12/16/24 layers, retaining the exact precision policy. The 24-layer
held-out run must follow a passed 24-layer diagnostic; select --heldout,
--windows and --seq-len, and explicitly review --circuit-cap/--shot-cap
before sampling. The default 16 x 8 yields 112 real next-token predictions
if the execution fits budget. No model is exported automatically. A
SIMULATION_PASS is measured simulator evidence, not a fully coherent
QPU claim. Fused SwiGLU, reversible integer MAC integration and variable
per-input shot optimization remain future experiments, not V5.6 features.

## Verification

The CI workflow runs the V5.4/V5.5/V5.6 regression suites, launcher help and
syntax checks. Actual QLM2 CUDA and full-model numerical behavior require
execution on the allocated hardware.
