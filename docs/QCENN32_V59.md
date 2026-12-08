# V5.9 — complete sampled-arithmetic model validation

V5.9 is independent of the V6.0 reversible integer implementation. The
best V5.8 G58 run achieved hidden relative RMSE 0.039219 against
expectation and 0.038917 against teacher at 93,817,667,584 shots.
F58 also passed (0.044234 and 0.044100 respectively). Both tested one
prediction, not a complete language model.

## Precision policies

G59 replicates G58, F59 replicates F58. H59 increases selected state,
normalization, adapter, gate and residual precision; I59 trades some
expensive dense output shots for those higher state budgets. Only the
first two policies have prior empirical evidence. V5.9 retains V5.8
measured kernels and does not use integer tables from V6.0.

## Complete model validation

The pipeline first executes two separate layer-0 measurement seeds,
then 2, 4, 8, 12, 16 and 24 sampled decoder layers. The 24-layer run
includes the complete vocabulary head. A passed 24-layer diagnostic is
required before a full held-out run; the default 16 distinct WikiText-2
windows of 8 tokens provide 112 actual next-token predictions. Each
stage must pass the unchanged teacher and expectation hidden RMSE gates
(<=0.05 for every sampled layer), candidate/teacher output agreement
(>=0.95), relative logit RMSE (<=0.05) and teacher NLL increase (<=0.05).
The first two seeds test measurement replication, not independent text.
The held-out data exclude the earlier V5.2 window offsets. They are
held-out for this test selection, not guaranteed unseen pretraining text.

V5.9 additionally records unmodified pretrained Qwen logits as a
diagnostic baseline, KL to measured logits, top-five overlap, real
target-token accuracy, perplexity, per-window metrics, bootstrap
intervals, circuit/shot accounting and measured-forward throughput.
The original pinned V3/candidate gates remain mandatory; the native
pretrained baseline is descriptive.

Saved logits and all 24 hidden tensors are independently hash-checked
and used to recompute errors, NLL, perplexity, KL and agreement. The
optional raw JSONL verification streams circuit indices, qubit widths,
and raw shot counts. This checks recorded execution evidence, not a
second independent quantum simulation. Native tensor arithmetic is used
for planning and diagnostic references, never as the selected measured
output. Embedding lookup, parameter preparation, readout sums and
classical orchestration remain explicit classical boundaries. A final
pass does not imply a coherent quantum computer or quantum advantage.

## Commands

Use the repository root, actual existing Python environment and
PYTHONPATH=src:scripts. If earlier runs are active, use a separate
worktree from origin/main; do not change the active run's sources.

    "$PY" -m pytest -v tests/test_qcenn32_v59.py tests/test_qcenn32_v59_evaluation.py

The pipeline defaults to **planning only**. The following large caps
are illustrative for planning, not authorization to execute:

    "$PY" experiments/run_qcenn32_v59_pipeline.py --root results/qcenn32-v59-plan --gpu 0 --cpus 32 --shot-cap 1000000000000000 --circuit-cap 5000000000 --total-shot-cap 2000000000000000 --total-circuit-cap 10000000000

Read pipeline-report.json and review all actual preflight estimates.
Full evaluation can require orders of magnitude more resources than
layer 0, especially the vocabulary head. Choose real authorized
per-stage and cumulative shot/circuit budgets, a free allocated GPU,
and sufficient disk space for raw JSONL and SQLite. Use a fresh root
and add --execute to perform the staged run. It stops rather than
relaxing any failed gate or exceeding a budget. A failure at an earlier
stage prevents all later sampling. The measured arithmetic itself
has checkpoint replay support under identical source and config;
the pipeline intentionally uses fresh stage roots and does not
automatically resume failed stages.

The compact ZIP contains reports, logits and hidden tensors; raw
measurements are preserved separately on disk (runner --archive-raw
can include them, potentially producing a huge archive). The final
verification can be repeated independently:

    "$PY" experiments/verify_qcenn32_v59.py results/qcenn32-v59-final/09-heldout/G59-combined-replica/report.json --final --audit

Only FULL_MODEL_EVALUATION_VERIFIED in pipeline-report.json establishes
successful completion of this workflow. CI and QLM2 measured runs
are required; a merge alone is not model validation.

## Independent V6.0 extension

A60–D60 kernel reports can be checked before launching the four
model-level tests. Five-bit two-limb encoding is preferred after the
reported standard/outlier matrix errors of 0.002225/0.005916; adaptive
selected only five-bit blocks. The matrix benchmark used blocks of 32,
so evaluate that size at model level as an explicit new experiment.
The combined sampled precision preset uses the V5.8 successful
shot policy for remaining sampled routes; integer table routes still
reuse measured products classically and are not fresh quantum MACs.

    "$PY" experiments/launch_qcenn32_v60.py --root results/qcenn32-v60-model32 --model-suite --kernel-root results/qcenn32-v60-kernels --gpus 0,1,2,3 --cpus 128 --threads-per-job 32 --integer-bits 5 --integer-block 32 --sampled-precision combined --integer-shots 4 --shot-cap 100000000000 --lookup-cap 2000000000

GPU indices and CPU allocations are examples; use only free authorized
resources. Compare H60 with block 128 or state precision in a fresh
root using --cases H60-full-layer. Kernel completion does not validate
a model, and isolated E/F/G completions are not full-layer passes.
