# V6.2.1 — guarded learning-rate sweep

The V6.2 LR=0.1 trial collapsed on its first update. This version uses the
verified V6.1 joint checkpoint rather than damaged V6.2 states. All eight
trials use the same training seed, data, validation and 512-step budget.
Cosine schedules start at 0.0001, 0.0003, 0.0005, 0.001, 0.002, 0.003,
0.005 and 0.01 respectively; nominal end = start/100. The higher rates
are exploratory, not assumed safe.

Guard checks run after the first, second, fourth, eighth, sixteenth,
periodic and last steps, and after a rollback. A score deterioration above
max(best*1.25,best+0.05), or a clean/noisy agreement decrease exceeding
10 percentage points, rejects the checkpoint. Nonfinite/excessive loss
or gradients also trigger rollback. Restore best parameters, clear AdamW
moments and halve effective LR. Four rollbacks stop the trial safely;
the best verified checkpoint remains eligible, including step zero.
Nominal endpoint is not a promise of actual LR after rollback. Final
quality gates are unchanged. No optimizer state is resumed.

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v621.py
    mkdir -p logs
    nohup "$PY" -u experiments/run_qcenn32_v621.py \
      --parent results/qcenn32-v61-independent \
      --root results/qcenn32-v621-full \
      --gpus 0,1,2,3,4,5,6,7 --cpus 320 \
      --steps 512 --eval-interval 16 \
      --lr-end-ratio 0.01 --max-rollbacks 4 \
      > logs/v621-full.log 2>&1 &

Use only allocated idle GPUs; the launcher checks affinity and occupancy.
Use a fresh output directory. Stop previous V6.2 jobs first; do not delete
their reports. SIGTERM on the new launcher cleans up its own children.

Automatic validation-only checkpoint selection, paired WikiText evaluation,
then five real benchmarks (MMLU-Pro, PIQA, MMMLU-DE, MMLU-Redux-OK, C-Eval),
50 each, split across all eight GPUs. Compare native Qwen, V6.1 and V6.2.1.
Fast shuffled letter scoring, no thinking; not the historical answer-text
metric. No measured quantum circuits or physical QPU execution. Read
pipeline-report.json and trial-*/report.json for effective LR, rejected
updates, best checkpoint and actual benchmark counts. COMPLETE is execution
status, not a quality pass. Test corpus is reused; no benchmark-based selection.
