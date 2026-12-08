# V6.2.2 — warm-start refinement from the V6.2.1 selected checkpoint

V6.2.2 is a conservative continuation of the validation-selected V6.2.1
candidate. It does not initialize from the damaged V6.2 LR=0.1 runs and does
not restart from V6.1. The runner verifies the V6.2.1 pipeline status,
selected manifest, candidate SHA256, and V6.1 lineage before loading the
selected weights.

Eight matched fine-tuning trials start from the same V6.2.1 selected
checkpoint. Default learning-rate sweep:
`5e-5,1e-4,1.5e-4,2e-4,3e-4,4e-4,5e-4,7.5e-4`.
Each uses a 256-step cosine schedule ending at 1% of its start rate,
validation every 16 steps, finite-loss/gradient checks, rollback to the best
verified state, AdamW-state reset after rollback, and a four-rollback limit.

Selection uses the existing V6.2.1 quality-gates-first validation criterion.
The held-out WikiText evaluation and five 50-question benchmark tasks run only
after checkpoint selection. Benchmark output compares native, V6.2.1 parent,
and V6.2.2 candidate. Test data never selects a checkpoint.

Run on allocated idle GPUs only:

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
"$PY" -m pytest -q tests/test_qcenn32_v622.py
mkdir -p logs
nohup "$PY" -u experiments/run_qcenn32_v622.py \
  --parent results/qcenn32-v621-full \
  --root results/qcenn32-v622-full \
  --gpus 0,1,2,3,4,5,6,7 --cpus 320 \
  --steps 256 --eval-interval 16 \
  --lr-end-ratio 0.01 --max-rollbacks 4 \
  > logs/v622-full.log 2>&1 &
```

Output: `results/qcenn32-v622-full/pipeline-report.json`, individual
`trial-*/report.json`, `selected/`, `final-test/report.json`, and
benchmark worker reports.

This remains classical QAT/emulation with a finite-shot noise surrogate.
It does not claim measured quantum circuits or physical-QPU training.
Execution COMPLETE is not equivalent to a quality-gate pass.
