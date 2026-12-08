# QCeNN-32 V6.1 — independent decoder-layer distillation

Every isolated experiment starts from the same unmodified native Qwen3.5-0.8B
teacher. Exactly one of 24 decoder blocks is converted. Other 23 blocks retain
their native forward methods. The QFull operator dispatch covers the selected
token mixer, projections, normalization, gates, convolution/RoPE where
applicable, MLP and residuals. Native coefficient tensors are frozen. Trainable
replacement parameters are Q/K/output adapters, clipping/temperature/decay
parameters and layer calibration gains. The 24 isolated checkpoints are assembled
and jointly distilled with all converted blocks active. Embedding, final
normalization and LM head remain native.

Training uses classical backpropagation through two-limb integer quantization
with straight-through gradients (default five-bit digits, effective range
+/-480, block 8), QFull operator expectations, and a finite-shot noise surrogate.
The noise is an approximation, not the actual V6.0 circuit distribution.
Measured evaluation separately uses the audited V6.0 reversible digit table,
sampled circuits and classical readout/radix accumulation. Neither method
demonstrates physical QPU execution, fully coherent inference, quantum training
or quantum advantage.

## Run

Use a separate git worktree while V6.0 jobs are live; never edit their source
tree. Use only free, authorized GPUs and logical CPUs. Set PY to the existing
environment Python and PYTHONPATH to the new worktree's src:scripts.

First run the regression tests and a tiny pilot on recurrent layer 0 and
attention layer 3:

    "$PY" -m pytest -q tests/test_qcenn32_v61.py
    CUDA_VISIBLE_DEVICES=4 taskset -c 0-19 "$PY" -u scripts/train_qcenn32_v61.py \
      --mode layers --layers 0,3 --run-dir results/qcenn32-v61-smoke \
      --device cuda:0 --threads 20 --train-windows 16 --val-windows 4 \
      --seq-len 8 --layer-steps 4 --eval-every 2

Then train all layers independently, either sequentially or in four disjoint
groups (0-5, 6-11, 12-17, 18-23) with the same run directory, common contract,
data, and budgets. Example group:

    CUDA_VISIBLE_DEVICES=0 taskset -c 0-74 "$PY" -u scripts/train_qcenn32_v61.py \
      --mode layers --layers 0-5 --run-dir results/qcenn32-v61-independent \
      --device cuda:0 --threads 75 --train-windows 256 --val-windows 16 \
      --seq-len 32 --layer-steps 128 --eval-every 32 --resume

Resume skips verified completed layers and restarts incomplete layers from
deterministic initialization. It does not resume within an optimizer step.
Contract changes require a fresh directory. Completed layer hashes are checked
during assembly. After all 24 reports have status COMPLETE:

    CUDA_VISIBLE_DEVICES=0 taskset -c 0-74 "$PY" -u scripts/train_qcenn32_v61.py \
      --mode joint --run-dir results/qcenn32-v61-independent --device cuda:0 \
      --threads 75 --train-windows 256 --val-windows 16 --seq-len 32 \
      --layer-steps 128 --eval-every 32 --joint-steps 256 --test-windows 32 --resume

The best candidate is selected on validation-only clean/noisy distillation
metrics. Test data is opened after selection. The joint report compares
assembled-before-retraining and final-after-retraining against native Qwen:
NLL, perplexity, teacher KL, strict and tie-aware top-1, top-5 overlap,
next-token accuracy, logit RMSE, per-layer hidden RMSE, quality gates and hashes.
The official test corpus was used in earlier research.

## Actual measured evaluation

Plan first. To evaluate an isolated trained layer:

    "$PY" scripts/measure_qcenn32_v61.py \
      --isolated-dir results/qcenn32-v61-independent --layers 0 \
      --output-dir results/qcenn32-v61-measured-L0-plan \
      --device cuda:0 --threads 75 --compile-workers 74 \
      --windows 1 --seq-len 2 --token-ids 264,3177

Use a fresh output directory and add --execute for actual Aer measurement
only after reviewing the plan. For the joint candidate use --candidate-dir
results/qcenn32-v61-independent/joint/final and --layers 0-23, with no
--isolated-dir. Explicit circuit/shot/lookup budgets apply. Independent
windows may be partitioned using --shards and --shard-index; individual shard
passes are not combined qualification. The measured runner does not support
resume. It preserves raw logs and SQLite batch evidence.

## Outputs

    results/qcenn32-v61-independent/
      layer-00/{report.json,candidate.safetensors}
      ...
      layer-23/{report.json,candidate.safetensors}
      joint/
        assembled/{candidate.json,candidate.safetensors}
        final/{candidate.json,candidate.safetensors}
        report.json

COMPLETE means training/evaluation finished, not that quality passed. The joint
checkpoint needs measured full-scope qualification before claims of measured
model quality. Do not send it through the V6.0 HF exporter, whose qualification
contract is different.
