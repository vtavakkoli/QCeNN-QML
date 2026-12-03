# Qwen3.5 FastEval-50 and temperature distillation

Use the existing Qwen environment. No datasets package is required; raw CSV and
Parquet are downloaded through huggingface_hub at resolved immutable revisions.
PyArrow is needed. GPQA-Diamond requires acceptance of its access conditions at
https://huggingface.co/datasets/Idavidrein/gpqa and authentication (hf auth login);
an authorized local CSV can instead be supplied with --gpqa-csv. Missing
benchmarks are marked UNAVAILABLE and the overall run PARTIAL. Do not publish
GPQA questions or answer text; reports contain row indices and choice numbers.

Zero-shot forced-choice answer-letter likelihood, not official full leaderboards
or chain-of-thought benchmark protocols. PIQA uses the labelled validation split.
50 randomly sampled questions per benchmark by default; same seed, questions,
choice ordering, prompts and checkpoint for all configurations. Each benchmark's
random sample is small and uncertainty is substantial (one answer = 2 points).
MMLU-Pro test, PIQA validation, MMMLU German test, GPQA-Diamond are never used
in calibration. The untrained replacement candidates are L11, L3/7/11/15, first
five and all six; L11 and four-layer candidates were selected from earlier
WikiText results. Generation uses the chat template, greedy decoding without
cache. No measured circuits in this fast evaluation.

```bash
python -m pytest -q tests/test_qwen35_fast_eval.py
python -u -m qcenn_qml.qwen35_fast_eval eval --output-dir results/qwen35-fast50
```

Calibration trains 48 log temperatures (6 layers x 8 heads) with Adam on
WikiText-2 train sequences, using frozen teacher logits and KL + 0.1 NLL.
The quantizer has a hard ternary forward and an approximate straight-through
backward path. Best checkpoint chosen by separate WikiText validation KL,
including step zero. This is lightweight distillation/calibration, not full
weight or quantum hardware training. Convergence is not guaranteed. The
calibrated probability family is compatible in principle with per-head circuit
rotation temperatures; the existing shot runner does NOT yet consume these
checkpoints and needs a separate measured implementation.

```bash
python -u -m qcenn_qml.qwen35_fast_eval train --steps 128 --output-dir results/qwen35-calibration
python -u -m qcenn_qml.qwen35_fast_eval eval --calibration results/qwen35-calibration/calibration.json --output-dir results/qwen35-fast50-trained
```

Pin the same --revision in training and evaluation if the upstream model changes.
Use the revision printed in report.json; a mismatched checkpoint is rejected.
Reports include accuracy, answer agreement, option-only NLL, paired wins/losses,
exact McNemar p-value (unadjusted exploratory), runtime and a generated response.
Benchmark scores are exploratory and should not be used to select checkpoints
or tune hyperparameters. Expand evaluation on fresh questions for publication.
