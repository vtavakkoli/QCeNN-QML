# V6.2 — high-LR scheduled joint distillation and quick real benchmarks

Reuse the completed V6.1 joint best candidate; do not repeat layer training.
Run eight independent all-24-layer trials from identical checkpoint bytes,
with identical calibration data and validation seeds but different training
order/noise seeds. Every trial uses exactly 0.1 on its first AdamW update and
0.001 on its last update, with cosine decay between them. The high initial LR
is experimental and can degrade the model. Step zero is eligible for selection;
a failed trial is never selected. If all trials fail, explicitly retain V6.1.
Selection uses validation gates and then score, never downstream test scores.
Native backbone frozen; embedding, final normalization and LM head native.
Classical QAT and noise-surrogate training only, not physical quantum training.

Run with free allocated devices and the existing Python environment:

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pytest -q tests/test_qcenn32_v62.py
    mkdir -p logs
    nohup "$PY" -u experiments/run_qcenn32_v62.py \
      --parent results/qcenn32-v61-independent \
      --root results/qcenn32-v62-full \
      --gpus 0,1,2,3,4,5,6,7 --cpus 320 \
      --steps 512 --eval-interval 32 --lr-start 0.1 --lr-end 0.001 \
      > logs/v62-full.log 2>&1 &

The launcher checks GPU allocation and occupancy, partitions actual allowed
logical CPUs (40 per job with 320/8), waits for all trials, selects the best
validation checkpoint and copies it to selected/. It then runs paired WikiText
test evaluation and five real MC datasets: MMLU-Pro, PIQA, MMMLU German,
MMLU-Redux error_type=ok, C-Eval. 50 distinct questions each, 250 total, striped
over eight GPU workers. Native Qwen, V6.1, and selected V6.2 are compared on the
same items using the earlier reference evaluator's shuffled letter-continuation
scoring protocol. This is a fast secondary label metric, NOT that evaluator's
primary answer-text likelihood or an official leaderboard result. No thinking
or long generation. Dataset file revisions, hashes and sampled IDs recorded.
No over-context truncation; report explicit failed items and incomplete counts.
The paired WikiText test reuses V6.1's test protocol, not a new untouched test.

Output: pipeline-report.json, trial-*/report.json, selected/candidate.json and
candidate.safetensors, final-test/report.json, benchmark-*/report.json. The
questions.json contains local dataset content; do not redistribute it.
A COMPLETE status means execution completed, not qualification. Measured
circuit tests remain separate and should be budget-planned using the V6.1
measured runner after validation. The selected candidate preserves the V6.1
loader-compatible metadata and adds V6.2 provenance. No QPU or quantum speedup
claim. Fresh output directory required; no within-trial resume.
