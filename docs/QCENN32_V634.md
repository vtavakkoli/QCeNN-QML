# V6.3.4 — context-adaptive coherent byte modeling

V6.3.3 completed 20 trials and passed its circuit verification gates, but
lost to bigram, trigram and the matched classical control. The shorter
two-byte context beat eight-byte context. V6.3.4 focuses on conditional
expressiveness, not merely larger qubit counts.

- Full 256-byte vocabulary; no OTHER bucket.
- Learned embeddings of both most recent known bytes, their elementwise
  interaction, and a stage-specific projection into the entire output
  bit-tree. These are learned input-bound rotation parameters, not a
  classical language-model fallback or a table of complete predictions.
- Generated first byte remains a quantum register. Its low/high nibble
  controls bounded-depth context-dependent readout rotations for the
  second byte, including a learned interaction with the last input byte.
- Recency-specific rotation offsets and trainable controlled-RY recurrent
  couplings; explicit terminal-only RY/CX gate synthesis using a fast
  Walsh-Hadamard/Gray transform.
- Same 22/24-qubit envelope as V6.3.3. No claim of semantic reasoning or
  physical QPU advantage.

Default study: 28 trials (2 seeds, memory 6/8, context 2/4/8, quantum and
parameter-matched classical, plus two ablations at memory 8/context 8
per seed). 8192 AdamW steps, cosine learning-rate schedule, batch 512.
Select by mean validation NLL, compare selected matching classical
configuration and best classical configuration; report matched context
and entangling/readout ablations. The no-entanglement and additive-only
ablations have inactive parameters. No claim of equal effective capacity.
Use unchanged V6.3.3 dataset and frozen comparators for a controlled
development comparison. That test split has already been observed and
is **not** an untouched confirmatory holdout. A future paper requires
fresh held-out evaluation and multiple independent seeds.

Eight GPU training/evaluation slots, 320 CPU affinity threads. Final
verification defaults to 32 independent Aer workers, 64 contexts,
512 shots each, and 512 GPU contexts at 4096 terminal samples. CPU
workers are distributed across 288 threads, GPU workers use 32 CPU
threads. Actual utilization and runtime must be measured. A shared
V6.3.3/V6.3.4 advisory GPU lease plus occupancy checks prevents overlapping
launchers; use an exclusive allocation.

## V6.3.3 FastEval diagnostic (frozen, no training)

    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" scripts/fast_eval_qcenn32_bytes.py \
      --run results/qcenn32-v633-full \
      --questions results/qcenn32-v622-full/benchmark-data/questions.json \
      --output-dir results/qcenn32-v633-fast50 \
      --device cuda:0 --threads 8

Use the original manifest (50 questions in each of five tasks).
Fixed-suffix letter scoring can collapse all prompts to the same eight
bytes; this is reported, not hidden. Question-tail label scoring,
option-continuation and question-blind continuation are separate
nonstandard diagnostics, with context-gain scores, ties and chance
baselines. No actual Aer benchmark circuits; no direct comparison to
standard full-context Qwen FastEval.

## V6.3.4 run

    "$PY" -m pytest -q tests/test_qcenn32_v634.py
    mkdir -p logs
    nohup "$PY" -u experiments/launch_qcenn32_v634.py \
      --parent results/qcenn32-v633-full \
      --root results/qcenn32-v634-full --gpus 8 --cpus 320 \
      > logs/v634-full.log 2>&1 < /dev/null &
    echo $! > logs/v634-full.pid
    disown

Use fresh output paths. The old run must be complete and intact, even
if QUALITY_FAILED. Final output is final/report.json. QUALITY_FAILED
is a valid completed experiment, not a crash. Benchmark the new winner
with the same fast-eval script, --run pointing to V6.3.4 and
--models quantum classical v633_quantum.
