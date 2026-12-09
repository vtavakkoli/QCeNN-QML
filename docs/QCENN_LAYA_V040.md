# QCeNN-Laya V0.40 — independent typed-decision track

QCeNN-Laya is a new quantum-native **student**, not a reversible conversion
of Laya's 421M weights and not the V6.3.x byte generator. The original Laya
typed-decisions checkpoint is an offline teacher only. It supports
binary (noul), categorical (choice) and ordinal (score) requests, with
2..16 options by default, configurable up to 256 via --output-bits 8.

The original request's state and question (including written criteria)
are canonicalized, and deterministic signed lexical and byte-trigram
hashes encode all bytes into ordered blocks plus a global input feature.
No pretrained encoder is used at student inference. This is a lossy
classical input representation, not an assertion that the quantum state
retains every fact. Inputs exceeding --max-bytes (default 4096) fail closed,
not truncated. Fixed-schema specialists are not general zero-shot models.

Trainable RY angles are bound from the input features; recurrent memory
uses RY/CX blocks. A context-dependent bit-tree readout uses rotations
controlled by memory and earlier output bits. The tree constrains the
support to the valid labels without postselection. Output bits are
measured only at the end; no intermediate measurements, resets, learned
classical probability fallback, or classically conditioned gates.
Classical input hashing and angle binding, simulator execution, training
with AdamW and final decoding are explicitly classical/hybrid operations.
The separate classical control uses the same parameter arrays and
nonunitary tanh recurrence. It is not a quantum circuit.

Default 8/12 memory qubits + 4 output = 12/16 logical qubits. Configuration
supports up to 16 memory + 8 output = 24 qubits, below the 32 limit.
No arbitrary dense 32-qubit allocation. 12 trials, 2 seeds: quantum and
classical at both memory widths, no recurrent entanglement and gold-only
ablation at width 8. Select by group mean validation KL, best seed within
group; matched classical width/teacher weight. Ablations differ in
effective capacity; no claim of quantum advantage. Training uses
soft cross-entropy against 0.5 benchmark gold + 0.5 offline Laya
probabilities and a small gold Brier term. Gold-only uses only benchmark
soft gold, itself model-generated.

## Data and provenance

Dataset: https://huggingface.co/datasets/LocalLLaMA/typed-decisions
Apache-2.0. Use only the four individual workflows: 1200 official train
cases, 400 official test cases, five decisions per case. Reserve 60
training cases per workflow for validation (960/240/400 cases;
4800/1200/2000 decisions). Never use factors or label_agreement as input.
Pin resolved dataset and teacher revisions at preparation and record
teacher weight hashes and SDK version. Train only on train arrays.
Teacher evaluation uses full original question sets with predict_batch.
The dataset's gold distributions are model-generated, not independent
human truth. These are specialist results. Report hard-label agreement,
soft accuracy, KL, cross-entropy, summed Brier, ECE, ordinal expected-score
MAE, teacher agreement, per workflow and primitive, and case-clustered
bootstrap comparisons. Uniform and train-only per-question priors.
The developer-reported 76.6% teacher accuracy is not a reproduced result.

## Teacher dependency and execution

Laya is Apache-2.0. SDK: https://github.com/NandhaKishorM/laya
Teacher: https://huggingface.co/convaiinnovations/laya-typed-decisions
Reference: M, N.; M, A. From Laya to Vega: Open Non-Autoregressive
Decision Models with Calibrated Probabilities.
https://doi.org/10.20944/preprints202611.0781.v1

Install teacher SDK and datasets into a compatible separate environment
if needed; preserve existing QLM experiments. The real teacher adapter
uses documented laya.load(local pinned snapshot, device=...) and
predict_batch. CI mocks the teacher adapter and uses synthetic fixtures;
actual checkpoint/dataset inference must be validated on the host.

    export USE_TF=0
    export PYTHONPATH="$PWD/src:$PWD/scripts"
    "$PY" -m pip install laya==0.3.20 datasets huggingface_hub
    "$PY" -m pytest -q tests/test_laya_v040.py

Run only after current QCeNN GPU experiments complete. Shared lease
with V6.3.x; no broad process termination. Eight GPU training/evaluation
slots and 320 allocated CPU threads; actual utilization not guaranteed.
Offline teacher preparation occupies one GPU; training fills slots
dynamically. Independent CPU Aer statevector on 64 decisions x 1024
shots, not physical QPU. Raw sampled outcomes are verified against
exact Born marginals. Report independently sampled subset metrics next to exact
metrics on the same subset; no smoothing or probability fallback in raw metrics.
Quality failure is a valid completed experiment.

    mkdir -p logs
    nohup "$PY" -u experiments/launch_qcenn_laya_v040.py \
      --gpus 8 --cpus 320 --root results/qcenn-laya-v040-full \
      > logs/laya-v040-full.log 2>&1 < /dev/null &
    echo $! > logs/laya-v040-full.pid
    disown

Use --gold-only for an explicit no-Laya-teacher ablation; do not describe
it as distillation. Output: final/report.json and frozen checkpoint
directories. Use fresh output paths. Real teacher/model access and
training accuracy are not verified in CI.

## Inference (no Laya dependency)

    "$PY" scripts/run_qcenn_laya_v040.py infer \
      --run results/qcenn-laya-v040-full \
      --request examples/laya_v040_request.json \
      --shots 4096 --output-dir results/laya-v040-infer

This uses actual terminal Aer measurements, not exact probability
fallback. Raw invalid probability mass is preserved and causes
abstention, as do ties or an optional confidence threshold.
Scores are not calibrated deployment guarantees. Do not autonomously
execute decisions, particularly security, finance or policy actions.

New QCeNN code is governed by the repository LICENSE and CITATION.cff.
Laya and dataset retain their separate Apache-2.0 license/attribution.
No teacher weights or upstream source are redistributed.
