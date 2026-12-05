# QCeNN-24-QFull: text decoder arithmetic conversion

This is a new research candidate based on the actual V1 QCeNN-24-QSV-X
trained checkpoint (SHA256
282c707da4bdc0d2aa4dc771c25a5b6dda2c28601edcb782bc05da78e6779b13)
and pinned original Qwen3.5-0.8B revision
2fc06364715b967f1860aea9cf38778875588b17. No V1 artifact is modified.
The original frozen backbone and input embedding lookup remain unchanged.

## Operator coverage and classical boundaries

All 24 text decoder layers use QFull operator dispatch; six full attention
layers and 18 gated DeltaNet layers. In addition to existing QSV scoring,
softmax/value aggregation, MLP and head projections and recurrence, QFull
implements these new families:

| Family | Actual Qwen operations | Circuit method |
|---|---|---|
| projection | All attention Q/K/V/O and DeltaNet QKV/Z/A/B/output projections | Narrow signed overlap blocks |
| conv | All DeltaNet depthwise causal convolution | Aligned window/kernel overlaps |
| gates | DeltaNet SiLU, beta sigmoid, Softplus, decay/gate products; attention output gate and score scaling; MLP sigmoid and products | Input-independent 10-bit controlled function rotations; signed Z parity and overlaps |
| rope | Partial rotary application on actual Q/K tensors | Two-coordinate signed dot |
| normalization | Decoder/final/QK/gated RMS moments, epsilon, inverse root and learned-weight products; DeltaNet L2 direction normalization | RMS flag, mantissa lookup, signed products |
| adapter | Per-head gains, both low-rank transforms, sum, quantizer RMS/reciprocal/sqrt and reconstruction, calibration gains | Block overlaps, RMS flag, lookup and products |
| residual | Both additions per decoder layer | Signed two-coordinate overlap with ones |
| recurrence | Causal QK/KK, decay interval sums and exponentials, write/read coefficients, innovation/readout | Narrow signed overlaps, fixed exponential table and signed products |

Linear projections split the input into 128-coordinate blocks by default
(8 qubits per overlap including branch), with explicit real signed uniformly
controlled RY state preparation instead of the prior StatePreparation HLS
path. This should address that synthesis failure mechanism; it is not a
claim that the earlier failed large experiment has now completed.
Block measurement increases circuit count. Partial sums are combined on host.
The function tables are input-independent and use basis-encoded fixed-point
codes, not input-dependent host nonlinear results. Norm lookup uses host
mantissa/exponent range reduction and readout rescaling.

Training remains classical: expectation emulator plus a Gaussian finite-shot
variance surrogate, not quantum backpropagation. Deterministic inference
uses GEMM and a batched triangular recurrence for efficiency. Measured mode
uses actual Qiskit Aer circuits on the trained candidate and an explicit
recurrent implementation; unselected ops use the same trained emulator.
All targeted ops fail on budget/synthesis errors; no classical target fallback.
The classical boundary also includes embeddings, weight/position coefficient
preparation, amplitude/range/code encoding, structural masks/indexing/reshapes,
hard clipping/rounding, readout rescaling and block aggregation, and recurrent
history storage. This is measured hybrid operator inference, not a fully
coherent quantum register or physical QPU implementation. Text only, no cache.

## Start with a small actual-model integration run

From repo root in your working LRZ environment, use only allocated GPUs/CPUs:

    git switch main
    git pull --ff-only origin main
    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_qfull.py
    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py train \
      --run-dir results/qcenn24-qfull-smoke \
      --steps 2,2,2,2,2,2,2,2,2 \
      --seq-len 8 --chat-seq-len 128 \
      --train-windows 8 --val-windows 2 \
      --chat-train-windows 8 --chat-val-windows 2 \
      --noise-val-windows 1 --noise-every 2 --eval-every 2 --threads 8

This still loads the real pinned Qwen3.5-0.8B and V1 weights.
Unit tests also cover smaller Qwen model classes and circuit primitives.
Do not start a full run until the real-model smoke test succeeds.

## Train and evaluate

    mkdir -p logs
    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    RUN="$PWD/results/qcenn24-qfull-v2"
    V1="$PWD/results/qcenn24-final-v1"
    test -f "$V1/training/final/candidate.safetensors" || exit 1
    nohup bash -c 'set -e
      .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py train \
        --v1-dir "$1" --run-dir "$2" \
        --steps 150,150,200,100,150,200,100,200,400 \
        --seq-len 64 --chat-seq-len 192 --train-windows 2048 \
        --chat-train-windows 512 --val-windows 16 --chat-val-windows 16 \
        --shots 1048576 --noise-every 8 --lr 0.0001 --lr-end 0.00001 \
        --kl-weight 2 --eos-weight 0.25 --threads 32
      .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py evaluate \
        --v1-dir "$1" --run-dir "$2" --match-v1 --wiki-windows 64 \
        --wiki-seq-len 128 --noise-seeds 3 --limit 100 --generate 256 \
        --include-stages --threads 32' _ "$V1" "$RUN" \
        > logs/qcenn24-qfull-v2.log 2>&1 &

The default 1650 steps span eight cumulative operator stages plus joint.
Trainable parameters remain V1 adapters and calibration gains. Native Qwen
is the teacher. Text comes from disjoint official WikiText train/validation
splits. Instruction responses (including explicit EOS) use a pinned
databricks/databricks-dolly-15k JSONL and a disjoint normalized prompt hash
split; only complete responses fitting the context are included. A local
authorized equivalent can be supplied with --chat-file. This dataset
revision is recorded, not silently substituted. Alternate text/chat examples,
NLL + 2 KL + .25 EOS + .01 parameter drift regularization, noise injection
on scheduled steps, independent fixed validation noise seeds. The selected
checkpoint prioritizes passing the configurable chat agreement >= .75,
KL <= .35 and chat NLL delta vs native <= .3 gates, then balanced validation
score. If none pass, the best failing checkpoint is saved and marked failed
quality gate. No test score participates in checkpoint selection.

Evaluation uses the same held-out V1 WikiText offsets and benchmark manifests
when --match-v1 is specified. Native, V1 and QFull are rerun on matched
inputs; only/without-family and optional stage ablations on WikiText,
repeated noisy evaluation, paired CIs, 20 benchmark tasks, and generation
EOS/repetition diagnostics. GPQA/IFEval need authorization/dependencies.
Failed/unavailable tasks are marked PARTIAL. If data revisions change,
matched benchmark sections refuse mismatched samples. Scope is classical
emulation, not actual measured circuit execution.

## Measured actual trained model

First plan a bounded test that exercises all new families:

    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py measure \
      --run-dir "$RUN" --measure-layers 0,3 \
      --measure-families projection,conv,gates,rope,normalization,adapter,residual,recurrence \
      --measure-kinds projection-in_proj_a,projection-in_proj_b,causal-conv,delta-beta,delta-softplus,rope-key,q_norm-inverse-root,out-adapt-gain,mixer-residual,recurrent-exponential \
      --measure-seq-len 2 --shots 1048576 --plan-only

The plan lists exact circuit counts on the actual model, and checks optimized
vs explicit emulator logit parity before executing. Run the same command
without --plan-only and with --measure-name measured-new-families
--max-circuits set to at least the reported total. Default max 30000.
Head defaults to full vocabulary in expectation mode, so full-vocabulary
NLL can be reported; --head-size N selects a fixed random subset (no
full-vocabulary NLL). To measure other operations, select exact family/layer
and optionally kind; measure-families all, measure-layers all requests every
active implemented circuit (enormous budget; use --plan-only first).
Raw audit records and local operator errors are saved, with CRC and measured
circuit/shot accounting. This does not imply all families or all layers
were measured unless the recorded scope and coverage demonstrate that.

## Standalone and HF publication

After completed evaluation and measured validation:

    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py export --run-dir "$RUN" --threads 16
    .venv-qcenn/bin/python -u scripts/run_qwen35_qfull.py upload --run-dir "$RUN"

Standalone export includes original model weights, tokenizer, QFull candidate,
source, training/evaluation summaries, measured reports, upstream and QCeNN
licenses, and a local-only inference parity/generation test. The upload is
private by default, unique name QCeNN-24-QFull-Qwen3.5-0.8B-<hash>.
Failed quality gate, partial evaluation and missing measured evidence block
upload by default; explicit research-only override flags are available.
The exported default loader is QFull, not V1 or native Qwen. It does not
download the upstream model. Install requirements.txt and run inference.py.
An offline measured diagnostic can use the bundle plus explicit token IDs.

Source tests/CI and a real-model smoke run are prerequisites, not proof that
this candidate has trained successfully. No new model results claimed here.
