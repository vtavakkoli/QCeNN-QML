# QCeNN-24-QSV-X standalone model study

The pipeline starts from the exact trained QCeNN-24 reference checkpoint and
pinned Qwen3.5-0.8B backbone. It trains the QCeNN adapter bank and bounded
per-feature output gains while keeping all original backbone weights frozen.
No test-set training or test-driven checkpoint selection.

## Backend scope

The differentiable expectation emulator implements measured-circuit means
for all six QSV attention cores, 18 DeltaNet compressed innovation/readout
cores, 48 decoder RMS moments and final RMS moment, all 24 full-width
gate/up/down MLPs and their fixed-point sigmoid SwiGLU, and the complete LM
head. Finite-shot training uses Gaussian variance approximations derived
from signed overlap and Bernoulli observations, with a gradual noise ramp.
This is NOT quantum backpropagation, exact joint shot sampling, physical
device noise, or evidence of quantum speedup. Ordinary linear algebra is used
for deterministic linear expectation inference. Projection input loading,
decay/write coefficients, history storage, reciprocal root/gain, embeddings,
RoPE, attention Q/K/V/O projections and other non-targeted operations remain
classical. Text only; unpadded input; no KV/recurrent cache. Actual measured
execution is opt-in and separately reported.

## Start here: smoke run

Use an allocated GPU and threads within your allocation. Run from the
repository root. The prior 4-bit checkpoint is not modified.

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    CK="$PWD/results/qwen35-hybrid-20261203-211247/training/trained.pt"
    test -f "$CK" || exit 1
    .venv-qcenn/bin/python -m pytest -q tests/test_qwen35_final.py
    .venv-qcenn/bin/python -u scripts/run_qwen35_final.py train \
      --checkpoint "$CK" --run-dir results/qcenn-final-smoke \
      --steps 1,1,1,1,1,1 --seq-len 8 --train-windows 8 \
      --val-windows 2 --eval-every 1 --threads 8
    .venv-qcenn/bin/python -u scripts/run_qwen35_final.py evaluate \
      --checkpoint "$CK" --run-dir results/qcenn-final-smoke \
      --wiki-windows 2 --wiki-seq-len 8 --noise-seeds 1 \
      --tasks piqa --limit 2 --prompt-count 1 --generate 8 --threads 8

## Full training and evaluation

    mkdir -p logs
    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    CK="$PWD/results/qwen35-hybrid-20261203-211247/training/trained.pt"
    RUN="$PWD/results/qcenn24-final-v1"
    test -f "$CK" || exit 1
    nohup bash -c 'set -e
      .venv-qcenn/bin/python -u scripts/run_qwen35_final.py train \
        --checkpoint "$1" --run-dir "$2" --steps 500,500,500,1000,500,1500 \
        --shots 1048576 --seq-len 32 --train-windows 4096 --val-windows 32 \
        --threads 32 --eval-every 100
      .venv-qcenn/bin/python -u scripts/run_qwen35_final.py evaluate \
        --checkpoint "$1" --run-dir "$2" --threads 32 \
        --wiki-windows 64 --wiki-seq-len 128 --noise-seeds 3 \
        --limit 100 --generate 256' _ "$CK" "$RUN" \
        > logs/qcenn24-final-v1.log 2>&1 &

The six stages are attention, cumulative delta, norm, MLP/SwiGLU, LM head,
and joint. Objective is NLL + 0.1 native-teacher KL + bounded-gain penalty.
Best mean/noisy validation NLL checkpoint per stage; step zero is eligible.
Train and validation use separate official WikiText splits. Held-out WikiText
uses paired nonoverlapping windows and excludes the first 8192 tokens.
Evaluation includes initial/only-family/cumulative-stage/final/leave-one-out
variants plus three noise seeds per test window by default. The 20 benchmark
tasks reuse the reference evaluator's dataset protocols, with 100 items per
task (or smaller populations where applicable), plus ten qualitative prompts.
Native, trained reference and final share inputs and generation budgets.
MC uses answer-text likelihood; HMMT exact-match and IFEval strict checker
are exploratory, not official full leaderboards. GPQA requires authorized
access or --gpqa-csv; IFEval requires official evaluator via --ifeval-root.
Unavailable tasks are PARTIAL, never silently marked complete. Evaluation
and training use no measured circuits. Local report has item metrics,
paired McNemar tests, per-window bootstrap intervals, time and provenance.
A partial task does not select a different model.

## Actual measured final-candidate validation

After training, use independent short held-out inputs. Unmeasured operators
retain the final candidate's expectation means and learned gains. The
measured runner shares exactly the same trained safetensors, not the
original trained.pt. It checks full circuit and shot coverage and preserves
raw measurement counts. Run scope-limited tests before attempting all layers:

    .venv-qcenn/bin/python -u scripts/run_qwen35_final.py measure \
      --run-dir "$RUN" --measure-name measured-core \
      --full-layers 3 --delta-layers 0 --operator-layers 3 \
      --norm --final-norm --head-size 128 --measure-seq-len 2 \
      --shots 1048576 --threads 32 --max-circuits 12000
    .venv-qcenn/bin/python -u scripts/run_qwen35_final.py measure \
      --run-dir "$RUN" --measure-name measured-mlp \
      --full-layers '' --delta-layers '' --operator-layers 3 --mlp \
      --head-size 0 --measure-seq-len 2 --shots 1048576 \
      --threads 32 --max-circuits 30000

The first is a bounded joint diagnostic, including a fixed random head subset
(no full-vocabulary perplexity); the second tests a full MLP and measures
full-vocabulary loss using expectation emulation of the head. Increase
--measure-samples and vary seeds for repeated tests, with new --measure-name.
Full-head measurements are prohibitively costly under the current algorithm.
To request all implemented operators and every vocabulary logit, use
--full-layers all --delta-layers all --operator-layers all --norm
--final-norm --mlp --head-size 248320 --measure-seq-len 2 and a sufficient
explicit --max-circuits (e.g. 1500000). Actual counts are calculated from
the model before execution. This may need very large compute and storage.
No full coherent or physical QPU claim. Report measured scope exactly.

## Export and publish

After training, evaluation and selected measured tests have finished:

    .venv-qcenn/bin/python -u scripts/run_qwen35_final.py export \
      --run-dir "$RUN" --threads 16
    .venv-qcenn/bin/python -u scripts/run_qwen35_final.py upload \
      --run-dir "$RUN"

Export saves full upstream safetensors, tokenizer, candidate.safetensors,
config, source, upstream license and model card at the pinned revision,
QCeNN attribution and license, training report, evaluation summary, measured
report summaries and file hashes. Requires sufficient disk quota. A separate
process must reload locally with HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE, check
full-logit parity and generate before the export is eligible for upload.
The package includes inference.py and requirements.txt; no original model
download is needed. A measured offline diagnostic also ships, requiring
requirements-quantum.txt. This is a standalone custom loader rather than a
native AutoModel-only checkpoint: loading backbone/ by itself is native Qwen.
The export does not require trusting remote code.

Upload uses HF_TOKEN or existing hf auth login. Private by default, unique
repo name derived from candidate SHA; --public is explicit. No secret is
printed or persisted. Existing unrelated repos/different weights are blocked.
Partial evaluations require --allow-partial-evaluation; no actual measured
result requires --allow-unmeasured-release. Remote commit/file coverage and
archive recorded. For a public release use --public only after confirming
license obligations. Upstream license remains applicable to the weights;
QCeNN code/modifications preserve the custom NC/commercial license.
No new model or measured validation is claimed before actual execution.

    cd results/qcenn24-final-v1/standalone
    python -m pip install -r requirements.txt
    python inference.py --verify --device auto
    python inference.py --prompt "Explain quantum interference." --device auto

If a stage fails, inspect report.json and logs. A fresh run directory is
required for training/evaluation/export retries; completed stage checkpoints
remain for audit. This initial runner does not implement optimizer resume.
The compact results ZIP excludes full weights and raw count archives, which
remain in their separate directories.
