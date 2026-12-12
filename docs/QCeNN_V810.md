# QCeNN-QDiffusion V8.1

Research candidate, not a released capable LLM. V8.0 is retained unchanged.
The new model implements a block-masked conditional denoiser inspired by
[MDLM](https://arxiv.org/abs/2406.07524) and
[QD3PM](https://www.nature.com/articles/s41534-026-01188-0).
It is not a reproduction of either paper, does not claim their theoretical
bounds, and does not model a whole answer in one joint quantum register.

## Quantum boundary

* Classical token-local embedding uses only the pinned SmolLM2 input
  embedding tensor; no pretrained transformer or LM head is loaded.
* Prompt plus noisy answer block are embedded as rotation angles. Target
  position and current number of masked slots condition the circuit.
* 4/6/8 quantum memory wires process the ordered chunks using RY/CX,
  optional reversed re-upload pass and trainable entangling core layers.
* 16 output wires implement the 49,152-token vocabulary with controlled
  rotations on previous output bits and one-/two-memory-bit features.
  Conditional quantum memory rotations between output bits increase
  expressivity. Prefix 11 is impossible; no postselection or remapping.
* All output measurements are terminal. Each requested token position has
  one coherent 20/22/24-qubit circuit. Mask scheduling, tokenization and
  feedback remain classical. There is no classical learned denoiser,
  attention, output matrix, retrieval or neural fallback.
* Exact PyTorch contractions and AdamW are classical simulation/training.
  Aer is a circuit simulator; no physical QPU or quantum advantage claim.
  Beam mode is approximate joint-mode decoding (not exact argmax).
  Sample mode draws exact conditional Born trajectories. Aer mode with one
  shot uses the actual measured token ID; multiple shots use count mode.

## Training and experimental controls

One fixed, hashed data cache: normalized prompt disjoint train/validation/test
splits, pinned Dolly JSONL by default, or local authorized instruction JSONL.
All eligible assistant token positions participate uniformly; EOS appears
once for complete answers, not repeatedly or forced into every sparse sample.
Truncated replies never get a fake EOS. Padding after EOS is masked and
excluded from target sampling. The prompt window rolls between blocks.
The masked objective chooses a target, samples a noise level for its block,
and always masks that target. It mixes 20% full-mask and 20% causal cases
with random corruption. This is a practical conditional masked objective,
not a diffusion ELBO. Inference uses a random reveal order fixed by seed;
optional random remasking is an experimental refinement policy. With no
refinement both AR and diffusion use one position-circuit per block slot
(the final block may include slots after EOS or the token budget).
The matched AR control has exactly the same architecture, only future
answer slots are masked during training and filled in causal order.

The 8-GPU default grid is AR/diffusion x memory 4/8 x two independent seeds.
Each worker owns one GPU. All candidates use the same dataset, objective
evaluation and training step budget; same-width models have equal parameter
counts. Same steps are not necessarily equal wall-clock/FLOP budgets.
Validation selects checkpoints and seeds; test and FastEval never select
weights. Held-out NLL is evaluated for all seeds. FastEval uses causal
mean token log probability (primary, comparable scoring policy), masked
bidirectional pseudo-log likelihood (secondary, not AR perplexity) and
question-blind scores. All seven tasks use the existing benchmark loader
and seed 12345. Reports retain item hashes for paired analysis. Absolute
quality must be judged separately from completion or circuit parity.
The definitions probe reports exact-match and repetitions, not semantic
grading; unseen scientific facts were not taught by the eight-fact dataset.

## LRZ quick start

```bash
git pull --ff-only origin main
export PY=.venv-qcenn/bin/python
PYTHONPATH=src:scripts:examples "$PY" -m pytest -q tests/test_qcenn_v810.py
# Controlled composition smoke: 48 train, 8 validation, 8 untouched animal pairs.
export V810_CACHE=results/v810-pairs-cache
bash scripts/v810.sh prepare-pairs
export V810_RUN=results/v810-pairs
mkdir -p logs
nohup bash scripts/v810.sh compare --gpus 8 --cpus 320 --memory 4 8 \
  --steps 1024 --batch 32 --eval-interval 128 --new-tokens 12 \
  --skip-fast --skip-verify --min-heldout-exact 0.75 > logs/v810-pairs.log 2>&1 &
```

A small single-GPU smoke is possible with --gpus 1 --memory 4 --seeds 810
--steps 4 --eval-interval 2 --validation-targets 32 --skip-fast --skip-verify.
It is plumbing-only and not a quality test.

## Main training

Use a fresh cache and run after tests pass. Training runs under allocated
GPU leases and bounded worker/pipeline timeouts. No active GPU is taken over.
CPU affinity is respected; eight independent jobs use up to 4 CPU threads
each and verifier uses up to 32. More threads are not necessarily faster
for small contractions. Check actual GPU utilization and training loss.
Defaults are a meaningful pilot, not a guarantee of fluent generation.

```bash
export V810_CACHE=results/v810-dolly-cache
bash scripts/v810.sh prepare --examples 8192 --validation 256 --test-examples 256 \
  --context 96 --block 8 --max-answer 128
export V810_RUN=results/v810-dolly
nohup bash scripts/v810.sh compare --gpus 8 --cpus 320 --memory 4 8 \
  --seeds 810 811 --steps 4096 --batch 32 --layers 6 --passes 2 \
  --eval-interval 256 --validation-targets 1024 --limit 50 \
  --timeout 10800 --total-timeout 28800 > logs/v810-dolly.log 2>&1 &
tail -f logs/v810-dolly.log
```

To use all eight GPUs on one model instead of independent experiments,
run the following in a fresh allocation after the pilot identifies a
promising width. DDP synchronizes only training gradients; no LRZ NCCL
validation has been performed here. Global batch = 8 x per-device batch.

```bash
export V810_RUN=results/v810-diffusion-scale
nohup bash scripts/v810.sh scale8 --steps 8192 --batch 32 --layers 6 \
 --passes 2 --eval-interval 256 --timeout 14400 --total-timeout 28800 \
 > logs/v810-scale.log 2>&1 &
```

## Inference and report

```bash
jq . results/v810-dolly/selection.json
jq '{status,stages,failures}' results/v810-dolly/pipeline-report.json
# Choose a validation-selected run name (not assumed to be q8-s810).
V810_RUN=results/v810-dolly/diffusion-q8-s810 bash scripts/v810.sh generate \
  --engine beam --prompt 'What is artificial intelligence?' --new-tokens 64 --rounds 4
# Circuit-only output: actual one shot per requested position, no beam.
V810_RUN=results/v810-dolly/diffusion-q8-s810 bash scripts/v810.sh generate \
  --engine aer --shots 1 --threads 32 --prompt 'Explain a qubit.' --new-tokens 8 --rounds 4
# Independent full-width circuit agreement and QPY export
V810_RUN=results/v810-dolly/diffusion-q8-s810 bash scripts/v810.sh verify --shots 1024 --threads 32
```

All artifacts use separate paths; do not overwrite or mix V8.0 checkpoints.
Use `--all-trials-eval` to benchmark every seed rather than the best
validation seed per arm. Full-circuit verification is a sampled marginal
test, supplemented by small exact statevector tests across full vocabularies.
Real-model training, LRZ GPU scaling, and full 24-qubit speed/quality remain
to be demonstrated. A failure to improve unseen ordered pairs or
question-conditioned accuracy is a reason to stop scaling and redesign.

The expanded input maps use 2*(recent+1) relative-distance and role-specific
token-local banks (default recent=8), compiled into static gate lookup
tables. Position-specific chunk rotations and trainable controlled RY
interactions on short/long-range memory edges add quantum processing
capacity. The ring-off ablation removes memory-only controls, not output
readout controls. All validation subsets and noise draws use the same
fixed cache-derived seed across the comparison. The pipeline computes
paired benchmark differences and descriptive exact McNemar p-values
(unadjusted), including question-blind baselines.

Aer inference batches the independent position circuits of each reveal
group (no whole-answer entanglement). CPU parallel experiments are bounded
by the requested thread count; per-circuit timing is amortized group wall
time. Optional --aer-device GPU requires a GPU-enabled Aer build and a
free allocated GPU, otherwise execution fails; no hidden CPU fallback.
The pairs pilot can enforce --min-heldout-exact 0.75 after validation
selection. If no selected diffusion arm reaches 6/8 exact held-out answers
the pilot is marked QUALITY_FAILED. This is a small diagnostic threshold,
not a statistical claim and not a test-based checkpoint selection rule.
Do not use the exact-string gate for open-ended Dolly instruction data.
