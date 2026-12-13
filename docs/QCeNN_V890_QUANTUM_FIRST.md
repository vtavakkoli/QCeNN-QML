# QCeNN V8.9 quantum-first

Branch: research/v890-quantum-first. This is separate from the existing
research/v890-quality-hybrid branch. That hybrid retains a classical
SmolLM2 transformer and is **not** the quantum-first model. V8.7's
repository documents 75/93 exact controlled sentences for its selected
quantum model but 0/64 external open QA. Those are historical results,
not V8.9 results. The goal here is better general generation without
introducing a classical inference backbone or neural vocabulary head.

## Architecture

32 logical qubits per token-position circuit:

- 8 recurrent memory wires: four two-wire RY/CX cells, sequential chunk uploads.
- 4 context wires: controlled by both local memory wires.
- 4 diffusion wires: controlled rotations and inter-cell CX links.
- 16 vocabulary wires: four sequential four-bit conditional trees.

All sixteen hidden wires control vocabulary rotations. Each later nibble
is also coherently controlled by the preceding nibble (linked model).
The independent model omits the preceding-nibble controls. Both use the
same circuit width but linked has extra parameters. Two additive
controlled RY rotations implement the local-hidden and previous-nibble
conditions without a giant joint multiplexor. No intermediate measurement
or reset is required in a position circuit. The first nibble's 11 prefix
is forbidden, so every legal native ID in 0..49151 is structurally available.
There is no position-specific restricted vocabulary. Individual learned
probabilities can be zero. No claim of guaranteed positive probability.

Exact Torch contraction retains the full local memory/context/diffusion
joint distribution. Variable elimination sums out the eight local
memory/context configurations for each pre-link diffusion assignment;
the shared path count is only 16. The exact full-vocabulary marginal
and exact Born sampler use this distribution. Exact mode chooses the
highest-probability native ID, beam approximates the mode, and Aer
executes the actual 32-wire circuit with terminal measurements. Measured
one-shot mode yields one sample; multi-shot generation takes the count
mode. Neither exact nor measured generation invokes SmolLM2, a language
model, retrieval or a classical neural head. Classical work remains:
tokenization, frozen input embeddings, token-local affine gate
preparation, parameter storage, optimization, mask scheduling and
simulator contraction. Each token position uses its own circuit;
this is not one coherent whole-answer circuit, nor physical QPU execution.

## Training and evaluation

Reuse the hash-checked V8.4 Dolly cache. A train-only smoothed native
nibble-transition prior initializes the controlled rotations; this is
learned gate initialization, not an external runtime n-gram. Curriculum
first uses 75% short complete answers (<=32 tokens including EOS),
then 40%, then uniform full-corpus target sampling. Teacher top64
probabilities plus grouped remaining mass are cached on train-only
causal contexts. Teacher is never loaded for student inference.
Default weighted objective: .40 hard token, .35 causal KD, .20 causal
complete-block sequence factorization, .05 prompt contrast. Optional
diffusion roll-in replaces a visible answer token with a model sample.
The contrastive objective is a noisy heuristic; no semantic guarantee.
The linked/independent and AR/diffusion comparisons use the same split,
auxiliary losses, optimization steps and target batch sizes. The
validation weighted causal/denoising/full-mask loss chooses checkpoints.
Eight trials (two readouts x two objectives x two seeds) are parallel on
leased GPUs after one shared teacher preparation phase.

The pipeline runs heldout generation, sentence probes in beam and Born
modes, seven FastEval-50 tasks with correct, blind, shuffled and denoising
scores, and sampled 32-wire CPU MPS circuit checks. Optional full
marginal MPS verification can be expensive; export is not verification.
Reports include reference token F1, exact match/EOS, short and long
reference panels, repetition metrics and actual generated text. These
are lexical/surface diagnostics, not semantic grading. A completed
pipeline is not a quality pass. No quantum advantage claim.

## LRZ

Use fresh output paths. The original hybrid and V8.7 branches are unchanged.

```bash
cd ~/research/QCeNN-QML
git fetch origin
git switch --track origin/research/v890-quantum-first
export PY=.venv-qcenn/bin/python
export PYTHONPATH=src:scripts:examples
OMP_NUM_THREADS=2 "$PY" -m pytest -q tests/test_qcenn_v890_quantum.py
mkdir -p logs
export V890Q_CACHE=results/v840-dolly-cache
export V890Q_RUN=results/v890-quantum-first
nohup bash scripts/v890_quantum.sh compare --gpus 8 --cpus 320 \
 --readouts linked independent --seeds 890 891 --chunk 16 --passes 2 \
 --steps 8192 --batch 64 --kd-weight .35 --kd-batch 16 \
 --kd-targets 131072 --kd-topk 64 --teacher-batch 64 \
 --seq-weight .2 --seq-blocks 2 --contrast-weight .05 \
 --rollin-rate .25 --rollin-warmup 512 --prior-alpha .1 --short-tokens 32 \
 --lr .003 --eval-interval 512 --validation-targets 1024 \
 --test-generations 32 --new-tokens 64 --rounds 4 --refine 1 --limit 50 \
 --timeout 21600 --total-timeout 57600 --verify-timeout 1800 --verify-shots 256 \
 > logs/v890-quantum-first.log 2>&1 &
```

This is a substantial experiment; if the allocation is short use
--steps 1024 --batch 32 --kd-targets 32768 --eval-interval 128 for a pilot.
Use the same budget for matched comparisons. Only start when eight allocated
GPUs are free. The first stage uses a single GPU for teacher caching; all
eight student jobs follow. The optional scale8 command trains one linked
diffusion model with DDP, not eight independent models.

```bash
ROOT=results/v890-quantum-first
jq '{status,stages,failures}' "$ROOT/pipeline-report.json"
jq '{status,selected,generation_diagnostics,paired_objective_comparisons}' "$ROOT/report.json"
jq -r '.trials | to_entries[] | [.key,.value.fast_summary.accuracy,.value.fast_summary.blind_accuracy,.value.fast_summary.shuffled_accuracy] | @tsv' "$ROOT/report.json"
export V890Q_RUN="$ROOT/$(jq -er '.selected[] | select(startswith("diffusion-linked-"))' "$ROOT/selection.json")"
jq -r '.rows[] | [.prompt,.text] | @tsv' "$V890Q_RUN/sentences-beam.json"
bash scripts/v890_quantum.sh generate --engine mode --schedule confidence --refine 2 --prompt 'What is artificial intelligence?' --new-tokens 64
bash scripts/v890_quantum.sh generate --engine sample --prompt 'Write a short sentence about a cat near a river.' --new-tokens 32
bash scripts/v890_quantum.sh generate --engine aer --shots 1 --threads 4 --prompt 'Write a short sentence about a cat near a river.' --new-tokens 8
```

Exact mode and beam confidence selection use probabilities of the same
circuit; confidence refinement remasks low-probability current tokens.
These are simulator diagnostics, not a pure measured execution.
Aer uses the fixed random reveal policy, no classical model scoring.
Use a bounded separate command for full native marginal verification:

```bash
timeout -k 10s 1800s bash scripts/v890_quantum.sh verify --shots 256 --threads 4 --full-marginal
```

The optional integration regression uses V890Q_AER=1. The MPS bond
dimension and simulation time can grow; no runtime guarantee. CI,
native 32-wire parity, actual training and improved sentence quality
must be demonstrated before publication or capability claims.
